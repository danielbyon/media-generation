"""Owner authentication for the local browser application."""

from __future__ import annotations

import hashlib
import hmac
import secrets
import threading
import time
from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

from pwdlib import PasswordHash
from starlette.concurrency import run_in_threadpool

from .store import SQLiteStore

SESSION_TTL = timedelta(hours=12)
PASSWORD_MIN_LENGTH = 14
PASSWORD_MAX_LENGTH = 1024
LOGIN_FAILURE_LIMIT = 5
LOGIN_WINDOW_SECONDS = 15 * 60
MAX_TRACKED_ADDRESSES = 1024
# Share the Argon2 work budget across authenticators and password provisioning.
PASSWORD_WORK_LIMIT = 2
_PASSWORD_WORK_SLOTS = threading.BoundedSemaphore(PASSWORD_WORK_LIMIT)


class AuthenticationRejected(Exception):
    """The owner password was incorrect or changed during login."""


class AuthenticationRateLimited(Exception):
    """The client has exceeded the login failure limit."""


class AuthenticationWorkOverloaded(Exception):
    """Password work is at capacity; callers may retry later."""

    def __init__(self) -> None:
        super().__init__("password authentication capacity is exhausted; retry later")


class OwnerNotConfigured(Exception):
    """The owner has not set a browser password."""


@dataclass(frozen=True, slots=True)
class SessionCredentials:
    """Return a new cookie token and its session-bound CSRF token once."""

    token: str
    csrf_token: str
    expires_at: str


@dataclass(slots=True)
class _LoginAttempts:
    started: float
    failures: int = 0
    in_flight: int = 0


class LoginThrottle:
    """Count failures and reserved attempts in a bounded, process-local table."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._attempts: OrderedDict[str, _LoginAttempts] = OrderedDict()

    def reserve(self, address: str, now: float | None = None) -> _LoginAttempts:
        """Reserve a guess before verification so parallel guesses share the limit."""
        current = time.monotonic() if now is None else now
        with self._lock:
            self._expire(current)
            attempts = self._attempts.get(address)
            if attempts is None:
                if len(self._attempts) >= MAX_TRACKED_ADDRESSES:
                    for previous, entry in self._attempts.items():
                        if entry.in_flight == 0:
                            del self._attempts[previous]
                            break
                    else:
                        raise AuthenticationRateLimited
                attempts = _LoginAttempts(current)
                self._attempts[address] = attempts
            if attempts.failures + attempts.in_flight >= LOGIN_FAILURE_LIMIT:
                raise AuthenticationRateLimited
            attempts.in_flight += 1
            self._attempts.move_to_end(address)
            return attempts

    def complete(
        self, address: str, attempts: _LoginAttempts, *, succeeded: bool | None
    ) -> None:
        """Release a reservation; None means verification never produced a result."""
        current = time.monotonic()
        with self._lock:
            self._expire(current)
            attempts.in_flight -= 1
            if succeeded is True:
                attempts.failures = 0
                attempts.started = current
            elif succeeded is False:
                if attempts.failures == 0:
                    attempts.started = current
                attempts.failures += 1
            if attempts.in_flight == 0 and attempts.failures == 0:
                del self._attempts[address]

    def _expire(self, now: float) -> None:
        for address, attempts in tuple(self._attempts.items()):
            if now - attempts.started >= LOGIN_WINDOW_SECONDS:
                attempts.failures = 0
                attempts.started = now
                if attempts.in_flight == 0:
                    del self._attempts[address]


class _PasswordWorkPermit:
    """Reserve password capacity before dispatch and retain it during cancellation."""

    def __init__(self) -> None:
        if not _PASSWORD_WORK_SLOTS.acquire(blocking=False):
            raise AuthenticationWorkOverloaded
        self._lock = threading.Lock()
        self._started = False
        self._released = False

    def run[T](self, operation: Callable[[], T]) -> T:
        with self._lock:
            if self._released:
                raise RuntimeError("password work was canceled before dispatch")
            self._started = True
        try:
            return operation()
        finally:
            with self._lock:
                self._released = True
                _PASSWORD_WORK_SLOTS.release()

    def cancel_unstarted(self) -> bool:
        """Release capacity only if a worker has not taken ownership of it."""
        with self._lock:
            if self._started or self._released:
                return False
            self._released = True
            _PASSWORD_WORK_SLOTS.release()
            return True


class OwnerAuthenticator:
    """Store owner password hashes and issue revocable browser sessions."""

    def __init__(self, store: SQLiteStore) -> None:
        self._store = store
        self._password_hash = PasswordHash.recommended()
        self._throttle = LoginThrottle()

    def set_password(self, password: str, updated_at: str | None = None) -> int:
        """Hash a passphrase and atomically revoke every existing session."""
        validate_owner_password(password)
        permit = _PasswordWorkPermit()
        password_hash = permit.run(lambda: self._password_hash.hash(password))
        timestamp = updated_at or datetime.now(timezone.utc).isoformat()
        return self._store.set_owner_credential(password_hash, timestamp)

    async def login(self, password: str, client_address: str) -> SessionCredentials:
        """Verify the owner password and create a 12-hour session."""
        now = datetime.now(timezone.utc)
        timestamp = now.isoformat()
        self._store.cleanup_expired_web_sessions(timestamp, limit=100)
        credential = self._store.owner_credential()
        if credential is None:
            raise OwnerNotConfigured
        attempts = self._throttle.reserve(client_address)
        try:
            permit = _PasswordWorkPermit()
        except AuthenticationWorkOverloaded:
            self._throttle.complete(client_address, attempts, succeeded=None)
            raise

        def verify() -> bool:
            valid = None
            try:
                try:
                    valid = self._password_hash.verify(
                        password, str(credential["password_hash"])
                    )
                except (TypeError, ValueError):
                    valid = False
                return valid
            finally:
                self._throttle.complete(client_address, attempts, succeeded=valid)

        try:
            valid = await run_in_threadpool(permit.run, verify)
        finally:
            if permit.cancel_unstarted():
                self._throttle.complete(client_address, attempts, succeeded=None)
        if not valid:
            raise AuthenticationRejected

        token = secrets.token_urlsafe(32)
        csrf_token = secrets.token_urlsafe(32)
        expires_at = (now + SESSION_TTL).isoformat()
        token_hash = hashlib.sha256(token.encode("utf-8")).hexdigest()
        if not self._store.create_session_if_current_version(
            token_hash,
            csrf_token,
            int(credential["credential_version"]),
            timestamp,
            expires_at,
        ):
            raise AuthenticationRejected
        return SessionCredentials(token, csrf_token, expires_at)

    def session(self, token: str | None) -> dict[str, object] | None:
        """Return a live session after checking expiry and password version."""
        if not token:
            return None
        timestamp = datetime.now(timezone.utc).isoformat()
        self._store.cleanup_expired_web_sessions(timestamp, limit=100)
        token_hash = hashlib.sha256(token.encode("utf-8")).hexdigest()
        return self._store.get_web_session(token_hash, timestamp)

    def revoke(self, token: str | None) -> None:
        """Revoke one browser session by its bearer token digest."""
        if token:
            token_hash = hashlib.sha256(token.encode("utf-8")).hexdigest()
            self._store.revoke_web_session(token_hash)

    @staticmethod
    def valid_csrf(session: dict[str, object], supplied: str | None) -> bool:
        """Compare the request token with the token bound to its session."""
        expected = session.get("csrf_token")
        if not isinstance(expected, str) or not isinstance(supplied, str):
            return False
        if not expected.isascii() or not supplied.isascii():
            return False
        return hmac.compare_digest(expected, supplied)


def validate_owner_password(password: str) -> None:
    """Enforce the same bounded passphrase rules for CLI and HTTP owners."""
    if not isinstance(password, str) or not (
        PASSWORD_MIN_LENGTH <= len(password) <= PASSWORD_MAX_LENGTH
    ):
        raise ValueError(
            f"owner password must contain at least {PASSWORD_MIN_LENGTH} "
            f"characters and no more than {PASSWORD_MAX_LENGTH} characters"
        )
    if "\x00" in password:
        raise ValueError("owner password must not contain NUL characters")
