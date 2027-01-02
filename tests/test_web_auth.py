"""Owner passwords and browser sessions stay in the application database."""

import asyncio
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta
from pathlib import Path
import threading
from types import SimpleNamespace

import pytest

from media_generation import web_auth
from media_generation.store import SQLiteStore
from media_generation.web_auth import (
    AuthenticationRateLimited,
    AuthenticationRejected,
    OwnerAuthenticator,
    validate_owner_password,
)


PASSWORD = "correct horse battery staple 2026"


def test_password_hash_is_argon2id_and_login_token_is_stored_as_a_digest(
    tmp_path: Path,
) -> None:
    store = SQLiteStore(tmp_path / "studio.sqlite3")
    auth = OwnerAuthenticator(store)
    auth.set_password(PASSWORD)

    credentials = asyncio.run(auth.login(PASSWORD, "127.0.0.1"))
    session = auth.session(credentials.token)
    owner = store.owner_credential()

    assert owner["password_hash"].startswith("$argon2id$")
    assert owner["password_hash"] != PASSWORD
    assert session["csrf_token"] == credentials.csrf_token
    assert session["token_hash"] != credentials.token
    assert datetime.fromisoformat(session["expires_at"]) - datetime.fromisoformat(
        session["created_at"]
    ) == timedelta(hours=12)


def test_password_reset_revokes_existing_browser_session(tmp_path: Path) -> None:
    store = SQLiteStore(tmp_path / "studio.sqlite3")
    auth = OwnerAuthenticator(store)
    first_version = auth.set_password(PASSWORD)
    credentials = asyncio.run(auth.login(PASSWORD, "127.0.0.1"))

    second_version = auth.set_password("another long passphrase for reset")

    assert second_version == first_version + 1
    assert auth.session(credentials.token) is None


def test_login_throttle_rejects_after_five_bad_passwords(tmp_path: Path) -> None:
    auth = OwnerAuthenticator(SQLiteStore(tmp_path / "studio.sqlite3"))
    auth.set_password(PASSWORD)

    for _ in range(5):
        with pytest.raises(AuthenticationRejected):
            asyncio.run(auth.login("wrong password value", "192.0.2.20"))
    with pytest.raises(AuthenticationRateLimited):
        asyncio.run(auth.login(PASSWORD, "192.0.2.20"))


def test_password_policy_rejects_short_values(tmp_path: Path) -> None:
    auth = OwnerAuthenticator(SQLiteStore(tmp_path / "studio.sqlite3"))

    with pytest.raises(ValueError, match="14 characters"):
        auth.set_password("too short")


def test_cli_password_policy_matches_the_bounded_login_policy() -> None:
    validate_owner_password("a" * 14)
    with pytest.raises(ValueError, match="at least 14 characters"):
        validate_owner_password("a" * 13)
    with pytest.raises(ValueError, match="1024 characters"):
        validate_owner_password("a" * 1025)
    with pytest.raises(ValueError, match="NUL"):
        validate_owner_password("valid length\x00passphrase")


def test_concurrent_throttle_reservations_count_in_flight_attempts() -> None:
    throttle = web_auth.LoginThrottle()
    start = threading.Barrier(12)

    def reserve() -> bool:
        start.wait(timeout=5)
        try:
            throttle.reserve("192.0.2.20")
        except AuthenticationRateLimited:
            return False
        return True

    with ThreadPoolExecutor(max_workers=12) as workers:
        admitted = list(workers.map(lambda _: reserve(), range(12)))

    assert sum(admitted) == web_auth.LOGIN_FAILURE_LIMIT


def test_success_does_not_discard_other_in_flight_login_reservations() -> None:
    throttle = web_auth.LoginThrottle()
    reservations = [
        throttle.reserve("192.0.2.20")
        for _ in range(web_auth.LOGIN_FAILURE_LIMIT)
    ]
    throttle.complete("192.0.2.20", reservations.pop(), succeeded=True)
    replacement = throttle.reserve("192.0.2.20")

    with pytest.raises(AuthenticationRateLimited):
        throttle.reserve("192.0.2.20")

    for reservation in [*reservations, replacement]:
        throttle.complete("192.0.2.20", reservation, succeeded=False)
    with pytest.raises(AuthenticationRateLimited):
        throttle.reserve("192.0.2.20")


def test_throttle_expiry_keeps_in_flight_reservations() -> None:
    throttle = web_auth.LoginThrottle()
    reservations = [
        throttle.reserve("192.0.2.20", now=0)
        for _ in range(web_auth.LOGIN_FAILURE_LIMIT)
    ]

    with pytest.raises(AuthenticationRateLimited):
        throttle.reserve("192.0.2.20", now=web_auth.LOGIN_WINDOW_SECONDS + 1)

    for reservation in reservations:
        throttle.complete("192.0.2.20", reservation, succeeded=False)
    with pytest.raises(AuthenticationRateLimited):
        throttle.reserve("192.0.2.20")


def test_throttle_table_never_evicts_in_flight_attempts(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(web_auth, "MAX_TRACKED_ADDRESSES", 1)
    throttle = web_auth.LoginThrottle()
    reservation = throttle.reserve("192.0.2.20")

    with pytest.raises(AuthenticationRateLimited):
        throttle.reserve("192.0.2.21")

    throttle.complete("192.0.2.20", reservation, succeeded=None)
    throttle.reserve("192.0.2.21")


def test_parallel_bad_logins_are_limited_before_verification(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    auth = OwnerAuthenticator(SQLiteStore(tmp_path / "studio.sqlite3"))
    auth.set_password(PASSWORD)
    monkeypatch.setattr(
        web_auth,
        "_PASSWORD_WORK_SLOTS",
        threading.BoundedSemaphore(web_auth.LOGIN_FAILURE_LIMIT),
    )
    started = threading.Barrier(web_auth.LOGIN_FAILURE_LIMIT + 1)
    release = threading.Event()

    def blocked_verify(password: str, password_hash: str) -> bool:
        started.wait(timeout=5)
        assert release.wait(timeout=5)
        return False

    auth._password_hash = SimpleNamespace(verify=blocked_verify)

    async def attempt() -> None:
        pending = [
            asyncio.create_task(auth.login("wrong password", "192.0.2.20"))
            for _ in range(web_auth.LOGIN_FAILURE_LIMIT)
        ]
        try:
            await asyncio.to_thread(started.wait, 5)
            with pytest.raises(AuthenticationRateLimited):
                await auth.login(PASSWORD, "192.0.2.20")
        finally:
            release.set()
        outcomes = await asyncio.gather(*pending, return_exceptions=True)
        assert all(isinstance(outcome, AuthenticationRejected) for outcome in outcomes)
        with pytest.raises(AuthenticationRateLimited):
            await auth.login(PASSWORD, "192.0.2.20")

    asyncio.run(attempt())


def test_password_work_capacity_is_shared_and_released_after_hashing(
    tmp_path: Path,
) -> None:
    auth = OwnerAuthenticator(SQLiteStore(tmp_path / "studio.sqlite3"))
    auth.set_password(PASSWORD)
    other_auth = OwnerAuthenticator(SQLiteStore(tmp_path / "other.sqlite3"))
    started = threading.Barrier(web_auth.PASSWORD_WORK_LIMIT + 1)
    release = threading.Event()

    def blocked_hash(password: str) -> str:
        started.wait(timeout=5)
        assert release.wait(timeout=5)
        return "$test-hash$"

    other_auth._password_hash = SimpleNamespace(hash=blocked_hash)
    with ThreadPoolExecutor(max_workers=web_auth.PASSWORD_WORK_LIMIT) as workers:
        pending = [
            workers.submit(other_auth.set_password, PASSWORD)
            for _ in range(web_auth.PASSWORD_WORK_LIMIT)
        ]
        try:
            started.wait(timeout=5)
            for _ in range(web_auth.LOGIN_FAILURE_LIMIT + 1):
                with pytest.raises(
                    web_auth.AuthenticationWorkOverloaded,
                    match="password authentication capacity is exhausted; retry later",
                ):
                    asyncio.run(auth.login(PASSWORD, "192.0.2.20"))
            with pytest.raises(web_auth.AuthenticationWorkOverloaded):
                auth.set_password(PASSWORD)
        finally:
            release.set()
        for result in pending:
            result.result(timeout=5)

    for _ in range(web_auth.LOGIN_FAILURE_LIMIT + 1):
        credentials = asyncio.run(auth.login(PASSWORD, "192.0.2.20"))
        assert auth.session(credentials.token) is not None


def test_cancelled_login_holds_capacity_until_verification_finishes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    auth = OwnerAuthenticator(SQLiteStore(tmp_path / "studio.sqlite3"))
    auth.set_password(PASSWORD)
    started = threading.Semaphore(0)
    finished = threading.Semaphore(0)
    release = threading.Event()

    def blocked_verify(password: str, password_hash: str) -> bool:
        if password == PASSWORD:
            return True
        started.release()
        release.wait()
        return False

    async def observed_dispatch(operation, *args, **kwargs):
        def run():
            try:
                return operation(*args, **kwargs)
            finally:
                finished.release()

        return await asyncio.to_thread(run)

    monkeypatch.setattr(web_auth, "run_in_threadpool", observed_dispatch)
    auth._password_hash = SimpleNamespace(verify=blocked_verify)

    async def attempt() -> None:
        pending = [
            asyncio.create_task(auth.login("wrong password", "192.0.2.20"))
            for _ in range(web_auth.PASSWORD_WORK_LIMIT)
        ]
        started_count = 0
        try:
            for _ in pending:
                acknowledged = await asyncio.to_thread(started.acquire, True, 5)
                assert acknowledged, "password verifier did not start before the watchdog expired"
                started_count += 1
            for task in pending:
                task.cancel()
            await asyncio.gather(*pending, return_exceptions=True)
            with pytest.raises(web_auth.AuthenticationWorkOverloaded):
                await auth.login(PASSWORD, "192.0.2.21")
        finally:
            release.set()
            for task in pending:
                if not task.done():
                    task.cancel()
            await asyncio.gather(*pending, return_exceptions=True)
            for _ in range(started_count):
                acknowledged = await asyncio.to_thread(finished.acquire, True, 5)
                assert acknowledged, "password verifier did not finish after the release gate opened"

        credentials = await auth.login(PASSWORD, "192.0.2.21")
        assert auth.session(credentials.token) is not None

    asyncio.run(attempt())


def test_cancelled_login_before_dispatch_releases_reservation_and_capacity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    auth = OwnerAuthenticator(SQLiteStore(tmp_path / "studio.sqlite3"))
    auth.set_password(PASSWORD)
    original_dispatch = web_auth.run_in_threadpool

    async def attempt() -> None:
        entered = asyncio.Event()

        async def delayed_dispatch(*args: object) -> None:
            entered.set()
            await asyncio.Event().wait()

        monkeypatch.setattr(web_auth, "run_in_threadpool", delayed_dispatch)
        for _ in range(web_auth.LOGIN_FAILURE_LIMIT + 1):
            entered.clear()
            pending = asyncio.create_task(auth.login(PASSWORD, "192.0.2.20"))
            await asyncio.wait_for(entered.wait(), timeout=5)
            pending.cancel()
            with pytest.raises(asyncio.CancelledError):
                await pending
        monkeypatch.setattr(web_auth, "run_in_threadpool", original_dispatch)
        credentials = await auth.login(PASSWORD, "192.0.2.20")
        assert auth.session(credentials.token) is not None

    asyncio.run(attempt())


def test_hash_failure_releases_password_work_capacity(tmp_path: Path) -> None:
    auth = OwnerAuthenticator(SQLiteStore(tmp_path / "studio.sqlite3"))
    password_hash = auth._password_hash

    def failed_hash(password: str) -> str:
        raise RuntimeError("hashing unavailable")

    auth._password_hash = SimpleNamespace(hash=failed_hash)
    for _ in range(web_auth.PASSWORD_WORK_LIMIT + 1):
        with pytest.raises(RuntimeError, match="hashing unavailable"):
            auth.set_password(PASSWORD)
    auth._password_hash = password_hash
    auth.set_password(PASSWORD)


@pytest.mark.parametrize("supplied", ["\u00e9", "\ud800", b"token", 7, None])
def test_malformed_csrf_tokens_are_rejected(supplied: object) -> None:
    assert OwnerAuthenticator.valid_csrf({"csrf_token": "token"}, supplied) is False


def test_csrf_accepts_only_the_session_token() -> None:
    assert OwnerAuthenticator.valid_csrf({"csrf_token": "token"}, "token") is True
    assert OwnerAuthenticator.valid_csrf({"csrf_token": "token"}, "other") is False
