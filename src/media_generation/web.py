"""Same-origin FastAPI application for local Projects and reference images."""

from __future__ import annotations

import asyncio
import ipaddress
import logging
import os
import re
import stat
import sys
import tempfile
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal
from urllib.parse import urlsplit

from fastapi import Depends, FastAPI, Header, HTTPException, Request
from fastapi.exception_handlers import request_validation_exception_handler
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field, SecretStr, field_validator
from pydantic import StrictBool, StrictFloat, StrictInt
from starlette.concurrency import run_in_threadpool
from starlette.datastructures import UploadFile
from starlette.middleware.trustedhost import TrustedHostMiddleware

from .characters import (
    CharacterAttribute,
    CharacterConflictError,
    CharacterMediaIntegrityError,
    CharacterNotFoundError,
    CharacterReferenceSelection,
    CharacterSelectionError,
    ImageCrop,
    ImagePreprocessing,
    validate_character_attributes,
)
from .domain import ImportedArtifact, Project, ReferenceImportResult
from .errors import (
    InputValidationError,
    PublicationError,
    RecordNotFoundError,
    ReferenceImportConflictError,
)
from .service import MAX_REFERENCE_IMAGE_BYTES, GenerationService
from .store import SQLiteStore
from .web_auth import (
    AuthenticationRateLimited,
    AuthenticationRejected,
    AuthenticationWorkOverloaded,
    OwnerAuthenticator,
    OwnerNotConfigured,
    SESSION_TTL,
    PASSWORD_MAX_LENGTH,
)

LOGGER = logging.getLogger(__name__)
SESSION_COOKIE_NAME = "media_generation_session"
MAX_MULTIPART_OVERHEAD = 64 * 1024
MAX_SMALL_REQUEST_BYTES = 64 * 1024
MAX_CONCURRENT_TRANSFERS = 2
_REFERENCE_UPLOAD_PATH = re.compile(r"^/api/projects/[^/]+/reference-imports$")


@dataclass(frozen=True, slots=True)
class ProtectedQualificationPaths:
    """Identify existing qualification resources that app storage must avoid."""

    database: Path
    media: Path
    evidence: Path


@dataclass(frozen=True, slots=True)
class WebSettings:
    """Paths and origin settings for one local web process."""

    database_path: Path
    media_directory: Path
    staging_directory: Path
    protected_qualification_paths: ProtectedQualificationPaths
    public_origin: str
    trusted_proxy_ips: tuple[str, ...] = ()
    assets_directory: Path | None = None


class _LoginBody(BaseModel):
    model_config = ConfigDict(extra="forbid")

    password: SecretStr = Field(max_length=PASSWORD_MAX_LENGTH)

    @field_validator("password")
    @classmethod
    def _reject_nul_password(cls, password: SecretStr) -> SecretStr:
        if "\x00" in password.get_secret_value():
            raise ValueError("password must not contain NUL characters")
        return password


class _ProjectBody(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str = Field(min_length=1, max_length=120)


class _CharacterAttributeBody(BaseModel):
    model_config = ConfigDict(extra="forbid")

    key: str = Field(min_length=1, max_length=100)
    value: str = Field(min_length=1)
    locked: StrictBool = True


class _CharacterCropBody(BaseModel):
    model_config = ConfigDict(extra="forbid")

    x: StrictInt | StrictFloat = 0
    y: StrictInt | StrictFloat = 0
    width: StrictInt | StrictFloat = 1
    height: StrictInt | StrictFloat = 1


class _CharacterPreprocessingBody(BaseModel):
    model_config = ConfigDict(extra="forbid")

    crop: _CharacterCropBody = Field(default_factory=_CharacterCropBody)
    rotation_degrees: StrictInt = 0
    flip_horizontal: StrictBool = False


class _CharacterReferenceBody(BaseModel):
    model_config = ConfigDict(extra="forbid")

    artifact_id: str = Field(min_length=1, max_length=200)
    label: str = Field(default="reference", min_length=1, max_length=120)
    role: Literal["reference"] = "reference"
    preprocessing: _CharacterPreprocessingBody = Field(
        default_factory=_CharacterPreprocessingBody
    )


class _CharacterCreateBody(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str = Field(min_length=1, max_length=120)
    attributes: list[_CharacterAttributeBody] = Field(default_factory=list)
    references: list[_CharacterReferenceBody] = Field(min_length=1)

    @field_validator("name")
    @classmethod
    def name_must_not_be_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("Character name must contain a non-whitespace character")
        return value


class _CharacterRevisionBody(BaseModel):
    model_config = ConfigDict(extra="forbid")

    expected_current_revision_id: str = Field(min_length=1, max_length=200)
    attributes: list[_CharacterAttributeBody] = Field(default_factory=list)
    references: list[_CharacterReferenceBody] = Field(default_factory=list)


def _character_command_values(
    attributes: list[_CharacterAttributeBody],
    references: list[_CharacterReferenceBody],
) -> tuple[tuple[CharacterAttribute, ...], tuple[CharacterReferenceSelection, ...]]:
    """Convert validated JSON fields to immutable domain command values."""
    try:
        attribute_values = validate_character_attributes(
            tuple(
                CharacterAttribute(item.key, item.value, item.locked)
                for item in attributes
            )
        )
        reference_values = tuple(
            CharacterReferenceSelection(
                artifact_id=item.artifact_id,
                label=item.label,
                role=item.role,
                preprocessing=ImagePreprocessing(
                    crop=ImageCrop(
                        x=item.preprocessing.crop.x,
                        y=item.preprocessing.crop.y,
                        width=item.preprocessing.crop.width,
                        height=item.preprocessing.crop.height,
                    ),
                    rotation_degrees=item.preprocessing.rotation_degrees,
                    flip_horizontal=item.preprocessing.flip_horizontal,
                ),
            )
            for item in references
        )
        if len({item.artifact_id for item in reference_values}) != len(reference_values):
            raise ValueError("revision references cannot contain a duplicate artifact")
    except ValueError as error:
        raise CharacterSelectionError(str(error)) from error
    return attribute_values, reference_values


class _RequestBodyTooLarge(Exception):
    """Stop parsing after an ASGI request exceeds its configured byte limit."""


def _canonical_origin(settings: WebSettings) -> tuple[str, str, str]:
    parsed = urlsplit(settings.public_origin)
    scheme = parsed.scheme.lower()
    host = parsed.hostname
    if (
        scheme not in {"http", "https"}
        or host is None
        or parsed.username is not None
        or parsed.password is not None
        or parsed.path not in {"", "/"}
        or parsed.query
        or parsed.fragment
    ):
        raise ValueError("public origin must be an HTTP or HTTPS origin without a path")
    try:
        port = parsed.port
    except ValueError as error:
        raise ValueError("public origin has an invalid port") from error
    if port == (80 if scheme == "http" else 443):
        port = None
    authority_host = f"[{host}]" if ":" in host else host.lower()
    authority = authority_host if port is None else f"{authority_host}:{port}"
    origin = f"{scheme}://{authority}"
    if scheme == "http" and host.lower() != "localhost":
        try:
            loopback = ipaddress.ip_address(host).is_loopback
        except ValueError as error:
            raise ValueError("HTTP mode requires a loopback public origin") from error
        if not loopback:
            raise ValueError("HTTP mode requires a loopback public origin")
    normalized_proxies: list[str] = []
    for value in settings.trusted_proxy_ips:
        try:
            network = ipaddress.ip_network(value, strict=False)
        except ValueError as error:
            raise ValueError("trusted proxy entries must be IP addresses or CIDRs") from error
        if network.prefixlen == 0:
            raise ValueError("trusted proxy entries must identify a restricted network")
        normalized_proxies.append(str(network))
    if scheme == "https" and not normalized_proxies:
        raise ValueError("HTTPS proxy mode requires an explicit trusted proxy IP")
    return origin, authority, host


def _overlaps(first: Path, second: Path) -> bool:
    return first == second or first in second.parents or second in first.parents


def _resolved_storage_path(path: Path) -> Path:
    expanded = path.expanduser().absolute()
    try:
        if stat.S_ISLNK(expanded.lstat().st_mode):
            raise ValueError(f"storage path must not be a symlink: {expanded}")
    except FileNotFoundError:
        pass
    return expanded.resolve(strict=False)


def _canonical_qualification_paths(
    paths: ProtectedQualificationPaths,
) -> ProtectedQualificationPaths:
    """Resolve and type-check all configured qualification resources."""
    values: list[Path] = []
    for label, configured, expected in (
        ("database", paths.database, stat.S_ISREG),
        ("media", paths.media, stat.S_ISDIR),
        ("evidence", paths.evidence, stat.S_ISDIR),
    ):
        if not isinstance(configured, Path) or not configured.is_absolute():
            raise ValueError(
                f"protected qualification {label} path must be absolute"
            )
        try:
            canonical = configured.expanduser().resolve(strict=True)
            info = canonical.stat()
        except (OSError, RuntimeError) as error:
            raise ValueError(
                f"protected qualification {label} path must exist and resolve"
            ) from error
        if not expected(info.st_mode):
            raise ValueError(
                f"protected qualification {label} path has the wrong file type"
            )
        values.append(canonical)
    return ProtectedQualificationPaths(*values)


def _same_existing_identity(first: Path, second: Path) -> bool:
    """Detect two paths that name the same existing filesystem object."""
    try:
        first_info = first.stat()
        second_info = second.stat()
    except FileNotFoundError:
        return False
    return (first_info.st_dev, first_info.st_ino) == (
        second_info.st_dev,
        second_info.st_ino,
    )


def _nearest_existing_directory_identity(path: Path) -> tuple[int, int]:
    """Find the closest existing directory that contains a storage path."""
    current = path
    while True:
        try:
            info = os.stat(current, follow_symlinks=False)
        except FileNotFoundError:
            parent = current.parent
            if parent == current:
                raise ValueError("storage path has no existing directory ancestor")
            current = parent
            continue
        except OSError as error:
            raise ValueError("storage path ancestor cannot be inspected") from error
        if stat.S_ISDIR(info.st_mode):
            return info.st_dev, info.st_ino
        parent = current.parent
        if parent == current:
            raise ValueError("storage path has no existing directory ancestor")
        current = parent


def _protected_directory_identities(root: Path) -> set[tuple[int, int]]:
    """Collect directory identities without following symlinks."""
    identities: set[tuple[int, int]] = set()
    pending = [root]
    while pending:
        directory = pending.pop()
        try:
            info = os.stat(directory, follow_symlinks=False)
            if not stat.S_ISDIR(info.st_mode):
                raise ValueError("protected qualification path changed type")
            identity = info.st_dev, info.st_ino
            if identity in identities:
                continue
            identities.add(identity)
            with os.scandir(directory) as entries:
                pending.extend(
                    Path(entry.path)
                    for entry in entries
                    if entry.is_dir(follow_symlinks=False)
                )
        except (OSError, ValueError) as error:
            raise ValueError(
                "protected qualification directories cannot be inspected"
            ) from error
    return identities


def _mountinfo_contains_path(path: Path, mount_info: str) -> bool:
    """Match a path against Linux mountinfo records, including escaped spaces."""
    for line in mount_info.splitlines():
        fields = line.split()
        if len(fields) < 5:
            continue
        mount_path = re.sub(
            r"\\([0-7]{3})",
            lambda match: chr(int(match.group(1), 8)),
            fields[4],
        )
        if Path(mount_path) == path:
            return True
    return False


def _is_mount_point(path: Path) -> bool:
    """Detect mounts at a database file without walking protected file trees."""
    try:
        path.lstat()
    except FileNotFoundError:
        return False
    except OSError as error:
        raise ValueError("application database path cannot be inspected") from error
    if os.path.ismount(path):
        return True
    if sys.platform != "linux":
        return False
    try:
        mount_info = Path("/proc/self/mountinfo").read_text(encoding="utf-8")
    except OSError as error:
        raise ValueError(
            "application database mount status cannot be verified"
        ) from error
    return _mountinfo_contains_path(path, mount_info)


def _reject_protected_storage_overlap(
    candidates: tuple[tuple[str, Path], ...],
    protected: ProtectedQualificationPaths,
) -> None:
    """Reject path and filesystem aliases before application storage is created."""
    roots = (
        ("database", protected.database),
        ("media", protected.media),
        ("evidence", protected.evidence),
    )
    directory_identities: dict[Path, set[tuple[int, int]]] = {}
    for candidate_name, candidate in candidates:
        if candidate_name == "database" and _is_mount_point(candidate):
            raise ValueError("application database must not be a mount point")
        candidate_directory_identity: tuple[int, int] | None = None
        for protected_name, root in roots:
            if _overlaps(candidate, root) or _same_existing_identity(candidate, root):
                raise ValueError(
                    f"{candidate_name} storage overlaps protected qualification {protected_name}"
                )
            if protected_name in {"media", "evidence"}:
                candidate_directory_identity = (
                    candidate_directory_identity
                    or _nearest_existing_directory_identity(candidate)
                )
                if root not in directory_identities:
                    directory_identities[root] = _protected_directory_identities(root)
                if candidate_directory_identity in directory_identities[root]:
                    raise ValueError(
                        f"{candidate_name} storage aliases protected qualification {protected_name}"
                    )
        if candidate_name == "database":
            try:
                info = candidate.stat()
            except FileNotFoundError:
                continue
            if stat.S_ISREG(info.st_mode) and info.st_nlink > 1:
                raise ValueError(
                    "application database must not have filesystem aliases"
                )


def _ensure_private_directory(path: Path) -> None:
    try:
        path.mkdir(parents=True, mode=0o700)
    except FileExistsError:
        pass
    info = path.lstat()
    if not stat.S_ISDIR(info.st_mode) or stat.S_ISLNK(info.st_mode):
        raise ValueError(f"storage directory is not a real directory: {path}")
    if info.st_uid != os.geteuid() or info.st_mode & 0o077:
        raise ValueError(f"storage directory must be owner-only: {path}")


def _ensure_application_database_file(database: Path) -> None:
    """Create or validate the private application database file."""
    try:
        info = database.lstat()
    except FileNotFoundError:
        descriptor = os.open(
            database,
            os.O_CREAT | os.O_EXCL | os.O_WRONLY | os.O_NOFOLLOW,
            0o600,
        )
        os.close(descriptor)
    else:
        if not stat.S_ISREG(info.st_mode) or stat.S_ISLNK(info.st_mode):
            raise ValueError("application database must be a regular file")
        if info.st_uid != os.geteuid() or info.st_mode & 0o077:
            raise ValueError("application database must be owner-only")


def prepare_application_database(
    database_path: Path,
    *,
    protected_qualification_paths: ProtectedQualificationPaths,
) -> Path:
    """Create an app database after excluding all protected qualification paths."""
    database = _resolved_storage_path(database_path)
    protected = _canonical_qualification_paths(protected_qualification_paths)
    _reject_protected_storage_overlap((("database", database),), protected)
    _ensure_private_directory(database.parent)
    _ensure_application_database_file(database)
    return database


def prepare_web_storage_paths(
    database_path: Path,
    media_directory: Path,
    staging_directory: Path,
    *,
    protected_qualification_paths: ProtectedQualificationPaths,
) -> tuple[Path, Path, Path]:
    """Validate protection and create private, disjoint application storage paths."""
    database = _resolved_storage_path(database_path)
    media = _resolved_storage_path(media_directory)
    staging = _resolved_storage_path(staging_directory)
    protected = _canonical_qualification_paths(protected_qualification_paths)
    if _overlaps(database, media) or _overlaps(database, staging) or _overlaps(media, staging):
        raise ValueError("database, media, and staging paths must not overlap")
    _reject_protected_storage_overlap(
        (("database", database), ("media", media), ("staging", staging)),
        protected,
    )
    _ensure_private_directory(database.parent)
    _ensure_private_directory(media)
    _ensure_private_directory(staging)
    _ensure_application_database_file(database)
    return database, media, staging


async def _send_boundary_error(
    send: Callable[..., Awaitable[None]],
    status: int,
    *,
    extra_headers: tuple[tuple[bytes, bytes], ...] = (),
) -> None:
    body = b'{"detail":"request rejected"}'
    await send(
        {
            "type": "http.response.start",
            "status": status,
            "headers": [
                (b"content-type", b"application/json"),
                (b"content-length", str(len(body)).encode("ascii")),
                (b"cache-control", b"private, no-store"),
                (b"x-content-type-options", b"nosniff"),
                *extra_headers,
            ],
        }
    )
    await send({"type": "http.response.body", "body": body})


class _WebBoundaryMiddleware:
    """Validate request boundaries and cap upload and image transfers."""

    def __init__(
        self,
        app: Any,
        *,
        expected_authority: str,
        expected_scheme: str,
        transfer_slots: asyncio.Semaphore | None = None,
    ) -> None:
        self.app = app
        self.expected_authority = expected_authority.casefold()
        self.expected_scheme = expected_scheme
        self._transfer_slots = (
            transfer_slots
            if transfer_slots is not None
            else asyncio.Semaphore(MAX_CONCURRENT_TRANSFERS)
        )

    async def __call__(self, scope: dict[str, Any], receive: Any, send: Any) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        headers = {key.lower(): value for key, value in scope["headers"]}
        host_headers = [value for key, value in scope["headers"] if key.lower() == b"host"]
        if len(host_headers) != 1:
            await _send_boundary_error(send, 400)
            return
        host = headers.get(b"host", b"").decode("latin-1").casefold()
        if host != self.expected_authority or scope.get("scheme") != self.expected_scheme:
            await _send_boundary_error(send, 400)
            return

        path = str(scope["path"])
        method = str(scope["method"]).upper()
        is_reference_upload = method == "POST" and _REFERENCE_UPLOAD_PATH.fullmatch(path)
        body_limit = (
            MAX_REFERENCE_IMAGE_BYTES + MAX_MULTIPART_OVERHEAD
            if is_reference_upload
            else MAX_SMALL_REQUEST_BYTES
        )
        lengths = [value for key, value in scope["headers"] if key.lower() == b"content-length"]
        if len(lengths) > 1:
            await _send_boundary_error(send, 400)
            return
        if lengths:
            value = lengths[0]
            if not value.isdigit():
                await _send_boundary_error(send, 400)
                return
            if int(value) > body_limit:
                await _send_boundary_error(send, 413)
                return

        slot_acquired = False
        if is_reference_upload:
            if self._transfer_slots.locked():
                await _send_boundary_error(
                    send,
                    503,
                    extra_headers=((b"retry-after", b"1"),),
                )
                return
            await self._transfer_slots.acquire()
            slot_acquired = True
        received = 0
        response_started = False

        async def bounded_receive() -> dict[str, Any]:
            nonlocal received
            message = await receive()
            if message["type"] == "http.request":
                received += len(message.get("body", b""))
                if received > body_limit:
                    raise _RequestBodyTooLarge
            return message

        async def secured_send(message: dict[str, Any]) -> None:
            nonlocal response_started
            if message["type"] == "http.response.start":
                response_started = True
                outgoing = list(message.get("headers", []))
                existing = {key.lower() for key, _ in outgoing}
                if path.startswith("/api/") and b"cache-control" not in existing:
                    outgoing.append((b"cache-control", b"private, no-store"))
                if b"x-content-type-options" not in existing:
                    outgoing.append((b"x-content-type-options", b"nosniff"))
                if b"referrer-policy" not in existing:
                    outgoing.append((b"referrer-policy", b"same-origin"))
                if b"content-security-policy" not in existing:
                    outgoing.append(
                        (
                            b"content-security-policy",
                            b"default-src 'self'; img-src 'self' data: blob:; "
                            b"style-src 'self'; script-src 'self'; connect-src 'self'; "
                            b"font-src 'self'; object-src 'none'; base-uri 'self'; "
                            b"frame-ancestors 'none'",
                        )
                    )
                message = {**message, "headers": outgoing}
            await send(message)

        try:
            await self.app(scope, bounded_receive, secured_send)
        except _RequestBodyTooLarge:
            if not response_started:
                await _send_boundary_error(send, 413)
        finally:
            if slot_acquired:
                self._transfer_slots.release()


def _artifact_response(artifact: ImportedArtifact) -> dict[str, object]:
    return {
        "artifact_id": artifact.artifact_id,
        "media_type": artifact.media_type,
        "format": artifact.image_format,
        "width": artifact.width,
        "height": artifact.height,
        "file_size": artifact.file_size,
        "sha256": artifact.sha256,
        "created_at": artifact.created_at,
    }


def _reference_import_response(result: ReferenceImportResult) -> dict[str, object]:
    return {
        "operation_id": result.operation_id,
        "state": result.state,
        "artifact": None if result.artifact is None else _artifact_response(result.artifact),
    }


def create_app(settings: WebSettings) -> FastAPI:
    """Create the secured same-origin application and validate its storage paths."""
    public_origin, authority, hostname = _canonical_origin(settings)
    assets = (
        Path(__file__).with_name("web_static")
        if settings.assets_directory is None
        else settings.assets_directory.expanduser().resolve()
    )
    if not assets.is_dir() or not (assets / "index.html").is_file():
        raise RuntimeError(f"compiled frontend assets are missing from {assets}")
    database, media, staging = prepare_web_storage_paths(
        settings.database_path,
        settings.media_directory,
        settings.staging_directory,
        protected_qualification_paths=settings.protected_qualification_paths,
    )

    store = SQLiteStore(database)
    service = GenerationService(database, media)
    character_profiles = service.character_profiles
    authenticator = OwnerAuthenticator(store)
    transfer_slots = asyncio.Semaphore(MAX_CONCURRENT_TRANSFERS)
    secure_cookie = public_origin.startswith("https://")

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        previous_tempdir = tempfile.tempdir
        tempfile.tempdir = str(staging)
        try:
            if store.owner_credential() is None:
                raise RuntimeError(
                    "set the owner password with media-generation web-password"
                )
            try:
                report = await run_in_threadpool(service.reconcile)
                app.state.reconciliation = {
                    "status": str(report.get("status", "attention_required")),
                    "imports_blocked": report.get("status") != "complete",
                }
            except Exception:
                LOGGER.exception("startup publication reconciliation failed")
                app.state.reconciliation = {
                    "status": "attention_required",
                    "imports_blocked": True,
                }
            yield
        finally:
            tempfile.tempdir = previous_tempdir

    app = FastAPI(
        title="Media Generation Local Studio",
        version="1.0.0",
        docs_url=None,
        redoc_url=None,
        openapi_url=None,
        lifespan=lifespan,
    )

    @app.exception_handler(CharacterNotFoundError)
    async def character_not_found(
        _request: Request, error: CharacterNotFoundError
    ) -> JSONResponse:
        return JSONResponse(status_code=404, content={"detail": str(error)})

    @app.exception_handler(CharacterConflictError)
    async def character_conflict(
        _request: Request, error: CharacterConflictError
    ) -> JSONResponse:
        return JSONResponse(status_code=409, content={"detail": str(error)})

    @app.exception_handler(CharacterSelectionError)
    async def invalid_character_selection(
        _request: Request, error: CharacterSelectionError
    ) -> JSONResponse:
        return JSONResponse(status_code=422, content={"detail": str(error)})

    @app.exception_handler(CharacterMediaIntegrityError)
    async def character_media_integrity_error(
        _request: Request, _error: CharacterMediaIntegrityError
    ) -> JSONResponse:
        return JSONResponse(
            status_code=503,
            content={"detail": "Character reference media could not be verified"},
        )

    app.state.service = service
    app.state.authenticator = authenticator
    app.state.transfer_slots = transfer_slots
    app.state.reconciliation = {"status": "starting", "imports_blocked": True}
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=[hostname])
    app.add_middleware(
        _WebBoundaryMiddleware,
        expected_authority=authority,
        expected_scheme="https" if secure_cookie else "http",
        transfer_slots=transfer_slots,
    )

    @app.exception_handler(RequestValidationError)
    async def validation_error_response(
        request: Request,
        error: RequestValidationError,
    ) -> Response:
        if request.url.path == "/api/auth/login":
            return JSONResponse(
                {"detail": "invalid login request"},
                status_code=422,
            )
        return await request_validation_exception_handler(request, error)

    def require_origin(request: Request) -> None:
        if request.headers.get("origin") != public_origin:
            raise HTTPException(status_code=403, detail="origin rejected")
        fetch_site = request.headers.get("sec-fetch-site")
        if fetch_site is not None and fetch_site not in {"same-origin", "none"}:
            raise HTTPException(status_code=403, detail="origin rejected")

    def current_session(request: Request) -> dict[str, object]:
        session = authenticator.session(request.cookies.get(SESSION_COOKIE_NAME))
        if session is None:
            raise HTTPException(status_code=401, detail="authentication required")
        return session

    async def acquire_reference_media_slot(
        _: dict[str, object] = Depends(current_session),
    ) -> AsyncIterator[None]:
        """Hold image capacity through response delivery after owner authentication."""
        await transfer_slots.acquire()
        try:
            yield
        finally:
            transfer_slots.release()

    def mutation_session(request: Request) -> dict[str, object]:
        session = current_session(request)
        require_origin(request)
        if not authenticator.valid_csrf(
            session, request.headers.get("x-csrf-token")
        ):
            raise HTTPException(status_code=403, detail="CSRF token rejected")
        return session

    @app.get("/api/auth/session")
    def get_session(request: Request) -> dict[str, object]:
        session = authenticator.session(request.cookies.get(SESSION_COOKIE_NAME))
        if session is None:
            return {"authenticated": False}
        return {
            "authenticated": True,
            "csrf_token": str(session["csrf_token"]),
            "expires_at": str(session["expires_at"]),
        }

    @app.post("/api/auth/login")
    async def login(body: _LoginBody, request: Request) -> Response:
        require_origin(request)
        address = "unknown" if request.client is None else request.client.host
        try:
            credentials = await authenticator.login(body.password.get_secret_value(), address)
        except OwnerNotConfigured as error:
            raise HTTPException(status_code=503, detail="owner password is not configured") from error
        except AuthenticationWorkOverloaded as error:
            raise HTTPException(
                status_code=503,
                detail="login temporarily unavailable",
                headers={"Retry-After": "1"},
            ) from error
        except AuthenticationRateLimited as error:
            raise HTTPException(status_code=429, detail="login temporarily limited") from error
        except AuthenticationRejected as error:
            raise HTTPException(status_code=401, detail="invalid credentials") from error
        response = JSONResponse({"authenticated": True})
        response.set_cookie(
            SESSION_COOKIE_NAME,
            credentials.token,
            max_age=int(SESSION_TTL.total_seconds()),
            httponly=True,
            secure=secure_cookie,
            samesite="strict",
            path="/",
        )
        return response

    @app.post("/api/auth/logout")
    def logout(
        request: Request,
        session: dict[str, object] = Depends(mutation_session),
    ) -> Response:
        del session
        authenticator.revoke(request.cookies.get(SESSION_COOKIE_NAME))
        response = JSONResponse({"authenticated": False})
        response.delete_cookie(
            SESSION_COOKIE_NAME,
            path="/",
            secure=secure_cookie,
            httponly=True,
            samesite="strict",
        )
        return response

    @app.get("/api/status")
    def status(_: dict[str, object] = Depends(current_session)) -> dict[str, object]:
        return dict(app.state.reconciliation)

    @app.get("/api/projects")
    def list_projects(_: dict[str, object] = Depends(current_session)) -> list[dict[str, str]]:
        return [project.to_dict() for project in service.list_projects()]

    @app.post("/api/projects", status_code=201)
    def create_project(
        body: _ProjectBody,
        _: dict[str, object] = Depends(mutation_session),
    ) -> dict[str, str]:
        return service.create_project(body.name).to_dict()

    @app.get("/api/projects/{project_id}")
    def get_project(
        project_id: str,
        _: dict[str, object] = Depends(current_session),
    ) -> dict[str, str]:
        return service.get_project(project_id).to_dict()

    @app.get("/api/characters")
    def list_characters(
        _: dict[str, object] = Depends(current_session),
    ) -> list[dict[str, str]]:
        return [character.to_dict() for character in character_profiles.list_characters()]

    @app.get("/api/projects/{project_id}/characters")
    def list_project_characters(
        project_id: str,
        _: dict[str, object] = Depends(current_session),
    ) -> list[dict[str, str]]:
        return [
            character.to_dict()
            for character in character_profiles.list_project_characters(project_id)
        ]

    @app.post("/api/projects/{project_id}/characters", status_code=201)
    def create_character(
        project_id: str,
        body: _CharacterCreateBody,
        operation_key: str = Header(
            alias="Idempotency-Key", min_length=1, max_length=200
        ),
        _: dict[str, object] = Depends(mutation_session),
    ) -> Response:
        attributes, references = _character_command_values(
            body.attributes, body.references
        )
        replayed = character_profiles.get_operation(project_id, operation_key) is not None
        character, revision = character_profiles.create_character(
            project_id=project_id,
            name=body.name,
            attributes=attributes,
            references=references,
            operation_key=operation_key,
        )
        return JSONResponse(
            status_code=200 if replayed else 201,
            content={"character": character.to_dict(), "revision": revision.to_dict()},
        )

    @app.post("/api/projects/{project_id}/characters/{character_id}/association")
    def associate_character(
        project_id: str,
        character_id: str,
        _: dict[str, object] = Depends(mutation_session),
    ) -> dict[str, dict[str, str]]:
        character_profiles.link_character(project_id, character_id)
        return {
            "character": character_profiles.get_character(project_id, character_id).to_dict()
        }

    @app.get("/api/projects/{project_id}/characters/{character_id}")
    def get_character(
        project_id: str,
        character_id: str,
        _: dict[str, object] = Depends(current_session),
    ) -> dict[str, object]:
        character = character_profiles.get_character(project_id, character_id)
        revision = character_profiles.get_revision(
            project_id, character_id, character.current_revision_id
        )
        return {
            "character": character.to_dict(),
            "current_revision": revision.to_dict(),
        }

    @app.get("/api/projects/{project_id}/characters/{character_id}/revisions")
    def list_character_revisions(
        project_id: str,
        character_id: str,
        _: dict[str, object] = Depends(current_session),
    ) -> list[dict[str, object]]:
        return [
            revision.to_dict()
            for revision in character_profiles.list_revisions(project_id, character_id)
        ]

    @app.get(
        "/api/projects/{project_id}/characters/{character_id}/revisions/{revision_id}"
    )
    def get_character_revision(
        project_id: str,
        character_id: str,
        revision_id: str,
        _: dict[str, object] = Depends(current_session),
    ) -> dict[str, object]:
        return character_profiles.get_revision(
            project_id, character_id, revision_id
        ).to_dict()

    @app.post(
        "/api/projects/{project_id}/characters/{character_id}/revisions",
        status_code=201,
    )
    def create_character_revision(
        project_id: str,
        character_id: str,
        body: _CharacterRevisionBody,
        operation_key: str = Header(
            alias="Idempotency-Key", min_length=1, max_length=200
        ),
        _: dict[str, object] = Depends(mutation_session),
    ) -> Response:
        character_profiles.get_character(project_id, character_id)
        attributes, references = _character_command_values(
            body.attributes, body.references
        )
        replayed = character_profiles.get_operation(project_id, operation_key) is not None
        revision = character_profiles.revise_character(
            project_id=project_id,
            character_id=character_id,
            expected_current_revision_id=body.expected_current_revision_id,
            attributes=attributes,
            references=references,
            operation_key=operation_key,
        )
        character = character_profiles.get_character(project_id, character_id)
        return JSONResponse(
            status_code=200 if replayed else 201,
            content={"character": character.to_dict(), "revision": revision.to_dict()},
        )

    @app.get(
        "/api/projects/{project_id}/characters/{character_id}/revisions/{revision_id}/references/{artifact_id}/image"
    )
    def get_character_reference_image(
        project_id: str,
        character_id: str,
        revision_id: str,
        artifact_id: str,
        _: None = Depends(acquire_reference_media_slot),
    ) -> Response:
        image = character_profiles.get_reference_image(
            project_id, character_id, revision_id, artifact_id
        )
        return Response(
            content=image.data,
            media_type=image.media_type,
            headers={"Cache-Control": "private, no-store"},
        )

    @app.get("/api/projects/{project_id}/character-operations/{operation_key}")
    def get_character_operation(
        project_id: str,
        operation_key: str,
        _: dict[str, object] = Depends(current_session),
    ) -> dict[str, object]:
        revision = character_profiles.get_operation(project_id, operation_key)
        if revision is None:
            return {"status": "pending"}
        return {"status": "committed", "revision": revision.to_dict()}

    @app.get("/api/projects/{project_id}/references")
    def list_project_references(
        project_id: str,
        _: dict[str, object] = Depends(current_session),
    ) -> list[dict[str, object]]:
        return [
            _artifact_response(artifact)
            for artifact in service.project_reference_artifacts(project_id)
            if isinstance(artifact, ImportedArtifact)
        ]

    @app.post(
        "/api/projects/{project_id}/reference-imports",
        openapi_extra={
            "requestBody": {
                "required": True,
                "content": {
                    "multipart/form-data": {
                        "schema": {
                            "type": "object",
                            "required": ["file"],
                            "properties": {
                                "file": {"type": "string", "format": "binary"}
                            },
                        }
                    }
                },
            }
        },
    )
    async def import_reference(
        project_id: str,
        request: Request,
        operation_id: str = Header(alias="X-Reference-Import-ID"),
        _: dict[str, object] = Depends(mutation_session),
    ) -> Response:
        if (
            app.state.reconciliation["imports_blocked"]
            or service.project_reference_imports_blocked
        ):
            raise HTTPException(status_code=503, detail="reference uploads are paused")
        if request.headers.get("content-type", "").split(";", 1)[0].lower() != "multipart/form-data":
            raise HTTPException(status_code=415, detail="multipart upload required")
        async with request.form(
            max_files=1,
            max_fields=0,
            max_part_size=MAX_REFERENCE_IMAGE_BYTES,
        ) as form:
            items = list(form.multi_items())
            if len(items) != 1 or items[0][0] != "file" or not isinstance(
                items[0][1], UploadFile
            ):
                raise HTTPException(status_code=422, detail="one image file is required")
            upload = items[0][1]
            try:
                result = await run_in_threadpool(
                    service.import_project_reference,
                    project_id,
                    operation_id,
                    upload.file,
                )
            except PublicationError as error:
                app.state.reconciliation = {
                    "status": "attention_required",
                    "imports_blocked": True,
                }
                raise HTTPException(
                    status_code=503,
                    detail="reference import requires recovery",
                    headers={"Retry-After": "1"},
                ) from error
            finally:
                await upload.close()
        if result.state == "unresolved":
            app.state.reconciliation = {
                "status": "attention_required",
                "imports_blocked": True,
            }
        status_code = {
            "committed": 201,
            "pending": 202,
            "abandoned": 409,
            "unresolved": 503,
        }[result.state]
        return JSONResponse(_reference_import_response(result), status_code=status_code)

    @app.get("/api/projects/{project_id}/reference-imports/{operation_id}")
    def get_reference_import(
        project_id: str,
        operation_id: str,
        _: dict[str, object] = Depends(current_session),
    ) -> Response:
        result = service.get_project_reference_import(project_id, operation_id)
        if result is None:
            raise HTTPException(status_code=404, detail="reference import not found")
        status_code = 202 if result.state == "pending" else 200
        return JSONResponse(_reference_import_response(result), status_code=status_code)

    @app.get("/api/projects/{project_id}/references/{artifact_id}/image")
    async def get_reference_image(
        project_id: str,
        artifact_id: str,
        _: None = Depends(acquire_reference_media_slot),
    ) -> Response:
        try:
            snapshot = await run_in_threadpool(
                service.get_project_reference_image,
                project_id,
                artifact_id,
            )
        except (OSError, PublicationError) as error:
            raise HTTPException(status_code=503, detail="stored image could not be verified") from error
        return Response(
            content=snapshot.data,
            media_type=snapshot.media_type,
            headers={
                "Content-Disposition": "inline",
                "ETag": f'"{snapshot.sha256}"',
            },
        )

    @app.get("/api/openapi.json", include_in_schema=False)
    def openapi(_: dict[str, object] = Depends(current_session)) -> dict[str, object]:
        return app.openapi()

    @app.exception_handler(InputValidationError)
    async def invalid_request(_: Request, __: InputValidationError) -> JSONResponse:
        return JSONResponse({"detail": "request is invalid"}, status_code=422)

    @app.exception_handler(ReferenceImportConflictError)
    async def reference_conflict(
        _: Request, __: ReferenceImportConflictError
    ) -> JSONResponse:
        return JSONResponse({"detail": "reference import ID conflicts with stored content"}, status_code=409)

    @app.exception_handler(RecordNotFoundError)
    async def missing_record(_: Request, __: RecordNotFoundError) -> JSONResponse:
        return JSONResponse({"detail": "record not found"}, status_code=404)

    @app.exception_handler(PublicationError)
    async def publication_pending(_: Request, __: PublicationError) -> JSONResponse:
        return JSONResponse({"detail": "storage requires inspection"}, status_code=503)

    app.mount("/", StaticFiles(directory=assets, html=True, check_dir=True), name="static")
    return app
