"""Same-origin FastAPI application for local Projects and reference images."""

from __future__ import annotations

import asyncio
import hashlib
import json
import ipaddress
import logging
import os
import re
import sqlite3
import stat
import sys
import tempfile
from collections.abc import AsyncIterator, Awaitable, Callable, Mapping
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
from pydantic import BaseModel, ConfigDict, Field, SecretStr, ValidationError, field_validator, model_validator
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
from .inference import (
    CHARACTER_ANALYSIS_CONTRACT_ID,
    InferenceKind,
    SCENE_PLANNING_CONTRACT_ID,
)
from .engine import METAL_IMAGE_SIZE
from .domain import (
    CharacterRevisionBinding,
    GenerationJob,
    GenerationRequest,
    GenerationRequestRecord,
    ImportedArtifact,
    Project,
    ReferenceImportResult,
    SceneRevisionBinding,
)
from .errors import (
    BatchOperationDiscardedError,
    BackendEvidenceError,
    InputValidationError,
    MalformedStoredPrivacyEvidenceError,
    PublicationError,
    RecordNotFoundError,
    ReferenceImportConflictError,
    GenerationError,
    IdempotencyConflictError,
    PrivacyComplianceError,
    ScenePromptReviewStaleError,
    ScenePreviewStaleError,
    UnsupportedCapabilityError,
)
from .service import (
    MAX_REFERENCE_IMAGE_BYTES,
    ExecutionClaimControl,
    GenerationService,
    _validate_idempotency_key,
)
from .inference_service import InferenceService, _PreflightBlocked
from .llama_cpp import LlamaCppRequest
from .scene_planning import (
    ScenePlanningContextOverflow,
    ScenePlanningHistoryPendingError,
    make_scene_planning_marker,
    scene_planning_intent_sha256,
    validate_scene_planning_refinement_fields,
    validate_scene_planning_refinement_history,
    validate_scene_planning_turns,
)
from .adapters import GenerationAdapter
from .admission import AdmissionProfile, WorkloadDemand
from .scene_service import SceneService
from .scenes import SceneConflictError, SceneHierarchyCycleError, SceneLockedFieldConflictError, SceneNotFoundError
from .store import (
    InferenceExecutionClaim,
    SceneCreationNotAllowedError,
    SQLiteStore,
)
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
_SCENE_PLANNING_PATH = re.compile(r"/api/projects/[^/]+/characters/[^/]+/scene-planning")
_SCENE_ACCEPTANCE_PATH = re.compile(r"/api/projects/[^/]+/scene-planning/accept")
_SCENE_GENERATION_INPUT_PATH = re.compile(
    r"^/api/projects/[^/]+/scenes/[^/]+/(?:generation-preview|generations)$"
)
MAX_CONCURRENT_TRANSFERS = 2
WEB_WORKER_RESCAN_SECONDS = 5.0
WEB_SHUTDOWN_SETTLEMENT_SECONDS = 30.0
WEB_CANCEL_OBSERVATION_SECONDS = 5.0
_GENERATION_BATCH_PATH = re.compile(r"^/api/projects/[^/]+/generation-batches$")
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


class _CharacterAnalysisReferenceBody(BaseModel):
    model_config = ConfigDict(extra="forbid")

    artifact_id: str = Field(min_length=1, max_length=200)
    sha256: str = Field(pattern=r"^[0-9a-f]{64}$")


class _CharacterAnalysisStartBody(BaseModel):
    model_config = ConfigDict(extra="forbid")

    session_id: str = Field(min_length=1, max_length=200)
    character_id: str | None = Field(default=None, max_length=200)
    expected_current_revision_id: str | None = Field(default=None, max_length=200)
    references: list[_CharacterAnalysisReferenceBody] = Field(min_length=1, max_length=32)


def _validate_scene_planning_operation_key(value: str) -> str:
    """Keep planning operation keys within durable storage's UTF-8 byte limit."""
    if not isinstance(value, str):
        raise ValueError("scene planning operation key is invalid")
    try:
        byte_length = len(value.encode("utf-8"))
    except UnicodeEncodeError as error:
        raise ValueError("scene planning operation key is invalid") from error
    if not 1 <= byte_length <= 255:
        raise ValueError("scene planning operation key is invalid")
    return value


class _ScenePlanningTurnBody(BaseModel):
    model_config = ConfigDict(extra="forbid")

    role: Literal["assistant", "creator"]
    content: str = Field(min_length=1)
    operation_key: str | None = Field(default=None, min_length=1, max_length=200)

    @field_validator("operation_key")
    @classmethod
    def _validate_operation_key(cls, value: str | None) -> str | None:
        return None if value is None else _validate_scene_planning_operation_key(value)


class _NonFiniteScenePlanningValueError(ValueError):
    """Marks JSON numbers that cannot be represented as finite values."""


class _ScenePlanningBody(BaseModel):
    model_config = ConfigDict(extra="forbid")

    @model_validator(mode="before")
    @classmethod
    def _validate_planning_text(cls, value: Any) -> Any:
        if isinstance(value, (dict, list, str)):
            try:
                json.dumps(value, ensure_ascii=False, allow_nan=False).encode("utf-8")
            except UnicodeEncodeError:
                raise
            except ValueError as error:
                raise _NonFiniteScenePlanningValueError from error
        return value


class _ScenePlanningStartBody(_ScenePlanningBody):
    character_revision_id: str = Field(min_length=1, max_length=200)
    mode: Literal["assisted", "director"]
    original_brief: str = Field(min_length=1)
    turns: list[_ScenePlanningTurnBody] = Field(default_factory=list)
    active_proposal: dict[str, Any] | None = None
    proposal_source_operation_key: str | None = Field(
        default=None, min_length=1, max_length=200
    )
    proposal_index: int | None = Field(default=None, ge=0, strict=True)
    allowed_fields: list[
        Literal["activity", "location", "camera", "lighting", "mood"]
    ] = Field(default_factory=list)
    creator_edits: dict[str, str | None] = Field(default_factory=dict)

    @field_validator("original_brief")
    @classmethod
    def _validate_original_brief(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("original brief must contain non-whitespace text")
        return value

    @field_validator("proposal_source_operation_key")
    @classmethod
    def _validate_proposal_source_operation_key(
        cls, value: str | None
    ) -> str | None:
        return None if value is None else _validate_scene_planning_operation_key(value)

    @field_validator("creator_edits")
    @classmethod
    def _validate_creator_edits(
        cls, value: dict[str, str | None]
    ) -> dict[str, str | None]:
        allowed = {"activity", "location", "camera", "lighting", "mood"}
        if set(value) - allowed:
            raise ValueError("creator edits must use the structured scene fields")
        if any(item is not None and not item.strip() for item in value.values()):
            raise ValueError("blank creator edits must use null to clear a field")
        return value

    @field_validator("turns")
    @classmethod
    def _validate_turn_history(
        cls, value: list[_ScenePlanningTurnBody]
    ) -> list[_ScenePlanningTurnBody]:
        validate_scene_planning_turns(
            [turn.model_dump(exclude_none=True) for turn in value]
        )
        return value


class _ScenePlanningAcceptBody(_ScenePlanningBody):
    character_id: str = Field(min_length=1, max_length=200)
    character_revision_id: str = Field(min_length=1, max_length=200)
    source_operation_key: str = Field(min_length=1, max_length=200)
    proposal_index: int = Field(ge=0, le=3, strict=True)
    activity: str | None = Field(max_length=4000)
    location: str | None = Field(max_length=4000)
    camera: str | None = Field(max_length=4000)
    lighting: str | None = Field(max_length=4000)
    mood: str | None = Field(max_length=4000)

    @field_validator("activity", "location", "camera", "lighting", "mood")
    @classmethod
    def _validate_scene_planning_text(cls, value: str | None) -> str | None:
        if value is not None and "\x00" in value:
            raise ValueError("scene fields must not contain NUL")
        if value is not None and not value.strip():
            return None
        return value

    @field_validator("source_operation_key")
    @classmethod
    def _validate_source_operation_key(cls, value: str) -> str:
        return _validate_scene_planning_operation_key(value)


class _SceneFieldsBody(BaseModel):
    model_config = ConfigDict(extra="forbid")

    character_id: str = Field(min_length=1, max_length=200)
    character_revision_id: str = Field(min_length=1, max_length=200)
    activity: str | None = Field(default=None, max_length=4000)
    location: str | None = Field(default=None, max_length=4000)
    camera: str | None = Field(default=None, max_length=4000)
    lighting: str | None = Field(default=None, max_length=4000)
    mood: str | None = Field(default=None, max_length=4000)
    parent_scene_id: str | None = Field(default=None, min_length=1, max_length=200)
    activity_state: Literal["inherit", "replace", "clear"] | None = None
    location_state: Literal["inherit", "replace", "clear"] | None = None
    camera_state: Literal["inherit", "replace", "clear"] | None = None
    lighting_state: Literal["inherit", "replace", "clear"] | None = None
    mood_state: Literal["inherit", "replace", "clear"] | None = None

    @field_validator("activity", "location", "camera", "lighting", "mood")
    @classmethod
    def _validate_scene_text(cls, value: str | None) -> str | None:
        if value is not None and "\x00" in value:
            raise ValueError("scene fields must not contain NUL")
        if value is not None and not value.strip():
            return None
        return value


class _SceneRevisionBody(_SceneFieldsBody):
    expected_current_revision_id: str = Field(min_length=1, max_length=200)


class _SceneGenerationLegacyBody(BaseModel):
    model_config = ConfigDict(extra="forbid")

    scene_revision_id: str = Field(min_length=1, max_length=200)
    preview_digest: str = Field(pattern=r"^[0-9a-f]{64}$")
    prompt_override: str | None = Field(default=None, max_length=48_000)
    seed: StrictInt | None = None
    width: StrictInt = Field(default=64, ge=1, le=8192)
    height: StrictInt = Field(default=64, ge=1, le=8192)


class _SceneGenerationBody(_SceneGenerationLegacyBody):
    prompt_review_digest: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")


class _GenerationBatchItem(_SceneGenerationLegacyBody):
    scene_id: str = Field(min_length=1, max_length=200)


class _GenerationBatchBody(BaseModel):
    model_config = ConfigDict(extra="forbid")

    items: list[_GenerationBatchItem] = Field(min_length=1)


class _GenerationJobControlBody(BaseModel):
    model_config = ConfigDict(extra="forbid")

    attempt_id: str | None = Field(min_length=1, max_length=200)
    execution_status: Literal[
        "queued", "blocked", "running", "succeeded", "failed", "canceled", "ambiguous"
    ]
    priority: Literal["normal", "elevated"] | None = None


class _SceneGenerationPreviewBody(BaseModel):
    """Select a saved SceneRevision and optional exact prompt override."""

    model_config = ConfigDict(extra="forbid")

    scene_revision_id: str = Field(min_length=1, max_length=200)
    prompt_override: str | None = Field(default=None, max_length=48_000)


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
    payload: dict[str, str | bool] | None = None,
) -> None:
    body = json.dumps(payload or {"detail": "request rejected"}, separators=(",", ":")).encode()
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
        is_generation_batch = method == "POST" and _GENERATION_BATCH_PATH.fullmatch(path)
        batch_size_error = {
            "accepted": False,
            "reason": "generation_batch_request_too_large",
            "code": "generation_request_rejected",
            "detail": "Selection exceeds the 64 KiB request limit. Keep your edits and submit fewer scenes or shorter overrides.",
        }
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
                if is_generation_batch:
                    await _send_boundary_error(send, 413, payload=batch_size_error)
                elif method == "POST" and _SCENE_PLANNING_PATH.fullmatch(path):
                    await _send_boundary_error(
                        send,
                        413,
                        payload={
                            "accepted": False,
                            "reason": "scene_planning_request_too_large",
                            "detail": "Planning request exceeded the accepted size limit.",
                        },
                    )
                else:
                    await _send_boundary_error(send, 413)
                return

        if is_generation_batch:
            # Read the complete encoded selection before admission, including chunked bodies.
            body = bytearray()
            while True:
                message = await receive()
                if message["type"] == "http.disconnect":
                    return
                if message["type"] != "http.request":
                    continue
                chunk = message.get("body", b"")
                if len(body) + len(chunk) > body_limit:
                    await _send_boundary_error(send, 413, payload=batch_size_error)
                    return
                body.extend(chunk)
                if not message.get("more_body", False):
                    break
            original_receive = receive
            body_delivered = False

            async def batch_receive() -> dict[str, Any]:
                nonlocal body_delivered
                if not body_delivered:
                    body_delivered = True
                    return {"type": "http.request", "body": bytes(body), "more_body": False}
                return await original_receive()

            receive = batch_receive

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


def _scene_generation_response(
    request: GenerationRequest,
    *,
    operation_key: str,
    request_id: str,
    job_id: str,
    execution_status: str,
    dispatch_status: dict[str, object],
    worker_status: dict[str, object],
    execution_provenance: dict[str, object],
    output_slot_id: str,
    artifact_id: str | None,
) -> dict[str, object]:
    """Build a durable Scene receipt without reconstructing missing legacy snapshots."""
    binding = request.scene_revision_binding
    if binding is None:
        raise RuntimeError("scene generation receipt has no SceneRevision binding")
    effective_scene_snapshot = (
        None
        if request.effective_scene_snapshot_json is None
        else json.loads(request.effective_scene_snapshot_json)
    )
    if effective_scene_snapshot is not None and not isinstance(effective_scene_snapshot, dict):
        raise RuntimeError("scene generation receipt has an invalid accepted snapshot")
    preview_digest = request.scene_preview_digest
    if preview_digest is None and effective_scene_snapshot is not None:
        preview_digest = effective_scene_snapshot.get("snapshot_digest")
    if preview_digest is not None and not isinstance(preview_digest, str):
        raise RuntimeError("scene generation receipt has an invalid accepted preview digest")
    provenance = dict(execution_provenance)
    provenance.pop("preview_digest", None)
    provenance.pop("effective_scene_snapshot", None)
    if preview_digest is not None:
        provenance["preview_digest"] = preview_digest
    if effective_scene_snapshot is not None:
        provenance["effective_scene_snapshot"] = effective_scene_snapshot
    response = {
        "durable_admission": True,
        "project_id": binding.project_id,
        "scene_id": binding.scene_id,
        "scene_revision_id": binding.revision_id,
        "request_id": request_id,
        "job_id": job_id,
        "request_digest": request.digest(),
        "effective_scene_snapshot": effective_scene_snapshot,
        "operation_key": operation_key,
        "status": execution_status,
        "execution_status": execution_status,
        "dispatch_state": dispatch_status.get("dispatch_state", "attention_required"),
        "admission_decision": dispatch_status.get("admission_decision"),
        "dispatch_reason_code": dispatch_status.get("reason_code"),
        "dispatch_reason": dispatch_status.get("reason"),
        "actionable_reason": dispatch_status.get("actionable_reason"),
        "operator_action_required": dispatch_status.get("operator_action_required", False),
        "resource_state": dispatch_status.get("resource_state"),
        "worker_state": worker_status.get("worker_state"),
        "worker_status": worker_status.get("status"),
        "worker_reason_code": worker_status.get("reason_code"),
        "worker_actionable_reason": worker_status.get("actionable_reason"),
        "worker_operator_action_required": worker_status.get("operator_action_required", False),
        "output_slot_id": output_slot_id,
        "artifact_id": artifact_id,
        "compiled_prompt": request.prompt,
        "prompt_override": request.prompt_override,
        "effective_prompt": request.effective_prompt,
        "execution_provenance": provenance,
        "seed": request.seed,
        "width": request.width,
        "height": request.height,
    }
    if preview_digest is not None:
        response["preview_digest"] = preview_digest
    if request.prompt_review_digest is not None:
        if request.scene_prompt_formatter_version is None:
            raise RuntimeError("reviewed Scene receipt has no formatter version")
        response["prompt_review_digest"] = request.prompt_review_digest
        response["prompt_formatter_version"] = request.scene_prompt_formatter_version
        response["prompt_bytes"] = len(request.effective_prompt.encode("utf-8"))
    return response


def _scene_preview_fields(
    scene_profiles: SceneService,
    project_id: str,
    scene_id: str,
    revision_id: str,
) -> dict[str, object]:
    """Return preview provenance without hiding an ineligible saved revision."""
    try:
        snapshot, prompt = scene_profiles.preview(project_id, scene_id, revision_id)
    except SceneConflictError as error:
        return {
            "compiled_prompt": None,
            "preview_digest": None,
            "effective_scene_snapshot": None,
            "preview_error": str(error),
        }
    return {
        "compiled_prompt": prompt,
        "preview_digest": snapshot.snapshot_digest,
        "effective_scene_snapshot": snapshot.to_dict(),
        "preview_error": None,
    }


def _recover_shared_execution_resource(
    store: SQLiteStore,
    service: GenerationService,
    inference_service: InferenceService | None,
) -> dict[str, object]:
    """Recover an occupied shared resource through its durable workload owner."""
    resource = store.resource_snapshot()
    state = "available" if resource is None else str(resource.get("state"))
    workload_kind = (
        "generation"
        if state == "available" or resource is None
        else store.claimed_workload_kind(resource)
    )
    if workload_kind == "inference":
        if inference_service is None:
            return {
                "status": "inference_service_unavailable",
                "resource_state": state,
                "workload_kind": workload_kind,
            }
        result = inference_service.recover(expected_workload_kind="inference")
    elif state == "available" or resource is None:
        result = service.recover(after_host_restart=False)
    else:
        result = service.recover(
            after_host_restart=False,
            expected_workload_kind="generation",
        )
    return {**result, "workload_kind": workload_kind}


def create_app(
    settings: WebSettings,
    *,
    adapter: GenerationAdapter | None = None,
    admission_profile: AdmissionProfile | None = None,
    workload_demand: WorkloadDemand | None = None,
    inference_service: InferenceService | None = None,
) -> FastAPI:
    """Create the secured same-origin application and validate its storage paths."""
    if adapter is None:
        raise ValueError("adapter must be explicitly configured for the web app")
    if (admission_profile is None) != (workload_demand is None):
        raise ValueError("admission profile and workload demand must be supplied together")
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
    if inference_service is not None and (
        inference_service.database_path.resolve() != database.resolve()
        or inference_service.output_directory.resolve() != staging.resolve()
    ):
        raise ValueError(
            "character analysis must use the web database and staging directory"
        )

    store = SQLiteStore(database)
    service = GenerationService(
        database,
        media,
        adapter,
        admission_profile=admission_profile,
        web_owned=True,
    )
    _ = service.execution_identity
    character_profiles = service.character_profiles
    scene_profiles = SceneService(store)
    authenticator = OwnerAuthenticator(store)
    transfer_slots = asyncio.Semaphore(MAX_CONCURRENT_TRANSFERS)
    secure_cookie = public_origin.startswith("https://")

    worker_stop = asyncio.Event()
    worker_wakeup = asyncio.Event()
    claim_control = ExecutionClaimControl()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        previous_tempdir = tempfile.tempdir
        tempfile.tempdir = str(staging)
        worker_task: asyncio.Task[None] | None = None

        def publish_worker_state(
            *,
            status: str,
            worker_state: str,
            dispatch_state: str,
            imports_blocked: bool,
            error_class: str | None = None,
            reason_code: str | None = None,
            actionable_reason: str | None = None,
            operator_action_required: bool = False,
            resource_state: str | None = None,
        ) -> None:
            snapshot: dict[str, object] = {
                "status": status,
                "worker_state": worker_state,
                "dispatch_state": dispatch_state,
                "imports_blocked": imports_blocked,
                "reason_code": reason_code,
                "actionable_reason": actionable_reason,
                "operator_action_required": operator_action_required,
                "resource_state": resource_state,
            }
            if error_class is not None:
                snapshot["error_class"] = error_class
            app.state.reconciliation = snapshot

        async def wait_for_retry() -> None:
            try:
                await asyncio.wait_for(
                    worker_stop.wait(), timeout=WEB_WORKER_RESCAN_SECONDS
                )
            except TimeoutError:
                pass

        async def wait_for_queue_change() -> None:
            try:
                await asyncio.wait_for(
                    worker_wakeup.wait(), timeout=WEB_WORKER_RESCAN_SECONDS
                )
            except TimeoutError:
                pass
            worker_wakeup.clear()

        def recover_shared_resource() -> dict[str, object]:
            return _recover_shared_execution_resource(
                store, service, inference_service
            )

        async def dispatch_worker() -> None:
            cancelled = False
            try:
                while not worker_stop.is_set():
                    publish_worker_state(
                        status="recovering",
                        worker_state="recovering",
                        dispatch_state="waiting",
                        imports_blocked=True,
                    )
                    try:
                        recovery = await run_in_threadpool(
                            recover_shared_resource
                        )
                    except Exception as error:
                        LOGGER.warning(
                            "web worker recovery failed (%s)",
                            type(error).__name__,
                        )
                        publish_worker_state(
                            status="attention_required",
                            worker_state="attention_required",
                            dispatch_state="attention_required",
                            imports_blocked=True,
                            error_class=type(error).__name__,
                            reason_code="recovery_failed",
                            actionable_reason="Inspect the execution journal and resolve recovery before restarting the worker.",
                            operator_action_required=True,
                        )
                        await worker_stop.wait()
                        return

                    recovery_status = recovery.get("status")
                    if recovery_status == "resource_busy":
                        publish_worker_state(
                            status="resource_busy",
                            worker_state="recovering",
                            dispatch_state="waiting",
                            imports_blocked=True,
                        )
                        await wait_for_retry()
                        continue
                    if recovery_status not in {"complete", "recovered", "canceled"}:
                        resource_state = recovery.get("resource_state")
                        quarantined = resource_state == "quarantined"
                        publish_worker_state(
                            status="attention_required",
                            worker_state="attention_required",
                            dispatch_state="attention_required",
                            imports_blocked=True,
                            reason_code=(
                                "resource_quarantined"
                                if quarantined
                                else "recovery_operator_action_required"
                            ),
                            actionable_reason=(
                                "Resolve the quarantined execution and reconcile its journal before restarting the worker."
                                if quarantined
                                else "inspect the durable attempt and reconcile its journal before restarting the worker."
                            ),
                            operator_action_required=True,
                            resource_state=(
                                None if resource_state is None else str(resource_state)
                            ),
                        )
                        await worker_stop.wait()
                        return

                    try:
                        reconciliation = await run_in_threadpool(service.reconcile)
                    except Exception as error:
                        LOGGER.warning(
                            "web worker publication reconciliation failed (%s)",
                            type(error).__name__,
                        )
                        publish_worker_state(
                            status="attention_required",
                            worker_state="attention_required",
                            dispatch_state="attention_required",
                            imports_blocked=True,
                            error_class=type(error).__name__,
                            reason_code="reconciliation_failed",
                            actionable_reason="Inspect and reconcile the publication journal before restarting the worker.",
                            operator_action_required=True,
                        )
                        await worker_stop.wait()
                        return
                    if reconciliation.get("status") != "complete":
                        publish_worker_state(
                            status="attention_required",
                            worker_state="attention_required",
                            dispatch_state="attention_required",
                            imports_blocked=True,
                            reason_code="reconciliation_incomplete",
                            actionable_reason="Complete publication reconciliation before restarting the worker.",
                            operator_action_required=True,
                        )
                        await worker_stop.wait()
                        return

                    publish_worker_state(
                        status="complete",
                        worker_state="ready",
                        dispatch_state="waiting",
                        imports_blocked=False,
                    )
                    inference_first = False
                    while not worker_stop.is_set():
                        worker_wakeup.clear()
                        try:
                            workloads = (
                                [("inference", inference_service), ("generation", service)]
                                if inference_first and inference_service is not None
                                else [("generation", service), ("inference", inference_service)]
                                if inference_service is not None
                                else [("generation", service)]
                            )
                            inference_first = not inference_first
                            result: dict[str, object] | None = None
                            result_kind: str | None = None
                            for workload_kind, worker_service in workloads:
                                if worker_service is None:
                                    continue
                                if workload_kind == "inference":
                                    workload_result = await run_in_threadpool(
                                        worker_service.work,
                                        limit=1,
                                        claim_control=claim_control,
                                    )
                                else:
                                    workload_result = await run_in_threadpool(
                                        worker_service.work_web_queue,
                                        workload_demand=workload_demand,
                                        claim_control=claim_control,
                                    )
                                if workload_result.get("status") == "idle":
                                    continue
                                if (
                                    workload_kind == "inference"
                                    and workload_result.get("status") == "request_failed"
                                ):
                                    LOGGER.info(
                                        "isolated inference request failed before launch"
                                    )
                                    continue
                                result = workload_result
                                result_kind = workload_kind
                                break
                            if result is None:
                                publish_worker_state(
                                    status="complete",
                                    worker_state="ready",
                                    dispatch_state="waiting",
                                    imports_blocked=False,
                                )
                                await wait_for_queue_change()
                                continue
                        except Exception as error:
                            LOGGER.warning(
                                "web %s dispatch failed (%s)",
                                result_kind or "workload",
                                type(error).__name__,
                            )
                            publish_worker_state(
                                status="attention_required",
                                worker_state="attention_required",
                                dispatch_state="attention_required",
                                imports_blocked=False,
                                error_class=type(error).__name__,
                                reason_code="dispatch_failed",
                                actionable_reason="Inspect the failed dispatch claim and reconcile it before restarting the worker.",
                                operator_action_required=True,
                            )
                            await worker_stop.wait()
                            return

                        result_status = result.get("status")
                        if result_status == "idle":
                            publish_worker_state(
                                status="complete",
                                worker_state="ready",
                                dispatch_state="waiting",
                                imports_blocked=False,
                            )
                            await wait_for_queue_change()
                            continue
                        if result_status == "complete":
                            publish_worker_state(
                                status="complete",
                                worker_state="ready",
                                dispatch_state="active",
                                imports_blocked=False,
                            )
                            continue
                        if result_status == "resource_busy":
                            publish_worker_state(
                                status="resource_busy",
                                worker_state="recovering",
                                dispatch_state="waiting",
                                imports_blocked=True,
                                reason_code="resource_busy",
                                actionable_reason="Wait for the active execution to release the shared resource.",
                                resource_state=(
                                    None
                                    if result.get("resource_state") is None
                                    else str(result.get("resource_state"))
                                ),
                            )
                            await wait_for_retry()
                            break

                        resource_state = result.get("resource_state")
                        quarantined = resource_state == "quarantined"
                        publish_worker_state(
                            status="attention_required",
                            worker_state="attention_required",
                            dispatch_state="attention_required",
                            imports_blocked=quarantined,
                            reason_code=(
                                "resource_quarantined"
                                if quarantined
                                else "dispatch_attention_required"
                            ),
                            actionable_reason=(
                                "Resolve the quarantined execution and reconcile its journal before restarting the worker."
                                if quarantined
                                else "Inspect the dispatch result and reconcile the execution journal before restarting the worker."
                            ),
                            operator_action_required=True,
                            resource_state=(
                                None if resource_state is None else str(resource_state)
                            ),
                        )
                        await worker_stop.wait()
                        return
            except asyncio.CancelledError:
                cancelled = True
                raise
            finally:
                if worker_stop.is_set():
                    shutdown_state = (
                        "unresolved"
                        if cancelled or claim_control.has_unsettled_claim
                        else "settled"
                    )
                    current = dict(getattr(app.state, "reconciliation", {}))
                    current.update(
                        worker_state=shutdown_state,
                        shutdown_state=shutdown_state,
                    )
                    app.state.reconciliation = current

        try:
            if store.owner_credential() is None:
                raise RuntimeError(
                    "set the owner password with media-generation web-password"
                )
            worker_stop.clear()
            worker_wakeup.clear()
            app.state.reconciliation = {
                "status": "recovering",
                "worker_state": "recovering",
                "dispatch_state": "waiting",
                "imports_blocked": True,
                "shutdown_state": "running",
            }
            worker_task = asyncio.create_task(
                dispatch_worker(), name="media-generation-web-worker"
            )
            app.state.web_worker_task = worker_task
            yield
        finally:
            if worker_task is not None:
                worker_stop.set()
                worker_wakeup.set()
                claim_control.request_stop()
                loop = asyncio.get_running_loop()
                deadline = loop.time() + WEB_SHUTDOWN_SETTLEMENT_SECONDS
                unresolved = False
                app.state.reconciliation = {
                    **dict(getattr(app.state, "reconciliation", {})),
                    "worker_state": "stopping",
                    "shutdown_state": "observing",
                }

                remaining = max(0.0, deadline - loop.time())
                claim_observation = asyncio.create_task(
                    run_in_threadpool(claim_control.stop_claims, timeout=remaining)
                )
                try:
                    lock_observed, active_claim = await asyncio.wait_for(
                        asyncio.shield(claim_observation), timeout=remaining
                    )
                except TimeoutError:
                    lock_observed, active_claim = False, None
                    unresolved = True

                remaining = max(0.0, deadline - loop.time())
                if lock_observed and active_claim is not None and remaining > 0:
                    cancel_service = (
                        inference_service
                        if isinstance(active_claim, InferenceExecutionClaim)
                        else service
                    )
                    if cancel_service is None:
                        unresolved = True
                    else:
                        cancel_task = asyncio.create_task(
                            run_in_threadpool(
                                cancel_service.cancel_claim, active_claim
                            )
                        )
                        try:
                            await asyncio.wait_for(
                                asyncio.shield(cancel_task),
                                timeout=min(WEB_CANCEL_OBSERVATION_SECONDS, remaining),
                            )
                        except TimeoutError:
                            unresolved = True
                        except Exception as error:
                            LOGGER.warning(
                                "web worker cancellation request failed (%s)",
                                type(error).__name__,
                            )
                            unresolved = True

                remaining = max(0.0, deadline - loop.time())
                if remaining > 0:
                    try:
                        await asyncio.wait_for(
                            asyncio.shield(worker_task), timeout=remaining
                        )
                    except TimeoutError:
                        unresolved = True
                    except Exception as error:
                        LOGGER.warning(
                            "web worker exited unexpectedly (%s)",
                            type(error).__name__,
                        )
                        unresolved = True
                else:
                    unresolved = True

                current = dict(getattr(app.state, "reconciliation", {}))
                current.update(
                    worker_state="unresolved" if unresolved else "settled",
                    shutdown_state="unresolved" if unresolved else "settled",
                )
                app.state.reconciliation = current
            tempfile.tempdir = previous_tempdir

    app = FastAPI(
        title="Media Generation Local Studio",
        version="1.0.0",
        docs_url=None,
        redoc_url=None,
        openapi_url=None,
        lifespan=lifespan,
    )
    app.state.inference_service = inference_service
    app.state.service = service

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

    @app.exception_handler(SceneNotFoundError)
    async def scene_not_found(
        _request: Request, error: SceneNotFoundError
    ) -> JSONResponse:
        return JSONResponse(status_code=404, content={"detail": str(error)})

    @app.exception_handler(SceneConflictError)
    async def scene_conflict(
        _request: Request, error: SceneConflictError
    ) -> JSONResponse:
        return JSONResponse(status_code=409, content={"detail": str(error)})

    @app.exception_handler(IdempotencyConflictError)
    async def operation_conflict(
        _request: Request, _error: IdempotencyConflictError
    ) -> JSONResponse:
        return JSONResponse(
            status_code=409,
            content={"detail": "operation key conflicts with stored request content"},
        )

    app.state.service = service
    app.state.authenticator = authenticator
    app.state.scene_profiles = scene_profiles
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
        if (
            request.method == "POST"
            and _SCENE_GENERATION_INPUT_PATH.fullmatch(request.url.path)
        ):
            return JSONResponse(
                {"detail": "scene generation request is invalid"},
                status_code=422,
            )
        if (
            request.method == "POST"
            and _GENERATION_BATCH_PATH.fullmatch(request.url.path)
            and any(
                tuple(item.get("loc", ()))[:1] == ("body",)
                for item in error.errors()
            )
        ):
            return JSONResponse(
                {
                    "detail": {
                        "code": "generation_request_rejected",
                        "message": "generation selection was rejected",
                    }
                },
                status_code=422,
            )
        if request.url.path == "/api/auth/login":
            return JSONResponse(
                {"detail": "invalid login request"},
                status_code=422,
            )
        if request.method == "POST" and (
            _SCENE_PLANNING_PATH.fullmatch(request.url.path)
            or _SCENE_ACCEPTANCE_PATH.fullmatch(request.url.path)
        ):
            if (
                _SCENE_PLANNING_PATH.fullmatch(request.url.path)
                or _SCENE_ACCEPTANCE_PATH.fullmatch(request.url.path)
            ) and any(
                isinstance(
                    (item.get("ctx") or {}).get("error"),
                    _NonFiniteScenePlanningValueError,
                )
                for item in error.errors()
            ):
                return JSONResponse(
                    {"detail": "scene planning input contains non-finite numbers"},
                    status_code=422,
                )
            # FastAPI normally includes the rejected input, which cannot be encoded here.
            if any(
                item.get("type") == "string_unicode"
                or isinstance(item.get("ctx", {}).get("error"), UnicodeEncodeError)
                for item in error.errors()
            ):
                return JSONResponse({"detail": "invalid scene planning text"}, status_code=422)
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

    def scene_worker_status() -> dict[str, object]:
        """Project only the worker's safe operational status fields."""
        value = getattr(app.state, "reconciliation", {})
        snapshot = value if isinstance(value, dict) else {}
        return {
            key: snapshot.get(key)
            for key in (
                "status",
                "worker_state",
                "dispatch_state",
                "imports_blocked",
                "reason_code",
                "actionable_reason",
                "operator_action_required",
                "resource_state",
                "failure_class",
                "shutdown_state",
            )
        }

    def scene_generation_dispatch_projection(
        execution_status: str, dispatch_status: dict[str, object]
    ) -> tuple[str, dict[str, object]]:
        """Shape dispatch details for the receipt's execution state."""
        admission_decision = dispatch_status.get("admission_decision")
        if execution_status == "queued":
            return execution_status, dispatch_status
        if execution_status == "running":
            return execution_status, dispatch_status
        if execution_status in {"succeeded", "failed", "canceled"}:
            return execution_status, {
                "dispatch_state": "terminal",
                "admission_decision": admission_decision,
                "reason_code": None,
                "reason": None,
                "actionable_reason": None,
                "operator_action_required": False,
            }
        if execution_status == "ambiguous":
            return execution_status, {
                "dispatch_state": "attention_required",
                "admission_decision": admission_decision,
                "reason_code": "execution_ambiguous",
                "reason": "Reconcile the ambiguous execution journal before continuing this operation.",
                "actionable_reason": "Reconcile the ambiguous execution journal before continuing this operation.",
                "operator_action_required": True,
            }
        if execution_status == "blocked":
            return execution_status, {
                "dispatch_state": "blocked",
                "admission_decision": admission_decision,
                "reason_code": "admission_blocked",
                "reason": "Resolve the saved workload admission before dispatching this request.",
                "actionable_reason": "Resolve the saved workload admission before dispatching this request.",
                "operator_action_required": False,
            }
        return execution_status, {
            "dispatch_state": "attention_required",
            "admission_decision": admission_decision,
            "reason_code": "execution_state_unknown",
            "reason": "Inspect and reconcile the execution journal before continuing this operation.",
            "actionable_reason": "Inspect and reconcile the execution journal before continuing this operation.",
            "operator_action_required": True,
        }

    def scene_generation_dispatch_status(
        job_id: str, execution_status: str
    ) -> tuple[str, dict[str, object]]:
        """Read the dispatch snapshot used to describe this generation."""
        snapshot_status, dispatch_status = service.web_dispatch_snapshot(
            job_id, workload_demand
        )
        projected_status, projected_dispatch = scene_generation_dispatch_projection(
            snapshot_status or execution_status, dispatch_status
        )
        observation = dispatch_status.get("_receipt_observation")
        if isinstance(observation, dict):
            projected_dispatch = {
                **projected_dispatch,
                "_receipt_observation": observation,
            }
        return projected_status, projected_dispatch

    def generation_receipt_unreconciled() -> HTTPException:
        return HTTPException(
            status_code=503,
            detail={
                "code": "generation_receipt_unreconciled",
                "message": "generation receipt could not be reconciled",
            },
        )

    def scene_generation_provenance(job_id: str) -> dict[str, object]:
        """Translate known journal failures without exposing stored diagnostics."""
        try:
            return service.get_scene_generation_provenance(job_id)
        except BackendEvidenceError as error:
            raise generation_receipt_unreconciled() from error

    def scene_generation_receipt(
        request: GenerationRequest,
        *,
        operation_key: str,
        request_id: str,
        job_id: str,
        dispatch_execution_status: str,
        dispatch_status: dict[str, object],
        worker_status: dict[str, object],
        execution_provenance: dict[str, object],
    ) -> dict[str, object]:
        """Return a receipt whose attempt provenance matches the durable controls."""
        try:
            controls = service.web_job_controls(job_id)
        except BackendEvidenceError as error:
            raise generation_receipt_unreconciled() from error
        execution_status = str(controls["execution_status"])

        observed = dispatch_status.get("_receipt_observation")
        observed_matches = isinstance(observed, dict) and (
            dispatch_execution_status == execution_status
            and observed.get("execution_status") == execution_status
            and observed.get("attempt_id") == controls["attempt_id"]
            and observed.get("admission_decision") == controls["admission_decision"]
            and observed.get("resource_state") == controls["resource_state"]
        )
        public_dispatch = {
            key: value for key, value in dispatch_status.items()
            if key != "_receipt_observation"
        }
        if (
            execution_status in {"queued", "running"}
            and not isinstance(observed, dict)
            and public_dispatch.get("dispatch_state") == "attention_required"
        ):
            public_dispatch["admission_decision"] = controls["admission_decision"]
            public_dispatch["resource_state"] = controls["resource_state"]
        elif execution_status == "running":
            public_dispatch = {
                "dispatch_state": "active",
                "admission_decision": controls["admission_decision"],
                "resource_state": controls["resource_state"],
                "reason_code": None,
                "reason": None,
                "actionable_reason": None,
                "operator_action_required": False,
            }
        elif execution_status in {"succeeded", "failed", "canceled"}:
            public_dispatch = {
                "dispatch_state": "terminal",
                "admission_decision": controls["admission_decision"],
                "resource_state": controls["resource_state"],
                "reason_code": None,
                "reason": None,
                "actionable_reason": None,
                "operator_action_required": False,
            }
        elif observed_matches:
            public_dispatch["admission_decision"] = controls["admission_decision"]
            public_dispatch["resource_state"] = controls["resource_state"]
        elif not isinstance(observed, dict) and public_dispatch.get("dispatch_state") == "attention_required":
            public_dispatch["admission_decision"] = controls["admission_decision"]
            public_dispatch["resource_state"] = controls["resource_state"]
        else:
            public_dispatch = {
                "dispatch_state": "attention_required",
                "admission_decision": controls["admission_decision"],
                "resource_state": controls["resource_state"],
                "reason_code": "execution_snapshot_changed",
                "reason": "The execution changed while its receipt was being read.",
                "actionable_reason": "Refresh the receipt before acting on this generation.",
                "operator_action_required": False,
            }
        execution_status, receipt_dispatch_status = scene_generation_dispatch_projection(
            execution_status, public_dispatch
        )

        def provenance_matches_attempt() -> bool:
            attempts = execution_provenance.get("attempts")
            if not isinstance(attempts, list) or not attempts or not isinstance(attempts[-1], dict):
                return controls["attempt_id"] is None and controls["attempt_status"] is None
            current_attempt = attempts[-1]
            return (
                current_attempt.get("attempt_id") == controls["attempt_id"]
                and current_attempt.get("status") == controls["attempt_status"]
            )

        if not provenance_matches_attempt():
            execution_provenance = scene_generation_provenance(job_id)
            if not provenance_matches_attempt():
                raise generation_receipt_unreconciled()
        artifact_id = controls["artifact_id"]
        if execution_status == "succeeded":
            if not isinstance(artifact_id, str) or not artifact_id:
                raise HTTPException(
                    status_code=503,
                    detail={"code": "generation_receipt_unreconciled", "message": "generation receipt is not reconciled"},
                )
            output = execution_provenance.get("output")
            output_artifact_id = (
                output.get("artifact_id") if isinstance(output, dict) else None
            )
            if output_artifact_id != artifact_id:
                execution_provenance = scene_generation_provenance(job_id)
                output = execution_provenance.get("output")
                output_artifact_id = (
                    output.get("artifact_id") if isinstance(output, dict) else None
                )
                if output_artifact_id != artifact_id:
                    raise HTTPException(
                        status_code=503,
                        detail={"code": "generation_receipt_unreconciled", "message": "generation receipt is not reconciled"},
                    )
        cancellation_pending = (
            execution_status == "canceled"
            and controls["cancellation_state"] == "requested"
            and controls["resource_state"] == "claimed"
        )
        if execution_status in {"succeeded", "failed", "canceled"} and not controls["settled"] and not cancellation_pending:
            receipt_dispatch_status = {
                **receipt_dispatch_status,
                "dispatch_state": "attention_required",
                "reason_code": "execution_settlement_pending",
                "reason": "Execution and resource settlement have not been confirmed.",
                "actionable_reason": "Wait for reconciliation before treating this operation as complete.",
                "operator_action_required": True,
            }
        response = _scene_generation_response(
            request,
            operation_key=operation_key,
            request_id=request_id,
            job_id=controls["job_id"],
            execution_status=execution_status,
            dispatch_status=receipt_dispatch_status,
            worker_status=worker_status,
            execution_provenance=execution_provenance,
            output_slot_id=controls["output_slot_id"],
            artifact_id=artifact_id,
        )

        response.update({
            name: controls[name]
            for name in (
                "priority", "attempt_count", "max_attempts", "attempt_id",
                "can_retry", "can_cancel", "can_prioritize", "control_reason",
                "cancellation_state", "settled", "failure",
                "resource_state", "failure_class",
            )
        })
        return response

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

    @app.get("/api/projects/{project_id}/character-analysis/capability")
    def character_analysis_capability(
        project_id: str,
        _: dict[str, object] = Depends(current_session),
    ) -> dict[str, object]:
        if inference_service is None:
            return {
                "enabled": False,
                "response_contract": CHARACTER_ANALYSIS_CONTRACT_ID,
            }
        artifacts = [
            artifact
            for artifact in service.project_reference_artifacts(project_id)
            if isinstance(artifact, ImportedArtifact)
        ]
        if not artifacts:
            return {
                "enabled": False,
                "response_contract": CHARACTER_ANALYSIS_CONTRACT_ID,
            }
        artifact = min(artifacts, key=lambda item: item.artifact_id)
        try:
            snapshot = service.get_project_reference_image(
                project_id, artifact.artifact_id
            )
            context = inference_service.character_analysis_context(
                Path(artifact.path), snapshot.sha256
            )
        except (
            _PreflightBlocked,
            OSError,
            ValueError,
            TypeError,
            PublicationError,
            CharacterMediaIntegrityError,
        ):
            return {
                "enabled": False,
                "response_contract": CHARACTER_ANALYSIS_CONTRACT_ID,
            }
        return {
            "enabled": context.get("admission_ready") is True,
            "response_contract": CHARACTER_ANALYSIS_CONTRACT_ID,
        }

    @app.post("/api/projects/{project_id}/character-analysis")
    def start_character_analysis(
        project_id: str,
        body: _CharacterAnalysisStartBody,
        operation_key: str = Header(
            alias="Idempotency-Key", min_length=1, max_length=200
        ),
        _: dict[str, object] = Depends(mutation_session),
    ) -> Response:
        if inference_service is None:
            raise HTTPException(status_code=503, detail="character analysis is not configured")
        if (body.character_id is None) != (
            body.expected_current_revision_id is None
        ):
            raise HTTPException(status_code=422, detail="analysis target is invalid")
        if body.character_id is not None:
            character = character_profiles.get_character(
                project_id, body.character_id
            )
            if character.current_revision_id != body.expected_current_revision_id:
                return JSONResponse(
                    status_code=409,
                    content={
                        "accepted": False,
                        "detail": "character revision changed; refresh before analysis",
                    },
                )
        artifacts = {
            artifact.artifact_id: artifact
            for artifact in service.project_reference_artifacts(project_id)
            if isinstance(artifact, ImportedArtifact)
        }
        verified_references: list[dict[str, object]] = []
        for reference in body.references:
            artifact = artifacts.get(reference.artifact_id)
            if artifact is None:
                return JSONResponse(
                    status_code=404,
                    content={"accepted": False, "detail": "project reference not found"},
                )
            try:
                snapshot = service.get_project_reference_image(
                    project_id, reference.artifact_id
                )
            except (OSError, PublicationError, CharacterMediaIntegrityError) as error:
                raise HTTPException(
                    status_code=503,
                    detail="stored reference could not be verified",
                ) from error
            if (
                snapshot.sha256 != reference.sha256
                or snapshot.sha256 != artifact.sha256
            ):
                return JSONResponse(
                    status_code=409,
                    content={
                        "accepted": False,
                        "detail": "project reference content changed; refresh before analysis",
                    },
                )
            verified_references.append(
                {
                    "artifact_id": artifact.artifact_id,
                    "content_sha256": snapshot.sha256,
                    "image_path": artifact.path,
                }
            )
        try:
            result = inference_service.start_character_analysis(
                operation_key,
                session_id=body.session_id,
                project_id=project_id,
                character_id=body.character_id,
                expected_current_revision_id=body.expected_current_revision_id,
                references=verified_references,
            )
        except (OSError, ValueError, TypeError) as error:
            raise HTTPException(
                status_code=409, detail="analysis start intent could not be validated"
            ) from error
        status = result.get("status")
        if status == "conflict":
            return JSONResponse(
                status_code=409,
                content={
                    "status": status,
                    "accepted": False,
                    "detail": "analysis start key is already bound to a different operation",
                },
            )
        if status == "preflight_blocked":
            return JSONResponse(
                status_code=409,
                content={
                    "status": status,
                    "accepted": False,
                    "reason": result.get("reason"),
                },
            )
        if result.get("new_job_ids"):
            worker_wakeup.set()
        return JSONResponse(
            status_code=202 if status in {"queued", "partial"} else 200,
            content=result,
        )

    @app.get(
        "/api/projects/{project_id}/character-analysis/sessions/{session_id}"
    )
    def get_character_analysis_session(
        project_id: str,
        session_id: str,
        operation_key: str | None = None,
        _: dict[str, object] = Depends(current_session),
    ) -> dict[str, object]:
        if inference_service is None:
            raise HTTPException(status_code=503, detail="character analysis is not configured")
        service.get_project(project_id)
        intent = (
            None
            if operation_key is None
            else inference_service.character_analysis_intent(
                session_id, project_id, operation_key
            )
        )
        if intent is None:
            return inference_service.character_analysis_session(
                session_id,
                project_id,
                operation_key=operation_key,
            )

        target_is_current = True
        character_id = intent.get("character_id")
        if isinstance(character_id, str):
            try:
                character = character_profiles.get_character(project_id, character_id)
            except CharacterNotFoundError:
                target_is_current = False
            else:
                target_is_current = (
                    character.current_revision_id
                    == intent.get("expected_current_revision_id")
                )

        artifacts = {
            artifact.artifact_id: artifact
            for artifact in service.project_reference_artifacts(project_id)
            if isinstance(artifact, ImportedArtifact)
        }
        current_references: dict[str, str] = {}
        context_path: Path | None = None
        reference_intents = intent.get("references")
        if not isinstance(reference_intents, list):
            raise HTTPException(status_code=503, detail="stored analysis intent is invalid")
        for reference in reference_intents:
            if not isinstance(reference, Mapping):
                raise HTTPException(status_code=503, detail="stored analysis intent is invalid")
            artifact_id = str(reference["artifact_id"])
            artifact = artifacts.get(artifact_id)
            if artifact is None:
                current_references.clear()
                context_path = None
                break
            try:
                snapshot = service.get_project_reference_image(project_id, artifact_id)
            except (
                OSError,
                PublicationError,
                CharacterMediaIntegrityError,
            ):
                current_references.clear()
                context_path = None
                break
            current_references[artifact_id] = snapshot.sha256
            if context_path is None:
                context_path = Path(artifact.path)

        configuration_sha256: str | None = None
        if context_path is not None:
            try:
                context = inference_service.character_analysis_result_context(
                    context_path
                )
                configuration_sha256 = str(context["configuration_sha256"])
            except (_PreflightBlocked, OSError, ValueError, TypeError):
                current_references.clear()
                configuration_sha256 = None
        return inference_service.character_analysis_session(
            session_id,
            project_id,
            configuration_sha256,
            operation_key=operation_key,
            current_references=current_references,
            target_is_current=target_is_current,
        )

    @app.post(
        "/api/projects/{project_id}/character-analysis/jobs/{job_id}/cancel"
    )
    def cancel_character_analysis(
        project_id: str,
        job_id: str,
        _: dict[str, object] = Depends(mutation_session),
    ) -> dict[str, object]:
        if inference_service is None:
            raise HTTPException(status_code=503, detail="character analysis is not configured")
        record = store.get_character_analysis_request(job_id)
        marker = record.get("marker") if isinstance(record, Mapping) else None
        if not isinstance(marker, Mapping) or marker.get("project_id") != project_id:
            raise HTTPException(status_code=404, detail="analysis job not found")
        result = inference_service.cancel(job_id)
        worker_wakeup.set()
        return result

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

    @app.get("/api/projects/{project_id}/scenes")
    def list_scenes(
        project_id: str,
        _: dict[str, object] = Depends(current_session),
    ) -> list[dict[str, object]]:
        result: list[dict[str, object]] = []
        for scene in scene_profiles.list_scenes(project_id):
            revision = scene_profiles.get_revision(
                project_id, scene.scene_id, scene.current_revision_id
            )
            result.append(
                {
                    "scene": scene.to_dict(),
                    "revision": revision.to_dict(),
                    **_scene_preview_fields(
                        scene_profiles, project_id, scene.scene_id, revision.revision_id
                    ),
                }
            )
        return result

    def require_scene_planning_operation_key(operation_key: str) -> str:
        try:
            return _validate_scene_planning_operation_key(operation_key)
        except ValueError as error:
            raise HTTPException(
                status_code=422, detail="scene planning operation key is invalid"
            ) from error

    def load_scene_planning_operation(
        project_id: str, character_id: str, operation_key: str
    ) -> tuple[dict[str, object], dict[str, object]] | None:
        operation_key = require_scene_planning_operation_key(operation_key)
        if inference_service is None:
            raise HTTPException(status_code=503, detail="scene planning is not configured")
        operation = inference_service.scene_planning_operation(operation_key)
        if operation is None:
            return None
        marker = operation.get("marker")
        if (
            not isinstance(marker, Mapping)
            or marker.get("project_id") != project_id
            or marker.get("character_id") != character_id
        ):
            return None
        try:
            character_profiles.get_character(project_id, character_id)
            revision = character_profiles.get_revision(
                project_id,
                character_id,
                str(marker["character_revision_id"]),
            )
        except (CharacterNotFoundError, RecordNotFoundError):
            return None
        if revision.snapshot_digest != marker.get("character_revision_digest"):
            raise HTTPException(
                status_code=409,
                detail="pinned character revision no longer matches the planning operation",
            )
        return operation, dict(marker)

    def scene_planning_operation_for_client(
        operation: Mapping[str, object], marker: Mapping[str, object]
    ) -> dict[str, object]:
        """Return a client receipt without persisted creator edit values."""
        result = dict(operation)
        operation_marker = result.get("marker")
        if isinstance(operation_marker, Mapping):
            client_marker = dict(operation_marker)
            client_marker.pop("creator_edits", None)
            result["marker"] = client_marker
        response = result.get("response")
        if not isinstance(response, Mapping) or response.get("status") != "refinement":
            return result
        try:
            changes = response.get("changes")
            if not isinstance(changes, Mapping):
                raise ValueError("refinement changes are not an object")
            allowed_fields = marker.get("allowed_fields")
            if not isinstance(allowed_fields, list):
                raise ValueError("refinement allowlist is unavailable")
            validate_scene_planning_refinement_fields(changes, allowed_fields)
        except (TypeError, ValueError):
            result.update(
                status="failed",
                response=None,
                retry_eligible=False,
                reason="scene_planning_refinement_not_authorized",
            )
        return result

    @app.post(
        "/api/projects/{project_id}/characters/{character_id}/scene-planning",
        status_code=202,
    )
    def start_scene_planning(
        project_id: str,
        character_id: str,
        body: _ScenePlanningStartBody,
        operation_key: str = Header(
            alias="Idempotency-Key", min_length=1, max_length=200
        ),
        _: dict[str, object] = Depends(mutation_session),
    ) -> Response:
        operation_key = require_scene_planning_operation_key(operation_key)
        if inference_service is None:
            raise HTTPException(status_code=503, detail="scene planning is not configured")
        turns = tuple(turn.model_dump(exclude_none=True) for turn in body.turns)
        if body.active_proposal is None:
            if (
                body.proposal_source_operation_key is not None
                or body.proposal_index is not None
                or body.allowed_fields
            ):
                raise HTTPException(status_code=422, detail="scene refinement target is incomplete")
        elif body.proposal_source_operation_key is None or body.proposal_index is None:
            raise HTTPException(status_code=422, detail="scene refinement requires a proposal target")
        if len(set(body.allowed_fields)) != len(body.allowed_fields):
            raise HTTPException(status_code=422, detail="scene refinement fields must be unique")
        # Resolve durable idempotency before validating mutable conversation history.
        existing = load_scene_planning_operation(
            project_id, character_id, operation_key
        )
        if existing is not None:
            operation, marker = existing
            if (
                marker.get("character_revision_id") != body.character_revision_id
                or marker.get("mode") != body.mode
            ):
                return JSONResponse(
                    status_code=409,
                    content={
                        "accepted": False,
                        "detail": "planning operation key is already bound to different input",
                    },
                )
            revision = character_profiles.get_revision(
                project_id, character_id, body.character_revision_id
            )
            expected_intent = scene_planning_intent_sha256(
                mode=body.mode,
                character_revision_id=body.character_revision_id,
                character_revision_digest=revision.snapshot_digest,
                original_brief=body.original_brief,
                turns=turns,
                active_proposal=body.active_proposal,
                creator_edits=body.creator_edits,
                proposal_source_operation_key=body.proposal_source_operation_key,
                proposal_index=body.proposal_index,
                allowed_fields=body.allowed_fields,
            )
            if (
                marker.get("character_revision_id") != body.character_revision_id
                or marker.get("character_revision_digest") != revision.snapshot_digest
                or marker.get("mode") != body.mode
                or marker.get("intent_sha256") != expected_intent
            ):
                return JSONResponse(
                    status_code=409,
                    content={
                        "accepted": False,
                        "detail": "planning operation key is already bound to different input",
                    },
                )
            return JSONResponse(
                status_code=200,
                content={
                    "accepted": True,
                    "replayed": True,
                    "operation": scene_planning_operation_for_client(operation, marker),
                },
            )

        try:
            character = character_profiles.get_character(project_id, character_id)
            revision = character_profiles.get_revision(
                project_id, character_id, body.character_revision_id
            )
        except (CharacterNotFoundError, RecordNotFoundError) as error:
            raise HTTPException(status_code=404, detail="project character not found") from error
        if character.current_revision_id != body.character_revision_id:
            return JSONResponse(
                status_code=409,
                content={
                    "accepted": False,
                    "reason": "scene_planning_character_revision_stale",
                    "detail": "character revision changed; refresh before planning",
                },
            )
        if not inference_service.has_scene_planning_text_binding:
            raise HTTPException(status_code=503, detail="scene planning is not configured")
        # Browsers resolve these path segments before reaching the operation routes.
        # Check only new starts so older keys can still replay their receipts above.
        if operation_key in {".", ".."}:
            raise HTTPException(status_code=422, detail="scene planning operation key invalid")
        if body.active_proposal is not None:
            try:
                validate_scene_planning_refinement_history(
                    turns=turns,
                    active_proposal=body.active_proposal,
                    proposal_source_operation_key=(
                        body.proposal_source_operation_key or ""
                    ),
                    proposal_index=body.proposal_index or 0,
                    character_revision_id=body.character_revision_id,
                    character_revision_digest=revision.snapshot_digest,
                    load_operation=lambda key: load_scene_planning_operation(
                        project_id, character_id, key
                    ),
                )
            except ScenePlanningHistoryPendingError:
                return JSONResponse(
                    status_code=409,
                    content={
                        "reason": "scene_planning_history_unavailable",
                        "detail": "Planning history is not yet available; reconcile before retrying.",
                    },
                )
            except ValueError:
                return JSONResponse(
                    status_code=409,
                    content={
                        "accepted": False,
                        "reason": "scene_planning_history_rejected",
                        "detail": "Planning history was rejected before enqueue.",
                    },
                )
        intent_sha256 = scene_planning_intent_sha256(
            mode=body.mode,
            character_revision_id=revision.revision_id,
            character_revision_digest=revision.snapshot_digest,
            original_brief=body.original_brief,
            turns=turns,
            active_proposal=body.active_proposal,
            creator_edits=body.creator_edits,
            proposal_source_operation_key=body.proposal_source_operation_key,
            proposal_index=body.proposal_index,
            allowed_fields=body.allowed_fields,
        )
        character_context = {
            "character_id": character_id,
            "character_name": character.name,
            "character_revision_id": revision.revision_id,
            "character_revision_digest": revision.snapshot_digest,
            "attributes": [
                {"key": item.key, "value": item.value, "locked": item.locked}
                for item in revision.attributes
            ],
            "references": [
                {"label": item.label, "role": item.role}
                for item in revision.references
            ],
        }
        try:
            planned = inference_service.build_scene_planning_prompt(
                mode=body.mode,
                character_context=character_context,
                original_brief=body.original_brief,
                turns=turns,
                active_proposal=body.active_proposal,
                creator_edits=body.creator_edits,
                proposal_source_operation_key=body.proposal_source_operation_key,
                proposal_index=body.proposal_index,
                allowed_fields=body.allowed_fields,
            )
        except ScenePlanningContextOverflow as error:
            return JSONResponse(
                status_code=422,
                content={
                    "accepted": False,
                    "reason": "scene_planning_context_exceeded",
                    "input_tokens": error.input_tokens,
                    "input_limit": error.input_limit,
                    "input_bytes": error.input_bytes,
                    "input_byte_limit": error.input_byte_limit,
                },
            )
        except (RuntimeError, OSError, TypeError, ValueError) as error:
            raise HTTPException(
                status_code=503,
                detail="scene planning context could not be prepared",
            ) from error
        marker = make_scene_planning_marker(
            project_id=project_id,
            character_id=character_id,
            character_revision_id=revision.revision_id,
            character_revision_digest=revision.snapshot_digest,
            mode=body.mode,
            idempotency_key=operation_key,
            intent_sha256=intent_sha256,
            proposal_source_operation_key=body.proposal_source_operation_key,
            proposal_index=body.proposal_index,
            allowed_fields=body.allowed_fields,
            creator_edits=body.creator_edits,
        )
        request = LlamaCppRequest(
            kind=InferenceKind.TEXT,
            prompt=planned.prompt,
            contract_id=SCENE_PLANNING_CONTRACT_ID,
        )
        queued = inference_service.enqueue(
            operation_key,
            request,
            scene_planning_marker=marker,
        )
        if queued.get("status") == "preflight_blocked":
            reason = queued.get("reason", "scene_planning_request_rejected")
            if reason == "scene_planning_context_exceeded":
                status_code = 422
            elif reason == "idempotency_conflict":
                status_code = 409
            else:
                status_code = 503
            return JSONResponse(
                status_code=status_code,
                content={"accepted": False, "reason": reason},
            )
        # Another start may have committed after the initial key lookup. Its
        # execution status can already be running or terminal by admission.
        duplicate = queued.get("created") is False and queued.get("status") in {
            "queued", "blocked", "running", "succeeded", "failed", "canceled", "ambiguous",
        }
        if not duplicate and queued.get("status") not in {"queued", "blocked", "replayed"}:
            return JSONResponse(
                status_code=409
                if queued.get("status") == "idempotency_conflict"
                else 503,
                content={
                    "accepted": False,
                    "reason": queued.get("reason", queued.get("status")),
                },
            )
        operation = inference_service.scene_planning_operation(operation_key)
        if operation is None:
            raise HTTPException(
                status_code=503, detail="scene planning operation was not persisted"
            )
        operation_marker = operation.get("marker")
        if (
            not isinstance(operation_marker, Mapping)
            or (duplicate and operation.get("job_id") != queued.get("job_id"))
            or operation_marker.get("project_id") != project_id
            or operation_marker.get("character_id") != character_id
            or operation_marker.get("character_revision_id") != revision.revision_id
            or operation_marker.get("character_revision_digest")
            != revision.snapshot_digest
            or operation_marker.get("mode") != body.mode
            or operation_marker.get("intent_sha256") != intent_sha256
        ):
            return JSONResponse(
                status_code=409,
                content={
                    "accepted": False,
                    "detail": "planning operation key is already bound to different input",
                },
            )
        receipt = {
            "accepted": True,
            "replayed": duplicate or queued.get("status") == "replayed",
            "operation": scene_planning_operation_for_client(operation, operation_marker),
        }
        if duplicate:
            return JSONResponse(status_code=200, content=receipt)
        return JSONResponse(
            status_code=202, content={**receipt, "trimmed_pairs": planned.trimmed_pairs}
        )

    @app.get(
        "/api/projects/{project_id}/characters/{character_id}/scene-planning/operations/{operation_key:path}"
    )
    def get_scene_planning_operation(
        project_id: str,
        character_id: str,
        operation_key: str,
        _: dict[str, object] = Depends(current_session),
    ) -> dict[str, object]:
        loaded = load_scene_planning_operation(project_id, character_id, operation_key)
        if loaded is None:
            raise HTTPException(status_code=404, detail="scene planning operation not found")
        return {
            "operation": scene_planning_operation_for_client(loaded[0], loaded[1])
        }

    @app.post(
        "/api/projects/{project_id}/characters/{character_id}/scene-planning/operations/{operation_key:path}/retry"
    )
    def retry_scene_planning_operation(
        project_id: str,
        character_id: str,
        operation_key: str,
        _: dict[str, object] = Depends(mutation_session),
    ) -> dict[str, object]:
        loaded = load_scene_planning_operation(project_id, character_id, operation_key)
        if loaded is None:
            raise HTTPException(status_code=404, detail="scene planning operation not found")
        assert inference_service is not None
        job_id = loaded[0]["job_id"]
        outcome = inference_service.retry_scene_planning_operation(operation_key)
        status = outcome.get("status")
        if status == "not_retryable":
            raise HTTPException(status_code=409, detail="scene planning operation is not retryable")
        if status == "not_found":
            raise HTTPException(status_code=404, detail="scene planning operation not found")
        if status != "queued":
            raise HTTPException(status_code=503, detail="scene planning retry could not be confirmed")
        if outcome.get("job_id") != job_id:
            raise HTTPException(status_code=409, detail="scene planning operation identity changed")

        # The retry only acknowledges requeueing. The worker may already have advanced.
        persisted = load_scene_planning_operation(project_id, character_id, operation_key)
        if persisted is None:
            raise HTTPException(status_code=404, detail="scene planning operation not found")
        if persisted[0].get("job_id") != job_id:
            raise HTTPException(status_code=409, detail="scene planning operation identity changed")
        return {"operation": scene_planning_operation_for_client(*persisted)}

    @app.post(
        "/api/projects/{project_id}/characters/{character_id}/scene-planning/operations/{operation_key:path}/cancel"
    )
    def cancel_scene_planning_operation(
        project_id: str,
        character_id: str,
        operation_key: str,
        _: dict[str, object] = Depends(mutation_session),
    ) -> dict[str, object]:
        loaded = load_scene_planning_operation(project_id, character_id, operation_key)
        if loaded is None:
            raise HTTPException(status_code=404, detail="scene planning operation not found")
        assert inference_service is not None
        operation, marker = loaded
        inference_service.cancel(str(operation["job_id"]))
        persisted = load_scene_planning_operation(
            project_id, character_id, operation_key
        )
        if persisted is None:
            raise HTTPException(
                status_code=404, detail="scene planning operation not found"
            )
        persisted_operation, persisted_marker = persisted
        if persisted_operation.get("job_id") != operation.get("job_id"):
            raise HTTPException(
                status_code=409, detail="scene planning operation identity changed"
            )
        return {
            "operation": scene_planning_operation_for_client(
                persisted_operation, persisted_marker
            )
        }

    @app.post("/api/projects/{project_id}/scene-planning/accept", status_code=201)
    def accept_scene_planning(
        project_id: str,
        body: _ScenePlanningAcceptBody,
        operation_key: str = Header(
            alias="Idempotency-Key", min_length=1, max_length=200
        ),
        _: dict[str, object] = Depends(mutation_session),
    ) -> Response:
        if inference_service is None:
            raise HTTPException(status_code=503, detail="scene planning is not configured")
        try:
            character_profiles.get_character(project_id, body.character_id)
        except CharacterNotFoundError as error:
            raise HTTPException(status_code=404, detail="project character not found") from error
        loaded = load_scene_planning_operation(
            project_id, body.character_id, body.source_operation_key
        )
        if loaded is None:
            raise HTTPException(status_code=404, detail="scene planning operation not found")
        planning_operation, marker = loaded
        if marker.get("character_revision_id") != body.character_revision_id:
            raise HTTPException(status_code=409, detail="planning character revision changed")
        if planning_operation.get("status") != "succeeded":
            raise HTTPException(status_code=409, detail="scene planning result is not ready")
        planning_result = planning_operation.get("response")
        if not isinstance(planning_result, Mapping) or planning_result.get("status") != "proposals":
            raise HTTPException(status_code=409, detail="scene planning did not return proposals")
        proposals = planning_result.get("proposals")
        if (
            not isinstance(proposals, list)
            or body.proposal_index >= len(proposals)
            or not isinstance(proposals[body.proposal_index], Mapping)
        ):
            raise HTTPException(status_code=409, detail="selected scene proposal is unavailable")
        try:
            character_revision = character_profiles.get_revision(
                project_id, body.character_id, body.character_revision_id
            )
        except RecordNotFoundError as error:
            raise HTTPException(status_code=404, detail="pinned character revision not found") from error
        if character_revision.snapshot_digest != marker.get("character_revision_digest"):
            raise HTTPException(status_code=409, detail="pinned character revision changed")
        field_values = {
            "activity": body.activity,
            "location": body.location,
            "camera": body.camera,
            "lighting": body.lighting,
            "mood": body.mood,
        }
        try:
            creation = scene_profiles.create_scene_with_replay(
                project_id=project_id,
                character_id=body.character_id,
                character_revision_id=body.character_revision_id,
                operation_key=operation_key,
                allow_new_scene=inference_service.has_scene_planning_text_binding,
                expected_current_character_revision_id=body.character_revision_id,
                planning_operation_key=body.source_operation_key,
                planning_proposal_index=body.proposal_index,
                **field_values,
                **{
                    f"{name}_state": "clear" if value is None else "replace"
                    for name, value in field_values.items()
                },
            )
        except SceneCreationNotAllowedError as error:
            raise HTTPException(status_code=503, detail=str(error)) from error
        except (SceneConflictError, CharacterConflictError, IdempotencyConflictError) as error:
            return JSONResponse(
                status_code=409,
                content={"accepted": False, "detail": str(error)},
            )
        revision = creation.revision
        scene = scene_profiles.get_scene(project_id, revision.scene_id)
        return JSONResponse(
            status_code=200 if creation.replayed else 201,
            content={
                "accepted": True,
                "replayed": creation.replayed,
                "scene": scene.to_dict(),
                "revision": revision.to_dict(),
                **_scene_preview_fields(
                    scene_profiles, project_id, revision.scene_id, revision.revision_id
                ),
            },
        )

    @app.post("/api/projects/{project_id}/scenes", status_code=201)
    def create_scene(
        project_id: str,
        body: _SceneFieldsBody,
        operation_key: str = Header(
            alias="Idempotency-Key", min_length=1, max_length=200
        ),
        _: dict[str, object] = Depends(mutation_session),
    ) -> Response:
        replayed = scene_profiles.get_operation(project_id, operation_key) is not None
        revision = scene_profiles.create_scene(
            project_id=project_id,
            character_id=body.character_id,
            character_revision_id=body.character_revision_id,
            operation_key=operation_key,
            activity=body.activity,
            location=body.location,
            camera=body.camera,
            lighting=body.lighting,
            mood=body.mood,
            parent_scene_id=body.parent_scene_id,
            activity_state=body.activity_state,
            location_state=body.location_state,
            camera_state=body.camera_state,
            lighting_state=body.lighting_state,
            mood_state=body.mood_state,
        )
        scene = scene_profiles.get_scene(project_id, revision.scene_id)
        return JSONResponse(
            status_code=200 if replayed else 201,
            content={
                "scene": scene.to_dict(),
                "revision": revision.to_dict(),
                **_scene_preview_fields(
                    scene_profiles, project_id, revision.scene_id, revision.revision_id
                ),
            },
        )

    @app.get("/api/projects/{project_id}/scenes/{scene_id}")
    def get_scene(
        project_id: str,
        scene_id: str,
        _: dict[str, object] = Depends(current_session),
    ) -> dict[str, object]:
        scene = scene_profiles.get_scene(project_id, scene_id)
        revision = scene_profiles.get_revision(
            project_id, scene_id, scene.current_revision_id
        )
        return {
            "scene": scene.to_dict(),
            "revision": revision.to_dict(),
        **_scene_preview_fields(
            scene_profiles, project_id, scene_id, revision.revision_id
            ),
        }

    @app.get("/api/projects/{project_id}/scenes/{scene_id}/revisions")
    def list_scene_revisions(
        project_id: str,
        scene_id: str,
        _: dict[str, object] = Depends(current_session),
    ) -> list[dict[str, object]]:
        return [
            revision.to_dict()
            for revision in scene_profiles.list_revisions(project_id, scene_id)
        ]

    @app.get(
        "/api/projects/{project_id}/scenes/{scene_id}/revisions/{revision_id}"
    )
    def get_scene_revision(
        project_id: str,
        scene_id: str,
        revision_id: str,
        _: dict[str, object] = Depends(current_session),
    ) -> dict[str, object]:
        revision = scene_profiles.get_revision(project_id, scene_id, revision_id)
        return {
            "revision": revision.to_dict(),
        **_scene_preview_fields(
            scene_profiles, project_id, scene_id, revision_id
            ),
        }

    @app.post(
        "/api/projects/{project_id}/scenes/{scene_id}/revisions", status_code=201
    )
    def save_scene_revision(
        project_id: str,
        scene_id: str,
        body: _SceneRevisionBody,
        operation_key: str = Header(
            alias="Idempotency-Key", min_length=1, max_length=200
        ),
        _: dict[str, object] = Depends(mutation_session),
    ) -> Response:
        replayed = scene_profiles.get_operation(project_id, operation_key) is not None
        revision = scene_profiles.save_revision(
            project_id=project_id,
            scene_id=scene_id,
            expected_current_revision_id=body.expected_current_revision_id,
            character_id=body.character_id,
            character_revision_id=body.character_revision_id,
            operation_key=operation_key,
            activity=body.activity,
            location=body.location,
            camera=body.camera,
            lighting=body.lighting,
            mood=body.mood,
        parent_scene_id=body.parent_scene_id,
        activity_state=body.activity_state,
        location_state=body.location_state,
        camera_state=body.camera_state,
        lighting_state=body.lighting_state,
        mood_state=body.mood_state,
        )
        scene = scene_profiles.get_scene(project_id, scene_id)
        return JSONResponse(
            status_code=200 if replayed else 201,
            content={
                "scene": scene.to_dict(),
                "revision": revision.to_dict(),
            **_scene_preview_fields(
                scene_profiles, project_id, scene_id, revision.revision_id
                ),
            },
        )

    @app.get("/api/projects/{project_id}/scene-operations/{operation_key}")
    def get_scene_operation(
        project_id: str,
        operation_key: str,
        _: dict[str, object] = Depends(current_session),
    ) -> dict[str, object]:
        service.get_project(project_id)
        revision = scene_profiles.get_operation(project_id, operation_key)
        if revision is None:
            return {"status": "absent"}
        return {
            "status": "committed",
            "scene": scene_profiles.get_scene(project_id, revision.scene_id).to_dict(),
            "revision": revision.to_dict(),
    **_scene_preview_fields(
        scene_profiles, project_id, revision.scene_id, revision.revision_id
            ),
        }

    @app.get("/api/projects/{project_id}/scene-runtime")
    def get_scene_runtime_info(
        project_id: str,
        _: dict[str, object] = Depends(current_session),
    ) -> dict[str, object]:
        service.get_project(project_id)
        adapter_id = service.adapter.adapter_id
        is_deterministic = adapter_id == "deterministic-cpu-png-v1"
        identity = service.execution_identity
        configuration_json = str(identity["adapter_configuration_json"])
        configuration = identity["adapter_configuration"]
        candidate_id = (
            configuration.get("candidate_id")
            if isinstance(configuration, dict)
            else None
        )
        if not isinstance(candidate_id, str) or re.fullmatch(
            r"sha256:[0-9a-f]{64}", candidate_id
        ) is None:
            candidate_id = None
        capabilities = service.adapter.capabilities
        default_size = (
            METAL_IMAGE_SIZE
            if service._supports_metal_scene_prompt_review()
            else 64 if is_deterministic else None
        )
        default_dimensions_supported = (
            default_size is not None
            and capabilities.dimension_multiple > 0
            and capabilities.min_width <= default_size <= capabilities.max_width
            and capabilities.min_height <= default_size <= capabilities.max_height
            and default_size % capabilities.dimension_multiple == 0
        )
        workload_limits: dict[str, object] = {
            "min_width": capabilities.min_width,
            "max_width": capabilities.max_width,
            "min_height": capabilities.min_height,
            "max_height": capabilities.max_height,
            "default_width": default_size if default_dimensions_supported else None,
            "default_height": default_size if default_dimensions_supported else None,
            "dimension_multiple": capabilities.dimension_multiple,
            "supports_references": capabilities.supports_references,
            "max_references": capabilities.max_references,
            "supports_editing": capabilities.supports_editing,
            "max_source_images": capabilities.max_source_images,
            "supported_operations": sorted(capabilities.supported_operations),
        }
        if capabilities.operation_reference_roles is not None:
            workload_limits["operation_reference_roles"] = {
                operation: list(roles)
                for operation, roles in capabilities.operation_reference_roles.items()
            }
        runtime_info = {
            "scene_planning_enabled": (
                inference_service is not None and inference_service.has_scene_planning_text_binding
            ),
            "adapter_id": adapter_id,
            "display_name": (
                "Deterministic CPU test adapter" if is_deterministic else adapter_id
            ),
            "backend_prompt_template": "none" if is_deterministic else "adapter-managed",
            "applicable_prompt_transformation": "identity" if is_deterministic else "adapter-managed",
            "configuration_identity": {
                "candidate_id": candidate_id,
                "configuration_sha256": "sha256:" + hashlib.sha256(
                    configuration_json.encode("utf-8")
                ).hexdigest(),
            },
            "workload_limits": workload_limits,
        }
        if service._supports_metal_scene_prompt_review():
            runtime_info["prompt_formatter_version"] = "metal-scene/v1"
        return runtime_info

    @app.post(
        "/api/projects/{project_id}/scenes/{scene_id}/generation-preview"
    )
    def preview_scene_generation(
        project_id: str,
        scene_id: str,
        body: _SceneGenerationPreviewBody,
        _: dict[str, object] = Depends(mutation_session),
    ) -> dict[str, object]:
        """Return the server-reviewed Metal prompt without admitting a job."""
        try:
            revision = scene_profiles.get_revision(
                project_id, scene_id, body.scene_revision_id
            )
        except (InputValidationError, UnicodeError, ValueError, TypeError):
            return JSONResponse(
                status_code=422,
                content={"detail": "generation preview was rejected"},
            )
        character_binding = revision.character_binding
        try:
            character_revision = character_profiles.get_revision(
                project_id,
                character_binding.character_id,
                character_binding.revision_id,
            )
        except (InputValidationError, UnicodeError, ValueError, TypeError):
            return JSONResponse(
                status_code=422,
                content={"detail": "generation preview was rejected"},
            )
        try:
            request = GenerationRequest(
                "Scene prompt pending server resolution",
                width=512,
                height=512,
                reference_ids=tuple(
                    reference.artifact_id for reference in character_revision.references
                ),
                reference_roles=tuple(
                    reference.role for reference in character_revision.references
                ),
                character_binding=CharacterRevisionBinding(
                    project_id,
                    character_revision.character_id,
                    character_revision.revision_id,
                    character_revision.snapshot_digest,
                ),
                prompt_override=body.prompt_override,
                scene_revision_binding=SceneRevisionBinding(
                    project_id,
                    scene_id,
                    revision.revision_id,
                    revision.snapshot_digest,
                ),
            )
        except (InputValidationError, UnicodeError, ValueError, TypeError):
            return JSONResponse(
                status_code=422,
                content={"detail": "generation preview was rejected"},
            )
        try:
            preview = service.preview_scene_generation(request)
        except ScenePreviewStaleError as error:
            return JSONResponse(
                status_code=409,
                content={
                    "detail": "Scene preview is stale; request a new preview.",
                    "error_code": "scene_preview_stale",
                },
            )
        except SceneConflictError as error:
            return JSONResponse(
                status_code=409,
                content={
                    "detail": "selected Scene ancestry cannot be previewed",
                    "error_code": getattr(error, "code", "scene_conflict"),
                },
            )
        except (InputValidationError, PrivacyComplianceError, UnsupportedCapabilityError) as error:
            raise HTTPException(
                status_code=422, detail="generation preview was rejected"
            ) from error
        if (
            preview.scene_preview_digest is None
            or preview.prompt_review_digest is None
            or preview.scene_prompt_formatter_version is None
        ):
            raise HTTPException(
                status_code=503, detail="generation preview could not be confirmed"
            )
        return {
            "scene_revision_id": revision.revision_id,
            "preview_digest": preview.scene_preview_digest,
            "compiled_prompt": preview.prompt,
            "effective_prompt": preview.effective_prompt,
            "prompt_review_digest": preview.prompt_review_digest,
            "prompt_formatter_version": preview.scene_prompt_formatter_version,
            "prompt_bytes": len(preview.effective_prompt.encode("utf-8")),
        }

    def scene_generation_request(
        project_id: str, scene_id: str, body: _SceneGenerationBody
    ) -> GenerationRequest:
        """Bind a saved revision; preview reconciliation remains in the service."""
        revision = scene_profiles.get_revision(
            project_id, scene_id, body.scene_revision_id
        )
        character_binding = revision.character_binding
        character_revision = character_profiles.get_revision(
            project_id,
            character_binding.character_id,
            character_binding.revision_id,
        )
        return GenerationRequest(
            "Scene prompt pending server resolution",
            seed=body.seed,
            width=body.width,
            height=body.height,
            reference_ids=tuple(
                reference.artifact_id for reference in character_revision.references
            ),
            reference_roles=tuple(
                reference.role for reference in character_revision.references
            ),
            character_binding=CharacterRevisionBinding(
                project_id,
                character_revision.character_id,
                character_revision.revision_id,
                character_revision.snapshot_digest,
            ),
            prompt_override=body.prompt_override,
            scene_revision_binding=SceneRevisionBinding(
                project_id,
                scene_id,
                revision.revision_id,
                revision.snapshot_digest,
            ),
            scene_preview_digest=body.preview_digest,
        )

    @app.post("/api/projects/{project_id}/scenes/{scene_id}/generations")
    async def generate_scene(
        project_id: str,
        scene_id: str,
        body: _SceneGenerationBody,
        operation_key: str = Header(
            alias="Idempotency-Key", min_length=1, max_length=200
        ),
        _: dict[str, object] = Depends(mutation_session),
    ) -> Response:
        def conflict_response(error: Exception) -> JSONResponse:
            if isinstance(error, ScenePromptReviewStaleError):
                error_code = "scene_prompt_review_stale"
                detail = "Scene prompt review is stale; request a new preview."
            elif isinstance(error, ScenePreviewStaleError):
                error_code = "scene_preview_stale"
                detail = "Scene preview is stale; request a new preview."
            elif isinstance(error, IdempotencyConflictError):
                error_code = "scene_operation_conflict"
                detail = "Operation key is already bound to different intent."
            else:
                error_code = "scene_conflict"
                detail = "Scene generation intent conflicts with the saved operation."
            return JSONResponse(
                status_code=409,
                content={"detail": detail, "code": error_code, "error_code": error_code},
            )

        async def accepted_receipt_response(
            request_record: GenerationRequestRecord,
            job: GenerationJob,
        ) -> JSONResponse:
            worker_wakeup.set()
            dispatch_execution_status, dispatch_status = await run_in_threadpool(
                scene_generation_dispatch_status,
                job.job_id,
                job.execution_status or job.status,
            )
            execution_provenance = await run_in_threadpool(
                scene_generation_provenance,
                job.job_id,
            )
            receipt_body = await run_in_threadpool(
                scene_generation_receipt,
                request_record.request,
                operation_key=operation_key,
                request_id=request_record.request_id,
                job_id=job.job_id,
                dispatch_status=dispatch_status,
                dispatch_execution_status=dispatch_execution_status,
                worker_status=scene_worker_status(),
                execution_provenance=execution_provenance,
            )
            return JSONResponse(status_code=202, content=receipt_body)

        try:
            early_receipt = await run_in_threadpool(
                service.reconcile_scene_generation_intent,
                project_id,
                scene_id,
                operation_key,
                scene_revision_id=body.scene_revision_id,
                preview_digest=body.preview_digest,
                prompt_review_digest=body.prompt_review_digest,
                prompt_override=body.prompt_override,
                seed=body.seed,
                width=body.width,
                height=body.height,
                output_slot="primary",
                operation="generate",
            )
        except (ScenePreviewStaleError, IdempotencyConflictError, SceneConflictError) as error:
            return conflict_response(error)
        except InputValidationError:
            return JSONResponse(
                status_code=422,
                content={"detail": "generation request was rejected"},
            )
        except (UnicodeError, ValueError, TypeError):
            return JSONResponse(
                status_code=503,
                content={"detail": "generation receipt could not be confirmed"},
            )
        if early_receipt is not None:
            return await accepted_receipt_response(*early_receipt)

        try:
            revision = scene_profiles.get_revision(
                project_id, scene_id, body.scene_revision_id
            )
        except (SceneNotFoundError, CharacterNotFoundError, RecordNotFoundError):
            try:
                raced_receipt = await run_in_threadpool(
                    service.reconcile_scene_generation_intent,
                    project_id,
                    scene_id,
                    operation_key,
                    scene_revision_id=body.scene_revision_id,
                    preview_digest=body.preview_digest,
                    prompt_review_digest=body.prompt_review_digest,
                    prompt_override=body.prompt_override,
                    seed=body.seed,
                    width=body.width,
                    height=body.height,
                    output_slot="primary",
                    operation="generate",
                )
            except (ScenePreviewStaleError, IdempotencyConflictError, SceneConflictError) as error:
                return conflict_response(error)
            if raced_receipt is not None:
                return await accepted_receipt_response(*raced_receipt)
            raise HTTPException(
                status_code=404,
                detail="selected Scene revision was not found",
            )
        except (UnicodeError, ValueError, TypeError):
            return JSONResponse(
                status_code=422,
                content={"detail": "generation request was rejected"},
            )
        character_binding = revision.character_binding
        try:
            character_revision = character_profiles.get_revision(
                project_id,
                character_binding.character_id,
                character_binding.revision_id,
            )
        except (SceneNotFoundError, CharacterNotFoundError, RecordNotFoundError):
            try:
                raced_receipt = await run_in_threadpool(
                    service.reconcile_scene_generation_intent,
                    project_id,
                    scene_id,
                    operation_key,
                    scene_revision_id=body.scene_revision_id,
                    preview_digest=body.preview_digest,
                    prompt_review_digest=body.prompt_review_digest,
                    prompt_override=body.prompt_override,
                    seed=body.seed,
                    width=body.width,
                    height=body.height,
                    output_slot="primary",
                    operation="generate",
                )
            except (ScenePreviewStaleError, IdempotencyConflictError, SceneConflictError) as error:
                return conflict_response(error)
            if raced_receipt is not None:
                return await accepted_receipt_response(*raced_receipt)
            raise HTTPException(
                status_code=404,
                detail="selected CharacterRevision was not found",
            )
        except (UnicodeError, ValueError, TypeError):
            return JSONResponse(
                status_code=422,
                content={"detail": "generation request was rejected"},
            )
        try:
            request = GenerationRequest(
                "Scene prompt pending server resolution",
                seed=body.seed,
                width=body.width,
                height=body.height,
                reference_ids=tuple(
                    reference.artifact_id for reference in character_revision.references
                ),
                reference_roles=tuple(
                    reference.role for reference in character_revision.references
                ),
                character_binding=CharacterRevisionBinding(
                    project_id,
                    character_revision.character_id,
                    character_revision.revision_id,
                    character_revision.snapshot_digest,
                ),
                prompt_override=body.prompt_override,
                scene_revision_binding=SceneRevisionBinding(
                    project_id,
                    scene_id,
                    revision.revision_id,
                    revision.snapshot_digest,
                ),
                scene_preview_digest=body.preview_digest,
                prompt_review_digest=body.prompt_review_digest,
            )
        except (InputValidationError, UnicodeError, ValueError, TypeError):
            try:
                raced_receipt = await run_in_threadpool(
                    service.reconcile_scene_generation_intent,
                    project_id,
                    scene_id,
                    operation_key,
                    scene_revision_id=body.scene_revision_id,
                    preview_digest=body.preview_digest,
                    prompt_review_digest=body.prompt_review_digest,
                    prompt_override=body.prompt_override,
                    seed=body.seed,
                    width=body.width,
                    height=body.height,
                    output_slot="primary",
                    operation="generate",
                )
            except (ScenePreviewStaleError, IdempotencyConflictError, SceneConflictError) as error:
                return conflict_response(error)
            if raced_receipt is not None:
                return await accepted_receipt_response(*raced_receipt)
            return JSONResponse(
                status_code=422,
                content={"detail": "generation request was rejected"},
            )
        try:
            submission = await run_in_threadpool(
                service.enqueue_web_single,
                operation_key,
                request,
                workload_demand=workload_demand,
            )
            worker_wakeup.set()
        except (GenerationError, SceneConflictError) as error:
            try:
                raced_receipt = await run_in_threadpool(
                    service.reconcile_scene_generation_intent,
                    project_id,
                    scene_id,
                    operation_key,
                    scene_revision_id=body.scene_revision_id,
                    preview_digest=body.preview_digest,
                    prompt_review_digest=body.prompt_review_digest,
                    prompt_override=body.prompt_override,
                    seed=body.seed,
                    width=body.width,
                    height=body.height,
                    output_slot="primary",
                    operation="generate",
                )
            except (GenerationError, SceneConflictError) as reconciliation_error:
                error = reconciliation_error
                raced_receipt = None
            if raced_receipt is not None:
                return await accepted_receipt_response(*raced_receipt)
            if isinstance(
                error,
                (IdempotencyConflictError, ScenePreviewStaleError, SceneConflictError),
            ):
                return conflict_response(error)
            if isinstance(
                error,
                (InputValidationError, PrivacyComplianceError, UnsupportedCapabilityError),
            ):
                raise HTTPException(
                    status_code=422, detail="generation request was rejected"
                ) from error
            raise HTTPException(
                status_code=503,
                detail="generation admission could not be confirmed; check its receipt",
            ) from error
        accepted_receipt = await run_in_threadpool(
            service.get_scene_generation_operation,
            project_id,
            operation_key,
        )
        if accepted_receipt is None:
            raise HTTPException(
                status_code=503,
                detail="generation receipt could not be reconciled",
            )
        request_record, accepted_job = accepted_receipt
        return await accepted_receipt_response(request_record, accepted_job)

    def generation_operation_receipt(
        project_id: str, operation_key: str
    ) -> dict[str, object]:
        """Project an operation receipt and isolate invalid stored requests.

        Batch callers can mark an unreadable slot unresolved while returning
        receipts for its readable siblings.
        """
        try:
            operation = service.get_scene_generation_operation(project_id, operation_key)
        except (InputValidationError, UnicodeError, ValueError, TypeError) as error:
            raise generation_receipt_unreconciled() from error
        if operation is None:
            raise HTTPException(status_code=503, detail={
                "code": "generation_receipt_unreconciled",
                "message": "generation receipt could not be reconciled",
            })
        request_record, job = operation
        try:
            dispatch_execution_status, dispatch_status = scene_generation_dispatch_status(
                job.job_id, job.execution_status or job.status
            )
        except MalformedStoredPrivacyEvidenceError as error:
            raise generation_receipt_unreconciled() from error
        if dispatch_status.get("reason_code") == "claim_evidence_malformed":
            raise generation_receipt_unreconciled()
        provenance = scene_generation_provenance(job.job_id)
        return scene_generation_receipt(
            request_record.request,
            operation_key=operation_key,
            request_id=request_record.request_id,
            job_id=job.job_id,
            dispatch_execution_status=dispatch_execution_status,
            dispatch_status=dispatch_status,
            worker_status=scene_worker_status(),
            execution_provenance=provenance,
        )

    def generation_batch_receipt(batch: dict[str, Any]) -> dict[str, object]:
        """Project durable slots without maintaining a separate batch status."""
        slots = []
        for slot in batch["slots"]:
            try:
                receipt = generation_operation_receipt(batch["project_id"], slot["operation_key"])
                if receipt["job_id"] != slot["job_id"]:
                    raise HTTPException(status_code=503, detail={
                        "code": "generation_receipt_unreconciled",
                        "message": "batch receipt could not be reconciled",
                    })
                slots.append({**receipt, "slot_id": slot["slot_id"], "ordinal": slot["ordinal"]})
            except HTTPException as error:
                if (error.status_code != 503 or not isinstance(error.detail, dict) or
                        error.detail.get("code") != "generation_receipt_unreconciled"):
                    raise
                slots.append({
                    "durable_admission": True, "status": "unresolved",
                    "execution_status": "unresolved", "project_id": batch["project_id"],
                    "operation_key": slot["operation_key"], "job_id": slot["job_id"],
                    "artifact_id": None,
                    "can_retry": False, "can_cancel": False, "can_prioritize": False,
                    "control_reason": "This slot receipt needs reconciliation.",
                    "actionable_reason": "Refresh this batch receipt after reconciliation.",
                    "operator_action_required": True,
                    "slot_id": slot["slot_id"], "ordinal": slot["ordinal"],
                    "receipt_unresolved": True,
                })
        return {
            "batch_id": batch["batch_id"],
            "project_id": batch["project_id"],
            "operation_key": batch["operation_key"],
            "slots": slots,
        }

    @app.post("/api/projects/{project_id}/generation-batches", status_code=202)
    async def generate_batch(
        project_id: str,
        body: dict[str, Any],
        operation_key: str = Header(alias="Idempotency-Key", min_length=1, max_length=200),
        _: dict[str, object] = Depends(mutation_session),
    ) -> dict[str, object]:
        """Validate route input before recording an all-or-nothing batch admission."""
        service.get_project(project_id)
        try:
            validated_body = _GenerationBatchBody.model_validate(body)
        except ValidationError as error:
            raise HTTPException(
                status_code=422,
                detail={
                    "code": "generation_request_rejected",
                    "message": "generation selection was rejected",
                },
            ) from error

        def build_request(item: dict[str, Any]) -> GenerationRequest:
            parsed = _GenerationBatchItem.model_validate(item)
            return scene_generation_request(project_id, parsed.scene_id, parsed)

        try:
            # The service reconciles accepted intent before invoking the preview builder.
            batch = await run_in_threadpool(
                service.enqueue_web_batch,
                project_id,
                operation_key,
                [item.model_dump() for item in validated_body.items],
                build_request,
                workload_demand=workload_demand,
            )
        except RecordNotFoundError:
            raise
        except ScenePreviewStaleError as error:
            raise HTTPException(
                status_code=409,
                detail={"code": "scene_preview_stale", "message": "Scene preview is stale"},
            ) from error
        except SceneHierarchyCycleError as error:
            raise HTTPException(
                status_code=422,
                detail={"code": "generation_request_rejected", "message": "generation selection was rejected"},
            ) from error
        except SceneLockedFieldConflictError as error:
            raise HTTPException(
                status_code=422,
                detail={"code": "generation_request_rejected", "message": "generation selection was rejected"},
            ) from error
        except BatchOperationDiscardedError as error:
            raise HTTPException(
                status_code=409,
                detail={"code": "generation_operation_discarded", "message": "pending batch operation was discarded"},
            ) from error
        except IdempotencyConflictError as error:
            raise HTTPException(
                status_code=409,
                detail="Scene preview or operation key conflicts with accepted intent",
            ) from error
        except (InputValidationError, PrivacyComplianceError, UnsupportedCapabilityError) as error:
            raise HTTPException(status_code=422, detail={"code": "generation_request_rejected", "message": "generation selection was rejected"}) from error
        except GenerationError as error:
            raise HTTPException(
                status_code=503,
                detail="batch admission could not be confirmed; check its operation receipt",
            ) from error
        worker_wakeup.set()
        return await run_in_threadpool(generation_batch_receipt, batch)

    @app.get("/api/projects/{project_id}/generation-batches")
    def list_generation_batches(
        project_id: str,
        _: dict[str, object] = Depends(current_session),
    ) -> dict[str, object]:
        service.get_project(project_id)
        return {"batches": [generation_batch_receipt(batch) for batch in service.web_batches(project_id)]}

    @app.get("/api/projects/{project_id}/generation-batches/operations/{operation_key:path}")
    def get_generation_batch_operation(
        project_id: str,
        operation_key: str,
        _: dict[str, object] = Depends(current_session),
    ) -> dict[str, object]:
        service.get_project(project_id)
        try:
            operation_key = _validate_idempotency_key(operation_key)
        except InputValidationError as error:
            raise HTTPException(
                status_code=422,
                detail={"code": "generation_request_rejected", "message": str(error)},
            ) from error
        batch = service.web_batch(project_id, operation_key=operation_key)
        if batch is None:
            return {"status": "absent"}
        return generation_batch_receipt(batch)

    @app.post("/api/projects/{project_id}/generation-batches/recover")
    async def recover_generation_batch_operation(
        project_id: str,
        operation_key: str = Header(alias="Idempotency-Key", min_length=1, max_length=200),
        _: dict[str, object] = Depends(mutation_session),
    ) -> dict[str, object]:
        """Return accepted work or fence an unaccepted project operation key."""
        service.get_project(project_id)
        try:
            outcome, batch = await run_in_threadpool(
                service.recover_web_batch_operation, project_id, operation_key
            )
        except InputValidationError as error:
            raise HTTPException(
                status_code=422,
                detail={"code": "generation_request_rejected", "message": str(error)},
            ) from error
        if outcome == "accepted":
            assert batch is not None
            return {"status": "accepted", "batch": await run_in_threadpool(generation_batch_receipt, batch)}
        return {"status": "discarded", "project_id": project_id, "operation_key": operation_key.strip()}

    @app.get("/api/projects/{project_id}/generation-batches/{batch_id}")
    def get_generation_batch(
        project_id: str,
        batch_id: str,
        _: dict[str, object] = Depends(current_session),
    ) -> dict[str, object]:
        service.get_project(project_id)
        batch = service.web_batch(project_id, batch_id=batch_id)
        if batch is None:
            raise HTTPException(status_code=404, detail="batch not found")
        return generation_batch_receipt(batch)

    @app.post("/api/projects/{project_id}/generation-jobs/{job_id}/{action}")
    async def control_generation_job(
        project_id: str,
        job_id: str,
        action: Literal["cancel", "retry", "priority"],
        body: _GenerationJobControlBody,
        _: dict[str, object] = Depends(mutation_session),
    ) -> dict[str, object]:
        service.get_project(project_id)
        if (action == "priority") != (body.priority is not None):
            raise HTTPException(status_code=422, detail="priority is required only for the priority action")
        try:
            operation_key = await run_in_threadpool(
                service.control_web_job,
                project_id,
                job_id,
                action,
                attempt_id=body.attempt_id,
                execution_status=body.execution_status,
                priority=body.priority,
            )
        except RecordNotFoundError:
            raise
        except InputValidationError as error:
            raise HTTPException(status_code=422, detail="invalid generation control") from error
        except GenerationError as error:
            raise HTTPException(
                status_code=409,
                detail="Control is unavailable or the attempt changed; refresh the generation receipt.",
            ) from error
        worker_wakeup.set()
        return await run_in_threadpool(generation_operation_receipt, project_id, operation_key)

    @app.get("/api/projects/{project_id}/generation-operations/{operation_key}")
    def get_scene_generation_operation(
        project_id: str,
        operation_key: str,
        _: dict[str, object] = Depends(current_session),
    ) -> dict[str, object]:
        service.get_project(project_id)
        try:
            receipt = service.get_scene_generation_operation(project_id, operation_key)
        except (InputValidationError, UnicodeError, ValueError, TypeError):
            return JSONResponse(
                status_code=503,
                content={"detail": "generation receipt could not be read"},
            )
        if receipt is None:
            return {"status": "absent"}
        request_record, job = receipt
        dispatch_execution_status, dispatch_status = scene_generation_dispatch_status(
            job.job_id, job.execution_status or job.status
        )
        return scene_generation_receipt(
            request_record.request,
            operation_key=operation_key,
            request_id=request_record.request_id,
            job_id=job.job_id,
            dispatch_execution_status=dispatch_execution_status,
            dispatch_status=dispatch_status,
            worker_status=scene_worker_status(),
            execution_provenance=scene_generation_provenance(job.job_id),
        )

    @app.get("/api/projects/{project_id}/scenes/{scene_id}/generations")
    def list_scene_generations(
        project_id: str,
        scene_id: str,
        _: dict[str, object] = Depends(current_session),
    ) -> list[dict[str, object]]:
        scene_profiles.get_scene(project_id, scene_id)
        responses = []
        for request_record, job in service.list_scene_generations(
            project_id, scene_id
        ):
            dispatch_execution_status, dispatch_status = scene_generation_dispatch_status(
                job.job_id, job.execution_status or job.status
            )
            responses.append(scene_generation_receipt(
                request_record.request,
                operation_key=service.get_scene_generation_operation_key(job.job_id),
                request_id=request_record.request_id,
                job_id=job.job_id,
                dispatch_execution_status=dispatch_execution_status,
                dispatch_status=dispatch_status,
                worker_status=scene_worker_status(),
                execution_provenance=scene_generation_provenance(job.job_id),
            ))
        return responses

    @app.get(
        "/api/projects/{project_id}/scenes/{scene_id}/artifacts/{artifact_id}/image"
    )
    async def get_scene_generation_image(
        project_id: str,
        scene_id: str,
        artifact_id: str,
        _: None = Depends(acquire_reference_media_slot),
    ) -> Response:
        snapshot = await run_in_threadpool(
            service.get_scene_generation_image,
            project_id,
            scene_id,
            artifact_id,
        )
        return Response(
            content=snapshot.data,
            media_type=snapshot.media_type,
            headers={
                "Cache-Control": "private, no-store",
                "Content-Disposition": "inline",
                "ETag": f'"{snapshot.sha256}"',
            },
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
