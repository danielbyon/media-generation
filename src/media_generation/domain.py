"""Immutable intent and execution records shared by the CLI and adapters."""

from __future__ import annotations

import hashlib
import json
import re
import unicodedata
from dataclasses import dataclass, replace
from pathlib import Path
from types import MappingProxyType
from typing import Literal, Mapping

from .errors import InputValidationError


_ARTIFACT_ID = re.compile(r"^art_[0-9a-f]{32}$")
_PROJECT_ID = re.compile(r"^proj_[0-9a-f]{32}$")
_OUTPUT_SLOT = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")


def _require_utf8_text(value: str, label: str) -> str:
    """Reject text that cannot be stored or hashed as UTF-8."""
    try:
        value.encode("utf-8", errors="strict")
    except UnicodeEncodeError as error:
        raise InputValidationError(f"{label} must be valid UTF-8 text") from error
    return value


def normalize_prompt_text(value: str) -> str:
    """Apply the prompt normalization shared by previews and admitted requests."""
    if not isinstance(value, str):
        raise InputValidationError("prompt must be a string")
    _require_utf8_text(value, "prompt")
    return unicodedata.normalize(
        "NFC", value.replace("\r\n", "\n").replace("\r", "\n").strip()
    )


def _freeze(value: object) -> object:
    """Copy nested JSON-like values into recursively immutable containers."""
    if isinstance(value, Mapping):
        return MappingProxyType({key: _freeze(item) for key, item in value.items()})
    if isinstance(value, (list, tuple)):
        return tuple(_freeze(item) for item in value)
    return value


def _thaw(value: object) -> object:
    """Return detached JSON-compatible containers from immutable values."""
    if isinstance(value, Mapping):
        return {key: _thaw(item) for key, item in value.items()}
    if isinstance(value, tuple):
        return [_thaw(item) for item in value]
    return value


@dataclass(frozen=True, slots=True)
class CharacterRevisionBinding:
    """Pins a generation request to one saved character revision."""

    project_id: str
    character_id: str
    revision_id: str
    revision_digest: str

    def __post_init__(self) -> None:
        if not isinstance(self.project_id, str) or not _PROJECT_ID.fullmatch(self.project_id):
            raise InputValidationError("character binding requires a stable Project ID")
        if not isinstance(self.character_id, str) or not self.character_id.strip():
            raise InputValidationError("character binding requires a Character ID")
        if not isinstance(self.revision_id, str) or not self.revision_id.strip():
            raise InputValidationError("character binding requires a CharacterRevision ID")
        _require_utf8_text(self.character_id, "character binding ID")
        _require_utf8_text(self.revision_id, "character revision ID")
        if (
            not isinstance(self.revision_digest, str)
            or re.fullmatch(r"[0-9a-f]{64}", self.revision_digest) is None
        ):
            raise InputValidationError(
                "character binding revision_digest must be a lowercase SHA-256 digest"
            )

    def to_dict(self) -> dict[str, str]:
        """Return the stable identity fields saved with the request."""
        return {
            "project_id": self.project_id,
            "character_id": self.character_id,
            "revision_id": self.revision_id,
            "revision_digest": self.revision_digest,
        }

    @classmethod
    def from_dict(cls, value: object) -> CharacterRevisionBinding:
        """Rebuild a binding from its persisted identity fields."""
        fields = {"project_id", "character_id", "revision_id", "revision_digest"}
        if not isinstance(value, Mapping) or set(value) != fields:
            raise InputValidationError("character binding must contain its four identity fields")
        return cls(
            project_id=value["project_id"],
            character_id=value["character_id"],
            revision_id=value["revision_id"],
            revision_digest=value["revision_digest"],
        )


@dataclass(frozen=True, slots=True)
class SceneRevisionBinding:
    """Pins a generation request to one saved, Project-owned SceneRevision."""

    project_id: str
    scene_id: str
    revision_id: str
    revision_digest: str

    def __post_init__(self) -> None:
        if not isinstance(self.project_id, str) or not _PROJECT_ID.fullmatch(self.project_id):
            raise InputValidationError("scene binding requires a stable Project ID")
        if not isinstance(self.scene_id, str) or not self.scene_id.strip():
            raise InputValidationError("scene binding requires a Scene ID")
        if not isinstance(self.revision_id, str) or not self.revision_id.strip():
            raise InputValidationError("scene binding requires a SceneRevision ID")
        _require_utf8_text(self.scene_id, "scene binding ID")
        _require_utf8_text(self.revision_id, "scene revision ID")
        if (
            not isinstance(self.revision_digest, str)
            or re.fullmatch(r"[0-9a-f]{64}", self.revision_digest) is None
        ):
            raise InputValidationError(
                "scene binding revision_digest must be a lowercase SHA-256 digest"
            )

    def to_dict(self) -> dict[str, str]:
        """Return the four stable identity values stored with the request."""
        return {
            "project_id": self.project_id,
            "scene_id": self.scene_id,
            "revision_id": self.revision_id,
            "revision_digest": self.revision_digest,
        }

    @classmethod
    def from_dict(cls, value: object) -> SceneRevisionBinding:
        """Rebuild a scene pin from its persisted identity fields."""
        fields = {"project_id", "scene_id", "revision_id", "revision_digest"}
        if not isinstance(value, Mapping) or set(value) != fields:
            raise InputValidationError("scene binding must contain its four identity fields")
        return cls(
            project_id=value["project_id"],
            scene_id=value["scene_id"],
            revision_id=value["revision_id"],
            revision_digest=value["revision_digest"],
        )


@dataclass(frozen=True, slots=True)
class GenerationRequest:
    """Canonical engine-neutral image intent supplied to the service.

    Request fields deliberately describe the desired image and stable logical
    references. They never accept adapter syntax or caller-provided file paths.
    Character-bound requests use reference roles only; source and edit requests
    remain unbound. ``prompt`` retains the compiled structured prompt, while an
    optional ``prompt_override`` is preserved exactly for the model-facing prompt
    field. The effective value is validated once and then carried through admission
    and execution without rebuilding it from mutable scene state.
    """

    prompt: str
    seed: int | None = None
    width: int = 64
    height: int = 64
    reference_ids: tuple[str, ...] = ()
    reference_roles: tuple[str, ...] = ()
    output_slot: str = "primary"
    operation: str | None = None
    character_binding: CharacterRevisionBinding | None = None
    prompt_override: str | None = None
    scene_revision_binding: SceneRevisionBinding | None = None
    scene_preview_digest: str | None = None
    scene_authored_intent_digest: str | None = None
    effective_scene_snapshot_json: str | None = None
    prompt_review_digest: str | None = None
    scene_effective_prompt: str | None = None
    scene_prompt_formatter_version: str | None = None
    scene_prompt_mode: str | None = None
    scene_prompt_adapter_id: str | None = None
    scene_prompt_adapter_configuration_fingerprint: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.prompt, str):
            raise InputValidationError("prompt must be a string")
        _require_utf8_text(self.prompt, "prompt")
        normalized_prompt = normalize_prompt_text(self.prompt)
        if "\x00" in normalized_prompt:
            raise InputValidationError("prompt must not contain NUL bytes")
        object.__setattr__(self, "prompt", normalized_prompt)

        reviewed_scene_input = (
            self.scene_revision_binding is not None
            and self.prompt_review_digest is not None
        )
        if self.prompt_override is not None:
            if not isinstance(self.prompt_override, str):
                raise InputValidationError("prompt_override must be a string")
            _require_utf8_text(self.prompt_override, "prompt_override")
            if not self.prompt_override.strip() and not reviewed_scene_input:
                raise InputValidationError("prompt_override must not be blank")
            if "\x00" in self.prompt_override and not reviewed_scene_input:
                raise InputValidationError("prompt_override must not contain NUL bytes")
        elif not normalized_prompt:
            raise InputValidationError("prompt must not be empty")

        accepted_prompt_metadata = (
            self.scene_effective_prompt,
            self.scene_prompt_formatter_version,
            self.scene_prompt_mode,
            self.scene_prompt_adapter_id,
            self.scene_prompt_adapter_configuration_fingerprint,
        )
        has_accepted_prompt_metadata = any(
            value is not None for value in accepted_prompt_metadata
        )
        if has_accepted_prompt_metadata and not all(
            value is not None for value in accepted_prompt_metadata
        ):
            raise InputValidationError(
                "accepted Scene prompt metadata must be stored as one complete binding"
            )
        if self.scene_effective_prompt is not None:
            if not isinstance(self.scene_effective_prompt, str):
                raise InputValidationError("accepted Scene prompt must be a string")
            _require_utf8_text(self.scene_effective_prompt, "accepted Scene prompt")
            if not self.scene_effective_prompt.strip() or "\x00" in self.scene_effective_prompt:
                raise InputValidationError(
                    "accepted Scene prompt must be nonblank and contain no NUL bytes"
                )
        if self.scene_prompt_formatter_version is not None:
            if not isinstance(self.scene_prompt_formatter_version, str):
                raise InputValidationError("Scene prompt formatter version must be text")
            _require_utf8_text(
                self.scene_prompt_formatter_version, "Scene prompt formatter version"
            )
            if not self.scene_prompt_formatter_version:
                raise InputValidationError("Scene prompt formatter version must not be empty")
        if self.scene_prompt_mode is not None:
            if not isinstance(self.scene_prompt_mode, str) or self.scene_prompt_mode not in {
                "structured",
                "exact_override",
            }:
                raise InputValidationError("accepted Scene prompt mode is unsupported")
        if self.scene_prompt_adapter_id is not None:
            if (
                not isinstance(self.scene_prompt_adapter_id, str)
                or not self.scene_prompt_adapter_id.strip()
            ):
                raise InputValidationError("accepted Scene prompt adapter ID must be text")
            _require_utf8_text(self.scene_prompt_adapter_id, "accepted Scene prompt adapter ID")
        if self.scene_prompt_adapter_configuration_fingerprint is not None and (
            not isinstance(self.scene_prompt_adapter_configuration_fingerprint, str)
            or re.fullmatch(
                r"[0-9a-f]{64}",
                self.scene_prompt_adapter_configuration_fingerprint,
            )
            is None
        ):
            raise InputValidationError(
                "accepted Scene prompt configuration fingerprint must be a lowercase SHA-256 digest"
            )
        if has_accepted_prompt_metadata and self.prompt_review_digest is None:
            raise InputValidationError(
                "accepted Scene prompt metadata requires a prompt review digest"
            )
        if has_accepted_prompt_metadata and self.scene_preview_digest is None:
            raise InputValidationError(
                "accepted Scene prompt metadata requires a preview snapshot digest"
            )
        if has_accepted_prompt_metadata and (
            self.scene_prompt_mode == "exact_override"
        ) != (self.prompt_override is not None):
            raise InputValidationError(
                "accepted Scene prompt mode does not match the authored override"
            )

        if self.seed is not None and (
            isinstance(self.seed, bool)
            or not isinstance(self.seed, int)
            or not 0 <= self.seed <= 4_294_967_295
        ):
            raise InputValidationError("seed must be an integer from 0 to 4294967295")
        for name, dimension in (("width", self.width), ("height", self.height)):
            if isinstance(dimension, bool) or not isinstance(dimension, int) or dimension < 1:
                raise InputValidationError(f"{name} must be a positive integer")

        if not isinstance(self.reference_ids, (tuple, list)):
            raise InputValidationError("reference_ids must be a list of artifact IDs")
        references = tuple(self.reference_ids)
        if any(not isinstance(value, str) or not _ARTIFACT_ID.fullmatch(value) for value in references):
            raise InputValidationError(
                "reference_ids must contain stable artifact IDs such as art_<32 lowercase hex characters>"
            )
        if len(set(references)) != len(references):
            raise InputValidationError("reference_ids must not contain duplicates")
        object.__setattr__(self, "reference_ids", references)

        if not isinstance(self.reference_roles, (tuple, list)):
            raise InputValidationError("reference_roles must be a list of roles")
        roles = tuple(self.reference_roles)
        if roles and len(roles) != len(references):
            raise InputValidationError(
                "reference_roles must be empty or match reference_ids positionally"
            )
        if any(
            not isinstance(role, str) or role not in {"reference", "source"}
            for role in roles
        ):
            raise InputValidationError(
                "reference_roles may contain only reference or source"
            )
        if roles.count("source") > 1:
            raise InputValidationError("only one source image may be edited")
        object.__setattr__(self, "reference_roles", roles)

        if not isinstance(self.output_slot, str) or not _OUTPUT_SLOT.fullmatch(self.output_slot):
            raise InputValidationError(
                "output_slot must be 1-64 ASCII letters, numbers, dots, underscores, or hyphens"
            )

        if self.operation is not None and not isinstance(self.operation, str):
            raise InputValidationError("operation must be generate or edit")
        if self.operation not in {None, "generate", "edit"}:
            raise InputValidationError("operation must be generate or edit")
        if self.operation == "edit" and roles != ("source",):
            raise InputValidationError("edit requests require exactly one source image")
        if self.operation == "generate" and "source" in roles:
            raise InputValidationError("generate requests cannot include a source image")
        if self.character_binding is not None and not isinstance(
            self.character_binding, CharacterRevisionBinding
        ):
            raise InputValidationError(
                "character_binding must be a CharacterRevisionBinding"
            )
        if self.character_binding is not None:
            effective_roles = roles or tuple("reference" for _ in references)
            if self.operation == "edit" or any(
                role != "reference" for role in effective_roles
            ):
                raise InputValidationError(
                    "Character-bound generation requests require reference roles"
                )
        if self.scene_revision_binding is not None:
            if not isinstance(self.scene_revision_binding, SceneRevisionBinding):
                raise InputValidationError(
                    "scene_revision_binding must be a SceneRevisionBinding"
                )
            if self.character_binding is None:
                raise InputValidationError(
                    "SceneRevision-bound generation requires its CharacterRevision binding"
                )
            if self.scene_revision_binding.project_id != self.character_binding.project_id:
                raise InputValidationError(
                    "SceneRevision and CharacterRevision bindings must use one Project"
                )
        scene_fields_present = any(
            value is not None
            for value in (
                self.scene_preview_digest,
                self.scene_authored_intent_digest,
                self.effective_scene_snapshot_json,
                self.prompt_review_digest,
                self.scene_effective_prompt,
                self.scene_prompt_formatter_version,
                self.scene_prompt_mode,
                self.scene_prompt_adapter_id,
                self.scene_prompt_adapter_configuration_fingerprint,
            )
        )
        if scene_fields_present and self.scene_revision_binding is None:
            raise InputValidationError("effective scene data requires a SceneRevision binding")
        for name, value in (
            ("scene_preview_digest", self.scene_preview_digest),
            ("scene_authored_intent_digest", self.scene_authored_intent_digest),
            ("prompt_review_digest", self.prompt_review_digest),
        ):
            if value is not None and (
                not isinstance(value, str) or re.fullmatch(r"[0-9a-f]{64}", value) is None
            ):
                raise InputValidationError(f"{name} must be a lowercase SHA-256 digest")
        if self.effective_scene_snapshot_json is not None:
            if not isinstance(self.effective_scene_snapshot_json, str):
                raise InputValidationError("effective scene snapshot must be canonical JSON")
            try:
                snapshot = json.loads(self.effective_scene_snapshot_json)
            except (TypeError, ValueError) as error:
                raise InputValidationError("effective scene snapshot must be valid JSON") from error
            if (
                not isinstance(snapshot, dict)
                or type(snapshot.get("format_version")) is not int
                or snapshot["format_version"] != 1
            ):
                raise InputValidationError("effective scene snapshot has an unsupported format")
            snapshot_digest = snapshot.get("snapshot_digest")
            if not isinstance(snapshot_digest, str) or re.fullmatch(
                r"[0-9a-f]{64}", snapshot_digest
            ) is None:
                raise InputValidationError("effective scene snapshot requires a SHA-256 digest")
            payload = dict(snapshot)
            payload.pop("snapshot_digest")
            snapshot_json = json.dumps(
                payload,
                ensure_ascii=False,
                sort_keys=True,
                separators=(",", ":"),
                allow_nan=False,
            )
            try:
                snapshot_bytes = snapshot_json.encode("utf-8", errors="strict")
            except UnicodeEncodeError as error:
                raise InputValidationError(
                    "effective scene snapshot must contain valid UTF-8 text"
                ) from error
            expected_snapshot_digest = hashlib.sha256(snapshot_bytes).hexdigest()
            if expected_snapshot_digest != snapshot_digest:
                raise InputValidationError("effective scene snapshot digest does not match its content")
            binding = self.scene_revision_binding
            if (
                snapshot.get("scene_id") != binding.scene_id
                or snapshot.get("scene_revision_id") != binding.revision_id
            ):
                raise InputValidationError("effective scene snapshot does not match its scene binding")
            object.__setattr__(
                self,
                "effective_scene_snapshot_json",
                json.dumps(
                    snapshot,
                    ensure_ascii=False,
                    sort_keys=True,
                    separators=(",", ":"),
                    allow_nan=False,
                ),
            )

    @classmethod
    def from_dict(cls, value: object) -> GenerationRequest:
        """Rebuild a request from its persisted JSON fields."""
        if not isinstance(value, Mapping):
            raise InputValidationError("generation request must be an object")
        fields = {
            "prompt",
            "seed",
            "width",
            "height",
            "reference_ids",
            "reference_roles",
            "output_slot",
            "operation",
            "character_binding",
            "prompt_override",
            "scene_revision_binding",
            "scene_preview_digest",
            "scene_authored_intent_digest",
            "effective_scene_snapshot",
            "prompt_review_digest",
            "scene_effective_prompt",
            "scene_prompt_formatter_version",
            "scene_prompt_mode",
            "scene_prompt_adapter_id",
            "scene_prompt_adapter_configuration_fingerprint",
        }
        if set(value) - fields:
            raise InputValidationError("generation request contains unknown fields")
        binding_value = value.get("character_binding")
        binding = (
            None
            if binding_value is None
            else CharacterRevisionBinding.from_dict(binding_value)
        )
        scene_binding_value = value.get("scene_revision_binding")
        scene_binding = (
            None
            if scene_binding_value is None
            else SceneRevisionBinding.from_dict(scene_binding_value)
        )
        snapshot_value = value.get("effective_scene_snapshot")
        try:
            snapshot_json = (
                None
                if snapshot_value is None
                else json.dumps(
                    snapshot_value,
                    ensure_ascii=False,
                    sort_keys=True,
                    separators=(",", ":"),
                    allow_nan=False,
                )
            )
        except (TypeError, ValueError) as error:
            raise InputValidationError(
                "effective scene snapshot must contain valid finite JSON values"
            ) from error
        return cls(
            prompt=value.get("prompt"),
            seed=value.get("seed"),
            width=value.get("width", 64),
            height=value.get("height", 64),
            reference_ids=value.get("reference_ids", ()),
            reference_roles=value.get("reference_roles", ()),
            output_slot=value.get("output_slot", "primary"),
            operation=value.get("operation"),
            character_binding=binding,
            prompt_override=value.get("prompt_override"),
            scene_revision_binding=scene_binding,
            scene_preview_digest=value.get("scene_preview_digest"),
            scene_authored_intent_digest=value.get("scene_authored_intent_digest"),
            effective_scene_snapshot_json=snapshot_json,
            prompt_review_digest=value.get("prompt_review_digest"),
            scene_effective_prompt=value.get("scene_effective_prompt"),
            scene_prompt_formatter_version=value.get("scene_prompt_formatter_version"),
            scene_prompt_mode=value.get("scene_prompt_mode"),
            scene_prompt_adapter_id=value.get("scene_prompt_adapter_id"),
            scene_prompt_adapter_configuration_fingerprint=value.get(
                "scene_prompt_adapter_configuration_fingerprint"
            ),
        )

    def to_dict(self) -> dict[str, object]:
        """Return the stable, JSON-compatible representation used for hashing."""
        payload: dict[str, object] = {
            "prompt": self.prompt,
            "seed": self.seed,
            "width": self.width,
            "height": self.height,
            "reference_ids": list(self.reference_ids),
            "output_slot": self.output_slot,
        }
        if any(role != "reference" for role in self.reference_roles):
            payload["reference_roles"] = list(self.reference_roles)
        if self.character_binding is not None:
            payload["character_binding"] = self.character_binding.to_dict()
        if self.prompt_override is not None:
            payload["prompt_override"] = self.prompt_override
        if self.scene_revision_binding is not None:
            payload["scene_revision_binding"] = self.scene_revision_binding.to_dict()
        if self.scene_preview_digest is not None:
            payload["scene_preview_digest"] = self.scene_preview_digest
        if self.scene_authored_intent_digest is not None:
            payload["scene_authored_intent_digest"] = self.scene_authored_intent_digest
        if self.effective_scene_snapshot_json is not None:
            payload["effective_scene_snapshot"] = json.loads(
                self.effective_scene_snapshot_json
            )
        if self.prompt_review_digest is not None:
            payload["prompt_review_digest"] = self.prompt_review_digest
        if self.scene_effective_prompt is not None:
            payload["scene_effective_prompt"] = self.scene_effective_prompt
        if self.scene_prompt_formatter_version is not None:
            payload["scene_prompt_formatter_version"] = self.scene_prompt_formatter_version
        if self.scene_prompt_mode is not None:
            payload["scene_prompt_mode"] = self.scene_prompt_mode
        if self.scene_prompt_adapter_id is not None:
            payload["scene_prompt_adapter_id"] = self.scene_prompt_adapter_id
        if self.scene_prompt_adapter_configuration_fingerprint is not None:
            payload["scene_prompt_adapter_configuration_fingerprint"] = (
                self.scene_prompt_adapter_configuration_fingerprint
            )
        return payload

    @property
    def effective_scene_snapshot(self) -> Mapping[str, object] | None:
        """Return a fresh view of the immutable effective scene snapshot."""
        if self.effective_scene_snapshot_json is None:
            return None
        return json.loads(self.effective_scene_snapshot_json)

    def authored_scene_intent_digest(self) -> str:
        """Hash scene-bound fields submitted by a caller before resolution."""
        if self.scene_revision_binding is None or self.character_binding is None:
            raise InputValidationError("authored scene intent requires both scene bindings")
        payload = {
            "scene_revision_binding": self.scene_revision_binding.to_dict(),
            "character_binding": self.character_binding.to_dict(),
            "prompt_override": self.prompt_override,
            "seed": self.seed,
            "width": self.width,
            "height": self.height,
            "reference_ids": list(self.reference_ids),
            "reference_roles": (
                []
                if all(role == "reference" for role in self.reference_roles)
                else list(self.reference_roles)
            ),
            "output_slot": self.output_slot,
            "operation": None if self.operation == "generate" else self.operation,
        }
        encoded = json.dumps(
            payload,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        )
        return hashlib.sha256(encoded.encode("utf-8")).hexdigest()

    @property
    def effective_prompt(self) -> str:
        """Return the exact prompt selected for adapter admission and execution."""
        if self.scene_effective_prompt is not None:
            return self.scene_effective_prompt
        return self.prompt if self.prompt_override is None else self.prompt_override

    def canonical_json(self) -> str:
        """Serialize intent with stable key ordering and no insignificant space."""
        return json.dumps(self.to_dict(), ensure_ascii=False, sort_keys=True, separators=(",", ":"))

    def digest(self) -> str:
        """Return the SHA-256 digest bound to an idempotency key."""
        return hashlib.sha256(self.canonical_json().encode("utf-8")).hexdigest()


@dataclass(frozen=True, slots=True)
class GenerationRequestRecord:
    """Persisted identity and creation time for one immutable request value."""

    request_id: str
    request: GenerationRequest
    request_digest: str
    created_at: str

    def to_dict(self) -> dict[str, object]:
        """Return the request snapshot exposed by the local CLI."""
        return {
            "request_id": self.request_id,
            **self.request.to_dict(),
            "request_digest": self.request_digest,
            "created_at": self.created_at,
        }


@dataclass(frozen=True, slots=True)
class ResolvedReference:
    """A caller-supplied artifact ID resolved against persisted artifact data."""

    artifact_id: str
    content_sha256: str
    path: Path
    role: str = "reference"


@dataclass(frozen=True, slots=True)
class GenerationPlan:
    """Fully resolved, persisted inputs passed across the adapter boundary."""

    job_id: str
    attempt_id: str
    resolved_prompt: str
    seed: int
    width: int
    height: int
    references: tuple[ResolvedReference, ...]
    output_slot: str
    output_slot_id: str


@dataclass(frozen=True, slots=True)
class GenerationJob:
    """Persisted job with legacy and durable execution status.

    ``status`` is the legacy ``generation_jobs.status`` lifecycle value.
    ``execution_status`` is the durable queue state when its sidecar exists.
    Resource occupancy is database-wide and is exposed by provenance rather
    than this job snapshot.
    """

    job_id: str
    request_id: str
    status: str
    adapter_id: str
    adapter_configuration: Mapping[str, object]
    resolved_prompt: str
    resolved_seed: int
    validated_reference_ids: tuple[str, ...]
    output_slot: str
    output_slot_id: str
    effective_parameters: Mapping[str, object]
    created_at: str
    updated_at: str
    artifact_id: str | None = None
    max_attempts: int = 1
    fence_epoch: int = 0
    execution_status: str | None = None
    retry_eligible: bool = False
    failure_message: str | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "adapter_configuration", _freeze(self.adapter_configuration))
        object.__setattr__(self, "effective_parameters", _freeze(self.effective_parameters))

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-compatible snapshot of the durable job."""
        return {
            "job_id": self.job_id,
            "request_id": self.request_id,
            "status": self.status,
            "adapter_id": self.adapter_id,
            "adapter_configuration": _thaw(self.adapter_configuration),
            "resolved_prompt": self.resolved_prompt,
            "resolved_seed": self.resolved_seed,
            "validated_reference_ids": list(self.validated_reference_ids),
            "output_slot": self.output_slot,
            "output_slot_id": self.output_slot_id,
            "effective_parameters": _thaw(self.effective_parameters),
            "created_at": self.created_at,
            "updated_at": self.updated_at,
            "artifact_id": self.artifact_id,
            "max_attempts": self.max_attempts,
            "fence_epoch": self.fence_epoch,
            "execution_status": self.execution_status or self.status,
            "retry_eligible": self.retry_eligible,
            "failure_message": self.failure_message,
        }


@dataclass(frozen=True, slots=True)
class GenerationAttempt:
    """One concrete adapter invocation belonging to a durable generation job."""

    attempt_id: str
    job_id: str
    attempt_number: int
    status: str
    adapter_id: str
    started_at: str
    finished_at: str | None
    error_message: str | None
    owner_id: str | None = None
    claim_epoch: int = 0
    heartbeat_at: str | None = None
    lease_expires_at: str | None = None
    process_contained: bool | None = None
    containment_contract: str | None = None
    failure_class: str | None = None
    termination_proven: bool = False

    def to_dict(self) -> dict[str, object]:
        """Return an inspectable execution-attempt snapshot."""
        return {
            "attempt_id": self.attempt_id,
            "job_id": self.job_id,
            "attempt_number": self.attempt_number,
            "status": self.status,
            "adapter_id": self.adapter_id,
            "started_at": self.started_at,
            "finished_at": self.finished_at,
            "error_message": self.error_message,
            "owner_id": self.owner_id,
            "claim_epoch": self.claim_epoch,
            "heartbeat_at": self.heartbeat_at,
            "lease_expires_at": self.lease_expires_at,
            "process_contained": self.process_contained,
            "containment_contract": self.containment_contract,
            "failure_class": self.failure_class,
            "termination_proven": self.termination_proven,
        }


@dataclass(frozen=True, slots=True)
class GenerationArtifact:
    """A logical output identity and the metadata of its stored image file."""

    artifact_id: str
    job_id: str
    attempt_id: str
    output_slot_id: str
    path: str
    media_type: str
    image_format: str
    width: int
    height: int
    file_size: int
    sha256: str
    created_at: str

    def to_dict(self) -> dict[str, object]:
        """Return artifact identity and accessible image metadata."""
        return {
            "artifact_id": self.artifact_id,
            "job_id": self.job_id,
            "attempt_id": self.attempt_id,
            "output_slot_id": self.output_slot_id,
            "path": self.path,
            "media_type": self.media_type,
            "format": self.image_format,
            "width": self.width,
            "height": self.height,
            "file_size": self.file_size,
            "sha256": self.sha256,
            "created_at": self.created_at,
        }


@dataclass(frozen=True, slots=True)
class Project:
    """A named workspace that groups user-selected reference artifacts."""

    project_id: str
    name: str
    created_at: str

    def __post_init__(self) -> None:
        if not isinstance(self.project_id, str) or not _PROJECT_ID.fullmatch(
            self.project_id
        ):
            raise InputValidationError("project id is invalid")
        if not isinstance(self.name, str):
            raise InputValidationError("project name must be a string")
        normalized_name = unicodedata.normalize("NFC", self.name).strip()
        if not normalized_name or len(normalized_name) > 120:
            raise InputValidationError("project name must contain 1 to 120 characters")
        if any(unicodedata.category(character).startswith("C") for character in normalized_name):
            raise InputValidationError("project name must not contain control characters")
        if not isinstance(self.created_at, str) or not self.created_at.strip():
            raise InputValidationError("project creation time is invalid")
        object.__setattr__(self, "name", normalized_name)

    def to_dict(self) -> dict[str, str]:
        """Return the public project identity and display name."""
        return {
            "project_id": self.project_id,
            "name": self.name,
            "created_at": self.created_at,
        }


@dataclass(frozen=True, slots=True)
class ImportedArtifact:
    """An independent image identity with operator-approved import provenance."""

    artifact_id: str
    path: str
    media_type: str
    image_format: str
    width: int
    height: int
    file_size: int
    sha256: str
    created_at: str
    import_provenance: Mapping[str, object]

    def __post_init__(self) -> None:
        object.__setattr__(self, "import_provenance", _freeze(self.import_provenance))

    def to_dict(self) -> dict[str, object]:
        """Return import metadata without inventing generation identifiers."""
        return {
            "artifact_id": self.artifact_id, "origin": "imported", "path": self.path,
            "media_type": self.media_type, "format": self.image_format,
            "width": self.width, "height": self.height, "file_size": self.file_size,
            "sha256": self.sha256, "created_at": self.created_at,
            "import_provenance": _thaw(self.import_provenance),
        }


@dataclass(frozen=True, slots=True)
class ReferenceImportResult:
    """Expose the durable state of one Project reference upload operation."""

    operation_id: str
    state: Literal["committed", "pending", "abandoned", "unresolved"]
    artifact: ImportedArtifact | None = None


@dataclass(frozen=True, slots=True)
class VerifiedImageSnapshot:
    """Hold bounded image bytes verified from one authoritative file descriptor."""

    data: bytes
    media_type: str
    sha256: str


@dataclass(frozen=True, slots=True)
class ArtifactSource:
    """An ordered parent of a new artifact; reference means actual conditioning.

    Source denotes an input image being edited, derivation denotes a related
    rendition, and inspiration records creative origin without conditioning.
    Order is the source's position in the publication's source tuple.
    """

    artifact_id: str
    role: str = "reference"

    def __post_init__(self) -> None:
        if not isinstance(self.artifact_id, str) or not _ARTIFACT_ID.fullmatch(self.artifact_id):
            raise InputValidationError("lineage sources require stable artifact IDs")
        if not isinstance(self.role, str) or self.role not in {"reference", "source", "derivation", "inspiration"}:
            raise InputValidationError("unsupported artifact lineage role")

    def to_dict(self) -> dict[str, str]:
        """Serialize the parent identity and its declared relationship."""
        return {"artifact_id": self.artifact_id, "role": self.role}
