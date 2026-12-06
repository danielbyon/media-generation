"""Engine-neutral scene identity, immutable snapshots, and prompt compilation."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
import hashlib
import json
import re

from .characters import CharacterRevision
from .domain import CharacterRevisionBinding, normalize_prompt_text


_DIGEST = re.compile(r"^[0-9a-f]{64}$")
_SCENE_FIELDS = ("activity", "location", "camera", "lighting", "mood")


class SceneNotFoundError(LookupError):
    """The requested Scene or revision is outside the selected Project."""


class SceneConflictError(RuntimeError):
    """The Scene head changed before a requested revision could be saved."""


class SceneOperationConflictError(SceneConflictError):
    """An operation key already belongs to different saved scene intent."""


def _require_text(value: object, label: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{label} must be non-empty text")
    if "\x00" in value:
        raise ValueError(f"{label} must not contain NUL bytes")
    return value


def _require_timestamp(value: object) -> str:
    text = _require_text(value, "created_at")
    try:
        datetime.fromisoformat(text.replace("Z", "+00:00"))
    except ValueError as error:
        raise ValueError("created_at must be an ISO-8601 timestamp") from error
    return text


@dataclass(frozen=True, slots=True)
class Scene:
    """Stable Project-owned identity that points to its current saved revision."""

    scene_id: str
    project_id: str
    created_at: str
    current_revision_id: str

    def __post_init__(self) -> None:
        _require_text(self.scene_id, "scene_id")
        _require_text(self.project_id, "project_id")
        _require_timestamp(self.created_at)
        _require_text(self.current_revision_id, "current_revision_id")

    def to_dict(self) -> dict[str, str]:
        """Return stable scene identity without embedding mutable editor state."""
        return {
            "scene_id": self.scene_id,
            "project_id": self.project_id,
            "created_at": self.created_at,
            "current_revision_id": self.current_revision_id,
        }


def scene_revision_digest(
    *,
    project_id: str,
    scene_id: str,
    character_binding: CharacterRevisionBinding,
    activity: str | None,
    location: str | None,
    camera: str | None,
    lighting: str | None,
    mood: str | None,
) -> str:
    """Hash the exact saved identity and structured values in a scene snapshot."""
    payload = {
        "project_id": project_id,
        "scene_id": scene_id,
        "character_binding": character_binding.to_dict(),
        "activity": activity,
        "location": location,
        "camera": camera,
        "lighting": lighting,
        "mood": mood,
    }
    encoded = json.dumps(
        payload,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


@dataclass(frozen=True, slots=True)
class SceneRevision:
    """Immutable structured scene intent bound to one CharacterRevision."""

    revision_id: str
    scene_id: str
    project_id: str
    revision_number: int
    predecessor_revision_id: str | None
    character_binding: CharacterRevisionBinding
    created_at: str
    activity: str | None
    location: str | None
    camera: str | None
    lighting: str | None
    mood: str | None
    snapshot_digest: str
    operation_key: str
    operation_kind: str
    mutation_request_digest: str

    def __post_init__(self) -> None:
        for name in ("revision_id", "scene_id", "project_id", "operation_key"):
            _require_text(getattr(self, name), name)
        _require_timestamp(self.created_at)
        if type(self.revision_number) is not int or self.revision_number < 1:
            raise ValueError("revision_number must be a positive integer")
        if self.revision_number == 1 and self.predecessor_revision_id is not None:
            raise ValueError("the first SceneRevision cannot have a predecessor")
        if self.revision_number > 1 and not self.predecessor_revision_id:
            raise ValueError("a later SceneRevision requires its predecessor")
        if not isinstance(self.character_binding, CharacterRevisionBinding):
            raise ValueError("character_binding must identify a saved CharacterRevision")
        if self.character_binding.project_id != self.project_id:
            raise ValueError("CharacterRevision and SceneRevision must belong to one Project")
        if self.operation_kind not in {"create", "revise"}:
            raise ValueError("operation_kind must be create or revise")
        if self.operation_kind == "create" and self.revision_number != 1:
            raise ValueError("create operation must save the first SceneRevision")
        if self.operation_kind == "revise" and self.revision_number < 2:
            raise ValueError("revise operation must append a SceneRevision")
        for name in _SCENE_FIELDS:
            value = getattr(self, name)
            if value is not None:
                _require_text(value, name)
        for name in ("snapshot_digest", "mutation_request_digest"):
            if not isinstance(getattr(self, name), str) or not _DIGEST.fullmatch(
                getattr(self, name)
            ):
                raise ValueError(f"{name} must be a lowercase SHA-256 digest")
        expected = scene_revision_digest(
            project_id=self.project_id,
            scene_id=self.scene_id,
            character_binding=self.character_binding,
            activity=self.activity,
            location=self.location,
            camera=self.camera,
            lighting=self.lighting,
            mood=self.mood,
        )
        if self.snapshot_digest != expected:
            raise ValueError("snapshot_digest does not match the saved SceneRevision")

    def to_dict(self) -> dict[str, object]:
        """Return saved intent and its character pin, without operation bookkeeping."""
        return {
            "revision_id": self.revision_id,
            "scene_id": self.scene_id,
            "project_id": self.project_id,
            "revision_number": self.revision_number,
            "predecessor_revision_id": self.predecessor_revision_id,
            "character_binding": self.character_binding.to_dict(),
            "created_at": self.created_at,
            "activity": self.activity,
            "location": self.location,
            "camera": self.camera,
            "lighting": self.lighting,
            "mood": self.mood,
            "snapshot_digest": self.snapshot_digest,
        }


def compile_scene_prompt(
    character_revision: CharacterRevision,
    scene_revision: SceneRevision,
) -> str:
    """Build a stable prompt from one saved CharacterRevision and SceneRevision."""
    binding = scene_revision.character_binding
    if (
        character_revision.character_id != binding.character_id
        or character_revision.revision_id != binding.revision_id
        or character_revision.snapshot_digest != binding.revision_digest
    ):
        raise ValueError("CharacterRevision does not match the saved SceneRevision binding")

    parts: list[str] = []
    if character_revision.attributes:
        attributes = "; ".join(
            f"{attribute.key} — {attribute.value}"
            for attribute in character_revision.attributes
        )
        parts.append(f"Character: {attributes}")
    for name in _SCENE_FIELDS:
        value = getattr(scene_revision, name)
        if value is not None:
            parts.append(f"{name.title()}: {value}")
    return normalize_prompt_text("\n".join(parts))
