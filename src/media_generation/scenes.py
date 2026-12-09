"""Engine-neutral scene identity, immutable snapshots, and prompt compilation."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime
from enum import StrEnum
import hashlib
import json
import re

from .characters import CharacterRevision
from .domain import CharacterRevisionBinding, normalize_prompt_text


_DIGEST = re.compile(r"^[0-9a-f]{64}$")
_SCENE_FIELDS = ("activity", "location", "camera", "lighting", "mood")


class SceneFieldState(StrEnum):
    """Describe whether a revision inherits, replaces, or clears one scene field."""

    INHERIT = "inherit"
    REPLACE = "replace"
    CLEAR = "clear"


def _canonical_field_state(
    name: str,
    state: SceneFieldState | str | None,
    value: str | None,
) -> SceneFieldState:
    if value is not None:
        _require_text(value, name)
    if state is None:
        return SceneFieldState.REPLACE if value is not None else SceneFieldState.INHERIT
    try:
        selected = SceneFieldState(state)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{name}_state must be a supported scene field state") from error
    if selected is SceneFieldState.REPLACE and value is None:
        raise ValueError(f"{name} is required when its state is replace")
    if selected is not SceneFieldState.REPLACE and value is not None:
        raise ValueError(f"{name} must be absent unless its state is replace")
    return selected


class SceneNotFoundError(LookupError):
    """The requested Scene or revision is outside the selected Project."""


class SceneConflictError(RuntimeError):
    """The Scene head changed before a requested revision could be saved."""


class SceneOperationConflictError(SceneConflictError):
    """An operation key already belongs to different saved scene intent."""


class SceneHierarchyCycleError(SceneConflictError):
    """The selected current hierarchy or resolved ancestry contains a cycle."""


class SceneLockedFieldConflictError(SceneConflictError):
    """A structured effective scene field conflicts with a locked character value."""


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
    parent_scene_id: str | None = None,
    activity_state: SceneFieldState | str | None = None,
    location_state: SceneFieldState | str | None = None,
    camera_state: SceneFieldState | str | None = None,
    lighting_state: SceneFieldState | str | None = None,
    mood_state: SceneFieldState | str | None = None,
) -> str:
    """Hash the exact saved identity and structured values in a scene snapshot."""
    field_states = {
        name: _canonical_field_state(name, state, value).value
        for name, state, value in (
            ("activity", activity_state, activity),
            ("location", location_state, location),
            ("camera", camera_state, camera),
            ("lighting", lighting_state, lighting),
            ("mood", mood_state, mood),
        )
    }
    payload = {
        "project_id": project_id,
        "scene_id": scene_id,
        "character_binding": character_binding.to_dict(),
        "parent_scene_id": parent_scene_id,
        "activity": activity,
        "location": location,
        "camera": camera,
        "lighting": lighting,
        "mood": mood,
        "field_states": field_states,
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
    parent_scene_id: str | None = None
    activity_state: SceneFieldState | str | None = None
    location_state: SceneFieldState | str | None = None
    camera_state: SceneFieldState | str | None = None
    lighting_state: SceneFieldState | str | None = None
    mood_state: SceneFieldState | str | None = None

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
            state = _canonical_field_state(name, getattr(self, f"{name}_state"), value)
            object.__setattr__(self, f"{name}_state", state)
        if self.parent_scene_id is not None:
            _require_text(self.parent_scene_id, "parent_scene_id")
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
            parent_scene_id=self.parent_scene_id,
            activity_state=self.activity_state,
            location_state=self.location_state,
            camera_state=self.camera_state,
            lighting_state=self.lighting_state,
            mood_state=self.mood_state,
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
            "parent_scene_id": self.parent_scene_id,
            "activity": self.activity,
            "location": self.location,
            "camera": self.camera,
            "lighting": self.lighting,
            "mood": self.mood,
            "activity_state": self.activity_state.value,
            "location_state": self.location_state.value,
            "camera_state": self.camera_state.value,
            "lighting_state": self.lighting_state.value,
            "mood_state": self.mood_state.value,
            "snapshot_digest": self.snapshot_digest,
        }


@dataclass(frozen=True, slots=True)
class SceneRevisionProvenance:
    """Identify one immutable revision that contributed to effective scene intent."""

    scene_id: str
    revision_id: str
    revision_number: int
    snapshot_digest: str
    parent_scene_id: str | None

    def to_dict(self) -> dict[str, object]:
        return {
            "scene_id": self.scene_id,
            "revision_id": self.revision_id,
            "revision_number": self.revision_number,
            "snapshot_digest": self.snapshot_digest,
            "parent_scene_id": self.parent_scene_id,
        }


def _resolve_effective_scene_fields(
    ancestry: Sequence[SceneRevision],
) -> tuple[
    dict[str, str | None],
    dict[str, str | None],
    dict[str, SceneFieldState],
]:
    """Resolve field values, source revisions, and source field states."""
    if not ancestry:
        raise ValueError("Scene ancestry must contain at least one revision")

    values: dict[str, str | None] = {}
    sources: dict[str, str | None] = {}
    states: dict[str, SceneFieldState] = {}
    for name in _SCENE_FIELDS:
        for revision in ancestry:
            state = SceneFieldState(getattr(revision, f"{name}_state"))
            if state is SceneFieldState.INHERIT:
                continue
            values[name] = (
                getattr(revision, name)
                if state is SceneFieldState.REPLACE
                else None
            )
            sources[name] = revision.revision_id
            states[name] = state
            break
        else:
            values[name] = None
            sources[name] = None
            states[name] = SceneFieldState.INHERIT
    return values, sources, states


@dataclass(frozen=True, slots=True)
class EffectiveSceneSnapshot:
    """Freeze resolved fields and the revision chain used to produce them."""

    project_id: str
    scene_id: str
    scene_revision_id: str
    character_binding: CharacterRevisionBinding
    activity: str | None
    location: str | None
    camera: str | None
    lighting: str | None
    mood: str | None
    contributing_revisions: tuple[SceneRevisionProvenance, ...]
    field_sources: tuple[tuple[str, str | None], ...]
    field_states: tuple[tuple[str, SceneFieldState], ...]

    def __post_init__(self) -> None:
        for name in ("project_id", "scene_id", "scene_revision_id"):
            _require_text(getattr(self, name), name)
        for name in _SCENE_FIELDS:
            value = getattr(self, name)
            if value is not None:
                _require_text(value, name)
        if not self.contributing_revisions:
            raise ValueError("an effective scene snapshot requires revision provenance")
        root = self.contributing_revisions[0]
        if root.scene_id != self.scene_id or root.revision_id != self.scene_revision_id:
            raise ValueError("effective scene provenance must begin with its selected revision")
        if tuple(name for name, _ in self.field_sources) != _SCENE_FIELDS:
            raise ValueError("effective scene field sources must follow canonical field order")
        if tuple(name for name, _ in self.field_states) != _SCENE_FIELDS:
            raise ValueError("effective scene field states must follow canonical field order")

    def _payload(self) -> dict[str, object]:
        return {
            "format_version": 1,
            "project_id": self.project_id,
            "scene_id": self.scene_id,
            "scene_revision_id": self.scene_revision_id,
            "character_binding": self.character_binding.to_dict(),
            "activity": self.activity,
            "location": self.location,
            "camera": self.camera,
            "lighting": self.lighting,
            "mood": self.mood,
            "contributing_revisions": [item.to_dict() for item in self.contributing_revisions],
            "field_sources": dict(self.field_sources),
            "field_states": {
                name: state.value for name, state in self.field_states
            },
        }

    @property
    def snapshot_digest(self) -> str:
        encoded = json.dumps(
            self._payload(),
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        )
        return hashlib.sha256(encoded.encode("utf-8")).hexdigest()

    def to_dict(self) -> dict[str, object]:
        payload = self._payload()
        payload["snapshot_digest"] = self.snapshot_digest
        return payload


def build_effective_scene_snapshot(
    project_id: str,
    ancestry: Sequence[SceneRevision],
) -> EffectiveSceneSnapshot:
    """Build the canonical snapshot from selected-first revision ancestry."""
    values, sources, states = _resolve_effective_scene_fields(ancestry)
    selected = ancestry[0]
    return EffectiveSceneSnapshot(
        project_id=project_id,
        scene_id=selected.scene_id,
        scene_revision_id=selected.revision_id,
        character_binding=selected.character_binding,
        activity=values["activity"],
        location=values["location"],
        camera=values["camera"],
        lighting=values["lighting"],
        mood=values["mood"],
        contributing_revisions=tuple(
            SceneRevisionProvenance(
                scene_id=revision.scene_id,
                revision_id=revision.revision_id,
                revision_number=revision.revision_number,
                snapshot_digest=revision.snapshot_digest,
                parent_scene_id=revision.parent_scene_id,
            )
            for revision in ancestry
        ),
        field_sources=tuple((name, sources[name]) for name in values),
        field_states=tuple((name, states[name]) for name in _SCENE_FIELDS),
    )


def compile_scene_prompt(
    character_revision: CharacterRevision,
    scene_revision: SceneRevision | EffectiveSceneSnapshot,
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
