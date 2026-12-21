"""Coordinate Project checks, prompt compilation, and immutable scene revisions."""

from __future__ import annotations

from datetime import UTC, datetime
import hashlib
import json
from uuid import uuid4

from .characters import CharacterRevision
from .domain import CharacterRevisionBinding, InputValidationError
from .scenes import (
    EffectiveSceneSnapshot,
    Scene,
    SceneFieldState,
    SceneLockedFieldConflictError,
    SceneRevision,
    SceneNotFoundError,
    build_effective_scene_snapshot,
    compile_scene_prompt,
    scene_revision_digest,
)
from .store import SQLiteStore, SceneCreateResult


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="microseconds")


def _normalize_descriptor(value: str | None) -> str | None:
    """Store whitespace-only optional scene descriptors as absent values."""
    if value is None or not value.strip():
        return None
    return value


def _effective_state(
    state: SceneFieldState | str | None, value: str | None
) -> SceneFieldState:
    if state is None:
        return SceneFieldState.REPLACE if value is not None else SceneFieldState.INHERIT
    return SceneFieldState(state)


def _mutation_digest(
    *,
    operation_kind: str,
    project_id: str,
    scene_id: str | None,
    expected_current_revision_id: str | None,
    character_binding: CharacterRevisionBinding,
    activity: str | None,
    location: str | None,
    camera: str | None,
    lighting: str | None,
    mood: str | None,
    parent_scene_id: str | None,
    activity_state: SceneFieldState | str | None,
    location_state: SceneFieldState | str | None,
    camera_state: SceneFieldState | str | None,
    lighting_state: SceneFieldState | str | None,
    mood_state: SceneFieldState | str | None,
    expected_current_character_revision_id: str | None = None,
    planning_operation_key: str | None = None,
    planning_proposal_index: int | None = None,
) -> str:
    payload = {
        "operation_kind": operation_kind,
        "project_id": project_id,
        "scene_id": scene_id,
        "expected_current_revision_id": expected_current_revision_id,
        "character_binding": character_binding.to_dict(),
        "parent_scene_id": parent_scene_id,
        "activity": activity,
        "location": location,
        "camera": camera,
        "lighting": lighting,
        "mood": mood,
        "field_states": {
            "activity": _effective_state(activity_state, activity).value,
            "location": _effective_state(location_state, location).value,
            "camera": _effective_state(camera_state, camera).value,
            "lighting": _effective_state(lighting_state, lighting).value,
            "mood": _effective_state(mood_state, mood).value,
        },
    }
    if expected_current_character_revision_id is not None:
        payload["expected_current_character_revision_id"] = (
            expected_current_character_revision_id
        )
    if planning_operation_key is not None:
        payload["planning_operation_key"] = _validate_planning_operation_key(
            planning_operation_key
        )
        if (
            isinstance(planning_proposal_index, bool)
            or not isinstance(planning_proposal_index, int)
            or planning_proposal_index < 0
        ):
            raise ValueError("planning acceptance requires a proposal index")
        payload["planning_proposal_index"] = planning_proposal_index
    elif planning_proposal_index is not None:
        raise ValueError("proposal identity requires a planning operation")
    encoded = json.dumps(
        payload,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def _validate_operation_key(operation_key: object) -> str:
    if (
        not isinstance(operation_key, str)
        or not operation_key
        or len(operation_key) > 200
        or any(ord(character) < 33 or ord(character) > 126 for character in operation_key)
    ):
        raise InputValidationError("operation_key must be 1-200 printable ASCII characters")
    return operation_key


def _validate_planning_operation_key(operation_key: object) -> str:
    """Validate planning provenance keys under the planning request's limits."""
    if not isinstance(operation_key, str) or not 1 <= len(operation_key) <= 200:
        raise InputValidationError(
            "planning operation key must be 1-200 characters and at most 255 UTF-8 bytes"
        )
    try:
        byte_length = len(operation_key.encode("utf-8"))
    except UnicodeEncodeError as error:
        raise InputValidationError(
            "planning operation key must be valid UTF-8"
        ) from error
    if byte_length > 255:
        raise InputValidationError(
            "planning operation key must be 1-200 characters and at most 255 UTF-8 bytes"
        )
    return operation_key


class SceneService:
    """Save scene intent against explicit character revisions and stable heads."""

    def __init__(self, store: SQLiteStore) -> None:
        self._store = store

    def list_scenes(self, project_id: str) -> tuple[Scene, ...]:
        self._store.get_project(project_id)
        return self._store.list_project_scenes(project_id)

    def get_scene(self, project_id: str, scene_id: str) -> Scene:
        return self._store.get_scene(project_id, scene_id)

    def list_revisions(
        self, project_id: str, scene_id: str
    ) -> tuple[SceneRevision, ...]:
        return self._store.list_scene_revisions(project_id, scene_id)

    def get_revision(
        self, project_id: str, scene_id: str, revision_id: str
    ) -> SceneRevision:
        return self._store.get_scene_revision(project_id, scene_id, revision_id)

    def get_operation(
        self, project_id: str, operation_key: str
    ) -> SceneRevision | None:
        return self._store.get_scene_operation(project_id, operation_key)

    def create_scene_with_replay(
        self,
        *,
        project_id: str,
        character_id: str,
        character_revision_id: str,
        operation_key: str,
        activity: str | None = None,
        location: str | None = None,
        camera: str | None = None,
        lighting: str | None = None,
        mood: str | None = None,
        parent_scene_id: str | None = None,
        activity_state: SceneFieldState | str | None = None,
        location_state: SceneFieldState | str | None = None,
        camera_state: SceneFieldState | str | None = None,
        lighting_state: SceneFieldState | str | None = None,
        mood_state: SceneFieldState | str | None = None,
        expected_current_character_revision_id: str | None = None,
        planning_operation_key: str | None = None,
        planning_proposal_index: int | None = None,
        allow_new_scene: bool = True,
    ) -> SceneCreateResult:
        """Create a Scene and its first revision.

        Existing operation keys replay before the new-scene policy is checked.
        """
        operation_key = _validate_operation_key(operation_key)
        activity, location, camera, lighting, mood = (
            _normalize_descriptor(value)
            for value in (activity, location, camera, lighting, mood)
        )
        character_revision = self._store.get_character_revision(
            project_id, character_id, character_revision_id
        )
        if (
            expected_current_character_revision_id is not None
            and expected_current_character_revision_id != character_revision_id
        ):
            raise ValueError(
                "planning acceptance must pin its expected CharacterRevision"
            )
        if planning_operation_key is not None and (
            expected_current_character_revision_id is None
        ):
            raise ValueError("planning operation identity requires a current-head precondition")
        if planning_operation_key is None and planning_proposal_index is not None:
            raise ValueError("proposal identity requires a planning operation")
        binding = CharacterRevisionBinding(
            project_id,
            character_revision.character_id,
            character_revision.revision_id,
            character_revision.snapshot_digest,
        )
        mutation_digest = _mutation_digest(
            operation_kind="create",
            project_id=project_id,
            scene_id=None,
            expected_current_revision_id=None,
            expected_current_character_revision_id=(
                expected_current_character_revision_id
            ),
            planning_operation_key=planning_operation_key,
            planning_proposal_index=planning_proposal_index,
            character_binding=binding,
            activity=activity,
            location=location,
            camera=camera,
            lighting=lighting,
            mood=mood,
            parent_scene_id=parent_scene_id,
            activity_state=activity_state,
            location_state=location_state,
            camera_state=camera_state,
            lighting_state=lighting_state,
            mood_state=mood_state,
        )
        scene_id = f"scene_{uuid4().hex}"
        revision = self._build_revision(
            scene_id=scene_id,
            project_id=project_id,
            revision_id=f"scene_rev_{uuid4().hex}",
            revision_number=1,
            predecessor_revision_id=None,
            character_binding=binding,
            operation_key=operation_key,
            operation_kind="create",
            mutation_request_digest=mutation_digest,
            activity=activity,
            location=location,
            camera=camera,
            lighting=lighting,
            mood=mood,
            parent_scene_id=parent_scene_id,
            activity_state=activity_state,
            location_state=location_state,
            camera_state=camera_state,
            lighting_state=lighting_state,
            mood_state=mood_state,
        )
        scene = Scene(scene_id, project_id, revision.created_at, revision.revision_id)
        if expected_current_character_revision_id is not None:
            snapshot = build_effective_scene_snapshot(project_id, (revision,))
            self._validate_locked_scene_fields(snapshot, character_revision)
        return self._store.create_scene_with_replay(
            project_id,
            scene,
            revision,
            expected_current_character_revision_id=(
                expected_current_character_revision_id
            ),
            allow_new_scene=allow_new_scene,
        )

    def create_scene(
        self,
        *,
        project_id: str,
        character_id: str,
        character_revision_id: str,
        operation_key: str,
        activity: str | None = None,
        location: str | None = None,
        camera: str | None = None,
        lighting: str | None = None,
        mood: str | None = None,
        parent_scene_id: str | None = None,
        activity_state: SceneFieldState | str | None = None,
        location_state: SceneFieldState | str | None = None,
        camera_state: SceneFieldState | str | None = None,
        lighting_state: SceneFieldState | str | None = None,
        mood_state: SceneFieldState | str | None = None,
        expected_current_character_revision_id: str | None = None,
        planning_operation_key: str | None = None,
        planning_proposal_index: int | None = None,
    ) -> SceneRevision:
        """Create a Scene and return its committed first revision."""
        return self.create_scene_with_replay(
            project_id=project_id,
            character_id=character_id,
            character_revision_id=character_revision_id,
            operation_key=operation_key,
            activity=activity,
            location=location,
            camera=camera,
            lighting=lighting,
            mood=mood,
            parent_scene_id=parent_scene_id,
            activity_state=activity_state,
            location_state=location_state,
            camera_state=camera_state,
            lighting_state=lighting_state,
            mood_state=mood_state,
            expected_current_character_revision_id=(
                expected_current_character_revision_id
            ),
            planning_operation_key=planning_operation_key,
            planning_proposal_index=planning_proposal_index,
        ).revision

    def save_revision(
        self,
        *,
        project_id: str,
        scene_id: str,
        expected_current_revision_id: str,
        character_id: str,
        character_revision_id: str,
        operation_key: str,
        activity: str | None = None,
        location: str | None = None,
        camera: str | None = None,
        lighting: str | None = None,
        mood: str | None = None,
        parent_scene_id: str | None = None,
        activity_state: SceneFieldState | str | None = None,
        location_state: SceneFieldState | str | None = None,
        camera_state: SceneFieldState | str | None = None,
        lighting_state: SceneFieldState | str | None = None,
        mood_state: SceneFieldState | str | None = None,
    ) -> SceneRevision:
        """Append a revision from editor fields and an explicitly selected pin."""
        operation_key = _validate_operation_key(operation_key)
        activity, location, camera, lighting, mood = (
            _normalize_descriptor(value)
            for value in (activity, location, camera, lighting, mood)
        )
        character_revision = self._store.get_character_revision(
            project_id, character_id, character_revision_id
        )
        previous = self._store.get_scene_revision(
            project_id, scene_id, expected_current_revision_id
        )
        binding = CharacterRevisionBinding(
            project_id,
            character_revision.character_id,
            character_revision.revision_id,
            character_revision.snapshot_digest,
        )
        mutation_digest = _mutation_digest(
            operation_kind="revise",
            project_id=project_id,
            scene_id=scene_id,
            expected_current_revision_id=expected_current_revision_id,
            character_binding=binding,
            activity=activity,
            location=location,
            camera=camera,
            lighting=lighting,
            mood=mood,
            parent_scene_id=parent_scene_id,
            activity_state=activity_state,
            location_state=location_state,
            camera_state=camera_state,
            lighting_state=lighting_state,
            mood_state=mood_state,
        )
        revision = self._build_revision(
            scene_id=scene_id,
            project_id=project_id,
            revision_id=f"scene_rev_{uuid4().hex}",
            revision_number=previous.revision_number + 1,
            predecessor_revision_id=expected_current_revision_id,
            character_binding=binding,
            operation_key=operation_key,
            operation_kind="revise",
            mutation_request_digest=mutation_digest,
            activity=activity,
            location=location,
            camera=camera,
            lighting=lighting,
            mood=mood,
            parent_scene_id=parent_scene_id,
            activity_state=activity_state,
            location_state=location_state,
            camera_state=camera_state,
            lighting_state=lighting_state,
            mood_state=mood_state,
        )
        return self._store.append_scene_revision(
            project_id, scene_id, expected_current_revision_id, revision
        )

    def resolve_effective_scene(
        self, project_id: str, scene_revision_id: str
    ) -> EffectiveSceneSnapshot:
        """Resolve one saved revision through the current selected ancestry."""
        ancestry = self._store.get_scene_revision_ancestry(project_id, scene_revision_id)
        if not ancestry:
            raise SceneNotFoundError("the selected SceneRevision does not exist")
        selected = ancestry[0]
        binding = selected.character_binding
        character = self._store.get_character_revision(
            project_id, binding.character_id, binding.revision_id
        )
        if character.snapshot_digest != binding.revision_digest:
            raise ValueError("CharacterRevision does not match the selected SceneRevision binding")

        snapshot = build_effective_scene_snapshot(project_id, ancestry)
        self._validate_locked_scene_fields(snapshot, character)
        return snapshot

    @staticmethod
    def _validate_locked_scene_fields(
        snapshot: EffectiveSceneSnapshot, character: CharacterRevision
    ) -> None:
        """Apply D01 to structured fields without parsing arbitrary prompt text."""
        canonical_fields = {
            name.casefold(): name
            for name in ("activity", "location", "camera", "lighting", "mood")
        }
        for attribute in character.attributes:
            field_name = canonical_fields.get(attribute.key.casefold())
            if field_name is None or not attribute.locked:
                continue
            scene_value = getattr(snapshot, field_name)
            if scene_value is not None and scene_value != attribute.value:
                raise SceneLockedFieldConflictError(
                    f"effective scene field {field_name!r} conflicts with a locked character value"
                )

    def preview(
        self, project_id: str, scene_id: str, revision_id: str
    ) -> tuple[EffectiveSceneSnapshot, str]:
        """Return the resolved snapshot and prompt used for a Scene preview."""
        snapshot = self.resolve_effective_scene(project_id, revision_id)
        if snapshot.scene_id != scene_id:
            raise SceneNotFoundError("the selected SceneRevision does not belong to this Scene")
        binding = snapshot.character_binding
        character_revision = self._store.get_character_revision(
            project_id, binding.character_id, binding.revision_id
        )
        return snapshot, compile_scene_prompt(character_revision, snapshot)

    def compile_prompt(
        self, project_id: str, scene_id: str, revision_id: str
    ) -> str:
        """Compile model-facing text from a saved revision and its current ancestry."""
        _, prompt = self.preview(project_id, scene_id, revision_id)
        return prompt

    @staticmethod
    def _build_revision(
        *,
        scene_id: str,
        project_id: str,
        revision_id: str,
        revision_number: int,
        predecessor_revision_id: str | None,
        character_binding: CharacterRevisionBinding,
        operation_key: str,
        operation_kind: str,
        mutation_request_digest: str,
        activity: str | None,
        location: str | None,
        camera: str | None,
        lighting: str | None,
        mood: str | None,
        parent_scene_id: str | None,
        activity_state: SceneFieldState | str | None,
        location_state: SceneFieldState | str | None,
        camera_state: SceneFieldState | str | None,
        lighting_state: SceneFieldState | str | None,
        mood_state: SceneFieldState | str | None,
    ) -> SceneRevision:
        created_at = _now()
        digest = scene_revision_digest(
            project_id=project_id,
            scene_id=scene_id,
            character_binding=character_binding,
            activity=activity,
            location=location,
            camera=camera,
            lighting=lighting,
            mood=mood,
            parent_scene_id=parent_scene_id,
            activity_state=activity_state,
            location_state=location_state,
            camera_state=camera_state,
            lighting_state=lighting_state,
            mood_state=mood_state,
        )
        return SceneRevision(
            revision_id=revision_id,
            scene_id=scene_id,
            project_id=project_id,
            revision_number=revision_number,
            predecessor_revision_id=predecessor_revision_id,
            character_binding=character_binding,
            created_at=created_at,
            activity=activity,
            location=location,
            camera=camera,
            lighting=lighting,
            mood=mood,
            parent_scene_id=parent_scene_id,
            activity_state=activity_state,
            location_state=location_state,
            camera_state=camera_state,
            lighting_state=lighting_state,
            mood_state=mood_state,
            snapshot_digest=digest,
            operation_key=operation_key,
            operation_kind=operation_kind,
            mutation_request_digest=mutation_request_digest,
        )
