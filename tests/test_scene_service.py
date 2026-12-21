from __future__ import annotations

import pytest

from media_generation.character_service import CharacterProfileService
from media_generation.characters import CharacterAttribute
from media_generation.domain import InputValidationError
from media_generation.scenes import (
    SceneFieldState,
    SceneHierarchyCycleError,
    SceneLockedFieldConflictError,
    SceneNotFoundError,
    SceneOperationConflictError,
)
from media_generation.scene_service import SceneService
from media_generation.service import Project
from test_scene_store import CREATED_AT, OTHER_PROJECT_ID, PROJECT_ID, _character, _store


def test_create_scene_persists_revision_and_compiles_from_saved_character(tmp_path) -> None:
    store, character = _store(tmp_path)
    scenes = SceneService(store)

    revision = scenes.create_scene(
        project_id=PROJECT_ID,
        character_id=character.character_id,
        character_revision_id=character.revision_id,
        operation_key="create-scene-1",
        activity="walking",
        location="coastal path",
    )

    scene = store.get_scene(PROJECT_ID, revision.scene_id)
    assert scene.current_revision_id == revision.revision_id
    assert revision.character_binding.revision_id == character.revision_id
    assert scenes.compile_prompt(PROJECT_ID, revision.scene_id, revision.revision_id) == (
        "Character: species — fox\nActivity: walking\nLocation: coastal path"
    )


def test_create_operation_replays_without_creating_a_second_scene(tmp_path) -> None:
    store, character = _store(tmp_path)
    scenes = SceneService(store)
    command = {
        "project_id": PROJECT_ID,
        "character_id": character.character_id,
        "character_revision_id": character.revision_id,
        "operation_key": "create-scene-retry",
        "activity": "walking",
    }

    first = scenes.create_scene(**command)
    replay = scenes.create_scene(**command)

    assert replay == first
    assert len(store.list_project_scenes(PROJECT_ID)) == 1


def test_reusing_scene_operation_key_for_changed_intent_conflicts(tmp_path) -> None:
    store, character = _store(tmp_path)
    scenes = SceneService(store)
    base = {
        "project_id": PROJECT_ID,
        "character_id": character.character_id,
        "character_revision_id": character.revision_id,
        "operation_key": "create-scene-conflict",
    }
    scenes.create_scene(**base, activity="walking")

    with pytest.raises(SceneOperationConflictError):
        scenes.create_scene(**base, activity="running")


@pytest.mark.parametrize("operation_key", ["scene key", "scene-雪"])
def test_standalone_scene_mutation_keys_remain_printable_ascii(
    tmp_path, operation_key,
) -> None:
    store, character = _store(tmp_path)
    scenes = SceneService(store)

    with pytest.raises(InputValidationError):
        scenes.create_scene(
            project_id=PROJECT_ID,
            character_id=character.character_id,
            character_revision_id=character.revision_id,
            operation_key=operation_key,
            activity="walking",
        )

    assert store.list_project_scenes(PROJECT_ID) == ()


def test_planning_precondition_is_bound_to_scene_operation_identity(tmp_path) -> None:
    store, character = _store(tmp_path)
    scenes = SceneService(store)
    command = {
        "project_id": PROJECT_ID,
        "character_id": character.character_id,
        "character_revision_id": character.revision_id,
        "operation_key": "planned-scene-precondition",
        "activity": "walking",
        "expected_current_character_revision_id": character.revision_id,
    }

    scenes.create_scene(**command)

    with pytest.raises(SceneOperationConflictError):
        scenes.create_scene(**{**command, "expected_current_character_revision_id": None})


def test_planning_locked_field_conflict_is_rejected_before_scene_publication(tmp_path) -> None:
    store, character = _store(tmp_path)
    characters = CharacterProfileService(
        store,
        project_reference_artifacts=lambda _project_id: (),
        get_project_reference_image=lambda _project_id, _artifact_id: None,
    )
    locked = characters.revise_character(
        project_id=PROJECT_ID,
        character_id=character.character_id,
        expected_current_revision_id=character.revision_id,
        attributes=(
            CharacterAttribute("species", "fox"),
            CharacterAttribute("location", "Forest", locked=True),
        ),
        references=(),
        operation_key="planning-lock-location",
    )
    scenes = SceneService(store)

    with pytest.raises(SceneLockedFieldConflictError, match="location"):
        scenes.create_scene(
            project_id=PROJECT_ID,
            character_id=character.character_id,
            character_revision_id=locked.revision_id,
            expected_current_character_revision_id=locked.revision_id,
            operation_key="planning-conflicting-location",
            location="Beach",
        )

    assert store.list_project_scenes(PROJECT_ID) == ()
    assert scenes.get_operation(PROJECT_ID, "planning-conflicting-location") is None


def test_save_revision_uses_explicit_head_and_character_revision(tmp_path) -> None:
    store, character = _store(tmp_path)
    scenes = SceneService(store)
    first = scenes.create_scene(
        project_id=PROJECT_ID,
        character_id=character.character_id,
        character_revision_id=character.revision_id,
        operation_key="create-scene-save",
        activity="walking",
    )

    second = scenes.save_revision(
        project_id=PROJECT_ID,
        scene_id=first.scene_id,
        expected_current_revision_id=first.revision_id,
        character_id=character.character_id,
        character_revision_id=character.revision_id,
        operation_key="revise-scene-save",
        activity="running",
        camera="wide",
    )

    assert second.revision_number == 2
    assert second.predecessor_revision_id == first.revision_id
    assert store.get_scene(PROJECT_ID, first.scene_id).current_revision_id == second.revision_id
    assert store.list_scene_revisions(PROJECT_ID, first.scene_id) == (first, second)


def test_effective_scene_resolves_field_states_and_records_provenance(tmp_path) -> None:
    store, character = _store(tmp_path)
    scenes = SceneService(store)
    parent = scenes.create_scene(
        project_id=PROJECT_ID,
        character_id=character.character_id,
        character_revision_id=character.revision_id,
        operation_key="parent-create",
        activity="walking",
        location="Forest",
    )
    child = scenes.create_scene(
        project_id=PROJECT_ID,
        character_id=character.character_id,
        character_revision_id=character.revision_id,
        operation_key="child-create",
        parent_scene_id=parent.scene_id,
        activity="running",
        location_state=SceneFieldState.CLEAR,
    )

    snapshot = scenes.resolve_effective_scene(PROJECT_ID, child.revision_id)
    payload = snapshot.to_dict()

    assert payload["activity"] == "running"
    assert payload["location"] is None
    assert payload["field_sources"]["activity"] == child.revision_id
    assert payload["field_sources"]["location"] == child.revision_id
    assert payload["field_states"] == {
        "activity": "replace",
        "location": "clear",
        "camera": "inherit",
        "lighting": "inherit",
        "mood": "inherit",
    }
    assert [item["revision_id"] for item in payload["contributing_revisions"]] == [
        child.revision_id,
        parent.revision_id,
    ]
    stored = store.get_scene_revision(PROJECT_ID, child.scene_id, child.revision_id)
    assert stored.parent_scene_id == parent.scene_id
    assert stored.location_state is SceneFieldState.CLEAR


def test_locked_scene_field_uses_exact_casefolded_key_and_allows_optional_clear(tmp_path) -> None:
    store, character = _store(tmp_path)
    characters = CharacterProfileService(
        store,
        project_reference_artifacts=lambda _project_id: (),
        get_project_reference_image=lambda _project_id, _artifact_id: None,
    )
    locked = characters.revise_character(
        project_id=PROJECT_ID,
        character_id=character.character_id,
        expected_current_revision_id=character.revision_id,
        attributes=(
            CharacterAttribute("species", "fox"),
            CharacterAttribute("LOCATION", "Forest", locked=True),
            CharacterAttribute("mood", "cheerful", locked=False),
            CharacterAttribute("location.temperature", "warm", locked=True),
        ),
        references=(),
        operation_key="lock-location",
    )
    scenes = SceneService(store)
    matching = scenes.create_scene(
        project_id=PROJECT_ID,
        character_id=character.character_id,
        character_revision_id=locked.revision_id,
        operation_key="locked-location-match",
        location="Forest",
        mood="somber",
    )
    assert scenes.resolve_effective_scene(PROJECT_ID, matching.revision_id).location == "Forest"
    assert scenes.resolve_effective_scene(PROJECT_ID, matching.revision_id).mood == "somber"

    parent = scenes.create_scene(
        project_id=PROJECT_ID,
        character_id=character.character_id,
        character_revision_id=locked.revision_id,
        operation_key="locked-parent",
        location="Beach",
    )

    with pytest.raises(SceneLockedFieldConflictError):
        scenes.resolve_effective_scene(PROJECT_ID, parent.revision_id)

    cleared = scenes.create_scene(
        project_id=PROJECT_ID,
        character_id=character.character_id,
        character_revision_id=locked.revision_id,
        operation_key="locked-clear",
        parent_scene_id=parent.scene_id,
        location_state=SceneFieldState.CLEAR,
    )
    assert scenes.resolve_effective_scene(PROJECT_ID, cleared.revision_id).location is None

    relaxed = characters.revise_character(
        project_id=PROJECT_ID,
        character_id=character.character_id,
        expected_current_revision_id=locked.revision_id,
        attributes=(
            CharacterAttribute("species", "fox"),
            CharacterAttribute("LOCATION", "Forest", locked=False),
            CharacterAttribute("mood", "cheerful", locked=False),
            CharacterAttribute("location.temperature", "warm", locked=True),
        ),
        references=(),
        operation_key="relax-location-lock",
    )
    relaxed_scene = scenes.create_scene(
        project_id=PROJECT_ID,
        character_id=character.character_id,
        character_revision_id=relaxed.revision_id,
        operation_key="relaxed-location-scene",
        location="Beach",
    )
    assert relaxed.revision_id != locked.revision_id
    assert scenes.resolve_effective_scene(PROJECT_ID, relaxed_scene.revision_id).location == "Beach"
    with pytest.raises(SceneLockedFieldConflictError):
        scenes.resolve_effective_scene(PROJECT_ID, parent.revision_id)


def test_current_hierarchy_validation_allows_valid_edit_but_rejects_old_cycle_on_resolve(
    tmp_path,
) -> None:
    store, character = _store(tmp_path)
    scenes = SceneService(store)
    scene_b = scenes.create_scene(
        project_id=PROJECT_ID,
        character_id=character.character_id,
        character_revision_id=character.revision_id,
        operation_key="scene-b-create",
    )
    scene_a = scenes.create_scene(
        project_id=PROJECT_ID,
        character_id=character.character_id,
        character_revision_id=character.revision_id,
        operation_key="scene-a-create",
        parent_scene_id=scene_b.scene_id,
    )

    with pytest.raises(SceneHierarchyCycleError):
        scenes.save_revision(
            project_id=PROJECT_ID,
            scene_id=scene_b.scene_id,
            expected_current_revision_id=scene_b.revision_id,
            character_id=character.character_id,
            character_revision_id=character.revision_id,
            operation_key="scene-b-cycle",
            parent_scene_id=scene_a.scene_id,
        )

    scene_a_without_parent = scenes.save_revision(
        project_id=PROJECT_ID,
        scene_id=scene_a.scene_id,
        expected_current_revision_id=scene_a.revision_id,
        character_id=character.character_id,
        character_revision_id=character.revision_id,
        operation_key="scene-a-unlink",
        parent_scene_id=None,
    )
    scene_b_with_parent = scenes.save_revision(
        project_id=PROJECT_ID,
        scene_id=scene_b.scene_id,
        expected_current_revision_id=scene_b.revision_id,
        character_id=character.character_id,
        character_revision_id=character.revision_id,
        operation_key="scene-b-link",
        parent_scene_id=scene_a.scene_id,
    )

    assert scenes.resolve_effective_scene(PROJECT_ID, scene_a_without_parent.revision_id)
    assert store.get_scene(PROJECT_ID, scene_b.scene_id).current_revision_id == (
        scene_b_with_parent.revision_id
    )
    with pytest.raises(SceneHierarchyCycleError):
        scenes.resolve_effective_scene(PROJECT_ID, scene_a.revision_id)


@pytest.mark.parametrize("parent_kind", ["nonexistent", "cross-project"])
def test_revision_rejects_parent_outside_project_without_committing(
    tmp_path, parent_kind: str
) -> None:
    store, character = _store(tmp_path)
    scenes = SceneService(store)
    child = scenes.create_scene(
        project_id=PROJECT_ID,
        character_id=character.character_id,
        character_revision_id=character.revision_id,
        operation_key=f"invalid-parent-child-{parent_kind}",
        activity="standing",
    )

    if parent_kind == "nonexistent":
        from uuid import uuid4

        parent_scene_id = f"scene_{uuid4().hex}"
    else:
        store.create_project(Project(OTHER_PROJECT_ID, "Other Project", CREATED_AT))
        other_character = _character(store, tmp_path, project_id=OTHER_PROJECT_ID)
        other_parent = scenes.create_scene(
            project_id=OTHER_PROJECT_ID,
            character_id=other_character.character_id,
            character_revision_id=other_character.revision_id,
            operation_key="cross-project-parent-create",
            activity="walking",
        )
        parent_scene_id = other_parent.scene_id

    with pytest.raises(SceneNotFoundError):
        scenes.save_revision(
            project_id=PROJECT_ID,
            scene_id=child.scene_id,
            expected_current_revision_id=child.revision_id,
            character_id=character.character_id,
            character_revision_id=character.revision_id,
            operation_key=f"invalid-parent-revision-{parent_kind}",
            parent_scene_id=parent_scene_id,
        )

    assert store.get_scene(PROJECT_ID, child.scene_id).current_revision_id == child.revision_id
    assert store.list_scene_revisions(PROJECT_ID, child.scene_id) == (child,)
    assert scenes.get_operation(PROJECT_ID, f"invalid-parent-revision-{parent_kind}") is None
