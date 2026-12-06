from __future__ import annotations

import pytest

from media_generation.scenes import SceneOperationConflictError
from media_generation.scene_service import SceneService
from test_scene_store import PROJECT_ID, _store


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
