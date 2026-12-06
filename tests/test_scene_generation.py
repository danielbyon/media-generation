from __future__ import annotations

from dataclasses import replace

import pytest

from media_generation.characters import CharacterRevision
from media_generation.domain import (
    CharacterRevisionBinding,
    GenerationRequest,
    SceneRevisionBinding,
)
from media_generation.scene_service import SceneService
from media_generation.service import GenerationService
from test_scene_store import PROJECT_ID, _store


def _scene_request(character, scene_revision, *, prompt, character_revision=None):
    selected = character if character_revision is None else character_revision
    return GenerationRequest(
        prompt,
        reference_ids=tuple(item.artifact_id for item in selected.references),
        reference_roles=tuple(item.role for item in selected.references),
        character_binding=CharacterRevisionBinding(
            PROJECT_ID,
            selected.character_id,
            selected.revision_id,
            selected.snapshot_digest,
        ),
        scene_revision_binding=SceneRevisionBinding(
            PROJECT_ID,
            scene_revision.scene_id,
            scene_revision.revision_id,
            scene_revision.snapshot_digest,
        ),
    )


def test_generation_persists_exact_scene_revision_binding_and_prompt(tmp_path) -> None:
    store, character = _store(tmp_path)
    scenes = SceneService(store)
    scene_revision = scenes.create_scene(
        project_id=PROJECT_ID,
        character_id=character.character_id,
        character_revision_id=character.revision_id,
        operation_key="scene-for-generation",
        activity="walking",
    )
    prompt = scenes.compile_prompt(PROJECT_ID, scene_revision.scene_id, scene_revision.revision_id)
    request = _scene_request(character, scene_revision, prompt=prompt)
    service = GenerationService(store.database_path, tmp_path / "images")

    result = service.enqueue("generate-scene-1", request)

    saved_request = service._store.get_request(result.request_id).request
    job = service._store.get_job(result.job_id)
    assert saved_request.scene_revision_binding == request.scene_revision_binding
    assert saved_request.character_binding == request.character_binding
    assert job.resolved_prompt == prompt
    with service._store._connection() as connection:
        row = connection.execute(
            "SELECT project_id, scene_id, scene_revision_id, scene_revision_digest "
            "FROM generation_scene_bindings WHERE request_id = ?",
            (result.request_id,),
        ).fetchone()
    assert tuple(row) == (
        PROJECT_ID,
        scene_revision.scene_id,
        scene_revision.revision_id,
        scene_revision.snapshot_digest,
    )


def test_generation_rejects_character_revision_that_differs_from_scene_pin(tmp_path) -> None:
    store, character = _store(tmp_path)
    scenes = SceneService(store)
    scene_revision = scenes.create_scene(
        project_id=PROJECT_ID,
        character_id=character.character_id,
        character_revision_id=character.revision_id,
        operation_key="scene-with-character-pin",
    )
    next_character = CharacterRevision(
        revision_id="character-revision-next",
        character_id=character.character_id,
        revision_number=2,
        predecessor_revision_id=character.revision_id,
        creation_project_id=PROJECT_ID,
        created_at="2026-12-05T12:01:00Z",
        attributes=character.attributes,
        references=character.references,
        snapshot_digest="f" * 64,
        operation_key="character-revision-next-op",
        operation_kind="revise",
        mutation_request_digest="e" * 64,
    )
    store.append_character_revision(
        PROJECT_ID, character.character_id, character.revision_id, next_character
    )
    service = GenerationService(store.database_path, tmp_path / "images")
    request = _scene_request(
        character,
        scene_revision,
        prompt="Character: species — fox",
        character_revision=next_character,
    )

    with pytest.raises(ValueError, match="SceneRevision binding"):
        service.enqueue("generation-wrong-character-pin", request)

    with service._store._connection() as connection:
        assert connection.execute("SELECT count(*) FROM generation_jobs").fetchone()[0] == 0
