from __future__ import annotations

from dataclasses import replace
from io import BytesIO
import uuid

from PIL import Image

import pytest

from media_generation.characters import CharacterRevision, CharacterRevisionReference
from media_generation.domain import (
    CharacterRevisionBinding,
    GenerationRequest,
    SceneRevisionBinding,
)
from media_generation.scene_service import SceneService
from media_generation.service import GenerationService, Project
from test_scene_store import CREATED_AT, PROJECT_ID, _character, _store


def _store_with_published_reference(tmp_path):
    """Create a stored Character whose reference bytes pass publication checks."""
    service = GenerationService(tmp_path / "scene.sqlite3", tmp_path / "images")
    service._store.create_project(Project(PROJECT_ID, "Project A", CREATED_AT))
    image = BytesIO()
    Image.new("RGB", (1, 1), (24, 48, 72)).save(image, format="PNG")
    imported = service.import_project_reference(
        PROJECT_ID, str(uuid.uuid4()), BytesIO(image.getvalue())
    ).artifact
    assert imported is not None
    reference = CharacterRevisionReference(
        artifact_id=imported.artifact_id,
        publication_project_id=PROJECT_ID,
        artifact_digest=imported.sha256,
    )
    character = _character(service._store, tmp_path, references=(reference,))
    return service, service._store, character


def _effective_reference_roles(request: GenerationRequest) -> tuple[str, ...]:
    return request.reference_roles or tuple("reference" for _ in request.reference_ids)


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


def test_queued_scene_generation_stays_pinned_after_head_advance_and_restart(tmp_path) -> None:
    service, store, character = _store_with_published_reference(tmp_path)
    scenes = SceneService(store)
    first = scenes.create_scene(
        project_id=PROJECT_ID,
        character_id=character.character_id,
        character_revision_id=character.revision_id,
        operation_key="scene-pinned-create",
        activity="walking",
    )
    original_prompt = scenes.compile_prompt(PROJECT_ID, first.scene_id, first.revision_id)
    request = _scene_request(character, first, prompt=original_prompt)
    queued = service.enqueue("scene-generation-pinned-before-save", request)

    second = scenes.save_revision(
        project_id=PROJECT_ID,
        scene_id=first.scene_id,
        expected_current_revision_id=first.revision_id,
        character_id=character.character_id,
        character_revision_id=character.revision_id,
        operation_key="scene-pinned-second-revision",
        activity="running",
    )
    assert second.revision_id != first.revision_id
    assert scenes.compile_prompt(PROJECT_ID, first.scene_id, second.revision_id) != original_prompt

    restarted = GenerationService(store.database_path, tmp_path / "images")
    persisted = restarted._store.get_request(queued.request_id)
    assert persisted.request.scene_revision_binding == request.scene_revision_binding
    assert persisted.request.character_binding == request.character_binding
    assert persisted.request.reference_ids == request.reference_ids
    assert _effective_reference_roles(persisted.request) == _effective_reference_roles(request)
    assert persisted.request.prompt == original_prompt

    report = restarted._run_jobs(limit=1, job_id=queued.job_id)
    assert report["processed"] == 1
    completed = restarted._store.get_job(queued.job_id)
    assert completed.status == "succeeded"
    assert completed.resolved_prompt == original_prompt
    recovered_request = restarted._store.get_request(queued.request_id).request
    assert recovered_request.scene_revision_binding == request.scene_revision_binding
    assert recovered_request.scene_revision_binding.revision_id == first.revision_id
    assert recovered_request.character_binding == request.character_binding
    assert recovered_request.reference_ids == request.reference_ids
    assert _effective_reference_roles(recovered_request) == _effective_reference_roles(request)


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
