from __future__ import annotations

import sqlite3

import pytest

from media_generation.characters import (
    Character,
    CharacterAttribute,
    CharacterRevision,
    CharacterRevisionReference,
)
from media_generation.domain import CharacterRevisionBinding
from media_generation.domain import ImportedArtifact
from media_generation.scenes import (
    Scene,
    SceneConflictError,
    SceneOperationConflictError,
    SceneRevision,
    scene_revision_digest,
)
from media_generation.service import Project
from media_generation.store import SQLiteStore


PROJECT_ID = "proj_0123456789abcdef0123456789abcdef"
OTHER_PROJECT_ID = "proj_1123456789abcdef0123456789abcdef"
CREATED_AT = "2026-12-05T12:00:00Z"


def _reference(store: SQLiteStore, tmp_path, project_id: str) -> CharacterRevisionReference:
    suffix = project_id[5] * 32
    publication_id = f"pub_{suffix}"
    artifact_id = f"art_{suffix}"
    digest = "c" * 64
    store.create_publication(
        {
            "publication_id": publication_id,
            "artifact_id": artifact_id,
            "root": str(tmp_path / "media"),
            "root_dev": 1,
            "root_ino": 2,
            "root_token": "root-token",
            "stage_name": f".{publication_id}.stage",
            "stage_dev": None,
            "stage_ino": None,
            "final_name": None,
            "state": "allocated",
            "job_id": None,
            "attempt_id": None,
            "artifact_json": None,
            "sources_json": "[]",
            "created_at": CREATED_AT,
            "error": None,
            "project_id": project_id,
            "reference_import_id": f"reference-{project_id}",
            "request_sha256": digest,
        }
    )
    store.mark_publication_ready(publication_id, f"{artifact_id}.png", "{}")
    store.complete_import(
        ImportedArtifact(
            artifact_id=artifact_id,
            path=f"references/{artifact_id}.png",
            media_type="image/png",
            image_format="PNG",
            width=1,
            height=1,
            file_size=68,
            sha256=digest,
            created_at=CREATED_AT,
            import_provenance={"source": "test"},
        ),
        publication_id,
        (),
        project_id=project_id,
    )
    return CharacterRevisionReference(
        artifact_id=artifact_id,
        publication_project_id=project_id,
        artifact_digest=digest,
    )


def _character(
    store: SQLiteStore,
    tmp_path,
    project_id: str = PROJECT_ID,
    *,
    references: tuple[CharacterRevisionReference, ...] | None = None,
) -> CharacterRevision:
    identity = project_id[5]
    character_id = f"character-{identity}"
    selected_references = (
        (_reference(store, tmp_path, project_id),)
        if references is None
        else references
    )
    revision = CharacterRevision(
        revision_id=f"character-revision-{identity}",
        character_id=character_id,
        revision_number=1,
        predecessor_revision_id=None,
        creation_project_id=project_id,
        created_at=CREATED_AT,
        attributes=(CharacterAttribute("species", "fox"),),
        references=selected_references,
        snapshot_digest="a" * 64,
        operation_key=f"character-create-{identity}",
        operation_kind="create",
        mutation_request_digest="b" * 64,
    )
    store.create_character_profile(
        project_id,
        Character(character_id, "Mira", CREATED_AT, revision.revision_id),
        revision,
    )
    return revision


def _revision(
    character: CharacterRevision,
    *,
    project_id: str = PROJECT_ID,
    scene_id: str = "scene-1",
    revision_id: str = "scene-revision-1",
    revision_number: int = 1,
    predecessor_revision_id: str | None = None,
    activity: str | None = None,
    operation_key: str = "scene-save-1",
    operation_kind: str = "create",
    mutation_digest: str = "d" * 64,
) -> SceneRevision:
    binding = CharacterRevisionBinding(
        project_id,
        character.character_id,
        character.revision_id,
        character.snapshot_digest,
    )
    digest = scene_revision_digest(
        project_id=project_id,
        scene_id=scene_id,
        character_binding=binding,
        activity=activity,
        location=None,
        camera=None,
        lighting=None,
        mood=None,
    )
    return SceneRevision(
        revision_id=revision_id,
        scene_id=scene_id,
        project_id=project_id,
        revision_number=revision_number,
        predecessor_revision_id=predecessor_revision_id,
        character_binding=binding,
        created_at=CREATED_AT,
        activity=activity,
        location=None,
        camera=None,
        lighting=None,
        mood=None,
        snapshot_digest=digest,
        operation_key=operation_key,
        operation_kind=operation_kind,
        mutation_request_digest=mutation_digest,
    )


def _advance_character_head(
    store: SQLiteStore, character: CharacterRevision
) -> CharacterRevision:
    revision = CharacterRevision(
        revision_id="character-revision-2",
        character_id=character.character_id,
        revision_number=2,
        predecessor_revision_id=character.revision_id,
        creation_project_id=PROJECT_ID,
        created_at=CREATED_AT,
        attributes=character.attributes,
        references=character.references,
        snapshot_digest="c" * 64,
        operation_key="character-revise-2",
        operation_kind="revise",
        mutation_request_digest="e" * 64,
    )
    return store.append_character_revision(
        PROJECT_ID, character.character_id, character.revision_id, revision
    )


def _store(
    tmp_path,
    *,
    references: tuple[CharacterRevisionReference, ...] | None = None,
) -> tuple[SQLiteStore, CharacterRevision]:
    store = SQLiteStore(tmp_path / "scene.sqlite3")
    store.create_project(Project(PROJECT_ID, "Project A", CREATED_AT))
    character = _character(store, tmp_path, references=references)
    return store, character


def test_create_and_load_scene_with_its_first_immutable_revision(tmp_path) -> None:
    store, character = _store(tmp_path)
    revision = _revision(character, activity="reading")
    scene = Scene("scene-1", PROJECT_ID, CREATED_AT, revision.revision_id)

    assert store.create_scene(PROJECT_ID, scene, revision) == revision

    assert store.get_scene(PROJECT_ID, "scene-1") == scene
    assert store.list_project_scenes(PROJECT_ID) == (scene,)
    assert store.list_scene_revisions(PROJECT_ID, "scene-1") == (revision,)
    assert store.get_scene_revision(PROJECT_ID, "scene-1", revision.revision_id) == revision


def test_failed_initial_scene_revision_insert_rolls_back_scene_and_operation(tmp_path, monkeypatch) -> None:
    store, character = _store(tmp_path)
    revision = _revision(
        character,
        scene_id="scene-failed",
        operation_key="scene-create-failed",
    )
    scene = Scene("scene-failed", PROJECT_ID, CREATED_AT, revision.revision_id)

    def fail_insert(_connection, _revision) -> None:
        raise sqlite3.IntegrityError("forced SceneRevision insert failure")

    monkeypatch.setattr(store, "_insert_scene_revision", fail_insert)
    with pytest.raises(sqlite3.IntegrityError, match="forced SceneRevision"):
        store.create_scene(PROJECT_ID, scene, revision)

    assert store.list_project_scenes(PROJECT_ID) == ()
    assert store.get_scene_operation(PROJECT_ID, "scene-create-failed") is None


def test_failed_scene_revision_insert_rolls_back_head_and_operation(tmp_path, monkeypatch) -> None:
    store, character = _store(tmp_path)
    first = _revision(character)
    store.create_scene(
        PROJECT_ID,
        Scene("scene-1", PROJECT_ID, CREATED_AT, first.revision_id),
        first,
    )
    second = _revision(
        character,
        revision_id="scene-revision-failed",
        revision_number=2,
        predecessor_revision_id=first.revision_id,
        operation_key="scene-save-failed",
        operation_kind="revise",
        mutation_digest="d" * 64,
        activity="running",
    )

    def fail_insert(_connection, _revision) -> None:
        raise sqlite3.IntegrityError("forced SceneRevision insert failure")

    monkeypatch.setattr(store, "_insert_scene_revision", fail_insert)
    with pytest.raises(sqlite3.IntegrityError, match="forced SceneRevision"):
        store.append_scene_revision(
            PROJECT_ID, "scene-1", first.revision_id, second
        )

    assert store.get_scene(PROJECT_ID, "scene-1").current_revision_id == first.revision_id
    assert store.list_scene_revisions(PROJECT_ID, "scene-1") == (first,)
    assert store.get_scene_operation(PROJECT_ID, "scene-save-failed") is None


def test_scene_revision_append_uses_head_compare_and_swap(tmp_path) -> None:
    store, character = _store(tmp_path)
    first = _revision(character)
    store.create_scene(
        PROJECT_ID,
        Scene("scene-1", PROJECT_ID, CREATED_AT, first.revision_id),
        first,
    )
    second = _revision(
        character,
        revision_id="scene-revision-2",
        revision_number=2,
        predecessor_revision_id=first.revision_id,
        activity="walking",
        operation_key="scene-save-2",
        operation_kind="revise",
        mutation_digest="e" * 64,
    )

    assert store.append_scene_revision(
        PROJECT_ID, "scene-1", first.revision_id, second
    ) == second
    assert store.get_scene(PROJECT_ID, "scene-1").current_revision_id == second.revision_id
    assert store.list_scene_revisions(PROJECT_ID, "scene-1") == (first, second)

    third = _revision(
        character,
        revision_id="scene-revision-3",
        revision_number=3,
        predecessor_revision_id=second.revision_id,
        operation_key="scene-save-3",
        operation_kind="revise",
        mutation_digest="f" * 64,
    )
    with pytest.raises(SceneConflictError, match="head"):
        store.append_scene_revision(PROJECT_ID, "scene-1", first.revision_id, third)


def test_saved_scene_operation_replays_after_the_head_moves(tmp_path) -> None:
    store, character = _store(tmp_path)
    first = _revision(character)
    store.create_scene(
        PROJECT_ID,
        Scene("scene-1", PROJECT_ID, CREATED_AT, first.revision_id),
        first,
    )
    second = _revision(
        character,
        revision_id="scene-revision-2",
        revision_number=2,
        predecessor_revision_id=first.revision_id,
        activity="walking",
        operation_key="scene-save-2",
        operation_kind="revise",
        mutation_digest="e" * 64,
    )
    store.append_scene_revision(PROJECT_ID, "scene-1", first.revision_id, second)

    assert store.get_scene_operation(PROJECT_ID, "scene-save-1") == first


def test_planning_acceptance_replays_after_character_head_advances(tmp_path) -> None:
    store, character = _store(tmp_path)
    accepted = _revision(character, scene_id="scene-planned", operation_key="plan-1")
    scene = Scene("scene-planned", PROJECT_ID, CREATED_AT, accepted.revision_id)

    store.create_scene(
        PROJECT_ID,
        scene,
        accepted,
        expected_current_character_revision_id=character.revision_id,
    )
    _advance_character_head(store, character)

    replay = store.create_scene(
        PROJECT_ID,
        scene,
        accepted,
        expected_current_character_revision_id=character.revision_id,
    )

    assert replay == accepted
    assert store.list_project_scenes(PROJECT_ID) == (scene,)
    assert store.list_scene_revisions(PROJECT_ID, scene.scene_id) == (accepted,)


def test_new_planning_acceptance_rejects_stale_character_head_atomically(tmp_path) -> None:
    store, character = _store(tmp_path)
    _advance_character_head(store, character)
    candidate = _revision(
        character, scene_id="scene-stale-plan", operation_key="plan-stale"
    )

    with pytest.raises(SceneConflictError, match="CharacterRevision head"):
        store.create_scene(
            PROJECT_ID,
            Scene("scene-stale-plan", PROJECT_ID, CREATED_AT, candidate.revision_id),
            candidate,
            expected_current_character_revision_id=character.revision_id,
        )

    assert store.list_project_scenes(PROJECT_ID) == ()
    assert store.get_scene_operation(PROJECT_ID, "plan-stale") is None


def test_manual_scene_creation_keeps_explicit_historical_character_revision(tmp_path) -> None:
    store, character = _store(tmp_path)
    _advance_character_head(store, character)
    historical = _revision(
        character, scene_id="scene-history", operation_key="manual-history"
    )
    scene = Scene("scene-history", PROJECT_ID, CREATED_AT, historical.revision_id)

    assert store.create_scene(PROJECT_ID, scene, historical) == historical
    assert store.get_scene(PROJECT_ID, scene.scene_id) == scene


def test_planning_acceptance_uses_project_character_association(tmp_path) -> None:
    store, character = _store(tmp_path)
    store.create_project(Project(OTHER_PROJECT_ID, "Project B", CREATED_AT))
    store.associate_character(OTHER_PROJECT_ID, character.character_id, CREATED_AT)
    accepted = _revision(
        character,
        project_id=OTHER_PROJECT_ID,
        scene_id="scene-linked-twice",
        operation_key="plan-linked-twice",
    )
    scene = Scene("scene-linked-twice", OTHER_PROJECT_ID, CREATED_AT, accepted.revision_id)

    assert (
        store.create_scene(
            OTHER_PROJECT_ID,
            scene,
            accepted,
            expected_current_character_revision_id=character.revision_id,
        )
        == accepted
    )


def test_operation_key_cannot_be_reused_for_different_scene_content(tmp_path) -> None:
    store, character = _store(tmp_path)
    first = _revision(character)
    store.create_scene(
        PROJECT_ID,
        Scene("scene-1", PROJECT_ID, CREATED_AT, first.revision_id),
        first,
    )
    changed = _revision(character, activity="different", mutation_digest="0" * 64)

    with pytest.raises(SceneOperationConflictError):
        store.create_scene(
            PROJECT_ID,
            Scene("scene-1", PROJECT_ID, CREATED_AT, changed.revision_id),
            changed,
        )


def test_scene_cannot_pin_character_revision_from_an_unlinked_project(tmp_path) -> None:
    store, character = _store(tmp_path)
    store.create_project(Project(OTHER_PROJECT_ID, "Project B", CREATED_AT))
    other_character = _character(store, tmp_path, OTHER_PROJECT_ID)
    revision = _revision(character, project_id=PROJECT_ID)
    wrong_binding = CharacterRevisionBinding(
        PROJECT_ID,
        other_character.character_id,
        other_character.revision_id,
        other_character.snapshot_digest,
    )
    revision = SceneRevision(
        revision_id=revision.revision_id,
        scene_id=revision.scene_id,
        project_id=PROJECT_ID,
        revision_number=1,
        predecessor_revision_id=None,
        character_binding=wrong_binding,
        created_at=CREATED_AT,
        activity=None,
        location=None,
        camera=None,
        lighting=None,
        mood=None,
        snapshot_digest=scene_revision_digest(
            project_id=PROJECT_ID,
            scene_id="scene-1",
            character_binding=wrong_binding,
            activity=None,
            location=None,
            camera=None,
            lighting=None,
            mood=None,
        ),
        operation_key="scene-wrong-character",
        operation_kind="create",
        mutation_request_digest="d" * 64,
    )

    with pytest.raises(ValueError, match="CharacterRevision"):
        store.create_scene(
            PROJECT_ID,
            Scene("scene-1", PROJECT_ID, CREATED_AT, revision.revision_id),
            revision,
        )


def test_scene_revisions_reject_direct_mutation_and_deletion(tmp_path) -> None:
    store, character = _store(tmp_path)
    revision = _revision(character)
    store.create_scene(
        PROJECT_ID,
        Scene("scene-1", PROJECT_ID, CREATED_AT, revision.revision_id),
        revision,
    )

    with pytest.raises(sqlite3.IntegrityError, match="immutable"):
        with store._connection(transaction=True) as connection:
            connection.execute(
                "UPDATE scene_revisions SET activity = 'changed' WHERE revision_id = ?",
                (revision.revision_id,),
            )
    with pytest.raises(sqlite3.IntegrityError, match="immutable"):
        with store._connection(transaction=True) as connection:
            connection.execute(
                "DELETE FROM scene_revisions WHERE revision_id = ?",
                (revision.revision_id,),
            )
