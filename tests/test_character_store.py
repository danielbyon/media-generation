import pytest

from media_generation.characters import (
    Character,
    CharacterAttribute,
    CharacterConflictError,
    CharacterMediaIntegrityError,
    CharacterOperationConflictError,
    CharacterRevision,
    CharacterRevisionReference,
)
from media_generation.domain import ImportedArtifact, Project
from media_generation.store import SQLiteStore


CREATED_AT = "2026-12-04T12:00:00Z"
PROJECT_ID = "proj_0123456789abcdef0123456789abcdef"


def _revision(
    *,
    revision_id: str,
    character_id: str,
    number: int,
    predecessor: str | None,
    operation_key: str,
    mutation_digest: str = "b" * 64,
    attribute_value: str = "fox",
    creation_project_id: str = PROJECT_ID,
    references: tuple[CharacterRevisionReference, ...] = (),
) -> CharacterRevision:
    return CharacterRevision(
        revision_id=revision_id,
        character_id=character_id,
        revision_number=number,
        predecessor_revision_id=predecessor,
        creation_project_id=creation_project_id,
        created_at=CREATED_AT,
        attributes=(CharacterAttribute("species", attribute_value),),
        references=references,
        snapshot_digest="a" * 64,
        operation_key=operation_key,
        operation_kind="create" if number == 1 else "revise",
        mutation_request_digest=mutation_digest,
    )


def _store(tmp_path) -> SQLiteStore:
    store = SQLiteStore(tmp_path / "characters.sqlite3")
    store.create_project(
        Project(project_id=PROJECT_ID, name="Project A", created_at=CREATED_AT)
    )
    return store


def _publish_reference(
    store: SQLiteStore,
    tmp_path,
    *,
    project_id: str = PROJECT_ID,
    suffix: str = "1" * 32,
    digest: str = "a" * 64,
) -> CharacterRevisionReference:
    publication_id = f"pub_{suffix}"
    artifact_id = f"art_{suffix}"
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
            "reference_import_id": f"operation-{suffix}",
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
        label="portrait",
    )


def test_create_and_load_character_with_first_revision(tmp_path) -> None:
    store = _store(tmp_path)
    revision = _revision(
        revision_id="revision-1",
        character_id="character-1",
        number=1,
        predecessor=None,
        operation_key="operation-1",
        references=(_publish_reference(store, tmp_path),),
    )
    character = Character("character-1", "Mira", CREATED_AT, revision.revision_id)

    saved = store.create_character_profile(PROJECT_ID, character, revision)

    assert saved == revision
    assert store.get_character(PROJECT_ID, "character-1") == character
    assert store.list_character_revisions(PROJECT_ID, "character-1") == (revision,)
    assert [item.character_id for item in store.list_project_characters(PROJECT_ID)] == [
        "character-1"
    ]


def test_character_revision_round_trips_ordered_reference_metadata(tmp_path) -> None:
    store = _store(tmp_path)
    first = _publish_reference(store, tmp_path, suffix="1" * 32)
    second = _publish_reference(store, tmp_path, suffix="2" * 32)
    second = CharacterRevisionReference(
        artifact_id=second.artifact_id,
        publication_project_id=second.publication_project_id,
        artifact_digest=second.artifact_digest,
        label="detail",
    )
    revision = _revision(
        revision_id="revision-1",
        character_id="character-1",
        number=1,
        predecessor=None,
        operation_key="operation-1",
        references=(second, first),
    )

    store.create_character_profile(
        PROJECT_ID,
        Character("character-1", "Mira", CREATED_AT, revision.revision_id),
        revision,
    )

    saved = store.list_character_revisions(PROJECT_ID, "character-1")[0]
    assert saved.references == (second, first)


def test_initial_revision_rejects_reference_not_linked_to_active_project(tmp_path) -> None:
    store = _store(tmp_path)
    other_project_id = "proj_1123456789abcdef0123456789abcdef"
    store.create_project(Project(other_project_id, "Other project", CREATED_AT))
    reference = _publish_reference(store, tmp_path)
    revision = _revision(
        revision_id="revision-1",
        character_id="character-1",
        number=1,
        predecessor=None,
        operation_key="operation-1",
        creation_project_id=other_project_id,
        references=(reference,),
    )

    with pytest.raises(CharacterMediaIntegrityError):
        store.create_character_profile(
            other_project_id,
            Character("character-1", "Mira", CREATED_AT, revision.revision_id),
            revision,
        )


def test_append_advances_head_and_stale_head_conflicts(tmp_path) -> None:
    store = _store(tmp_path)
    first = _revision(
        revision_id="revision-1",
        character_id="character-1",
        number=1,
        predecessor=None,
        operation_key="operation-1",
        references=(_publish_reference(store, tmp_path),),
    )
    store.create_character_profile(
        PROJECT_ID,
        Character("character-1", "Mira", CREATED_AT, first.revision_id),
        first,
    )
    second = _revision(
        revision_id="revision-2",
        character_id="character-1",
        number=2,
        predecessor=first.revision_id,
        operation_key="operation-2",
        attribute_value="red fox",
    )

    assert store.append_character_revision(
        PROJECT_ID, "character-1", first.revision_id, second
    ) == second
    assert store.get_character(PROJECT_ID, "character-1").current_revision_id == second.revision_id
    assert store.list_character_revisions(PROJECT_ID, "character-1") == (first, second)

    third = _revision(
        revision_id="revision-3",
        character_id="character-1",
        number=3,
        predecessor=second.revision_id,
        operation_key="operation-3",
    )
    with pytest.raises(CharacterConflictError):
        store.append_character_revision(
            PROJECT_ID, "character-1", first.revision_id, third
        )


def test_operation_key_replays_saved_revision_after_head_advances(tmp_path) -> None:
    store = _store(tmp_path)
    first = _revision(
        revision_id="revision-1",
        character_id="character-1",
        number=1,
        predecessor=None,
        operation_key="operation-1",
        references=(_publish_reference(store, tmp_path),),
    )
    store.create_character_profile(
        PROJECT_ID,
        Character("character-1", "Mira", CREATED_AT, first.revision_id),
        first,
    )
    second = _revision(
        revision_id="revision-2",
        character_id="character-1",
        number=2,
        predecessor=first.revision_id,
        operation_key="operation-2",
    )
    store.append_character_revision(PROJECT_ID, "character-1", first.revision_id, second)
    retry = _revision(
        revision_id="candidate-retry",
        character_id="character-1",
        number=2,
        predecessor=first.revision_id,
        operation_key="operation-2",
    )

    assert store.append_character_revision(
        PROJECT_ID, "character-1", first.revision_id, retry
    ) == second

    different_intent = _revision(
        revision_id="candidate-other",
        character_id="character-1",
        number=2,
        predecessor=first.revision_id,
        operation_key="operation-2",
        mutation_digest="d" * 64,
    )
    with pytest.raises(CharacterOperationConflictError):
        store.append_character_revision(
        PROJECT_ID, "character-1", first.revision_id, different_intent
        )
