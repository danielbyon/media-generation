from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
from threading import Barrier
from uuid import uuid4

from PIL import Image
import pytest

from media_generation.characters import (
    CharacterAttribute,
    CharacterConflictError,
    CharacterReferenceSelection,
    CharacterSelectionError,
)
from media_generation.character_service import CharacterProfileService
from media_generation.domain import Project
from media_generation.service import GenerationService
from media_generation.store import SQLiteStore


CREATED_AT = "2026-12-04T12:00:00Z"
PROJECT_ID = "proj_0123456789abcdef0123456789abcdef"


def test_profile_service_rejects_creation_without_a_reference(tmp_path) -> None:
    store = SQLiteStore(tmp_path / "characters.sqlite3")
    store.create_project(
        Project(project_id=PROJECT_ID, name="Project A", created_at=CREATED_AT)
    )
    profile_service = CharacterProfileService(
        store,
        project_reference_artifacts=lambda _project_id: (),
        get_project_reference_image=lambda _project_id, _artifact_id: None,
    )

    with pytest.raises(CharacterSelectionError, match="at least one reference"):
        profile_service.create_character(
            project_id=PROJECT_ID,
            name="Mira",
            attributes=(CharacterAttribute("species", "fox"),),
            references=(),
            operation_key="create-without-reference",
        )

    assert store.list_characters() == ()


def test_profile_service_rejects_case_insensitive_duplicate_attribute_names(
    tmp_path,
) -> None:
    service, profile_service, reference = _profile_service_with_reference(tmp_path)

    with pytest.raises(ValueError, match="duplicate"):
        profile_service.create_character(
            project_id=PROJECT_ID,
            name="Mira",
            attributes=(
                CharacterAttribute("Eye Color", "amber"),
                CharacterAttribute("eye color", "hazel"),
            ),
            references=(reference,),
            operation_key="create-duplicate-attributes",
        )

    assert service._store.list_characters() == ()


def test_profile_service_creates_and_appends_complete_snapshots(tmp_path) -> None:
    _, profile_service, reference = _profile_service_with_reference(tmp_path)

    character, first = profile_service.create_character(
        project_id=PROJECT_ID,
        name="Mira",
        attributes=(CharacterAttribute("species", "fox"),),
        references=(reference,),
        operation_key="create-mira",
    )
    second = profile_service.revise_character(
        project_id=PROJECT_ID,
        character_id=character.character_id,
        expected_current_revision_id=first.revision_id,
        attributes=(CharacterAttribute("species", "red fox"),),
        references=(),
        operation_key="revise-mira",
    )

    assert character.current_revision_id == first.revision_id
    assert first.revision_number == 1
    assert second.revision_number == 2
    assert second.predecessor_revision_id == first.revision_id
    assert second.mutation_request_digest != first.mutation_request_digest
    assert len(second.snapshot_digest) == 64


def test_concurrent_same_key_creates_one_profile_and_replays_one_revision(tmp_path) -> None:
    service, profile_service, reference = _profile_service_with_reference(tmp_path)
    store = service._store
    original_find = store.find_character_operation
    barrier = Barrier(2)

    def synchronized_find(operation_key: str):
        result = original_find(operation_key)
        barrier.wait(timeout=5)
        return result

    store.find_character_operation = synchronized_find  # type: ignore[method-assign]

    def create():
        return profile_service.create_character(
            project_id=PROJECT_ID,
            name="Mira",
            attributes=(CharacterAttribute("species", "fox"),),
            references=(reference,),
            operation_key="same-operation",
        )

    with ThreadPoolExecutor(max_workers=2) as executor:
        first, second = [future.result(timeout=10) for future in (executor.submit(create), executor.submit(create))]

    assert first[0] == second[0]
    assert first[1] == second[1]
    assert store.list_character_revisions(PROJECT_ID, first[0].character_id) == (first[1],)


def test_concurrent_distinct_saves_with_same_head_have_one_winner(tmp_path) -> None:
    service, profile_service, reference = _profile_service_with_reference(tmp_path)
    store = service._store
    character, first = profile_service.create_character(
        project_id=PROJECT_ID,
        name="Mira",
        attributes=(CharacterAttribute("species", "fox"),),
        references=(reference,),
        operation_key="create-operation",
    )
    original_find = store.find_character_operation
    barrier = Barrier(2)

    def synchronized_find(operation_key: str):
        result = original_find(operation_key)
        barrier.wait(timeout=5)
        return result

    store.find_character_operation = synchronized_find  # type: ignore[method-assign]

    def revise(operation_key: str, value: str):
        try:
            return profile_service.revise_character(
                project_id=PROJECT_ID,
                character_id=character.character_id,
                expected_current_revision_id=first.revision_id,
                attributes=(CharacterAttribute("species", value),),
                references=(),
                operation_key=operation_key,
            )
        except CharacterConflictError:
            return None

    with ThreadPoolExecutor(max_workers=2) as executor:
        results = [
            future.result(timeout=10)
            for future in (
                executor.submit(revise, "save-one", "red fox"),
                executor.submit(revise, "save-two", "arctic fox"),
            )
        ]

    assert sum(result is not None for result in results) == 1
    assert len(store.list_character_revisions(PROJECT_ID, character.character_id)) == 2


def test_character_save_and_publication_can_finish_concurrently(tmp_path) -> None:
    service = GenerationService(tmp_path / "studio.sqlite3", tmp_path / "media")
    project = Project(
        project_id=PROJECT_ID,
        name="Project A",
        created_at=CREATED_AT,
    )
    service._store.create_project(project)
    original = service.import_project_reference(
        PROJECT_ID, str(uuid4()), BytesIO(_png_bytes())
    )
    artifact_id = original.artifact.artifact_id
    profiles = service.character_profiles
    character, first = profiles.create_character(
        project_id=PROJECT_ID,
        name="Mira",
        attributes=(CharacterAttribute("species", "fox"),),
        references=(CharacterReferenceSelection(artifact_id=artifact_id),),
        operation_key="create-with-reference",
    )
    barrier = Barrier(2)

    def publish_another_reference():
        barrier.wait(timeout=5)
        return service.import_project_reference(
            PROJECT_ID, str(uuid4()), BytesIO(_png_bytes())
        )

    def save_revision():
        barrier.wait(timeout=5)
        return profiles.revise_character(
            project_id=PROJECT_ID,
            character_id=character.character_id,
            expected_current_revision_id=first.revision_id,
            attributes=(CharacterAttribute("species", "red fox"),),
            references=(CharacterReferenceSelection(artifact_id=artifact_id),),
            operation_key="revise-during-publication",
        )

    with ThreadPoolExecutor(max_workers=2) as executor:
        publication_task = executor.submit(publish_another_reference)
        revision_task = executor.submit(save_revision)
        published = publication_task.result(timeout=20)
        revision = revision_task.result(timeout=20)

    assert published.artifact.artifact_id in {
        artifact.artifact_id for artifact in service.project_reference_artifacts(PROJECT_ID)
    }
    assert revision.revision_number == 2
    assert service.character_profiles.list_revisions(
        PROJECT_ID, character.character_id
    ) == (first, revision)


def _png_bytes() -> bytes:
    buffer = BytesIO()
    Image.new("RGB", (2, 2), color=(20, 90, 160)).save(buffer, format="PNG")
    return buffer.getvalue()


def _profile_service_with_reference(
    tmp_path,
) -> tuple[GenerationService, CharacterProfileService, CharacterReferenceSelection]:
    service = GenerationService(tmp_path / "studio.sqlite3", tmp_path / "media")
    service._store.create_project(
        Project(project_id=PROJECT_ID, name="Project A", created_at=CREATED_AT)
    )
    imported = service.import_project_reference(
        PROJECT_ID, str(uuid4()), BytesIO(_png_bytes())
    )
    return (
        service,
        service.character_profiles,
        CharacterReferenceSelection(artifact_id=imported.artifact.artifact_id),
    )
