from dataclasses import FrozenInstanceError

import pytest

from media_generation.characters import (
    CharacterAttribute,
    CharacterRevision,
    CharacterRevisionReference,
    CharacterReferenceSelection,
    CharacterSelectionError,
    ImageCrop,
    ImagePreprocessing,
    require_character_creation_references,
)


def test_attributes_preserve_free_text_and_default_to_locked() -> None:
    attribute = CharacterAttribute(key="Eye Color", value="Amber, not gold.")

    assert attribute.key == "Eye Color"
    assert attribute.value == "Amber, not gold."
    assert attribute.locked is True


@pytest.mark.parametrize("value", ["", " \t\n"])
def test_attributes_reject_empty_values(value: str) -> None:
    with pytest.raises(ValueError, match="attribute value"):
        CharacterAttribute(key="Eye Color", value=value)


def test_creation_requires_at_least_one_resolved_reference() -> None:
    with pytest.raises(
        CharacterSelectionError, match="at least one eligible reference"
    ):
        require_character_creation_references(())


def test_default_preprocessing_means_full_frame_without_transforms() -> None:
    preprocessing = ImagePreprocessing()

    assert preprocessing.crop == ImageCrop(x=0, y=0, width=1, height=1)
    assert preprocessing.rotation_degrees == 0
    assert preprocessing.flip_horizontal is False


def test_preprocessing_accepts_normalized_crop_and_clockwise_quarter_turn() -> None:
    preprocessing = ImagePreprocessing(
        crop=ImageCrop(x=0.1, y=0.2, width=0.5, height=0.6),
        rotation_degrees=270,
        flip_horizontal=True,
    )

    assert preprocessing.crop.x == 0.1
    assert preprocessing.crop.y == 0.2
    assert preprocessing.crop.width == 0.5
    assert preprocessing.crop.height == 0.6
    assert preprocessing.rotation_degrees == 270
    assert preprocessing.flip_horizontal is True


@pytest.mark.parametrize(
    "crop",
    [
        (-0.01, 0, 1, 1),
        (0, 0.21, 1, 0.8),
        (0, 0, 0, 1),
        (0, 0, float("nan"), 1),
        (0, 0, 1, float("inf")),
    ],
)
def test_crop_rejects_values_outside_normalized_frame(crop: tuple[float, ...]) -> None:
    with pytest.raises(ValueError):
        ImageCrop(*crop)


@pytest.mark.parametrize("rotation", [-90, 45, 360, True])
def test_preprocessing_rejects_unsupported_rotation(rotation: int) -> None:
    with pytest.raises(ValueError):
        ImagePreprocessing(rotation_degrees=rotation)


def test_revision_copies_nested_collections_and_is_immutable() -> None:
    attributes = [CharacterAttribute(key="species", value="fox")]
    references = [
        CharacterRevisionReference(
            artifact_id="artifact-1",
            publication_project_id="project-a",
            artifact_digest="a" * 64,
        )
    ]
    revision = CharacterRevision(
        revision_id="revision-1",
        character_id="character-1",
        revision_number=1,
        predecessor_revision_id=None,
        creation_project_id="project-a",
        created_at="2026-12-04T12:00:00Z",
        attributes=attributes,
        references=references,
        snapshot_digest="b" * 64,
        operation_key="operation-1",
        operation_kind="create",
        mutation_request_digest="c" * 64,
    )

    attributes.append(CharacterAttribute(key="new", value="later"))
    references.clear()

    assert len(revision.attributes) == 1
    assert len(revision.references) == 1
    with pytest.raises(FrozenInstanceError):
        revision.revision_number = 2  # type: ignore[misc]


def test_revision_rejects_duplicate_artifact_references() -> None:
    reference = CharacterRevisionReference(
        artifact_id="artifact-1",
        publication_project_id="project-a",
        artifact_digest="a" * 64,
    )

    with pytest.raises(ValueError, match="duplicate"):
        CharacterRevision(
            revision_id="revision-1",
            character_id="character-1",
            revision_number=1,
            predecessor_revision_id=None,
            creation_project_id="project-a",
            created_at="2026-12-04T12:00:00Z",
            attributes=(),
            references=(reference, reference),
            snapshot_digest="b" * 64,
            operation_key="operation-1",
            operation_kind="create",
            mutation_request_digest="c" * 64,
        )


def test_revision_rejects_case_insensitive_duplicate_attribute_keys() -> None:
    with pytest.raises(ValueError, match="duplicate"):
        CharacterRevision(
            revision_id="revision-1",
            character_id="character-1",
            revision_number=1,
            predecessor_revision_id=None,
            creation_project_id="project-a",
            created_at="2026-12-04T12:00:00Z",
            attributes=(
                CharacterAttribute(key="Eye Color", value="amber"),
                CharacterAttribute(key="eye color", value="hazel"),
            ),
            references=(),
            snapshot_digest="b" * 64,
            operation_key="operation-1",
            operation_kind="create",
            mutation_request_digest="c" * 64,
        )


def test_reference_selection_does_not_accept_server_provenance() -> None:
    selection = CharacterReferenceSelection(artifact_id="artifact-1")

    assert selection.label == "reference"
    assert selection.role == "reference"
    assert selection.preprocessing == ImagePreprocessing()
    assert not hasattr(selection, "publication_project_id")
    assert not hasattr(selection, "artifact_digest")


def test_revision_public_document_omits_operation_receipt_internals() -> None:
    revision = CharacterRevision(
        revision_id="revision-1",
        character_id="character-1",
        revision_number=1,
        predecessor_revision_id=None,
        creation_project_id="project-a",
        created_at="2026-12-04T12:00:00Z",
        attributes=(CharacterAttribute(key="species", value="fox"),),
        references=(
            CharacterRevisionReference(
                artifact_id="artifact-1",
                publication_project_id="project-a",
                artifact_digest="a" * 64,
            ),
        ),
        snapshot_digest="b" * 64,
        operation_key="operation-1",
        operation_kind="create",
        mutation_request_digest="c" * 64,
    )

    document = revision.to_dict()

    assert document["attributes"] == [
        {"key": "species", "value": "fox", "locked": True}
    ]
    assert document["references"][0]["label"] == "reference"
    assert "operation_key" not in document
    assert "mutation_request_digest" not in document


def test_reference_selection_rejects_source_role_and_keeps_descriptive_labels() -> None:
    selection = CharacterReferenceSelection(
        artifact_id="artifact-1", label="Mira source portrait"
    )

    assert selection.role == "reference"
    assert selection.label == "Mira source portrait"

    with pytest.raises(ValueError, match="role"):
        CharacterReferenceSelection(artifact_id="artifact-2", role="source")
    with pytest.raises(ValueError, match="role"):
        CharacterReferenceSelection(artifact_id="artifact-3", role="style")


def test_revision_reference_preserves_legacy_source_role() -> None:
    revision_reference = CharacterRevisionReference(
        artifact_id="artifact-1",
        publication_project_id="project-a",
        artifact_digest="a" * 64,
        role="source",
    )

    assert revision_reference.to_dict()["role"] == "source"


def test_historical_character_revision_allows_at_most_one_source_reference() -> None:
    source_references = (
        CharacterRevisionReference(
            artifact_id="artifact-1",
            publication_project_id="project-a",
            artifact_digest="a" * 64,
            role="source",
        ),
        CharacterRevisionReference(
            artifact_id="artifact-2",
            publication_project_id="project-a",
            artifact_digest="b" * 64,
            role="source",
        ),
    )

    with pytest.raises(ValueError, match="source"):
        CharacterRevision(
            revision_id="revision-1",
            character_id="character-1",
            revision_number=1,
            predecessor_revision_id=None,
            creation_project_id="project-a",
            created_at="2026-12-04T12:00:00Z",
            attributes=(),
            references=source_references,
            snapshot_digest="c" * 64,
            operation_key="operation-1",
            operation_kind="create",
            mutation_request_digest="d" * 64,
        )
