"""Immutable character profile and reference snapshot types."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import datetime
from math import isfinite
import re
from typing import Literal


class CharacterNotFoundError(LookupError):
    """A requested profile or revision is outside the selected Project."""


class CharacterConflictError(RuntimeError):
    """A saved revision no longer matches the requested head."""


class CharacterOperationConflictError(CharacterConflictError):
    """An idempotency key already belongs to a different command."""


class CharacterSelectionError(ValueError):
    """A selected artifact is outside the active Project and Character history."""


class CharacterMediaIntegrityError(RuntimeError):
    """Stored publication metadata no longer matches verified image bytes."""


def _require_text(value: str, name: str) -> None:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be non-empty text")
    try:
        value.encode("utf-8", errors="strict")
    except UnicodeEncodeError as error:
        raise ValueError(f"{name} must be valid UTF-8 text") from error


def _require_digest(value: str, name: str) -> None:
    if not isinstance(value, str) or re.fullmatch(r"[0-9a-f]{64}", value) is None:
        raise ValueError(f"{name} must be a lowercase SHA-256 digest")


@dataclass(frozen=True, slots=True)
class Character:
    """Stable profile metadata that points to its current revision."""

    character_id: str
    name: str
    created_at: str
    current_revision_id: str

    def __post_init__(self) -> None:
        _require_text(self.character_id, "character_id")
        _require_text(self.name, "name")
        _require_timestamp(self.created_at)
        _require_text(self.current_revision_id, "current_revision_id")

    def to_dict(self) -> dict[str, str]:
        """Return the stable profile metadata used by the HTTP API."""
        return {
            "character_id": self.character_id,
            "name": self.name,
            "created_at": self.created_at,
            "current_revision_id": self.current_revision_id,
        }


@dataclass(frozen=True, slots=True)
class CharacterAttribute:
    """A free-text character field saved with each revision."""

    key: str
    value: str
    locked: bool = True

    def __post_init__(self) -> None:
        _require_text(self.key, "attribute key")
        _require_text(self.value, "attribute value")
        if not isinstance(self.locked, bool):
            raise ValueError("attribute locked state must be a boolean")

    def to_dict(self) -> dict[str, str | bool]:
        """Return the field value and its independent lock state."""
        return {"key": self.key, "value": self.value, "locked": self.locked}


def validate_character_attributes(
    attributes: Sequence[CharacterAttribute],
) -> tuple[CharacterAttribute, ...]:
    """Require nonempty values and case-insensitively unique names without renaming them."""
    values = tuple(attributes)
    if any(not isinstance(item, CharacterAttribute) for item in values):
        raise ValueError("attributes must contain CharacterAttribute values")
    normalized_keys = [item.key.casefold() for item in values]
    if len(normalized_keys) != len(set(normalized_keys)):
        raise ValueError("attribute names cannot contain case-insensitive duplicates")
    return values


@dataclass(frozen=True, slots=True)
class ImageCrop:
    """A positive rectangle measured from the image's top-left corner."""

    x: float = 0
    y: float = 0
    width: float = 1
    height: float = 1

    def __post_init__(self) -> None:
        values = (self.x, self.y, self.width, self.height)
        if any(isinstance(value, bool) or not isinstance(value, (int, float)) for value in values):
            raise ValueError("crop coordinates must be numbers")
        if not all(isfinite(value) for value in values):
            raise ValueError("crop coordinates must be finite")
        if self.x < 0 or self.y < 0 or self.width <= 0 or self.height <= 0:
            raise ValueError("crop coordinates must define a positive rectangle")
        if self.x + self.width > 1 or self.y + self.height > 1:
            raise ValueError("crop rectangle must stay within the normalized image")


@dataclass(frozen=True, slots=True)
class ImagePreprocessing:
    """Transform metadata for rotation, flip, and crop after EXIF display normalization."""

    crop: ImageCrop = field(default_factory=ImageCrop)
    rotation_degrees: int = 0
    flip_horizontal: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.crop, ImageCrop):
            raise ValueError("crop must be an ImageCrop")
        if type(self.rotation_degrees) is not int or self.rotation_degrees not in (0, 90, 180, 270):
            raise ValueError("rotation_degrees must be 0, 90, 180, or 270")
        if not isinstance(self.flip_horizontal, bool):
            raise ValueError("flip_horizontal must be a boolean")

    def to_dict(self) -> dict[str, object]:
        """Return transform metadata in the format stored with a reference."""
        return {
            "crop": {
                "x": self.crop.x,
                "y": self.crop.y,
                "width": self.crop.width,
                "height": self.crop.height,
            },
            "rotation_degrees": self.rotation_degrees,
            "flip_horizontal": self.flip_horizontal,
        }


@dataclass(frozen=True, slots=True)
class CharacterReferenceSelection:
    """A Character command's selected reference and its display metadata."""

    artifact_id: str
    label: str = "reference"
    preprocessing: ImagePreprocessing = field(default_factory=ImagePreprocessing)
    role: Literal["reference"] = "reference"

    def __post_init__(self) -> None:
        _require_text(self.artifact_id, "artifact_id")
        _require_text(self.label, "label")
        if not isinstance(self.preprocessing, ImagePreprocessing):
            raise ValueError("preprocessing must be an ImagePreprocessing")
        if self.role != "reference":
            raise ValueError("role must be 'reference'")

@dataclass(frozen=True, slots=True)
class CharacterRevisionReference:
    """A stored revision reference, including roles retained from older snapshots."""

    artifact_id: str
    publication_project_id: str
    artifact_digest: str
    label: str = "reference"
    preprocessing: ImagePreprocessing = field(default_factory=ImagePreprocessing)
    role: Literal["reference", "source"] = "reference"

    def __post_init__(self) -> None:
        _require_text(self.artifact_id, "artifact_id")
        _require_text(self.publication_project_id, "publication_project_id")
        _require_digest(self.artifact_digest, "artifact_digest")
        _require_text(self.label, "label")
        if not isinstance(self.preprocessing, ImagePreprocessing):
            raise ValueError("preprocessing must be an ImagePreprocessing")
        if not isinstance(self.role, str) or self.role not in {"reference", "source"}:
            raise ValueError("role must be 'reference' or 'source'")

    def to_dict(self) -> dict[str, object]:
        """Return the saved artifact identity, provenance, label, and transform."""
        return {
            "artifact_id": self.artifact_id,
            "publication_project_id": self.publication_project_id,
            "artifact_digest": self.artifact_digest,
            "label": self.label,
            "role": self.role,
            "preprocessing": self.preprocessing.to_dict(),
        }


def require_character_creation_references(
    references: Sequence[CharacterRevisionReference],
) -> tuple[CharacterRevisionReference, ...]:
    """Require a nonempty ordered reference list for a new character."""
    values = tuple(references)
    if not values:
        raise CharacterSelectionError(
            "Character creation requires at least one eligible reference"
        )
    if any(not isinstance(item, CharacterRevisionReference) for item in values):
        raise ValueError("references must contain CharacterRevisionReference values")
    return values


@dataclass(frozen=True, slots=True)
class CharacterRevision:
    """An immutable, ordered snapshot of a character profile."""

    revision_id: str
    character_id: str
    revision_number: int
    predecessor_revision_id: str | None
    creation_project_id: str
    created_at: str
    attributes: tuple[CharacterAttribute, ...]
    references: tuple[CharacterRevisionReference, ...]
    snapshot_digest: str
    operation_key: str
    operation_kind: str
    mutation_request_digest: str

    def __post_init__(self) -> None:
        for name in ("revision_id", "character_id", "creation_project_id", "operation_key"):
            _require_text(getattr(self, name), name)
        _require_timestamp(self.created_at)
        if type(self.revision_number) is not int or self.revision_number < 1:
            raise ValueError("revision_number must be a positive integer")
        if self.revision_number == 1 and self.predecessor_revision_id is not None:
            raise ValueError("the first revision cannot have a predecessor")
        if self.revision_number > 1:
            _require_text(self.predecessor_revision_id, "predecessor_revision_id")
        if self.operation_kind not in ("create", "revise"):
            raise ValueError("operation_kind must be 'create' or 'revise'")
        _require_digest(self.snapshot_digest, "snapshot_digest")
        _require_digest(self.mutation_request_digest, "mutation_request_digest")

        attributes = validate_character_attributes(self.attributes)
        references = tuple(self.references)
        if any(not isinstance(item, CharacterRevisionReference) for item in references):
            raise ValueError("references must contain CharacterRevisionReference values")
        artifact_ids = [reference.artifact_id for reference in references]
        if len(artifact_ids) != len(set(artifact_ids)):
            raise ValueError("revision references cannot contain a duplicate artifact")
        if sum(reference.role == "source" for reference in references) > 1:
            raise ValueError("only one source image may be edited")
        object.__setattr__(self, "attributes", attributes)
        object.__setattr__(self, "references", references)

    def to_dict(self) -> dict[str, object]:
        """Return revision contents without operation-receipt bookkeeping."""
        return {
            "revision_id": self.revision_id,
            "character_id": self.character_id,
            "revision_number": self.revision_number,
            "predecessor_revision_id": self.predecessor_revision_id,
            "creation_project_id": self.creation_project_id,
            "created_at": self.created_at,
            "attributes": [attribute.to_dict() for attribute in self.attributes],
            "references": [reference.to_dict() for reference in self.references],
            "snapshot_digest": self.snapshot_digest,
        }


def _require_timestamp(value: str) -> None:
    _require_text(value, "created_at")
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as exc:
        raise ValueError("created_at must be an ISO 8601 timestamp") from exc
    if parsed.tzinfo is None:
        raise ValueError("created_at must include a timezone")
