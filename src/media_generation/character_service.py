"""Application operations for immutable Character profile revisions."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from datetime import UTC, datetime
import hashlib
import json
from uuid import uuid4

from .characters import (
    Character,
    CharacterAttribute,
    CharacterConflictError,
    CharacterMediaIntegrityError,
    CharacterNotFoundError,
    CharacterOperationConflictError,
    CharacterReferenceSelection,
    CharacterRevision,
    CharacterRevisionReference,
    CharacterSelectionError,
    require_character_creation_references,
    validate_character_attributes,
)
from .domain import GenerationArtifact, ImportedArtifact, VerifiedImageSnapshot
from .store import SQLiteStore


class CharacterProfileService:
    """Coordinate Project checks, media verification, and atomic revision writes."""

    def __init__(
        self,
        store: SQLiteStore,
        project_reference_artifacts: Callable[
            [str], Sequence[GenerationArtifact | ImportedArtifact]
        ],
        get_project_reference_image: Callable[[str, str], VerifiedImageSnapshot],
    ) -> None:
        self._store = store
        self._project_reference_artifacts = project_reference_artifacts
        self._get_project_reference_image = get_project_reference_image

    def list_characters(self) -> tuple[Character, ...]:
        return self._store.list_characters()

    def list_project_characters(self, project_id: str) -> tuple[Character, ...]:
        self._require_project(project_id)
        return self._store.list_project_characters(project_id)

    def get_character(self, project_id: str, character_id: str) -> Character:
        return self._store.get_character(project_id, character_id)

    def list_revisions(
        self, project_id: str, character_id: str
    ) -> tuple[CharacterRevision, ...]:
        return self._store.list_character_revisions(project_id, character_id)

    def get_revision(
        self, project_id: str, character_id: str, revision_id: str
    ) -> CharacterRevision:
        return self._store.get_character_revision(project_id, character_id, revision_id)

    def link_character(self, project_id: str, character_id: str) -> None:
        self._store.associate_character(project_id, character_id, _now())

    def get_operation(
        self, project_id: str, operation_key: str
    ) -> CharacterRevision | None:
        return self._store.get_character_operation(project_id, operation_key)

    def create_character(
        self,
        *,
        project_id: str,
        name: str,
        attributes: tuple[CharacterAttribute, ...],
        references: tuple[CharacterReferenceSelection, ...],
        operation_key: str,
    ) -> tuple[Character, CharacterRevision]:
        """Create a profile and save its first immutable revision.

        Repeating the same operation key and command returns the saved revision.
        Reusing that key for a different command raises an operation conflict.
        """
        self._require_project(project_id)
        attributes = validate_character_attributes(attributes)
        if not references:
            raise CharacterSelectionError(
                "Character creation requires at least one reference"
            )
        mutation_digest = mutation_request_digest(
            operation_kind="create",
            project_id=project_id,
            character_id=None,
            expected_current_revision_id=None,
            name=name,
            attributes=attributes,
            references=references,
        )
        replay = self._find_replay(operation_key, mutation_digest)
        if replay is not None:
            return self._store.get_character(project_id, replay.character_id), replay

        character_id = uuid4().hex
        revision_id = uuid4().hex
        created_at = _now()
        try:
            resolved_references = self._resolve_references(
                project_id=project_id,
                character_id=None,
                selections=references,
            )
            resolved_references = require_character_creation_references(
                resolved_references
            )
            revision = _revision(
                revision_id=revision_id,
                character_id=character_id,
                revision_number=1,
                predecessor_revision_id=None,
                creation_project_id=project_id,
                created_at=created_at,
                attributes=attributes,
                references=resolved_references,
                operation_key=operation_key,
                operation_kind="create",
                mutation_request_digest=mutation_digest,
            )
            character = Character(
                character_id=character_id,
                name=name,
                created_at=created_at,
                current_revision_id=revision_id,
            )
            saved = self._store.create_character_profile(project_id, character, revision)
            if saved.revision_id != revision_id:
                character = self._store.get_character(project_id, saved.character_id)
            return character, saved
        except (CharacterMediaIntegrityError, CharacterSelectionError) as error:
            replay = self._find_replay(operation_key, mutation_digest)
            if replay is not None:
                return self._store.get_character(project_id, replay.character_id), replay
            raise error

    def revise_character(
        self,
        *,
        project_id: str,
        character_id: str,
        expected_current_revision_id: str,
        attributes: tuple[CharacterAttribute, ...],
        references: tuple[CharacterReferenceSelection, ...],
        operation_key: str,
    ) -> CharacterRevision:
        """Append a revision only when the expected head is current.

        Repeating the same operation key and command returns the saved revision.
        A stale head or a key reused for different content raises a conflict.
        """
        attributes = validate_character_attributes(attributes)
        self._store.get_character(project_id, character_id)
        mutation_digest = mutation_request_digest(
            operation_kind="revise",
            project_id=project_id,
            character_id=character_id,
            expected_current_revision_id=expected_current_revision_id,
            name=None,
            attributes=attributes,
            references=references,
        )
        replay = self._find_replay(operation_key, mutation_digest)
        if replay is not None:
            return replay
        try:
            predecessor = self._store.get_character_revision(
                project_id, character_id, expected_current_revision_id
            )
        except CharacterNotFoundError as error:
            raise CharacterConflictError("Character revision head has changed") from error

        revision_id = uuid4().hex
        created_at = _now()
        try:
            resolved_references = self._resolve_references(
                project_id=project_id,
                character_id=character_id,
                selections=references,
            )
            revision = _revision(
                revision_id=revision_id,
                character_id=character_id,
                revision_number=predecessor.revision_number + 1,
                predecessor_revision_id=expected_current_revision_id,
                creation_project_id=project_id,
                created_at=created_at,
                attributes=attributes,
                references=resolved_references,
                operation_key=operation_key,
                operation_kind="revise",
                mutation_request_digest=mutation_digest,
            )
            return self._store.append_character_revision(
                project_id,
                character_id,
                expected_current_revision_id,
                revision,
            )
        except (CharacterMediaIntegrityError, CharacterSelectionError) as error:
            replay = self._find_replay(operation_key, mutation_digest)
            if replay is not None:
                return replay
            raise error

    def get_reference_image(
        self,
        project_id: str,
        character_id: str,
        revision_id: str,
        artifact_id: str,
    ) -> VerifiedImageSnapshot:
        reference = self._store.get_character_revision_reference(
            project_id, character_id, revision_id, artifact_id
        )
        image = self._read_verified_image(
            reference.publication_project_id, reference.artifact_id
        )
        if image.sha256 != reference.artifact_digest:
            raise CharacterMediaIntegrityError(
                "Reference image no longer matches the saved revision"
            )
        return image

    def _require_project(self, project_id: str) -> None:
        self._store.get_project(project_id)

    def _find_replay(
        self, operation_key: str, mutation_digest: str
    ) -> CharacterRevision | None:
        existing = self._store.find_character_operation(operation_key)
        if existing is None:
            return None
        if existing.mutation_request_digest != mutation_digest:
            raise CharacterOperationConflictError(
                "Idempotency key was already used for a different Character command"
            )
        return existing

    def _resolve_references(
        self,
        *,
        project_id: str,
        character_id: str | None,
        selections: tuple[CharacterReferenceSelection, ...],
    ) -> tuple[CharacterRevisionReference, ...]:
        if not selections:
            return ()
        active_ids: set[str] | None = None
        resolved: list[CharacterRevisionReference] = []
        for selection in selections:
            history = (
                None
                if character_id is None
                else self._store.get_character_history_reference(
                    project_id, character_id, selection.artifact_id
                )
            )
            if history is None:
                if active_ids is None:
                    active_ids = {
                        artifact.artifact_id
                        for artifact in self._project_reference_artifacts(project_id)
                        if isinstance(artifact, ImportedArtifact)
                    }
                if selection.artifact_id not in active_ids:
                    raise CharacterSelectionError(
                        "Reference must belong to the active Project or Character history"
                    )
                publication_project_id = project_id
                historical_digest = None
            else:
                publication_project_id = history.publication_project_id
                historical_digest = history.artifact_digest

            image = self._read_verified_image(
                publication_project_id, selection.artifact_id
            )
            if historical_digest is not None and image.sha256 != historical_digest:
                raise CharacterMediaIntegrityError(
                    "Historical reference no longer matches its saved digest"
                )
            resolved.append(
                CharacterRevisionReference(
                    artifact_id=selection.artifact_id,
                    publication_project_id=publication_project_id,
                    artifact_digest=image.sha256,
                    label=selection.label,
                    role=selection.role,
                    preprocessing=selection.preprocessing,
                )
            )
        return tuple(resolved)

    def _read_verified_image(self, project_id: str, artifact_id: str) -> VerifiedImageSnapshot:
        try:
            return self._get_project_reference_image(project_id, artifact_id)
        except Exception as error:
            raise CharacterMediaIntegrityError(
                "Reference image could not be verified against its publication"
            ) from error


def mutation_request_digest(
    *,
    operation_kind: str,
    project_id: str,
    character_id: str | None,
    expected_current_revision_id: str | None,
    name: str | None,
    attributes: tuple[CharacterAttribute, ...],
    references: tuple[CharacterReferenceSelection, ...],
) -> str:
    """Hash the normalized client command without server-resolved media data."""
    payload = {
        "operation_kind": operation_kind,
        "project_id": project_id,
        "character_id": character_id,
        "expected_current_revision_id": expected_current_revision_id,
        "name": name,
        "attributes": [
            {"key": item.key, "value": item.value, "locked": item.locked}
            for item in attributes
        ],
        "references": [
            {
                "artifact_id": item.artifact_id,
                "label": item.label,
                "role": item.role,
                "preprocessing": item.preprocessing.to_dict(),
            }
            for item in references
        ],
    }
    encoded = json.dumps(
        payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _revision(
    *,
    revision_id: str,
    character_id: str,
    revision_number: int,
    predecessor_revision_id: str | None,
    creation_project_id: str,
    created_at: str,
    attributes: tuple[CharacterAttribute, ...],
    references: tuple[CharacterRevisionReference, ...],
    operation_key: str,
    operation_kind: str,
    mutation_request_digest: str,
) -> CharacterRevision:
    if sum(reference.role == "source" for reference in references) > 1:
        raise CharacterSelectionError(
            "A Character revision can include at most one source image"
        )
    snapshot = {
        "character_id": character_id,
        "revision_number": revision_number,
        "predecessor_revision_id": predecessor_revision_id,
        "creation_project_id": creation_project_id,
        "attributes": [
            {"key": item.key, "value": item.value, "locked": item.locked}
            for item in attributes
        ],
        "references": [item.to_dict() for item in references],
    }
    encoded = json.dumps(
        snapshot, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    return CharacterRevision(
        revision_id=revision_id,
        character_id=character_id,
        revision_number=revision_number,
        predecessor_revision_id=predecessor_revision_id,
        creation_project_id=creation_project_id,
        created_at=created_at,
        attributes=attributes,
        references=references,
        snapshot_digest=hashlib.sha256(encoded).hexdigest(),
        operation_key=operation_key,
        operation_kind=operation_kind,
        mutation_request_digest=mutation_request_digest,
    )


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="milliseconds").replace("+00:00", "Z")
