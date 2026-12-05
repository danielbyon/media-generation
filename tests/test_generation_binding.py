from __future__ import annotations

import hashlib
import json
import sqlite3
from dataclasses import replace
from io import BytesIO
from uuid import uuid4

import pytest
from PIL import Image

import media_generation.domain as domain
from media_generation.adapters import DeterministicCpuAdapter
from media_generation.batch_execution import _request_document
from media_generation.character_service import _revision as build_revision
from media_generation.characters import (
    Character,
    CharacterAttribute,
    CharacterReferenceSelection,
    CharacterRevisionReference,
    ImageCrop,
    ImagePreprocessing,
)
from media_generation.domain import GenerationRequest, ImportedArtifact, Project
from media_generation.cli import _parse_request
from media_generation.errors import InputValidationError
from media_generation.service import GenerationService
from test_cpu_adapter_support import cpu_adapter


CREATED_AT = "2026-12-04T12:00:00Z"
PROJECT_ID = "proj_0123456789abcdef0123456789abcdef"
OTHER_PROJECT_ID = "proj_1123456789abcdef0123456789abcdef"
CHARACTER_ID = "character-1"
REVISION_ID = "revision-1"
ARTIFACT_SUFFIXES = ("1" * 32, "2" * 32)


def _reference_with_role(
    artifact_id: str,
    publication_project_id: str,
    digest: str,
    role: str,
    *,
    preprocessing: ImagePreprocessing | None = None,
) -> CharacterRevisionReference:
    try:
        return CharacterRevisionReference(
            artifact_id=artifact_id,
            publication_project_id=publication_project_id,
            artifact_digest=digest,
            role=role,
            preprocessing=preprocessing or ImagePreprocessing(),
        )
    except TypeError as error:
        pytest.fail(f"CharacterRevisionReference must accept a role: {error}")


def _selection_with_role(artifact_id: str, role: str) -> CharacterReferenceSelection:
    try:
        return CharacterReferenceSelection(artifact_id=artifact_id, role=role)
    except TypeError as error:
        pytest.fail(f"CharacterReferenceSelection must accept a role: {error}")


def _binding(
    project_id: str, character_id: str, revision_id: str, revision_digest: str
):
    binding_type = getattr(domain, "CharacterRevisionBinding", None)
    assert binding_type is not None, "GenerationRequest needs a revision binding value"
    return binding_type(
        project_id=project_id,
        character_id=character_id,
        revision_id=revision_id,
        revision_digest=revision_digest,
    )


def _request_with_binding(
    *,
    binding,
    references: tuple[CharacterRevisionReference, ...],
    reference_ids: tuple[str, ...] | None = None,
    reference_roles: tuple[str, ...] | None = None,
) -> GenerationRequest:
    try:
        return GenerationRequest(
            "A copper fox",
            seed=73,
            width=12,
            height=9,
            reference_ids=(
                tuple(reference.artifact_id for reference in references)
                if reference_ids is None
                else reference_ids
            ),
            reference_roles=(
                tuple(reference.role for reference in references)
                if reference_roles is None
                else reference_roles
            ),
            output_slot="portrait",
            character_binding=binding,
        )
    except TypeError as error:
        pytest.fail(f"GenerationRequest must accept a character binding: {error}")


def _service_and_store(tmp_path):
    capabilities = replace(
        DeterministicCpuAdapter().capabilities,
        supports_editing=True,
        max_source_images=1,
        supported_operations=frozenset({"generate", "edit"}),
    )
    service = GenerationService(
        tmp_path / "studio.sqlite3",
        tmp_path / "images",
        adapter=cpu_adapter(capabilities=capabilities),
    )
    store = service._store
    store.create_project(Project(PROJECT_ID, "Project A", CREATED_AT))
    return service, store


def _publish_reference(store, tmp_path, suffix: str) -> CharacterRevisionReference:
    publication_id = f"pub_{suffix}"
    artifact_id = f"art_{suffix}"
    media_root = tmp_path / "media"
    file_path = media_root / f"{artifact_id}.png"
    file_path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (1, 1), (64, 96, 128)).save(file_path)
    content = file_path.read_bytes()
    digest = hashlib.sha256(content).hexdigest()
    store.create_publication(
        {
            "publication_id": publication_id,
            "artifact_id": artifact_id,
            "root": str(media_root),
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
            "project_id": PROJECT_ID,
            "reference_import_id": f"operation-{suffix}",
            "request_sha256": digest,
        }
    )
    store.mark_publication_ready(publication_id, file_path.name, "{}")
    store.complete_import(
        ImportedArtifact(
            artifact_id=artifact_id,
            path=str(file_path),
            media_type="image/png",
            image_format="PNG",
            width=1,
            height=1,
            file_size=len(content),
            sha256=digest,
            created_at=CREATED_AT,
            import_provenance={"source": "test"},
        ),
        publication_id,
        (),
        project_id=PROJECT_ID,
    )
    return _reference_with_role(
        artifact_id,
        PROJECT_ID,
        digest,
        "reference",
    )


def _import_reference(
    service: GenerationService, suffix: str
) -> CharacterRevisionReference:
    image = BytesIO()
    channel = int(suffix[0], 16) * 16
    Image.new("RGB", (3, 2), (channel, 96, 128)).save(image, format="PNG")
    artifact = service.import_project_reference(
        PROJECT_ID, str(uuid4()), BytesIO(image.getvalue())
    ).artifact
    return _reference_with_role(
        artifact.artifact_id,
        PROJECT_ID,
        artifact.sha256,
        "reference",
    )


def _revision(
    references: tuple[CharacterRevisionReference, ...],
    *,
    revision_id: str = REVISION_ID,
    revision_number: int = 1,
    predecessor_revision_id: str | None = None,
):
    return build_revision(
        revision_id=revision_id,
        character_id=CHARACTER_ID,
        revision_number=revision_number,
        predecessor_revision_id=predecessor_revision_id,
        creation_project_id=PROJECT_ID,
        created_at=CREATED_AT,
        attributes=(CharacterAttribute("species", "fox"),),
        references=references,
        operation_key=f"operation-{revision_id}",
        operation_kind="create" if revision_number == 1 else "revise",
        mutation_request_digest="b" * 64,
    )


def _create_profile(store, revision: object) -> None:
    store.create_character_profile(
        PROJECT_ID,
        Character(CHARACTER_ID, "Mira", CREATED_AT, revision.revision_id),
        revision,
    )


def _claim_next(service: GenerationService, job_id: str, attempt_id: str):
    _, configuration_json, _, privacy_json = service._current_privacy_snapshot()
    with service._store._connection() as connection:
        row = connection.execute(
            "SELECT containment_contract FROM execution_jobs WHERE job_id = ?",
            (job_id,),
        ).fetchone()
    containment_contract = row["containment_contract"]
    return service._store.claim_next_execution(
        attempt_id=attempt_id,
        owner_id="worker_after_restart",
        adapter_id=service.adapter.adapter_id,
        adapter_configuration_json=configuration_json,
        privacy_compliance_json=privacy_json,
        resolved_output_directory=str(service.output_directory),
        process_contained=containment_contract is not None,
        containment_contract=containment_contract,
        timestamp="2026-12-04T12:01:00Z",
        lease_expires_at="2026-12-04T13:01:00Z",
        job_id=job_id,
        allow_not_required=True,
    )


def test_unbound_request_and_batch_serialization_keep_their_current_shape() -> None:
    artifact_id = f"art_{ARTIFACT_SUFFIXES[0]}"
    request = GenerationRequest(
        "A copper fox",
        seed=73,
        width=12,
        height=9,
        reference_ids=(artifact_id,),
        reference_roles=("reference",),
        output_slot="portrait",
    )

    assert request.canonical_json() == (
        '{"height":9,"output_slot":"portrait","prompt":"A copper fox",'
        f'"reference_ids":["{artifact_id}"],"seed":73,"width":12}}'
    )
    assert "character_binding" not in request.to_dict()
    batch_document = _request_document(request)
    assert json.dumps(
        batch_document, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ) == (
        '{"height":9,"operation":null,"output_slot":"portrait",'
        '"prompt":"A copper fox",'
        f'"reference_ids":["{artifact_id}"],"reference_roles":["reference"],'
        '"seed":73,"width":12}'
    )


def test_cli_request_parser_accepts_a_bound_request_and_still_rejects_unknown_fields() -> None:
    binding_document = {
        "project_id": PROJECT_ID,
        "character_id": CHARACTER_ID,
        "revision_id": REVISION_ID,
        "revision_digest": "a" * 64,
    }
    parsed = _parse_request(
        json.dumps(
            {
                "prompt": "A copper fox",
                "seed": 73,
                "width": 12,
                "height": 9,
                "reference_ids": [],
                "character_binding": binding_document,
            }
        )
    )

    assert parsed.character_binding == _binding(
        PROJECT_ID, CHARACTER_ID, REVISION_ID, "a" * 64
    )
    assert parsed.to_dict()["character_binding"] == binding_document
    with pytest.raises(InputValidationError, match="unsupported request fields: extra"):
        _parse_request('{"prompt":"A copper fox","extra":true}')


def test_cli_request_parser_preserves_unbound_request_shape() -> None:
    artifact_id = f"art_{ARTIFACT_SUFFIXES[0]}"
    parsed = _parse_request(
        json.dumps(
            {
                "prompt": "A copper fox",
                "seed": 73,
                "width": 12,
                "height": 9,
                "reference_ids": [artifact_id],
                "output_slot": "portrait",
            }
        )
    )

    assert parsed.canonical_json() == (
        '{"height":9,"output_slot":"portrait","prompt":"A copper fox",'
        f'"reference_ids":["{artifact_id}"],"seed":73,"width":12}}'
    )
    assert "character_binding" not in parsed.to_dict()


def test_historical_source_role_round_trips_and_stays_immutable(tmp_path) -> None:
    service, store = _service_and_store(tmp_path)
    legacy_source = _publish_reference(store, tmp_path, ARTIFACT_SUFFIXES[0])
    detail = _publish_reference(store, tmp_path, ARTIFACT_SUFFIXES[1])
    legacy_source = _reference_with_role(
        legacy_source.artifact_id,
        legacy_source.publication_project_id,
        legacy_source.artifact_digest,
        "source",
        preprocessing=ImagePreprocessing(
            crop=ImageCrop(0.1, 0.2, 0.6, 0.7),
            rotation_degrees=90,
            flip_horizontal=True,
        ),
    )
    revision = _revision((legacy_source, detail))

    _create_profile(store, revision)

    loaded = store.get_character_revision(PROJECT_ID, CHARACTER_ID, REVISION_ID)
    assert loaded.references == (legacy_source, detail)
    assert [reference.role for reference in loaded.references] == ["source", "reference"]
    assert loaded.snapshot_digest == revision.snapshot_digest
    with sqlite3.connect(service.database_path) as connection:
        assert connection.execute("PRAGMA user_version").fetchone()[0] == 14
    with store._connection(transaction=True) as connection:
        with pytest.raises(sqlite3.IntegrityError, match="character revision references are immutable"):
            connection.execute(
                "UPDATE character_revision_references SET role = 'reference' "
                "WHERE revision_id = ? AND ordinal = 0",
                (REVISION_ID,),
            )


def test_historical_revision_keeps_its_source_role_limit(tmp_path) -> None:
    _, store = _service_and_store(tmp_path)
    first = _publish_reference(store, tmp_path, ARTIFACT_SUFFIXES[0])
    second = _publish_reference(store, tmp_path, ARTIFACT_SUFFIXES[1])
    two_sources = (
        _reference_with_role(
            first.artifact_id, first.publication_project_id, first.artifact_digest, "source"
        ),
        _reference_with_role(
            second.artifact_id, second.publication_project_id, second.artifact_digest, "source"
        ),
    )

    with pytest.raises(ValueError, match="source image"):
        _revision(two_sources)


def test_character_reference_roles_use_the_generation_vocabulary() -> None:
    artifact_id = f"art_{ARTIFACT_SUFFIXES[0]}"

    assert CharacterReferenceSelection(artifact_id).role == "reference"
    assert _reference_with_role(artifact_id, PROJECT_ID, "a" * 64, "reference").role == "reference"

    with pytest.raises(ValueError, match="role"):
        _selection_with_role(artifact_id, "source")
    with pytest.raises(ValueError, match="role"):
        _selection_with_role(artifact_id, "edit")
    with pytest.raises(ValueError, match="role"):
        _reference_with_role(artifact_id, PROJECT_ID, "a" * 64, "edit")


def test_revision_snapshot_digest_includes_reference_role() -> None:
    artifact_id = f"art_{ARTIFACT_SUFFIXES[0]}"
    digest = "a" * 64
    as_reference = _revision(
        (_reference_with_role(artifact_id, PROJECT_ID, digest, "reference"),)
    )
    as_source = _revision(
        (_reference_with_role(artifact_id, PROJECT_ID, digest, "source"),)
    )

    assert as_reference.snapshot_digest != as_source.snapshot_digest


@pytest.mark.parametrize("mismatch", ["project", "digest", "order"])
def test_bound_admission_rejects_mismatched_revision_identity_or_references(
    tmp_path, mismatch: str
) -> None:
    service, store = _service_and_store(tmp_path)
    first_base = _publish_reference(store, tmp_path, ARTIFACT_SUFFIXES[0])
    first = _reference_with_role(
        first_base.artifact_id,
        first_base.publication_project_id,
        first_base.artifact_digest,
        "reference",
    )
    second_base = _publish_reference(store, tmp_path, ARTIFACT_SUFFIXES[1])
    second = _reference_with_role(
        second_base.artifact_id,
        second_base.publication_project_id,
        second_base.artifact_digest,
        "reference",
    )
    references = (first, second)
    revision = _revision(references)
    _create_profile(store, revision)
    if mismatch == "project":
        store.create_project(Project(OTHER_PROJECT_ID, "Project B", CREATED_AT))
    binding = _binding(
        OTHER_PROJECT_ID if mismatch == "project" else PROJECT_ID,
        CHARACTER_ID,
        REVISION_ID,
        "0" * 64 if mismatch == "digest" else revision.snapshot_digest,
    )
    ids = tuple(reference.artifact_id for reference in references)
    roles = tuple(reference.role for reference in references)
    if mismatch == "order":
        ids = tuple(reversed(ids))
        roles = tuple(reversed(roles))
    request = _request_with_binding(
        binding=binding,
        references=references,
        reference_ids=ids,
        reference_roles=roles,
    )

    with pytest.raises(ValueError, match="generation binding"):
        service.enqueue(f"binding-{mismatch}", request)
    with store._connection() as connection:
        assert connection.execute("SELECT count(*) FROM generation_jobs").fetchone()[0] == 0


def test_bound_admission_keeps_old_revision_and_reconstructs_after_retry_and_restart(
    tmp_path,
) -> None:
    service, store = _service_and_store(tmp_path)
    first = _publish_reference(store, tmp_path, ARTIFACT_SUFFIXES[0])
    second = _publish_reference(store, tmp_path, ARTIFACT_SUFFIXES[1])
    references = (
        _reference_with_role(
            first.artifact_id, first.publication_project_id, first.artifact_digest, "reference"
        ),
        _reference_with_role(
            second.artifact_id, second.publication_project_id, second.artifact_digest, "reference"
        ),
    )
    revision = _revision(references)
    _create_profile(store, revision)
    binding = _binding(PROJECT_ID, CHARACTER_ID, REVISION_ID, revision.snapshot_digest)
    request = _request_with_binding(binding=binding, references=references)
    queued = service.enqueue("bound-retry", request, max_attempts=2)

    next_revision = _revision(
        tuple(reversed(references)),
        revision_id="revision-2",
        revision_number=2,
        predecessor_revision_id=revision.revision_id,
    )
    store.append_character_revision(
        PROJECT_ID, CHARACTER_ID, revision.revision_id, next_revision
    )
    replay = service.enqueue("bound-retry", request, max_attempts=2)
    assert replay.job_id == queued.job_id

    first_claim = _claim_next(service, queued.job_id, "attempt_before_restart")
    assert first_claim.character_binding == binding
    assert store.fail_execution(
        queued.job_id,
        first_claim.attempt_id,
        "retry this bound request",
        "2026-12-04T12:02:00Z",
        attempt_owner_id=first_claim.owner_id,
        claim_epoch=first_claim.claim_epoch,
        failure_class="retryable",
        termination_proven=True,
        prelaunch_refusal=True,
    )
    failed = service.get_provenance(queued.job_id)
    assert failed["execution"]["retry_eligible"] == 1

    restarted = GenerationService(tmp_path / "studio.sqlite3", tmp_path / "images")
    restarted.retry(queued.job_id)
    claim = _claim_next(restarted, queued.job_id, "attempt_after_restart")

    assert claim.character_binding == binding
    assert tuple(
        (reference.artifact_id, reference.content_sha256, reference.role)
        for reference in claim.references
    ) == tuple(
        (reference.artifact_id, reference.artifact_digest, reference.role)
        for reference in references
    )


def test_retry_claim_rejects_role_drift_from_the_persisted_request(tmp_path) -> None:
    service, store = _service_and_store(tmp_path)
    artifact = _publish_reference(store, tmp_path, ARTIFACT_SUFFIXES[0])
    reference = _reference_with_role(
        artifact.artifact_id,
        artifact.publication_project_id,
        artifact.artifact_digest,
        "reference",
    )
    revision = _revision((reference,))
    _create_profile(store, revision)
    binding = _binding(PROJECT_ID, CHARACTER_ID, REVISION_ID, revision.snapshot_digest)
    request = _request_with_binding(binding=binding, references=(reference,))
    queued = service.enqueue("role-drift", request, max_attempts=2)

    first_claim = _claim_next(service, queued.job_id, "attempt_with_changed_binding")
    assert store.fail_execution(
        queued.job_id,
        first_claim.attempt_id,
        "retry after restart",
        "2026-12-04T12:02:00Z",
        attempt_owner_id=first_claim.owner_id,
        claim_epoch=first_claim.claim_epoch,
        failure_class="retryable",
        termination_proven=True,
        prelaunch_refusal=True,
    )
    with store._connection(transaction=True) as connection:
        row = connection.execute(
            "SELECT resolved_plan_json FROM generation_jobs WHERE job_id = ?",
            (queued.job_id,),
        ).fetchone()
        plan = json.loads(str(row["resolved_plan_json"]))
        plan["references"][0]["role"] = "source"
        connection.execute(
            "UPDATE generation_jobs SET resolved_plan_json = ? WHERE job_id = ?",
            (json.dumps(plan, sort_keys=True, separators=(",", ":")), queued.job_id),
        )
    restarted = GenerationService(tmp_path / "studio.sqlite3", tmp_path / "images")

    with pytest.raises(ValueError, match="persisted generation request"):
        restarted.retry(queued.job_id)


def test_character_bound_generation_rejects_source_role(tmp_path) -> None:
    service, store = _service_and_store(tmp_path)
    source = _publish_reference(store, tmp_path, ARTIFACT_SUFFIXES[0])
    source = _reference_with_role(
        source.artifact_id,
        source.publication_project_id,
        source.artifact_digest,
        "source",
    )
    revision = _revision((source,))
    _create_profile(store, revision)

    with pytest.raises(InputValidationError, match="Character-bound.*reference"):
        _request_with_binding(
            binding=_binding(PROJECT_ID, CHARACTER_ID, REVISION_ID, revision.snapshot_digest),
            references=(source,),
        )


@pytest.mark.parametrize("tamper", ["revision_link", "resolved_reference_digest"])
def test_claim_revalidates_bound_revision_after_retry_and_restart(
    tmp_path, tamper: str
) -> None:
    service, store = _service_and_store(tmp_path)
    reference = _publish_reference(store, tmp_path, ARTIFACT_SUFFIXES[0])
    revision = _revision((reference,))
    _create_profile(store, revision)
    binding = _binding(PROJECT_ID, CHARACTER_ID, REVISION_ID, revision.snapshot_digest)
    queued = service.enqueue(
        f"claim-binding-{tamper}",
        _request_with_binding(binding=binding, references=(reference,)),
        max_attempts=2,
    )
    first_claim = _claim_next(service, queued.job_id, f"attempt-before-{tamper}")
    assert store.fail_execution(
        queued.job_id,
        first_claim.attempt_id,
        "retry after restart",
        "2026-12-04T12:02:00Z",
        attempt_owner_id=first_claim.owner_id,
        claim_epoch=first_claim.claim_epoch,
        failure_class="retryable",
        termination_proven=True,
        prelaunch_refusal=True,
    )
    restarted = GenerationService(tmp_path / "studio.sqlite3", tmp_path / "images")
    restarted.retry(queued.job_id)

    with store._connection(transaction=True) as connection:
        if tamper == "revision_link":
            connection.execute(
                "DELETE FROM project_characters WHERE project_id = ? AND character_id = ?",
                (PROJECT_ID, CHARACTER_ID),
            )
        else:
            row = connection.execute(
                "SELECT resolved_plan_json FROM generation_jobs WHERE job_id = ?",
                (queued.job_id,),
            ).fetchone()
            plan = json.loads(str(row["resolved_plan_json"]))
            plan["references"][0]["content_sha256"] = "0" * 64
            connection.execute(
                "UPDATE generation_jobs SET resolved_plan_json = ? WHERE job_id = ?",
                (json.dumps(plan, sort_keys=True, separators=(",", ":")), queued.job_id),
            )

    with pytest.raises(ValueError, match="generation binding"):
        _claim_next(restarted, queued.job_id, f"attempt-after-{tamper}")

    with store._connection() as connection:
        status = connection.execute(
            "SELECT status FROM execution_jobs WHERE job_id = ?", (queued.job_id,)
        ).fetchone()["status"]
        attempts = connection.execute(
            "SELECT count(*) FROM execution_attempts WHERE job_id = ?",
            (queued.job_id,),
        ).fetchone()[0]
    assert status == "queued"
    assert attempts == 1


def test_bound_generation_executes_its_pinned_revision_after_head_advances(
    tmp_path,
) -> None:
    service, store = _service_and_store(tmp_path)
    original_reference = _import_reference(service, ARTIFACT_SUFFIXES[0])
    later_reference = _import_reference(service, ARTIFACT_SUFFIXES[1])
    first_revision = _revision((original_reference,))
    _create_profile(store, first_revision)
    binding = _binding(
        PROJECT_ID, CHARACTER_ID, first_revision.revision_id, first_revision.snapshot_digest
    )
    queued = service.enqueue(
        "pinned-revision-execution",
        _request_with_binding(binding=binding, references=(original_reference,)),
    )
    second_revision = _revision(
        (later_reference,),
        revision_id="revision-2",
        revision_number=2,
        predecessor_revision_id=first_revision.revision_id,
    )
    store.append_character_revision(
        PROJECT_ID, CHARACTER_ID, first_revision.revision_id, second_revision
    )

    result = service.work(limit=1)

    assert result["status"] == "complete"
    assert result["processed"] == 1
    assert result["outcomes"][0]["job_id"] == queued.job_id
    provenance = service.get_provenance(queued.job_id)
    assert provenance["status"] == "succeeded", provenance["attempts"][-1]
    assert result["outcomes"][0]["execution_status"] == "succeeded"
    assert provenance["request"]["character_binding"]["revision_id"] == "revision-1"


def test_unbound_source_edit_still_executes_deterministically(tmp_path) -> None:
    service, store = _service_and_store(tmp_path)
    reference = _import_reference(service, ARTIFACT_SUFFIXES[0])
    request = GenerationRequest(
        "Retouch this portrait",
        seed=73,
        width=12,
        height=9,
        reference_ids=(reference.artifact_id,),
        reference_roles=("source",),
        operation="edit",
    )

    queued = service.enqueue("unbound-source-edit", request)
    result = service.work(limit=1)

    assert request.character_binding is None
    assert result["status"] == "complete"
    assert result["outcomes"][0]["job_id"] == queued.job_id
    provenance = service.get_provenance(queued.job_id)
    assert provenance["status"] == "succeeded", provenance["attempts"][-1]
