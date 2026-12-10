"""Focused tests for the local text and vision inference service."""

from __future__ import annotations

import hashlib
import json
import zlib
from dataclasses import replace
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace

from PIL import Image
import pytest

import media_generation.inference_service as inference_service_module
from media_generation.admission import (
    CapacityPool,
    build_admission_profile,
    parse_admission_policy,
    parse_workload_demand,
)
from media_generation.errors import BackendPreparationError
from media_generation.inference import InferenceKind
from media_generation.llama_cpp import (
    LlamaCppComponent,
    LlamaCppConfiguration,
    LlamaCppRequest,
    prepare_invocation,
    private_workspace,
)
from media_generation.inference_service import (
    InferenceService,
    _PreflightBlocked,
    _timestamp,
    _utc_now,
)
from media_generation.privacy import PrivacyComplianceStatus
from media_generation.store import InferenceRequestPeek
from test_resource_admission import GIB, inventory_report, workload_demand
from test_llama_cpp import _qualification
from test_image_ingest import _png


def _configuration(tmp_path: Path, profile) -> LlamaCppConfiguration:
    executable = tmp_path / "mtmd-cli"
    model = tmp_path / "model.gguf"
    projector = tmp_path / "projector.gguf"
    executable.write_bytes(b"fake runtime executable")
    executable.chmod(0o700)
    model.write_bytes(b"fake checkpoint")
    projector.write_bytes(b"fake vision projector")
    fingerprint = profile.environment_fingerprint.removeprefix("sha256:")
    return LlamaCppConfiguration(
        executable_path=executable,
        model_component=LlamaCppComponent(
            role="checkpoint",
            path=model,
            sha256=hashlib.sha256(model.read_bytes()).hexdigest(),
        ),
        projector_component=LlamaCppComponent(
            role="vision_encoder",
            path=projector,
            sha256=hashlib.sha256(projector.read_bytes()).hexdigest(),
        ),
        max_tokens=32,
        hardware_fingerprint_sha256=fingerprint,
    )


def _admission(
    kind: InferenceKind,
    *,
    context_tokens: int = 4096,
    inventory_mode: str = "replay",
):
    profile = build_admission_profile(
        inventory_report(mode=inventory_mode),
        parse_admission_policy(
            {
                "schema": "media-generation.admission-policy",
                "schema_version": 1,
                "pool_headroom_bytes": {"system_ram": 0},
            }
        ),
    )
    demand_payload = workload_demand(
        kind=kind.value,
        system_ram_bytes=64 * GIB,
        accelerator_memory_bytes=0,
    )
    demand_payload["context"] = {"status": "known", "tokens": context_tokens}
    demand = parse_workload_demand(demand_payload)
    return profile, demand


@pytest.mark.parametrize(
    ("kind", "demand_bytes"),
    [
        (InferenceKind.TEXT, 16 * GIB),
        (InferenceKind.VISION, 24 * GIB),
    ],
)
def test_mac_admission_uses_the_t02_shared_memory_alias(
    monkeypatch: pytest.MonkeyPatch,
    kind: InferenceKind,
    demand_bytes: int,
) -> None:
    monkeypatch.setattr(inference_service_module.sys, "platform", "darwin")
    profile = SimpleNamespace(
        topology="unified_shared",
        shared_pool_ids=("metal:apple:unified_memory",),
        pools=[
            SimpleNamespace(
                id="system_ram",
                kind="system_ram",
                total_bytes=128 * GIB,
                headroom_bytes=8 * GIB,
                available_bytes=120 * GIB,
            )
        ],
    )
    demand = SimpleNamespace(
        memory_status="known",
        system_ram_bytes=demand_bytes,
        accelerator_memory_bytes=0,
        accelerator_pool_id=None,
    )

    assert InferenceService._mac_inference_admission_reason(
        profile, demand, kind
    ) is None


def test_mac_unified_memory_pool_accepts_an_explicit_unified_pool() -> None:
    pool = SimpleNamespace(
        id=inference_service_module.UNIFIED_POOL_NAME,
        kind=inference_service_module.UNIFIED_POOL_KIND,
    )
    profile = SimpleNamespace(pools=(pool,))

    assert inference_service_module._mac_unified_memory_pool(profile) is pool


def test_mac_unified_memory_pool_rejects_ambiguous_explicit_pools() -> None:
    pool = SimpleNamespace(
        id=inference_service_module.UNIFIED_POOL_NAME,
        kind=inference_service_module.UNIFIED_POOL_KIND,
    )
    profile = SimpleNamespace(pools=(pool, pool))

    assert inference_service_module._mac_unified_memory_pool(profile) is None


@pytest.mark.parametrize(
    ("topology", "shared_pool_ids"),
    [
        ("discrete", ("metal:apple:unified_memory",)),
        (
            "unified_shared",
            (
                "metal:apple:unified_memory",
                "other:apple:unified_memory",
            ),
        ),
    ],
)
def test_mac_unified_memory_pool_rejects_unusable_aliases(
    topology: str,
    shared_pool_ids: tuple[str, ...],
) -> None:
    profile = SimpleNamespace(
        topology=topology,
        shared_pool_ids=shared_pool_ids,
        pools=(SimpleNamespace(id="system_ram", kind="system_ram"),),
    )

    assert inference_service_module._mac_unified_memory_pool(profile) is None


@pytest.mark.parametrize("kind", (InferenceKind.TEXT, InferenceKind.VISION))
def test_calibration_marker_returns_the_bound_identity(
    kind: InferenceKind,
) -> None:
    candidate_sha256 = "a" * 64
    configuration_sha256 = "b" * 64
    document = {
        "_calibration": {
            "version": 1,
            "kind": kind.value,
            "candidate_sha256": candidate_sha256,
            "configuration_sha256": configuration_sha256,
        }
    }

    assert inference_service_module._calibration_marker(document) == {
        "kind": kind.value,
        "candidate_sha256": candidate_sha256,
        "configuration_sha256": configuration_sha256,
    }
    assert inference_service_module._calibration_marker({"prompt": "private"}) is None


@pytest.mark.parametrize(
    "marker",
    [
        None,
        {"version": 1},
        {
            "version": True,
            "kind": "text",
            "candidate_sha256": "a" * 64,
            "configuration_sha256": "b" * 64,
        },
        {
            "version": 1,
            "kind": "scoring",
            "candidate_sha256": "a" * 64,
            "configuration_sha256": "b" * 64,
        },
        {
            "version": 1,
            "kind": "text",
            "candidate_sha256": "g" * 64,
            "configuration_sha256": "b" * 64,
        },
        {
            "version": 1,
            "kind": "text",
            "candidate_sha256": "a" * 64,
            "configuration_sha256": "b" * 63,
        },
    ],
    ids=("not-a-mapping", "invalid-shape", "boolean-version", "unknown-kind", "bad-hex", "short-digest"),
)
def test_calibration_marker_rejects_invalid_identity(marker: object) -> None:
    with pytest.raises(_PreflightBlocked, match="calibration_marker_invalid"):
        inference_service_module._calibration_marker({"_calibration": marker})


def test_runtime_qualification_restores_with_the_t02_shared_memory_alias(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    profile, demand = _admission(InferenceKind.TEXT)
    profile = replace(
        profile,
        topology="unified_shared",
        pools=(
            CapacityPool(
                id="system_ram",
                kind="system_ram",
                total_bytes=128 * GIB,
                headroom_bytes=8 * GIB,
                available_bytes=120 * GIB,
            ),
        ),
        shared_pool_ids=("metal:apple:unified_memory",),
    )
    configuration = replace(
        _configuration(tmp_path, profile), metal_device="MTL0"
    )
    workspace = tmp_path / "runtime-qualification-workspace"
    workspace.mkdir(mode=0o700)
    request = LlamaCppRequest(InferenceKind.TEXT, "A deterministic qualification fixture.")
    with private_workspace(workspace) as invocation_workspace:
        prepared = prepare_invocation(
            configuration, request, workspace=invocation_workspace
        )
        qualification = _qualification(configuration, prepared)
    deferred_qualification = replace(
        qualification,
        response_stream=None,
        hardware=None,
        resources=None,
    )
    candidate = tmp_path / "candidate.json"
    candidate.write_text("synthetic candidate declaration", encoding="utf-8")
    service = InferenceService(
        database_path=tmp_path / "runtime-qualification.sqlite3",
        output_directory=tmp_path / "runtime-qualification-output",
        configuration=configuration,
        runtime_qualification={InferenceKind.TEXT: deferred_qualification},
        candidate_declaration_path=candidate,
        admission_profile=profile,
        workload_demand={InferenceKind.TEXT: demand},
    )
    configuration_mapping = {"runtime": "pinned"}
    evidence = {
        "version": None,
        "kind": None,
        "candidate_sha256": None,
        "configuration_sha256": None,
        "process_observation_sha256": None,
        "stream_evidence_sha256": None,
        "hardware_evidence_sha256": None,
        "resource_evidence_sha256": None,
        "stream": None,
        "hardware": None,
        "resource": None,
        "response_size": None,
        "response_sha256": None,
        "process_lifetime_max_phys_footprint_bytes": None,
        "runtime_metal_buffer_bytes": None,
        "measured_peak_bytes": None,
        "available_memory_bytes": None,
        "memory_pool_total_bytes": None,
        "memory_reserve_bytes": None,
        "max_tokens": None,
        "context_tokens": None,
        "max_image_pixels": None,
        "measured_image_pixels": None,
        "metal": None,
    }
    calibration = {
        "configuration": configuration_mapping,
        "observation": {},
        "validation": {
            "category": "valid_output",
            "repair_eligible": False,
            "calibration_evidence": evidence,
        },
    }
    monkeypatch.setattr(
        service._store,
        "get_completed_inference_calibration",
        lambda **_kwargs: calibration,
    )

    with pytest.raises(_PreflightBlocked, match="calibration_footprint_missing"):
        service._runtime_qualification_for(
            InferenceKind.TEXT, configuration_mapping
        )


def _runtime_qualification(tmp_path: Path, kind: InferenceKind, profile):
    configuration = _configuration(tmp_path, profile)
    workspace = tmp_path / f"{kind.value}-qualification-workspace"
    workspace.mkdir(mode=0o700)
    request = LlamaCppRequest(kind, "A deterministic qualification fixture.")
    with private_workspace(workspace) as invocation_workspace:
        prepared = prepare_invocation(
            configuration, request, workspace=invocation_workspace
        )
        qualification = _qualification(configuration, prepared)
    return configuration, qualification


def test_candidate_release_tag_matches_exact_runtime_by_binary_identity(
    tmp_path: Path,
) -> None:
    profile, _ = _admission(InferenceKind.TEXT)
    configuration = _configuration(tmp_path, profile)
    service = InferenceService(
        database_path=tmp_path / "candidate-binding.sqlite3",
        output_directory=tmp_path / "candidate-binding-output",
        configuration=configuration,
    )

    def declared_file(path: Path):
        return SimpleNamespace(
            resolved_path=lambda _roots: path,
            size_bytes=path.stat().st_size,
            sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        )

    declaration = SimpleNamespace(
        engine=SimpleNamespace(
            id="llama.cpp",
            version="b9000",
            executable=declared_file(configuration.executable_path),
        ),
        components=[
            SimpleNamespace(
                role=(
                    "projector"
                    if component.role == "vision_encoder"
                    else component.role
                ),
                artifact=declared_file(component.path),
            )
            for component in (
                configuration.model_component,
                configuration.projector_component,
            )
        ],
        root_index={},
    )

    assert service._candidate_matches_configuration(declaration)

    declaration.engine.executable.sha256 = "0" * 64
    assert not service._candidate_matches_configuration(declaration)


def test_management_operations_do_not_require_a_runtime_configuration(
    tmp_path: Path,
) -> None:
    service = InferenceService(
        database_path=tmp_path / "management.sqlite3",
        output_directory=tmp_path / "management-output",
    )

    assert service.recover() == {"status": "complete", "resource_state": "available"}
    assert service.cancel("missing-job") == {
        "job_id": "missing-job",
        "status": "not_found",
    }
    assert service.provenance("missing-job") == {
        "job_id": "missing-job",
        "status": "not_found",
    }
    assert service.enqueue(
        "without-runtime",
        LlamaCppRequest(kind=InferenceKind.TEXT, prompt="A short source."),
    ) == {
        "status": "preflight_blocked",
        "reason": "runtime_configuration_missing",
    }


def test_constructor_rejects_unsupported_single_workload_demand_kind(
    tmp_path: Path,
) -> None:
    profile, demand = _admission(InferenceKind.TEXT)
    invalid_demand = replace(demand, kind="scoring")

    with pytest.raises(ValueError, match="workload_demand.kind must be text or vision"):
        InferenceService(
            database_path=tmp_path / "unsupported-demand.sqlite3",
            output_directory=tmp_path / "unsupported-demand-output",
            admission_profile=profile,
            workload_demand=invalid_demand,
        )


def test_enqueue_rejects_deadline_above_reviewed_ceiling(tmp_path: Path) -> None:
    profile, demand = _admission(InferenceKind.TEXT)
    service = InferenceService(
        database_path=tmp_path / "deadline.sqlite3",
        output_directory=tmp_path / "deadline-output",
        configuration=_configuration(tmp_path, profile),
        admission_profile=profile,
        workload_demand={InferenceKind.TEXT: demand},
    )

    result = service.enqueue(
        "deadline-above-ceiling",
        LlamaCppRequest(InferenceKind.TEXT, "A short source."),
        deadline_seconds=301,
    )

    assert result == {"status": "preflight_blocked", "reason": "deadline_invalid"}


def test_calibration_challenge_binds_request_and_deadline_without_disclosure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import sqlite3

    profile, _ = _admission(InferenceKind.TEXT)
    configuration = replace(_configuration(tmp_path, profile), metal_device="MTL0")
    candidate = tmp_path / "candidate.json"
    candidate.write_text("private candidate declaration", encoding="utf-8")
    service = InferenceService(
        database_path=tmp_path / "calibration-challenge.sqlite3",
        output_directory=tmp_path / "calibration-output",
        configuration=configuration,
        candidate_declaration_path=candidate,
    )
    monkeypatch.setattr(inference_service_module.sys, "platform", "darwin")

    prompt = "private calibration workload"
    request = LlamaCppRequest(InferenceKind.TEXT, prompt)
    original = service.calibration_challenge(request, deadline_seconds=45)
    changed_prompt = service.calibration_challenge(
        LlamaCppRequest(InferenceKind.TEXT, prompt + " changed"),
        deadline_seconds=45,
    )
    changed_deadline = service.calibration_challenge(
        request, deadline_seconds=46
    )

    assert original["status"] == "confirmation_required"
    assert original["workload_sha256"] != changed_prompt["workload_sha256"]
    assert original["confirmation"] != changed_prompt["confirmation"]
    assert original["workload_sha256"] != changed_deadline["workload_sha256"]
    assert original["confirmation"] != changed_deadline["confirmation"]
    serialized = json.dumps(original, sort_keys=True)
    assert prompt not in serialized
    assert str(candidate) not in serialized
    with sqlite3.connect(service.database_path) as connection:
        assert connection.execute(
            "SELECT COUNT(*) FROM inference_requests"
        ).fetchone()[0] == 0


def test_calibration_rejects_confirmation_for_a_different_workload_before_queue(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import sqlite3

    profile, _ = _admission(InferenceKind.TEXT)
    configuration = replace(_configuration(tmp_path, profile), metal_device="MTL0")
    candidate = tmp_path / "candidate.json"
    candidate.write_text("private candidate declaration", encoding="utf-8")
    service = InferenceService(
        database_path=tmp_path / "calibration-confirmation.sqlite3",
        output_directory=tmp_path / "calibration-confirmation-output",
        configuration=configuration,
        candidate_declaration_path=candidate,
    )
    monkeypatch.setattr(inference_service_module.sys, "platform", "darwin")

    result = service._enqueue_calibration(
        "calibration-1",
        LlamaCppRequest(InferenceKind.TEXT, "changed workload"),
        confirmation="CALIBRATE text stale-confirmation",
        deadline_seconds=45,
    )

    assert result == {
        "status": "preflight_blocked",
        "reason": "calibration_not_authorized",
    }
    with sqlite3.connect(service.database_path) as connection:
        assert connection.execute(
            "SELECT COUNT(*) FROM inference_requests"
        ).fetchone()[0] == 0


def test_calibration_slot_survives_cancellation_and_service_restart(
    tmp_path: Path,
) -> None:
    from media_generation.inference_service import _canonical_json, _request_digest
    from media_generation.privacy import LLAMA_CPP_ADAPTER_ID

    profile, demand = _admission(
        InferenceKind.TEXT, inventory_mode="local"
    )
    configuration, qualification = _runtime_qualification(
        tmp_path, InferenceKind.TEXT, profile
    )
    database_path = tmp_path / "calibration-slot.sqlite3"
    output_directory = tmp_path / "calibration-slot-output"
    service = InferenceService(
        database_path=database_path,
        output_directory=output_directory,
        configuration=configuration,
        runtime_qualification={InferenceKind.TEXT: qualification},
        admission_profile=profile,
        workload_demand={InferenceKind.TEXT: demand},
    )

    def persist_calibration(
        owner: InferenceService, idempotency_key: str, prompt: str
    ):
        request = LlamaCppRequest(InferenceKind.TEXT, prompt)
        deadline_at = _timestamp(_utc_now() + timedelta(seconds=45))
        request_value = owner._request_document(request, deadline_at, 45)
        request_value["_calibration"] = {
            "version": 1,
            "kind": InferenceKind.TEXT.value,
            "candidate_sha256": "a" * 64,
            "configuration_sha256": "b" * 64,
        }
        with private_workspace(output_directory) as workspace:
            prepared = prepare_invocation(configuration, request, workspace=workspace)
            privacy = owner._privacy_result(prepared)
            admission = owner._admission_for(
                InferenceKind.TEXT,
                privacy,
                calibration=True,
                configuration_mapping=prepared.configuration,
            )
        assert admission is not None and admission.decision == "queued"
        return owner._store.create_queued_inference(
            request_json=_canonical_json(request_value),
            request_digest=_request_digest(request_value),
            idempotency_key=idempotency_key,
            job_id=f"cal-{idempotency_key}",
            adapter_id=LLAMA_CPP_ADAPTER_ID,
            adapter_configuration_json=_canonical_json(prepared.configuration),
            resolved_working_directory=str(output_directory.resolve()),
            privacy_compliance_json=_canonical_json(privacy.to_dict()),
            containment_contract="process-contained/v1",
            deadline_at=deadline_at,
            timestamp=_timestamp(_utc_now()),
            admission=admission,
            max_attempts=1,
        )

    first = persist_calibration(
        service, "calibration-one", "initial calibration"
    )
    assert first.created and first.status == "queued" and first.max_attempts == 1
    assert service.cancel(first.job_id)["status"] == "acknowledged"

    restarted = InferenceService(
        database_path=database_path,
        output_directory=output_directory,
        configuration=configuration,
        runtime_qualification={InferenceKind.TEXT: qualification},
        admission_profile=profile,
        workload_demand={InferenceKind.TEXT: demand},
    )
    second = persist_calibration(
        restarted, "calibration-two", "new calibration prompt"
    )

    assert not second.created
    assert second.status == "calibration_consumed"
    assert second.job_id == first.job_id


def test_ordinary_worker_cannot_claim_a_calibration_request(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    service = InferenceService(
        database_path=tmp_path / "calibration-worker.sqlite3",
        output_directory=tmp_path / "calibration-worker-output",
    )
    request_json = json.dumps(
        {
            "schema": "media-generation.inference-request",
            "schema_version": 1,
            "kind": "text",
            "prompt": "private calibration prompt",
            "image": None,
            "response_contract": {},
            "deadline_at": "2099-01-01T00:00:00Z",
            "deadline_seconds": 300.0,
            "_calibration": {
                "version": 1,
                "kind": "text",
                "candidate_sha256": "a" * 64,
                "configuration_sha256": "b" * 64,
            },
        },
        sort_keys=True,
        separators=(",", ":"),
    )
    peek = InferenceRequestPeek(
        job_id="calibration-job",
        request_json=request_json,
        deadline_at="2099-01-01T00:00:00Z",
    )
    monkeypatch.setattr(
        service,
        "_queued_request_references",
        lambda _job_id=None: [("calibration-job", "c" * 64)],
    )
    monkeypatch.setattr(
        service._store, "peek_next_inference_request", lambda **_options: peek
    )
    monkeypatch.setattr(
        service,
        "_run_job",
        lambda *_args: pytest.fail("ordinary worker attempted calibration"),
    )

    assert service.work() == {"status": "idle", "jobs": []}
    assert service.work(job_id="calibration-job") == {
        "job_id": "calibration-job",
        "status": "preflight_blocked",
        "reason": "calibration_requires_operator_authorization",
    }


def test_enqueue_blocks_demand_with_context_different_from_runtime(
    tmp_path: Path,
) -> None:
    profile, demand = _admission(InferenceKind.TEXT, context_tokens=2048)
    service = InferenceService(
        database_path=tmp_path / "context-demand.sqlite3",
        output_directory=tmp_path / "context-demand-output",
        configuration=_configuration(tmp_path, profile),
        admission_profile=profile,
        workload_demand={InferenceKind.TEXT: demand},
    )

    request = LlamaCppRequest(InferenceKind.TEXT, "A short source.")
    result = service.enqueue("context-demand-mismatch", request)

    assert result["status"] == "blocked"
    assert result["reason"] == "workload_context_mismatch"
    repeated = service.enqueue("context-demand-mismatch", request)
    assert repeated["job_id"] == result["job_id"]
    assert repeated["created"] is False
    assert repeated["status"] == "blocked"
    assert repeated["reason"] == "workload_context_mismatch"


def test_missing_apex_evidence_blocks_before_claim(tmp_path: Path) -> None:
    profile, demand = _admission(InferenceKind.TEXT)
    service = InferenceService(
        database_path=tmp_path / "inference.sqlite3",
        output_directory=tmp_path / "output",
        configuration=_configuration(tmp_path, profile),
        runtime_qualification=None,
        candidate_declaration_path=None,
        candidate_trusted_evidence=(),
        admission_profile=profile,
        workload_demand=demand,
    )

    queued = service.enqueue(
        "missing-qualification",
        LlamaCppRequest(kind=InferenceKind.TEXT, prompt="A short source."),
    )
    result = service.work()

    assert result["status"] == "preflight_blocked"
    assert result["reason"] == "apex_evidence_missing"
    provenance = service.provenance(str(queued["job_id"]))
    assert provenance["attempts"] == []
    assert provenance["execution"]["resource_state"] == "available"


def test_admission_accepts_matching_runtime_evidence_without_profile_override(
    tmp_path: Path,
) -> None:
    profile, demand = _admission(InferenceKind.TEXT, inventory_mode="local")
    configuration, qualification = _runtime_qualification(
        tmp_path, InferenceKind.TEXT, profile
    )
    service = InferenceService(
        database_path=tmp_path / "matching-evidence.sqlite3",
        output_directory=tmp_path / "matching-evidence-output",
        configuration=configuration,
        runtime_qualification={InferenceKind.TEXT: qualification},
        admission_profile=profile,
        workload_demand={InferenceKind.TEXT: demand},
    )

    queued = service.enqueue(
        "matching-runtime-evidence",
        LlamaCppRequest(InferenceKind.TEXT, "A deterministic source."),
    )

    assert queued["status"] == "queued"
    assert profile.apex_qualification == "unverified"
    assert profile.apex_evidence is False


def test_admission_rejects_missing_runtime_evidence(tmp_path: Path) -> None:
    profile, demand = _admission(InferenceKind.TEXT, inventory_mode="local")
    service = InferenceService(
        database_path=tmp_path / "missing-runtime-evidence.sqlite3",
        output_directory=tmp_path / "missing-runtime-evidence-output",
        configuration=_configuration(tmp_path, profile),
        admission_profile=profile,
        workload_demand={InferenceKind.TEXT: demand},
    )

    queued = service.enqueue(
        "missing-runtime-evidence",
        LlamaCppRequest(InferenceKind.TEXT, "A deterministic source."),
    )

    assert queued["status"] == "blocked"
    assert queued["reason"] == "runtime_qualification_missing"


def test_admission_rejects_synthetic_inventory_with_runtime_evidence(
    tmp_path: Path,
) -> None:
    profile, demand = _admission(InferenceKind.TEXT)
    configuration, qualification = _runtime_qualification(
        tmp_path, InferenceKind.TEXT, profile
    )
    service = InferenceService(
        database_path=tmp_path / "synthetic-inventory.sqlite3",
        output_directory=tmp_path / "synthetic-inventory-output",
        configuration=configuration,
        runtime_qualification={InferenceKind.TEXT: qualification},
        admission_profile=profile,
        workload_demand={InferenceKind.TEXT: demand},
    )

    queued = service.enqueue(
        "synthetic-inventory",
        LlamaCppRequest(InferenceKind.TEXT, "A deterministic source."),
    )

    assert queued["status"] == "blocked"
    assert queued["reason"] == "apex_evidence_missing"


def test_admission_rejects_runtime_evidence_for_another_kind(
    tmp_path: Path,
) -> None:
    from dataclasses import replace

    profile, demand = _admission(InferenceKind.TEXT, inventory_mode="local")
    configuration, qualification = _runtime_qualification(
        tmp_path, InferenceKind.TEXT, profile
    )
    mismatched = replace(
        qualification,
        response_stream=replace(
            qualification.response_stream,
            inference_kind=InferenceKind.VISION,
        ),
    )
    service = InferenceService(
        database_path=tmp_path / "wrong-kind.sqlite3",
        output_directory=tmp_path / "wrong-kind-output",
        configuration=configuration,
        runtime_qualification={InferenceKind.TEXT: mismatched},
        admission_profile=profile,
        workload_demand={InferenceKind.TEXT: demand},
    )

    queued = service.enqueue(
        "wrong-kind-qualification",
        LlamaCppRequest(InferenceKind.TEXT, "A deterministic source."),
    )

    assert queued["status"] == "blocked"
    assert queued["reason"] == "runtime_qualification_mismatch"


def test_admission_rejects_changed_model_component_bytes(tmp_path: Path) -> None:
    profile, demand = _admission(InferenceKind.TEXT, inventory_mode="local")
    configuration, qualification = _runtime_qualification(
        tmp_path, InferenceKind.TEXT, profile
    )
    configuration.model_component.path.write_bytes(b"changed checkpoint bytes")
    service = InferenceService(
        database_path=tmp_path / "changed-model.sqlite3",
        output_directory=tmp_path / "changed-model-output",
        configuration=configuration,
        runtime_qualification={InferenceKind.TEXT: qualification},
        admission_profile=profile,
        workload_demand={InferenceKind.TEXT: demand},
    )

    queued = service.enqueue(
        "changed-model-component",
        LlamaCppRequest(InferenceKind.TEXT, "A deterministic source."),
    )

    assert queued == {
        "status": "preflight_blocked",
        "reason": "request_validation_failed",
    }


def test_vision_enqueue_persists_image_identity_and_redacts_public_provenance(
    tmp_path: Path,
) -> None:
    profile, demand = _admission(InferenceKind.VISION)
    configuration = _configuration(tmp_path, profile)
    image_path = tmp_path / "private-image.png"
    with Image.new("RGB", (3, 2), "blue") as image:
        image.save(image_path, format="PNG")
    prompt = "Describe this private test image."
    service = InferenceService(
        database_path=tmp_path / "inference.sqlite3",
        output_directory=tmp_path / "output",
        configuration=configuration,
        admission_profile=profile,
        workload_demand={InferenceKind.VISION: demand},
    )

    queued = service.enqueue(
        "vision-image",
        LlamaCppRequest(
            kind=InferenceKind.VISION,
            prompt=prompt,
            image_path=image_path,
        ),
    )

    assert queued["status"] == "blocked"
    assert queued["reason"] == "apex_evidence_missing"
    with service._store._connection() as connection:
        row = connection.execute(
            "SELECT request_json, request_digest FROM inference_requests WHERE job_id = ?",
            (queued["job_id"],),
        ).fetchone()
    request_json = str(row["request_json"])
    request = json.loads(request_json)
    image_identity = request["image"]
    assert request_json == json.dumps(
        request, ensure_ascii=False, allow_nan=False, separators=(",", ":"), sort_keys=True
    )
    assert image_identity["identity"] == str(image_path)
    assert image_identity["sha256"] == hashlib.sha256(image_path.read_bytes()).hexdigest()
    assert image_identity["size_bytes"] == image_path.stat().st_size
    request_identity = {
        key: value for key, value in request.items() if key != "deadline_at"
    }
    identity_json = json.dumps(
        request_identity,
        ensure_ascii=False,
        allow_nan=False,
        separators=(",", ":"),
        sort_keys=True,
    )
    assert row["request_digest"] == hashlib.sha256(identity_json.encode()).hexdigest()

    public = json.dumps(service.provenance(str(queued["job_id"])))
    assert str(image_path) not in public
    assert str(configuration.executable_path) not in public
    assert str(configuration.model_component.path) not in public
    assert str(configuration.projector_component.path) not in public
    assert prompt not in public
    assert public.count("apex_evidence_missing") >= 1


def test_vision_enqueue_rejects_image_above_inference_pixel_limit(
    tmp_path: Path,
) -> None:
    profile, demand = _admission(InferenceKind.VISION)
    image_path = tmp_path / "above-inference-limit.png"
    width, height = 4097, 2048
    scanline = b"\x00" + bytes(width * 3)
    image_path.write_bytes(
        _png(width, height, zlib.compress(scanline * height))
    )
    service = InferenceService(
        database_path=tmp_path / "inference-image-limit.sqlite3",
        output_directory=tmp_path / "inference-image-limit-output",
        configuration=_configuration(tmp_path, profile),
        admission_profile=profile,
        workload_demand={InferenceKind.VISION: demand},
    )

    result = service.enqueue(
        "oversized-inference-image",
        LlamaCppRequest(
            InferenceKind.VISION,
            "Describe the image.",
            image_path=image_path,
        ),
    )

    assert result == {
        "status": "preflight_blocked",
        "reason": "request_validation_failed",
    }


def _preflight_inputs(service: InferenceService, request: LlamaCppRequest):
    deadline_at = _timestamp(_utc_now() + timedelta(minutes=5))
    document = service._request_document(request, deadline_at)
    request_json = json.dumps(
        document, ensure_ascii=False, allow_nan=False, separators=(",", ":"), sort_keys=True
    )
    peek = InferenceRequestPeek(
        job_id="test-job", request_json=request_json, deadline_at=deadline_at
    )
    request_identity = {
        key: value for key, value in document.items() if key != "deadline_at"
    }
    digest = hashlib.sha256(
        json.dumps(
            request_identity,
            ensure_ascii=False,
            allow_nan=False,
            separators=(",", ":"),
            sort_keys=True,
        ).encode()
    ).hexdigest()
    return document, peek, digest


def test_preflight_requires_qualification_for_the_request_kind(tmp_path: Path) -> None:
    profile, demand = _admission(InferenceKind.TEXT, inventory_mode="local")
    configuration = _configuration(tmp_path, profile)
    service = InferenceService(
        database_path=tmp_path / "inference.sqlite3",
        output_directory=tmp_path / "output",
        configuration=configuration,
        runtime_qualification={},
        admission_profile=profile,
        workload_demand={InferenceKind.TEXT: demand},
    )
    request = LlamaCppRequest(InferenceKind.TEXT, "A qualified source.")
    document, peek, digest = _preflight_inputs(service, request)

    with private_workspace(service.output_directory) as workspace:
        with pytest.raises(_PreflightBlocked, match="runtime_qualification_missing"):
            service._preflight(
                peek, digest, document, request, workspace, repair=None
            )


def test_preflight_rejects_missing_candidate_before_claim(tmp_path: Path) -> None:
    profile, demand = _admission(InferenceKind.TEXT, inventory_mode="local")
    configuration = _configuration(tmp_path, profile)
    output_directory = tmp_path / "output"
    output_directory.mkdir()
    request = LlamaCppRequest(InferenceKind.TEXT, "A qualified source.")
    with private_workspace(output_directory) as workspace:
        prepared = prepare_invocation(configuration, request, workspace=workspace)
        qualification = _qualification(configuration, prepared)
    service = InferenceService(
        database_path=tmp_path / "inference.sqlite3",
        output_directory=output_directory,
        configuration=configuration,
        runtime_qualification={InferenceKind.TEXT: qualification},
        admission_profile=profile,
        workload_demand={InferenceKind.TEXT: demand},
    )
    document, peek, digest = _preflight_inputs(service, request)

    with private_workspace(output_directory) as workspace:
        with pytest.raises(_PreflightBlocked, match="candidate_missing"):
            service._preflight(
                peek, digest, document, request, workspace, repair=None
            )


def test_preflight_rejects_persisted_demand_with_wrong_context(tmp_path: Path) -> None:
    profile, demand = _admission(
        InferenceKind.TEXT, context_tokens=2048, inventory_mode="local"
    )
    configuration = _configuration(tmp_path, profile)
    output_directory = tmp_path / "output"
    output_directory.mkdir()
    request = LlamaCppRequest(InferenceKind.TEXT, "A qualified source.")
    with private_workspace(output_directory) as workspace:
        prepared = prepare_invocation(configuration, request, workspace=workspace)
        qualification = _qualification(configuration, prepared)
    service = InferenceService(
        database_path=tmp_path / "inference.sqlite3",
        output_directory=output_directory,
        configuration=configuration,
        runtime_qualification={InferenceKind.TEXT: qualification},
        admission_profile=profile,
        workload_demand={InferenceKind.TEXT: demand},
    )
    document, peek, digest = _preflight_inputs(service, request)

    with private_workspace(output_directory) as workspace:
        with pytest.raises(_PreflightBlocked, match="workload_context_mismatch"):
            service._preflight(
                peek, digest, document, request, workspace, repair=None
            )


def test_preflight_blocks_nonpassing_application_privacy(tmp_path: Path, monkeypatch) -> None:
    profile, demand = _admission(InferenceKind.TEXT, inventory_mode="local")
    configuration = _configuration(tmp_path, profile)
    output_directory = tmp_path / "output"
    output_directory.mkdir()
    candidate_path = tmp_path / "candidate.json"
    candidate_path.write_text("{}", encoding="utf-8")
    request = LlamaCppRequest(InferenceKind.TEXT, "A qualified source.")
    with private_workspace(output_directory) as workspace:
        prepared = prepare_invocation(configuration, request, workspace=workspace)
        qualification = _qualification(configuration, prepared)
    service = InferenceService(
        database_path=tmp_path / "inference.sqlite3",
        output_directory=output_directory,
        configuration=configuration,
        runtime_qualification={InferenceKind.TEXT: qualification},
        candidate_declaration_path=candidate_path,
        admission_profile=profile,
        workload_demand={InferenceKind.TEXT: demand},
    )
    monkeypatch.setattr(inference_service_module, "parse_candidate", lambda _: object())
    monkeypatch.setattr(
        inference_service_module,
        "verify_candidate",
        lambda *args, **kwargs: {
            "status": "ready",
            "evidence": {"independent_evidence_authority": "ready"},
        },
    )
    monkeypatch.setattr(service, "_candidate_matches_configuration", lambda _: True)
    monkeypatch.setattr(
        service,
        "_privacy_result",
        lambda _: SimpleNamespace(status=PrivacyComplianceStatus.FAIL),
    )
    document, peek, digest = _preflight_inputs(service, request)

    with private_workspace(output_directory) as workspace:
        with pytest.raises(_PreflightBlocked, match="privacy_compliance_not_pass"):
            service._preflight(
                peek, digest, document, request, workspace, repair=None
            )


def test_vision_calibration_requires_the_full_pixel_limit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import sqlite3

    profile, _ = _admission(InferenceKind.VISION)
    configuration = replace(_configuration(tmp_path, profile), metal_device="MTL0")
    candidate = tmp_path / "candidate.json"
    candidate.write_text("private candidate declaration", encoding="utf-8")
    service = InferenceService(
        database_path=tmp_path / "vision-calibration.sqlite3",
        output_directory=tmp_path / "vision-calibration-output",
        configuration=configuration,
        candidate_declaration_path=candidate,
    )
    monkeypatch.setattr(inference_service_module.sys, "platform", "darwin")

    small_image = tmp_path / "small-image.png"
    with Image.new("RGB", (3, 2), "blue") as image:
        image.save(small_image, format="PNG")
    small_request = LlamaCppRequest(
        InferenceKind.VISION, "Describe the visible object.", small_image
    )

    challenge = service.calibration_challenge(small_request, deadline_seconds=45)
    queued = service.calibrate(
        "small-vision-calibration",
        small_request,
        confirmation="CALIBRATE vision stale-confirmation",
        deadline_seconds=45,
    )

    expected_block = {
        "status": "preflight_blocked",
        "reason": "calibration_image_pixel_limit_not_exercised",
    }
    assert challenge == expected_block
    assert queued == expected_block
    with sqlite3.connect(service.database_path) as connection:
        assert connection.execute(
            "SELECT COUNT(*) FROM inference_requests"
        ).fetchone()[0] == 0

    width, height = 4096, 2048
    scanline = b"\x00" + bytes(width * 3)
    full_image = tmp_path / "full-pixel-limit.png"
    full_image.write_bytes(
        _png(width, height, zlib.compress(scanline * height))
    )
    full_request = LlamaCppRequest(
        InferenceKind.VISION, "Describe the visible object.", full_image
    )

    full_challenge = service.calibration_challenge(
        full_request, deadline_seconds=45
    )

    assert full_challenge["status"] == "confirmation_required"
    assert full_challenge["workload_sha256"] != challenge.get("workload_sha256")


def test_prelaunch_pressure_reason_is_persisted_in_attempt_validation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    captured: dict[str, object] = {}

    class PressureAttempt:
        def __init__(self, authority_stop) -> None:
            pass

        def start(self, *, expected_memory_bytes: int) -> None:
            captured["expected_memory_bytes"] = expected_memory_bytes
            raise BackendPreparationError("resource_pressure", "pressure gate")

        def close(self) -> None:
            pass

    class UnstartedSupervisor:
        def __init__(self, *args, **kwargs) -> None:
            self.process_started = False

    class FinalizationStore:
        def finalize_inference_attempt(self, **values) -> bool:
            captured["validation"] = json.loads(values["validation_json"])
            captured["outcome"] = values["outcome"]
            return True

        def get_inference_provenance(self, job_id: str) -> dict[str, object]:
            return {
                "attempts": [
                    {
                        "attempt_id": "attempt-pressure",
                        "result": {
                            "outcome": captured["outcome"],
                            "validation": captured["validation"],
                        },
                    }
                ],
                "execution": {"resource_state": "available"},
            }

    monkeypatch.setattr(
        inference_service_module, "_InferenceExecutionAuthority", lambda *_: object()
    )
    monkeypatch.setattr(inference_service_module, "MetalAttempt", PressureAttempt)
    monkeypatch.setattr(
        inference_service_module, "ProcessSupervisor", UnstartedSupervisor
    )
    monkeypatch.setattr(
        inference_service_module, "DarwinProcessFootprint", lambda: object()
    )

    service = InferenceService(
        database_path=tmp_path / "pressure-stop.sqlite3",
        output_directory=tmp_path / "pressure-stop-output",
    )
    service._store = FinalizationStore()
    claim = SimpleNamespace(
        job_id="job-pressure",
        attempt_id="attempt-pressure",
        owner_id="owner-pressure",
        claim_epoch=1,
        fence_epoch=1,
    )
    prepared = SimpleNamespace(
        invocation=SimpleNamespace(
            runtime_config=SimpleNamespace(metal_device="MTL0"),
            argv=("llama-mtmd-cli",),
            environment={},
        ),
        admission=SimpleNamespace(
            profile=SimpleNamespace(
                pools=[
                    SimpleNamespace(
                        kind="system_ram",
                        id="system_ram",
                        total_bytes=64 * GIB,
                    )
                ],
                topology="unified_shared",
                shared_pool_ids=("metal:apple:unified_memory",),
            )
        ),
    )

    result = service._invoke_and_finalize(
        claim,
        prepared,
        _utc_now() + timedelta(minutes=1),
        InferenceKind.TEXT,
    )

    assert result.outcome == "runtime_failure"
    assert captured["validation"]["prelaunch_pressure_stop_reason"] == (
        "resource_pressure"
    )
    assert captured["expected_memory_bytes"] == 64 * 1024**3


def test_calibration_evidence_binds_the_measured_image_pixel_count(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from media_generation.inference import ResponseCategory, ResponseResult
    from media_generation.llama_cpp import RuntimeQualificationError

    profile, _ = _admission(InferenceKind.VISION)
    configuration = replace(_configuration(tmp_path, profile), metal_device="MTL0")
    candidate = tmp_path / "candidate.json"
    candidate.write_text("private candidate declaration", encoding="utf-8")
    service = InferenceService(
        database_path=tmp_path / "calibration-evidence.sqlite3",
        output_directory=tmp_path / "calibration-evidence-output",
        configuration=configuration,
        candidate_declaration_path=candidate,
    )
    pool = SimpleNamespace(
        kind="system_ram",
        id="system_ram",
        total_bytes=16 * GIB,
        available_bytes=8 * GIB,
        headroom_bytes=8 * GIB,
    )
    prepared = SimpleNamespace(
        image_pixel_count=6,
        invocation=SimpleNamespace(
            runtime_config=configuration,
            configuration={"runtime": "pinned"},
            argv=("--mmproj-offload",),
        ),
        admission=SimpleNamespace(
            profile=SimpleNamespace(
                pools=[pool],
                topology="unified_shared",
                shared_pool_ids=("metal:apple:unified_memory",),
                fingerprint="f" * 64,
            ),
            demand=SimpleNamespace(to_dict=lambda: {"kind": "vision"}),
        ),
    )
    observation = SimpleNamespace(
        exit_code=0,
        signal=None,
        stop_reason=None,
        process_group_terminated=True,
        inherited_streams_retained_after_reap=False,
        stream_state_unknown=False,
        darwin_process_resource={
            "status": "complete",
            "lifetime_max_phys_footprint_bytes": 512,
        },
        stderr_bytes=0,
        stderr_sha256="0" * 64,
        to_mapping=lambda: {"status": "settled"},
    )
    outcome = SimpleNamespace(
        observation=observation,
        response=ResponseResult(ResponseCategory.VALID_OUTPUT, value={}),
        stderr_prefix=b"",
        stdout_bytes=32,
        stdout_sha256="1" * 64,
    )
    monkeypatch.setattr(
        inference_service_module,
        "summarize_metal_calibration_diagnostics",
        lambda *args, **kwargs: {
            "metal_buffer_bytes": 256,
            "offloaded_layers": 1,
            "total_layers": 1,
        },
    )

    with pytest.raises(RuntimeQualificationError, match="image pixel bound"):
        service._calibration_execution_evidence(
            prepared, outcome, InferenceKind.VISION
        )

    prepared.image_pixel_count = 8_388_608
    evidence = service._calibration_execution_evidence(
        prepared, outcome, InferenceKind.VISION
    )

    assert evidence["measured_image_pixels"] == 8_388_608
    assert evidence["resource"]["measured_image_pixels"] == 8_388_608
