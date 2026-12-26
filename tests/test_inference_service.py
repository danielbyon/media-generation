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

import media_generation.cli as inference_cli_module
import media_generation.inference_service as inference_service_module
import media_generation.llama_cpp as llama_cpp_module
from media_generation.character_analysis import make_character_analysis_marker
from media_generation.admission import (
    CapacityPool,
    build_admission_profile,
    digest_value,
    evaluate_admission,
    parse_admission_policy,
    parse_workload_demand,
)
from media_generation.admission_store import PendingAdmission
from media_generation.errors import BackendEvidenceError, BackendPreparationError
from media_generation.inference import (
    CHARACTER_ANALYSIS_CONTRACT_ID,
    SCENE_PLANNING_CONTRACT_ID,
    InferenceKind,
    ResponseCategory,
    ResponseResult,
    ScenePlanningSchemaFailureCode,
    ScenePlanningSchemaPathId,
    response_contract,
)
from media_generation.llama_cpp import (
    LlamaCppComponent,
    LlamaCppConfiguration,
    LlamaCppRequest,
    RuntimeQualification,
    prepare_invocation,
    private_workspace,
)
from media_generation.inference_service import (
    InferenceService,
    _PreflightBlocked,
    _scene_planning_schema_diagnostic_fields,
    _timestamp,
    _utc_now,
)
from media_generation.scene_planning import make_scene_planning_marker
from media_generation.privacy import PrivacyComplianceStatus
from media_generation.store import InferenceRequestPeek
from test_resource_admission import GIB, inventory_report, workload_demand
from test_llama_cpp import _qualification
from test_image_ingest import _png
from test_scene_store import _store as _scene_store


def _configuration(tmp_path: Path, profile) -> LlamaCppConfiguration:
    tmp_path.mkdir(parents=True, exist_ok=True)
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


def test_mac_cache_path_changes_calibration_configuration_identity(
    tmp_path: Path,
) -> None:
    profile, _ = _admission(InferenceKind.TEXT)
    configuration = replace(
        _configuration(tmp_path, profile),
        metal_device="MTL0",
    )
    candidate_path = tmp_path / "candidate.json"
    candidate_path.write_text("{}", encoding="utf-8")
    service = InferenceService(
        database_path=tmp_path / "qualification.sqlite3",
        output_directory=tmp_path / "outputs",
        configuration=configuration,
        candidate_declaration_path=candidate_path,
    )

    with private_workspace(tmp_path) as workspace:
        prepared = prepare_invocation(
            configuration,
            LlamaCppRequest(InferenceKind.TEXT, "Return a short answer."),
            workspace=workspace,
        )

    effective_configuration = prepared.configuration
    assert effective_configuration["runtime"]["cache_directory"] == ".llama-cache"
    previous_configuration = dict(effective_configuration)
    previous_runtime = dict(effective_configuration["runtime"])
    previous_runtime.pop("cache_directory")
    previous_configuration["runtime"] = previous_runtime

    previous_identity = service._calibration_identity(
        InferenceKind.TEXT, previous_configuration
    )
    current_identity = service._calibration_identity(
        InferenceKind.TEXT, effective_configuration
    )

    assert current_identity["candidate_sha256"] == previous_identity["candidate_sha256"]
    assert (
        current_identity["configuration_sha256"]
        != previous_identity["configuration_sha256"]
    )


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
    identity = service._calibration_identity(
        InferenceKind.TEXT, configuration_mapping
    )
    evidence = {
        "version": None,
        "kind": None,
        "candidate_sha256": identity["candidate_sha256"],
        "configuration_sha256": identity["configuration_sha256"],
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


def test_scene_planning_schema_diagnostic_fields_are_contract_scoped() -> None:
    rejected = ResponseResult(
        ResponseCategory.SCHEMA_REJECTION,
        schema_failure_code=ScenePlanningSchemaFailureCode.MIN_LENGTH,
        schema_path_id=ScenePlanningSchemaPathId.PROPOSAL_ACTIVITY,
    )

    fields = _scene_planning_schema_diagnostic_fields(
        InferenceKind.TEXT,
        SCENE_PLANNING_CONTRACT_ID,
        rejected,
    )

    assert fields == {
        "schema_failure_code": "min_length",
        "schema_path_id": "proposal.fields.activity",
    }
    assert _scene_planning_schema_diagnostic_fields(
        InferenceKind.TEXT, None, rejected
    ) == {}
    assert _scene_planning_schema_diagnostic_fields(
        InferenceKind.VISION, SCENE_PLANNING_CONTRACT_ID, rejected
    ) == {}
    assert _scene_planning_schema_diagnostic_fields(
        InferenceKind.TEXT,
        SCENE_PLANNING_CONTRACT_ID,
        ResponseResult(ResponseCategory.VALID_OUTPUT),
    ) == {}
    assert _scene_planning_schema_diagnostic_fields(
        InferenceKind.TEXT,
        SCENE_PLANNING_CONTRACT_ID,
        ResponseResult(ResponseCategory.SCHEMA_REJECTION),
    ) == {
        "schema_failure_code": "unknown",
        "schema_path_id": "unknown",
    }


def test_scene_planning_stream_requires_counter_bound_calibration(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    profile, demand = _admission(InferenceKind.TEXT, inventory_mode="local")
    counter = tmp_path / "token-counter"
    counter.write_bytes(b"qualified counter executable")
    counter.chmod(0o700)
    configuration = replace(
        _configuration(tmp_path, profile),
        max_tokens=512,
        metal_device="MTL0",
        token_counter_executable_path=counter,
    )
    request = LlamaCppRequest(
        kind=InferenceKind.TEXT,
        prompt="A deterministic scene-planning fixture.",
        contract_id=SCENE_PLANNING_CONTRACT_ID,
    )
    workspace_root = tmp_path / "counter-calibration-workspace"
    workspace_root.mkdir(mode=0o700)
    with private_workspace(workspace_root) as workspace:
        prepared = prepare_invocation(configuration, request, workspace=workspace)
    monkeypatch.setattr(
        llama_cpp_module,
        "LLAMA_CPP_SCENE_PLANNING_BINARY_SHA256",
        hashlib.sha256(configuration.executable_path.read_bytes()).hexdigest(),
    )
    qualification = _qualification(
        configuration, prepared, contract_id=SCENE_PLANNING_CONTRACT_ID
    )
    candidate = tmp_path / "candidate.json"
    candidate.write_text("{}", encoding="utf-8")
    service = InferenceService(
        database_path=tmp_path / "planning-qualification.sqlite3",
        output_directory=tmp_path / "planning-qualification-output",
        configuration=configuration,
        runtime_qualification={InferenceKind.TEXT: qualification},
        candidate_declaration_path=candidate,
        admission_profile=profile,
        workload_demand={InferenceKind.TEXT: demand},
    )
    lookups: list[dict[str, object]] = []
    monkeypatch.setattr(
        service._store,
        "get_completed_inference_calibration",
        lambda **kwargs: lookups.append(kwargs) or None,
    )

    restored = service._runtime_qualification_for(
        InferenceKind.TEXT,
        prepared.configuration,
        SCENE_PLANNING_CONTRACT_ID,
    )

    assert restored is None
    assert len(lookups) == 1
    expected_identity = service._calibration_identity(
        InferenceKind.TEXT,
        prepared.configuration,
        SCENE_PLANNING_CONTRACT_ID,
    )
    assert lookups[0]["identity"] == expected_identity
    counter_identity = prepared.configuration["scene_planning_token_counter"]
    assert isinstance(counter_identity, dict)
    assert counter_identity["executable_sha256"] == hashlib.sha256(
        counter.read_bytes()
    ).hexdigest()


def test_calibration_surfaces_durable_scene_planning_preflight_failure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    kind = InferenceKind.TEXT
    profile, _ = _admission(kind, inventory_mode="local")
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
    profile_digest_material = profile.to_dict()
    profile_digest_material.pop("fingerprint")
    profile = replace(profile, fingerprint=digest_value(profile_digest_material))
    demand_payload = workload_demand(
        kind=kind.value,
        system_ram_bytes=16 * GIB,
        accelerator_memory_bytes=0,
    )
    demand_payload["context"] = {"status": "known", "tokens": 4096}
    demand = parse_workload_demand(demand_payload)

    counter = tmp_path / "token-counter"
    counter.write_bytes(b"synthetic token-counter executable")
    counter.chmod(0o700)
    configuration = replace(
        _configuration(tmp_path / "runtime", profile),
        metal_device="MTL0",
        context_tokens=4096,
        max_tokens=512,
        token_counter_executable_path=counter,
    )
    request = LlamaCppRequest(
        kind=kind,
        prompt="A deterministic scene-planning fixture.",
        contract_id=SCENE_PLANNING_CONTRACT_ID,
    )
    workspace_root = tmp_path / "calibration-qualification-workspace"
    workspace_root.mkdir(mode=0o700)
    with private_workspace(workspace_root) as workspace:
        prepared = prepare_invocation(configuration, request, workspace=workspace)
    monkeypatch.setattr(
        llama_cpp_module,
        "LLAMA_CPP_SCENE_PLANNING_BINARY_SHA256",
        hashlib.sha256(configuration.executable_path.read_bytes()).hexdigest(),
    )
    qualification = _qualification(
        configuration, prepared, contract_id=SCENE_PLANNING_CONTRACT_ID
    )
    # This test stops at request preflight and never dispatches a runtime.
    monkeypatch.setattr(
        RuntimeQualification,
        "require_static_for",
        lambda _self, *_args, **_kwargs: None,
    )
    candidate = tmp_path / "candidate.json"
    candidate.write_text("{}", encoding="utf-8")
    service = InferenceService(
        database_path=tmp_path / "calibration.sqlite3",
        output_directory=tmp_path / "calibration-output",
        configuration=configuration,
        runtime_qualification={kind: qualification},
        candidate_declaration_path=candidate,
        admission_profile=profile,
        workload_demand={kind: demand},
    )
    monkeypatch.setattr(
        inference_service_module, "sys", SimpleNamespace(platform="darwin")
    )
    monkeypatch.setattr(service, "_verified_candidate", lambda _kind, _deadline: None)

    idempotency_key = "scene-planning-calibration-preflight-failure"
    challenge = service.calibration_challenge(
        request, idempotency_key=idempotency_key, deadline_seconds=30
    )
    assert challenge["status"] == "confirmation_required"
    counter_calls = 0

    def count_once_then_fail(_configuration, _prompts, *, timeout_seconds=None, deadline=None):
        nonlocal counter_calls
        counter_calls += 1
        if counter_calls == 1:
            return (8,)
        assert deadline is not None and timeout_seconds is None
        raise RuntimeError("synthetic worker preflight failure")

    monkeypatch.setattr(
        inference_service_module, "count_scene_planning_token_batch", count_once_then_fail
    )
    result = service.calibrate(
        idempotency_key,
        request,
        confirmation=str(challenge["confirmation"]),
        deadline_seconds=30,
    )

    assert counter_calls == 2, result
    assert result["status"] == "failed"
    assert result["execution"]["status"] == "complete"
    assert result["execution"]["jobs"][0]["status"] == "failed"
    assert result["execution"]["jobs"][0]["reason"] == (
        "scene_planning_token_counter_failed"
    )
    assert result["execution"]["jobs"][0]["failure_scope"] == "request"
    job_id = str(result["job_id"])
    provenance = service.provenance(job_id)
    assert provenance["status"] == "failed"
    assert provenance["attempts"] == []
    identity = service._calibration_identity(
        kind, prepared.configuration, SCENE_PLANNING_CONTRACT_ID
    )
    assert service._store.get_completed_inference_calibration(
        adapter_id=inference_service_module.LLAMA_CPP_ADAPTER_ID,
        identity=identity,
    ) is None


def test_scene_planning_enqueue_rejects_runtime_context_above_4096(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    profile, _demand = _admission(InferenceKind.TEXT)
    configuration = replace(
        _configuration(tmp_path / "runtime", profile),
        context_tokens=8192,
        max_tokens=512,
        image_min_tokens=1024,
        image_max_tokens=4096,
        coordinate_convention="processed-image-pixels",
    )
    service = InferenceService(
        database_path=tmp_path / "planner-context.sqlite3",
        output_directory=tmp_path / "planner-context-output",
        configuration=configuration,
    )
    request = LlamaCppRequest(
        kind=InferenceKind.TEXT,
        prompt="A deterministic planning request.",
        contract_id=SCENE_PLANNING_CONTRACT_ID,
    )
    marker = make_scene_planning_marker(
        project_id="project-1",
        character_id="character-1",
        character_revision_id="revision-1",
        character_revision_digest="a" * 64,
        mode="director",
        idempotency_key="planner-context-key",
        intent_sha256="b" * 64,
    )
    monkeypatch.setattr(
        inference_service_module,
        "count_scene_planning_token_batch",
        lambda *_args, **_kwargs: pytest.fail(
            "an unsupported context profile must be rejected before tokenization"
        ),
    )

    result = service.enqueue(
        "planner-context-key",
        request,
        scene_planning_marker=marker,
    )

    assert result == {
        "status": "preflight_blocked",
        "reason": "scene_planning_context_configuration_invalid",
    }
    assert service.scene_planning_operation("planner-context-key") is None


def test_scene_planning_operation_reports_persisted_blocked_admission(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _, character_revision = _scene_store(tmp_path)
    profile, demand = _admission(InferenceKind.TEXT, inventory_mode="local")
    counter = tmp_path / "token-counter"
    counter.write_bytes(b"planning counter fixture")
    counter.chmod(0o700)
    configuration = replace(
        _configuration(tmp_path / "runtime", profile),
        max_tokens=512,
        token_counter_executable_path=counter,
    )
    service = InferenceService(
        database_path=tmp_path / "scene.sqlite3",
        output_directory=tmp_path / "blocked-planning-output",
        configuration=configuration,
        admission_profile=profile,
        workload_demand={InferenceKind.TEXT: demand},
    )
    monkeypatch.setattr(
        inference_service_module,
        "count_scene_planning_token_batch",
        lambda *_args, **_kwargs: [1],
    )
    marker = make_scene_planning_marker(
        project_id=character_revision.creation_project_id,
        character_id=character_revision.character_id,
        character_revision_id=character_revision.revision_id,
        character_revision_digest=character_revision.snapshot_digest,
        mode="assisted",
        idempotency_key="blocked-planning-operation",
        intent_sha256="b" * 64,
    )

    queued = service.enqueue(
        "blocked-planning-operation",
        LlamaCppRequest(
            kind=InferenceKind.TEXT,
            prompt="A deterministic planning request.",
            contract_id=SCENE_PLANNING_CONTRACT_ID,
        ),
        scene_planning_marker=marker,
    )

    assert queued["status"] == "blocked"
    operation = service.scene_planning_operation("blocked-planning-operation")
    assert operation is not None
    assert operation["status"] == "blocked"
    assert operation["retry_eligible"] is False


def test_scene_planning_lookup_treats_ordinary_text_key_as_miss_and_keeps_conflict(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import sqlite3

    profile, demand = _admission(InferenceKind.TEXT, inventory_mode="local")
    counter = tmp_path / "token-counter"
    counter.write_bytes(b"planning counter fixture")
    counter.chmod(0o700)
    configuration = replace(
        _configuration(tmp_path / "runtime", profile),
        max_tokens=512,
        token_counter_executable_path=counter,
    )
    service = InferenceService(
        database_path=tmp_path / "shared-inference-key.sqlite3",
        output_directory=tmp_path / "shared-inference-key-output",
        configuration=configuration,
        admission_profile=profile,
        workload_demand={InferenceKind.TEXT: demand},
    )
    monkeypatch.setattr(
        inference_service_module,
        "count_scene_planning_token_batch",
        lambda *_args, **_kwargs: [1],
    )
    dispatches: list[str] = []
    monkeypatch.setattr(
        inference_service_module,
        "execute_invocation",
        lambda *_args, **_kwargs: dispatches.append("unexpected dispatch"),
    )

    operation_key = "shared-text-planning-key"
    ordinary = service.enqueue(
        operation_key,
        LlamaCppRequest(InferenceKind.TEXT, "A synthetic ordinary text request."),
    )
    assert ordinary["status"] in {"queued", "blocked"}
    assert service.scene_planning_operation(operation_key) is None

    marker = make_scene_planning_marker(
        project_id="synthetic-project",
        character_id="synthetic-character",
        character_revision_id="synthetic-revision",
        character_revision_digest="a" * 64,
        mode="assisted",
        idempotency_key=operation_key,
        intent_sha256="b" * 64,
    )
    conflict = service.enqueue(
        operation_key,
        LlamaCppRequest(
            InferenceKind.TEXT,
            "A synthetic scene-planning request.",
            contract_id=SCENE_PLANNING_CONTRACT_ID,
        ),
        scene_planning_marker=marker,
    )

    assert conflict == {
        "status": "preflight_blocked",
        "reason": "idempotency_conflict",
    }
    with sqlite3.connect(service.database_path) as connection:
        assert connection.execute(
            "SELECT COUNT(*) FROM inference_requests WHERE idempotency_key = ?",
            (operation_key,),
        ).fetchone()[0] == 1
    assert service.provenance(str(ordinary["job_id"]))["attempts"] == []
    assert dispatches == []


@pytest.mark.parametrize(
    "binding", [
        "valid", "unbound-v1", "null-v1", "omitted-v1", "mismatched-v2",
        "historical-v1", "blank-version-v1", "wrong-schema-v1",
    ]
)
def test_scene_planning_lookup_checks_planning_calibration_binding(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, binding: str
) -> None:
    import hashlib

    from media_generation.inference_service import _canonical_json, _request_digest
    from media_generation.privacy import LLAMA_CPP_ADAPTER_ID

    profile, demand = _admission(InferenceKind.TEXT, inventory_mode="local")
    configuration = replace(
        _configuration(tmp_path / "runtime", profile),
        max_tokens=512,
        context_tokens=4096,
    )
    output_directory = tmp_path / "planning-calibration-output"
    request = LlamaCppRequest(
        InferenceKind.TEXT,
        "A synthetic planning calibration request.",
        contract_id=SCENE_PLANNING_CONTRACT_ID,
    )
    service = InferenceService(
        database_path=tmp_path / "planning-calibration.sqlite3",
        output_directory=output_directory,
        configuration=configuration,
        admission_profile=profile,
        workload_demand={InferenceKind.TEXT: demand},
    )
    now = _utc_now()
    deadline_seconds = 45
    deadline_at = _timestamp(now + timedelta(seconds=deadline_seconds))
    request_value = service._request_document(request, deadline_at, deadline_seconds)
    contract = request_value["response_contract"]
    assert isinstance(contract, dict)
    calibration_identity = {
        "kind": InferenceKind.TEXT.value,
        "candidate_sha256": "a" * 64,
        "configuration_sha256": "b" * 64,
        "response_contract_id": SCENE_PLANNING_CONTRACT_ID,
        "response_contract_identity_sha256": hashlib.sha256(
            _canonical_json(contract).encode("utf-8")
        ).hexdigest(),
    }
    monkeypatch.setattr(
        service,
        "_calibration_identity",
        lambda *_args, **_kwargs: calibration_identity,
    )
    with private_workspace(output_directory) as workspace:
        prepared = prepare_invocation(configuration, request, workspace=workspace)
        privacy = service._privacy_result(prepared)
        admission = service._admission_for(
            InferenceKind.TEXT,
            privacy,
            calibration=True,
            configuration_mapping=prepared.configuration,
            contract_id=SCENE_PLANNING_CONTRACT_ID,
        )
        assert admission is not None
        identity = service._calibration_identity(
            InferenceKind.TEXT,
            prepared.configuration,
            SCENE_PLANNING_CONTRACT_ID,
        )

    request_value["_calibration"] = {"version": 2, **identity}
    from media_generation.store import _inference_calibration_identity

    assert _inference_calibration_identity(request_value["_calibration"]) == identity
    if binding.endswith("-v1"):
        request_value["_calibration"] = {
            "version": 1,
            "kind": identity["kind"],
            "candidate_sha256": identity["candidate_sha256"],
            "configuration_sha256": identity["configuration_sha256"],
        }
        if binding == "null-v1":
            request_value["response_contract"] = None
        elif binding == "omitted-v1":
            del request_value["response_contract"]
        elif binding != "unbound-v1":
            ordinary = inference_service_module.response_contract(InferenceKind.TEXT)
            ordinary["validator_package_version"] = " " if binding == "blank-version-v1" else "4.23.0"
            if binding == "wrong-schema-v1":
                ordinary["schema_sha256"] = "0" * 64
            request_value["response_contract"] = ordinary
    elif binding == "mismatched-v2":
        request_value["_calibration"]["response_contract_identity_sha256"] = "0" * 64
    idempotency_key = "synthetic-planning-calibration-key"
    service._store.create_queued_inference(
        request_json=_canonical_json(request_value),
        request_digest=_request_digest(request_value),
        idempotency_key=idempotency_key,
        job_id="synthetic-planning-calibration-job",
        adapter_id=LLAMA_CPP_ADAPTER_ID,
        adapter_configuration_json=_canonical_json(prepared.configuration),
        resolved_working_directory=str(output_directory.resolve()),
        privacy_compliance_json=_canonical_json(privacy.to_dict()),
        containment_contract="process-contained/v1",
        deadline_at=deadline_at,
        timestamp=_timestamp(now),
        admission=admission,
        max_attempts=1,
    )

    if binding in {"valid", "omitted-v1", "historical-v1"}:
        assert service.scene_planning_operation(idempotency_key) is None
    else:
        with pytest.raises(BackendEvidenceError, match="calibration response contract"):
            service.scene_planning_operation(idempotency_key)


@pytest.mark.parametrize(
    "corruption",
    (
        "missing-marker",
        "invalid-marker",
        "invalid-calibration",
        "calibration-without-single-attempt-budget",
    ),
)
def test_scene_planning_lookup_fails_closed_for_corrupt_planning_rows(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    corruption: str,
) -> None:
    import sqlite3

    from media_generation.inference_service import _canonical_json

    profile, demand = _admission(InferenceKind.TEXT, inventory_mode="local")
    counter = tmp_path / "token-counter"
    counter.write_bytes(b"planning counter fixture")
    counter.chmod(0o700)
    configuration = replace(
        _configuration(tmp_path / "runtime", profile),
        max_tokens=512,
        token_counter_executable_path=counter,
    )
    service = InferenceService(
        database_path=tmp_path / "corrupt-planning-row.sqlite3",
        output_directory=tmp_path / "corrupt-planning-row-output",
        configuration=configuration,
        admission_profile=profile,
        workload_demand={InferenceKind.TEXT: demand},
    )
    monkeypatch.setattr(
        inference_service_module,
        "count_scene_planning_token_batch",
        lambda *_args, **_kwargs: [1],
    )
    operation_key = f"corrupt-planning-{corruption}"
    marker = make_scene_planning_marker(
        project_id="synthetic-project",
        character_id="synthetic-character",
        character_revision_id="synthetic-revision",
        character_revision_digest="a" * 64,
        mode="assisted",
        idempotency_key=operation_key,
        intent_sha256="b" * 64,
    )
    queued = service.enqueue(
        operation_key,
        LlamaCppRequest(
            InferenceKind.TEXT,
            "A synthetic scene-planning request.",
            contract_id=SCENE_PLANNING_CONTRACT_ID,
        ),
        scene_planning_marker=marker,
    )
    assert queued["status"] in {"queued", "blocked"}

    with sqlite3.connect(service.database_path) as connection:
        connection.row_factory = sqlite3.Row
        row = connection.execute(
            "SELECT job_id, request_json FROM inference_requests WHERE idempotency_key = ?",
            (operation_key,),
        ).fetchone()
        assert row is not None
        request_value = json.loads(row["request_json"])
        marker_key = inference_service_module.SCENE_PLANNING_MARKER_KEY
        if corruption == "missing-marker":
            request_value.pop(marker_key)
        elif corruption == "invalid-marker":
            request_value[marker_key] = {"version": 1}
        else:
            request_value.pop(marker_key)
            if corruption == "invalid-calibration":
                request_value["_calibration"] = {"version": 1}
            else:
                request_value["_calibration"] = {
                    "version": 2,
                    "kind": InferenceKind.TEXT.value,
                    "candidate_sha256": "a" * 64,
                    "configuration_sha256": "b" * 64,
                    "response_contract_id": SCENE_PLANNING_CONTRACT_ID,
                    "response_contract_identity_sha256": "c" * 64,
                }
        # Bypass the append-only guard only in this disposable DB to model corruption.
        connection.execute("DROP TRIGGER inference_requests_immutable_update")
        connection.execute(
            "UPDATE inference_requests SET request_json = ? WHERE job_id = ?",
            (_canonical_json(request_value), row["job_id"]),
        )

    with pytest.raises(BackendEvidenceError):
        service.scene_planning_operation(operation_key)


def test_queued_planning_context_configuration_failure_releases_admission(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _, character_revision = _scene_store(tmp_path)
    profile, demand = _admission(InferenceKind.TEXT)
    counter = tmp_path / "token-counter"
    counter.write_bytes(b"planning counter fixture")
    counter.chmod(0o700)
    configuration = replace(
        _configuration(tmp_path / "runtime", profile),
        max_tokens=512,
        token_counter_executable_path=counter,
    )
    database_path = tmp_path / "scene.sqlite3"
    output_directory = tmp_path / "changed-planner-context-output"
    service = InferenceService(
        database_path=database_path,
        output_directory=output_directory,
        configuration=configuration,
        admission_profile=profile,
        workload_demand={InferenceKind.TEXT: demand},
    )
    monkeypatch.setattr(
        inference_service_module,
        "count_scene_planning_token_batch",
        lambda *_args, **_kwargs: [1],
    )
    monkeypatch.setattr(
        service,
        "_admission_for",
        lambda *_args, **_kwargs: PendingAdmission(
            profile=profile,
            demand=demand,
            decision="queued",
            reason="test admission",
            required_bytes=evaluate_admission(profile, demand).required_bytes,
        ),
    )
    marker = make_scene_planning_marker(
        project_id=character_revision.creation_project_id,
        character_id=character_revision.character_id,
        character_revision_id=character_revision.revision_id,
        character_revision_digest=character_revision.snapshot_digest,
        mode="director",
        idempotency_key="queued-planner-context-change",
        intent_sha256="b" * 64,
    )

    queued = service.enqueue(
        "queued-planner-context-change",
        LlamaCppRequest(
            kind=InferenceKind.TEXT,
            prompt="A deterministic planning request.",
            contract_id=SCENE_PLANNING_CONTRACT_ID,
        ),
        scene_planning_marker=marker,
    )
    assert queued["status"] == "queued"
    job_id = str(queued["job_id"])

    changed_configuration = replace(
        configuration,
        context_tokens=8192,
        max_tokens=512,
        image_min_tokens=1024,
        image_max_tokens=4096,
        coordinate_convention="processed-image-pixels",
    )
    worker = InferenceService(
        database_path=database_path,
        output_directory=output_directory,
        configuration=changed_configuration,
        admission_profile=profile,
        workload_demand={InferenceKind.TEXT: demand},
    )
    monkeypatch.setattr(
        inference_service_module,
        "count_scene_planning_token_batch",
        lambda *_args, **_kwargs: pytest.fail(
            "invalid runtime context must be rejected before token counting"
        ),
    )

    result = worker.work(job_id=job_id)

    assert any(
        item.get("job_id") == job_id
        and item.get("status") == "failed"
        and item.get("reason") == "scene_planning_context_configuration_invalid"
        for item in result.get("jobs", [])
    )
    provenance = worker.provenance(job_id)
    assert provenance["attempts"] == []
    assert provenance["execution"]["status"] == "failed"
    assert provenance["execution"]["resource_state"] == "available"


def test_scene_planning_enqueue_rejects_zero_native_token_count(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    profile, _demand = _admission(InferenceKind.TEXT)
    configuration = _configuration(tmp_path / "runtime", profile)
    service = InferenceService(
        database_path=tmp_path / "planner-count.sqlite3",
        output_directory=tmp_path / "planner-count-output",
        configuration=configuration,
    )
    request = LlamaCppRequest(
        kind=InferenceKind.TEXT,
        prompt="A deterministic planning request.",
        contract_id=SCENE_PLANNING_CONTRACT_ID,
    )
    marker = make_scene_planning_marker(
        project_id="project-1",
        character_id="character-1",
        character_revision_id="revision-1",
        character_revision_digest="a" * 64,
        mode="director",
        idempotency_key="planner-zero-key",
        intent_sha256="b" * 64,
    )
    monkeypatch.setattr(
        inference_service_module,
        "count_scene_planning_token_batch",
        lambda *_args, **_kwargs: (0,),
    )

    result = service.enqueue(
        "planner-zero-key",
        request,
        scene_planning_marker=marker,
    )

    assert result == {
        "status": "preflight_blocked",
        "reason": "scene_planning_token_counter_failed",
    }
    assert service.scene_planning_operation("planner-zero-key") is None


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


def _run_inference_enqueue_cli(
    *,
    monkeypatch: pytest.MonkeyPatch,
    capsys,
    database_path: Path,
    output_directory: Path,
    request: LlamaCppRequest,
    configuration: LlamaCppConfiguration,
    qualification,
    admission_profile,
    workload_demand,
    idempotency_key: str,
    vision_configuration: LlamaCppConfiguration | None = None,
    candidate_path: Path | None = None,
    trusted_evidence_path: Path | None = None,
    trusted_evidence=(),
):
    request_file = database_path.parent / f"{idempotency_key}-request.json"
    request_document = {"kind": request.kind.value, "prompt": request.prompt}
    if request.image_path is not None:
        request_document["image_path"] = str(request.image_path)
    if request.contract_id is not None:
        request_document["contract_id"] = request.contract_id
    request_file.write_text(json.dumps(request_document), encoding="utf-8")

    monkeypatch.setattr(
        inference_cli_module,
        "_load_llama_cpp_configuration",
        lambda path: (
            vision_configuration
            if path.name == "vision-runtime.json" and vision_configuration is not None
            else configuration
        ),
    )
    monkeypatch.setattr(
        inference_cli_module,
        "_load_runtime_qualifications",
        lambda _path: {request.kind: qualification},
    )
    monkeypatch.setattr(
        inference_cli_module,
        "load_admission_profile",
        lambda *_paths: admission_profile,
    )
    monkeypatch.setattr(
        inference_cli_module,
        "_load_inference_workload_demands",
        lambda _path: {request.kind: workload_demand},
    )
    parsed_evidence_paths: list[Path] = []

    def parse_test_trusted_evidence(path: Path):
        parsed_evidence_paths.append(path)
        return tuple(trusted_evidence)

    monkeypatch.setattr(
        inference_cli_module, "parse_trusted_evidence", parse_test_trusted_evidence
    )

    arguments = [
        "inference", "enqueue",
        "--db", str(database_path),
        "--output-dir", str(output_directory),
        "--idempotency-key", idempotency_key,
        "--request-file", str(request_file),
        "--runtime-config", str(database_path.parent / "runtime.json"),
        "--runtime-qualification", str(database_path.parent / "qualification.json"),
        "--inventory-report", str(database_path.parent / "inventory.json"),
        "--admission-policy", str(database_path.parent / "policy.json"),
        "--workload-demands", str(database_path.parent / "demands.json"),
    ]
    if request.kind is InferenceKind.VISION and vision_configuration is not None:
        arguments.extend(
            ["--vision-runtime-config", str(database_path.parent / "vision-runtime.json")]
        )
    if candidate_path is not None:
        assert trusted_evidence_path is not None
        if request.kind is InferenceKind.VISION and vision_configuration is not None:
            arguments.extend(["--vision-candidate", str(candidate_path)])
            arguments.extend(["--vision-trusted-evidence", str(trusted_evidence_path)])
        else:
            arguments.extend(["--candidate", str(candidate_path)])
            arguments.extend(["--trusted-evidence", str(trusted_evidence_path)])

    exit_code = inference_cli_module.main(arguments)
    output = capsys.readouterr().out
    return exit_code, json.loads(output), parsed_evidence_paths, output


@pytest.mark.parametrize(
    ("kind", "qwen_vision", "calibration_reply", "contract_id", "peak_bytes"),
    [
        (kind, qwen_vision, calibration_reply, None, GIB)
        for kind, qwen_vision in (
            (InferenceKind.TEXT, False),
            (InferenceKind.VISION, True),
            (InferenceKind.VISION, False),
        )
        for calibration_reply in (
            "valid",
            "refusal",
            "invalid",
            "pending",
            "evidence_failure",
        )
    ]
    + [
        (InferenceKind.VISION, False, "valid", CHARACTER_ANALYSIS_CONTRACT_ID, GIB),
        (InferenceKind.TEXT, False, "valid", SCENE_PLANNING_CONTRACT_ID, GIB),
        (InferenceKind.TEXT, False, "valid", SCENE_PLANNING_CONTRACT_ID, 24 * GIB),
    ],
)
def test_calibration_transition_persists_restores_and_executes_with_shared_memory_alias(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys,
    kind: InferenceKind,
    qwen_vision: bool,
    calibration_reply: str,
    contract_id: str | None,
    peak_bytes: int,
) -> None:
    """Exercise calibration and ordinary dispatch through durable SQLite state."""
    if calibration_reply == "evidence_failure" and not qwen_vision:
        pytest.skip("the injected failure is specific to Qwen image-token evidence")

    import sqlite3
    import sys

    from media_generation.darwin import DarwinProcessFootprint
    from media_generation.supervisor import ProcessSupervisor

    static_runtime_bindings: list[tuple[InferenceKind, str | None]] = []
    static_deadlines: list[float | None] = []
    original_require_static_for = RuntimeQualification.require_static_for

    def record_static_runtime_binding(
        qualification,
        configuration,
        inference_kind,
        response_contract_id=None,
        *,
        deadline=None,
    ):
        static_runtime_bindings.append((inference_kind, response_contract_id))
        static_deadlines.append(deadline)
        return original_require_static_for(
            qualification,
            configuration,
            inference_kind,
            response_contract_id,
            deadline=deadline,
        )

    monkeypatch.setattr(
        RuntimeQualification,
        "require_static_for",
        record_static_runtime_binding,
    )

    demand_bytes = (16 if kind is InferenceKind.TEXT else 64) * GIB
    profile, _ = _admission(kind, inventory_mode="local")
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
    profile_digest_material = profile.to_dict()
    profile_digest_material.pop("fingerprint")
    profile = replace(profile, fingerprint=digest_value(profile_digest_material))
    demand_payload = workload_demand(
        kind=kind.value,
        system_ram_bytes=demand_bytes,
        accelerator_memory_bytes=0,
    )
    context_tokens = 8192 if qwen_vision else 4096
    demand_payload["context"] = {"status": "known", "tokens": context_tokens}
    demand = parse_workload_demand(demand_payload)

    token_counter_path = None
    if contract_id == SCENE_PLANNING_CONTRACT_ID:
        token_counter_path = tmp_path / "vocabulary-counter"
        token_counter_path.write_text(
            f"#!{sys.executable}\n"
            "import sys\n"
            "prompts = sys.stdin.buffer.read().split(b'\\x00')\n"
            "sys.stdout.write('\\n'.join("
            "'4096' if b'Validation category:' in prompt else '8' "
            "for prompt in prompts))\n",
            encoding="utf-8",
        )
        token_counter_path.chmod(0o700)

    image_path = None
    if kind is InferenceKind.VISION:
        image_path = tmp_path / "calibration-image.png"
        Image.new("RGB", (4096, 2048), color="white").save(image_path)
        prompt = "Identify the red rectangle, blue circle, and green triangle."
    else:
        prompt = (
            "The cedar box contains 7 brass keys. The blue folder contains 3 maps. "
            "Return the count for each item and include evidence_spans copied exactly "
            "from these sentences."
        )
    request = LlamaCppRequest(kind, prompt, image_path, contract_id=contract_id)
    if contract_id == CHARACTER_ANALYSIS_CONTRACT_ID:
        expected_result = {
            "status": "ok",
            "traits": [
                {
                    "key": "Eye color",
                    "value": "amber",
                    "observation": "Warm amber pixels are visible near the pupil.",
                    "uncertainty_note": "Lighting may shift the apparent shade.",
                }
            ],
        }
    elif contract_id == SCENE_PLANNING_CONTRACT_ID:
        expected_result = {
            "status": "proposals",
            "message": "A quiet scene with clear visual detail.",
            "proposals": [
                {
                    "title": "Quiet lookout",
                    "summary": "The character pauses on a ridge at dawn.",
                    "theme": "Patient anticipation",
                    "fields": {
                        "activity": "watching the sunrise",
                        "location": "a quiet ridge",
                        "camera": "wide view",
                        "lighting": "soft gold dawn",
                        "mood": "calm anticipation",
                    },
                }
            ],
        }
    elif kind is InferenceKind.VISION:
        expected_result = {
            "status": "ok",
            "observations": [
                {
                    "label": "red rectangle",
                    "normalized_box": [0.1, 0.1, 0.3, 0.3],
                },
                {
                    "label": "blue circle",
                    "normalized_box": [0.4, 0.4, 0.6, 0.6],
                },
                {
                    "label": "green triangle",
                    "normalized_box": [0.7, 0.7, 0.9, 0.9],
                },
            ],
        }
    else:
        expected_result = {
            "status": "ok",
            "answer": "7 brass keys; 3 maps.",
            "evidence_spans": [
                "The cedar box contains 7 brass keys.",
                "The blue folder contains 3 maps.",
            ],
        }
    configuration = replace(
        _configuration(tmp_path / f"{kind.value}-runtime", profile),
        metal_device="MTL0",
        max_tokens=512,
        context_tokens=context_tokens,
        **(
            {
                "image_min_tokens": 1024,
                "image_max_tokens": 4096,
                "coordinate_convention": "processed-image-pixels",
            }
            if kind is InferenceKind.VISION and qwen_vision
            else {}
        ),
        token_counter_executable_path=token_counter_path,
    )
    default_configuration = (
        _configuration(tmp_path / "text-fallback-runtime", profile)
        if kind is InferenceKind.VISION
        else configuration
    )

    counter_path = tmp_path / "controlled-runtime-count.txt"
    raw_capture_directory = tmp_path / "raw-responses"
    raw_capture_directory.mkdir()
    second_reply = (
        calibration_reply
        if calibration_reply in {"valid", "refusal", "invalid"}
        else "valid"
    )
    response_modes = (
        ("valid", second_reply, "valid", "invalid", "valid")
        if contract_id == SCENE_PLANNING_CONTRACT_ID
        else ("valid", second_reply, "valid")
    )
    runtime_script = "\n".join(
        [
            f"#!{sys.executable}",
            "import json",
            "import sys",
            "from pathlib import Path",
            f"counter = Path({str(counter_path)!r})",
            f"capture_dir = Path({str(raw_capture_directory)!r})",
            f"evidence_failure = {calibration_reply == 'evidence_failure'!r}",
            f"qwen_vision = {qwen_vision!r}",
            f"character_analysis = {contract_id == CHARACTER_ANALYSIS_CONTRACT_ID!r}",
            f"scene_planning = {contract_id == SCENE_PLANNING_CONTRACT_ID!r}",
            f"character_analysis_result = {expected_result!r}",
            f"scene_planning_result = {expected_result!r}",
            "previous = int(counter.read_text()) if counter.exists() else 0",
            "counter.write_text(str(previous + 1))",
            f"modes = {list(response_modes)!r}",
            "mode = modes[previous] if previous < len(modes) else 'valid'",
            "vision = '--image' in sys.argv",
            "if mode == 'invalid':",
            "    response = {'status': 'unexpected'}",
            "elif mode == 'refusal':",
            "    response = {'status': 'refused', 'reason': 'Controlled refusal.'}",
            "elif character_analysis:",
            "    response = character_analysis_result",
            "elif scene_planning:",
            "    response = scene_planning_result",
            "elif vision and qwen_vision:",
            "    response = {'status': 'ok', 'observations': [",
            "        {'label': 'red rectangle', 'normalized_box': [252, 126, 756, 378]},",
            "        {'label': 'blue circle', 'normalized_box': [1008, 504, 1512, 756]},",
            "        {'label': 'green triangle', 'normalized_box': [1764, 882, 2268, 1134]},",
            "    ]}",
            "elif vision:",
            "    response = {'status': 'ok', 'observations': [",
            "        {'label': 'red rectangle', 'normalized_box': [0.1, 0.1, 0.3, 0.3]},",
            "        {'label': 'blue circle', 'normalized_box': [0.4, 0.4, 0.6, 0.6]},",
            "        {'label': 'green triangle', 'normalized_box': [0.7, 0.7, 0.9, 0.9]},",
            "    ]}",
            "else:",
            "    response = {'status': 'ok', 'answer': '7 brass keys; 3 maps.',",
            "        'evidence_spans': ['The cedar box contains 7 brass keys.',",
            "        'The blue folder contains 3 maps.']}",
            "raw_response = json.dumps(response, separators=(',', ':')).encode('utf-8') + b'\\n'",
            "capture_dir.joinpath(f'response-{previous + 1}.bin').write_bytes(raw_response)",
            "sys.stdout.buffer.write(raw_response)",
            "sys.stdout.buffer.flush()",
            "diagnostics = [",
            "    'llama_model_load: using device MTL0 (Apple GPU) (0)',",
            "    'llm_load_tensors: offloaded 27/27 layers to GPU',",
            "    'llm_load_tensors: MTL0 model buffer size = 50.00 MiB',",
            "    'llama_kv_cache_init: MTL0 KV buffer size = 4.00 MiB',",
            "    'alloc_compute_meta: MTL0 compute buffer size = 2.00 MiB',",
            "]",
            "if vision:",
            "    diagnostics.extend([",
            "        'clip_model_load: CLIP using MTL0 backend',",
            "        'clip_model_load: patch_size: 14',",
            "        'clip_model_load: n_merge: 2',",
            "        'clip_model_load: flash attention is disabled',",
            "        'mtmd_helper_eval_chunk_single: encoding image slice...',",
            "        'mtmd_helper_eval_chunk_single: image slice encoded in 41 ms',",
            "    ])",
            "    if evidence_failure and previous == 1:",
            "        diagnostics.extend([",
            "            'mtmd_helper_decode_image_chunk: decoding image batch 1/2, n_tokens_batch = 2048',",
            "            'mtmd_helper_decode_image_chunk: image decoded (batch 1/2) in 82 ms',",
            "            'mtmd_helper_decode_image_chunk: decoding image batch 2/2, n_tokens_batch = 2002',",
            "        ])",
            "    else:",
            "        diagnostics.extend([",
            "            'mtmd_helper_decode_image_chunk: decoding image batch 1/2, n_tokens_batch = 2048',",
            "            'mtmd_helper_decode_image_chunk: image decoded (batch 1/2) in 82 ms',",
            "            'mtmd_helper_decode_image_chunk: decoding image batch 2/2, n_tokens_batch = 2002',",
            "            'mtmd_helper_decode_image_chunk: image decoded (batch 2/2) in 79 ms',",
            "        ])",
            "print('\\n'.join(diagnostics), file=sys.stderr)",
        ]
    ) + "\n"
    configuration.executable_path.write_text(runtime_script, encoding="utf-8")
    configuration.executable_path.chmod(0o700)

    def declared_file(path: Path):
        return SimpleNamespace(
            resolved_path=lambda _roots, value=path: value,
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
    candidate = tmp_path / "candidate.json"
    candidate.write_text("controlled candidate declaration", encoding="utf-8")
    trusted_evidence_path = tmp_path / "trusted-evidence.json"
    trusted_evidence_path.write_text("controlled trusted evidence", encoding="utf-8")
    monkeypatch.setattr(
        inference_service_module,
        "sys",
        SimpleNamespace(platform="darwin"),
    )
    monkeypatch.setattr(inference_service_module, "parse_candidate", lambda _path: declaration)
    monkeypatch.setattr(
        inference_service_module,
        "verify_candidate",
        lambda *_args, **_kwargs: {
            "status": "ready",
            "evidence": {"independent_evidence_authority": "ready"},
        },
    )
    monkeypatch.setattr(
        inference_service_module,
        "DarwinProcessFootprint",
        lambda: DarwinProcessFootprint(query=lambda _pid: peak_bytes),
    )
    monkeypatch.setattr(ProcessSupervisor, "_wait_group_empty", lambda _self, _pid: True)

    class ControlledMetalAttempt:
        def __init__(self, authority_stop) -> None:
            self._authority_stop = authority_stop

        def start(self, *, expected_memory_bytes: int) -> None:
            assert expected_memory_bytes == 128 * GIB
            assert self._authority_stop() is None

        def stop_reason(self):
            return self._authority_stop()

        def close(self) -> None:
            return None

    monkeypatch.setattr(
        inference_service_module, "MetalAttempt", ControlledMetalAttempt
    )
    if contract_id == SCENE_PLANNING_CONTRACT_ID:
        enqueue = InferenceService.enqueue

        def enqueue_with_planning_marker(
            owner,
            idempotency_key,
            submitted_request,
            *args,
            **kwargs,
        ):
            if submitted_request.contract_id == SCENE_PLANNING_CONTRACT_ID:
                kwargs.setdefault(
                    "scene_planning_marker",
                    make_scene_planning_marker(
                        project_id="qualification-project",
                        character_id="qualification-character",
                        character_revision_id="qualification-revision",
                        character_revision_digest="a" * 64,
                        mode="director",
                        idempotency_key=idempotency_key,
                        intent_sha256="b" * 64,
                    ),
                )
            return enqueue(owner, idempotency_key, submitted_request, *args, **kwargs)

        monkeypatch.setattr(InferenceService, "enqueue", enqueue_with_planning_marker)

    if contract_id == SCENE_PLANNING_CONTRACT_ID:
        monkeypatch.setattr(
            llama_cpp_module,
            "LLAMA_CPP_SCENE_PLANNING_BINARY_SHA256",
            hashlib.sha256(configuration.executable_path.read_bytes()).hexdigest(),
        )
    with private_workspace(tmp_path) as workspace:
        prepared = prepare_invocation(configuration, request, workspace=workspace)
        full_qualification = _qualification(
            configuration, prepared, contract_id=contract_id
        )
    full_qualification = replace(
        full_qualification,
        build=replace(full_qualification.build, metal_enabled=True),
    )
    static_qualification = replace(
        full_qualification,
        response_stream=None,
        hardware=None,
        resources=None,
    )

    database_path = tmp_path / "calibration-transition.sqlite3"
    output_directory = tmp_path / "calibration-output"
    service = InferenceService(
        database_path=database_path,
        output_directory=output_directory,
        configuration=default_configuration,
        configurations_by_kind={kind: configuration},
        runtime_qualification={kind: static_qualification},
        candidate_declarations_by_kind={kind: candidate},
        candidate_trusted_evidence_by_kind={kind: ()},
        admission_profile=profile,
        workload_demand={kind: demand},
    )
    refused_authorization = service.calibrate(
        f"{kind.value}-unauthorized",
        request,
        confirmation="not the challenge confirmation",
        deadline_seconds=45,
    )
    assert refused_authorization == {
        "status": "preflight_blocked",
        "reason": "calibration_not_authorized",
    }
    assert not counter_path.exists()

    first_key = f"{kind.value}-calibration-first"
    first_challenge = service.calibration_challenge(
        request, idempotency_key=first_key, deadline_seconds=45
    )
    assert first_challenge["status"] == "confirmation_required"
    first_calibration = service.calibrate(
        first_key,
        request,
        confirmation=str(first_challenge["confirmation"]),
        deadline_seconds=45,
    )
    assert first_calibration["status"] == "calibration_complete"
    assert service.scene_planning_operation(first_key) is None
    first_job_id = str(first_calibration["job_id"])
    first_provenance = service.provenance(first_job_id)
    assert first_provenance["attempts"][0]["result"]["validation"]["category"] == (
        "valid_output"
    )

    identity = service._calibration_identity(
        kind, prepared.configuration, contract_id
    )
    first_persisted = service._store.get_completed_inference_calibration(
        adapter_id=inference_service_module.LLAMA_CPP_ADAPTER_ID,
        identity=identity,
    )
    assert first_persisted is not None
    assert first_persisted["job_id"] == first_job_id

    newer_key = f"{kind.value}-calibration-newer"
    wrong_key_confirmation = service.calibrate(
        newer_key,
        request,
        confirmation=str(first_challenge["confirmation"]),
        deadline_seconds=45,
    )
    assert wrong_key_confirmation == {
        "status": "preflight_blocked",
        "reason": "calibration_not_authorized",
    }
    assert counter_path.read_text(encoding="utf-8") == "1"

    newer_challenge = service.calibration_challenge(
        request, idempotency_key=newer_key, deadline_seconds=45
    )
    assert newer_challenge["workload_sha256"] == first_challenge["workload_sha256"]
    assert newer_challenge["confirmation"] != first_challenge["confirmation"]
    if calibration_reply == "pending":
        newer_calibration = service._enqueue_calibration(
            newer_key,
            request,
            confirmation=str(newer_challenge["confirmation"]),
            deadline_seconds=45,
        )
        assert newer_calibration["status"] == "queued"
        assert newer_calibration["max_attempts"] == 1
        newer_job_id = str(newer_calibration["job_id"])
        assert service.provenance(newer_job_id)["attempts"] == []
        assert counter_path.read_text(encoding="utf-8") == "1"
        assert service._store.get_completed_inference_calibration(
            adapter_id=inference_service_module.LLAMA_CPP_ADAPTER_ID,
            identity=identity,
        ) is None
        pending_qualification = service._runtime_qualification_for(
            kind, first_persisted["configuration"], contract_id
        )
        assert pending_qualification is not None
        assert pending_qualification.response_stream is None
        assert service.cancel(newer_job_id)["status"] == "acknowledged"
        assert service._store.get_completed_inference_calibration(
            adapter_id=inference_service_module.LLAMA_CPP_ADAPTER_ID,
            identity=identity,
        ) is None
    else:
        newer_calibration = service.calibrate(
            newer_key,
            request,
            confirmation=str(newer_challenge["confirmation"]),
            deadline_seconds=45,
        )
        assert newer_calibration["status"] == (
            "calibration_failed"
            if calibration_reply in {"invalid", "refusal", "evidence_failure"}
            else "calibration_complete"
        ), newer_calibration.get("execution")
        newer_job_id = str(newer_calibration["job_id"])
        newer_provenance = service.provenance(newer_job_id)
        if calibration_reply == "refusal":
            refusal_result = newer_provenance["attempts"][0]["result"]
            assert refusal_result["validation"]["category"] == "refusal"
            assert newer_provenance["execution"]["resource_state"] == "available"
        newer_validation = newer_provenance["attempts"][0]["result"]["validation"]
        expected_newer_category = {
            "valid": "valid_output",
            "refusal": "refusal",
            "invalid": "schema_rejection",
            "evidence_failure": "runtime_failure",
        }[calibration_reply]
        assert newer_validation["category"] == expected_newer_category
        if calibration_reply in {"refusal", "invalid", "evidence_failure"}:
            assert newer_validation["qualification_receipt"] is None

        selected = service._store.get_completed_inference_calibration(
            adapter_id=inference_service_module.LLAMA_CPP_ADAPTER_ID,
            identity=identity,
        )
        if calibration_reply == "valid":
            assert selected is not None and selected["job_id"] == newer_job_id
            assert selected["validation"]["category"] == "valid_output"
        elif calibration_reply == "refusal":
            assert "calibration_evidence" not in newer_validation
            assert selected is None
        elif calibration_reply == "evidence_failure":
            assert "calibration_evidence" not in newer_validation
            assert newer_validation["calibration_evidence_failure_stage"] == (
                "projector_image_execution"
            )
            assert newer_validation[
                "calibration_response_category_before_evidence"
            ] == "valid_output"
            assert newer_provenance["attempts"][0]["result"]["outcome"] == (
                "runtime_failure"
            )
            assert selected is None
        else:
            assert newer_validation["category"] == "schema_rejection"
            assert "calibration_evidence" not in newer_validation
            assert selected is None

        if calibration_reply != "valid":
            blocked_service = InferenceService(
                database_path=database_path,
                output_directory=output_directory,
                configuration=default_configuration,
                configurations_by_kind={kind: configuration},
                runtime_qualification={kind: static_qualification},
                candidate_declarations_by_kind={kind: candidate},
                candidate_trusted_evidence_by_kind={kind: ()},
                admission_profile=profile,
                workload_demand={kind: demand},
            )
            unqualified = blocked_service._runtime_qualification_for(
                kind, first_persisted["configuration"], contract_id
            )
            assert unqualified is not None
            assert unqualified.response_stream is None
            blocked = blocked_service.enqueue(
                f"{kind.value}-ordinary-before-requalification",
                request,
                deadline_seconds=45,
            )
            assert blocked["status"] != "queued"
            assert counter_path.read_text(encoding="utf-8") == (
                "2" if calibration_reply != "pending" else "1"
            )
            if calibration_reply == "refusal":
                return

    if calibration_reply == "valid":
        final_key = newer_key
        final_challenge = newer_challenge
        final_job_id = newer_job_id
        calibration_attempt_count = 2
    else:
        final_key = f"{kind.value}-calibration-after-{calibration_reply}"
        final_challenge = service.calibration_challenge(
            request, idempotency_key=final_key, deadline_seconds=45
        )
        assert final_challenge["status"] == "confirmation_required"
        recovery = service.calibrate(
            final_key,
            request,
            confirmation=str(final_challenge["confirmation"]),
            deadline_seconds=45,
        )
        assert recovery["status"] == "calibration_complete"
        final_job_id = str(recovery["job_id"])
        recovery_validation = service.provenance(final_job_id)["attempts"][0][
            "result"
        ]["validation"]
        assert recovery_validation["category"] == "valid_output"
        calibration_attempt_count = 2 if calibration_reply == "pending" else 3

    assert counter_path.read_text(encoding="utf-8") == str(calibration_attempt_count)
    replayed = service.calibrate(
        final_key,
        request,
        confirmation=str(final_challenge["confirmation"]),
        deadline_seconds=45,
    )
    assert replayed["job_id"] == final_job_id
    assert replayed["status"] == "succeeded"
    assert replayed["created"] is False
    assert counter_path.read_text(encoding="utf-8") == str(calibration_attempt_count)
    assert len(service.provenance(final_job_id)["attempts"]) == 1

    conflicting_request = LlamaCppRequest(
        kind,
        request.prompt + " Keep each requested item separate.",
        image_path,
        contract_id=contract_id,
    )
    conflicting_challenge = service.calibration_challenge(
        conflicting_request, idempotency_key=final_key, deadline_seconds=45
    )
    conflict = service.calibrate(
        final_key,
        conflicting_request,
        confirmation=str(conflicting_challenge["confirmation"]),
        deadline_seconds=45,
    )
    assert conflict == {
        "status": "preflight_blocked",
        "reason": "idempotency_conflict",
    }
    assert counter_path.read_text(encoding="utf-8") == str(calibration_attempt_count)

    persisted = service._store.get_completed_inference_calibration(
        adapter_id=inference_service_module.LLAMA_CPP_ADAPTER_ID,
        identity=identity,
    )
    assert persisted is not None and persisted["job_id"] == final_job_id
    if contract_id == SCENE_PLANNING_CONTRACT_ID:
        assert (InferenceKind.TEXT, SCENE_PLANNING_CONTRACT_ID) in static_runtime_bindings
        assert len(static_deadlines) >= 4
        assert all(deadline is not None for deadline in static_deadlines)
        assert static_deadlines[0] == static_deadlines[1]
    evidence = persisted["validation"]["calibration_evidence"]
    raw_calibration_response = (
        raw_capture_directory / f"response-{calibration_attempt_count}.bin"
    ).read_bytes()
    assert evidence["response_size"] == len(raw_calibration_response)
    assert evidence["response_sha256"] == hashlib.sha256(
        raw_calibration_response
    ).hexdigest()
    assert evidence["resource"]["hardware_fingerprint_sha256"]
    assert "hardware_fingerprint_sha256" not in evidence
    assert evidence["stream"]["category"] == "valid_output"
    if kind is InferenceKind.VISION and qwen_vision:
        assert evidence["hardware"]["projector_execution"] == {
            "backend": "MTL0",
            "patch_size": 14,
            "spatial_merge_size": 2,
            "derived_grid_width": 90,
            "derived_grid_height": 45,
            "grid_source": "processed_canvas_and_projector_metadata",
            "expected_merged_image_tokens": 4050,
            "observed_image_tokens": 4050,
            "completed_image_batches": 2,
            "flash_attention": "disabled",
            "unsupported_operators_observed": False,
            "completed_with_valid_response": True,
        }
    elif kind is InferenceKind.VISION:
        assert "projector_execution" not in evidence["hardware"]
    with sqlite3.connect(database_path) as connection:
        result_row = connection.execute(
            "SELECT response_bytes, response_size, response_sha256, result_json "
            "FROM inference_attempt_results "
            "WHERE job_id=?",
            (final_job_id,),
        ).fetchone()
    assert result_row == (
        b"",
        len(raw_calibration_response),
        hashlib.sha256(raw_calibration_response).hexdigest(),
        None,
    )

    restarted = InferenceService(
        database_path=database_path,
        output_directory=output_directory,
        configuration=default_configuration,
        configurations_by_kind={kind: configuration},
        runtime_qualification={kind: static_qualification},
        candidate_declarations_by_kind={kind: candidate},
        candidate_trusted_evidence_by_kind={kind: ()},
        admission_profile=profile,
        workload_demand={kind: demand},
    )
    corrupted_evidence = dict(persisted["validation"]["calibration_evidence"])
    corrupted_evidence["candidate_sha256"] = "f" * 64
    corrupted_validation = dict(persisted["validation"])
    corrupted_validation["calibration_evidence"] = corrupted_evidence
    corrupted_calibration = dict(persisted)
    corrupted_calibration["validation"] = corrupted_validation
    with monkeypatch.context() as evidence_override:
        evidence_override.setattr(
            restarted._store,
            "get_completed_inference_calibration",
            lambda **_kwargs: corrupted_calibration,
        )
        with pytest.raises(
            _PreflightBlocked, match="calibration_evidence_identity_invalid"
        ):
            restarted._runtime_qualification_for(
                kind, persisted["configuration"], contract_id
            )

    restored = restarted._runtime_qualification_for(
        kind, persisted["configuration"], contract_id
    )
    assert restored is not None
    assert restored.response_stream is not None
    assert restored.hardware is not None
    assert restored.resources is not None
    if contract_id == SCENE_PLANNING_CONTRACT_ID:
        configured_resources = replace(
            restored.resources,
            measured_peak_bytes=8 * GIB,
            evidence_sha256="b" * 64,
        )
        with monkeypatch.context() as configured:
            configured.setitem(
                restarted.runtime_qualifications,
                kind,
                replace(restored, resources=configured_resources),
            )
            combined = restarted._runtime_qualification_for(
                kind, persisted["configuration"], contract_id
            )
            assert combined is not None
            assert combined.resources == (
                restored.resources
                if peak_bytes >= configured_resources.measured_peak_bytes
                else configured_resources
            )

            def planning_admission():
                return restarted._admission_for(
                    kind,
                    restarted._privacy_result(prepared),
                    configuration_mapping=persisted["configuration"],
                    contract_id=contract_id,
                )

            admission = planning_admission()
            assert admission is not None
            if peak_bytes > demand_bytes:
                assert admission.decision == "blocked"
                assert admission.reason == "workload_demand_below_qualified_peak"
                assert counter_path.read_text(encoding="utf-8") == str(calibration_attempt_count)
                mismatched = replace(configured_resources, context_tokens=context_tokens + 1)
                configured.setitem(
                    restarted.runtime_qualifications, kind, replace(restored, resources=mismatched)
                )
                mismatch = planning_admission()
                assert mismatch is not None
                assert mismatch.reason == "runtime_qualification_mismatch"
                return
            assert admission.decision == "queued"
    if contract_id in {
        CHARACTER_ANALYSIS_CONTRACT_ID,
        SCENE_PLANNING_CONTRACT_ID,
    }:
        assert restored.response_stream.contract_id == contract_id
        assert restored.response_stream.response_contract_identity_sha256 == (
            persisted["validation"]["calibration_evidence"][
                "response_contract_identity_sha256"
            ]
        )
        assert restored.response_stream.schema_sha256 == response_contract(
            kind, contract_id
        )["schema_sha256"]
        legacy_identity = restarted._calibration_identity(
            kind, persisted["configuration"]
        )
        assert restarted._store.get_completed_inference_calibration(
            adapter_id=inference_service_module.LLAMA_CPP_ADAPTER_ID,
            identity=legacy_identity,
        ) is None
        legacy_qualification = restarted._runtime_qualification_for(
            kind, persisted["configuration"]
        )
        assert legacy_qualification is not None
        assert legacy_qualification.response_stream is None

        mismatched_contract_evidence = dict(
            persisted["validation"]["calibration_evidence"]
        )
        mismatched_contract_evidence["response_contract_identity_sha256"] = "f" * 64
        mismatched_contract_validation = dict(persisted["validation"])
        mismatched_contract_validation[
            "calibration_evidence"
        ] = mismatched_contract_evidence
        mismatched_contract_calibration = dict(persisted)
        mismatched_contract_calibration[
            "validation"
        ] = mismatched_contract_validation
        with monkeypatch.context() as contract_evidence_override:
            contract_evidence_override.setattr(
                restarted._store,
                "get_completed_inference_calibration",
                lambda **_kwargs: mismatched_contract_calibration,
            )
            with pytest.raises(
                _PreflightBlocked, match="calibration_evidence_identity_invalid"
            ):
                restarted._runtime_qualification_for(
                    kind, persisted["configuration"], contract_id
                )

    missing_code, missing_candidate, _, missing_output = _run_inference_enqueue_cli(
        monkeypatch=monkeypatch,
        capsys=capsys,
        database_path=database_path,
        output_directory=output_directory,
        request=request,
        configuration=default_configuration,
        vision_configuration=(
            configuration if kind is InferenceKind.VISION else None
        ),
        qualification=static_qualification,
        admission_profile=profile,
        workload_demand=demand,
        idempotency_key=f"{kind.value}-ordinary-missing-candidate",
    )
    assert missing_code == 1
    assert missing_candidate == {
        "status": "preflight_blocked",
        "reason": (
            "vision_candidate_evidence_inputs_incomplete"
            if kind is InferenceKind.VISION
            else "candidate_missing"
        ),
    }
    assert str(tmp_path) not in missing_output

    incompatible_candidate_path = tmp_path / "incompatible-candidate.json"
    incompatible_candidate_path.write_text(
        "different controlled candidate declaration", encoding="utf-8"
    )
    incompatible_code, incompatible_candidate, parsed_evidence, incompatible_output = (
        _run_inference_enqueue_cli(
            monkeypatch=monkeypatch,
            capsys=capsys,
            database_path=database_path,
            output_directory=output_directory,
            request=request,
            configuration=default_configuration,
            vision_configuration=(
                configuration if kind is InferenceKind.VISION else None
            ),
            qualification=static_qualification,
            admission_profile=profile,
            workload_demand=demand,
            idempotency_key=f"{kind.value}-ordinary-incompatible-candidate",
            candidate_path=incompatible_candidate_path,
            trusted_evidence_path=trusted_evidence_path,
        )
    )
    assert incompatible_code == 1
    assert incompatible_candidate["status"] == "blocked"
    assert incompatible_candidate["reason"] == (
        "runtime_qualification_missing"
        if contract_id == SCENE_PLANNING_CONTRACT_ID
        else "runtime_qualification_mismatch"
    )
    assert parsed_evidence == [trusted_evidence_path]
    assert str(tmp_path) not in incompatible_output
    assert counter_path.read_text(encoding="utf-8") == str(calibration_attempt_count)

    missing_candidate_path = tmp_path / "missing-candidate.json"
    missing_file_code, missing_file_candidate, _, missing_file_output = (
        _run_inference_enqueue_cli(
            monkeypatch=monkeypatch,
            capsys=capsys,
            database_path=database_path,
            output_directory=output_directory,
            request=request,
            configuration=default_configuration,
            vision_configuration=(
                configuration if kind is InferenceKind.VISION else None
            ),
            qualification=static_qualification,
            admission_profile=profile,
            workload_demand=demand,
            idempotency_key=f"{kind.value}-ordinary-missing-candidate-file",
            candidate_path=missing_candidate_path,
            trusted_evidence_path=trusted_evidence_path,
        )
    )
    assert missing_file_code == 1
    assert missing_file_candidate == {
        "status": "preflight_blocked",
        "reason": "candidate_verification_failed",
    }
    assert str(tmp_path) not in missing_file_output
    assert counter_path.read_text(encoding="utf-8") == str(calibration_attempt_count)

    ordinary_exit_code, ordinary, parsed_evidence, ordinary_output = (
        _run_inference_enqueue_cli(
            monkeypatch=monkeypatch,
            capsys=capsys,
            database_path=database_path,
            output_directory=output_directory,
            request=request,
            configuration=default_configuration,
            vision_configuration=(
                configuration if kind is InferenceKind.VISION else None
            ),
            qualification=static_qualification,
            admission_profile=profile,
            workload_demand=demand,
            idempotency_key=f"{kind.value}-ordinary",
            candidate_path=candidate,
            trusted_evidence_path=trusted_evidence_path,
        )
    )
    assert ordinary_exit_code == 0
    assert ordinary["status"] == "queued"
    assert parsed_evidence == [trusted_evidence_path]
    assert request.prompt not in ordinary_output
    assert str(tmp_path) not in ordinary_output
    ordinary_job_id = str(ordinary["job_id"])
    execution = restarted.work(job_id=ordinary_job_id)
    assert execution["status"] == "complete"
    assert execution["jobs"][0]["status"] == "complete"
    persisted_ordinary = restarted._store.get_inference_provenance(ordinary_job_id)
    assert persisted_ordinary["status"] == "succeeded"
    ordinary_attempt = persisted_ordinary["attempt"]
    assert ordinary_attempt is not None
    assert ordinary_attempt["status"] == "succeeded"
    ordinary_result = ordinary_attempt["result"]
    assert ordinary_result is not None
    assert ordinary_result["outcome"] == "succeeded"
    assert ordinary_result["validation"]["category"] == "valid_output"
    assert ordinary_result["value"] == expected_result
    with sqlite3.connect(database_path) as connection:
        ordinary_row = connection.execute(
            "SELECT response_bytes, response_size, response_sha256, result_json "
            "FROM inference_attempt_results WHERE job_id=?",
            (ordinary_job_id,),
        ).fetchone()
    assert ordinary_row is not None
    raw_ordinary_response = (
        raw_capture_directory
        / f"response-{calibration_attempt_count + 1}.bin"
    ).read_bytes()
    assert ordinary_row[:3] == (
        raw_ordinary_response,
        len(raw_ordinary_response),
        hashlib.sha256(raw_ordinary_response).hexdigest(),
    )
    assert json.loads(ordinary_row[3]) == expected_result
    if kind is InferenceKind.VISION and qwen_vision:
        raw_value = json.loads(raw_ordinary_response)
        assert raw_value != expected_result
        assert raw_value["observations"][0]["normalized_box"] == [
            252,
            126,
            756,
            378,
        ]
    elif kind is InferenceKind.VISION:
        assert json.loads(raw_ordinary_response) == expected_result
    assert persisted_ordinary["execution"]["resource_state"] == "available"
    resource = restarted._store.resource_snapshot()
    assert resource["state"] == "available"
    assert resource["job_id"] is None
    assert resource["attempt_id"] is None
    assert counter_path.read_text(encoding="utf-8") == str(calibration_attempt_count + 1)

    if contract_id == SCENE_PLANNING_CONTRACT_ID:
        repair_enqueue = restarted.enqueue(
            "scene-planning-repair-context-overflow",
            request,
            deadline_seconds=45,
        )
        assert repair_enqueue["status"] == "queued"
        repair_job_id = str(repair_enqueue["job_id"])
        repair_execution = restarted.work(job_id=repair_job_id)
        assert repair_execution["status"] == "complete"
        assert repair_execution["jobs"] == [
            {
                "job_id": repair_job_id,
                "status": "failed",
                "reason": "scene_planning_repair_context_exceeded",
                "failure_scope": "request",
            }
        ]
        repair_provenance = restarted.provenance(repair_job_id)
        assert repair_provenance["status"] == "failed"
        assert len(repair_provenance["attempts"]) == 1
        assert repair_provenance["attempts"][0]["result"]["validation"][
            "category"
        ] == "schema_rejection"
        assert repair_provenance["execution"]["resource_state"] == "available"
        repair_resource = restarted._store.resource_snapshot()
        assert repair_resource["state"] == "available"
        assert repair_resource["job_id"] is None
        assert repair_resource["attempt_id"] is None
        assert counter_path.read_text(encoding="utf-8") == str(
            calibration_attempt_count + 2
        )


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

    assert service._candidate_matches_configuration(
        declaration, InferenceKind.TEXT
    )

    declaration.engine.executable.sha256 = "0" * 64
    assert not service._candidate_matches_configuration(
        declaration, InferenceKind.TEXT
    )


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
    original = service.calibration_challenge(
        request, idempotency_key="calibration-one", deadline_seconds=45
    )
    changed_prompt = service.calibration_challenge(
        LlamaCppRequest(InferenceKind.TEXT, prompt + " changed"),
        idempotency_key="calibration-one",
        deadline_seconds=45,
    )
    changed_deadline = service.calibration_challenge(
        request, idempotency_key="calibration-one", deadline_seconds=46
    )
    changed_idempotency_key = service.calibration_challenge(
        request, idempotency_key="calibration-two", deadline_seconds=45
    )

    assert original["status"] == "confirmation_required"
    assert original["workload_sha256"] != changed_prompt["workload_sha256"]
    assert original["confirmation"] != changed_prompt["confirmation"]
    assert original["workload_sha256"] != changed_deadline["workload_sha256"]
    assert original["confirmation"] != changed_deadline["confirmation"]
    assert original["workload_sha256"] == changed_idempotency_key["workload_sha256"]
    assert original["confirmation"] != changed_idempotency_key["confirmation"]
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


@pytest.mark.parametrize(
    ("preparation_seconds", "timeout_stage"),
    [(0, None), (44, None), (45, None), (45, "verify"), (44, "count")],
)
def test_planning_calibration_rejects_context_overflow_before_queue(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    preparation_seconds: int, timeout_stage: str | None,
) -> None:
    import sqlite3

    profile, _ = _admission(InferenceKind.TEXT)
    counter = tmp_path / "token-counter"
    counter.write_bytes(b"qualified tokenizer counter")
    counter.chmod(0o700)
    configuration = replace(
        _configuration(tmp_path, profile),
        metal_device="MTL0",
        max_tokens=512,
        context_tokens=4096,
        token_counter_executable_path=counter,
    )
    service = InferenceService(
        database_path=tmp_path / "planning-calibration-context.sqlite3",
        output_directory=tmp_path / "planning-calibration-context-output",
        configuration=configuration,
    )
    request = LlamaCppRequest(
        InferenceKind.TEXT,
        "A deterministic planning calibration fixture.",
        contract_id=SCENE_PLANNING_CONTRACT_ID,
    )
    identity = {
        "kind": InferenceKind.TEXT.value,
        "candidate_sha256": "a" * 64,
        "configuration_sha256": "b" * 64,
        "response_contract_id": SCENE_PLANNING_CONTRACT_ID,
        "response_contract_identity_sha256": "c" * 64,
    }
    counter_calls: list[tuple[tuple[str, ...], float]] = []
    monkeypatch.setattr(inference_service_module.sys, "platform", "darwin")
    monkeypatch.setattr(
        service,
        "_calibration_identity",
        lambda *_args, **_kwargs: identity,
    )
    monkeypatch.setattr(
        service,
        "_calibration_authorization_phrase",
        lambda *_args: "approved",
    )

    clock = [100.0]
    started = _utc_now().replace(microsecond=0)
    monkeypatch.setattr(inference_service_module, "monotonic", lambda: clock[0])
    monkeypatch.setattr(llama_cpp_module, "monotonic", lambda: clock[0])
    monkeypatch.setattr(
        inference_service_module, "_utc_now", lambda: started + timedelta(seconds=clock[0] - 100)
    )

    def prepare(*args, **kwargs):
        assert kwargs["verification_deadline"] == 145.0
        if timeout_stage == "verify":
            clock[0] += preparation_seconds
            raise TimeoutError
        invocation = prepare_invocation(*args, **kwargs)
        clock[0] += preparation_seconds
        return invocation

    monkeypatch.setattr(inference_service_module, "prepare_invocation", prepare)

    def count_tokens(_configuration, prompts, *, timeout_seconds=None, deadline=None):
        assert timeout_seconds is None and deadline == 145.0
        counter_calls.append((tuple(prompts), deadline - clock[0]))
        if timeout_stage == "count":
            clock[0] = deadline
            raise TimeoutError
        return [3585]

    monkeypatch.setattr(
        inference_service_module, "count_scene_planning_token_batch", count_tokens
    )

    result = service._enqueue_calibration(
        "planning-context-overflow",
        request,
        confirmation="approved",
        deadline_seconds=45,
    )

    assert result["status"] == "preflight_blocked"
    if preparation_seconds == 45:
        assert result["reason"] == "request_deadline_expired"
        assert counter_calls == []
    else:
        assert result["reason"] == (
            "request_deadline_expired" if timeout_stage == "count"
            else "scene_planning_context_exceeded"
        )
        assert len(counter_calls) == 1
        assert request.prompt in counter_calls[0][0][0]
        assert counter_calls[0][1] == 45 - preparation_seconds
    with sqlite3.connect(service.database_path) as connection:
        assert connection.execute(
            "SELECT COUNT(*) FROM inference_requests"
        ).fetchone()[0] == 0


def test_new_calibration_request_can_follow_cancellation_and_restart(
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

    assert second.created
    assert second.status == "queued"
    assert second.job_id != first.job_id
    assert second.max_attempts == 1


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
    monkeypatch: pytest.MonkeyPatch,
    capsys,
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

    request = LlamaCppRequest(InferenceKind.TEXT, "A deterministic source.")
    queued = service.enqueue("matching-runtime-evidence", request)

    assert queued["status"] == "queued"
    assert configuration.metal_device is None
    cli_exit_code, cli_queued, parsed_evidence, _ = _run_inference_enqueue_cli(
        monkeypatch=monkeypatch,
        capsys=capsys,
        database_path=tmp_path / "matching-cli-evidence.sqlite3",
        output_directory=tmp_path / "matching-cli-evidence-output",
        request=request,
        configuration=configuration,
        qualification=qualification,
        admission_profile=profile,
        workload_demand=demand,
        idempotency_key="matching-runtime-evidence-cli",
    )
    assert cli_exit_code == 0
    assert cli_queued["status"] == "queued"
    assert parsed_evidence == []
    assert profile.apex_qualification == "unverified"
    assert profile.apex_evidence is False


def test_character_analysis_admission_rejects_stale_prompt_qualification(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    profile, demand = _admission(
        InferenceKind.VISION, inventory_mode="local"
    )
    configuration = _configuration(tmp_path, profile)
    image_path = tmp_path / "character-reference.png"
    Image.new("RGB", (64, 48), color=(70, 90, 110)).save(
        image_path, format="PNG"
    )
    request = LlamaCppRequest(
        kind=InferenceKind.VISION,
        prompt="Describe visible character traits in this reference image.",
        image_path=image_path,
        contract_id=CHARACTER_ANALYSIS_CONTRACT_ID,
    )
    with private_workspace(tmp_path) as workspace:
        prepared = prepare_invocation(configuration, request, workspace=workspace)
    monkeypatch.setattr(
        "media_generation.inference._CHARACTER_ANALYSIS_TEMPLATE_VERSION",
        "character-analysis-prompt/v1",
    )
    qualification = _qualification(
        configuration, prepared, contract_id=CHARACTER_ANALYSIS_CONTRACT_ID
    )
    monkeypatch.setattr(
        "media_generation.inference._CHARACTER_ANALYSIS_TEMPLATE_VERSION",
        "character-analysis-prompt/v2",
    )
    service = InferenceService(
        database_path=tmp_path / "stale-prompt-qualification.sqlite3",
        output_directory=tmp_path / "stale-prompt-qualification-output",
        configuration=configuration,
        runtime_qualification={
            InferenceKind.VISION: qualification
        },
        admission_profile=profile,
        workload_demand={InferenceKind.VISION: demand},
    )

    admission = service._admission_for(
        InferenceKind.VISION,
        service._privacy_result(prepared),
        configuration_mapping=prepared.configuration,
        contract_id=CHARACTER_ANALYSIS_CONTRACT_ID,
    )

    assert admission.decision == "blocked"
    assert admission.reason == "runtime_qualification_mismatch"


def test_matching_character_analysis_prompt_qualification_is_reused(
    tmp_path: Path,
) -> None:
    profile, demand = _admission(InferenceKind.VISION, inventory_mode="local")
    configuration = _configuration(tmp_path, profile)
    image_path = tmp_path / "character-reference.png"
    Image.new("RGB", (64, 48), color=(70, 90, 110)).save(
        image_path, format="PNG"
    )
    request = LlamaCppRequest(
        kind=InferenceKind.VISION,
        prompt="Describe visible character traits in this reference image.",
        image_path=image_path,
        contract_id=CHARACTER_ANALYSIS_CONTRACT_ID,
    )
    with private_workspace(tmp_path) as workspace:
        prepared = prepare_invocation(configuration, request, workspace=workspace)
    qualification = _qualification(
        configuration, prepared, contract_id=CHARACTER_ANALYSIS_CONTRACT_ID
    )
    service = InferenceService(
        database_path=tmp_path / "matching-prompt-qualification.sqlite3",
        output_directory=tmp_path / "matching-prompt-qualification-output",
        configuration=configuration,
        runtime_qualification={InferenceKind.VISION: qualification},
        admission_profile=profile,
        workload_demand={InferenceKind.VISION: demand},
    )

    restored = service._runtime_qualification_for(
        InferenceKind.VISION,
        prepared.configuration,
        CHARACTER_ANALYSIS_CONTRACT_ID,
    )

    assert restored is qualification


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
            schema_sha256=response_contract(InferenceKind.VISION)["schema_sha256"],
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


def test_preflight_rejects_missing_candidate_for_deferred_metal_qualification(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(inference_service_module.sys, "platform", "darwin")
    profile, demand = _admission(InferenceKind.TEXT, inventory_mode="local")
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
    profile_digest_material = profile.to_dict()
    profile_digest_material.pop("fingerprint")
    profile = replace(profile, fingerprint=digest_value(profile_digest_material))
    configuration = replace(
        _configuration(tmp_path, profile), metal_device="MTL0"
    )
    output_directory = tmp_path / "output"
    output_directory.mkdir()
    request = LlamaCppRequest(InferenceKind.TEXT, "A qualified source.")
    with private_workspace(output_directory) as workspace:
        prepared = prepare_invocation(configuration, request, workspace=workspace)
        qualification = replace(
            _qualification(configuration, prepared),
            response_stream=None,
            hardware=None,
            resources=None,
        )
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


@pytest.mark.parametrize(
    ("candidate_state", "expected_reason"),
    [
        ("missing", "candidate_missing"),
        ("untrusted", "candidate_not_ready"),
        ("incompatible", "candidate_runtime_binding_mismatch"),
    ],
)
def test_fully_qualified_linux_worker_requires_verified_per_kind_candidate(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    candidate_state: str,
    expected_reason: str,
) -> None:
    profile, demand = _admission(InferenceKind.TEXT, inventory_mode="local")
    configuration = _configuration(tmp_path / "runtime", profile)
    request = LlamaCppRequest(InferenceKind.TEXT, "A qualified source.")
    qualification_workspace = tmp_path / "qualification"
    qualification_workspace.mkdir()
    with private_workspace(qualification_workspace) as workspace:
        prepared = prepare_invocation(configuration, request, workspace=workspace)
        qualification = _qualification(configuration, prepared)

    candidate_path = tmp_path / "candidate.json"
    candidate_path.write_text("controlled candidate declaration", encoding="utf-8")
    options: dict[str, object] = {}
    if candidate_state != "missing":
        options["candidate_declarations_by_kind"] = {
            InferenceKind.TEXT: candidate_path
        }
        options["candidate_trusted_evidence_by_kind"] = {InferenceKind.TEXT: ()}

        monkeypatch.setattr(
            inference_service_module, "parse_candidate", lambda _path: object()
        )
        verification = (
            {
                "status": "ready",
                "evidence": {"independent_evidence_authority": "not_ready"},
            }
            if candidate_state == "untrusted"
            else {
                "status": "ready",
                "evidence": {"independent_evidence_authority": "ready"},
            }
        )
        monkeypatch.setattr(
            inference_service_module,
            "verify_candidate",
            lambda *_args, **_kwargs: verification,
        )

    service = InferenceService(
        database_path=tmp_path / "inference.sqlite3",
        output_directory=tmp_path / "output",
        configuration=configuration,
        configurations_by_kind={InferenceKind.TEXT: configuration},
        runtime_qualification={InferenceKind.TEXT: qualification},
        admission_profile=profile,
        workload_demand={InferenceKind.TEXT: demand},
        **options,
    )
    if candidate_state == "incompatible":
        monkeypatch.setattr(
            service, "_candidate_matches_configuration", lambda *_args: False
        )
    monkeypatch.setattr(
        inference_service_module,
        "ProcessSupervisor",
        lambda *_args, **_kwargs: pytest.fail(
            "worker dispatched before candidate verification completed"
        ),
    )

    queued = service.enqueue(f"candidate-{candidate_state}", request)
    assert queued["status"] == "queued"
    result = service.work(job_id=str(queued["job_id"]))

    assert result["status"] == "preflight_blocked"
    assert result["reason"] == expected_reason


def test_qwen_preflight_rejects_an_oversized_bounded_repair(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from media_generation.inference import ResponseCategory

    profile, demand = _admission(
        InferenceKind.VISION,
        context_tokens=8192,
        inventory_mode="local",
    )
    configuration = replace(
        _configuration(tmp_path / "qwen-runtime", profile),
        context_tokens=8192,
        max_tokens=512,
        image_min_tokens=1024,
        image_max_tokens=4096,
        coordinate_convention="processed-image-pixels",
    )
    image_path = tmp_path / "full-limit.png"
    Image.new("RGB", (4096, 2048), color="white").save(image_path)
    request = LlamaCppRequest(
        InferenceKind.VISION,
        "Identify each visible shape and return its box.",
        image_path,
    )
    qualification_workspace = tmp_path / "qualification"
    qualification_workspace.mkdir()
    with private_workspace(qualification_workspace) as workspace:
        prepared = prepare_invocation(configuration, request, workspace=workspace)
        qualification = _qualification(configuration, prepared)

    output_directory = tmp_path / "output"
    output_directory.mkdir()
    service = InferenceService(
        database_path=tmp_path / "inference.sqlite3",
        output_directory=output_directory,
        configuration=configuration,
        runtime_qualification={InferenceKind.VISION: qualification},
        admission_profile=profile,
        workload_demand={InferenceKind.VISION: demand},
    )
    monkeypatch.setattr(service, "_verified_candidate", lambda _kind, _deadline: object())
    document, peek, digest = _preflight_inputs(service, request)

    with private_workspace(output_directory) as workspace:
        with pytest.raises(_PreflightBlocked, match="request_context_exceeded"):
            service._preflight(
                peek,
                digest,
                document,
                request,
                workspace,
                repair=(ResponseCategory.SEMANTIC_REJECTION, "x" * 16_384),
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
    monkeypatch.setattr(
        service, "_candidate_matches_configuration", lambda *_args: True
    )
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

    challenge = service.calibration_challenge(
        small_request,
        idempotency_key="small-vision-calibration",
        deadline_seconds=45,
    )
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
        full_request,
        idempotency_key="full-vision-calibration",
        deadline_seconds=45,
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
            processed_image_geometry=None,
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
            "projector_metal_backend_observed": True,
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


def test_per_kind_candidate_rejects_missing_trusted_evidence_binding(
    tmp_path: Path,
) -> None:
    profile, _demand = _admission(InferenceKind.VISION)
    configuration = _configuration(tmp_path / "runtime", profile)
    service = InferenceService(
        database_path=tmp_path / "qualification.sqlite3",
        output_directory=tmp_path / "output",
        configuration=configuration,
        configurations_by_kind={InferenceKind.VISION: configuration},
        candidate_declaration_path=tmp_path / "text-candidate.json",
        candidate_declarations_by_kind={
            InferenceKind.VISION: tmp_path / "vision-candidate.json"
        },
    )

    with pytest.raises(_PreflightBlocked, match="candidate_inputs_incomplete"):
        service._candidate_inputs_for(InferenceKind.VISION)


def test_scene_planning_operation_returns_validated_refusal() -> None:
    operation = {
        "job_id": "planning-job",
        "status": "succeeded",
        "max_attempts": 2,
        "retry_eligible": False,
        "request_digest": "d" * 64,
        "marker": {},
    }
    refusal = {"status": "refused", "reason": "Revise the request and try again."}
    operation["result"] = {"validation": {"category": "refusal"}, "value": refusal}
    store = SimpleNamespace(
        get_scene_planning_operation=lambda key: operation if key == "planning-key" else None,
    )
    service = SimpleNamespace(_store=store)

    result = InferenceService.scene_planning_operation(service, "planning-key")

    assert result is not None
    assert result["response"] == refusal
    assert "result" not in result

    operation["result"] = {"validation": {"category": "invalid_output"}, "value": refusal}
    rejected = InferenceService.scene_planning_operation(service, "planning-key")
    assert rejected is not None and rejected["response"] is None


def test_character_analysis_marker_rejects_non_analysis_contract_before_enqueue(
    tmp_path: Path,
) -> None:
    profile, _demand = _admission(InferenceKind.TEXT)
    configuration = _configuration(tmp_path / "runtime", profile)
    service = InferenceService(
        database_path=tmp_path / "analysis-contract.sqlite3",
        output_directory=tmp_path / "output",
        configuration=configuration,
    )
    marker = make_character_analysis_marker(
        start_key_sha256="a" * 64,
        session_id="analysis-session",
        project_id="analysis-project",
        character_id=None,
        expected_current_revision_id=None,
        configuration_sha256="b" * 64,
        response_contract=response_contract(
            InferenceKind.VISION, CHARACTER_ANALYSIS_CONTRACT_ID
        ),
        references=[
            {
                "artifact_id": "reference-1",
                "content_sha256": "c" * 64,
                "reuse_job_id": None,
            }
        ],
        submitted_reference_id="reference-1",
    )

    result = service.enqueue(
        "analysis-contract-mismatch",
        LlamaCppRequest(kind=InferenceKind.TEXT, prompt="not an image request"),
        analysis_marker=marker,
    )

    assert result == {
        "status": "preflight_blocked",
        "reason": "character_analysis_contract_mismatch",
    }
