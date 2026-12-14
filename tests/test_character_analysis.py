from __future__ import annotations

import json
import hashlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier

import pytest
from PIL import Image
from media_generation.admission import (
    build_admission_profile,
    evaluate_admission,
    parse_admission_policy,
    parse_workload_demand,
)
from media_generation.admission_store import PendingAdmission
from media_generation.character_analysis import (
    analysis_idempotency_prefix,
    analysis_reference_idempotency_key,
    aggregate_character_analysis,
    make_character_analysis_marker,
    validate_character_analysis_marker,
)
from media_generation.cli import _parse_inference_request_file
from media_generation.errors import InputValidationError
from media_generation.inference import (
    CHARACTER_ANALYSIS_CONTRACT_ID,
    InferenceKind,
    ResponseCategory,
    response_contract,
    response_schema,
    validate_vision_response,
)
from media_generation.inference_service import InferenceService, _PreflightBlocked
from media_generation.llama_cpp import (
    LlamaCppComponent,
    LlamaCppConfiguration,
    LlamaCppRequest,
)
from test_resource_admission import GIB, inventory_report, workload_demand


CONFIGURATION_SHA256 = "c" * 64
CONTENT_A = "a" * 64
CONTENT_B = "b" * 64


def test_character_analysis_uses_a_separate_versioned_vision_contract() -> None:
    legacy_vision = response_contract(InferenceKind.VISION)
    character_contract = response_contract(
        InferenceKind.VISION, CHARACTER_ANALYSIS_CONTRACT_ID
    )

    assert character_contract["contract_id"] == CHARACTER_ANALYSIS_CONTRACT_ID
    assert character_contract["schema_sha256"] != legacy_vision["schema_sha256"]
    legacy_schema = json.dumps(
        response_schema(InferenceKind.VISION),
        ensure_ascii=False,
        allow_nan=False,
        separators=(",", ":"),
        sort_keys=True,
    )
    assert hashlib.sha256(legacy_schema.encode("utf-8")).hexdigest() == legacy_vision[
        "schema_sha256"
    ]
    with pytest.raises(ValueError):
        response_contract(InferenceKind.TEXT, CHARACTER_ANALYSIS_CONTRACT_ID)


def test_character_analysis_requires_observations_and_explicit_uncertainty() -> None:
    valid = {
        "status": "ok",
        "traits": [
            {
                "key": "coat color",
                "value": "gray",
                "observation": "Gray fur is visible on the shoulder.",
                "uncertainty_note": "Shading may affect the apparent color.",
            }
        ],
    }
    validated = validate_vision_response(
        json.dumps(valid), CHARACTER_ANALYSIS_CONTRACT_ID
    )
    missing_uncertainty = validate_vision_response(
        '{"status":"ok","traits":[{"key":"coat color","value":"gray",'
        '"observation":"Gray fur is visible."}]}',
        CHARACTER_ANALYSIS_CONTRACT_ID,
    )
    unsupported_confidence = validate_vision_response(
        '{"status":"ok","traits":[{"key":"coat color","value":"gray",'
        '"observation":"Gray fur is visible.","uncertainty_note":"none",'
        '"confidence":0.9}]}',
        CHARACTER_ANALYSIS_CONTRACT_ID,
    )
    legitimate_abstention = validate_vision_response(
        '{"status":"ok","traits":[]}', CHARACTER_ANALYSIS_CONTRACT_ID
    )

    assert validated.category is ResponseCategory.VALID_OUTPUT
    assert missing_uncertainty.category is ResponseCategory.SCHEMA_REJECTION
    assert unsupported_confidence.category is ResponseCategory.SCHEMA_REJECTION
    assert legitimate_abstention.category is ResponseCategory.VALID_OUTPUT
    assert legitimate_abstention.value == {"status": "ok", "traits": []}


def test_character_analysis_prompt_targets_visible_attributes_and_keeps_abstention(
) -> None:
    from media_generation.inference import render_prompt

    rendered = " ".join(
        render_prompt(
            InferenceKind.VISION,
            "Describe visible character traits in this reference image.",
            contract_id=CHARACTER_ANALYSIS_CONTRACT_ID,
        ).lower().split()
    )

    assert "hair or fur" in rendered
    assert "clothing" in rendered
    assert "accessories" in rendered
    assert "distinctive visible features" in rendered
    assert "empty traits array" in rendered
    assert "do not infer" in rendered


def test_character_analysis_supports_explicit_refusal_without_observations() -> None:
    result = validate_vision_response(
        '{"status":"refused","reason":"The character is not visible."}',
        CHARACTER_ANALYSIS_CONTRACT_ID,
    )

    assert result.category is ResponseCategory.REFUSAL


def test_cli_request_file_accepts_only_the_versioned_vision_contract(tmp_path) -> None:
    request_file = tmp_path / "request.json"
    request_file.write_text(
        json.dumps(
            {
                "kind": "vision",
                "prompt": "Describe the visible traits.",
                "image_path": "reference.png",
                "contract_id": CHARACTER_ANALYSIS_CONTRACT_ID,
            }
        ),
        encoding="utf-8",
    )

    request = _parse_inference_request_file(request_file)

    assert request.kind is InferenceKind.VISION
    assert request.contract_id == CHARACTER_ANALYSIS_CONTRACT_ID
    request_file.write_text(
        json.dumps(
            {
                "kind": "text",
                "prompt": "Text requests cannot select the character contract.",
                "contract_id": CHARACTER_ANALYSIS_CONTRACT_ID,
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(InputValidationError):
        _parse_inference_request_file(request_file)


class _AnalysisStore:
    def __init__(self) -> None:
        self.records: list[dict[str, object]] = []
        self.provenance: dict[str, dict[str, object]] = {}

    def list_character_analysis_requests(self, start_key_sha256: str):
        return [
            record
            for record in self.records
            if record["marker"]["start_key_sha256"] == start_key_sha256
        ]

    def list_character_analysis_session_requests(self, session_id: str, project_id: str):
        return [
            record
            for record in self.records
            if record["marker"]["session_id"] == session_id
            and record["marker"]["project_id"] == project_id
        ]

    def get_inference_provenance(self, job_id: str):
        return self.provenance[job_id]


def _reference(artifact_id: str, digest: str) -> dict[str, object]:
    return {
        "artifact_id": artifact_id,
        "content_sha256": digest,
        "image_path": Path(f"/verified/{artifact_id}.png"),
    }


def _marker(
    *,
    start_key_sha256: str,
    session_id: str,
    references: list[dict[str, object]],
    submitted_reference_id: str,
    reuse_job_id: str | None = None,
) -> dict[str, object]:
    intent_references = [
        {
            "artifact_id": reference["artifact_id"],
            "content_sha256": reference["content_sha256"],
            "reuse_job_id": (
                reuse_job_id
                if reference["artifact_id"] == "reference-a"
                else None
            ),
        }
        for reference in references
    ]
    return make_character_analysis_marker(
        start_key_sha256=start_key_sha256,
        session_id=session_id,
        project_id="project-1",
        character_id=None,
        expected_current_revision_id=None,
        configuration_sha256=CONFIGURATION_SHA256,
        response_contract=response_contract(
            InferenceKind.VISION, CHARACTER_ANALYSIS_CONTRACT_ID
        ),
        references=intent_references,
        submitted_reference_id=submitted_reference_id,
    )


def _service(tmp_path: Path, monkeypatch):
    service = InferenceService(
        database_path=tmp_path / "analysis.sqlite3",
        output_directory=tmp_path / "analysis-output",
    )
    store = _AnalysisStore()
    service._store = store  # type: ignore[assignment]
    monkeypatch.setattr(
        service,
        "character_analysis_context",
        lambda _path, _digest: {
            "configuration_sha256": CONFIGURATION_SHA256,
            "response_contract": response_contract(
                InferenceKind.VISION, CHARACTER_ANALYSIS_CONTRACT_ID
            ),
        },
    )
    return service, store


def _start(service, key: str, references: list[dict[str, object]]):
    return service.start_character_analysis(
        key,
        session_id="session-1",
        project_id="project-1",
        character_id=None,
        expected_current_revision_id=None,
        references=references,
    )


def _persistent_service(
    tmp_path: Path,
    monkeypatch,
    *,
    admission_decision: str = "queued",
    stub_analysis_context: bool = True,
) -> InferenceService:
    profile = build_admission_profile(
        inventory_report(mode="replay"),
        parse_admission_policy(
            {
                "schema": "media-generation.admission-policy",
                "schema_version": 1,
                "pool_headroom_bytes": {"system_ram": 0},
            }
        ),
    )
    demand_payload = workload_demand(
        kind="vision",
        system_ram_bytes=64 * GIB,
        accelerator_memory_bytes=0,
    )
    demand_payload["context"] = {"status": "known", "tokens": 4096}
    demand = parse_workload_demand(demand_payload)

    executable = tmp_path / "mtmd-cli"
    model = tmp_path / "model.gguf"
    projector = tmp_path / "projector.gguf"
    executable.write_bytes(b"test runtime executable")
    executable.chmod(0o700)
    model.write_bytes(b"test model")
    projector.write_bytes(b"test vision projector")
    configuration = LlamaCppConfiguration(
        executable_path=executable.resolve(),
        model_component=LlamaCppComponent(
            role="checkpoint",
            path=model.resolve(),
            sha256=hashlib.sha256(model.read_bytes()).hexdigest(),
        ),
        projector_component=LlamaCppComponent(
            role="vision_encoder",
            path=projector.resolve(),
            sha256=hashlib.sha256(projector.read_bytes()).hexdigest(),
        ),
        max_tokens=32,
        hardware_fingerprint_sha256=profile.environment_fingerprint.removeprefix(
            "sha256:"
        ),
    )
    service = InferenceService(
        database_path=tmp_path.resolve() / "persistent-analysis.sqlite3",
        output_directory=tmp_path.resolve() / "persistent-analysis-output",
        configuration=configuration,
        admission_profile=profile,
        workload_demand=demand,
    )
    contract = response_contract(
        InferenceKind.VISION, CHARACTER_ANALYSIS_CONTRACT_ID
    )
    if stub_analysis_context:
        monkeypatch.setattr(
            service,
            "character_analysis_context",
            lambda _path, _digest: {
                "configuration_sha256": CONFIGURATION_SHA256,
                "response_contract": contract,
            },
        )
    monkeypatch.setattr(
        service,
        "_character_analysis_configuration_fingerprint",
        lambda _configuration: CONFIGURATION_SHA256,
    )
    capacity_decision = evaluate_admission(profile, demand)
    controlled_admission = PendingAdmission(
        profile=profile,
        demand=demand,
        decision=admission_decision,
        reason=(
            "runtime_qualification_missing"
            if admission_decision == "blocked"
            else capacity_decision.reason
        ),
        required_bytes=capacity_decision.required_bytes,
        unknown_reasons=(
            ("runtime_qualification_missing",)
            if admission_decision == "blocked"
            else ()
        ),
    )
    monkeypatch.setattr(
        service,
        "_admission_for",
        lambda *_args, **_kwargs: controlled_admission,
    )
    return service


def _saved_reference(tmp_path: Path, artifact_id: str) -> dict[str, object]:
    path = tmp_path / f"{artifact_id}.png"
    Image.new("RGB", (64, 48), (70, 90, 110)).save(path, format="PNG")
    return {
        "artifact_id": artifact_id,
        "content_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "image_path": path.resolve(),
    }


def test_fresh_multi_reference_start_binds_the_complete_ordered_intent(
    tmp_path, monkeypatch
) -> None:
    service, store = _service(tmp_path, monkeypatch)
    captured: list[dict[str, object]] = []

    def enqueue(key, request, deadline_seconds, *, analysis_marker):
        job_id = f"job-{len(captured) + 1}"
        captured.append(dict(analysis_marker))
        store.records.append(
            {
                "job_id": job_id,
                "status": "queued",
                "max_attempts": 1,
                "created_at": f"2026-01-01T00:00:0{len(captured)}Z",
                "marker": dict(analysis_marker),
            }
        )
        return {"status": "queued", "job_id": job_id}

    monkeypatch.setattr(service, "enqueue", enqueue)
    references = [_reference("reference-a", CONTENT_A), _reference("reference-b", CONTENT_B)]

    result = _start(service, "fresh-multi-reference", references)

    assert result["status"] == "queued"
    assert len(result["new_job_ids"]) == 2
    assert [
        item["artifact_id"] for item in captured[0]["references"]
    ] == ["reference-a", "reference-b"]
    assert [
        item["artifact_id"] for item in captured[1]["references"]
    ] == ["reference-a", "reference-b"]
    assert all(
        item["reuse_job_id"] is None
        for marker in captured
        for item in marker["references"]
    )


def test_start_key_replay_recovers_partial_submission_and_rejects_changed_intent(
    tmp_path, monkeypatch
) -> None:
    service, store = _service(tmp_path, monkeypatch)
    references = [_reference("reference-a", CONTENT_A), _reference("reference-b", CONTENT_B)]
    fail_reference_b = True
    enqueued: list[str] = []

    def enqueue(key, request, deadline_seconds, *, analysis_marker):
        nonlocal fail_reference_b
        reference_id = str(analysis_marker["submitted_reference_id"])
        if reference_id == "reference-b" and fail_reference_b:
            fail_reference_b = False
            return {"status": "preflight_blocked", "reason": "controlled_failure"}
        job_id = f"job-{len(enqueued) + 1}"
        enqueued.append(reference_id)
        store.records.append(
            {
                "job_id": job_id,
                "status": "queued",
                "max_attempts": 1,
                "created_at": f"2026-01-01T00:00:0{len(enqueued)}Z",
                "marker": dict(analysis_marker),
            }
        )
        return {"status": "queued", "job_id": job_id}

    monkeypatch.setattr(service, "enqueue", enqueue)

    first = _start(service, "partial-operation", references)
    replay = _start(service, "partial-operation", references)
    changed = _start(
        service,
        "partial-operation",
        [_reference("reference-c", "d" * 64)],
    )

    assert first["status"] == "partial"
    assert first["job_ids"] == ["job-1"]
    assert first["reason"] == "controlled_failure"
    assert replay["status"] == "queued"
    assert enqueued == ["reference-a", "reference-b"]
    assert changed == {
        "status": "conflict",
        "reason": "operation_identity_conflict",
    }


def test_blocked_analysis_admission_is_not_persisted_or_reported_as_queued(
    tmp_path, monkeypatch
) -> None:
    service = _persistent_service(
        tmp_path, monkeypatch, admission_decision="blocked"
    )
    reference = _saved_reference(tmp_path, "blocked-reference")
    operation_key = "blocked-admission-operation"

    result = _start(service, operation_key, [reference])

    assert result == {
        "status": "preflight_blocked",
        "reason": "runtime_qualification_missing",
        "job_ids": [],
    }
    start_key_sha256 = hashlib.sha256(operation_key.encode("utf-8")).hexdigest()
    assert service._store.list_character_analysis_requests(start_key_sha256) == []


def test_character_analysis_context_requires_matching_contract_qualification(
    tmp_path, monkeypatch
) -> None:
    service = _persistent_service(
        tmp_path, monkeypatch, stub_analysis_context=False
    )
    reference = _saved_reference(tmp_path, "unqualified-reference")
    monkeypatch.setattr(
        service,
        "_admission_for",
        lambda *_args, **_kwargs: pytest.fail(
            "admission must not run without matching response-contract qualification"
        ),
    )

    with pytest.raises(_PreflightBlocked) as blocked:
        service.character_analysis_context(
            Path(reference["image_path"]), str(reference["content_sha256"])
        )

    assert blocked.value.reason == "runtime_qualification_missing"


def test_repeated_analysis_result_context_skips_runtime_preparation_and_hashing(
    tmp_path, monkeypatch
) -> None:
    import media_generation.inference_service as inference_service_module
    import media_generation.llama_cpp as llama_cpp_module

    service = _persistent_service(tmp_path, monkeypatch)

    def unexpected_runtime_work(*_args, **_kwargs):
        pytest.fail("status retrieval must not prepare or hash runtime components")

    monkeypatch.setattr(
        inference_service_module, "prepare_invocation", unexpected_runtime_work
    )
    monkeypatch.setattr(
        llama_cpp_module, "_verify_component_hashes", unexpected_runtime_work
    )

    first = service.character_analysis_result_context(Path("/verified/reference-a.png"))
    second = service.character_analysis_result_context(Path("/verified/reference-a.png"))

    assert first == second
    assert len(first["configuration_sha256"]) == 64


def test_incremental_start_reuses_only_same_session_content_and_configuration(
    tmp_path, monkeypatch
) -> None:
    service, store = _service(tmp_path, monkeypatch)
    prior_marker = _marker(
        start_key_sha256="1" * 64,
        session_id="session-1",
        references=[_reference("reference-a", CONTENT_A)],
        submitted_reference_id="reference-a",
    )
    store.records.append(
        {
            "job_id": "completed-a",
            "status": "succeeded",
            "max_attempts": 1,
            "created_at": "2026-01-01T00:00:00Z",
            "marker": prior_marker,
        }
    )
    monkeypatch.setattr(service, "_has_valid_character_analysis_result", lambda *_: True)
    captured: list[dict[str, object]] = []

    def enqueue(key, request, deadline_seconds, *, analysis_marker):
        captured.append(dict(analysis_marker))
        return {"status": "queued", "job_id": "new-b"}

    monkeypatch.setattr(service, "enqueue", enqueue)

    result = _start(
        service,
        "incremental-operation",
        [_reference("reference-a", CONTENT_A), _reference("reference-b", CONTENT_B)],
    )

    assert result["status"] == "queued"
    assert result["reused_job_ids"] == ["completed-a"]
    assert len(captured) == 1
    assert captured[0]["submitted_reference_id"] == "reference-b"
    assert captured[0]["references"] == [
        {
            "artifact_id": "reference-a",
            "content_sha256": CONTENT_A,
            "reuse_job_id": "completed-a",
        },
        {
            "artifact_id": "reference-b",
            "content_sha256": CONTENT_B,
            "reuse_job_id": None,
        },
    ]


@pytest.mark.parametrize(
    ("reference_a_digest", "configuration_sha256"),
    [
        ("d" * 64, CONFIGURATION_SHA256),
        (CONTENT_A, "e" * 64),
    ],
)
def test_incremental_start_does_not_reuse_changed_content_or_configuration(
    tmp_path, monkeypatch, reference_a_digest: str, configuration_sha256: str
) -> None:
    service, store = _service(tmp_path, monkeypatch)
    prior_marker = _marker(
        start_key_sha256="1" * 64,
        session_id="session-1",
        references=[_reference("reference-a", CONTENT_A)],
        submitted_reference_id="reference-a",
    )
    store.records.append(
        {
            "job_id": "completed-a",
            "status": "succeeded",
            "max_attempts": 1,
            "created_at": "2026-01-01T00:00:00Z",
            "marker": prior_marker,
        }
    )
    monkeypatch.setattr(service, "_has_valid_character_analysis_result", lambda *_: True)
    if configuration_sha256 != CONFIGURATION_SHA256:
        monkeypatch.setattr(
            service,
            "character_analysis_context",
            lambda _path, _digest: {
                "configuration_sha256": configuration_sha256,
                "response_contract": response_contract(
                    InferenceKind.VISION, CHARACTER_ANALYSIS_CONTRACT_ID
                ),
            },
        )
    captured: list[dict[str, object]] = []

    def enqueue(_key, _request, _deadline_seconds, *, analysis_marker):
        captured.append(dict(analysis_marker))
        job_id = f"new-{len(captured)}"
        store.records.append(
            {
                "job_id": job_id,
                "status": "queued",
                "max_attempts": 1,
                "created_at": f"2026-01-01T00:00:0{len(captured)}Z",
                "marker": dict(analysis_marker),
            }
        )
        return {"status": "queued", "job_id": job_id}

    monkeypatch.setattr(service, "enqueue", enqueue)
    result = _start(
        service,
        "new-incremental-operation",
        [
            _reference("reference-a", reference_a_digest),
            _reference("reference-b", CONTENT_B),
        ],
    )

    assert result["status"] == "queued"
    assert result["reused_job_ids"] == []
    assert len(captured) == 2
    assert [marker["submitted_reference_id"] for marker in captured] == [
        "reference-a",
        "reference-b",
    ]
    assert all(marker["references"][0]["reuse_job_id"] is None for marker in captured)


def test_failed_references_do_not_contribute_traits_and_conflicts_are_stable(
    tmp_path, monkeypatch
) -> None:
    service, store = _service(tmp_path, monkeypatch)
    references = [_reference("reference-a", CONTENT_A), _reference("reference-b", CONTENT_B)]
    operation_key = "active-operation"
    active_key_sha256 = hashlib.sha256(operation_key.encode("utf-8")).hexdigest()
    prior_marker = _marker(
        start_key_sha256="1" * 64,
        session_id="session-1",
        references=[references[0]],
        submitted_reference_id="reference-a",
    )
    active_marker = _marker(
        start_key_sha256=active_key_sha256,
        session_id="session-1",
        references=references,
        submitted_reference_id="reference-b",
        reuse_job_id="job-1",
    )
    for index, reference in enumerate(references, start=1):
        job_id = f"job-{index}"
        marker = prior_marker if index == 1 else active_marker
        store.records.append(
            {
                "job_id": job_id,
                "status": "succeeded" if index == 1 else "failed",
                "max_attempts": 1,
                "created_at": f"2026-01-01T00:00:0{index}Z",
                "marker": marker,
            }
        )
        store.provenance[job_id] = (
            {
                "status": "succeeded",
                "attempt": {
                    "result": {
                        "outcome": "succeeded",
                        "validation": {"category": "valid_output"},
                        "value": {
                            "status": "ok",
                            "traits": [
                                {
                                    "key": "eye color",
                                    "value": "amber",
                                    "observation": "Warm amber pixels are visible.",
                                    "uncertainty_note": "Lighting may shift the apparent shade.",
                                }
                            ],
                        },
                    }
                },
            }
            if index == 1
            else {
                "status": "failed",
                "attempt": {"result": {"outcome": "invalid_output"}},
            }
        )

    session = service.character_analysis_session(
        "session-1",
        "project-1",
        CONFIGURATION_SHA256,
        operation_key=operation_key,
        current_references={"reference-a": CONTENT_A, "reference-b": CONTENT_B},
    )

    assert session["status"] == "complete"
    assert [item["status"] for item in session["references"]] == [
        "succeeded",
        "failed",
    ]
    assert len(session["suggestions"]) == 1
    assert session["suggestions"][0]["conflict"] is False

    first = {
        "reference_id": "reference-a",
        "content_sha256": CONTENT_A,
        "traits": [
            {
                "key": "eye color",
                "value": "amber",
                "observation": "Warm amber pixels are visible.",
                "uncertainty_note": "Lighting may shift the apparent shade.",
            }
        ],
    }
    second = {
        "reference_id": "reference-b",
        "content_sha256": CONTENT_B,
        "traits": [
            {
                "key": "Eye Color",
                "value": "hazel",
                "observation": "A hazel ring is visible around the pupil.",
                "uncertainty_note": "Resolution limits the color detail.",
            }
        ],
    }
    forward = aggregate_character_analysis([first, second])
    reverse = aggregate_character_analysis([second, first])
    assert forward == reverse
    assert forward[0]["conflict"] is True
    assert len(forward[0]["alternatives"]) == 2


def test_active_reference_set_excludes_removed_and_changed_reference_results(
    tmp_path, monkeypatch
) -> None:
    service, store = _service(tmp_path, monkeypatch)
    references = [_reference("reference-a", CONTENT_A), _reference("reference-b", CONTENT_B)]
    old_a = _marker(
        start_key_sha256="1" * 64,
        session_id="session-1",
        references=[references[0]],
        submitted_reference_id="reference-a",
    )
    active_key = "reference-b-only"
    active = _marker(
        start_key_sha256=hashlib.sha256(active_key.encode("utf-8")).hexdigest(),
        session_id="session-1",
        references=[references[1]],
        submitted_reference_id="reference-b",
    )
    for index, (reference, marker, color) in enumerate(
        ((references[0], old_a, "amber"), (references[1], active, "hazel")),
        start=1,
    ):
        job_id = f"job-{index}"
        store.records.append(
            {
                "job_id": job_id,
                "status": "succeeded",
                "max_attempts": 1,
                "created_at": f"2026-01-01T00:00:0{index}Z",
                "marker": marker,
            }
        )
        store.provenance[job_id] = {
            "status": "succeeded",
            "attempt": {
                "result": {
                    "outcome": "succeeded",
                    "validation": {"category": "valid_output"},
                    "value": {
                        "status": "ok",
                        "traits": [
                            {
                                "key": "eye color",
                                "value": color,
                                "observation": f"{color} pixels are visible.",
                                "uncertainty_note": "Lighting may affect the shade.",
                            }
                        ],
                    },
                }
            },
        }

    removed = service.character_analysis_session(
        "session-1",
        "project-1",
        CONFIGURATION_SHA256,
        operation_key=active_key,
        current_references={"reference-b": CONTENT_B},
    )
    assert [item["artifact_id"] for item in removed["references"]] == ["reference-b"]
    assert {
        observation["reference_id"]
        for alternative in removed["suggestions"][0]["alternatives"]
        for observation in alternative["observations"]
    } == {"reference-b"}

    changed = service.character_analysis_session(
        "session-1",
        "project-1",
        CONFIGURATION_SHA256,
        operation_key=active_key,
        current_references={"reference-b": "d" * 64},
    )
    assert changed["references"][0]["status"] == "stale"
    assert changed["suggestions"] == []


def test_partial_active_operation_keeps_unsubmitted_reference_pending(
    tmp_path, monkeypatch
) -> None:
    service, store = _service(tmp_path, monkeypatch)
    operation_key = "partial-results-operation"
    start_key_sha256 = hashlib.sha256(operation_key.encode("utf-8")).hexdigest()
    references = [
        _reference("reference-a", CONTENT_A),
        _reference("reference-b", CONTENT_B),
    ]
    marker = _marker(
        start_key_sha256=start_key_sha256,
        session_id="session-1",
        references=references,
        submitted_reference_id="reference-a",
    )
    store.records.append(
        {
            "job_id": "submitted-a",
            "status": "succeeded",
            "max_attempts": 1,
            "created_at": "2026-01-01T00:00:01Z",
            "marker": marker,
        }
    )
    store.provenance["submitted-a"] = {
        "attempt": {
            "result": {
                "outcome": "succeeded",
                "value": {
                    "status": "ok",
                    "traits": [
                        {
                            "key": "coat color",
                            "value": "gray",
                            "observation": "Gray fur is visible.",
                            "uncertainty_note": "Shadows may affect the shade.",
                        }
                    ],
                },
            }
        }
    }
    monkeypatch.setattr(service, "_has_valid_character_analysis_result", lambda *_: True)

    session = service.character_analysis_session(
        "session-1",
        "project-1",
        CONFIGURATION_SHA256,
        operation_key=operation_key,
        current_references={"reference-a": CONTENT_A, "reference-b": CONTENT_B},
    )

    assert session["status"] == "running"
    assert [
        (item["artifact_id"], item["status"]) for item in session["references"]
    ] == [("reference-a", "succeeded"), ("reference-b", "pending")]
    assert {
        observation["reference_id"]
        for alternative in session["suggestions"][0]["alternatives"]
        for observation in alternative["observations"]
    } == {"reference-a"}


def test_stale_character_revision_hides_active_operation_suggestions(
    tmp_path, monkeypatch
) -> None:
    service, store = _service(tmp_path, monkeypatch)
    reference = _reference("reference-a", CONTENT_A)
    operation_key = "stale-target-operation"
    marker = _marker(
        start_key_sha256=hashlib.sha256(operation_key.encode("utf-8")).hexdigest(),
        session_id="session-1",
        references=[reference],
        submitted_reference_id="reference-a",
    )
    store.records.append(
        {
            "job_id": "stale-target-job",
            "status": "succeeded",
            "max_attempts": 1,
            "created_at": "2026-01-01T00:00:01Z",
            "marker": marker,
        }
    )
    store.provenance["stale-target-job"] = {
        "status": "succeeded",
        "attempt": {
            "result": {
                "outcome": "succeeded",
                "validation": {"category": "valid_output"},
                "value": {
                    "status": "ok",
                    "traits": [
                        {
                            "key": "coat",
                            "value": "gray",
                            "observation": "Gray fur is visible.",
                            "uncertainty_note": "Shadows may affect the shade.",
                        }
                    ],
                },
            }
        },
    }

    result = service.character_analysis_session(
        "session-1",
        "project-1",
        CONFIGURATION_SHA256,
        operation_key=operation_key,
        current_references={"reference-a": CONTENT_A},
        target_is_current=False,
    )

    assert result["target_is_current"] is False
    assert result["suggestions"] == []


def test_sqlite_recovers_session_requests_and_fences_changed_operation_identity(
    tmp_path, monkeypatch
) -> None:
    service = _persistent_service(tmp_path, monkeypatch)
    reference_a = _saved_reference(tmp_path, "reference-a")
    reference_b = _saved_reference(tmp_path, "reference-b")

    first = _start(service, "durable-operation", [reference_a])
    assert first["status"] == "queued"
    assert len(first["new_job_ids"]) == 1

    changed_replay = _start(
        service, "durable-operation", [reference_a, reference_b]
    )
    assert changed_replay == {
        "status": "conflict",
        "reason": "operation_identity_conflict",
    }

    start_key_sha256 = hashlib.sha256(b"durable-operation").hexdigest()
    changed_marker = _marker(
        start_key_sha256=start_key_sha256,
        session_id="session-1",
        references=[reference_a, reference_b],
        submitted_reference_id="reference-a",
    )
    direct_conflict = service.enqueue(
        analysis_reference_idempotency_key(
            start_key_sha256, "reference-a"
        ),
        LlamaCppRequest(
            kind=InferenceKind.VISION,
            prompt="Describe visible character traits in this reference image.",
            image_path=Path(reference_a["image_path"]),
            contract_id=CHARACTER_ANALYSIS_CONTRACT_ID,
        ),
        analysis_marker=changed_marker,
    )
    assert direct_conflict == {
        "status": "preflight_blocked",
        "reason": "idempotency_conflict",
    }

    incremental = _start(service, "durable-incremental", [reference_b])
    assert incremental["status"] == "queued"
    assert len(incremental["new_job_ids"]) == 1

    store = service._store
    records = store.list_character_analysis_session_requests(
        "session-1", "project-1"
    )
    first_record = store.get_character_analysis_request(str(first["job_ids"][0]))
    assert len(records) == 2
    assert first_record is not None
    assert first_record["max_attempts"] == 1
    assert [
        record["marker"]["submitted_reference_id"] for record in records
    ] == ["reference-a", "reference-b"]


def test_new_start_key_cannot_change_character_revision_within_session(
    tmp_path, monkeypatch
) -> None:
    service = _persistent_service(tmp_path, monkeypatch)
    reference = _saved_reference(tmp_path, "reference-a")

    first = _start(service, "initial-target-operation", [reference])
    assert first["status"] == "queued"

    changed_target = service.start_character_analysis(
        "changed-target-operation",
        session_id="session-1",
        project_id="project-1",
        character_id="character-1",
        expected_current_revision_id="revision-1",
        references=[reference],
    )

    assert changed_target == {
        "status": "conflict",
        "reason": "analysis_session_target_changed",
    }
    assert len(
        service._store.list_character_analysis_session_requests(
            "session-1", "project-1"
        )
    ) == 1


def test_concurrent_disjoint_submissions_cannot_claim_one_start_key(
    tmp_path, monkeypatch
) -> None:
    service = _persistent_service(tmp_path, monkeypatch)
    reference_a = _saved_reference(tmp_path, "reference-a")
    reference_b = _saved_reference(tmp_path, "reference-b")
    original_enqueue = service.enqueue
    both_submissions_checked = Barrier(2)

    def enqueue_after_both_prechecks(*args, **kwargs):
        both_submissions_checked.wait(timeout=10)
        return original_enqueue(*args, **kwargs)

    monkeypatch.setattr(service, "enqueue", enqueue_after_both_prechecks)
    with ThreadPoolExecutor(max_workers=2) as executor:
        first = executor.submit(_start, service, "contended-operation", [reference_a])
        second = executor.submit(_start, service, "contended-operation", [reference_b])
        results = [first.result(timeout=20), second.result(timeout=20)]

    assert sorted(result["status"] for result in results) == [
        "preflight_blocked",
        "queued",
    ]
    rejected = next(result for result in results if result["status"] == "preflight_blocked")
    assert rejected["reason"] == "idempotency_conflict"
    start_key_sha256 = hashlib.sha256(b"contended-operation").hexdigest()
    durable_requests = service._store.list_character_analysis_requests(
        start_key_sha256
    )
    assert len(durable_requests) == 1
    assert durable_requests[0]["marker"]["submitted_reference_id"] in {
        "reference-a",
        "reference-b",
    }


def test_character_analysis_marker_rejects_malformed_durable_identity() -> None:
    marker = _marker(
        start_key_sha256="1" * 64,
        session_id="session-1",
        references=[_reference("reference-a", CONTENT_A)],
        submitted_reference_id="reference-a",
    )
    reference = marker["references"][0]

    def with_references(references):
        return {**marker, "references": references}

    invalid_markers = [
        {**marker, "unexpected": True},
        {**marker, "version": 2},
        {**marker, "attempt_policy": 2},
        {**marker, "configuration_sha256": "z" * 64},
        {**marker, "session_id": ""},
        {**marker, "character_id": "character-1"},
        {**marker, "response_contract": {}},
        {**marker, "references": []},
        with_references([{**reference, "unexpected": True}]),
        with_references([reference, dict(reference)]),
        with_references([{**reference, "content_sha256": "invalid"}]),
        with_references([{**reference, "reuse_job_id": ""}]),
        {**marker, "submitted_reference_id": "missing-reference"},
        {**marker, "intent_sha256": "0" * 64},
    ]

    for invalid in invalid_markers:
        with pytest.raises(ValueError):
            validate_character_analysis_marker(invalid)

    with pytest.raises(ValueError):
        analysis_idempotency_prefix("invalid")
    with pytest.raises(ValueError):
        analysis_reference_idempotency_key("1" * 64, "")


def test_aggregation_ignores_unvalidated_shapes_and_uses_stable_spelling() -> None:
    ignored = aggregate_character_analysis(
        [
            {"reference_id": "reference-a", "content_sha256": CONTENT_A, "traits": None},
            {"reference_id": "reference-a", "content_sha256": CONTENT_A, "traits": [None]},
            {
                "reference_id": "reference-a",
                "content_sha256": CONTENT_A,
                "traits": [
                    {
                        "key": "eye color",
                        "value": "gray",
                        "observation": "Visible detail.",
                        "uncertainty_note": "",
                    }
                ],
            },
        ]
    )
    assert ignored == []

    stable_spelling = aggregate_character_analysis(
        [
            {
                "reference_id": "reference-a",
                "content_sha256": CONTENT_A,
                "traits": [
                    {
                        "key": "eye color",
                        "value": "hazel",
                        "observation": "A hazel ring is visible.",
                        "uncertainty_note": "The light is uneven.",
                    }
                ],
            },
            {
                "reference_id": "reference-b",
                "content_sha256": CONTENT_B,
                "traits": [
                    {
                        "key": "Eye Color",
                        "value": "Hazel",
                        "observation": "A hazel ring is visible.",
                        "uncertainty_note": "The light is uneven.",
                    }
                ],
            },
        ]
    )
    assert stable_spelling[0]["key"] == "Eye Color"
    assert stable_spelling[0]["alternatives"][0]["value"] == "Hazel"
