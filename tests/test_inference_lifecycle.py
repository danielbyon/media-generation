"""Exercise inference attempts through the real service and SQLite store."""

from __future__ import annotations

import hashlib
import json
import sqlite3
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from datetime import timedelta
from pathlib import Path
import sys

from PIL import Image
import pytest

import media_generation.inference_service as inference_service_module
import media_generation.llama_cpp as llama_cpp_module
from media_generation.cli import main
from media_generation.domain import GenerationRequest
from media_generation.admission import (
    build_admission_profile,
    evaluate_admission,
    parse_admission_policy,
    parse_admission_profile,
    parse_workload_demand,
)
from media_generation.admission_store import PendingAdmission
from media_generation.inference import (
    CHARACTER_ANALYSIS_CONTRACT_ID,
    SCENE_PLANNING_CONTRACT_ID,
    InferenceKind,
)
from media_generation.inference_service import InferenceService
from media_generation.llama_cpp import (
    LlamaCppComponent,
    LlamaCppConfiguration,
    LlamaCppRequest,
    prepare_invocation,
    private_workspace,
)
from media_generation.privacy import PrivacyComplianceResult, PrivacyComplianceStatus
from media_generation.scene_planning import ScenePlanningContextOverflow, make_scene_planning_marker
from media_generation.service import ExecutionClaimControl, GenerationService
from media_generation.store import SQLiteStore, _public_inference_provenance
from test_llama_cpp import _qualification
from test_resource_admission import GIB, inventory_report, workload_demand


def _demand(
    kind: InferenceKind,
    *,
    system_ram_bytes: int = 64 * GIB,
    context_tokens: int = 4096,
):
    payload = workload_demand(
        kind=kind.value,
        system_ram_bytes=system_ram_bytes,
        accelerator_memory_bytes=0,
    )
    payload["context"] = {"status": "known", "tokens": context_tokens}
    return parse_workload_demand(payload)


def _write_fake_runtime(
    root: Path,
    responses: list[dict[str, object]],
    *,
    raw_stdout_by_index: dict[int, bytes] | None = None,
    delay_seconds: float = 0.0,
    started_marker: Path | None = None,
) -> tuple[Path, Path]:
    response_file = root / "responses.json"
    counter_file = root / "invocations.txt"
    prompt_log = root / "prompts.jsonl"
    image_hash = root / "image.sha256"
    response_file.write_text(json.dumps(responses), encoding="utf-8")
    marker_statement = (
        ""
        if started_marker is None
        else f"pathlib.Path({str(started_marker)!r}).write_text('started')\n"
    )
    executable = root / "fake-mtmd-cli"
    executable.write_text(
        f"#!{sys.executable}\n"
        "import hashlib, json, pathlib, sys, time\n"
        f"response_file = pathlib.Path({str(response_file)!r})\n"
        f"counter_file = pathlib.Path({str(counter_file)!r})\n"
        f"prompt_log = pathlib.Path({str(prompt_log)!r})\n"
        "responses = json.loads(response_file.read_text(encoding='utf-8'))\n"
        f"raw_stdout_by_index = {raw_stdout_by_index or {}}\n"
        "index = int(counter_file.read_text() if counter_file.exists() else '0')\n"
        "counter_file.write_text(str(index + 1))\n"
        "prompt_path = pathlib.Path(sys.argv[sys.argv.index('--file') + 1])\n"
        "with prompt_log.open('a', encoding='utf-8') as output:\n"
        "    output.write(json.dumps(prompt_path.read_text(encoding='utf-8')) + '\\n')\n"
        "if '--image' in sys.argv:\n"
        "    image_path = pathlib.Path(sys.argv[sys.argv.index('--image') + 1])\n"
        f"    pathlib.Path({str(image_hash)!r}).write_text("
        "hashlib.sha256(image_path.read_bytes()).hexdigest())\n"
        f"{marker_statement}"
        f"time.sleep({delay_seconds!r})\n"
        "raw_stdout = raw_stdout_by_index.get(index)\n"
        "if raw_stdout is not None:\n"
        "    sys.stdout.buffer.write(raw_stdout)\n"
        "else:\n"
        "    sys.stdout.buffer.write(json.dumps("
        "responses[min(index, len(responses) - 1)],"
        " separators=(',', ':')).encode('utf-8'))\n",
        encoding="utf-8",
    )
    executable.chmod(0o700)
    return executable, counter_file


def _restarted_service(service: InferenceService) -> InferenceService:
    """Open a new worker service over the same durable request database."""
    return InferenceService(
        database_path=service.database_path,
        output_directory=service.output_directory,
        configuration=service.configuration,
        runtime_qualification=service.runtime_qualifications,
        candidate_declaration_path=service.candidate_declaration_path,
        candidate_trusted_evidence=service.candidate_trusted_evidence,
        admission_profile=service.admission_profile,
        workload_demand=service.workload_demands,
    )


def _service(
    root: Path,
    monkeypatch: pytest.MonkeyPatch,
    kind: InferenceKind,
    prompt: str,
    responses: list[dict[str, object]],
    *,
    image_path: Path | None = None,
    contract_id: str | None = None,
    qwen_vision: bool = False,
    raw_stdout_by_index: dict[int, bytes] | None = None,
    delay_seconds: float = 0.0,
    started_marker: Path | None = None,
) -> tuple[InferenceService, LlamaCppRequest, Path]:
    profile = build_admission_profile(
        inventory_report(mode="local"),
        parse_admission_policy(
            {
                "schema": "media-generation.admission-policy",
                "schema_version": 1,
                "pool_headroom_bytes": {"system_ram": 0},
            }
        ),
    )
    executable, counter_file = _write_fake_runtime(
        root,
        responses,
        raw_stdout_by_index=raw_stdout_by_index,
        delay_seconds=delay_seconds,
        started_marker=started_marker,
    )
    model = root / "checkpoint.gguf"
    projector = root / "projector.gguf"
    model.write_bytes(b"synthetic model bytes")
    projector.write_bytes(b"synthetic projector bytes")
    token_counter = None
    if contract_id == SCENE_PLANNING_CONTRACT_ID:
        token_counter = root / "token-counter"
        token_counter.write_bytes(b"synthetic planning token counter")
        token_counter.chmod(0o700)
    configuration = LlamaCppConfiguration(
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
        max_tokens=512 if contract_id == SCENE_PLANNING_CONTRACT_ID else 64,
        **(
            {
                "context_tokens": 4096,
                "token_counter_executable_path": token_counter,
            }
            if token_counter is not None
            else {}
        ),
        **(
            {
                "context_tokens": 8192,
                "image_min_tokens": 1024,
                "image_max_tokens": 4096,
                "coordinate_convention": "processed-image-pixels",
            }
            if qwen_vision
            else {}
        ),
        hardware_fingerprint_sha256=profile.environment_fingerprint.removeprefix(
            "sha256:"
        ),
    )
    request = LlamaCppRequest(kind, prompt, image_path, contract_id=contract_id)
    with private_workspace(root) as workspace:
        prepared = prepare_invocation(configuration, request, workspace=workspace)
        if contract_id == SCENE_PLANNING_CONTRACT_ID:
            monkeypatch.setattr(
                llama_cpp_module,
                "LLAMA_CPP_SCENE_PLANNING_BINARY_SHA256",
                hashlib.sha256(executable.read_bytes()).hexdigest(),
            )
        qualification = _qualification(
            configuration, prepared, contract_id=contract_id
        )
    candidate_path = root / "candidate.json"
    candidate_path.write_text("{}", encoding="utf-8")
    monkeypatch.setattr(
        inference_service_module, "parse_candidate", lambda _: object()
    )
    monkeypatch.setattr(
        inference_service_module,
        "verify_candidate",
        lambda *args, **kwargs: {
            "status": "ready",
            "evidence": {"independent_evidence_authority": "ready"},
        },
    )
    monkeypatch.setattr(
        InferenceService,
        "_candidate_matches_configuration",
        lambda self, *_: True,
    )
    demand = _demand(
        kind, context_tokens=8192 if qwen_vision else 4096
    )
    service = InferenceService(
        database_path=root / "inference.sqlite3",
        output_directory=root / "private-output",
        configuration=configuration,
        runtime_qualification={kind: qualification},
        candidate_declaration_path=candidate_path,
        admission_profile=profile,
        workload_demand={kind: demand},
    )
    return service, request, counter_file


@pytest.mark.parametrize(
    ("kind", "response"),
    [
        (
            InferenceKind.TEXT,
            {
                "status": "ok",
                "answer": "blue fox",
                "evidence_spans": ["blue fox says \"hello\" at C:\\tmp.\n"],
            },
        ),
        (
            InferenceKind.VISION,
            {"status": "ok", "observations": []},
        ),
    ],
)
def test_successful_inference_persists_result_after_group_termination(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    kind: InferenceKind,
    response: dict[str, object],
) -> None:
    root = tmp_path / kind.value
    root.mkdir()
    image_path = None
    if kind is InferenceKind.VISION:
        image_path = root / "input.png"
        with Image.new("RGB", (4, 3), "blue") as image:
            image.save(image_path, format="PNG")
    service, request, counter_file = _service(
        root,
        monkeypatch,
        kind,
        'A blue fox says "hello" at C:\\tmp.\n',
        [response],
        image_path=image_path,
    )
    queued = service.enqueue(f"success-{kind.value}", request)
    assert queued["status"] == "queued"
    store = service._store
    finalize = store.finalize_inference_attempt
    proof_seen_before_finalize = False

    def finalize_after_proof(**values: object) -> bool:
        nonlocal proof_seen_before_finalize
        with store._connection() as connection:
            attempt = connection.execute(
                "SELECT observation_evidence_json FROM execution_attempts WHERE attempt_id = ?",
                (values["attempt_id"],),
            ).fetchone()
            resource = connection.execute(
                "SELECT state FROM execution_resource WHERE id = 1"
            ).fetchone()
        observation = json.loads(attempt["observation_evidence_json"])
        assert observation["process_group_terminated"] is True
        assert resource["state"] == "claimed"
        proof_seen_before_finalize = True
        return finalize(**values)

    store.finalize_inference_attempt = finalize_after_proof
    report = service.work(job_id=str(queued["job_id"]))

    assert proof_seen_before_finalize
    assert report["status"] == "complete"
    assert counter_file.read_text(encoding="utf-8") == "1"
    provenance = service.provenance(str(queued["job_id"]))
    assert provenance["status"] == "succeeded"
    assert len(provenance["attempts"]) == 1
    attempt = provenance["attempts"][0]
    assert attempt["status"] == "succeeded"
    assert attempt["termination_proven"] is True
    assert "value" not in attempt["result"]
    with store._connection() as connection:
        persisted_result = connection.execute(
            "SELECT result_json FROM inference_attempt_results WHERE job_id = ?",
            (queued["job_id"],),
        ).fetchone()
    assert json.loads(persisted_result["result_json"]) == response
    validation = attempt["result"]["validation"]
    receipt = validation["qualification_receipt"]
    configuration = service.configuration
    qualification = service.runtime_qualifications[kind]
    with service._store._connection() as connection:
        configuration_json = connection.execute(
            "SELECT adapter_configuration_json FROM inference_requests WHERE job_id = ?",
            (queued["job_id"],),
        ).fetchone()["adapter_configuration_json"]
    assert receipt["attempt_id"] == attempt["attempt_id"]
    assert receipt["configuration_sha256"] == hashlib.sha256(
        configuration_json.encode("utf-8")
    ).hexdigest()
    assert receipt["source_version"] == qualification.build.source_version
    assert receipt["build_id_sha256"] == hashlib.sha256(
        qualification.build.build_id.encode("utf-8")
    ).hexdigest()
    assert receipt["executable_sha256"] == qualification.build.binary_sha256
    assert receipt["model_sha256"] == configuration.model_component.sha256
    assert receipt["projector_sha256"] == configuration.projector_component.sha256
    assert receipt["hardware_fingerprint_sha256"] == (
        configuration.hardware_fingerprint_sha256
    )
    assert receipt["stream_evidence_sha256"] == (
        qualification.response_stream.evidence_sha256
    )
    assert receipt["build_evidence_sha256"] == qualification.build.evidence_sha256
    assert receipt["hardware_evidence_sha256"] == qualification.hardware.evidence_sha256
    assert receipt["resource_evidence_sha256"] == qualification.resources.evidence_sha256
    assert str(configuration.executable_path) not in json.dumps(receipt)
    assert request.prompt not in json.dumps(validation)
    assert provenance["execution"]["resource_state"] == "available"
    reused = service.enqueue(f"success-{kind.value}", request)
    assert reused["job_id"] == queued["job_id"]
    assert reused["created"] is False
    assert reused["status"] == "succeeded"
    assert counter_file.read_text(encoding="utf-8") == "1"


@pytest.mark.parametrize(
    ("response", "private_content"),
    [
        pytest.param(
            {
                "status": "ok",
                "answer": "private generated answer",
                "evidence_spans": ["private source phrase"],
            },
            "private generated answer",
            id="answer",
        ),
        pytest.param(
            {"status": "refused", "reason": "private refusal detail"},
            "private refusal detail",
            id="refusal",
        ),
    ],
)
def test_public_provenance_omits_validated_response_values(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    response: dict[str, object],
    private_content: str,
) -> None:
    service, request, _ = _service(
        tmp_path,
        monkeypatch,
        InferenceKind.TEXT,
        "A private test prompt.",
        [response],
    )
    queued = service.enqueue("redacted-response", request)
    service.work(job_id=str(queued["job_id"]))

    provenance = service.provenance(str(queued["job_id"]))
    public_json = json.dumps(provenance, ensure_ascii=False)
    assert private_content not in public_json
    attempt_result = provenance["attempts"][0]["result"]
    assert "value" not in attempt_result
    assert "validation" in attempt_result


def test_both_provenance_cli_commands_redact_persisted_inference_results(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    image_path = tmp_path / "private-image.png"
    with Image.new("RGB", (3, 2), "blue") as image:
        image.save(image_path, format="PNG")
    response = {
        "status": "ok",
        "observations": [
            {"label": "private vision result", "normalized_box": [0, 0, 1, 1]}
        ],
    }
    prompt = "private vision prompt"
    service, request, _ = _service(
        tmp_path,
        monkeypatch,
        InferenceKind.VISION,
        prompt,
        [response],
        image_path=image_path,
    )
    queued = service.enqueue("public-provenance", request)
    job_id = str(queued["job_id"])
    service.work(job_id=job_id)

    internal = service._store.get_inference_provenance(job_id)
    assert internal["attempts"][0]["result"]["value"] == response

    command_arguments = (
        ["provenance", "--db", str(service.database_path), "--job-id", job_id],
        [
            "inference",
            "provenance",
            "--db",
            str(service.database_path),
            "--job-id",
            job_id,
        ],
    )
    public_outputs = []
    for arguments in command_arguments:
        assert main(arguments) == 0
        public_outputs.append(capsys.readouterr().out)

    public_json = public_outputs[0]
    private_values = (
        prompt,
        response["observations"][0]["label"],
        json.dumps(response, separators=(",", ":")),
        str(image_path),
        str(service.configuration.executable_path),
        str(service.configuration.model_component.path),
        str(service.configuration.projector_component.path),
    )
    for private_value in private_values:
        assert private_value not in public_json
    assert json.loads(public_outputs[0]) == json.loads(public_outputs[1])

    provenance = json.loads(public_json)
    assert provenance["request"]["prompt_sha256"] == hashlib.sha256(
        prompt.encode("utf-8")
    ).hexdigest()
    assert "validation" in provenance["attempts"][0]["result"]
    assert "value" not in provenance["attempts"][0]["result"]


def test_public_projection_hides_planning_diagnostics_and_creator_edits() -> None:
    source = {
        "result": {
            "validation": {
                "category": "schema_rejection",
                "kind": "text",
                "schema_failure_code": "min_length",
                "schema_path_id": "proposal.fields.activity",
            },
            "schema_failure_code": "outside validation",
            "schema_path_id": "outside validation",
        },
        "request": {
            "scene_planning": {
                "project_id": "project-synthetic",
                "character_revision_id": "revision-synthetic",
                "creator_edits": {
                    "activity": "synthetic-private-field-value",
                },
            },
        },
        "other": {
            "creator_edits": "unrelated value remains visible",
            "scene_planning": {
                "creator_edits": "unrelated planning data remains visible"
            },
        },
        "legacy_result": {"validation": {"category": "valid_output"}},
    }

    public = _public_inference_provenance(source)

    assert public["result"]["validation"] == {
        "category": "schema_rejection",
        "kind": "text",
    }
    assert public["result"]["schema_failure_code"] == "outside validation"
    assert public["result"]["schema_path_id"] == "outside validation"
    assert public["legacy_result"]["validation"] == {
        "category": "valid_output"
    }
    assert public["request"]["scene_planning"] == {
        "project_id": "project-synthetic",
        "character_revision_id": "revision-synthetic",
    }
    assert public["other"]["creator_edits"] == "unrelated value remains visible"
    assert (
        public["other"]["scene_planning"]["creator_edits"]
        == "unrelated planning data remains visible"
    )
    assert (
        source["request"]["scene_planning"]["creator_edits"]["activity"]
        == "synthetic-private-field-value"
    )
    assert "synthetic-private-field-value" not in json.dumps(public)


def test_prelaunch_runtime_failure_persists_no_qualification_receipt(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    service, request, counter_file = _service(
        tmp_path,
        monkeypatch,
        InferenceKind.TEXT,
        "A short source.",
        [{"status": "ok", "answer": "short", "evidence_spans": ["short"]}],
    )
    queued = service.enqueue("prelaunch-without-receipt", request)

    def fail_before_launch(*args: object, **kwargs: object):
        raise RuntimeError("simulated runtime setup failure")

    monkeypatch.setattr(
        inference_service_module,
        "execute_invocation",
        fail_before_launch,
    )
    service.work(job_id=str(queued["job_id"]))

    provenance = service.provenance(str(queued["job_id"]))
    assert provenance["attempts"][0]["result"]["validation"][
        "qualification_receipt"
    ] is None
    assert not counter_file.exists()


def test_claim_rejects_admission_different_from_worker_preflight(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    service, request, counter_file = _service(
        tmp_path,
        monkeypatch,
        InferenceKind.TEXT,
        "A short source.",
        [{"status": "ok", "answer": "short", "evidence_spans": ["short"]}],
    )
    queued_demand = service.workload_demands[InferenceKind.TEXT]
    queued = service.enqueue("admission-preflight-binding", request)
    assert queued["status"] == "queued"
    with service._store._connection() as connection:
        admission_json = connection.execute(
            "SELECT admission_profile_json FROM execution_admissions WHERE job_id = ?",
            (queued["job_id"],),
        ).fetchone()["admission_profile_json"]
    profile = parse_admission_profile(json.loads(admission_json))

    worker_demand = _demand(InferenceKind.TEXT, system_ram_bytes=32 * GIB)
    worker_capacity = evaluate_admission(profile, worker_demand)
    assert worker_capacity.status == "queued"
    assert worker_demand != queued_demand
    service.workload_demands = {InferenceKind.TEXT: worker_demand}
    service._admission_for = lambda _kind, _privacy: PendingAdmission(
        profile=profile,
        demand=worker_demand,
        decision=worker_capacity.status,
        reason=worker_capacity.reason,
        required_bytes=worker_capacity.required_bytes,
        unknown_reasons=worker_capacity.unknown_reasons,
    )

    report = service.work(job_id=str(queued["job_id"]))

    assert report == {
        "job_id": queued["job_id"],
        "status": "preflight_blocked",
        "reason": "admission_evidence_mismatch",
        "jobs": [
            {
                "job_id": queued["job_id"],
                "status": "preflight_blocked",
                "reason": "admission_evidence_mismatch",
                "failure_scope": "authority",
            }
        ],
    }
    assert not counter_file.exists()
    with service._store._connection() as connection:
        attempt_count = connection.execute(
            "SELECT count(*) FROM execution_attempts WHERE job_id = ?",
            (queued["job_id"],),
        ).fetchone()[0]
        resource = connection.execute(
            "SELECT state FROM execution_resource WHERE id = 1"
        ).fetchone()
        admission = connection.execute(
            "SELECT decision, workload_demand_json FROM execution_admissions "
            "WHERE job_id = ?",
            (queued["job_id"],),
        ).fetchone()
    assert attempt_count == 0
    assert resource["state"] == "available"
    assert admission["decision"] == "queued"
    assert json.loads(admission["workload_demand_json"]) == queued_demand.to_dict()


def test_vision_execution_uses_the_image_bytes_validated_during_preflight(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "vision-image-snapshot"
    root.mkdir()
    image_path = root / "input.png"
    with Image.new("RGB", (4, 3), "blue") as image:
        image.save(image_path, format="PNG")
    validated_digest = hashlib.sha256(image_path.read_bytes()).hexdigest()
    service, request, counter_file = _service(
        root,
        monkeypatch,
        InferenceKind.VISION,
        "Describe the image.",
        [{"status": "ok", "observations": []}],
        image_path=image_path,
    )
    queued = service.enqueue("vision-image-snapshot", request)
    assert queued["status"] == "queued"

    execute = inference_service_module.execute_invocation

    def replace_source_after_preflight(prepared, supervisor, *, qualification):
        with Image.new("RGB", (4, 3), "red") as image:
            image.save(image_path, format="PNG")
        return execute(prepared, supervisor, qualification=qualification)

    monkeypatch.setattr(
        inference_service_module,
        "execute_invocation",
        replace_source_after_preflight,
    )

    report = service.work(job_id=str(queued["job_id"]))

    assert report["status"] == "complete"
    assert (root / "image.sha256").read_text(encoding="utf-8") == validated_digest
    assert hashlib.sha256(image_path.read_bytes()).hexdigest() != validated_digest
    assert counter_file.read_text(encoding="utf-8") == "1"


def test_invalid_response_repairs_once_with_a_distinct_attempt_and_original_source(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source_span = 'The sign says "ORCHARD" at C:\\orchard.\n'
    source = f"Read this line: {source_span}"
    first_response = {
        "status": "ok",
        "answer": "The sign names a place.",
        "evidence_spans": ["repair-only marker"],
    }
    repaired_response = {
        "status": "ok",
        "answer": "The sign names a place.",
        "evidence_spans": [source_span],
    }
    service, request, counter_file = _service(
        tmp_path,
        monkeypatch,
        InferenceKind.TEXT,
        source,
        [first_response, repaired_response],
    )
    queued = service.enqueue("repair-source", request)

    report = service.work(job_id=str(queued["job_id"]))

    assert report["status"] == "complete"
    assert report["jobs"][0]["outcome"] == "succeeded"
    assert counter_file.read_text(encoding="utf-8") == "2"
    prompts = [
        json.loads(line)
        for line in (tmp_path / "prompts.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert "repair-only marker" in prompts[1]
    provenance = service.provenance(str(queued["job_id"]))
    attempts = provenance["attempts"]
    assert len(attempts) == 2
    assert attempts[0]["attempt_id"] != attempts[1]["attempt_id"]
    assert attempts[0]["result"]["validation"]["category"] == "semantic_rejection"
    assert "value" not in attempts[1]["result"]
    with service._store._connection() as connection:
        persisted_result = connection.execute(
            "SELECT result_json FROM inference_attempt_results WHERE attempt_id = ?",
            (attempts[1]["attempt_id"],),
        ).fetchone()
    assert json.loads(persisted_result["result_json"]) == repaired_response


@pytest.mark.parametrize("worker_restart", [False, True], ids=["same-worker", "restart"])
def test_non_utf8_response_repairs_without_leaving_request_queued(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    worker_restart: bool,
) -> None:
    invalid_response = b"\xff{not-json"
    repaired_response = {
        "status": "ok",
        "answer": "The gate is open.",
        "evidence_spans": ["The gate is open."],
    }
    service, request, counter_file = _service(
        tmp_path,
        monkeypatch,
        InferenceKind.TEXT,
        "The gate is open.",
        [repaired_response],
        raw_stdout_by_index={0: invalid_response},
    )
    queued = service.enqueue("non-utf8-response-repair", request)

    if worker_restart:
        invoke = service._invoke_and_finalize

        def lose_worker_after_first_invalid(*args: object, **kwargs: object):
            result = invoke(*args, **kwargs)
            if result.outcome == "invalid_output":
                raise RuntimeError("simulated worker loss after invalid output")
            return result

        service._invoke_and_finalize = lose_worker_after_first_invalid
        with pytest.raises(RuntimeError, match="after invalid output"):
            service.work(job_id=str(queued["job_id"]))
        service = _restarted_service(service)

    report = service.work(job_id=str(queued["job_id"]))

    assert report["status"] == "complete"
    assert report["jobs"][0]["outcome"] == "succeeded"
    assert counter_file.read_text(encoding="utf-8") == "2"
    prompts = [
        json.loads(line)
        for line in (tmp_path / "prompts.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert "\ufffd" in prompts[1]
    provenance = service.provenance(str(queued["job_id"]))
    assert provenance["status"] == "succeeded"
    assert len(provenance["attempts"]) == 2
    assert provenance["attempts"][0]["result"]["validation"]["category"] == (
        "malformed_json_unknown_termination"
    )
    assert provenance["attempts"][0]["result"]["repair_eligible"] is True
    assert provenance["attempts"][0]["result"]["response_sha256"] == hashlib.sha256(
        invalid_response
    ).hexdigest()
    assert "value" not in provenance["attempts"][1]["result"]
    with service._store._connection() as connection:
        persisted_result = connection.execute(
            "SELECT result_json FROM inference_attempt_results WHERE attempt_id = ?",
            (provenance["attempts"][1]["attempt_id"],),
        ).fetchone()
    assert json.loads(persisted_result["result_json"]) == repaired_response


def test_repair_budget_survives_worker_restart_and_exhaustion(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = "The orchard gate is open."
    first_response = {
        "status": "ok",
        "answer": "The gate is open.",
        "evidence_spans": ["invalid first response"],
    }
    second_response = {
        "status": "ok",
        "answer": "The gate is open.",
        "evidence_spans": ["invalid repair response"],
    }
    service, request, counter_file = _service(
        tmp_path,
        monkeypatch,
        InferenceKind.TEXT,
        source,
        [first_response, second_response],
    )
    queued = service.enqueue("repair-restart", request)
    invoke = service._invoke_and_finalize

    def lose_worker_after_finalization(*args: object, **kwargs: object):
        result = invoke(*args, **kwargs)
        if result.outcome == "invalid_output":
            raise RuntimeError("simulated worker loss after durable finalization")
        return result

    service._invoke_and_finalize = lose_worker_after_finalization
    with pytest.raises(RuntimeError, match="simulated worker loss"):
        service.work(job_id=str(queued["job_id"]))

    restarted = _restarted_service(service)
    before_recovery = restarted.provenance(str(queued["job_id"]))
    recovery = restarted.recover()
    after_recovery = restarted.provenance(str(queued["job_id"]))
    assert recovery == {"status": "complete", "resource_state": "available"}
    assert after_recovery == before_recovery
    assert after_recovery["status"] == "queued"
    assert after_recovery["admission"]["decision"] == "queued"
    assert after_recovery["attempts"][0]["result"]["repair_eligible"] is True
    report = restarted.work(job_id=str(queued["job_id"]))

    assert report["status"] == "complete"
    assert report["jobs"][0]["outcome"] == "repair_exhausted"
    assert counter_file.read_text(encoding="utf-8") == "2"
    prompts = [
        json.loads(line)
        for line in (tmp_path / "prompts.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert "invalid first response" in prompts[1]
    attempts = restarted.provenance(str(queued["job_id"]))["attempts"]
    assert len(attempts) == 2
    assert attempts[0]["attempt_id"] != attempts[1]["attempt_id"]
    assert attempts[0]["result"]["outcome"] == "invalid_output"
    assert attempts[1]["result"]["outcome"] == "repair_exhausted"
    assert attempts[1]["result"]["validation"]["category"] == "semantic_rejection"
    assert attempts[1]["result"]["repair_eligible"] is False

    restarted.work(job_id=str(queued["job_id"]))
    assert counter_file.read_text(encoding="utf-8") == "2"


def test_deadline_expiring_during_preflight_prevents_claim_and_spawn(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    root = tmp_path / "deadline"
    root.mkdir()
    started_marker = root / "started"
    service, request, counter_file = _service(
        root,
        monkeypatch,
        InferenceKind.TEXT,
        "A short source.",
        [{"status": "ok", "answer": "short", "evidence_spans": ["short"]}],
        started_marker=started_marker,
    )
    queued = service.enqueue("preflight-deadline", request, deadline_seconds=1.0)
    frozen_time = inference_service_module._utc_now()
    clock = [frozen_time]
    monkeypatch.setattr(inference_service_module, "_utc_now", lambda: clock[0])
    original_preflight = service._preflight

    def expire_after_preflight(*args: object, **kwargs: object):
        prepared = original_preflight(*args, **kwargs)
        clock[0] += timedelta(seconds=2)
        return prepared

    service._preflight = expire_after_preflight
    report = service.work(job_id=str(queued["job_id"]))

    assert report["status"] == "request_failed"
    assert report["jobs"][0]["reason"] == "request_deadline_expired"
    assert not started_marker.exists()
    assert not counter_file.exists()
    provenance = service.provenance(str(queued["job_id"]))
    assert provenance["attempts"] == []
    assert provenance["execution"]["resource_state"] == "available"


def test_timeout_after_launch_releases_only_after_confirmed_termination(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    root = tmp_path / "timeout"
    root.mkdir()
    started_marker = root / "started"
    service, request, counter_file = _service(
        root,
        monkeypatch,
        InferenceKind.TEXT,
        "A short source.",
        [{"status": "ok", "answer": "short", "evidence_spans": ["short"]}],
        delay_seconds=5.0,
        started_marker=started_marker,
    )
    queued = service.enqueue("timeout-after-launch", request, deadline_seconds=30.0)
    before_launch = inference_service_module._utc_now()

    def expire_after_runtime_start():
        if started_marker.exists():
            return before_launch + timedelta(seconds=31)
        return before_launch

    monkeypatch.setattr(inference_service_module, "_utc_now", expire_after_runtime_start)

    report = service.work(job_id=str(queued["job_id"]))

    assert started_marker.is_file()
    assert counter_file.read_text(encoding="utf-8") == "1"
    assert report["status"] == "complete"
    provenance = service.provenance(str(queued["job_id"]))
    assert provenance["attempts"][0]["result"]["outcome"] == "timeout"
    assert provenance["attempts"][0]["termination_proven"] is True
    assert provenance["execution"]["resource_state"] == "available"


def test_cancellation_releases_after_supervisor_confirms_group_termination(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    root = tmp_path / "cancel"
    root.mkdir()
    started_marker = root / "started"
    service, request, counter_file = _service(
        root,
        monkeypatch,
        InferenceKind.TEXT,
        "A short source.",
        [{"status": "ok", "answer": "short", "evidence_spans": ["short"]}],
        delay_seconds=10.0,
        started_marker=started_marker,
    )
    queued = service.enqueue("cancel-after-launch", request)
    results: list[dict[str, object]] = []
    errors: list[BaseException] = []

    def run_worker() -> None:
        try:
            results.append(service.work(job_id=str(queued["job_id"])))
        except BaseException as error:
            errors.append(error)

    worker = threading.Thread(target=run_worker)
    worker.start()
    deadline = time.monotonic() + 5.0
    while not started_marker.exists() and time.monotonic() < deadline:
        time.sleep(0.01)
    assert started_marker.exists()

    service.cancel(str(queued["job_id"]))
    worker.join(timeout=10.0)

    assert not worker.is_alive()
    assert errors == []
    assert results[0]["status"] == "complete"
    assert counter_file.read_text(encoding="utf-8") == "1"
    provenance = service.provenance(str(queued["job_id"]))
    assert provenance["status"] == "canceled"
    assert provenance["attempts"][0]["termination_proven"] is True
    assert provenance["execution"]["resource_state"] == "available"


def test_inference_claim_cancellation_uses_attempt_identity_and_settles(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    image_path = tmp_path / "cancellation-reference.png"
    with Image.new("RGB", (4, 3), color="blue") as image:
        image.save(image_path, format="PNG")
    started_marker = tmp_path / "runtime-started"
    response = {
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
    service, request, counter_file = _service(
        tmp_path,
        monkeypatch,
        InferenceKind.VISION,
        "Describe visible character traits in this reference image.",
        [response],
        image_path=image_path,
        contract_id=CHARACTER_ANALYSIS_CONTRACT_ID,
        delay_seconds=3.0,
        started_marker=started_marker,
    )
    queued = service.enqueue("inference-claim-cancellation", request)
    job_id = str(queued["job_id"])
    claim_control = ExecutionClaimControl()
    results: list[dict[str, object]] = []
    worker = threading.Thread(
        target=lambda: results.append(
            service.work(job_id=job_id, claim_control=claim_control)
        )
    )
    worker.start()

    try:
        deadline = time.monotonic() + 2.0
        while not started_marker.exists() and time.monotonic() < deadline:
            time.sleep(0.01)
        assert started_marker.exists()
        settled, claim = claim_control.stop_claims(timeout=1.0)
        assert settled is True
        assert claim is not None

        canceled = service.cancel_claim(claim)

        assert canceled == {"job_id": job_id, "outcome": "requested"}
        worker.join(timeout=5.0)
    finally:
        if worker.is_alive():
            worker.join(timeout=5.0)

    assert not worker.is_alive()
    assert claim_control.has_unsettled_claim is False
    assert results[0]["status"] == "complete"
    provenance = service.provenance(job_id)
    assert provenance["status"] == "canceled"
    assert provenance["attempts"][0]["termination_proven"] is True
    assert counter_file.read_text(encoding="utf-8") == "1"
    assert service._store.resource_snapshot()["state"] == "available"


def test_recover_fails_interrupted_inference_after_proven_termination(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    service, request, counter_file = _service(
        tmp_path,
        monkeypatch,
        InferenceKind.TEXT,
        "A short source.",
        [{"status": "ok", "answer": "short", "evidence_spans": ["short"]}],
    )
    queued = service.enqueue("recover-proven-interruption", request)
    execute = inference_service_module.execute_invocation

    def lose_worker_after_supervised_exit(prepared, supervisor, *, qualification):
        execute(prepared, supervisor, qualification=qualification)
        raise SystemExit("simulated worker loss after supervised exit")

    monkeypatch.setattr(
        inference_service_module,
        "execute_invocation",
        lose_worker_after_supervised_exit,
    )
    with pytest.raises(SystemExit, match="simulated worker loss"):
        service.work(job_id=str(queued["job_id"]))

    report = service.recover()
    provenance = service.provenance(str(queued["job_id"]))

    assert report["status"] == "complete"
    assert report["resource_state"] == "available"
    assert provenance["status"] == "failed"
    assert provenance["execution"]["retry_eligible"] is False
    assert len(provenance["attempts"]) == 1
    assert provenance["attempts"][0]["failure_class"] == "terminal"
    assert provenance["attempts"][0]["termination_proven"] is True
    assert provenance["attempts"][0]["result"]["outcome"] == "runtime_failure"
    assert counter_file.read_text(encoding="utf-8") == "1"


def test_recovery_preserves_claimed_resource_when_attempt_identity_changes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    service, _, _ = _service(
        tmp_path,
        monkeypatch,
        InferenceKind.TEXT,
        "A short source.",
        [{"status": "ok", "answer": "short", "evidence_spans": ["short"]}],
    )

    class ResourceLock:
        def __enter__(self):
            return True

        def __exit__(self, *_args):
            return False

    class MismatchedAttemptStore:
        def resource_lock(self):
            return ResourceLock()

        def resource_snapshot(self):
            return {
                "state": "claimed",
                "job_id": "job-1",
                "attempt_id": "attempt-old",
            }

        def claimed_workload_kind(self, _resource):
            return "inference"

        def current_attempt(self, _job_id):
            return {
                "attempt_id": "attempt-new",
                "status": "running",
                "owner_id": "owner-1",
            }

    service._store = MismatchedAttemptStore()  # type: ignore[assignment]

    result = service.recover(expected_workload_kind="inference")

    assert result == {
        "status": "attention_required",
        "resource_state": "claimed",
        "reason": "claimed_attempt_identity_mismatch",
    }


def test_recover_quarantines_interrupted_inference_without_termination_proof(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    service, request, counter_file = _service(
        tmp_path,
        monkeypatch,
        InferenceKind.TEXT,
        "A short source.",
        [{"status": "ok", "answer": "short", "evidence_spans": ["short"]}],
    )
    queued = service.enqueue("recover-unproven-interruption", request)
    mark_observed = service._store.mark_inference_execution_observed

    def record_unsettled_group(**values: object) -> bool:
        record = dict(values["record"])
        record["process_group_terminated"] = False
        return mark_observed(**{**values, "record": record})

    service._store.mark_inference_execution_observed = record_unsettled_group
    execute = inference_service_module.execute_invocation

    def lose_worker_with_unsettled_group(prepared, supervisor, *, qualification):
        execute(prepared, supervisor, qualification=qualification)
        raise SystemExit("simulated worker loss without termination proof")

    monkeypatch.setattr(
        inference_service_module,
        "execute_invocation",
        lose_worker_with_unsettled_group,
    )
    with pytest.raises(SystemExit, match="without termination proof"):
        service.work(job_id=str(queued["job_id"]))

    report = service.recover()
    provenance = service.provenance(str(queued["job_id"]))
    repeated_report = service.recover()
    repeated_provenance = service.provenance(str(queued["job_id"]))

    assert report["status"] == "attention_required"
    assert report["resource_state"] == "quarantined"
    assert provenance["status"] == "ambiguous"
    assert provenance["attempts"][0]["failure_class"] == "ambiguous"
    assert provenance["attempts"][0]["termination_proven"] is False
    assert provenance["attempts"][0]["result"]["outcome"] == "runtime_failure"
    assert repeated_report == report
    assert repeated_provenance == provenance
    assert counter_file.read_text(encoding="utf-8") == "1"


def test_unsettled_process_group_evidence_keeps_resource_quarantined(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    root = tmp_path / "unsettled"
    root.mkdir()
    service, request, _ = _service(
        root,
        monkeypatch,
        InferenceKind.TEXT,
        "A short source.",
        [{"status": "ok", "answer": "short", "evidence_spans": ["short"]}],
    )
    queued = service.enqueue("unsettled-process-group", request)
    mark_observed = service._store.mark_inference_execution_observed

    def record_unsettled_group(**values: object) -> bool:
        record = dict(values["record"])
        record["process_group_terminated"] = False
        return mark_observed(**{**values, "record": record})

    service._store.mark_inference_execution_observed = record_unsettled_group
    report = service.work(job_id=str(queued["job_id"]))

    assert report["status"] == "attention_required"
    job_report = report["jobs"][0]
    assert job_report["outcome"] == "runtime_failure"
    assert job_report["category"] == "runtime_failure"
    assert job_report["result"] is None
    provenance = service.provenance(str(queued["job_id"]))
    assert provenance["status"] == "ambiguous"
    assert provenance["attempts"][0]["termination_proven"] is False
    assert provenance["attempts"][0]["status"] == "failed"
    assert provenance["attempts"][0]["result"]["outcome"] == "runtime_failure"
    assert "value" not in provenance["attempts"][0]["result"]
    assert (
        provenance["attempts"][0]["result"]["validation"][
            "validated_response_category"
        ]
        == "valid_output"
    )
    assert provenance["execution"]["resource_state"] == "quarantined"


@pytest.mark.parametrize("failure_point", ["result", "resource"])
def test_finalization_failure_rolls_back_result_and_resource_state(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    failure_point: str,
) -> None:
    root = tmp_path / failure_point
    root.mkdir()
    service, request, _ = _service(
        root,
        monkeypatch,
        InferenceKind.TEXT,
        "A short source.",
        [{"status": "ok", "answer": "short", "evidence_spans": ["short"]}],
    )
    queued = service.enqueue(f"rollback-{failure_point}", request)
    with sqlite3.connect(service.database_path) as connection:
        if failure_point == "result":
            connection.execute(
                """CREATE TRIGGER reject_inference_result
                   BEFORE INSERT ON inference_attempt_results
                   BEGIN SELECT RAISE(ABORT, 'result write rejected'); END"""
            )
        else:
            connection.execute(
                """CREATE TRIGGER reject_resource_release
                   BEFORE UPDATE OF state ON execution_resource
                   WHEN OLD.state = 'claimed' AND NEW.state = 'available'
                   BEGIN SELECT RAISE(ABORT, 'resource release rejected'); END"""
            )

    report = service.work(job_id=str(queued["job_id"]))

    with service._store._connection() as connection:
        job = connection.execute(
            "SELECT status, current_attempt_id FROM execution_jobs WHERE job_id = ?",
            (queued["job_id"],),
        ).fetchone()
        attempt = connection.execute(
            "SELECT status, termination_proven, observation_evidence_json "
            "FROM execution_attempts WHERE attempt_id = ?",
            (job["current_attempt_id"],),
        ).fetchone()
        resource = connection.execute(
            "SELECT state FROM execution_resource WHERE id = 1"
        ).fetchone()
        result_count = connection.execute(
            "SELECT count(*) FROM inference_attempt_results WHERE job_id = ?",
            (queued["job_id"],),
        ).fetchone()[0]

    assert report["status"] == "attention_required"
    assert report["jobs"][0]["outcome"] == "runtime_failure"
    assert report["jobs"][0]["result"] is None
    assert job["status"] == "running"
    assert attempt["status"] == "running"
    observation = json.loads(attempt["observation_evidence_json"])
    assert observation["process_group_terminated"] is True
    assert attempt["termination_proven"] == 0
    assert resource["state"] == "claimed"
    assert result_count == 0


def test_stale_success_finalization_does_not_return_authoritative_result(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    service, request, counter_file = _service(
        tmp_path,
        monkeypatch,
        InferenceKind.TEXT,
        "A short source.",
        [{"status": "ok", "answer": "short", "evidence_spans": ["short"]}],
    )
    queued = service.enqueue("stale-success-finalization", request)
    execute = inference_service_module.execute_invocation

    def cancel_after_supervised_response(prepared, supervisor, *, qualification):
        outcome = execute(prepared, supervisor, qualification=qualification)
        cancellation = service.cancel(str(queued["job_id"]))
        assert cancellation["status"] == "requested"
        return outcome

    monkeypatch.setattr(
        inference_service_module,
        "execute_invocation",
        cancel_after_supervised_response,
    )

    report = service.work(job_id=str(queued["job_id"]))

    assert report["status"] == "attention_required"
    assert report["jobs"][0]["outcome"] == "runtime_failure"
    assert report["jobs"][0]["result"] is None
    assert counter_file.read_text(encoding="utf-8") == "1"
    with service._store._connection() as connection:
        job = connection.execute(
            "SELECT status FROM execution_jobs WHERE job_id = ?",
            (queued["job_id"],),
        ).fetchone()
        attempt_count = connection.execute(
            "SELECT count(*) FROM execution_attempts WHERE job_id = ?",
            (queued["job_id"],),
        ).fetchone()[0]
        result_count = connection.execute(
            "SELECT count(*) FROM inference_attempt_results WHERE job_id = ?",
            (queued["job_id"],),
        ).fetchone()[0]
    assert job["status"] == "canceled"
    assert attempt_count == 1
    assert result_count == 0


def test_inference_and_image_generation_share_exclusive_resource(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    root = tmp_path / "shared-resource"
    root.mkdir()
    started_marker = root / "inference-started"
    inference, request, _ = _service(
        root,
        monkeypatch,
        InferenceKind.TEXT,
        "A short source.",
        [{"status": "ok", "answer": "short", "evidence_spans": ["short"]}],
        delay_seconds=2.0,
        started_marker=started_marker,
    )
    inference_job = inference.enqueue("shared-resource-inference", request)
    generation = GenerationService(inference.database_path, root / "generated-output")
    generation_job = generation.enqueue(
        "shared-resource-image",
        GenerationRequest(
            prompt="A small blue landscape",
            seed=19,
            width=48,
            height=48,
        ),
    )

    with ThreadPoolExecutor(max_workers=1) as executor:
        inference_future = executor.submit(
            inference.work,
            job_id=str(inference_job["job_id"]),
        )
        deadline = time.monotonic() + 10.0
        while not started_marker.exists() and time.monotonic() < deadline:
            if inference_future.done():
                break
            time.sleep(0.01)

        assert started_marker.exists()
        busy = generation.work()
        recovery_busy = inference.recover()
        assert busy["status"] == "resource_busy"
        assert busy["processed"] == 0
        assert recovery_busy == {"status": "resource_busy"}
        assert generation.get_provenance(generation_job.job_id)["status"] == "queued"

        assert inference_future.result(timeout=10.0)["status"] == "complete"

    completed = generation.work()
    assert completed["status"] == "complete"
    assert completed["processed"] == 1
    assert generation.get_provenance(generation_job.job_id)["status"] == "succeeded"


def test_reenqueuing_inference_keeps_original_deadline_and_digest(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    service, request, counter_file = _service(
        tmp_path,
        monkeypatch,
        InferenceKind.TEXT,
        "A short source.",
        [{"status": "ok", "answer": "short", "evidence_spans": ["short"]}],
    )
    now = inference_service_module._utc_now()
    clock = [now]
    monkeypatch.setattr(inference_service_module, "_utc_now", lambda: clock[0])

    first = service.enqueue("stable-inference-deadline", request, deadline_seconds=60)
    with service._store._connection() as connection:
        first_deadline = connection.execute(
            "SELECT deadline_at FROM inference_requests WHERE job_id = ?",
            (first["job_id"],),
        ).fetchone()["deadline_at"]

    clock[0] += timedelta(seconds=5)
    repeated = service.enqueue("stable-inference-deadline", request, deadline_seconds=60)
    changed_deadline = service.enqueue(
        "stable-inference-deadline", request, deadline_seconds=61
    )

    assert repeated["job_id"] == first["job_id"]
    assert repeated["created"] is False
    assert changed_deadline == {
        "status": "preflight_blocked",
        "reason": "idempotency_conflict",
    }
    with service._store._connection() as connection:
        stored_deadline = connection.execute(
            "SELECT deadline_at FROM inference_requests WHERE job_id = ?",
            (first["job_id"],),
        ).fetchone()["deadline_at"]
    assert stored_deadline == first_deadline
    assert not counter_file.exists()


@pytest.mark.parametrize(
    ("failure_scope", "expected_status"),
    [("request", "request_failed"), ("authority", "preflight_blocked")],
)
def test_preflight_failure_scope_controls_persistence_and_worker_status(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    failure_scope: str,
    expected_status: str,
) -> None:
    root = tmp_path / f"preflight-{failure_scope}"
    root.mkdir()
    image_path = root / "reference.png"
    with Image.new("RGB", (4, 3), "blue") as image:
        image.save(image_path, format="PNG")
    service, request, counter_file = _service(
        root,
        monkeypatch,
        InferenceKind.VISION,
        "Describe the visible image.",
        [{"status": "ok", "observations": []}],
        image_path=image_path,
    )
    queued = service.enqueue("preflight-scope", request)
    assert queued["status"] == "queued"

    monkeypatch.setattr(
        service,
        "_run_job",
        lambda *_args, **_kwargs: {
            "job_id": queued["job_id"],
            "status": "preflight_blocked",
            "reason": "request_image_changed",
            "failure_scope": failure_scope,
        },
    )

    result = service.work()

    assert result["status"] == expected_status
    provenance = service._store.get_inference_provenance(queued["job_id"])
    if failure_scope == "request":
        assert result["jobs"] == [
            {
                "job_id": queued["job_id"],
                "status": "failed",
                "reason": "request_image_changed",
            }
        ]
        assert provenance["status"] == "failed"
        assert provenance["admission"]["decision"] == "released"
        assert provenance["attempts"] == []
        assert not counter_file.exists()
    else:
        assert provenance["status"] == "queued"
        assert provenance["admission"]["decision"] == "queued"
        assert provenance["attempts"] == []
        assert not counter_file.exists()


def _service_with_unconfigured_vision_before_text(
    root: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    contradictory_vision_contract: bool = False,
) -> tuple[InferenceService, str, tuple[str, str], Path]:
    """Queue mixed synthetic work, then reopen it with only TEXT configured."""
    service, _, counter_file = _service(
        root,
        monkeypatch,
        InferenceKind.TEXT,
        "First synthetic source statement. Second synthetic source statement.",
        [
            {
                "status": "ok",
                "answer": "first",
                "evidence_spans": ["First synthetic source statement."],
            },
            {
                "status": "ok",
                "answer": "second",
                "evidence_spans": ["Second synthetic source statement."],
            },
        ],
    )
    service.workload_demands[InferenceKind.VISION] = _demand(InferenceKind.VISION)
    image_path = root / "reference.png"
    with Image.new("RGB", (4, 3), "blue") as image:
        image.save(image_path, format="PNG")
    vision_request = LlamaCppRequest(
        InferenceKind.VISION,
        "Describe the synthetic reference.",
        image_path=image_path,
    )
    configuration = service.configuration
    assert configuration is not None
    with private_workspace(root) as workspace:
        prepared_vision = prepare_invocation(
            configuration, vision_request, workspace=workspace
        )
        service.runtime_qualifications[InferenceKind.VISION] = _qualification(
            configuration, prepared_vision
        )

    origin = inference_service_module._utc_now()
    ticks = iter(range(10_000))
    monkeypatch.setattr(
        inference_service_module,
        "_utc_now",
        lambda: origin + timedelta(milliseconds=next(ticks)),
    )
    with monkeypatch.context() as patched:
        if contradictory_vision_contract:
            response_contract = inference_service_module.response_contract

            def contradictory_response_contract(kind, contract_id=None):
                contract = response_contract(kind, contract_id)
                if kind is InferenceKind.VISION:
                    return {**contract, "unexpected": "synthetic contradiction"}
                return contract

            patched.setattr(
                inference_service_module,
                "response_contract",
                contradictory_response_contract,
            )
        vision = service.enqueue("unconfigured-vision", vision_request)
    first_text = service.enqueue(
        "eligible-text-first",
        LlamaCppRequest(InferenceKind.TEXT, "First synthetic source statement."),
    )
    second_text = service.enqueue(
        "eligible-text-second",
        LlamaCppRequest(InferenceKind.TEXT, "Second synthetic source statement."),
    )
    assert [vision["status"], first_text["status"], second_text["status"]] == [
        "queued",
        "queued",
        "queued",
    ]

    candidate_path = service.candidate_declaration_path
    assert candidate_path is not None
    worker = InferenceService(
        database_path=service.database_path,
        output_directory=service.output_directory,
        configurations_by_kind={InferenceKind.TEXT: configuration},
        runtime_qualification=service.runtime_qualifications,
        candidate_declarations_by_kind={InferenceKind.TEXT: candidate_path},
        candidate_trusted_evidence_by_kind={
            InferenceKind.TEXT: service.candidate_trusted_evidence
        },
        admission_profile=service.admission_profile,
        workload_demand=service.workload_demands,
    )
    return (
        worker,
        str(vision["job_id"]),
        (str(first_text["job_id"]), str(second_text["job_id"])),
        counter_file,
    )


def test_worker_skips_unconfigured_vision_and_keeps_eligible_text_order(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    service, vision_job_id, text_job_ids, counter_file = (
        _service_with_unconfigured_vision_before_text(tmp_path, monkeypatch)
    )

    targeted = service.work(job_id=vision_job_id)

    assert targeted == {
        "job_id": vision_job_id,
        "status": "not_claimed",
        "reason": "runtime_configuration_missing",
    }
    assert service.provenance(vision_job_id)["status"] == "queued"
    assert service.provenance(vision_job_id)["attempts"] == []
    assert not counter_file.exists()

    result = service.work(limit=2)

    assert result["status"] == "complete"
    assert [job["job_id"] for job in result["jobs"]] == list(text_job_ids)
    assert service.provenance(vision_job_id)["status"] == "queued"
    assert service.provenance(vision_job_id)["attempts"] == []
    assert all(service.provenance(job_id)["status"] == "succeeded" for job_id in text_job_ids)
    assert counter_file.read_text(encoding="utf-8") == "2"


def test_worker_fails_closed_on_contradictory_unconfigured_request_contract(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    service, vision_job_id, text_job_ids, counter_file = (
        _service_with_unconfigured_vision_before_text(
            tmp_path, monkeypatch, contradictory_vision_contract=True
        )
    )

    result = service.work(limit=2)

    assert result["status"] == "preflight_blocked"
    assert result["job_id"] == vision_job_id
    assert result["reason"] == "response_contract_mismatch"
    assert service.provenance(vision_job_id)["status"] == "queued"
    assert all(service.provenance(job_id)["status"] == "queued" for job_id in text_job_ids)
    assert not counter_file.exists()


def test_worker_fails_stale_unconfigured_vision_image_and_keeps_text_order(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    service, vision_job_id, text_job_ids, counter_file = (
        _service_with_unconfigured_vision_before_text(tmp_path, monkeypatch)
    )
    (tmp_path / "reference.png").unlink()

    targeted = service.work(job_id=vision_job_id)

    assert targeted == {
        "status": "request_failed",
        "jobs": [
            {
                "job_id": vision_job_id,
                "status": "failed",
                "reason": "request_image_unavailable",
            }
        ],
    }
    assert service.provenance(vision_job_id)["attempts"] == []
    assert not counter_file.exists()

    result = service.work(limit=2)

    assert [job["job_id"] for job in result["jobs"]] == list(text_job_ids)
    assert all(service.provenance(job_id)["status"] == "succeeded" for job_id in text_job_ids)
    assert counter_file.read_text(encoding="utf-8") == "2"


def test_scene_planning_repair_context_configuration_failure_settles_without_dispatch(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    root = tmp_path / "scene-planning-repair-context-configuration"
    root.mkdir()
    token_count_calls: list[None] = []

    def count_tokens(*_args: object, **_kwargs: object) -> list[int]:
        token_count_calls.append(None)
        return [8]

    monkeypatch.setattr(
        inference_service_module, "count_scene_planning_token_batch", count_tokens
    )
    service, request, counter_file = _service(
        root,
        monkeypatch,
        InferenceKind.TEXT,
        "A deterministic synthetic planning request.",
        [
            {
                "status": "proposals",
                "message": "One synthetic proposal.",
                "proposals": [],
            }
        ],
        contract_id=SCENE_PLANNING_CONTRACT_ID,
    )
    planning_qualification = service.runtime_qualifications[InferenceKind.TEXT]
    monkeypatch.setattr(
        service,
        "_runtime_qualification_for",
        lambda *_args, **_kwargs: planning_qualification,
    )
    queued = service.enqueue(
        "scene-planning-repair-context-configuration",
        request,
        deadline_seconds=45,
        scene_planning_marker=make_scene_planning_marker(
            project_id="synthetic-project",
            character_id="synthetic-character",
            character_revision_id="synthetic-character-revision",
            character_revision_digest="a" * 64,
            mode="director",
            idempotency_key="scene-planning-repair-context-configuration",
            intent_sha256="b" * 64,
        ),
    )
    assert queued["status"] == "queued", queued
    job_id = str(queued["job_id"])

    original_repair_context = service._store.get_inference_repair_context
    repair_context_reads = 0

    def defer_repair_context(request_job_id: str):
        nonlocal repair_context_reads
        repair_context_reads += 1
        context = original_repair_context(request_job_id)
        return None if context is not None else context

    with monkeypatch.context() as stop_before_repair:
        stop_before_repair.setattr(
            service._store,
            "get_inference_repair_context",
            defer_repair_context,
        )
        service.work(job_id=job_id)

    assert repair_context_reads == 2
    first_attempt_provenance = service.provenance(job_id)
    assert first_attempt_provenance["execution"]["status"] == "queued"
    assert len(first_attempt_provenance["attempts"]) == 1
    assert first_attempt_provenance["attempts"][0]["result"]["validation"][
        "category"
    ] == "schema_rejection"
    repair_context = service._store.get_inference_repair_context(job_id)
    assert repair_context is not None
    assert repair_context.category == "schema_rejection"
    assert counter_file.read_text(encoding="utf-8") == "1"

    token_count_calls_before_restart = len(token_count_calls)
    changed_configuration = replace(
        service.configuration,
        context_tokens=8192,
        image_min_tokens=1024,
        image_max_tokens=4096,
        coordinate_convention="processed-image-pixels",
    )
    worker = InferenceService(
        database_path=service.database_path,
        output_directory=service.output_directory,
        configuration=changed_configuration,
        runtime_qualification=service.runtime_qualifications,
        candidate_declaration_path=service.candidate_declaration_path,
        admission_profile=service.admission_profile,
        workload_demand=service.workload_demands,
    )
    repair_result = worker.work(job_id=job_id)

    assert repair_result["status"] == "complete"
    assert repair_result["jobs"] == [
        {
            "job_id": job_id,
            "status": "failed",
            "reason": "scene_planning_repair_context_configuration_invalid",
            "failure_scope": "request",
        }
    ]
    assert len(token_count_calls) == token_count_calls_before_restart
    assert counter_file.read_text(encoding="utf-8") == "1"
    failed_provenance = worker.provenance(job_id)
    assert failed_provenance["status"] == "failed"
    assert len(failed_provenance["attempts"]) == 1
    assert failed_provenance["admission"]["decision"] == "released"


def _scene_planning_refinement_marker(
    idempotency_key: str,
    *,
    allowed_fields: tuple[str, ...] = (),
    proposal_source_operation_key: str | None = "source-planning-turn",
) -> dict[str, object]:
    return make_scene_planning_marker(
        project_id="synthetic-project",
        character_id="synthetic-character",
        character_revision_id="synthetic-character-revision",
        character_revision_digest="a" * 64,
        mode="assisted",
        idempotency_key=idempotency_key,
        intent_sha256="b" * 64,
        proposal_source_operation_key=proposal_source_operation_key,
        proposal_index=0 if proposal_source_operation_key is not None else None,
        allowed_fields=allowed_fields,
    )


def test_planning_trim_batches_share_one_deadline(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    service, _, counter_file = _service(
        tmp_path, monkeypatch, InferenceKind.TEXT, "Synthetic planning request.",
        [], contract_id=SCENE_PLANNING_CONTRACT_ID,
    )
    ticks = [20.0]
    monkeypatch.setattr(inference_service_module, "monotonic", lambda: ticks[0])
    calls = []

    def count(configuration, prompts, *, deadline):
        calls.append((len(prompts), deadline))
        ticks[0] += 2
        return (5000,) * len(prompts)

    monkeypatch.setattr(inference_service_module, "count_scene_planning_token_batch", count)
    with pytest.raises(ScenePlanningContextOverflow):
        service.build_scene_planning_prompt(
            mode="director",
            character_context={},
            original_brief="Synthetic brief",
            turns=tuple(
                {"role": role, "content": f"{role}-{i}"}
                for i in range(10) for role in ("assistant", "creator")
            ),
            active_proposal=None,
            creator_edits={},
            proposal_source_operation_key=None,
            proposal_index=None,
            allowed_fields=(),
            timeout_seconds=5,
        )
    assert calls == [(8, 25), (2, 25)]
    assert not counter_file.exists()


@pytest.mark.parametrize("elapsed, expire_in_verification", [(0.9, False), (1.0, False), (0.9, True)])
def test_scene_planning_enqueue_counts_against_original_deadline(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, elapsed: float, expire_in_verification: bool
) -> None:
    key = "planning-enqueue-deadline"
    service, request, counter_file = _service(
        tmp_path, monkeypatch, InferenceKind.TEXT, "Synthetic planning request.", [],
        contract_id=SCENE_PLANNING_CONTRACT_ID,
    )
    qualification = service.runtime_qualifications[InferenceKind.TEXT]
    monkeypatch.setattr(service, "_runtime_qualification_for", lambda *_args, **_kw: qualification)
    start = inference_service_module._utc_now().replace(microsecond=0)
    ticks = [100.0]
    monkeypatch.setattr(inference_service_module, "monotonic", lambda: ticks[0])
    monkeypatch.setattr(llama_cpp_module, "monotonic", lambda: ticks[0])
    monkeypatch.setattr(
        inference_service_module, "_utc_now",
        lambda: start + timedelta(seconds=ticks[0] - 100),
    )
    budgets = []
    prepare = inference_service_module.prepare_invocation

    def count(*args, **kwargs):
        budgets.append(kwargs.get("deadline"))
        ticks[0] += elapsed
        return (8,)

    def prepare_with_budget(*args, **kwargs):
        budgets.append(kwargs.get("verification_deadline"))
        if expire_in_verification:
            ticks[0] = 101
            raise TimeoutError("synthetic verification timeout")
        return prepare(*args, **kwargs)

    monkeypatch.setattr(inference_service_module, "count_scene_planning_token_batch", count)
    monkeypatch.setattr(inference_service_module, "prepare_invocation", prepare_with_budget)
    result = service.enqueue(
        key, request, deadline_seconds=1,
        scene_planning_marker=_scene_planning_refinement_marker(key, allowed_fields=("camera",)),
    )
    with sqlite3.connect(service.database_path) as connection:
        rows = connection.execute("SELECT deadline_at FROM inference_requests").fetchall()
    if elapsed == 1 or expire_in_verification:
        assert result == {"status": "preflight_blocked", "reason": "request_deadline_expired"}
        assert rows == []
        assert budgets == ([101, 101] if expire_in_verification else [101])
    else:
        assert result["status"] == "queued"
        assert rows == [(inference_service_module._timestamp(start + timedelta(seconds=1)),)]
        assert budgets == [101, 101]
    assert not counter_file.exists()


@pytest.mark.parametrize("stage", ["admission", "worker", "launch"])
def test_planning_qualification_hashes_stop_at_original_expiry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, stage: str
) -> None:
    key = "planning-qualification-budget"
    service, request, counter_file = _service(
        tmp_path, monkeypatch, InferenceKind.TEXT, "A planning fixture.", [],
        contract_id=SCENE_PLANNING_CONTRACT_ID,
    )
    qualification = service.runtime_qualifications[InferenceKind.TEXT]
    monkeypatch.setattr(service, "_runtime_qualification_for", lambda *_args, **_kw: qualification)
    start = inference_service_module._utc_now().replace(microsecond=0)
    ticks = [100.0]
    monkeypatch.setattr(inference_service_module, "monotonic", lambda: ticks[0])
    monkeypatch.setattr(llama_cpp_module, "monotonic", lambda: ticks[0])
    monkeypatch.setattr(
        inference_service_module, "_utc_now",
        lambda: start + timedelta(seconds=ticks[0] - 100),
    )
    monkeypatch.setattr(
        inference_service_module, "count_scene_planning_token_batch", lambda *a, **kw: (8,)
    )
    hash_file = llama_cpp_module._sha256_file
    executable_deadlines = []
    target = {"admission": 1, "worker": 2, "launch": 3}[stage]

    def expire_at_executable(path, *, deadline=None):
        if path == qualification.build.executable_path:
            executable_deadlines.append(deadline)
            if len(executable_deadlines) == target:
                ticks[0] = 145
        return hash_file(path, deadline=deadline)

    monkeypatch.setattr(llama_cpp_module, "_sha256_file", expire_at_executable)
    queued = service.enqueue(
        key, request, deadline_seconds=45,
        scene_planning_marker=_scene_planning_refinement_marker(key, allowed_fields=("camera",)),
    )
    if stage == "admission":
        assert queued == {"status": "preflight_blocked", "reason": "request_deadline_expired"}
        assert service.scene_planning_operation(key) is None
    else:
        ticks[0] += 44
        job_id = str(queued["job_id"])
        service.work(job_id=job_id)
        provenance = service.provenance(job_id)
        assert provenance["admission"]["decision"] == "released"
        if stage == "worker":
            assert provenance["attempts"] == []
        else:
            assert provenance["attempts"][0]["result"]["validation"]["category"] == "timeout"
    assert executable_deadlines == [145] * target
    assert not counter_file.exists()


@pytest.mark.parametrize("repair", [False, True])
def test_planning_worker_counts_with_remaining_deadline(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, repair: bool
) -> None:
    key = "planning-remaining-budget"
    service, request, counter_file = _service(
        tmp_path, monkeypatch, InferenceKind.TEXT, "Synthetic planning request.",
        [{"status": "proposals", "message": "Invalid", "proposals": []}],
        contract_id=SCENE_PLANNING_CONTRACT_ID,
    )
    qualification = service.runtime_qualifications[InferenceKind.TEXT]
    monkeypatch.setattr(service, "_runtime_qualification_for", lambda *_args, **_kw: qualification)
    clock = [inference_service_module._utc_now().replace(microsecond=0)]
    monkeypatch.setattr(inference_service_module, "_utc_now", lambda: clock[0])
    ticks = [100.0]
    monkeypatch.setattr(inference_service_module, "monotonic", lambda: ticks[0])
    monkeypatch.setattr(llama_cpp_module, "monotonic", lambda: ticks[0])
    deadlines = []

    def count(*args, timeout_seconds=None, deadline=None):
        assert timeout_seconds is None
        if deadline == 145:
            return (8,)
        deadlines.append(deadline)
        if not repair or len(deadlines) == 2:
            ticks[0] += 1
            clock[0] += timedelta(seconds=1)
            raise TimeoutError("synthetic deadline")
        return (8,)

    monkeypatch.setattr(inference_service_module, "count_scene_planning_token_batch", count)
    queued = service.enqueue(
        key, request, deadline_seconds=45,
        scene_planning_marker=_scene_planning_refinement_marker(key, allowed_fields=("camera",)),
    )
    clock[0] += timedelta(seconds=44)
    job_id = str(queued["job_id"])
    service.work(job_id=job_id)
    assert deadlines == ([101, 101] if repair else [101])
    provenance = service.provenance(job_id)
    assert provenance["status"] == "failed"
    assert provenance["admission"]["decision"] == "released"
    assert len(provenance["attempts"]) == int(repair)
    if repair:
        assert counter_file.read_text(encoding="utf-8") == "1"
    else:
        assert not counter_file.exists()


def test_planning_repair_expiring_after_preflight_settles_immediately(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    key = "repair-deadline"
    service, request, counter_file = _service(
        tmp_path, monkeypatch, InferenceKind.TEXT, "Synthetic planning request.",
        [{"status": "proposals", "message": "Invalid", "proposals": []}],
        contract_id=SCENE_PLANNING_CONTRACT_ID,
    )
    monkeypatch.setattr(
        inference_service_module, "count_scene_planning_token_batch", lambda *a, **kw: (8,)
    )
    qualification = service.runtime_qualifications[InferenceKind.TEXT]
    monkeypatch.setattr(service, "_runtime_qualification_for", lambda *a, **kw: qualification)
    clock = [inference_service_module._utc_now().replace(microsecond=0)]
    monkeypatch.setattr(inference_service_module, "_utc_now", lambda: clock[0])
    queued = service.enqueue(
        key, request, deadline_seconds=45,
        scene_planning_marker=_scene_planning_refinement_marker(key, allowed_fields=("camera",)),
    )
    job_id = str(queued["job_id"])
    preflight = service._preflight

    def expire_after_repair_preflight(*args, **kwargs):
        prepared = preflight(*args, **kwargs)
        if kwargs["repair"] is not None:
            timestamp = inference_service_module._timestamp(clock[0])
            assert not service._store.fail_queued_inference_request(
                job_id, timestamp, "request_deadline_expired"
            )
            assert not service._store.fail_queued_inference_request(
                job_id, timestamp, "scene_planning_context_exceeded"
            )
            clock[0] += timedelta(seconds=45)
        return prepared

    monkeypatch.setattr(service, "_preflight", expire_after_repair_preflight)
    report = service.work(job_id=job_id)
    assert report["status"] == "request_failed", report
    assert report["jobs"][0]["reason"] == "request_deadline_expired"
    provenance = service.provenance(job_id)
    assert provenance["status"] == "failed"
    assert provenance["admission"]["decision"] == "released"
    assert len(provenance["attempts"]) == 1
    assert counter_file.read_text(encoding="utf-8") == "1"


def test_planning_receipt_keeps_status_and_response_in_one_snapshot(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from media_generation.service import Project
    from test_scene_store import CREATED_AT, PROJECT_ID, _character

    response = {"status": "refused", "reason": "Please revise the brief."}
    service, request, counter = _service(
        tmp_path, monkeypatch, InferenceKind.TEXT, "A synthetic scene.", [response],
        contract_id=SCENE_PLANNING_CONTRACT_ID,
    )
    monkeypatch.setattr(
        inference_service_module, "count_scene_planning_token_batch", lambda *a, **kw: (8,)
    )
    qualification = service.runtime_qualifications[InferenceKind.TEXT]
    monkeypatch.setattr(service, "_runtime_qualification_for", lambda *a, **kw: qualification)
    store = service._store
    store.create_project(Project(PROJECT_ID, "Project A", CREATED_AT))
    revision = _character(store, tmp_path)
    key = "snapshot-planning"
    marker = make_scene_planning_marker(
        project_id=PROJECT_ID,
        character_id=revision.character_id,
        character_revision_id=revision.revision_id,
        character_revision_digest=revision.snapshot_digest,
        mode="assisted",
        idempotency_key=key,
        intent_sha256="b" * 64,
    )
    queued = service.enqueue(key, request, scene_planning_marker=marker)
    assert queued["status"] == "queued"
    lookup = store.get_scene_planning_operation

    def finish_after_lookup(operation_key):
        operation = lookup(operation_key)
        # Settle immediately after the Store has read the queued status.
        service.work(job_id=str(queued["job_id"]))
        return operation

    with monkeypatch.context() as patch:
        patch.setattr(store, "get_scene_planning_operation", finish_after_lookup)
        before = service.scene_planning_operation(key)
    after = service.scene_planning_operation(key)
    assert after is not None and after["status"] == "succeeded"
    assert after["response"] == response
    assert before is not None and before["status"] == "queued"
    assert before["response"] is None
    assert counter.read_text(encoding="utf-8") == "1"


def test_scene_planning_refinement_with_allowed_camera_field_succeeds(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    operation_key = "scene-planning-camera-refinement"
    monkeypatch.setattr(
        inference_service_module,
        "count_scene_planning_token_batch",
        lambda *_args, **_kwargs: [8],
    )
    service, request, counter_file = _service(
        tmp_path,
        monkeypatch,
        InferenceKind.TEXT,
        "A deterministic synthetic planning refinement request.",
        [
            {
                "status": "refinement",
                "message": "A synthetic camera adjustment.",
                "changes": {"camera": "slow dolly toward the fern"},
            }
        ],
        contract_id=SCENE_PLANNING_CONTRACT_ID,
    )
    planning_qualification = service.runtime_qualifications[InferenceKind.TEXT]
    monkeypatch.setattr(
        service,
        "_runtime_qualification_for",
        lambda *_args, **_kwargs: planning_qualification,
    )
    queued = service.enqueue(
        operation_key,
        request,
        scene_planning_marker=_scene_planning_refinement_marker(
            operation_key,
            allowed_fields=("camera",),
        ),
    )
    assert queued["status"] == "queued", queued

    report = service.work(job_id=str(queued["job_id"]))

    assert report["status"] == "complete"
    assert report["jobs"][0]["outcome"] == "succeeded"
    provenance = service.provenance(str(queued["job_id"]))
    assert provenance["status"] == "succeeded"
    internal = service._store.get_inference_provenance(str(queued["job_id"]))
    attempt_result = internal["attempts"][0]["result"]
    assert attempt_result["validation"]["category"] == "valid_output"
    assert attempt_result["value"]["changes"] == {
        "camera": "slow dolly toward the fern"
    }
    assert counter_file.read_text(encoding="utf-8") == "1"


def test_scene_planning_refinement_outside_submitted_fields_fails_before_success(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    operation_key = "scene-planning-rejected-refinement"
    monkeypatch.setattr(
        inference_service_module,
        "count_scene_planning_token_batch",
        lambda *_args, **_kwargs: [8],
    )
    invalid_values = (
        "unsubmitted mood from initial response",
        "unsubmitted lighting from repair response",
    )
    service, request, counter_file = _service(
        tmp_path,
        monkeypatch,
        InferenceKind.TEXT,
        "A deterministic synthetic planning refinement request.",
        [
            {
                "status": "refinement",
                "message": "Synthetic response with a disallowed field.",
                "changes": {"mood": invalid_values[0]},
            },
            {
                "status": "refinement",
                "message": "Synthetic repair with a disallowed field.",
                "changes": {"lighting": invalid_values[1]},
            },
        ],
        contract_id=SCENE_PLANNING_CONTRACT_ID,
    )
    planning_qualification = service.runtime_qualifications[InferenceKind.TEXT]
    monkeypatch.setattr(
        service,
        "_runtime_qualification_for",
        lambda *_args, **_kwargs: planning_qualification,
    )
    queued = service.enqueue(
        operation_key,
        request,
        scene_planning_marker=_scene_planning_refinement_marker(
            operation_key,
            allowed_fields=("camera",),
        ),
    )
    assert queued["status"] == "queued", queued

    report = service.work(job_id=str(queued["job_id"]))

    assert report["status"] == "complete"
    assert report["jobs"][0]["outcome"] == "repair_exhausted"
    provenance = service.provenance(str(queued["job_id"]))
    assert provenance["status"] == "failed"
    internal = service._store.get_inference_provenance(str(queued["job_id"]))
    attempts = internal["attempts"]
    assert len(attempts) == 2
    assert all(
        attempt["result"]["validation"]["category"] == "semantic_rejection"
        for attempt in attempts
    )
    assert all(attempt["result"].get("value") is None for attempt in attempts)
    diagnostics = json.dumps(
        [attempt["result"] for attempt in attempts],
        sort_keys=True,
    )
    assert all(value not in diagnostics for value in invalid_values)
    assert counter_file.read_text(encoding="utf-8") == "2"


def test_scene_planning_refinement_without_submitted_target_fails_closed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    operation_key = "scene-planning-untargeted-refinement"
    monkeypatch.setattr(
        inference_service_module,
        "count_scene_planning_token_batch",
        lambda *_args, **_kwargs: [8],
    )
    service, request, counter_file = _service(
        tmp_path,
        monkeypatch,
        InferenceKind.TEXT,
        "A deterministic synthetic planning request without a refinement target.",
        [
            {
                "status": "refinement",
                "message": "A synthetic untargeted refinement.",
                "changes": {"camera": "slow dolly toward the fern"},
            },
            {
                "status": "refinement",
                "message": "A synthetic untargeted repair.",
                "changes": {"camera": "slow dolly toward the fern"},
            },
        ],
        contract_id=SCENE_PLANNING_CONTRACT_ID,
    )
    planning_qualification = service.runtime_qualifications[InferenceKind.TEXT]
    monkeypatch.setattr(
        service,
        "_runtime_qualification_for",
        lambda *_args, **_kwargs: planning_qualification,
    )
    queued = service.enqueue(
        operation_key,
        request,
        scene_planning_marker=_scene_planning_refinement_marker(
            operation_key,
            proposal_source_operation_key=None,
        ),
    )
    assert queued["status"] == "queued", queued

    report = service.work(job_id=str(queued["job_id"]))

    assert report["status"] == "complete"
    assert report["jobs"][0]["outcome"] == "repair_exhausted"
    provenance = service.provenance(str(queued["job_id"]))
    assert provenance["status"] == "failed"
    internal = service._store.get_inference_provenance(str(queued["job_id"]))
    assert len(internal["attempts"]) == 2
    assert all(
        attempt["result"]["validation"]["category"] == "semantic_rejection"
        for attempt in internal["attempts"]
    )
    assert all(
        attempt["result"].get("value") is None for attempt in internal["attempts"]
    )
    assert counter_file.read_text(encoding="utf-8") == "2"


def test_expired_queued_inference_releases_admission_without_attempt(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    service, request, counter_file = _service(
        tmp_path,
        monkeypatch,
        InferenceKind.TEXT,
        "A short source.",
        [{"status": "ok", "answer": "short", "evidence_spans": ["short"]}],
    )
    clock = [inference_service_module._utc_now()]
    monkeypatch.setattr(inference_service_module, "_utc_now", lambda: clock[0])

    queued = service.enqueue(
        "expired-inference-before-dispatch", request, deadline_seconds=5
    )
    assert queued["status"] == "queued"
    clock[0] += timedelta(seconds=6)

    report = service.work()

    assert report == {"status": "idle", "jobs": []}
    provenance = service._store.get_inference_provenance(queued["job_id"])
    assert provenance["status"] == "failed"
    assert provenance["admission"]["decision"] == "released"
    assert provenance["attempts"] == []
    assert service._store.resource_snapshot()["state"] == "available"
    assert not counter_file.exists()


def test_reenqueuing_inference_reports_persisted_admission_decision(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    service, request, _ = _service(
        tmp_path,
        monkeypatch,
        InferenceKind.TEXT,
        "A short source.",
        [{"status": "ok", "answer": "short", "evidence_spans": ["short"]}],
    )
    original_admission_for = service._admission_for
    admission_calls = 0

    def block_on_retry(
        kind: InferenceKind,
        privacy: PrivacyComplianceResult,
        **options: object,
    ) -> PendingAdmission:
        nonlocal admission_calls
        pending = original_admission_for(kind, privacy, **options)
        admission_calls += 1
        if admission_calls == 2:
            return replace(pending, decision="blocked", reason="capacity_changed")
        return pending

    monkeypatch.setattr(service, "_admission_for", block_on_retry)
    first = service.enqueue("persisted-admission-status", request)
    assert first["status"] == "queued"

    repeated = service.enqueue("persisted-admission-status", request)

    assert repeated["job_id"] == first["job_id"]
    assert repeated["created"] is False
    assert repeated["status"] == "queued"


def test_fresh_character_analysis_runs_and_aggregates_multiple_references(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    references: list[dict[str, object]] = []
    for artifact_id, color in (("reference-a", "blue"), ("reference-b", "gold")):
        image_path = tmp_path / f"{artifact_id}.png"
        with Image.new("RGB", (4, 3), color=color) as image:
            image.save(image_path, format="PNG")
        image_path = image_path.resolve()
        references.append(
            {
                "artifact_id": artifact_id,
                "content_sha256": hashlib.sha256(image_path.read_bytes()).hexdigest(),
                "image_path": image_path,
            }
        )

    response_a = {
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
    response_b = {
        "status": "ok",
        "traits": [
            {
                "key": "Eye color",
                "value": "hazel",
                "observation": "A hazel ring is visible around the pupil.",
                "uncertainty_note": "Resolution limits the color detail.",
            }
        ],
    }
    service, _, counter_file = _service(
        tmp_path,
        monkeypatch,
        InferenceKind.VISION,
        "Describe visible character traits in this reference image.",
        [response_a, response_b],
        image_path=Path(references[0]["image_path"]),
        contract_id=CHARACTER_ANALYSIS_CONTRACT_ID,
    )

    assert service._store.list_character_analysis_session_requests(
        "fresh-session", "fresh-project"
    ) == []
    started = service.start_character_analysis(
        "fresh-multi-reference-operation",
        session_id="fresh-session",
        project_id="fresh-project",
        character_id=None,
        expected_current_revision_id=None,
        references=references,
    )
    assert started["status"] == "queued"
    assert len(started["new_job_ids"]) == 2
    stored = service._store.list_character_analysis_session_requests(
        "fresh-session", "fresh-project"
    )
    assert len(stored) == 2
    assert all(record["max_attempts"] == 1 for record in stored)

    worked = service.work(limit=2)

    assert worked["status"] == "complete"
    assert counter_file.read_text(encoding="utf-8") == "2"
    assert all(len(service.provenance(str(record["job_id"]))["attempts"]) == 1 for record in stored)
    context = service.character_analysis_context(
        Path(references[0]["image_path"]), str(references[0]["content_sha256"])
    )
    session = service.character_analysis_session(
        "fresh-session",
        "fresh-project",
        str(context["configuration_sha256"]),
        operation_key="fresh-multi-reference-operation",
        current_references={
            str(item["artifact_id"]): str(item["content_sha256"])
            for item in references
        },
    )

    assert session["status"] == "complete"
    assert [item["status"] for item in session["references"]] == [
        "succeeded",
        "succeeded",
    ]
    assert len(session["suggestions"]) == 1
    suggestion = session["suggestions"][0]
    assert suggestion["conflict"] is True
    assert [item["value"] for item in suggestion["alternatives"]] == [
        "amber",
        "hazel",
    ]
    observation_ids = {
        observation["reference_id"]
        for alternative in suggestion["alternatives"]
        for observation in alternative["observations"]
    }
    assert observation_ids == {"reference-a", "reference-b"}

    evaluate_privacy = service._privacy_result
    monkeypatch.setattr(
        service,
        "_privacy_result",
        lambda prepared: replace(
            evaluate_privacy(prepared), status=PrivacyComplianceStatus.FAIL
        ),
    )
    blocked_context = service.character_analysis_context(
        Path(references[0]["image_path"]), str(references[0]["content_sha256"])
    )
    assert blocked_context["admission_ready"] is False


def test_character_analysis_requires_its_own_response_contract_qualification(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    image_path = tmp_path / "legacy-vision-reference.png"
    with Image.new("RGB", (4, 3), color="blue") as image:
        image.save(image_path, format="PNG")
    digest = hashlib.sha256(image_path.read_bytes()).hexdigest()
    service, _, _ = _service(
        tmp_path,
        monkeypatch,
        InferenceKind.VISION,
        "Describe visible character traits in this reference image.",
        [{"status": "ok", "traits": []}],
        image_path=image_path,
        contract_id=CHARACTER_ANALYSIS_CONTRACT_ID,
        qwen_vision=True,
    )
    legacy_request = LlamaCppRequest(
        InferenceKind.VISION,
        "Describe visible character traits in this reference image.",
        image_path,
    )
    with private_workspace(service.output_directory) as workspace:
        legacy_prepared = prepare_invocation(
            service.configuration, legacy_request, workspace=workspace
        )
    service.runtime_qualifications[InferenceKind.VISION] = _qualification(
        service.configuration, legacy_prepared
    )

    with pytest.raises(
        inference_service_module._PreflightBlocked,
        match="runtime_qualification_mismatch",
    ):
        service.character_analysis_context(image_path, digest)

    character_request = LlamaCppRequest(
        InferenceKind.VISION,
        "Describe visible character traits in this reference image.",
        image_path,
        contract_id=CHARACTER_ANALYSIS_CONTRACT_ID,
    )
    with private_workspace(service.output_directory) as workspace:
        character_prepared = prepare_invocation(
            service.configuration, character_request, workspace=workspace
        )
    service.runtime_qualifications[InferenceKind.VISION] = _qualification(
        service.configuration,
        character_prepared,
        contract_id=CHARACTER_ANALYSIS_CONTRACT_ID,
    )
    assert service.character_analysis_context(image_path, digest)["admission_ready"]


def test_queued_character_analysis_blocks_when_configuration_changes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    image_path = tmp_path / "configuration-drift-reference.png"
    with Image.new("RGB", (4, 3), color="gold") as image:
        image.save(image_path, format="PNG")
    digest = hashlib.sha256(image_path.read_bytes()).hexdigest()
    service, _, counter_file = _service(
        tmp_path,
        monkeypatch,
        InferenceKind.VISION,
        "Describe visible character traits in this reference image.",
        [{"status": "ok", "traits": []}],
        image_path=image_path,
        contract_id=CHARACTER_ANALYSIS_CONTRACT_ID,
    )

    started = service.start_character_analysis(
        "configuration-drift-operation",
        session_id="configuration-drift-session",
        project_id="configuration-drift-project",
        character_id=None,
        expected_current_revision_id=None,
        references=[
            {
                "artifact_id": "configuration-drift-reference",
                "content_sha256": digest,
                "image_path": image_path.resolve(),
            }
        ],
    )
    assert started["status"] == "queued"
    job_id = str(started["new_job_ids"][0])
    service.configuration = replace(
        service.configuration, max_tokens=service.configuration.max_tokens + 1
    )

    result = service.work(job_id=job_id)

    assert result["status"] == "request_failed"
    assert result["jobs"][0]["reason"] == "character_analysis_configuration_changed"
    assert service._store.get_inference_provenance(job_id)["status"] == "failed"
    assert not counter_file.exists()
    assert service._store.resource_snapshot()["state"] == "available"


def test_invalid_character_analysis_output_uses_one_attempt(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    image_path = tmp_path / "invalid-reference.png"
    with Image.new("RGB", (4, 3), color="blue") as image:
        image.save(image_path, format="PNG")
    digest = hashlib.sha256(image_path.read_bytes()).hexdigest()
    invalid_response = {
        "status": "ok",
        "traits": [
            {
                "key": "Eye color",
                "value": "amber",
                "observation": "",
                "uncertainty_note": "",
            }
        ],
    }
    service, _, counter_file = _service(
        tmp_path,
        monkeypatch,
        InferenceKind.VISION,
        "Describe visible character traits in this reference image.",
        [invalid_response],
        image_path=image_path,
        contract_id=CHARACTER_ANALYSIS_CONTRACT_ID,
    )
    started = service.start_character_analysis(
        "invalid-character-analysis-operation",
        session_id="invalid-session",
        project_id="invalid-project",
        character_id=None,
        expected_current_revision_id=None,
        references=[
            {
                "artifact_id": "invalid-reference",
                "content_sha256": digest,
                "image_path": image_path,
            }
        ],
    )
    assert started["status"] == "queued"
    job_id = str(started["job_ids"][0])

    service.work(job_id=job_id)

    provenance = service.provenance(job_id)
    assert len(provenance["attempts"]) == 1
    assert provenance["attempts"][0]["result"]["outcome"] == "invalid_output"
    assert counter_file.read_text(encoding="utf-8") == "1"
