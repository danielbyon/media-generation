"""Synthetic contracts for the pinned SD-C++ Metal path."""

from __future__ import annotations

import json
import hashlib
from dataclasses import replace
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace

import pytest

from media_generation import backend_provenance, darwin, engine
from media_generation.errors import BackendEvidenceError, BackendPreparationError, GenerationError
from media_generation.privacy import invocation_privacy_settings
from media_generation.supervisor import CapturedStreams, ProcessObservation, ProcessSupervisor
from test_backend_evidence import _observed
from test_engine_adapter import _adapter, _plan, _reference, _supervisor
from test_t08_support import build_bundle, default_recipe_document

_DARWIN_RUNTIME = {
    "platform": "darwin",
    "machine": "arm64",
    "os_build": "25A354",
    "gpu_name": "Apple M5 Max",
    "host_sha256": "1" * 64,
    "boot_session_sha256": "2" * 64,
}
_SANITIZED_METAL_DIAGNOSTIC_LINES = (
    b"[V] qwen_image compute buffer size: 639.01 MB(VRAM) on MTL0 "
    b"(peak across 1 segment) --- execution_engine.cpp:795\n"
    b"[I] sampling completed, taking 178.37s --- sampling.cpp:99\n"
)


def _recipe():
    recipe = default_recipe_document(sampling={"steps": 20})
    recipe["limits"]["max_references"] = 1
    recipe["operations"]["generate"]["model_args"] = ["qwen_image_zero_cond_t=true"]
    return recipe


@pytest.mark.parametrize(
    ("role", "cli_contract", "zero_conditioning"),
    [
        ("reference", "model-args/v1", ["--model-args", "qwen_image_zero_cond_t=true"]),
        ("source", "bare-flag/v1", ["--qwen-image-zero-cond-t"]),
    ],
)
def test_pinned_metal_candidate_resolves_exact_local_invocation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    role: str,
    cli_contract: str,
    zero_conditioning: list[str],
) -> None:
    bundle = build_bundle(
        tmp_path, backend="metal", recipe_document=_recipe(), cli_contract=cli_contract
    )
    adapter = _adapter(bundle, tmp_path / "output")
    assert adapter.is_metal
    monkeypatch.setattr(darwin, "runtime_identity", lambda: dict(_DARWIN_RUNTIME))
    monkeypatch.setenv("ROCM_PATH", "/opt/rocm")
    monkeypatch.setenv("DYLD_LIBRARY_PATH", "/untrusted")
    reference = _reference(tmp_path, "conditioning.png", role)
    override = "  exact Metal override  "
    resolved = adapter.resolve_execution(
        _plan(
            resolved_prompt=override,
            width=512,
            height=512,
            references=(reference,),
        )
    )
    try:
        assert "ROCM_PATH" not in resolved.environment
        assert "DYLD_LIBRARY_PATH" not in resolved.environment
        argv = list(resolved.argv)
        assert argv[argv.index("-p") + 1] == override
        assert resolved.resolved_record["prompt"] == override
        assert argv[1:8] == [
            "--backend", "metal", "--params-backend", "metal", "--auto-fit", "off", "--verbose"
        ]
        assert argv[-2 - len(zero_conditioning) : -2] == zero_conditioning
        assert argv[argv.index("-r") + 1] == str(reference.path)
        assert resolved.resolved_record["schema_version"] == 5
        assert resolved.resolved_record["runtime"] == _DARWIN_RUNTIME
        assert adapter.configuration["metal_envelope"]["minimum_memory_bytes"] == 112 * 1024**3
        assert set(resolved.resolved_record["privacy"].values()) == {False}
        backend_provenance.validate_resolved_record(resolved.resolved_record)

        for change in (
            {"runtime": dict(_DARWIN_RUNTIME, boot_session_sha256="boot-identifier")},
            {"runtime": dict(_DARWIN_RUNTIME, machine="x86_64")},
            {"runtime": dict(_DARWIN_RUNTIME, gpu_name="fallback accelerator")},
            {"runtime": dict(_DARWIN_RUNTIME, os_build="macOS v26")},
            {"seed": 2**32, "argv": [str(2**32) if token == "7" else token for token in argv]},
            {"runtime": dict(_DARWIN_RUNTIME, rocm_path="/opt/rocm")},
            {"argv": [token if token != "off" else "on" for token in argv]},
            {"argv": [token if token != "20" else "21" for token in argv]},
            {"width": 1024},
        ):
            with pytest.raises(BackendEvidenceError):
                backend_provenance.validate_resolved_record(dict(resolved.resolved_record, **change))
    finally:
        adapter.cleanup_execution(resolved)


def test_reviewed_scene_prompt_is_the_exact_synthetic_metal_prompt_argument(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    bundle = build_bundle(
        tmp_path, backend="metal", recipe_document=_recipe()
    )
    adapter = _adapter(bundle, tmp_path / "output")
    monkeypatch.setattr(darwin, "runtime_identity", lambda: dict(_DARWIN_RUNTIME))
    prompt = "Character: species - fox; Activity: walking; Location: Station"
    reference = _reference(tmp_path, "reviewed-scene.png")

    resolved = adapter.resolve_execution(
        _plan(
            resolved_prompt=prompt,
            width=512,
            height=512,
            references=(reference,),
        )
    )
    try:
        argv = list(resolved.argv)
        assert argv[argv.index("-p") + 1] == prompt
        assert resolved.resolved_record["prompt"] == prompt
    finally:
        adapter.cleanup_execution(resolved)


@pytest.mark.parametrize(
    "update",
    [
        {"prompt": "a\tb"},
        {"prompt": "a<b"},
        {"prompt": "a>b"},
        {"prompt": "café"},
        {"prompt": "a" * 513},
        {"width": 513},
        {"reference_roles": ()},
        {"reference_roles": ("reference", "source")},
        {"reference_roles": ("unsupported",)},
    ],
)
def test_metal_input_envelope_rejects_unsupported_values(update: dict[str, object]) -> None:
    values = {"prompt": "printable prompt", "width": 512, "height": 512, "reference_roles": ("source",)}
    with pytest.raises(BackendPreparationError) as error:
        engine.validate_metal_inputs(**(values | update))
    assert error.value.code == "operation_unsupported"


def test_metal_input_envelope_accepts_exact_ascii_byte_limit() -> None:
    engine.validate_metal_inputs(
        prompt="a" * 512, width=512, height=512, reference_roles=("reference",)
    )


def test_metal_input_envelope_scene_controls() -> None:
    for prompt in (
        "Character: Hair - Short curls",
        "Activity: Standing Location: Train station",
        "a" * 512,
    ):
        assert prompt.isascii() and prompt.isprintable() and prompt.strip()
        engine.validate_metal_inputs(
            prompt=prompt, width=512, height=512, reference_roles=("reference",)
        )

    for prompt in ("   ", "a" * 513):
        with pytest.raises(BackendPreparationError) as error:
            engine.validate_metal_inputs(
                prompt=prompt, width=512, height=512, reference_roles=("reference",)
            )
        assert error.value.code == "operation_unsupported"
        assert "printable ASCII" in str(error)


@pytest.mark.parametrize("operation", ["generate", "edit"])
def test_metal_candidate_requires_zero_conditioning_in_both_operations(
    tmp_path: Path, operation: str
) -> None:
    recipe = _recipe()
    recipe["operations"][operation]["model_args"] = []
    bundle = build_bundle(tmp_path, backend="metal", recipe_document=recipe)
    with pytest.raises(BackendPreparationError, match="qwen_image_zero_cond_t=true"):
        _adapter(bundle, tmp_path / "output")


def test_metal_candidate_rejects_sampling_outside_the_workload_envelope(tmp_path: Path) -> None:
    recipe = _recipe()
    recipe["operations"]["edit"]["sampling"]["cfg_scale"] = 1.0
    bundle = build_bundle(tmp_path, backend="metal", recipe_document=recipe)
    with pytest.raises(BackendPreparationError, match="sampling envelope"):
        _adapter(bundle, tmp_path / "output")


@pytest.mark.parametrize("verbose", ["--verbose", "-v"])
def test_only_metal_privacy_can_recognize_fixed_backend_options(verbose: str) -> None:
    args = ["/local/sd-cli", "--backend", "metal", "--params-backend", "metal", "--auto-fit", "off", verbose]
    assert set(invocation_privacy_settings(args, {}).values()) == {None}
    assert set(invocation_privacy_settings(args, {}, metal=True).values()) == {False}
    for changed in (args[:-1] + ["--verbose=1"], args + ["--backend", "metal"]):
        assert set(invocation_privacy_settings(changed, {}, metal=True).values()) == {None}
    assert set(invocation_privacy_settings(args[:2] + ["cpu"] + args[3:], {}, metal=True).values()) == {None}


def test_metal_observation_requires_closed_nullable_stop_reason() -> None:
    legacy = _observed("att_metal")
    backend_provenance.validate_observed_record(legacy)
    with pytest.raises(BackendEvidenceError):
        backend_provenance.validate_observed_record(dict(legacy, stop_reason=None))
    metal = dict(legacy, schema_version=3)
    with pytest.raises(BackendEvidenceError):
        backend_provenance.validate_observed_record(metal)
    for reason in (None, "canceled", "authority_lost", "deadline", "resource_pressure", "pressure_unavailable"):
        backend_provenance.validate_observed_record(dict(metal, stop_reason=reason))
    for reason in ("other", True, [], "host failure"):
        with pytest.raises(BackendEvidenceError):
            backend_provenance.validate_observed_record(dict(metal, stop_reason=reason))


def test_darwin_resource_observation_requires_complete_exit_bound_evidence() -> None:
    resource = {
        "method": "proc_pid_rusage-v4-lifetime-max-phys-footprint",
        "status": "complete",
        "lifetime_max_phys_footprint_bytes": 4096,
        "sample_count": 2,
        "exit_sample_attempted": True,
        "exit_sample_succeeded": True,
    }
    record = dict(
        _observed("att_darwin_resource"),
        schema_version=backend_provenance.DARWIN_PROCESS_RESOURCE_OBSERVED_RECORD_SCHEMA_VERSION,
        stop_reason=None,
        darwin_process_resource=resource,
    )
    backend_provenance.validate_observed_record(record)

    missing_resource = dict(record)
    del missing_resource["darwin_process_resource"]
    missing_stop_reason = dict(record)
    del missing_stop_reason["stop_reason"]
    wrong_version = dict(record, schema_version=backend_provenance.METAL_OBSERVED_RECORD_SCHEMA_VERSION)
    invalid_peak = dict(
        record,
        darwin_process_resource={**resource, "lifetime_max_phys_footprint_bytes": True},
    )
    peak_over_uint64 = dict(
        record,
        darwin_process_resource={
            **resource,
            "lifetime_max_phys_footprint_bytes": 1 << 64,
        },
    )
    invalid_exit = dict(
        record,
        darwin_process_resource={**resource, "exit_sample_succeeded": False},
    )
    unexpected_field = dict(
        record,
        darwin_process_resource={**resource, "process_tree_bytes": 4096},
    )
    for invalid in (
        missing_resource,
        missing_stop_reason,
        wrong_version,
        invalid_peak,
        peak_over_uint64,
        invalid_exit,
        unexpected_field,
    ):
        with pytest.raises(BackendEvidenceError):
            backend_provenance.validate_observed_record(invalid)


def test_metal_candidate_with_untrusted_recipe_cannot_resolve(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    root = tmp_path / "unpinned"
    bundle = build_bundle(root, backend="metal", recipe_document=_recipe())
    pins = bundle.trusted_evidence_path

    evidence = json.loads(pins.read_text())
    documents = evidence["records"]
    documents[:] = [entry for entry in documents if "claims" not in entry["expected"]]
    pins.write_text(json.dumps(evidence))
    adapter = _adapter(bundle, tmp_path / "output")
    monkeypatch.setattr(engine, "_capture_metal_runtime", lambda: dict(_DARWIN_RUNTIME))
    reference = _reference(tmp_path, "conditioning.png")
    with pytest.raises(BackendPreparationError) as error:
        adapter.resolve_execution(_plan(width=512, height=512, references=(reference,)))
    assert error.value.code == "bundle_unverified"


@pytest.mark.parametrize("seed", [-1, True, 2**32])
def test_nondeterministic_seed_cannot_resolve(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, seed: int,
) -> None:
    bundle = build_bundle(tmp_path, backend="metal", recipe_document=_recipe())
    adapter = _adapter(bundle, tmp_path / "output")
    monkeypatch.setattr(engine, "_capture_metal_runtime", lambda: dict(_DARWIN_RUNTIME))
    reference = _reference(tmp_path, "conditioning.png")
    with pytest.raises(BackendPreparationError, match="seed"):
        adapter.resolve_execution(_plan(width=512, height=512, references=(reference,), seed=seed))


@pytest.mark.parametrize(
    ("reason", "group_terminated", "error"),
    [
        ("deadline", True, "execution stopped"),
        (None, None, "group termination is unconfirmed"),
    ],
)
def test_metal_capture_never_stages_output_after_stop_or_unconfirmed_reap(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    reason: str | None,
    group_terminated: bool | None,
    error: str,
) -> None:
    bundle = build_bundle(tmp_path, backend="metal", recipe_document=_recipe())
    diagnostics: list[CapturedStreams] = []
    adapter = engine.StableDiffusionCppAdapter(
        candidate_path=bundle.declaration_path,
        output_directory=tmp_path / "output",
        trusted_evidence_path=bundle.trusted_evidence_path,
        metal_diagnostics=diagnostics.append,
    )
    monkeypatch.setattr(engine, "_capture_metal_runtime", lambda: dict(_DARWIN_RUNTIME))
    reference = _reference(tmp_path, "conditioning.png")
    plan = _plan(width=512, height=512, references=(reference,))
    prepared = adapter.resolve_execution(plan)

    legacy_observation = _observed(plan.attempt_id)
    facts = {
        key: value
        for key, value in legacy_observation.items()
        if key not in {"schema", "schema_version", "process_tree_containment", "direct_child_reaped"}
    }
    observation = replace(
        ProcessObservation(**facts), process_group_terminated=group_terminated, stop_reason=reason,
    )
    capture = CapturedStreams(observation, b"private placement diagnostics")
    monkeypatch.setattr(ProcessSupervisor, "run_capturing_streams", lambda *args, **kwargs: capture)
    monkeypatch.setattr(ProcessSupervisor, "stop_reason", property(lambda _: reason))
    staged = BytesIO(b"untouched")

    with pytest.raises(GenerationError, match=error):
        adapter.execute(plan, staged, supervisor=_supervisor(prepared))
    assert staged.getvalue() == b"untouched"
    assert diagnostics == [capture]
    assert "stdout_prefix" not in observation.to_mapping()
    assert not prepared.scratch_directory.exists()


def _captured_streams(attempt_id: str, stdout: bytes, *, observed_bytes: int | None = None) -> CapturedStreams:
    record = _observed(attempt_id)
    record.update(
        schema_version=3,
        stop_reason=None,
        stdout_bytes=len(stdout) if observed_bytes is None else observed_bytes,
        stderr_bytes=0,
        stdout_sha256=hashlib.sha256(stdout).hexdigest(),
        stderr_sha256=hashlib.sha256(b"").hexdigest(),
    )
    facts = {
        key: value
        for key, value in record.items()
        if key not in {"schema", "process_tree_containment", "direct_child_reaped"}
    }
    observation = ProcessObservation(**facts)
    return CapturedStreams(observation, stdout, b"")


def test_metal_capture_does_not_treat_initialization_or_pipeline_creation_as_compute() -> None:
    capture = _captured_streams(
        "att_pipeline",
        b"ggml_metal_init: Apple M5 Max\nBF16 Metal matmul pipeline compilation complete\n",
    )

    evidence = engine._parse_metal_diagnostic_capture(capture)

    assert evidence["attempt_id"] == "att_pipeline"
    assert evidence["capture_complete"] is True
    assert evidence["metal_initialization_seen"] is True
    assert evidence["metal_pipeline_creation_seen"] is True
    assert evidence["operation_compute_marker_seen"] is False
    assert evidence["principal_compute_evidence"] is False
    assert evidence["classification"] == "no_principal_compute_evidence"
    recorded = replace(capture.observation, metal_diagnostics=evidence).to_mapping()
    backend_provenance.validate_observed_record(recorded)
    assert "Apple M5 Max" not in str(recorded)

    mismatched = dict(recorded)
    mismatched["metal_diagnostics"] = dict(evidence, attempt_id="att_other")
    with pytest.raises(BackendEvidenceError, match="different attempt"):
        backend_provenance.validate_observed_record(mismatched)


def test_metal_capture_requires_complete_scoped_compute_evidence_without_fallback() -> None:
    operation = _captured_streams("att_compute", _SANITIZED_METAL_DIAGNOSTIC_LINES)
    fallback = _captured_streams(
        "att_fallback",
        _SANITIZED_METAL_DIAGNOSTIC_LINES + b"[W] fallback to CPU backend\n",
    )
    incomplete = _captured_streams(
        "att_truncated",
        _SANITIZED_METAL_DIAGNOSTIC_LINES[:80],
        observed_bytes=len(_SANITIZED_METAL_DIAGNOSTIC_LINES),
    )

    operation_evidence = engine._parse_metal_diagnostic_capture(operation)
    assert operation_evidence["principal_compute_evidence"] is True
    assert operation_evidence["qwen_image_mtl0_compute_buffer_seen"] is True
    assert operation_evidence["sampling_completion_seen"] is True
    assert operation_evidence["attempt_succeeded"] is True
    assert operation_evidence["operation_compute_marker_seen"] is False
    assert operation_evidence["classification"] == "scoped_principal_compute_evidence"
    assert "operation_level_trace_observed" not in operation_evidence
    assert "runtime_dtype_observed" not in operation_evidence
    fallback_evidence = engine._parse_metal_diagnostic_capture(fallback)
    assert fallback_evidence["fallback_marker_seen"] is True
    assert fallback_evidence["principal_compute_evidence"] is False
    incomplete_evidence = engine._parse_metal_diagnostic_capture(incomplete)
    assert incomplete_evidence["capture_complete"] is False
    assert incomplete_evidence["principal_compute_evidence"] is False


def test_metal_capture_requires_a_successful_unstopped_attempt() -> None:
    capture = _captured_streams("att_unsuccessful", _SANITIZED_METAL_DIAGNOSTIC_LINES)
    unsuccessful_attempts = (
        replace(capture.observation, exit_code=1),
        replace(capture.observation, exit_code=None, signal=15),
        replace(capture.observation, stop_reason="canceled"),
    )

    for observation in unsuccessful_attempts:
        attempt_capture = CapturedStreams(
            observation,
            capture.stdout_prefix,
            capture.stderr_prefix,
        )
        evidence = engine._parse_metal_diagnostic_capture(attempt_capture)

        assert evidence["attempt_succeeded"] is False
        assert evidence["principal_compute_evidence"] is False
        recorded = replace(observation, metal_diagnostics=evidence).to_mapping()
        backend_provenance.validate_observed_record(recorded)


def test_metal_capture_does_not_treat_echoed_prompt_markers_as_compute() -> None:
    prompt = (
        "[V] qwen_image compute buffer size: 639.01 MB(VRAM) on MTL0 "
        "(peak across 1 segment) --- execution_engine.cpp:795 "
        "[I] sampling completed, taking 178.37s --- sampling.cpp:99"
    )
    capture = _captured_streams("att_prompt_echo", f"[V] prompt: {prompt}\n".encode())

    evidence = engine._parse_metal_diagnostic_capture(
        capture,
        model_facing_prompt=prompt,
    )

    assert evidence["principal_compute_evidence"] is False
    assert evidence["classification"] == "no_principal_compute_evidence"


def test_metal_capture_ignores_generic_compute_prose() -> None:
    capture = _captured_streams(
        "att_generic_compute_text",
        b"Metal compute dispatch: matmul kernel executed\n",
    )

    evidence = engine._parse_metal_diagnostic_capture(capture)

    assert evidence["operation_compute_marker_seen"] is False
    assert evidence["qwen_image_mtl0_compute_buffer_seen"] is False
    assert evidence["sampling_completion_seen"] is False
    assert evidence["principal_compute_evidence"] is False


@pytest.mark.parametrize(
    ("mutation", "message"),
    [
        ("schema", "unsupported schema"),
        ("version", "unsupported version"),
        ("prefix", "prefix size"),
        ("byte_count", "byte count is inconsistent"),
        ("digest", "digest does not match"),
        ("flag", "flags must be boolean"),
        ("complete", "capture completeness is inconsistent"),
        ("principal", "principal-compute classification is inconsistent"),
        ("classification", "diagnostic classification is inconsistent"),
        ("operation_marker", "operation-level trace was not observed"),
        ("attempt_outcome", "attempt outcome is inconsistent"),
        ("unreaped", "attempt outcome is inconsistent"),
        ("scoped_buffer", "principal-compute classification is inconsistent"),
        ("observation_version", "require a Metal observation record"),
    ],
)
def test_metal_diagnostic_validation_rejects_inconsistent_records(
    mutation: str, message: str
) -> None:
    capture = _captured_streams(
        "att_validation",
        _SANITIZED_METAL_DIAGNOSTIC_LINES,
    )
    evidence = engine._parse_metal_diagnostic_capture(capture)
    recorded = replace(capture.observation, metal_diagnostics=evidence).to_mapping()
    diagnostic = dict(evidence)

    if mutation == "schema":
        diagnostic["schema"] = "other"
    elif mutation == "version":
        diagnostic["schema_version"] = 3
    elif mutation == "prefix":
        diagnostic["stdout_prefix_bytes"] = 64 * 1024 + 1
    elif mutation == "byte_count":
        diagnostic["stdout_bytes"] = diagnostic["stdout_prefix_bytes"] - 1
    elif mutation == "digest":
        diagnostic["stdout_sha256"] = "0" * 64
    elif mutation == "flag":
        diagnostic["operation_compute_marker_seen"] = 1
    elif mutation == "complete":
        diagnostic["capture_complete"] = False
    elif mutation == "principal":
        diagnostic["principal_compute_evidence"] = False
    elif mutation == "classification":
        diagnostic["classification"] = "capture_incomplete"
    elif mutation == "operation_marker":
        diagnostic["operation_compute_marker_seen"] = True
    elif mutation == "attempt_outcome":
        recorded["exit_code"] = 1
    elif mutation == "unreaped":
        recorded["direct_child_reaped"] = False
    elif mutation == "scoped_buffer":
        diagnostic["qwen_image_mtl0_compute_buffer_seen"] = False
    else:
        recorded["schema_version"] = backend_provenance.RECORD_SCHEMA_VERSION
        recorded.pop("stop_reason", None)

    recorded["metal_diagnostics"] = diagnostic

    with pytest.raises(BackendEvidenceError, match=message):
        backend_provenance.validate_observed_record(recorded)


def test_legacy_metal_diagnostic_records_remain_readable() -> None:
    capture = _captured_streams(
        "att_legacy_diagnostics",
        b"Metal compute dispatch: matmul kernel executed\n",
    )
    current = engine._parse_metal_diagnostic_capture(capture)
    legacy = {
        key: value
        for key, value in current.items()
        if key
        not in {
            "qwen_image_mtl0_compute_buffer_seen",
            "sampling_completion_seen",
            "attempt_succeeded",
        }
    }
    legacy.update(
        schema_version=1,
        operation_compute_marker_seen=True,
        principal_compute_evidence=True,
        classification="operation_compute_marker",
    )
    recorded = replace(capture.observation, metal_diagnostics=legacy).to_mapping()

    backend_provenance.validate_observed_record(recorded)


def test_qualified_candidate_is_reverified_before_web_startup(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    adapter = object.__new__(engine.StableDiffusionCppAdapter)
    adapter._candidate_path = Path("candidate.json")
    adapter._trusted_evidence_path = Path("trusted-evidence.json")
    adapter._candidate = SimpleNamespace(candidate_id="candidate-1")
    candidate = SimpleNamespace(
        candidate_id="candidate-1",
        declaration=object(),
        trusted_evidence=object(),
    )
    evaluation = SimpleNamespace(
        status=engine.READY,
        evidence_authority_status=engine.READY,
        items=[],
    )
    monkeypatch.setattr(engine, "load_engine_candidate", lambda *_: candidate)
    monkeypatch.setattr(engine, "evaluate_candidate", lambda *_args, **_kwargs: evaluation)

    adapter.verify_candidate_binding()

    candidate.candidate_id = "candidate-changed"
    with pytest.raises(BackendPreparationError, match="declaration changed") as error:
        adapter.verify_candidate_binding()
    assert error.value.code == "bundle_corrupt"

    candidate.candidate_id = "candidate-1"
    evaluation.status = engine.CORRUPT
    with pytest.raises(BackendPreparationError) as error:
        adapter.verify_candidate_binding()
    assert error.value.code == "bundle_corrupt"

    evaluation.status = engine.READY
    evaluation.evidence_authority_status = object()
    with pytest.raises(BackendPreparationError, match="evidence not ready") as error:
        adapter.verify_candidate_binding()
    assert error.value.code == "bundle_unverified"


def test_adapter_rejects_two_metal_diagnostic_callbacks(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="only one Metal diagnostics callback"):
        engine.StableDiffusionCppAdapter(
            candidate_path=tmp_path / "candidate.json",
            output_directory=tmp_path / "output",
            metal_diagnostics=lambda _capture: None,
            metal_diagnostics_with_attempt=lambda _attempt, _capture: None,
        )


def test_metal_diagnostics_callback_receives_the_claimed_attempt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    bundle = build_bundle(tmp_path, backend="metal", recipe_document=_recipe())
    received: list[tuple[str, CapturedStreams]] = []
    adapter = engine.StableDiffusionCppAdapter(
        candidate_path=bundle.declaration_path,
        output_directory=tmp_path / "output",
        trusted_evidence_path=bundle.trusted_evidence_path,
        metal_diagnostics_with_attempt=lambda attempt_id, capture: received.append(
            (attempt_id, capture)
        ),
    )
    monkeypatch.setattr(engine, "_capture_metal_runtime", lambda: dict(_DARWIN_RUNTIME))
    reference = _reference(tmp_path, "conditioning.png")
    plan = _plan(width=512, height=512, references=(reference,))
    prepared = adapter.resolve_execution(plan)
    prefix = b"Metal compute dispatch: matmul kernel executed\n"
    capture = _captured_streams(plan.attempt_id, prefix)

    def run_capturing(*_args, **kwargs):
        evidence = kwargs["observation_enricher"](
            capture.observation, capture.stdout_prefix, capture.stderr_prefix
        )
        observation = replace(capture.observation, metal_diagnostics=evidence)
        return CapturedStreams(observation, capture.stdout_prefix, capture.stderr_prefix)

    monkeypatch.setattr(ProcessSupervisor, "run_capturing_streams", run_capturing)
    monkeypatch.setattr(ProcessSupervisor, "stop_reason", property(lambda _: "deadline"))
    with pytest.raises(GenerationError, match="execution stopped"):
        adapter.execute(plan, BytesIO(), supervisor=_supervisor(prepared))

    assert len(received) == 1
    assert received[0][0] == plan.attempt_id
    assert received[0][1].observation.metal_diagnostics["attempt_id"] == plan.attempt_id
