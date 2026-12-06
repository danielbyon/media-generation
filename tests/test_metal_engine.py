"""Synthetic contracts for the pinned SD-C++ Metal path."""

from __future__ import annotations

import json
from dataclasses import replace
from io import BytesIO
from pathlib import Path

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
