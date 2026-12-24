from __future__ import annotations

import json

import pytest

from media_generation.cli import (
    MAX_INFERENCE_REQUEST_FILE_BYTES,
    _load_llama_cpp_configuration,
    _load_inference_workload_demands,
    _parse_inference_request_file,
    build_parser,
    main as cli_main,
)
from media_generation.errors import InputValidationError
from media_generation.inference import (
    CHARACTER_ANALYSIS_CONTRACT_ID,
    InferenceKind,
    response_contract,
    response_contract_identity_sha256,
)
from media_generation.privacy import LLAMA_CPP_SOURCE_VERSION


def test_scene_planning_runner_pin_is_separate_from_legacy_runtime():
    from media_generation import privacy

    assert privacy.LLAMA_CPP_SOURCE_VERSION == (
        "1a03cf47f67be591699d1f0f7ca28e1ed6eb8c7e+single-turn-v1"
    )
    assert privacy.LLAMA_CPP_PATCH_SHA256 == (
        "4be84c1914029055c9a029b8c31dc6e6b3d769339e3ce6d813647413f5aedb77"
    )
    assert privacy.LLAMA_CPP_SCENE_PLANNING_SOURCE_VERSION == (
        "1a03cf47f67be591699d1f0f7ca28e1ed6eb8c7e"
        "+scene-planning-native-runner-v4"
    )
    assert privacy.LLAMA_CPP_SCENE_PLANNING_PATCH_SHA256 == (
        "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
    )
    assert privacy.LLAMA_CPP_SCENE_PLANNING_BINARY_SHA256 == (
        "109a2b2eb430fc86f414741c5897eb025efd952ac835d06694353151285bd866"
    )
    assert privacy.LLAMA_CPP_SCENE_PLANNING_BINARY_SHA256 != (
        "6e469436c6570fd239ccdeaecf6804f831206d312490ad5ab3d5064ab115d532"
    )
    assert privacy.LLAMA_CPP_SCENE_PLANNING_BINARY_SHA256 != (
        "3a6f938fb641f6005bec4e86b12d754afbeba11763990e1f874b3dc820605329"
    )


@pytest.mark.parametrize(
    ("action", "arguments"),
    [
        (
            "enqueue",
            [
                "--output-dir", "/tmp/private-stage",
                "--idempotency-key", "vision-request-1", "--request-file", "request.json",
                "--runtime-config", "runtime.json",
                "--vision-runtime-config", "vision-runtime.json",
                "--runtime-qualification", "qualification.json",
                "--vision-candidate", "vision-candidate.json",
                "--vision-trusted-evidence", "vision-trusted.json",
                "--inventory-report", "inventory.json",
                "--admission-policy", "policy.json",
                "--workload-demands", "demands.json",
            ],
        ),
        (
            "worker",
            [
                "--output-dir", "/tmp/private-stage",
                "--runtime-config", "runtime.json",
                "--vision-runtime-config", "vision-runtime.json",
                "--runtime-qualification", "qualification.json",
                "--candidate", "candidate.json",
                "--trusted-evidence", "trusted.json",
                "--vision-candidate", "vision-candidate.json",
                "--vision-trusted-evidence", "vision-trusted.json",
                "--inventory-report", "inventory.json",
                "--admission-policy", "policy.json",
                "--workload-demands", "demands.json",
            ],
        ),
        (
            "calibrate",
            [
                "--output-dir", "/tmp/private-stage",
                "--idempotency-key", "calibration-1", "--request-file", "request.json",
                "--runtime-config", "runtime.json",
                "--vision-runtime-config", "vision-runtime.json",
                "--runtime-qualification", "qualification.json",
                "--candidate", "candidate.json",
                "--trusted-evidence", "trusted.json",
                "--vision-candidate", "vision-candidate.json",
                "--vision-trusted-evidence", "vision-trusted.json",
                "--inventory-report", "inventory.json",
                "--admission-policy", "policy.json",
                "--workload-demands", "demands.json",
            ],
        ),
        ("cancel", ["--job-id", "job-1"]),
        ("recover", ["--output-dir", "private-stage"]),
        ("provenance", ["--job-id", "job-1"]),
    ],
)
def test_parser_exposes_inference_lifecycle_commands(action, arguments):
    options = build_parser().parse_args(
        ["inference", action, "--db", "state.sqlite", *arguments]
    )

    assert options.command == "inference"
    assert options.inference_command == action


def test_worker_preflight_does_not_assume_every_queued_request_is_vision(
    tmp_path, monkeypatch, capsys
):
    import sys
    from types import ModuleType, SimpleNamespace

    import media_generation.cli as cli_module
    from media_generation.cli import main

    calls = {}
    text_configuration = SimpleNamespace(metal_device="MTL0")
    vision_configuration = SimpleNamespace(metal_device="MTL0")
    qualifications = {
        InferenceKind.TEXT: SimpleNamespace(response_stream=None),
        InferenceKind.VISION: SimpleNamespace(response_stream=None),
    }

    class FakeInferenceService:
        def __init__(self, *, database_path, output_directory, **options):
            calls["service"] = (database_path, output_directory, options)

        def work(self, *, limit):
            calls["work_limit"] = limit
            return {"status": "complete", "preflight_blocked": []}

    service_module = ModuleType("media_generation.inference_service")
    service_module.InferenceService = FakeInferenceService
    monkeypatch.setitem(sys.modules, service_module.__name__, service_module)
    monkeypatch.setattr(
        cli_module,
        "_load_llama_cpp_configuration",
        lambda path: (
            vision_configuration
            if cli_module.Path(path).name == "vision-runtime.json"
            else text_configuration
        ),
    )
    monkeypatch.setattr(cli_module, "load_admission_profile", lambda *_: object())
    monkeypatch.setattr(
        cli_module, "_load_runtime_qualifications", lambda _: qualifications
    )
    monkeypatch.setattr(
        cli_module, "_load_inference_workload_demands", lambda _: {}
    )
    monkeypatch.setattr(cli_module, "parse_trusted_evidence", lambda _: ())

    output_directory = tmp_path / "private-stage"
    exit_code = main(
        [
            "inference",
            "worker",
            "--db",
            str(tmp_path / "jobs.sqlite"),
            "--output-dir",
            str(output_directory),
            "--runtime-config",
            "text-runtime.json",
            "--vision-runtime-config",
            "vision-runtime.json",
            "--runtime-qualification",
            "qualification.json",
            "--candidate",
            "text-candidate.json",
            "--trusted-evidence",
            "text-evidence.json",
            "--inventory-report",
            "inventory.json",
            "--admission-policy",
            "policy.json",
            "--workload-demands",
            "demands.json",
        ]
    )

    output = capsys.readouterr().out
    assert exit_code == 0
    assert calls["work_limit"] == 1
    options = calls["service"][2]
    assert options["configuration"] is text_configuration
    assert options["configurations_by_kind"][InferenceKind.VISION] is (
        vision_configuration
    )
    assert options["candidate_declaration_path"] == cli_module.Path(
        "text-candidate.json"
    )
    assert "vision_candidate_evidence_inputs_incomplete" not in output


def test_enqueue_requires_output_dir_to_bind_worker_staging_path():
    with pytest.raises(SystemExit) as error:
        build_parser().parse_args(
            [
                "inference", "enqueue", "--db", "state.sqlite",
                "--idempotency-key", "request-1", "--request-file", "request.json",
                "--runtime-config", "runtime.json",
                "--runtime-qualification", "qualification.json",
                "--inventory-report", "inventory.json",
                "--admission-policy", "policy.json",
                "--workload-demands", "demands.json",
            ]
        )

    assert error.value.code == 2


def test_enqueue_rejects_incomplete_candidate_evidence_inputs(
    tmp_path, capsys
):
    request_file = tmp_path / "request.json"
    request_file.write_text(
        '{"kind":"text","prompt":"private request prompt"}',
        encoding="utf-8",
    )
    database_path = tmp_path / "jobs.sqlite3"

    exit_code = cli_main(
        [
            "inference", "enqueue",
            "--db", str(database_path),
            "--output-dir", str(tmp_path / "private-stage"),
            "--idempotency-key", "incomplete-candidate-inputs",
            "--request-file", str(request_file),
            "--runtime-config", str(tmp_path / "runtime.json"),
            "--runtime-qualification", str(tmp_path / "qualification.json"),
            "--inventory-report", str(tmp_path / "inventory.json"),
            "--admission-policy", str(tmp_path / "policy.json"),
            "--workload-demands", str(tmp_path / "demands.json"),
            "--candidate", str(tmp_path / "candidate.json"),
        ]
    )

    output = capsys.readouterr().out
    assert exit_code == 1
    assert json.loads(output) == {
        "status": "preflight_blocked",
        "reason": "candidate_evidence_inputs_incomplete",
    }
    assert "private request prompt" not in output
    assert str(tmp_path) not in output
    assert not database_path.exists()


@pytest.mark.parametrize(
    ("action", "arguments"),
    [
        (
            "enqueue",
            [
                "--output-dir", "private-stage",
                "--idempotency-key", "request-1", "--request-file", "request.json",
                "--runtime-config", "runtime.json",
                "--runtime-qualification", "qualification.json",
                "--inventory-report", "inventory.json",
                "--admission-policy", "policy.json",
                "--workload-demands", "demands.json",
            ],
        ),
        (
            "worker",
            [
                "--output-dir", "private-stage",
                "--runtime-config", "runtime.json",
                "--runtime-qualification", "qualification.json",
                "--candidate", "candidate.json",
                "--trusted-evidence", "trusted.json",
                "--inventory-report", "inventory.json",
                "--admission-policy", "policy.json",
                "--workload-demands", "demands.json",
            ],
        ),
    ],
)
def test_inference_working_directory_must_be_absolute(action, arguments):
    with pytest.raises(SystemExit) as error:
        build_parser().parse_args(
            ["inference", action, "--db", "state.sqlite", *arguments]
        )

    assert error.value.code == 2


def test_request_file_parses_a_vision_request_without_cli_prompt_arguments(tmp_path):
    request_file = tmp_path / "request.json"
    request_file.write_text(
        '{"kind":"vision","prompt":"Describe the scene",'
        '"image_path":"photo.png"}',
        encoding="utf-8",
    )

    request = _parse_inference_request_file(request_file)

    assert request.kind is InferenceKind.VISION
    assert request.prompt == "Describe the scene"
    assert request.image_path == tmp_path / "photo.png"


def test_request_file_rejects_duplicate_json_keys(tmp_path):
    request_file = tmp_path / "request.json"
    request_file.write_text(
        '{"kind":"text","kind":"vision","prompt":"hello"}',
        encoding="utf-8",
    )

    with pytest.raises(InputValidationError, match="duplicate"):
        _parse_inference_request_file(request_file)


def test_inference_request_file_reads_only_one_byte_past_its_limit(
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from pathlib import Path

    source = tmp_path / "oversized-request.json"
    source.write_bytes(b"x" * (MAX_INFERENCE_REQUEST_FILE_BYTES + 1))
    read_sizes: list[int] = []
    original_open = Path.open

    class TrackingReader:
        def __init__(self, handle) -> None:
            self.handle = handle

        def __enter__(self):
            return self

        def __exit__(self, *_args) -> None:
            self.handle.close()

        def read(self, size: int = -1) -> bytes:
            read_sizes.append(size)
            return self.handle.read(size)

    def tracked_open(path, mode="r", *args, **kwargs):
        return TrackingReader(original_open(path, mode, *args, **kwargs))

    monkeypatch.setattr(
        Path, "read_bytes", lambda *_args: pytest.fail("unbounded read_bytes was used")
    )
    monkeypatch.setattr(Path, "open", tracked_open)
    with pytest.raises(InputValidationError, match="size limit"):
        _parse_inference_request_file(source)

    assert read_sizes == [MAX_INFERENCE_REQUEST_FILE_BYTES + 1]


def test_runtime_configuration_resolves_component_paths_from_its_file(tmp_path):
    import hashlib
    import json

    executable = tmp_path / "llama-cli"
    model = tmp_path / "model.gguf"
    projector = tmp_path / "mmproj.gguf"
    executable.write_bytes(b"runtime")
    model.write_bytes(b"model")
    projector.write_bytes(b"projector")
    digest = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()
    configuration_file = tmp_path / "runtime.json"
    configuration_file.write_text(
        json.dumps(
            {
                "executable_path": executable.name,
                "model_component": {
                    "role": "checkpoint",
                    "path": model.name,
                    "sha256": digest(model),
                },
                "projector_component": {
                    "role": "projector",
                    "path": projector.name,
                    "sha256": digest(projector),
                },
                "max_tokens": 256,
                "metal_device": "Metal0",
            }
        ),
        encoding="utf-8",
    )

    configuration = _load_llama_cpp_configuration(configuration_file)

    assert configuration.executable_path == executable
    assert configuration.model_component.path == model
    assert configuration.projector_component.path == projector
    assert configuration.max_tokens == 256
    assert configuration.metal_device == "Metal0"


def test_runtime_configuration_loads_vision_bounds_and_coordinate_convention(
    tmp_path,
):
    import hashlib
    import json

    executable = tmp_path / "llama-cli"
    model = tmp_path / "qwen.gguf"
    projector = tmp_path / "qwen-mmproj.gguf"
    executable.write_bytes(b"runtime")
    model.write_bytes(b"model")
    projector.write_bytes(b"projector")
    digest = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()
    configuration_file = tmp_path / "vision-runtime.json"
    configuration_file.write_text(
        json.dumps(
            {
                "executable_path": executable.name,
                "model_component": {
                    "role": "checkpoint",
                    "path": model.name,
                    "sha256": digest(model),
                },
                "projector_component": {
                    "role": "projector",
                    "path": projector.name,
                    "sha256": digest(projector),
                },
                "max_tokens": 512,
                "context_tokens": 8192,
                "image_min_tokens": 1024,
                "image_max_tokens": 4096,
                "coordinate_convention": "processed-image-pixels",
                "metal_device": "MTL0",
            }
        ),
        encoding="utf-8",
    )

    configuration = _load_llama_cpp_configuration(configuration_file)

    assert configuration.context_tokens == 8192
    assert configuration.image_min_tokens == 1024
    assert configuration.image_max_tokens == 4096
    assert configuration.coordinate_convention == "processed-image-pixels"


def _runtime_qualification_factory(tmp_path, source_version, patch_sha256):
    import hashlib

    executable = tmp_path / "llama-cli"
    executable.write_bytes(b"runtime")
    model_sha256 = "1" * 64
    projector_sha256 = "2" * 64
    executable_sha256 = hashlib.sha256(executable.read_bytes()).hexdigest()
    hardware_sha256 = "3" * 64
    source_commit = source_version.split("+", 1)[0]

    def write_evidence(name, payload):
        path = tmp_path / name
        path.write_text(json.dumps(payload, sort_keys=True), encoding="utf-8")
        return path, hashlib.sha256(path.read_bytes()).hexdigest()

    build_evidence_path, build_evidence_sha256 = write_evidence(
        "build-evidence.json",
        {
            "schema": "media-generation.t14-llama-cpp-build-evidence",
            "schema_version": 1,
            "source": {"commit": source_commit},
            "patch": {"sha256": patch_sha256},
            "executable": {
                "path": str(executable),
                "sha256": executable_sha256,
            },
            "build": {"exit_code": 0},
        },
    )

    hardware_evidence_path, hardware_evidence_sha256 = write_evidence(
        "hardware-evidence.json",
        {
            "schema": "media-generation.t14-hardware-compatibility-evidence",
            "schema_version": 1,
            "assessment": "compatible",
            "executable_sha256": executable_sha256,
            "model_sha256": model_sha256,
            "projector_sha256": projector_sha256,
            "hardware_fingerprint_sha256": hardware_sha256,
            "gpu": "AMD Radeon 8060S Graphics",
            "gpu_target": "gfx1151",
            "layers_offloaded": "25/25",
            "observed_gpu_activity": True,
        },
    )

    def qualification(kind, contract_id=None):
        common = {
            "executable_sha256": executable_sha256,
            "model_sha256": model_sha256,
            "projector_sha256": projector_sha256,
            "hardware_fingerprint_sha256": hardware_sha256,
        }
        stream_common = {
            key: value
            for key, value in common.items()
            if key != "hardware_fingerprint_sha256"
        }
        schema_sha256 = response_contract(kind, contract_id)["schema_sha256"]
        contract_identity_sha256 = response_contract_identity_sha256(
            kind, contract_id
        )
        result_path = tmp_path / f"{kind.value}-result.json"
        result_path.write_text('{"answer":"fixture"}\n', encoding="utf-8")
        result_sha256 = hashlib.sha256(result_path.read_bytes()).hexdigest()
        stdout_path = tmp_path / f"{kind.value}-stdout.bin"
        stdout_path.write_bytes(b'{"answer":"fixture"}\n')
        stdout_sha256 = hashlib.sha256(stdout_path.read_bytes()).hexdigest()
        stderr_path = tmp_path / f"{kind.value}-stderr.bin"
        stderr_path.write_bytes(b"diagnostic\n")
        stderr_sha256 = hashlib.sha256(stderr_path.read_bytes()).hexdigest()
        stream_evidence_path, stream_evidence_sha256 = write_evidence(
            f"{kind.value}-stream-evidence.json",
            {
                "schema": "media-generation.t14-response-stream-evidence",
                "schema_version": 1,
                "kind": kind.value,
                "schema_sha256": schema_sha256,
                **({"contract_id": contract_id} if contract_id is not None else {}),
                **(
                    {"response_contract_identity_sha256": contract_identity_sha256}
                    if contract_identity_sha256 is not None
                    else {}
                ),
                "stdout_complete": True,
                "response_category": "valid_output",
                "result_sha256": result_sha256,
                "stdout_sha256": stdout_sha256,
                "stderr_sha256": stderr_sha256,
            },
        )
        run_evidence_path, run_evidence_sha256 = write_evidence(
            f"{kind.value}-native-stream-evidence.json",
            {
                "schema": "media-generation.t14-native-stream-evidence",
                    "schema_version": 2,
                "runtime_source_commit": source_commit,
                "runtime_patch_sha256": patch_sha256,
                "executable_sha256": executable_sha256,
                "model_sha256": model_sha256,
                "projector_sha256": projector_sha256,
                "hardware_fingerprint_sha256": hardware_sha256,
                "attempts": {
                    kind.value: {
                        "exit_code": 0,
                        "max_tokens": 256,
                        "context_tokens": 4096,
                        "max_image_pixels": (
                            8_388_608 if kind is InferenceKind.VISION else None
                        ),
                        "process_group_terminated": True,
                        "stderr_classification": "utf8",
                            "stderr_path": stderr_path.name,
                        "response_category": "valid_output",
                        "result_path": result_path.name,
                        "result_sha256": result_sha256,
                        "schema_sha256": schema_sha256,
                        "stdout_complete": True,
                            "stdout_path": stdout_path.name,
                            "stdout_bytes": len(stdout_path.read_bytes()),
                        "stdout_sha256": stdout_sha256,
                            "stderr_bytes": len(stderr_path.read_bytes()),
                        "stderr_sha256": stderr_sha256,
                    }
                },
            },
        )
        resource_evidence_path, resource_evidence_sha256 = write_evidence(
            f"{kind.value}-resource-evidence.json",
            {
                "schema": "media-generation.t14-resource-demand-evidence",
                "schema_version": 2,
                "kind": kind.value,
                **common,
                "method": "max of shared-system MemAvailable drop, GTT delta, and visible VRAM delta; counters are not added",
                "execution_bounds": {
                    "max_tokens": 256,
                    "context_tokens": 4096,
                    "max_image_pixels": (
                        8_388_608 if kind is InferenceKind.VISION else None
                    ),
                },
                "measured_peak_bytes": 1024,
                "available_memory_bytes": 4096,
                "peak_available_drop_bytes": 1024,
                "peak_gtt_delta_bytes": 512,
                "peak_vram_delta_bytes": 128,
                "gpu_activity_observed": True,
                "result_sha256": result_sha256,
                "sample_count": 1,
                "stop_reason": None,
            },
        )
        return {
            "build": {
                "executable_path": executable.name,
                "source_version": source_version,
                "binary_sha256": executable_sha256,
                "build_id": f"{source_commit}-gfx1151-{patch_sha256[:12]}",
                "evidence_path": build_evidence_path.name,
                "evidence_sha256": build_evidence_sha256,
            },
            "response_stream": {
                **stream_common,
                "source_version": source_version,
                "inference_kind": kind.value,
                "schema_sha256": schema_sha256,
                **({"contract_id": contract_id} if contract_id is not None else {}),
                **(
                    {"response_contract_identity_sha256": contract_identity_sha256}
                    if contract_identity_sha256 is not None
                    else {}
                ),
                "stdout_contract": "single-json-document",
                "stderr_contract": "diagnostics-only",
                "evidence_path": stream_evidence_path.name,
                "run_evidence_path": run_evidence_path.name,
                "run_evidence_sha256": run_evidence_sha256,
                "evidence_sha256": stream_evidence_sha256,
            },
            "hardware": {
                **common,
                "assessment": "compatible",
                "evidence_path": hardware_evidence_path.name,
                "evidence_sha256": hardware_evidence_sha256,
            },
            "resources": {
                **common,
                "max_tokens": 256,
            "context_tokens": 4096,
            "max_image_pixels": 8_388_608 if kind is InferenceKind.VISION else None,
                "measured_peak_bytes": 1024,
                "available_memory_bytes": 4096,
                "evidence_path": resource_evidence_path.name,
                "evidence_sha256": resource_evidence_sha256,
            },
        }

    return qualification, executable, build_evidence_path


def test_planning_qualification_requires_a_string_contract_id(tmp_path, monkeypatch, capsys):
    import hashlib

    from media_generation import cli, llama_cpp
    from media_generation.inference import SCENE_PLANNING_CONTRACT_ID

    qualification, executable, _ = _runtime_qualification_factory(
        tmp_path,
        cli.LLAMA_CPP_SCENE_PLANNING_SOURCE_VERSION,
        cli.LLAMA_CPP_SCENE_PLANNING_PATCH_SHA256,
    )
    binary_digest = hashlib.sha256(executable.read_bytes()).hexdigest()
    for module in (cli, llama_cpp):
        monkeypatch.setattr(module, "LLAMA_CPP_SCENE_PLANNING_BINARY_SHA256", binary_digest)
    record = qualification(InferenceKind.TEXT, SCENE_PLANNING_CONTRACT_ID)
    path = tmp_path / "planning-qualification.json"
    path.write_text(json.dumps({"text": record}), encoding="utf-8")
    loaded = cli._load_runtime_qualifications(path)[InferenceKind.TEXT]
    assert loaded.response_stream.contract_id == SCENE_PLANNING_CONTRACT_ID

    monkeypatch.setattr(cli, "load_admission_profile", lambda *_: object())
    monkeypatch.setattr(cli, "_load_llama_cpp_configuration", lambda _: object())
    database = tmp_path / "jobs.sqlite"
    for invalid in ([], {}, 42):
        record["response_stream"]["contract_id"] = invalid
        path.write_text(json.dumps({"text": record}), encoding="utf-8")
        exit_code = cli_main([
            "inference", "worker",
            "--db", str(database),
            "--output-dir", str(tmp_path / "stage"),
            "--runtime-config", "runtime.json",
            "--runtime-qualification", str(path),
            "--candidate", "candidate.json",
            "--trusted-evidence", "evidence.json",
            "--inventory-report", "inventory.json",
            "--admission-policy", "policy.json",
            "--workload-demands", "demands.json",
        ])
        output = capsys.readouterr()
        assert exit_code == 2
        assert output.out == ""
        assert json.loads(output.err) == {"error": {
            "code": "validation_error",
            "message": "response stream contract identity is invalid",
        }}
        assert not database.exists()


def test_runtime_qualification_matches_private_receipts_for_each_kind(tmp_path):
    import hashlib

    from media_generation.cli import _load_runtime_qualifications

    qualification, executable, build_evidence_path = _runtime_qualification_factory(
        tmp_path,
        LLAMA_CPP_SOURCE_VERSION,
        "4be84c1914029055c9a029b8c31dc6e6b3d769339e3ce6d813647413f5aedb77",
    )
    source_commit = LLAMA_CPP_SOURCE_VERSION.split("+", 1)[0]
    qualification_file = tmp_path / "qualification.json"
    qualification_file.write_text(
        json.dumps(
            {
                InferenceKind.TEXT.value: qualification(InferenceKind.TEXT),
                InferenceKind.VISION.value: qualification(InferenceKind.VISION),
            }
        ),
        encoding="utf-8",
    )

    qualifications = _load_runtime_qualifications(qualification_file)

    assert set(qualifications) == {InferenceKind.TEXT, InferenceKind.VISION}
    assert qualifications[InferenceKind.TEXT].response_stream.inference_kind is InferenceKind.TEXT
    assert qualifications[InferenceKind.VISION].response_stream.inference_kind is InferenceKind.VISION
    assert qualifications[InferenceKind.TEXT].resources.context_tokens == 4096
    assert qualifications[InferenceKind.TEXT].resources.max_image_pixels is None
    assert qualifications[InferenceKind.VISION].resources.context_tokens == 4096
    assert qualifications[InferenceKind.VISION].resources.max_image_pixels == 8_388_608

    original_build = build_evidence_path.read_bytes()
    original_qualification = qualification_file.read_bytes()
    original_executable = executable.read_bytes()
    replacement_executable = b"replacement runtime"
    replacement_sha256 = hashlib.sha256(replacement_executable).hexdigest()
    executable.write_bytes(replacement_executable)
    build_receipt = json.loads(original_build)
    build_receipt["executable"]["sha256"] = replacement_sha256
    build_evidence_path.write_text(
        json.dumps(build_receipt, sort_keys=True), encoding="utf-8"
    )
    replacement_build_evidence_sha256 = hashlib.sha256(
        build_evidence_path.read_bytes()
    ).hexdigest()
    qualification_payload = json.loads(original_qualification)
    for kind in InferenceKind:
        qualification_payload[kind.value]["build"][
            "binary_sha256"
        ] = replacement_sha256
        qualification_payload[kind.value]["build"][
            "evidence_sha256"
        ] = replacement_build_evidence_sha256
    qualification_file.write_text(
        json.dumps(qualification_payload), encoding="utf-8"
    )
    with pytest.raises(
        InputValidationError, match="response stream executable does not match build"
    ):
        _load_runtime_qualifications(qualification_file)


    executable.write_bytes(original_executable)
    build_evidence_path.write_bytes(original_build)
    qualification_file.write_bytes(original_qualification)

    original_executable = executable.read_bytes()
    executable.write_bytes(b"changed runtime")
    with pytest.raises(InputValidationError, match="runtime executable bytes"):
        _load_runtime_qualifications(qualification_file)
    executable.write_bytes(original_executable)

    vision_stdout_path = tmp_path / "vision-stdout.bin"
    original_stdout = vision_stdout_path.read_bytes()
    vision_stdout_path.write_bytes(b"different stdout bytes")
    with pytest.raises(InputValidationError, match="stdout capture bytes"):
        _load_runtime_qualifications(qualification_file)
    vision_stdout_path.write_bytes(original_stdout)

    original_build = build_evidence_path.read_bytes()
    original_runs = {
        kind: (tmp_path / f"{kind.value}-native-stream-evidence.json").read_bytes()
        for kind in InferenceKind
    }
    original_qualification = qualification_file.read_bytes()
    unexpected_patch = "f" * 64
    build_receipt = json.loads(original_build)
    build_receipt["patch"]["sha256"] = unexpected_patch
    build_evidence_path.write_text(
        json.dumps(build_receipt, sort_keys=True), encoding="utf-8"
    )
    payload = json.loads(original_qualification)
    build_digest = hashlib.sha256(build_evidence_path.read_bytes()).hexdigest()
    for kind in InferenceKind:
        run_evidence_path = tmp_path / f"{kind.value}-native-stream-evidence.json"
        run_receipt = json.loads(original_runs[kind])
        run_receipt["runtime_patch_sha256"] = unexpected_patch
        run_evidence_path.write_text(
            json.dumps(run_receipt, sort_keys=True), encoding="utf-8"
        )
        payload[kind.value]["build"]["build_id"] = (
            f"{source_commit}-gfx1151-{unexpected_patch[:12]}"
        )
        payload[kind.value]["build"]["evidence_sha256"] = build_digest
        payload[kind.value]["response_stream"][
            "run_evidence_sha256"
        ] = hashlib.sha256(run_evidence_path.read_bytes()).hexdigest()
    qualification_file.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(InputValidationError, match="pinned patch"):
        _load_runtime_qualifications(qualification_file)
    build_evidence_path.write_bytes(original_build)
    for kind, original_run in original_runs.items():
        (tmp_path / f"{kind.value}-native-stream-evidence.json").write_bytes(
            original_run
        )
    qualification_file.write_bytes(original_qualification)

    (tmp_path / "vision-result.json").write_text(
        '{"answer":"changed"}\n', encoding="utf-8"
    )
    with pytest.raises(InputValidationError, match="native result bytes"):
        _load_runtime_qualifications(qualification_file)
    (tmp_path / "vision-result.json").write_text(
        '{"answer":"fixture"}\n', encoding="utf-8"
    )

    payload = json.loads(qualification_file.read_text(encoding="utf-8"))
    payload[InferenceKind.VISION.value]["resources"]["measured_peak_bytes"] += 1
    qualification_file.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(
        InputValidationError, match="resource evidence does not match"
    ):
        _load_runtime_qualifications(qualification_file)

    resource_path = tmp_path / "vision-resource-evidence.json"
    original_resource = resource_path.read_bytes()
    resource_doc = json.loads(original_resource)
    resource_doc["hardware_fingerprint_sha256"] = "f" * 64
    resource_path.write_text(json.dumps(resource_doc, sort_keys=True), encoding="utf-8")
    payload = json.loads(original_qualification)
    payload[InferenceKind.VISION.value]["resources"]["evidence_sha256"] = (
        hashlib.sha256(resource_path.read_bytes()).hexdigest()
    )
    qualification_file.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(InputValidationError, match="resource evidence does not match"):
        _load_runtime_qualifications(qualification_file)
    resource_path.write_bytes(original_resource)
    qualification_file.write_bytes(original_qualification)

    character_qualification_file = tmp_path / "character-qualification.json"
    character_qualification_file.write_text(
        json.dumps(
            {
                InferenceKind.VISION.value: qualification(
                    InferenceKind.VISION, CHARACTER_ANALYSIS_CONTRACT_ID
                )
            }
        ),
        encoding="utf-8",
    )
    character_qualification = _load_runtime_qualifications(
        character_qualification_file
    )[InferenceKind.VISION].response_stream
    assert character_qualification.contract_id == CHARACTER_ANALYSIS_CONTRACT_ID
    assert character_qualification.response_contract_identity_sha256 == (
        response_contract_identity_sha256(
            InferenceKind.VISION, CHARACTER_ANALYSIS_CONTRACT_ID
        )
    )
    assert character_qualification.schema_sha256 == response_contract(
        InferenceKind.VISION, CHARACTER_ANALYSIS_CONTRACT_ID
    )["schema_sha256"]
    character_payload = json.loads(character_qualification_file.read_text())
    character_stream = character_payload[InferenceKind.VISION.value][
        "response_stream"
    ]
    stream_evidence_path = tmp_path / character_stream["evidence_path"]
    stream_evidence = json.loads(stream_evidence_path.read_text())
    stream_evidence["response_contract_identity_sha256"] = "f" * 64
    stream_evidence_bytes = json.dumps(
        stream_evidence, sort_keys=True
    ).encode("utf-8")
    stream_evidence_path.write_bytes(stream_evidence_bytes)
    character_stream["response_contract_identity_sha256"] = "f" * 64
    character_stream["evidence_sha256"] = hashlib.sha256(
        stream_evidence_bytes
    ).hexdigest()
    character_qualification_file.write_text(json.dumps(character_payload))
    with pytest.raises(InputValidationError, match="response stream evidence"):
        _load_runtime_qualifications(character_qualification_file)


@pytest.mark.parametrize(
    "planning_profile", [False, True], ids=["legacy", "scene-planning"]
)
def test_runtime_qualification_loader_allows_all_execution_evidence_to_be_deferred(
    tmp_path, monkeypatch, planning_profile
):
    import hashlib
    import json

    import media_generation.cli as cli
    import media_generation.llama_cpp as llama_cpp

    from media_generation.cli import _load_runtime_qualifications

    executable = tmp_path / "llama-mtmd-cli"
    executable.write_bytes(b"pinned Metal runtime")
    executable_sha256 = hashlib.sha256(executable.read_bytes()).hexdigest()
    source_version = LLAMA_CPP_SOURCE_VERSION
    patch_sha256 = "4be84c1914029055c9a029b8c31dc6e6b3d769339e3ce6d813647413f5aedb77"
    if planning_profile:
        source_version = (
            "1a03cf47f67be591699d1f0f7ca28e1ed6eb8c7e"
            "+scene-planning-native-runner-v4"
        )
        patch_sha256 = (
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        )
        monkeypatch.setattr(
            cli,
            "LLAMA_CPP_SCENE_PLANNING_BINARY_SHA256",
            executable_sha256,
            raising=False,
        )
        monkeypatch.setattr(
            llama_cpp,
            "LLAMA_CPP_SCENE_PLANNING_BINARY_SHA256",
            executable_sha256,
            raising=False,
        )
    source_commit = source_version.split("+", 1)[0]
    evidence = {
        "schema": "media-generation.t14-llama-cpp-build-evidence",
        "schema_version": 1,
        "source": {"commit": source_commit},
        "patch": {"sha256": patch_sha256},
        "executable": {"path": str(executable), "sha256": executable_sha256},
        "build": {"exit_code": 0, "metal_enabled": True},
    }
    evidence_path = tmp_path / "build-evidence.json"
    evidence_path.write_text(json.dumps(evidence, sort_keys=True), encoding="utf-8")
    qualification_path = tmp_path / "qualification.json"
    qualification_path.write_text(
        json.dumps(
            {
                "text": {
                    "build": {
                        "executable_path": executable.name,
                        "source_version": source_version,
                        "binary_sha256": executable_sha256,
                        "build_id": f"{source_commit}-{patch_sha256[:12]}",
                        "evidence_path": evidence_path.name,
                        "evidence_sha256": hashlib.sha256(
                            evidence_path.read_bytes()
                        ).hexdigest(),
                        "metal_enabled": True,
                    },
                    "response_stream": None,
                    "hardware": None,
                    "resources": None,
                }
            }
        ),
        encoding="utf-8",
    )

    qualification = _load_runtime_qualifications(qualification_path)[InferenceKind.TEXT]

    assert qualification.response_stream is None
    assert qualification.hardware is None
    assert qualification.resources is None
    assert qualification.build.source_version == source_version
    if planning_profile:
        qualification_payload = json.loads(
            qualification_path.read_text(encoding="utf-8")
        )
        evidence["patch"]["sha256"] = "d" * 64
        evidence_path.write_text(
            json.dumps(evidence, sort_keys=True), encoding="utf-8"
        )
        qualification_payload["text"]["build"]["evidence_sha256"] = (
            hashlib.sha256(evidence_path.read_bytes()).hexdigest()
        )
        qualification_path.write_text(
            json.dumps(qualification_payload, sort_keys=True), encoding="utf-8"
        )
        with pytest.raises(
            InputValidationError, match="pinned scene-planning patch"
        ):
            _load_runtime_qualifications(qualification_path)

        evidence["patch"]["sha256"] = patch_sha256
        evidence_path.write_text(
            json.dumps(evidence, sort_keys=True), encoding="utf-8"
        )
        qualification_payload["text"]["build"]["evidence_sha256"] = (
            hashlib.sha256(evidence_path.read_bytes()).hexdigest()
        )
        qualification_path.write_text(
            json.dumps(qualification_payload, sort_keys=True), encoding="utf-8"
        )

        monkeypatch.setattr(
            cli,
            "LLAMA_CPP_SCENE_PLANNING_BINARY_SHA256",
            "0" * 64,
        )
        monkeypatch.setattr(
            llama_cpp,
            "LLAMA_CPP_SCENE_PLANNING_BINARY_SHA256",
            "0" * 64,
        )
        with pytest.raises(InputValidationError, match="pinned runner"):
            _load_runtime_qualifications(qualification_path)

        monkeypatch.setattr(
            cli,
            "LLAMA_CPP_SCENE_PLANNING_BINARY_SHA256",
            executable_sha256,
        )
        monkeypatch.setattr(
            llama_cpp,
            "LLAMA_CPP_SCENE_PLANNING_BINARY_SHA256",
            executable_sha256,
        )
        cross_kind = json.loads(qualification_path.read_text(encoding="utf-8"))
        cross_kind["vision"] = cross_kind.pop("text")
        cross_kind_path = tmp_path / "cross-kind-qualification.json"
        cross_kind_path.write_text(json.dumps(cross_kind), encoding="utf-8")
        with pytest.raises(InputValidationError, match="pinned patch"):
            _load_runtime_qualifications(cross_kind_path)


def test_runtime_qualification_rejects_changed_receipt_bytes(tmp_path):
    import hashlib

    from media_generation.cli import _load_runtime_evidence_document

    # A receipt changed after its digest was recorded must fail closed.
    receipt = tmp_path / "build-evidence.json"
    receipt.write_text(
        '{"schema":"media-generation.t14-llama-cpp-build-evidence"}',
        encoding="utf-8",
    )
    declared_sha256 = hashlib.sha256(receipt.read_bytes()).hexdigest()
    receipt.write_text(
        '{"schema":"media-generation.t14-llama-cpp-build-evidence",'
        '"exit_code":99}',
        encoding="utf-8",
    )

    with pytest.raises(InputValidationError, match="evidence bytes"):
        _load_runtime_evidence_document(
            receipt.name, tmp_path, declared_sha256, "text build"
        )


def test_runtime_qualification_rejects_missing_evidence_receipt(tmp_path):
    from media_generation.cli import _load_runtime_evidence_document

    with pytest.raises(InputValidationError, match="cannot read text build evidence"):
        _load_runtime_evidence_document(
            "missing-build-evidence.json", tmp_path, "1" * 64, "text build"
        )


def test_runtime_evidence_schema_rejects_synthetic_receipt():
    from media_generation.cli import _require_runtime_evidence_schema

    payload = {
        "schema": "media-generation.t14-resource-demand-evidence",
        "schema_version": 1,
        "synthetic": True,
    }
    with pytest.raises(InputValidationError, match="synthetic"):
        _require_runtime_evidence_schema(
            payload, "media-generation.t14-resource-demand-evidence", "resource"
        )


def test_workload_demand_file_loads_distinct_text_and_vision_budgets(tmp_path):
    import json

    def demand(kind, system_ram_bytes):
        return {
            "schema": "media-generation.workload-demand",
            "schema_version": 1,
            "kind": kind,
            "memory": {
                "status": "known",
                "system_ram_bytes": system_ram_bytes,
                "accelerator_memory_bytes": 0,
            },
            "context": {"status": "not_applicable"},
            "offload": {"status": "known", "mode": "none"},
            "residency": {"status": "known", "mode": "resident"},
        }

    demand_file = tmp_path / "demands.json"
    demand_file.write_text(
        json.dumps(
            {
                "text": demand("text", 1024),
                "vision": demand("vision", 2048),
            }
        ),
        encoding="utf-8",
    )

    demands = _load_inference_workload_demands(demand_file)

    assert demands[InferenceKind.TEXT].system_ram_bytes == 1024
    assert demands[InferenceKind.VISION].system_ram_bytes == 2048


def test_workload_demand_file_rejects_mismatched_kind(tmp_path):
    import json

    demand_file = tmp_path / "demands.json"
    demand_file.write_text(
        json.dumps(
            {
                "text": {
                    "schema": "media-generation.workload-demand",
                    "schema_version": 1,
                    "kind": "vision",
                    "memory": {"status": "unknown", "reason": "test"},
                    "context": {"status": "not_applicable"},
                    "offload": {"status": "not_applicable"},
                    "residency": {"status": "not_applicable"},
                }
            }
        ),
        encoding="utf-8",
    )

    with pytest.raises(InputValidationError, match="mismatched kind"):
        _load_inference_workload_demands(demand_file)


def test_enqueue_command_keeps_prompt_out_of_json_output_and_uses_request_file(
    tmp_path, monkeypatch, capsys
):
    import json
    import sys
    from types import ModuleType

    from media_generation.cli import main
    import media_generation.cli as cli_module

    prompt = "private text that must not appear in command output"
    request_file = tmp_path / "request.json"
    request_file.write_text(
        json.dumps({"kind": "text", "prompt": prompt}), encoding="utf-8"
    )
    output_directory = tmp_path / "private-stage"
    calls = {}

    class FakeInferenceService:
        def __init__(self, *, database_path, output_directory, **options):
            calls["init"] = (database_path, output_directory, options)

        def enqueue(self, idempotency_key, request, *, deadline_seconds):
            calls["request"] = (idempotency_key, request, deadline_seconds)
            return {"status": "queued", "job_id": "job-1"}

    module = ModuleType("media_generation.inference_service")
    module.InferenceService = FakeInferenceService
    monkeypatch.setitem(sys.modules, "media_generation.inference_service", module)
    configuration = object()
    admission_profile = object()
    runtime_qualifications = {InferenceKind.TEXT: object()}
    workload_demands = {InferenceKind.TEXT: object()}
    monkeypatch.setattr(
        cli_module, "_load_llama_cpp_configuration", lambda _: configuration
    )
    monkeypatch.setattr(
        cli_module, "load_admission_profile", lambda *_: admission_profile
    )
    monkeypatch.setattr(
        cli_module, "_load_runtime_qualifications", lambda _: runtime_qualifications
    )
    monkeypatch.setattr(
        cli_module, "_load_inference_workload_demands", lambda _: workload_demands
    )

    exit_code = main(
        [
            "inference", "enqueue", "--db", str(tmp_path / "jobs.sqlite"),
            "--output-dir", str(output_directory),
            "--idempotency-key", "request-1", "--request-file", str(request_file),
            "--runtime-config", "runtime.json",
            "--runtime-qualification", "qualification.json",
            "--inventory-report", "inventory.json",
            "--admission-policy", "policy.json",
            "--workload-demands", "demands.json",
        ]
    )

    output = capsys.readouterr().out
    assert exit_code == 0
    assert calls["init"][1] == output_directory
    assert calls["request"][1].prompt == prompt
    assert calls["init"][2] == {
        "configuration": configuration,
        "runtime_qualification": runtime_qualifications,
        "admission_profile": admission_profile,
        "workload_demand": workload_demands,
    }


@pytest.mark.parametrize("confirmation", [None, "CALIBRATE text abc123"])
def test_calibrate_command_uses_challenge_or_exact_confirmation_without_printing_prompt(
    tmp_path, monkeypatch, capsys, confirmation
):
    import json
    import sys
    from types import ModuleType

    from media_generation.cli import main
    import media_generation.cli as cli_module

    prompt = "private calibration prompt"
    request_file = tmp_path / "request.json"
    request_file.write_text(
        json.dumps({"kind": "text", "prompt": prompt}), encoding="utf-8"
    )
    output_directory = tmp_path / "private-stage"
    calls = {}

    class FakeInferenceService:
        def __init__(self, *, database_path, output_directory, **options):
            calls["init"] = (database_path, output_directory, options)

        def calibration_challenge(
            self, request, *, idempotency_key, deadline_seconds
        ):
            calls["challenge"] = (idempotency_key, request, deadline_seconds)
            return {
                "status": "confirmation_required",
                "confirmation": "CALIBRATE text abc123",
                "workload_sha256": "safe-digest",
            }

        def calibrate(
            self, idempotency_key, request, *, confirmation, deadline_seconds
        ):
            calls["calibrate"] = (
                idempotency_key, request, confirmation, deadline_seconds
            )
            return {"status": "calibration_complete", "job_id": "job-1"}

    module = ModuleType("media_generation.inference_service")
    module.InferenceService = FakeInferenceService
    monkeypatch.setitem(sys.modules, "media_generation.inference_service", module)
    configuration = object()
    admission_profile = object()
    runtime_qualifications = {InferenceKind.TEXT: object()}
    workload_demands = {InferenceKind.TEXT: object()}
    trusted_evidence = object()
    monkeypatch.setattr(
        cli_module, "_load_llama_cpp_configuration", lambda _: configuration
    )
    monkeypatch.setattr(
        cli_module, "load_admission_profile", lambda *_: admission_profile
    )
    monkeypatch.setattr(
        cli_module, "_load_runtime_qualifications", lambda _: runtime_qualifications
    )
    monkeypatch.setattr(
        cli_module, "_load_inference_workload_demands", lambda _: workload_demands
    )
    monkeypatch.setattr(
        cli_module, "parse_trusted_evidence", lambda _: trusted_evidence
    )

    arguments = [
        "inference", "calibrate", "--db", str(tmp_path / "jobs.sqlite"),
        "--output-dir", str(output_directory), "--idempotency-key", "calibration-1",
        "--request-file", str(request_file), "--deadline-seconds", "45",
        "--runtime-config", "runtime.json", "--runtime-qualification",
        "qualification.json", "--candidate", "candidate.json",
        "--trusted-evidence", "trusted.json", "--inventory-report", "inventory.json",
        "--admission-policy", "policy.json", "--workload-demands", "demands.json",
    ]
    if confirmation is not None:
        arguments.extend(["--confirm", confirmation])

    exit_code = main(arguments)

    output = capsys.readouterr().out
    assert calls["init"][1] == output_directory
    assert calls["init"][2]["candidate_declaration_path"] == cli_module.Path(
        "candidate.json"
    )
    if confirmation is None:
        assert exit_code == 0
        assert "confirmation_required" in output
        assert prompt not in output
        assert json.loads(output)["confirmation"] == "CALIBRATE text abc123"
        assert calls["challenge"][0] == "calibration-1"
        assert calls["challenge"][1].prompt == prompt
        assert calls["challenge"][2] == 45
        assert "calibrate" not in calls
    else:
        assert exit_code == 0
        assert prompt not in output
        assert calls["calibrate"][0] == "calibration-1"
        assert calls["calibrate"][1].prompt == prompt
        assert calls["calibrate"][2:] == (confirmation, 45)
        assert json.loads(output)["job_id"] == "job-1"


def test_inference_json_loader_reads_only_one_byte_past_its_limit(
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from pathlib import Path

    from media_generation.cli import _load_inference_json_object
    from media_generation.errors import InputValidationError

    limit = 256 * 1024
    source = tmp_path / "oversized.json"
    source.write_bytes(b"x" * (limit + 1))
    read_sizes: list[int] = []
    original_open = Path.open

    class TrackingReader:
        def __init__(self, handle) -> None:
            self.handle = handle

        def __enter__(self):
            return self

        def __exit__(self, *_args) -> None:
            self.handle.close()

        def read(self, size: int = -1) -> bytes:
            read_sizes.append(size)
            return self.handle.read(size)

    def tracked_open(path, mode="r", *args, **kwargs):
        return TrackingReader(original_open(path, mode, *args, **kwargs))

    monkeypatch.setattr(Path, "open", tracked_open)
    with pytest.raises(InputValidationError, match="size limit"):
        _load_inference_json_object(source, "inference configuration")

    assert read_sizes == [limit + 1]
