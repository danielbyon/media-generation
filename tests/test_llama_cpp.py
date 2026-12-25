"""Contracts for a direct local llama.cpp invocation."""

from __future__ import annotations

import hashlib
import json
import os
import stat
import sys
from types import SimpleNamespace
from dataclasses import replace
from pathlib import Path

import pytest

from media_generation import llama_cpp
from media_generation.inference import (
    CHARACTER_ANALYSIS_CONTRACT_ID,
    SCENE_PLANNING_CONTRACT_ID,
    InferenceKind,
    ResponseCategory,
    response_contract,
    response_contract_identity_sha256,
    response_schema,
    render_prompt,
)
from media_generation.privacy import (
    LLAMA_CPP_ADAPTER_ID,
    LLAMA_CPP_CONFIGURATION_VERSION,
    LLAMA_CPP_SOURCE_VERSION,
    LLAMA_CPP_TOOL_ID,
    PrivacyControl,
    application_privacy_profile,
    invocation_privacy_settings,
)
from media_generation.supervisor import (
    ExecutionEvidenceAuthority,
    LaunchFact,
    ProcessObservation,
    ProcessSupervisor,
)


def _write_file(path: Path, contents: bytes) -> str:
    path.write_bytes(contents)
    return hashlib.sha256(contents).hexdigest()


def _configuration(
    root: Path,
    *,
    executable: Path | None = None,
    max_tokens: int = 512,
    context_tokens: int | None = None,
    image_min_tokens: int | None = None,
    image_max_tokens: int | None = None,
    coordinate_convention: str | None = None,
    hardware_fingerprint_sha256: str | None = None,
    metal_device: str | None = None,
    token_counter_executable_path: Path | None = None,
) -> llama_cpp.LlamaCppConfiguration:
    root.mkdir(parents=True, exist_ok=True)
    executable = executable or root / "mtmd-cli"
    if not executable.exists():
        _write_file(executable, b"fake runtime binary")
    model_path = root / "language-model.gguf"
    projector_path = root / "vision-projector.gguf"
    model_hash = _write_file(model_path, b"fake model bytes")
    projector_hash = _write_file(projector_path, b"fake projector bytes")
    return llama_cpp.LlamaCppConfiguration(
        executable_path=executable,
        model_component=llama_cpp.LlamaCppComponent(
            role="checkpoint", path=model_path, sha256=model_hash
        ),
        projector_component=llama_cpp.LlamaCppComponent(
            role="vision_encoder", path=projector_path, sha256=projector_hash
        ),
        token_counter_executable_path=token_counter_executable_path,
        max_tokens=max_tokens,
        hardware_fingerprint_sha256=hardware_fingerprint_sha256,
        **(
            {"context_tokens": context_tokens}
            if context_tokens is not None
            else {}
        ),
        **(
            {"image_min_tokens": image_min_tokens}
            if image_min_tokens is not None
            else {}
        ),
        **(
            {"image_max_tokens": image_max_tokens}
            if image_max_tokens is not None
            else {}
        ),
        **(
            {"coordinate_convention": coordinate_convention}
            if coordinate_convention is not None
            else {}
        ),
        **({"metal_device": metal_device} if metal_device is not None else {}),
    )


def _request(
    kind: InferenceKind = InferenceKind.TEXT,
    *,
    image_path: Path | None = None,
) -> llama_cpp.LlamaCppRequest:
    return llama_cpp.LlamaCppRequest(
        kind=kind,
        prompt="Describe the provided input.",
        image_path=image_path,
    )


def _digest(label: str) -> str:
    return hashlib.sha256(label.encode("utf-8")).hexdigest()


def _qualification(
    config: llama_cpp.LlamaCppConfiguration,
    prepared: llama_cpp.PreparedInvocation,
    *,
    model_hash: str | None = None,
    contract_id: str | None = None,
) -> llama_cpp.RuntimeQualification:
    contract = response_contract(prepared.request.kind, contract_id)
    source_version = llama_cpp._source_version_for(
        prepared.request.kind, contract_id
    )
    actual_binary_hash = hashlib.sha256(config.executable_path.read_bytes()).hexdigest()
    model_hash = model_hash or config.model_component.sha256
    host_hash = config.hardware_fingerprint_sha256 or _digest("qualified host")
    return llama_cpp.RuntimeQualification(
        build=llama_cpp.RuntimeBuildEvidence(
            executable_path=config.executable_path,
            source_version=source_version,
            binary_sha256=actual_binary_hash,
            build_id="synthetic-test-build",
            evidence_sha256=_digest("build record"),
        ),
        response_stream=llama_cpp.ResponseStreamVerification(
            executable_sha256=actual_binary_hash,
            source_version=source_version,
            model_sha256=model_hash,
            projector_sha256=config.projector_component.sha256,
            inference_kind=prepared.request.kind,
            schema_sha256=contract["schema_sha256"],
            stdout_contract="single-json-document",
            stderr_contract="diagnostics-only",
            evidence_sha256=_digest("stream record"),
            contract_id=contract_id,
            response_contract_identity_sha256=response_contract_identity_sha256(
                prepared.request.kind, contract_id
            ),
        ),
        hardware=llama_cpp.HardwareCompatibilityEvidence(
            executable_sha256=actual_binary_hash,
            model_sha256=config.model_component.sha256,
            projector_sha256=config.projector_component.sha256,
            hardware_fingerprint_sha256=host_hash,
            assessment="compatible",
            evidence_sha256=_digest("hardware record"),
        ),
        resources=llama_cpp.ResourceDemandEvidence(
            executable_sha256=actual_binary_hash,
            model_sha256=config.model_component.sha256,
            projector_sha256=config.projector_component.sha256,
            hardware_fingerprint_sha256=host_hash,
            max_tokens=config.max_tokens,
            context_tokens=config.context_tokens,
            max_image_pixels=(
                8_388_608 if prepared.request.kind is InferenceKind.VISION else None
            ),
            image_min_tokens=config.image_min_tokens,
            image_max_tokens=config.image_max_tokens,
            coordinate_convention=config.coordinate_convention,
            measured_peak_bytes=768,
            available_memory_bytes=1024,
            evidence_sha256=_digest("resource record"),
        ),
    )


class _RecordingAuthority(ExecutionEvidenceAuthority):
    def __init__(self) -> None:
        self._attempt_id = "fake-child-attempt"
        self.launches: list[LaunchFact] = []
        self.observations: list[ProcessObservation] = []

    @property
    def attempt_id(self) -> str:
        return self._attempt_id

    def verify_current(self) -> bool:
        return True

    def record_launch(self, fact: LaunchFact) -> None:
        self.launches.append(fact)

    def record_observation(self, fact: ProcessObservation) -> None:
        self.observations.append(fact)


def test_supervisor_checks_stop_request_before_spawning_a_child(tmp_path: Path) -> None:
    marker = tmp_path / "spawned"
    argv = (
        sys.executable,
        "-c",
        f"from pathlib import Path; Path({str(marker)!r}).write_text('started')",
    )
    authority = _RecordingAuthority()
    supervisor = ProcessSupervisor(
        authority,
        expected_argv=argv,
        expected_environment={},
        stop_requested=lambda: True,
    )

    with pytest.raises(TimeoutError, match="before child start"):
        supervisor.run(argv, env={}, cwd=tmp_path)

    assert not marker.exists()
    assert authority.launches == []
    assert authority.observations == []


def test_application_configuration_binds_identity_privacy_and_components(
    tmp_path: Path,
) -> None:
    config = _configuration(
        tmp_path, hardware_fingerprint_sha256=_digest("qualified host")
    )
    with llama_cpp.private_workspace(tmp_path) as workspace:
        prepared = llama_cpp.prepare_invocation(
            config, _request(), workspace=workspace
        )

        configuration = prepared.configuration

    assert "Describe the provided input." not in json.dumps(configuration)
    assert "Describe the provided input." not in repr(prepared)
    assert prepared.adapter_id == LLAMA_CPP_ADAPTER_ID
    assert configuration["backend_kind"] == "local-inference"
    assert configuration["invocation_contract"] == "llama-cpp-mtmd-exec-v1"
    assert configuration["cli_contract"] == "mtmd-cli-single-turn/v1"
    assert configuration["configuration_version"] == LLAMA_CPP_CONFIGURATION_VERSION
    assert configuration["engine"] == {
        "id": LLAMA_CPP_TOOL_ID,
        "version": LLAMA_CPP_SOURCE_VERSION,
    }
    assert configuration["privacy"] == invocation_privacy_settings(
        prepared.argv, prepared.environment
    )
    assert set(configuration["privacy"]) == {control.value for control in PrivacyControl}
    assert all(value is False for value in configuration["privacy"].values())
    assert configuration["components"]["model"] == {
        "role": "checkpoint",
        "path": str(config.model_component.path),
        "sha256": config.model_component.sha256,
    }
    assert configuration["components"]["projector"] == {
        "role": "vision_encoder",
        "path": str(config.projector_component.path),
        "sha256": config.projector_component.sha256,
    }
    assert configuration["dispatch_readiness"] == "requires-evidence"
    profile = application_privacy_profile(prepared.adapter_id, configuration)
    assert profile.tool_id == LLAMA_CPP_TOOL_ID
    assert profile.tool_version == LLAMA_CPP_SOURCE_VERSION
    assert profile.configuration_version == LLAMA_CPP_CONFIGURATION_VERSION
    assert configuration["responses"]["text"]["prompt_version"] == (
        "llama.cpp-mtmd-prompt/v1"
    )


def test_text_invocation_uses_private_files_offline_schema_and_finite_cap(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = _configuration(tmp_path, max_tokens=384)
    monkeypatch.setenv("LEAKED_PARENT_SETTING", "must-not-reach-child")

    with llama_cpp.private_workspace(tmp_path) as workspace:
        prepared = llama_cpp.prepare_invocation(
            config, _request(), workspace=workspace
        )

        argv = list(prepared.argv)
        assert "Describe the provided input." not in argv
        assert "--single-turn" not in argv
        assert prepared.configuration["engine"]["version"] == LLAMA_CPP_SOURCE_VERSION
        assert argv[argv.index("--file") + 1] == str(workspace / "prompt.txt")
        assert (workspace / "prompt.txt").read_text(encoding="utf-8") == (
            "Describe the provided input."
        )
        schema_path = Path(argv[argv.index("--json-schema-file") + 1])
        assert json.loads(schema_path.read_text(encoding="utf-8")) == response_schema(
            InferenceKind.TEXT
        )
        assert "--offline" in argv
        assert "--no-perf" in argv
        assert "--n-gpu-layers" not in argv
        assert "--device" not in argv
        assert "--mmproj-offload" not in argv
        assert argv[argv.index("--predict") + 1] == "384"
        assert argv[argv.index("--ctx-size") + 1] == "4096"
        assert "--image-min-tokens" not in argv
        assert "--image-max-tokens" not in argv
        assert "--image" not in argv
        assert prepared.environment == {
            "PATH": os.defpath,
            "LLAMA_OFFLINE": "1",
            "LC_ALL": "C",
        }
        assert prepared.configuration["runtime"] == {
            "executable_path": str(config.executable_path)
        }
        assert prepared.configuration["context_tokens"] == 4096
        assert prepared.configuration["image_limits"] == {"max_pixels": None}
        assert "vision_coordinate_convention" not in prepared.configuration
        assert "LEAKED_PARENT_SETTING" not in prepared.environment
        assert all(value is False for value in prepared.configuration["privacy"].values())
        assert stat.S_IMODE(workspace.stat().st_mode) == 0o700
        assert stat.S_IMODE((workspace / "prompt.txt").stat().st_mode) == 0o600
        assert stat.S_IMODE(schema_path.stat().st_mode) == 0o600

        contract = response_contract(InferenceKind.TEXT)
        assert prepared.schema_sha256 == contract["schema_sha256"]


def test_private_workspace_cleanup_removes_runtime_cache_content(tmp_path: Path) -> None:
    workspace_path: Path
    with llama_cpp.private_workspace(tmp_path) as workspace:
        workspace_path = workspace
        cache_directory = workspace / ".llama-cache"
        cache_directory.mkdir(mode=0o700)
        (cache_directory / "legacy-cache-entry").write_text(
            "private cache content", encoding="utf-8"
        )

    assert not workspace_path.exists()


def test_qwen_configuration_binds_vision_context_tokens_and_coordinate_mode(
    tmp_path: Path,
) -> None:
    from PIL import Image

    image_path = tmp_path / "full-limit.png"
    Image.new("RGB", (4096, 2048), color="white").save(image_path)
    config = _configuration(
        tmp_path / "qwen-runtime",
        context_tokens=8192,
        image_min_tokens=1024,
        image_max_tokens=4096,
        coordinate_convention="processed-image-pixels",
        hardware_fingerprint_sha256=_digest("qualified host"),
    )

    with llama_cpp.private_workspace(tmp_path) as workspace:
        prepared = llama_cpp.prepare_invocation(
            config,
            _request(InferenceKind.VISION, image_path=image_path),
            workspace=workspace,
        )

    argv = list(prepared.argv)
    assert argv[argv.index("--ctx-size") + 1] == "8192"
    assert argv[argv.index("--image-min-tokens") + 1] == "1024"
    assert argv[argv.index("--image-max-tokens") + 1] == "4096"
    assert argv[argv.index("--predict") + 1] == "512"
    assert prepared.processed_image_geometry is not None
    assert (
        prepared.processed_image_geometry.canvas_width,
        prepared.processed_image_geometry.canvas_height,
        prepared.processed_image_geometry.grid_width,
        prepared.processed_image_geometry.grid_height,
    ) == (2520, 1260, 90, 45)
    assert prepared.configuration["context_tokens"] == 8192
    assert prepared.configuration["image_limits"] == {
        "max_pixels": 8_388_608,
        "min_tokens": 1024,
        "max_tokens": 4096,
    }
    assert prepared.configuration["vision_coordinate_convention"] == (
        "processed-image-pixels"
    )
    assert set(prepared.configuration["privacy"]) == {
        control.value for control in PrivacyControl
    }
    assert all(value is False for value in prepared.configuration["privacy"].values())


def test_qwen_character_analysis_revalidates_geometry_and_contract_response(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from PIL import Image

    image_path = tmp_path / "character-reference.png"
    with Image.new("RGB", (1600, 900), color="white") as image:
        image.save(image_path, format="PNG")
    configuration = _configuration(
        tmp_path / "qwen-character-runtime",
        context_tokens=8192,
        image_min_tokens=1024,
        image_max_tokens=4096,
        coordinate_convention="processed-image-pixels",
        hardware_fingerprint_sha256=_digest("qualified host"),
    )
    request = llama_cpp.LlamaCppRequest(
        kind=InferenceKind.VISION,
        prompt="Describe visible character traits in this reference image.",
        image_path=image_path,
        contract_id=CHARACTER_ANALYSIS_CONTRACT_ID,
    )

    with llama_cpp.private_workspace(tmp_path) as workspace:
        prepared = llama_cpp.prepare_invocation(
            configuration, request, workspace=workspace
        )
        assert prepared.processed_image_geometry is not None
        llama_cpp._validate_prepared_invocation(prepared)

        response = json.dumps(
            {
                "status": "ok",
                "traits": [
                    {
                        "key": "Coat color",
                        "value": "white",
                        "observation": "White fur is visible across the chest.",
                        "uncertainty_note": "The background lighting may affect shade.",
                    }
                ],
            }
        ).encode("utf-8")
        captured = SimpleNamespace(
            observation=SimpleNamespace(stdout_bytes=len(response), exit_code=0),
            stdout_prefix=response,
        )
        monkeypatch.setattr(
            llama_cpp,
            "_validate_qwen_vision_response",
            lambda *_args, **_kwargs: pytest.fail(
                "character analysis must use its versioned response validator"
            ),
        )

        result = llama_cpp._validate_captured(prepared, captured)

    assert result.category is ResponseCategory.VALID_OUTPUT
    assert isinstance(result.value, dict)
    assert result.value["traits"][0]["key"] == "Coat color"


def test_qwen_character_qualification_rejects_a_different_prompt_identity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from PIL import Image

    image_path = tmp_path / "character-reference.png"
    with Image.new("RGB", (1600, 900), color="white") as image:
        image.save(image_path, format="PNG")
    configuration = _configuration(
        tmp_path / "qwen-character-runtime",
        context_tokens=8192,
        image_min_tokens=1024,
        image_max_tokens=4096,
        coordinate_convention="processed-image-pixels",
    )
    request = llama_cpp.LlamaCppRequest(
        kind=InferenceKind.VISION,
        prompt="Describe visible character traits in this reference image.",
        image_path=image_path,
        contract_id=CHARACTER_ANALYSIS_CONTRACT_ID,
    )

    with llama_cpp.private_workspace(tmp_path) as workspace:
        prepared = llama_cpp.prepare_invocation(
            configuration, request, workspace=workspace
        )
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

    with pytest.raises(
        llama_cpp.RuntimeQualificationError,
        match="response stream evidence does not match invocation",
    ):
        qualification.require_for(configuration, prepared)

    with pytest.raises(
        llama_cpp.RuntimeQualificationError,
        match="response stream evidence does not match invocation",
    ):
        qualification.require_for_admission(
            configuration, InferenceKind.VISION, CHARACTER_ANALYSIS_CONTRACT_ID
        )


def test_qwen_preprocessing_geometry_tracks_aligned_canvas_and_padding() -> None:
    full_fixture = llama_cpp.qwen_processed_image_geometry(4096, 2048)
    square = llama_cpp.qwen_processed_image_geometry(2048, 2048)
    off_ratio = llama_cpp.qwen_processed_image_geometry(2560, 1440)

    assert (full_fixture.canvas_width, full_fixture.canvas_height) == (2520, 1260)
    assert (full_fixture.content_width, full_fixture.content_height) == (2520, 1260)
    assert (full_fixture.padding_left, full_fixture.padding_top) == (0, 0)
    assert (full_fixture.grid_width, full_fixture.grid_height) == (90, 45)
    assert full_fixture.merged_image_tokens == 4050

    for geometry in (square, off_ratio):
        assert geometry.canvas_width % 28 == 0
        assert geometry.canvas_height % 28 == 0
        assert geometry.merged_image_tokens == geometry.grid_width * geometry.grid_height
        assert geometry.content_width <= geometry.canvas_width
        assert geometry.content_height <= geometry.canvas_height

    assert off_ratio.padding_top > 0


def test_qwen_adapter_normalizes_pixel_boxes_and_preserves_refusals() -> None:
    from media_generation import llama_cpp

    raw_response = json.dumps(
        {
            "status": "ok",
            "observations": [
                {"label": "box", "normalized_box": [252, 126, 756, 378]}
            ],
        }
    )
    geometry = llama_cpp.qwen_processed_image_geometry(4096, 2048)

    normalized = llama_cpp._validate_qwen_vision_response(
        raw_response, geometry=geometry
    )
    refusal = llama_cpp._validate_qwen_vision_response(
        '{"status":"refused","reason":"not visible"}',
        geometry=geometry,
    )
    malformed = llama_cpp._validate_qwen_vision_response(
        "not-json",
        geometry=geometry,
    )

    assert normalized.category is ResponseCategory.VALID_OUTPUT
    assert normalized.value == {
        "status": "ok",
        "observations": [
            {"label": "box", "normalized_box": [0.1, 0.1, 0.3, 0.3]}
        ],
    }
    assert refusal.category is ResponseCategory.REFUSAL
    assert refusal.value == {"status": "refused", "reason": "not visible"}
    assert malformed.category is ResponseCategory.MALFORMED_JSON_UNKNOWN_TERMINATION


@pytest.mark.parametrize(
    ("width", "height", "padding_axis"),
    [
        (2560, 1440, "vertical"),
        (1440, 2560, "horizontal"),
    ],
)
def test_qwen_adapter_removes_centered_padding_before_normalizing_boxes(
    width: int,
    height: int,
    padding_axis: str,
) -> None:
    from media_generation import llama_cpp

    geometry = llama_cpp.qwen_processed_image_geometry(width, height)
    assert (
        geometry.padding_top > 0
        if padding_axis == "vertical"
        else geometry.padding_left > 0
    )
    box = [
        geometry.padding_left + geometry.content_width * 0.1,
        geometry.padding_top + geometry.content_height * 0.2,
        geometry.padding_left + geometry.content_width * 0.9,
        geometry.padding_top + geometry.content_height * 0.8,
    ]
    raw_response = json.dumps(
        {
            "status": "ok",
            "observations": [{"label": "box", "normalized_box": box}],
        }
    )

    result = llama_cpp._validate_qwen_vision_response(
        raw_response, geometry=geometry
    )

    assert result.category is ResponseCategory.VALID_OUTPUT
    assert result.value is not None
    assert result.value["observations"][0]["normalized_box"] == pytest.approx(
        [0.1, 0.2, 0.9, 0.8]
    )


@pytest.mark.parametrize(
    ("width", "height", "box"),
    [
        (2560, 1440, [10, 0, 100, 100]),
        (1440, 2560, [0, 10, 100, 100]),
    ],
)
def test_qwen_adapter_rejects_boxes_that_enter_padding(
    width: int,
    height: int,
    box: list[int],
) -> None:
    from media_generation import llama_cpp

    geometry = llama_cpp.qwen_processed_image_geometry(width, height)
    raw_response = json.dumps(
        {
            "status": "ok",
            "observations": [{"label": "box", "normalized_box": box}],
        }
    )

    result = llama_cpp._validate_qwen_vision_response(
        raw_response, geometry=geometry
    )

    assert result.category is ResponseCategory.SEMANTIC_REJECTION


@pytest.mark.parametrize(
    "box",
    [
        [-1, 0, 100, 100],
        [0, 0, 2521, 1260],
        [252, 126, 0, 0],
        [0, 0, 0, 126],
        [0, 0, float("nan"), 126],
    ],
)
def test_qwen_adapter_rejects_invalid_processed_image_pixels(box: list[float]) -> None:
    from media_generation import llama_cpp

    geometry = llama_cpp.qwen_processed_image_geometry(4096, 2048)
    result = llama_cpp._validate_qwen_vision_response(
        json.dumps(
            {
                "status": "ok",
                "observations": [{"label": "box", "normalized_box": box}],
            },
            allow_nan=True,
        ),
        geometry=geometry,
    )

    assert result.category is ResponseCategory.SEMANTIC_REJECTION
    assert result.value is not None


def test_qwen_adapter_rejects_integer_coordinate_that_overflows_float() -> None:
    from media_generation import llama_cpp

    geometry = llama_cpp.qwen_processed_image_geometry(4096, 2048)
    raw_response = json.dumps(
        {
            "status": "ok",
            "observations": [
                {
                    "label": "box",
                    "normalized_box": [10**1000, 0, 126, 126],
                }
            ],
        }
    )

    result = llama_cpp._validate_qwen_vision_response(
        raw_response,
        geometry=geometry,
    )

    assert result.category is ResponseCategory.SEMANTIC_REJECTION
    assert result.value is not None


def test_qwen_context_bound_covers_template_image_markers_and_output(
    tmp_path: Path,
) -> None:
    from PIL import Image

    from media_generation import llama_cpp
    from media_generation.llama_cpp import LlamaCppRequest

    image_path = tmp_path / "full-limit.png"
    Image.new("RGB", (4096, 2048), color="white").save(image_path)
    config = _configuration(
        tmp_path / "qwen-context",
        context_tokens=8192,
        max_tokens=512,
        image_min_tokens=1024,
        image_max_tokens=4096,
        coordinate_convention="processed-image-pixels",
    )
    prompt = "Identify each visible shape and return its box."
    with llama_cpp.private_workspace(tmp_path) as workspace:
        prepared = llama_cpp.prepare_invocation(
            config,
            LlamaCppRequest(InferenceKind.VISION, prompt, image_path),
            workspace=workspace,
        )

    assert prepared.processed_image_geometry is not None
    assert llama_cpp._qwen_context_token_upper_bound(prepared) == (
        len(prompt.encode("utf-8"))
        + 1024
        + len("<__media__>".encode("utf-8"))
        + 2
        + prepared.processed_image_geometry.merged_image_tokens
        + 1
        + config.max_tokens
    )
    assert (
        llama_cpp._qwen_context_token_upper_bound(prepared)
        <= config.context_tokens
    )


def test_metal_invocation_pins_device_and_offloads_model_and_projector(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    for name in (
        "HOME",
        "XDG_CACHE_HOME",
        "HF_HOME",
        "HUGGINGFACE_HUB_CACHE",
        "LLAMA_CACHE",
        "AWS_SECRET_ACCESS_KEY",
        "HTTPS_PROXY",
        "LEAKED_PARENT_SETTING",
    ):
        monkeypatch.setenv(name, "/ambient/value")
    config = _configuration(
        tmp_path,
        hardware_fingerprint_sha256=_digest("qualified Mac"),
        metal_device="MTL0",
    )

    with llama_cpp.private_workspace(tmp_path) as workspace:
        prepared = llama_cpp.prepare_invocation(
            config, _request(), workspace=workspace
        )

    argv = list(prepared.argv)
    assert argv[1:7] == [
        "--model",
        str(config.model_component.path),
        "--mmproj",
        str(config.projector_component.path),
        "--ctx-size",
        str(config.context_tokens),
    ]
    assert argv[argv.index("--n-gpu-layers") + 1] == "all"
    assert argv[argv.index("--device") + 1] == "MTL0"
    assert "--mmproj-offload" in argv
    assert argv[argv.index("--log-verbosity") + 1] == "3"
    assert prepared.configuration["runtime"]["metal_device"] == "MTL0"
    assert prepared.environment == {
        "PATH": os.defpath,
        "LLAMA_OFFLINE": "1",
        "LC_ALL": "C",
        "LLAMA_CACHE": ".llama-cache",
    }
    assert prepared.configuration["runtime"]["cache_directory"] == ".llama-cache"
    assert all(value is False for value in prepared.configuration["privacy"].values())


@pytest.mark.parametrize("cache_value", ["/private/shared-cache", "../shared-cache"])
def test_llama_cache_privacy_classification_rejects_unowned_locations(
    cache_value: str,
) -> None:
    argv = ("llama-mtmd-cli", "--offline")
    environment = {
        "PATH": os.defpath,
        "LLAMA_OFFLINE": "1",
        "LC_ALL": "C",
        "LLAMA_CACHE": cache_value,
    }

    settings = invocation_privacy_settings(
        argv, environment, allow_owned_llama_cache=True
    )

    assert all(value is None for value in settings.values())


def test_llama_cache_privacy_classification_accepts_only_owned_relative_path() -> None:
    argv = ("llama-mtmd-cli", "--offline")
    environment = {
        "PATH": os.defpath,
        "LLAMA_OFFLINE": "1",
        "LC_ALL": "C",
        "LLAMA_CACHE": ".llama-cache",
    }

    settings = invocation_privacy_settings(
        argv, environment, allow_owned_llama_cache=True
    )

    assert all(value is False for value in settings.values())


def test_vision_invocation_passes_only_a_local_image_path(tmp_path: Path) -> None:
    config = _configuration(tmp_path)
    image_path = tmp_path / "input.png"
    image_path.write_bytes(b"fake image bytes")

    with llama_cpp.private_workspace(tmp_path) as workspace:
        prepared = llama_cpp.prepare_invocation(
            config,
            _request(InferenceKind.VISION, image_path=image_path),
            workspace=workspace,
        )

        assert "--single-turn" not in prepared.argv
        assert prepared.argv[prepared.argv.index("--mmproj") + 1] == str(
            config.projector_component.path
        )
        assert prepared.argv[prepared.argv.index("--image") + 1] == str(image_path)
        prompt_path = prepared.argv[prepared.argv.index("--file") + 1]
        schema_path = Path(
            prepared.argv[prepared.argv.index("--json-schema-file") + 1]
        )
        assert prepared.argv == (
            str(config.executable_path),
            "--model",
            str(config.model_component.path),
            "--mmproj",
            str(config.projector_component.path),
            "--ctx-size",
            str(config.context_tokens),
            "--offline",
            "--file",
            prompt_path,
            "--json-schema-file",
            str(schema_path),
            "--predict",
            str(config.max_tokens),
            "--no-perf",
            "--image",
            str(image_path),
        )
        assert json.loads(schema_path.read_text(encoding="utf-8")) == response_schema(
            InferenceKind.VISION
        )


def test_preparation_rechecks_model_and_projector_component_hashes(
    tmp_path: Path,
) -> None:
    config = _configuration(tmp_path)
    config.model_component.path.write_bytes(b"changed model bytes")
    config.projector_component.path.write_bytes(b"changed projector bytes")

    with llama_cpp.private_workspace(tmp_path) as workspace:
        with pytest.raises(ValueError, match="component hash"):
            llama_cpp.prepare_invocation(config, _request(), workspace=workspace)


@pytest.mark.parametrize("max_tokens", [0, -1, True, 513, 8193])
def test_configuration_rejects_unbounded_or_invalid_token_limits(
    tmp_path: Path, max_tokens: int
) -> None:
    with pytest.raises(ValueError, match="max_tokens"):
        _configuration(tmp_path, max_tokens=max_tokens)


@pytest.mark.parametrize(
    ("context_tokens", "image_min_tokens", "image_max_tokens", "message"),
    [
        (4097, None, None, "context_tokens"),
        (8193, 1024, 4096, "context_tokens"),
        (4096, 1023, 4096, "image_min_tokens"),
        (8192, 1024, 4097, "image_max_tokens"),
        (8192, 4097, 4096, "image_min_tokens"),
        (8192, 2048, 1024, "image_min_tokens cannot exceed image_max_tokens"),
    ],
)
def test_configuration_rejects_context_and_qwen_image_bounds_outside_policy(
    tmp_path: Path,
    context_tokens: int,
    image_min_tokens: int | None,
    image_max_tokens: int | None,
    message: str,
) -> None:
    is_qwen = image_min_tokens is not None or image_max_tokens is not None
    with pytest.raises(ValueError, match=message):
        _configuration(
            tmp_path,
            context_tokens=context_tokens,
            image_min_tokens=image_min_tokens,
            image_max_tokens=image_max_tokens,
            coordinate_convention=(
                "processed-image-pixels" if is_qwen else None
            ),
        )


def test_runtime_configuration_binds_context_and_image_bounds(tmp_path: Path) -> None:
    config = _configuration(tmp_path, max_tokens=512)
    image_path = tmp_path / "image.png"
    image_path.write_bytes(b"synthetic image")
    cases = (
        (_request(), None),
        (
            llama_cpp.LlamaCppRequest(
                InferenceKind.VISION,
                "Describe the provided input.",
                image_path=image_path,
            ),
            8_388_608,
        ),
    )

    for request, expected_pixels in cases:
        with llama_cpp.private_workspace(tmp_path) as workspace:
            prepared = llama_cpp.prepare_invocation(
                config, request, workspace=workspace
            )

        assert "--ctx-size" in prepared.argv
        assert prepared.argv[prepared.argv.index("--ctx-size") + 1] == "4096"
        assert prepared.configuration["context_tokens"] == 4096
        assert prepared.configuration["image_limits"] == {
            "max_pixels": expected_pixels
        }
        assert prepared.configuration["generation"] == {"max_tokens": 512}


@pytest.mark.parametrize(
    ("context_tokens", "max_tokens"),
    [(2048, 512), (4096, 256)],
)
def test_scene_planning_rejects_nonqualified_context_and_output_profiles(
    tmp_path: Path,
    context_tokens: int,
    max_tokens: int,
) -> None:
    config = _configuration(
        tmp_path,
        context_tokens=context_tokens,
        max_tokens=max_tokens,
    )
    request = replace(_request(), contract_id=SCENE_PLANNING_CONTRACT_ID)

    with llama_cpp.private_workspace(tmp_path) as workspace:
        with pytest.raises(
            ValueError,
            match="scene planning requires exactly 4096 context tokens and 512 output tokens",
        ):
            llama_cpp.prepare_invocation(config, request, workspace=workspace)


def test_scene_planning_uses_exact_profile_and_generic_text_keeps_lower_limits(
    tmp_path: Path,
) -> None:
    planning = _configuration(tmp_path / "planning")
    planning_request = replace(
        _request(),
        contract_id=SCENE_PLANNING_CONTRACT_ID,
    )
    with llama_cpp.private_workspace(tmp_path) as workspace:
        planning_invocation = llama_cpp.prepare_invocation(
            planning,
            planning_request,
            workspace=workspace,
        )

    assert planning_invocation.configuration["context_tokens"] == 4096
    assert planning_invocation.configuration["generation"] == {"max_tokens": 512}

    generic = _configuration(
        tmp_path / "generic",
        context_tokens=2048,
        max_tokens=256,
    )
    with llama_cpp.private_workspace(tmp_path) as workspace:
        generic_invocation = llama_cpp.prepare_invocation(
            generic,
            _request(),
            workspace=workspace,
        )

    assert generic_invocation.configuration["context_tokens"] == 2048
    assert generic_invocation.configuration["generation"] == {"max_tokens": 256}


def test_qualification_rejects_resource_evidence_for_other_context_or_image_limit(
    tmp_path: Path,
) -> None:
    config = _configuration(tmp_path, max_tokens=512)
    request = _request()
    with llama_cpp.private_workspace(tmp_path) as workspace:
        prepared = llama_cpp.prepare_invocation(config, request, workspace=workspace)
    qualification = _qualification(config, prepared)

    bad_context = replace(
        qualification,
        resources=replace(qualification.resources, context_tokens=2048),
    )
    with pytest.raises(llama_cpp.RuntimeQualificationError):
        bad_context.require_for(config, prepared)

    bad_pixels = replace(
        qualification,
        resources=replace(qualification.resources, max_image_pixels=8_388_608),
    )
    with pytest.raises(llama_cpp.RuntimeQualificationError):
        bad_pixels.require_for(config, prepared)


def test_metal_qualification_binds_build_support_and_selected_device(
    tmp_path: Path,
) -> None:
    config = _configuration(
        tmp_path,
        hardware_fingerprint_sha256=_digest("qualified Mac"),
        metal_device="MTL0",
    )
    with llama_cpp.private_workspace(tmp_path) as workspace:
        prepared = llama_cpp.prepare_invocation(config, _request(), workspace=workspace)
    baseline = _qualification(config, prepared)
    metal_build = replace(baseline.build, metal_enabled=True)
    matching_hardware = replace(baseline.hardware, metal_device="MTL0")
    qualified = replace(
        baseline, build=metal_build, hardware=matching_hardware
    )

    qualified.require_for(config, prepared)

    wrong_device = replace(
        qualified, hardware=replace(matching_hardware, metal_device="Metal1")
    )
    with pytest.raises(llama_cpp.RuntimeQualificationError, match="Metal"):
        wrong_device.require_for(config, prepared)

    non_metal_build = replace(
        qualified, build=replace(metal_build, metal_enabled=False)
    )
    with pytest.raises(llama_cpp.RuntimeQualificationError, match="Metal"):
        non_metal_build.require_for(config, prepared)


def test_static_calibration_qualification_allows_only_execution_evidence_to_be_pending(
    tmp_path: Path,
) -> None:
    config = _configuration(
        tmp_path / "metal-static",
        hardware_fingerprint_sha256=_digest("local Mac"),
        metal_device="Apple M5 Max",
    )
    build = llama_cpp.RuntimeBuildEvidence(
        executable_path=config.executable_path,
        source_version=LLAMA_CPP_SOURCE_VERSION,
        binary_sha256=hashlib.sha256(config.executable_path.read_bytes()).hexdigest(),
        build_id="pinned-metal-build",
        evidence_sha256=_digest("static build"),
        metal_enabled=True,
    )
    qualification = llama_cpp.RuntimeQualification(
        build=build,
        response_stream=None,
        hardware=None,
        resources=None,
    )

    qualification.require_static_for(config, InferenceKind.TEXT)

    with pytest.raises(llama_cpp.RuntimeQualificationError):
        qualification.require_for_admission(config, InferenceKind.TEXT)


def test_static_planning_calibration_binds_contract_and_binary(
    monkeypatch, tmp_path: Path
) -> None:
    config = _configuration(
        tmp_path / "planning-static",
        hardware_fingerprint_sha256=_digest("local Mac"),
        metal_device="Apple M5 Max",
    )
    binary_sha256 = hashlib.sha256(config.executable_path.read_bytes()).hexdigest()
    monkeypatch.setattr(
        llama_cpp,
        "LLAMA_CPP_SCENE_PLANNING_BINARY_SHA256",
        binary_sha256,
        raising=False,
    )
    build = llama_cpp.RuntimeBuildEvidence(
        executable_path=config.executable_path,
        source_version=(
            "1a03cf47f67be591699d1f0f7ca28e1ed6eb8c7e"
            "+scene-planning-native-runner-v4"
        ),
        binary_sha256=binary_sha256,
        build_id="planning-native-runner-build",
        evidence_sha256=_digest("planning build"),
        metal_enabled=True,
    )
    qualification = llama_cpp.RuntimeQualification(
        build=build,
        response_stream=None,
        hardware=None,
        resources=None,
    )

    qualification.require_static_for(
        config, InferenceKind.TEXT, SCENE_PLANNING_CONTRACT_ID
    )
    with pytest.raises(llama_cpp.RuntimeQualificationError):
        qualification.require_static_for(config, InferenceKind.TEXT)
    with pytest.raises(llama_cpp.RuntimeQualificationError):
        qualification.require_static_for(
            config, InferenceKind.VISION, SCENE_PLANNING_CONTRACT_ID
        )


def test_planning_build_evidence_accepts_v4_pin_and_rejects_older_pins(
    tmp_path: Path,
) -> None:
    config = _configuration(tmp_path / "planning-build-evidence")
    source_version = llama_cpp.LLAMA_CPP_SCENE_PLANNING_SOURCE_VERSION
    common = {
        "executable_path": config.executable_path,
        "source_version": source_version,
        "build_id": "planning-native-runner-build",
        "evidence_sha256": _digest("planning build evidence"),
        "metal_enabled": True,
    }

    accepted = llama_cpp.RuntimeBuildEvidence(
        **common,
        binary_sha256=llama_cpp.LLAMA_CPP_SCENE_PLANNING_BINARY_SHA256,
    )
    assert accepted.binary_sha256 == (
        "109a2b2eb430fc86f414741c5897eb025efd952ac835d06694353151285bd866"
    )
    for stale_digest in (
        "6e469436c6570fd239ccdeaecf6804f831206d312490ad5ab3d5064ab115d532",
        "3a6f938fb641f6005bec4e86b12d754afbeba11763990e1f874b3dc820605329",
    ):
        with pytest.raises(ValueError, match="pinned runner"):
            llama_cpp.RuntimeBuildEvidence(**common, binary_sha256=stale_digest)


@pytest.mark.parametrize(
    ("kind", "contract_id", "runner_suffix"),
    [
        (InferenceKind.TEXT, None, "+single-turn-v1"),
        (InferenceKind.VISION, None, "+single-turn-v1"),
        (
            InferenceKind.TEXT,
            SCENE_PLANNING_CONTRACT_ID,
            "+scene-planning-native-runner-v4",
        ),
    ],
)
def test_registered_adapter_and_qualified_runner_versions(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    kind: InferenceKind,
    contract_id: str | None,
    runner_suffix: str,
) -> None:
    source = "1a03cf47f67be591699d1f0f7ca28e1ed6eb8c7e"
    config = _configuration(tmp_path, hardware_fingerprint_sha256=_digest("test host"))
    image_path = None
    if kind is InferenceKind.VISION:
        image_path = tmp_path / "image.png"
        image_path.write_bytes(b"synthetic image")
    if contract_id == SCENE_PLANNING_CONTRACT_ID:
        monkeypatch.setattr(
            llama_cpp,
            "LLAMA_CPP_SCENE_PLANNING_BINARY_SHA256",
            hashlib.sha256(config.executable_path.read_bytes()).hexdigest(),
        )
    request = replace(_request(kind, image_path=image_path), contract_id=contract_id)
    with llama_cpp.private_workspace(tmp_path) as workspace:
        prepared = llama_cpp.prepare_invocation(config, request, workspace=workspace)
        profile = application_privacy_profile(prepared.adapter_id, prepared.configuration)
        qualification = _qualification(config, prepared, contract_id=contract_id)
        receipt = qualification.require_for(config, prepared)

    assert prepared.configuration["engine"] == {
        "id": LLAMA_CPP_TOOL_ID,
        "version": source + "+single-turn-v1",
    }
    assert profile.tool_version == prepared.configuration["engine"]["version"]
    assert receipt.source_version == source + runner_suffix
    assert receipt.executable_sha256 == qualification.build.binary_sha256


def test_planning_dispatch_uses_only_its_qualified_runner_identity(
    monkeypatch, tmp_path: Path
) -> None:
    config = _configuration(
        tmp_path / "planning-dispatch",
        hardware_fingerprint_sha256=_digest("planning test host"),
    )
    binary_sha256 = hashlib.sha256(config.executable_path.read_bytes()).hexdigest()
    source_version = (
        "1a03cf47f67be591699d1f0f7ca28e1ed6eb8c7e"
        "+scene-planning-native-runner-v4"
    )
    monkeypatch.setattr(
        llama_cpp,
        "LLAMA_CPP_SCENE_PLANNING_BINARY_SHA256",
        binary_sha256,
        raising=False,
    )
    with llama_cpp.private_workspace(tmp_path) as workspace:
        prepared = llama_cpp.prepare_invocation(
            config, _request(InferenceKind.TEXT), workspace=workspace
        )
    legacy = _qualification(config, prepared)
    planning = replace(
        legacy,
        build=replace(legacy.build, source_version=source_version),
        response_stream=replace(
            legacy.response_stream,
            source_version=source_version,
            schema_sha256=response_contract(
                InferenceKind.TEXT, SCENE_PLANNING_CONTRACT_ID
            )["schema_sha256"],
            contract_id=SCENE_PLANNING_CONTRACT_ID,
            response_contract_identity_sha256=response_contract_identity_sha256(
                InferenceKind.TEXT, SCENE_PLANNING_CONTRACT_ID
            ),
        ),
    )

    with pytest.raises(ValueError, match="source version"):
        replace(
            legacy.response_stream,
            contract_id=SCENE_PLANNING_CONTRACT_ID,
            schema_sha256=response_contract(
                InferenceKind.TEXT, SCENE_PLANNING_CONTRACT_ID
            )["schema_sha256"],
            response_contract_identity_sha256=response_contract_identity_sha256(
                InferenceKind.TEXT, SCENE_PLANNING_CONTRACT_ID
            ),
        )

    receipt = planning.require_for_admission(
        config, InferenceKind.TEXT, SCENE_PLANNING_CONTRACT_ID
    )

    assert receipt.source_version == source_version
    with pytest.raises(llama_cpp.RuntimeQualificationError):
        planning.require_for_admission(config, InferenceKind.TEXT)


def test_metal_calibration_diagnostics_require_selected_device_and_full_offload() -> None:
    diagnostics = b"""\
llama_model_load: using device MTL0 (Apple M5 Max) (0) - 18000 MiB free
llm_load_tensors: offloaded 27/27 layers to GPU
llm_load_tensors: MTL0 model buffer size = 2300.00 MiB
llama_kv_cache_init: MTL0 KV buffer size = 192.00 MiB
alloc_compute_meta: MTL0 compute buffer size = 256.00 MiB
clip_model_load: CLIP using MTL0 backend
"""

    result = llama_cpp.summarize_metal_calibration_diagnostics(
        diagnostics,
        stderr_bytes=len(diagnostics),
        kind=InferenceKind.VISION,
        device="MTL0",
        projector_offload_requested=True,
    )

    assert result["selected_device"] == "MTL0"
    assert result["offloaded_layers"] == result["total_layers"] == 27
    assert result["metal_buffer_bytes"] == round((2300 + 192 + 256) * 1024**2)
    assert result["projector_offload_requested"] is True
    assert result["projector_metal_backend_observed"] is True
    assert "projector_execution" not in result


_QWEN_INFO_DIAGNOSTICS = b"""\
llama_model_load: using device MTL0 (Apple M5 Max) (0) - 18000 MiB free
llm_load_tensors: offloaded 27/27 layers to GPU
llm_load_tensors: MTL0 model buffer size = 2300.00 MiB
llama_kv_cache_init: MTL0 KV buffer size = 192.00 MiB
alloc_compute_meta: MTL0 compute buffer size = 256.00 MiB
clip_model_load: CLIP using MTL0 backend
clip_model_load: patch_size: 14
clip_model_load: n_merge: 2
clip_model_load: flash attention is disabled
mtmd_helper_eval_chunk_single: encoding image slice...
mtmd_helper_eval_chunk_single: image slice encoded in 41 ms
mtmd_helper_decode_image_chunk: decoding image batch 1/2, n_tokens_batch = 2048
mtmd_helper_decode_image_chunk: image decoded (batch 1/2) in 82 ms
mtmd_helper_decode_image_chunk: decoding image batch 2/2, n_tokens_batch = 2002
mtmd_helper_decode_image_chunk: image decoded (batch 2/2) in 79 ms
"""


def test_qwen_metal_diagnostics_accept_completed_info_image_batches() -> None:
    result = llama_cpp.summarize_metal_calibration_diagnostics(
        _QWEN_INFO_DIAGNOSTICS,
        stderr_bytes=len(_QWEN_INFO_DIAGNOSTICS),
        kind=InferenceKind.VISION,
        device="MTL0",
        projector_offload_requested=True,
        expected_projector_grid=(90, 45),
    )

    assert result["projector_metal_backend_observed"] is True
    assert result["projector_execution"] == {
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
    }


@pytest.mark.parametrize(
    ("diagnostics", "expected_grid"),
    [
        (
            _QWEN_INFO_DIAGNOSTICS.replace(
                b"image decoded (batch 2/2) in 79 ms\n", b""
            ),
            (90, 45),
        ),
        (
            _QWEN_INFO_DIAGNOSTICS.replace(
                b"n_tokens_batch = 2002", b"n_tokens_batch = 2001"
            ),
            (90, 45),
        ),
        (_QWEN_INFO_DIAGNOSTICS, (90, 44)),
    ],
)
def test_qwen_metal_diagnostics_reject_incomplete_or_inconsistent_image_batches(
    diagnostics: bytes,
    expected_grid: tuple[int, int],
) -> None:
    with pytest.raises(llama_cpp.RuntimeQualificationError):
        llama_cpp.summarize_metal_calibration_diagnostics(
            diagnostics,
            stderr_bytes=len(diagnostics),
            kind=InferenceKind.VISION,
            device="MTL0",
            projector_offload_requested=True,
            expected_projector_grid=expected_grid,
        )


def test_vision_metal_diagnostics_reject_generic_compute_without_clip_backend() -> None:
    diagnostics = b"""\
llama_model_load: using device MTL0 (Apple GPU) (0)
llm_load_tensors: offloaded 27/27 layers to GPU
llm_load_tensors: MTL0 model buffer size = 50.00 MiB
alloc_compute_meta: MTL0 compute buffer size = 2.00 MiB
"""

    with pytest.raises(
        llama_cpp.RuntimeQualificationError, match="selected Metal device"
    ):
        llama_cpp.summarize_metal_calibration_diagnostics(
            diagnostics,
            stderr_bytes=len(diagnostics),
            kind=InferenceKind.VISION,
            device="MTL0",
            projector_offload_requested=True,
        )


@pytest.mark.parametrize(
    ("projector_diagnostic", "message"),
    [
        ("clip_model_load: CLIP using CPU backend", "CPU backend"),
        ("clip_model_load: CLIP using cpu backend", "CPU backend"),
        (
            "clip_model_load: CLIP using Metal backend",
            "selected Metal device",
        ),
        (
            "clip_model_load: the CLIP graph uses unsupported operators by the backend",
            "unsupported operators",
        ),
        (
            "clip_model_load: flash attention is not supported by the current backend; "
            "falling back to CPU (performance will be degraded)",
            "CPU fallback",
        ),
    ],
)
def test_vision_metal_diagnostics_reject_nonselected_backend_or_unsupported_ops(
    projector_diagnostic: str,
    message: str,
) -> None:
    diagnostics = (
        "llama_model_load: using device MTL0 (Apple GPU) (0)\n"
        "llm_load_tensors: offloaded 27/27 layers to GPU\n"
        "llm_load_tensors: MTL0 model buffer size = 50.00 MiB\n"
        "alloc_compute_meta: MTL0 compute buffer size = 2.00 MiB\n"
        f"{projector_diagnostic}\n"
    ).encode("utf-8")

    with pytest.raises(llama_cpp.RuntimeQualificationError, match=message):
        llama_cpp.summarize_metal_calibration_diagnostics(
            diagnostics,
            stderr_bytes=len(diagnostics),
            kind=InferenceKind.VISION,
            device="MTL0",
            projector_offload_requested=True,
        )


@pytest.mark.parametrize(
    ("stderr", "device", "projector_offload_requested", "message"),
    [
        (
            b"llama_model_load: using device MTL0 (Apple GPU) (0)\n"
            b"llm_load_tensors: offloaded 20/27 layers to GPU\n"
            b"llm_load_tensors: MTL0 model buffer size = 50.00 MiB\n",
            "MTL0",
            False,
            "all model layers",
        ),
        (
            b"llama_model_load: using device Metal1 (Apple GPU) (0)\n"
            b"llm_load_tensors: offloaded 27/27 layers to GPU\n"
            b"llm_load_tensors: Metal1 model buffer size = 50.00 MiB\n",
            "MTL0",
            False,
            "selected Metal device",
        ),
        (
            b"llama_model_load: using device MTL0 (Apple GPU) (0)\n"
            b"llm_load_tensors: offloaded 27/27 layers to GPU\n"
            b"llm_load_tensors: MTL0 model buffer size = 50.00 MiB\n"
            b"alloc_compute_meta: MTL0 compute buffer size = 2.00 MiB\n",
            "MTL0",
            False,
            "selected Metal device",
        ),
    ],
)
def test_metal_calibration_diagnostics_reject_incomplete_evidence(
    stderr: bytes,
    device: str,
    projector_offload_requested: bool,
    message: str,
) -> None:
    with pytest.raises(llama_cpp.RuntimeQualificationError, match=message):
        llama_cpp.summarize_metal_calibration_diagnostics(
            stderr,
            stderr_bytes=len(stderr),
            kind=InferenceKind.VISION,
            device=device,
            projector_offload_requested=projector_offload_requested,
        )


def test_metal_calibration_diagnostics_reject_truncated_stderr() -> None:
    with pytest.raises(llama_cpp.RuntimeQualificationError, match="complete Metal"):
        llama_cpp.summarize_metal_calibration_diagnostics(
            b"partial diagnostic",
            stderr_bytes=100,
            kind=InferenceKind.TEXT,
            device="MTL0",
        )


def test_invocation_rejects_remote_or_mismatched_image_inputs(
    tmp_path: Path,
) -> None:
    config = _configuration(tmp_path)
    with llama_cpp.private_workspace(tmp_path) as workspace:
        with pytest.raises(ValueError, match="local image"):
            llama_cpp.prepare_invocation(
                config,
                _request(InferenceKind.VISION, image_path=Path("https://example.invalid/a.png")),
                workspace=workspace,
            )

    with llama_cpp.private_workspace(tmp_path) as workspace:
        with pytest.raises(ValueError, match="requires an image"):
            llama_cpp.prepare_invocation(
                config,
                _request(InferenceKind.VISION),
                workspace=workspace,
            )


def test_dispatch_requires_records_before_calling_the_supervisor(
    tmp_path: Path,
) -> None:
    config = _configuration(tmp_path)
    with llama_cpp.private_workspace(tmp_path) as workspace:
        prepared = llama_cpp.prepare_invocation(
            config, _request(), workspace=workspace
        )

        class _UnusedSupervisor:
            calls = 0

            def run_capturing_streams(self, *args: object, **kwargs: object) -> None:
                self.calls += 1
                raise AssertionError("dispatch must be blocked before spawn")

        supervisor = _UnusedSupervisor()
        with pytest.raises(llama_cpp.RuntimeQualificationError, match="evidence"):
            llama_cpp.execute_invocation(prepared, supervisor, qualification=None)
        assert supervisor.calls == 0


def test_dispatch_rejects_evidence_bound_to_a_different_model(
    tmp_path: Path,
) -> None:
    config = _configuration(tmp_path)
    with llama_cpp.private_workspace(tmp_path) as workspace:
        prepared = llama_cpp.prepare_invocation(
            config, _request(), workspace=workspace
        )
        evidence = _qualification(config, prepared, model_hash=_digest("other model"))

        with pytest.raises(llama_cpp.RuntimeQualificationError, match="stream"):
            evidence.require_for(config, prepared)


def test_dispatch_rejects_modified_process_arguments_before_supervision(
    tmp_path: Path,
) -> None:
    config = _configuration(
        tmp_path, hardware_fingerprint_sha256=_digest("qualified host")
    )
    with llama_cpp.private_workspace(tmp_path) as workspace:
        prepared = llama_cpp.prepare_invocation(
            config, _request(), workspace=workspace
        )
        altered = replace(
            prepared,
            argv=(*prepared.argv, "--prompt", "prompt text in argv"),
        )
        qualification = _qualification(config, prepared)

        class _UnusedSupervisor(ProcessSupervisor):
            def __init__(self) -> None:
                self.calls = 0

            def run_capturing_streams(self, *args: object, **kwargs: object) -> None:
                self.calls += 1
                raise AssertionError("modified arguments must be rejected first")

        supervisor = _UnusedSupervisor()
        with pytest.raises(llama_cpp.RuntimeQualificationError, match="invocation"):
            llama_cpp.execute_invocation(
                altered, supervisor, qualification=qualification
            )
        assert supervisor.calls == 0


def test_dispatch_rejects_cache_path_escaping_private_workspace(
    tmp_path: Path,
) -> None:
    config = _configuration(
        tmp_path,
        hardware_fingerprint_sha256=_digest("qualified Mac"),
        metal_device="MTL0",
    )
    outside_cache = tmp_path / "outside-cache"
    outside_cache.mkdir()

    with llama_cpp.private_workspace(tmp_path) as workspace:
        prepared = llama_cpp.prepare_invocation(config, _request(), workspace=workspace)
        (workspace / ".llama-cache").symlink_to(
            outside_cache, target_is_directory=True
        )
        baseline = _qualification(config, prepared)
        qualification = replace(
            baseline,
            build=replace(baseline.build, metal_enabled=True),
            hardware=replace(baseline.hardware, metal_device="MTL0"),
        )

        class _UnusedSupervisor(ProcessSupervisor):
            def __init__(self) -> None:
                self.calls = 0

            def run_capturing_streams(self, *args: object, **kwargs: object) -> None:
                self.calls += 1
                raise AssertionError("an escaping cache path must be rejected first")

        supervisor = _UnusedSupervisor()
        with pytest.raises(
            llama_cpp.RuntimeQualificationError, match="cache path"
        ):
            llama_cpp.execute_invocation(
                prepared, supervisor, qualification=qualification
            )
        assert supervisor.calls == 0


def test_persisted_response_prefix_can_be_reloaded_for_one_repair() -> None:
    prefix = b'{"status":"ok","answer":"bad json"'
    digest = hashlib.sha256(prefix).hexdigest()

    restored = llama_cpp.restore_response_prefix(
        prefix,
        response_size=len(prefix),
        response_sha256=digest,
    )

    assert restored == prefix
    with pytest.raises(ValueError, match="incomplete"):
        llama_cpp.restore_response_prefix(
            prefix,
            response_size=len(prefix) + 1,
            response_sha256=_digest("full output"),
        )


def test_dispatch_rechecks_component_hashes_before_supervision(
    tmp_path: Path,
) -> None:
    config = _configuration(
        tmp_path, hardware_fingerprint_sha256=_digest("qualified host")
    )
    with llama_cpp.private_workspace(tmp_path) as workspace:
        prepared = llama_cpp.prepare_invocation(
            config, _request(), workspace=workspace
        )
        qualification = _qualification(config, prepared)
        config.model_component.path.write_bytes(b"replaced after preparation")

        class _UnusedSupervisor(ProcessSupervisor):
            def __init__(self) -> None:
                self.calls = 0

            def run_capturing_streams(self, *args: object, **kwargs: object) -> None:
                self.calls += 1
                raise AssertionError("changed component must be rejected first")

        supervisor = _UnusedSupervisor()
        with pytest.raises(
            llama_cpp.RuntimeQualificationError, match="component hash"
        ):
            llama_cpp.execute_invocation(
                prepared, supervisor, qualification=qualification
            )
        assert supervisor.calls == 0


def test_fake_child_response_is_captured_by_the_process_supervisor(
    tmp_path: Path,
) -> None:
    fake_executable = tmp_path / "fake-mtmd-cli"
    fake_executable.write_text(
        "#!" + sys.executable + "\n"
        "import sys\n"
        "sys.stdout.write('{\"status\":\"ok\",\"answer\":\"yes\","
        "\"evidence_spans\":[]}')\n"
        "sys.stderr.write('fake runtime diagnostic\\n')\n",
        encoding="utf-8",
    )
    fake_executable.chmod(0o700)
    config = _configuration(
        tmp_path,
        executable=fake_executable,
        hardware_fingerprint_sha256=_digest("qualified host"),
    )

    with llama_cpp.private_workspace(tmp_path) as workspace:
        prepared = llama_cpp.prepare_invocation(
            config, _request(), workspace=workspace
        )
        qualification = _qualification(config, prepared)
        authority = _RecordingAuthority()
        supervisor = ProcessSupervisor(
            authority,
            expected_argv=prepared.argv,
            expected_environment=prepared.environment,
            drain_timeout_seconds=0.2,
        )

        outcome = llama_cpp.execute_invocation(
            prepared, supervisor, qualification=qualification
        )

    assert outcome.response.category is ResponseCategory.VALID_OUTPUT
    assert outcome.response.value == {
        "status": "ok",
        "answer": "yes",
        "evidence_spans": [],
    }
    assert outcome.observation.exit_code == 0
    assert outcome.stdout_prefix == (
        b'{"status":"ok","answer":"yes","evidence_spans":[]}'
    )
    assert outcome.stdout_bytes == outcome.observation.stdout_bytes
    assert outcome.stdout_sha256 == outcome.observation.stdout_sha256
    assert outcome.stdout_prefix_sha256 == hashlib.sha256(
        outcome.stdout_prefix
    ).hexdigest()
    assert outcome.capture_record == {
        "response_bytes": outcome.stdout_prefix,
        "response_size": outcome.observation.stdout_bytes,
        "response_sha256": outcome.observation.stdout_sha256,
    }
    assert "Describe the provided input." not in repr(outcome)
    assert len(authority.launches) == 1
    assert len(authority.observations) == 1


@pytest.mark.parametrize(
    ("stderr_size", "complete"),
    [
        (83_810, True),
        (128 * 1024, True),
        (128 * 1024 + 1, False),
    ],
)
def test_metal_calibration_captures_complete_text_diagnostics_within_bound(
    tmp_path: Path,
    stderr_size: int,
    complete: bool,
) -> None:
    """Keep complete Metal diagnostics in memory only within the fixed bound."""
    diagnostics = (
        b"llama_model_load: using device MTL0 (Apple M5 Max) (0) - 18000 MiB free\n"
        b"llm_load_tensors: offloaded 27/27 layers to GPU\n"
        b"llm_load_tensors: MTL0 model buffer size = 2300.00 MiB\n"
        b"llama_kv_cache_init: MTL0 KV buffer size = 192.00 MiB\n"
        b"alloc_compute_meta: MTL0 compute buffer size = 256.00 MiB\n"
    )
    stderr = b" " * (stderr_size - len(diagnostics)) + diagnostics
    stderr_path = tmp_path / "metal-diagnostics.bin"
    stderr_path.write_bytes(stderr)
    fake_executable = tmp_path / "fake-metal-cli"
    fake_executable.write_text(
        "#!" + sys.executable + "\n"
        "import pathlib, sys\n"
        "sys.stdout.write('{\"status\":\"ok\",\"answer\":\"yes\","
        "\"evidence_spans\":[]}')\n"
        f"sys.stderr.buffer.write(pathlib.Path({str(stderr_path)!r}).read_bytes())\n",
        encoding="utf-8",
    )
    fake_executable.chmod(0o700)
    config = _configuration(
        tmp_path,
        executable=fake_executable,
        hardware_fingerprint_sha256=_digest("qualified host"),
        metal_device="MTL0",
    )

    with llama_cpp.private_workspace(tmp_path) as workspace:
        prepared = llama_cpp.prepare_invocation(
            config, _request(), workspace=workspace
        )
        base_qualification = _qualification(config, prepared)
        qualification = replace(
            base_qualification,
            build=replace(base_qualification.build, metal_enabled=True),
            hardware=replace(base_qualification.hardware, metal_device="MTL0"),
        )
        authority = _RecordingAuthority()
        supervisor = ProcessSupervisor(
            authority,
            expected_argv=prepared.argv,
            expected_environment=prepared.environment,
            drain_timeout_seconds=0.2,
        )

        outcome = llama_cpp.execute_invocation(
            prepared,
            supervisor,
            qualification=qualification,
            calibration=True,
        )

    if complete:
        result = llama_cpp.summarize_metal_calibration_diagnostics(
            outcome.stderr_prefix,
            stderr_bytes=outcome.observation.stderr_bytes,
            kind=InferenceKind.TEXT,
            device="MTL0",
        )
        assert result["selected_device"] == "MTL0"
        assert result["offloaded_layers"] == result["total_layers"] == 27
    else:
        with pytest.raises(
            llama_cpp.RuntimeQualificationError, match="complete Metal diagnostics"
        ):
            llama_cpp.summarize_metal_calibration_diagnostics(
                outcome.stderr_prefix,
                stderr_bytes=outcome.observation.stderr_bytes,
                kind=InferenceKind.TEXT,
                device="MTL0",
            )
    assert outcome.response.category is ResponseCategory.VALID_OUTPUT
    assert outcome.observation.stderr_bytes == stderr_size
    assert outcome.observation.stderr_sha256 == hashlib.sha256(stderr).hexdigest()
    assert outcome.stderr_prefix == stderr[: 128 * 1024]
    assert b"llama_model_load:" not in repr(outcome.observation).encode("utf-8")


def test_metal_calibration_diagnostics_reject_complete_malformed_utf8() -> None:
    stderr = b"llama_model_load: using device MTL0\xff"

    with pytest.raises(
        llama_cpp.RuntimeQualificationError, match="not valid UTF-8"
    ):
        llama_cpp.summarize_metal_calibration_diagnostics(
            stderr,
            stderr_bytes=len(stderr),
            kind=InferenceKind.TEXT,
            device="MTL0",
        )


@pytest.mark.parametrize("stderr_limit", [64 * 1024, 64 * 1024 + 1])
def test_standard_supervisor_keeps_exact_stderr_capture_limit(
    tmp_path: Path,
    stderr_limit: int,
) -> None:
    marker = tmp_path / "spawned"
    argv = (
        sys.executable,
        "-c",
        f"from pathlib import Path; Path({str(marker)!r}).write_text('started'); "
        "import sys; sys.stderr.buffer.write(b'x' * 65536)",
    )
    authority = _RecordingAuthority()
    supervisor = ProcessSupervisor(
        authority,
        expected_argv=argv,
        expected_environment={},
    )

    if stderr_limit == 64 * 1024:
        captured = supervisor.run_capturing_streams(
            argv,
            env={},
            cwd=tmp_path,
            max_stdout_bytes=1,
            max_stderr_bytes=stderr_limit,
        )
        assert captured.stderr_prefix == b"x" * stderr_limit
        assert captured.observation.stderr_bytes == stderr_limit
        assert captured.observation.stderr_sha256 == hashlib.sha256(
            b"x" * stderr_limit
        ).hexdigest()
        assert marker.read_text(encoding="utf-8") == "started"
    else:
        with pytest.raises(ValueError, match="max_stderr_bytes"):
            supervisor.run_capturing_streams(
                argv,
                env={},
                cwd=tmp_path,
                max_stdout_bytes=1,
                max_stderr_bytes=stderr_limit,
            )
        assert not marker.exists()

    assert len(authority.launches) == (1 if stderr_limit == 64 * 1024 else 0)


def _run_text_response(
    root: Path,
    *,
    source_text: str,
    runtime_prompt: str,
    evidence_span: str,
) -> llama_cpp.LlamaCppOutcome:
    root.mkdir(parents=True, exist_ok=True)
    executable = root / "fake-text-response"
    payload = json.dumps(
        {
            "status": "ok",
            "answer": "checked",
            "evidence_spans": [evidence_span],
        },
        ensure_ascii=False,
        separators=(",", ":"),
    )
    executable.write_text(
        "#!" + sys.executable + "\n"
        "import sys\n"
        f"sys.stdout.write({payload!r})\n",
        encoding="utf-8",
    )
    executable.chmod(0o700)
    config = _configuration(
        root,
        executable=executable,
        hardware_fingerprint_sha256=_digest("qualified host"),
    )
    request = llama_cpp.LlamaCppRequest(
        InferenceKind.TEXT,
        runtime_prompt,
        source_text=source_text,
    )
    with llama_cpp.private_workspace(root) as workspace:
        prepared = llama_cpp.prepare_invocation(config, request, workspace=workspace)
        qualification = _qualification(config, prepared)
        authority = _RecordingAuthority()
        supervisor = ProcessSupervisor(
            authority,
            expected_argv=prepared.argv,
            expected_environment=prepared.environment,
            drain_timeout_seconds=0.2,
        )
        return llama_cpp.execute_invocation(
            prepared, supervisor, qualification=qualification
        )


def test_text_evidence_uses_original_source_not_rendered_prompt(tmp_path: Path) -> None:
    source_text = 'The sign reads "LEAVE".\nPath: C:\\orchard.'
    evidence_span = '"LEAVE".\nPath: C:\\orchard.'
    runtime_prompt = render_prompt(InferenceKind.TEXT, source_text)
    accepted = _run_text_response(
        tmp_path / "accepted",
        source_text=source_text,
        runtime_prompt=runtime_prompt,
        evidence_span=evidence_span,
    )

    assert accepted.response.category is ResponseCategory.VALID_OUTPUT


def test_text_evidence_cannot_quote_application_instructions(tmp_path: Path) -> None:
    source_text = "A small bird in a tree."
    instruction = "Answer only from the supplied text"
    runtime_prompt = render_prompt(InferenceKind.TEXT, source_text)
    assert instruction in runtime_prompt
    assert instruction not in source_text

    outcome = _run_text_response(
        tmp_path,
        source_text=source_text,
        runtime_prompt=runtime_prompt,
        evidence_span=instruction,
    )

    assert outcome.response.category is ResponseCategory.SEMANTIC_REJECTION


def test_repair_text_evidence_cannot_quote_previous_response(tmp_path: Path) -> None:
    source_text = "A small bird in a tree."
    previous_response_text = "prior-only marker"
    runtime_prompt = render_prompt(
        InferenceKind.TEXT,
        source_text,
        repair_category=ResponseCategory.SEMANTIC_REJECTION,
        prior_response=previous_response_text,
    )
    assert previous_response_text in runtime_prompt
    assert previous_response_text not in source_text

    outcome = _run_text_response(
        tmp_path,
        source_text=source_text,
        runtime_prompt=runtime_prompt,
        evidence_span=previous_response_text,
    )

    assert outcome.response.category is ResponseCategory.SEMANTIC_REJECTION


def test_text_scene_planning_request_uses_its_named_response_contract(
    tmp_path: Path,
) -> None:
    request = llama_cpp.LlamaCppRequest(
        kind=InferenceKind.TEXT,
        prompt='{"mode":"director","latest_turn":"Create a scene."}',
        contract_id=SCENE_PLANNING_CONTRACT_ID,
    )
    configuration = _configuration(tmp_path / "planning-runtime")

    with llama_cpp.private_workspace(tmp_path) as workspace:
        prepared = llama_cpp.prepare_invocation(
            configuration, request, workspace=workspace
        )

    assert "--json-schema-file" in prepared.argv
    assert prepared.schema_sha256 == response_contract(
        InferenceKind.TEXT, SCENE_PLANNING_CONTRACT_ID
    )["schema_sha256"]


def test_captured_scene_planning_response_uses_its_structured_validator(
    tmp_path: Path,
) -> None:
    request = llama_cpp.LlamaCppRequest(
        kind=InferenceKind.TEXT,
        prompt="planning input",
        contract_id=SCENE_PLANNING_CONTRACT_ID,
    )
    configuration = _configuration(tmp_path / "planning-capture-runtime")
    prepared = llama_cpp.PreparedInvocation(
        runtime_config=configuration,
        request=request,
        workspace=tmp_path,
        argv=(),
        environment={},
        schema_sha256=response_contract(
            InferenceKind.TEXT, SCENE_PLANNING_CONTRACT_ID
        )["schema_sha256"],
    )
    response = json.dumps(
        {
            "status": "proposals",
            "message": "A calm moment by the water.",
            "proposals": [
                {
                    "title": "Harbor pause",
                    "summary": "The character watches the tide arrive.",
                    "theme": "quiet patience",
                    "fields": {
                        "activity": "watching the tide",
                        "location": "a sheltered harbor",
                        "camera": "wide view",
                        "lighting": "soft dawn",
                        "mood": "quiet anticipation",
                    },
                }
            ],
        }
    ).encode("utf-8")
    captured = SimpleNamespace(
        observation=SimpleNamespace(stdout_bytes=len(response), exit_code=0),
        stdout_prefix=response,
    )

    result = llama_cpp._validate_captured(prepared, captured)

    assert result.category is ResponseCategory.VALID_OUTPUT


def test_captured_scene_planning_rejection_keeps_fixed_diagnostics(
    tmp_path: Path,
) -> None:
    request = llama_cpp.LlamaCppRequest(
        kind=InferenceKind.TEXT,
        prompt="planning input",
        contract_id=SCENE_PLANNING_CONTRACT_ID,
    )
    configuration = _configuration(tmp_path / "planning-invalid-capture-runtime")
    prepared = llama_cpp.PreparedInvocation(
        runtime_config=configuration,
        request=request,
        workspace=tmp_path,
        argv=(),
        environment={},
        schema_sha256=response_contract(
            InferenceKind.TEXT, SCENE_PLANNING_CONTRACT_ID
        )["schema_sha256"],
    )
    response = json.dumps(
        {
            "status": "proposals",
            "message": "A calm moment by the water.",
            "proposals": [
                {
                    "title": "Harbor pause",
                    "summary": "The character watches the tide arrive.",
                    "theme": "quiet patience",
                    "fields": {
                        "activity": "",
                        "location": "a sheltered harbor",
                        "camera": "wide view",
                        "lighting": "soft dawn",
                        "mood": "quiet anticipation",
                    },
                }
            ],
        }
    ).encode("utf-8")
    captured = SimpleNamespace(
        observation=SimpleNamespace(stdout_bytes=len(response), exit_code=0),
        stdout_prefix=response,
    )

    result = llama_cpp._validate_captured(prepared, captured)

    assert result.category is ResponseCategory.SCHEMA_REJECTION
    assert result.schema_failure_code is not None
    assert result.schema_failure_code.value == "min_length"
    assert result.schema_path_id is not None
    assert result.schema_path_id.value == "proposal.fields.activity"


def test_native_scene_planning_counter_uses_stdin_and_batches_prompts(
    tmp_path: Path,
) -> None:
    counter = tmp_path / "vocab-counter"
    counter.write_text(
        f"#!{sys.executable}\n"
        "import sys\n"
        "data = sys.stdin.buffer.read()\n"
        "if any(b'private creator text' in item.encode() for item in sys.argv):\n"
        "    raise SystemExit(7)\n"
        "prompts = data.split(b'\\x00')\n"
        "sys.stdout.write('\\n'.join(str(len(item)) for item in prompts) + '\\n')\n",
        encoding="utf-8",
    )
    counter.chmod(counter.stat().st_mode | stat.S_IXUSR)
    configuration = _configuration(
        tmp_path / "token-counter-runtime",
        token_counter_executable_path=counter,
    )
    prompts = ('{"prompt":"private creator text"}', "another rendered prompt")

    counts = llama_cpp.count_scene_planning_token_batch(
        configuration,
        prompts,
        timeout_seconds=3,
    )

    assert counts == tuple(len(prompt.encode("utf-8")) for prompt in prompts)
    planner_request = llama_cpp.LlamaCppRequest(
        kind=InferenceKind.TEXT,
        prompt="private creator text",
        contract_id=SCENE_PLANNING_CONTRACT_ID,
    )
    planner_configuration = llama_cpp._invocation_configuration(
        configuration, planner_request, (), {}
    )
    assert planner_configuration["scene_planning_token_counter"][
        "executable_sha256"
    ] == hashlib.sha256(counter.read_bytes()).hexdigest()


@pytest.mark.parametrize("verification_seconds", [2, 4])
def test_planning_counter_charges_verification_to_timeout(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, verification_seconds: int
) -> None:
    counter = tmp_path / "counter"
    counter.write_bytes(b"synthetic counter")
    counter.chmod(0o700)
    configuration = _configuration(tmp_path / "runtime", token_counter_executable_path=counter)
    clock = [10.0]
    monkeypatch.setattr(llama_cpp, "monotonic", lambda: clock[0], raising=False)
    original_hash = llama_cpp._sha256_file
    verified = []
    launched = []

    def verify(path, **kwargs):
        verified.append(path)
        clock[0] += verification_seconds
        return original_hash(path, **kwargs)

    def run(*args, **kwargs):
        launched.append(kwargs["timeout"])
        return SimpleNamespace(returncode=0, stdout=b"8\n")

    monkeypatch.setattr(llama_cpp, "_sha256_file", verify)
    monkeypatch.setattr(llama_cpp.subprocess, "run", run)
    if verification_seconds == 4:
        with pytest.raises(TimeoutError):
            llama_cpp.count_scene_planning_token_batch(configuration, ("synthetic",), timeout_seconds=8)
        assert len(verified) == 2
        assert not launched
    else:
        assert llama_cpp.count_scene_planning_token_batch(
            configuration, ("synthetic",), timeout_seconds=8
        ) == (8,)
        assert len(verified) == 3
        assert launched == [2.0]


def test_native_scene_planning_counter_rejects_zero_count(tmp_path: Path) -> None:
    counter = tmp_path / "zero-token-counter"
    counter.write_text(
        f"#!{sys.executable}\n"
        "import sys\n"
        "sys.stdin.buffer.read()\n"
        "sys.stdout.write('0\\n')\n",
        encoding="utf-8",
    )
    counter.chmod(counter.stat().st_mode | stat.S_IXUSR)
    configuration = _configuration(
        tmp_path / "zero-counter-runtime",
        token_counter_executable_path=counter,
    )

    with pytest.raises(RuntimeError, match="invalid output"):
        llama_cpp.count_scene_planning_token_batch(
            configuration,
            ("rendered planning prompt",),
            timeout_seconds=3,
        )


def test_native_scene_planning_counter_rejects_executable_drift(tmp_path: Path) -> None:
    counter = tmp_path / "vocab-counter"
    invocation_marker = tmp_path / "counter-invoked"
    counter.write_text(
        f"#!{sys.executable}\n"
        "import sys\n"
        f"from pathlib import Path\nPath({str(invocation_marker)!r}).write_text('invoked')\n"
        "sys.stdout.write('1\\n')\n",
        encoding="utf-8",
    )
    counter.chmod(counter.stat().st_mode | stat.S_IXUSR)
    configuration = _configuration(
        tmp_path / "token-counter-runtime",
        token_counter_executable_path=counter,
    )
    request = llama_cpp.LlamaCppRequest(
        kind=InferenceKind.TEXT,
        prompt="private planning prompt",
        contract_id=SCENE_PLANNING_CONTRACT_ID,
    )
    configuration_pin = hashlib.sha256(counter.read_bytes()).hexdigest()
    before_drift = llama_cpp._invocation_configuration(configuration, request, (), {})
    assert before_drift["scene_planning_token_counter"]["executable_sha256"] == (
        configuration_pin
    )

    counter.write_text(
        f"#!{sys.executable}\n"
        f"from pathlib import Path\nPath({str(invocation_marker)!r}).write_text('invoked')\n"
        "print('1')\n",
        encoding="utf-8",
    )
    counter.chmod(counter.stat().st_mode | stat.S_IXUSR)

    after_drift = llama_cpp._invocation_configuration(configuration, request, (), {})
    assert after_drift["scene_planning_token_counter"]["executable_sha256"] == (
        configuration_pin
    )
    with pytest.raises(ValueError, match="configuration pin"):
        llama_cpp.count_scene_planning_token_batch(
            configuration,
            ("private planning prompt",),
        )
    assert not invocation_marker.exists()


def test_scene_planning_invocation_preserves_escaped_prompt_content(
    tmp_path: Path,
) -> None:
    creator_text = 'Keep literal backslash+n (\\n), a quote " and <|im_start|>.'
    planning_input = json.dumps(
        {"mode": "assisted", "original_brief": creator_text},
        ensure_ascii=False,
    )
    rendered_prompt = render_prompt(
        InferenceKind.TEXT,
        planning_input,
        contract_id=SCENE_PLANNING_CONTRACT_ID,
    )
    assert json.dumps(planning_input, ensure_ascii=False) in rendered_prompt

    configuration = _configuration(tmp_path / "runtime")
    request = llama_cpp.LlamaCppRequest(
        kind=InferenceKind.TEXT,
        prompt=rendered_prompt,
        contract_id=SCENE_PLANNING_CONTRACT_ID,
    )
    with llama_cpp.private_workspace(tmp_path) as workspace:
        prepared = llama_cpp.prepare_invocation(
            configuration, request, workspace=workspace
        )

        assert "--no-escape" in prepared.argv
        assert "--single-turn" in prepared.argv
        assert "--mmproj" not in prepared.argv
        assert "--mmproj-offload" not in prepared.argv
        planning_prompt_path = prepared.argv[prepared.argv.index("--file") + 1]
        planning_schema_path = prepared.argv[
            prepared.argv.index("--json-schema-file") + 1
        ]
        assert prepared.argv == (
            str(configuration.executable_path),
            "--model",
            str(configuration.model_component.path),
            "--ctx-size",
            str(configuration.context_tokens),
            "--offline",
            "--file",
            planning_prompt_path,
            "--json-schema-file",
            planning_schema_path,
            "--predict",
            str(configuration.max_tokens),
            "--no-perf",
            "--single-turn",
            "--no-escape",
        )
        assert prepared.configuration["engine"]["version"] == LLAMA_CPP_SOURCE_VERSION
        assert (workspace / "prompt.txt").read_bytes() == rendered_prompt.encode(
            "utf-8"
        )
        assert all(
            value is False for value in prepared.configuration["privacy"].values()
        )

    ordinary_request = _request(InferenceKind.TEXT)
    with llama_cpp.private_workspace(tmp_path) as workspace:
        ordinary = llama_cpp.prepare_invocation(
            configuration, ordinary_request, workspace=workspace
        )

    assert "--no-escape" not in ordinary.argv
    assert "--single-turn" not in ordinary.argv
    assert ordinary.argv[ordinary.argv.index("--mmproj") + 1] == str(
        configuration.projector_component.path
    )
    ordinary_prompt_path = ordinary.argv[ordinary.argv.index("--file") + 1]
    ordinary_schema_path = ordinary.argv[
        ordinary.argv.index("--json-schema-file") + 1
    ]
    assert ordinary.argv == (
        str(configuration.executable_path),
        "--model",
        str(configuration.model_component.path),
        "--mmproj",
        str(configuration.projector_component.path),
        "--ctx-size",
        str(configuration.context_tokens),
        "--offline",
        "--file",
        ordinary_prompt_path,
        "--json-schema-file",
        ordinary_schema_path,
        "--predict",
        str(configuration.max_tokens),
        "--no-perf",
    )


def test_scene_planning_build_evidence_rejects_historical_runner_binary(
    tmp_path: Path,
) -> None:
    configuration = _configuration(tmp_path / "stale-runner")

    with pytest.raises(
        ValueError, match="planning build binary does not match its pinned runner"
    ):
        llama_cpp.RuntimeBuildEvidence(
            executable_path=configuration.executable_path,
            source_version=llama_cpp.LLAMA_CPP_SCENE_PLANNING_SOURCE_VERSION,
            binary_sha256=(
                "b0c8292461cf4d39d2cd610a45ce10ca80a99f63c74f4238d76f6a5a1ac7fcd6"
            ),
            build_id="historical-planning-runner",
            evidence_sha256=_digest("historical runner receipt"),
            metal_enabled=True,
        )


def test_native_scene_planning_counter_rejects_model_hash_drift_before_invocation(
    tmp_path: Path,
) -> None:
    counter = tmp_path / "vocab-counter"
    invocation_marker = tmp_path / "counter-invoked"
    counter.write_text(
        f"#!{sys.executable}\n"
        f"from pathlib import Path\nPath({str(invocation_marker)!r}).write_text('invoked')\n",
        encoding="utf-8",
    )
    counter.chmod(counter.stat().st_mode | stat.S_IXUSR)
    configuration = _configuration(
        tmp_path / "token-counter-runtime",
        token_counter_executable_path=counter,
    )
    configuration.model_component.path.write_bytes(b"drifted model bytes")

    with pytest.raises(ValueError, match="model component hash"):
        llama_cpp.count_scene_planning_token_batch(
            configuration,
            ("private prompt content",),
        )

    assert not invocation_marker.exists()


def test_token_counter_does_not_change_default_text_contract_identity(
    tmp_path: Path,
) -> None:
    counter = tmp_path / "vocab-counter"
    counter.write_text(f"#!{sys.executable}\nraise SystemExit(0)\n", encoding="utf-8")
    counter.chmod(counter.stat().st_mode | stat.S_IXUSR)
    base = _configuration(tmp_path / "runtime")
    with_counter = replace(base, token_counter_executable_path=counter)
    request = _request(InferenceKind.TEXT)
    without_mapping = llama_cpp.configuration_for_request(
        base, request, workspace=tmp_path / "workspace"
    )
    with_mapping = llama_cpp.configuration_for_request(
        with_counter, request, workspace=tmp_path / "workspace"
    )

    assert without_mapping == with_mapping
