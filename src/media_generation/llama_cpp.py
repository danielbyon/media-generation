"""Prepare and supervise one direct local llama.cpp invocation."""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import stat
import struct
import subprocess
import tempfile
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from time import monotonic
from types import MappingProxyType

from .inference import (
    CHARACTER_ANALYSIS_CONTRACT_ID,
    SCENE_PLANNING_CONTRACT_ID,
    InferenceKind,
    ResponseCategory,
    ResponseResult,
    response_contract,
    response_contract_identity_sha256,
    response_schema,
    validate_text_response,
    validate_vision_response,
    validate_scene_planning_response,
)
from .images import validate_image
from .privacy import (
    LLAMA_CPP_ADAPTER_ID,
    LLAMA_CPP_CACHE_DIRECTORY,
    LLAMA_CPP_CONFIGURATION_VERSION,
    LLAMA_CPP_SCENE_PLANNING_BINARY_SHA256,
    LLAMA_CPP_SCENE_PLANNING_SOURCE_VERSION,
    LLAMA_CPP_SOURCE_VERSION,
    LLAMA_CPP_TOOL_ID,
    invocation_privacy_settings,
)
from .supervisor import CapturedStreams, ProcessObservation, ProcessSupervisor

LLAMA_CPP_SOURCE_COMMIT = "1a03cf47f67be591699d1f0f7ca28e1ed6eb8c7e"
_EXPECTED_SOURCE_VERSION = f"{LLAMA_CPP_SOURCE_COMMIT}+single-turn-v1"
_PROMPT_VERSION = "llama.cpp-mtmd-prompt/v1"
_SCHEMA_VERSION = "json-schema-draft-2020-12/v1"
_MAX_GENERATION_TOKENS = 512
MAX_CONTEXT_TOKENS = 4096
SCENE_PLANNING_TOKEN_COUNTER_CONTRACT = "llama-vocab-counter/v1"
_QWEN_MAX_CONTEXT_TOKENS = 8192
MAX_INFERENCE_IMAGE_PIXELS = 8_388_608
_QWEN_PATCH_SIZE = 14
_QWEN_SPATIAL_MERGE_SIZE = 2
_QWEN_IMAGE_ALIGNMENT = _QWEN_PATCH_SIZE * _QWEN_SPATIAL_MERGE_SIZE
_QWEN_MIN_IMAGE_TOKENS = 1024
_QWEN_MAX_IMAGE_TOKENS = 4096
_MAX_METAL_CALIBRATION_STDERR_BYTES = 128 * 1024
_CALIBRATION_FAILURE_STAGES = frozenset(
    {
        "calibration_execution",
        "diagnostic_stream",
        "metal_device",
        "model_offload",
        "metal_buffers",
        "projector_operators",
        "projector_backend",
        "projector_offload",
        "projector_metadata",
        "projector_image_execution",
        "process_observation",
        "response_contract",
        "resource_measurement",
        "memory_reserve",
    }
)
_DEFAULT_GENERATION_TOKENS = 512
_MAX_RESPONSE_BYTES = 1024 * 1024
_SHA256_PATTERN = re.compile(r"[0-9a-f]{64}\Z")
_STREAM_STDOUT_CONTRACT = "single-json-document"
_STREAM_STDERR_CONTRACT = "diagnostics-only"
_PRIVACY_SETTING_NAMES = frozenset(
    {
        "external_api",
        "cloud_inference",
        "telemetry",
        "content_upload",
        "automatic_network_fetch_or_update",
        "remote_endpoint_or_proxy",
        "cloud_fallback",
    }
)

if LLAMA_CPP_SOURCE_VERSION != _EXPECTED_SOURCE_VERSION:
    raise RuntimeError("llama.cpp source version does not match the invocation patch")


def _source_version_for(
    kind: InferenceKind, contract_id: str | None
) -> str:
    """Select the qualified runner identity for one workload contract."""
    if contract_id == SCENE_PLANNING_CONTRACT_ID:
        if kind is not InferenceKind.TEXT:
            raise ValueError("scene planning requires the TEXT inference kind")
        return LLAMA_CPP_SCENE_PLANNING_SOURCE_VERSION
    return LLAMA_CPP_SOURCE_VERSION


class RuntimeQualificationError(RuntimeError):
    """Reject qualification and retain a safe stage for calibration failures."""

    def __init__(
        self,
        message: str,
        *,
        evidence_stage: str = "calibration_execution",
    ) -> None:
        if evidence_stage not in _CALIBRATION_FAILURE_STAGES:
            raise ValueError("evidence_stage is not a supported calibration stage")
        super().__init__(message)
        self.evidence_stage = evidence_stage


def _digest(value: object, field_name: str) -> str:
    if not isinstance(value, str) or _SHA256_PATTERN.fullmatch(value) is None:
        raise ValueError(f"{field_name} must be a lowercase SHA-256 digest")
    return value


def _local_file(path: Path | str, field_name: str) -> Path:
    if not isinstance(path, (Path, str)):
        raise TypeError(f"{field_name} must be a local filesystem path")
    candidate = Path(path)
    try:
        resolved = candidate.resolve(strict=True)
    except (OSError, RuntimeError) as error:
        raise ValueError(f"{field_name} must name an existing local file") from error
    if not resolved.is_absolute() or not resolved.is_file():
        raise ValueError(f"{field_name} must name an existing local file")
    return resolved


def _private_directory(path: Path) -> Path:
    try:
        resolved = path.resolve(strict=True)
    except (OSError, RuntimeError) as error:
        raise ValueError("workspace must be an existing private directory") from error
    if not resolved.is_dir() or stat.S_IMODE(resolved.stat().st_mode) & 0o077:
        raise ValueError("workspace permissions must exclude group and other users")
    return resolved


def _write_private_file(path: Path, contents: str) -> None:
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
    descriptor = os.open(path, flags, 0o600)
    with os.fdopen(descriptor, "w", encoding="utf-8", newline="\n") as output:
        output.write(contents)


@dataclass(frozen=True, slots=True)
class QwenImageGeometry:
    """Describe the processed canvas and merged image-token grid."""

    source_width: int
    source_height: int
    canvas_width: int
    canvas_height: int
    content_width: int
    content_height: int
    padding_left: int
    padding_top: int
    grid_width: int
    grid_height: int
    merged_image_tokens: int

    def to_mapping(self) -> dict[str, int]:
        """Return the dimensions and token grid in a stable evidence shape."""
        return {
            "source_width": self.source_width,
            "source_height": self.source_height,
            "canvas_width": self.canvas_width,
            "canvas_height": self.canvas_height,
            "content_width": self.content_width,
            "content_height": self.content_height,
            "padding_left": self.padding_left,
            "padding_top": self.padding_top,
            "grid_width": self.grid_width,
            "grid_height": self.grid_height,
            "merged_image_tokens": self.merged_image_tokens,
        }


_QWEN_CHAT_TEMPLATE_TOKEN_BOUND = 1024


def _float32(value: float) -> float:
    """Round one intermediate value as the pinned C++ preprocessor does."""
    return struct.unpack("<f", struct.pack("<f", value))[0]


def qwen_processed_image_geometry(
    width: int,
    height: int,
    *,
    image_min_tokens: int = 1024,
    image_max_tokens: int = _QWEN_MAX_IMAGE_TOKENS,
) -> QwenImageGeometry:
    """Mirror the pinned Qwen smart-resize, alignment, and centered padding."""
    for name, value in (("width", width), ("height", height)):
        if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            raise ValueError(f"{name} must be a positive integer")
    if width * height > MAX_INFERENCE_IMAGE_PIXELS:
        raise ValueError("image dimensions exceed the configured pixel limit")
    for name, value in (
        ("image_min_tokens", image_min_tokens),
        ("image_max_tokens", image_max_tokens),
    ):
        if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            raise ValueError(f"{name} must be a positive integer")
    if image_min_tokens > image_max_tokens or image_max_tokens > _QWEN_MAX_IMAGE_TOKENS:
        raise ValueError("Qwen image-token bounds are inconsistent")

    alignment = _QWEN_IMAGE_ALIGNMENT
    minimum_pixels = (
        image_min_tokens * _QWEN_PATCH_SIZE**2 * _QWEN_SPATIAL_MERGE_SIZE**2
    )
    maximum_pixels = (
        image_max_tokens * _QWEN_PATCH_SIZE**2 * _QWEN_SPATIAL_MERGE_SIZE**2
    )

    def round_by_factor(value: float) -> int:
        ratio = _float32(_float32(value) / _float32(alignment))
        return math.floor(ratio + 0.5) * alignment

    def ceil_by_factor(value: float) -> int:
        ratio = _float32(_float32(value) / _float32(alignment))
        return math.ceil(ratio) * alignment

    def floor_by_factor(value: float) -> int:
        ratio = _float32(_float32(value) / _float32(alignment))
        return math.floor(ratio) * alignment

    aligned_height = max(alignment, round_by_factor(height))
    aligned_width = max(alignment, round_by_factor(width))
    if aligned_height * aligned_width > maximum_pixels:
        beta = _float32(
            math.sqrt(_float32(_float32(height * width) / _float32(maximum_pixels)))
        )
        aligned_height = max(
            alignment,
            floor_by_factor(_float32(_float32(height) / beta)),
        )
        aligned_width = max(
            alignment,
            floor_by_factor(_float32(_float32(width) / beta)),
        )
    elif aligned_height * aligned_width < minimum_pixels:
        beta = _float32(
            math.sqrt(_float32(_float32(minimum_pixels) / _float32(height * width)))
        )
        aligned_height = ceil_by_factor(_float32(_float32(height) * beta))
        aligned_width = ceil_by_factor(_float32(_float32(width) * beta))

    scale_width = _float32(_float32(aligned_width) / _float32(width))
    scale_height = _float32(_float32(aligned_height) / _float32(height))
    scale = min(scale_width, scale_height)
    content_width = min(
        math.ceil(_float32(_float32(width) * scale)), aligned_width
    )
    content_height = min(
        math.ceil(_float32(_float32(height) * scale)), aligned_height
    )
    padding_left = (aligned_width - content_width) // 2
    padding_top = (aligned_height - content_height) // 2
    grid_width = aligned_width // alignment
    grid_height = aligned_height // alignment
    return QwenImageGeometry(
        source_width=width,
        source_height=height,
        canvas_width=aligned_width,
        canvas_height=aligned_height,
        content_width=content_width,
        content_height=content_height,
        padding_left=padding_left,
        padding_top=padding_top,
        grid_width=grid_width,
        grid_height=grid_height,
        merged_image_tokens=grid_width * grid_height,
    )


def _remaining_seconds(deadline: float | None) -> float | None:
    if deadline is None:
        return None
    remaining = deadline - monotonic()
    if remaining <= 0:
        raise TimeoutError("planning deadline expired")
    return remaining


def _sha256_file(path: Path, *, deadline: float | None = None) -> str:
    digest = hashlib.sha256()
    _remaining_seconds(deadline)
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
            if deadline is not None:
                _remaining_seconds(deadline)
    return digest.hexdigest()


def _contract_mapping(
    kind: InferenceKind, contract_id: str | None = None
) -> dict[str, str]:
    contract = response_contract(kind, contract_id)
    schema = response_schema(kind, contract_id)
    canonical_schema = json.dumps(
        schema,
        ensure_ascii=False,
        allow_nan=False,
        separators=(",", ":"),
        sort_keys=True,
    ).encode("utf-8")
    schema_sha256 = hashlib.sha256(canonical_schema).hexdigest()
    if contract.get("schema_sha256") != schema_sha256:
        raise RuntimeError("response schema digest does not match its contract")
    for key in ("validator_id", "validator_package_version"):
        value = contract.get(key)
        if not isinstance(value, str) or not value:
            raise RuntimeError(f"response contract is missing {key}")
    result = {
        "schema_version": (
            _SCHEMA_VERSION if contract_id is None else contract["schema_version"]
        ),
        "schema_sha256": schema_sha256,
        "prompt_version": (
            _PROMPT_VERSION if contract_id is None else contract["template_version"]
        ),
        "validator_id": contract["validator_id"],
        "validator_package_version": contract["validator_package_version"],
    }
    if contract_id is not None:
        result["contract_id"] = contract_id
    return result


@dataclass(frozen=True, slots=True)
class LlamaCppComponent:
    """Reference one local component already checked by candidate preparation."""

    role: str
    path: Path
    sha256: str

    def __post_init__(self) -> None:
        if self.role not in {"checkpoint", "vision_encoder", "projector"}:
            raise ValueError("component role is not supported by the runtime")
        object.__setattr__(self, "path", _local_file(self.path, "component path"))
        _digest(self.sha256, "component sha256")


@dataclass(frozen=True, slots=True)
class LlamaCppConfiguration:
    """Pin runtime files, the planning counter, and request limits."""

    executable_path: Path
    model_component: LlamaCppComponent
    projector_component: LlamaCppComponent
    max_tokens: int = _DEFAULT_GENERATION_TOKENS
    hardware_fingerprint_sha256: str | None = None
    metal_device: str | None = None
    context_tokens: int = MAX_CONTEXT_TOKENS
    image_min_tokens: int | None = None
    image_max_tokens: int | None = None
    coordinate_convention: str | None = None
    token_counter_executable_path: Path | None = None
    _token_counter_executable_sha256: str | None = field(
        init=False, repr=False, default=None
    )

    def __post_init__(self) -> None:
        object.__setattr__(self, "_token_counter_executable_sha256", None)
        object.__setattr__(
            self,
            "executable_path",
            _local_file(self.executable_path, "runtime executable"),
        )
        if self.token_counter_executable_path is not None:
            token_counter_path = _local_file(
                self.token_counter_executable_path,
                "native token counter executable",
            )
            if not os.access(token_counter_path, os.X_OK):
                raise ValueError("native token counter must be executable")
            object.__setattr__(self, "token_counter_executable_path", token_counter_path)
            object.__setattr__(
                self,
                "_token_counter_executable_sha256",
                _sha256_file(token_counter_path),
            )
        if not isinstance(self.model_component, LlamaCppComponent):
            raise TypeError("model_component must be a LlamaCppComponent")
        if self.model_component.role != "checkpoint":
            raise ValueError("model component must use the checkpoint role")
        if not isinstance(self.projector_component, LlamaCppComponent):
            raise TypeError("projector_component must be a LlamaCppComponent")
        if self.projector_component.role not in {"vision_encoder", "projector"}:
            raise ValueError("projector component must use a vision or projector role")
        if (
            isinstance(self.max_tokens, bool)
            or not isinstance(self.max_tokens, int)
            or not 1 <= self.max_tokens <= _MAX_GENERATION_TOKENS
        ):
            raise ValueError(
                f"max_tokens must be between 1 and {_MAX_GENERATION_TOKENS}"
            )
        is_qwen_vision = (
            self.image_min_tokens is not None or self.image_max_tokens is not None
        )
        context_ceiling = (
            _QWEN_MAX_CONTEXT_TOKENS if is_qwen_vision else MAX_CONTEXT_TOKENS
        )
        if (
            isinstance(self.context_tokens, bool)
            or not isinstance(self.context_tokens, int)
            or self.context_tokens <= 0
            or self.context_tokens < self.max_tokens
            or self.context_tokens > context_ceiling
        ):
            raise ValueError(
                "context_tokens must be between max_tokens and "
                f"{context_ceiling}"
            )
        if (self.image_min_tokens is None) != (self.image_max_tokens is None):
            raise ValueError("Qwen image-token bounds must be supplied together")
        if self.image_min_tokens is not None:
            for name, value in (
                ("image_min_tokens", self.image_min_tokens),
                ("image_max_tokens", self.image_max_tokens),
            ):
                minimum = (
                    _QWEN_MIN_IMAGE_TOKENS if name == "image_min_tokens" else 1
                )
                if (
                    isinstance(value, bool)
                    or not isinstance(value, int)
                    or value < minimum
                    or value > _QWEN_MAX_IMAGE_TOKENS
                ):
                    raise ValueError(
                        f"{name} must be between {minimum} and "
                        f"{_QWEN_MAX_IMAGE_TOKENS}"
                    )
            if self.image_min_tokens > self.image_max_tokens:
                raise ValueError("image_min_tokens cannot exceed image_max_tokens")
        if self.coordinate_convention is not None:
            if self.coordinate_convention != "processed-image-pixels":
                raise ValueError("coordinate_convention is unsupported")
            if self.image_min_tokens is None:
                raise ValueError("Qwen coordinates require image-token bounds")
        elif self.image_min_tokens is not None:
            raise ValueError("Qwen image-token bounds require a coordinate convention")
        if self.hardware_fingerprint_sha256 is not None:
            _digest(self.hardware_fingerprint_sha256, "hardware fingerprint sha256")
        if self.metal_device is not None:
            if (
                not isinstance(self.metal_device, str)
                or not self.metal_device
                or self.metal_device != self.metal_device.strip()
                or not self.metal_device.isprintable()
            ):
                raise ValueError("metal_device must be a printable enumerated device name")
            try:
                encoded_device = self.metal_device.encode("utf-8")
            except UnicodeEncodeError as error:
                raise ValueError("metal_device must be valid UTF-8 text") from error
            if len(encoded_device) > 128:
                raise ValueError("metal_device exceeds the supported name length")


@dataclass(frozen=True, slots=True)
class LlamaCppRequest:
    """Describe one text or image prompt without placing it in process arguments."""

    kind: InferenceKind
    prompt: str = field(repr=False)
    image_path: Path | None = None
    source_text: str | None = field(default=None, repr=False)
    contract_id: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.kind, InferenceKind):
            raise TypeError("kind must be an InferenceKind")
        supported_contract = (
            self.kind is InferenceKind.VISION
            and self.contract_id == CHARACTER_ANALYSIS_CONTRACT_ID
        ) or (
            self.kind is InferenceKind.TEXT
            and self.contract_id == SCENE_PLANNING_CONTRACT_ID
        )
        if self.contract_id is not None and not supported_contract:
            raise ValueError("response contract is unsupported for this request")
        if not isinstance(self.prompt, str) or not self.prompt:
            raise ValueError("prompt must be non-empty text")
        if "\x00" in self.prompt:
            raise ValueError("prompt cannot contain a NUL character")
        try:
            self.prompt.encode("utf-8")
        except UnicodeEncodeError as error:
            raise ValueError("prompt must be valid UTF-8 text") from error
        if self.image_path is not None and not isinstance(self.image_path, (Path, str)):
            raise TypeError("image_path must be a local filesystem path")
        if self.source_text is not None:
            if not isinstance(self.source_text, str):
                raise TypeError("source_text must be text or None")
            if "\x00" in self.source_text:
                raise ValueError("source_text cannot contain NUL character")
            try:
                self.source_text.encode("utf-8")
            except UnicodeEncodeError as error:
                raise ValueError("source_text must be valid UTF-8 text") from error


@dataclass(frozen=True, slots=True)
class PreparedInvocation:
    """Hold immutable process inputs and response provenance for one request."""

    runtime_config: LlamaCppConfiguration
    request: LlamaCppRequest = field(repr=False)
    workspace: Path
    argv: tuple[str, ...]
    environment: Mapping[str, str]
    schema_sha256: str
    processed_image_geometry: QwenImageGeometry | None = None
    # Local verification shares the worker's budget. This clock value stays out of persisted identity.
    verification_deadline: float | None = field(default=None, repr=False, compare=False)

    def __post_init__(self) -> None:
        if not isinstance(self.runtime_config, LlamaCppConfiguration):
            raise TypeError("runtime_config must be a LlamaCppConfiguration")
        if not isinstance(self.request, LlamaCppRequest):
            raise TypeError("request must be a LlamaCppRequest")
        object.__setattr__(self, "workspace", Path(self.workspace))
        object.__setattr__(self, "argv", tuple(self.argv))
        if not isinstance(self.environment, Mapping):
            raise TypeError("environment must map names to strings")
        if any(
            not isinstance(name, str)
            or not name
            or not isinstance(value, str)
            for name, value in self.environment.items()
        ):
            raise TypeError("environment must map names to strings")
        object.__setattr__(
            self,
            "environment",
            MappingProxyType(dict(self.environment)),
        )
        _digest(self.schema_sha256, "schema_sha256")
        if self.processed_image_geometry is not None and not isinstance(
            self.processed_image_geometry, QwenImageGeometry
        ):
            raise TypeError("processed_image_geometry must be QwenImageGeometry or None")
        if (
            self.runtime_config.coordinate_convention is not None
            and self.request.kind is InferenceKind.VISION
            and self.processed_image_geometry is None
        ):
            raise ValueError("Qwen vision invocation requires processed image geometry")

    @property
    def adapter_id(self) -> str:
        """Return the application-owned privacy registration identifier."""
        return LLAMA_CPP_ADAPTER_ID

    @property
    def configuration(self) -> dict[str, object]:
        """Build the application privacy mapping from the exact process inputs."""
        return _invocation_configuration(
            self.runtime_config, self.request, self.argv, self.environment
        )


def _invocation_configuration(
    runtime_config: LlamaCppConfiguration,
    request: LlamaCppRequest,
    argv: Sequence[str],
    environment: Mapping[str, str],
) -> dict[str, object]:
    """Build the stable configuration identity from declared launch inputs."""
    response_contracts = {
        kind.value: _contract_mapping(
            kind,
            request.contract_id if kind is request.kind else None,
        )
        for kind in InferenceKind
    }
    allow_owned_llama_cache = runtime_config.metal_device is not None
    privacy = invocation_privacy_settings(
        argv,
        environment,
        allow_owned_llama_cache=allow_owned_llama_cache,
    )
    if set(privacy) != _PRIVACY_SETTING_NAMES or any(
        type(value) is not bool for value in privacy.values()
    ):
        raise RuntimeError("invocation privacy settings are not fully classified")
    runtime = {"executable_path": str(runtime_config.executable_path)}
    if runtime_config.metal_device is not None:
        runtime["metal_device"] = runtime_config.metal_device
    if "LLAMA_CACHE" in environment:
        runtime["cache_directory"] = environment["LLAMA_CACHE"]
    image_limits: dict[str, int | None] = {
        "max_pixels": (
            MAX_INFERENCE_IMAGE_PIXELS
            if request.kind is InferenceKind.VISION
            else None
        )
    }
    if (
        request.kind is InferenceKind.VISION
        and runtime_config.image_min_tokens is not None
        and runtime_config.image_max_tokens is not None
    ):
        image_limits["min_tokens"] = runtime_config.image_min_tokens
        image_limits["max_tokens"] = runtime_config.image_max_tokens
    configuration = {
        "adapter_id": LLAMA_CPP_ADAPTER_ID,
        "backend_kind": "local-inference",
        "invocation_contract": "llama-cpp-mtmd-exec-v1",
        "cli_contract": "mtmd-cli-single-turn/v1",
        "configuration_version": LLAMA_CPP_CONFIGURATION_VERSION,
        "engine": {"id": LLAMA_CPP_TOOL_ID, "version": LLAMA_CPP_SOURCE_VERSION},
        "source_commit": LLAMA_CPP_SOURCE_COMMIT,
        "runtime": runtime,
        "components": {
            "model": {
                "role": runtime_config.model_component.role,
                "path": str(runtime_config.model_component.path),
                "sha256": runtime_config.model_component.sha256,
            },
            "projector": {
                "role": runtime_config.projector_component.role,
                "path": str(runtime_config.projector_component.path),
                "sha256": runtime_config.projector_component.sha256,
            },
        },
        "context_tokens": runtime_config.context_tokens,
        "image_limits": image_limits,
        "generation": {"max_tokens": runtime_config.max_tokens},
        "responses": response_contracts,
        "privacy": privacy,
        "offline": True,
        "dispatch_readiness": "requires-evidence",
    }
    if request.contract_id == SCENE_PLANNING_CONTRACT_ID:
        counter_path = runtime_config.token_counter_executable_path
        configuration["scene_planning_token_counter"] = {
            "contract": SCENE_PLANNING_TOKEN_COUNTER_CONTRACT,
            "executable_path": (
                None if counter_path is None else str(counter_path)
            ),
            "executable_sha256": (
                None
                if counter_path is None
                else runtime_config._token_counter_executable_sha256
            ),
            "llama_cpp_source_commit": LLAMA_CPP_SOURCE_COMMIT,
            "model_sha256": runtime_config.model_component.sha256,
            "input_protocol": "nul-delimited-rendered-prompts/v1",
        }
    if (
        request.kind is InferenceKind.VISION
        and runtime_config.coordinate_convention is not None
    ):
        configuration["vision_coordinate_convention"] = (
            runtime_config.coordinate_convention
        )
        configuration["vision_coordinate_normalization"] = (
            "processed-canvas-pixels-to-normalized/v1"
        )
        configuration["vision_preprocessing"] = (
            "qwen-dynamic-size-patch14-merge2/v1"
        )
    return configuration


def count_scene_planning_token_batch(
    configuration: LlamaCppConfiguration,
    rendered_prompts: Sequence[str],
    *,
    timeout_seconds: float | None = None,
    deadline: float | None = None,
) -> tuple[int, ...]:
    """Count rendered planner prompts with the vocabulary from the pinned model.

    The monotonic deadline covers hash verification and subprocess execution.
    Prompt bytes travel only on stdin. The helper executable, model component,
    and pinned llama.cpp source identity are recorded in the planning runtime
    configuration used for qualification and durable admission.
    """
    started = monotonic()
    if not isinstance(configuration, LlamaCppConfiguration):
        raise TypeError("configuration must be a LlamaCppConfiguration")
    counter_path = configuration.token_counter_executable_path
    if counter_path is None:
        raise ValueError("native scene-planning token counter is not configured")
    prompts = tuple(rendered_prompts)
    if not prompts or any(not isinstance(prompt, str) for prompt in prompts):
        raise ValueError("rendered_prompts must contain at least one string")
    if any("\x00" in prompt for prompt in prompts):
        raise ValueError("rendered prompt contains a reserved protocol delimiter")
    if not os.access(counter_path, os.X_OK):
        raise ValueError("native scene-planning token counter is not executable")
    if timeout_seconds is not None and (
        isinstance(timeout_seconds, bool)
        or not isinstance(timeout_seconds, (int, float))
        or not math.isfinite(float(timeout_seconds))
        or timeout_seconds <= 0
    ):
        raise ValueError("timeout_seconds must be positive or None")
    if deadline is not None and not math.isfinite(deadline):
        raise ValueError("planning deadline must be finite")
    if timeout_seconds is not None:
        limit = started + timeout_seconds
        deadline = limit if deadline is None else min(deadline, limit)
    _verify_component_hashes(configuration, deadline=deadline)
    input_bytes = b"\x00".join(prompt.encode("utf-8") for prompt in prompts)
    try:
        expected_counter_sha256 = configuration._token_counter_executable_sha256
        if (
            expected_counter_sha256 is None
            or _sha256_file(counter_path, deadline=deadline) != expected_counter_sha256
        ):
            raise ValueError(
                "native token counter executable hash no longer matches its configuration pin"
            )
        completed = subprocess.run(
            [str(counter_path), str(configuration.model_component.path)],
            input=input_bytes,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            check=False,
            env=_owned_environment(metal=False),
            timeout=_remaining_seconds(deadline),
        )
    except TimeoutError:
        raise
    except (OSError, subprocess.SubprocessError) as error:
        raise RuntimeError("native scene-planning token count failed") from error
    _remaining_seconds(deadline)
    if completed.returncode != 0:
        raise RuntimeError("native scene-planning token count failed")
    try:
        values = completed.stdout.decode("ascii").splitlines()
    except UnicodeDecodeError as error:
        raise RuntimeError("native scene-planning token count returned invalid output") from error
    if len(values) != len(prompts) or any(not value.isdecimal() for value in values):
        raise RuntimeError("native scene-planning token count returned invalid output")
    counts = tuple(int(value) for value in values)
    if any(count <= 0 for count in counts):
        raise RuntimeError("native scene-planning token count returned invalid output")
    return counts


@dataclass(frozen=True, slots=True)
class RuntimeBuildEvidence:
    """Identify one built binary and its source and build records."""

    executable_path: Path
    source_version: str
    binary_sha256: str
    build_id: str
    evidence_sha256: str
    metal_enabled: bool | None = None

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "executable_path", _local_file(self.executable_path, "build executable")
        )
        if self.source_version not in {
            LLAMA_CPP_SOURCE_VERSION,
            LLAMA_CPP_SCENE_PLANNING_SOURCE_VERSION,
        }:
            raise ValueError("build source version does not match the configured source")
        if (
            self.source_version == LLAMA_CPP_SCENE_PLANNING_SOURCE_VERSION
            and self.binary_sha256 != LLAMA_CPP_SCENE_PLANNING_BINARY_SHA256
        ):
            raise ValueError("planning build binary does not match its pinned runner")
        _digest(self.binary_sha256, "binary sha256")
        _digest(self.evidence_sha256, "build evidence sha256")
        if not isinstance(self.build_id, str) or not self.build_id.strip():
            raise ValueError("build_id must identify the runtime build")
        if self.metal_enabled is not None and type(self.metal_enabled) is not bool:
            raise ValueError("metal_enabled must be a boolean or None")


@dataclass(frozen=True, slots=True)
class ResponseStreamVerification:
    """Record an observed stdout and stderr contract for one exact runtime."""

    executable_sha256: str
    source_version: str
    model_sha256: str
    projector_sha256: str
    inference_kind: InferenceKind
    schema_sha256: str
    stdout_contract: str
    stderr_contract: str
    evidence_sha256: str
    contract_id: str | None = None
    response_contract_identity_sha256: str | None = None

    def __post_init__(self) -> None:
        try:
            expected_source_version = _source_version_for(
                self.inference_kind, self.contract_id
            )
        except ValueError as error:
            raise ValueError("stream evidence workload identity does not match") from error
        if self.source_version != expected_source_version:
            raise ValueError("stream evidence source version does not match")
        if not isinstance(self.inference_kind, InferenceKind):
            raise TypeError("stream evidence inference_kind must be an InferenceKind")
        if self.contract_id is not None and not isinstance(self.contract_id, str):
            raise TypeError("stream evidence contract_id must be text or None")
        if self.contract_id is None:
            if self.response_contract_identity_sha256 is not None:
                raise ValueError(
                    "legacy stream evidence cannot bind a versioned contract identity"
                )
        elif self.response_contract_identity_sha256 is None:
            raise ValueError(
                "versioned stream evidence must bind its response contract identity"
            )
        else:
            _digest(
                self.response_contract_identity_sha256,
                "response contract identity sha256",
            )
        try:
            expected_schema_sha256 = response_contract(
                self.inference_kind, self.contract_id
            )["schema_sha256"]
        except (TypeError, ValueError) as error:
            raise ValueError("stream evidence contract identity is invalid") from error
        for field_name in (
            "executable_sha256",
            "model_sha256",
            "projector_sha256",
            "schema_sha256",
            "evidence_sha256",
        ):
            _digest(getattr(self, field_name), field_name)
        if self.schema_sha256 != expected_schema_sha256:
            raise ValueError("stream evidence schema does not match its contract")
        if self.stdout_contract != _STREAM_STDOUT_CONTRACT:
            raise ValueError("stream evidence must verify one JSON document on stdout")
        if self.stderr_contract != _STREAM_STDERR_CONTRACT:
            raise ValueError("stream evidence must verify diagnostics-only stderr")


@dataclass(frozen=True, slots=True)
class HardwareCompatibilityEvidence:
    """Bind a compatibility assessment to one runtime and component pair."""

    executable_sha256: str
    model_sha256: str
    projector_sha256: str
    hardware_fingerprint_sha256: str
    assessment: str
    evidence_sha256: str
    metal_device: str | None = None

    def __post_init__(self) -> None:
        for field_name in (
            "executable_sha256",
            "model_sha256",
            "projector_sha256",
            "hardware_fingerprint_sha256",
            "evidence_sha256",
        ):
            _digest(getattr(self, field_name), field_name)
        if self.assessment != "compatible":
            raise ValueError("hardware evidence must report compatible")
        if self.metal_device is not None and (
            not isinstance(self.metal_device, str)
            or not self.metal_device
            or self.metal_device != self.metal_device.strip()
            or not self.metal_device.isprintable()
        ):
            raise ValueError("metal_device must be a printable enumerated device name")
        if self.metal_device is not None:
            try:
                encoded_device = self.metal_device.encode("utf-8")
            except UnicodeEncodeError as error:
                raise ValueError("metal_device must be valid UTF-8 text") from error
            if len(encoded_device) > 128:
                raise ValueError("metal_device exceeds the supported name length")


@dataclass(frozen=True, slots=True)
class ResourceDemandEvidence:
    """Bind measured resource demand to the same runtime and execution bounds."""

    executable_sha256: str
    model_sha256: str
    projector_sha256: str
    hardware_fingerprint_sha256: str
    max_tokens: int
    context_tokens: int
    max_image_pixels: int | None
    measured_peak_bytes: int
    available_memory_bytes: int
    evidence_sha256: str
    image_min_tokens: int | None = None
    image_max_tokens: int | None = None
    coordinate_convention: str | None = None

    def __post_init__(self) -> None:
        for field_name in (
            "executable_sha256",
            "model_sha256",
            "projector_sha256",
            "hardware_fingerprint_sha256",
            "evidence_sha256",
        ):
            _digest(getattr(self, field_name), field_name)
        for field_name in (
            "max_tokens",
            "context_tokens",
            "measured_peak_bytes",
            "available_memory_bytes",
        ):
            value = getattr(self, field_name)
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"{field_name} must be a positive integer")
        if self.measured_peak_bytes > self.available_memory_bytes:
            raise ValueError("measured resource demand exceeds available memory")
        if self.max_image_pixels is not None and (
            isinstance(self.max_image_pixels, bool)
            or not isinstance(self.max_image_pixels, int)
            or self.max_image_pixels <= 0
        ):
            raise ValueError("max_image_pixels must be a positive integer or None")
        if (self.image_min_tokens is None) != (self.image_max_tokens is None):
            raise ValueError("image-token bounds must be supplied together")
        if self.image_min_tokens is not None:
            for name, value in (
                ("image_min_tokens", self.image_min_tokens),
                ("image_max_tokens", self.image_max_tokens),
            ):
                if (
                    isinstance(value, bool)
                    or not isinstance(value, int)
                    or value <= 0
                    or value > _QWEN_MAX_IMAGE_TOKENS
                ):
                    raise ValueError(
                        f"{name} must be between 1 and {_QWEN_MAX_IMAGE_TOKENS}"
                    )
            if self.image_min_tokens > self.image_max_tokens:
                raise ValueError("image_min_tokens cannot exceed image_max_tokens")
            if self.coordinate_convention != "processed-image-pixels":
                raise ValueError("Qwen resource evidence requires its coordinate convention")
        elif self.coordinate_convention is not None:
            raise ValueError("coordinate convention requires image-token bounds")


@dataclass(frozen=True, slots=True)
class RuntimeQualification:
    """Bind static runtime identity and optional execution qualification records."""

    build: RuntimeBuildEvidence
    response_stream: ResponseStreamVerification | None
    hardware: HardwareCompatibilityEvidence | None
    resources: ResourceDemandEvidence | None

    def __post_init__(self) -> None:
        if not isinstance(self.build, RuntimeBuildEvidence):
            raise TypeError("build must be an explicit evidence record")
        dynamic_records = (
            ("response_stream", self.response_stream, ResponseStreamVerification),
            ("hardware", self.hardware, HardwareCompatibilityEvidence),
            ("resources", self.resources, ResourceDemandEvidence),
        )
        absent = [record is None for _, record, _ in dynamic_records]
        if any(absent) and not all(absent):
            raise TypeError("execution qualification evidence must be complete or deferred")
        for name, record, record_type in dynamic_records:
            if record is not None and not isinstance(record, record_type):
                raise TypeError(f"{name} must be an explicit evidence record or None")

    def require_static_for(
        self,
        configuration: LlamaCppConfiguration,
        kind: InferenceKind,
        contract_id: str | None = None,
        *,
        deadline: float | None = None,
    ) -> None:
        """Require exact build, component, host and Metal selection before calibration."""
        if not isinstance(configuration, LlamaCppConfiguration):
            raise TypeError("configuration must be a LlamaCppConfiguration")
        if not isinstance(kind, InferenceKind):
            raise TypeError("kind must be an InferenceKind")
        if contract_id is not None and not isinstance(contract_id, str):
            raise TypeError("contract_id must be text or None")
        try:
            expected_source_version = _source_version_for(kind, contract_id)
        except ValueError as error:
            raise RuntimeQualificationError(
                "runtime contract does not match the inference kind"
            ) from error
        _verify_component_hashes(configuration, deadline=deadline)
        binary_sha256 = _sha256_file(configuration.executable_path, deadline=deadline)
        if (
            self.build.executable_path != configuration.executable_path
            or self.build.source_version != expected_source_version
            or self.build.binary_sha256 != binary_sha256
            or (
                expected_source_version == LLAMA_CPP_SCENE_PLANNING_SOURCE_VERSION
                and binary_sha256 != LLAMA_CPP_SCENE_PLANNING_BINARY_SHA256
            )
        ):
            raise RuntimeQualificationError("runtime build evidence does not match binary")
        if configuration.hardware_fingerprint_sha256 is None:
            raise RuntimeQualificationError("hardware fingerprint evidence is required")
        if configuration.metal_device is not None and self.build.metal_enabled is not True:
            raise RuntimeQualificationError("Metal build evidence is required for calibration")
        if self.hardware is not None and (
            self.hardware.executable_sha256 != binary_sha256
            or self.hardware.model_sha256 != configuration.model_component.sha256
            or self.hardware.projector_sha256 != configuration.projector_component.sha256
            or self.hardware.hardware_fingerprint_sha256
            != configuration.hardware_fingerprint_sha256
            or self.hardware.assessment != "compatible"
            or (
                configuration.metal_device is not None
                and self.hardware.metal_device != configuration.metal_device
            )
        ):
            raise RuntimeQualificationError("hardware evidence does not match configuration")

    def require_for(
        self,
        configuration: LlamaCppConfiguration,
        prepared: PreparedInvocation,
    ) -> "DispatchQualificationReceipt":
        """Reject any evidence set that does not match this exact invocation."""
        if not isinstance(configuration, LlamaCppConfiguration):
            raise TypeError("configuration must be a LlamaCppConfiguration")
        if not isinstance(prepared, PreparedInvocation):
            raise TypeError("prepared must be a PreparedInvocation")
        if prepared.runtime_config != configuration:
            raise RuntimeQualificationError("qualification is bound to another configuration")

        return self._require_bindings(
            configuration,
            prepared.request.kind,
            expected_schema_sha256=prepared.schema_sha256,
            deadline=prepared.verification_deadline,
            expected_contract_id=prepared.request.contract_id,
            expected_contract_identity_sha256=response_contract_identity_sha256(
                prepared.request.kind, prepared.request.contract_id
            ),
        )

    def require_for_admission(
        self,
        configuration: LlamaCppConfiguration,
        kind: InferenceKind,
        contract_id: str | None = None,
        *,
        deadline: float | None = None,
    ) -> "DispatchQualificationReceipt":
        """Check existing evidence before a matching workload enters the queue."""
        if not isinstance(configuration, LlamaCppConfiguration):
            raise TypeError("configuration must be a LlamaCppConfiguration")
        if not isinstance(kind, InferenceKind):
            raise TypeError("kind must be an InferenceKind")
        _verify_component_hashes(configuration, deadline=deadline)
        return self._require_bindings(
            configuration,
            kind,
            deadline=deadline,
            expected_schema_sha256=response_contract(kind, contract_id)["schema_sha256"],
            expected_contract_id=contract_id,
            expected_contract_identity_sha256=response_contract_identity_sha256(
                kind, contract_id
            ),
        )

    def _require_bindings(
        self,
        configuration: LlamaCppConfiguration,
        kind: InferenceKind,
        *,
        expected_schema_sha256: str,
        expected_contract_id: str | None,
        expected_contract_identity_sha256: str | None,
        deadline: float | None,
    ) -> "DispatchQualificationReceipt":
        """Match all qualification records to one runtime, kind, and bound."""

        binary_sha256 = _sha256_file(configuration.executable_path, deadline=deadline)
        model_sha256 = configuration.model_component.sha256
        projector_sha256 = configuration.projector_component.sha256
        build = self.build
        stream = self.response_stream
        hardware = self.hardware
        resources = self.resources
        if stream is None or hardware is None or resources is None:
            raise RuntimeQualificationError(
                "stream, hardware, and resource evidence are required for ordinary dispatch"
            )
        try:
            expected_source_version = _source_version_for(
                kind, expected_contract_id
            )
        except ValueError as error:
            raise RuntimeQualificationError(
                "runtime contract does not match the inference kind"
            ) from error
        if (
            build.executable_path != configuration.executable_path
            or build.source_version != expected_source_version
            or build.binary_sha256 != binary_sha256
            or (
                expected_source_version == LLAMA_CPP_SCENE_PLANNING_SOURCE_VERSION
                and binary_sha256 != LLAMA_CPP_SCENE_PLANNING_BINARY_SHA256
            )
        ):
            raise RuntimeQualificationError("runtime build evidence does not match binary")

        if (
            stream.executable_sha256 != binary_sha256
            or stream.source_version != expected_source_version
            or stream.model_sha256 != model_sha256
            or stream.projector_sha256 != projector_sha256
            or stream.inference_kind is not kind
            or stream.contract_id != expected_contract_id
            or stream.schema_sha256 != expected_schema_sha256
            or stream.response_contract_identity_sha256
            != expected_contract_identity_sha256
            or stream.stdout_contract != _STREAM_STDOUT_CONTRACT
            or stream.stderr_contract != _STREAM_STDERR_CONTRACT
        ):
            raise RuntimeQualificationError("response stream evidence does not match invocation")

        if configuration.metal_device is not None and (
            build.metal_enabled is not True
            or hardware.metal_device != configuration.metal_device
        ):
            raise RuntimeQualificationError(
                "Metal build and selected-device evidence do not match invocation"
            )
        if configuration.hardware_fingerprint_sha256 is None:
            raise RuntimeQualificationError("hardware fingerprint evidence is required")
        if (
            hardware.executable_sha256 != binary_sha256
            or hardware.model_sha256 != model_sha256
            or hardware.projector_sha256 != projector_sha256
            or hardware.hardware_fingerprint_sha256
            != configuration.hardware_fingerprint_sha256
            or hardware.assessment != "compatible"
        ):
            raise RuntimeQualificationError("hardware compatibility evidence does not match")
        if (
            resources.executable_sha256 != binary_sha256
            or resources.model_sha256 != model_sha256
            or resources.projector_sha256 != projector_sha256
            or resources.hardware_fingerprint_sha256
            != configuration.hardware_fingerprint_sha256
            or resources.max_tokens != configuration.max_tokens
            or resources.context_tokens != configuration.context_tokens
            or resources.max_image_pixels
            != (
                MAX_INFERENCE_IMAGE_PIXELS
                if kind is InferenceKind.VISION
                else None
            )
            or resources.image_min_tokens != configuration.image_min_tokens
            or resources.image_max_tokens != configuration.image_max_tokens
            or resources.coordinate_convention
            != configuration.coordinate_convention
            or resources.measured_peak_bytes > resources.available_memory_bytes
        ):
            raise RuntimeQualificationError(
                "resource evidence does not match invocation bounds"
            )

        return DispatchQualificationReceipt(
            source_version=build.source_version,
            build_id=build.build_id,
            executable_sha256=binary_sha256,
            model_sha256=model_sha256,
            projector_sha256=projector_sha256,
            hardware_fingerprint_sha256=hardware.hardware_fingerprint_sha256,
            stream_evidence_sha256=stream.evidence_sha256,
            build_evidence_sha256=build.evidence_sha256,
            hardware_evidence_sha256=hardware.evidence_sha256,
            resource_evidence_sha256=resources.evidence_sha256,
        )


@dataclass(frozen=True, slots=True)
class DispatchQualificationReceipt:
    """Summarize the records that authorized one exact direct invocation."""

    source_version: str
    build_id: str
    executable_sha256: str
    model_sha256: str
    projector_sha256: str
    hardware_fingerprint_sha256: str
    stream_evidence_sha256: str
    build_evidence_sha256: str
    hardware_evidence_sha256: str
    resource_evidence_sha256: str


@dataclass(frozen=True, slots=True)
class LlamaCppOutcome:
    """Return validated output beside text-free supervisor evidence."""

    response: ResponseResult
    observation: ProcessObservation
    qualification: DispatchQualificationReceipt | None
    stdout_prefix: bytes
    stdout_bytes: int
    stdout_sha256: str
    stderr_prefix: bytes = b""

    def __post_init__(self) -> None:
        if not isinstance(self.stdout_prefix, bytes):
            raise TypeError("stdout_prefix must be bytes")
        if not isinstance(self.stderr_prefix, bytes):
            raise TypeError("stderr_prefix must be bytes")
        if len(self.stderr_prefix) > _MAX_METAL_CALIBRATION_STDERR_BYTES:
            raise ValueError("stderr_prefix exceeds the calibration diagnostic bound")
        if len(self.stdout_prefix) > _MAX_RESPONSE_BYTES:
            raise ValueError("stdout_prefix exceeds the capture limit")
        if (
            isinstance(self.stdout_bytes, bool)
            or not isinstance(self.stdout_bytes, int)
            or self.stdout_bytes < len(self.stdout_prefix)
        ):
            raise ValueError("stdout_bytes must include the captured prefix")
        _digest(self.stdout_sha256, "stdout_sha256")
        if (
            self.stdout_bytes != self.observation.stdout_bytes
            or self.stdout_sha256 != self.observation.stdout_sha256
        ):
            raise ValueError("stdout capture does not match supervisor observation")
        if (
            self.stdout_bytes == len(self.stdout_prefix)
            and self.stdout_sha256
            != hashlib.sha256(self.stdout_prefix).hexdigest()
        ):
            raise ValueError("complete stdout digest does not match captured bytes")

    @property
    def stdout_prefix_sha256(self) -> str:
        """Return a digest for the retained prefix, including partial captures."""
        return hashlib.sha256(self.stdout_prefix).hexdigest()

    @property
    def capture_record(self) -> dict[str, object]:
        """Return the bounded response data and hashes for attempt persistence."""
        return {
            "response_bytes": self.stdout_prefix,
            "response_size": self.stdout_bytes,
            "response_sha256": self.stdout_sha256,
        }


@contextmanager
def private_workspace(parent: Path | None = None) -> Iterator[Path]:
    """Create a private directory for prompt and schema files."""
    parent_path = None
    if parent is not None:
        parent_path = Path(parent).resolve(strict=True)
        if not parent_path.is_dir():
            raise ValueError("workspace parent must be a directory")
    with tempfile.TemporaryDirectory(
        prefix="llama-inference-",
        dir=str(parent_path) if parent_path is not None else None,
    ) as temporary_path:
        workspace = Path(temporary_path)
        os.chmod(workspace, 0o700)
        yield workspace
def prepare_invocation(
    configuration: LlamaCppConfiguration,
    request: LlamaCppRequest,
    *,
    workspace: Path,
    verification_deadline: float | None = None,
) -> PreparedInvocation:
    """Write private inputs and build an argv vector for the pinned CLI."""
    if not isinstance(configuration, LlamaCppConfiguration):
        raise TypeError("configuration must be a LlamaCppConfiguration")
    if not isinstance(request, LlamaCppRequest):
        raise TypeError("request must be a LlamaCppRequest")
    if request.contract_id == SCENE_PLANNING_CONTRACT_ID and (
        configuration.context_tokens != MAX_CONTEXT_TOKENS
        or configuration.max_tokens != _MAX_GENERATION_TOKENS
    ):
        raise ValueError(
            "scene planning requires exactly 4096 context tokens and 512 output tokens"
        )
    _verify_component_hashes(configuration, deadline=verification_deadline)
    private_path = _private_directory(Path(workspace))
    image_path: Path | None = None
    processed_image_geometry: QwenImageGeometry | None = None
    if request.kind is InferenceKind.VISION:
        if request.image_path is None:
            raise ValueError("vision inference requires an image")
        image_path = _local_file(request.image_path, "local image")
        if "," in str(image_path):
            raise ValueError("local image path cannot contain a comma")
    elif request.image_path is not None:
        raise ValueError("text inference cannot include an image")
    if configuration.coordinate_convention is not None:
        if request.kind is not InferenceKind.VISION or image_path is None:
            raise ValueError("Qwen coordinate processing requires a vision image")
        if (
            configuration.image_min_tokens is None
            or configuration.image_max_tokens is None
        ):
            raise ValueError("Qwen image-token bounds are missing")
        with image_path.open("rb") as source:
            image_info = validate_image(
                source, max_pixels=MAX_INFERENCE_IMAGE_PIXELS
            )
        processed_image_geometry = qwen_processed_image_geometry(
            image_info.width,
            image_info.height,
            image_min_tokens=configuration.image_min_tokens,
            image_max_tokens=configuration.image_max_tokens,
        )

    contract = _contract_mapping(request.kind, request.contract_id)
    schema = response_schema(request.kind, request.contract_id)
    schema_text = json.dumps(
        schema,
        ensure_ascii=False,
        allow_nan=False,
        indent=2,
        sort_keys=True,
    ) + "\n"
    prompt_path = private_path / "prompt.txt"
    schema_path = private_path / "response-schema.json"
    _write_private_file(prompt_path, request.prompt)
    _write_private_file(schema_path, schema_text)

    argv = _build_argv(
        configuration,
        request,
        prompt_path=prompt_path,
        schema_path=schema_path,
        image_path=image_path,
    )
    environment = _owned_environment(
        metal=configuration.metal_device is not None
    )
    return PreparedInvocation(
        runtime_config=configuration,
        request=request,
        workspace=private_path,
        argv=tuple(argv),
        environment=environment,
        schema_sha256=contract["schema_sha256"],
        processed_image_geometry=processed_image_geometry,
        verification_deadline=verification_deadline,
    )


def execute_invocation(
    prepared: PreparedInvocation,
    supervisor: ProcessSupervisor,
    *,
    qualification: RuntimeQualification | None,
    calibration: bool = False,
) -> LlamaCppOutcome:
    """Run once with a bounded response and optional Metal diagnostics."""
    if not isinstance(prepared, PreparedInvocation):
        raise TypeError("prepared must be a PreparedInvocation")
    if not isinstance(qualification, RuntimeQualification):
        raise RuntimeQualificationError(
            "explicit build, stream, hardware, and resource evidence is required"
        )
    if not isinstance(calibration, bool):
        raise TypeError("calibration must be a bool")
    if not isinstance(supervisor, ProcessSupervisor):
        raise TypeError("supervisor must be a ProcessSupervisor")
    receipt = (
        None
        if calibration
        else qualification.require_for(prepared.runtime_config, prepared)
    )
    if calibration:
        qualification.require_static_for(
            prepared.runtime_config,
            prepared.request.kind,
            prepared.request.contract_id,
            deadline=prepared.verification_deadline,
        )
    _validate_prepared_invocation(prepared)
    _remaining_seconds(prepared.verification_deadline)
    metal_calibration_diagnostics = (
        calibration and prepared.runtime_config.metal_device is not None
    )
    captured = supervisor.run_capturing_streams(
        prepared.argv,
        env=prepared.environment,
        cwd=prepared.workspace,
        max_stdout_bytes=_MAX_RESPONSE_BYTES,
        max_stderr_bytes=(
            _MAX_METAL_CALIBRATION_STDERR_BYTES
            if metal_calibration_diagnostics
            else 0
        ),
        metal_calibration_diagnostics=metal_calibration_diagnostics,
    )
    response = _validate_captured(prepared, captured)
    return LlamaCppOutcome(
        response=response,
        observation=captured.observation,
        qualification=receipt,
        stdout_prefix=captured.stdout_prefix,
        stdout_bytes=captured.observation.stdout_bytes,
        stdout_sha256=captured.observation.stdout_sha256,
        stderr_prefix=captured.stderr_prefix,
    )


def summarize_metal_calibration_diagnostics(
    stderr_prefix: bytes,
    *,
    stderr_bytes: int,
    kind: InferenceKind,
    device: str,
    projector_offload_requested: bool = False,
    expected_projector_grid: tuple[int, int] | None = None,
) -> dict[str, object]:
    """Summarize bounded Metal and image-token evidence without retaining logs.

    Qwen grid dimensions come from the verified processed canvas and projector
    metadata. The observed image-token count comes from completed runtime batches.
    """
    if not isinstance(stderr_prefix, bytes):
        raise TypeError("stderr_prefix must be bytes")
    if (
        isinstance(stderr_bytes, bool)
        or not isinstance(stderr_bytes, int)
        or stderr_bytes != len(stderr_prefix)
    ):
        raise RuntimeQualificationError(
            "complete Metal diagnostics are required",
            evidence_stage="diagnostic_stream",
        )
    if not isinstance(kind, InferenceKind):
        raise TypeError("kind must be an InferenceKind")
    if type(projector_offload_requested) is not bool:
        raise TypeError("projector_offload_requested must be a boolean")
    if expected_projector_grid is not None and (
        kind is not InferenceKind.VISION
        or not isinstance(expected_projector_grid, tuple)
        or len(expected_projector_grid) != 2
        or any(
            isinstance(value, bool) or not isinstance(value, int) or value <= 0
            for value in expected_projector_grid
        )
    ):
        raise ValueError("expected_projector_grid must be a positive vision grid")
    if not isinstance(device, str) or not device:
        raise ValueError("device must be a non-empty backend device name")
    try:
        diagnostics = stderr_prefix.decode("utf-8", errors="strict")
    except UnicodeDecodeError as error:
        raise RuntimeQualificationError(
            "Metal diagnostics are not valid UTF-8",
            evidence_stage="diagnostic_stream",
        ) from error

    selected_device = re.compile(
        rf"\busing device\s+{re.escape(device)}\s+\([^\r\n]*\)"
    )
    if selected_device.search(diagnostics) is None:
        raise RuntimeQualificationError(
            "runtime did not report the selected Metal device",
            evidence_stage="metal_device",
        )

    offload_records = [
        (int(offloaded), int(total))
        for offloaded, total in re.findall(
            r"\boffloaded\s+(\d+)\s*/\s*(\d+)\s+layers to GPU\b",
            diagnostics,
        )
    ]
    if not offload_records:
        raise RuntimeQualificationError(
            "runtime did not report complete GPU layer offload",
            evidence_stage="model_offload",
        )
    offloaded_layers, total_layers = max(offload_records, key=lambda pair: pair[1])
    if offloaded_layers <= 0 or total_layers <= 0 or offloaded_layers != total_layers:
        raise RuntimeQualificationError(
            "runtime did not offload all model layers to Metal",
            evidence_stage="model_offload",
        )

    buffer_pattern = re.compile(
        rf"\b{re.escape(device)}(?:_[A-Za-z0-9]+)?\s+"
        r"(model|KV|compute|output) buffer size\s*=\s*([0-9]+(?:\.[0-9]+)?) MiB\b"
    )
    buffer_bytes = 0
    buffer_counts = {"model": 0, "KV": 0, "compute": 0, "output": 0}
    for category, size_mib in buffer_pattern.findall(diagnostics):
        size_bytes = int(round(float(size_mib) * 1024 * 1024))
        if size_bytes <= 0:
            continue
        buffer_bytes += size_bytes
        buffer_counts[category] += 1
    if buffer_counts["model"] == 0 or buffer_bytes == 0:
        raise RuntimeQualificationError(
            "runtime Metal buffer allocation evidence is missing",
            evidence_stage="metal_buffers",
        )
    projector_metal_backend_observed = False
    if kind is InferenceKind.VISION:
        if re.search(
            r"\bthe CLIP graph uses unsupported operators by the backend\b",
            diagnostics,
            re.IGNORECASE,
        ):
            raise RuntimeQualificationError(
                "vision projector reports unsupported operators for its Metal backend",
                evidence_stage="projector_operators",
            )
        if re.search(r"\bCLIP using CPU backend\b", diagnostics, re.IGNORECASE):
            raise RuntimeQualificationError(
                "vision projector selected the CPU backend",
                evidence_stage="projector_backend",
            )
        if re.search(
            r"\bflash attention is not supported by the current backend; "
            r"falling back to CPU\b",
            diagnostics,
            re.IGNORECASE,
        ):
            raise RuntimeQualificationError(
                "vision projector reports a CPU fallback",
                evidence_stage="projector_backend",
            )
        projector_metal_backend_observed = (
            re.search(
                rf"\bCLIP using {re.escape(device)} backend\b",
                diagnostics,
                re.IGNORECASE,
            )
            is not None
        )
        if not projector_metal_backend_observed:
            raise RuntimeQualificationError(
                "vision qualification requires a CLIP backend on the selected Metal device",
                evidence_stage="projector_backend",
            )
        if buffer_counts["compute"] == 0 or not projector_offload_requested:
            raise RuntimeQualificationError(
                "vision request lacks Metal compute-buffer evidence",
                evidence_stage="projector_offload",
            )

    result: dict[str, object] = {
        "version": 1,
        "selected_device": device,
        "offloaded_layers": offloaded_layers,
        "total_layers": total_layers,
        "metal_buffer_bytes": buffer_bytes,
        "model_buffer_count": buffer_counts["model"],
        "kv_buffer_count": buffer_counts["KV"],
        "compute_buffer_count": buffer_counts["compute"],
        "output_buffer_count": buffer_counts["output"],
        "projector_offload_requested": projector_offload_requested,
        "projector_metal_backend_observed": projector_metal_backend_observed,
    }
    if expected_projector_grid is not None:
        patch_sizes = {
            int(value)
            for value in re.findall(r"\bpatch_size:\s*(\d+)\b", diagnostics)
        }
        merge_sizes = {
            int(value)
            for value in re.findall(r"\bn_merge:\s*(\d+)\b", diagnostics)
        }
        flash_attention = {
            value.lower()
            for value in re.findall(
                r"\bflash attention is\s+(enabled|disabled)\b",
                diagnostics,
                re.IGNORECASE,
            )
        }
        expected_width, expected_height = expected_projector_grid
        encoding_started = len(
            re.findall(r"\bencoding image slice\.\.\.", diagnostics)
        )
        encoding_completed = len(re.findall(
            r"\bimage slice encoded in\s+\d+\s+ms\b", diagnostics
        ))
        image_batches = [
            (int(index), int(total), int(token_count))
            for index, total, token_count in re.findall(
                r"\bdecoding image batch\s+(\d+)/(\d+),\s*"
                r"n_tokens_batch\s*=\s*(\d+)\b",
                diagnostics,
            )
        ]
        completed_batches = [
            (int(index), int(total))
            for index, total in re.findall(
                r"\bimage decoded\s+\(batch\s+(\d+)/(\d+)\)\s+in\s+\d+\s+ms\b",
                diagnostics,
            )
        ]
        expected_image_tokens = expected_width * expected_height
        observed_image_tokens = sum(batch[2] for batch in image_batches)
        batch_total = image_batches[0][1] if image_batches else 0
        if (
            patch_sizes != {_QWEN_PATCH_SIZE}
            or merge_sizes != {_QWEN_SPATIAL_MERGE_SIZE}
            or len(flash_attention) != 1
        ):
            raise RuntimeQualificationError(
                "runtime projector metadata does not match the Qwen configuration",
                evidence_stage="projector_metadata",
            )
        if (
            encoding_started != 1
            or encoding_completed != 1
            or len(image_batches) != batch_total
            or batch_total <= 0
            or [batch[0] for batch in image_batches]
            != list(range(1, batch_total + 1))
            or any(batch[1] != batch_total or batch[2] <= 0 for batch in image_batches)
            or completed_batches
            != [(batch[0], batch[1]) for batch in image_batches]
            or observed_image_tokens != expected_image_tokens
        ):
            raise RuntimeQualificationError(
                "runtime image-token batches do not match the Qwen configuration",
                evidence_stage="projector_image_execution",
            )
        if not projector_metal_backend_observed:
            raise RuntimeQualificationError(
                "Qwen projector Metal execution evidence is missing",
                evidence_stage="projector_backend",
            )
        result["projector_execution"] = {
            "backend": device,
            "patch_size": _QWEN_PATCH_SIZE,
            "spatial_merge_size": _QWEN_SPATIAL_MERGE_SIZE,
            "derived_grid_width": expected_width,
            "derived_grid_height": expected_height,
            "grid_source": "processed_canvas_and_projector_metadata",
            "expected_merged_image_tokens": expected_image_tokens,
            "observed_image_tokens": observed_image_tokens,
            "completed_image_batches": len(image_batches),
            "flash_attention": next(iter(flash_attention)),
            "unsupported_operators_observed": False,
        }
    return result


def _owned_environment(*, metal: bool = False) -> Mapping[str, str]:
    """Build a minimal child environment for the selected runtime.

    Mac Metal launches resolve their legacy cache inside the private working
    directory. Other platforms keep the existing environment contract.
    """
    environment = {
        "PATH": os.defpath,
        "LLAMA_OFFLINE": "1",
        "LC_ALL": "C",
    }
    if metal:
        environment["LLAMA_CACHE"] = LLAMA_CPP_CACHE_DIRECTORY
    return MappingProxyType(environment)


def _build_argv(
    configuration: LlamaCppConfiguration,
    request: LlamaCppRequest,
    *,
    prompt_path: Path,
    schema_path: Path,
    image_path: Path | None,
) -> tuple[str, ...]:
    scene_planning = (
        request.kind is InferenceKind.TEXT
        and request.contract_id == SCENE_PLANNING_CONTRACT_ID
    )
    argv = [
        str(configuration.executable_path),
        "--model",
        str(configuration.model_component.path),
    ]
    if not scene_planning:
        argv.extend(("--mmproj", str(configuration.projector_component.path)))
    argv.extend(
        (
            "--ctx-size",
            str(configuration.context_tokens),
            "--offline",
            "--file",
            str(prompt_path),
            "--json-schema-file",
            str(schema_path),
            "--predict",
            str(configuration.max_tokens),
            "--no-perf",
        )
    )
    if scene_planning:
        # Keep JSON-escaped planning content identical to the counted prompt.
        argv.extend(("--single-turn", "--no-escape"))
    if (
        request.kind is InferenceKind.VISION
        and configuration.image_min_tokens is not None
        and configuration.image_max_tokens is not None
    ):
        argv.extend(
            (
                "--image-min-tokens",
                str(configuration.image_min_tokens),
                "--image-max-tokens",
                str(configuration.image_max_tokens),
            )
        )
    if configuration.metal_device is not None:
        argv.extend(
            ("--n-gpu-layers", "all", "--device", configuration.metal_device)
        )
        if not scene_planning:
            argv.append("--mmproj-offload")
        argv.extend(("--log-verbosity", "3"))
    if image_path is not None:
        argv.extend(("--image", str(image_path)))
    if request.prompt in argv:
        raise ValueError("prompt must not appear in process arguments")
    return tuple(argv)


def configuration_for_request(
    configuration: LlamaCppConfiguration,
    request: LlamaCppRequest,
    *,
    workspace: Path,
) -> dict[str, object]:
    """Return declared launch identity without preparing files or hashing assets."""
    if not isinstance(configuration, LlamaCppConfiguration):
        raise TypeError("configuration must be a LlamaCppConfiguration")
    if not isinstance(request, LlamaCppRequest):
        raise TypeError("request must be a LlamaCppRequest")
    private_path = Path(workspace)
    image_path = (
        None if request.image_path is None else Path(request.image_path)
    )
    argv = _build_argv(
        configuration,
        request,
        prompt_path=private_path / "prompt.txt",
        schema_path=private_path / "response-schema.json",
        image_path=image_path,
    )
    environment = _owned_environment(metal=configuration.metal_device is not None)
    return _invocation_configuration(configuration, request, argv, environment)


def _validate_prepared_invocation(prepared: PreparedInvocation) -> None:
    """Check generated files and process inputs again immediately before spawn."""
    workspace = _private_directory(prepared.workspace)
    if workspace != prepared.workspace:
        raise RuntimeQualificationError("prepared invocation workspace changed")
    prompt_path = workspace / "prompt.txt"
    schema_path = workspace / "response-schema.json"
    try:
        prompt_mode = stat.S_IMODE(prompt_path.stat().st_mode)
        schema_mode = stat.S_IMODE(schema_path.stat().st_mode)
        prompt = prompt_path.read_text(encoding="utf-8")
        schema_text = schema_path.read_text(encoding="utf-8")
    except (OSError, UnicodeError) as error:
        raise RuntimeQualificationError("prepared invocation files are unavailable") from error
    if prompt_mode != 0o600 or schema_mode != 0o600:
        raise RuntimeQualificationError("prepared invocation files are not private")
    if prompt != prepared.request.prompt:
        raise RuntimeQualificationError("prepared prompt file changed")
    try:
        _verify_component_hashes(
            prepared.runtime_config, deadline=prepared.verification_deadline
        )
    except ValueError as error:
        raise RuntimeQualificationError(
            "model or projector component hash no longer matches its pin"
        ) from error

    schema = response_schema(
        prepared.request.kind, prepared.request.contract_id
    )
    expected_schema_text = json.dumps(
        schema,
        ensure_ascii=False,
        allow_nan=False,
        indent=2,
        sort_keys=True,
    ) + "\n"
    contract = _contract_mapping(
        prepared.request.kind, prepared.request.contract_id
    )
    if (
        schema_text != expected_schema_text
        or prepared.schema_sha256 != contract["schema_sha256"]
    ):
        raise RuntimeQualificationError("prepared response schema changed")

    image_path = None
    if prepared.request.kind is InferenceKind.VISION:
        if prepared.request.image_path is None:
            raise RuntimeQualificationError("vision invocation has no local image")
        image_path = _local_file(prepared.request.image_path, "local image")
    elif prepared.request.image_path is not None:
        raise RuntimeQualificationError("text invocation includes an image")
    expected_geometry: QwenImageGeometry | None = None
    if prepared.runtime_config.coordinate_convention is not None:
        if image_path is None:
            raise RuntimeQualificationError("Qwen invocation has no local image")
        image_min_tokens = prepared.runtime_config.image_min_tokens
        image_max_tokens = prepared.runtime_config.image_max_tokens
        if image_min_tokens is None or image_max_tokens is None:
            raise RuntimeQualificationError("Qwen image-token bounds are missing")
        with image_path.open("rb") as source:
            image_info = validate_image(
                source, max_pixels=MAX_INFERENCE_IMAGE_PIXELS
            )
        expected_geometry = qwen_processed_image_geometry(
            image_info.width,
            image_info.height,
            image_min_tokens=image_min_tokens,
            image_max_tokens=image_max_tokens,
        )
    if prepared.processed_image_geometry != expected_geometry:
        raise RuntimeQualificationError("prepared image geometry changed")
    expected_argv = _build_argv(
        prepared.runtime_config,
        prepared.request,
        prompt_path=prompt_path,
        schema_path=schema_path,
        image_path=image_path,
    )
    if prepared.argv != expected_argv:
        raise RuntimeQualificationError("prepared invocation arguments changed")
    metal = prepared.runtime_config.metal_device is not None
    if dict(prepared.environment) != dict(_owned_environment(metal=metal)):
        raise RuntimeQualificationError("prepared invocation environment changed")
    if metal:
        cache_directory = Path(prepared.environment["LLAMA_CACHE"])
        if cache_directory.is_absolute():
            raise RuntimeQualificationError(
                "prepared invocation cache path must be relative"
            )
        try:
            (workspace / cache_directory).resolve(strict=False).relative_to(workspace)
        except (OSError, RuntimeError, ValueError) as error:
            raise RuntimeQualificationError(
                "prepared invocation cache path escapes the private workspace"
            ) from error
    privacy = invocation_privacy_settings(
        prepared.argv,
        prepared.environment,
        allow_owned_llama_cache=metal,
    )
    if set(privacy) != _PRIVACY_SETTING_NAMES or any(
        value is not False for value in privacy.values()
    ):
        raise RuntimeQualificationError("prepared invocation privacy settings are unverified")


def _validate_captured(
    prepared: PreparedInvocation,
    captured: CapturedStreams,
) -> ResponseResult:
    if captured.observation.stdout_bytes != len(captured.stdout_prefix):
        return ResponseResult(ResponseCategory.RESPONSE_CAPTURE_OVERFLOW)
    if captured.observation.exit_code != 0:
        return ResponseResult(ResponseCategory.RUNTIME_FAILURE)
    try:
        raw_response = captured.stdout_prefix.decode("utf-8", errors="strict")
    except UnicodeDecodeError:
        return ResponseResult(
            ResponseCategory.MALFORMED_JSON_UNKNOWN_TERMINATION,
            detail="response stream is not valid UTF-8",
        )
    if prepared.request.kind is InferenceKind.TEXT:
        if prepared.request.contract_id == SCENE_PLANNING_CONTRACT_ID:
            return validate_scene_planning_response(raw_response)
        source_text = prepared.request.source_text
        if source_text is None:
            source_text = prepared.request.prompt
        return validate_text_response(raw_response, source_text)
    if (
        prepared.runtime_config.coordinate_convention is not None
        and prepared.request.contract_id is None
    ):
        geometry = prepared.processed_image_geometry
        if geometry is None:
            raise RuntimeQualificationError("Qwen processed image geometry is missing")
        return _validate_qwen_vision_response(
            raw_response,
            geometry=geometry,
        )
    return validate_vision_response(
        raw_response, prepared.request.contract_id
    )


def _qwen_context_token_upper_bound(
    prepared: PreparedInvocation,
) -> int | None:
    """Bound Qwen prompt, image and generation tokens for preflight admission.

    Qwen's byte-level tokenizer can emit at most one token per UTF-8 prompt
    byte. The 1,024-token reserve exceeds the pinned GGUF's 1,017-byte chat
    template. The MTMD CLI disables Jinja, so the reserve is conservative room
    for chat wrappers rather than a claim that the Jinja source is rendered.
    The remaining terms count the media marker, vision delimiters, image
    positions, one extra token, and the configured output allowance.
    """
    if prepared.runtime_config.coordinate_convention is None:
        return None
    geometry = prepared.processed_image_geometry
    if not isinstance(geometry, QwenImageGeometry):
        raise RuntimeQualificationError("Qwen processed image geometry is missing")
    prompt_bytes = len(prepared.request.prompt.encode("utf-8"))
    return (
        prompt_bytes
        + _QWEN_CHAT_TEMPLATE_TOKEN_BOUND
        + len("<__media__>".encode("utf-8"))
        + 2
        + geometry.merged_image_tokens
        + 1
        + prepared.runtime_config.max_tokens
    )


def _validate_qwen_vision_response(
    raw_json: str,
    *,
    geometry: QwenImageGeometry,
) -> ResponseResult:
    """Map Qwen canvas boxes into the source image before semantic validation."""
    if not isinstance(geometry, QwenImageGeometry):
        raise ValueError("Qwen image geometry is required")
    dimensions = (
        geometry.source_width,
        geometry.source_height,
        geometry.canvas_width,
        geometry.canvas_height,
        geometry.content_width,
        geometry.content_height,
        geometry.padding_left,
        geometry.padding_top,
    )
    if (
        any(type(value) is not int for value in dimensions)
        or any(value <= 0 for value in dimensions[:6])
        or geometry.padding_left < 0
        or geometry.padding_top < 0
        or geometry.padding_left + geometry.content_width > geometry.canvas_width
        or geometry.padding_top + geometry.content_height > geometry.canvas_height
    ):
        raise ValueError("Qwen image geometry is inconsistent")

    parsed = validate_vision_response(raw_json)
    if parsed.category not in {
        ResponseCategory.VALID_OUTPUT,
        ResponseCategory.SEMANTIC_REJECTION,
    }:
        return parsed
    if not isinstance(parsed.value, Mapping) or parsed.value.get("status") != "ok":
        return parsed
    observations = parsed.value.get("observations")
    if not isinstance(observations, list):
        return parsed

    normalized_observations: list[dict[str, object]] = []
    for observation in observations:
        if not isinstance(observation, Mapping):
            return parsed
        box = observation.get("normalized_box")
        if not isinstance(box, list) or len(box) != 4:
            return parsed
        if any(
            isinstance(coordinate, bool)
            or not isinstance(coordinate, (int, float))
            or (isinstance(coordinate, float) and not math.isfinite(coordinate))
            for coordinate in box
        ):
            return ResponseResult(
                ResponseCategory.SEMANTIC_REJECTION,
                value=parsed.value,
                detail="bounding box coordinates must be finite numbers",
            )
        # Compare integers to the image bounds before converting them to floats.
        left, top, right, bottom = box
        content_right = geometry.padding_left + geometry.content_width
        content_bottom = geometry.padding_top + geometry.content_height
        if not (
            geometry.padding_left <= left < right <= content_right
            and geometry.padding_top <= top < bottom <= content_bottom
        ):
            return ResponseResult(
                ResponseCategory.SEMANTIC_REJECTION,
                value=parsed.value,
                detail="bounding box is outside image content or degenerate",
            )
        normalized = dict(observation)
        normalized["normalized_box"] = [
            (float(left) - geometry.padding_left) / geometry.content_width,
            (float(top) - geometry.padding_top) / geometry.content_height,
            (float(right) - geometry.padding_left) / geometry.content_width,
            (float(bottom) - geometry.padding_top) / geometry.content_height,
        ]
        normalized_observations.append(normalized)

    normalized_value = dict(parsed.value)
    normalized_value["observations"] = normalized_observations
    normalized_json = json.dumps(
        normalized_value,
        ensure_ascii=False,
        allow_nan=False,
        separators=(",", ":"),
    )
    return validate_vision_response(normalized_json)


def _verify_component_hashes(
    configuration: LlamaCppConfiguration, *, deadline: float | None = None
) -> None:
    for name, component in (
        ("model", configuration.model_component),
        ("projector", configuration.projector_component),
    ):
        if _sha256_file(component.path, deadline=deadline) != component.sha256:
            raise ValueError(f"{name} component hash does not match its declared pin")


def restore_response_prefix(
    response_bytes: bytes,
    *,
    response_size: int,
    response_sha256: str,
) -> bytes:
    """Check a stored complete response prefix before using it for one repair."""
    if not isinstance(response_bytes, bytes):
        raise TypeError("response_bytes must be bytes")
    if len(response_bytes) > _MAX_RESPONSE_BYTES:
        raise ValueError("stored response prefix exceeds the capture limit")
    if (
        isinstance(response_size, bool)
        or not isinstance(response_size, int)
        or response_size != len(response_bytes)
    ):
        raise ValueError("stored response capture is incomplete")
    _digest(response_sha256, "response_sha256")
    if response_sha256 != hashlib.sha256(response_bytes).hexdigest():
        raise ValueError("stored response capture digest does not match its bytes")
    return response_bytes
