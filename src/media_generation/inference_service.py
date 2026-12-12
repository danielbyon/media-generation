"""Queue and supervise local text and vision inference requests."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import uuid

from ._candidate_evaluation import LLAMA_CPP_BACKEND_KIND
from ._candidate_contract import CandidateDeclaration, TrustedEvidence
from .admission import AdmissionProfile, CapacityPool, WorkloadDemand, evaluate_admission
from .admission_store import AdmissionEvidenceMismatchError, PendingAdmission
from .candidate import parse_candidate, verify_candidate
from .darwin import (
    UNIFIED_POOL_KIND,
    UNIFIED_POOL_NAME,
    DarwinProcessFootprint,
)
from .errors import BackendPreparationError, IdempotencyConflictError, RecordNotFoundError
from .images import copy_source, open_regular, validate_image
from .inference import (
    InferenceKind,
    ResponseCategory,
    ResponseResult,
    render_prompt,
    response_contract,
)
from .llama_cpp import (
    MAX_INFERENCE_IMAGE_PIXELS,
    DispatchQualificationReceipt,
    HardwareCompatibilityEvidence,
    LlamaCppConfiguration,
    LlamaCppOutcome,
    LlamaCppRequest,
    PreparedInvocation,
    ResourceDemandEvidence,
    ResponseStreamVerification,
    RuntimeQualification,
    RuntimeQualificationError,
    execute_invocation,
    prepare_invocation,
    private_workspace,
    qwen_processed_image_geometry,
    _qwen_context_token_upper_bound,
    restore_response_prefix,
    summarize_metal_calibration_diagnostics,
)
from .privacy import (
    LLAMA_CPP_ADAPTER_ID,
    PrivacyComplianceResult,
    PrivacyComplianceStatus,
    application_privacy_policy,
)
from .metal_attempt import MetalAttempt
from .store import InferenceExecutionClaim, InferenceRequestPeek, SQLiteStore
from .supervisor import (
    ExecutionEvidenceAuthority,
    LaunchFact,
    ProcessObservation,
    ProcessSupervisor,
    StopReason,
)


_REQUEST_SCHEMA = "media-generation.inference-request"
_REQUEST_SCHEMA_VERSION = 1
_CONTAINMENT_CONTRACT = "process-contained/v1"
_EMPTY_SHA256 = hashlib.sha256(b"").hexdigest()
_MAX_DEADLINE_SECONDS = 300.0
_GIB = 1024**3
_MAC_TEXT_DEMAND_FLOOR_BYTES = 16 * _GIB
_MAC_VISION_DEMAND_FLOOR_BYTES = 24 * _GIB
_PERSISTED_PRELAUNCH_PRESSURE_REASONS = frozenset(
    {"resource_pressure", "pressure_unavailable"}
)
_MAC_MEMORY_RESERVE_FLOOR_BYTES = 8 * _GIB
_CALIBRATION_RESOURCE_TOP_LEVEL_FIELDS = (
    "process_lifetime_max_phys_footprint_bytes",
    "runtime_metal_buffer_bytes",
    "measured_peak_bytes",
    "available_memory_bytes",
    "memory_pool_total_bytes",
    "memory_reserve_bytes",
    "max_tokens",
    "context_tokens",
    "max_image_pixels",
    "measured_image_pixels",
)


class _PreflightBlocked(Exception):
    """Carry a stable reason code without retaining request data."""

    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason


def _mac_unified_memory_pool(profile: AdmissionProfile) -> CapacityPool | None:
    """Resolve Metal's shared pool to the one capacity record that backs it."""
    declared = [
        pool
        for pool in profile.pools
        if pool.id == UNIFIED_POOL_NAME or pool.kind == UNIFIED_POOL_KIND
    ]
    if declared:
        if (
            len(declared) == 1
            and declared[0].id == UNIFIED_POOL_NAME
            and declared[0].kind == UNIFIED_POOL_KIND
        ):
            return declared[0]
        return None

    if profile.topology != "unified_shared":
        return None
    shared_aliases = [
        pool_id
        for pool_id in profile.shared_pool_ids
        if pool_id.rpartition(":")[2] == UNIFIED_POOL_NAME
    ]
    system_pools = [
        pool
        for pool in profile.pools
        if pool.id == "system_ram" and pool.kind == "system_ram"
    ]
    if len(shared_aliases) != 1 or len(system_pools) != 1:
        return None
    return system_pools[0]


def _calibration_marker(document: Mapping[str, object]) -> dict[str, str] | None:
    """Validate the private, request-bound identity for one calibration job."""
    if "_calibration" not in document:
        return None
    value = document["_calibration"]
    if not isinstance(value, Mapping) or set(value) != {
        "version",
        "kind",
        "candidate_sha256",
        "configuration_sha256",
    }:
        raise _PreflightBlocked("calibration_marker_invalid")
    if type(value["version"]) is not int or value["version"] != 1:
        raise _PreflightBlocked("calibration_marker_invalid")
    kind = value["kind"]
    if kind not in {InferenceKind.TEXT.value, InferenceKind.VISION.value}:
        raise _PreflightBlocked("calibration_marker_invalid")
    identity = {"kind": str(kind)}
    for name in ("candidate_sha256", "configuration_sha256"):
        digest = value[name]
        if (
            not isinstance(digest, str)
            or len(digest) != 64
            or any(character not in "0123456789abcdef" for character in digest)
        ):
            raise _PreflightBlocked("calibration_marker_invalid")
        identity[name] = digest
    return identity


@dataclass(frozen=True, slots=True)
class _PreparedRequest:
    """Hold validated dispatch inputs that are safe to persist or inspect."""

    request: LlamaCppRequest
    invocation: PreparedInvocation
    qualification: RuntimeQualification
    privacy: PrivacyComplianceResult
    admission: PendingAdmission
    image_pixel_count: int | None = None


@dataclass(frozen=True, slots=True)
class _AttemptResult:
    """Describe a finalized attempt without exposing captured stdout."""

    outcome: str
    category: ResponseCategory
    value: object | None
    needs_attention: bool


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _timestamp(value: datetime) -> str:
    return value.astimezone(timezone.utc).isoformat(timespec="milliseconds").replace(
        "+00:00", "Z"
    )


def _parse_timestamp(value: str) -> datetime:
    if not isinstance(value, str):
        raise ValueError("timestamp is malformed")
    normalized = value[:-1] + "+00:00" if value.endswith("Z") else value
    parsed = datetime.fromisoformat(normalized)
    if parsed.tzinfo is None:
        raise ValueError("timestamp must include a timezone")
    return parsed.astimezone(timezone.utc)


def _canonical_json(value: object) -> str:
    return json.dumps(
        value,
        ensure_ascii=False,
        allow_nan=False,
        separators=(",", ":"),
        sort_keys=True,
    )


def _request_digest(document: Mapping[str, object]) -> str:
    """Hash request intent without its moving absolute deadline."""
    identity = {
        key: value for key, value in document.items() if key != "deadline_at"
    }
    return hashlib.sha256(_canonical_json(identity).encode("utf-8")).hexdigest()


def _request_image_pixel_count(document: Mapping[str, object]) -> int | None:
    """Return the validated image area recorded in a request document."""
    image = document.get("image")
    if image is None:
        return None
    if not isinstance(image, Mapping):
        raise _PreflightBlocked("request_image_invalid")
    width, height = image.get("width"), image.get("height")
    if (
        isinstance(width, bool)
        or not isinstance(width, int)
        or width <= 0
        or isinstance(height, bool)
        or not isinstance(height, int)
        or height <= 0
    ):
        raise _PreflightBlocked("request_image_invalid")
    return width * height


def _require_calibration_image_bound(
    kind: InferenceKind, document: Mapping[str, object]
) -> int | None:
    """Require vision calibration to exercise the configured image pixel cap."""
    pixel_count = _request_image_pixel_count(document)
    if kind is InferenceKind.VISION and pixel_count != MAX_INFERENCE_IMAGE_PIXELS:
        raise _PreflightBlocked("calibration_image_pixel_limit_not_exercised")
    return pixel_count


def _decode_repair_response(response_bytes: bytes) -> str:
    """Keep malformed UTF-8 representable in the bounded repair prompt."""
    return response_bytes.decode("utf-8", errors="replace")


def _strict_object_pairs(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result: dict[str, object] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate request field")
        result[key] = value
    return result


def _reject_json_constant(_: str) -> object:
    raise ValueError("non-finite request number")


def _kind_key(value: object) -> InferenceKind:
    if isinstance(value, InferenceKind):
        return value
    if isinstance(value, str):
        return InferenceKind(value)
    raise ValueError("inference kind key is invalid")


def _normalize_qualifications(
    value: RuntimeQualification
    | Mapping[InferenceKind | str, RuntimeQualification]
    | None,
) -> dict[InferenceKind, RuntimeQualification]:
    if value is None:
        return {}
    if isinstance(value, RuntimeQualification):
        return {value.response_stream.inference_kind: value}
    if not isinstance(value, Mapping):
        raise TypeError("runtime_qualification must be a record or kind mapping")
    result: dict[InferenceKind, RuntimeQualification] = {}
    for raw_kind, qualification in value.items():
        kind = _kind_key(raw_kind)
        if not isinstance(qualification, RuntimeQualification):
            raise TypeError("each runtime qualification must be a RuntimeQualification")
        result[kind] = qualification
    return result


def _normalize_demands(
    value: WorkloadDemand | Mapping[InferenceKind | str, WorkloadDemand] | None,
) -> dict[InferenceKind, WorkloadDemand]:
    if value is None:
        return {}
    if isinstance(value, WorkloadDemand):
        try:
            return {InferenceKind(value.kind): value}
        except ValueError as error:
            raise ValueError(
                "workload_demand.kind must be text or vision"
            ) from error
    if not isinstance(value, Mapping):
        raise TypeError("workload_demand must be a record or kind mapping")
    result: dict[InferenceKind, WorkloadDemand] = {}
    for raw_kind, demand in value.items():
        kind = _kind_key(raw_kind)
        if not isinstance(demand, WorkloadDemand):
            raise TypeError("each workload demand must be a WorkloadDemand")
        result[kind] = demand
    return result


def _normalize_configurations(
    value: Mapping[InferenceKind | str, LlamaCppConfiguration] | None,
) -> dict[InferenceKind, LlamaCppConfiguration]:
    if value is None:
        return {}
    if not isinstance(value, Mapping):
        raise TypeError("configurations_by_kind must be a kind mapping")
    result: dict[InferenceKind, LlamaCppConfiguration] = {}
    for raw_kind, configuration in value.items():
        kind = _kind_key(raw_kind)
        if not isinstance(configuration, LlamaCppConfiguration):
            raise TypeError("each per-kind configuration must be a LlamaCppConfiguration")
        result[kind] = configuration
    return result


def _normalize_candidate_paths(
    value: Mapping[InferenceKind | str, Path] | None,
) -> dict[InferenceKind, Path]:
    if value is None:
        return {}
    if not isinstance(value, Mapping):
        raise TypeError("candidate_declarations_by_kind must be a kind mapping")
    result: dict[InferenceKind, Path] = {}
    for raw_kind, path in value.items():
        if not isinstance(path, (Path, str)):
            raise TypeError("each per-kind candidate declaration must be a path")
        result[_kind_key(raw_kind)] = Path(path).expanduser()
    return result


def _normalize_trusted_evidence_by_kind(
    value: Mapping[InferenceKind | str, Iterable[TrustedEvidence]] | None,
) -> dict[InferenceKind, tuple[TrustedEvidence, ...]]:
    if value is None:
        return {}
    if not isinstance(value, Mapping):
        raise TypeError("candidate_trusted_evidence_by_kind must be a kind mapping")
    result: dict[InferenceKind, tuple[TrustedEvidence, ...]] = {}
    for raw_kind, items in value.items():
        kind = _kind_key(raw_kind)
        try:
            evidence = tuple(items)
        except TypeError as error:
            raise TypeError("per-kind trusted evidence must be iterable") from error
        if any(not isinstance(item, TrustedEvidence) for item in evidence):
            raise TypeError("per-kind evidence must contain TrustedEvidence records")
        result[kind] = evidence
    return result


def _normal_fingerprint(value: object) -> str | None:
    if not isinstance(value, str):
        return None
    normalized = value.removeprefix("sha256:")
    if (
        len(normalized) != 64
        or any(character not in "0123456789abcdef" for character in normalized)
    ):
        return None
    return normalized


def _hash_regular_file(path: Path) -> tuple[int, str]:
    digest = hashlib.sha256()
    size = 0
    with open_regular(path) as source:
        while True:
            block = source.read(64 * 1024)
            if not block:
                break
            size += len(block)
            digest.update(block)
    return size, digest.hexdigest()


class _InferenceExecutionAuthority(ExecutionEvidenceAuthority):
    """Route supervisor facts to the current inference attempt record."""

    def __init__(self, store: SQLiteStore, claim: InferenceExecutionClaim) -> None:
        self._store = store
        self._claim = claim

    @property
    def attempt_id(self) -> str:
        """Return the attempt identifier bound to this worker claim."""
        return self._claim.attempt_id

    def verify_current(self) -> bool:
        """Check the shared owner and fence before the supervisor acts."""
        return self._store.assert_attempt_authority(
            self._claim.job_id,
            self._claim.attempt_id,
            self._claim.owner_id,
            self._claim.claim_epoch,
        )

    def record_launch(self, fact: LaunchFact) -> None:
        """Persist the direct launch fact on the inference attempt."""
        self._store.mark_inference_execution_launched(
            job_id=self._claim.job_id,
            attempt_id=self._claim.attempt_id,
            owner_id=self._claim.owner_id,
            claim_epoch=self._claim.claim_epoch,
            record=fact.to_mapping(),
            timestamp=_timestamp(_utc_now()),
        )

    def record_observation(self, fact: ProcessObservation) -> None:
        """Persist the reaped-child observation on the inference attempt."""
        self._store.mark_inference_execution_observed(
            job_id=self._claim.job_id,
            attempt_id=self._claim.attempt_id,
            owner_id=self._claim.owner_id,
            claim_epoch=self._claim.claim_epoch,
            record=fact.to_mapping(),
            timestamp=_timestamp(_utc_now()),
        )


class InferenceService:
    """Queue local text and vision requests behind shared execution evidence."""

    def __init__(
        self,
        *,
        database_path: Path,
        output_directory: Path,
        configuration: LlamaCppConfiguration | None = None,
        configurations_by_kind: Mapping[
            InferenceKind | str, LlamaCppConfiguration
        ]
        | None = None,
        runtime_qualification: RuntimeQualification
        | Mapping[InferenceKind | str, RuntimeQualification]
        | None = None,
        candidate_declaration_path: Path | None = None,
        candidate_trusted_evidence: Iterable[TrustedEvidence] = (),
        candidate_declarations_by_kind: Mapping[InferenceKind | str, Path]
        | None = None,
        candidate_trusted_evidence_by_kind: Mapping[
            InferenceKind | str, Iterable[TrustedEvidence]
        ]
        | None = None,
        admission_profile: AdmissionProfile | None = None,
        workload_demand: WorkloadDemand
        | Mapping[InferenceKind | str, WorkloadDemand]
        | None = None,
    ) -> None:
        """Bind persistence, runtime identity, and per-kind dispatch evidence."""
        if configuration is not None and not isinstance(
            configuration, LlamaCppConfiguration
        ):
            raise TypeError("configuration must be a LlamaCppConfiguration or None")
        if admission_profile is not None and not isinstance(
            admission_profile, AdmissionProfile
        ):
            raise TypeError("admission_profile must be an AdmissionProfile or None")
        self.database_path = Path(database_path).expanduser()
        self.output_directory = Path(output_directory).expanduser()
        self.output_directory.mkdir(parents=True, exist_ok=True)
        self.configuration = configuration
        self.configurations_by_kind = _normalize_configurations(
            configurations_by_kind
        )
        self.runtime_qualifications = _normalize_qualifications(runtime_qualification)
        self.candidate_declaration_path = (
            None
            if candidate_declaration_path is None
            else Path(candidate_declaration_path).expanduser()
        )
        self.candidate_trusted_evidence = tuple(candidate_trusted_evidence)
        if any(
            not isinstance(item, TrustedEvidence)
            for item in self.candidate_trusted_evidence
        ):
            raise TypeError("candidate_trusted_evidence must contain TrustedEvidence records")
        self.candidate_declaration_paths_by_kind = _normalize_candidate_paths(
            candidate_declarations_by_kind
        )
        self.candidate_trusted_evidence_by_kind = (
            _normalize_trusted_evidence_by_kind(candidate_trusted_evidence_by_kind)
        )
        self.admission_profile = admission_profile
        self.workload_demands = _normalize_demands(workload_demand)
        self._store = SQLiteStore(self.database_path)

    def _configuration_for(
        self, kind: InferenceKind
    ) -> LlamaCppConfiguration | None:
        """Return the runtime selected for one inference kind."""
        return self.configurations_by_kind.get(kind, self.configuration)

    def _candidate_inputs_for(
        self, kind: InferenceKind
    ) -> tuple[Path | None, tuple[TrustedEvidence, ...]]:
        """Select candidate evidence without borrowing another kind's binding."""
        has_kind_specific_inputs = (
            kind in self.configurations_by_kind
            or kind in self.candidate_declaration_paths_by_kind
            or kind in self.candidate_trusted_evidence_by_kind
        )
        if has_kind_specific_inputs:
            candidate_path = self.candidate_declaration_paths_by_kind.get(kind)
            if (
                candidate_path is not None
                and kind not in self.candidate_trusted_evidence_by_kind
            ):
                raise _PreflightBlocked("candidate_inputs_incomplete")
            return (
                candidate_path,
                self.candidate_trusted_evidence_by_kind.get(kind, ()),
            )
        return self.candidate_declaration_path, self.candidate_trusted_evidence

    def enqueue(
        self,
        idempotency_key: str,
        request: LlamaCppRequest,
        deadline_seconds: float = 300.0,
    ) -> dict[str, object]:
        """Persist a request with an absolute deadline and stable retry identity."""
        configuration = (
            self._configuration_for(request.kind)
            if isinstance(request, LlamaCppRequest)
            else self.configuration
        )
        if configuration is None:
            return {
                "status": "preflight_blocked",
                "reason": "runtime_configuration_missing",
            }
        if not isinstance(request, LlamaCppRequest):
            return {"status": "preflight_blocked", "reason": "request_type_invalid"}
        if (
            isinstance(deadline_seconds, bool)
            or not isinstance(deadline_seconds, (int, float))
            or not math.isfinite(float(deadline_seconds))
            or not 0 < float(deadline_seconds) <= _MAX_DEADLINE_SECONDS
        ):
            return {"status": "preflight_blocked", "reason": "deadline_invalid"}
        try:
            now = _utc_now()
            deadline_at = _timestamp(now + timedelta(seconds=float(deadline_seconds)))
            request_value = self._request_document(
                request, deadline_at, float(deadline_seconds)
            )
            request_json = _canonical_json(request_value)
            request_digest = _request_digest(request_value)
            with private_workspace(self.output_directory) as workspace:
                prepared = prepare_invocation(
                    configuration,
                    self._execution_request(request, request_value),
                    workspace=workspace,
                )
                privacy = self._privacy_result(prepared)
                configuration_json = _canonical_json(prepared.configuration)
            pending = self._admission_for(
                request.kind,
                privacy,
                configuration_mapping=prepared.configuration,
            )
            if pending is None:
                return {
                    "status": "preflight_blocked",
                    "reason": "admission_evidence_missing",
                }
            privacy_json = _canonical_json(privacy.to_dict())
            queued = self._store.create_queued_inference(
                request_json=request_json,
                request_digest=request_digest,
                idempotency_key=idempotency_key,
                job_id=f"inf_{uuid.uuid4().hex}",
                adapter_id=prepared.adapter_id,
                adapter_configuration_json=configuration_json,
                resolved_working_directory=str(self.output_directory.resolve()),
                privacy_compliance_json=privacy_json,
                containment_contract=_CONTAINMENT_CONTRACT,
                deadline_at=deadline_at,
                timestamp=_timestamp(now),
                admission=pending,
            )
        except IdempotencyConflictError:
            return {"status": "preflight_blocked", "reason": "idempotency_conflict"}
        except _PreflightBlocked as error:
            return {"status": "preflight_blocked", "reason": error.reason}
        except Exception:
            return {"status": "preflight_blocked", "reason": "request_validation_failed"}
        if queued.created:
            status = "queued" if pending.decision == "queued" else "blocked"
            reason = pending.reason
        else:
            status = queued.status
            reason = None
            if queued.status == "queued":
                inspection = self._store.inspect_admission(queued.job_id)
                if inspection is not None:
                    persisted_admission = inspection.admission
                    reason = persisted_admission.reason
                    if persisted_admission.decision in {"blocked", "denied"}:
                        status = "blocked"
        return {
            "job_id": queued.job_id,
            "status": status,
            "reason": reason,
            "created": queued.created,
        }

    def _calibration_confirmation_phrase(
        self,
        request: LlamaCppRequest,
        idempotency_key: str,
        deadline_seconds: float = _MAX_DEADLINE_SECONDS,
    ) -> str:
        """Return a phrase bound to one candidate, workload, and submission key."""
        return str(
            self._calibration_confirmation_details(
                request, idempotency_key, deadline_seconds
            )["confirmation"]
        )

    def _calibration_confirmation_details(
        self,
        request: LlamaCppRequest,
        idempotency_key: str,
        deadline_seconds: float,
    ) -> dict[str, object]:
        """Prepare one submission's private identity and confirmation phrase."""
        configuration = self._configuration_for(request.kind)
        if configuration is None:
            raise ValueError("runtime configuration is missing")
        if not isinstance(request, LlamaCppRequest):
            raise TypeError("request must be a LlamaCppRequest")
        if (
            isinstance(deadline_seconds, bool)
            or not isinstance(deadline_seconds, (int, float))
            or not math.isfinite(float(deadline_seconds))
            or not 0 < float(deadline_seconds) <= _MAX_DEADLINE_SECONDS
        ):
            raise ValueError("calibration deadline is invalid")
        now = _utc_now()
        deadline_at = _timestamp(now + timedelta(seconds=float(deadline_seconds)))
        request_value = self._request_document(request, deadline_at, deadline_seconds)
        with private_workspace(self.output_directory) as workspace:
            prepared = prepare_invocation(
                configuration,
                self._execution_request(request, request_value),
                workspace=workspace,
            )
            identity = self._calibration_identity(
                request.kind, prepared.configuration
            )
        workload_sha256 = self._calibration_workload_sha256(
            request, request_value, float(deadline_seconds)
        )
        return {
            **identity,
            "workload_sha256": workload_sha256,
            "confirmation": self._calibration_authorization_phrase(
                request.kind, identity, workload_sha256, idempotency_key
            ),
        }

    @staticmethod
    def _calibration_authorization_phrase(
        kind: InferenceKind,
        identity: Mapping[str, str],
        workload_sha256: str,
        idempotency_key: str,
    ) -> str:
        try:
            key_size = len(idempotency_key.encode("utf-8"))
        except (AttributeError, UnicodeEncodeError):
            key_size = 0
        if not isinstance(idempotency_key, str) or not 1 <= key_size <= 255:
            raise ValueError("idempotency key must contain 1-255 UTF-8 bytes")
        authorization_sha256 = hashlib.sha256(
            _canonical_json(
                {
                    "version": 2,
                    "kind": kind.value,
                    **identity,
                    "workload_sha256": workload_sha256,
                    "idempotency_key": idempotency_key,
                }
            ).encode("utf-8")
        ).hexdigest()
        return f"CALIBRATE {kind.value} {authorization_sha256}"

    def _calibration_workload_sha256(
        self,
        request: LlamaCppRequest,
        request_value: Mapping[str, object],
        deadline_seconds: float,
    ) -> str:
        """Hash workload identity without exposing its prompt or local file path."""
        image_pixel_count = _require_calibration_image_bound(
            request.kind, request_value
        )
        image = request_value.get("image")
        image_identity: dict[str, object] | None = None
        if isinstance(image, Mapping):
            image_identity = {
                "sha256": image.get("sha256"),
                "size_bytes": image.get("size_bytes"),
                "media_type": image.get("media_type"),
                "image_format": image.get("image_format"),
                "width": image.get("width"),
                "height": image.get("height"),
            }
        material = {
            "version": 1,
            "kind": request.kind.value,
            "prompt_sha256": hashlib.sha256(
                request.prompt.encode("utf-8")
            ).hexdigest(),
            "image": image_identity,
            "image_pixel_count": image_pixel_count,
            "deadline_seconds": deadline_seconds,
        }
        return hashlib.sha256(_canonical_json(material).encode("utf-8")).hexdigest()

    def calibration_challenge(
        self,
        request: LlamaCppRequest,
        *,
        idempotency_key: str,
        deadline_seconds: float = _MAX_DEADLINE_SECONDS,
    ) -> dict[str, object]:
        """Describe a calibration confirmation without queueing or running work."""
        configuration = (
            self._configuration_for(request.kind)
            if isinstance(request, LlamaCppRequest)
            else self.configuration
        )
        if configuration is None:
            return {"status": "preflight_blocked", "reason": "runtime_configuration_missing"}
        if configuration.metal_device is None or sys.platform != "darwin":
            return {"status": "preflight_blocked", "reason": "calibration_requires_metal_mac"}
        if not isinstance(request, LlamaCppRequest):
            return {"status": "preflight_blocked", "reason": "request_type_invalid"}
        if (
            isinstance(deadline_seconds, bool)
            or not isinstance(deadline_seconds, (int, float))
            or not math.isfinite(float(deadline_seconds))
            or not 0 < float(deadline_seconds) <= _MAX_DEADLINE_SECONDS
        ):
            return {"status": "preflight_blocked", "reason": "deadline_invalid"}
        try:
            details = self._calibration_confirmation_details(
                request, idempotency_key, deadline_seconds
            )
            return {
                "status": "confirmation_required",
                "kind": request.kind.value,
                "candidate_sha256": details["candidate_sha256"],
                "configuration_sha256": details["configuration_sha256"],
                "workload_sha256": details["workload_sha256"],
                "deadline_seconds": float(deadline_seconds),
                "confirmation": details["confirmation"],
            }
        except _PreflightBlocked as error:
            return {"status": "preflight_blocked", "reason": error.reason}
        except Exception:
            return {"status": "preflight_blocked", "reason": "request_validation_failed"}

    def calibrate(
        self,
        idempotency_key: str,
        request: LlamaCppRequest,
        *,
        confirmation: str,
        deadline_seconds: float = _MAX_DEADLINE_SECONDS,
    ) -> dict[str, object]:
        """Queue and immediately execute one explicitly authorized calibration."""
        queued = self._enqueue_calibration(
            idempotency_key,
            request,
            confirmation=confirmation,
            deadline_seconds=deadline_seconds,
        )
        if queued.get("status") != "queued":
            return queued
        job_id = queued.get("job_id")
        if not isinstance(job_id, str) or not job_id:
            return {"status": "preflight_blocked", "reason": "calibration_job_missing"}
        execution = self._work_authorized_calibration(job_id)
        jobs = execution.get("jobs")
        item_status = (
            jobs[0].get("status")
            if isinstance(jobs, list)
            and jobs
            and isinstance(jobs[0], Mapping)
            else None
        )
        status = (
            item_status
            if item_status in {"calibration_complete", "calibration_failed"}
            else execution.get("status", "unknown")
        )
        return {"job_id": job_id, "status": status, "execution": execution}

    def _enqueue_calibration(
        self,
        idempotency_key: str,
        request: LlamaCppRequest,
        *,
        confirmation: str,
        deadline_seconds: float = _MAX_DEADLINE_SECONDS,
    ) -> dict[str, object]:
        """Queue one explicitly confirmed calibration without granting worker privilege."""
        configuration = (
            self._configuration_for(request.kind)
            if isinstance(request, LlamaCppRequest)
            else self.configuration
        )
        if configuration is None:
            return {"status": "preflight_blocked", "reason": "runtime_configuration_missing"}
        if configuration.metal_device is None or sys.platform != "darwin":
            return {"status": "preflight_blocked", "reason": "calibration_requires_metal_mac"}
        if not isinstance(request, LlamaCppRequest):
            return {"status": "preflight_blocked", "reason": "request_type_invalid"}
        if (
            isinstance(deadline_seconds, bool)
            or not isinstance(deadline_seconds, (int, float))
            or not math.isfinite(float(deadline_seconds))
            or not 0 < float(deadline_seconds) <= _MAX_DEADLINE_SECONDS
        ):
            return {"status": "preflight_blocked", "reason": "deadline_invalid"}
        try:
            now = _utc_now()
            deadline_at = _timestamp(now + timedelta(seconds=float(deadline_seconds)))
            request_value = self._request_document(
                request, deadline_at, float(deadline_seconds)
            )
            with private_workspace(self.output_directory) as workspace:
                prepared = prepare_invocation(
                    configuration,
                    self._execution_request(request, request_value),
                    workspace=workspace,
                )
                identity = self._calibration_identity(
                    request.kind, prepared.configuration
                )
                workload_sha256 = self._calibration_workload_sha256(
                    request, request_value, float(deadline_seconds)
                )
                expected_confirmation = self._calibration_authorization_phrase(
                    request.kind, identity, workload_sha256, idempotency_key
                )
                if confirmation != expected_confirmation:
                    return {
                        "status": "preflight_blocked",
                        "reason": "calibration_not_authorized",
                    }
                qualification = self.runtime_qualifications.get(request.kind)
                if qualification is None:
                    raise _PreflightBlocked("runtime_qualification_missing")
                qualification.require_static_for(configuration, request.kind)
                self._verified_candidate(request.kind)
                privacy = self._privacy_result(prepared)
                pending = self._admission_for(
                    request.kind,
                    privacy,
                    calibration=True,
                    configuration_mapping=prepared.configuration,
                )
                if pending is None or pending.decision != "queued":
                    return {
                        "status": "preflight_blocked",
                        "reason": (
                            "admission_evidence_missing"
                            if pending is None else pending.reason
                        ),
                    }
                request_value["_calibration"] = {
                    "version": 1,
                    **identity,
                }
                request_json = _canonical_json(request_value)
                request_digest = _request_digest(request_value)
                privacy_json = _canonical_json(privacy.to_dict())
                configuration_json = _canonical_json(prepared.configuration)
            queued = self._store.create_queued_inference(
                request_json=request_json,
                request_digest=request_digest,
                idempotency_key=idempotency_key,
                job_id=f"inf_{uuid.uuid4().hex}",
                adapter_id=prepared.adapter_id,
                adapter_configuration_json=configuration_json,
                resolved_working_directory=str(self.output_directory.resolve()),
                privacy_compliance_json=privacy_json,
                containment_contract=_CONTAINMENT_CONTRACT,
                deadline_at=deadline_at,
                timestamp=_timestamp(now),
                admission=pending,
                max_attempts=1,
            )
        except IdempotencyConflictError:
            return {"status": "preflight_blocked", "reason": "idempotency_conflict"}
        except _PreflightBlocked as error:
            return {"status": "preflight_blocked", "reason": error.reason}
        except Exception:
            return {"status": "preflight_blocked", "reason": "request_validation_failed"}
        return {
            "job_id": queued.job_id,
            "status": "queued" if queued.status == "queued" else queued.status,
            "reason": None,
            "created": queued.created,
            "max_attempts": queued.max_attempts,
        }

    def _calibration_identity(
        self, kind: InferenceKind, configuration: Mapping[str, object]
    ) -> dict[str, str]:
        candidate_path, trusted_evidence = self._candidate_inputs_for(kind)
        if candidate_path is None:
            raise _PreflightBlocked("candidate_missing")
        try:
            candidate_size, candidate_digest = _hash_regular_file(candidate_path)
        except Exception as error:
            raise _PreflightBlocked("candidate_verification_failed") from error
        evidence = [
            {
                "authority_id": item.authority_id,
                "document_size_bytes": item.document_size_bytes,
                "document_sha256": item.document_sha256,
                "expected": item.expected,
            }
            for item in trusted_evidence
        ]
        evidence.sort(key=lambda item: str(item["authority_id"]))
        candidate_sha256 = hashlib.sha256(
            _canonical_json(
                {
                    "declaration_size_bytes": candidate_size,
                    "declaration_sha256": candidate_digest,
                    "trusted_evidence": evidence,
                }
            ).encode("utf-8")
        ).hexdigest()
        configuration_sha256 = hashlib.sha256(
            _canonical_json(configuration).encode("utf-8")
        ).hexdigest()
        return {
            "kind": kind.value,
            "candidate_sha256": candidate_sha256,
            "configuration_sha256": configuration_sha256,
        }

    def _runtime_qualification_for(
        self,
        kind: InferenceKind,
        configuration_mapping: Mapping[str, object],
    ) -> RuntimeQualification | None:
        """Restore qualification from the newest matching calibration request."""
        configured = self.runtime_qualifications.get(kind)
        if configured is None or configured.response_stream is not None:
            return configured
        runtime = self._configuration_for(kind)
        profile = self.admission_profile
        demand = self.workload_demands.get(kind)
        if (
            runtime is None
            or runtime.metal_device is None
            or runtime.hardware_fingerprint_sha256 is None
            or profile is None
            or demand is None
        ):
            return configured
        identity = self._calibration_identity(kind, configuration_mapping)
        try:
            calibration = self._store.get_completed_inference_calibration(
                adapter_id=LLAMA_CPP_ADAPTER_ID,
                identity=identity,
            )
        except Exception as error:
            raise _PreflightBlocked("calibration_evidence_invalid") from error
        if calibration is None:
            return configured
        evidence = calibration.get("validation", {}).get("calibration_evidence")
        observation = calibration.get("observation")
        if not isinstance(evidence, Mapping) or not isinstance(observation, Mapping):
            raise _PreflightBlocked("calibration_evidence_invalid")
        if calibration.get("configuration") != dict(configuration_mapping):
            raise _PreflightBlocked("calibration_configuration_mismatch")

        expected_evidence_keys = {
            "version",
            "kind",
            "candidate_sha256",
            "configuration_sha256",
            "process_observation_sha256",
            "stream_evidence_sha256",
            "hardware_evidence_sha256",
            "resource_evidence_sha256",
            "stream",
            "hardware",
            "resource",
            "response_size",
            "response_sha256",
            *_CALIBRATION_RESOURCE_TOP_LEVEL_FIELDS,
            "metal",
        }
        if set(evidence) != expected_evidence_keys:
            raise _PreflightBlocked("calibration_evidence_shape_invalid")
        if (
            evidence.get("candidate_sha256") != identity["candidate_sha256"]
            or evidence.get("configuration_sha256")
            != identity["configuration_sha256"]
        ):
            raise _PreflightBlocked("calibration_evidence_identity_invalid")
        validation = calibration.get("validation")
        if (
            not isinstance(validation, Mapping)
            or validation.get("category") != "valid_output"
            or validation.get("repair_eligible") is not False
        ):
            raise _PreflightBlocked("calibration_response_not_qualified")

        pool = _mac_unified_memory_pool(profile)
        if pool is None:
            raise _PreflightBlocked("unified_memory_profile_missing")
        if pool.available_bytes is None or pool.headroom_bytes is None:
            raise _PreflightBlocked("unified_memory_profile_incomplete")
        demand_digest = hashlib.sha256(
            _canonical_json(demand.to_dict()).encode("utf-8")
        ).hexdigest()
        process_resource = observation.get("darwin_process_resource")
        if not isinstance(process_resource, Mapping):
            raise _PreflightBlocked("calibration_footprint_missing")
        process_peak = process_resource.get("lifetime_max_phys_footprint_bytes")
        if (
            process_resource.get("status") != "complete"
            or isinstance(process_peak, bool)
            or not isinstance(process_peak, int)
            or process_peak <= 0
        ):
            raise _PreflightBlocked("calibration_footprint_invalid")

        metal = evidence.get("metal")
        expected_metal_keys = {
            "version",
            "selected_device",
            "offloaded_layers",
            "total_layers",
            "metal_buffer_bytes",
            "model_buffer_count",
            "kv_buffer_count",
            "compute_buffer_count",
            "output_buffer_count",
            "projector_offload_requested",
            "projector_metal_backend_observed",
        }
        if runtime.coordinate_convention is not None:
            expected_metal_keys.add("projector_execution")
        if not isinstance(metal, Mapping) or set(metal) != expected_metal_keys:
            raise _PreflightBlocked("calibration_metal_evidence_invalid")
        stored_resource = evidence.get("resource")
        if not isinstance(stored_resource, Mapping):
            raise _PreflightBlocked("calibration_resource_evidence_invalid")
        if (
            type(metal.get("version")) is not int
            or metal.get("version") != 1
            or metal.get("selected_device") != runtime.metal_device
            or type(metal.get("offloaded_layers")) is not int
            or type(metal.get("total_layers")) is not int
            or metal.get("offloaded_layers") <= 0
            or metal.get("offloaded_layers") != metal.get("total_layers")
            or type(metal.get("metal_buffer_bytes")) is not int
            or metal.get("metal_buffer_bytes") <= 0
            or type(metal.get("model_buffer_count")) is not int
            or metal.get("model_buffer_count") < 1
            or type(metal.get("kv_buffer_count")) is not int
            or metal.get("kv_buffer_count") < 0
            or type(metal.get("compute_buffer_count")) is not int
            or metal.get("compute_buffer_count") < 0
            or type(metal.get("output_buffer_count")) is not int
            or metal.get("output_buffer_count") < 0
            or type(metal.get("projector_metal_backend_observed")) is not bool
        ):
            raise _PreflightBlocked("calibration_metal_evidence_invalid")
        expected_projector_offload = kind is InferenceKind.VISION
        projector_metal_backend_observed = metal[
            "projector_metal_backend_observed"
        ]
        if (
            metal.get("projector_offload_requested") is not expected_projector_offload
            or projector_metal_backend_observed is not expected_projector_offload
            or (expected_projector_offload and metal.get("compute_buffer_count", 0) < 1)
        ):
            raise _PreflightBlocked("calibration_projector_evidence_invalid")

        qwen_geometry = None
        expected_projector_execution: dict[str, object] | None = None
        if runtime.coordinate_convention is not None:
            image_min_tokens = runtime.image_min_tokens
            image_max_tokens = runtime.image_max_tokens
            processed_canvas = stored_resource.get("processed_canvas")
            if (
                kind is not InferenceKind.VISION
                or image_min_tokens is None
                or image_max_tokens is None
                or not isinstance(processed_canvas, Mapping)
            ):
                raise _PreflightBlocked("calibration_projector_evidence_invalid")
            source_width = processed_canvas.get("source_width")
            source_height = processed_canvas.get("source_height")
            if (
                isinstance(source_width, bool)
                or not isinstance(source_width, int)
                or source_width <= 0
                or isinstance(source_height, bool)
                or not isinstance(source_height, int)
                or source_height <= 0
            ):
                raise _PreflightBlocked("calibration_projector_evidence_invalid")
            try:
                qwen_geometry = qwen_processed_image_geometry(
                    source_width,
                    source_height,
                    image_min_tokens=image_min_tokens,
                    image_max_tokens=image_max_tokens,
                )
            except ValueError as error:
                raise _PreflightBlocked(
                    "calibration_projector_evidence_invalid"
                ) from error
            if (
                dict(processed_canvas) != qwen_geometry.to_mapping()
                or source_width * source_height != MAX_INFERENCE_IMAGE_PIXELS
            ):
                raise _PreflightBlocked("calibration_projector_evidence_invalid")
            projector_execution = metal.get("projector_execution")
            if not isinstance(projector_execution, Mapping):
                raise _PreflightBlocked("calibration_projector_evidence_invalid")
            observed_image_tokens = projector_execution.get("observed_image_tokens")
            completed_image_batches = projector_execution.get(
                "completed_image_batches"
            )
            if (
                type(observed_image_tokens) is not int
                or observed_image_tokens != qwen_geometry.merged_image_tokens
                or type(completed_image_batches) is not int
                or completed_image_batches <= 0
                or completed_image_batches > observed_image_tokens
            ):
                raise _PreflightBlocked("calibration_projector_evidence_invalid")
            expected_projector_execution = {
                "backend": runtime.metal_device,
                "patch_size": 14,
                "spatial_merge_size": 2,
                "derived_grid_width": qwen_geometry.grid_width,
                "derived_grid_height": qwen_geometry.grid_height,
                "grid_source": "processed_canvas_and_projector_metadata",
                "expected_merged_image_tokens": qwen_geometry.merged_image_tokens,
                "observed_image_tokens": observed_image_tokens,
                "completed_image_batches": completed_image_batches,
                "flash_attention": (
                    projector_execution.get("flash_attention")
                ),
                "unsupported_operators_observed": False,
                "completed_with_valid_response": True,
            }
            if (
                set(projector_execution) != set(expected_projector_execution)
                or expected_projector_execution["flash_attention"]
                not in {"enabled", "disabled"}
                or dict(projector_execution) != expected_projector_execution
            ):
                raise _PreflightBlocked("calibration_projector_evidence_invalid")

        expected_stream = {
            "candidate_sha256": identity["candidate_sha256"],
            "configuration_sha256": identity["configuration_sha256"],
            "kind": kind.value,
            "category": str(validation["category"]),
            "response_contract_sha256": response_contract(kind)["schema_sha256"],
            "stdout_sha256": evidence.get("response_sha256"),
            "stdout_bytes": evidence.get("response_size"),
            "stderr_sha256": observation.get("stderr_sha256"),
            "stdout_contract": "single-json-document",
            "stderr_contract": "diagnostics-only",
        }
        stored_stream = evidence.get("stream")
        if not isinstance(stored_stream, Mapping) or dict(stored_stream) != expected_stream:
            raise _PreflightBlocked("calibration_stream_evidence_invalid")
        expected_hardware = {
            "candidate_sha256": identity["candidate_sha256"],
            "configuration_sha256": identity["configuration_sha256"],
            "hardware_fingerprint_sha256": runtime.hardware_fingerprint_sha256,
            "device": runtime.metal_device,
            "offloaded_layers": metal["offloaded_layers"],
            "total_layers": metal["total_layers"],
            "projector_offload_requested": expected_projector_offload,
            "projector_metal_backend_observed": projector_metal_backend_observed,
            "metal_buffer_bytes": metal["metal_buffer_bytes"],
        }
        if expected_projector_execution is not None:
            expected_hardware["projector_execution"] = (
                expected_projector_execution
            )
        stored_hardware = evidence.get("hardware")
        if (
            not isinstance(stored_hardware, Mapping)
            or dict(stored_hardware) != expected_hardware
        ):
            raise _PreflightBlocked("calibration_hardware_evidence_invalid")

        measured_peak = max(process_peak, int(metal["metal_buffer_bytes"]))
        expected_resource = {
            "candidate_sha256": identity["candidate_sha256"],
            "configuration_sha256": identity["configuration_sha256"],
            "hardware_fingerprint_sha256": runtime.hardware_fingerprint_sha256,
            "admission_profile_sha256": profile.fingerprint,
            "workload_demand_sha256": demand_digest,
            "process_lifetime_max_phys_footprint_bytes": process_peak,
            "runtime_metal_buffer_bytes": metal["metal_buffer_bytes"],
            "measured_peak_bytes": measured_peak,
            "available_memory_bytes": pool.available_bytes,
            "memory_pool_total_bytes": pool.total_bytes,
            "memory_reserve_bytes": pool.headroom_bytes,
            "max_tokens": runtime.max_tokens,
            "context_tokens": runtime.context_tokens,
            "max_image_pixels": (
                MAX_INFERENCE_IMAGE_PIXELS
                if kind is InferenceKind.VISION
                else None
            ),
            "measured_image_pixels": (
                MAX_INFERENCE_IMAGE_PIXELS
                if kind is InferenceKind.VISION
                else None
            ),
        }
        if qwen_geometry is not None:
            expected_resource.update(
                {
                    "image_min_tokens": runtime.image_min_tokens,
                    "image_max_tokens": runtime.image_max_tokens,
                    "coordinate_convention": runtime.coordinate_convention,
                    "processed_canvas": qwen_geometry.to_mapping(),
                }
            )
        if dict(stored_resource) != expected_resource:
            raise _PreflightBlocked("calibration_resource_evidence_invalid")
        for name in _CALIBRATION_RESOURCE_TOP_LEVEL_FIELDS:
            if evidence.get(name) != expected_resource[name]:
                raise _PreflightBlocked("calibration_resource_evidence_invalid")
        if measured_peak > pool.available_bytes:
            raise _PreflightBlocked("calibration_exceeds_unified_memory")

        def evidence_sha256(value: Mapping[str, object]) -> str:
            return hashlib.sha256(_canonical_json(value).encode("utf-8")).hexdigest()

        stream_hash = evidence_sha256(expected_stream)
        hardware_hash = evidence_sha256(expected_hardware)
        resource_hash = evidence_sha256(expected_resource)
        observation_hash = hashlib.sha256(
            _canonical_json(observation).encode("utf-8")
        ).hexdigest()
        if (
            evidence.get("process_observation_sha256") != observation_hash
            or evidence.get("stream_evidence_sha256") != stream_hash
            or evidence.get("hardware_evidence_sha256") != hardware_hash
            or evidence.get("resource_evidence_sha256") != resource_hash
        ):
            raise _PreflightBlocked("calibration_evidence_digest_mismatch")

        return RuntimeQualification(
            build=configured.build,
            response_stream=ResponseStreamVerification(
                executable_sha256=configured.build.binary_sha256,
                source_version=configured.build.source_version,
                model_sha256=runtime.model_component.sha256,
                projector_sha256=runtime.projector_component.sha256,
                inference_kind=kind,
                schema_sha256=response_contract(kind)["schema_sha256"],
                stdout_contract="single-json-document",
                stderr_contract="diagnostics-only",
                evidence_sha256=stream_hash,
            ),
            hardware=HardwareCompatibilityEvidence(
                executable_sha256=configured.build.binary_sha256,
                model_sha256=runtime.model_component.sha256,
                projector_sha256=runtime.projector_component.sha256,
                hardware_fingerprint_sha256=runtime.hardware_fingerprint_sha256,
                assessment="compatible",
                evidence_sha256=hardware_hash,
                metal_device=runtime.metal_device,
            ),
            resources=ResourceDemandEvidence(
                executable_sha256=configured.build.binary_sha256,
                model_sha256=runtime.model_component.sha256,
                projector_sha256=runtime.projector_component.sha256,
                hardware_fingerprint_sha256=runtime.hardware_fingerprint_sha256,
                max_tokens=runtime.max_tokens,
                context_tokens=runtime.context_tokens,
                max_image_pixels=(
                    MAX_INFERENCE_IMAGE_PIXELS
                    if kind is InferenceKind.VISION
                    else None
                ),
                measured_peak_bytes=measured_peak,
                available_memory_bytes=pool.available_bytes,
                evidence_sha256=resource_hash,
                image_min_tokens=runtime.image_min_tokens,
                image_max_tokens=runtime.image_max_tokens,
                coordinate_convention=runtime.coordinate_convention,
            ),
        )

    def work(self, limit: int = 1, job_id: str | None = None) -> dict[str, object]:
        """Preflight queued requests, then claim and supervise eligible work."""
        return self._work(
            limit=limit,
            job_id=job_id,
            authorized_calibration_job_id=None,
        )

    def _work_authorized_calibration(self, job_id: str) -> dict[str, object]:
        """Run only the calibration job confirmed by the local operator command."""
        return self._work(
            limit=1,
            job_id=job_id,
            authorized_calibration_job_id=job_id,
        )

    def _work(
        self,
        *,
        limit: int,
        job_id: str | None,
        authorized_calibration_job_id: str | None,
    ) -> dict[str, object]:
        if (
            isinstance(limit, bool)
            or not isinstance(limit, int)
            or limit < 1
            or (job_id is not None and (not isinstance(job_id, str) or not job_id))
            or (
                authorized_calibration_job_id is not None
                and authorized_calibration_job_id != job_id
            )
        ):
            return {"status": "preflight_blocked", "reason": "worker_request_invalid"}
        with self._store.resource_lock() as locked:
            if not locked:
                return {"status": "resource_busy", "jobs": []}
            now = _timestamp(_utc_now())
            references = self._queued_request_references(job_id)
            if not references:
                if job_id is not None:
                    return self._job_not_claimable(job_id)
                return {"status": "idle", "jobs": []}
            completed: list[dict[str, object]] = []
            blocked: list[dict[str, object]] = []
            for candidate_job_id, request_digest in references:
                peek = self._store.peek_next_inference_request(
                    adapter_id=LLAMA_CPP_ADAPTER_ID,
                    containment_contract=_CONTAINMENT_CONTRACT,
                    timestamp=now,
                    job_id=candidate_job_id,
                )
                if peek is None:
                    unclaimable = self._job_not_claimable(candidate_job_id)
                    if job_id == candidate_job_id:
                        return unclaimable
                    if unclaimable.get("status") == "preflight_blocked":
                        blocked.append(unclaimable)
                    continue
                try:
                    queued_document = json.loads(peek.request_json)
                except (json.JSONDecodeError, TypeError):
                    queued_document = {}
                is_calibration = (
                    isinstance(queued_document, dict)
                    and "_calibration" in queued_document
                )
                if is_calibration and authorized_calibration_job_id != candidate_job_id:
                    if job_id == candidate_job_id:
                        return {
                            "job_id": candidate_job_id,
                            "status": "preflight_blocked",
                            "reason": "calibration_requires_operator_authorization",
                        }
                    continue
                if not is_calibration and authorized_calibration_job_id == candidate_job_id:
                    return {
                        "job_id": candidate_job_id,
                        "status": "preflight_blocked",
                        "reason": "calibration_request_invalid",
                    }
                result = self._run_job(peek, request_digest)
                if result.get("status") == "preflight_blocked":
                    blocked.append(result)
                    if job_id is not None:
                        return result
                    continue
                if result.get("status") == "not_claimed":
                    if job_id is not None:
                        return result
                    continue
                completed.append(result)
                if result.get("status") in {"attention_required", "resource_busy"}:
                    break
                if len(completed) >= limit:
                    break
            if completed:
                status = (
                    "attention_required"
                    if any(item.get("status") == "attention_required" for item in completed)
                    else "complete"
                )
                return {"status": status, "jobs": completed, "preflight_blocked": blocked}
            if blocked:
                return {
                    "status": "preflight_blocked",
                    "job_id": blocked[0].get("job_id"),
                    "reason": blocked[0].get("reason"),
                    "jobs": blocked,
                }
            return {"status": "idle", "jobs": []}

    def cancel(self, job_id: str) -> dict[str, object]:
        """Request cancellation through the shared execution fence."""
        if not isinstance(job_id, str) or not job_id:
            return {"status": "preflight_blocked", "reason": "job_id_invalid"}
        try:
            outcome = self._store.cancel_execution(job_id, _timestamp(_utc_now()))
        except RecordNotFoundError:
            return {"job_id": job_id, "status": "not_found"}
        return {"job_id": job_id, "status": outcome}

    def recover(self) -> dict[str, object]:
        """Fail interrupted attempts only when persisted ownership evidence permits it."""
        with self._store.resource_lock() as locked:
            if not locked:
                return {"status": "resource_busy"}
            resource = self._store.resource_snapshot()
            state = "available" if resource is None else str(resource.get("state"))
            if state == "available":
                return {"status": "complete", "resource_state": state}
            if state == "quarantined":
                return {
                    "status": "attention_required",
                    "resource_state": state,
                    "reason": "shared_attempt_requires_supervised_recovery",
                }
            job_id = resource.get("job_id")
            attempt_id = resource.get("attempt_id")
            if not isinstance(job_id, str) or not isinstance(attempt_id, str):
                return {
                    "status": "attention_required",
                    "resource_state": state,
                    "reason": "claimed_resource_identity_missing",
                }
            attempt = self._store.current_attempt(job_id)
            if (
                attempt is None
                or attempt.get("attempt_id") != attempt_id
                or attempt.get("status") != "running"
                or not isinstance(attempt.get("owner_id"), str)
            ):
                return {
                    "status": "attention_required",
                    "resource_state": state,
                    "reason": "claimed_attempt_identity_mismatch",
                }
            termination_proven = self._store.attempt_termination_proven(
                job_id, attempt_id
            )
            canceled = attempt.get("job_status") == "canceled"
            failure_class = (
                "canceled"
                if canceled
                else "terminal"
                if termination_proven
                else "ambiguous"
            )
            try:
                finalized = self._store.fail_execution(
                    job_id,
                    attempt_id,
                    "interrupted inference worker recovered",
                    _timestamp(_utc_now()),
                    attempt_owner_id=str(attempt["owner_id"]),
                    claim_epoch=int(attempt["claim_epoch"]),
                    failure_class=failure_class,
                    termination_proven=termination_proven,
                )
            except Exception:
                finalized = False
            updated_resource = self._store.resource_snapshot()
            updated_state = str(updated_resource.get("state", "unknown"))
            if not finalized or updated_state != "available":
                return {
                    "status": "attention_required",
                    "resource_state": updated_state,
                    "reason": (
                        "shared_attempt_requires_supervised_recovery"
                        if updated_state == "quarantined"
                        else "interrupted_attempt_requires_owner_attention"
                    ),
                }
            return {
                "status": "canceled" if canceled else "complete",
                "resource_state": updated_state,
            }

    def provenance(self, job_id: str) -> dict[str, object]:
        """Return durable outcomes without prompts, filesystem paths, or response content."""
        try:
            return self._store.get_public_inference_provenance(job_id)
        except RecordNotFoundError:
            return {"job_id": job_id, "status": "not_found"}

    def _request_document(
        self,
        request: LlamaCppRequest,
        deadline_at: str,
        deadline_seconds: float = _MAX_DEADLINE_SECONDS,
    ) -> dict[str, object]:
        if not request.prompt.strip():
            raise ValueError("prompt is empty")
        image: dict[str, object] | None = None
        if request.kind is InferenceKind.VISION:
            if request.image_path is None:
                raise ValueError("vision request has no image")
            identity = self._authoritative_image_path(Path(request.image_path))
            with open_regular(Path(identity)) as source:
                info = validate_image(
                    source, max_pixels=MAX_INFERENCE_IMAGE_PIXELS
                )
            image = {
                "identity": identity,
                "sha256": info.sha256,
                "size_bytes": info.file_size,
                "media_type": info.media_type,
                "image_format": info.image_format,
                "width": info.width,
                "height": info.height,
            }
        elif request.image_path is not None:
            raise ValueError("text request contains an image")
        self._render_request_prompt(request.kind, request.prompt, image)
        return {
            "schema": _REQUEST_SCHEMA,
            "schema_version": _REQUEST_SCHEMA_VERSION,
            "kind": request.kind.value,
            "prompt": request.prompt,
            "image": image,
            "response_contract": response_contract(request.kind),
            "deadline_at": deadline_at,
            "deadline_seconds": float(deadline_seconds),
        }

    @staticmethod
    def _authoritative_image_path(path: Path) -> str:
        expanded = path.expanduser()
        if ".." in expanded.parts:
            raise ValueError("image path contains parent traversal")
        if expanded.is_absolute():
            return str(expanded)
        return str(Path.cwd() / expanded)

    def _execution_request(
        self,
        request: LlamaCppRequest,
        document: Mapping[str, object],
        *,
        image_path_override: Path | None = None,
        repair_category: ResponseCategory | None = None,
        prior_response: str | None = None,
    ) -> LlamaCppRequest:
        image = document.get("image")
        image_path = image_path_override
        if image_path is None and isinstance(image, Mapping):
            image_path = Path(str(image["identity"]))
        prompt = self._render_request_prompt(
            request.kind,
            request.prompt,
            image,
            repair_category=repair_category,
            prior_response=prior_response,
        )
        source_text = request.source_text
        if source_text is None:
            source_text = request.prompt
        return LlamaCppRequest(
            request.kind,
            prompt,
            image_path,
            source_text=source_text,
        )

    def _render_request_prompt(
        self,
        kind: InferenceKind,
        prompt: str,
        image: Mapping[str, object] | None,
        *,
        repair_category: ResponseCategory | None = None,
        prior_response: str | None = None,
    ) -> str:
        """Render one prompt using the selected model's coordinate frame."""
        configuration = self._configuration_for(kind)
        if (
            kind is not InferenceKind.VISION
            or configuration is None
            or configuration.coordinate_convention is None
        ):
            return render_prompt(
                kind,
                prompt,
                repair_category=repair_category,
                prior_response=prior_response,
            )
        if image is None:
            raise ValueError("Qwen vision request has no validated image metadata")
        width, height = image.get("width"), image.get("height")
        if (
            isinstance(width, bool)
            or not isinstance(width, int)
            or width <= 0
            or isinstance(height, bool)
            or not isinstance(height, int)
            or height <= 0
            or configuration.image_min_tokens is None
            or configuration.image_max_tokens is None
        ):
            raise ValueError("Qwen vision image metadata or token bounds are invalid")
        geometry = qwen_processed_image_geometry(
            width,
            height,
            image_min_tokens=configuration.image_min_tokens,
            image_max_tokens=configuration.image_max_tokens,
        )
        return render_prompt(
            kind,
            prompt,
            repair_category=repair_category,
            prior_response=prior_response,
            coordinate_convention=configuration.coordinate_convention,
            processed_image_dimensions=(geometry.canvas_width, geometry.canvas_height),
        )

    def _privacy_result(self, prepared: PreparedInvocation) -> PrivacyComplianceResult:
        policy = application_privacy_policy(prepared)
        return policy.evaluate(prepared.adapter_id, prepared.configuration)

    def _admission_for(
        self,
        kind: InferenceKind,
        privacy: PrivacyComplianceResult,
        *,
        calibration: bool = False,
        configuration_mapping: Mapping[str, object] | None = None,
    ) -> PendingAdmission | None:
        profile = self.admission_profile
        demand = self.workload_demands.get(kind)
        if profile is None or demand is None:
            return None
        configuration = self._configuration_for(kind)
        if configuration is None:
            return PendingAdmission(
                profile=profile,
                demand=demand,
                decision="blocked",
                reason="runtime_configuration_missing",
                unknown_reasons=("runtime_configuration_missing",),
            )
        if demand.kind != kind.value:
            return PendingAdmission(
                profile=profile,
                demand=demand,
                decision="blocked",
                reason="workload_demand_kind_mismatch",
                unknown_reasons=("workload_demand_kind_mismatch",),
            )
        configured = _normal_fingerprint(configuration.hardware_fingerprint_sha256)
        admitted = _normal_fingerprint(profile.environment_fingerprint)
        if configured is None or admitted is None or configured != admitted:
            return PendingAdmission(
                profile=profile,
                demand=demand,
                decision="blocked",
                reason="hardware_fingerprint_mismatch",
                unknown_reasons=("hardware_fingerprint_mismatch",),
            )
        decision = evaluate_admission(profile, demand)
        if (
            demand.context.status != "known"
            or demand.context.value != configuration.context_tokens
        ):
            return PendingAdmission(
                profile=profile,
                demand=demand,
                decision="blocked",
                reason="workload_context_mismatch",
                required_bytes=decision.required_bytes,
                unknown_reasons=("workload_context_mismatch",),
            )
        if profile.origin != "local_host":
            return PendingAdmission(
                profile=profile,
                demand=demand,
                decision="blocked",
                reason="apex_evidence_missing",
                required_bytes=decision.required_bytes,
                unknown_reasons=("apex_evidence_missing",),
            )
        if configuration.metal_device is not None:
            reason = self._mac_inference_admission_reason(profile, demand, kind)
            if reason is not None:
                return PendingAdmission(
                    profile=profile,
                    demand=demand,
                    decision="blocked",
                    reason=reason,
                    required_bytes=decision.required_bytes,
                    unknown_reasons=(reason,),
                )
        qualification = (
            self.runtime_qualifications.get(kind)
            if calibration or configuration_mapping is None
            else self._runtime_qualification_for(kind, configuration_mapping)
        )
        if qualification is None:
            return PendingAdmission(
                profile=profile,
                demand=demand,
                decision="blocked",
                reason="runtime_qualification_missing",
                required_bytes=decision.required_bytes,
                unknown_reasons=("runtime_qualification_missing",),
            )
        try:
            if calibration:
                qualification.require_static_for(configuration, kind)
            else:
                qualification.require_for_admission(configuration, kind)
        except (RuntimeQualificationError, OSError, ValueError, TypeError):
            return PendingAdmission(
                profile=profile,
                demand=demand,
                decision="blocked",
                reason="runtime_qualification_mismatch",
                required_bytes=decision.required_bytes,
                unknown_reasons=("runtime_qualification_mismatch",),
            )
        if not calibration and (
            qualification.resources is None
            or demand.system_ram_bytes + demand.accelerator_memory_bytes
            < qualification.resources.measured_peak_bytes
        ):
            return PendingAdmission(
                profile=profile,
                demand=demand,
                decision="blocked",
                reason="workload_demand_below_qualified_peak",
                required_bytes=decision.required_bytes,
                unknown_reasons=("workload_demand_below_qualified_peak",),
            )
        if privacy.status is not PrivacyComplianceStatus.PASS:
            return PendingAdmission(
                profile=profile,
                demand=demand,
                decision="blocked",
                reason="privacy_compliance_not_pass",
                required_bytes=decision.required_bytes,
                unknown_reasons=decision.unknown_reasons,
            )
        return PendingAdmission(
            profile=profile,
            demand=demand,
            decision=decision.status,
            reason=decision.reason,
            required_bytes=decision.required_bytes,
            unknown_reasons=decision.unknown_reasons,
        )

    @staticmethod
    def _mac_inference_admission_reason(
        profile: AdmissionProfile,
        demand: WorkloadDemand,
        kind: InferenceKind,
    ) -> str | None:
        """Keep Mac inference on one unified pool with its approved demand floor."""
        if sys.platform != "darwin":
            return "calibration_requires_darwin"
        floor = (
            _MAC_VISION_DEMAND_FLOOR_BYTES
            if kind is InferenceKind.VISION
            else _MAC_TEXT_DEMAND_FLOOR_BYTES
        )
        if demand.memory_status != "known" or demand.system_ram_bytes < floor:
            return "workload_demand_below_provisional_floor"
        if demand.accelerator_memory_bytes != 0 or demand.accelerator_pool_id is not None:
            return "unified_memory_demand_must_not_double_count_accelerator"
        pool = _mac_unified_memory_pool(profile)
        if pool is None:
            return "unified_memory_profile_missing"
        if (
            pool.headroom_bytes is None
            or pool.headroom_bytes < _MAC_MEMORY_RESERVE_FLOOR_BYTES
        ):
            return "unified_memory_reserve_below_provisional_floor"
        return None

    def _queued_request_references(
        self, job_id: str | None
    ) -> list[tuple[str, str]]:
        # SQLiteStore exposes a single-head peek. Enumerating job identities
        # lets the worker skip an unsupported request kind and then use the
        # store's authoritative eligibility checks for each candidate.
        query = """SELECT requests.job_id, requests.request_digest
                   FROM inference_requests AS requests
                   JOIN execution_jobs AS jobs ON jobs.job_id = requests.job_id
                   WHERE jobs.workload_kind = 'inference'
                     AND jobs.status = 'queued' AND requests.adapter_id = ?"""
        parameters: list[object] = [LLAMA_CPP_ADAPTER_ID]
        if job_id is not None:
            query += " AND jobs.job_id = ?"
            parameters.append(job_id)
        query += " ORDER BY jobs.created_at, jobs.job_id"
        with self._store._connection() as connection:
            rows = connection.execute(query, tuple(parameters)).fetchall()
        return [(str(row["job_id"]), str(row["request_digest"])) for row in rows]

    def _run_job(
        self, peek: InferenceRequestPeek, request_digest: str
    ) -> dict[str, object]:
        calibration = False
        try:
            document = json.loads(
                peek.request_json,
                object_pairs_hook=_strict_object_pairs,
                parse_constant=_reject_json_constant,
            )
            if not isinstance(document, dict):
                raise _PreflightBlocked("request_shape_invalid")
            if _canonical_json(document) != peek.request_json:
                raise _PreflightBlocked("request_not_canonical")
            actual_digest = _request_digest(document)
            if actual_digest != request_digest:
                raise _PreflightBlocked("request_digest_mismatch")
            marker = _calibration_marker(document)
            calibration = marker is not None
            request_document = (
                {key: value for key, value in document.items() if key != "_calibration"}
                if calibration else document
            )
            request = self._request_from_document(request_document)
            if calibration and marker is not None and marker["kind"] != request.kind.value:
                raise _PreflightBlocked("calibration_kind_mismatch")
            if document.get("deadline_at") != peek.deadline_at:
                raise _PreflightBlocked("request_deadline_mismatch")
            deadline = _parse_timestamp(peek.deadline_at)
            if _utc_now() >= deadline:
                raise _PreflightBlocked("request_deadline_expired")
        except _PreflightBlocked as error:
            return {
                "job_id": peek.job_id,
                "status": "preflight_blocked",
                "reason": error.reason,
            }
        except Exception:
            return {
                "job_id": peek.job_id,
                "status": "preflight_blocked",
                "reason": "request_parse_failed",
            }

        repair: tuple[ResponseCategory, str] | None = None
        first_attempt = 1
        if calibration:
            persisted_repair = None
        else:
            try:
                persisted_repair = self._store.get_inference_repair_context(peek.job_id)
            except Exception:
                return {
                    "job_id": peek.job_id,
                    "status": "preflight_blocked",
                    "reason": "repair_context_invalid",
                }
        if persisted_repair is not None:
            if _utc_now() >= deadline:
                return {
                    "job_id": peek.job_id,
                    "status": "preflight_blocked",
                    "reason": "request_deadline_expired",
                }
            try:
                prior_bytes = persisted_repair.response_bytes
                prior_response = restore_response_prefix(
                    prior_bytes,
                    response_size=len(prior_bytes),
                    response_sha256=hashlib.sha256(prior_bytes).hexdigest(),
                )
                prior_response = _decode_repair_response(prior_response)
                repair = (ResponseCategory(persisted_repair.category), prior_response)
            except (TypeError, ValueError, UnicodeError):
                return {
                    "job_id": peek.job_id,
                    "status": "preflight_blocked",
                    "reason": "repair_context_invalid",
                }
            first_attempt = 2
        final_result: _AttemptResult | None = None
        for attempt_number in range(first_attempt, 3):
            now = _timestamp(_utc_now())
            peek = self._store.peek_next_inference_request(
                adapter_id=LLAMA_CPP_ADAPTER_ID,
                containment_contract=_CONTAINMENT_CONTRACT,
                timestamp=now,
                job_id=peek.job_id,
            )
            if peek is None:
                break
            with private_workspace(self.output_directory) as workspace:
                try:
                    prepared = self._preflight(
                        peek,
                        request_digest,
                        document,
                        request,
                        workspace,
                        repair=repair,
                        calibration=calibration,
                    )
                except _PreflightBlocked as error:
                    return {
                        "job_id": peek.job_id,
                        "status": "preflight_blocked",
                        "reason": error.reason,
                    }
                claim_time = _utc_now()
                if claim_time >= deadline:
                    return {
                        "job_id": peek.job_id,
                        "status": "preflight_blocked",
                        "reason": "request_deadline_expired",
                    }
                now = _timestamp(claim_time)
                owner_id = f"inference-worker-{uuid.uuid4().hex}"
                attempt_id = f"attempt-{uuid.uuid4().hex}"
                try:
                    claim = self._store.claim_next_inference_execution(
                        attempt_id=attempt_id,
                        owner_id=owner_id,
                        adapter_id=prepared.invocation.adapter_id,
                        adapter_configuration_json=_canonical_json(
                            prepared.invocation.configuration
                        ),
                        resolved_working_directory=str(self.output_directory.resolve()),
                        privacy_compliance_json=_canonical_json(
                            prepared.privacy.to_dict()
                        ),
                        containment_contract=_CONTAINMENT_CONTRACT,
                        timestamp=now,
                        lease_expires_at=peek.deadline_at,
                        expected_admission=prepared.admission,
                        job_id=peek.job_id,
                    )
                except AdmissionEvidenceMismatchError:
                    return {
                        "job_id": peek.job_id,
                        "status": "preflight_blocked",
                        "reason": "admission_evidence_mismatch",
                    }
                if claim is None:
                    return {
                        "job_id": peek.job_id,
                        "status": "not_claimed",
                        "reason": "shared_resource_unavailable",
                    }
                final_result = self._invoke_and_finalize(
                    claim, prepared, deadline, request.kind,
                    calibration=calibration,
                )
            if (
                calibration
                or attempt_number != 1
                or final_result.outcome != "invalid_output"
            ):
                break
            repair_context = self._store.get_inference_repair_context(peek.job_id)
            if repair_context is None:
                break
            if _utc_now() >= deadline:
                break
            try:
                response_bytes = repair_context.response_bytes
                repair = (
                    ResponseCategory(repair_context.category),
                    _decode_repair_response(
                        restore_response_prefix(
                            response_bytes,
                            response_size=len(response_bytes),
                            response_sha256=hashlib.sha256(response_bytes).hexdigest(),
                        )
                    ),
                )
            except (TypeError, ValueError, UnicodeError):
                break
        if final_result is None:
            return {
                "job_id": peek.job_id,
                "status": "not_claimed",
                "reason": "request_no_longer_claimable",
            }
        provenance = self.provenance(peek.job_id)
        execution = provenance.get("execution")
        resource_state = (
            execution.get("resource_state")
            if isinstance(execution, Mapping)
            else "unknown"
        )
        status = (
            "attention_required"
            if final_result.needs_attention or resource_state != "available"
            else "complete"
        )
        if calibration:
            # A refusal ends calibration without establishing runtime qualification.
            calibration_status = (
                "attention_required"
                if status == "attention_required"
                else "calibration_complete"
                if final_result.outcome == "calibration_succeeded"
                and final_result.category is ResponseCategory.VALID_OUTPUT
                else "calibration_failed"
            )
            return {
                "job_id": peek.job_id,
                "status": calibration_status,
                "kind": request.kind.value,
                "outcome": final_result.outcome,
                "category": final_result.category.value,
                "attempts": len(provenance.get("attempts", []))
                if isinstance(provenance.get("attempts"), list)
                else 0,
                "resource_state": resource_state,
            }
        return {
            "job_id": peek.job_id,
            "status": status,
            "outcome": final_result.outcome,
            "category": final_result.category.value,
            "attempts": len(provenance.get("attempts", []))
            if isinstance(provenance.get("attempts"), list)
            else 0,
            "resource_state": resource_state,
            "result": final_result.value,
        }

    def _request_from_document(self, document: Mapping[str, object]) -> LlamaCppRequest:
        if set(document) != {
            "schema",
            "schema_version",
            "kind",
            "prompt",
            "image",
            "response_contract",
            "deadline_at",
            "deadline_seconds",
        }:
            raise _PreflightBlocked("request_shape_invalid")
        if (
            document.get("schema") != _REQUEST_SCHEMA
            or type(document.get("schema_version")) is not int
            or document.get("schema_version") != _REQUEST_SCHEMA_VERSION
        ):
            raise _PreflightBlocked("request_schema_unsupported")
        try:
            kind = InferenceKind(document.get("kind"))
        except (TypeError, ValueError) as error:
            raise _PreflightBlocked("request_kind_unsupported") from error
        prompt = document.get("prompt")
        if not isinstance(prompt, str):
            raise _PreflightBlocked("request_prompt_invalid")
        deadline_seconds = document.get("deadline_seconds")
        if (
            isinstance(deadline_seconds, bool)
            or not isinstance(deadline_seconds, (int, float))
            or not math.isfinite(float(deadline_seconds))
            or not 0 < float(deadline_seconds) <= _MAX_DEADLINE_SECONDS
        ):
            raise _PreflightBlocked("request_deadline_invalid")
        image = document.get("image")
        image_path: Path | None = None
        if kind is InferenceKind.VISION:
            if not isinstance(image, Mapping):
                raise _PreflightBlocked("request_image_missing")
            if not isinstance(image.get("identity"), str):
                raise _PreflightBlocked("request_image_invalid")
            image_path = Path(image["identity"])
        elif image is not None:
            raise _PreflightBlocked("text_request_contains_image")
        return LlamaCppRequest(kind, prompt, image_path)

    def _preflight(
        self,
        peek: InferenceRequestPeek,
        request_digest: str,
        document: Mapping[str, object],
        request: LlamaCppRequest,
        workspace: Path,
        *,
        repair: tuple[ResponseCategory, str] | None,
        calibration: bool = False,
    ) -> _PreparedRequest:
        kind = request.kind
        marker = _calibration_marker(document)
        if calibration != (marker is not None):
            raise _PreflightBlocked("calibration_authority_mismatch")
        if calibration and marker is not None and marker["kind"] != kind.value:
            raise _PreflightBlocked("calibration_kind_mismatch")
        image_pixel_count = (
            _require_calibration_image_bound(kind, document)
            if calibration
            else _request_image_pixel_count(document)
        )
        configuration = self._configuration_for(kind)
        if configuration is None:
            raise _PreflightBlocked("runtime_configuration_missing")
        contract = response_contract(kind)
        if document.get("response_contract") != contract:
            raise _PreflightBlocked("response_contract_mismatch")
        qualification = self.runtime_qualifications.get(kind)
        if qualification is None:
            raise _PreflightBlocked("runtime_qualification_missing")
        demand = self.workload_demands.get(kind)
        profile = self.admission_profile
        if profile is None or demand is None:
            raise _PreflightBlocked("admission_evidence_missing")
        if demand.kind != kind.value:
            raise _PreflightBlocked("workload_demand_kind_mismatch")
        if (
            demand.context.status != "known"
            or demand.context.value != configuration.context_tokens
        ):
            raise _PreflightBlocked("workload_context_mismatch")
        if profile.status != "ready":
            raise _PreflightBlocked("admission_profile_not_ready")
        if profile.origin != "local_host":
            raise _PreflightBlocked("apex_evidence_missing")
        if configuration.metal_device is not None:
            reason = self._mac_inference_admission_reason(profile, demand, kind)
            if reason is not None:
                raise _PreflightBlocked(reason)
        configuration_fingerprint = _normal_fingerprint(
            configuration.hardware_fingerprint_sha256
        )
        profile_fingerprint = _normal_fingerprint(profile.environment_fingerprint)
        if (
            configuration_fingerprint is None
            or profile_fingerprint is None
            or configuration_fingerprint != profile_fingerprint
        ):
            raise _PreflightBlocked("hardware_fingerprint_mismatch")
        decision = evaluate_admission(profile, demand)
        if decision.status != "queued":
            raise _PreflightBlocked("admission_not_ready")
        self._verified_candidate(kind)
        image_path = self._revalidate_image(document, kind, workspace)
        execution_request = self._execution_request(
            request,
            document,
            image_path_override=image_path,
            repair_category=None if repair is None else repair[0],
            prior_response=None if repair is None else repair[1],
        )
        try:
            invocation = prepare_invocation(
                configuration, execution_request, workspace=workspace
            )
            context_upper_bound = _qwen_context_token_upper_bound(invocation)
            if (
                context_upper_bound is not None
                and context_upper_bound > configuration.context_tokens
            ):
                raise _PreflightBlocked("request_context_exceeded")
            qualification = (
                self.runtime_qualifications.get(kind)
                if calibration
                else self._runtime_qualification_for(kind, invocation.configuration)
            )
            if qualification is None:
                raise RuntimeQualificationError("runtime qualification is missing")
            if (
                not calibration
                and qualification.response_stream is not None
                and qualification.response_stream.inference_kind is not kind
            ):
                raise RuntimeQualificationError(
                    "runtime qualification kind does not match the request"
                )
            if calibration:
                expected_identity = self._calibration_identity(
                    kind, invocation.configuration
                )
                if marker != expected_identity:
                    raise RuntimeQualificationError(
                        "calibration identity does not match current configuration"
                    )
                qualification.require_static_for(configuration, kind)
            else:
                qualification.require_for(configuration, invocation)
        except (RuntimeQualificationError, OSError, ValueError, TypeError) as error:
            raise _PreflightBlocked("runtime_qualification_mismatch") from error
        if not calibration and (
            qualification.resources is None
            or demand.system_ram_bytes + demand.accelerator_memory_bytes
            < qualification.resources.measured_peak_bytes
        ):
            raise _PreflightBlocked("workload_demand_below_qualified_peak")
        if image_path is not None and invocation.request.image_path != image_path:
            raise _PreflightBlocked("request_image_identity_mismatch")
        privacy = self._privacy_result(invocation)
        if privacy.status is not PrivacyComplianceStatus.PASS:
            raise _PreflightBlocked("privacy_compliance_not_pass")
        admission = PendingAdmission(
            profile=profile,
            demand=demand,
            decision=decision.status,
            reason=decision.reason,
            required_bytes=decision.required_bytes,
            unknown_reasons=decision.unknown_reasons,
        )
        return _PreparedRequest(
            request=execution_request,
            invocation=invocation,
            qualification=qualification,
            privacy=privacy,
            admission=admission,
            image_pixel_count=image_pixel_count,
        )

    def _calibration_execution_evidence(
        self,
        prepared: _PreparedRequest,
        outcome: LlamaCppOutcome,
        kind: InferenceKind,
    ) -> dict[str, object]:
        """Build private, response-free qualification facts from one Mac run."""
        configuration = prepared.invocation.runtime_config
        observation = outcome.observation
        if configuration.metal_device is None:
            raise RuntimeQualificationError(
                "Metal calibration requires a selected device",
                evidence_stage="metal_device",
            )
        expected_image_pixels = (
            MAX_INFERENCE_IMAGE_PIXELS
            if kind is InferenceKind.VISION
            else None
        )
        if prepared.image_pixel_count != expected_image_pixels:
            raise RuntimeQualificationError(
                "calibration did not exercise its declared image pixel bound",
                evidence_stage="projector_image_execution",
            )
        if (
            observation.exit_code != 0
            or observation.signal is not None
            or observation.stop_reason is not None
            or observation.process_group_terminated is not True
            or observation.inherited_streams_retained_after_reap
            or observation.stream_state_unknown
        ):
            raise RuntimeQualificationError(
                "calibration process did not settle cleanly",
                evidence_stage="process_observation",
            )
        if outcome.response.category is not ResponseCategory.VALID_OUTPUT:
            raise RuntimeQualificationError(
                "calibration response did not satisfy the structured contract",
                evidence_stage="response_contract",
            )
        resource_record = observation.darwin_process_resource
        if not isinstance(resource_record, Mapping) or (
            resource_record.get("status") != "complete"
            or type(resource_record.get("lifetime_max_phys_footprint_bytes")) is not int
        ):
            raise RuntimeQualificationError(
                "Darwin lifetime footprint is unavailable",
                evidence_stage="resource_measurement",
            )
        process_peak = int(resource_record["lifetime_max_phys_footprint_bytes"])
        if process_peak <= 0:
            raise RuntimeQualificationError(
                "Darwin lifetime footprint is empty",
                evidence_stage="resource_measurement",
            )

        projector_offload = (
            kind is InferenceKind.VISION
            and "--mmproj-offload" in prepared.invocation.argv
        )
        geometry = prepared.invocation.processed_image_geometry
        if configuration.coordinate_convention is not None and (
            kind is not InferenceKind.VISION or geometry is None
        ):
            raise RuntimeQualificationError(
                "Qwen calibration image geometry is missing",
                evidence_stage="projector_metadata",
            )
        metal = summarize_metal_calibration_diagnostics(
            outcome.stderr_prefix,
            stderr_bytes=observation.stderr_bytes,
            kind=kind,
            device=configuration.metal_device,
            projector_offload_requested=projector_offload,
            expected_projector_grid=(
                (geometry.grid_width, geometry.grid_height)
                if configuration.coordinate_convention is not None
                and geometry is not None
                else None
            ),
        )
        projector_execution = metal.get("projector_execution")
        if configuration.coordinate_convention is not None:
            if not isinstance(projector_execution, dict):
                raise RuntimeQualificationError(
                    "Qwen projector execution evidence is incomplete",
                    evidence_stage="projector_image_execution",
                )
            projector_execution["completed_with_valid_response"] = True
        profile = prepared.admission.profile
        demand = prepared.admission.demand
        pool = _mac_unified_memory_pool(profile)
        if (
            pool is None
            or pool.available_bytes is None
            or pool.headroom_bytes is None
            or pool.headroom_bytes < _MAC_MEMORY_RESERVE_FLOOR_BYTES
        ):
            raise RuntimeQualificationError(
                "unified-memory reserve evidence is incomplete",
                evidence_stage="memory_reserve",
            )
        reported_buffer_bytes = int(metal["metal_buffer_bytes"])
        measured_peak = max(process_peak, reported_buffer_bytes)
        if measured_peak > pool.available_bytes:
            raise RuntimeQualificationError(
                "calibration exceeds reserved unified memory",
                evidence_stage="memory_reserve",
            )

        identity = self._calibration_identity(kind, prepared.invocation.configuration)
        demand_digest = hashlib.sha256(
            _canonical_json(demand.to_dict()).encode("utf-8")
        ).hexdigest()
        observation_digest = hashlib.sha256(
            _canonical_json(observation.to_mapping()).encode("utf-8")
        ).hexdigest()
        stream_evidence = {
            "candidate_sha256": identity["candidate_sha256"],
            "configuration_sha256": identity["configuration_sha256"],
            "kind": kind.value,
            "category": outcome.response.category.value,
            "response_contract_sha256": response_contract(kind)["schema_sha256"],
            "stdout_sha256": outcome.stdout_sha256,
            "stdout_bytes": outcome.stdout_bytes,
            "stderr_sha256": observation.stderr_sha256,
            "stdout_contract": "single-json-document",
            "stderr_contract": "diagnostics-only",
        }
        hardware_evidence = {
            "candidate_sha256": identity["candidate_sha256"],
            "configuration_sha256": identity["configuration_sha256"],
            "hardware_fingerprint_sha256": configuration.hardware_fingerprint_sha256,
            "device": configuration.metal_device,
            "offloaded_layers": metal["offloaded_layers"],
            "total_layers": metal["total_layers"],
            "projector_offload_requested": projector_offload,
            "projector_metal_backend_observed": metal[
                "projector_metal_backend_observed"
            ],
            "metal_buffer_bytes": reported_buffer_bytes,
        }
        if configuration.coordinate_convention is not None:
            hardware_evidence["projector_execution"] = projector_execution
        resource_evidence = {
            "candidate_sha256": identity["candidate_sha256"],
            "configuration_sha256": identity["configuration_sha256"],
            "hardware_fingerprint_sha256": configuration.hardware_fingerprint_sha256,
            "admission_profile_sha256": profile.fingerprint,
            "workload_demand_sha256": demand_digest,
            "process_lifetime_max_phys_footprint_bytes": process_peak,
            "runtime_metal_buffer_bytes": reported_buffer_bytes,
            "measured_peak_bytes": measured_peak,
            "available_memory_bytes": pool.available_bytes,
            "memory_pool_total_bytes": pool.total_bytes,
            "memory_reserve_bytes": pool.headroom_bytes,
            "max_tokens": configuration.max_tokens,
            "context_tokens": configuration.context_tokens,
            "max_image_pixels": (
                MAX_INFERENCE_IMAGE_PIXELS
                if kind is InferenceKind.VISION
                else None
            ),
            "measured_image_pixels": prepared.image_pixel_count,
        }
        if configuration.coordinate_convention is not None:
            if (
                geometry is None
                or configuration.image_min_tokens is None
                or configuration.image_max_tokens is None
            ):
                raise RuntimeQualificationError(
                    "Qwen resource bounds are incomplete",
                    evidence_stage="projector_metadata",
                )
            resource_evidence.update(
                {
                    "image_min_tokens": configuration.image_min_tokens,
                    "image_max_tokens": configuration.image_max_tokens,
                    "coordinate_convention": configuration.coordinate_convention,
                    "processed_canvas": geometry.to_mapping(),
                }
            )
        return {
            "version": 1,
            "kind": kind.value,
            **identity,
            "process_observation_sha256": observation_digest,
            "stream_evidence_sha256": hashlib.sha256(
                _canonical_json(stream_evidence).encode("utf-8")
            ).hexdigest(),
            "hardware_evidence_sha256": hashlib.sha256(
                _canonical_json(hardware_evidence).encode("utf-8")
            ).hexdigest(),
            "resource_evidence_sha256": hashlib.sha256(
                _canonical_json(resource_evidence).encode("utf-8")
            ).hexdigest(),
            "stream": stream_evidence,
            "hardware": hardware_evidence,
            "resource": resource_evidence,
            "response_size": outcome.stdout_bytes,
            "response_sha256": outcome.stdout_sha256,
            **{
                name: resource_evidence[name]
                for name in _CALIBRATION_RESOURCE_TOP_LEVEL_FIELDS
            },
            "metal": metal,
        }

    def _revalidate_image(
        self, document: Mapping[str, object], kind: InferenceKind, workspace: Path
    ) -> Path | None:
        """Snapshot and validate the exact image bytes passed to the runtime."""
        image = document.get("image")
        if kind is InferenceKind.TEXT:
            if image is not None:
                raise _PreflightBlocked("text_request_contains_image")
            return None
        expected_keys = {
            "identity",
            "sha256",
            "size_bytes",
            "media_type",
            "image_format",
            "width",
            "height",
        }
        if not isinstance(image, Mapping) or set(image) != expected_keys:
            raise _PreflightBlocked("request_image_invalid")
        identity = image.get("identity")
        if not isinstance(identity, str):
            raise _PreflightBlocked("request_image_invalid")
        path = Path(identity)
        snapshot_path = workspace / "inference-image"
        try:
            with open_regular(path) as source:
                descriptor = os.open(
                    snapshot_path,
                    os.O_WRONLY
                    | os.O_CREAT
                    | os.O_EXCL
                    | os.O_NOFOLLOW
                    | os.O_CLOEXEC,
                    0o600,
                )
                with os.fdopen(descriptor, "wb") as snapshot:
                    copy_source(source, snapshot)
            with open_regular(snapshot_path) as snapshot:
                info = validate_image(
                    snapshot, max_pixels=MAX_INFERENCE_IMAGE_PIXELS
                )
        except Exception as error:
            raise _PreflightBlocked("request_image_unavailable") from error
        observed = {
            "sha256": info.sha256,
            "size_bytes": info.file_size,
            "media_type": info.media_type,
            "image_format": info.image_format,
            "width": info.width,
            "height": info.height,
        }
        if any(image.get(key) != value for key, value in observed.items()):
            raise _PreflightBlocked("request_image_changed")
        return snapshot_path

    def _candidate_matches_configuration(
        self, declaration: CandidateDeclaration, kind: InferenceKind
    ) -> bool:
        configuration = self._configuration_for(kind)
        if configuration is None:
            return False
        engine = declaration.engine
        # The declaration uses the upstream release tag; runtime evidence pins
        # the patched source and binary.
        if engine.id != "llama.cpp":
            return False
        try:
            executable = engine.executable.resolved_path(declaration.root_index)
            executable_size, executable_digest = _hash_regular_file(executable)
        except (OSError, ValueError):
            return False
        if (
            executable != configuration.executable_path
            or executable_size != engine.executable.size_bytes
            or executable_digest != engine.executable.sha256
        ):
            return False
        for component in (
            configuration.model_component,
            configuration.projector_component,
        ):
            # Candidate declarations call the vision encoder "projector".
            candidate_role = (
                "projector" if component.role == "vision_encoder" else component.role
            )
            matches = [
                item for item in declaration.components if item.role == candidate_role
            ]
            if len(matches) != 1:
                return False
            declared = matches[0].artifact
            try:
                path = declared.resolved_path(declaration.root_index)
                size, digest = _hash_regular_file(path)
            except (OSError, ValueError):
                return False
            if (
                path != component.path
                or digest != component.sha256
                or digest != declared.sha256
                or size != declared.size_bytes
            ):
                return False
        return True

    def _verified_candidate(self, kind: InferenceKind) -> CandidateDeclaration:
        """Return the independently trusted candidate bound to this runtime."""
        candidate_path, trusted_evidence = self._candidate_inputs_for(kind)
        if candidate_path is None:
            raise _PreflightBlocked("candidate_missing")
        try:
            declaration = parse_candidate(candidate_path)
            report = verify_candidate(
                candidate_path,
                trusted_evidence=trusted_evidence,
                selected_backend_kind=LLAMA_CPP_BACKEND_KIND,
            )
        except Exception as error:
            raise _PreflightBlocked("candidate_verification_failed") from error
        evidence = report.get("evidence") if isinstance(report, Mapping) else None
        if (
            not isinstance(report, Mapping)
            or report.get("status") != "ready"
            or not isinstance(evidence, Mapping)
            or evidence.get("independent_evidence_authority") != "ready"
        ):
            raise _PreflightBlocked("candidate_not_ready")
        if not self._candidate_matches_configuration(declaration, kind):
            raise _PreflightBlocked("candidate_runtime_binding_mismatch")
        return declaration

    def _invoke_and_finalize(
        self,
        claim: InferenceExecutionClaim,
        prepared: _PreparedRequest,
        deadline: datetime,
        kind: InferenceKind,
        *,
        calibration: bool = False,
    ) -> _AttemptResult:
        """Supervise one invocation and return only its persisted outcome."""
        authority = _InferenceExecutionAuthority(self._store, claim)
        stop_reason: list[str | None] = [None]

        def stop_requested() -> bool:
            if _utc_now() >= deadline:
                stop_reason[0] = "timeout"
                return True
            if not authority.verify_current():
                try:
                    current = self._store.get_inference_provenance(claim.job_id)
                    stop_reason[0] = (
                        "cancelled" if current.get("status") == "canceled" else "authority_lost"
                    )
                except Exception:
                    stop_reason[0] = "authority_lost"
                return True
            return False

        def authority_stop() -> StopReason | None:
            if _utc_now() >= deadline:
                stop_reason[0] = "timeout"
                return "deadline"
            if authority.verify_current():
                return None
            try:
                current = self._store.get_inference_provenance(claim.job_id)
                if current.get("status") == "canceled":
                    stop_reason[0] = "cancelled"
                    return "canceled"
            except Exception:
                pass
            stop_reason[0] = "authority_lost"
            return "authority_lost"

        metal_attempt: MetalAttempt | None = None
        if prepared.invocation.runtime_config.metal_device is not None:
            metal_attempt = MetalAttempt(authority_stop)

            def metal_stop_reason() -> StopReason | None:
                assert metal_attempt is not None
                reason = metal_attempt.stop_reason()
                if reason == "canceled":
                    stop_reason[0] = "cancelled"
                elif reason == "deadline":
                    stop_reason[0] = "timeout"
                elif reason is not None:
                    stop_reason[0] = reason
                return reason

            pool = _mac_unified_memory_pool(prepared.admission.profile)
            if pool is None:
                stop_reason[0] = "authority_lost"
                error: Exception | None = BackendPreparationError(
                    "admission_mismatch", "Mac unified-memory evidence is unavailable"
                )
                supervisor = ProcessSupervisor(
                    authority,
                    expected_argv=prepared.invocation.argv,
                    expected_environment=prepared.invocation.environment,
                    stop_reason_requested=metal_stop_reason,
                    on_settled=metal_attempt.close,
                    darwin_process_footprint=DarwinProcessFootprint(),
                )
            else:
                supervisor = ProcessSupervisor(
                    authority,
                    expected_argv=prepared.invocation.argv,
                    expected_environment=prepared.invocation.environment,
                    stop_reason_requested=metal_stop_reason,
                    on_settled=metal_attempt.close,
                    darwin_process_footprint=DarwinProcessFootprint(),
                )
                error = None
        else:
            supervisor = ProcessSupervisor(
                authority,
                expected_argv=prepared.invocation.argv,
                expected_environment=prepared.invocation.environment,
                stop_requested=stop_requested,
            )
            error = None
        outcome: LlamaCppOutcome | None = None
        try:
            if error is None:
                if metal_attempt is not None:
                    metal_attempt.start(expected_memory_bytes=pool.total_bytes)
                if calibration:
                    outcome = execute_invocation(
                        prepared.invocation,
                        supervisor,
                        qualification=prepared.qualification,
                        calibration=True,
                    )
                else:
                    outcome = execute_invocation(
                        prepared.invocation,
                        supervisor,
                        qualification=prepared.qualification,
                    )
        except Exception as caught:
            error = caught
            if isinstance(caught, BackendPreparationError):
                if caught.code == "deadline":
                    stop_reason[0] = "timeout"
                elif caught.code == "canceled":
                    stop_reason[0] = "cancelled"
                elif caught.code in {
                    "authority_lost",
                    "resource_pressure",
                    "pressure_unavailable",
                }:
                    stop_reason[0] = caught.code
        finally:
            if metal_attempt is not None:
                metal_attempt.close()
        if outcome is not None:
            response = outcome.response
            observed_stop = outcome.observation.stop_reason
            if stop_reason[0] is None and observed_stop is not None:
                stop_reason[0] = (
                    "cancelled" if observed_stop == "canceled" else
                    "timeout" if observed_stop == "deadline" else observed_stop
                )
            if stop_reason[0] == "timeout":
                response = ResponseResult(ResponseCategory.TIMEOUT)
            elif stop_reason[0] == "cancelled":
                response = ResponseResult(ResponseCategory.CANCELLED)
            elif stop_reason[0] is not None:
                response = ResponseResult(ResponseCategory.RUNTIME_FAILURE)
            capture = outcome.capture_record
            response_bytes = capture["response_bytes"]
            response_size = capture["response_size"]
            response_sha256 = capture["response_sha256"]
            observation = outcome.observation
            termination_proven = self._store.attempt_termination_proven(
                claim.job_id, claim.attempt_id
            )
            prelaunch_refusal = False
        else:
            response = ResponseResult(
                ResponseCategory.TIMEOUT
                if stop_reason[0] == "timeout"
                else ResponseCategory.CANCELLED
                if stop_reason[0] == "cancelled"
                else ResponseCategory.RUNTIME_FAILURE
            )
            response_bytes = b""
            response_size = 0
            response_sha256 = _EMPTY_SHA256
            observation = None
            prelaunch_refusal = not supervisor.process_started
            termination_proven = (
                True
                if prelaunch_refusal
                else self._store.attempt_termination_proven(
                    claim.job_id, claim.attempt_id
                )
            )

        inference_outcome = self._outcome_name(response.category)
        calibration_evidence: dict[str, object] | None = None
        calibration_evidence_failure_stage: str | None = None
        calibration_response_category_before_evidence: str | None = None
        # Calibration evidence is built only from a validated successful response.
        if calibration and outcome is not None and inference_outcome == "succeeded":
            try:
                calibration_evidence = self._calibration_execution_evidence(
                    prepared, outcome, kind
                )
            except (
                RuntimeQualificationError,
                ValueError,
                TypeError,
                KeyError,
            ) as evidence_error:
                calibration_response_category_before_evidence = response.category.value
                calibration_evidence_failure_stage = (
                    evidence_error.evidence_stage
                    if isinstance(evidence_error, RuntimeQualificationError)
                    else "calibration_execution"
                )
                response = ResponseResult(ResponseCategory.RUNTIME_FAILURE)
                inference_outcome = "runtime_failure"
        if calibration and inference_outcome in {"succeeded", "refused"}:
            inference_outcome = "calibration_succeeded"
        result_json = (
            _canonical_json(response.value)
            if inference_outcome in {"succeeded", "refused"}
            else None
        )
        qualification_receipt: dict[str, str] | None = None
        if outcome is not None and isinstance(
            outcome.qualification, DispatchQualificationReceipt
        ):
            receipt = outcome.qualification
            qualification_receipt = {
                "attempt_id": claim.attempt_id,
                "configuration_sha256": hashlib.sha256(
                    _canonical_json(prepared.invocation.configuration).encode("utf-8")
                ).hexdigest(),
                "source_version": receipt.source_version,
                "build_id_sha256": hashlib.sha256(
                    receipt.build_id.encode("utf-8")
                ).hexdigest(),
                "executable_sha256": receipt.executable_sha256,
                "model_sha256": receipt.model_sha256,
                "projector_sha256": receipt.projector_sha256,
                "hardware_fingerprint_sha256": (
                    receipt.hardware_fingerprint_sha256
                ),
                "stream_evidence_sha256": receipt.stream_evidence_sha256,
                "build_evidence_sha256": receipt.build_evidence_sha256,
                "hardware_evidence_sha256": receipt.hardware_evidence_sha256,
                "resource_evidence_sha256": receipt.resource_evidence_sha256,
            }
        validation_json = _canonical_json(
            {
                "category": response.category.value,
                "kind": kind.value,
                "schema_sha256": response_contract(kind)["schema_sha256"],
                "repair_eligible": response.repair_eligible,
                "prelaunch_pressure_stop_reason": (
                    stop_reason[0]
                    if prelaunch_refusal
                    and stop_reason[0] in _PERSISTED_PRELAUNCH_PRESSURE_REASONS
                    else None
                ),
                "qualification_receipt": qualification_receipt,
                **(
                    {
                        "calibration_evidence_failure_stage": (
                            calibration_evidence_failure_stage
                        ),
                        "calibration_response_category_before_evidence": (
                            calibration_response_category_before_evidence
                        ),
                    }
                    if calibration_evidence_failure_stage is not None
                    else {}
                ),
                **(
                    {"calibration_evidence": calibration_evidence}
                    if calibration_evidence is not None
                    else {}
                ),
            }
        )
        if inference_outcome in {"succeeded", "refused"}:
            failure_class = None
        elif inference_outcome == "canceled":
            failure_class = "canceled"
        elif inference_outcome == "invalid_output":
            failure_class = "terminal"
        elif prelaunch_refusal:
            failure_class = "terminal"
        elif observation is not None and observation.signal is not None:
            failure_class = "crash"
        elif not termination_proven:
            failure_class = "ambiguous"
        else:
            failure_class = "terminal"
        try:
            finalized = self._store.finalize_inference_attempt(
                job_id=claim.job_id,
                attempt_id=claim.attempt_id,
                outcome=inference_outcome,
                completion_reason="unknown",
                response_bytes=b"" if calibration else response_bytes,
                response_size=response_size,
                response_sha256=response_sha256,
                validation_json=validation_json,
                result_json=result_json,
                timestamp=_timestamp(_utc_now()),
                attempt_owner_id=claim.owner_id,
                claim_epoch=claim.claim_epoch,
                termination_proven=termination_proven,
                failure_class=failure_class,
                prelaunch_refusal=prelaunch_refusal,
            )
        except Exception:
            return _AttemptResult(
                outcome="runtime_failure",
                category=ResponseCategory.RUNTIME_FAILURE,
                value=None,
                needs_attention=True,
            )
        if not finalized:
            return _AttemptResult(
                outcome="runtime_failure",
                category=ResponseCategory.RUNTIME_FAILURE,
                value=None,
                needs_attention=True,
            )
        try:
            provenance = self._store.get_inference_provenance(claim.job_id)
            attempts = provenance.get("attempts")
            persisted_attempt = next(
                (
                    item
                    for item in attempts
                    if isinstance(item, Mapping)
                    and item.get("attempt_id") == claim.attempt_id
                ),
                None,
            ) if isinstance(attempts, list) else None
            persisted_result = (
                persisted_attempt.get("result")
                if isinstance(persisted_attempt, Mapping)
                else None
            )
            validation = (
                persisted_result.get("validation")
                if isinstance(persisted_result, Mapping)
                else None
            )
            if (
                not isinstance(persisted_result, Mapping)
                or not isinstance(validation, Mapping)
                or not isinstance(persisted_result.get("outcome"), str)
            ):
                raise ValueError("finalized inference result is unavailable")
            persisted_outcome = str(persisted_result["outcome"])
            persisted_category = ResponseCategory(str(validation["category"]))
            persisted_value = (
                persisted_result.get("value")
                if persisted_outcome in {"succeeded", "refused"}
                else None
            )
            execution = provenance.get("execution")
            resource_state = (
                execution.get("resource_state")
                if isinstance(execution, Mapping)
                else "unknown"
            )
            needs_attention = bool(
                resource_state != "available"
                or provenance.get("status") == "ambiguous"
                or (
                    error is not None
                    and (not supervisor.process_started or not termination_proven)
                )
            )
            return _AttemptResult(
                outcome=persisted_outcome,
                category=persisted_category,
                value=persisted_value,
                needs_attention=needs_attention,
            )
        except Exception:
            return _AttemptResult(
                outcome="runtime_failure",
                category=ResponseCategory.RUNTIME_FAILURE,
                value=None,
                needs_attention=True,
            )

    @staticmethod
    def _outcome_name(category: ResponseCategory) -> str:
        if category is ResponseCategory.VALID_OUTPUT:
            return "succeeded"
        if category is ResponseCategory.REFUSAL:
            return "refused"
        if category is ResponseCategory.RESPONSE_CAPTURE_OVERFLOW:
            return "response_cap_exceeded"
        if category is ResponseCategory.RUNTIME_FAILURE:
            return "runtime_failure"
        if category is ResponseCategory.TIMEOUT:
            return "timeout"
        if category is ResponseCategory.CANCELLED:
            return "canceled"
        return "invalid_output"

    def _job_not_claimable(self, job_id: str) -> dict[str, object]:
        try:
            provenance = self._store.get_inference_provenance(job_id)
        except RecordNotFoundError:
            return {"job_id": job_id, "status": "not_found"}
        admission = provenance.get("admission")
        reason = (
            admission.get("reason")
            if isinstance(admission, Mapping)
            else "request_not_queued"
        )
        return {
            "job_id": job_id,
            "status": "preflight_blocked",
            "reason": str(reason),
        }
