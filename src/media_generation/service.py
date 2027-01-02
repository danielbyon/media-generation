"""Synchronous application service for durable local image generation."""

from __future__ import annotations

import fcntl
import hashlib
import json
import os
import sqlite3
import threading
import uuid
from collections.abc import Callable, Mapping
from contextlib import contextmanager
from dataclasses import dataclass, replace
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import BinaryIO, Iterator

from .adapters import (
    DeterministicCpuAdapter,
    GenerationAdapter,
    backend_execution_contract,
    trusted_containment_contract,
)
from .admission import (
    AdmissionProfile,
    WorkloadDemand,
    evaluate_admission,
    is_lightweight_cpu_adapter,
    parse_admission_profile,
    parse_workload_demand,
)
from .admission_store import (
    AdmissionEvidenceMismatchError,
    AdmissionInspection,
    PendingAdmission,
)
from .character_service import CharacterProfileService
from .domain import (
    GenerationArtifact,
    ImportedArtifact,
    ArtifactSource,
    GenerationJob,
    GenerationPlan,
    GenerationRequest,
    GenerationRequestRecord,
    Project,
    ReferenceImportResult,
    ResolvedReference,
    VerifiedImageSnapshot,
)
from .darwin import boot_identity
from .errors import (
    BatchOperationDiscardedError,
    AmbiguousBackendOutcome,
    BackendEvidenceError,
    BackendPreparationError,
    GenerationExecutionError,
    GenerationError,
    ArtifactIntegrityError,
    IdempotencyConflictError,
    InputValidationError,
    PublicationError,
    PublicationIncompleteError,
    PrivacyComplianceError,
    RecordNotFoundError,
    ReferenceImportConflictError,
    ResourceBusyError,
    RetryableGenerationError,
    ScenePromptReviewStaleError,
    ScenePreviewStaleError,
    UnsupportedCapabilityError,
)
from .privacy import (
    NATIVE_IMAGE_ADAPTER_ID,
    DEFAULT_PRIVACY_POLICY,
    PrivacyComplianceResult,
    PrivacyCompliancePolicy,
    PrivacyComplianceStatus,
    application_privacy_profile,
    application_privacy_policy,
    application_privacy_registration,
    comfyui_invocation_privacy_settings,
    comfyui_resolved_privacy_evidence,
    invocation_privacy_settings,
)
from .backend_provenance import (
    COMFYUI_PENDING_VERIFICATION_SCHEMA_VERSION,
    COMFYUI_RESOLVED_BACKEND_KIND,
    COMFYUI_RESOLVED_CLI_CONTRACT,
    COMFYUI_RESOLVED_INVOCATION_CONTRACT,
    COMFYUI_RESOLVED_RECORD_SCHEMA_VERSIONS,
    METAL_RESOLVED_RECORD_SCHEMA_VERSION,
    RECORD_SCHEMA_VERSION,
    RESOLVED_RECORD_SCHEMA_VERSION,
    environment_record,
)
from .engine import (
    METAL_CONTEXT_TOKENS,
    METAL_IMAGE_SIZE,
    METAL_MINIMUM_MEMORY_BYTES,
    StableDiffusionCppAdapter,
    validate_metal_inputs,
)
from .metal_attempt import MetalAttempt
from .store import (
    ExecutionClaim,
    InferenceExecutionClaim,
    QueuedExecution,
    SQLiteStore,
)
from .supervisor import (
    ExecutionEvidenceAuthority,
    LaunchFact,
    ProcessObservation,
    ProcessSupervisor,
    StopReason,
)
from .images import ImageInfo, open_approved_source, copy_source
from .publication import PublicationManager, Checkpoint
from .scene_service import SceneService
from .scenes import (
    METAL_SCENE_PROMPT_FORMATTER_VERSION,
    SceneConflictError,
    format_metal_scene_prompt,
    metal_scene_adapter_configuration_fingerprint,
    metal_scene_prompt_review_digest,
)

MAX_REFERENCE_IMAGE_BYTES = 32 * 1024 * 1024


class ExecutionClaimControl:
    """Coordinate one web worker claim with bounded application shutdown."""

    def __init__(self) -> None:
        self._condition = threading.Condition()
        self._stopping = threading.Event()
        self._claim_in_progress = threading.Event()
        self._active_claim: ExecutionClaim | InferenceExecutionClaim | None = None

    @property
    def is_stopping(self) -> bool:
        """Return whether shutdown has closed the worker to new claims."""
        return self._stopping.is_set()

    @property
    def has_unsettled_claim(self) -> bool:
        """Return whether claim creation or an owned attempt is still in flight."""
        return self._claim_in_progress.is_set() or self._active_claim is not None

    def request_stop(self) -> None:
        """Close the claim gate immediately without waiting for an in-flight claim."""
        self._stopping.set()

    def claim(
        self,
        create_claim: Callable[
            [], ExecutionClaim | InferenceExecutionClaim | None
        ],
    ) -> ExecutionClaim | InferenceExecutionClaim | None:
        """Make and record a claim under the same lock used by shutdown."""
        self._claim_in_progress.set()
        try:
            with self._condition:
                if self._stopping.is_set():
                    return None
                if self._active_claim is not None:
                    raise RuntimeError("web worker already owns an execution claim")
                claim = create_claim()
                if claim is not None:
                    self._active_claim = claim
                self._condition.notify_all()
                return claim
        finally:
            self._claim_in_progress.clear()
            with self._condition:
                self._condition.notify_all()

    def settled(self, claim: ExecutionClaim | InferenceExecutionClaim) -> None:
        """Clear only the exact claim whose work has returned to the worker."""
        identity = (claim.job_id, claim.attempt_id, claim.owner_id, claim.claim_epoch)
        with self._condition:
            active = self._active_claim
            if active is not None and identity == (
                active.job_id,
                active.attempt_id,
                active.owner_id,
                active.claim_epoch,
            ):
                self._active_claim = None
            self._condition.notify_all()

    def stop_claims(
        self, *, timeout: float
    ) -> tuple[bool, ExecutionClaim | InferenceExecutionClaim | None]:
        """Close claim admission and observe the owner within the time budget."""
        self.request_stop()
        if not self._condition.acquire(timeout=max(0.0, timeout)):
            return False, None
        try:
            return True, self._active_claim
        finally:
            self._condition.release()


@dataclass(frozen=True, slots=True)
class SubmissionResult:
    """Stable identities and current state returned from a submit operation."""

    request_id: str
    job_id: str
    status: str
    output_slot_id: str
    artifact_id: str | None
    resource_state: str = "available"
    resource_reason: str | None = None

    @property
    def attention_required(self) -> bool:
        """Whether successful publication left heavyweight capacity quarantined."""
        return self.resource_state == "quarantined"

    def to_dict(self) -> dict[str, object]:
        """Return a CLI-ready result without exposing storage implementation details."""
        return {
            "request_id": self.request_id,
            "job_id": self.job_id,
            "status": self.status,
            "output_slot_id": self.output_slot_id,
            "artifact_id": self.artifact_id,
            "resource_state": self.resource_state,
            "resource_reason": self.resource_reason,
        }


# Strict JSON validation must finish before privacy evaluation inspects caller
# data. This non-serializable marker lets the policy return its canonical,
# redacted configuration_not_json evidence without traversing a cyclic adapter
# configuration.
_NON_JSON_PRIVACY_CONFIGURATION: dict[str, object] = {"marker": object()}

_RESOLVED_EXECUTION_MISMATCH = "resolved_execution_mismatch"
_EXECUTABLE_HASH_CHUNK_BYTES = 1024 * 1024


def _resolved_execution_mismatch(detail: str) -> BackendPreparationError:
    """Return one fail-closed refusal for a substituted resolution."""
    return BackendPreparationError(_RESOLVED_EXECUTION_MISMATCH, detail)


def _require_selected_value(
    observed: object, selected: object, *, label: str
) -> None:
    """Require one resolved value to equal the admission selection."""
    if observed != selected:
        raise _resolved_execution_mismatch(
            f"resolved execution {label} does not match the selected candidate"
        )


def _require_selected_field(
    record: Mapping[str, object],
    selected: Mapping[str, object],
    name: str,
    *,
    label: str | None = None,
) -> None:
    """Compare one scalar field whose name is shared by both mappings."""
    _require_selected_value(
        record.get(name), selected.get(name), label=label or name
    )


def _sha256_regular_file(path: str) -> str:
    """Hash one executable the supervisor will start, in bounded chunks."""
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        while chunk := stream.read(_EXECUTABLE_HASH_CHUNK_BYTES):
            digest.update(chunk)
    return digest.hexdigest()


def _selected_components(
    configuration: Mapping[str, object], reference_roles: tuple[str, ...]
) -> list[dict[str, object]]:
    """Return the component rows the selected operation requires, in order."""
    operations = configuration.get("operations")
    if not isinstance(operations, Mapping):
        raise _resolved_execution_mismatch(
            "selected candidate has no operation contract"
        )
    operation_name = "edit" if "source" in reference_roles else "generate"
    operation = operations.get(operation_name)
    if not isinstance(operation, Mapping):
        raise _resolved_execution_mismatch(
            f"selected candidate does not declare the {operation_name} operation"
        )
    required_roles = operation.get("required_roles")
    if not isinstance(required_roles, list) or not all(
        isinstance(role, str) for role in required_roles
    ):
        raise _resolved_execution_mismatch(
            "selected candidate has an invalid required-role contract"
        )
    declared = configuration.get("components")
    if not isinstance(declared, list):
        raise _resolved_execution_mismatch("selected candidate has no components")
    by_role: dict[str, dict[str, object]] = {}
    for component in declared:
        if not isinstance(component, Mapping):
            raise _resolved_execution_mismatch(
                "selected candidate has an invalid component"
            )
        role = component.get("role")
        if not isinstance(role, str) or role in by_role:
            raise _resolved_execution_mismatch(
                "selected candidate has an ambiguous component role"
            )
        by_role[role] = dict(component)
    selected: list[dict[str, object]] = []
    for role in required_roles:
        component = by_role.get(role)
        if component is None:
            raise _resolved_execution_mismatch(
                f"selected candidate is missing required component role {role!r}"
            )
        selected.append(component)
    return selected


def _record_reference_roles(record: Mapping[str, object]) -> tuple[str, ...]:
    """Return the conditioning roles the resolved record describes."""
    conditioning = record.get("conditioning")
    if not isinstance(conditioning, list):
        raise _resolved_execution_mismatch(
            "resolved execution conditioning is missing"
        )
    roles: list[str] = []
    for entry in conditioning:
        if not isinstance(entry, Mapping):
            raise _resolved_execution_mismatch(
                "resolved execution conditioning is invalid"
            )
        role = entry.get("role")
        if not isinstance(role, str):
            raise _resolved_execution_mismatch(
                "resolved execution conditioning role is invalid"
            )
        roles.append(role)
    return tuple(roles)


class _StoreExecutionAuthority(ExecutionEvidenceAuthority):
    """Persist application-supervised facts for one claimed attempt."""

    def __init__(self, store: SQLiteStore, claim: ExecutionClaim) -> None:
        self._store = store
        self._claim = claim

    @property
    def attempt_id(self) -> str:
        return self._claim.attempt_id

    def verify_current(self) -> bool:
        """Return whether the bound claim still has execution authority."""
        return self._store.assert_attempt_authority(
            self._claim.job_id,
            self._claim.attempt_id,
            self._claim.owner_id,
            self._claim.claim_epoch,
        )

    def stop_reason(self) -> StopReason | None:
        """Distinguish an explicit cancellation from any other loss of authority."""
        if self.verify_current():
            return None
        attempt = self._store.current_attempt(self._claim.job_id)
        if attempt is not None and (
            attempt["attempt_id"] == self._claim.attempt_id
            and attempt["owner_id"] == self._claim.owner_id
            and attempt["claim_epoch"] == self._claim.claim_epoch
            and attempt["job_status"] == "canceled"
            and attempt["fence_epoch"] == self._claim.claim_epoch + 1
        ):
            return "canceled"
        return "authority_lost"

    def record_launch(self, fact: LaunchFact) -> None:
        """Record the launch fact only after a successful spawn."""
        if not isinstance(fact, LaunchFact):
            raise TypeError("launch fact must be a LaunchFact")
        self._store.mark_execution_launched(
            job_id=self._claim.job_id,
            attempt_id=self._claim.attempt_id,
            owner_id=self._claim.owner_id,
            claim_epoch=self._claim.claim_epoch,
            record=fact.to_mapping(),
            timestamp=_now(),
        )

    def record_observation(self, fact: ProcessObservation) -> None:
        """Record reaped direct-child facts for the current attempt."""
        if not isinstance(fact, ProcessObservation):
            raise TypeError("observation fact must be a ProcessObservation")
        self._store.mark_execution_observed(
            job_id=self._claim.job_id,
            attempt_id=self._claim.attempt_id,
            owner_id=self._claim.owner_id,
            claim_epoch=self._claim.claim_epoch,
            record=fact.to_mapping(),
            timestamp=_now(),
        )


class GenerationService:
    """Validate, persist, execute, and expose one local generation request.

    The service captures adapter configuration, evaluates it against an
    application-owned privacy profile, and persists redacted evidence with the
    queued job. Execution is synchronous in the submitting process; SQLite and
    artifact files remain available to later CLI processes.
    """

    def __init__(
        self,
        database_path: Path,
        output_directory: Path,
        adapter: GenerationAdapter | None = None,
        *,
        publication_checkpoint: Checkpoint | None = None,
        lease_seconds: float = 30.0,
        heartbeat_seconds: float = 5.0,
        privacy_policy: PrivacyCompliancePolicy | None = None,
        require_privacy_pass: bool = False,
        admission_profile: AdmissionProfile | None = None,
        web_owned: bool = False,
    ) -> None:
        self._web_owned = web_owned
        if lease_seconds <= 0 or heartbeat_seconds <= 0 or heartbeat_seconds >= lease_seconds:
            raise ValueError("heartbeat interval must be positive and shorter than the lease")
        self.adapter: GenerationAdapter = (
            adapter if adapter is not None else DeterministicCpuAdapter()
        )
        self._backend_execution_contract = backend_execution_contract(self.adapter)
        if self._backend_execution_contract is not None and (
            not callable(getattr(self.adapter, "resolve_execution", None))
            or not callable(getattr(self.adapter, "execute", None))
        ):
            raise ValueError(
                "backend execution adapter must declare resolve_execution and execute"
            )
        if not isinstance(require_privacy_pass, bool):
            raise ValueError("require_privacy_pass must be a boolean")
        if privacy_policy is not None and not isinstance(
            privacy_policy, PrivacyCompliancePolicy
        ):
            raise ValueError("privacy_policy must be a PrivacyCompliancePolicy")
        if admission_profile is not None and not isinstance(
            admission_profile, AdmissionProfile
        ):
            raise ValueError("admission_profile must be an AdmissionProfile")
        self._admission_profile = admission_profile
        if self._backend_execution_contract is not None:
            if privacy_policy is not None:
                raise ValueError(
                    "an explicit privacy policy cannot replace the "
                    "application-owned policy for a backend execution adapter"
                )
            self._privacy_policy = application_privacy_policy(self.adapter)
            self._require_privacy_pass = True
        else:
            self._privacy_policy = privacy_policy or DEFAULT_PRIVACY_POLICY
            self._require_privacy_pass = require_privacy_pass
        self._current_privacy_snapshot()
        self._store = SQLiteStore(database_path)
        self._scene_service = SceneService(self._store)
        self._project_reference_imports_blocked = threading.Event()
        # Pair reference-import admission with publication failures and recovery.
        self._project_reference_import_lock = threading.Lock()
        self.output_directory = output_directory.expanduser().resolve()
        self._lease = timedelta(seconds=lease_seconds)
        self._heartbeat_seconds = heartbeat_seconds
        self._publication = PublicationManager(self._store, self.output_directory, publication_checkpoint)

    @property
    def database_path(self) -> Path:
        """Return the resolved SQLite database used by this service."""
        return self._store.database_path

    @property
    def admission_profile(self) -> AdmissionProfile | None:
        """Return the validated capacity profile selected for new jobs."""
        return self._admission_profile

    @property
    def project_reference_imports_blocked(self) -> bool:
        """Return whether this process must wait for publication recovery."""
        return self._project_reference_imports_blocked.is_set()

    @property
    def execution_identity(self) -> dict[str, object]:
        """Return the exact current adapter, privacy, and output-root identity."""
        configuration, configuration_json, _, privacy_json = (
            self._current_privacy_snapshot()
        )
        return {
            "adapter_id": self.adapter.adapter_id,
            "adapter_configuration": configuration,
            "adapter_configuration_json": configuration_json,
            "privacy_compliance": json.loads(privacy_json),
            "output_directory": str(self.output_directory),
        }

    def enqueue(
        self,
        idempotency_key: str,
        request: GenerationRequest,
        *,
        max_attempts: int | None = None,
        workload_demand: WorkloadDemand | None = None,
    ) -> SubmissionResult:
        """Admit new work or reuse the existing persisted execution policy.

        ``None`` means the caller did not request a policy. New jobs default to
        one total attempt; reused jobs retain their original persisted budget.
        An explicitly supplied positive budget must match unfinished work.
        Succeeded reuse ignores it without changing the persisted policy.
        """
        queued = self._admit(
            idempotency_key,
            request,
            max_attempts=max_attempts,
            workload_demand=workload_demand,
        )
        return self._submission_for_job(queued.job_id)

    def enqueue_web_single(
        self, key: str, request: GenerationRequest, *, workload_demand: WorkloadDemand | None
    ) -> SubmissionResult:
        """Keep a single user operation separate from server-generated slot keys."""
        if not self._web_owned or _validate_idempotency_key(key).startswith("web-slot-"):
            raise IdempotencyConflictError("reserved operation identity")
        return self.enqueue(key, request, max_attempts=2, workload_demand=workload_demand)

    def enqueue_web_batch(
        self, project_id: str, key: str, items: list[dict],
        build_request: Callable[[dict], GenerationRequest], *,
        workload_demand: WorkloadDemand | None,
    ) -> dict:
        """Reconcile authored intent before consulting mutable Scene ancestry."""
        from .batch_execution import GenerationBatchService

        key = _validate_idempotency_key(key)
        if not self._web_owned or not items or len({
            (item["scene_id"], item["scene_revision_id"]) for item in items
        }) != len(items):
            raise InputValidationError("select distinct saved revisions")
        digest = hashlib.sha256(_canonical_json(items).encode()).hexdigest()
        batch_key = "web-selection:" + hashlib.sha256(
            _canonical_json([project_id, key]).encode()
        ).hexdigest()

        def accepted() -> dict | None:
            return self._store.web_batch(project_id, operation_key=key, intent_digest=digest)

        existing = accepted()
        if existing is not None:
            return existing
        if self._store.web_batch_operation_discarded(project_id, key):
            raise BatchOperationDiscardedError("pending batch operation was discarded")
        try:
            requests = []
            for ordinal, item in enumerate(items):
                request = replace(build_request(item), output_slot=f"card-{ordinal}")
                if any(value is not None for value in (
                    request.prompt_review_digest, request.scene_authored_intent_digest,
                    request.effective_scene_snapshot_json, request.scene_effective_prompt,
                    request.scene_prompt_formatter_version, request.scene_prompt_mode,
                    request.scene_prompt_adapter_id,
                    request.scene_prompt_adapter_configuration_fingerprint,
                )):
                    raise InputValidationError("batch input contains reviewed or accepted Scene metadata")
                binding = request.scene_revision_binding
                if binding is None or binding.project_id != project_id:
                    raise InputValidationError("invalid project binding")
                try:
                    resolved = self._resolve_scene_request(request)
                except SceneConflictError:
                    # If a matching batch was accepted during ancestry resolution, return its receipt.
                    existing = accepted()
                    if existing is None:
                        raise
                    return existing
                requests.append(resolved)
            demands = None if workload_demand is None else {
                request.output_slot: workload_demand for request in requests
            }
            with self._store.selection_transaction() as connection:
                existing = accepted()
                if existing is not None:
                    return existing
                batch_id, _ = GenerationBatchService(self)._prepare_resolved_web_selection(
                    batch_key, requests, workload_demands=demands, max_attempts=2,
                    web_identity=(project_id, key, digest),
                )
                for slot, request in zip(
                    self._store.get_generation_batch_slots(batch_id), requests, strict=True
                ):
                    # Store admission checks the pinned ancestry again under the writer.
                    job = self._admit_canonical_request(
                        str(slot["idempotency_key"]), request, max_attempts=2,
                        workload_demand=workload_demand,
                    )
                    if not job.created:
                        raise IdempotencyConflictError("slot already owned")
                    connection.execute(
                        """UPDATE generation_batch_slots
                           SET service_job_id=?, service_request_id=?, output_slot_id=?,
                               coordinator_state='accepted' WHERE slot_id=?""",
                        (job.job_id, job.request_id, job.output_slot_id, slot["slot_id"]),
                    )
        except (GenerationError, sqlite3.Error):
            existing = accepted()
            if existing is None:
                raise
            return existing
        result = accepted()
        if result is None:
            raise GenerationError("accepted selection cannot be reconciled")
        return result

    def web_batch(self, project_id: str, **identity) -> dict | None:
        return self._store.web_batch(project_id, **identity)

    def recover_web_batch_operation(
        self, project_id: str, operation_key: str
    ) -> tuple[str, dict | None]:
        """Read accepted intent or atomically fence an unaccepted web batch key."""
        if not self._web_owned:
            raise IdempotencyConflictError("reserved operation identity")
        key = _validate_idempotency_key(operation_key)
        return self._store.recover_web_batch_operation(project_id, key)

    def web_batches(self, project_id: str) -> list[dict]:
        return self._store.web_batches(project_id)

    def supports_targeted_cancellation(self) -> bool:
        """Only the isolated native worker and bundled CPU path support scoped stop."""
        return is_lightweight_cpu_adapter(self.adapter) or self._uses_metal()

    def web_job_controls(self, job_id: str) -> dict:
        return self._store.web_job_controls(job_id, self.supports_targeted_cancellation())

    def control_web_job(
        self, project_id: str, job_id: str, action: str, *,
        attempt_id: str | None, execution_status: str, priority: str | None = None,
    ) -> str:
        if not self._web_owned:
            raise GenerationError("web generation owner required")
        return self._store.control_web_job(
            project_id, job_id, action, attempt_id, execution_status, priority,
            self.supports_targeted_cancellation(), _now(),
        )

    def _current_privacy_snapshot(
        self,
    ) -> tuple[dict[str, object], str, PrivacyComplianceResult, str]:
        """Evaluate current adapter settings and reject an inadmissible state.

        Configuration values that cannot be represented as strict JSON are
        rejected with redacted privacy evidence before admission is persisted.
        """
        raw_adapter_configuration = self.adapter.configuration
        try:
            adapter_configuration_json = _canonical_json(raw_adapter_configuration)
            adapter_configuration = json.loads(adapter_configuration_json)
        except (TypeError, ValueError, RecursionError):
            privacy_compliance = self._privacy_policy.evaluate(
                self.adapter.adapter_id,
                _NON_JSON_PRIVACY_CONFIGURATION,
            )
            raise PrivacyComplianceError(privacy_compliance) from None
        if not isinstance(adapter_configuration, dict):
            privacy_compliance = self._privacy_policy.evaluate(
                self.adapter.adapter_id,
                raw_adapter_configuration,
            )
            raise PrivacyComplianceError(privacy_compliance) from None
        if self._backend_execution_contract is not None:
            application_privacy_profile(
                self.adapter.adapter_id, adapter_configuration
            )
        privacy_compliance = self._privacy_policy.evaluate(
            self.adapter.adapter_id,
            adapter_configuration,
        )
        if (
            privacy_compliance.status is PrivacyComplianceStatus.FAIL
            or (
                (
                    self._require_privacy_pass
                    or privacy_compliance.supports_configuration_compliance
                )
                and privacy_compliance.status is not PrivacyComplianceStatus.PASS
            )
        ):
            raise PrivacyComplianceError(privacy_compliance)
        return (
            adapter_configuration,
            adapter_configuration_json,
            privacy_compliance,
            _canonical_json(privacy_compliance.to_dict()),
        )

    def _admit(
        self,
        idempotency_key: str,
        request: GenerationRequest,
        *,
        max_attempts: int | None,
        workload_demand: WorkloadDemand | None = None,
    ) -> QueuedExecution:
        """Resolve new Scene intent and reconcile matching accepted operations."""
        key = _validate_idempotency_key(idempotency_key)
        if any(
            value is not None
            for value in (
                request.scene_authored_intent_digest,
                request.effective_scene_snapshot_json,
                request.scene_effective_prompt,
                request.scene_prompt_formatter_version,
                request.scene_prompt_mode,
                request.scene_prompt_adapter_id,
                request.scene_prompt_adapter_configuration_fingerprint,
            )
        ):
            raise InputValidationError(
                "accepted Scene metadata can only be loaded from a stored receipt"
            )
        binding = request.scene_revision_binding
        if binding is None:
            return self._admit_canonical_request(
                key,
                request,
                max_attempts=max_attempts,
                workload_demand=workload_demand,
            )

        try:
            replay = self.reconcile_scene_generation_operation(
                binding.project_id,
                key,
                request,
                max_attempts=max_attempts,
                workload_demand=workload_demand,
            )
            if replay is not None:
                return replay
        except (ScenePreviewStaleError, SceneConflictError):
            replay = self.reconcile_scene_generation_operation(
                binding.project_id,
                key,
                request,
                max_attempts=max_attempts,
                workload_demand=workload_demand,
            )
            if replay is not None:
                return replay
            raise

        privacy_snapshot = None
        review_prompt = request.prompt_review_digest is not None
        try:
            if review_prompt:
                if not self._supports_metal_scene_prompt_review():
                    raise ScenePromptReviewStaleError(
                        "the selected adapter no longer supports this reviewed Scene prompt"
                    )
                if request.scene_preview_digest is None:
                    raise InputValidationError(
                        "reviewed Scene admission requires the preview snapshot digest"
                    )
                privacy_snapshot = self._current_privacy_snapshot()
            resolved_request = (
                self._resolve_scene_request(
                    request,
                    privacy_snapshot=privacy_snapshot,
                    review_prompt=True,
                )
                if review_prompt
                else self._resolve_scene_request(request)
            )
            return self._admit_canonical_request(
                key,
                resolved_request,
                max_attempts=max_attempts,
                workload_demand=workload_demand,
                privacy_snapshot=privacy_snapshot,
            )
        except (GenerationError, SceneConflictError):
            replay = self.reconcile_scene_generation_operation(
                binding.project_id,
                key,
                request,
                max_attempts=max_attempts,
                workload_demand=workload_demand,
            )
            if replay is not None:
                return replay
            raise

    def preview_scene_generation(self, request: GenerationRequest) -> GenerationRequest:
        """Return a non-admitting Metal preview with its review digest."""
        if request.scene_revision_binding is None:
            raise InputValidationError("Scene prompt review requires a SceneRevision binding")
        if not self._supports_metal_scene_prompt_review():
            raise UnsupportedCapabilityError(
                "Metal prompt review is unavailable for the selected adapter"
            )
        privacy_snapshot = self._current_privacy_snapshot()
        resolved = self._resolve_scene_request(
            request,
            privacy_snapshot=privacy_snapshot,
            review_prompt=True,
        )
        try:
            self._verify_metal_inputs(
                resolved.effective_prompt,
                resolved.width,
                resolved.height,
                resolved.reference_ids,
                resolved.reference_roles
                or ("reference",) * len(resolved.reference_ids),
            )
        except BackendPreparationError as error:
            raise InputValidationError(str(error)) from error
        return resolved

    def _resolve_scene_request(
        self,
        request: GenerationRequest,
        *,
        privacy_snapshot: tuple[
            dict[str, object], str, PrivacyComplianceResult, str
        ] | None = None,
        review_prompt: bool = False,
    ) -> GenerationRequest:
        """Build a server-authoritative request from its selected Scene preview."""
        binding = request.scene_revision_binding
        if binding is None:
            return request
        try:
            snapshot, prompt = self._scene_service.preview(
                binding.project_id, binding.scene_id, binding.revision_id
            )
        except (UnicodeError, ValueError, TypeError) as error:
            raise InputValidationError(
                "saved Scene text could not be resolved safely"
            ) from error
        if (
            request.scene_preview_digest is not None
            and request.scene_preview_digest != snapshot.snapshot_digest
        ):
            stale_error = (
                ScenePromptReviewStaleError
                if review_prompt
                else ScenePreviewStaleError
            )
            raise stale_error("the selected Scene ancestry changed after its preview was produced")
        review_digest = None
        selected_prompt = None
        if review_prompt:
            if not self._supports_metal_scene_prompt_review():
                raise ScenePromptReviewStaleError(
                    "the selected adapter no longer supports this reviewed Scene prompt"
                )
            if privacy_snapshot is None:
                privacy_snapshot = self._current_privacy_snapshot()
            character_binding = snapshot.character_binding
            character_revision = self._store.get_character_revision(
                binding.project_id,
                character_binding.character_id,
                character_binding.revision_id,
            )
            selected_prompt = (
                request.prompt_override
                if request.prompt_override is not None
                else format_metal_scene_prompt(character_revision, snapshot)
            )
            review_digest = metal_scene_prompt_review_digest(
                snapshot,
                selected_prompt,
                adapter_id=self.adapter.adapter_id,
                adapter_configuration_json=privacy_snapshot[1],
                mode=(
                    "exact_override"
                    if request.prompt_override is not None
                    else "structured"
                ),
            )
            if (
                request.prompt_review_digest is not None
                and request.prompt_review_digest != review_digest
            ):
                raise ScenePromptReviewStaleError(
                    "the selected Metal prompt review no longer matches its binding"
                )
        authored_digest = request.authored_scene_intent_digest()
        snapshot_json = json.dumps(
            snapshot.to_dict(),
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        )
        resolved = replace(
            request,
            prompt=prompt,
            scene_preview_digest=(
                snapshot.snapshot_digest if review_prompt else request.scene_preview_digest
            ),
            scene_authored_intent_digest=authored_digest,
            effective_scene_snapshot_json=snapshot_json,
        )
        if not review_prompt:
            return resolved
        assert selected_prompt is not None and review_digest is not None
        return replace(
            resolved,
            prompt_review_digest=review_digest,
            scene_effective_prompt=selected_prompt,
            scene_prompt_formatter_version=METAL_SCENE_PROMPT_FORMATTER_VERSION,
            scene_prompt_mode=(
                "exact_override" if request.prompt_override is not None else "structured"
            ),
            scene_prompt_adapter_id=self.adapter.adapter_id,
            scene_prompt_adapter_configuration_fingerprint=(
                metal_scene_adapter_configuration_fingerprint(
                    privacy_snapshot[1]
                )
            ),
        )

    @staticmethod
    def _matching_scene_replay_request(
        submitted: GenerationRequest,
        stored: GenerationRequest,
    ) -> GenerationRequest:
        """Accept a receipt only for the same submitted preview and authored fields."""
        try:
            submitted_intent_digest = submitted.authored_scene_intent_digest()
            stored_intent_digest = stored.authored_scene_intent_digest()
        except InputValidationError as error:
            raise IdempotencyConflictError(
                "operation key receipt does not match the submitted Scene intent"
            ) from error
        if (
            stored.effective_scene_snapshot_json is None
            or stored.scene_authored_intent_digest is None
            or stored.scene_authored_intent_digest != stored_intent_digest
            or stored.scene_preview_digest != submitted.scene_preview_digest
            or stored.prompt_review_digest != submitted.prompt_review_digest
            or submitted_intent_digest != stored.scene_authored_intent_digest
        ):
            raise IdempotencyConflictError(
                "operation key receipt does not match the submitted Scene intent"
            )
        if stored.scene_prompt_mode is not None:
            try:
                stored_review_digest = metal_scene_prompt_review_digest(
                    stored.effective_scene_snapshot or {},
                    stored.scene_effective_prompt or "",
                    adapter_id=stored.scene_prompt_adapter_id or "",
                    adapter_configuration_fingerprint=(
                        stored.scene_prompt_adapter_configuration_fingerprint
                    ),
                    mode=stored.scene_prompt_mode,
                    formatter_version=stored.scene_prompt_formatter_version or "",
                )
            except (TypeError, ValueError):
                stored_review_digest = None
            if stored_review_digest != stored.prompt_review_digest:
                raise IdempotencyConflictError(
                    "stored operation review metadata does not match its receipt"
                )
        return stored

    def reconcile_scene_generation_operation(
        self,
        project_id: str,
        operation_key: str,
        request: GenerationRequest,
        *,
        max_attempts: int | None = None,
        workload_demand: WorkloadDemand | None = None,
    ) -> QueuedExecution | None:
        """Replay an accepted Scene request without resolving current ancestry."""
        key = _validate_idempotency_key(operation_key)
        if request.scene_revision_binding is None:
            return None
        receipt = self.get_scene_generation_operation(project_id, key)
        if receipt is None:
            return None
        request_record, job = receipt
        self._matching_scene_replay_request(request, request_record.request)
        if max_attempts is not None and (
            isinstance(max_attempts, bool)
            or not isinstance(max_attempts, int)
            or max_attempts < 1
        ):
            raise InputValidationError("max_attempts must be a positive integer")
        if (
            max_attempts is not None
            and (job.execution_status or job.status) != "succeeded"
            and max_attempts != job.max_attempts
        ):
            raise IdempotencyConflictError(
                "idempotency key already bound to different attempt budget"
            )
        return QueuedExecution(
            created=False,
            request_id=request_record.request_id,
            job_id=job.job_id,
            status=job.execution_status or job.status,
            output_slot_id=job.output_slot_id,
            max_attempts=job.max_attempts,
            references=(),
        )

    def reconcile_scene_generation_intent(
        self,
        project_id: str,
        scene_id: str,
        operation_key: str,
        *,
        scene_revision_id: str,
        preview_digest: str,
        prompt_review_digest: str | None,
        prompt_override: str | None,
        seed: int | None,
        width: int,
        height: int,
        output_slot: str = "primary",
        operation: str | None = "generate",
    ) -> tuple[GenerationRequestRecord, GenerationJob] | None:
        """Match a POST against its Project receipt before reading live revisions."""
        key = _validate_idempotency_key(operation_key)
        receipt = self.get_scene_generation_operation(project_id, key)
        if receipt is None:
            return None
        request_record, job = receipt
        stored = request_record.request
        binding = stored.scene_revision_binding
        if binding is None or binding.project_id != project_id or binding.scene_id != scene_id:
            raise IdempotencyConflictError(
                "operation key is already bound to a different Scene"
            )
        if (
            binding.revision_id != scene_revision_id
            or stored.scene_preview_digest != preview_digest
            or stored.prompt_review_digest != prompt_review_digest
        ):
            raise IdempotencyConflictError(
                "operation key is already bound to different frozen Scene intent"
            )
        normalized_stored_operation = (
            None if stored.operation in {None, "generate"} else stored.operation
        )
        normalized_submitted_operation = (
            None if operation in {None, "generate"} else operation
        )
        if (
            stored.prompt_override != prompt_override
            or stored.seed != seed
            or stored.width != width
            or stored.height != height
            or stored.output_slot != output_slot
            or normalized_stored_operation != normalized_submitted_operation
        ):
            raise IdempotencyConflictError(
                "operation key is already bound to different authored intent"
            )
        try:
            stored_intent_digest = stored.authored_scene_intent_digest()
        except InputValidationError as error:
            raise IdempotencyConflictError(
                "stored operation has malformed authored intent"
            ) from error
        if stored.scene_authored_intent_digest != stored_intent_digest:
            raise IdempotencyConflictError(
                "stored operation has malformed authored intent"
            )
        return request_record, job

    def _admit_canonical_request(
        self,
        idempotency_key: str,
        request: GenerationRequest,
        *,
        max_attempts: int | None,
        workload_demand: WorkloadDemand | None = None,
        privacy_snapshot: tuple[
            dict[str, object], str, PrivacyComplianceResult, str
        ] | None = None,
    ) -> QueuedExecution:
        """Atomically admit or reuse one request and report whether it is new."""
        if privacy_snapshot is None:
            privacy_snapshot = self._current_privacy_snapshot()
        _, adapter_configuration_json, _, privacy_compliance_json = privacy_snapshot
        requested_max_attempts = max_attempts
        if max_attempts is None:
            max_attempts = 1
        if max_attempts is not None and (
            isinstance(max_attempts, bool)
            or not isinstance(max_attempts, int)
            or max_attempts < 1
        ):
            raise InputValidationError("max_attempts must be a positive integer")
        key = _validate_idempotency_key(idempotency_key)
        self._validate_capabilities(request)
        request_digest = request.digest()
        resolved_seed = request.seed
        if resolved_seed is None:
            resolved_seed = int(request_digest[:8], 16)
        if workload_demand is not None and not isinstance(
            workload_demand, WorkloadDemand
        ):
            raise InputValidationError("workload_demand must be a WorkloadDemand")
        admission_missing = (
            self._admission_profile is None or workload_demand is None
        )
        if admission_missing and not is_lightweight_cpu_adapter(self.adapter):
            raise InputValidationError(
                "heavyweight execution requires explicit profile and demand evidence"
            )
        if admission_missing and (
            self._admission_profile is not None or workload_demand is not None
        ):
            raise InputValidationError(
                "admission profile and workload demand must be supplied together"
            )
        if self._uses_metal():
            try:
                self._verify_metal_inputs(
                    request.effective_prompt, request.width, request.height, request.reference_ids,
                    request.reference_roles or ("reference",) * len(request.reference_ids),
                )
                self._verify_metal_demand(self._admission_profile, workload_demand)
            except BackendPreparationError as error:
                raise InputValidationError(str(error)) from error
        before_insert = None
        if request.scene_prompt_mode is not None:
            def verify_review_binding() -> None:
                if (
                    not self._supports_metal_scene_prompt_review()
                    or self.adapter.adapter_id != request.scene_prompt_adapter_id
                ):
                    raise ScenePromptReviewStaleError(
                        "the selected adapter no longer matches this reviewed Scene prompt"
                    )
                try:
                    current_privacy_snapshot = self._current_privacy_snapshot()
                except PrivacyComplianceError as error:
                    raise ScenePromptReviewStaleError(
                        "the reviewed Scene adapter configuration is no longer admissible"
                    ) from error
                current_review_digest = metal_scene_prompt_review_digest(
                    request.effective_scene_snapshot or {},
                    request.scene_effective_prompt or "",
                    adapter_id=self.adapter.adapter_id,
                    adapter_configuration_json=current_privacy_snapshot[1],
                    mode=request.scene_prompt_mode or "",
                    formatter_version=request.scene_prompt_formatter_version or "",
                )
                if (
                    metal_scene_adapter_configuration_fingerprint(
                        current_privacy_snapshot[1]
                    )
                    != request.scene_prompt_adapter_configuration_fingerprint
                    or current_review_digest != request.prompt_review_digest
                ):
                    raise ScenePromptReviewStaleError(
                        "the selected Metal prompt review no longer matches its adapter configuration"
                    )

            before_insert = verify_review_binding
        decision = evaluate_admission(
            self._admission_profile,
            workload_demand,
            allow_not_required=is_lightweight_cpu_adapter(self.adapter),
        )
        pending_admission = PendingAdmission(
            profile=self._admission_profile,
            demand=workload_demand,
            decision=decision.status,
            reason=decision.reason,
            required_bytes=dict(decision.required_bytes),
            unknown_reasons=decision.unknown_reasons,
        )
        public_key = None
        if self._web_owned:
            public_key = key
            if not key.startswith("web-slot-"):
                project = request.scene_revision_binding.project_id if request.scene_revision_binding else ""
                key = "web-single-" + hashlib.sha256(
                    _canonical_json([project, key]).encode()
                ).hexdigest()
        elif key.startswith(("web-slot-", "web-single-")):
            raise InputValidationError("reserved web generation key")
        queued = self._store.create_queued_execution(
            web_owned=self._web_owned,
            web_operation_key=public_key,
            request=request,
            request_digest=request_digest,
            idempotency_key=key,
            request_id=_new_id("req"),
            job_id=_new_id("job"),
            output_slot_id=_new_id("slot"),
            resolved_seed=resolved_seed,
            adapter_id=self.adapter.adapter_id,
            adapter_configuration_json=adapter_configuration_json,
            privacy_compliance_json=privacy_compliance_json,
            effective_parameters_json=_canonical_json(
                {"width": request.width, "height": request.height}
            ),
            resolved_output_directory=str(self.output_directory),
            max_attempts=requested_max_attempts,
            containment_contract=trusted_containment_contract(self.adapter),
            timestamp=_now(),
            admission=pending_admission,
            allow_not_required=is_lightweight_cpu_adapter(self.adapter),
            before_insert=before_insert,
        )
        return queued

    def submit(
        self,
        idempotency_key: str,
        request: GenerationRequest,
        *,
        workload_demand: WorkloadDemand | None = None,
    ) -> SubmissionResult:
        """Admit work, then synchronously execute one matching local attempt.

        The web worker cannot claim jobs admitted by synchronous submission,
        so web-owned services must use the worker-backed enqueue path.

        Existing successful jobs remain directly inspectable and reusable. An
        occupied or quarantined heavyweight resource returns a specific error
        while leaving the newly admitted job queued for a later worker or
        submit call. A blocked or denied capacity decision returns the queued
        submission without creating an attempt; inspect it with
        ``inspect_admission``.
        A process-contained retryable failure remains durably queued for its
        next bounded attempt and raises ``GenerationExecutionError`` with the
        ``execution_retryable`` safe message.
        Safe CLI messages remain generic for ambiguous, retryable, and canceled
        executions. With a capacity profile, terminal failures use
        ``execution_failed``. The exact lightweight deterministic CPU path may
        retain a local diagnostic only when the adapter supplies a trusted
        containment contract. Incomplete publications also retain their
        diagnostic and recovery context.
        """
        if self._web_owned:
            raise IdempotencyConflictError(
                "web-owned services cannot submit synchronously"
            )
        queued = self._admit(
            idempotency_key,
            request,
            max_attempts=None,
            workload_demand=workload_demand,
        )
        admitted = self._submission_for_job(queued.job_id)
        if admitted.status in {"succeeded", "running"}:
            return admitted
        if not queued.created and admitted.status in {"failed", "ambiguous", "canceled"}:
            return admitted
        failures: list[Exception] = []
        report = self._run_jobs(
            limit=1, job_id=admitted.job_id, _failures=failures
        )
        if report["status"] == "resource_busy" or (
            report["status"] == "attention_required"
            and report.get("processed") == 0
        ):
            if not self._observe_same_job_resource(admitted.job_id):
                raise ResourceBusyError(admitted.job_id)
            return self._submission_for_job(admitted.job_id)
        submission = self._submission_for_job(admitted.job_id)
        if submission.status == "succeeded":
            return submission
        inspection = self.inspect_admission(admitted.job_id)
        admission = None if inspection is None else inspection.admission
        if admission is not None and admission.decision in {"blocked", "denied"}:
            return admitted
        cause = failures[-1] if failures else None
        job = self._store.get_job(admitted.job_id)
        message = str(cause) if cause is not None else (
            job.failure_message or f"job is {submission.status}"
        )
        admission_enabled = admission is not None and bool(admission.profile)
        if job.execution_status == "queued":
            error_type = GenerationExecutionError
            safe_message = "execution_retryable"
            if admission_enabled:
                message = job.failure_message or "execution_retryable"
        elif job.execution_status == "ambiguous":
            error_type = GenerationExecutionError
            safe_message = "execution_ambiguous"
        elif job.execution_status == "canceled":
            error_type = GenerationExecutionError
            safe_message = "execution_canceled"
        elif submission.status in {"queued", "running"}:
            error_type = PublicationIncompleteError
            safe_message = message
        else:
            error_type = GenerationExecutionError
            safe_message = (
                message
                if not admission_enabled
                and trusted_containment_contract(self.adapter) is not None
                else "execution_failed"
            )
        error = error_type(
            admitted.job_id,
            message,
            safe_message=safe_message,
        )
        if cause is not None:
            raise error from cause
        raise error

    def _observe_same_job_resource(self, job_id: str) -> bool:
        """Distinguish same-job reuse from another job's resource ownership.

        A concurrent synchronous submission can lose the filesystem lock after
        atomically reusing the first caller's queued job. The lock winner can
        claim that job a moment later, so observe only that bounded handoff. A
        resource already owned by this job is returned immediately; expiry and
        recovery never transfer ownership from an unknown external execution.
        """
        deadline = datetime.now(timezone.utc) + timedelta(seconds=1)
        while True:
            snapshot = self._store.get_provenance(job_id)
            if snapshot["status"] in {"succeeded", "failed", "ambiguous", "canceled"}:
                return True
            resource = self._store.resource_snapshot()
            owner = resource.get("job_id")
            if owner == job_id:
                return True
            if owner is not None or resource["state"] != "available":
                return False
            if datetime.now(timezone.utc) >= deadline:
                return False
            threading.Event().wait(0.01)

    def work(self, *, limit: int = 1) -> dict[str, object]:
        """Run one or more FIFO-compatible jobs in this local worker process."""
        if isinstance(limit, bool) or not isinstance(limit, int) or limit < 1:
            raise InputValidationError("worker limit must be a positive integer")
        return self._run_jobs(limit=limit, job_id=None)

    def work_web_queue(
        self,
        *,
        workload_demand: WorkloadDemand | None,
        claim_control: ExecutionClaimControl,
    ) -> dict[str, object]:
        """Run one queue item using the web profile and shutdown claim gate."""
        if not isinstance(claim_control, ExecutionClaimControl):
            raise TypeError("claim_control must be an ExecutionClaimControl")
        if self._admission_profile is None:
            if workload_demand is not None or not is_lightweight_cpu_adapter(self.adapter):
                raise InputValidationError(
                    "web queue requires the selected profile and workload demand"
                )
        elif not isinstance(workload_demand, WorkloadDemand):
            raise InputValidationError(
                "web queue requires the selected profile and workload demand"
            )
        return self._run_jobs(
            limit=1,
            job_id=None,
            _web_selection=True,
            _web_workload_demand=workload_demand,
            _claim_control=claim_control,
        )

    def web_dispatch_status(
        self, job_id: str, workload_demand: WorkloadDemand | None
    ) -> dict[str, object]:
        """Return the compatibility assessment used by web queue claims."""
        _, status = self.web_dispatch_snapshot(job_id, workload_demand)
        return status

    def web_dispatch_snapshot(
        self, job_id: str, workload_demand: WorkloadDemand | None
    ) -> tuple[str | None, dict[str, object]]:
        """Read current job status and queue compatibility together."""
        if self._admission_profile is None:
            if workload_demand is not None or not is_lightweight_cpu_adapter(self.adapter):
                return None, {
                    "dispatch_state": "attention_required",
                    "admission_decision": None,
                    "reason_code": "selected_admission_missing",
                    "reason": "Configure the selected admission profile and workload demand before dispatching.",
                    "actionable_reason": "Configure the selected admission profile and workload demand before dispatching.",
                    "operator_action_required": True,
                }
        elif not isinstance(workload_demand, WorkloadDemand):
            return None, {
                "dispatch_state": "attention_required",
                "admission_decision": None,
                "reason_code": "selected_demand_invalid",
                "reason": "Configure a valid workload demand before dispatching.",
                "actionable_reason": "Configure a valid workload demand before dispatching.",
                "operator_action_required": True,
            }
        try:
            _, configuration_json, _, privacy_json = self._current_privacy_snapshot()
            return self._store.web_claim_dispatch_status(
                job_id,
                selected_adapter_id=self.adapter.adapter_id,
                selected_adapter_configuration_json=configuration_json,
                selected_privacy_compliance_json=privacy_json,
                selected_output_directory=str(self.output_directory),
                selected_containment_contract=trusted_containment_contract(self.adapter),
                selected_profile_fingerprint=(
                    None
                    if self._admission_profile is None
                    else self._admission_profile.fingerprint
                ),
                selected_workload_demand_json=(
                    None if workload_demand is None else _canonical_json(workload_demand.to_dict())
                ),
                allow_not_required=is_lightweight_cpu_adapter(self.adapter),
            )
        except PrivacyComplianceError:
            return None, {
                "dispatch_state": "attention_required",
                "admission_decision": None,
                "reason_code": "selected_privacy_review_required",
                "reason": "The selected adapter privacy settings require operator review.",
                "actionable_reason": "Review the selected adapter configuration and compliance settings.",
                "operator_action_required": True,
            }
        except (AdmissionEvidenceMismatchError, ValueError, RuntimeError, sqlite3.Error):
            return None, {
                "dispatch_state": "attention_required",
                "admission_decision": None,
                "reason_code": "claim_evidence_unavailable",
                "reason": "Inspect the saved claim evidence and reconcile it before dispatching.",
                "actionable_reason": "Inspect the saved claim evidence and reconcile it before dispatching.",
                "operator_action_required": True,
            }

    def web_dispatch_state(
        self, job_id: str, workload_demand: WorkloadDemand | None
    ) -> str:
        """Return the derived dispatch state for existing status consumers."""
        status = self.web_dispatch_status(job_id, workload_demand)
        if (
            status.get("reason_code") == "job_not_found"
            and self._admission_profile is None
            and workload_demand is None
            and is_lightweight_cpu_adapter(self.adapter)
        ):
            return "waiting"
        return str(status["dispatch_state"])

    def cancel(self, job_id: str) -> dict[str, object]:
        """Fence queued or active work and report whether it can continue."""
        outcome = self._store.cancel_execution(job_id, _now())
        return {"job_id": job_id, "outcome": outcome}

    def cancel_claim(self, claim: ExecutionClaim) -> dict[str, object]:
        """Cancel only the exact attempt currently owned by the web worker."""
        if not isinstance(claim, ExecutionClaim):
            raise TypeError("claim must be an ExecutionClaim")
        outcome = self._store.cancel_execution(
            claim.job_id,
            _now(),
            expected_attempt_id=claim.attempt_id,
            expected_owner_id=claim.owner_id,
            expected_claim_epoch=claim.claim_epoch,
        )
        return {"job_id": claim.job_id, "outcome": outcome}

    def retry(self, job_id: str) -> SubmissionResult:
        """Acknowledge or requeue only a bounded, already-authorized retry."""
        if not self._store.retry_execution(job_id, _now()):
            raise GenerationError("job is not eligible for retry")
        return self._submission_for_job(job_id)

    def recover(
        self,
        *,
        after_host_restart: bool = False,
        expected_workload_kind: str | None = None,
    ) -> dict[str, object]:
        """Reconcile a crashed journal or classify an interrupted invocation."""
        with self._resource_lock() as locked:
            if not locked:
                return {"status": "resource_busy"}
            resource = self._store.resource_snapshot()
            state = str(resource["state"])
            if state != "available":
                workload_kind = self._store.claimed_workload_kind(resource)
                if workload_kind != "generation" or (
                    expected_workload_kind is not None
                    and expected_workload_kind != workload_kind
                ):
                    return {
                        "status": "resource_identity_changed",
                        "resource_state": state,
                    }
            if after_host_restart:
                if state == "available":
                    return {**self._resource_result("complete"), "restart_recovery": "no_held_attempt"}
                return self._recover_metal_restart(resource)
            if state == "quarantined":
                return self._resource_result("attention_required")
            if state == "available":
                report = self.reconcile()
                result = self._resource_result(
                    "attention_required"
                    if report.get("status") == "attention_required"
                    else "complete"
                )
                result["publications"] = report
                return result
            job_id = resource.get("job_id")
            attempt_id = resource.get("attempt_id")
            if not isinstance(job_id, str) or not isinstance(attempt_id, str):
                return self._resource_result("attention_required")
            return self._recover_attempt(job_id, attempt_id)

    def _recover_metal_restart(self, resource: Mapping[str, object]) -> dict[str, object]:
        """Release a held Metal attempt using current native restart evidence."""
        job_id, attempt_id, owner_id = (
            resource.get("job_id"), resource.get("attempt_id"), resource.get("owner_id")
        )
        if not isinstance(job_id, str) or not isinstance(attempt_id, str) or not isinstance(owner_id, str):
            return self._resource_result("attention_required")
        attempt = self._store.current_attempt(job_id)
        if (
            not self._job_uses_metal(job_id)
            or attempt is None
            or attempt["attempt_id"] != attempt_id
            or attempt["owner_id"] != owner_id
        ):
            return self._resource_result("attention_required")
        backend = self._store.get_backend_execution(job_id, attempt_id)
        resolved = backend.get("resolved") if backend else None
        if resource["state"] == "claimed":
            if resource.get("claim_epoch") != attempt["claim_epoch"]:
                return self._resource_result("attention_required")
        try:
            host, boot = boot_identity()
        except (OSError, ValueError):
            return {
                **self._resource_result("attention_required"),
                "restart_recovery": "host_identity_unavailable",
            }
        runtime = resolved.get("runtime") if isinstance(resolved, dict) else None
        if (
            not isinstance(resolved, dict)
            or resolved.get("schema_version") != METAL_RESOLVED_RECORD_SCHEMA_VERSION
            or not isinstance(runtime, dict)
            or runtime["host_sha256"] != host
            or runtime["boot_session_sha256"] == boot
        ):
            return {
                **self._resource_result("attention_required"),
                "restart_recovery": "restart_or_claim_unverified",
            }
        if resource["state"] == "claimed" and self._store.attempt_termination_proven(job_id, attempt_id):
            observed = backend["observed"]
            if isinstance(observed, dict) and observed["stop_reason"] is None and observed["exit_code"] == 0:
                for record in self._store.publications(str(self.output_directory)):
                    if record["state"] == "ready" and record["attempt_id"] == attempt_id:
                        publication_id = str(record["publication_id"])
                        if self._store.publication_authority_current(publication_id):
                            try:
                                self._publication.reconcile_metal_ready(publication_id)
                            except (GenerationError, OSError):
                                return self._resource_result("attention_required")
                            return self._resource_result("recovered")
        evidence = self._store.prepare_metal_restart_recovery(
            job_id=job_id, attempt_id=attempt_id, owner_id=owner_id,
            claim_epoch=int(attempt["claim_epoch"]), fence_epoch=int(attempt["fence_epoch"]),
            host_sha256=host, boot_session_sha256=boot, timestamp=_now(),
        )
        if evidence is None:
            return {
                **self._resource_result("attention_required"),
                "restart_recovery": "restart_or_claim_unverified",
            }
        try:
            cleanup = self._publication.cleanup_metal_restart_recovery(evidence=evidence)
        except (GenerationError, OSError):
            return {
                **self._resource_result("attention_required"),
                "restart_recovery": "publication_cleanup_unverified",
            }
        released = self._store.release_metal_restart_recovery(evidence=evidence, cleanup=cleanup, timestamp=_now())
        return {
            **self._resource_result("recovered" if released else "attention_required"),
            "restart_recovery": "verified_host_restart" if released else "release_unverified",
        }

    def _resource_result(self, outcome: str) -> dict[str, object]:
        """Return a recovery outcome whose clean status requires released capacity."""
        resource = self._store.resource_snapshot()
        state = str(resource["state"])
        reason = resource.get("reason")
        return {
            "status": "attention_required" if state != "available" else outcome,
            "resource_state": state,
            "resource_reason": None if reason is None else str(reason),
        }

    def _recover_attempt(self, job_id: str, attempt_id: str) -> dict[str, object]:
        attempt = self._store.current_attempt(job_id)
        if attempt is None or attempt["attempt_id"] != attempt_id:
            return self._resource_result("complete")
        metal = self._job_uses_metal(job_id)
        backend = self._store.get_backend_execution(job_id, attempt_id) if metal else None
        publication = next(
            (
                record
                for record in self._store.publications(str(self.output_directory))
                if record.get("job_id") == job_id
                and record.get("attempt_id") == attempt_id
            ),
            None,
        )
        publication_was_fenced = False
        if publication is not None and publication["state"] == "ready":
            publication_id = str(publication["publication_id"])
            if self._store.publication_authority_current(publication_id):
                self.reconcile()
                snapshot = self._store.get_provenance(job_id)
                if snapshot["status"] == "succeeded":
                    return self._resource_result("recovered")
                return self._resource_result("attention_required")
            self._store.revoke_ready_publication(
                publication_id,
                "attempt ownership or cancellation fenced ready publication",
            )
            publication_was_fenced = True
        elif publication is not None and publication["state"] == "allocated":
            self._store.abandon_publication(
                str(publication["publication_id"]),
                "interrupted before validation",
            )

        attempt = self._store.current_attempt(job_id)
        if attempt is None or attempt["attempt_id"] != attempt_id:
            return self._resource_result("complete")
        owner_id = None if attempt["owner_id"] is None else str(attempt["owner_id"])
        epoch = int(attempt["claim_epoch"])
        contained = self._store.attempt_termination_proven(job_id, attempt_id)
        prelaunch = metal and backend is None and publication is None
        observed = backend.get("observed") if backend is not None else None
        stop_reason = observed.get("stop_reason") if metal and isinstance(observed, dict) else None
        timestamp = _now()
        if attempt["job_status"] == "canceled":
            finalized = self._store.fail_execution(
                job_id,
                attempt_id,
                stop_reason or "adapter invocation ended after cancellation",
                timestamp,
                attempt_owner_id=owner_id,
                claim_epoch=epoch,
                failure_class="canceled",
                termination_proven=contained or prelaunch,
                prelaunch_refusal=prelaunch,
                _revoked_publication_id=str(publication["publication_id"]) if publication_was_fenced else None,
            )
            if not finalized:
                return self._resource_result("attention_required")
            return self._resource_result("canceled")
        if publication_was_fenced:
            finalized = self._store.fail_execution(
                job_id,
                attempt_id,
                (
                    stop_reason or "ready publication was revoked after attempt authority was fenced"
                    if contained
                    else "fenced attempt has no trusted process-termination proof"
                ),
                timestamp,
                attempt_owner_id=owner_id,
                claim_epoch=epoch,
                failure_class="terminal" if contained else "ambiguous",
                termination_proven=contained,
                _revoked_publication_id=str(publication["publication_id"]),
            )
            if not finalized:
                return self._resource_result("attention_required")
            return self._resource_result("attention_required")
        if contained or prelaunch:
            finalized = self._store.fail_execution(
                job_id,
                attempt_id,
                stop_reason or (
                    "worker ended before invocation resolution" if prelaunch
                    else "worker process ended after adapter termination evidence was validated"
                ),
                timestamp,
                attempt_owner_id=owner_id,
                claim_epoch=epoch,
                failure_class="terminal" if metal else "crash",
                termination_proven=True,
                prelaunch_refusal=prelaunch,
            )
            if not finalized:
                return self._resource_result("attention_required")
            return self._resource_result("complete")
        self._store.fail_execution(
            job_id,
            attempt_id,
            "worker process ended without trusted containment contract",
            timestamp,
            attempt_owner_id=owner_id,
            claim_epoch=epoch,
            failure_class="ambiguous",
            termination_proven=False,
        )
        return self._resource_result("attention_required")

    def _job_uses_metal(self, job_id: str) -> bool:
        try:
            job = self._store.get_job(job_id)
        except RecordNotFoundError:
            return False
        return job.adapter_id == NATIVE_IMAGE_ADAPTER_ID and "metal_envelope" in job.adapter_configuration

    def _run_jobs(
        self,
        *,
        limit: int,
        job_id: str | None,
        _failures: list[Exception] | None = None,
        _web_workload_demand: WorkloadDemand | None = None,
        _web_selection: bool = False,
        _claim_control: ExecutionClaimControl | None = None,
    ) -> dict[str, object]:
        with self._resource_lock() as locked:
            if not locked:
                return {"status": "resource_busy", "processed": 0}
            processed = 0
            outcomes: list[dict[str, object]] = []
            processed_claims: set[tuple[str, str, str]] = set()
            for _ in range(limit):
                resource = self._store.resource_snapshot()
                if resource["state"] != "available":
                    state = str(resource["state"])
                    return {
                        "status": (
                            "attention_required"
                            if state == "quarantined"
                            else "resource_busy"
                        ),
                        "processed": processed,
                        "outcomes": outcomes,
                        "resource_state": state,
                        "resource_reason": resource.get("reason"),
                    }
                (
                    _,
                    adapter_configuration_json,
                    privacy_compliance,
                    privacy_compliance_json,
                ) = self._current_privacy_snapshot()
                timestamp = _now()
                claim_arguments: dict[str, object] = {
                    "attempt_id": _new_id("att"),
                    "owner_id": _new_id("worker"),
                    "adapter_id": self.adapter.adapter_id,
                    "adapter_configuration_json": adapter_configuration_json,
                    "privacy_compliance_json": privacy_compliance_json,
                    "resolved_output_directory": str(self.output_directory),
                    "process_contained": trusted_containment_contract(self.adapter) is not None,
                    "containment_contract": trusted_containment_contract(self.adapter),
                    "timestamp": timestamp,
                    "lease_expires_at": _lease_deadline(self._lease),
                    "job_id": job_id,
                    "allow_not_required": is_lightweight_cpu_adapter(self.adapter),
                }
                if _web_selection:
                    claim_arguments["web_selection"] = True
                if _web_workload_demand is not None:
                    if self._admission_profile is None:
                        raise InputValidationError(
                            "web claim selection requires an admission profile"
                        )
                    claim_arguments.update(
                        selected_profile_fingerprint=self._admission_profile.fingerprint,
                        selected_workload_demand_json=_canonical_json(
                            _web_workload_demand.to_dict()
                        ),
                    )

                def create_claim() -> ExecutionClaim | None:
                    return self._store.claim_next_execution(**claim_arguments)

                claim = (
                    _claim_control.claim(create_claim)
                    if _claim_control is not None
                    else create_claim()
                )
                if claim is None:
                    break
                processed += 1
                processed_claims.add(
                    (claim.job_id, claim.attempt_id, claim.owner_id)
                )
                try:
                    if _claim_control is not None and _claim_control.is_stopping:
                        self.cancel_claim(claim)
                    failure = self._execute_claim(claim)
                    if failure is not None and _failures is not None:
                        _failures.append(failure)
                    # Snapshot each claim before another retry can replace the
                    # current job state. A later success must not erase a failed
                    # attempt from the worker's observable batch outcome.
                    snapshot = self._store.get_provenance(claim.job_id)
                    attempt = next(
                        item for item in snapshot["attempts"]
                        if item["attempt_id"] == claim.attempt_id
                    )
                    resource = self._store.resource_snapshot()
                    outcome = {
                        "job_id": claim.job_id,
                        "attempt_id": claim.attempt_id,
                        "status": attempt["status"],
                        "execution_status": snapshot["status"],
                        "failure_class": attempt["failure_class"],
                        "termination_proven": attempt["termination_proven"],
                    }
                    if (
                        resource.get("job_id") == claim.job_id
                        and resource.get("attempt_id") == claim.attempt_id
                        and resource.get("owner_id") == claim.owner_id
                    ):
                        outcome["resource_state"] = resource["state"]
                        outcome["resource_reason"] = resource["reason"]
                    outcomes.append(outcome)
                finally:
                    if _claim_control is not None:
                        _claim_control.settled(claim)
            if processed == 0:
                return {"status": "idle", "processed": 0}
            resource = self._store.resource_snapshot()
            state = str(resource["state"])
            reason = resource.get("reason")
            if state == "available":
                return {
                    "status": "complete",
                    "processed": processed,
                    "outcomes": outcomes,
                }
            if state == "quarantined" or (
                resource.get("job_id"),
                resource.get("attempt_id"),
                resource.get("owner_id"),
            ) in processed_claims:
                return {
                    "status": "attention_required",
                    "processed": processed,
                    "outcomes": outcomes,
                    "resource_state": state,
                    "resource_reason": (
                        reason
                        if reason is not None
                        else "processed execution claim remains unreleased"
                    ),
                }
            return {
                "status": "resource_busy",
                "processed": processed,
                "outcomes": outcomes,
                "resource_state": state,
                "resource_reason": reason,
            }

    def _execute_claim(self, claim: ExecutionClaim) -> Exception | None:
        stop_heartbeat = threading.Event()

        def heartbeat() -> None:
            while not stop_heartbeat.wait(self._heartbeat_seconds):
                renewed = self._store.renew_attempt(
                    claim.job_id,
                    claim.attempt_id,
                    claim.owner_id,
                    claim.claim_epoch,
                    _now(),
                    _lease_deadline(self._lease),
                )
                if not renewed:
                    return

        heartbeat_thread = threading.Thread(
            target=heartbeat,
            name=f"generation-heartbeat-{claim.attempt_id}",
            daemon=True,
        )
        heartbeat_thread.start()
        metadata = None
        adapter_dispatched = False
        execute_entered = False
        executed = False
        prepared_execution = None
        supervisor: ProcessSupervisor | None = None
        metal_attempt: MetalAttempt | None = None
        try:
            plan = GenerationPlan(
                job_id=claim.job_id,
                attempt_id=claim.attempt_id,
                resolved_prompt=claim.resolved_prompt,
                seed=claim.resolved_seed,
                width=claim.width,
                height=claim.height,
                references=claim.references,
                output_slot=claim.output_slot,
                output_slot_id=claim.output_slot_id,
            )
            self._validate_reference_artifacts(claim.references)
            metal_memory_bytes = self._verify_metal_claim(claim) if self._uses_metal() else None
            if self._backend_execution_contract is not None:
                prepared_execution = self.adapter.resolve_execution(plan)
                self._require_execution_privacy(prepared_execution, claim=claim)
                self._store.insert_resolved_execution(
                    job_id=claim.job_id,
                    attempt_id=claim.attempt_id,
                    owner_id=claim.owner_id,
                    claim_epoch=claim.claim_epoch,
                    record=prepared_execution.resolved_record,
                    timestamp=_now(),
                )
            generated_artifact_id = _new_id("art")

            def write_image(destination: Path, staged: BinaryIO) -> None:
                nonlocal metadata, adapter_dispatched, execute_entered, executed, supervisor, metal_attempt
                if prepared_execution is not None:
                    authority = _StoreExecutionAuthority(self._store, claim)
                    if metal_memory_bytes is not None:
                        self._validate_reference_artifacts(claim.references)
                        metal_attempt = MetalAttempt(authority.stop_reason)
                        metal_attempt.start(expected_memory_bytes=metal_memory_bytes)
                    supervisor = ProcessSupervisor(
                        authority,
                        expected_argv=prepared_execution.argv,
                        expected_environment=prepared_execution.environment,
                        stop_requested=(
                            lambda: not authority.verify_current()
                        ) if metal_attempt is None and claim.adapter_id == NATIVE_IMAGE_ADAPTER_ID else None,
                        stop_reason_requested=metal_attempt.stop_reason if metal_attempt else None,
                        on_settled=metal_attempt.close if metal_attempt else None,
                    )
                    execute_entered = True
                    metadata = self.adapter.execute(
                        plan,
                        staged,
                        supervisor=supervisor,
                    )
                    executed = True
                    if supervisor.stop_reason is not None:
                        raise GenerationError("stopped attempt cannot publish an image")
                    self._verify_execution_evidence(claim, prepared_execution)
                else:
                    adapter_dispatched = True
                    metadata = self.adapter.generate(plan, staged)

            def make_artifact(info: ImageInfo, destination: Path) -> GenerationArtifact:
                if metadata is None or (
                    metadata.width != claim.width
                    or metadata.height != claim.height
                    or info.width != claim.width
                    or info.height != claim.height
                    or metadata.image_format != info.image_format
                    or metadata.media_type != info.media_type
                ):
                    raise RuntimeError(
                        "adapter image metadata does not match decoded image and persisted plan"
                    )
                return GenerationArtifact(
                    job_id=claim.job_id,
                    attempt_id=claim.attempt_id,
                    output_slot_id=claim.output_slot_id,
                    artifact_id=generated_artifact_id,
                    path=str(destination),
                    media_type=info.media_type,
                    image_format=info.image_format,
                    width=info.width,
                    height=info.height,
                    file_size=info.file_size,
                    sha256=info.sha256,
                    created_at=_now(),
                )

            self._publication.publish(
                write_image,
                make_artifact,
                artifact_id=generated_artifact_id,
                job_id=claim.job_id,
                attempt_id=claim.attempt_id,
                sources=tuple(
                    ArtifactSource(reference.artifact_id, reference.role)
                    for reference in claim.references
                ),
                attempt_owner_id=claim.owner_id,
                claim_epoch=claim.claim_epoch,
            )
            return None
        except Exception as error:
            snapshot = self._store.get_provenance(claim.job_id)
            if snapshot["artifact"] is not None and snapshot["status"] == "succeeded":
                return None
            if snapshot["status"] == "canceled":
                prelaunch_refusal = (
                    not adapter_dispatched
                    and not executed
                    and (
                        not execute_entered
                        or (
                            supervisor is not None
                            and not supervisor.process_started
                        )
                    )
                )
                canceled_termination = (
                    self._store.attempt_termination_proven(
                        claim.job_id, claim.attempt_id
                    )
                    or prelaunch_refusal
                )
                finalized = self._store.fail_execution(
                    claim.job_id,
                    claim.attempt_id,
                    supervisor.stop_reason if supervisor and supervisor.stop_reason else "execution_canceled",
                    _now(),
                    attempt_owner_id=claim.owner_id,
                    claim_epoch=claim.claim_epoch,
                    failure_class="canceled",
                    termination_proven=canceled_termination,
                    prelaunch_refusal=prelaunch_refusal,
                )
                if not finalized:
                    return PublicationIncompleteError(
                        claim.job_id, "canceled attempt could not be durably finalized"
                    )
                return error
            process_started = supervisor is not None and supervisor.process_started
            preparation_error: BackendPreparationError | None = None
            cursor: BaseException | None = error
            while cursor is not None:
                if isinstance(cursor, BackendPreparationError):
                    preparation_error = cursor
                    break
                cursor = cursor.__cause__
            if not adapter_dispatched and (
                not execute_entered
                or (
                    not process_started
                    and supervisor is not None
                    and not executed
                    and isinstance(error, GenerationError)
                    and not isinstance(error, AmbiguousBackendOutcome)
                )
            ):
                preparation_message = "execution_preparation_failed"
                if preparation_error is not None:
                    preparation_message = (
                        f"execution_preparation_failed: {preparation_error.code}"
                    )
                self._store.fail_execution(
                    claim.job_id,
                    claim.attempt_id,
                    preparation_message,
                    _now(),
                    attempt_owner_id=claim.owner_id,
                    claim_epoch=claim.claim_epoch,
                    failure_class="terminal",
                    termination_proven=True,
                    prelaunch_refusal=True,
                )
                return error
            retryable_failure = False
            cursor: BaseException | None = error
            while cursor is not None:
                if isinstance(cursor, RetryableGenerationError):
                    retryable_failure = True
                    break
                cursor = cursor.__cause__
            termination_proven = self._store.attempt_termination_proven(
                claim.job_id, claim.attempt_id
            )
            stop_reason = supervisor.stop_reason if supervisor is not None else None
            if stop_reason is not None:
                finalized = self._store.fail_execution(
                    claim.job_id,
                    claim.attempt_id,
                    stop_reason,
                    _now(),
                    attempt_owner_id=claim.owner_id,
                    claim_epoch=claim.claim_epoch,
                    failure_class="terminal" if termination_proven else "ambiguous",
                    termination_proven=termination_proven,
                )
                if not finalized:
                    return PublicationIncompleteError(
                        claim.job_id, "stopped attempt could not be durably finalized"
                    )
                return error
            ambiguous_acceptance = False
            cursor = error
            while cursor is not None:
                if isinstance(cursor, AmbiguousBackendOutcome):
                    ambiguous_acceptance = True
                    break
                cursor = cursor.__cause__
            if not termination_proven or ambiguous_acceptance:
                self._store.fail_execution(
                    claim.job_id,
                    claim.attempt_id,
                    "execution_retryable"
                    if retryable_failure and not ambiguous_acceptance
                    else "execution_ambiguous",
                    _now(),
                    attempt_owner_id=claim.owner_id,
                    claim_epoch=claim.claim_epoch,
                    failure_class="retryable"
                    if retryable_failure and not ambiguous_acceptance
                    else "ambiguous",
                    termination_proven=termination_proven,
                )
                return error
            failure_class = "retryable" if retryable_failure else "terminal"
            self._store.fail_execution(
                claim.job_id,
                claim.attempt_id,
                "execution_retryable" if retryable_failure else "execution_failed",
                _now(),
                attempt_owner_id=claim.owner_id,
                claim_epoch=claim.claim_epoch,
                failure_class=failure_class,
                termination_proven=True,
            )
            return error
        finally:
            if metal_attempt is not None:
                metal_attempt.close()
            stop_heartbeat.set()
            heartbeat_thread.join(timeout=max(0.1, self._heartbeat_seconds * 2))
            cleanup = getattr(self.adapter, "cleanup_execution", None)
            if prepared_execution is not None and callable(cleanup):
                cleanup(prepared_execution)

    def _require_selected_candidate_binding(
        self,
        configuration: Mapping[str, object],
        reference_roles: tuple[str, ...],
        prepared: object,
    ) -> None:
        """Require resolved fields to match the candidate claimed by admission.

        Resolution performs the T07 evaluation and builds the resolved record.
        The record cannot be its own authority: every field that selects a
        candidate, engine, recipe, or component must match the restart-stable
        configuration selected for the attempt. Check the full selected
        SD-C++ path, or the pinned executable for other adapter contracts.
        """
        record = getattr(prepared, "resolved_record", None)
        if not isinstance(record, dict):
            raise _resolved_execution_mismatch("resolved execution record missing")
        for name in (
            "candidate_id",
            "declaration_sha256",
            "backend_kind",
            "invocation_contract",
            "cli_contract",
        ):
            _require_selected_field(record, configuration, name)
        record_engine = record.get("engine")
        selected_engine = configuration.get("engine")
        if not isinstance(record_engine, Mapping) or not isinstance(
            selected_engine, Mapping
        ):
            raise _resolved_execution_mismatch(
                "resolved execution engine identity missing"
            )
        installed_sd_cpp = isinstance(self.adapter, StableDiffusionCppAdapter)
        for name in ("id", "version", "build", "executable_sha256"):
            _require_selected_field(
                record_engine, selected_engine, name, label=f"engine.{name}"
            )
        record_recipe = record.get("recipe")
        selected_recipe = configuration.get("recipe")
        if not isinstance(record_recipe, Mapping) or not isinstance(
            selected_recipe, Mapping
        ):
            raise _resolved_execution_mismatch(
                "resolved execution recipe identity missing"
            )
        for name in ("id", "document_sha256"):
            _require_selected_field(
                record_recipe, selected_recipe, name, label=f"recipe.{name}"
            )
        _require_selected_value(
            record.get("components"),
            _selected_components(configuration, reference_roles),
            label="components",
        )
        _require_selected_value(
            record.get("adapters"),
            configuration.get("adapters"),
            label="adapters",
        )
        if installed_sd_cpp:
            argv = tuple(getattr(prepared, "argv", ()))
            if not argv or argv[0] != str(self.adapter.selected_executable):
                raise _resolved_execution_mismatch(
                    "resolved argv[0] does not match the selected executable path"
                )
            return
        self._require_selected_executable(
            record_engine,
            selected_engine,
            prepared,
            backend_kind=record.get("backend_kind"),
        )

    def _require_selected_executable(
        self,
        record_engine: Mapping[str, object],
        selected_engine: Mapping[str, object],
        prepared: object,
        *,
        backend_kind: object,
    ) -> None:
        """Require the backend executable pin at its contract-defined argv index."""
        pin = selected_engine.get("executable")
        if not isinstance(pin, Mapping):
            raise _resolved_execution_mismatch(
                "selected candidate has no executable pin"
            )
        relative_path = pin.get("path")
        selected_digest = pin.get("sha256")
        if (
            not isinstance(relative_path, str)
            or not relative_path
            or not isinstance(selected_digest, str)
        ):
            raise _resolved_execution_mismatch(
                "selected candidate has an invalid executable pin"
            )
        _require_selected_value(
            record_engine.get("executable_sha256"),
            selected_digest,
            label="engine.executable_sha256",
        )
        argv = tuple(getattr(prepared, "argv", ()))
        if backend_kind == COMFYUI_RESOLVED_BACKEND_KIND:
            try:
                executable_index = argv.index("--") + 1
            except ValueError as error:
                raise _resolved_execution_mismatch(
                    "resolved ComfyUI argv is missing its bootstrap delimiter"
                ) from error
        else:
            executable_index = 0
        if (
            len(argv) <= executable_index
            or not isinstance(argv[executable_index], str)
            or not os.path.isabs(argv[executable_index])
        ):
            raise _resolved_execution_mismatch(
                f"resolved argv[{executable_index}] is not an absolute executable path"
            )
        executable_path = argv[executable_index]
        parts = Path(relative_path).parts
        if not parts or tuple(Path(executable_path).parts[-len(parts) :]) != parts:
            raise _resolved_execution_mismatch(
                f"resolved argv[{executable_index}] does not match the selected executable path"
            )
        try:
            observed_digest = _sha256_regular_file(executable_path)
        except OSError as error:
            raise _resolved_execution_mismatch(
                f"resolved argv[{executable_index}] cannot be read for executable verification"
            ) from error
        if observed_digest != selected_digest:
            raise _resolved_execution_mismatch(
                f"resolved argv[{executable_index}] bytes do not match the selected executable"
            )

    def _require_execution_privacy(
        self, prepared: object, *, claim: ExecutionClaim | None = None
    ) -> None:
        """Require PASS for the exact resolved invocation before any spawn.

        The service does not trust the record's privacy map. It recomputes the
        settings from the argv and environment it is about to spawn, requires
        that the record matches that recomputation, and requires the
        application-owned policy to return PASS. The profile is selected by
        the application-owned registry using the adapter's supported contract.
        ComfyUI also binds its signed engine version. A caller-supplied policy
        cannot relax this gate, and ``require_privacy_pass=False`` does not
        apply to backend execution adapters.

        The resolved candidate and executable are also bound to the
        configuration selected at admission. A direct caller without a claim
        uses the adapter's current configuration.
        """
        record = getattr(prepared, "resolved_record", None)
        if not isinstance(record, dict):
            raise BackendEvidenceError("resolved execution record is missing")
        schema_version = record.get("schema_version")
        if type(schema_version) is not int:
            raise BackendEvidenceError(
                "resolved execution record has an unsupported schema"
            )
        if claim is None:
            configuration = self.adapter.configuration
            reference_roles = _record_reference_roles(record)
        else:
            try:
                configuration = json.loads(claim.adapter_configuration_json)
            except (TypeError, ValueError) as error:
                raise _resolved_execution_mismatch(
                    "claimed adapter configuration is not valid JSON"
                ) from error
            reference_roles = tuple(
                reference.role for reference in claim.references
            )
        if not isinstance(configuration, Mapping):
            raise _resolved_execution_mismatch(
                "adapter configuration is not an object"
            )
        argv = tuple(getattr(prepared, "argv"))
        environment = dict(getattr(prepared, "environment"))
        if record.get("argv") != list(argv):
            raise BackendEvidenceError(
                "resolved argv record does not match the prepared invocation"
            )
        if schema_version in COMFYUI_RESOLVED_RECORD_SCHEMA_VERSIONS:
            expected_environment_record: Mapping[str, object] = {
                "names": sorted(environment),
                "values": environment,
            }
        else:
            expected_environment_record = environment_record(environment)
        if record.get("environment") != expected_environment_record:
            raise BackendEvidenceError(
                "resolved environment record does not match the prepared invocation"
            )
        registration = application_privacy_registration(self.adapter.adapter_id)
        engine = record.get("engine")
        if not isinstance(engine, Mapping):
            raise BackendEvidenceError(
                "resolved execution engine identity missing"
            )
        is_comfyui_record = (
            schema_version in COMFYUI_RESOLVED_RECORD_SCHEMA_VERSIONS
            and record.get("backend_kind") == COMFYUI_RESOLVED_BACKEND_KIND
            and record.get("invocation_contract")
            == COMFYUI_RESOLVED_INVOCATION_CONTRACT
            and record.get("cli_contract") == COMFYUI_RESOLVED_CLI_CONTRACT
        )
        if schema_version in (RECORD_SCHEMA_VERSION, METAL_RESOLVED_RECORD_SCHEMA_VERSION):
            if "effective_execution" in record:
                raise BackendEvidenceError(
                    "resolved SD-C++ record unexpectedly contains effective ComfyUI evidence"
                )
            metal = schema_version == METAL_RESOLVED_RECORD_SCHEMA_VERSION
            if metal != ("metal_envelope" in configuration) or metal != self._uses_metal():
                raise _resolved_execution_mismatch("resolved platform does not match the selected adapter")
            privacy = invocation_privacy_settings(argv, environment, metal=metal)
        elif is_comfyui_record:
            effective_execution = record.get("effective_execution")
            if not isinstance(effective_execution, Mapping):
                raise BackendEvidenceError(
                    "resolved effective execution evidence is not an object"
                )
            privacy = comfyui_invocation_privacy_settings(
                argv, environment, effective_execution
            )
        else:
            raise BackendEvidenceError(
                "resolved record does not identify a supported privacy backend contract"
            )
        configuration_version = configuration.get("configuration_version")
        result = self._privacy_policy.evaluate(
            self.adapter.adapter_id,
            {"configuration_version": configuration_version, "privacy": privacy},
        )
        if schema_version in {
            RESOLVED_RECORD_SCHEMA_VERSION,
            COMFYUI_PENDING_VERIFICATION_SCHEMA_VERSION,
        }:
            try:
                expected_privacy_evidence = comfyui_resolved_privacy_evidence(
                result,
                effective_execution,
                configuration_version=configuration_version,
                ).to_dict()
            except ValueError:
                expected_privacy_evidence = None
            if record.get("privacy_evidence") != expected_privacy_evidence:
                raise PrivacyComplianceError(
                    replace(
                        result,
                        status=PrivacyComplianceStatus.FAIL,
                        reasons=(
                            *result.reasons,
                            {
                                "code": "resolved_privacy_mismatch",
                                "detail": (
                                    "Resolved privacy evidence does not match "
                                    "recomputed invocation."
                                ),
                            },
                        ),
                    )
                )
        if (
            engine.get("id") != registration.tool_id
            or (
                not isinstance(self.adapter, StableDiffusionCppAdapter)
                and engine.get("version") != registration.tool_version
            )
        ):
            raise PrivacyComplianceError(
                replace(
                    result,
                    status=PrivacyComplianceStatus.FAIL,
                    reasons=(
                        *result.reasons,
                        {
                            "code": "resolved_engine_mismatch",
                            "detail": (
                                "Resolved engine identity does not match "
                                "the application-owned privacy registration."
                            ),
                        },
                    ),
                )
            )
        self._require_selected_candidate_binding(
            configuration, reference_roles, prepared
        )
        if record.get("privacy") != privacy:
            raise PrivacyComplianceError(
                replace(
                    result,
                    status=PrivacyComplianceStatus.FAIL,
                    reasons=(
                        *result.reasons,
                        {
                            "code": "resolved_privacy_mismatch",
                            "detail": (
                                "Resolved privacy settings do not match the "
                                "recomputed invocation."
                            ),
                        },
                    ),
                )
            )
        if result.status is not PrivacyComplianceStatus.PASS:
            raise PrivacyComplianceError(result)

    def _verify_execution_evidence(self, claim: ExecutionClaim, prepared: object) -> None:
        """Reject publication unless persisted launch facts match resolution.

        The supervisor records the exact argv and environment it spawned. A
        mismatch with the resolved plan, a missing launch record, or a missing
        reaped-child observation fails closed before the publisher commits.
        """
        record = self._store.get_backend_execution(claim.job_id, claim.attempt_id)
        if record is None:
            raise BackendEvidenceError(
                "backend execution evidence is missing after execution"
            )
        state = record.get("state")
        if state not in {"launched", "observed"}:
            raise BackendEvidenceError(
                "backend execution did not persist launch evidence"
            )
        resolved = record.get("resolved")
        if not isinstance(resolved, dict):
            raise BackendEvidenceError("backend execution resolved evidence is missing")
        resolved_schema_version = resolved.get("schema_version")
        if type(resolved_schema_version) is not int:
            raise BackendEvidenceError(
                "persisted resolved record has an unsupported schema"
            )
        expected_argv = list(getattr(prepared, "argv"))
        if resolved.get("argv") != expected_argv:
            raise BackendEvidenceError(
                "persisted resolved argv does not match the resolved invocation"
            )
        expected_environment = dict(getattr(prepared, "environment"))
        if resolved_schema_version in COMFYUI_RESOLVED_RECORD_SCHEMA_VERSIONS:
            expected_environment_record: Mapping[str, object] = {
                "names": sorted(expected_environment),
                "values": expected_environment,
            }
        else:
            expected_environment_record = environment_record(expected_environment)
        if resolved.get("environment") != expected_environment_record:
            raise BackendEvidenceError(
                "persisted resolved environment does not match the resolved invocation"
            )
        launch = record.get("launch")
        if not isinstance(launch, dict):
            raise BackendEvidenceError("backend execution launch evidence is missing")
        recorded_argv = launch.get("argv")
        if recorded_argv != expected_argv:
            raise BackendEvidenceError(
                "persisted launch argv does not match the resolved invocation"
            )
        recorded_environment = launch.get("environment")
        if recorded_environment != expected_environment:
            raise BackendEvidenceError(
                "persisted launch environment does not match the resolved invocation"
            )
        if state != "observed" or not isinstance(record.get("observed"), dict):
            raise BackendEvidenceError(
                "backend execution did not persist a reaped-child observation"
            )

    def _resource_lock(self) -> Iterator[bool]:
        """Return the store-owned lock shared by every heavyweight worker."""
        return self._store.resource_lock()

    def _uses_metal(self) -> bool:
        return isinstance(self.adapter, StableDiffusionCppAdapter) and self.adapter.is_metal

    def _supports_metal_scene_prompt_review(self) -> bool:
        """Return whether the selected adapter can review saved Metal prompts."""
        capabilities = getattr(self.adapter, "capabilities", None)
        return (
            capabilities is not None
            and getattr(capabilities, "supports_metal_scene_prompt_review", False) is True
        )

    def _verify_metal_inputs(
        self, prompt: str, width: int, height: int, artifact_ids: tuple[str, ...],
        roles: tuple[str, ...],
    ) -> None:
        validate_metal_inputs(prompt=prompt, width=width, height=height, reference_roles=roles)
        for artifact_id in artifact_ids:
            artifact = self._store.get_artifact(artifact_id)
            if (artifact.width, artifact.height) != (METAL_IMAGE_SIZE, METAL_IMAGE_SIZE):
                raise BackendPreparationError(
                    "operation_unsupported", "Metal requires a decoded 512 by 512 conditioning image"
                )

    @staticmethod
    def _verify_metal_demand(profile: AdmissionProfile | None, demand: WorkloadDemand | None) -> None:
        if profile is None or profile.status != "ready" or profile.topology != "unified_shared":
            raise BackendPreparationError("admission_mismatch", "Metal requires a ready unified memory profile")
        if (
            demand is None
            or demand.kind != "image"
            or demand.memory_status != "known"
            or demand.system_ram_bytes < METAL_MINIMUM_MEMORY_BYTES
            or demand.accelerator_memory_bytes != 0
            or demand.accelerator_pool_id is not None
            or (demand.context.status, demand.context.value) != ("known", METAL_CONTEXT_TOKENS)
            or (demand.offload.status, demand.offload.value) != ("known", "none")
            or (demand.residency.status, demand.residency.value) != ("known", "transient")
        ):
            raise BackendPreparationError(
                "admission_mismatch", "Metal demand does not cover the selected image workload"
            )

    def _verify_metal_claim(self, claim: ExecutionClaim) -> int:
        """Rebind the exact durable workload to its claimed reservation before resolution."""
        self._verify_metal_inputs(
            claim.resolved_prompt, claim.width, claim.height,
            tuple(reference.artifact_id for reference in claim.references),
            tuple(reference.role for reference in claim.references),
        )
        inspection = self._store.inspect_admission(claim.job_id)
        if inspection is None or inspection.resource is None:
            raise BackendPreparationError("admission_mismatch", "Metal attempt has no reservation")
        admission, resource = inspection.admission, inspection.resource
        if (
            (resource["state"], resource["attempt_id"], resource["owner_id"], resource["claim_epoch"])
            != ("claimed", claim.attempt_id, claim.owner_id, claim.claim_epoch)
            or admission.decision != "reserved"
            or admission.reserved_bytes is None
            or admission.profile is None
            or admission.demand is None
        ):
            raise BackendPreparationError("admission_mismatch", "Metal reservation does not match the claim")
        profile = parse_admission_profile(admission.profile)
        if profile.origin != "local_host":
            raise BackendPreparationError(
                "admission_mismatch",
                "Metal reservation profile is not from the local host",
            )
        demand = parse_workload_demand(admission.demand)
        self._verify_metal_demand(profile, demand)
        if admission.reserved_bytes != {"system_ram": demand.system_ram_bytes}:
            raise BackendPreparationError("admission_mismatch", "Metal reservation bytes do not cover the demand")
        system_pool = next(pool for pool in profile.pools if pool.id == "system_ram")
        return system_pool.total_bytes

    def _validate_reference_artifacts(self, references: tuple[ResolvedReference, ...]) -> None:
        """Require current authoritative bytes to match the immutable artifact."""
        for reference in references:
            observation = self._publication.integrity(reference.artifact_id)
            if observation["status"] != "ok":
                raise ArtifactIntegrityError(
                    f"reference artifact {reference.artifact_id!r} is missing or failed SHA-256/image validation: "
                    f"{observation['detail']}"
                )

    def import_image(self, approved_root: Path, relative_path: str, *,
                     sources: tuple[ArtifactSource, ...] = ()) -> ImportedArtifact:
        """Import a local image under an explicit operator-granted source root.

        This administrative boundary accepts a relative filename beneath the
        approved root. GenerationRequest continues to accept only artifact IDs.
        Each invocation creates a new identity, even for identical image bytes.
        """
        sources = tuple(sources)
        if len({(source.artifact_id, source.role) for source in sources}) != len(sources):
            raise InputValidationError("lineage sources cannot repeat an artifact/role pair")
        for source in sources:
            self._store.get_artifact(source.artifact_id)
            if source.role in {"reference", "source"}:
                if self.get_integrity(source.artifact_id)["status"] != "ok":
                    raise ArtifactIntegrityError("lineage input is not a trusted image")
        artifact_id = _new_id("art")
        # Keep every operator-supplied component intact. The source opener pins
        # each directory with O_NOFOLLOW before provenance is recorded.
        approved_path = approved_root.expanduser()
        with open_approved_source(approved_path, relative_path) as source_file:
            source_stat = os.fstat(source_file.fileno())
            provenance = {
                "approved_root": str(approved_path),
                "relative_path": relative_path,
                "source_device": source_stat.st_dev, "source_inode": source_stat.st_ino,
                "source_size": source_stat.st_size, "source_mtime_ns": source_stat.st_mtime_ns,
                "source_ctime_ns": source_stat.st_ctime_ns,
                "imported_at": _now(),
            }

            def copy_image(destination: Path, staged: BinaryIO) -> None:
                # Copy into the publisher's pinned descriptor without reopening
                # either side through a caller-controlled path.
                copy_source(source_file, staged)
                after = os.fstat(source_file.fileno())
                if any(getattr(source_stat, field) != getattr(after, field) for field in (
                    "st_dev", "st_ino", "st_size", "st_mtime_ns", "st_ctime_ns"
                )):
                    raise InputValidationError("source changed after import approval")

            def make_artifact(info: ImageInfo, destination: Path) -> ImportedArtifact:
                return ImportedArtifact(
                    artifact_id=artifact_id, path=str(destination), media_type=info.media_type,
                    image_format=info.image_format, width=info.width, height=info.height,
                    file_size=info.file_size, sha256=info.sha256, created_at=_now(),
                    import_provenance=provenance)

            artifact = self._publication.publish(copy_image, make_artifact,
                artifact_id=artifact_id, sources=sources)
        assert isinstance(artifact, ImportedArtifact)
        return artifact

    def get_integrity(self, artifact_id: str) -> dict[str, object]:
        """Verify current stored bytes while preserving immutable metadata."""
        return self._publication.integrity(artifact_id)

    def inspect_integrity(self, artifact_id: str) -> dict[str, object]:
        """Verify current artifact bytes without recording an observation."""
        return self._publication.inspect_integrity(artifact_id)

    def get_lineage(self, artifact_id: str) -> dict[str, object]:
        """Inspect ordered parents and children of a logical artifact."""
        return self._store.get_lineage(artifact_id)

    def create_project(self, name: str) -> Project:
        """Create one Project with a stable local identity."""
        project = Project(_new_id("proj"), name, _now())
        self._store.create_project(project)
        return project

    def get_project(self, project_id: str) -> Project:
        """Load one Project from the authoritative application store."""
        return self._store.get_project(project_id)

    def list_projects(self) -> list[Project]:
        """List Projects in stable creation order."""
        return self._store.list_projects()

    def project_reference_artifacts(
        self, project_id: str
    ) -> list[GenerationArtifact | ImportedArtifact]:
        """List artifacts attached to one Project."""
        return self._store.project_reference_artifacts(project_id)

    @staticmethod
    def _digest_reference_upload(source: BinaryIO) -> tuple[str, int]:
        """Hash a seekable multipart spool while enforcing the image byte limit."""
        try:
            source.seek(0)
        except (AttributeError, OSError) as error:
            raise InputValidationError("reference upload must be seekable") from error
        digest = hashlib.sha256()
        size = 0
        while chunk := source.read(256 * 1024):
            if not isinstance(chunk, bytes):
                raise InputValidationError("reference upload returned invalid bytes")
            size += len(chunk)
            if size > MAX_REFERENCE_IMAGE_BYTES:
                raise InputValidationError("reference image exceeds the 32 MiB limit")
            digest.update(chunk)
        source.seek(0)
        return digest.hexdigest(), size

    def _reference_import_result(
        self,
        project_id: str,
        operation_id: str,
        publication: dict[str, object],
        *,
        request_sha256: str | None = None,
    ) -> ReferenceImportResult:
        if (
            publication.get("project_id") != project_id
            or publication.get("reference_import_id") != operation_id
        ):
            raise InputValidationError("reference import operation identity changed")
        if (
            request_sha256 is not None
            and publication.get("request_sha256") != request_sha256
        ):
            raise ReferenceImportConflictError()
        state = str(publication["state"])
        if state == "committed":
            artifact = self._store.get_artifact(str(publication["artifact_id"]))
            if not isinstance(artifact, ImportedArtifact):
                raise InputValidationError("Project reference journal has no imported artifact")
            return ReferenceImportResult(operation_id, "committed", artifact)
        if state == "abandoned":
            return ReferenceImportResult(operation_id, "abandoned")
        if state in {"allocated", "ready"}:
            if publication.get("error"):
                return ReferenceImportResult(operation_id, "unresolved")
            return ReferenceImportResult(operation_id, "pending")
        return ReferenceImportResult(operation_id, "unresolved")

    def import_project_reference(
        self, project_id: str, operation_id: str, source: BinaryIO
    ) -> ReferenceImportResult:
        """Publish one browser upload under a Project-scoped operation ID."""
        if self._project_reference_imports_blocked.is_set():
            raise PublicationError("reference imports are paused until recovery")
        self._store.get_project(project_id)
        try:
            normalized_operation_id = str(uuid.UUID(operation_id))
        except (AttributeError, TypeError, ValueError) as error:
            raise InputValidationError("reference import ID must be a UUID") from error
        if normalized_operation_id != operation_id:
            raise InputValidationError("reference import ID must use canonical UUID form")
        request_sha256, _ = self._digest_reference_upload(source)
        with self._project_reference_import_lock:
            if self._project_reference_imports_blocked.is_set():
                raise PublicationError("reference imports are paused until recovery")
            return self._publish_project_reference_locked(
                project_id, operation_id, source, request_sha256
            )

    def _publish_project_reference_locked(
        self,
        project_id: str,
        operation_id: str,
        source: BinaryIO,
        request_sha256: str,
    ) -> ReferenceImportResult:
        """Return or publish one upload while reference-import admission is held."""
        existing = self._store.project_reference_import(project_id, operation_id)
        if existing is not None:
            return self._reference_import_result(
                project_id,
                operation_id,
                existing,
                request_sha256=request_sha256,
            )

        artifact_id = _new_id("art")
        provenance = {
            "source": "project-reference-upload",
            "project_id": project_id,
            "reference_import_id": operation_id,
            "imported_at": _now(),
        }

        def copy_upload(_destination: Path, staged: BinaryIO) -> None:
            source.seek(0)
            digest = hashlib.sha256()
            size = 0
            while chunk := source.read(256 * 1024):
                size += len(chunk)
                if size > MAX_REFERENCE_IMAGE_BYTES:
                    raise InputValidationError(
                        "reference image exceeds the 32 MiB limit"
                    )
                digest.update(chunk)
                staged.write(chunk)
            if digest.hexdigest() != request_sha256:
                raise InputValidationError("reference upload changed while being staged")

        def make_artifact(info: ImageInfo, destination: Path) -> ImportedArtifact:
            return ImportedArtifact(
                artifact_id=artifact_id,
                path=str(destination),
                media_type=info.media_type,
                image_format=info.image_format,
                width=info.width,
                height=info.height,
                file_size=info.file_size,
                sha256=info.sha256,
                created_at=_now(),
                import_provenance=provenance,
            )

        try:
            artifact = self._publication.publish(
                copy_upload,
                make_artifact,
                artifact_id=artifact_id,
                project_id=project_id,
                reference_import_id=operation_id,
                request_sha256=request_sha256,
            )
        except sqlite3.IntegrityError:
            # A concurrent request may have committed the same operation after
            # the preflight lookup. The unique partial index owns that race.
            existing = self._store.project_reference_import(project_id, operation_id)
            if existing is None:
                raise
            return self._reference_import_result(
                project_id,
                operation_id,
                existing,
                request_sha256=request_sha256,
            )
        except PublicationError:
            existing = self._store.project_reference_import(project_id, operation_id)
            if existing is None:
                self._project_reference_imports_blocked.set()
                raise
            result = self._reference_import_result(
                project_id,
                operation_id,
                existing,
                request_sha256=request_sha256,
            )
            if result.state == "pending":
                self._store.update_publication(
                    str(existing["publication_id"]),
                    error="publication outcome requires reconciliation",
                )
                self._project_reference_imports_blocked.set()
                return ReferenceImportResult(operation_id, "unresolved")
            if result.state == "unresolved":
                self._project_reference_imports_blocked.set()
            return result
        if not isinstance(artifact, ImportedArtifact):
            raise InputValidationError("Project reference publication was not an import")
        return ReferenceImportResult(operation_id, "committed", artifact)

    def get_project_reference_import(
        self, project_id: str, operation_id: str
    ) -> ReferenceImportResult | None:
        """Read one Project reference operation without modifying its state."""
        self._store.get_project(project_id)
        publication = self._store.project_reference_import(project_id, operation_id)
        if publication is None:
            return None
        return self._reference_import_result(project_id, operation_id, publication)

    def get_project_reference_image(
        self, project_id: str, artifact_id: str
    ) -> VerifiedImageSnapshot:
        """Read verified bounded bytes for an artifact linked to the Project."""
        return self._publication.verified_reference_snapshot(
            project_id, artifact_id, max_bytes=MAX_REFERENCE_IMAGE_BYTES
        )

    def get_scene_generation_operation(
        self, project_id: str, operation_key: str
    ) -> tuple[GenerationRequestRecord, GenerationJob] | None:
        """Read a generation receipt only through its saved scene Project binding."""
        return self._store.get_scene_generation_operation(project_id, operation_key, web_owned=self._web_owned)

    def get_scene_generation_operation_key(self, job_id: str) -> str:
        """Return the operation identity bound to a persisted generation job."""
        return self._store.get_scene_generation_operation_key(job_id)

    def list_scene_generations(
        self, project_id: str, scene_id: str
    ) -> tuple[tuple[GenerationRequestRecord, GenerationJob], ...]:
        """List saved generation receipts attached to one Project-owned Scene."""
        return self._store.list_scene_generations(project_id, scene_id)

    def get_scene_generation_image(
        self, project_id: str, scene_id: str, artifact_id: str
    ) -> VerifiedImageSnapshot:
        """Read bounded verified bytes for an image in the Scene generation history."""
        return self._publication.verified_scene_generation_snapshot(
            project_id,
            scene_id,
            artifact_id,
            max_bytes=MAX_REFERENCE_IMAGE_BYTES,
        )

    @property
    def character_profiles(self) -> CharacterProfileService:
        """Return profile operations backed by this service's Project and media stores."""
        return CharacterProfileService(
            self._store,
            self.project_reference_artifacts,
            self.get_project_reference_image,
        )

    def reconcile(self) -> dict[str, object]:
        """Recover owned publications and report unresolved storage conditions."""
        with self._project_reference_import_lock:
            report = self._publication.reconcile()
            if report.get("status") == "complete":
                self._project_reference_imports_blocked.clear()
            else:
                self._project_reference_imports_blocked.set()
            return report

    @staticmethod
    def lookup_existing_idempotency_key(
        database_path: Path, idempotency_key: str
    ) -> tuple[str, str] | None:
        """Read an accepted job identity without constructing an adapter.

        Reconciliation must be able to find work accepted under an earlier
        privacy, capability, or admission snapshot. This method only validates
        the current store schema and performs the existing idempotency lookup;
        it never creates a database or admits, recovers, or executes work.
        """
        key = _validate_idempotency_key(idempotency_key)
        return SQLiteStore.find_idempotency_key_readonly(database_path, key)

    def get_request(self, request_id: str) -> dict[str, object]:
        """Retrieve one immutable request snapshot by ID."""
        return self._store.get_request(request_id).to_dict()

    def get_job(self, job_id: str) -> GenerationJob:
        """Retrieve durable job state by ID."""
        return self._store.get_job(job_id)

    def get_artifact(self, artifact_id: str) -> GenerationArtifact | ImportedArtifact:
        """Retrieve a logical artifact and its persisted image metadata."""
        return self._store.get_artifact(artifact_id)

    def get_provenance(self, job_id: str) -> dict[str, object]:
        """Retrieve the request, adapter attempt, and output provenance snapshot."""
        return self._store.get_provenance(job_id)

    def get_execution(
        self, job_id: str, attempt_id: str | None = None
    ) -> dict[str, object]:
        """Return full validated backend execution records for one attempt."""
        record = self._store.get_backend_execution(job_id, attempt_id)
        if record is None:
            raise RecordNotFoundError(
                f"backend execution evidence not found for job {job_id}"
            )
        return record

    def get_scene_generation_provenance(self, job_id: str) -> dict[str, object]:
        """Project authenticated Scene provenance without launch secrets.

        Legacy Metal diagnostics stay readable. Generic markers do not prove
        principal computation.

        Each attempt uses its own validated backend record when available.
        The projection excludes command arguments, environment values,
        executable paths, and raw diagnostic streams.
        Legacy version 1 Metal summaries remain readable but do not prove
        principal computation from a generic operation marker.
        """
        snapshot = self._store.get_provenance(job_id)
        request = snapshot.get("request")
        if not isinstance(request, dict):
            raise BackendEvidenceError("generation provenance has no request snapshot")
        compiled_prompt = request.get("prompt")
        override = request.get("prompt_override")
        scene_effective_prompt = request.get("scene_effective_prompt")
        if scene_effective_prompt is not None:
            effective_prompt = scene_effective_prompt
        elif override is None:
            effective_prompt = compiled_prompt
        else:
            effective_prompt = override
        if not isinstance(compiled_prompt, str) or not isinstance(effective_prompt, str):
            raise BackendEvidenceError("generation provenance prompt snapshot is malformed")

        request_ids = request.get("reference_ids", [])
        request_roles = request.get("reference_roles", [])
        attempts_value = snapshot.get("attempts", [])
        if not isinstance(request_ids, list) or not isinstance(attempts_value, list):
            raise BackendEvidenceError("generation provenance lists are malformed")

        attempts: list[dict[str, object]] = []
        for attempt in attempts_value:
            if not isinstance(attempt, dict) or not isinstance(attempt.get("attempt_id"), str):
                raise BackendEvidenceError("generation attempt identity is malformed")
            attempt_id = str(attempt["attempt_id"])
            backend = self._store.get_backend_execution(job_id, attempt_id)
            resolved = None if backend is None else backend.get("resolved")
            resolved = resolved if isinstance(resolved, dict) else {}
            observed = None if backend is None else backend.get("observed")
            observed = observed if isinstance(observed, dict) else {}

            input_records = resolved.get("conditioning")
            inputs: list[dict[str, object]] = []
            if isinstance(input_records, list):
                for item in input_records:
                    if not isinstance(item, dict):
                        continue
                    artifact_id = item.get("artifact_id")
                    role = item.get("role")
                    digest = item.get("content_sha256")
                    if (
                        isinstance(artifact_id, str)
                        and isinstance(role, str)
                        and isinstance(digest, str)
                    ):
                        inputs.append(
                            {"artifact_id": artifact_id, "role": role, "sha256": digest}
                        )
            else:
                for index, artifact_id in enumerate(request_ids):
                    if not isinstance(artifact_id, str):
                        continue
                    try:
                        artifact = self._store.get_artifact(artifact_id)
                    except RecordNotFoundError:
                        continue
                    role = (
                        request_roles[index]
                        if isinstance(request_roles, list)
                        and index < len(request_roles)
                        and isinstance(request_roles[index], str)
                        else "reference"
                    )
                    inputs.append(
                        {"artifact_id": artifact_id, "role": role, "sha256": artifact.sha256}
                    )

            engine = resolved.get("engine")
            recipe = resolved.get("recipe")
            sampling = resolved.get("sampling")
            model_prompt = resolved.get("prompt")
            metal_diagnostics = observed.get("metal_diagnostics")
            if isinstance(metal_diagnostics, dict):
                metal_diagnostics = dict(metal_diagnostics)
                if metal_diagnostics.get("schema_version") == 1:
                    metal_diagnostics["principal_compute_evidence"] = False
                    if metal_diagnostics.get("capture_complete") is not True:
                        metal_diagnostics["classification"] = "capture_incomplete"
                    elif metal_diagnostics.get("fallback_marker_seen") is True:
                        metal_diagnostics["classification"] = "fallback_detected"
                    else:
                        metal_diagnostics["classification"] = "legacy_unverified"
            attempt_projection: dict[str, object] = {
                "attempt_id": attempt_id,
                "attempt_number": attempt.get("attempt_number"),
                "status": attempt.get("status"),
                "backend_kind": None if backend is None else backend.get("backend_kind"),
                "candidate_id": None if backend is None else backend.get("candidate_id"),
                "engine": (
                    {key: engine[key] for key in ("id", "version", "build", "executable_sha256") if key in engine}
                    if isinstance(engine, dict)
                    else None
                ),
                "recipe": (
                    {key: recipe[key] for key in ("id", "document_sha256") if key in recipe}
                    if isinstance(recipe, dict)
                    else None
                ),
                "resolved_digest": None if backend is None else backend.get("resolved_digest"),
                "model_facing_prompt": model_prompt if isinstance(model_prompt, str) else None,
                "backend_prompt_template": (
                    "none"
                    if snapshot.get("adapter_id") == "deterministic-cpu-png-v1"
                    else "adapter-managed"
                    if isinstance(model_prompt, str)
                    else None
                ),
                "backend_prompt_transformation": (
                    "identity"
                    if isinstance(model_prompt, str) and model_prompt == effective_prompt
                    else "different_from_effective_prompt"
                    if isinstance(model_prompt, str)
                    else None
                ),
                "parameters": {
                    "seed": resolved.get("seed", snapshot.get("resolved_seed")),
                    "width": resolved.get("width", request.get("width")),
                    "height": resolved.get("height", request.get("height")),
                    "sampling": sampling if isinstance(sampling, dict) else None,
                },
                "ordered_inputs": inputs,
            "metal_diagnostics": metal_diagnostics,
            }
            attempts.append(attempt_projection)

        artifact_record = snapshot.get("artifact")
        if not isinstance(artifact_record, dict):
            artifact_id = snapshot.get("artifact_id")
            if isinstance(artifact_id, str):
                try:
                    stored_artifact = self._store.get_artifact(artifact_id)
                except RecordNotFoundError:
                    stored_artifact = None
                if stored_artifact is not None:
                    artifact_record = {
                        "artifact_id": stored_artifact.artifact_id,
                        "attempt_id": stored_artifact.attempt_id,
                        "output_slot_id": stored_artifact.output_slot_id,
                        "sha256": stored_artifact.sha256,
                        "media_type": stored_artifact.media_type,
                        "format": stored_artifact.image_format,
                        "width": stored_artifact.width,
                        "height": stored_artifact.height,
                    }
        output: dict[str, object] | None = None
        if isinstance(artifact_record, dict):
            artifact_id = artifact_record.get("artifact_id")
            if isinstance(artifact_id, str):
                integrity: dict[str, object] = {}
                try:
                    integrity = self.inspect_integrity(artifact_id)
                except (RecordNotFoundError, PublicationError, OSError, ValueError):
                    pass
                output = {
                    key: artifact_record[key]
                    for key in (
                        "artifact_id",
                        "attempt_id",
                        "output_slot_id",
                        "sha256",
                        "media_type",
                        "format",
                        "width",
                        "height",
                    )
                    if key in artifact_record
                }
                output["integrity_status"] = integrity.get("status", "unavailable")
                output["integrity_checked_at"] = integrity.get("checked_at")
                attempt_id = artifact_record.get("attempt_id")
                for attempt_projection in attempts:
                    if attempt_projection.get("attempt_id") == attempt_id:
                        attempt_projection["output"] = dict(output)
                        break

        return {
            "compiled_prompt": compiled_prompt,
            "prompt_override": override,
            "effective_pre_transform_prompt": effective_prompt,
            "attempts": attempts,
            "output": output,
        }

    def inspect_admission(self, job_id: str) -> AdmissionInspection | None:
        """Return one consistent job-scoped admission and reservation view."""
        return self._store.inspect_admission(job_id)

    def get_resource_reservation(self, job_id: str) -> dict[str, object] | None:
        """Return the singleton reservation only when this job owns it."""
        reservation = self._store.resource_snapshot()
        return reservation if reservation.get("job_id") == job_id else None

    def _validate_capabilities(self, request: GenerationRequest) -> None:
        capabilities = self.adapter.capabilities
        multiple = capabilities.dimension_multiple
        if multiple < 1:
            raise ValueError("adapter dimension_multiple must be positive")
        if request.width < capabilities.min_width:
            raise UnsupportedCapabilityError(
                f"adapter {self.adapter.adapter_id!r} supports width from "
                f"{capabilities.min_width}"
            )
        if request.height < capabilities.min_height:
            raise UnsupportedCapabilityError(
                f"adapter {self.adapter.adapter_id!r} supports height from "
                f"{capabilities.min_height}"
            )
        if request.width % multiple or request.height % multiple:
            raise UnsupportedCapabilityError(
                f"adapter {self.adapter.adapter_id!r} requires dimensions that "
                f"are multiples of {multiple}"
            )
        if request.width > capabilities.max_width:
            raise UnsupportedCapabilityError(
                f"adapter {self.adapter.adapter_id!r} supports width up to {capabilities.max_width}"
            )
        if request.height > capabilities.max_height:
            raise UnsupportedCapabilityError(
                f"adapter {self.adapter.adapter_id!r} supports height up to {capabilities.max_height}"
            )
        if request.reference_ids and not capabilities.supports_references:
            raise UnsupportedCapabilityError(
                f"adapter {self.adapter.adapter_id!r} does not support reference images"
            )
        if len(request.reference_ids) > capabilities.max_references:
            raise UnsupportedCapabilityError(
                f"adapter {self.adapter.adapter_id!r} supports at most "
                f"{capabilities.max_references} reference images"
            )
        roles = request.reference_roles or ("reference",) * len(request.reference_ids)
        source_count = roles.count("source")
        operation = "edit" if source_count else "generate"
        if operation not in capabilities.supported_operations:
            raise UnsupportedCapabilityError(
                f"adapter {self.adapter.adapter_id!r} does not support "
                f"{operation} requests"
            )
        if capabilities.operation_reference_roles is not None:
            expected_roles = capabilities.operation_reference_roles.get(operation)
            if expected_roles is not None and roles != expected_roles:
                raise UnsupportedCapabilityError(
                    f"adapter {self.adapter.adapter_id!r} requires reference "
                    f"roles {expected_roles!r} for {operation} requests"
                )
        if source_count and not capabilities.supports_editing:
            raise UnsupportedCapabilityError(
                f"adapter {self.adapter.adapter_id!r} does not support editing "
                "a source image"
            )
        if source_count > capabilities.max_source_images:
            raise UnsupportedCapabilityError(
                f"adapter {self.adapter.adapter_id!r} supports at most "
                f"{capabilities.max_source_images} source images"
            )

    def _submission_for_job(self, job_id: str) -> SubmissionResult:
        job = self._store.get_job(job_id)
        resource = self._store.resource_snapshot()
        owned = resource.get("job_id") == job_id
        return SubmissionResult(
            request_id=job.request_id,
            job_id=job.job_id,
            status=job.execution_status or job.status,
            output_slot_id=job.output_slot_id,
            artifact_id=job.artifact_id,
            resource_state=str(resource["state"]) if owned else "available",
            resource_reason=(
                None
                if not owned or resource.get("reason") is None
                else str(resource["reason"])
            ),
        )


def _validate_idempotency_key(value: str) -> str:
    """Reject blank and oversized idempotency keys before opening a job."""
    if not isinstance(value, str):
        raise InputValidationError("idempotency key must be a string")
    normalized = value.strip()
    if not normalized or len(normalized) > 200:
        raise InputValidationError("idempotency key must contain 1-200 characters")
    return normalized


def _new_id(prefix: str) -> str:
    """Create a unique, visibly typed logical record identity."""
    return f"{prefix}_{uuid.uuid4().hex}"


def _now() -> str:
    """Return a timezone-aware UTC timestamp suitable for persisted snapshots."""
    return datetime.now(timezone.utc).isoformat(timespec="microseconds")


def _lease_deadline(lease: timedelta) -> str:
    """Return the UTC lease deadline used by worker ownership records."""
    return (datetime.now(timezone.utc) + lease).isoformat(timespec="microseconds")


def _canonical_json(value: object) -> str:
    """Serialize values deterministically as strict JSON.

    Non-finite numbers and unsupported object types are rejected so admission
    can fail before writing partial persisted state.
    """
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )
