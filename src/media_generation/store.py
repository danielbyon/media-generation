"""SQLite persistence for profiles, projects, and execution records."""
from __future__ import annotations

import json
import fcntl
import hashlib
import os
import sqlite3
from collections.abc import Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from threading import local
from typing import Callable, Iterator

from . import backend_provenance
from .admission import admission_matches_selection, is_lightweight_cpu_adapter_id
from .backend_provenance import (
    COMFYUI_RESOLVED_BACKEND_KIND,
    EXECUTION_STATES,
    COMFYUI_RESOLVED_RECORD_SCHEMA_VERSIONS,
    RESOLVED_RECORD_SCHEMA_VERSION,
    canonical_json as backend_canonical_json,
    digest as backend_digest,
    observation_proves_reaped_child,
    validate_launch_record,
    validate_observed_record,
    validate_resolved_record,
    serialize_resolved_record,
    configuration_requires_process_tree_resource_release,
)
from .admission_store import (
    AdmissionEvidenceMismatchError,
    AdmissionInspection,
    AdmissionPersistence,
    PendingAdmission,
)
from .characters import (
    Character,
    CharacterAttribute,
    CharacterConflictError,
    CharacterMediaIntegrityError,
    CharacterNotFoundError,
    CharacterOperationConflictError,
    CharacterRevision,
    CharacterRevisionReference,
    ImageCrop,
    ImagePreprocessing,
    require_character_creation_references,
)
from .character_analysis import (
    ANALYSIS_MARKER_KEY,
    analysis_idempotency_prefix,
    analysis_reference_idempotency_key,
    validate_character_analysis_marker,
)
from .inference import InferenceKind, matches_stored_default_response_contract
from .scene_planning import (
    SCENE_PLANNING_MARKER_KEY,
    validate_scene_planning_marker,
)
from .domain import (
    GenerationArtifact,
    ImportedArtifact,
    ArtifactSource,
    Project,
    GenerationAttempt,
    GenerationJob,
    CharacterRevisionBinding,
    GenerationRequest,
    GenerationRequestRecord,
    ResolvedReference,
    SceneRevisionBinding,
)
from .scenes import (
    Scene,
    SceneConflictError,
    SceneFieldState,
    SceneHierarchyCycleError,
    SceneNotFoundError,
    SceneOperationConflictError,
    SceneRevision,
    build_effective_scene_snapshot,
    metal_scene_prompt_review_digest,
)
from .errors import (
    BatchOperationDiscardedError,
    BackendEvidenceError,
    GenerationError,
    IdempotencyConflictError,
    InputValidationError,
    MalformedStoredPrivacyEvidenceError,
    RecordNotFoundError,
    ScenePromptReviewStaleError,
    ScenePreviewStaleError,
    UnknownReferenceError,
)
from .privacy import (
    COMFYUI_ADAPTER_ID,
    COMFYUI_CONFIGURATION_VERSION,
    COMFYUI_SUPPORTED_PRIVACY_CONFIGURATION_VERSIONS,
    LLAMA_CPP_ADAPTER_ID,
    NATIVE_IMAGE_ADAPTER_ID,
    is_privacy_compliance_record,
)

_RESOLVED_OUTPUT_DIRECTORY_KEY = "_resolved_output_directory"
_MALFORMED_STORED_PRIVACY_EVIDENCE = "stored privacy-compliance evidence is malformed"
_PRIVACY_CLAIM_EVIDENCE_REQUIRED = (
    "protected execution claim requires exact privacy-compliance evidence"
)
_PRIVACY_CLAIM_CONFIGURATION_REQUIRED = (
    "protected execution claim requires exact adapter-configuration evidence"
)
_PUBLIC_INFERENCE_SECRET_KEYS = frozenset(
    {
        "prompt",
        "prompt_text",
        "image_path",
        "image_identity",
        "request_json",
        "stdout",
        "stdout_prefix",
        "response_bytes",
        "argv",
        "path",
        "value",
    }
)
_PUBLIC_INFERENCE_PRIVATE_VALIDATION_KEYS = frozenset(
    {"schema_failure_code", "schema_path_id"}
)
_PUBLIC_INFERENCE_PRIVATE_PLANNING_KEYS = frozenset({"creator_edits"})
_MAX_INFERENCE_RESPONSE_BYTES = 1024 * 1024
_REPAIRABLE_INFERENCE_CATEGORIES = frozenset(
    {
        "incomplete_json_at_eof",
        "malformed_json_unknown_termination",
        "schema_rejection",
        "semantic_rejection",
        "generation_truncated",
    }
)


def _public_inference_provenance(
    value: object,
    *,
    within_validation: bool = False,
    path: tuple[str, ...] = (),
) -> object:
    """Remove private fields, local paths, and request edits from public provenance."""
    if isinstance(value, Mapping):
        result: dict[str, object] = {}
        for key, item in value.items():
            if not isinstance(key, str):
                continue
            normalized = key.lower()
            if (
                normalized in _PUBLIC_INFERENCE_SECRET_KEYS
                or normalized.endswith("_path")
                or (
                    within_validation
                    and normalized in _PUBLIC_INFERENCE_PRIVATE_VALIDATION_KEYS
                )
                or (
                    path == ("request", "scene_planning")
                    and normalized in _PUBLIC_INFERENCE_PRIVATE_PLANNING_KEYS
                )
            ):
                continue
            result[key] = _public_inference_provenance(
                item,
                within_validation=(within_validation or normalized == "validation"),
                path=(*path, normalized),
            )
        return result
    if isinstance(value, (list, tuple)):
        return [
            _public_inference_provenance(
                item,
                within_validation=within_validation,
                path=path,
            )
            for item in value
        ]
    if value is None or isinstance(value, (int, float, bool, str)):
        return value
    return None


def _persisted_workflow_approval(value: object) -> Mapping[str, object]:
    """Return the ComfyUI T07 pin persisted with the admitted adapter config."""
    try:
        configuration = json.loads(str(value))
    except (TypeError, ValueError) as error:
        raise BackendEvidenceError(
            "persisted ComfyUI adapter configuration is not valid JSON"
        ) from error
    if (
        not isinstance(configuration, Mapping)
        or configuration.get("backend_kind") != COMFYUI_RESOLVED_BACKEND_KIND
        or not isinstance(configuration.get("workflow_approval"), Mapping)
    ):
        raise BackendEvidenceError(
            "persisted ComfyUI adapter configuration has no workflow approval pin"
        )
    return configuration["workflow_approval"]


def _validate_persisted_comfyui_privacy_configuration(
    record: Mapping[str, object], adapter_configuration_json: object
) -> None:
    """Bind stored privacy evidence to the adapter configuration that admitted it."""

    evidence = record.get("privacy_evidence")
    if not isinstance(evidence, Mapping):
        return
    try:
        configuration = json.loads(str(adapter_configuration_json))
    except (TypeError, ValueError) as error:
        raise BackendEvidenceError(
            "persisted ComfyUI adapter configuration is not valid JSON"
        ) from error
    if not isinstance(configuration, Mapping):
        raise BackendEvidenceError(
            "persisted ComfyUI adapter configuration must be an object"
        )
    configuration_version = configuration.get("configuration_version")
    if (
        not isinstance(configuration_version, str)
        or configuration_version
        not in COMFYUI_SUPPORTED_PRIVACY_CONFIGURATION_VERSIONS
    ):
        raise BackendEvidenceError(
            "persisted ComfyUI configuration version is unsupported"
        )
    if evidence.get("configuration_version") != configuration_version:
        raise BackendEvidenceError(
            "resolved privacy evidence configuration version does not match "
            "persisted adapter configuration"
        )
    if (
        record.get("schema_version")
        == backend_provenance.COMFYUI_PENDING_VERIFICATION_SCHEMA_VERSION
        and configuration_version != COMFYUI_CONFIGURATION_VERSION
    ):
        raise BackendEvidenceError(
            "new ComfyUI execution requires the v3 approval configuration"
        )
_WRITER_EPOCH = 11
_WRITER_EPOCH_FUNCTION = "media_generation_writer_epoch"
_CURRENT_SCHEMA_VERSION = 19
_METAL_RESTART_RECOVERY_SCHEMA = "media-generation.metal-restart-recovery"
_METAL_RESTART_RECOVERY_VERSION = 1
_METAL_RESTART_RECOVERY_REASON = "verified host restart"
_METAL_RESTART_TERMINAL_STATES = frozenset({"ambiguous", "canceled", "failed", "succeeded"})


def _is_digest(value: object) -> bool:
    return (
        isinstance(value, str) and len(value) == 64
        and all(character in "0123456789abcdef" for character in value)
    )


def _validate_legacy_observation(observed: dict[str, object]) -> None:
    validate_observed_record(observed)
    if observed["schema_version"] != backend_provenance.RECORD_SCHEMA_VERSION:
        raise BackendEvidenceError("legacy execution requires a legacy observation version")


def _persisted_metal_configuration(
    adapter_id: object, configuration_json: object,
) -> dict[str, object] | None:
    if adapter_id != NATIVE_IMAGE_ADAPTER_ID:
        return None
    try:
        configuration = json.loads(str(configuration_json))
    except (TypeError, ValueError):
        return None
    if isinstance(configuration, dict) and "metal_envelope" in configuration:
        return configuration
    return None


def _bind_metal_resolved_selection(
    record: dict[str, object], adapter_id: object, configuration_json: object,
) -> None:
    """Match structured Metal evidence and pinned argv paths to the admitted candidate."""
    selected = _persisted_metal_configuration(adapter_id, configuration_json)
    is_metal = record["schema_version"] == backend_provenance.METAL_RESOLVED_RECORD_SCHEMA_VERSION
    if not is_metal and selected is None:
        return
    mismatch = "resolved execution does not match the selected Metal configuration"
    if selected is None or not is_metal:
        raise BackendEvidenceError(mismatch)
    if any(
        record[key] != selected.get(key) for key in (
            "backend_kind", "invocation_contract", "cli_contract", "candidate_id",
            "declaration_sha256", "recipe", "adapters", "privacy",
        )
    ):
        raise BackendEvidenceError(mismatch)

    engine = selected.get("engine")
    observed_engine = record["engine"]
    if not isinstance(engine, dict) or any(
        engine.get(key) != value for key, value in observed_engine.items()
    ):
        raise BackendEvidenceError(mismatch)
    executable = engine.get("executable")
    envelope = selected.get("metal_envelope")
    if not isinstance(executable, dict) or not isinstance(envelope, dict):
        raise BackendEvidenceError(mismatch)
    relative = executable.get("path")
    executable_parts = Path(relative).parts if isinstance(relative, str) else ()
    options = envelope.get("argv")
    argv = record["argv"]
    if (
        not executable_parts or not isinstance(options, list) or not options
        or Path(argv[0]).parts[-len(executable_parts):] != executable_parts
        or executable.get("sha256") != observed_engine["executable_sha256"]
        or argv[1:1 + len(options)] != options
    ):
        raise BackendEvidenceError(mismatch)

    operations = selected.get("operations")
    declared = selected.get("components")
    operation_name = "edit" if record["conditioning"][0]["role"] == "source" else "generate"
    operation = operations.get(operation_name) if isinstance(operations, dict) else None
    if not isinstance(operation, dict) or not isinstance(declared, list):
        raise BackendEvidenceError(mismatch)
    roles = operation.get("required_roles")
    components = record["components"]
    if (
        [component["role"] for component in components] != roles
        or any(component not in declared for component in components)
    ):
        raise BackendEvidenceError(mismatch)
    paths = envelope.get("component_paths")
    if not isinstance(paths, dict):
        raise BackendEvidenceError(mismatch)
    for index, component in enumerate(components):
        selected_path = paths.get(component["role"])
        parts = Path(selected_path).parts if isinstance(selected_path, str) else ()
        argument_path = argv[len(options) + 2 + 2 * index]
        if not parts or Path(argument_path).parts[-len(parts):] != parts:
            raise BackendEvidenceError(mismatch)


_WRITER_GUARDS = (
    ("scenes", "INSERT"),
    ("scenes", "UPDATE"),
    ("scenes", "DELETE"),
    ("scene_revisions", "INSERT"),
    ("scene_revisions", "UPDATE"),
    ("scene_revisions", "DELETE"),
    ("generation_scene_bindings", "INSERT"),
    ("generation_scene_bindings", "UPDATE"),
    ("generation_scene_bindings", "DELETE"),
    ("characters", "INSERT"),
    ("characters", "UPDATE"),
    ("characters", "DELETE"),
    ("character_revisions", "INSERT"),
    ("character_revisions", "UPDATE"),
    ("character_revisions", "DELETE"),
    ("character_revision_references", "INSERT"),
    ("character_revision_references", "UPDATE"),
    ("character_revision_references", "DELETE"),
    ("project_characters", "INSERT"),
    ("project_characters", "UPDATE"),
    ("project_characters", "DELETE"),
    ("generation_requests", "INSERT"),
    ("generation_jobs", "INSERT"),
    ("generation_jobs", "UPDATE"),
    ("generation_attempts", "INSERT"),
    ("generation_attempts", "UPDATE"),
    ("inference_requests", "INSERT"),
    ("inference_attempt_results", "INSERT"),
    ("generation_artifacts", "INSERT"),
    ("artifact_edges", "INSERT"),
    ("artifact_publications", "INSERT"),
    ("artifact_publications", "UPDATE"),
    ("artifact_integrity", "INSERT"),
    ("artifact_integrity", "UPDATE"),
    ("execution_admissions", "INSERT"),
    ("execution_admissions", "UPDATE"),
    ("backend_executions", "INSERT"),
    ("backend_executions", "UPDATE"),
    ("execution_cancellations", "INSERT"),
    ("execution_cancellations", "UPDATE"),
("generation_batches", "INSERT"),
("generation_batches", "UPDATE"),
("generation_batch_slots", "INSERT"),
("generation_batch_slots", "UPDATE"),
    ("projects", "INSERT"),
    ("project_references", "INSERT"),
    ("web_owner_credentials", "INSERT"),
    ("web_owner_credentials", "UPDATE"),
    ("web_sessions", "INSERT"),
    ("web_sessions", "DELETE"),
    ("web_batch_operation_tombstones", "INSERT"),
    ("web_batch_operation_tombstones", "UPDATE"),
    ("web_batch_operation_tombstones", "DELETE"),
)


_EXECUTION_JOBS_DDL = """CREATE TABLE execution_jobs (
    job_id TEXT PRIMARY KEY,
    workload_kind TEXT NOT NULL CHECK (workload_kind IN ('generation','inference')),
    status TEXT NOT NULL CHECK (status IN (
        'queued','running','succeeded','failed','canceled','ambiguous')),
    max_attempts INTEGER NOT NULL CHECK (max_attempts >= 1),
    containment_contract TEXT,
    privacy_compliance_json TEXT NOT NULL,
    fence_epoch INTEGER NOT NULL DEFAULT 0 CHECK (fence_epoch >= 0),
    current_attempt_id TEXT REFERENCES execution_attempts(attempt_id),
    retry_eligible INTEGER NOT NULL DEFAULT 0 CHECK (retry_eligible IN (0,1)),
    failure_message TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
)"""

_EXECUTION_ATTEMPTS_DDL = """CREATE TABLE execution_attempts (
    attempt_id TEXT PRIMARY KEY,
    job_id TEXT NOT NULL REFERENCES execution_jobs(job_id),
    attempt_number INTEGER NOT NULL CHECK (attempt_number >= 1),
    status TEXT NOT NULL CHECK (status IN (
        'running','succeeded','failed','canceled','ambiguous')),
    owner_id TEXT,
    claim_epoch INTEGER NOT NULL DEFAULT 0 CHECK (claim_epoch >= 0),
    heartbeat_at TEXT,
    lease_expires_at TEXT,
    process_contained INTEGER
        CHECK (process_contained IS NULL OR process_contained IN (0,1)),
    containment_contract TEXT,
    failure_class TEXT CHECK (failure_class IS NULL OR failure_class IN (
        'retryable','terminal','canceled','ambiguous','crash')),
    termination_proven INTEGER NOT NULL DEFAULT 0
        CHECK (termination_proven IN (0,1)),
    launch_evidence_json TEXT,
    launch_evidence_at TEXT,
    observation_evidence_json TEXT,
    observation_evidence_at TEXT,
    recovery_evidence_json TEXT,
    completed_at TEXT,
    CHECK ((launch_evidence_json IS NULL) = (launch_evidence_at IS NULL)),
    CHECK ((observation_evidence_json IS NULL) = (observation_evidence_at IS NULL)),
    CHECK (observation_evidence_json IS NULL OR launch_evidence_json IS NOT NULL),
    CHECK (recovery_evidence_json IS NULL OR (status != 'running' AND completed_at IS NOT NULL)),
    UNIQUE (job_id, attempt_number),
    UNIQUE (job_id, attempt_id)
)"""

_BACKEND_EXECUTIONS_DDL = """CREATE TABLE backend_executions (
    attempt_id TEXT PRIMARY KEY REFERENCES execution_attempts(attempt_id),
    job_id TEXT NOT NULL REFERENCES execution_jobs(job_id),
    backend_kind TEXT NOT NULL CHECK (length(backend_kind) BETWEEN 1 AND 64),
    candidate_id TEXT NOT NULL CHECK (
        length(candidate_id) = 71 AND substr(candidate_id, 1, 7) = 'sha256:'),
    resolved_json TEXT NOT NULL,
    resolved_digest TEXT NOT NULL CHECK (length(resolved_digest) = 64),
    resolved_at TEXT NOT NULL,
    launch_json TEXT,
    launch_at TEXT,
    observed_json TEXT,
    observed_at TEXT,
    state TEXT NOT NULL CHECK (state IN ('resolved','launched','observed')),
    CHECK ((state = 'resolved' AND launch_json IS NULL AND launch_at IS NULL
            AND observed_json IS NULL AND observed_at IS NULL)
        OR (state = 'launched' AND launch_json IS NOT NULL AND launch_at IS NOT NULL
            AND observed_json IS NULL AND observed_at IS NULL)
        OR (state = 'observed' AND launch_json IS NOT NULL AND launch_at IS NOT NULL
            AND observed_json IS NOT NULL AND observed_at IS NOT NULL))
)"""

_BACKEND_EXECUTIONS_STAGE_INSERT_DDL = """CREATE TRIGGER backend_executions_stage_insert
BEFORE INSERT ON backend_executions
WHEN NEW.state != 'resolved' OR NEW.launch_json IS NOT NULL
    OR NEW.launch_at IS NOT NULL OR NEW.observed_json IS NOT NULL
    OR NEW.observed_at IS NOT NULL
BEGIN
    SELECT RAISE(ABORT, 'backend execution must start in resolved state');
END"""

_BACKEND_EXECUTIONS_STAGE_TRANSITION_DDL = """CREATE TRIGGER backend_executions_stage_transition
BEFORE UPDATE ON backend_executions
BEGIN
    SELECT RAISE(ABORT, 'backend execution resolved evidence is immutable')
    WHERE NEW.attempt_id IS NOT OLD.attempt_id
       OR NEW.job_id IS NOT OLD.job_id
       OR NEW.backend_kind IS NOT OLD.backend_kind
       OR NEW.candidate_id IS NOT OLD.candidate_id
       OR NEW.resolved_json IS NOT OLD.resolved_json
       OR NEW.resolved_digest IS NOT OLD.resolved_digest
       OR NEW.resolved_at IS NOT OLD.resolved_at;
    SELECT RAISE(ABORT, 'backend execution stage transition is invalid')
    WHERE NOT ((OLD.state = 'resolved' AND NEW.state = 'launched'
            AND NEW.launch_json IS NOT NULL AND NEW.launch_at IS NOT NULL
            AND NEW.observed_json IS NULL AND NEW.observed_at IS NULL)
        OR (OLD.state = 'launched' AND NEW.state = 'observed'
            AND NEW.launch_json IS OLD.launch_json
            AND NEW.launch_at IS OLD.launch_at
            AND NEW.observed_json IS NOT NULL
            AND NEW.observed_at IS NOT NULL));
END"""

_BACKEND_EXECUTIONS_IMMUTABLE_DELETE_DDL = """CREATE TRIGGER backend_executions_immutable_delete
BEFORE DELETE ON backend_executions
BEGIN
    SELECT RAISE(ABORT, 'backend execution evidence is immutable');
END"""

_EXECUTION_RESOURCE_DDL = """CREATE TABLE execution_resource (
    id INTEGER PRIMARY KEY CHECK (id = 1),
    state TEXT NOT NULL CHECK (state IN ('available','claimed','quarantined')),
    job_id TEXT,
    attempt_id TEXT,
    owner_id TEXT,
    reason TEXT,
    updated_at TEXT NOT NULL
)"""

_ARTIFACT_PUBLICATION_AUTHORITY_DDL = """CREATE TABLE artifact_publication_authority (
    publication_id TEXT PRIMARY KEY REFERENCES artifact_publications(publication_id),
    job_id TEXT NOT NULL REFERENCES execution_jobs(job_id),
    attempt_id TEXT NOT NULL REFERENCES execution_attempts(attempt_id),
    owner_id TEXT,
    claim_epoch INTEGER NOT NULL CHECK (claim_epoch >= 0),
    created_at TEXT NOT NULL
)"""

_EXECUTION_ADMISSIONS_DDL = """CREATE TABLE execution_admissions (
    job_id TEXT PRIMARY KEY REFERENCES execution_jobs(job_id),
    admission_profile_json TEXT NOT NULL,
    workload_demand_json TEXT NOT NULL,
    decision TEXT NOT NULL CHECK (decision IN (
'queued','not_required','blocked','denied','reserved','released','quarantined','canceled'
    )),
    decision_reason TEXT NOT NULL,
    profile_fingerprint TEXT,
    required_bytes_json TEXT NOT NULL,
    unknown_reasons_json TEXT NOT NULL,
    reserved_bytes_json TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
)"""

_EXECUTION_JOBS_QUEUED_INDEX_DDL = """CREATE INDEX execution_jobs_queued_idx
    ON execution_jobs(status, created_at, job_id)"""

_EXECUTION_ATTEMPTS_RUNNING_INDEX_DDL = """CREATE INDEX execution_attempts_running_idx
    ON execution_attempts(job_id, status)"""

_EXECUTION_ADMISSIONS_DISPATCH_INDEX_DDL = """CREATE INDEX execution_admissions_dispatch_idx
    ON execution_admissions(decision, created_at, job_id)"""

_BACKEND_EXECUTIONS_JOB_INDEX_DDL = """CREATE INDEX backend_executions_job_idx
    ON backend_executions(job_id, resolved_at)"""

_GENERATION_REQUESTS_DDL = """CREATE TABLE generation_requests (
    request_id TEXT PRIMARY KEY,
    canonical_json TEXT NOT NULL,
    request_digest TEXT NOT NULL,
    created_at TEXT NOT NULL
)"""

_GENERATION_JOBS_DDL = """CREATE TABLE generation_jobs (
    job_id TEXT PRIMARY KEY REFERENCES execution_jobs(job_id),
    web_owned INTEGER NOT NULL DEFAULT 0 CHECK(web_owned IN (0,1)),
    web_operation_key TEXT,
    elevated INTEGER NOT NULL DEFAULT 0 CHECK(elevated IN (0,1)),
    retry_grant TEXT REFERENCES execution_attempts(attempt_id),
    request_id TEXT NOT NULL UNIQUE REFERENCES generation_requests(request_id),
    idempotency_key TEXT NOT NULL UNIQUE,
    request_digest TEXT NOT NULL,
    status TEXT NOT NULL CHECK (status IN ('running', 'succeeded', 'failed')),
    adapter_id TEXT NOT NULL,
    adapter_configuration_json TEXT NOT NULL,
    resolved_prompt TEXT NOT NULL,
    resolved_seed INTEGER NOT NULL,
    validated_reference_ids_json TEXT NOT NULL,
    output_slot TEXT NOT NULL,
    output_slot_id TEXT NOT NULL UNIQUE,
    effective_parameters_json TEXT NOT NULL,
    resolved_plan_json TEXT NOT NULL,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
)"""

_GENERATION_ATTEMPTS_DDL = """CREATE TABLE generation_attempts (
    attempt_id TEXT PRIMARY KEY,
    job_id TEXT NOT NULL REFERENCES generation_jobs(job_id),
    attempt_number INTEGER NOT NULL,
    status TEXT NOT NULL CHECK (status IN ('running', 'succeeded', 'failed')),
    adapter_id TEXT NOT NULL,
    started_at TEXT NOT NULL,
    finished_at TEXT,
    error_message TEXT,
    UNIQUE (job_id, attempt_number),
    UNIQUE (job_id, attempt_id),
    FOREIGN KEY (job_id, attempt_id)
        REFERENCES execution_attempts(job_id, attempt_id)
)"""

_INFERENCE_REQUESTS_DDL = """CREATE TABLE inference_requests (
    job_id TEXT PRIMARY KEY REFERENCES execution_jobs(job_id),
    idempotency_key TEXT NOT NULL UNIQUE,
    adapter_id TEXT NOT NULL,
    adapter_configuration_json TEXT NOT NULL,
    resolved_working_directory TEXT NOT NULL,
    request_json TEXT NOT NULL,
    request_digest TEXT NOT NULL CHECK (length(request_digest) = 64),
    deadline_at TEXT NOT NULL,
    created_at TEXT NOT NULL
)"""

_INFERENCE_ATTEMPT_RESULTS_DDL = """CREATE TABLE inference_attempt_results (
    attempt_id TEXT PRIMARY KEY,
    job_id TEXT NOT NULL REFERENCES inference_requests(job_id),
    outcome TEXT NOT NULL CHECK (outcome IN (
        'succeeded','refused','calibration_succeeded','invalid_output','repair_exhausted','response_cap_exceeded',
        'runtime_failure','timeout','canceled')),
    completion_reason TEXT NOT NULL CHECK (completion_reason IN (
        'end_of_sequence','stop_sequence','token_limit','unknown')),
    response_bytes BLOB NOT NULL,
    response_size INTEGER NOT NULL CHECK (response_size >= length(response_bytes)),
    response_sha256 TEXT NOT NULL CHECK (length(response_sha256) = 64),
    validation_json TEXT NOT NULL,
    result_json TEXT,
    repair_eligible INTEGER NOT NULL CHECK (repair_eligible IN (0,1)),
    created_at TEXT NOT NULL,
    CHECK ((outcome IN ('succeeded','refused') AND result_json IS NOT NULL
            AND repair_eligible = 0)
        OR (outcome NOT IN ('succeeded','refused') AND result_json IS NULL)),
    FOREIGN KEY (job_id, attempt_id)
        REFERENCES execution_attempts(job_id, attempt_id)
)"""

_GENERATION_ARTIFACTS_DDL = """CREATE TABLE generation_artifacts (
    artifact_id TEXT PRIMARY KEY,
    job_id TEXT REFERENCES generation_jobs(job_id),
    attempt_id TEXT REFERENCES generation_attempts(attempt_id),
    output_slot_id TEXT,
    path TEXT NOT NULL UNIQUE,
    media_type TEXT NOT NULL,
    image_format TEXT NOT NULL,
    width INTEGER NOT NULL,
    height INTEGER NOT NULL,
    file_size INTEGER NOT NULL,
    sha256 TEXT NOT NULL,
    created_at TEXT NOT NULL,
    origin TEXT NOT NULL CHECK (origin IN ('generated', 'imported')),
    import_provenance_json TEXT,
    CHECK ((origin = 'generated' AND job_id IS NOT NULL
        AND attempt_id IS NOT NULL AND output_slot_id IS NOT NULL
        AND import_provenance_json IS NULL)
        OR (origin = 'imported' AND job_id IS NULL
        AND attempt_id IS NULL AND output_slot_id IS NULL
        AND import_provenance_json IS NOT NULL)),
    UNIQUE (job_id, output_slot_id),
    FOREIGN KEY (job_id, attempt_id)
        REFERENCES generation_attempts(job_id, attempt_id)
)"""

_PROJECTS_DDL = """CREATE TABLE projects (
    project_id TEXT PRIMARY KEY,
    name TEXT NOT NULL CHECK (length(trim(name)) BETWEEN 1 AND 120),
    created_at TEXT NOT NULL
)"""

_PROJECT_REFERENCES_DDL = """CREATE TABLE project_references (
    project_id TEXT NOT NULL REFERENCES projects(project_id),
    artifact_id TEXT NOT NULL REFERENCES generation_artifacts(artifact_id),
    created_at TEXT NOT NULL,
    PRIMARY KEY (project_id, artifact_id)
)"""

_WEB_OWNER_CREDENTIALS_DDL = """CREATE TABLE web_owner_credentials (
    singleton_id INTEGER PRIMARY KEY CHECK (singleton_id = 1),
    password_hash TEXT NOT NULL,
    credential_version INTEGER NOT NULL CHECK (credential_version >= 1),
    updated_at TEXT NOT NULL
)"""

_WEB_SESSIONS_DDL = """CREATE TABLE web_sessions (
    token_hash TEXT PRIMARY KEY CHECK (length(token_hash) = 64),
    csrf_token TEXT NOT NULL,
    credential_version INTEGER NOT NULL CHECK (credential_version >= 1),
    created_at TEXT NOT NULL,
    expires_at TEXT NOT NULL CHECK (expires_at > created_at)
)"""

_ARTIFACT_EDGES_DDL = """CREATE TABLE artifact_edges (
    source_id TEXT NOT NULL REFERENCES generation_artifacts(artifact_id),
    target_id TEXT NOT NULL REFERENCES generation_artifacts(artifact_id),
    role TEXT NOT NULL CHECK (
        role IN ('reference','source','derivation','inspiration')),
    position INTEGER NOT NULL CHECK (position >= 0),
    CHECK (source_id != target_id),
    PRIMARY KEY (target_id, position),
    UNIQUE (source_id, target_id, role)
)"""

_ARTIFACT_PUBLICATIONS_DDL = """CREATE TABLE artifact_publications (
    publication_id TEXT PRIMARY KEY,
    artifact_id TEXT NOT NULL UNIQUE,
    root TEXT NOT NULL,
    root_dev INTEGER NOT NULL,
    root_ino INTEGER NOT NULL,
    root_token TEXT NOT NULL,
    stage_name TEXT NOT NULL UNIQUE,
    stage_dev INTEGER,
    stage_ino INTEGER,
    final_name TEXT,
    state TEXT NOT NULL CHECK (
        state IN ('allocated','ready','committed','abandoned')),
    job_id TEXT,
    attempt_id TEXT,
    artifact_json TEXT,
    sources_json TEXT NOT NULL,
    created_at TEXT NOT NULL,
    error TEXT,
    project_id TEXT REFERENCES projects(project_id),
    reference_import_id TEXT,
    request_sha256 TEXT CHECK (
        request_sha256 IS NULL OR length(request_sha256) = 64
    ),
    CHECK ((reference_import_id IS NULL AND request_sha256 IS NULL)
        OR (project_id IS NOT NULL AND reference_import_id IS NOT NULL
            AND request_sha256 IS NOT NULL))
)"""

_ARTIFACT_INTEGRITY_DDL = """CREATE TABLE artifact_integrity (
    artifact_id TEXT PRIMARY KEY REFERENCES generation_artifacts(artifact_id),
    status TEXT NOT NULL CHECK (status IN ('ok','missing','corrupt')),
    checked_at TEXT NOT NULL,
    detail TEXT
)"""

_GENERATION_BATCHES_DDL = """CREATE TABLE generation_batches (
    batch_id TEXT PRIMARY KEY,
    batch_key TEXT NOT NULL UNIQUE,
    web_project_id TEXT,
    web_operation_key TEXT,
    web_intent_digest TEXT,
    manifest_json TEXT NOT NULL,
    manifest_digest TEXT NOT NULL CHECK (length(manifest_digest) = 64),
    execution_identity_json TEXT NOT NULL,
    max_attempts INTEGER NOT NULL CHECK (max_attempts >= 1),
    coordinator_state TEXT NOT NULL CHECK (coordinator_state IN (
        'planned','running','complete','partial','failed','attention_required')),
    claim_owner TEXT,
    claim_epoch INTEGER NOT NULL DEFAULT 0 CHECK (claim_epoch >= 0),
    claim_expires_at TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    CHECK ((claim_owner IS NULL AND claim_expires_at IS NULL)
        OR (claim_owner IS NOT NULL AND claim_expires_at IS NOT NULL))
)"""

_GENERATION_BATCH_SLOTS_DDL = """CREATE TABLE generation_batch_slots (
    slot_id TEXT PRIMARY KEY,
    batch_id TEXT NOT NULL REFERENCES generation_batches(batch_id),
    ordinal INTEGER NOT NULL CHECK (ordinal >= 0),
    output_slot TEXT NOT NULL,
    request_json TEXT NOT NULL,
    request_digest TEXT NOT NULL CHECK (length(request_digest) = 64),
    idempotency_key TEXT NOT NULL UNIQUE,
    admission_profile_json TEXT,
    workload_demand_json TEXT,
    max_attempts INTEGER NOT NULL CHECK (max_attempts >= 1),
    coordinator_state TEXT NOT NULL CHECK (coordinator_state IN (
        'planned','accepted','succeeded','failed','canceled','attention_required')),
    service_job_id TEXT UNIQUE REFERENCES generation_jobs(job_id),
    service_request_id TEXT REFERENCES generation_requests(request_id),
    output_slot_id TEXT REFERENCES generation_jobs(output_slot_id),
    artifact_id TEXT REFERENCES generation_artifacts(artifact_id),
    detail TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    UNIQUE (batch_id, ordinal),
    CHECK ((admission_profile_json IS NULL AND workload_demand_json IS NULL)
        OR (admission_profile_json IS NOT NULL AND workload_demand_json IS NOT NULL))
)"""

_WEB_BATCH_OPERATION_TOMBSTONES_DDL = """CREATE TABLE web_batch_operation_tombstones (
    project_id TEXT NOT NULL REFERENCES projects(project_id),
    operation_key TEXT NOT NULL,
    PRIMARY KEY (project_id, operation_key)
)"""

_GENERATION_ARTIFACTS_JOB_INDEX_DDL = """CREATE INDEX generation_artifacts_job_idx
    ON generation_artifacts(job_id)"""

_PROJECT_REFERENCE_IMPORT_INDEX_DDL = (
    """CREATE UNIQUE INDEX project_reference_imports_unique_idx
    ON artifact_publications(project_id, reference_import_id)
    WHERE project_id IS NOT NULL AND reference_import_id IS NOT NULL"""
)

_GENERATION_BATCH_SLOTS_ORDER_INDEX_DDL = """CREATE INDEX generation_batch_slots_order_idx
    ON generation_batch_slots(batch_id, ordinal)"""

_GENERATION_BATCHES_IDENTITY_IMMUTABLE_DDL = """CREATE TRIGGER generation_batches_identity_immutable
BEFORE UPDATE ON generation_batches
BEGIN
    SELECT RAISE(ABORT, 'generation batch identity is immutable')
    WHERE NEW.batch_id IS NOT OLD.batch_id
    OR NEW.batch_key IS NOT OLD.batch_key
    OR NEW.web_project_id IS NOT OLD.web_project_id
    OR NEW.web_operation_key IS NOT OLD.web_operation_key
    OR NEW.web_intent_digest IS NOT OLD.web_intent_digest
    OR NEW.manifest_json IS NOT OLD.manifest_json
    OR NEW.manifest_digest IS NOT OLD.manifest_digest
    OR NEW.execution_identity_json IS NOT OLD.execution_identity_json
    OR NEW.max_attempts IS NOT OLD.max_attempts
    OR NEW.created_at IS NOT OLD.created_at;
END"""

_GENERATION_BATCHES_IMMUTABLE_DELETE_DDL = """CREATE TRIGGER generation_batches_immutable_delete
BEFORE DELETE ON generation_batches
BEGIN
    SELECT RAISE(ABORT, 'generation batches are immutable');
END"""

_GENERATION_BATCH_SLOTS_IDENTITY_IMMUTABLE_DDL = """CREATE TRIGGER generation_batch_slots_identity_immutable
BEFORE UPDATE ON generation_batch_slots
BEGIN
    SELECT RAISE(ABORT, 'generation batch slot identity is immutable')
    WHERE NEW.slot_id IS NOT OLD.slot_id
    OR NEW.batch_id IS NOT OLD.batch_id
    OR NEW.ordinal IS NOT OLD.ordinal
    OR NEW.output_slot IS NOT OLD.output_slot
    OR NEW.request_json IS NOT OLD.request_json
    OR NEW.request_digest IS NOT OLD.request_digest
    OR NEW.idempotency_key IS NOT OLD.idempotency_key
    OR NEW.admission_profile_json IS NOT OLD.admission_profile_json
    OR NEW.workload_demand_json IS NOT OLD.workload_demand_json
    OR NEW.max_attempts IS NOT OLD.max_attempts
    OR NEW.created_at IS NOT OLD.created_at;
END"""

_GENERATION_BATCH_SLOTS_IMMUTABLE_DELETE_DDL = """CREATE TRIGGER generation_batch_slots_immutable_delete
BEFORE DELETE ON generation_batch_slots
BEGIN
    SELECT RAISE(ABORT, 'generation batch slots are immutable');
END"""

_GENERATION_REQUESTS_IMMUTABLE_UPDATE_DDL = """CREATE TRIGGER generation_requests_immutable_update
BEFORE UPDATE ON generation_requests
BEGIN
    SELECT RAISE(ABORT, 'generation requests are immutable');
END"""

_GENERATION_REQUESTS_IMMUTABLE_DELETE_DDL = """CREATE TRIGGER generation_requests_immutable_delete
BEFORE DELETE ON generation_requests
BEGIN
    SELECT RAISE(ABORT, 'generation requests are immutable');
END"""

_INFERENCE_REQUESTS_IMMUTABLE_UPDATE_DDL = """CREATE TRIGGER inference_requests_immutable_update
BEFORE UPDATE ON inference_requests
BEGIN
    SELECT RAISE(ABORT, 'inference requests are immutable');
END"""

_INFERENCE_REQUESTS_IMMUTABLE_DELETE_DDL = """CREATE TRIGGER inference_requests_immutable_delete
BEFORE DELETE ON inference_requests
BEGIN
    SELECT RAISE(ABORT, 'inference requests are immutable');
END"""

_INFERENCE_RESULTS_IMMUTABLE_UPDATE_DDL = """CREATE TRIGGER inference_attempt_results_immutable_update
BEFORE UPDATE ON inference_attempt_results
BEGIN
    SELECT RAISE(ABORT, 'inference attempt results are immutable');
END"""

_INFERENCE_RESULTS_IMMUTABLE_DELETE_DDL = """CREATE TRIGGER inference_attempt_results_immutable_delete
BEFORE DELETE ON inference_attempt_results
BEGIN
    SELECT RAISE(ABORT, 'inference attempt results are immutable');
END"""

_GENERATION_ARTIFACTS_IMMUTABLE_UPDATE_DDL = """CREATE TRIGGER generation_artifacts_immutable_update
BEFORE UPDATE ON generation_artifacts
BEGIN
    SELECT RAISE(ABORT, 'generation artifacts are immutable');
END"""

_GENERATION_ARTIFACTS_IMMUTABLE_DELETE_DDL = """CREATE TRIGGER generation_artifacts_immutable_delete
BEFORE DELETE ON generation_artifacts
BEGIN
    SELECT RAISE(ABORT, 'generation artifacts are immutable');
END"""

_ARTIFACT_EDGES_ACYCLIC_DDL = """CREATE TRIGGER artifact_edges_acyclic
BEFORE INSERT ON artifact_edges
BEGIN
    SELECT RAISE(ABORT, 'artifact lineage cycle') WHERE EXISTS (
        WITH RECURSIVE descendants(id) AS (
            SELECT target_id FROM artifact_edges
            WHERE source_id = NEW.target_id
            UNION
            SELECT e.target_id FROM artifact_edges e JOIN descendants d
                ON e.source_id = d.id
        )
        SELECT 1 FROM descendants WHERE id = NEW.source_id
    );
END"""

_ARTIFACT_EDGES_IMMUTABLE_UPDATE_DDL = """CREATE TRIGGER artifact_edges_immutable_update
BEFORE UPDATE ON artifact_edges
BEGIN
    SELECT RAISE(ABORT, 'artifact edges are immutable');
END"""

_ARTIFACT_EDGES_IMMUTABLE_DELETE_DDL = """CREATE TRIGGER artifact_edges_immutable_delete
BEFORE DELETE ON artifact_edges
BEGIN
    SELECT RAISE(ABORT, 'artifact edges are immutable');
END"""

_ARTIFACT_EDGES_SEALED_DDL = """CREATE TRIGGER artifact_edges_sealed
BEFORE INSERT ON artifact_edges
WHEN NOT EXISTS (
    SELECT 1 FROM artifact_publications
    WHERE artifact_id = NEW.target_id AND state = 'ready'
)
BEGIN
    SELECT RAISE(ABORT, 'artifact lineage is sealed');
END"""

_EXECUTION_CANCELLATIONS_DDL = """CREATE TABLE execution_cancellations (
    cancellation_id INTEGER PRIMARY KEY,
    job_id TEXT NOT NULL REFERENCES execution_jobs(job_id),
    attempt_id TEXT REFERENCES execution_attempts(attempt_id),
    claim_epoch INTEGER NOT NULL CHECK (claim_epoch >= 1),
    state TEXT NOT NULL CHECK (state IN ('requested','acknowledged','too_late')),
    requested_at TEXT,
    acknowledged_at TEXT,
    too_late_at TEXT,
    CHECK ((state = 'requested' AND requested_at IS NOT NULL
                AND acknowledged_at IS NULL AND too_late_at IS NULL)
        OR (state = 'acknowledged' AND acknowledged_at IS NOT NULL
                AND too_late_at IS NULL)
        OR (state = 'too_late' AND too_late_at IS NOT NULL
                AND acknowledged_at IS NULL)),
    UNIQUE (job_id, claim_epoch)
)"""

_EXECUTION_CANCELLATIONS_TRANSITION_DDL = """CREATE TRIGGER execution_cancellations_transition
BEFORE UPDATE ON execution_cancellations
BEGIN
    SELECT RAISE(ABORT, 'cancellation identity is immutable')
    WHERE NEW.cancellation_id IS NOT OLD.cancellation_id
       OR NEW.job_id IS NOT OLD.job_id
       OR NEW.attempt_id IS NOT OLD.attempt_id
       OR NEW.claim_epoch IS NOT OLD.claim_epoch
       OR NEW.requested_at IS NOT OLD.requested_at;
    SELECT RAISE(ABORT, 'cancellation transition is invalid')
    WHERE NOT (OLD.state = 'requested' AND NEW.state = 'acknowledged'
        AND OLD.acknowledged_at IS NULL AND NEW.acknowledged_at IS NOT NULL
        AND NEW.too_late_at IS NULL);
END"""

_EXECUTION_CANCELLATIONS_IMMUTABLE_DELETE_DDL = """CREATE TRIGGER execution_cancellations_immutable_delete
BEFORE DELETE ON execution_cancellations
BEGIN
    SELECT RAISE(ABORT, 'cancellation evidence is immutable');
END"""

_EXECUTION_ATTEMPTS_RECOVERY_INSERT_DDL = """CREATE TRIGGER execution_attempts_recovery_insert
BEFORE INSERT ON execution_attempts
BEGIN
    SELECT RAISE(ABORT, 'new attempts cannot carry recovery evidence')
    WHERE NEW.recovery_evidence_json IS NOT NULL;
    SELECT RAISE(ABORT, 'recovery evidence is write-once')
    WHERE EXISTS (
        SELECT 1 FROM execution_attempts AS attempts
        WHERE attempts.recovery_evidence_json IS NOT NULL
          AND (attempts.attempt_id = NEW.attempt_id
               OR (attempts.job_id = NEW.job_id AND attempts.attempt_number = NEW.attempt_number))
    );
END"""

_EXECUTION_ATTEMPTS_RECOVERY_UPDATE_DDL = f"""CREATE TRIGGER execution_attempts_recovery_update
BEFORE UPDATE OF recovery_evidence_json ON execution_attempts
WHEN NEW.recovery_evidence_json IS NOT OLD.recovery_evidence_json
BEGIN
    SELECT RAISE(ABORT, 'recovery evidence is write-once')
    WHERE OLD.recovery_evidence_json IS NOT NULL;
    SELECT RAISE(ABORT, 'invalid restart recovery evidence')
    WHERE json_valid(NEW.recovery_evidence_json) != 1;
    SELECT RAISE(ABORT, 'restart recovery evidence does not identify the attempt')
    WHERE json_extract(NEW.recovery_evidence_json, '$.schema') IS NOT '{_METAL_RESTART_RECOVERY_SCHEMA}'
       OR json_extract(NEW.recovery_evidence_json, '$.schema_version') IS NOT {_METAL_RESTART_RECOVERY_VERSION}
       OR json_extract(NEW.recovery_evidence_json, '$.job_id') IS NOT OLD.job_id
       OR json_extract(NEW.recovery_evidence_json, '$.attempt_id') IS NOT OLD.attempt_id
       OR json_extract(NEW.recovery_evidence_json, '$.owner_id') IS NOT OLD.owner_id
       OR json_extract(NEW.recovery_evidence_json, '$.claim_epoch') IS NOT OLD.claim_epoch;
    SELECT RAISE(ABORT, 'recovery evidence requires the quarantined terminal claim')
    WHERE {_WRITER_EPOCH_FUNCTION}() != {_WRITER_EPOCH}
       OR OLD.status = 'running' OR NEW.status IS NOT OLD.status
       OR NOT EXISTS (
          SELECT 1 FROM execution_jobs AS jobs
          JOIN execution_admissions AS admission ON admission.job_id = jobs.job_id
          JOIN execution_resource AS resource ON resource.id = 1
          WHERE jobs.job_id = OLD.job_id AND jobs.current_attempt_id = OLD.attempt_id
            AND jobs.workload_kind = 'generation'
            AND jobs.status IN ('ambiguous','canceled','failed','succeeded')
            AND jobs.fence_epoch = json_extract(NEW.recovery_evidence_json, '$.fence_epoch')
            AND jobs.retry_eligible = 0
            AND admission.decision = 'quarantined' AND resource.state = 'quarantined'
            AND resource.job_id = OLD.job_id AND resource.attempt_id = OLD.attempt_id
            AND resource.owner_id = OLD.owner_id
       );
END"""

_EXECUTION_ATTEMPTS_RECOVERY_DELETE_DDL = """CREATE TRIGGER execution_attempts_recovery_delete
BEFORE DELETE ON execution_attempts
WHEN OLD.recovery_evidence_json IS NOT NULL
BEGIN
    SELECT RAISE(ABORT, 'recovery evidence is write-once');
END"""

_EXECUTION_TABLE_DDL: dict[str, str] = {
    "execution_jobs": _EXECUTION_JOBS_DDL,
    "execution_attempts": _EXECUTION_ATTEMPTS_DDL,
    "execution_resource": _EXECUTION_RESOURCE_DDL,
    "artifact_publication_authority": _ARTIFACT_PUBLICATION_AUTHORITY_DDL,
    "execution_admissions": _EXECUTION_ADMISSIONS_DDL,
    "backend_executions": _BACKEND_EXECUTIONS_DDL,
    "execution_cancellations": _EXECUTION_CANCELLATIONS_DDL,
}


_CHARACTERS_DDL = """CREATE TABLE characters (
    character_id TEXT PRIMARY KEY,
    name TEXT NOT NULL CHECK (length(trim(name)) BETWEEN 1 AND 120),
    created_at TEXT NOT NULL,
    current_revision_id TEXT NOT NULL,
    FOREIGN KEY (character_id, current_revision_id)
        REFERENCES character_revisions(character_id, revision_id)
        DEFERRABLE INITIALLY DEFERRED
)"""

_CHARACTER_REVISIONS_DDL = """CREATE TABLE character_revisions (
    revision_id TEXT PRIMARY KEY,
    character_id TEXT NOT NULL REFERENCES characters(character_id),
    revision_number INTEGER NOT NULL CHECK (revision_number > 0),
    predecessor_revision_id TEXT,
    creation_project_id TEXT NOT NULL REFERENCES projects(project_id),
    created_at TEXT NOT NULL,
    attributes_json TEXT NOT NULL CHECK (json_valid(attributes_json)),
    snapshot_digest TEXT NOT NULL CHECK (
        length(snapshot_digest) = 64 AND snapshot_digest NOT GLOB '*[^0-9a-f]*'
    ),
    operation_key TEXT NOT NULL UNIQUE,
    operation_kind TEXT NOT NULL CHECK (operation_kind IN ('create', 'revise')),
    mutation_request_digest TEXT NOT NULL CHECK (
        length(mutation_request_digest) = 64
        AND mutation_request_digest NOT GLOB '*[^0-9a-f]*'
    ),
    CHECK (
        (revision_number = 1 AND predecessor_revision_id IS NULL)
        OR (revision_number > 1 AND predecessor_revision_id IS NOT NULL)
    ),
    UNIQUE (character_id, revision_number),
    UNIQUE (character_id, revision_id),
    FOREIGN KEY (character_id, predecessor_revision_id)
        REFERENCES character_revisions(character_id, revision_id)
        DEFERRABLE INITIALLY DEFERRED
)"""

_CHARACTER_REVISION_REFERENCES_DDL = """CREATE TABLE character_revision_references (
    revision_id TEXT NOT NULL REFERENCES character_revisions(revision_id),
    ordinal INTEGER NOT NULL CHECK (ordinal >= 0),
    artifact_id TEXT NOT NULL REFERENCES generation_artifacts(artifact_id),
    publication_project_id TEXT NOT NULL REFERENCES projects(project_id),
    artifact_digest TEXT NOT NULL CHECK (
        length(artifact_digest) = 64 AND artifact_digest NOT GLOB '*[^0-9a-f]*'
    ),
    role TEXT NOT NULL DEFAULT 'reference'
        CHECK (role IN ('reference', 'source')),
    label TEXT NOT NULL CHECK (length(trim(label)) > 0),
    preprocessing_json TEXT NOT NULL CHECK (json_valid(preprocessing_json)),
    PRIMARY KEY (revision_id, ordinal),
    UNIQUE (revision_id, artifact_id)
)"""

_PROJECT_CHARACTERS_DDL = """CREATE TABLE project_characters (
    project_id TEXT NOT NULL REFERENCES projects(project_id),
    character_id TEXT NOT NULL REFERENCES characters(character_id),
    linked_at TEXT NOT NULL,
    PRIMARY KEY (project_id, character_id)
)"""

_SCENES_DDL = """CREATE TABLE scenes (
    scene_id TEXT PRIMARY KEY,
    project_id TEXT NOT NULL REFERENCES projects(project_id),
    created_at TEXT NOT NULL,
    current_revision_id TEXT NOT NULL,
    UNIQUE (project_id, scene_id),
    FOREIGN KEY (scene_id, current_revision_id)
        REFERENCES scene_revisions(scene_id, revision_id)
        DEFERRABLE INITIALLY DEFERRED
)"""

_SCENE_REVISIONS_DDL = """CREATE TABLE scene_revisions (
    revision_id TEXT PRIMARY KEY,
    scene_id TEXT NOT NULL,
    project_id TEXT NOT NULL,
    revision_number INTEGER NOT NULL CHECK (revision_number > 0),
    predecessor_revision_id TEXT,
    parent_scene_id TEXT,
    character_id TEXT NOT NULL,
    character_revision_id TEXT NOT NULL,
    character_revision_digest TEXT NOT NULL CHECK (
        length(character_revision_digest) = 64
        AND character_revision_digest NOT GLOB '*[^0-9a-f]*'
    ),
    created_at TEXT NOT NULL,
    activity_state TEXT NOT NULL CHECK (activity_state IN ('inherit', 'replace', 'clear')),
    location_state TEXT NOT NULL CHECK (location_state IN ('inherit', 'replace', 'clear')),
    camera_state TEXT NOT NULL CHECK (camera_state IN ('inherit', 'replace', 'clear')),
    lighting_state TEXT NOT NULL CHECK (lighting_state IN ('inherit', 'replace', 'clear')),
    mood_state TEXT NOT NULL CHECK (mood_state IN ('inherit', 'replace', 'clear')),
    activity TEXT CHECK (activity IS NULL OR length(trim(activity)) > 0),
    location TEXT CHECK (location IS NULL OR length(trim(location)) > 0),
    camera TEXT CHECK (camera IS NULL OR length(trim(camera)) > 0),
    lighting TEXT CHECK (lighting IS NULL OR length(trim(lighting)) > 0),
    mood TEXT CHECK (mood IS NULL OR length(trim(mood)) > 0),
    snapshot_digest TEXT NOT NULL CHECK (
        length(snapshot_digest) = 64 AND snapshot_digest NOT GLOB '*[^0-9a-f]*'
    ),
    operation_key TEXT NOT NULL UNIQUE,
    operation_kind TEXT NOT NULL CHECK (operation_kind IN ('create', 'revise')),
    mutation_request_digest TEXT NOT NULL CHECK (
        length(mutation_request_digest) = 64
        AND mutation_request_digest NOT GLOB '*[^0-9a-f]*'
    ),
    CHECK (
        (activity_state = 'replace' AND activity IS NOT NULL)
        OR (activity_state IN ('inherit', 'clear') AND activity IS NULL)
    ),
    CHECK (
        (location_state = 'replace' AND location IS NOT NULL)
        OR (location_state IN ('inherit', 'clear') AND location IS NULL)
    ),
    CHECK (
        (camera_state = 'replace' AND camera IS NOT NULL)
        OR (camera_state IN ('inherit', 'clear') AND camera IS NULL)
    ),
    CHECK (
        (lighting_state = 'replace' AND lighting IS NOT NULL)
        OR (lighting_state IN ('inherit', 'clear') AND lighting IS NULL)
    ),
    CHECK (
        (mood_state = 'replace' AND mood IS NOT NULL)
        OR (mood_state IN ('inherit', 'clear') AND mood IS NULL)
    ),
    CHECK (
        (revision_number = 1 AND predecessor_revision_id IS NULL
            AND operation_kind = 'create')
        OR (revision_number > 1 AND predecessor_revision_id IS NOT NULL
            AND operation_kind = 'revise')
    ),
    UNIQUE (scene_id, revision_number),
    UNIQUE (scene_id, revision_id),
    FOREIGN KEY (project_id, scene_id)
        REFERENCES scenes(project_id, scene_id)
        DEFERRABLE INITIALLY DEFERRED,
    FOREIGN KEY (project_id, parent_scene_id)
        REFERENCES scenes(project_id, scene_id)
        DEFERRABLE INITIALLY DEFERRED,
    FOREIGN KEY (project_id, character_id)
        REFERENCES project_characters(project_id, character_id),
    FOREIGN KEY (character_id, character_revision_id)
        REFERENCES character_revisions(character_id, revision_id),
    FOREIGN KEY (scene_id, predecessor_revision_id)
        REFERENCES scene_revisions(scene_id, revision_id)
        DEFERRABLE INITIALLY DEFERRED
)"""

_GENERATION_SCENE_BINDINGS_DDL = """CREATE TABLE generation_scene_bindings (
    request_id TEXT PRIMARY KEY REFERENCES generation_requests(request_id),
    project_id TEXT NOT NULL,
    scene_id TEXT NOT NULL,
    scene_revision_id TEXT NOT NULL,
    scene_revision_digest TEXT NOT NULL CHECK (
        length(scene_revision_digest) = 64
        AND scene_revision_digest NOT GLOB '*[^0-9a-f]*'
    ),
    FOREIGN KEY (project_id, scene_id)
        REFERENCES scenes(project_id, scene_id),
    FOREIGN KEY (scene_id, scene_revision_id)
        REFERENCES scene_revisions(scene_id, revision_id)
)"""

_SCENES_PROJECT_INDEX_DDL = """CREATE INDEX scenes_project_order_idx
ON scenes(project_id, created_at, scene_id)"""

_GENERATION_SCENE_BINDINGS_PROJECT_INDEX_DDL = """CREATE INDEX generation_scene_bindings_project_idx
ON generation_scene_bindings(project_id, scene_id, scene_revision_id)"""

_SCENES_IDENTITY_IMMUTABLE_UPDATE_DDL = """CREATE TRIGGER scenes_identity_immutable_update
BEFORE UPDATE ON scenes
WHEN OLD.scene_id != NEW.scene_id
    OR OLD.project_id != NEW.project_id
    OR OLD.created_at != NEW.created_at
BEGIN
    SELECT RAISE(ABORT, 'scene identity is immutable');
END"""

_SCENES_IMMUTABLE_DELETE_DDL = """CREATE TRIGGER scenes_immutable_delete
BEFORE DELETE ON scenes
BEGIN
    SELECT RAISE(ABORT, 'scene identity is immutable');
END"""

_SCENE_REVISIONS_IMMUTABLE_UPDATE_DDL = """CREATE TRIGGER scene_revisions_immutable_update
BEFORE UPDATE ON scene_revisions
BEGIN
    SELECT RAISE(ABORT, 'scene revisions are immutable');
END"""

_SCENE_REVISIONS_IMMUTABLE_DELETE_DDL = """CREATE TRIGGER scene_revisions_immutable_delete
BEFORE DELETE ON scene_revisions
BEGIN
    SELECT RAISE(ABORT, 'scene revisions are immutable');
END"""

_GENERATION_SCENE_BINDINGS_IMMUTABLE_UPDATE_DDL = """CREATE TRIGGER generation_scene_bindings_immutable_update
BEFORE UPDATE ON generation_scene_bindings
BEGIN
    SELECT RAISE(ABORT, 'generation scene bindings are immutable');
END"""

_GENERATION_SCENE_BINDINGS_IMMUTABLE_DELETE_DDL = """CREATE TRIGGER generation_scene_bindings_immutable_delete
BEFORE DELETE ON generation_scene_bindings
BEGIN
    SELECT RAISE(ABORT, 'generation scene bindings are immutable');
END"""

_CHARACTER_REVISION_REFERENCES_ORIGIN_INDEX_DDL = """CREATE INDEX character_revision_references_origin_idx
ON character_revision_references(publication_project_id, artifact_id)"""
_PROJECT_CHARACTERS_CHARACTER_INDEX_DDL = """CREATE INDEX project_characters_character_idx
ON project_characters(character_id, project_id)"""

_CHARACTER_REVISIONS_IMMUTABLE_UPDATE_DDL = """CREATE TRIGGER character_revisions_immutable_update
BEFORE UPDATE ON character_revisions
BEGIN
    SELECT RAISE(ABORT, 'character revisions are immutable');
END"""
_CHARACTER_REVISIONS_IMMUTABLE_DELETE_DDL = """CREATE TRIGGER character_revisions_immutable_delete
BEFORE DELETE ON character_revisions
BEGIN
    SELECT RAISE(ABORT, 'character revisions are immutable');
END"""
_CHARACTER_REVISION_REFERENCES_IMMUTABLE_UPDATE_DDL = """CREATE TRIGGER character_revision_references_immutable_update
BEFORE UPDATE ON character_revision_references
BEGIN
    SELECT RAISE(ABORT, 'character revision references are immutable');
END"""
_CHARACTER_REVISION_REFERENCES_IMMUTABLE_DELETE_DDL = """CREATE TRIGGER character_revision_references_immutable_delete
BEFORE DELETE ON character_revision_references
BEGIN
    SELECT RAISE(ABORT, 'character revision references are immutable');
END"""

_CURRENT_TABLE_DDL: dict[str, str] = {
    "projects": _PROJECTS_DDL,
    "scenes": _SCENES_DDL,
    "scene_revisions": _SCENE_REVISIONS_DDL,
    "characters": _CHARACTERS_DDL,
    "character_revisions": _CHARACTER_REVISIONS_DDL,
    "character_revision_references": _CHARACTER_REVISION_REFERENCES_DDL,
    "project_characters": _PROJECT_CHARACTERS_DDL,
    "generation_requests": _GENERATION_REQUESTS_DDL,
    "generation_scene_bindings": _GENERATION_SCENE_BINDINGS_DDL,
    "generation_jobs": _GENERATION_JOBS_DDL,
    "generation_attempts": _GENERATION_ATTEMPTS_DDL,
    "inference_requests": _INFERENCE_REQUESTS_DDL,
    "inference_attempt_results": _INFERENCE_ATTEMPT_RESULTS_DDL,
    "generation_artifacts": _GENERATION_ARTIFACTS_DDL,
    "project_references": _PROJECT_REFERENCES_DDL,
    "artifact_edges": _ARTIFACT_EDGES_DDL,
    "artifact_publications": _ARTIFACT_PUBLICATIONS_DDL,
    "artifact_integrity": _ARTIFACT_INTEGRITY_DDL,
    "web_owner_credentials": _WEB_OWNER_CREDENTIALS_DDL,
    "web_sessions": _WEB_SESSIONS_DDL,
    "generation_batches": _GENERATION_BATCHES_DDL,
    "generation_batch_slots": _GENERATION_BATCH_SLOTS_DDL,
    "web_batch_operation_tombstones": _WEB_BATCH_OPERATION_TOMBSTONES_DDL,
    **_EXECUTION_TABLE_DDL,
}

_CURRENT_TABLES = frozenset(_CURRENT_TABLE_DDL)

_CURRENT_INDEX_DDL: dict[str, str] = {
    "scenes_project_order_idx": _SCENES_PROJECT_INDEX_DDL,
    "generation_scene_bindings_project_idx": (
        _GENERATION_SCENE_BINDINGS_PROJECT_INDEX_DDL
    ),
    "character_revision_references_origin_idx": (
        _CHARACTER_REVISION_REFERENCES_ORIGIN_INDEX_DDL
    ),
    "project_characters_character_idx": _PROJECT_CHARACTERS_CHARACTER_INDEX_DDL,
    "generation_artifacts_job_idx": _GENERATION_ARTIFACTS_JOB_INDEX_DDL,
    "project_reference_imports_unique_idx": _PROJECT_REFERENCE_IMPORT_INDEX_DDL,
    "generation_batch_slots_order_idx": _GENERATION_BATCH_SLOTS_ORDER_INDEX_DDL,
    "execution_jobs_queued_idx": _EXECUTION_JOBS_QUEUED_INDEX_DDL,
    "execution_attempts_running_idx": _EXECUTION_ATTEMPTS_RUNNING_INDEX_DDL,
    "execution_admissions_dispatch_idx": _EXECUTION_ADMISSIONS_DISPATCH_INDEX_DDL,
    "backend_executions_job_idx": _BACKEND_EXECUTIONS_JOB_INDEX_DDL,
}

_CHARACTER_REVISION_REFERENCES_IMMUTABLE_INSERT_DDL = """CREATE TRIGGER character_revision_references_immutable_insert
BEFORE INSERT ON character_revision_references
WHEN EXISTS (
    SELECT 1 FROM character_revisions WHERE revision_id = NEW.revision_id
)
BEGIN
    SELECT RAISE(ABORT, 'character revision references are immutable');
END"""


_STATIC_TRIGGER_DDL: dict[str, str] = {
    "scenes_identity_immutable_update": _SCENES_IDENTITY_IMMUTABLE_UPDATE_DDL,
    "scenes_immutable_delete": _SCENES_IMMUTABLE_DELETE_DDL,
    "scene_revisions_immutable_update": _SCENE_REVISIONS_IMMUTABLE_UPDATE_DDL,
    "scene_revisions_immutable_delete": _SCENE_REVISIONS_IMMUTABLE_DELETE_DDL,
    "generation_scene_bindings_immutable_update": (
        _GENERATION_SCENE_BINDINGS_IMMUTABLE_UPDATE_DDL
    ),
    "generation_scene_bindings_immutable_delete": (
        _GENERATION_SCENE_BINDINGS_IMMUTABLE_DELETE_DDL
    ),
    "character_revisions_immutable_update": (
        _CHARACTER_REVISIONS_IMMUTABLE_UPDATE_DDL
    ),
    "character_revisions_immutable_delete": (
        _CHARACTER_REVISIONS_IMMUTABLE_DELETE_DDL
    ),
    "character_revision_references_immutable_update": (
        _CHARACTER_REVISION_REFERENCES_IMMUTABLE_UPDATE_DDL
    ),
    "character_revision_references_immutable_delete": (
        _CHARACTER_REVISION_REFERENCES_IMMUTABLE_DELETE_DDL
    ),
    "character_revision_references_immutable_insert": (
        _CHARACTER_REVISION_REFERENCES_IMMUTABLE_INSERT_DDL
    ),
    "generation_requests_immutable_update": (
        _GENERATION_REQUESTS_IMMUTABLE_UPDATE_DDL
    ),
    "generation_requests_immutable_delete": (
        _GENERATION_REQUESTS_IMMUTABLE_DELETE_DDL
    ),
    "inference_requests_immutable_update": (
        _INFERENCE_REQUESTS_IMMUTABLE_UPDATE_DDL
    ),
    "inference_requests_immutable_delete": (
        _INFERENCE_REQUESTS_IMMUTABLE_DELETE_DDL
    ),
    "inference_attempt_results_immutable_update": (
        _INFERENCE_RESULTS_IMMUTABLE_UPDATE_DDL
    ),
    "inference_attempt_results_immutable_delete": (
        _INFERENCE_RESULTS_IMMUTABLE_DELETE_DDL
    ),
    "generation_artifacts_immutable_update": (
        _GENERATION_ARTIFACTS_IMMUTABLE_UPDATE_DDL
    ),
    "generation_artifacts_immutable_delete": (
        _GENERATION_ARTIFACTS_IMMUTABLE_DELETE_DDL
    ),
    "artifact_edges_acyclic": _ARTIFACT_EDGES_ACYCLIC_DDL,
    "artifact_edges_immutable_update": _ARTIFACT_EDGES_IMMUTABLE_UPDATE_DDL,
    "artifact_edges_immutable_delete": _ARTIFACT_EDGES_IMMUTABLE_DELETE_DDL,
    "artifact_edges_sealed": _ARTIFACT_EDGES_SEALED_DDL,
    "backend_executions_stage_insert": _BACKEND_EXECUTIONS_STAGE_INSERT_DDL,
    "backend_executions_stage_transition": _BACKEND_EXECUTIONS_STAGE_TRANSITION_DDL,
    "backend_executions_immutable_delete": _BACKEND_EXECUTIONS_IMMUTABLE_DELETE_DDL,
    "execution_cancellations_transition": _EXECUTION_CANCELLATIONS_TRANSITION_DDL,
    "execution_cancellations_immutable_delete": _EXECUTION_CANCELLATIONS_IMMUTABLE_DELETE_DDL,
    "execution_attempts_recovery_insert": _EXECUTION_ATTEMPTS_RECOVERY_INSERT_DDL,
    "execution_attempts_recovery_update": _EXECUTION_ATTEMPTS_RECOVERY_UPDATE_DDL,
    "execution_attempts_recovery_delete": _EXECUTION_ATTEMPTS_RECOVERY_DELETE_DDL,
    "generation_web_identity_immutable": """CREATE TRIGGER generation_web_identity_immutable
BEFORE UPDATE OF web_owned, web_operation_key ON generation_jobs
WHEN NEW.web_owned IS NOT OLD.web_owned OR NEW.web_operation_key IS NOT OLD.web_operation_key
BEGIN
    SELECT RAISE(ABORT, 'generation owner is immutable');
END""",
    "generation_batches_identity_immutable": (
        _GENERATION_BATCHES_IDENTITY_IMMUTABLE_DDL
    ),
    "generation_batches_immutable_delete": (
        _GENERATION_BATCHES_IMMUTABLE_DELETE_DDL
    ),
    "generation_batch_slots_identity_immutable": (
        _GENERATION_BATCH_SLOTS_IDENTITY_IMMUTABLE_DDL
    ),
    "generation_batch_slots_immutable_delete": (
        _GENERATION_BATCH_SLOTS_IMMUTABLE_DELETE_DDL
    ),
}


@dataclass(frozen=True, slots=True)
class PendingExecution:
    """Identifiers and resolved references returned after a job is committed."""

    created: bool
    request_id: str
    job_id: str
    attempt_id: str
    output_slot_id: str
    references: tuple[ResolvedReference, ...]


@dataclass(frozen=True, slots=True)
class QueuedExecution:
    """One idempotent admission result before any attempt has been claimed."""

    created: bool
    request_id: str
    job_id: str
    status: str
    output_slot_id: str
    max_attempts: int
    references: tuple[ResolvedReference, ...]


@dataclass(frozen=True, slots=True)
class ExecutionClaim:
    """Private worker capability returned by one atomic queue claim."""

    job_id: str
    attempt_id: str
    attempt_number: int
    owner_id: str
    claim_epoch: int
    max_attempts: int
    resolved_prompt: str
    resolved_seed: int
    width: int
    height: int
    output_slot: str
    output_slot_id: str
    references: tuple[ResolvedReference, ...]
    adapter_id: str
    adapter_configuration_json: str
    resolved_output_directory: str
    process_contained: bool
    containment_contract: str | None
    lease_expires_at: str
    character_binding: CharacterRevisionBinding | None = None


@dataclass(frozen=True, slots=True)
class InferenceExecutionClaim:
    """Private worker capability for one text or vision inference attempt."""

    job_id: str
    attempt_id: str
    attempt_number: int
    owner_id: str
    claim_epoch: int
    max_attempts: int
    request_json: str
    deadline_at: str
    adapter_id: str
    adapter_configuration_json: str
    resolved_working_directory: str
    process_contained: bool
    containment_contract: str
    lease_expires_at: str


@dataclass(frozen=True, slots=True)
class QueuedInference:
    """Identity and status returned after inference admission is committed."""

    created: bool
    job_id: str
    status: str
    max_attempts: int


@dataclass(frozen=True, slots=True)
class InferenceRequestPeek:
    """Expose queued request data before a worker claims shared capacity."""

    job_id: str
    request_json: str
    deadline_at: str


@dataclass(frozen=True, slots=True)
class InferenceRepairContext:
    """Supply the first invalid response to one bounded repair attempt."""

    category: str
    response_bytes: bytes


def _is_sha256_digest(value: object) -> bool:
    return (
        isinstance(value, str)
        and len(value) == 64
        and all(character in "0123456789abcdef" for character in value)
    )


def _inference_calibration_identity(value: object) -> dict[str, str] | None:
    """Validate the private marker that binds calibration evidence to a runtime."""
    legacy_keys = {
        "version",
        "kind",
        "candidate_sha256",
        "configuration_sha256",
    }
    contract_keys = legacy_keys | {
        "response_contract_id",
        "response_contract_identity_sha256",
    }
    if not isinstance(value, Mapping) or frozenset(value) not in {
        frozenset(legacy_keys),
        frozenset(contract_keys),
    }:
        raise ValueError("inference calibration marker is malformed")
    marker_version = value["version"]
    if type(marker_version) is not int or marker_version not in {1, 2}:
        raise ValueError("inference calibration marker version is unsupported")
    if (marker_version == 1) != (set(value) == legacy_keys):
        raise ValueError("inference calibration marker fields do not match its version")
    if value["kind"] not in {"text", "vision"}:
        raise ValueError("inference calibration kind is unsupported")
    identity: dict[str, str] = {"kind": str(value["kind"])}
    digest_names = ["candidate_sha256", "configuration_sha256"]
    if marker_version == 2:
        supported_contracts = {
            ("vision", "character-analysis/v1"),
            ("text", "scene-planning/v1"),
        }
        contract_id = value.get("response_contract_id")
        if (
            not isinstance(contract_id, str)
            or (value["kind"], contract_id) not in supported_contracts
        ):
            raise ValueError("inference response contract identity is unsupported")
        identity["response_contract_id"] = str(value["response_contract_id"])
        digest_names.append("response_contract_identity_sha256")
    for name in digest_names:
        digest = value[name]
        if (
            not isinstance(digest, str)
            or len(digest) != 64
            or any(character not in "0123456789abcdef" for character in digest)
        ):
            raise ValueError("inference calibration identity must use SHA-256 digests")
        identity[name] = digest
    return identity


@dataclass(frozen=True, slots=True)
class SceneCreateResult:
    """Report the canonical first revision and transaction replay outcome."""

    revision: SceneRevision
    replayed: bool


class SceneCreationNotAllowedError(RuntimeError):
    """Raised when a transaction rejects a new Scene after receipt lookup."""


class SQLiteStore:
    """Store generation records in a local SQLite database.

    New databases use the complete current schema. Existing databases are
    opened only after read-only structural validation confirms that exact
    schema; incompatible databases are rejected without mutation. Each
    operation owns a short-lived connection.
    """

    def __init__(self, database_path: Path, *, read_only: bool = False) -> None:
        """Open the current schema, with an optional mode that never initializes the file."""
        self.database_path = database_path.expanduser().resolve()
        self.read_only = read_only
        self._resource_lock_state = local()
        self._selection = local()
        if self.read_only:
            self._validate_existing_database()
        else:
            self.database_path.parent.mkdir(parents=True, exist_ok=True)
            if self.database_path.exists() and self.database_path.stat().st_size:
                self._validate_existing_database()
            else:
                self._initialize()

    @contextmanager
    def resource_lock(self) -> Iterator[bool]:
        """Acquire the one non-blocking heavyweight-resource lock for this database."""
        lock_path = self.database_path.with_name(
            self.database_path.name + ".resource.lock"
        )
        descriptor = os.open(lock_path, os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
        try:
            try:
                fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                yield False
                return
            self._resource_lock_state.pid = os.getpid()
            self._resource_lock_state.recovery_evidence = None
            self._resource_lock_state.recovery_cleanup = None
            try:
                yield True
            finally:
                self._resource_lock_state.pid = None
                self._resource_lock_state.recovery_evidence = None
                self._resource_lock_state.recovery_cleanup = None
        finally:
            os.close(descriptor)

    @contextmanager
    def selection_transaction(self) -> Iterator[sqlite3.Connection]:
        """Share one writer across synchronous manifest, slot and job inserts.

        Only the outermost operation commits. Exceptions must escape this
        context so a rejected card cannot leave an executable prefix.
        """
        with self._connection(transaction=True) as connection:
            self._selection.connection = connection
            try:
                yield connection
            finally:
                del self._selection.connection

    @contextmanager
    def _connection(
        self,
        transaction: bool = False,
        *,
        read_transaction: bool = False,
        initialize: bool = False,
    ) -> Iterator[sqlite3.Connection]:
        if transaction and read_transaction:
            raise ValueError(
                "a connection cannot be both a read and a write transaction"
            )
        if transaction and self.read_only:
            raise sqlite3.OperationalError("read-only store cannot open a write transaction")
        selection = getattr(self._selection, "connection", None)
        if selection is not None:
            yield selection
            return
        # Existing databases may be owned by the worker in a sticky directory.
        # Opening them without CREATE also prevents replacing a missing database.
        mode = "ro" if self.read_only else "rwc" if initialize else "rw"
        connection = sqlite3.connect(
            f"{self.database_path.as_uri()}?mode={mode}",
            timeout=30,
            isolation_level=None,
            uri=True,
        )
        connection.row_factory = sqlite3.Row
        connection.create_function(
            _WRITER_EPOCH_FUNCTION, 0, lambda: _WRITER_EPOCH, deterministic=True
        )
        connection.execute("PRAGMA foreign_keys = ON")
        connection.execute("PRAGMA synchronous = FULL")
        if transaction:
            connection.execute("BEGIN IMMEDIATE")
        elif read_transaction:
            connection.execute("BEGIN DEFERRED")
        try:
            yield connection
            if transaction or read_transaction:
                connection.commit()
        except BaseException:
            if transaction or read_transaction:
                connection.rollback()
            raise
        finally:
            connection.close()

    def _initialize(self) -> None:
        """Create the complete current schema in one SQLite transaction."""
        with self._connection(transaction=True, initialize=True) as connection:
            existing_objects = connection.execute(
                "SELECT 1 FROM sqlite_master "
                "WHERE name NOT LIKE 'sqlite_%' LIMIT 1"
            ).fetchone()
            version = int(connection.execute("PRAGMA user_version").fetchone()[0])
            if existing_objects is not None or version:
                self._validate_current_schema(connection)
                return

            for definition in _CURRENT_TABLE_DDL.values():
                connection.execute(definition)
            for definition in _CURRENT_INDEX_DDL.values():
                connection.execute(definition)
            connection.execute(
                "INSERT INTO execution_resource "
                "(id, state, job_id, attempt_id, owner_id, reason, updated_at) "
                "VALUES (1, 'available', NULL, NULL, NULL, NULL, ?)",
                ("1970-01-01T00:00:00+00:00",),
            )
            for definition in _STATIC_TRIGGER_DDL.values():
                connection.execute(definition)
            self._install_writer_guards(connection)
            connection.execute(f"PRAGMA user_version = {_CURRENT_SCHEMA_VERSION}")
            self._validate_current_schema(connection)

    def _validate_existing_database(self) -> None:
        """Validate an existing database through a read-only connection."""
        connection = sqlite3.connect(
            f"{self.database_path.as_uri()}?mode=ro",
            timeout=30,
            isolation_level=None,
            uri=True,
        )
        connection.row_factory = sqlite3.Row
        connection.create_function(
            _WRITER_EPOCH_FUNCTION,
            0,
            lambda: _WRITER_EPOCH,
            deterministic=True,
        )
        try:
            connection.execute("PRAGMA foreign_keys = ON")
            self._validate_current_schema(connection)
        except sqlite3.DatabaseError as error:
            raise RuntimeError(
                "database cannot be opened as a current media-generation "
                "schema; no changes were made"
            ) from error
        finally:
            connection.close()

    @staticmethod
    def _incomplete_schema(detail: str) -> RuntimeError:
        """Build an actionable error for a non-current database layout."""
        return RuntimeError(
            "database schema is incompatible with the current media-generation "
            f"schema: {detail}; no changes were made"
        )

    @staticmethod
    def _normalized_schema_sql(sql: str) -> str:
        """Normalize one complete DDL statement while preserving literals."""
        compact: list[str] = []
        index = 0
        closing_quote: str | None = None

        while index < len(sql):
            character = sql[index]
            if closing_quote is not None:
                compact.append(character)
                if character == closing_quote:
                    if (
                        closing_quote != "]"
                        and index + 1 < len(sql)
                        and sql[index + 1] == closing_quote
                    ):
                        compact.append(sql[index + 1])
                        index += 2
                        continue
                    closing_quote = None
                index += 1
                continue

            if sql.startswith("--", index):
                newline = sql.find("\n", index + 2)
                index = len(sql) if newline < 0 else newline + 1
                continue
            if sql.startswith("/*", index):
                comment_end = sql.find("*/", index + 2)
                if comment_end < 0:
                    raise ValueError("unterminated SQL comment")
                index = comment_end + 2
                continue
            if character in {"'", '"', "`", "["}:
                closing_quote = "]" if character == "[" else character
                compact.append(character)
                index += 1
                continue
            if character.isspace():
                index += 1
                continue
            compact.append(character.lower())
            index += 1

        if closing_quote is not None:
            raise ValueError("unterminated quoted SQL")
        return "".join(compact)

    @staticmethod
    def _validate_current_schema(connection: sqlite3.Connection) -> None:
        """Require the exact supported schema without changing the database."""
        version = int(connection.execute("PRAGMA user_version").fetchone()[0])
        if version != _CURRENT_SCHEMA_VERSION:
            raise RuntimeError(
                f"unsupported database schema version {version}; "
                f"expected {_CURRENT_SCHEMA_VERSION}; no changes were made"
            )

        objects = connection.execute(
            "SELECT type, name, sql FROM sqlite_master "
            "WHERE name NOT LIKE 'sqlite_%'"
        ).fetchall()
        by_type: dict[str, dict[str, str]] = {
            "table": {},
            "index": {},
            "trigger": {},
            "view": {},
        }
        for row in objects:
            object_type = str(row["type"])
            if object_type in by_type:
                by_type[object_type][str(row["name"])] = str(row["sql"] or "")

        if by_type["view"]:
            raise SQLiteStore._incomplete_schema(
                "unexpected views: " + ", ".join(sorted(by_type["view"]))
            )

        tables = frozenset(by_type["table"])
        missing_tables = sorted(_CURRENT_TABLES - tables)
        unexpected_tables = sorted(tables - _CURRENT_TABLES)
        if missing_tables or unexpected_tables:
            details: list[str] = []
            if missing_tables:
                details.append("missing tables: " + ", ".join(missing_tables))
            if unexpected_tables:
                details.append(
                    "unexpected tables: " + ", ".join(unexpected_tables)
                )
            raise SQLiteStore._incomplete_schema("; ".join(details))

        for table, expected_sql in _CURRENT_TABLE_DDL.items():
            try:
                actual_sql = SQLiteStore._normalized_schema_sql(
                    by_type["table"][table]
                )
                normalized_expected = SQLiteStore._normalized_schema_sql(
                    expected_sql
                )
            except ValueError as error:
                raise SQLiteStore._incomplete_schema(
                    f"{table} malformed table definition"
                ) from error
            if actual_sql != normalized_expected:
                raise SQLiteStore._incomplete_schema(
                    f"{table} divergent table definition"
                )

        named_indexes = frozenset(by_type["index"])
        missing_indexes = sorted(
            frozenset(_CURRENT_INDEX_DDL) - named_indexes
        )
        unexpected_indexes = sorted(
            named_indexes - frozenset(_CURRENT_INDEX_DDL)
        )
        if missing_indexes or unexpected_indexes:
            details = []
            if missing_indexes:
                details.append("missing indexes: " + ", ".join(missing_indexes))
            if unexpected_indexes:
                details.append(
                    "unexpected indexes: " + ", ".join(unexpected_indexes)
                )
            raise SQLiteStore._incomplete_schema("; ".join(details))
        for index_name, expected_sql in _CURRENT_INDEX_DDL.items():
            actual_sql = SQLiteStore._normalized_schema_sql(
                by_type["index"][index_name]
            )
            if actual_sql != SQLiteStore._normalized_schema_sql(expected_sql):
                raise SQLiteStore._incomplete_schema(
                    f"index {index_name} divergent definition"
                )

        expected_triggers = dict(_STATIC_TRIGGER_DDL)
        for table, operation in _WRITER_GUARDS:
            guard_name, guard_sql = SQLiteStore._writer_guard_sql(
                table, operation
            )
            expected_triggers[guard_name] = guard_sql
        actual_triggers = frozenset(by_type["trigger"])
        missing_triggers = sorted(frozenset(expected_triggers) - actual_triggers)
        unexpected_triggers = sorted(actual_triggers - frozenset(expected_triggers))
        if missing_triggers or unexpected_triggers:
            details = []
            if missing_triggers:
                details.append(
                    "missing triggers: " + ", ".join(missing_triggers)
                )
            if unexpected_triggers:
                details.append(
                    "unexpected triggers: " + ", ".join(unexpected_triggers)
                )
            raise SQLiteStore._incomplete_schema("; ".join(details))
        for trigger_name, expected_sql in expected_triggers.items():
            actual_sql = SQLiteStore._normalized_schema_sql(
                by_type["trigger"][trigger_name]
            )
            if actual_sql != SQLiteStore._normalized_schema_sql(expected_sql):
                raise SQLiteStore._incomplete_schema(
                    f"trigger {trigger_name} divergent definition"
                )

        resources = connection.execute(
            "SELECT id, state FROM execution_resource ORDER BY id"
        ).fetchall()
        if (
            len(resources) != 1
            or int(resources[0]["id"]) != 1
            or str(resources[0]["state"])
            not in {"available", "claimed", "quarantined"}
        ):
            raise SQLiteStore._incomplete_schema(
                "execution_resource singleton row missing or invalid"
            )

        missing_execution = connection.execute(
            """SELECT jobs.job_id
               FROM generation_jobs AS jobs
               LEFT JOIN execution_jobs AS execution
                 ON execution.job_id = jobs.job_id
               WHERE execution.job_id IS NULL
               LIMIT 1"""
        ).fetchone()
        if missing_execution is not None:
            raise SQLiteStore._incomplete_schema(
                "generation job lacks execution state: "
                f"{missing_execution['job_id']}"
            )

        mismatched_workload = connection.execute(
            """SELECT execution.job_id, execution.workload_kind
               FROM execution_jobs AS execution
               LEFT JOIN generation_jobs AS generation
                 ON generation.job_id = execution.job_id
               LEFT JOIN inference_requests AS inference
                 ON inference.job_id = execution.job_id
               WHERE (execution.workload_kind = 'generation'
                      AND (generation.job_id IS NULL OR inference.job_id IS NOT NULL))
                  OR (execution.workload_kind = 'inference'
                      AND (generation.job_id IS NOT NULL OR inference.job_id IS NULL))
               LIMIT 1"""
        ).fetchone()
        if mismatched_workload is not None:
            job_id = str(mismatched_workload["job_id"])
            if mismatched_workload["workload_kind"] == "inference":
                raise SQLiteStore._incomplete_schema(
                    f"inference job lacks its inference request: {job_id}"
                )
            raise SQLiteStore._incomplete_schema(
                f"generation job lacks its generation payload: {job_id}"
            )

        missing_admission = connection.execute(
            """SELECT execution.job_id
               FROM execution_jobs AS execution
            LEFT JOIN execution_admissions AS admission
                 ON admission.job_id = execution.job_id
               WHERE admission.job_id IS NULL
               LIMIT 1"""
        ).fetchone()
        if missing_admission is not None:
            raise SQLiteStore._incomplete_schema(
                "execution job lacks admission evidence: "
                f"{missing_admission['job_id']}"
            )

        try:
            AdmissionPersistence.validate_persisted(connection)
            for row in connection.execute(
                "SELECT job_id, attempt_id, recovery_evidence_json FROM execution_attempts "
                "WHERE recovery_evidence_json IS NOT NULL"
            ):
                SQLiteStore._decode_recovery_evidence(connection, row)
        except (ValueError, BackendEvidenceError) as error:
            raise SQLiteStore._incomplete_schema(str(error)) from error

    @staticmethod
    def _writer_guard_sql(table: str, operation: str) -> tuple[str, str]:
        """Return the trigger name and definition for one guarded write."""
        name = f"t04_writer_guard_{table}_{operation.lower()}"
        sql = f"""CREATE TRIGGER {name}
BEFORE {operation} ON {table}
WHEN {_WRITER_EPOCH_FUNCTION}() != {_WRITER_EPOCH}
BEGIN
    SELECT RAISE(ABORT, 'stale media-generation writer');
END"""
        return name, sql

    @classmethod
    def _install_writer_guards(cls, connection: sqlite3.Connection) -> None:
        """Create current writer guards for a newly initialized database."""
        for table, operation in _WRITER_GUARDS:
            name, expected_sql = cls._writer_guard_sql(table, operation)
            existing = connection.execute(
                "SELECT 1 FROM sqlite_master "
                "WHERE type = 'trigger' AND name = ?",
                (name,),
            ).fetchone()
            if existing is not None:
                raise cls._incomplete_schema(
                    f"writer guard already exists during initialization: {name}"
                )
            connection.execute(expected_sql)

    @staticmethod
    def _insert_sources(connection, artifact_id: str, sources: tuple[ArtifactSource, ...]) -> None:
        for position, source in enumerate(sources):
            connection.execute("INSERT INTO artifact_edges VALUES (?, ?, ?, ?)",
                (source.artifact_id, artifact_id, source.role, position))

    @staticmethod
    def _references_for_job(
        connection: sqlite3.Connection, job_id: str
    ) -> tuple[ResolvedReference, ...]:
        """Reconstruct the ordered reference identities frozen on a job."""
        row = connection.execute(
            """SELECT validated_reference_ids_json, resolved_plan_json
               FROM generation_jobs WHERE job_id = ?""",
            (job_id,),
        ).fetchone()
        if row is None:
            raise RecordNotFoundError(f"job not found: {job_id}")
        plan = json.loads(str(row["resolved_plan_json"]))
        roles = [str(item.get("role", "reference")) for item in plan["references"]]
        references: list[ResolvedReference] = []
        for position, artifact_id in enumerate(
            json.loads(str(row["validated_reference_ids_json"]))
        ):
            artifact = connection.execute(
                "SELECT artifact_id, sha256, path FROM generation_artifacts WHERE artifact_id = ?",
                (artifact_id,),
            ).fetchone()
            if artifact is None:
                raise UnknownReferenceError(f"unknown reference artifact ID: {artifact_id}")
            references.append(
                ResolvedReference(
                    artifact_id=str(artifact["artifact_id"]),
                    content_sha256=str(artifact["sha256"]),
                    path=Path(str(artifact["path"])),
                    role=roles[position] if position < len(roles) else "reference",
                )
            )
        return tuple(references)

    @staticmethod
    def _resolved_plan_json(
        row: dict[str, object],
        references: tuple[ResolvedReference, ...],
    ) -> str:
        """Serialize every run input that must remain frozen before claim."""
        parameters = json.loads(str(row["effective_parameters_json"]))
        return _json(
            {
                "resolved_prompt": str(row["resolved_prompt"]),
                "resolved_seed": int(row["resolved_seed"]),
                "width": int(parameters["width"]),
                "height": int(parameters["height"]),
                "output_slot": str(row["output_slot"]),
                "output_slot_id": str(row["output_slot_id"]),
                "references": [
                    {
                        "artifact_id": reference.artifact_id,
                        "content_sha256": reference.content_sha256,
                        "path": str(reference.path),
                        "role": reference.role,
                    }
                    for reference in references
                ],
                "resolved_output_directory": (
                    str(Path(parameters[_RESOLVED_OUTPUT_DIRECTORY_KEY]).expanduser().resolve())
                    if isinstance(parameters.get(_RESOLVED_OUTPUT_DIRECTORY_KEY), str)
                    else ""
                ),
            }
        )

    @staticmethod
    def _reconstruct_generation_inputs(
        request_canonical_json: str,
        resolved_plan_json: str,
    ) -> tuple[
        GenerationRequest,
        dict[str, object],
        tuple[ResolvedReference, ...],
    ]:
        """Rebuild a persisted request and its frozen references for execution."""
        request = GenerationRequest.from_dict(json.loads(request_canonical_json))
        plan = json.loads(resolved_plan_json)
        references = tuple(
            ResolvedReference(
                artifact_id=str(item["artifact_id"]),
                content_sha256=str(item["content_sha256"]),
                path=Path(str(item["path"])),
                role=str(item.get("role", "reference")),
            )
            for item in plan["references"]
        )
        if request.character_binding is not None:
            request_roles = request.reference_roles or tuple(
                "reference" for _ in request.reference_ids
            )
            if (
                tuple(reference.artifact_id for reference in references)
                != request.reference_ids
                or tuple(reference.role for reference in references) != request_roles
            ):
                raise ValueError(
                    "persisted generation request does not match its resolved execution plan"
                )
        return request, plan, references

    def find_idempotency_key(self, idempotency_key: str) -> tuple[str, str] | None:
        """Return an idempotency match through a read-only database connection."""
        connection = sqlite3.connect(
            f"{self.database_path.as_uri()}?mode=ro",
            timeout=30,
            isolation_level=None,
            uri=True,
        )
        connection.row_factory = sqlite3.Row
        try:
            row = connection.execute(
                "SELECT job_id, request_digest FROM generation_jobs WHERE idempotency_key = ?",
                (idempotency_key,),
            ).fetchone()
        finally:
            connection.close()
        return None if row is None else (str(row["job_id"]), str(row["request_digest"]))

    @classmethod
    def find_idempotency_key_readonly(
        cls, database_path: Path, idempotency_key: str
    ) -> tuple[str, str] | None:
        """Look up an accepted job without initializing or mutating the database.

        This path is for reconciliation after a caller loses its acknowledgement.
        A missing database means no job has been accepted. An existing database
        must pass the same current-schema validation as normal service startup.
        """
        path = Path(database_path).expanduser().resolve()
        if not path.exists():
            return None
        if not path.is_file():
            raise RuntimeError("GenerationService database path is not a regular file")
        store = object.__new__(cls)
        store.database_path = path
        store._validate_existing_database()
        return store.find_idempotency_key(idempotency_key)

    def persist_generation_batch(
        self,
        *,
        batch_id: str,
        batch_key: str,
        manifest_json: str,
        manifest_digest: str,
        execution_identity_json: str,
        max_attempts: int,
        slots: list[dict[str, object]],
        timestamp: str,
        web_identity: tuple[str, str, str] | None = None,
    ) -> tuple[str, bool]:
        """Persist immutable batch intent before any T04 job is admitted."""
        with self._connection(transaction=True) as connection:
            existing = connection.execute(
                "SELECT batch_id, manifest_json, manifest_digest, "
                "execution_identity_json, max_attempts "
                "FROM generation_batches WHERE batch_key = ?",
                (batch_key,),
            ).fetchone()
            if existing is not None:
                if (
                    str(existing["manifest_json"]) != manifest_json
                    or str(existing["manifest_digest"]) != manifest_digest
                    or str(existing["execution_identity_json"])
                    != execution_identity_json
                    or int(existing["max_attempts"]) != max_attempts
                ):
                    raise IdempotencyConflictError(
                        "batch key already bound to different immutable intent"
                    )
                persisted_count = int(
                    connection.execute(
                        "SELECT count(*) FROM generation_batch_slots WHERE batch_id = ?",
                        (str(existing["batch_id"]),),
                    ).fetchone()[0]
                )
                if persisted_count != len(slots):
                    raise RuntimeError("persisted batch slot manifest is inconsistent")
                return str(existing["batch_id"]), False

            if web_identity is not None:
                discarded = connection.execute(
                    """SELECT 1 FROM web_batch_operation_tombstones
                       WHERE project_id = ? AND operation_key = ?""",
                    (web_identity[0], web_identity[1]),
                ).fetchone()
                if discarded is not None:
                    raise BatchOperationDiscardedError(
                        "pending batch operation was discarded"
                    )

            connection.execute(
                """INSERT INTO generation_batches (
                    batch_id, batch_key, manifest_json, manifest_digest,
                    execution_identity_json, max_attempts, coordinator_state,
                    claim_owner, claim_epoch, claim_expires_at, created_at, updated_at,
                    web_project_id, web_operation_key, web_intent_digest
                ) VALUES (?, ?, ?, ?, ?, ?, 'planned', NULL, 0, NULL, ?, ?, ?, ?, ?)""",
                (
                    batch_id,
                    batch_key,
                    manifest_json,
                    manifest_digest,
                    execution_identity_json,
                    max_attempts,
                    timestamp,
                    timestamp,
                    *(web_identity or (None, None, None)),
                ),
            )
            connection.executemany(
                """INSERT INTO generation_batch_slots (
                    slot_id, batch_id, ordinal, output_slot, request_json,
                    request_digest, idempotency_key, admission_profile_json,
                    workload_demand_json, max_attempts, coordinator_state,
                    service_job_id, service_request_id, output_slot_id, artifact_id,
                    detail, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'planned', NULL, NULL,
                          NULL, NULL, NULL, ?, ?)""",
                [
                    (
                        str(slot["slot_id"]),
                        batch_id,
                        int(slot["ordinal"]),
                        str(slot["output_slot"]),
                        str(slot["request_json"]),
                        str(slot["request_digest"]),
                        str(slot["idempotency_key"]),
                        slot.get("admission_profile_json"),
                        slot.get("workload_demand_json"),
                        max_attempts,
                        timestamp,
                        timestamp,
                    )
                    for slot in slots
                ],
            )
        return batch_id, True

    def get_generation_batch(self, identifier: str) -> dict[str, object]:
        """Read one persisted batch by stable ID or idempotency key."""
        with self._connection() as connection:
            row = connection.execute(
                "SELECT * FROM generation_batches "
                "WHERE batch_id = ? OR batch_key = ?",
                (identifier, identifier),
            ).fetchone()
        if row is None:
            raise RecordNotFoundError(f"batch not found: {identifier}")
        return dict(row)

    def get_generation_batch_slots(self, batch_id: str) -> list[dict[str, object]]:
        """Read batch slots in their immutable manifest order."""
        with self._connection() as connection:
            rows = connection.execute(
                "SELECT * FROM generation_batch_slots "
                "WHERE batch_id = ? ORDER BY ordinal",
                (batch_id,),
            ).fetchall()
        return [dict(row) for row in rows]

    def claim_generation_batch(
        self, batch_id: str, owner: str, now: str, expires_at: str
    ) -> dict[str, object] | None:
        """Atomically take an available coordinator lease with a new epoch."""
        with self._connection(transaction=True) as connection:
            row = connection.execute(
                "SELECT web_project_id, coordinator_state, claim_owner, claim_expires_at, claim_epoch "
                "FROM generation_batches WHERE batch_id = ?",
                (batch_id,),
            ).fetchone()
            if row is None:
                raise RecordNotFoundError(f"batch not found: {batch_id}")
            if row["web_project_id"] is not None:
                raise GenerationError("web batches are dispatched only by the web worker")
            if row["coordinator_state"] == "complete":
                return None
            if (
                row["claim_owner"] is not None
                and str(row["claim_owner"]) != owner
                and row["claim_expires_at"] is not None
                and str(row["claim_expires_at"]) > now
            ):
                return None
            connection.execute(
                """UPDATE generation_batches
                   SET claim_owner = ?, claim_epoch = claim_epoch + 1,
                       claim_expires_at = ?, coordinator_state = 'running',
                       updated_at = ? WHERE batch_id = ?""",
                (owner, expires_at, now, batch_id),
            )
            claimed = connection.execute(
                "SELECT * FROM generation_batches WHERE batch_id = ?", (batch_id,)
            ).fetchone()
        return dict(claimed)

    def renew_generation_batch_claim(
        self,
        batch_id: str,
        owner: str,
        epoch: int,
        now: str,
        expires_at: str,
    ) -> bool:
        """Extend only a live coordinator claim with its current fencing epoch."""
        with self._connection(transaction=True) as connection:
            cursor = connection.execute(
                """UPDATE generation_batches SET claim_expires_at = ?, updated_at = ?
                   WHERE batch_id = ? AND claim_owner = ? AND claim_epoch = ?
                   AND claim_expires_at > ?""",
                (expires_at, now, batch_id, owner, epoch, now),
            )
        return cursor.rowcount == 1

    def checkpoint_generation_batch_slot(
        self,
        *,
        batch_id: str,
        slot_id: str,
        owner: str,
        epoch: int,
        now: str,
        coordinator_state: str,
        service_job_id: str | None = None,
        service_request_id: str | None = None,
        output_slot_id: str | None = None,
        artifact_id: str | None = None,
        detail: str | None = None,
    ) -> bool:
        """Checkpoint observed T04 identities only under a live batch claim."""
        with self._connection(transaction=True) as connection:
            claim = connection.execute(
                """SELECT 1 FROM generation_batches
                   WHERE batch_id = ? AND claim_owner = ? AND claim_epoch = ?
                   AND claim_expires_at > ?""",
                (batch_id, owner, epoch, now),
            ).fetchone()
            if claim is None:
                return False
            cursor = connection.execute(
                """UPDATE generation_batch_slots
                   SET coordinator_state = ?,
                       service_job_id = COALESCE(?, service_job_id),
                       service_request_id = COALESCE(?, service_request_id),
                       output_slot_id = COALESCE(?, output_slot_id),
                       artifact_id = COALESCE(?, artifact_id),
                       detail = ?, updated_at = ?
                   WHERE batch_id = ? AND slot_id = ?""",
                (
                    coordinator_state,
                    service_job_id,
                    service_request_id,
                    output_slot_id,
                    artifact_id,
                    detail,
                    now,
                    batch_id,
                    slot_id,
                ),
            )
        return cursor.rowcount == 1

    def set_generation_batch_state(
        self,
        batch_id: str,
        owner: str,
        epoch: int,
        now: str,
        coordinator_state: str,
    ) -> bool:
        """Set the coordinator summary under its current live claim."""
        with self._connection(transaction=True) as connection:
            cursor = connection.execute(
                """UPDATE generation_batches SET coordinator_state = ?, updated_at = ?
                   WHERE batch_id = ? AND claim_owner = ? AND claim_epoch = ?
                   AND claim_expires_at > ?""",
                (coordinator_state, now, batch_id, owner, epoch, now),
            )
        return cursor.rowcount == 1

    def release_generation_batch_claim(
        self, batch_id: str, owner: str, epoch: int, now: str
    ) -> bool:
        """Release only the lease still owned by this coordinator epoch."""
        with self._connection(transaction=True) as connection:
            cursor = connection.execute(
                """UPDATE generation_batches
                   SET claim_owner = NULL, claim_expires_at = NULL, updated_at = ?
                   WHERE batch_id = ? AND claim_owner = ? AND claim_epoch = ?""",
                (now, batch_id, owner, epoch),
            )
        return cursor.rowcount == 1

    def create_queued_execution(
        self,
        *,
        request: GenerationRequest,
        request_digest: str,
        idempotency_key: str,
        request_id: str,
        job_id: str,
        output_slot_id: str,
        resolved_seed: int,
        adapter_id: str,
        adapter_configuration_json: str,
        privacy_compliance_json: str,
        effective_parameters_json: str,
        resolved_output_directory: str,
        max_attempts: int | None,
        containment_contract: str | None,
        timestamp: str,
        admission: PendingAdmission,
        allow_not_required: bool,
        web_owned: bool = False,
        web_operation_key: str | None = None,
        before_insert: Callable[[], None] | None = None,
    ) -> QueuedExecution:
        """Atomically persist or reuse a queued job and its admission evidence.

        A new job requires validated ``PendingAdmission`` evidence. Only the
        exact bundled deterministic CPU adapter may receive ``not_required``;
        every other queued job must carry explicit capacity evidence. Reusing
        an existing job preserves the admission and attempt budget recorded
        when that job was created.
        """
        effective_max_attempts = 1 if max_attempts is None else max_attempts
        if (
            isinstance(effective_max_attempts, bool)
            or not isinstance(effective_max_attempts, int)
            or effective_max_attempts < 1
        ):
            raise ValueError("max_attempts must be a positive integer")
        requested_privacy = json.loads(privacy_compliance_json)
        if (
            not is_privacy_compliance_record(requested_privacy)
            or requested_privacy.get("adapter_id") != adapter_id
        ):
            raise ValueError("privacy compliance evidence is malformed")
        if not isinstance(admission, PendingAdmission):
            raise ValueError("admission evidence must be a PendingAdmission")
        AdmissionPersistence.validate_new(
            admission,
            adapter_id,
            allow_not_required=allow_not_required,
        )
        if (
            admission.decision in {"blocked", "denied"}
            and (admission.profile is None or admission.demand is None)
        ):
            raise ValueError(
                "blocked heavyweight admission requires explicit profile and demand evidence"
            )
        with self._connection(transaction=True) as connection:
            existing = connection.execute(
                """SELECT jobs.*, execution.status AS execution_status,
                          execution.max_attempts AS execution_max_attempts,
                          execution.containment_contract,
                          execution.privacy_compliance_json,
                          execution.retry_eligible AS execution_retry_eligible
                   FROM generation_jobs AS jobs
                   JOIN execution_jobs AS execution ON execution.job_id = jobs.job_id
                   WHERE jobs.idempotency_key = ?""",
                (idempotency_key,),
            ).fetchone()
            if existing is not None:
                if bool(existing["web_owned"]) != web_owned or existing["web_operation_key"] != web_operation_key:
                    raise IdempotencyConflictError("generation operation belongs to a different owner")
                if existing["request_digest"] != request_digest:
                    raise IdempotencyConflictError(
                        "idempotency key already bound to different canonical request intent"
                    )
                if existing["adapter_id"] != adapter_id or json.loads(
                    str(existing["adapter_configuration_json"])
                ) != json.loads(adapter_configuration_json):
                    raise IdempotencyConflictError(
                        "idempotency key already bound to different adapter identity or configuration"
                    )
                stored_privacy = _decode_stored_privacy_compliance(
                    existing["privacy_compliance_json"], adapter_id
                )
                if stored_privacy != requested_privacy:
                    raise IdempotencyConflictError(
                        "idempotency key already bound to different privacy-compliance evidence"
                    )
                if (
                    max_attempts is not None
                    and existing["execution_status"] != "succeeded"
                    and int(existing["execution_max_attempts"]) != max_attempts
                ):
                    raise IdempotencyConflictError(
                        "idempotency key already bound to different attempt budget"
                    )
                if (
                    existing["containment_contract"] != containment_contract
                    and existing["execution_status"] != "succeeded"
                ):
                    raise IdempotencyConflictError(
                        "idempotency key already bound to different containment contract"
                    )
                existing_directory = self._output_directory_for_job(
                    connection,
                    str(existing["job_id"]),
                    str(existing["effective_parameters_json"]),
                )
                if existing_directory != str(
                    Path(resolved_output_directory).expanduser().resolve()
                ):
                    raise IdempotencyConflictError(
                        "idempotency key already bound to different or unknown output directory"
                    )
                pinned_admission = AdmissionPersistence.snapshot(
                    connection, str(existing["job_id"])
                )
                proposed_demand = (
                    None if admission.demand is None else admission.demand.to_dict()
                )
                if (
                    pinned_admission is None
                    or pinned_admission.profile_fingerprint
                    != admission.profile_fingerprint
                    or _json(pinned_admission.demand) != _json(proposed_demand)
                    or pinned_admission.required_bytes != admission.required_bytes
                    or pinned_admission.unknown_reasons != admission.unknown_reasons
                ):
                    raise IdempotencyConflictError(
                        "idempotency key already bound to different admission evidence"
                    )
                return QueuedExecution(
                    False,
                    str(existing["request_id"]),
                    str(existing["job_id"]),
                    str(existing["execution_status"]),
                    str(existing["output_slot_id"]),
                    int(existing["execution_max_attempts"]),
                    self._references_for_job(connection, str(existing["job_id"])),
                )

            if before_insert is not None:
                before_insert()
            references = self._resolve_references(
                connection, request.reference_ids, request.reference_roles
            )
            self._validate_character_revision_binding(
                connection, request, references
            )
            self._validate_scene_revision_binding(connection, request)
            self._validate_effective_scene_snapshot(connection, request)
            parameters = json.loads(effective_parameters_json)
            parameters[_RESOLVED_OUTPUT_DIRECTORY_KEY] = str(
                Path(resolved_output_directory).expanduser().resolve()
            )
            frozen_parameters_json = _json(parameters)
            connection.execute(
                "INSERT INTO generation_requests "
                "(request_id, canonical_json, request_digest, created_at) VALUES (?, ?, ?, ?)",
                (request_id, request.canonical_json(), request_digest, timestamp),
            )
            if request.scene_revision_binding is not None:
                scene_binding = request.scene_revision_binding
                connection.execute(
                    """INSERT INTO generation_scene_bindings (
                        request_id, project_id, scene_id, scene_revision_id,
                        scene_revision_digest
                    ) VALUES (?, ?, ?, ?, ?)""",
                    (
                        request_id,
                        scene_binding.project_id,
                        scene_binding.scene_id,
                        scene_binding.revision_id,
                        scene_binding.revision_digest,
                    ),
                )
            plan_json = self._resolved_plan_json(
                {
                    "effective_parameters_json": frozen_parameters_json,
                "resolved_prompt": request.effective_prompt,
                    "resolved_seed": resolved_seed,
                    "output_slot": request.output_slot,
                    "output_slot_id": output_slot_id,
                },
                references,
            )
            connection.execute(
                """INSERT INTO execution_jobs
                    (job_id,workload_kind,status,max_attempts,containment_contract,
                     privacy_compliance_json,fence_epoch,current_attempt_id,
                     retry_eligible,failure_message,created_at,updated_at)
                   VALUES (?,'generation','queued',?,?,?,0,NULL,0,NULL,?,?)""",
                (
                    job_id,
                    effective_max_attempts,
                    containment_contract,
                    privacy_compliance_json,
                    timestamp,
                    timestamp,
                ),
            )
            connection.execute(
                """INSERT INTO generation_jobs (
                    web_owned, web_operation_key, job_id, request_id, idempotency_key, request_digest, status,
                    adapter_id, adapter_configuration_json, resolved_prompt, resolved_seed,
                    validated_reference_ids_json, output_slot, output_slot_id,
                    effective_parameters_json, resolved_plan_json, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, 'running', ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    int(web_owned),
                    web_operation_key,
                    job_id,
                    request_id,
                    idempotency_key,
                    request_digest,
                    adapter_id,
                    adapter_configuration_json,
                        request.effective_prompt,
                    resolved_seed,
                    _json(request.reference_ids),
                    request.output_slot,
                    output_slot_id,
                    frozen_parameters_json,
                    plan_json,
                    timestamp,
                    timestamp,
                ),
            )
            AdmissionPersistence.insert(
                connection,
                job_id=job_id,
                admission=admission,
                timestamp=timestamp,
            )
            return QueuedExecution(
                True,
                request_id,
                job_id,
                "queued",
                output_slot_id,
                effective_max_attempts,
                references,
            )

    def create_queued_inference(
        self,
        *,
        request_json: str,
        request_digest: str,
        idempotency_key: str,
        job_id: str,
        adapter_id: str,
        adapter_configuration_json: str,
        resolved_working_directory: str,
        privacy_compliance_json: str,
        containment_contract: str,
        deadline_at: str,
        timestamp: str,
        admission: PendingAdmission,
        max_attempts: int = 2,
    ) -> QueuedInference:
        """Persist one immutable inference request and its shared execution root."""
        if (
            not isinstance(idempotency_key, str)
            or not idempotency_key
            or len(idempotency_key.encode("utf-8")) > 255
        ):
            raise ValueError("idempotency key must contain 1-255 UTF-8 bytes")
        if (
            not isinstance(request_digest, str)
            or len(request_digest) != 64
            or any(character not in "0123456789abcdef" for character in request_digest)
        ):
            raise ValueError("request digest must be a lowercase SHA-256 value")
        request_value = json.loads(request_json)
        configuration_value = json.loads(adapter_configuration_json)
        if not isinstance(request_value, dict) or not isinstance(configuration_value, dict):
            raise ValueError("inference request and adapter configuration must be objects")
        has_calibration_marker = "_calibration" in request_value
        analysis_marker = None
        planning_marker = None
        if ANALYSIS_MARKER_KEY in request_value:
            if has_calibration_marker:
                raise ValueError("calibration and character analysis markers cannot be combined")
            analysis_marker = validate_character_analysis_marker(
                request_value[ANALYSIS_MARKER_KEY]
            )
            if (
                request_value.get("kind") != "vision"
                or request_value.get("response_contract")
                != analysis_marker["response_contract"]
                or not isinstance(analysis_marker.get("response_contract"), Mapping)
                or analysis_marker["response_contract"].get("contract_id")
                != "character-analysis/v1"
            ):
                raise ValueError("character analysis request contract is inconsistent")
        if SCENE_PLANNING_MARKER_KEY in request_value:
            if has_calibration_marker or analysis_marker is not None:
                raise ValueError("planning and other inference markers cannot be combined")
            planning_marker = validate_scene_planning_marker(
                request_value[SCENE_PLANNING_MARKER_KEY]
            )
            response_contract_value = request_value.get("response_contract")
            if (
                request_value.get("kind") != "text"
                or not isinstance(response_contract_value, Mapping)
                or response_contract_value.get("contract_id") != "scene-planning/v1"
                or planning_marker["operation_key_sha256"]
                != hashlib.sha256(idempotency_key.encode("utf-8")).hexdigest()
            ):
                raise ValueError("scene planning request identity is inconsistent")
        elif (
            request_value.get("kind") == "text"
            and isinstance(request_value.get("response_contract"), Mapping)
            and request_value["response_contract"].get("contract_id")
            == "scene-planning/v1"
            and not has_calibration_marker
        ):
            raise ValueError("scene planning contract requires its operation marker")
        if has_calibration_marker:
            _inference_calibration_identity(request_value["_calibration"])
        expected_attempts = 1 if has_calibration_marker or analysis_marker is not None else 2
        if (
            isinstance(max_attempts, bool)
            or not isinstance(max_attempts, int)
            or max_attempts != expected_attempts
        ):
            raise ValueError("inference attempt budget does not match request kind")
        requested_privacy = json.loads(privacy_compliance_json)
        if (
            not is_privacy_compliance_record(requested_privacy)
            or requested_privacy.get("adapter_id") != adapter_id
        ):
            raise ValueError("privacy compliance evidence is malformed")
        if not isinstance(admission, PendingAdmission):
            raise ValueError("admission evidence must be a PendingAdmission")
        AdmissionPersistence.validate_new(
            admission, adapter_id, allow_not_required=False
        )
        if admission.decision in {"blocked", "denied"} and (
            admission.profile is None or admission.demand is None
        ):
            raise ValueError(
                "blocked inference admission requires explicit profile and demand evidence"
            )
        working_directory = str(
            Path(resolved_working_directory).expanduser().resolve()
        )
        if analysis_marker is not None and idempotency_key != (
            analysis_reference_idempotency_key(
                str(analysis_marker["start_key_sha256"]),
                str(analysis_marker["submitted_reference_id"]),
            )
        ):
            raise ValueError("character analysis idempotency key is inconsistent")
        with self._connection(transaction=True) as connection:
            if analysis_marker is not None:
                operation_prefix = analysis_idempotency_prefix(
                    str(analysis_marker["start_key_sha256"])
                )
                prior_rows = connection.execute(
                    """SELECT request_json FROM inference_requests
                       WHERE idempotency_key LIKE ?""",
                    (f"{operation_prefix}%",),
                ).fetchall()
                for prior_row in prior_rows:
                    try:
                        prior_request = json.loads(str(prior_row["request_json"]))
                    except (TypeError, ValueError, json.JSONDecodeError) as error:
                        raise BackendEvidenceError(
                            "stored character analysis request is malformed"
                        ) from error
                    if not isinstance(prior_request, Mapping):
                        raise BackendEvidenceError(
                            "stored character analysis request is malformed"
                        )
                    prior_marker_value = prior_request.get(ANALYSIS_MARKER_KEY)
                    if prior_marker_value is None:
                        raise BackendEvidenceError(
                            "character analysis idempotency prefix is already in use"
                        )
                    try:
                        prior_marker = validate_character_analysis_marker(
                            prior_marker_value
                        )
                    except (TypeError, ValueError) as error:
                        raise BackendEvidenceError(
                            "stored character analysis identity is malformed"
                        ) from error
                    if (
                        prior_marker["start_key_sha256"]
                        == analysis_marker["start_key_sha256"]
                        and prior_marker["intent_sha256"]
                        != analysis_marker["intent_sha256"]
                    ):
                        raise IdempotencyConflictError(
                            "analysis start key already binds a different complete intent"
                        )
            existing = connection.execute(
                """SELECT requests.*, execution.status AS execution_status,
                          execution.max_attempts AS execution_max_attempts,
                          execution.privacy_compliance_json
                   FROM inference_requests AS requests
                   JOIN execution_jobs AS execution ON execution.job_id = requests.job_id
                   WHERE requests.idempotency_key = ?""",
                (idempotency_key,),
            ).fetchone()
            if existing is not None:
                if existing["request_digest"] != request_digest:
                    raise IdempotencyConflictError(
                        "idempotency key already bound to different inference intent"
                    )
                if (
                    existing["adapter_id"] != adapter_id
                    or str(existing["adapter_configuration_json"])
                    != adapter_configuration_json
                    or str(existing["resolved_working_directory"])
                    != working_directory
                ):
                    raise IdempotencyConflictError(
                        "idempotency key already bound to different runtime configuration"
                    )
                stored_privacy = _decode_stored_privacy_compliance(
                    existing["privacy_compliance_json"], adapter_id
                )
                if stored_privacy != requested_privacy:
                    raise IdempotencyConflictError(
                        "idempotency key already bound to different privacy evidence"
                    )
                pinned_admission = AdmissionPersistence.snapshot(
                    connection, str(existing["job_id"])
                )
                proposed_demand = (
                    None if admission.demand is None else admission.demand.to_dict()
                )
                if (
                    pinned_admission is None
                    or pinned_admission.profile_fingerprint
                    != admission.profile_fingerprint
                    or _json(pinned_admission.demand) != _json(proposed_demand)
                    or pinned_admission.required_bytes != admission.required_bytes
                    or pinned_admission.unknown_reasons != admission.unknown_reasons
                ):
                    raise IdempotencyConflictError(
                        "idempotency key already bound to different admission evidence"
                    )
                return QueuedInference(
                    False,
                    str(existing["job_id"]),
                    str(existing["execution_status"]),
                    int(existing["execution_max_attempts"]),
                )

            connection.execute(
                """INSERT INTO execution_jobs
                   (job_id,workload_kind,status,max_attempts,containment_contract,
                    privacy_compliance_json,fence_epoch,current_attempt_id,
                    retry_eligible,failure_message,created_at,updated_at)
                   VALUES (?,'inference','queued',?, ?,?,0,NULL,0,NULL,?,?)""",
                (
                    job_id,
                    max_attempts,
                    containment_contract,
                    privacy_compliance_json,
                    timestamp,
                    timestamp,
                ),
            )
            connection.execute(
                """INSERT INTO inference_requests
                   (job_id,idempotency_key,adapter_id,adapter_configuration_json,
                    resolved_working_directory,request_json,request_digest,deadline_at,created_at)
                   VALUES (?,?,?,?,?,?,?,?,?)""",
                (
                    job_id,
                    idempotency_key,
                    adapter_id,
                    adapter_configuration_json,
                    working_directory,
                    request_json,
                    request_digest,
                    deadline_at,
                    timestamp,
                ),
            )
            AdmissionPersistence.insert(
                connection,
                job_id=job_id,
                admission=admission,
                timestamp=timestamp,
            )
            return QueuedInference(True, job_id, "queued", max_attempts)

    @staticmethod
    def _resolve_references(
        connection: sqlite3.Connection,
        artifact_ids: tuple[str, ...],
        roles: tuple[str, ...] = (),
    ) -> tuple[ResolvedReference, ...]:
        references: list[ResolvedReference] = []
        for position, artifact_id in enumerate(artifact_ids):
            row = connection.execute(
                "SELECT artifact_id, sha256, path FROM generation_artifacts WHERE artifact_id = ?",
                (artifact_id,),
            ).fetchone()
            if row is None:
                raise UnknownReferenceError(f"unknown reference artifact ID: {artifact_id}")
            references.append(
                ResolvedReference(
                    artifact_id=str(row["artifact_id"]),
                    content_sha256=str(row["sha256"]),
                    path=Path(str(row["path"])),
                    role=roles[position] if position < len(roles) else "reference",
                )
            )
        return tuple(references)

    @staticmethod
    def _validate_character_revision_binding(
        connection: sqlite3.Connection,
        request: GenerationRequest,
        references: tuple[ResolvedReference, ...],
    ) -> None:
        """Require a bound request and its resolved inputs to match one saved revision."""
        binding = request.character_binding
        if binding is None:
            return
        revision = connection.execute(
            """SELECT revisions.snapshot_digest
               FROM project_characters AS links
               JOIN character_revisions AS revisions
                 ON revisions.character_id = links.character_id
               WHERE links.project_id = ? AND links.character_id = ?
                 AND revisions.revision_id = ?""",
            (binding.project_id, binding.character_id, binding.revision_id),
        ).fetchone()
        if revision is None:
            raise ValueError(
                "generation binding does not identify a revision linked to this Project"
            )
        if str(revision["snapshot_digest"]) != binding.revision_digest:
            raise ValueError("generation binding revision digest does not match")

        membership_rows = connection.execute(
            """SELECT artifact_id, role, artifact_digest
               FROM character_revision_references
               WHERE revision_id = ? ORDER BY ordinal""",
            (binding.revision_id,),
        ).fetchall()
        memberships = tuple(
            (
                str(row["artifact_id"]),
                str(row["role"]),
                str(row["artifact_digest"]),
            )
            for row in membership_rows
        )
        request_roles = request.reference_roles or tuple(
            "reference" for _ in request.reference_ids
        )
        request_memberships = tuple(zip(request.reference_ids, request_roles))
        if request_memberships != tuple((item[0], item[1]) for item in memberships):
            raise ValueError(
                "generation binding reference IDs or roles do not match the saved revision"
            )
        resolved_memberships = tuple(
            (item.artifact_id, item.role, item.content_sha256) for item in references
        )
        if resolved_memberships != memberships:
            raise ValueError(
                "generation binding resolved references do not match the saved revision"
            )

    @staticmethod
    def _validate_scene_revision_binding(
        connection: sqlite3.Connection,
        request: GenerationRequest,
    ) -> None:
        binding = request.scene_revision_binding
        if binding is None:
            return
        character_binding = request.character_binding
        if character_binding is None:
            raise ValueError(
                "SceneRevision binding requires its CharacterRevision binding"
            )
        row = connection.execute(
            """SELECT character_id, character_revision_id,
                      character_revision_digest, snapshot_digest
               FROM scene_revisions
               WHERE project_id = ? AND scene_id = ? AND revision_id = ?""",
            (binding.project_id, binding.scene_id, binding.revision_id),
        ).fetchone()
        if row is None:
            raise ValueError(
                "SceneRevision binding does not identify a saved revision in this Project"
            )
        if str(row["snapshot_digest"]) != binding.revision_digest:
            raise ValueError("SceneRevision binding digest does not match")
        if (
            str(row["character_id"]) != character_binding.character_id
            or str(row["character_revision_id"]) != character_binding.revision_id
            or str(row["character_revision_digest"])
            != character_binding.revision_digest
            or binding.project_id != character_binding.project_id
        ):
            raise ValueError(
                "generation CharacterRevision does not match the SceneRevision binding"
            )

    @staticmethod
    def _validate_effective_scene_snapshot(
        connection: sqlite3.Connection,
        request: GenerationRequest,
    ) -> None:
        """Require a new Scene admission to match its selected current ancestry."""
        binding = request.scene_revision_binding
        if binding is None:
            return
        character_binding = request.character_binding
        if character_binding is None:
            raise ValueError("Scene admission requires its CharacterRevision binding")
        snapshot = request.effective_scene_snapshot
        if snapshot is None:
            raise ValueError("Scene admission requires a resolved effective snapshot")
        if snapshot.get("character_binding") != character_binding.to_dict():
            raise ValueError("effective Scene snapshot has a different CharacterRevision binding")

        row = connection.execute(
            """SELECT * FROM scene_revisions
               WHERE project_id = ? AND scene_id = ? AND revision_id = ?""",
            (binding.project_id, binding.scene_id, binding.revision_id),
        ).fetchone()
        if row is None:
            raise ValueError("SceneRevision binding no longer identifies a saved revision")

        ancestry: list[sqlite3.Row] = []
        visited_scene_ids: set[str] = set()
        while True:
            scene_id = str(row["scene_id"])
            if scene_id in visited_scene_ids:
                raise SceneHierarchyCycleError(
                    "the selected SceneRevision ancestry contains a cycle"
                )
            visited_scene_ids.add(scene_id)
            ancestry.append(row)
            parent_scene_id = row["parent_scene_id"]
            if parent_scene_id is None:
                break
            head = connection.execute(
                """SELECT current_revision_id FROM scenes
                   WHERE project_id = ? AND scene_id = ?""",
                (binding.project_id, str(parent_scene_id)),
            ).fetchone()
            if head is None:
                raise SceneNotFoundError("parent Scene was not found in Project")
            row = connection.execute(
                """SELECT * FROM scene_revisions
                   WHERE project_id = ? AND scene_id = ? AND revision_id = ?""",
                (binding.project_id, str(parent_scene_id), str(head["current_revision_id"])),
            ).fetchone()
            if row is None:
                raise SceneNotFoundError("parent Scene current revision was not found")

        scene_revisions = tuple(
            SQLiteStore._scene_revision_from_row(revision) for revision in ancestry
        )
        expected_snapshot = build_effective_scene_snapshot(
            binding.project_id, scene_revisions
        ).to_dict()
        if snapshot.get("contributing_revisions") != expected_snapshot[
            "contributing_revisions"
        ]:
            stale_error = (
                ScenePromptReviewStaleError
                if request.prompt_review_digest is not None
                else ScenePreviewStaleError
            )
            raise stale_error(
                "the selected Scene ancestry changed after its preview was produced"
            )
        if snapshot != expected_snapshot:
            raise ValueError(
                "effective Scene snapshot does not match its revision ancestry"
            )
        if request.scene_prompt_mode is not None:
            expected_review_digest = metal_scene_prompt_review_digest(
                expected_snapshot,
                request.scene_effective_prompt or "",
                adapter_id=request.scene_prompt_adapter_id or "",
                adapter_configuration_fingerprint=(
                    request.scene_prompt_adapter_configuration_fingerprint
                ),
                mode=request.scene_prompt_mode,
                formatter_version=request.scene_prompt_formatter_version or "",
            )
            if expected_review_digest != request.prompt_review_digest:
                raise ValueError(
                    "accepted Scene prompt metadata does not match its review digest"
                )

    def create_pending_execution(
        self,
        *,
        request: GenerationRequest,
        request_digest: str,
        idempotency_key: str,
        request_id: str,
        job_id: str,
        attempt_id: str,
        output_slot_id: str,
        resolved_seed: int,
        adapter_id: str,
        adapter_configuration_json: str,
        effective_parameters_json: str,
        resolved_output_directory: str,
        timestamp: str,
    ) -> PendingExecution:
        """Reject the retired pre-queue admission path before it changes rows.

        Callers must use queued admission and a resource-owning claim so that
        every running attempt has durable sidecars and publication authority.
        """
        raise RuntimeError("use queued admission and claim_next_execution")

    def web_batch(
        self, project_id: str, *, batch_id: str | None = None,
        operation_key: str | None = None, intent_digest: str | None = None,
    ) -> dict | None:
        """Read immutable selection identity without resolving current Scene heads."""
        with self._connection(read_transaction=True) as db:
            batch = db.execute(
                """SELECT batch_id, web_operation_key, web_intent_digest
                   FROM generation_batches WHERE web_project_id = ?
                   AND (batch_id = ? OR web_operation_key = ?)""",
                (project_id, batch_id, operation_key),
            ).fetchone()
            if batch is None:
                return None
            if intent_digest is not None and batch["web_intent_digest"] != intent_digest:
                raise IdempotencyConflictError("selection differs from the accepted operation")
            slots = db.execute(
                """SELECT slot_id, ordinal, service_job_id AS job_id,
                          idempotency_key AS operation_key
                   FROM generation_batch_slots WHERE batch_id=? ORDER BY ordinal""",
                (batch["batch_id"],),
            ).fetchall()
            return {
                "project_id": project_id, "batch_id": batch["batch_id"],
                "operation_key": batch["web_operation_key"],
                "slots": [dict(slot) for slot in slots],
            }

    def web_batch_operation_discarded(
        self, project_id: str, operation_key: str
    ) -> bool:
        with self._connection(read_transaction=True) as db:
            return db.execute(
                """SELECT 1 FROM web_batch_operation_tombstones
                   WHERE project_id = ? AND operation_key = ?""",
                (project_id, operation_key),
            ).fetchone() is not None

    def recover_web_batch_operation(
        self, project_id: str, operation_key: str
    ) -> tuple[str, dict | None]:
        """Return an accepted batch or permanently fence its unused web key."""
        with self.selection_transaction() as db:
            batch = self.web_batch(project_id, operation_key=operation_key)
            if batch is not None:
                return "accepted", batch
            db.execute(
                """INSERT INTO web_batch_operation_tombstones (project_id, operation_key)
                   VALUES (?, ?) ON CONFLICT(project_id, operation_key) DO NOTHING""",
                (project_id, operation_key),
            )
            return "discarded", None

    def web_batches(self, project_id: str) -> list[dict]:
        with self._connection() as db:
            ids = db.execute(
                "SELECT batch_id FROM generation_batches WHERE web_project_id=? ORDER BY rowid DESC",
                (project_id,),
            ).fetchall()
        return [batch for row in ids if (batch := self.web_batch(project_id, batch_id=row[0]))]

    @staticmethod
    def _web_claim_authorized(db: sqlite3.Connection, job: sqlite3.Row) -> bool:
        """A queued retry needs a grant for the immediately preceding safe attempt."""
        previous = db.execute(
            """SELECT attempt_id, termination_proven, failure_class, status, attempt_number
               FROM execution_attempts WHERE job_id=? ORDER BY attempt_number DESC LIMIT 1""",
            (job["job_id"],),
        ).fetchone()
        if job["retry_eligible"]:
            return False
        if previous is None:
            return job["retry_grant"] is None and job["current_attempt_id"] is None
        return (
            previous["attempt_id"] == job["retry_grant"] == job["current_attempt_id"]
            and previous["status"] == "failed" and bool(previous["termination_proven"])
            and previous["failure_class"] in ("retryable", "crash")
            and previous["attempt_number"] < job["max_attempts"]
        )

    def claim_next_execution(
        self,
        *,
        attempt_id: str,
        owner_id: str,
        adapter_id: str,
        resolved_output_directory: str,
        process_contained: bool,
        containment_contract: str | None,
        timestamp: str,
        lease_expires_at: str,
        privacy_compliance_json: str | None = None,
        job_id: str | None = None,
        adapter_configuration_json: str | None = None,
        allow_not_required: bool = False,
        web_selection: bool = False,
        selected_profile_fingerprint: str | None = None,
        selected_workload_demand_json: str | None = None,
    ) -> ExecutionClaim | None:
        """Atomically create one attempt from explicitly admitted queued work.

        The selected row must have current privacy-compliance evidence and an
        admission decision of queued or not_required. Missing admission evidence
        is never treated as an implicit execution grant. Only callers that have
        verified the adapter's exact concrete type may enable ``not_required``.
        """
        requested_directory = str(Path(resolved_output_directory).expanduser().resolve())
        if not isinstance(web_selection, bool):
            raise ValueError("web selection flag must be boolean")
        if (selected_profile_fingerprint is None) != (
            selected_workload_demand_json is None
        ):
            raise ValueError("selected admission profile and demand must be paired")
        if web_selection and (
            not isinstance(adapter_configuration_json, str)
            or not isinstance(privacy_compliance_json, str)
        ):
            raise ValueError("web selection requires current adapter and privacy evidence")
        if not isinstance(privacy_compliance_json, str):
            suffix = "" if job_id is None else f": {job_id}"
            raise GenerationError(
                f"{_PRIVACY_CLAIM_EVIDENCE_REQUIRED}{suffix}"
            )
        requested_privacy = json.loads(privacy_compliance_json)
        if (
            not is_privacy_compliance_record(requested_privacy)
            or requested_privacy.get("adapter_id") != adapter_id
        ):
            raise ValueError("privacy compliance evidence malformed")
        with self._connection(transaction=True) as connection:
            resource = connection.execute(
                "SELECT state FROM execution_resource WHERE id = 1"
            ).fetchone()
            if resource is None or resource["state"] != "available":
                return None

            query = """SELECT jobs.*, execution.status AS execution_status,
                jobs.status AS generation_status,
                execution.workload_kind AS execution_workload_kind,
                execution.max_attempts, execution.fence_epoch,
                execution.current_attempt_id, execution.retry_eligible,
                execution.containment_contract,
                execution.privacy_compliance_json,
                requests.canonical_json AS request_canonical_json,
                requests.request_id AS stored_request_id,
                requests.request_digest AS stored_request_digest,
                admission.decision AS admission_decision,
                admission.decision_reason AS admission_reason,
                admission.admission_profile_json AS admission_profile_json,
                admission.workload_demand_json AS admission_demand_json,
                admission.profile_fingerprint AS admission_profile_fingerprint,
                admission.required_bytes_json AS admission_required_bytes_json,
                admission.unknown_reasons_json AS admission_unknown_reasons_json
                FROM generation_jobs AS jobs
                LEFT JOIN generation_requests AS requests
                  ON requests.request_id = jobs.request_id
                JOIN execution_jobs AS execution
                  ON execution.job_id = jobs.job_id
                LEFT JOIN execution_admissions AS admission
                  ON admission.job_id = execution.job_id
                WHERE execution.status = 'queued'
                  AND execution.workload_kind = 'generation'"""
            parameters: list[object] = []
            if web_selection:
                query += " AND jobs.web_owned = 1"
            else:
                query += """ AND jobs.web_owned = 0 AND jobs.adapter_id = ?
                  AND execution.containment_contract IS ?
                  AND (
                      admission.decision = 'queued'
                      OR (? AND admission.decision = 'not_required')
                  )
                  AND admission.decision_reason != 'resource_busy'"""
                parameters.extend((adapter_id, containment_contract, int(allow_not_required)))
            if job_id is not None:
                query += " AND jobs.job_id = ?"
                parameters.append(job_id)
            # A selection inserts its jobs in ordinal order under one writer.
            # The first row of each group orders equal-timestamp submissions.
            if web_selection:
                query += """ ORDER BY jobs.elevated DESC, jobs.rowid"""
            else:
                query += " ORDER BY execution.created_at, jobs.job_id"
            candidate = None
            privacy_rejection_job_id: str | None = None
            for row in connection.execute(query, tuple(parameters)).fetchall():
                if web_selection:
                    if not self._web_claim_authorized(connection, row):
                        raise GenerationError("web retry authorization is incomplete")
                    compatibility = _evaluate_web_claim_compatibility(
                        row,
                        connection=connection,
                        selected_adapter_id=adapter_id,
                        selected_adapter_configuration_json=adapter_configuration_json,
                        selected_privacy_compliance_json=privacy_compliance_json,
                        selected_output_directory=requested_directory,
                        selected_containment_contract=containment_contract,
                        selected_profile_fingerprint=selected_profile_fingerprint,
                        selected_workload_demand_json=selected_workload_demand_json,
                        allow_not_required=allow_not_required,
                    )
                    if compatibility["dispatch_state"] == "attention_required":
                        raise RuntimeError("web queue claim evidence is malformed")
                    if compatibility["dispatch_state"] != "waiting":
                        continue
                    if not bool(row["web_owned"]):
                        if job_id is not None:
                            return None
                        continue
                    if compatibility["reason_code"] == "resource_busy":
                        continue
                    candidate = row
                    break
                if str(row["admission_decision"]) == "queued":
                    try:
                        AdmissionPersistence.validate_claim_evidence(
                            row["admission_profile_json"],
                            row["admission_demand_json"],
                    row["admission_profile_fingerprint"],
                row["admission_required_bytes_json"],
                            row["job_id"],
                        )
                    except ValueError as error:
                        raise RuntimeError(str(error)) from error
                    if (
                        selected_profile_fingerprint is not None
                        and not admission_matches_selection(
                            stored_profile_fingerprint=row["admission_profile_fingerprint"],
                            stored_workload_demand_json=row["admission_demand_json"],
                            selected_profile_fingerprint=selected_profile_fingerprint,
                            selected_workload_demand_json=selected_workload_demand_json,
                        )
                    ):
                        continue
                if (
                    self._output_directory_for_job(
                        connection,
                        str(row["job_id"]),
                        str(row["effective_parameters_json"]),
                    )
                    != requested_directory
                ):
                    continue
                stored_privacy_json = row["privacy_compliance_json"]
                _decode_stored_privacy_compliance(stored_privacy_json, adapter_id)
                if (
                    adapter_configuration_json is None
                    or str(row["adapter_configuration_json"])
                    != adapter_configuration_json
                ):
                    raise GenerationError(
                        f"{_PRIVACY_CLAIM_CONFIGURATION_REQUIRED}: "
                        f"{row['job_id']}"
                    )
                if stored_privacy_json != privacy_compliance_json:
                    privacy_rejection_job_id = str(row["job_id"])
                    continue
                candidate = row
                break
            if candidate is None:
                if privacy_rejection_job_id is not None:
                    raise GenerationError(
                        f"{_PRIVACY_CLAIM_EVIDENCE_REQUIRED}: "
                        f"{privacy_rejection_job_id}"
                    )
                return None

            request, plan, references = self._reconstruct_generation_inputs(
                str(candidate["request_canonical_json"]),
                str(candidate["resolved_plan_json"]),
            )
            self._validate_character_revision_binding(
                connection, request, references
            )

            last_number = connection.execute(
                "SELECT max(attempt_number) FROM execution_attempts WHERE job_id = ?",
                (candidate["job_id"],),
            ).fetchone()[0] or 0
            attempt_number = int(last_number) + 1
            if attempt_number > int(candidate["max_attempts"]):
                connection.execute(
                    "UPDATE execution_jobs SET status = 'failed', retry_eligible = 0, "
                    "failure_message = 'attempt budget exhausted', updated_at = ? WHERE job_id = ?",
                    (timestamp, candidate["job_id"]),
                )
                return None
            claim_epoch = int(candidate["fence_epoch"]) + 1
            connection.execute(
                "UPDATE generation_jobs SET updated_at = ? WHERE job_id = ?",
                (timestamp, candidate["job_id"]),
            )
            connection.execute(
                """INSERT INTO execution_attempts
                   (attempt_id,job_id,attempt_number,status,owner_id,claim_epoch,
                    heartbeat_at,lease_expires_at,process_contained,containment_contract,failure_class,
                    termination_proven,completed_at)
                   VALUES (?,?,?,'running',?,?,?,?,?,?,NULL,0,NULL)""",
                (
                    attempt_id,
                    candidate["job_id"],
                    attempt_number,
                    owner_id,
                    claim_epoch,
                    timestamp,
                    lease_expires_at,
                    int(process_contained),
                    containment_contract,
                ),
            )
            connection.execute(
                """INSERT INTO generation_attempts
                   (attempt_id,job_id,attempt_number,status,adapter_id,
                    started_at,finished_at,error_message)
                   VALUES (?,?,?,'running',?,?,NULL,NULL)""",
                (
                    attempt_id,
                    candidate["job_id"],
                    attempt_number,
                    candidate["adapter_id"],
                    timestamp,
                ),
            )
            connection.execute(
                "UPDATE execution_jobs SET status = 'running', fence_epoch = ?, "
                "current_attempt_id = ?, retry_eligible = 0, failure_message = NULL, "
                "updated_at = ? WHERE job_id = ? AND status = 'queued'",
                (claim_epoch, attempt_id, timestamp, candidate["job_id"]),
            )
            connection.execute(
                """UPDATE execution_resource
                   SET state = 'claimed', job_id = ?, attempt_id = ?, owner_id = ?,
                       reason = NULL, updated_at = ? WHERE id = 1""",
                (candidate["job_id"], attempt_id, owner_id, timestamp),
            )
            if not AdmissionPersistence.reserve(
                connection,
                str(candidate["job_id"]),
                source_decision=str(candidate["admission_decision"]),
                timestamp=timestamp,
                required_bytes_json=str(candidate["admission_required_bytes_json"]),
            ):
                raise RuntimeError("admission reservation transition was rejected")
            return ExecutionClaim(
                job_id=str(candidate["job_id"]),
                attempt_id=attempt_id,
                attempt_number=attempt_number,
                owner_id=owner_id,
                claim_epoch=claim_epoch,
                max_attempts=int(candidate["max_attempts"]),
                resolved_prompt=str(plan["resolved_prompt"]),
                resolved_seed=int(plan["resolved_seed"]),
                width=int(plan["width"]),
                height=int(plan["height"]),
                output_slot=str(plan["output_slot"]),
                output_slot_id=str(plan["output_slot_id"]),
                references=references,
                adapter_id=str(candidate["adapter_id"]),
                adapter_configuration_json=str(candidate["adapter_configuration_json"]),
                resolved_output_directory=str(plan["resolved_output_directory"]),
                process_contained=process_contained,
                containment_contract=containment_contract,
                lease_expires_at=lease_expires_at,
                character_binding=request.character_binding,
            )

    @staticmethod
    def _finish_unclaimable_inference_jobs(
        connection: sqlite3.Connection, timestamp: str
    ) -> None:
        """Release admission for expired or exhausted queued inference."""
        expired = connection.execute(
            """SELECT requests.job_id FROM inference_requests AS requests
               JOIN execution_jobs AS execution ON execution.job_id = requests.job_id
               WHERE execution.status = 'queued' AND requests.deadline_at <= ?""",
            (timestamp,),
        ).fetchall()
        for row in expired:
            job_id = str(row["job_id"])
            connection.execute(
                """UPDATE execution_jobs
                   SET status = 'failed', retry_eligible = 0,
                       failure_message = 'inference deadline expired before dispatch',
                       updated_at = ? WHERE job_id = ? AND status = 'queued'""",
                (timestamp, job_id),
            )
            if not AdmissionPersistence.finish(
                connection,
                job_id,
                decision="released",
                reason="inference deadline expired before dispatch",
                timestamp=timestamp,
            ):
                raise RuntimeError("expired inference admission could not be released")

        exhausted = connection.execute(
            """SELECT execution.job_id FROM execution_jobs AS execution
               WHERE execution.workload_kind = 'inference'
                 AND execution.status = 'queued'
                 AND (SELECT count(*) FROM execution_attempts AS attempts
                      WHERE attempts.job_id = execution.job_id)
                     >= execution.max_attempts"""
        ).fetchall()
        for row in exhausted:
            job_id = str(row["job_id"])
            connection.execute(
                """UPDATE execution_jobs
                   SET status = 'failed', retry_eligible = 0,
                       failure_message = 'inference attempt budget exhausted',
                       updated_at = ? WHERE job_id = ? AND status = 'queued'""",
                (timestamp, job_id),
            )
            if not AdmissionPersistence.finish(
                connection,
                job_id,
                decision="released",
                reason="inference attempt budget exhausted",
                timestamp=timestamp,
            ):
                raise RuntimeError("exhausted inference admission could not be released")

    def fail_queued_inference_request(
        self, job_id: str, timestamp: str, reason_code: str
    ) -> bool:
        """Settle a request-local failure without claiming its attempt."""
        request_local_reasons = {
            "request_deadline_expired",
            "request_image_changed",
            "request_image_unavailable",
            "request_image_invalid",
            "request_context_exceeded",
            "character_analysis_configuration_changed",
            "scene_planning_context_exceeded",
            "scene_planning_context_configuration_invalid",
            "scene_planning_repair_context_configuration_invalid",
            "scene_planning_token_counter_failed",
            "scene_planning_repair_context_exceeded",
            "scene_planning_repair_token_counter_failed",
        }
        if reason_code not in request_local_reasons:
            raise ValueError("request-local failure reason is unsupported")
        with self._connection(transaction=True) as connection:
            row = connection.execute(
                """SELECT execution.status, execution.workload_kind,
                          admission.decision,
                          (SELECT count(*) FROM execution_attempts AS attempts
                           WHERE attempts.job_id = execution.job_id) AS attempt_count
                   FROM execution_jobs AS execution
                   LEFT JOIN execution_admissions AS admission
                     ON admission.job_id = execution.job_id
                   WHERE execution.job_id = ?""",
                (job_id,),
            ).fetchone()
            if (
                row is None
                or row["status"] != "queued"
                or row["workload_kind"] != "inference"
                or row["decision"] != "queued"
            ):
                return False
            attempt_count = int(row["attempt_count"])
            if reason_code == "request_deadline_expired" and attempt_count == 1:
                # The claim deadline can pass after a successful repair preflight.
                expired_repair = connection.execute(
                    """SELECT 1 FROM inference_requests AS requests
                       JOIN execution_jobs AS jobs ON jobs.job_id = requests.job_id
                       JOIN execution_attempts AS attempts
                         ON attempts.attempt_id = jobs.current_attempt_id
                        AND attempts.job_id = jobs.job_id
                       JOIN inference_attempt_results AS results
                         ON results.job_id = jobs.job_id
                        AND results.attempt_id = jobs.current_attempt_id
                       WHERE jobs.job_id = ? AND requests.deadline_at <= ?
                         AND attempts.attempt_number = 1
                         AND results.repair_eligible = 1""",
                    (job_id, timestamp),
                ).fetchone()
                if expired_repair is None:
                    return False
            elif attempt_count != (
                1 if reason_code.startswith("scene_planning_repair_") else 0
            ):
                return False
            failure_message = f"request preflight failed: {reason_code}"
            updated = connection.execute(
                """UPDATE execution_jobs
                   SET status = 'failed', retry_eligible = 0,
                       failure_message = ?, updated_at = ?
                   WHERE job_id = ? AND status = 'queued'""",
                (failure_message, timestamp, job_id),
            )
            if updated.rowcount != 1:
                return False
            if not AdmissionPersistence.finish(
                connection,
                job_id,
                decision="released",
                reason=failure_message,
                timestamp=timestamp,
            ):
                raise RuntimeError("request-local inference admission could not be released")
            return True

    def peek_next_inference_request(
        self,
        *,
        adapter_id: str,
        containment_contract: str,
        timestamp: str,
        job_id: str | None = None,
    ) -> InferenceRequestPeek | None:
        """Return the next compatible request without reserving capacity."""
        with self._connection(transaction=True) as connection:
            self._finish_unclaimable_inference_jobs(connection, timestamp)
            query = """SELECT execution.job_id, requests.request_json,
                              requests.deadline_at
                       FROM inference_requests AS requests
                       JOIN execution_jobs AS execution
                         ON execution.job_id = requests.job_id
                       JOIN execution_admissions AS admission
                         ON admission.job_id = execution.job_id
                       WHERE execution.workload_kind = 'inference'
                         AND execution.status = 'queued'
                         AND execution.containment_contract = ?
                         AND requests.adapter_id = ?
                         AND admission.decision = 'queued'
                         AND requests.deadline_at > ?
                         AND (SELECT count(*) FROM execution_attempts AS attempts
                              WHERE attempts.job_id = execution.job_id)
                             < execution.max_attempts"""
            parameters: list[object] = [
                containment_contract,
                adapter_id,
                timestamp,
            ]
            if job_id is not None:
                query += " AND execution.job_id = ?"
                parameters.append(job_id)
            query += " ORDER BY execution.created_at, execution.job_id LIMIT 1"
            row = connection.execute(query, tuple(parameters)).fetchone()
            if row is None:
                return None
            return InferenceRequestPeek(
                job_id=str(row["job_id"]),
                request_json=str(row["request_json"]),
                deadline_at=str(row["deadline_at"]),
            )

    def claim_next_inference_execution(
        self,
        *,
        attempt_id: str,
        owner_id: str,
        adapter_id: str,
        adapter_configuration_json: str,
        resolved_working_directory: str,
        privacy_compliance_json: str,
        containment_contract: str,
        timestamp: str,
        lease_expires_at: str,
        expected_admission: PendingAdmission,
        job_id: str | None = None,
    ) -> InferenceExecutionClaim | None:
        """Claim admitted inference work under the same execution resource row."""
        if not isinstance(expected_admission, PendingAdmission):
            raise TypeError("expected_admission must be a PendingAdmission")
        requested_directory = str(
            Path(resolved_working_directory).expanduser().resolve()
        )
        requested_configuration = json.loads(adapter_configuration_json)
        requested_privacy = json.loads(privacy_compliance_json)
        if (
            not isinstance(requested_configuration, dict)
            or not is_privacy_compliance_record(requested_privacy)
            or requested_privacy.get("adapter_id") != adapter_id
        ):
            raise ValueError("inference runtime or privacy evidence is malformed")
        with self._connection(transaction=True) as connection:
            self._finish_unclaimable_inference_jobs(connection, timestamp)
            resource = connection.execute(
                "SELECT state FROM execution_resource WHERE id = 1"
            ).fetchone()
            if resource is None or resource["state"] != "available":
                return None

            query = """SELECT execution.job_id, execution.max_attempts,
                       execution.fence_epoch, execution.containment_contract,
                       execution.privacy_compliance_json,
                       requests.adapter_id, requests.adapter_configuration_json,
                       requests.resolved_working_directory, requests.request_json,
                       requests.deadline_at,
                       admission.decision AS admission_decision,
                       admission.admission_profile_json,
                       admission.workload_demand_json,
                       admission.profile_fingerprint,
                       admission.required_bytes_json
                FROM inference_requests AS requests
                JOIN execution_jobs AS execution ON execution.job_id = requests.job_id
                JOIN execution_admissions AS admission
                  ON admission.job_id = execution.job_id
                WHERE execution.workload_kind = 'inference'
                  AND execution.status = 'queued'
                  AND execution.containment_contract = ?
                  AND requests.adapter_id = ?
                  AND admission.decision = 'queued'
                  AND requests.deadline_at > ?
                  AND (SELECT count(*) FROM execution_attempts AS attempts
                       WHERE attempts.job_id = execution.job_id) < execution.max_attempts"""
            parameters: list[object] = [
                containment_contract,
                adapter_id,
                timestamp,
            ]
            if job_id is not None:
                query += " AND execution.job_id = ?"
                parameters.append(job_id)
            query += " ORDER BY execution.created_at, execution.job_id"
            candidate = None
            privacy_rejection_job_id: str | None = None
            for row in connection.execute(query, tuple(parameters)).fetchall():
                try:
                    AdmissionPersistence.validate_claim_evidence(
                        row["admission_profile_json"],
                        row["workload_demand_json"],
                        row["profile_fingerprint"],
                        row["required_bytes_json"],
                        row["job_id"],
                        expected=expected_admission,
                    )
                except AdmissionEvidenceMismatchError:
                    raise
                except ValueError as error:
                    raise RuntimeError(str(error)) from error
                if (
                    str(row["adapter_configuration_json"])
                    != adapter_configuration_json
                    or str(row["resolved_working_directory"])
                    != requested_directory
                ):
                    raise GenerationError(
                        f"{_PRIVACY_CLAIM_CONFIGURATION_REQUIRED}: {row['job_id']}"
                    )
                stored_privacy_json = row["privacy_compliance_json"]
                _decode_stored_privacy_compliance(stored_privacy_json, adapter_id)
                if stored_privacy_json != privacy_compliance_json:
                    privacy_rejection_job_id = str(row["job_id"])
                    continue
                candidate = row
                break
            if candidate is None:
                if privacy_rejection_job_id is not None:
                    raise GenerationError(
                        f"{_PRIVACY_CLAIM_EVIDENCE_REQUIRED}: "
                        f"{privacy_rejection_job_id}"
                    )
                return None

            attempt_number = int(
                connection.execute(
                    "SELECT count(*) FROM execution_attempts WHERE job_id = ?",
                    (candidate["job_id"],),
                ).fetchone()[0]
            ) + 1
            claim_epoch = int(candidate["fence_epoch"]) + 1
            connection.execute(
                """INSERT INTO execution_attempts
                   (attempt_id,job_id,attempt_number,status,owner_id,claim_epoch,
                    heartbeat_at,lease_expires_at,process_contained,
                    containment_contract,failure_class,termination_proven,completed_at)
                   VALUES (?,?,?,'running',?,?,?,?,?,?,NULL,0,NULL)""",
                (
                    attempt_id,
                    candidate["job_id"],
                    attempt_number,
                    owner_id,
                    claim_epoch,
                    timestamp,
                    lease_expires_at,
                    0,
                    containment_contract,
                ),
            )
            connection.execute(
                """UPDATE execution_jobs
                   SET status = 'running', fence_epoch = ?, current_attempt_id = ?,
                       retry_eligible = 0, failure_message = NULL, updated_at = ?
                   WHERE job_id = ? AND status = 'queued'""",
                (claim_epoch, attempt_id, timestamp, candidate["job_id"]),
            )
            connection.execute(
                """UPDATE execution_resource
                   SET state = 'claimed', job_id = ?, attempt_id = ?, owner_id = ?,
                       reason = NULL, updated_at = ? WHERE id = 1""",
                (candidate["job_id"], attempt_id, owner_id, timestamp),
            )
            if not AdmissionPersistence.reserve(
                connection,
                str(candidate["job_id"]),
                source_decision=str(candidate["admission_decision"]),
                timestamp=timestamp,
                required_bytes_json=str(candidate["required_bytes_json"]),
            ):
                raise RuntimeError("inference admission reservation was rejected")
            return InferenceExecutionClaim(
                job_id=str(candidate["job_id"]),
                attempt_id=attempt_id,
                attempt_number=attempt_number,
                owner_id=owner_id,
                claim_epoch=claim_epoch,
                max_attempts=int(candidate["max_attempts"]),
                request_json=str(candidate["request_json"]),
                deadline_at=str(candidate["deadline_at"]),
                adapter_id=adapter_id,
                adapter_configuration_json=str(
                    candidate["adapter_configuration_json"]
                ),
                resolved_working_directory=str(
                    candidate["resolved_working_directory"]
                ),
                process_contained=False,
                containment_contract=containment_contract,
                lease_expires_at=lease_expires_at,
            )

    @staticmethod
    def _control_row(db: sqlite3.Connection, job_id: str) -> sqlite3.Row:
        row = db.execute(
            """SELECT j.job_id, j.output_slot_id, j.web_owned, j.web_operation_key,
                      j.elevated, b.project_id, j.adapter_configuration_json,
                      g.adapter_id AS attempt_adapter_id,
                      e.status, e.current_attempt_id, e.retry_eligible, e.max_attempts,
                      admission.decision AS admission_decision,
                      a.attempt_id AS attempt_id, a.owner_id, a.claim_epoch,
                      a.termination_proven, a.failure_class,
                      a.recovery_evidence_json, artifacts.artifact_id,
                      a.status AS attempt_status, a.attempt_number, r.state AS resource_state,
                      r.job_id AS held_job, r.attempt_id AS held_attempt,
                      (SELECT state FROM execution_cancellations
                       WHERE job_id=j.job_id AND (
                           attempt_id IS e.current_attempt_id
                           OR (e.status IN ('queued', 'canceled') AND attempt_id IS NULL)
                       )
                       ORDER BY claim_epoch DESC LIMIT 1) AS cancellation,
                      EXISTS(SELECT 1 FROM generation_artifacts WHERE job_id=j.job_id) AS published
               FROM generation_jobs j JOIN execution_jobs e ON e.job_id=j.job_id
               LEFT JOIN generation_scene_bindings b ON b.request_id=j.request_id
               LEFT JOIN execution_attempts a ON a.job_id=e.job_id AND a.attempt_id=e.current_attempt_id
               LEFT JOIN generation_attempts g ON g.job_id=e.job_id AND g.attempt_id=e.current_attempt_id
               LEFT JOIN generation_artifacts artifacts ON artifacts.job_id=j.job_id
               JOIN execution_resource r ON r.id=1
               LEFT JOIN execution_admissions admission ON admission.job_id=e.job_id
               WHERE j.job_id=?""",
            (job_id,),
        ).fetchone()
        if row is None:
            raise RecordNotFoundError("generation job not found")
        return row

    def web_job_controls(self, job_id: str, targeted: bool) -> dict:
        """Read execution controls and current attempt state from one ledger snapshot."""
        with self._connection(read_transaction=True) as db:
            row = self._control_row(db, job_id)
            recovery = self._decode_recovery_evidence(db, row)
        status = row["status"]
        cancel = row["cancellation"]
        count = row["attempt_number"] or 0
        released = row["held_job"] != job_id
        settled = (
            (status == "succeeded" and released)
            or (status == "failed" and released)
            or (status == "canceled" and cancel == "acknowledged" and (
                released and (not count or row["termination_proven"] or recovery is not None)
            ))
        )
        owned = bool(row["web_owned"])
        attempt_adapter_id = row["attempt_adapter_id"]
        attempt_targeted = is_lightweight_cpu_adapter_id(attempt_adapter_id) or (
            attempt_adapter_id == NATIVE_IMAGE_ADAPTER_ID
            and _persisted_metal_configuration(attempt_adapter_id, row["adapter_configuration_json"]) is not None
        )
        retry_eligible_without_resource = (
            owned and status == "failed" and settled and bool(row["retry_eligible"])
            and bool(row["termination_proven"]) and count < row["max_attempts"]
            and not row["published"] and row["failure_class"] in ("retryable", "crash")
        )
        retry = retry_eligible_without_resource and row["resource_state"] == "available"
        retry_blocked_by_claimed_resource = (
            retry_eligible_without_resource
            and row["resource_state"] == "claimed"
            and row["held_job"] is not None
            and row["held_job"] != job_id
        )
        reason = {
            "succeeded": "Output already published.",
            "canceled": "Canceled." if settled else "Waiting for cancellation and resource settlement.",
            "ambiguous": "Reconcile the previous attempt before continuing.",
            "failed": "The original inputs can be retried." if retry else "A safe retry is unavailable.",
        }.get(status)
        if status == "failed" and retry_blocked_by_claimed_resource:
            reason = "The shared generation resource is claimed by another job; retry when it is released."
        if status == "running" and not attempt_targeted:
            reason = "This adapter does not support targeted cancellation."
        if not owned:
            reason = "This generation is controlled by its headless worker."
        return {
            "priority": "elevated" if row["elevated"] else "normal",
            "execution_status": status,
            "job_id": row["job_id"],
            "output_slot_id": row["output_slot_id"],
            "artifact_id": row["artifact_id"],
            "admission_decision": row["admission_decision"],
            "attempt_status": row["attempt_status"],
            "failure_class": row["failure_class"] if status == "failed" else None,
            "attempt_count": count, "max_attempts": row["max_attempts"],
            "attempt_id": row["current_attempt_id"], "can_retry": retry,
            "can_prioritize": owned and status == "queued",
            "can_cancel": owned and (status == "queued" or (status == "running" and attempt_targeted)),
            "control_reason": reason, "cancellation_state": cancel, "settled": bool(settled),
            "resource_state": str(row["resource_state"]),
            "failure": "Generation failed." if status == "failed" else None,
        }

    def control_web_job(
        self, project_id: str, job_id: str, action: str, attempt_id: str | None,
        execution_status: str, priority: str | None, targeted: bool, timestamp: str,
    ) -> str:
        """Validate the displayed attempt and apply the action under the same writer."""
        with self.selection_transaction() as db:
            row = self._control_row(db, job_id)
            if row["project_id"] != project_id or not row["web_owned"]:
                raise RecordNotFoundError("generation job not found")
            if row["status"] != execution_status or row["current_attempt_id"] != attempt_id:
                raise GenerationError("generation attempt changed")
            attempt_adapter_id = row["attempt_adapter_id"]
            attempt_targeted = is_lightweight_cpu_adapter_id(attempt_adapter_id) or (
                attempt_adapter_id == NATIVE_IMAGE_ADAPTER_ID
                and _persisted_metal_configuration(attempt_adapter_id, row["adapter_configuration_json"]) is not None
            )
            controls = self.web_job_controls(job_id, attempt_targeted)
            if action == "priority" and controls["can_prioritize"] and priority in ("normal", "elevated"):
                db.execute("UPDATE generation_jobs SET elevated=? WHERE job_id=?",
                           (int(priority == "elevated"), job_id))
            elif action == "retry" and controls["can_retry"]:
                if not self.retry_execution(job_id, timestamp, web_attempt=attempt_id):
                    raise GenerationError("retry unavailable")
            elif action == "cancel" and (
                controls["can_cancel"] or row["status"] == "succeeded"
            ):
                identity = {} if execution_status in {"queued", "succeeded"} else {
                    "expected_attempt_id": attempt_id, "expected_owner_id": row["owner_id"],
                    "expected_claim_epoch": row["claim_epoch"],
                }
                outcome = self.cancel_execution(job_id, timestamp, web_control=True, **identity)
                if outcome not in ("requested", "acknowledged", "too_late"):
                    raise GenerationError("cancellation unavailable")
            else:
                raise GenerationError("generation control unavailable")
            return str(row["web_operation_key"])

    def cancel_execution(
        self,
        job_id: str,
        timestamp: str,
        *,
        expected_attempt_id: str | None = None,
        expected_owner_id: str | None = None,
        expected_claim_epoch: int | None = None,
        web_control: bool = False,
    ) -> str:
        """Fence publication and durably record the cancellation lifecycle."""
        expected = (
            expected_attempt_id,
            expected_owner_id,
            expected_claim_epoch,
        )
        if any(value is not None for value in expected) and not all(
            value is not None for value in expected
        ):
            raise ValueError("attempt-specific cancellation requires a complete claim identity")
        with self._connection(transaction=True) as connection:
            row = connection.execute(
                """SELECT execution.status AS execution_status,
                          execution.current_attempt_id,
                          execution.fence_epoch,
                          attempts.owner_id AS attempt_owner_id,
                          attempts.claim_epoch AS attempt_claim_epoch,
                          resource.state AS resource_state,
                          resource.job_id AS resource_job_id,
                          resource.attempt_id AS resource_attempt_id,
                          resource.owner_id AS resource_owner_id,
                          attempts.status AS attempt_status
                   FROM execution_jobs AS execution
                   JOIN execution_resource AS resource ON resource.id = 1
                   LEFT JOIN execution_attempts AS attempts
                     ON attempts.attempt_id = execution.current_attempt_id
                   WHERE execution.job_id = ?""",
                (job_id,),
            ).fetchone()
            if row is None:
                raise RecordNotFoundError(f"job not found: {job_id}")
            if expected_attempt_id is None and not web_control and connection.execute(
                "SELECT 1 FROM generation_jobs WHERE job_id=? AND web_owned=1", (job_id,)
            ).fetchone():
                raise GenerationError("use the project generation control for web work")
            if expected_attempt_id is not None and (
                row["execution_status"] != "running"
                or row["current_attempt_id"] != expected_attempt_id
                or row["attempt_owner_id"] != expected_owner_id
                or row["attempt_claim_epoch"] != expected_claim_epoch
                or row["attempt_status"] != "running"
                or row["resource_state"] != "claimed"
                or row["resource_job_id"] != job_id
                or row["resource_attempt_id"] != expected_attempt_id
                or row["resource_owner_id"] != expected_owner_id
            ):
                return "claim_mismatch"
            if row["execution_status"] == "canceled":
                prior_cancellation = connection.execute(
                    """SELECT state FROM execution_cancellations
                       WHERE job_id = ? AND attempt_id IS ?
                       ORDER BY claim_epoch DESC LIMIT 1""",
                    (job_id, row["current_attempt_id"]),
                ).fetchone()
                if prior_cancellation is not None:
                    return str(prior_cancellation["state"])
            cancellation_epoch = (
                int(row["fence_epoch"]) + 1
                if row["execution_status"] == "queued"
                or (
                    row["execution_status"] == "canceled"
                    and not (
                        row["resource_state"] == "claimed"
                        and row["attempt_status"] == "running"
                    )
                )
                or row["attempt_claim_epoch"] is None
                else int(row["attempt_claim_epoch"])
            )
            prior = connection.execute(
                """SELECT state FROM execution_cancellations
                   WHERE job_id = ? AND claim_epoch = ?""",
                (job_id, cancellation_epoch),
            ).fetchone()
            if prior is not None:
                return str(prior["state"])
            if row["execution_status"] in {"succeeded"}:
                connection.execute(
                    """INSERT INTO execution_cancellations
                       (job_id,attempt_id,claim_epoch,state,requested_at,acknowledged_at,too_late_at)
                       VALUES (?,?,?,'too_late',NULL,NULL,?)""",
                    (job_id, row["current_attempt_id"], cancellation_epoch, timestamp),
                )
                return "too_late"
            if row["execution_status"] == "queued":
                connection.execute(
                    """UPDATE execution_jobs
                       SET status = 'canceled', retry_eligible = 0,
                           failure_message = 'canceled before dispatch', updated_at = ?
                       WHERE job_id = ? AND status = 'queued'""",
                    (timestamp, job_id),
                )
                connection.execute(
                    "UPDATE generation_jobs SET status = 'failed', updated_at = ? WHERE job_id = ?",
                    (timestamp, job_id),
                )
                AdmissionPersistence.cancel_before_dispatch(connection, job_id, timestamp)
                connection.execute(
                    """INSERT INTO execution_cancellations
                       (job_id,attempt_id,claim_epoch,state,requested_at,acknowledged_at,too_late_at)
                       VALUES (?,NULL,?,'acknowledged',?,?,NULL)""",
                    (job_id, cancellation_epoch, timestamp, timestamp),
                )
                return "acknowledged"
            if row["execution_status"] == "running":
                current_fence_epoch = int(row["fence_epoch"])
                attempt_claim_epoch = row["attempt_claim_epoch"]
                if attempt_claim_epoch is None:
                    cancellation_fence_epoch = current_fence_epoch + 1
                else:
                    attempt_claim_epoch = int(attempt_claim_epoch)
                    if current_fence_epoch not in {
                        attempt_claim_epoch,
                        attempt_claim_epoch + 1,
                    }:
                        raise BackendEvidenceError(
                            "cancellation found an unexpected publication fence epoch"
                        )
                    cancellation_fence_epoch = attempt_claim_epoch + 1
                connection.execute(
                    """UPDATE execution_jobs
                       SET status = 'canceled', fence_epoch = ?,
                           retry_eligible = 0,
                           failure_message = 'canceled during adapter invocation',
                           updated_at = ? WHERE job_id = ? AND status = 'running'""",
                    (cancellation_fence_epoch, timestamp, job_id),
                )
                connection.execute(
                    "UPDATE generation_jobs SET status = 'failed', updated_at = ? WHERE job_id = ?",
                    (timestamp, job_id),
                )
                connection.execute(
                    """INSERT INTO execution_cancellations
                       (job_id,attempt_id,claim_epoch,state,requested_at,acknowledged_at,too_late_at)
                       VALUES (?,?,?,'requested',?,NULL,NULL)""",
                    (job_id, row["current_attempt_id"], cancellation_epoch, timestamp),
                )
                return "requested"
            connection.execute(
                """INSERT INTO execution_cancellations
                   (job_id,attempt_id,claim_epoch,state,requested_at,acknowledged_at,too_late_at)
                   VALUES (?,?,?,'too_late',NULL,NULL,?)""",
                (job_id, row["current_attempt_id"], cancellation_epoch, timestamp),
            )
            return "too_late"

    def retry_execution(
        self, job_id: str, timestamp: str, *, web_attempt: str | None = None,
    ) -> bool:
        """Acknowledge an eligible bounded retry, requeueing it only if needed."""
        with self._connection(transaction=True) as connection:
            row = connection.execute(
                """SELECT jobs.web_owned, jobs.adapter_id, execution.current_attempt_id,
                          execution.workload_kind, execution.status, execution.retry_eligible,
                          execution.max_attempts, resource.state AS resource_state,
                          admission.decision AS admission_decision,
                          requests.canonical_json AS request_canonical_json,
                          jobs.resolved_plan_json,
                          (SELECT count(*) FROM execution_attempts
                           WHERE job_id = ?) AS attempt_count
                   FROM execution_jobs AS execution
                   JOIN execution_resource AS resource ON resource.id = 1
                JOIN execution_admissions AS admission
                     ON admission.job_id = execution.job_id
                LEFT JOIN generation_jobs AS jobs
                  ON jobs.job_id = execution.job_id
                LEFT JOIN generation_requests AS requests
                  ON requests.request_id = jobs.request_id
                   WHERE execution.job_id = ?""",
                (job_id, job_id),
            ).fetchone()
            if row is None:
                raise RecordNotFoundError(f"job not found: {job_id}")
            if (
                row["status"] not in {"failed", "queued"}
                or not bool(row["retry_eligible"])
                or row["resource_state"] != "available"
                or int(row["attempt_count"]) >= int(row["max_attempts"])
                or row["admission_decision"] is None
            ):
                return False
            if row["web_owned"]:
                if (not web_attempt or row["status"] != "failed"
                        or row["current_attempt_id"] != web_attempt):
                    return False
                connection.execute("UPDATE generation_jobs SET retry_grant=? WHERE job_id=?",
                                   (web_attempt, job_id))
            if row["workload_kind"] == "generation":
                self._reconstruct_generation_inputs(
                    str(row["request_canonical_json"]),
                    str(row["resolved_plan_json"]),
                )
            if row["status"] == "failed":
                updated = connection.execute(
                    """UPDATE execution_jobs
                       SET status = 'queued', retry_eligible = 0,
                           failure_message = NULL, updated_at = ?
                       WHERE job_id = ? AND status = 'failed'""",
                    (timestamp, job_id),
                )
                if updated.rowcount != 1:
                    return False
                connection.execute(
                    "UPDATE generation_jobs SET status = 'running', updated_at = ? WHERE job_id = ?",
                    (timestamp, job_id),
                )
                if row["admission_decision"] == "released":
                    admission = AdmissionPersistence.snapshot(connection, job_id)
                    if admission is None:
                        raise RuntimeError("retry admission evidence is missing")
                    if (is_lightweight_cpu_adapter_id(row["adapter_id"])
                            and not admission.has_capacity_evidence):
                        transitioned = AdmissionPersistence.finish(
                            connection, job_id, decision="not_required",
                            reason="safe_retry_eligible", timestamp=timestamp,
                        )
                    else:
                        transitioned = AdmissionPersistence.requeue_after_safe_retry(
                            connection, job_id, timestamp
                        )
                    if not transitioned:
                        raise RuntimeError("admission retry transition was rejected")
                elif row["admission_decision"] != "not_required" and not AdmissionPersistence.requeue_after_safe_retry(
                    connection, job_id, timestamp
                ):
                    raise RuntimeError("admission retry transition was rejected")
            else:
                admission = AdmissionPersistence.snapshot(connection, job_id)
                if admission is None or admission.decision not in {
                "queued",
                "not_required",
            }:
                    return False
            return True

    def resource_snapshot(self) -> dict[str, object]:
        """Return the persisted heavyweight-resource reservation."""
        with self._connection() as connection:
            row = AdmissionPersistence.resource_snapshot(connection)
            if row is None:
                raise RuntimeError("execution resource reservation row is missing")
            return row

    def claimed_workload_kind(
        self, resource: Mapping[str, object]
    ) -> str | None:
        """Return the workload recorded for the matching resource attempt."""
        if resource.get("state") not in {"claimed", "quarantined"}:
            return None
        resource_state = resource.get("state")
        job_id = resource.get("job_id")
        attempt_id = resource.get("attempt_id")
        owner_id = resource.get("owner_id")
        claim_epoch = resource.get("claim_epoch")
        if (
            not isinstance(job_id, str)
            or not isinstance(attempt_id, str)
            or not isinstance(owner_id, str)
            or isinstance(claim_epoch, bool)
            or not isinstance(claim_epoch, int)
        ):
            return None
        attempt_state_sql = (
            ""
            if resource_state == "quarantined"
            else "AND attempts.status = 'running'"
        )
        with self._connection(read_transaction=True) as connection:
            row = connection.execute(
                f"""SELECT jobs.workload_kind FROM execution_jobs AS jobs
                   JOIN execution_attempts AS attempts
                     ON attempts.job_id = jobs.job_id
                    AND attempts.attempt_id = jobs.current_attempt_id
                   WHERE jobs.job_id = ? AND attempts.attempt_id = ?
                     {attempt_state_sql} AND attempts.owner_id = ?
                     AND attempts.claim_epoch = ?""",
                (job_id, attempt_id, owner_id, claim_epoch),
            ).fetchone()
        if row is None:
            return None
        workload_kind = str(row["workload_kind"])
        return workload_kind if workload_kind in {"generation", "inference"} else None

    def inspect_admission(self, job_id: str) -> AdmissionInspection | None:
        """Read admission and its owned reservation from one transaction."""
        with self._connection(read_transaction=True) as connection:
            return AdmissionPersistence.inspect(connection, job_id)

    def web_claim_dispatch_status(
        self,
        job_id: str,
        *,
        selected_adapter_id: str,
        selected_adapter_configuration_json: str,
        selected_privacy_compliance_json: str,
        selected_output_directory: str,
        selected_containment_contract: str | None,
        selected_profile_fingerprint: str | None,
        selected_workload_demand_json: str | None,
        allow_not_required: bool,
    ) -> tuple[str | None, dict[str, object]]:
        """Read queue compatibility and resource state in one transaction.

        Quarantine and unavailable resource states take precedence over ownership.
        """
        with self._connection(read_transaction=True) as connection:
            row = connection.execute(
                """SELECT jobs.*, jobs.status AS generation_status,
                          execution.status AS execution_status,
                          execution.workload_kind AS execution_workload_kind,
                          execution.current_attempt_id AS receipt_attempt_id,
                          execution.containment_contract,
                          execution.privacy_compliance_json,
                          requests.canonical_json AS request_canonical_json,
                          requests.request_id AS stored_request_id,
                          requests.request_digest AS stored_request_digest,
                          admission.decision AS admission_decision,
                          admission.decision_reason AS admission_reason,
                          admission.admission_profile_json,
                          admission.workload_demand_json AS admission_demand_json,
                          admission.profile_fingerprint AS admission_profile_fingerprint,
                          admission.required_bytes_json AS admission_required_bytes_json,
                          admission.unknown_reasons_json AS admission_unknown_reasons_json
                   FROM generation_jobs AS jobs
                   LEFT JOIN execution_jobs AS execution
                     ON execution.job_id = jobs.job_id
                   LEFT JOIN generation_requests AS requests
                     ON requests.request_id = jobs.request_id
                   LEFT JOIN execution_admissions AS admission
                     ON admission.job_id = jobs.job_id
                   WHERE jobs.job_id = ?""",
                (job_id,),
            ).fetchone()
            if row is None:
                return None, _claim_attention_status(
                    "job_not_found", "Refresh the job record before dispatching."
                )
            execution_status = row["execution_status"] or row["generation_status"]
            if not isinstance(execution_status, str):
                execution_status = None
            if (
                row["execution_status"] == "running"
                and row["generation_status"] == "running"
            ):
                status = {
                    "dispatch_state": "active",
                    "admission_decision": row["admission_decision"],
                    "reason_code": None,
                    "reason": None,
                    "actionable_reason": None,
                    "operator_action_required": False,
                }
            else:
                status = _evaluate_web_claim_compatibility(
                    row,
                    connection=connection,
                    selected_adapter_id=selected_adapter_id,
                    selected_adapter_configuration_json=selected_adapter_configuration_json,
                    selected_privacy_compliance_json=selected_privacy_compliance_json,
                    selected_output_directory=selected_output_directory,
                    selected_containment_contract=selected_containment_contract,
                    selected_profile_fingerprint=selected_profile_fingerprint,
                    selected_workload_demand_json=selected_workload_demand_json,
                    allow_not_required=allow_not_required,
                )
            resource = connection.execute(
                "SELECT state FROM execution_resource WHERE id = 1"
            ).fetchone()
            resource_state = None if resource is None else str(resource["state"])
            status["resource_state"] = resource_state
            status["_receipt_observation"] = {
                "execution_status": execution_status,
                "attempt_id": row["receipt_attempt_id"],
                "admission_decision": row["admission_decision"],
                "resource_state": resource_state,
            }
            if status["dispatch_state"] in {"waiting", "active"}:
                if resource_state == "quarantined":
                    return execution_status, {
                        **_claim_attention_status(
                        "resource_quarantined",
                        "Resolve the quarantined execution and reconcile its journal before dispatching.",
                        admission_decision=status["admission_decision"],
                        resource_state=resource_state,
                        ),
                        "_receipt_observation": status["_receipt_observation"],
                    }
                if resource_state not in {"available", "claimed"}:
                    return execution_status, {
                        **_claim_attention_status(
                        "execution_resource_unavailable",
                        "Inspect and reconcile the execution resource state before dispatching.",
                        admission_decision=status["admission_decision"],
                        resource_state=resource_state,
                        ),
                        "_receipt_observation": status["_receipt_observation"],
                    }
                if status["dispatch_state"] == "waiting":
                    if not row["web_owned"]:
                        return execution_status, {
                            **status,
                            "dispatch_state": "blocked",
                            "reason_code": "different_owner",
                            "reason": "This generation belongs to the headless worker.",
                            "actionable_reason": "Use the authorized headless worker for this generation.",
                        }
                    if resource_state == "claimed":
                        return execution_status, {
                            **status,
                            "reason_code": "resource_busy",
                            "reason": "Wait for the active execution to release the shared resource.",
                            "actionable_reason": "Wait for the active execution to release the shared resource.",
                            "operator_action_required": False,
                        }
            return execution_status, status

    def prepare_metal_restart_recovery(
        self,
        *,
        job_id: str,
        attempt_id: str,
        owner_id: str,
        claim_epoch: int,
        fence_epoch: int,
        host_sha256: str,
        boot_session_sha256: str,
        timestamp: str,
    ) -> dict[str, object] | None:
        """Fence interrupted work and quarantine it before stage cleanup.

        Hold this store's resource lock across prepare, cleanup, and release.
        The caller supplies live boot identity from the native provider. A
        current ready journal with unstopped group proof keeps its ordinary
        publication path. A terminal quarantined attempt keeps its outcome.
        """
        self._require_recovery_lock()
        self._resource_lock_state.recovery_evidence = None
        self._resource_lock_state.recovery_cleanup = None
        if (
            type(claim_epoch) is not int or type(fence_epoch) is not int
            or not isinstance(timestamp, str) or not timestamp
        ):
            return None
        with self._connection(transaction=True) as connection:
            row = self._metal_restart_claim(connection, job_id, attempt_id)
            if (
                row is None or not owner_id or row["owner_id"] != owner_id
                or row["claim_epoch"] != claim_epoch or row["fence_epoch"] != fence_epoch
                or row["retry_eligible"] or fence_epoch < claim_epoch
                or row["recovery_evidence_json"] is not None
                or row["resource_job_id"] != job_id
                or row["resource_attempt_id"] != attempt_id
                or row["resource_owner_id"] != owner_id
            ):
                return None
            running = row["status"] == "running"
            if running:
                if (
                    row["resource_state"] != "claimed" or row["admission_decision"] != "reserved"
                    or row["job_status"] not in {"running", "canceled"}
                    or row["generation_attempt_status"] != "running"
                    or row["generation_status"] != (
                        "failed" if row["job_status"] == "canceled" else "running"
                    )
                    or fence_epoch not in {claim_epoch, claim_epoch + 1}
                    or (row["job_status"] == "canceled" and fence_epoch != claim_epoch + 1)
                ):
                    return None
            elif not self._metal_restart_quarantined(row):
                return None
            backend = self._generation_backend_execution(connection, job_id, attempt_id)
            evidence = self._metal_restart_evidence(row, backend, host_sha256, boot_session_sha256)
            if evidence is None:
                return None
            journals = self._metal_restart_journals(connection, row)
            if journals is None:
                return None
            if running:
                if (
                    row["job_status"] == "running" and fence_epoch == claim_epoch
                    and any(journal["state"] == "ready" for journal in journals)
                    and self._metal_restart_has_ready_proof(backend)
                ):
                    return None
                self._quarantine_interrupted_metal_attempt(connection, row, timestamp)
                row = self._metal_restart_claim(connection, job_id, attempt_id)
                assert row is not None
                evidence = self._metal_restart_evidence(row, backend, host_sha256, boot_session_sha256)
            connection.execute(
                """UPDATE artifact_publications SET state = 'abandoned', error = ?
                   WHERE job_id = ? AND attempt_id = ? AND state IN ('allocated','ready')""",
                (_METAL_RESTART_RECOVERY_REASON, job_id, attempt_id),
            )
        assert evidence is not None
        self._resource_lock_state.recovery_evidence = evidence.copy()
        return evidence

    def metal_restart_recovery_publications(
        self, evidence: dict[str, object]
    ) -> list[dict[str, object]]:
        """Return the exact prepared claim's journals for scoped stage cleanup."""
        self._require_recovery_lock()
        if self._resource_lock_state.recovery_evidence != evidence:
            raise BackendEvidenceError("restart cleanup requires evidence prepared under this lock")
        with self._connection(read_transaction=True) as connection:
            row = self._match_metal_restart_evidence(connection, evidence)
            if row is not None and self._metal_restart_quarantined(row):
                journals = self._metal_restart_journals(connection, row)
                if journals is not None and all(
                    journal["state"] in {"abandoned", "committed"} for journal in journals
                ):
                    return journals
        raise BackendEvidenceError("restart cleanup requires a prepared quarantined claim")

    def record_metal_restart_cleanup(self, evidence: dict[str, object], cleanup: Mapping[str, str]) -> None:
        """Keep the publisher's cleanup results until the resource lock closes."""
        self._require_recovery_lock()
        if self._resource_lock_state.recovery_evidence != evidence:
            raise BackendEvidenceError("restart cleanup requires evidence prepared under this lock")
        self._resource_lock_state.recovery_cleanup = dict(cleanup)

    def release_metal_restart_recovery(
        self,
        *,
        evidence: dict[str, object],
        cleanup: Mapping[str, str],
        timestamp: str,
    ) -> bool:
        """Commit restart evidence and release the exact reconciled reservation.

        Pass the cleanup results from the publisher while still holding this
        store's resource lock. A replay of the committed evidence leaves any
        successor reservation untouched.
        """
        self._require_recovery_lock()
        if not isinstance(timestamp, str) or not timestamp:
            return False
        with self._connection(transaction=True) as connection:
            row = self._match_metal_restart_evidence(connection, evidence)
            if row is None:
                return False
            previous = self._decode_recovery_evidence(connection, row)
            if previous is not None:
                return (
                    row["admission_decision"] == "released"
                    and all(previous[key] == value for key, value in evidence.items())
                )
            if (
                self._resource_lock_state.recovery_evidence != evidence
                or not self._metal_restart_quarantined(row)
            ):
                return False
            journals = self._metal_restart_journals(connection, row)
            if (
                journals is None
                or (journals and self._resource_lock_state.recovery_cleanup != cleanup)
                or set(cleanup) != {journal["publication_id"] for journal in journals}
                or any(journal["state"] not in {"abandoned", "committed"} for journal in journals)
                or any(outcome not in {"removed_owned_stage", "absent"} for outcome in cleanup.values())
            ):
                return False
            connection.execute(
                """UPDATE execution_attempts SET recovery_evidence_json = ?
                   WHERE job_id = ? AND attempt_id = ? AND recovery_evidence_json IS NULL""",
                (backend_canonical_json(dict(evidence, released_at=timestamp)),
                 row["job_id"], row["attempt_id"]),
            )
            if not AdmissionPersistence.release_quarantined(
                connection, row["job_id"], reason=_METAL_RESTART_RECOVERY_REASON, timestamp=timestamp
            ):
                raise RuntimeError("restart recovery admission release was rejected")
            released = connection.execute(
                """UPDATE execution_resource
                   SET state = 'available', job_id = NULL, attempt_id = NULL,
                       owner_id = NULL, reason = NULL, updated_at = ?
                   WHERE id = 1 AND state = 'quarantined'
                     AND job_id = ? AND attempt_id = ? AND owner_id = ?""",
                (timestamp, row["job_id"], row["attempt_id"], row["owner_id"]),
            )
            if released.rowcount != 1:
                raise RuntimeError("restart recovery resource release was rejected")
            if row["job_status"] == "canceled":
                connection.execute(
                    """UPDATE execution_cancellations
                       SET state = 'acknowledged', acknowledged_at = ?
                       WHERE job_id = ? AND attempt_id = ? AND claim_epoch = ? AND state = 'requested'""",
                    (timestamp, row["job_id"], row["attempt_id"], row["claim_epoch"]),
                )
            return True

    def _require_recovery_lock(self) -> None:
        if getattr(self._resource_lock_state, "pid", None) != os.getpid():
            raise RuntimeError("restart recovery requires this store's held resource lock")

    @staticmethod
    def _metal_restart_claim(
        connection: sqlite3.Connection, job_id: str, attempt_id: str,
    ) -> sqlite3.Row | None:
        row = connection.execute(
            """SELECT attempts.*, jobs.status AS job_status, jobs.fence_epoch,
                      jobs.retry_eligible, jobs.failure_message,
                      generation.status AS generation_status,
                      generated_attempt.status AS generation_attempt_status,
                      admission.decision AS admission_decision, admission.admission_profile_json,
                      admission.workload_demand_json, admission.profile_fingerprint,
                      admission.required_bytes_json, resource.state AS resource_state,
                      resource.job_id AS resource_job_id, resource.attempt_id AS resource_attempt_id,
                      resource.owner_id AS resource_owner_id
               FROM execution_jobs AS jobs
               JOIN generation_jobs AS generation ON generation.job_id = jobs.job_id
               JOIN execution_attempts AS attempts
                 ON attempts.attempt_id = jobs.current_attempt_id AND attempts.job_id = jobs.job_id
               JOIN generation_attempts AS generated_attempt
                 ON generated_attempt.attempt_id = attempts.attempt_id
                AND generated_attempt.job_id = jobs.job_id
                AND generated_attempt.adapter_id = generation.adapter_id
               JOIN execution_admissions AS admission ON admission.job_id = jobs.job_id
               JOIN execution_resource AS resource ON resource.id = 1
               WHERE jobs.workload_kind = 'generation' AND generation.adapter_id = ?
                 AND jobs.job_id = ? AND attempts.attempt_id = ?
                 AND admission.profile_fingerprint IS NOT NULL
                 AND admission.reserved_bytes_json = admission.required_bytes_json""",
            (NATIVE_IMAGE_ADAPTER_ID, job_id, attempt_id),
        ).fetchone()
        if row is not None:
            try:
                AdmissionPersistence.validate_claim_evidence(
                    row["admission_profile_json"], row["workload_demand_json"],
                    row["profile_fingerprint"], row["required_bytes_json"], job_id,
                )
            except ValueError:
                return None
        return row

    @staticmethod
    def _metal_restart_quarantined(row: sqlite3.Row) -> bool:
        status = row["job_status"]
        expected_status = "succeeded" if status == "succeeded" else "failed"
        return (
            row["status"] in _METAL_RESTART_TERMINAL_STATES
            and status in _METAL_RESTART_TERMINAL_STATES
            and row["generation_status"] == row["generation_attempt_status"] == expected_status
            and (row["status"] == status or (row["status"] == "failed" and status == "ambiguous"))
            and row["completed_at"] is not None and not row["retry_eligible"]
            and row["resource_state"] == row["admission_decision"] == "quarantined"
            and row["resource_job_id"] == row["job_id"]
            and row["resource_attempt_id"] == row["attempt_id"]
            and row["resource_owner_id"] == row["owner_id"]
        )

    @staticmethod
    def _metal_restart_evidence(
        row: sqlite3.Row,
        backend: dict[str, object] | None,
        host_sha256: object,
        boot_session_sha256: object,
    ) -> dict[str, object] | None:
        if backend is None:
            return None
        resolved = backend["resolved"]
        assert isinstance(resolved, dict)
        if resolved["schema_version"] != backend_provenance.METAL_RESOLVED_RECORD_SCHEMA_VERSION:
            return None
        runtime = resolved["runtime"]
        assert isinstance(runtime, dict)
        prior_boot = runtime.get("boot_session_sha256")
        if (
            not _is_digest(host_sha256) or not _is_digest(boot_session_sha256)
            or not _is_digest(prior_boot) or runtime.get("host_sha256") != host_sha256
            or boot_session_sha256 == prior_boot
        ):
            return None
        return {
            "schema": _METAL_RESTART_RECOVERY_SCHEMA,
            "schema_version": _METAL_RESTART_RECOVERY_VERSION,
            "job_id": row["job_id"],
            "attempt_id": row["attempt_id"],
            "owner_id": row["owner_id"],
            "claim_epoch": row["claim_epoch"],
            "fence_epoch": row["fence_epoch"],
            "job_status": row["job_status"],
            "attempt_status": row["status"],
            "attempt_completed_at": row["completed_at"],
            "host_sha256": host_sha256,
            "prior_boot_session_sha256": prior_boot,
            "boot_session_sha256": boot_session_sha256,
            "resolved_digest": backend["resolved_digest"],
        }

    @classmethod
    def _match_metal_restart_evidence(
        cls, connection: sqlite3.Connection, evidence: dict[str, object],
    ) -> sqlite3.Row | None:
        job_id, attempt_id = evidence.get("job_id"), evidence.get("attempt_id")
        if not isinstance(job_id, str) or not isinstance(attempt_id, str):
            return None
        row = cls._metal_restart_claim(connection, job_id, attempt_id)
        if row is None or row["retry_eligible"]:
            return None
        backend = cls._generation_backend_execution(connection, job_id, attempt_id)
        expected = cls._metal_restart_evidence(
            row, backend, evidence.get("host_sha256"), evidence.get("boot_session_sha256")
        )
        if (
            expected is None or evidence != expected
            or type(evidence["schema_version"]) is not int
            or type(evidence["claim_epoch"]) is not int or type(evidence["fence_epoch"]) is not int
        ):
            return None
        return row

    @classmethod
    def _decode_recovery_evidence(
        cls, connection: sqlite3.Connection, attempt: sqlite3.Row,
    ) -> dict[str, object] | None:
        raw = attempt["recovery_evidence_json"]
        if raw is None:
            return None
        try:
            evidence = json.loads(raw)
        except (TypeError, ValueError) as error:
            raise BackendEvidenceError("stored restart recovery evidence is invalid JSON") from error
        subject = None
        if isinstance(evidence, dict):
            released_at = evidence.get("released_at")
            if (
                isinstance(released_at, str) and released_at
                and evidence.get("job_id") == attempt["job_id"]
                and evidence.get("attempt_id") == attempt["attempt_id"]
            ):
                prepared = {key: value for key, value in evidence.items() if key != "released_at"}
                subject = cls._match_metal_restart_evidence(connection, prepared)
        if subject is None or subject["admission_decision"] != "released":
            raise BackendEvidenceError("stored restart recovery evidence does not match its release")
        return evidence

    @staticmethod
    def _metal_restart_has_ready_proof(backend: dict[str, object] | None) -> bool:
        observed = None if backend is None else backend["observed"]
        return (
            isinstance(observed, dict) and observed["stop_reason"] is None
            and observed["exit_code"] == 0
            and observed.get("process_group_terminated") is True
            and observation_proves_reaped_child(observed)
        )

    @staticmethod
    def _metal_restart_journals(
        connection: sqlite3.Connection, row: sqlite3.Row,
    ) -> list[dict[str, object]] | None:
        journals = connection.execute(
            """SELECT publications.*, authority.job_id AS authority_job_id,
                      authority.attempt_id AS authority_attempt_id,
                      authority.owner_id AS authority_owner_id, authority.claim_epoch,
                      artifact.job_id AS artifact_job_id, artifact.attempt_id AS artifact_attempt_id
               FROM artifact_publications AS publications
               LEFT JOIN artifact_publication_authority AS authority USING (publication_id)
               LEFT JOIN generation_artifacts AS artifact USING (artifact_id)
               WHERE publications.attempt_id = ? OR authority.attempt_id = ?
               ORDER BY publications.publication_id""",
            (row["attempt_id"], row["attempt_id"]),
        ).fetchall()
        for journal in journals:
            if (
                journal["job_id"] != row["job_id"] or journal["authority_job_id"] != row["job_id"]
                or journal["attempt_id"] != row["attempt_id"]
                or journal["authority_attempt_id"] != row["attempt_id"]
                or journal["authority_owner_id"] != row["owner_id"]
                or journal["claim_epoch"] != row["claim_epoch"]
            ):
                return None
            if journal["state"] == "committed":
                if (
                    row["job_status"] != "succeeded" or journal["artifact_job_id"] != row["job_id"]
                    or journal["artifact_attempt_id"] != row["attempt_id"]
                ):
                    return None
            elif journal["artifact_job_id"] is not None:
                return None
        return [dict(journal) for journal in journals]

    @staticmethod
    def _quarantine_interrupted_metal_attempt(
        connection: sqlite3.Connection, row: sqlite3.Row, timestamp: str,
    ) -> None:
        job_id, attempt_id = row["job_id"], row["attempt_id"]
        canceled = row["job_status"] == "canceled"
        outcome = "canceled" if canceled else "ambiguous"
        message = "interrupted invocation after verified host restart"
        connection.execute(
            """UPDATE execution_jobs
               SET status = ?, fence_epoch = ?, retry_eligible = 0,
                   failure_message = ?, updated_at = ? WHERE job_id = ?""",
            (outcome, row["claim_epoch"] + 1, row["failure_message"] if canceled else message,
             timestamp, job_id),
        )
        connection.execute(
            """UPDATE execution_attempts SET status = ?, failure_class = ?, completed_at = ?
               WHERE job_id = ? AND attempt_id = ?""",
            ("canceled" if canceled else "failed", outcome, timestamp, job_id, attempt_id),
        )
        connection.execute(
            "UPDATE generation_jobs SET status = 'failed', updated_at = ? WHERE job_id = ?",
            (timestamp, job_id),
        )
        connection.execute(
            """UPDATE generation_attempts SET status = 'failed', finished_at = ?, error_message = ?
               WHERE job_id = ? AND attempt_id = ?""",
            (timestamp, message, job_id, attempt_id),
        )
        connection.execute(
            """UPDATE execution_resource SET state = 'quarantined', reason = ?, updated_at = ?
               WHERE id = 1""",
            (message, timestamp),
        )
        if not AdmissionPersistence.finish(
            connection, job_id, decision="quarantined", reason=message, timestamp=timestamp
        ):
            raise RuntimeError("restart recovery admission quarantine was rejected")

    def current_attempt(self, job_id: str) -> dict[str, object] | None:
        """Return private recovery metadata for the current attempt."""
        with self._connection() as connection:
            row = connection.execute(
                """SELECT attempts.*, execution.status AS job_status,
                          execution.failure_message AS job_failure_message,
                          execution.max_attempts, execution.fence_epoch,
                          execution.containment_contract AS job_containment_contract
                   FROM execution_jobs AS execution
                   JOIN execution_attempts AS attempts
                     ON attempts.attempt_id = execution.current_attempt_id
                   WHERE execution.job_id = ?""",
                (job_id,),
            ).fetchone()
            return None if row is None else dict(row)

    def assert_attempt_authority(
        self,
        job_id: str,
        attempt_id: str,
        owner_id: str | None,
        claim_epoch: int | None,
    ) -> bool:
        """Read whether a claim is still the job's current publication authority."""
        with self._connection() as connection:
            return self._attempt_authorized(connection, job_id, attempt_id, owner_id, claim_epoch)

    @staticmethod
    def _attempt_authorized(
        connection: sqlite3.Connection,
        job_id: str,
        attempt_id: str,
        owner_id: str | None,
        claim_epoch: int | None,
    ) -> bool:
        if owner_id is None or claim_epoch is None:
            return False
        return connection.execute(
            """SELECT 1 FROM execution_jobs AS jobs
               JOIN execution_attempts AS attempts
                 ON attempts.attempt_id = jobs.current_attempt_id
               WHERE jobs.job_id = ? AND jobs.current_attempt_id = ?
                 AND jobs.fence_epoch = ? AND attempts.owner_id = ?
                 AND attempts.claim_epoch = ? AND attempts.status = 'running'""",
            (job_id, attempt_id, claim_epoch, owner_id, claim_epoch),
        ).fetchone() is not None

    def renew_attempt(
        self,
        job_id: str,
        attempt_id: str,
        owner_id: str,
        claim_epoch: int,
        heartbeat_at: str,
        lease_expires_at: str,
    ) -> bool:
        """Extend one still-current lease and report whether authority remains."""
        with self._connection(transaction=True) as connection:
            if not self._attempt_authorized(
                connection, job_id, attempt_id, owner_id, claim_epoch
            ):
                return False
            updated = connection.execute(
                """UPDATE execution_attempts
                   SET heartbeat_at = ?, lease_expires_at = ?
                   WHERE attempt_id = ? AND job_id = ? AND owner_id = ?
                     AND claim_epoch = ? AND status = 'running'""",
                (heartbeat_at, lease_expires_at, attempt_id, job_id, owner_id, claim_epoch),
            )
            return updated.rowcount == 1

    @staticmethod
    def _attempt_requires_process_tree_resource_release(
        connection: sqlite3.Connection,
        job_id: str,
        attempt_id: str,
    ) -> bool:
        """Return whether the admitted adapter denies direct-child release.

        The immutable adapter identities on the admitted job and its attempt
        must agree before configuration is considered. A ComfyUI identity
        always requires process-tree evidence, even when an older configuration
        omitted the release declaration. Missing or malformed persisted
        configuration fails closed. The helper is consulted only after a
        launched child has a termination observation; pre-spawn failures have
        no descendant process to contain.
        """
        row = connection.execute(
            """SELECT jobs.adapter_id AS admitted_adapter_id,
                      admitted_attempt.adapter_id AS attempt_adapter_id,
                      jobs.adapter_configuration_json
            FROM generation_jobs AS jobs
            JOIN generation_attempts AS admitted_attempt
              ON admitted_attempt.job_id = jobs.job_id
            JOIN execution_attempts AS attempts
              ON attempts.attempt_id = admitted_attempt.attempt_id
            WHERE jobs.job_id = ? AND attempts.attempt_id = ?""",
            (job_id, attempt_id),
        ).fetchone()
        if row is None:
            return True
        admitted_adapter_id = row["admitted_adapter_id"]
        attempt_adapter_id = row["attempt_adapter_id"]
        if (
            not isinstance(admitted_adapter_id, str)
            or not isinstance(attempt_adapter_id, str)
            or not admitted_adapter_id
            or admitted_adapter_id != attempt_adapter_id
        ):
            return True
        try:
            configuration = json.loads(str(row["adapter_configuration_json"]))
        except (TypeError, ValueError):
            return True
        if not isinstance(configuration, Mapping):
            return True
        if (
            configuration.get("backend_kind") == COMFYUI_RESOLVED_BACKEND_KIND
            and admitted_adapter_id != COMFYUI_ADAPTER_ID
        ):
            return True
        return configuration_requires_process_tree_resource_release(
            configuration,
            adapter_id=admitted_adapter_id,
        )

    @staticmethod
    def _uses_native_group(connection: sqlite3.Connection, job_id: str) -> bool:
        row = connection.execute(
            """SELECT COALESCE(generation.adapter_id, inference.adapter_id)
               FROM execution_jobs AS execution
               LEFT JOIN generation_jobs AS generation
                 ON generation.job_id = execution.job_id
               LEFT JOIN inference_requests AS inference
                 ON inference.job_id = execution.job_id
               WHERE execution.job_id = ?""",
            (job_id,),
        ).fetchone()
        return row is not None and row[0] in {
            NATIVE_IMAGE_ADAPTER_ID,
            LLAMA_CPP_ADAPTER_ID,
        }

    @staticmethod
    def _native_group_empty(
        connection: sqlite3.Connection, job_id: str, attempt_id: str
    ) -> bool:
        inference = connection.execute(
            """SELECT attempts.observation_evidence_json
               FROM execution_jobs AS jobs
               JOIN execution_attempts AS attempts
                 ON attempts.attempt_id = ? AND attempts.job_id = jobs.job_id
               WHERE jobs.job_id = ? AND jobs.workload_kind = 'inference'""",
            (attempt_id, job_id),
        ).fetchone()
        if inference is not None:
            if inference["observation_evidence_json"] is None:
                return False
            observed = json.loads(str(inference["observation_evidence_json"]))
            validate_observed_record(observed)
            return (
                observed["attempt_id"] == attempt_id
                and observation_proves_reaped_child(observed)
                and observed.get("process_group_terminated") is True
            )
        backend = SQLiteStore._generation_backend_execution(connection, job_id, attempt_id)
        if backend is None or backend["state"] != "observed":
            return False
        observed = backend["observed"]
        assert isinstance(observed, dict)
        return (
            observation_proves_reaped_child(observed)
            and observed.get("process_group_terminated") is True
        )

    @classmethod
    def _resource_release_proven(
        cls,
        connection: sqlite3.Connection,
        job_id: str,
        attempt_id: str,
        *,
        containment_contract: str | None,
        effective_termination_proven: bool,
        direct_child_termination_proven: bool,
        prelaunch_refusal: bool = False,
    ) -> bool:
        """Return whether trusted evidence permits reuse of the T06 lease.

        A direct-child observation proves only that the application's child
        was reaped. Adapters that require process-tree evidence must remain
        quarantined because this supervisor does not observe descendants. A
        legacy containment declaration cannot override that adapter policy.
        A current process may assert that it never started a child; that
        assertion releases only while no durable launch evidence exists.
        """
        if prelaunch_refusal:
            return effective_termination_proven and not cls._attempt_has_launch_evidence(
                connection, job_id, attempt_id
            )
        if cls._uses_native_group(connection, job_id):
            return effective_termination_proven and cls._native_group_empty(
                connection, job_id, attempt_id
            )
        if cls._attempt_requires_process_tree_resource_release(
            connection, job_id, attempt_id
        ):
            return False
        if not effective_termination_proven:
            return False
        if containment_contract is not None:
            return True
        return direct_child_termination_proven

    @staticmethod
    def _attempt_has_launch_evidence(
        connection: sqlite3.Connection,
        job_id: str,
        attempt_id: str,
    ) -> bool:
        """Return whether durable evidence records a process launch."""
        inference = connection.execute(
            """SELECT attempts.launch_evidence_json
               FROM execution_jobs AS jobs
               JOIN execution_attempts AS attempts
                 ON attempts.attempt_id = ? AND attempts.job_id = jobs.job_id
               WHERE jobs.job_id = ? AND jobs.workload_kind = 'inference'""",
            (attempt_id, job_id),
        ).fetchone()
        if inference is not None:
            launch_json = inference["launch_evidence_json"]
            if launch_json is None:
                return False
            launch = json.loads(str(launch_json))
            validate_launch_record(launch)
            if launch.get("attempt_id") != attempt_id:
                raise BackendEvidenceError(
                    "inference launch evidence identifies a different attempt"
                )
            return True
        row = connection.execute(
            "SELECT state FROM backend_executions "
            "WHERE job_id = ? AND attempt_id = ?",
            (job_id, attempt_id),
        ).fetchone()
        if row is None:
            return False
        state = str(row["state"])
        if state not in EXECUTION_STATES:
            raise BackendEvidenceError("stored backend execution has unknown state")
        return state in {"launched", "observed"}

    @staticmethod
    def _attempt_termination_evidence(
        connection: sqlite3.Connection,
        job_id: str,
        attempt_id: str,
    ) -> bool:
        """Return whether a validated reaped-child observation is persisted.

        Missing or pre-observation rows are not proof. Malformed persisted
        evidence raises so finalization cannot convert it into a release.
        """
        inference = connection.execute(
            """SELECT attempts.observation_evidence_json
               FROM execution_jobs AS jobs
               JOIN execution_attempts AS attempts
                 ON attempts.attempt_id = ? AND attempts.job_id = jobs.job_id
               WHERE jobs.job_id = ? AND jobs.workload_kind = 'inference'""",
            (attempt_id, job_id),
        ).fetchone()
        if inference is not None:
            observation_json = inference["observation_evidence_json"]
            if observation_json is None:
                return False
            observed = json.loads(str(observation_json))
            validate_observed_record(observed)
            if observed.get("attempt_id") != attempt_id:
                raise BackendEvidenceError(
                    "inference observation identifies a different attempt"
                )
            return observation_proves_reaped_child(observed)
        record = SQLiteStore._generation_backend_execution(connection, job_id, attempt_id)
        if record is None or record["state"] != "observed":
            return False
        observed = record["observed"]
        if not isinstance(observed, dict):
            raise BackendEvidenceError("observed backend execution evidence is missing")
        return observation_proves_reaped_child(observed)

    def termination_evidence_proven(self, job_id: str, attempt_id: str) -> bool:
        """Read whether this attempt has durable, validated reaped-child proof."""
        with self._connection() as connection:
            return self._attempt_termination_evidence(connection, job_id, attempt_id)

    def attempt_termination_proven(self, job_id: str, attempt_id: str) -> bool:
        """Return termination proof under the attempt's persisted adapter policy.

        ComfyUI attempts accept only validated direct-child observation. A
        containment contract cannot substitute for process-tree evidence.
        Historical adapters retain their trusted contract-or-observation
        behavior.
        """
        with self._connection() as connection:
            return self._attempt_termination_proven(
                connection, job_id, attempt_id
            )

    @classmethod
    def _attempt_termination_proven(
        cls,
        connection: sqlite3.Connection,
        job_id: str,
        attempt_id: str,
    ) -> bool:
        if cls._uses_native_group(connection, job_id):
            return cls._native_group_empty(connection, job_id, attempt_id)
        direct_child_termination_proven = cls._attempt_termination_evidence(
            connection, job_id, attempt_id
        )
        if cls._attempt_requires_process_tree_resource_release(
            connection, job_id, attempt_id
        ):
            return direct_child_termination_proven
        row = connection.execute(
            """SELECT containment_contract, process_contained
               FROM execution_attempts
               WHERE job_id = ? AND attempt_id = ?""",
            (job_id, attempt_id),
        ).fetchone()
        if row is None:
            return direct_child_termination_proven
        contract = row["containment_contract"]
        return direct_child_termination_proven or (
            isinstance(contract, str)
            and bool(contract)
            and bool(row["process_contained"])
        )

    @staticmethod
    def _generation_backend_execution(
        connection: sqlite3.Connection, job_id: str, attempt_id: str,
    ) -> dict[str, object] | None:
        row = connection.execute(
            """SELECT executions.*, admitted.adapter_configuration_json, admitted.adapter_id
               FROM backend_executions AS executions
               JOIN generation_jobs AS admitted ON admitted.job_id = executions.job_id
               WHERE executions.job_id = ? AND executions.attempt_id = ?""",
            (job_id, attempt_id),
        ).fetchone()
        return None if row is None else SQLiteStore._decode_backend_execution(row)

    @staticmethod
    def _generation_selects_metal(connection: sqlite3.Connection, job_id: str) -> bool:
        row = connection.execute(
            "SELECT adapter_configuration_json FROM generation_jobs WHERE job_id = ? AND adapter_id = ?",
            (job_id, NATIVE_IMAGE_ADAPTER_ID),
        ).fetchone()
        return row is not None and _persisted_metal_configuration(
            NATIVE_IMAGE_ADAPTER_ID, row["adapter_configuration_json"],
        ) is not None

    @staticmethod
    def _stopped_generation_attempt(
        connection: sqlite3.Connection, job_id: str, attempt_id: str,
    ) -> bool:
        if not SQLiteStore._generation_selects_metal(connection, job_id):
            return False
        backend = SQLiteStore._generation_backend_execution(connection, job_id, attempt_id)
        observed = None if backend is None else backend["observed"]
        return isinstance(observed, dict) and observed.get("stop_reason") is not None

    @staticmethod
    def _decode_backend_execution(row: sqlite3.Row) -> dict[str, object]:
        """Validate one persisted execution row and return its full records."""
        attempt_id = str(row["attempt_id"])
        try:
            resolved = json.loads(str(row["resolved_json"]))
            launch = (
                None if row["launch_json"] is None else json.loads(str(row["launch_json"]))
            )
            observed = (
                None
                if row["observed_json"] is None
                else json.loads(str(row["observed_json"]))
            )
        except (TypeError, ValueError) as error:
            raise BackendEvidenceError(
                "stored backend execution evidence is not valid JSON"
            ) from error
        if not isinstance(resolved, dict):
            raise BackendEvidenceError("stored resolved evidence must be an object")
        if (
            type(resolved.get("schema_version")) is int
            and resolved.get("schema_version") in COMFYUI_RESOLVED_RECORD_SCHEMA_VERSIONS
        ):
            try:
                persisted_approval = _persisted_workflow_approval(
                    row["adapter_configuration_json"]
                )
            except (IndexError, KeyError) as error:
                raise BackendEvidenceError(
                    "stored ComfyUI execution is missing its persisted workflow approval"
                ) from error
            validate_resolved_record(
                resolved,
                expected_workflow_approval=persisted_approval,
            )
            _validate_persisted_comfyui_privacy_configuration(
                resolved, row["adapter_configuration_json"]
            )
        else:
            validate_resolved_record(resolved)
        _bind_metal_resolved_selection(
            resolved, row["adapter_id"], row["adapter_configuration_json"],
        )
        if resolved.get("attempt_id") != attempt_id:
            raise BackendEvidenceError("resolved evidence identifies a different attempt")
        if resolved.get("candidate_id") != str(row["candidate_id"]):
            raise BackendEvidenceError("resolved evidence candidate identity diverged")
        if resolved.get("backend_kind") != str(row["backend_kind"]):
            raise BackendEvidenceError("resolved evidence backend kind diverged")
        if backend_digest(resolved) != str(row["resolved_digest"]):
            raise BackendEvidenceError("resolved evidence digest does not match its bytes")
        state = str(row["state"])
        if state not in EXECUTION_STATES:
            raise BackendEvidenceError("stored backend execution has an unknown state")
        if state in {"launched", "observed"}:
            if launch is None or row["launch_at"] is None:
                raise BackendEvidenceError("launched evidence is missing its launch record")
            if not isinstance(launch, dict):
                raise BackendEvidenceError("stored launch evidence must be an object")
            validate_launch_record(launch)
            if launch.get("attempt_id") != attempt_id:
                raise BackendEvidenceError("launch evidence identifies a different attempt")
            SQLiteStore._validate_launch_matches_resolved(resolved, launch)
        elif launch is not None or row["launch_at"] is not None:
            raise BackendEvidenceError("resolved evidence carries an unexpected launch record")
        if state == "observed":
            if observed is None or row["observed_at"] is None:
                raise BackendEvidenceError("observed evidence is missing its observation record")
            if not isinstance(observed, dict):
                raise BackendEvidenceError("stored observation evidence must be an object")
            validate_observed_record(observed)
            SQLiteStore._bind_observation_version(resolved, observed)
            if observed.get("attempt_id") != attempt_id:
                raise BackendEvidenceError(
                    "observation evidence identifies a different attempt"
                )
        elif observed is not None or row["observed_at"] is not None:
            raise BackendEvidenceError(
                "pre-observation evidence carries an unexpected observation record"
            )
        return {
            "job_id": str(row["job_id"]),
            "attempt_id": attempt_id,
            "backend_kind": str(row["backend_kind"]),
            "candidate_id": str(row["candidate_id"]),
            "state": state,
            "resolved_digest": str(row["resolved_digest"]),
            "resolved_at": str(row["resolved_at"]),
            "launch_at": None if row["launch_at"] is None else str(row["launch_at"]),
            "observed_at": (
                None if row["observed_at"] is None else str(row["observed_at"])
            ),
            "resolved": resolved,
            "launch": launch,
            "observed": observed,
        }

    @staticmethod
    def _bind_observation_version(
        resolved: dict[str, object], observed: dict[str, object],
    ) -> None:
        expected = (
            backend_provenance.METAL_OBSERVED_RECORD_SCHEMA_VERSION
            if resolved["schema_version"] == backend_provenance.METAL_RESOLVED_RECORD_SCHEMA_VERSION
            else backend_provenance.RECORD_SCHEMA_VERSION
        )
        if observed["schema_version"] != expected:
            raise BackendEvidenceError("observation version does not match the resolved execution")

    @staticmethod
    def _validate_launch_matches_resolved(
        resolved: Mapping[str, object], launch: Mapping[str, object]
    ) -> None:
        """Refuse launch evidence that names a different invocation.

        The launch record is written by the application-owned supervisor with
        the exact argv and environment it spawned. Comparing it with the
        immutable resolved plan ties a later observation to the process the
        pre-dispatch policy approved.
        """
        if launch.get("argv") != resolved.get("argv"):
            raise BackendEvidenceError(
                "launch argv does not match the resolved invocation"
            )
        environment = resolved.get("environment")
        if not isinstance(environment, Mapping):
            raise BackendEvidenceError("resolved environment evidence is malformed")
        names = environment.get("names")
        values = environment.get("values")
        if not isinstance(names, list) or not isinstance(values, Mapping):
            raise BackendEvidenceError("resolved environment evidence is malformed")
        launch_environment = launch.get("environment")
        if not isinstance(launch_environment, Mapping):
            raise BackendEvidenceError("launch environment evidence is malformed")
        if set(launch_environment) != set(names):
            raise BackendEvidenceError(
                "launch environment names do not match the resolved invocation"
            )
        for name, value in values.items():
            if launch_environment.get(name) != value:
                raise BackendEvidenceError(
                    "launch environment values do not match the resolved invocation"
                )

    def get_backend_execution(
        self,
        job_id: str,
        attempt_id: str | None = None,
    ) -> dict[str, object] | None:
        """Return full validated execution records for one attempt.

        With no explicit attempt, only the job's current attempt is considered.
        A missing evidence row returns ``None``; a malformed row raises.
        """
        with self._connection() as connection:
            if attempt_id is None:
                row = connection.execute(
                    """SELECT executions.*, admitted.adapter_id,
                              admitted.adapter_configuration_json AS adapter_configuration_json
                       FROM execution_jobs AS jobs
                       JOIN generation_jobs AS admitted
                         ON admitted.job_id = jobs.job_id
                       JOIN backend_executions AS executions
                         ON executions.attempt_id = jobs.current_attempt_id
                       WHERE jobs.job_id = ?""",
                    (job_id,),
                ).fetchone()
            else:
                attempt = connection.execute(
                    "SELECT 1 FROM execution_attempts WHERE job_id = ? AND attempt_id = ?",
                    (job_id, attempt_id),
                ).fetchone()
                if attempt is None:
                    raise RecordNotFoundError(
                        f"attempt {attempt_id} does not belong to job {job_id}"
                    )
                row = connection.execute(
                    """SELECT executions.*, admitted.adapter_id,
                              admitted.adapter_configuration_json AS adapter_configuration_json
                       FROM backend_executions AS executions
                       JOIN generation_jobs AS admitted
                         ON admitted.job_id = executions.job_id
                       WHERE executions.job_id = ? AND executions.attempt_id = ?""",
                    (job_id, attempt_id),
                ).fetchone()
        if row is None:
            return None
        return self._decode_backend_execution(row)

    @staticmethod
    def _require_backend_authority(
        connection: sqlite3.Connection,
        job_id: str,
        attempt_id: str,
        owner_id: str | None,
        claim_epoch: int | None,
        *,
        settle_cancellation: bool = False,
    ) -> None:
        """Refuse evidence writes from a stale owner, epoch, or attempt."""
        if SQLiteStore._attempt_authorized(
            connection, job_id, attempt_id, owner_id, claim_epoch
        ):
            return
        # A canceled owner may still report the child it already started. This
        # evidence cannot authorize dispatch or restore publication authority.
        canceled_native_attempt = (
            settle_cancellation
            and SQLiteStore._uses_native_group(connection, job_id)
            and connection.execute(
                """SELECT 1 FROM execution_jobs AS jobs
                   JOIN execution_attempts AS attempts
                     ON attempts.attempt_id = jobs.current_attempt_id
                   JOIN execution_resource AS resource ON resource.id = 1
                   WHERE jobs.job_id = ? AND jobs.status = 'canceled'
                     AND jobs.current_attempt_id = ? AND jobs.fence_epoch = ? + 1
                     AND attempts.status = 'running' AND attempts.owner_id = ?
                     AND attempts.claim_epoch = ? AND resource.state = 'claimed'
                     AND resource.job_id = jobs.job_id
                     AND resource.attempt_id = attempts.attempt_id
                     AND resource.owner_id = attempts.owner_id""",
                (job_id, attempt_id, claim_epoch, owner_id, claim_epoch),
            ).fetchone() is not None
        )
        if not canceled_native_attempt:
            raise BackendEvidenceError(
                "attempt ownership, epoch, or current-job authority is stale; "
                "execution evidence was not written"
            )

    def insert_resolved_execution(
        self,
        *,
        job_id: str,
        attempt_id: str,
        owner_id: str | None,
        claim_epoch: int | None,
        record: dict[str, object],
        timestamp: str,
    ) -> str:
        """Insert the immutable resolved plan for one current attempt.

        The record is validated before the transaction. The digest is computed
        from the same canonical bytes that a later read recomputes. Only one
        resolved insert is accepted per attempt.
        """
        if record.get("attempt_id") != attempt_id:
            raise BackendEvidenceError("resolved evidence identifies a different attempt")
        resolved_json = serialize_resolved_record(record)
        resolved_digest = backend_digest(record)
        with self._connection(transaction=True) as connection:
            self._require_backend_authority(
                connection, job_id, attempt_id, owner_id, claim_epoch
            )
            selected = connection.execute(
                "SELECT adapter_id, adapter_configuration_json FROM generation_jobs WHERE job_id = ?",
                (job_id,),
            ).fetchone()
            _bind_metal_resolved_selection(
                record,
                None if selected is None else selected["adapter_id"],
                None if selected is None else selected["adapter_configuration_json"],
            )
            if (
                type(record.get("schema_version")) is int
                and record.get("schema_version") in COMFYUI_RESOLVED_RECORD_SCHEMA_VERSIONS
            ):
                if selected is None:
                    raise BackendEvidenceError(
                        "resolved ComfyUI execution has no persisted adapter configuration"
                    )
                persisted_approval = _persisted_workflow_approval(
                    selected["adapter_configuration_json"]
                )
                validate_resolved_record(
                    record,
                    expected_workflow_approval=persisted_approval,
                )
                _validate_persisted_comfyui_privacy_configuration(
                    record, selected["adapter_configuration_json"]
                )
            try:
                connection.execute(
                    """INSERT INTO backend_executions
                       (attempt_id, job_id, backend_kind, candidate_id, resolved_json,
                        resolved_digest, resolved_at, launch_json, launch_at,
                        observed_json, observed_at, state)
                       VALUES (?, ?, ?, ?, ?, ?, ?, NULL, NULL, NULL, NULL, 'resolved')""",
                    (
                        attempt_id,
                        job_id,
                        str(record["backend_kind"]),
                        str(record["candidate_id"]),
                        resolved_json,
                        resolved_digest,
                        timestamp,
                    ),
                )
            except sqlite3.IntegrityError as error:
                raise BackendEvidenceError(
                    "resolved execution evidence already exists for this attempt"
                ) from error
        return resolved_digest

    def mark_inference_execution_launched(
        self,
        *,
        job_id: str,
        attempt_id: str,
        owner_id: str | None,
        claim_epoch: int | None,
        record: dict[str, object],
        timestamp: str,
    ) -> None:
        """Persist the direct launch fact on the shared inference attempt."""
        validate_launch_record(record)
        if record.get("attempt_id") != attempt_id:
            raise BackendEvidenceError("launch evidence identifies a different attempt")
        with self._connection(transaction=True) as connection:
            workload = connection.execute(
                "SELECT workload_kind FROM execution_jobs WHERE job_id = ?",
                (job_id,),
            ).fetchone()
            if workload is None or workload["workload_kind"] != "inference":
                raise BackendEvidenceError("launch evidence requires an inference attempt")
            self._require_backend_authority(
                connection,
                job_id,
                attempt_id,
                owner_id,
                claim_epoch,
                settle_cancellation=True,
            )
            updated = connection.execute(
                """UPDATE execution_attempts
                   SET launch_evidence_json = ?, launch_evidence_at = ?
                   WHERE job_id = ? AND attempt_id = ?
                     AND launch_evidence_json IS NULL AND status = 'running'""",
                (backend_canonical_json(record), timestamp, job_id, attempt_id),
            )
            if updated.rowcount != 1:
                raise BackendEvidenceError(
                    "inference launch evidence was already recorded or attempt is stale"
                )

    def mark_inference_execution_observed(
        self,
        *,
        job_id: str,
        attempt_id: str,
        owner_id: str | None,
        claim_epoch: int | None,
        record: dict[str, object],
        timestamp: str,
    ) -> None:
        """Persist a reaped-child observation on the shared inference attempt."""
        validate_observed_record(record)
        if record.get("attempt_id") != attempt_id:
            raise BackendEvidenceError("observation evidence identifies a different attempt")
        with self._connection(transaction=True) as connection:
            workload = connection.execute(
                "SELECT workload_kind FROM execution_jobs WHERE job_id = ?",
                (job_id,),
            ).fetchone()
            if workload is None or workload["workload_kind"] != "inference":
                raise BackendEvidenceError(
                    "observation evidence requires an inference attempt"
                )
            self._require_backend_authority(
                connection,
                job_id,
                attempt_id,
                owner_id,
                claim_epoch,
                settle_cancellation=True,
            )
            updated = connection.execute(
                """UPDATE execution_attempts
                   SET observation_evidence_json = ?, observation_evidence_at = ?
                   WHERE job_id = ? AND attempt_id = ?
                     AND launch_evidence_json IS NOT NULL
                     AND observation_evidence_json IS NULL AND status = 'running'""",
                (backend_canonical_json(record), timestamp, job_id, attempt_id),
            )
            if updated.rowcount != 1:
                raise BackendEvidenceError(
                    "inference launch was not recorded or observation is stale"
                )

    def mark_execution_launched(
        self,
        *,
        job_id: str,
        attempt_id: str,
        owner_id: str | None,
        claim_epoch: int | None,
        record: dict[str, object],
        timestamp: str,
    ) -> None:
        """Record exactly one resolved-to-launched transition."""
        validate_launch_record(record)
        if record.get("attempt_id") != attempt_id:
            raise BackendEvidenceError("launch evidence identifies a different attempt")
        with self._connection(transaction=True) as connection:
            self._require_backend_authority(
                connection, job_id, attempt_id, owner_id, claim_epoch,
                settle_cancellation=True,
            )
            if self._generation_selects_metal(connection, job_id):
                backend = self._generation_backend_execution(connection, job_id, attempt_id)
                if backend is None or backend["state"] != "resolved":
                    raise BackendEvidenceError(
                        "backend execution is not resolved; launch evidence was not written"
                    )
                self._validate_launch_matches_resolved(backend["resolved"], record)
            updated = connection.execute(
                """UPDATE backend_executions
                   SET launch_json = ?, launch_at = ?, state = 'launched'
                   WHERE job_id = ? AND attempt_id = ? AND state = 'resolved'""",
                (backend_canonical_json(record), timestamp, job_id, attempt_id),
            )
            if updated.rowcount != 1:
                raise BackendEvidenceError(
                    "backend execution is not resolved; launch evidence was not written"
                )

    def mark_execution_observed(
        self,
        *,
        job_id: str,
        attempt_id: str,
        owner_id: str | None,
        claim_epoch: int | None,
        record: dict[str, object],
        timestamp: str,
    ) -> None:
        """Record exactly one launched-to-observed transition."""
        validate_observed_record(record)
        if record.get("attempt_id") != attempt_id:
            raise BackendEvidenceError("observation evidence identifies a different attempt")
        with self._connection(transaction=True) as connection:
            self._require_backend_authority(
                connection, job_id, attempt_id, owner_id, claim_epoch,
                settle_cancellation=True,
            )
            row = connection.execute(
                """SELECT resolved_json FROM backend_executions
                   WHERE job_id = ? AND attempt_id = ? AND state = 'launched'""",
                (job_id, attempt_id),
            ).fetchone()
            if row is None:
                raise BackendEvidenceError(
                    "backend execution was not launched; observation evidence was not written"
                )
            try:
                resolved = json.loads(row["resolved_json"])
            except (TypeError, ValueError) as error:
                raise BackendEvidenceError("stored resolved evidence is not valid JSON") from error
            if not isinstance(resolved, dict) or type(resolved.get("schema_version")) is not int:
                raise BackendEvidenceError("stored resolved evidence is missing its version")
            self._bind_observation_version(resolved, record)
            updated = connection.execute(
                """UPDATE backend_executions
                   SET observed_json = ?, observed_at = ?, state = 'observed'
                   WHERE job_id = ? AND attempt_id = ? AND state = 'launched'""",
                (backend_canonical_json(record), timestamp, job_id, attempt_id),
            )
            if updated.rowcount != 1:
                raise BackendEvidenceError(
                    "backend execution was not launched; observation evidence "
                    "was not written"
                )

    def complete_execution(
        self, artifact: GenerationArtifact, timestamp: str, *,
        publication_id: str | None = None, sources: tuple[ArtifactSource, ...] = (),
        attempt_owner_id: str | None = None, claim_epoch: int | None = None,
    ) -> None:
        """Commit an artifact and release work only with trusted termination proof.

        A rejected admission completion transition raises before the transaction
        commits, so execution, publication, and resource finalization are atomic.
        """
        with self._connection(transaction=True) as connection:
            row = connection.execute(
                "SELECT status, output_slot_id FROM generation_jobs WHERE job_id = ?", (artifact.job_id,)
            ).fetchone()
            if row is None:
                raise RecordNotFoundError(f"job not found: {artifact.job_id}")
            if row["status"] != "running":
                raise RuntimeError(f"job {artifact.job_id} is not running")
            if row["output_slot_id"] != artifact.output_slot_id:
                raise RuntimeError("artifact output slot does not belong to job")
            attempt = connection.execute(
                """SELECT status, process_contained, containment_contract, owner_id
                   FROM execution_attempts
                   WHERE job_id = ? AND attempt_id = ?""",
                (artifact.job_id, artifact.attempt_id),
            ).fetchone()
            if attempt is None:
                raise RuntimeError(
                    f"attempt {artifact.attempt_id} does not belong to job {artifact.job_id}"
                )
            if attempt["status"] != "running":
                raise RuntimeError(
                    f"attempt {artifact.attempt_id} for job {artifact.job_id} is not running"
                )
            if self._stopped_generation_attempt(connection, artifact.job_id, artifact.attempt_id):
                raise BackendEvidenceError("stopped attempts cannot publish a generated artifact")
            if self._uses_native_group(connection, artifact.job_id) and not self._native_group_empty(
                connection, artifact.job_id, artifact.attempt_id
            ):
                raise BackendEvidenceError("native attempt lacks confirmed group termination")
            if publication_id is None:
                raise RuntimeError(
                    "generated artifact completion requires a publication journal row"
                )
            if not self._attempt_authorized(
                connection, artifact.job_id, artifact.attempt_id,
                attempt_owner_id, claim_epoch,
            ):
                raise RuntimeError("attempt ownership, epoch, or current-job authority is stale")
            connection.execute(
                """INSERT INTO generation_artifacts (
                    artifact_id, job_id, attempt_id, output_slot_id, path, media_type,
                    image_format, width, height, file_size, sha256, created_at, origin
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'generated')""",
                (
                    artifact.artifact_id,
                    artifact.job_id,
                    artifact.attempt_id,
                    artifact.output_slot_id,
                    artifact.path,
                    artifact.media_type,
                    artifact.image_format,
                    artifact.width,
                    artifact.height,
                    artifact.file_size,
                    artifact.sha256,
                    artifact.created_at,
                ),
            )
            updated_job = connection.execute(
                """UPDATE generation_jobs SET status = 'succeeded', updated_at = ?
                   WHERE job_id = ? AND status = 'running'""",
                (timestamp, artifact.job_id),
            )
            if updated_job.rowcount != 1:
                raise RuntimeError(f"job {artifact.job_id} could not be marked succeeded")
            updated_attempt = connection.execute(
                """UPDATE generation_attempts
                   SET status = 'succeeded', finished_at = ?, error_message = NULL
                   WHERE attempt_id = ? AND job_id = ? AND status = 'running'""",
                (timestamp, artifact.attempt_id, artifact.job_id),
            )
            if updated_attempt.rowcount != 1:
                raise RuntimeError(
                    f"attempt {artifact.attempt_id} for job {artifact.job_id} "
                    "could not be marked succeeded"
                )

            self._insert_sources(connection, artifact.artifact_id, sources)
            if publication_id is not None:
                self._commit_publication_row(
                    connection,
                    publication_id,
                    artifact.artifact_id,
                    attempt_id=artifact.attempt_id,
                    attempt_owner_id=attempt_owner_id,
                    claim_epoch=claim_epoch,
                )
            direct_child_termination_proven = self._attempt_termination_evidence(
                connection, artifact.job_id, artifact.attempt_id
            )
            process_tree_required = (
                self._attempt_requires_process_tree_resource_release(
                    connection, artifact.job_id, artifact.attempt_id
                )
            )
            termination_proven = self._attempt_termination_proven(
                connection, artifact.job_id, artifact.attempt_id
            )
            resource_release_proven = self._resource_release_proven(
                connection,
                artifact.job_id,
                artifact.attempt_id,
                containment_contract=attempt["containment_contract"],
                effective_termination_proven=termination_proven,
                direct_child_termination_proven=direct_child_termination_proven,
            )
            # This field records the adapter-scoped proof used to release T06.
            # The observation row retains the separate direct-child fact.
            connection.execute(
                """UPDATE execution_attempts
                   SET status = 'succeeded', completed_at = ?, failure_class = NULL,
                   termination_proven = ?
                   WHERE attempt_id = ? AND job_id = ? AND status = 'running'""",
                (
                    timestamp,
                    int(resource_release_proven),
                    artifact.attempt_id,
                    artifact.job_id,
                ),
            )
            connection.execute(
                """UPDATE execution_jobs
                   SET status = 'succeeded', retry_eligible = 0,
                   failure_message = NULL, updated_at = ?
                   WHERE job_id = ? AND status = 'running'""",
                (timestamp, artifact.job_id),
            )
            if resource_release_proven:
                connection.execute(
                    """UPDATE execution_resource
                       SET state = 'available', job_id = NULL, attempt_id = NULL,
                       owner_id = NULL, reason = NULL, updated_at = ? WHERE id = 1""",
                    (timestamp,),
                )
                admission_state = "released"
                admission_reason = "termination_and_publication_reconciled"
            else:
                quarantine_reason = (
                    "successful publication lacks required process-tree "
                    "termination evidence"
                    if process_tree_required
                    else "successful publication has no trusted "
                    "process-termination proof"
                )
                connection.execute(
                    """UPDATE execution_resource
                       SET state = 'quarantined', job_id = ?, attempt_id = ?,
                       owner_id = ?, reason = ?, updated_at = ? WHERE id = 1""",
                    (
                        artifact.job_id,
                        artifact.attempt_id,
                        attempt["owner_id"],
                        quarantine_reason,
                        timestamp,
                    ),
                )
                admission_state = "quarantined"
                admission_reason = quarantine_reason
            admission_finished = AdmissionPersistence.finish(
                connection,
                artifact.job_id,
                decision=admission_state,
                reason=admission_reason,
                timestamp=timestamp,
            )
            if not admission_finished:
                raise RuntimeError("admission completion transition was rejected")

    def finalize_inference_attempt(
        self,
        *,
        job_id: str,
        attempt_id: str,
        outcome: str,
        completion_reason: str,
        response_bytes: bytes,
        response_size: int,
        response_sha256: str,
        validation_json: str,
        result_json: str | None,
        timestamp: str,
        attempt_owner_id: str,
        claim_epoch: int,
        termination_proven: bool,
        failure_class: str | None = None,
        prelaunch_refusal: bool = False,
    ) -> bool:
        """Persist one inference outcome and atomically settle T06 ownership.

        A repair is scheduled only for the fixed invalid-output categories,
        only after the first attempt, and only when the supervised process
        group is proven empty before the persisted request deadline.
        A second repairable invalid response is recorded as repair-exhausted.
        Successful values are committed only when the shared resource can be
        released with validated termination evidence.
        """
        allowed_outcomes = {
            "succeeded",
            "refused",
            "calibration_succeeded",
            "invalid_output",
            "repair_exhausted",
            "response_cap_exceeded",
            "runtime_failure",
            "timeout",
            "canceled",
        }
        if outcome not in allowed_outcomes:
            raise ValueError("unsupported inference outcome")
        if completion_reason not in {
            "end_of_sequence",
            "stop_sequence",
            "token_limit",
            "unknown",
        }:
            raise ValueError("unsupported inference completion reason")
        if not isinstance(response_bytes, bytes) or len(response_bytes) > _MAX_INFERENCE_RESPONSE_BYTES:
            raise ValueError("inference response prefix exceeds the capture bound")
        if (
            isinstance(response_size, bool)
            or not isinstance(response_size, int)
            or response_size < len(response_bytes)
        ):
            raise ValueError("inference response size is invalid")
        if (
            not isinstance(response_sha256, str)
            or len(response_sha256) != 64
            or any(character not in "0123456789abcdef" for character in response_sha256)
        ):
            raise ValueError("inference response digest is invalid")
        if len(validation_json.encode("utf-8")) > 8192:
            raise ValueError("inference validation record exceeds its size bound")
        validation = json.loads(validation_json)
        if not isinstance(validation, dict) or not isinstance(
            validation.get("category"), str
        ):
            raise ValueError("inference validation record is malformed")
        category = str(validation["category"])
        if completion_reason == "token_limit" and category != "generation_truncated":
            raise ValueError("token-limit completion must be classified as truncation")
        expected_categories = {
            "succeeded": "valid_output",
            "refused": "refusal",
            "response_cap_exceeded": "response_capture_overflow",
            "runtime_failure": "runtime_failure",
            "timeout": "timeout",
            "canceled": "cancelled",
        }
        if outcome in expected_categories and category != expected_categories[outcome]:
            raise ValueError("inference outcome and validation category disagree")
        if outcome == "calibration_succeeded" and category not in {
            "valid_output",
            "refusal",
        }:
            raise ValueError("calibration success requires a validated response")
        if outcome == "invalid_output" and category not in (
            _REPAIRABLE_INFERENCE_CATEGORIES | {"malformed_json_unknown_termination"}
        ):
            raise ValueError("invalid-output category is not recognized")
        if outcome == "repair_exhausted" and category not in _REPAIRABLE_INFERENCE_CATEGORIES:
            raise ValueError("repair-exhausted category is not recognized")
        result_value: dict[str, object] | None = None
        if outcome in {"succeeded", "refused"}:
            if result_json is None:
                raise ValueError("successful and refused outcomes require a result")
            decoded_result = json.loads(result_json)
            if not isinstance(decoded_result, dict):
                raise ValueError("inference result must be a JSON object")
            result_value = decoded_result
        elif outcome == "calibration_succeeded":
            if result_json is not None:
                raise ValueError("calibration outcomes cannot publish a result")
        elif result_json is not None:
            raise ValueError("non-success outcomes cannot publish a result")

        with self._connection(transaction=True) as connection:
            execution = connection.execute(
                """SELECT status, workload_kind, max_attempts, current_attempt_id,
                          fence_epoch, containment_contract
                   FROM execution_jobs WHERE job_id = ?""",
                (job_id,),
            ).fetchone()
            if execution is None or execution["workload_kind"] != "inference":
                raise RecordNotFoundError(f"inference job not found: {job_id}")
            if execution["current_attempt_id"] != attempt_id:
                return False
            authorized = self._attempt_authorized(
                connection, job_id, attempt_id, attempt_owner_id, claim_epoch
            )
            canceled_claim = (
                failure_class == "canceled"
                and connection.execute(
                    """SELECT 1 FROM execution_jobs AS jobs
                       JOIN execution_attempts AS attempts
                         ON attempts.attempt_id = jobs.current_attempt_id
                       JOIN execution_resource AS resource ON resource.id = 1
                       WHERE jobs.job_id = ? AND jobs.status = 'canceled'
                         AND jobs.fence_epoch = ? + 1 AND attempts.attempt_id = ?
                         AND attempts.owner_id = ? AND attempts.claim_epoch = ?
                         AND attempts.status = 'running'
                         AND resource.job_id = jobs.job_id
                         AND resource.attempt_id = attempts.attempt_id
                         AND resource.owner_id = attempts.owner_id
                         AND resource.state = 'claimed'""",
                    (job_id, claim_epoch, attempt_id, attempt_owner_id, claim_epoch),
                ).fetchone()
                is not None
            )
            if not authorized and not canceled_claim:
                return False
            attempt = connection.execute(
                """SELECT status, attempt_number, containment_contract, owner_id
                   FROM execution_attempts
                   WHERE job_id = ? AND attempt_id = ?""",
                (job_id, attempt_id),
            ).fetchone()
            if attempt is None or attempt["status"] != "running":
                return False
            request = connection.execute(
                "SELECT deadline_at, request_json FROM inference_requests WHERE job_id = ?",
                (job_id,),
            ).fetchone()
            if request is None:
                raise RuntimeError("inference execution has no immutable request")
            request_document = json.loads(str(request["request_json"]))
            calibration_identity = (
                _inference_calibration_identity(request_document["_calibration"])
                if isinstance(request_document, dict)
                and "_calibration" in request_document
                else None
            )
            if calibration_identity is not None and (
                int(execution["max_attempts"]) != 1
                or response_bytes
                or result_json is not None
                or outcome in {"succeeded", "refused"}
            ):
                raise ValueError("calibration attempts cannot retry or persist response text")
            if outcome == "calibration_succeeded" and calibration_identity is None:
                raise ValueError("ordinary inference cannot use the calibration outcome")

            direct_child_proven = self._attempt_termination_evidence(
                connection, job_id, attempt_id
            )
            process_tree_required = self._attempt_requires_process_tree_resource_release(
                connection, job_id, attempt_id
            )
            prelaunch_proven = (
                prelaunch_refusal
                and termination_proven
                and not self._attempt_has_launch_evidence(connection, job_id, attempt_id)
            )
            validated_termination = self._attempt_termination_proven(
                connection, job_id, attempt_id
            )
            if prelaunch_proven:
                effective_termination = True
            elif not termination_proven:
                effective_termination = False
            elif process_tree_required:
                effective_termination = direct_child_proven
            else:
                effective_termination = validated_termination
            resource_release_proven = self._resource_release_proven(
                connection,
                job_id,
                attempt_id,
                containment_contract=attempt["containment_contract"],
                effective_termination_proven=effective_termination,
                direct_child_termination_proven=direct_child_proven,
                prelaunch_refusal=prelaunch_refusal,
            )
            if outcome in {"succeeded", "refused", "calibration_succeeded"} and not resource_release_proven:
                validation["validated_response_category"] = category
                validation["category"] = "runtime_failure"
                validation_json = _json(validation)
                category = "runtime_failure"
                outcome = "runtime_failure"
                result_json = None
                failure_class = "ambiguous"
            attempt_number = int(attempt["attempt_number"])
            prior_repair = connection.execute(
                """SELECT 1 FROM execution_attempts AS attempts
                   JOIN inference_attempt_results AS results
                     ON results.attempt_id = attempts.attempt_id
                    AND results.job_id = attempts.job_id
                   WHERE attempts.job_id = ? AND attempts.attempt_number = 1
                     AND results.outcome = 'invalid_output'
                     AND results.repair_eligible = 1""",
                (job_id,),
            ).fetchone() is not None
            if outcome == "repair_exhausted":
                if attempt_number != 2 or not prior_repair:
                    raise ValueError(
                        "repair exhaustion requires the persisted bounded repair attempt"
                    )
            elif (
                outcome == "invalid_output"
                and category in _REPAIRABLE_INFERENCE_CATEGORIES
                and attempt_number == 2
                and int(execution["max_attempts"]) == 2
                and prior_repair
            ):
                outcome = "repair_exhausted"
            repair = (
                outcome == "invalid_output"
                and category in _REPAIRABLE_INFERENCE_CATEGORIES
                and attempt_number == 1
                and int(execution["max_attempts"]) == 2
                and execution["status"] == "running"
                and timestamp < str(request["deadline_at"])
                and resource_release_proven
            )
            if outcome in {"succeeded", "refused", "calibration_succeeded"}:
                failure_class = None
                attempt_status = "succeeded"
            elif outcome == "canceled":
                failure_class = "canceled"
                attempt_status = "canceled"
            elif repair:
                failure_class = "retryable"
                attempt_status = "failed"
            else:
                failure_class = failure_class or (
                    "terminal" if outcome != "canceled" else "canceled"
                )
                if failure_class not in {
                    "retryable",
                    "terminal",
                    "canceled",
                    "ambiguous",
                    "crash",
                }:
                    raise ValueError("unsupported inference failure class")
                attempt_status = "failed"
            execution_status = (
                "canceled"
                if failure_class == "canceled"
                else "ambiguous"
                if failure_class == "ambiguous" or not effective_termination
                else "queued"
                if repair
                else "succeeded"
                if outcome in {"succeeded", "refused", "calibration_succeeded"}
                else "failed"
            )
            if outcome == "refused":
                if result_value is None or result_value.get("status") != "refused":
                    raise ValueError("refused result must have status refused")
            elif outcome == "succeeded":
                result_value = json.loads(str(result_json))
                contract = request_document.get("response_contract")
                contract_id = (
                    contract.get("contract_id")
                    if isinstance(contract, dict)
                    else None
                )
                allowed_statuses = (
                    {"clarification", "proposals", "refinement"}
                    if contract_id == "scene-planning/v1"
                    else {"ok"}
                )
                if result_value.get("status") not in allowed_statuses:
                    raise ValueError("successful result status does not match its response contract")
            cursor = connection.execute(
                """INSERT INTO inference_attempt_results
                   (attempt_id,job_id,outcome,completion_reason,response_bytes,
                    response_size,response_sha256,validation_json,result_json,
                    repair_eligible,created_at)
                   VALUES (?,?,?,?,?,?,?,?,?,?,?)""",
                (
                    attempt_id,
                    job_id,
                    outcome,
                    completion_reason,
                    response_bytes,
                    response_size,
                    response_sha256,
                    validation_json,
                    result_json,
                    int(repair),
                    timestamp,
                ),
            )
            if cursor.rowcount != 1:
                raise RuntimeError("inference outcome was not persisted")
            updated_attempt = connection.execute(
                """UPDATE execution_attempts
                   SET status = ?, failure_class = ?, termination_proven = ?,
                       completed_at = ?
                   WHERE job_id = ? AND attempt_id = ? AND status = 'running'""",
                (
                    attempt_status,
                    failure_class,
                    int(resource_release_proven),
                    timestamp,
                    job_id,
                    attempt_id,
                ),
            )
            if updated_attempt.rowcount != 1:
                raise RuntimeError("inference attempt finalization lost its row")
            reason = (
                "attempt lacks process-group termination evidence"
                if not resource_release_proven
                else None
            )
            if resource_release_proven:
                resource_update = connection.execute(
                    """UPDATE execution_resource
                       SET state = 'available', job_id = NULL, attempt_id = NULL,
                           owner_id = NULL, reason = NULL, updated_at = ?
                       WHERE id = 1 AND job_id = ? AND attempt_id = ?
                         AND owner_id = ? AND state = 'claimed'""",
                    (timestamp, job_id, attempt_id, attempt_owner_id),
                )
            else:
                resource_update = connection.execute(
                    """UPDATE execution_resource
                       SET state = 'quarantined', job_id = ?, attempt_id = ?,
                           owner_id = ?, reason = ?, updated_at = ?
                       WHERE id = 1 AND job_id = ? AND attempt_id = ?
                         AND owner_id = ? AND state = 'claimed'""",
                    (
                        job_id,
                        attempt_id,
                        attempt_owner_id,
                        reason,
                        timestamp,
                        job_id,
                        attempt_id,
                        attempt_owner_id,
                    ),
                )
            if resource_update.rowcount != 1:
                raise RuntimeError("inference resource ownership changed before finalization")
            failure_message = (
                None
                if outcome in {"succeeded", "refused", "calibration_succeeded"}
                else "repair attempt queued after invalid structured output"
                if repair
                else reason or f"inference outcome: {outcome}"
            )
            updated_job = connection.execute(
                """UPDATE execution_jobs
                   SET status = ?, retry_eligible = 0, failure_message = ?,
                       updated_at = ?
                   WHERE job_id = ? AND current_attempt_id = ?""",
                (execution_status, failure_message, timestamp, job_id, attempt_id),
            )
            if updated_job.rowcount != 1:
                raise RuntimeError("inference job finalization lost its row")
            if failure_class == "canceled" and resource_release_proven:
                connection.execute(
                    """UPDATE execution_cancellations
                       SET state = 'acknowledged', acknowledged_at = ?
                       WHERE job_id = ? AND attempt_id = ? AND claim_epoch = ?
                         AND state = 'requested'""",
                    (timestamp, job_id, attempt_id, claim_epoch),
                )
            if not resource_release_proven:
                admission_decision = "quarantined"
            elif repair:
                admission_decision = "queued"
            else:
                admission_decision = "released"
            if not AdmissionPersistence.finish(
                connection,
                job_id,
                decision=admission_decision,
            reason=reason or failure_message or f"inference outcome: {outcome}",
                timestamp=timestamp,
            ):
                raise RuntimeError("inference admission finalization was rejected")
            return True

    @staticmethod
    def _commit_publication_row(
        connection,
        publication_id: str,
        artifact_id: str,
        *,
        attempt_id: str | None = None,
        attempt_owner_id: str | None = None,
        claim_epoch: int | None = None,
    ) -> None:
        if attempt_id is not None:
            authority = connection.execute(
                """SELECT job_id, attempt_id, owner_id, claim_epoch
                   FROM artifact_publication_authority WHERE publication_id = ?""",
                (publication_id,),
            ).fetchone()
            if authority is None or authority["attempt_id"] != attempt_id:
                raise RuntimeError("publication authority does not identify this attempt")
            if attempt_owner_id is not None or claim_epoch is not None:
                if (
                    authority["owner_id"] != attempt_owner_id
                    or int(authority["claim_epoch"]) != claim_epoch
                ):
                    raise RuntimeError("publication authority is stale")
        updated = connection.execute(
            "UPDATE artifact_publications SET state = 'committed', error = NULL "
            "WHERE publication_id = ? AND artifact_id = ? AND state = 'ready'",
            (publication_id, artifact_id),
        )
        if updated.rowcount != 1:
            raise RuntimeError("publication is not ready for this artifact")

    def complete_import(self, artifact: ImportedArtifact, publication_id: str,
                        sources: tuple[ArtifactSource, ...], *,
                        project_id: str | None = None) -> None:
        """Commit an import, its lineage, its project link, and journal state."""
        with self._connection(transaction=True) as connection:
            publication = connection.execute(
                """SELECT project_id, request_sha256 FROM artifact_publications
                   WHERE publication_id = ? AND state = 'ready'""",
                (publication_id,),
            ).fetchone()
            if publication is None:
                raise RuntimeError("import publication is not ready")
            journal_project_id = publication["project_id"]
            if journal_project_id != project_id:
                raise RuntimeError("import publication project identity changed")
            if project_id is not None and publication["request_sha256"] != artifact.sha256:
                raise RuntimeError("import bytes do not match the durable request identity")
            connection.execute("""INSERT INTO generation_artifacts
                (artifact_id, path, media_type, image_format, width, height, file_size,
                 sha256, created_at, origin, import_provenance_json)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 'imported', ?)""",
                (artifact.artifact_id, artifact.path, artifact.media_type, artifact.image_format,
                 artifact.width, artifact.height, artifact.file_size, artifact.sha256,
                 artifact.created_at, _json(artifact.to_dict()["import_provenance"])))
            self._insert_sources(connection, artifact.artifact_id, sources)
            if project_id is not None:
                connection.execute(
                    """INSERT INTO project_references
                       (project_id, artifact_id, created_at) VALUES (?, ?, ?)""",
                    (project_id, artifact.artifact_id, artifact.created_at),
                )
            self._commit_publication_row(connection, publication_id, artifact.artifact_id)

    def create_publication(
        self,
        record: dict[str, object],
        *,
        attempt_owner_id: str | None = None,
        claim_epoch: int | None = None,
    ) -> None:
        """Commit allocation intent before the publisher creates private content."""
        with self._connection(transaction=True) as connection:
            job_id = record.get("job_id")
            attempt_id = record.get("attempt_id")
            if job_id is not None and attempt_id is not None:
                if attempt_owner_id is None or claim_epoch is None:
                    raise RuntimeError("generated publication requires attempt authority")
                if not self._attempt_authorized(
                    connection,
                    str(job_id),
                    str(attempt_id),
                    attempt_owner_id,
                    claim_epoch,
                ):
                    raise RuntimeError("publication intent belongs to a stale attempt")
            fields = tuple(record)
            connection.execute(
                f"INSERT INTO artifact_publications ({','.join(fields)}) "
                f"VALUES ({','.join('?' for _ in fields)})", tuple(record.values()))
            if job_id is not None and attempt_id is not None:
                connection.execute(
                    """INSERT INTO artifact_publication_authority
                       (publication_id,job_id,attempt_id,owner_id,claim_epoch,created_at)
                       VALUES (?,?,?,?,?,?)""",
                    (
                        record["publication_id"],
                        job_id,
                        attempt_id,
                        attempt_owner_id,
                        claim_epoch,
                        record["created_at"],
                    ),
                )

    def update_publication(self, publication_id: str, **values: object) -> None:
        """Update journal metadata without changing its publication lifecycle state."""
        allowed = {"stage_dev", "stage_ino", "final_name", "artifact_json", "error"}
        if not values or not set(values) <= allowed:
            raise ValueError("unsupported publication update")
        with self._connection(transaction=True) as connection:
            self._require_publication_authority(connection, publication_id)
            connection.execute(
                f"UPDATE artifact_publications SET {','.join(key+' = ?' for key in values)} "
                "WHERE publication_id = ? AND state != 'committed'",
                (*values.values(), publication_id))

    def mark_publication_ready(self, publication_id: str, final_name: str,
                               artifact_json: str) -> None:
        """Record validated publication metadata through an allocated-to-ready transition."""
        with self._connection(transaction=True) as connection:
            self._require_publication_authority(connection, publication_id)
            if self._publication_attempt_stopped(connection, publication_id):
                raise BackendEvidenceError("stopped attempts cannot mark a publication ready")
            updated = connection.execute(
                "UPDATE artifact_publications SET state = 'ready', final_name = ?, "
                "artifact_json = ? WHERE publication_id = ? AND state = 'allocated'",
                (final_name, artifact_json, publication_id),
            )
            if updated.rowcount != 1:
                raise RuntimeError("publication is not allocated for the ready transition")

    def abandon_publication(self, publication_id: str, error: str) -> None:
        """Terminally revoke an allocated publication idempotently."""
        with self._connection(transaction=True) as connection:
            updated = connection.execute(
                "UPDATE artifact_publications SET state = 'abandoned', error = ? "
                "WHERE publication_id = ? AND state = 'allocated'",
                (error, publication_id),
            )
            if updated.rowcount == 0:
                current = connection.execute(
                    "SELECT state FROM artifact_publications WHERE publication_id = ?",
                    (publication_id,),
                ).fetchone()
                if current is None or current["state"] != "abandoned":
                    raise RuntimeError("publication is not allocated for abandonment")

    def revoke_ready_publication(self, publication_id: str, error: str) -> None:
        """Revoke a ready journal after authority is lost or execution stops.

        Recovery uses this transition after cancellation or a fence change has
        made the journal unauthorized but before finalizing the attempt and
        releasing or quarantining the heavyweight resource. It changes only
        SQLite state. Final and staging files remain for the existing T03
        preservation and reconciliation path.
        """
        with self._connection(transaction=True) as connection:
            publication = connection.execute(
                "SELECT state, job_id, artifact_id FROM artifact_publications "
                "WHERE publication_id = ?",
                (publication_id,),
            ).fetchone()
            if publication is None:
                raise RecordNotFoundError(f"publication not found: {publication_id}")
            if publication["state"] == "abandoned":
                return
            if publication["state"] != "ready":
                raise RuntimeError(
                    "publication is not ready for authority-fenced revocation"
                )
            if connection.execute(
                "SELECT 1 FROM generation_artifacts WHERE artifact_id = ?",
                (publication["artifact_id"],),
            ).fetchone() is not None:
                raise RuntimeError("publication already has a committed artifact")

            authority = self._publication_authority(connection, publication_id)
            if authority is None:
                current = publication["job_id"] is None
            else:
                owner_id = (
                    None
                    if authority["owner_id"] is None
                    else str(authority["owner_id"])
                )
                current = self._attempt_authorized(
                    connection,
                    str(authority["job_id"]),
                    str(authority["attempt_id"]),
                    owner_id,
                    int(authority["claim_epoch"]),
                )
            if current:
                if authority is None or not self._publication_attempt_stopped(
                    connection, publication_id
                ):
                    raise RuntimeError("publication authority is still current")
                connection.execute(
                    "UPDATE execution_jobs SET fence_epoch = fence_epoch + 1 WHERE job_id = ?",
                    (authority["job_id"],),
                )

            connection.execute(
                "UPDATE artifact_publications SET state = 'abandoned', error = ? "
                "WHERE publication_id = ? AND state = 'ready'",
                (error, publication_id),
            )

    @staticmethod
    def _publication_authority(
        connection: sqlite3.Connection, publication_id: str
    ) -> sqlite3.Row | None:
        return connection.execute(
            "SELECT * FROM artifact_publication_authority WHERE publication_id = ?",
            (publication_id,),
        ).fetchone()

    @classmethod
    def _publication_attempt_stopped(
        cls, connection: sqlite3.Connection, publication_id: str,
    ) -> bool:
        authority = cls._publication_authority(connection, publication_id)
        return authority is not None and cls._stopped_generation_attempt(
            connection, authority["job_id"], authority["attempt_id"],
        )

    def publication_attempt_stopped(self, publication_id: str) -> bool:
        """Return whether a journal belongs to an attempt with a recorded stop."""
        with self._connection() as connection:
            return self._publication_attempt_stopped(connection, publication_id)

    def _require_publication_authority(
        self, connection: sqlite3.Connection, publication_id: str
    ) -> None:
        authority = self._publication_authority(connection, publication_id)
        if authority is None:
            return
        owner_id = None if authority["owner_id"] is None else str(authority["owner_id"])
        if not self._attempt_authorized(
            connection,
            str(authority["job_id"]),
            str(authority["attempt_id"]),
            owner_id,
            int(authority["claim_epoch"]),
        ):
            raise RuntimeError("publication attempt authority is stale or canceled")

    def publication_authority_current(self, publication_id: str) -> bool:
        """Report whether a journal's stored attempt still has publication authority."""
        with self._connection() as connection:
            publication = connection.execute(
                "SELECT job_id FROM artifact_publications WHERE publication_id = ?",
                (publication_id,),
            ).fetchone()
            if publication is None:
                return False
            authority = self._publication_authority(connection, publication_id)
            if authority is None:
                # Imports have no generation attempt. A generated journal
                # without authority is historical or incomplete and must be
                # reconciled explicitly before it can publish.
                return publication["job_id"] is None
            owner_id = None if authority["owner_id"] is None else str(authority["owner_id"])
            return self._attempt_authorized(
                connection,
                str(authority["job_id"]),
                str(authority["attempt_id"]),
                owner_id,
                int(authority["claim_epoch"]),
            ) and not self._stopped_generation_attempt(
                connection, authority["job_id"], authority["attempt_id"],
            )

    def publications(self, root: str) -> list[dict[str, object]]:
        """List durable publication decisions for an exact authoritative root."""
        with self._connection() as connection:
            return [dict(row) for row in connection.execute(
                """SELECT publications.*, authority.owner_id AS attempt_owner_id,
                          authority.claim_epoch AS attempt_claim_epoch
                   FROM artifact_publications AS publications
                   LEFT JOIN artifact_publication_authority AS authority
                     ON authority.publication_id = publications.publication_id
                   WHERE publications.root = ? ORDER BY publications.created_at""",
                (root,),
            )]

    def publication_for_artifact(self, artifact_id: str) -> dict[str, object] | None:
        """Read the publication journal that owns an artifact, if one exists."""
        with self._connection() as connection:
            row = connection.execute(
                """SELECT publications.*, authority.owner_id AS attempt_owner_id,
                          authority.claim_epoch AS attempt_claim_epoch
                   FROM artifact_publications AS publications
                   LEFT JOIN artifact_publication_authority AS authority
                     ON authority.publication_id = publications.publication_id
                   WHERE publications.artifact_id = ?""",
                (artifact_id,),
            ).fetchone()
        return None if row is None else dict(row)

    def publication(self, publication_id: str) -> dict[str, object]:
        """Read the durable decision, including after lost commit acknowledgement."""
        with self._connection() as connection:
            row = connection.execute(
                """SELECT publications.*, authority.owner_id AS attempt_owner_id,
                          authority.claim_epoch AS attempt_claim_epoch
                   FROM artifact_publications AS publications
                   LEFT JOIN artifact_publication_authority AS authority
                     ON authority.publication_id = publications.publication_id
                   WHERE publications.publication_id = ?""",
                (publication_id,),
            ).fetchone()
        if row is None:
            raise RecordNotFoundError(f"publication not found: {publication_id}")
        return dict(row)

    def artifacts(self) -> list[GenerationArtifact | ImportedArtifact]:
        """List committed artifact metadata for integrity reconciliation."""
        with self._connection() as connection:
            return [self._artifact_from_row(row) for row in connection.execute(
                "SELECT * FROM generation_artifacts ORDER BY created_at, artifact_id")]

    def create_project(self, project: Project) -> None:
        """Persist a new Project identity."""
        with self._connection(transaction=True) as connection:
            connection.execute(
                "INSERT INTO projects (project_id, name, created_at) VALUES (?, ?, ?)",
                (project.project_id, project.name, project.created_at),
            )

    def get_project(self, project_id: str) -> Project:
        """Load one Project or raise the standard not-found error."""
        with self._connection() as connection:
            row = connection.execute(
                "SELECT project_id, name, created_at FROM projects WHERE project_id = ?",
                (project_id,),
            ).fetchone()
        if row is None:
            raise RecordNotFoundError(f"project not found: {project_id}")
        return Project(str(row["project_id"]), str(row["name"]), str(row["created_at"]))

    def list_projects(self) -> list[Project]:
        """List Projects in stable creation order."""
        with self._connection() as connection:
            rows = connection.execute(
                "SELECT project_id, name, created_at FROM projects "
                "ORDER BY created_at, project_id"
            ).fetchall()
        return [
            Project(str(row["project_id"]), str(row["name"]), str(row["created_at"]))
            for row in rows
        ]

    def project_reference_import(
        self, project_id: str, operation_id: str
    ) -> dict[str, object] | None:
        """Find a Project's narrowly scoped reference import operation."""
        with self._connection() as connection:
            row = connection.execute(
                """SELECT * FROM artifact_publications
                   WHERE project_id = ? AND reference_import_id = ?""",
                (project_id, operation_id),
            ).fetchone()
        return None if row is None else dict(row)

    def project_reference_artifacts(
        self, project_id: str
    ) -> list[GenerationArtifact | ImportedArtifact]:
        """List committed reference artifacts associated with a Project."""
        self.get_project(project_id)
        with self._connection() as connection:
            rows = connection.execute(
                """SELECT artifacts.* FROM project_references AS project_links
                   JOIN generation_artifacts AS artifacts
                     ON artifacts.artifact_id = project_links.artifact_id
                   WHERE project_links.project_id = ?
                   ORDER BY project_links.created_at, project_links.artifact_id""",
                (project_id,),
            ).fetchall()
        return [self._artifact_from_row(row) for row in rows]

    def get_project_reference_artifact(
        self, project_id: str, artifact_id: str
    ) -> GenerationArtifact | ImportedArtifact:
        """Load an artifact only when its Project association is committed."""
        with self._connection() as connection:
            row = connection.execute(
                """SELECT artifacts.* FROM project_references AS project_links
                   JOIN generation_artifacts AS artifacts
                     ON artifacts.artifact_id = project_links.artifact_id
                   WHERE project_links.project_id = ?
                     AND project_links.artifact_id = ?""",
                (project_id, artifact_id),
            ).fetchone()
        if row is None:
            raise RecordNotFoundError("Project reference artifact not found")
        return self._artifact_from_row(row)

    def set_owner_credential(self, password_hash: str, updated_at: str) -> int:
        """Replace the owner password and revoke sessions in one transaction."""
        if not password_hash:
            raise ValueError("password hash must not be empty")
        with self._connection(transaction=True) as connection:
            current = connection.execute(
                "SELECT credential_version FROM web_owner_credentials "
                "WHERE singleton_id = 1"
            ).fetchone()
            version = 1 if current is None else int(current["credential_version"]) + 1
            connection.execute(
                """INSERT INTO web_owner_credentials
                   (singleton_id, password_hash, credential_version, updated_at)
                   VALUES (1, ?, ?, ?)
                   ON CONFLICT(singleton_id) DO UPDATE SET
                       password_hash = excluded.password_hash,
                       credential_version = excluded.credential_version,
                       updated_at = excluded.updated_at""",
                (password_hash, version, updated_at),
            )
            connection.execute("DELETE FROM web_sessions")
        return version

    def owner_credential(self) -> dict[str, object] | None:
        """Return the current password hash and its revocation version."""
        with self._connection() as connection:
            row = connection.execute(
                """SELECT password_hash, credential_version, updated_at
                   FROM web_owner_credentials WHERE singleton_id = 1"""
            ).fetchone()
        return None if row is None else dict(row)

    def create_session_if_current_version(
        self,
        token_hash: str,
        csrf_token: str,
        credential_version: int,
        created_at: str,
        expires_at: str,
    ) -> bool:
        """Insert a session only if its verified password version is current."""
        with self._connection(transaction=True) as connection:
            current = connection.execute(
                "SELECT credential_version FROM web_owner_credentials "
                "WHERE singleton_id = 1"
            ).fetchone()
            if current is None or int(current["credential_version"]) != credential_version:
                return False
            connection.execute(
                """INSERT INTO web_sessions
                   (token_hash, csrf_token, credential_version, created_at, expires_at)
                   VALUES (?, ?, ?, ?, ?)""",
                (token_hash, csrf_token, credential_version, created_at, expires_at),
            )
        return True

    def get_web_session(self, token_hash: str, now: str) -> dict[str, object] | None:
        """Return a live session only while its credential version is current."""
        with self._connection() as connection:
            row = connection.execute(
                """SELECT sessions.* FROM web_sessions AS sessions
                   JOIN web_owner_credentials AS credentials
                     ON credentials.singleton_id = 1
                    AND credentials.credential_version = sessions.credential_version
                   WHERE sessions.token_hash = ? AND sessions.expires_at > ?""",
                (token_hash, now),
            ).fetchone()
        return None if row is None else dict(row)

    def revoke_web_session(self, token_hash: str) -> None:
        """Remove one bearer session by its stored token digest."""
        with self._connection(transaction=True) as connection:
            connection.execute(
                "DELETE FROM web_sessions WHERE token_hash = ?", (token_hash,)
            )

    def cleanup_expired_web_sessions(self, now: str, *, limit: int = 100) -> int:
        """Delete at most 100 expired sessions during an authentication request."""
        if not 1 <= limit <= 100:
            raise ValueError("session cleanup limit must be between 1 and 100")
        with self._connection(transaction=True) as connection:
            result = connection.execute(
                """DELETE FROM web_sessions WHERE token_hash IN (
                       SELECT token_hash FROM web_sessions
                       WHERE expires_at <= ? ORDER BY expires_at LIMIT ?
                   )""",
                (now, limit),
            )
        return result.rowcount

    def record_integrity(self, artifact_id: str, status: str, timestamp: str, detail: str | None) -> None:
        """Keep current observations separately from immutable provenance."""
        with self._connection(transaction=True) as connection:
            connection.execute("""INSERT INTO artifact_integrity VALUES (?, ?, ?, ?)
                ON CONFLICT(artifact_id) DO UPDATE SET status=excluded.status,
                checked_at=excluded.checked_at, detail=excluded.detail""",
                (artifact_id, status, timestamp, detail))

    def get_lineage(self, artifact_id: str) -> dict[str, object]:
        """Read directed relationships without changing their historical membership."""
        self.get_artifact(artifact_id)
        with self._connection() as connection:
            parents = [dict(row) for row in connection.execute(
                "SELECT * FROM artifact_edges WHERE target_id = ? ORDER BY position", (artifact_id,))]
            children = [dict(row) for row in connection.execute(
                "SELECT * FROM artifact_edges WHERE source_id = ? ORDER BY target_id, position", (artifact_id,))]
        return {"artifact_id": artifact_id, "parents": parents, "children": children}

    def fail_execution(
        self,
        job_id: str,
        attempt_id: str,
        message: str,
        timestamp: str,
        *,
        attempt_owner_id: str | None = None,
        claim_epoch: int | None = None,
        failure_class: str = "terminal",
        termination_proven: bool = False,
        prelaunch_refusal: bool = False,
        _revoked_publication_id: str | None = None,
    ) -> bool:
        """Finalize one current attempt and apply the durable outcome.

        Stale ownership is a no-op so an old adapter cannot fail a successor.
        A noncanceled attempt without trusted termination proof is reported as
        ambiguous at job level, retains its failure classification, quarantines
        the sole resource, and is never made retryable by this method.
        A rejected admission transition raises before the transaction commits,
        rolling back both execution and resource finalization.
        """
        if failure_class not in {
            "retryable",
            "terminal",
            "canceled",
            "ambiguous",
            "crash",
        }:
            raise ValueError(f"unsupported failure class: {failure_class}")
        with self._connection() as connection:
            workload = connection.execute(
                "SELECT workload_kind FROM execution_jobs WHERE job_id = ?",
                (job_id,),
            ).fetchone()
        if workload is None:
            raise RecordNotFoundError(f"job not found: {job_id}")
        if workload["workload_kind"] == "inference":
            category = "cancelled" if failure_class == "canceled" else "runtime_failure"
            validation_json = _json({"category": category})
            empty_digest = hashlib.sha256(b"").hexdigest()
            return self.finalize_inference_attempt(
                job_id=job_id,
                attempt_id=attempt_id,
                outcome="canceled" if failure_class == "canceled" else "runtime_failure",
                completion_reason="unknown",
                response_bytes=b"",
                response_size=0,
                response_sha256=empty_digest,
                validation_json=validation_json,
                result_json=None,
                timestamp=timestamp,
                attempt_owner_id=attempt_owner_id or "",
                claim_epoch=claim_epoch if claim_epoch is not None else -1,
                termination_proven=termination_proven,
                failure_class=failure_class,
                prelaunch_refusal=prelaunch_refusal,
            )
        with self._connection(transaction=True) as connection:
            current = self._attempt_authorized(
                connection, job_id, attempt_id, attempt_owner_id, claim_epoch
            )
            if not current:
                # Finalization of a canceled or durably revoked journal is a
                # narrower capability than publication. It still requires the
                # actual persisted claim and reservation, never ownerless data.
                if attempt_owner_id is None or claim_epoch is None:
                    return False
                canceled_claim = failure_class == "canceled" and connection.execute(
                    """SELECT 1 FROM execution_jobs AS jobs
                       JOIN execution_attempts AS attempts ON attempts.attempt_id = jobs.current_attempt_id
                       JOIN execution_resource AS resource ON resource.id = 1
                       WHERE jobs.job_id = ? AND jobs.status = 'canceled'
                         AND jobs.fence_epoch = ? + 1 AND attempts.attempt_id = ?
                         AND attempts.owner_id = ? AND attempts.claim_epoch = ?
                         AND resource.job_id = jobs.job_id AND resource.attempt_id = attempts.attempt_id
                         AND resource.owner_id = attempts.owner_id AND resource.state = 'claimed'""",
                    (job_id, claim_epoch, attempt_id, attempt_owner_id, claim_epoch),
                ).fetchone() is not None
                # A revoked journal can finalize only the immediately fenced,
                # still-running job. A newer cancellation must use the explicit
                # canceled capability above, never a stale crash classification.
                revoked_claim = failure_class != "canceled" and _revoked_publication_id is not None and connection.execute(
                    """SELECT 1 FROM artifact_publications AS publications
                       JOIN artifact_publication_authority AS authority USING (publication_id)
                       JOIN execution_jobs AS jobs ON jobs.job_id = authority.job_id
                       JOIN execution_attempts AS attempts ON attempts.attempt_id = jobs.current_attempt_id
                       JOIN execution_resource AS resource ON resource.id = 1
                       WHERE publications.publication_id = ? AND publications.state = 'abandoned'
                         AND authority.job_id = ? AND authority.attempt_id = ?
                         AND authority.owner_id = ? AND authority.claim_epoch = ?
                         AND jobs.status = 'running'
                         AND jobs.fence_epoch = authority.claim_epoch + 1
                         AND attempts.attempt_id = authority.attempt_id
                         AND attempts.owner_id = authority.owner_id AND attempts.claim_epoch = authority.claim_epoch
                         AND resource.job_id = jobs.job_id AND resource.attempt_id = attempts.attempt_id
                         AND resource.owner_id = attempts.owner_id AND resource.state = 'claimed'""",
                    (_revoked_publication_id, job_id, attempt_id, attempt_owner_id, claim_epoch),
                ).fetchone() is not None
                if not canceled_claim and not revoked_claim:
                    return False
            if connection.execute(
                "SELECT 1 FROM artifact_publications WHERE job_id = ? "
                "AND state IN ('ready', 'committed')",
                (job_id,),
            ).fetchone() is not None:
                return False
            attempt = connection.execute(
                """SELECT status, process_contained, containment_contract
                   FROM execution_attempts
                WHERE attempt_id = ? AND job_id = ?""",
                (attempt_id, job_id),
            ).fetchone()
            if attempt is None or attempt["status"] != "running":
                return False
            job = connection.execute(
                """SELECT execution.max_attempts, execution.current_attempt_id,
                execution.fence_epoch, jobs.adapter_id, jobs.adapter_configuration_json,
                jobs.web_owned
                FROM execution_jobs AS execution
                JOIN generation_jobs AS jobs
                ON jobs.job_id = execution.job_id
                WHERE execution.job_id = ?""",
                (job_id,),
            ).fetchone()
            if job is None or job["current_attempt_id"] != attempt_id:
                return False
            number = connection.execute(
                "SELECT attempt_number FROM execution_attempts WHERE attempt_id = ?",
                (attempt_id,),
            ).fetchone()[0]
            direct_child_termination_proven = self._attempt_termination_evidence(
                connection, job_id, attempt_id
            )
            process_tree_required = (
                self._attempt_requires_process_tree_resource_release(
                    connection, job_id, attempt_id
                )
            )
            prelaunch_proven = (
                prelaunch_refusal
                and termination_proven
                and not self._attempt_has_launch_evidence(
                    connection, job_id, attempt_id
                )
            )
            validated_termination_proven = self._attempt_termination_proven(
                connection, job_id, attempt_id
            )
            if prelaunch_proven:
                effective_termination_proven = True
            elif not termination_proven:
                # An explicit uncertainty result outranks inferred contract proof.
                effective_termination_proven = False
            elif process_tree_required:
                effective_termination_proven = direct_child_termination_proven
            else:
                effective_termination_proven = validated_termination_proven
            resource_release_proven = self._resource_release_proven(
                connection,
                job_id,
                attempt_id,
                containment_contract=attempt["containment_contract"],
                effective_termination_proven=effective_termination_proven,
                direct_child_termination_proven=direct_child_termination_proven,
                prelaunch_refusal=prelaunch_refusal,
            )
            if (
                failure_class in {"retryable", "crash"}
                and _persisted_metal_configuration(
                    job["adapter_id"], job["adapter_configuration_json"],
                ) is not None
            ):
                failure_class = "terminal" if resource_release_proven else "ambiguous"
            retry = (
            resource_release_proven
                and failure_class in {"retryable", "crash"}
                and int(number) < int(job["max_attempts"])
            )
            explicit = retry and bool(job["web_owned"])
            execution_status = (
                "canceled"
                if failure_class == "canceled"
                else "ambiguous"
            if failure_class == "ambiguous" or not effective_termination_proven
                else "queued"
                if retry and not explicit
                else "failed"
            )
            attempt_status = "canceled" if failure_class == "canceled" else "failed"
            connection.execute(
                """UPDATE generation_attempts
                   SET status = 'failed', finished_at = ?, error_message = ?
                   WHERE attempt_id = ? AND job_id = ? AND status = 'running'""",
                (timestamp, message, attempt_id, job_id),
            )
            connection.execute(
                """UPDATE execution_attempts
                   SET status = ?, failure_class = ?, termination_proven = ?,
                       completed_at = ?
                   WHERE attempt_id = ? AND job_id = ? AND status = 'running'""",
                (
                    attempt_status,
                    failure_class,
                    int(resource_release_proven),
                    timestamp,
                    attempt_id,
                    job_id,
                ),
            )
            connection.execute(
                "UPDATE generation_jobs SET status = ?, updated_at = ? WHERE job_id = ?",
                ("running" if retry and not explicit else "failed", timestamp, job_id),
            )
            connection.execute(
                """UPDATE execution_jobs
                   SET status = ?, retry_eligible = ?, failure_message = ?,
                       current_attempt_id = ?, updated_at = ?
                   WHERE job_id = ?""",
                (
                    execution_status,
                    int(retry),
                    message,
                    attempt_id,
                    timestamp,
                    job_id,
                ),
            )
            if failure_class == "canceled" and resource_release_proven:
                connection.execute(
                    """UPDATE execution_cancellations
                       SET state = 'acknowledged', acknowledged_at = ?
                       WHERE job_id = ? AND attempt_id = ? AND claim_epoch = ?
                         AND state = 'requested'""",
                    (timestamp, job_id, attempt_id, claim_epoch),
                )
            resource_state = (
                "quarantined"
                if failure_class == "ambiguous" or not resource_release_proven
                else "available"
            )
            resource_quarantine_reason = (
                "attempt lacks required process-tree termination evidence"
                if process_tree_required and not resource_release_proven
                else (
                    "attempt has direct-child evidence but no required "
                    "process-tree termination evidence"
                    if effective_termination_proven and not resource_release_proven
                    else message
                )
            )
            connection.execute(
                """UPDATE execution_resource
                   SET state = ?, job_id = ?, attempt_id = ?, owner_id = ?,
                       reason = ?, updated_at = ? WHERE id = 1
                     AND job_id = ? AND attempt_id = ?""",
                (
                    resource_state,
                    job_id if resource_state == "quarantined" else None,
                    attempt_id if resource_state == "quarantined" else None,
                    attempt_owner_id if resource_state == "quarantined" else None,
                resource_quarantine_reason if resource_state == "quarantined" else None,
                    timestamp,
                    job_id,
                    attempt_id,
                ),
            )
            admission_before_finalize = AdmissionPersistence.snapshot(connection, job_id)
            if admission_before_finalize is None:
                raise RuntimeError("admission failure transition lacks current evidence")
            if resource_state == "quarantined":
                admission_state = "quarantined"
            elif retry:
                admission_state = (
                    "released" if explicit else
                    "not_required"
                    if is_lightweight_cpu_adapter_id(job["adapter_id"])
                    and not admission_before_finalize.has_capacity_evidence
                    else "queued"
                )
            else:
                admission_state = "released"
            admission_finished = AdmissionPersistence.finish(
                connection,
                job_id,
                decision=admission_state,
            reason=resource_quarantine_reason,
                timestamp=timestamp,
            )
            if not admission_finished:
                raise RuntimeError("admission failure transition was rejected")
            return True

    def get_request(self, request_id: str) -> GenerationRequestRecord:
        """Load an immutable request snapshot by its persisted identity."""
        with self._connection() as connection:
            row = connection.execute(
                "SELECT * FROM generation_requests WHERE request_id = ?", (request_id,)
            ).fetchone()
        if row is None:
            raise RecordNotFoundError(f"request not found: {request_id}")
        payload = json.loads(str(row["canonical_json"]))
        return GenerationRequestRecord(
            request_id=str(row["request_id"]),
            request=GenerationRequest.from_dict(payload),
            request_digest=str(row["request_digest"]),
            created_at=str(row["created_at"]),
        )

    def get_job(self, job_id: str) -> GenerationJob:
        """Load job state and its associated artifact identity, if successful."""
        with self._connection() as connection:
            row = connection.execute(
                """SELECT jobs.*, artifacts.artifact_id,
                          execution.status AS execution_status,
                          execution.max_attempts, execution.fence_epoch,
                          execution.retry_eligible, execution.failure_message
                   FROM generation_jobs AS jobs
                   LEFT JOIN generation_artifacts AS artifacts
                     ON artifacts.job_id = jobs.job_id
                   LEFT JOIN execution_jobs AS execution
                     ON execution.job_id = jobs.job_id
                   WHERE jobs.job_id = ?""",
                (job_id,),
            ).fetchone()
        if row is None:
            raise RecordNotFoundError(f"job not found: {job_id}")
        return self._job_from_row(row)

    def get_resolved_output_directory(self, job_id: str) -> str | None:
        """Return the output directory captured by current job intent."""
        with self._connection() as connection:
            row = connection.execute(
                "SELECT effective_parameters_json FROM generation_jobs WHERE job_id = ?",
                (job_id,),
            ).fetchone()
            if row is None:
                raise RecordNotFoundError(f"job not found: {job_id}")
            return self._output_directory_for_job(
                connection,
                job_id,
                str(row["effective_parameters_json"]),
            )

    def get_artifact(self, artifact_id: str) -> GenerationArtifact | ImportedArtifact:
        """Load one logical artifact and its persisted file metadata."""
        with self._connection() as connection:
            row = connection.execute(
                "SELECT * FROM generation_artifacts WHERE artifact_id = ?", (artifact_id,)
            ).fetchone()
        if row is None:
            raise RecordNotFoundError(f"artifact not found: {artifact_id}")
        return self._artifact_from_row(row)

    def get_provenance(self, job_id: str) -> dict[str, object]:
        """Return attempt history and any restart evidence, with inference reduced to public fields."""
        with self._connection() as connection:
            workload = connection.execute(
                "SELECT workload_kind FROM execution_jobs WHERE job_id = ?",
                (job_id,),
            ).fetchone()
        if workload is not None and workload["workload_kind"] == "inference":
            return self.get_public_inference_provenance(job_id)
        with self._connection(read_transaction=True) as connection:
            job_row = connection.execute(
                """SELECT jobs.*, artifacts.artifact_id,
                          execution.status AS execution_status,
                          execution.max_attempts, execution.fence_epoch,
                          execution.retry_eligible, execution.failure_message,
                          execution.containment_contract,
                          execution.privacy_compliance_json,
                          execution.current_attempt_id,
                          resource.state AS resource_state,
                          resource.job_id AS resource_job_id,
                          resource.attempt_id AS resource_attempt_id,
resource.owner_id AS resource_owner_id,
resource.reason AS resource_reason
                   FROM generation_jobs AS jobs
                   LEFT JOIN generation_artifacts AS artifacts
                     ON artifacts.job_id = jobs.job_id
                   LEFT JOIN execution_jobs AS execution
                     ON execution.job_id = jobs.job_id
                   LEFT JOIN execution_resource AS resource ON resource.id = 1
                   WHERE jobs.job_id = ?""",
                (job_id,),
            ).fetchone()
            if job_row is None:
                raise RecordNotFoundError(f"job not found: {job_id}")
            request_row = connection.execute(
                "SELECT * FROM generation_requests WHERE request_id = ?",
                (job_row["request_id"],),
            ).fetchone()
            assert request_row is not None
            attempt_rows = connection.execute(
                """SELECT attempts.*, execution.status AS execution_status,
                          execution.owner_id, execution.claim_epoch,
                          execution.heartbeat_at, execution.lease_expires_at,
                          execution.process_contained,
                          execution.containment_contract,
                          execution.failure_class, execution.termination_proven,
                          execution.recovery_evidence_json
                   FROM generation_attempts AS attempts
                   LEFT JOIN execution_attempts AS execution
                     ON execution.attempt_id = attempts.attempt_id
                   WHERE attempts.job_id = ? ORDER BY attempts.attempt_number""",
                (job_id,),
            ).fetchall()
            artifact_row = connection.execute(
                "SELECT * FROM generation_artifacts WHERE job_id = ?", (job_id,)
            ).fetchone()
            request_payload = json.loads(str(request_row["canonical_json"]))
            request = GenerationRequestRecord(
                request_id=str(request_row["request_id"]),
                request=GenerationRequest.from_dict(request_payload),
                request_digest=str(request_row["request_digest"]),
                created_at=str(request_row["created_at"]),
            )
            job = self._job_from_row(job_row)
            job_payload = job.to_dict()
            attempts = []
            for row in attempt_rows:
                attempt = self._attempt_from_row(row).to_dict()
                evidence = self._decode_recovery_evidence(connection, row)
                if evidence is not None:
                    attempt["recovery_evidence"] = evidence
                attempts.append(attempt)
            artifact = None if artifact_row is None else self._artifact_from_row(artifact_row)
            execution_status = (
                str(job_row["execution_status"])
                if "execution_status" in job_row.keys() and job_row["execution_status"] is not None
                else job.status
            )
            privacy_compliance = _stored_privacy_compliance(job_row, job.adapter_id)
            try:
                admission_record = AdmissionPersistence.snapshot(connection, job_id)
                admission = (
                    None if admission_record is None else admission_record.to_dict()
                )
            except (TypeError, ValueError) as error:
                raise BackendEvidenceError("stored admission evidence is malformed") from error
            backend_execution = None
            current_attempt_id = job_row["current_attempt_id"]
            if current_attempt_id is not None:
                execution_row = connection.execute(
                    """SELECT executions.*, admitted.adapter_id,
                              admitted.adapter_configuration_json AS adapter_configuration_json
                       FROM backend_executions AS executions
                       JOIN generation_jobs AS admitted
                         ON admitted.job_id = executions.job_id
                       WHERE executions.job_id = ? AND executions.attempt_id = ?""",
                    (job_id, str(current_attempt_id)),
                ).fetchone()
                if execution_row is not None:
                    full_execution = self._decode_backend_execution(execution_row)
                    backend_execution = {
                        "attempt_id": full_execution["attempt_id"],
                        "state": full_execution["state"],
                        "resolved_digest": full_execution["resolved_digest"],
                        "observed_at": full_execution["observed_at"],
                    }
            return {
                "job_id": job.job_id,
                "request": request.to_dict(),
                "status": execution_status,
                "adapter_id": job.adapter_id,
                "adapter_configuration": job_payload["adapter_configuration"],
                "privacy_compliance": privacy_compliance,
                "resolved_prompt": job.resolved_prompt,
                "resolved_seed": job.resolved_seed,
                "validated_reference_ids": list(job.validated_reference_ids),
                "output_slot": job.output_slot,
                "output_slot_id": job.output_slot_id,
                "effective_parameters": job_payload["effective_parameters"],
                "attempt": None if not attempts else attempts[-1],
                "attempts": attempts,
                "artifact": None if artifact is None else artifact.to_dict(),
                "admission": admission,
                "backend_execution": backend_execution,
                "execution": {
                    "status": execution_status,
                    "max_attempts": int(job_row["max_attempts"] or 1),
                    "fence_epoch": int(job_row["fence_epoch"] or 0),
                    "retry_eligible": bool(job_row["retry_eligible"] or 0),
                    "failure_message": job_row["failure_message"],
                    "containment_contract": job_row["containment_contract"],
                    "resource_state": str(job_row["resource_state"] or "available"),
                    "resource_job_id": job_row["resource_job_id"],
                    "resource_attempt_id": job_row["resource_attempt_id"],
                    "resource_owner_id": job_row["resource_owner_id"],
 "resource_reason": job_row["resource_reason"],
                },
            }

    def get_inference_repair_context(
        self, job_id: str
    ) -> InferenceRepairContext | None:
        """Return verified attempt-one output for the bounded repair prompt."""
        with self._connection() as connection:
            row = connection.execute(
                """SELECT results.response_bytes, results.response_size,
                          results.response_sha256, results.validation_json
                   FROM execution_jobs AS jobs
                   JOIN execution_attempts AS attempts
                     ON attempts.attempt_id = jobs.current_attempt_id
                   JOIN inference_attempt_results AS results
                     ON results.attempt_id = attempts.attempt_id
                    AND results.job_id = jobs.job_id
                   WHERE jobs.job_id = ? AND jobs.workload_kind = 'inference'
                     AND jobs.status = 'queued'
                     AND attempts.attempt_number = 1
                     AND results.repair_eligible = 1""",
                (job_id,),
            ).fetchone()
        if row is None:
            return None
        response_bytes = bytes(row["response_bytes"])
        response_size = int(row["response_size"])
        response_sha256 = str(row["response_sha256"])
        validation = json.loads(str(row["validation_json"]))
        category = validation.get("category") if isinstance(validation, dict) else None
        if (
            not isinstance(category, str)
            or category not in _REPAIRABLE_INFERENCE_CATEGORIES
            or response_size != len(response_bytes)
            or hashlib.sha256(response_bytes).hexdigest() != response_sha256
        ):
            raise RuntimeError("stored inference repair response failed integrity checks")
        return InferenceRepairContext(category, response_bytes)

    def get_completed_inference_calibration(
        self,
        *,
        adapter_id: str,
        identity: dict[str, str],
    ) -> dict[str, object] | None:
        """Return evidence from the newest request matching this runtime identity."""
        if not isinstance(adapter_id, str) or not adapter_id:
            raise ValueError("adapter_id must be a non-empty string")
        legacy_identity_keys = {
            "kind",
            "candidate_sha256",
            "configuration_sha256",
        }
        contract_identity_keys = legacy_identity_keys | {
            "response_contract_id",
            "response_contract_identity_sha256",
        }
        if not isinstance(identity, dict) or set(identity) not in (
            legacy_identity_keys,
            contract_identity_keys,
        ):
            raise ValueError("calibration identity is malformed")
        if set(identity) == contract_identity_keys and (
            (identity.get("kind"), identity.get("response_contract_id"))
            not in {
                ("vision", "character-analysis/v1"),
                ("text", "scene-planning/v1"),
            }
        ):
            raise ValueError("calibration response contract identity is unsupported")
        for name in ("candidate_sha256", "configuration_sha256"):
            digest = identity.get(name)
            if not _is_sha256_digest(digest):
                raise ValueError("calibration identity is malformed")
        if "response_contract_identity_sha256" in identity and not _is_sha256_digest(
            identity["response_contract_identity_sha256"]
        ):
            raise ValueError("calibration response contract digest is malformed")
        selected_job_id: str | None = None
        selected_rows: list[sqlite3.Row] = []
        with self._connection() as connection:
            rows = connection.execute(
                """SELECT requests.request_json,
                          requests.adapter_configuration_json,
                          jobs.job_id, jobs.created_at, jobs.status, jobs.max_attempts,
                          jobs.retry_eligible,
                          attempts.attempt_id, attempts.attempt_number,
                          attempts.status AS attempt_status,
                          attempts.termination_proven,
                          attempts.observation_evidence_json,
                          results.outcome, results.response_bytes,
                          results.response_size, results.response_sha256,
                          results.validation_json, results.result_json,
                          results.repair_eligible
                   FROM inference_requests AS requests
                   JOIN execution_jobs AS jobs ON jobs.job_id = requests.job_id
                   LEFT JOIN execution_attempts AS attempts
                     ON attempts.job_id = jobs.job_id
                   LEFT JOIN inference_attempt_results AS results
                     ON results.job_id = jobs.job_id
                    AND results.attempt_id = attempts.attempt_id
                   WHERE requests.adapter_id = ?
                     AND jobs.workload_kind = 'inference'
                   ORDER BY jobs.created_at DESC, jobs.job_id DESC,
                            attempts.attempt_number DESC""",
                (adapter_id,),
            ).fetchall()
        for row in rows:
            row_job_id = str(row["job_id"])
            if selected_job_id is not None and row_job_id != selected_job_id:
                break
            try:
                request = json.loads(str(row["request_json"]))
            except (TypeError, ValueError, json.JSONDecodeError) as error:
                raise BackendEvidenceError(
                    "stored inference request identity is malformed"
                ) from error
            if not isinstance(request, dict):
                raise BackendEvidenceError(
                    "stored inference request identity is malformed"
                )
            if "_calibration" not in request:
                continue
            try:
                marker = _inference_calibration_identity(request["_calibration"])
            except (TypeError, ValueError) as error:
                raise BackendEvidenceError(
                    "stored calibration identity is malformed"
                ) from error
            if marker != identity:
                continue
            if "response_contract_id" in identity:
                response_contract = request.get("response_contract")
                if (
                    not isinstance(response_contract, Mapping)
                    or response_contract.get("contract_id")
                    != identity["response_contract_id"]
                    or hashlib.sha256(
                        backend_canonical_json(response_contract).encode("utf-8")
                    ).hexdigest()
                    != identity["response_contract_identity_sha256"]
                ):
                    raise BackendEvidenceError(
                        "stored calibration response contract does not match its identity"
                    )
            if selected_job_id is None:
                selected_job_id = row_job_id
            selected_rows.append(row)
        if not selected_rows:
            return None
        if len(selected_rows) != 1:
            raise BackendEvidenceError("calibration request contains multiple attempts")
        row = selected_rows[0]
        if row["attempt_id"] is None:
            return None
        if (
            str(row["status"]) != "succeeded"
            or int(row["max_attempts"]) != 1
            or bool(row["retry_eligible"])
            or int(row["attempt_number"]) != 1
            or str(row["attempt_status"]) != "succeeded"
            or not bool(row["termination_proven"])
            or row["outcome"] != "calibration_succeeded"
            or row["result_json"] is not None
            or bool(row["repair_eligible"])
            or bytes(row["response_bytes"] or b"")
        ):
            return None
        try:
            validation = json.loads(str(row["validation_json"]))
            observation = json.loads(str(row["observation_evidence_json"]))
            configuration_json = str(row["adapter_configuration_json"])
            configuration = json.loads(configuration_json)
        except (TypeError, ValueError, json.JSONDecodeError) as error:
            raise BackendEvidenceError("stored calibration evidence is malformed") from error
        if not isinstance(validation, dict) or not isinstance(observation, dict):
            raise BackendEvidenceError("stored calibration evidence must be objects")
        validate_observed_record(observation)
        evidence = validation.get("calibration_evidence")
        if not isinstance(evidence, dict):
            return None
        if (
            evidence.get("version") != 1
            or evidence.get("kind") != identity["kind"]
            or evidence.get("candidate_sha256") != identity["candidate_sha256"]
            or evidence.get("configuration_sha256")
            != identity["configuration_sha256"]
            or hashlib.sha256(configuration_json.encode("utf-8")).hexdigest()
            != identity["configuration_sha256"]
            or evidence.get("process_observation_sha256")
            != hashlib.sha256(backend_canonical_json(observation).encode("utf-8")).hexdigest()
            or observation.get("attempt_id") != str(row["attempt_id"])
            or observation.get("exit_code") != 0
            or observation.get("signal") is not None
            or observation.get("stop_reason") is not None
            or observation.get("process_group_terminated") is not True
            or observation.get("inherited_streams_retained_after_reap") is not False
            or observation.get("stream_state_unknown") is not False
        ):
            raise BackendEvidenceError("stored calibration evidence does not match its attempt")
        if "response_contract_id" in identity and (
            evidence.get("response_contract_id")
            != identity["response_contract_id"]
            or evidence.get("response_contract_identity_sha256")
            != identity["response_contract_identity_sha256"]
        ):
            raise BackendEvidenceError(
                "stored calibration evidence does not match its response contract"
            )
        resource = observation.get("darwin_process_resource")
        if not isinstance(resource, dict) or resource.get("status") != "complete":
            return None
        response_size = row["response_size"]
        response_sha256 = row["response_sha256"]
        if (
            isinstance(response_size, bool)
            or not isinstance(response_size, int)
            or response_size <= 0
            or not isinstance(response_sha256, str)
            or len(response_sha256) != 64
            or any(character not in "0123456789abcdef" for character in response_sha256)
            or evidence.get("response_size") != response_size
            or evidence.get("response_sha256") != response_sha256
        ):
            raise BackendEvidenceError("stored calibration response digest is inconsistent")
        return {
            "job_id": str(row["job_id"]),
            "attempt_id": str(row["attempt_id"]),
            "validation": validation,
            "observation": observation,
            "configuration": configuration,
        }

    def get_public_inference_provenance(self, job_id: str) -> dict[str, object]:
        """Return inference provenance without prompts, responses, or local paths."""
        result = _public_inference_provenance(
            self.get_inference_provenance(job_id)
        )
        return result if isinstance(result, dict) else {"job_id": job_id}

    def get_character_analysis_request(
        self, job_id: str
    ) -> dict[str, object] | None:
        """Return the private identity for one durable analysis request."""
        with self._connection() as connection:
            row = connection.execute(
                """SELECT requests.request_json, jobs.status, jobs.max_attempts
                   FROM inference_requests AS requests
                   JOIN execution_jobs AS jobs ON jobs.job_id = requests.job_id
                   WHERE requests.job_id = ? AND jobs.workload_kind = 'inference'""",
                (job_id,),
            ).fetchone()
        if row is None:
            return None
        try:
            request = json.loads(str(row["request_json"]))
        except (TypeError, ValueError, json.JSONDecodeError) as error:
            raise BackendEvidenceError(
                "stored character analysis request is malformed"
            ) from error
        if not isinstance(request, Mapping) or ANALYSIS_MARKER_KEY not in request:
            return None
        try:
            marker = validate_character_analysis_marker(request[ANALYSIS_MARKER_KEY])
        except (TypeError, ValueError) as error:
            raise BackendEvidenceError(
                "stored character analysis identity is malformed"
            ) from error
        if int(row["max_attempts"]) != 1:
            raise BackendEvidenceError(
                "stored character analysis request has an invalid attempt budget"
            )
        return {
            "job_id": job_id,
            "status": str(row["status"]),
            "max_attempts": int(row["max_attempts"]),
            "marker": marker,
            "request": request,
        }

    def get_scene_planning_operation(
        self, idempotency_key: str
    ) -> dict[str, object] | None:
        """Load a planning operation only when its saved pin remains Project-linked."""
        if (
            not isinstance(idempotency_key, str)
            or not idempotency_key
            or len(idempotency_key.encode("utf-8")) > 255
        ):
            raise ValueError("planning operation key is invalid")
        # Pin the result to the same snapshot as its job and revision association.
        with self._connection(read_transaction=True) as connection:
            row = connection.execute(
                """SELECT requests.job_id, requests.request_digest,
                          requests.idempotency_key, requests.request_json,
                          jobs.status, jobs.max_attempts, jobs.retry_eligible,
                          admission.decision AS admission_decision,
                          results.validation_json, results.result_json,
                          (SELECT cancellations.state
                           FROM execution_cancellations AS cancellations
                           WHERE cancellations.job_id = jobs.job_id
                           ORDER BY cancellations.claim_epoch DESC
                           LIMIT 1) AS cancellation_state
                   FROM inference_requests AS requests
                   JOIN execution_jobs AS jobs ON jobs.job_id = requests.job_id
                   LEFT JOIN inference_attempt_results AS results
                     ON results.job_id = jobs.job_id
                    AND results.attempt_id = jobs.current_attempt_id
                   LEFT JOIN execution_admissions AS admission
                     ON admission.job_id = jobs.job_id
                   WHERE requests.idempotency_key = ?
                     AND jobs.workload_kind = 'inference'""",
                (idempotency_key,),
            ).fetchone()
            if row is None:
                return None
            try:
                request = json.loads(str(row["request_json"]))
            except (TypeError, ValueError, json.JSONDecodeError) as error:
                raise BackendEvidenceError(
                    "stored scene planning request is malformed"
                ) from error
            if not isinstance(request, Mapping):
                raise BackendEvidenceError(
                    "stored scene planning request is malformed"
                )
            if SCENE_PLANNING_MARKER_KEY not in request:
                contract = request.get("response_contract")
                if contract is not None and not isinstance(contract, Mapping):
                    raise BackendEvidenceError(
                        "stored inference response contract is malformed"
                    )
                contract_id = (
                    contract.get("contract_id")
                    if isinstance(contract, Mapping)
                    else None
                )
                if "_calibration" in request:
                    try:
                        calibration = _inference_calibration_identity(
                            request["_calibration"]
                        )
                    except (TypeError, ValueError) as error:
                        raise BackendEvidenceError(
                            "stored inference calibration identity is malformed"
                        ) from error
                    if (
                        request.get("kind") != calibration["kind"]
                        or int(row["max_attempts"]) != 1
                        or ANALYSIS_MARKER_KEY in request
                    ):
                        raise BackendEvidenceError(
                            "stored inference calibration identity is inconsistent"
                        )
                    calibration_contract_id = calibration.get(
                        "response_contract_id"
                    )
                    if calibration_contract_id is None:
                        if (
                            "response_contract" in request
                            and not matches_stored_default_response_contract(
                                InferenceKind(calibration["kind"]), contract
                            )
                        ):
                            raise BackendEvidenceError(
                                "stored calibration response contract is not identity-bound"
                            )
                    elif (
                        not isinstance(contract, Mapping)
                        or contract.get("contract_id") != calibration_contract_id
                        or hashlib.sha256(
                            backend_canonical_json(contract).encode("utf-8")
                        ).hexdigest()
                        != calibration["response_contract_identity_sha256"]
                    ):
                        raise BackendEvidenceError(
                            "stored calibration response contract does not match its identity"
                        )
                    return None
                if contract_id == "scene-planning/v1":
                    raise BackendEvidenceError(
                        "stored scene planning identity is missing"
                    )
                if request.get("kind") not in {"text", "vision"}:
                    raise BackendEvidenceError(
                        "stored inference request kind is malformed"
                    )
                return None
            try:
                marker = validate_scene_planning_marker(
                    request.get(SCENE_PLANNING_MARKER_KEY)
                )
            except (TypeError, ValueError) as error:
                raise BackendEvidenceError(
                    "stored scene planning identity is malformed"
                ) from error
            contract = request.get("response_contract")
            if (
                str(row["idempotency_key"]) != idempotency_key
                or marker["operation_key_sha256"]
                != hashlib.sha256(idempotency_key.encode("utf-8")).hexdigest()
                or request.get("kind") != "text"
                or not isinstance(contract, Mapping)
                or contract.get("contract_id") != "scene-planning/v1"
                or int(row["max_attempts"]) != 2
                or "_calibration" in request
                or ANALYSIS_MARKER_KEY in request
            ):
                raise BackendEvidenceError(
                    "stored scene planning operation identity is inconsistent"
                )
            revision = connection.execute(
                """SELECT revisions.snapshot_digest
                   FROM project_characters AS links
                   JOIN character_revisions AS revisions
                     ON revisions.character_id = links.character_id
                   WHERE links.project_id = ? AND links.character_id = ?
                     AND revisions.revision_id = ?""",
                (
                    marker["project_id"],
                    marker["character_id"],
                    marker["character_revision_id"],
                ),
            ).fetchone()
            if (
                revision is None
                or str(revision["snapshot_digest"])
                != marker["character_revision_digest"]
            ):
                raise BackendEvidenceError(
                    "stored scene planning CharacterRevision association is invalid"
                )
            operation = {
                "job_id": str(row["job_id"]),
                "status": (
                    "blocked"
                    if row["status"] == "queued"
                    and row["admission_decision"] in {"blocked", "denied"}
                    else str(row["status"])
                ),
                "max_attempts": int(row["max_attempts"]),
                "retry_eligible": bool(row["retry_eligible"]),
                "request_digest": str(row["request_digest"]),
                "marker": marker,
            }
            if row["result_json"] is not None:
                operation["result"] = {
                    "validation": json.loads(str(row["validation_json"])),
                    "value": json.loads(str(row["result_json"])),
                }
            cancellation_state = row["cancellation_state"]
            if cancellation_state is not None:
                if cancellation_state not in {"requested", "acknowledged", "too_late"}:
                    raise BackendEvidenceError(
                        "stored scene planning cancellation state is malformed"
                    )
                operation["cancellation_state"] = str(cancellation_state)
            return operation

    def list_character_analysis_requests(
        self, start_key_sha256: str
    ) -> list[dict[str, object]]:
        """Find requests bound to one analysis start key without a new table."""
        prefix = analysis_idempotency_prefix(start_key_sha256)
        with self._connection() as connection:
            rows = connection.execute(
                """SELECT requests.job_id, requests.idempotency_key,
                          requests.request_json, jobs.status, jobs.max_attempts
                   FROM inference_requests AS requests
                   JOIN execution_jobs AS jobs ON jobs.job_id = requests.job_id
                   WHERE requests.idempotency_key LIKE ?
                     AND jobs.workload_kind = 'inference'
                   ORDER BY requests.idempotency_key""",
                (f"{prefix}%",),
            ).fetchall()
        records: list[dict[str, object]] = []
        for row in rows:
            try:
                request = json.loads(str(row["request_json"]))
            except (TypeError, ValueError, json.JSONDecodeError) as error:
                raise BackendEvidenceError(
                    "stored character analysis request is malformed"
                ) from error
            if not isinstance(request, Mapping):
                raise BackendEvidenceError(
                    "stored character analysis request is malformed"
                )
            try:
                marker = validate_character_analysis_marker(
                    request.get(ANALYSIS_MARKER_KEY)
                )
            except (TypeError, ValueError) as error:
                raise BackendEvidenceError(
                    "stored character analysis identity is malformed"
                ) from error
            if (
                marker["start_key_sha256"] != start_key_sha256
                or int(row["max_attempts"]) != 1
                or str(row["idempotency_key"])
                != analysis_reference_idempotency_key(
                    start_key_sha256,
                    str(marker["submitted_reference_id"]),
                )
            ):
                raise BackendEvidenceError(
                    "stored character analysis request identity is inconsistent"
                )
            records.append(
                {
                    "job_id": str(row["job_id"]),
                    "status": str(row["status"]),
                    "max_attempts": int(row["max_attempts"]),
                    "marker": marker,
                    "request": request,
                }
            )
        return records

    def list_character_analysis_session_requests(
        self, session_id: str, project_id: str
    ) -> list[dict[str, object]]:
        """Recover analysis results from durable inference requests in one session."""
        if (
            not isinstance(session_id, str)
            or not session_id
            or not isinstance(project_id, str)
            or not project_id
        ):
            raise ValueError("character analysis session identity is invalid")
        with self._connection() as connection:
            rows = connection.execute(
                """SELECT requests.job_id, requests.request_json,
                          jobs.status, jobs.max_attempts, jobs.created_at,
                          attempts.status AS attempt_status,
                          attempts.termination_proven,
                          resource.state AS resource_state,
                          resource.job_id AS resource_job_id
                   FROM inference_requests AS requests
                   JOIN execution_jobs AS jobs ON jobs.job_id = requests.job_id
                   LEFT JOIN execution_attempts AS attempts
                     ON attempts.attempt_id = jobs.current_attempt_id
                   LEFT JOIN execution_resource AS resource ON resource.id = 1
                   WHERE jobs.workload_kind = 'inference'
                     AND json_extract(requests.request_json,
                         '$._character_analysis.session_id') = ?
                     AND json_extract(requests.request_json,
                         '$._character_analysis.project_id') = ?
                   ORDER BY jobs.created_at, requests.job_id""",
                (session_id, project_id),
            ).fetchall()
        records: list[dict[str, object]] = []
        for row in rows:
            try:
                request = json.loads(str(row["request_json"]))
                marker = validate_character_analysis_marker(
                    request.get(ANALYSIS_MARKER_KEY)
                    if isinstance(request, Mapping)
                    else None
                )
            except (TypeError, ValueError, json.JSONDecodeError) as error:
                raise BackendEvidenceError(
                    "stored character analysis identity is malformed"
                ) from error
            if (
                marker["session_id"] != session_id
                or marker["project_id"] != project_id
                or int(row["max_attempts"]) != 1
            ):
                raise BackendEvidenceError(
                    "stored character analysis session identity is inconsistent"
                )
            records.append(
                {
                    "job_id": str(row["job_id"]),
                    "status": str(row["status"]),
                    "max_attempts": int(row["max_attempts"]),
                    "created_at": str(row["created_at"]),
                    "attempt_status": (
                        None
                        if row["attempt_status"] is None
                        else str(row["attempt_status"])
                    ),
                    "termination_proven": bool(row["termination_proven"]),
                    "resource_state": (
                        None
                        if row["resource_state"] is None
                        else str(row["resource_state"])
                    ),
                    "resource_job_id": (
                        None
                        if row["resource_job_id"] is None
                        else str(row["resource_job_id"])
                    ),
                    "marker": marker,
                    "request": request,
                }
            )
        return records

    def get_inference_provenance(self, job_id: str) -> dict[str, object]:
        """Return internal inference provenance, including validated response values."""
        with self._connection() as connection:
            row = connection.execute(
                """SELECT execution.*, requests.request_json,
                          requests.request_digest, requests.deadline_at,
                          requests.adapter_id, requests.idempotency_key,
                          requests.adapter_configuration_json,
                          resource.state AS resource_state,
                          resource.job_id AS resource_job_id,
                          resource.attempt_id AS resource_attempt_id,
                          resource.owner_id AS resource_owner_id,
                          resource.reason AS resource_reason
                   FROM execution_jobs AS execution
                   JOIN inference_requests AS requests
                     ON requests.job_id = execution.job_id
                   LEFT JOIN execution_resource AS resource ON resource.id = 1
                   WHERE execution.job_id = ?
                     AND execution.workload_kind = 'inference'""",
                (job_id,),
            ).fetchone()
            if row is None:
                raise RecordNotFoundError(f"inference job not found: {job_id}")
            request = json.loads(str(row["request_json"]))
            planning_marker = None
            if SCENE_PLANNING_MARKER_KEY in request:
                try:
                    planning_marker = validate_scene_planning_marker(
                        request[SCENE_PLANNING_MARKER_KEY]
                    )
                except (TypeError, ValueError) as error:
                    raise BackendEvidenceError(
                        "stored scene planning identity is malformed"
                    ) from error
                if planning_marker["operation_key_sha256"] != hashlib.sha256(
                    str(row["idempotency_key"]).encode("utf-8")
                ).hexdigest():
                    raise BackendEvidenceError(
                        "stored scene planning operation key is inconsistent"
                    )
            prompt_value = request.get("prompt", "")
            prompt_digest = hashlib.sha256(
                prompt_value.encode("utf-8") if isinstance(prompt_value, str) else b""
            ).hexdigest()
            image = request.get("image")
            image_digest = (
                image.get("sha256")
                if isinstance(image, dict) and isinstance(image.get("sha256"), str)
                else None
            )
            admission = AdmissionPersistence.snapshot(connection, job_id)
            attempt_rows = connection.execute(
                """SELECT attempts.*, executions.heartbeat_at,
                          executions.lease_expires_at,
                          results.outcome, results.completion_reason,
                          results.response_size, results.response_sha256,
                          results.validation_json, results.result_json,
                          results.repair_eligible, results.created_at AS result_created_at
                   FROM execution_attempts AS attempts
                   LEFT JOIN execution_attempts AS executions
                     ON executions.attempt_id = attempts.attempt_id
                   LEFT JOIN inference_attempt_results AS results
                     ON results.attempt_id = attempts.attempt_id
                   WHERE attempts.job_id = ? ORDER BY attempts.attempt_number""",
                (job_id,),
            ).fetchall()
            attempts: list[dict[str, object]] = []
            for item in attempt_rows:
                result = None
                if item["outcome"] is not None:
                    result = {
                        "outcome": str(item["outcome"]),
                        "completion_reason": str(item["completion_reason"]),
                        "response_size": int(item["response_size"]),
                        "response_sha256": str(item["response_sha256"]),
                        "validation": json.loads(str(item["validation_json"])),
                        "value": (
                            None
                            if item["result_json"] is None
                            else json.loads(str(item["result_json"]))
                        ),
                        "repair_eligible": bool(item["repair_eligible"]),
                        "created_at": str(item["result_created_at"]),
                    }
                attempts.append(
                    {
                        "attempt_id": str(item["attempt_id"]),
                        "attempt_number": int(item["attempt_number"]),
                        "status": str(item["status"]),
                        "owner_id": item["owner_id"],
                        "claim_epoch": int(item["claim_epoch"]),
                        "heartbeat_at": item["heartbeat_at"],
                        "lease_expires_at": item["lease_expires_at"],
                        "failure_class": item["failure_class"],
                        "termination_proven": bool(item["termination_proven"]),
                        "completed_at": item["completed_at"],
                        "result": result,
                    }
                )
            privacy = _decode_stored_privacy_compliance(
                row["privacy_compliance_json"], str(row["adapter_id"])
            )
            return {
                "job_id": job_id,
                "workload_kind": "inference",
                "status": str(row["status"]),
                "request": {
                    "kind": request.get("kind"),
                    "prompt_sha256": prompt_digest,
                    "image_sha256": image_digest,
                    "request_digest": str(row["request_digest"]),
                    "deadline_at": str(row["deadline_at"]),
                    "response_contract": request.get("response_contract"),
                    **(
                        {}
                        if planning_marker is None
                        else {"scene_planning": planning_marker}
                    ),
                },
                "adapter_id": str(row["adapter_id"]),
                "adapter_configuration": json.loads(
                    str(row["adapter_configuration_json"])
                ),
                "privacy_compliance": privacy,
                "attempt": None if not attempts else attempts[-1],
                "attempts": attempts,
                "admission": (
                    None if admission is None else admission.to_dict()
                ),
                "execution": {
                    "status": str(row["status"]),
                    "max_attempts": int(row["max_attempts"]),
                    "fence_epoch": int(row["fence_epoch"]),
                    "retry_eligible": bool(row["retry_eligible"]),
                    "failure_message": row["failure_message"],
                    "containment_contract": row["containment_contract"],
                    "resource_state": str(row["resource_state"] or "available"),
                    "resource_job_id": row["resource_job_id"],
                    "resource_attempt_id": row["resource_attempt_id"],
                    "resource_owner_id": row["resource_owner_id"],
                    "resource_reason": row["resource_reason"],
                },
            }

    @staticmethod
    def _output_directory_for_job(
        connection: sqlite3.Connection,
        job_id: str,
        effective_parameters_json: str,
    ) -> str | None:
        """Return the output directory captured in current job intent."""
        del connection, job_id
        effective_parameters = json.loads(effective_parameters_json)
        output_directory = effective_parameters.get(_RESOLVED_OUTPUT_DIRECTORY_KEY)
        if not isinstance(output_directory, str) or not output_directory:
            return None
        return str(Path(output_directory).expanduser().resolve())

    @staticmethod
    def _job_from_row(row: sqlite3.Row) -> GenerationJob:
        effective_parameters = json.loads(str(row["effective_parameters_json"]))
        if not isinstance(effective_parameters, dict):
            raise InputValidationError("stored effective parameters are malformed")
        effective_parameters.pop(_RESOLVED_OUTPUT_DIRECTORY_KEY, None)
        columns = row.keys()
        execution_status = (
            str(row["execution_status"])
            if "execution_status" in columns and row["execution_status"] is not None
            else str(row["status"])
        )
        return GenerationJob(
            job_id=str(row["job_id"]),
            request_id=str(row["request_id"]),
            status=str(row["status"]),
            adapter_id=str(row["adapter_id"]),
            adapter_configuration=json.loads(str(row["adapter_configuration_json"])),
            resolved_prompt=str(row["resolved_prompt"]),
            resolved_seed=int(row["resolved_seed"]),
            validated_reference_ids=tuple(json.loads(str(row["validated_reference_ids_json"]))),
            output_slot=str(row["output_slot"]),
            output_slot_id=str(row["output_slot_id"]),
            effective_parameters=effective_parameters,
            created_at=str(row["created_at"]),
            updated_at=str(row["updated_at"]),
            artifact_id=None if row["artifact_id"] is None else str(row["artifact_id"]),
            max_attempts=int(row["max_attempts"] or 1) if "max_attempts" in columns else 1,
            fence_epoch=int(row["fence_epoch"] or 0) if "fence_epoch" in columns else 0,
            execution_status=execution_status,
            retry_eligible=(
                bool(row["retry_eligible"])
                if "retry_eligible" in columns and row["retry_eligible"] is not None
                else False
            ),
            failure_message=(
                str(row["failure_message"])
                if "failure_message" in columns and row["failure_message"] is not None
                else None
            ),
        )

    @staticmethod
    def _attempt_from_row(row: sqlite3.Row) -> GenerationAttempt:
        columns = row.keys()
        return GenerationAttempt(
            attempt_id=str(row["attempt_id"]),
            job_id=str(row["job_id"]),
            attempt_number=int(row["attempt_number"]),
            status=(
                str(row["execution_status"])
                if "execution_status" in columns and row["execution_status"] is not None
                else str(row["status"])
            ),
            adapter_id=str(row["adapter_id"]),
            started_at=str(row["started_at"]),
            finished_at=None if row["finished_at"] is None else str(row["finished_at"]),
            error_message=None if row["error_message"] is None else str(row["error_message"]),
            owner_id=(
                str(row["owner_id"])
                if "owner_id" in columns and row["owner_id"] is not None
                else None
            ),
            claim_epoch=(
                int(row["claim_epoch"])
                if "claim_epoch" in columns and row["claim_epoch"] is not None
                else 0
            ),
            heartbeat_at=(
                str(row["heartbeat_at"])
                if "heartbeat_at" in columns and row["heartbeat_at"] is not None
                else None
            ),
            lease_expires_at=(
                str(row["lease_expires_at"])
                if "lease_expires_at" in columns and row["lease_expires_at"] is not None
                else None
            ),
            process_contained=(
                bool(row["process_contained"])
                if "process_contained" in columns and row["process_contained"] is not None
                else None
            ),
            containment_contract=(
                str(row["containment_contract"])
                if "containment_contract" in columns and row["containment_contract"] is not None
                else None
            ),
            failure_class=(
                str(row["failure_class"])
                if "failure_class" in columns and row["failure_class"] is not None
                else None
            ),
            termination_proven=(
                bool(row["termination_proven"])
                if "termination_proven" in columns and row["termination_proven"] is not None
                else False
            ),
        )

    @staticmethod
    def _artifact_from_row(row: sqlite3.Row) -> GenerationArtifact | ImportedArtifact:
        if row["origin"] == "imported":
            return ImportedArtifact(
                artifact_id=row["artifact_id"], path=row["path"], media_type=row["media_type"],
                image_format=row["image_format"], width=row["width"], height=row["height"],
                file_size=row["file_size"], sha256=row["sha256"], created_at=row["created_at"],
                import_provenance=json.loads(row["import_provenance_json"]))
        return GenerationArtifact(
            artifact_id=str(row["artifact_id"]),
            job_id=str(row["job_id"]),
            attempt_id=str(row["attempt_id"]),
            output_slot_id=str(row["output_slot_id"]),
            path=str(row["path"]),
            media_type=str(row["media_type"]),
            image_format=str(row["image_format"]),
            width=int(row["width"]),
            height=int(row["height"]),
            file_size=int(row["file_size"]),
            sha256=str(row["sha256"]),
            created_at=str(row["created_at"]),
        )

    def list_characters(self) -> tuple[Character, ...]:
        """List profile metadata without exposing revision contents."""
        with self._connection() as connection:
            rows = connection.execute(
                "SELECT * FROM characters ORDER BY name COLLATE NOCASE, character_id"
            ).fetchall()
        return tuple(self._character_from_row(row) for row in rows)

    def list_project_characters(self, project_id: str) -> tuple[Character, ...]:
        """List profiles linked to one Project."""
        with self._connection() as connection:
            rows = connection.execute(
                """SELECT characters.* FROM characters
                   JOIN project_characters USING (character_id)
                   WHERE project_characters.project_id = ?
                   ORDER BY characters.name COLLATE NOCASE, characters.character_id""",
                (project_id,),
            ).fetchall()
        return tuple(self._character_from_row(row) for row in rows)

    def get_character(self, project_id: str, character_id: str) -> Character:
        """Load a profile only when it is linked to the requested Project."""
        with self._connection() as connection:
            row = connection.execute(
                """SELECT characters.* FROM characters
                   JOIN project_characters USING (character_id)
                   WHERE project_characters.project_id = ?
                     AND characters.character_id = ?""",
                (project_id, character_id),
            ).fetchone()
            if row is None:
                raise CharacterNotFoundError("Character was not found in this Project")
            return self._character_from_row(row)

    def list_character_revisions(
        self, project_id: str, character_id: str
    ) -> tuple[CharacterRevision, ...]:
        """List immutable snapshots for a linked Character."""
        with self._connection() as connection:
            self._require_project_character(connection, project_id, character_id)
            rows = connection.execute(
                """SELECT * FROM character_revisions
                   WHERE character_id = ? ORDER BY revision_number""",
                (character_id,),
            ).fetchall()
            return tuple(self._revision_from_row(connection, row) for row in rows)

    def get_character_revision(
        self, project_id: str, character_id: str, revision_id: str
    ) -> CharacterRevision:
        """Load one snapshot through a Project's Character association."""
        with self._connection() as connection:
            self._require_project_character(connection, project_id, character_id)
            row = connection.execute(
                """SELECT * FROM character_revisions
                   WHERE character_id = ? AND revision_id = ?""",
                (character_id, revision_id),
            ).fetchone()
            if row is None:
                raise CharacterNotFoundError("Character revision was not found")
            return self._revision_from_row(connection, row)

    def get_character_revision_reference(
        self,
        project_id: str,
        character_id: str,
        revision_id: str,
        artifact_id: str,
    ) -> CharacterRevisionReference:
        """Load a reference only when it belongs to the selected revision."""
        with self._connection() as connection:
            self._require_project_character(connection, project_id, character_id)
            row = connection.execute(
                """SELECT revision_refs.* FROM character_revision_references AS revision_refs
                   JOIN character_revisions USING (revision_id)
                   WHERE character_revisions.character_id = ?
                     AND character_revisions.revision_id = ?
                     AND revision_refs.artifact_id = ?""",
                (character_id, revision_id, artifact_id),
            ).fetchone()
            if row is None:
                raise CharacterNotFoundError("Reference was not found in this revision")
            return self._character_reference_from_row(row)

    def get_character_history_reference(
        self, project_id: str, character_id: str, artifact_id: str
    ) -> CharacterRevisionReference | None:
        """Find the latest saved provenance for an artifact in this Character's history."""
        with self._connection() as connection:
            self._require_project_character(connection, project_id, character_id)
            row = connection.execute(
                """SELECT revision_refs.* FROM character_revision_references AS revision_refs
                   JOIN character_revisions USING (revision_id)
                   WHERE character_revisions.character_id = ?
                     AND revision_refs.artifact_id = ?
                   ORDER BY character_revisions.revision_number DESC
                   LIMIT 1""",
                (character_id, artifact_id),
            ).fetchone()
            return None if row is None else self._character_reference_from_row(row)

    def find_character_operation(self, operation_key: str) -> CharacterRevision | None:
        """Find a committed receipt by its globally unique operation key."""
        with self._connection() as connection:
            return self._find_character_operation(connection, operation_key)

    def get_character_operation(
        self, project_id: str, operation_key: str
    ) -> CharacterRevision | None:
        """Return a receipt only to the Project that submitted the operation."""
        with self._connection() as connection:
            project = connection.execute(
                "SELECT 1 FROM projects WHERE project_id = ?", (project_id,)
            ).fetchone()
            if project is None:
                raise CharacterNotFoundError("Project was not found")
            row = connection.execute(
                """SELECT * FROM character_revisions
                   WHERE operation_key = ? AND creation_project_id = ?""",
                (operation_key, project_id),
            ).fetchone()
            return None if row is None else self._revision_from_row(connection, row)

    def associate_character(
        self, project_id: str, character_id: str, linked_at: str
    ) -> None:
        """Link an existing Character to a Project without copying its history."""
        with self._connection(transaction=True) as connection:
            project = connection.execute(
                "SELECT 1 FROM projects WHERE project_id = ?", (project_id,)
            ).fetchone()
            character = connection.execute(
                "SELECT 1 FROM characters WHERE character_id = ?", (character_id,)
            ).fetchone()
            if project is None or character is None:
                raise CharacterNotFoundError("Project or Character was not found")
            connection.execute(
                """INSERT INTO project_characters (project_id, character_id, linked_at)
                   VALUES (?, ?, ?) ON CONFLICT (project_id, character_id) DO NOTHING""",
                (project_id, character_id, linked_at),
            )

    def create_character_profile(
        self, project_id: str, character: Character, revision: CharacterRevision
    ) -> CharacterRevision:
        """Create the stable profile, first snapshot, and Project link atomically."""
        self._validate_character_revision(character, revision, project_id, first=True)
        with self._connection(transaction=True) as connection:
            project = connection.execute(
                "SELECT 1 FROM projects WHERE project_id = ?", (project_id,)
            ).fetchone()
            if project is None:
                raise CharacterNotFoundError("Project was not found")
            existing = self._find_character_operation(connection, revision.operation_key)
            if existing is not None:
                self._require_project_character(
                    connection, project_id, existing.character_id
                )
                return self._replay_character_operation(existing, revision)
            self._verify_character_reference_metadata(
                connection, project_id, revision.references
            )
            connection.execute(
                """INSERT INTO characters (
                    character_id, name, created_at, current_revision_id
                ) VALUES (?, ?, ?, ?)""",
                (
                    character.character_id,
                    character.name,
                    character.created_at,
                    character.current_revision_id,
                ),
            )
            self._insert_character_revision(connection, revision)
            connection.execute(
                """INSERT INTO project_characters (project_id, character_id, linked_at)
                   VALUES (?, ?, ?)""",
                (project_id, character.character_id, character.created_at),
            )
        return revision

    def append_character_revision(
        self,
        project_id: str,
        character_id: str,
        expected_current_revision_id: str,
        revision: CharacterRevision,
    ) -> CharacterRevision:
        """Append a snapshot only when the linked profile still has the expected head."""
        if revision.character_id != character_id:
            raise ValueError("revision belongs to another Character")
        if revision.creation_project_id != project_id:
            raise ValueError("revision creation Project does not match the save Project")
        if revision.operation_kind != "revise":
            raise ValueError("appended revision must use the revise operation kind")
        with self._connection(transaction=True) as connection:
            self._require_project_character(connection, project_id, character_id)
            existing = self._find_character_operation(connection, revision.operation_key)
            if existing is not None:
                return self._replay_character_operation(existing, revision)
            character_row = connection.execute(
                "SELECT * FROM characters WHERE character_id = ?", (character_id,)
            ).fetchone()
            if character_row is None:
                raise CharacterNotFoundError("Character was not found")
            if character_row["current_revision_id"] != expected_current_revision_id:
                raise CharacterConflictError("Character revision head has changed")
            previous = connection.execute(
                """SELECT revision_number FROM character_revisions
                   WHERE character_id = ? AND revision_id = ?""",
                (character_id, expected_current_revision_id),
            ).fetchone()
            if (
                previous is None
                or revision.predecessor_revision_id != expected_current_revision_id
                or revision.revision_number != int(previous["revision_number"]) + 1
            ):
                raise CharacterConflictError("Character revision head has changed")
            self._verify_character_reference_metadata(
                connection, project_id, revision.references, character_id=character_id
            )
            self._insert_character_revision(connection, revision)
            changed = connection.execute(
                """UPDATE characters SET current_revision_id = ?
                   WHERE character_id = ? AND current_revision_id = ?""",
                (revision.revision_id, character_id, expected_current_revision_id),
            ).rowcount
            if changed != 1:
                raise CharacterConflictError("Character revision head has changed")
        return revision

    def create_scene(
        self,
        project_id: str,
        scene: Scene,
        revision: SceneRevision,
        *,
        expected_current_character_revision_id: str | None = None,
    ) -> SceneRevision:
        """Create a Scene and return its first revision as before."""
        return self.create_scene_with_replay(
            project_id,
            scene,
            revision,
            expected_current_character_revision_id=(
                expected_current_character_revision_id
            ),
        ).revision

    def create_scene_with_replay(
        self,
        project_id: str,
        scene: Scene,
        revision: SceneRevision,
        *,
        expected_current_character_revision_id: str | None = None,
        allow_new_scene: bool = True,
    ) -> SceneCreateResult:
        """Create a Project-owned Scene and its first revision atomically.

        Existing operation keys replay before ``allow_new_scene`` is checked.
        """
        self._validate_scene_revision(scene, project_id, revision, first=True)
        if (
            expected_current_character_revision_id is not None
            and expected_current_character_revision_id
            != revision.character_binding.revision_id
        ):
            raise ValueError(
                "planning acceptance must pin its expected CharacterRevision"
            )
        with self._connection(transaction=True) as connection:
            project = connection.execute(
                "SELECT 1 FROM projects WHERE project_id = ?", (project_id,)
            ).fetchone()
            if project is None:
                raise SceneNotFoundError("Project was not found")
            existing = self._find_scene_operation(connection, revision.operation_key)
            if existing is not None:
                return SceneCreateResult(
                    revision=self._replay_scene_operation(existing, revision),
                    replayed=True,
                )
            self._validate_scene_character_binding(
                connection,
                project_id,
                revision.character_binding,
                expected_current_revision_id=expected_current_character_revision_id,
            )
            if not allow_new_scene:
                raise SceneCreationNotAllowedError(
                    "scene planning is not configured"
                )
            connection.execute(
                "INSERT INTO scenes (scene_id, project_id, created_at, current_revision_id) "
                "VALUES (?, ?, ?, ?)",
                (scene.scene_id, project_id, scene.created_at, revision.revision_id),
            )
            self._insert_scene_revision(connection, revision)
            self._validate_current_scene_hierarchy(
                connection, project_id, scene.scene_id
            )
        return SceneCreateResult(revision=revision, replayed=False)

    def append_scene_revision(
        self,
        project_id: str,
        scene_id: str,
        expected_current_revision_id: str,
        revision: SceneRevision,
    ) -> SceneRevision:
        """Append a saved snapshot only when the Scene still has the expected head."""
        self._validate_scene_revision(
            Scene(scene_id, project_id, revision.created_at, expected_current_revision_id),
            project_id,
            revision,
            first=False,
        )
        with self._connection(transaction=True) as connection:
            existing = self._find_scene_operation(connection, revision.operation_key)
            if existing is not None:
                return self._replay_scene_operation(existing, revision)
            scene_row = connection.execute(
                "SELECT * FROM scenes WHERE project_id = ? AND scene_id = ?",
                (project_id, scene_id),
            ).fetchone()
            if scene_row is None:
                raise SceneNotFoundError("Scene was not found in this Project")
            if scene_row["current_revision_id"] != expected_current_revision_id:
                raise SceneConflictError("Scene revision head has changed")
            previous = connection.execute(
                """SELECT revision_number FROM scene_revisions
                   WHERE scene_id = ? AND revision_id = ?""",
                (scene_id, expected_current_revision_id),
            ).fetchone()
            if (
                previous is None
                or revision.predecessor_revision_id != expected_current_revision_id
                or revision.revision_number != int(previous["revision_number"]) + 1
            ):
                raise SceneConflictError("Scene revision head has changed")
            self._validate_scene_character_binding(
                connection, project_id, revision.character_binding
            )
            self._insert_scene_revision(connection, revision)
            changed = connection.execute(
                """UPDATE scenes SET current_revision_id = ?
                   WHERE project_id = ? AND scene_id = ? AND current_revision_id = ?""",
                (revision.revision_id, project_id, scene_id, expected_current_revision_id),
            ).rowcount
            if changed != 1:
                raise SceneConflictError("Scene revision head has changed")
            self._validate_current_scene_hierarchy(connection, project_id, scene_id)
        return revision

    @staticmethod
    def _validate_current_scene_hierarchy(
        connection: sqlite3.Connection, project_id: str, start_scene_id: str
    ) -> None:
        """Validate only the proposed current chain using stable Scene identities."""
        visited: set[str] = set()
        scene_id = start_scene_id
        while True:
            if scene_id in visited:
                raise SceneHierarchyCycleError(
                    "the proposed current Scene hierarchy contains a cycle"
                )
            visited.add(scene_id)
            row = connection.execute(
                """SELECT revisions.parent_scene_id
                FROM scenes
                JOIN scene_revisions AS revisions
                    ON revisions.scene_id = scenes.scene_id
                    AND revisions.revision_id = scenes.current_revision_id
                WHERE scenes.project_id = ? AND scenes.scene_id = ?""",
                (project_id, scene_id),
            ).fetchone()
            if row is None:
                raise SceneNotFoundError("parent Scene was not found in Project")
            parent_scene_id = row["parent_scene_id"]
            if parent_scene_id is None:
                return
            scene_id = str(parent_scene_id)

    def list_project_scenes(self, project_id: str) -> tuple[Scene, ...]:
        """List stable Scene identities owned by a Project."""
        with self._connection() as connection:
            rows = connection.execute(
                """SELECT * FROM scenes WHERE project_id = ?
                   ORDER BY created_at, scene_id""",
                (project_id,),
            ).fetchall()
        return tuple(self._scene_from_row(row) for row in rows)

    def get_scene(self, project_id: str, scene_id: str) -> Scene:
        """Load one Scene through its owning Project."""
        with self._connection() as connection:
            row = connection.execute(
                "SELECT * FROM scenes WHERE project_id = ? AND scene_id = ?",
                (project_id, scene_id),
            ).fetchone()
        if row is None:
            raise SceneNotFoundError("Scene was not found in this Project")
        return self._scene_from_row(row)

    def list_scene_revisions(
        self, project_id: str, scene_id: str
    ) -> tuple[SceneRevision, ...]:
        """Return a Scene's immutable history in revision order."""
        self.get_scene(project_id, scene_id)
        with self._connection() as connection:
            rows = connection.execute(
                """SELECT * FROM scene_revisions
                   WHERE project_id = ? AND scene_id = ?
                   ORDER BY revision_number""",
                (project_id, scene_id),
            ).fetchall()
        return tuple(self._scene_revision_from_row(row) for row in rows)

    def get_scene_revision(
        self, project_id: str, scene_id: str, revision_id: str
    ) -> SceneRevision:
        """Load one saved snapshot through the Scene's Project association."""
        with self._connection() as connection:
            row = connection.execute(
                """SELECT * FROM scene_revisions
                   WHERE project_id = ? AND scene_id = ? AND revision_id = ?""",
                (project_id, scene_id, revision_id),
            ).fetchone()
        if row is None:
            raise SceneNotFoundError("SceneRevision was not found in this Project")
        return self._scene_revision_from_row(row)

    def get_scene_revision_ancestry(
        self, project_id: str, scene_revision_id: str
    ) -> tuple[SceneRevision, ...]:
        """Read a selected revision and each ancestor's current revision atomically."""
        with self._connection(read_transaction=True) as connection:
            row = connection.execute(
                """SELECT * FROM scene_revisions
                WHERE project_id = ? AND revision_id = ?""",
                (project_id, scene_revision_id),
            ).fetchone()
            if row is None:
                raise SceneNotFoundError("SceneRevision not found in Project")
            current = self._scene_revision_from_row(row)
            ancestry: list[SceneRevision] = []
            visited_scene_ids: set[str] = set()
            while True:
                if current.scene_id in visited_scene_ids:
                    raise SceneHierarchyCycleError(
                        "the selected SceneRevision ancestry contains a cycle"
                    )
                visited_scene_ids.add(current.scene_id)
                ancestry.append(current)
                parent_scene_id = current.parent_scene_id
                if parent_scene_id is None:
                    break
                row = connection.execute(
                    """SELECT revisions.*
                    FROM scenes
                    JOIN scene_revisions AS revisions
                        ON revisions.scene_id = scenes.scene_id
                        AND revisions.revision_id = scenes.current_revision_id
                    WHERE scenes.project_id = ? AND scenes.scene_id = ?""",
                    (project_id, parent_scene_id),
                ).fetchone()
                if row is None:
                    raise SceneNotFoundError("parent Scene was not found in Project")
                current = self._scene_revision_from_row(row)
        return tuple(ancestry)

    def get_scene_operation(
        self, project_id: str, operation_key: str
    ) -> SceneRevision | None:
        """Look up a saved scene operation without exposing other Projects."""
        with self._connection() as connection:
            row = connection.execute(
                """SELECT revisions.* FROM scene_revisions AS revisions
                   JOIN scenes ON scenes.scene_id = revisions.scene_id
                   WHERE scenes.project_id = ? AND revisions.operation_key = ?""",
                (project_id, operation_key),
            ).fetchone()
        return None if row is None else self._scene_revision_from_row(row)

    def get_scene_generation_operation(
        self, project_id: str, operation_key: str, *, web_owned: bool = False
    ) -> tuple[GenerationRequestRecord, GenerationJob] | None:
        """Read a Project-bound receipt by its effective stored operation key.

        An idempotency key matches only when no web key is set or both keys agree.
        """
        key_predicates = (
            (
                "jobs.idempotency_key = ? AND "
                "(jobs.web_operation_key IS NULL OR jobs.web_operation_key = ?)",
                (operation_key, operation_key),
            ),
            ("jobs.web_operation_key = ?", (operation_key,)),
        )
        with self._connection(read_transaction=True) as connection:
            row = None
            for key_predicate, key_parameters in key_predicates:
                row = connection.execute(
                    f"""SELECT jobs.request_id, jobs.job_id
                        FROM generation_jobs AS jobs
                        JOIN generation_scene_bindings AS bindings
                          ON bindings.request_id = jobs.request_id
                        JOIN scene_revisions AS revisions
                          ON revisions.project_id = bindings.project_id
                         AND revisions.scene_id = bindings.scene_id
                         AND revisions.revision_id = bindings.scene_revision_id
                         AND revisions.snapshot_digest = bindings.scene_revision_digest
                        WHERE bindings.project_id = ? AND jobs.web_owned = ?
                          AND {key_predicate}""",
                    (project_id, int(web_owned), *key_parameters),
                ).fetchone()
                if row is not None:
                    break
        if row is None:
            return None
        return (
            self.get_request(str(row["request_id"])),
            self.get_job(str(row["job_id"])),
        )

    def get_scene_generation_operation_key(self, job_id: str) -> str:
        """Return the idempotency key bound to one persisted generation job."""
        with self._connection(read_transaction=True) as connection:
            row = connection.execute(
                "SELECT COALESCE(web_operation_key,idempotency_key) AS idempotency_key FROM generation_jobs WHERE job_id = ?",
                (job_id,),
            ).fetchone()
        if row is None or not isinstance(row["idempotency_key"], str):
            raise RecordNotFoundError(f"generation operation not found for job {job_id}")
        return str(row["idempotency_key"])

    def list_scene_generations(
        self, project_id: str, scene_id: str
    ) -> tuple[tuple[GenerationRequestRecord, GenerationJob], ...]:
        """List admitted generations whose immutable bindings target a Scene."""
        with self._connection() as connection:
            rows = connection.execute(
                """SELECT jobs.request_id, jobs.job_id
                   FROM generation_jobs AS jobs
                   JOIN generation_scene_bindings AS bindings
                     ON bindings.request_id = jobs.request_id
                   JOIN scene_revisions AS revisions
                     ON revisions.project_id = bindings.project_id
                    AND revisions.scene_id = bindings.scene_id
                    AND revisions.revision_id = bindings.scene_revision_id
                    AND revisions.snapshot_digest = bindings.scene_revision_digest
                   WHERE bindings.project_id = ? AND bindings.scene_id = ?
                   ORDER BY jobs.created_at, jobs.job_id""",
                (project_id, scene_id),
            ).fetchall()
        return tuple(
            (self.get_request(str(row["request_id"])), self.get_job(str(row["job_id"])))
            for row in rows
        )

    def get_scene_generation_artifact(
        self, project_id: str, scene_id: str, artifact_id: str
    ) -> GenerationArtifact:
        """Resolve a successful image only through its saved SceneRevision lineage."""
        with self._connection() as connection:
            row = connection.execute(
                """SELECT artifacts.*
                   FROM generation_artifacts AS artifacts
                   JOIN generation_jobs AS jobs ON jobs.job_id = artifacts.job_id
                   JOIN execution_jobs AS execution ON execution.job_id = jobs.job_id
                   JOIN generation_scene_bindings AS bindings
                     ON bindings.request_id = jobs.request_id
                   JOIN scene_revisions AS revisions
                     ON revisions.project_id = bindings.project_id
                    AND revisions.scene_id = bindings.scene_id
                    AND revisions.revision_id = bindings.scene_revision_id
                    AND revisions.snapshot_digest = bindings.scene_revision_digest
                   WHERE bindings.project_id = ? AND bindings.scene_id = ?
                     AND artifacts.artifact_id = ?
                     AND jobs.status = 'succeeded'
                     AND execution.status = 'succeeded'""",
                (project_id, scene_id, artifact_id),
            ).fetchone()
        if row is None:
            raise RecordNotFoundError("generated image was not found for this Scene")
        artifact = self._artifact_from_row(row)
        if not isinstance(artifact, GenerationArtifact):
            raise RecordNotFoundError("generated image was not found for this Scene")
        return artifact

    @staticmethod
    def _validate_scene_revision(
        scene: Scene,
        project_id: str,
        revision: SceneRevision,
        *,
        first: bool,
    ) -> None:
        if revision.project_id != project_id or scene.project_id != project_id:
            raise ValueError("SceneRevision belongs to another Project")
        if revision.scene_id != scene.scene_id:
            raise ValueError("SceneRevision belongs to another Scene")
        if first and scene.current_revision_id != revision.revision_id:
            raise ValueError("Scene head must point to its saved SceneRevision")
        if (first and revision.revision_number != 1) or (
            not first and revision.revision_number < 2
        ):
            raise ValueError("SceneRevision number does not match the save operation")
        expected_kind = "create" if first else "revise"
        if revision.operation_kind != expected_kind:
            raise ValueError(f"Scene operation kind must be {expected_kind}")
        if first and revision.predecessor_revision_id is not None:
            raise ValueError("first SceneRevision cannot have a predecessor")
        if not first and not revision.predecessor_revision_id:
            raise ValueError("appended SceneRevision must have a predecessor")

    @staticmethod
    def _validate_scene_character_binding(
        connection: sqlite3.Connection,
        project_id: str,
        binding: CharacterRevisionBinding,
        *,
        expected_current_revision_id: str | None = None,
    ) -> None:
        row = connection.execute(
            """SELECT revisions.snapshot_digest, characters.current_revision_id
               FROM project_characters AS links
               JOIN character_revisions AS revisions
                 ON revisions.character_id = links.character_id
               JOIN characters ON characters.character_id = links.character_id
               WHERE links.project_id = ? AND links.character_id = ?
                 AND revisions.revision_id = ?""",
            (project_id, binding.character_id, binding.revision_id),
        ).fetchone()
        if row is None:
            raise ValueError(
                "SceneRevision CharacterRevision is not linked to this Project"
            )
        if str(row["snapshot_digest"]) != binding.revision_digest:
            raise ValueError("SceneRevision CharacterRevision digest does not match")
        if (
            expected_current_revision_id is not None
            and str(row["current_revision_id"]) != expected_current_revision_id
        ):
            raise SceneConflictError("CharacterRevision head has changed")

    @staticmethod
    def _find_scene_operation(
        connection: sqlite3.Connection, operation_key: str
    ) -> SceneRevision | None:
        row = connection.execute(
            "SELECT * FROM scene_revisions WHERE operation_key = ?",
            (operation_key,),
        ).fetchone()
        return None if row is None else SQLiteStore._scene_revision_from_row(row)

    @staticmethod
    def _replay_scene_operation(
        existing: SceneRevision, candidate: SceneRevision
    ) -> SceneRevision:
        if (
            existing.project_id != candidate.project_id
            or existing.mutation_request_digest != candidate.mutation_request_digest
            or existing.operation_kind != candidate.operation_kind
            or (
                candidate.operation_kind == "revise"
                and existing.scene_id != candidate.scene_id
            )
        ):
            raise SceneOperationConflictError(
                "Idempotency key was already used for different scene intent"
            )
        return existing

    @staticmethod
    def _scene_from_row(row: sqlite3.Row) -> Scene:
        return Scene(
            scene_id=str(row["scene_id"]),
            project_id=str(row["project_id"]),
            created_at=str(row["created_at"]),
            current_revision_id=str(row["current_revision_id"]),
        )

    @staticmethod
    def _scene_revision_from_row(row: sqlite3.Row) -> SceneRevision:
        binding = CharacterRevisionBinding(
            project_id=str(row["project_id"]),
            character_id=str(row["character_id"]),
            revision_id=str(row["character_revision_id"]),
            revision_digest=str(row["character_revision_digest"]),
        )
        return SceneRevision(
            revision_id=str(row["revision_id"]),
            scene_id=str(row["scene_id"]),
            project_id=str(row["project_id"]),
            revision_number=int(row["revision_number"]),
            predecessor_revision_id=(
                None
                if row["predecessor_revision_id"] is None
                else str(row["predecessor_revision_id"])
            ),
            parent_scene_id=(
                None if row["parent_scene_id"] is None else str(row["parent_scene_id"])
            ),
            character_binding=binding,
            created_at=str(row["created_at"]),
            activity=None if row["activity"] is None else str(row["activity"]),
            location=None if row["location"] is None else str(row["location"]),
            camera=None if row["camera"] is None else str(row["camera"]),
            lighting=None if row["lighting"] is None else str(row["lighting"]),
            mood=None if row["mood"] is None else str(row["mood"]),
            activity_state=SceneFieldState(str(row["activity_state"])),
            location_state=SceneFieldState(str(row["location_state"])),
            camera_state=SceneFieldState(str(row["camera_state"])),
            lighting_state=SceneFieldState(str(row["lighting_state"])),
            mood_state=SceneFieldState(str(row["mood_state"])),
            snapshot_digest=str(row["snapshot_digest"]),
            operation_key=str(row["operation_key"]),
            operation_kind=str(row["operation_kind"]),
            mutation_request_digest=str(row["mutation_request_digest"]),
        )

    @staticmethod
    def _insert_scene_revision(
        connection: sqlite3.Connection, revision: SceneRevision
    ) -> None:
        binding = revision.character_binding
        connection.execute(
            """INSERT INTO scene_revisions (
                revision_id, scene_id, project_id, revision_number,
                predecessor_revision_id, parent_scene_id, character_id,
                character_revision_id, character_revision_digest, created_at,
                activity_state, location_state, camera_state, lighting_state, mood_state,
                activity, location, camera, lighting, mood, snapshot_digest,
                operation_key, operation_kind, mutation_request_digest
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                revision.revision_id,
                revision.scene_id,
                revision.project_id,
                revision.revision_number,
                revision.predecessor_revision_id,
                revision.parent_scene_id,
                binding.character_id,
                binding.revision_id,
                binding.revision_digest,
                revision.created_at,
                revision.activity_state.value,
                revision.location_state.value,
                revision.camera_state.value,
                revision.lighting_state.value,
                revision.mood_state.value,
                revision.activity,
                revision.location,
                revision.camera,
                revision.lighting,
                revision.mood,
                revision.snapshot_digest,
                revision.operation_key,
                revision.operation_kind,
                revision.mutation_request_digest,
            ),
        )

    @staticmethod
    def _validate_character_revision(
        character: Character,
        revision: CharacterRevision,
        project_id: str,
        *,
        first: bool,
    ) -> None:
        if revision.character_id != character.character_id:
            raise ValueError("revision belongs to another Character")
        if character.current_revision_id != revision.revision_id:
            raise ValueError("Character head must point to its saved revision")
        if revision.creation_project_id != project_id:
            raise ValueError("revision creation Project does not match the save Project")
        expected_number = 1 if first else 2
        if revision.revision_number != expected_number:
            raise ValueError("revision number does not match the save operation")
        if first and revision.operation_kind != "create":
            raise ValueError("first revision must use the create operation kind")
        if first:
            require_character_creation_references(revision.references)
        if first and any(
            reference.publication_project_id != project_id
            for reference in revision.references
        ):
            raise CharacterMediaIntegrityError(
                "Initial references must be published by the active Project"
            )

    @staticmethod
    def _require_project_character(
        connection: sqlite3.Connection, project_id: str, character_id: str
    ) -> None:
        row = connection.execute(
            """SELECT 1 FROM project_characters
               WHERE project_id = ? AND character_id = ?""",
            (project_id, character_id),
        ).fetchone()
        if row is None:
            raise CharacterNotFoundError("Character was not found in this Project")

    @staticmethod
    def _find_character_operation(
        connection: sqlite3.Connection, operation_key: str
    ) -> CharacterRevision | None:
        row = connection.execute(
            "SELECT * FROM character_revisions WHERE operation_key = ?",
            (operation_key,),
        ).fetchone()
        return None if row is None else SQLiteStore._revision_from_row(connection, row)

    @staticmethod
    def _replay_character_operation(
        existing: CharacterRevision, requested: CharacterRevision
    ) -> CharacterRevision:
        if (
            existing.mutation_request_digest != requested.mutation_request_digest
            or existing.operation_kind != requested.operation_kind
            or (
                requested.operation_kind == "revise"
                and existing.character_id != requested.character_id
            )
        ):
            raise CharacterOperationConflictError(
                "Idempotency key was already used for a different Character command"
            )
        return existing

    @staticmethod
    def _verify_character_reference_metadata(
        connection: sqlite3.Connection,
        project_id: str,
        references: tuple[CharacterRevisionReference, ...],
        *,
        character_id: str | None = None,
    ) -> None:
        for reference in references:
            publication = connection.execute(
                """SELECT artifacts.sha256 AS artifact_digest, artifacts.origin,
                          publications.state, publications.project_id,
                          publications.request_sha256
                   FROM generation_artifacts AS artifacts
                   LEFT JOIN artifact_publications AS publications
                     ON publications.artifact_id = artifacts.artifact_id
                   WHERE artifacts.artifact_id = ?""",
                (reference.artifact_id,),
            ).fetchone()
            if (
                publication is None
                or str(publication["origin"]) != "imported"
                or str(publication["artifact_digest"]) != reference.artifact_digest
                or publication["state"] != "committed"
                or publication["project_id"] != reference.publication_project_id
                or publication["request_sha256"] != reference.artifact_digest
            ):
                raise CharacterMediaIntegrityError(
                    "Reference no longer matches its committed publication"
                )

            active_project_reference = (
                reference.publication_project_id == project_id
                and connection.execute(
                    """SELECT 1 FROM project_references
                       WHERE project_id = ? AND artifact_id = ?""",
                    (project_id, reference.artifact_id),
                ).fetchone()
                is not None
            )
            historical_character_reference = False
            if character_id is not None and not active_project_reference:
                historical_character_reference = connection.execute(
                    """SELECT 1
                       FROM character_revision_references AS revision_refs
                       JOIN character_revisions AS revisions
                         ON revisions.revision_id = revision_refs.revision_id
                       WHERE revisions.character_id = ?
                         AND revision_refs.artifact_id = ?
                         AND revision_refs.publication_project_id = ?
                         AND revision_refs.artifact_digest = ?
                       LIMIT 1""",
                    (
                        character_id,
                        reference.artifact_id,
                        reference.publication_project_id,
                        reference.artifact_digest,
                    ),
                ).fetchone() is not None
            if not active_project_reference and not historical_character_reference:
                raise CharacterMediaIntegrityError(
                    "Reference is neither linked to this Project nor in this Character's history"
                )

    @staticmethod
    def _insert_character_revision(
        connection: sqlite3.Connection, revision: CharacterRevision
    ) -> None:
        attributes_json = json.dumps(
            [
                {"key": item.key, "value": item.value, "locked": item.locked}
                for item in revision.attributes
            ],
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        )
        # The insert trigger seals references when the revision row appears.
        # Defer its foreign key until both writes are in the transaction.
        connection.execute("PRAGMA defer_foreign_keys = ON")
        for ordinal, reference in enumerate(revision.references):
            preprocessing_json = json.dumps(
                reference.preprocessing.to_dict(),
                ensure_ascii=False,
                sort_keys=True,
                separators=(",", ":"),
            )
            connection.execute(
                """INSERT INTO character_revision_references (
                    revision_id, ordinal, artifact_id, publication_project_id,
                    artifact_digest, role, label, preprocessing_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    revision.revision_id,
                    ordinal,
                    reference.artifact_id,
                    reference.publication_project_id,
                    reference.artifact_digest,
                    reference.role,
                    reference.label,
                    preprocessing_json,
                ),
            )
        connection.execute(
            """INSERT INTO character_revisions (
                revision_id, character_id, revision_number, predecessor_revision_id,
                creation_project_id, created_at, attributes_json, snapshot_digest,
                operation_key, operation_kind, mutation_request_digest
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                revision.revision_id,
                revision.character_id,
                revision.revision_number,
                revision.predecessor_revision_id,
                revision.creation_project_id,
                revision.created_at,
                attributes_json,
                revision.snapshot_digest,
                revision.operation_key,
                revision.operation_kind,
                revision.mutation_request_digest,
            ),
        )

    @staticmethod
    def _character_from_row(row: sqlite3.Row) -> Character:
        return Character(
            character_id=str(row["character_id"]),
            name=str(row["name"]),
            created_at=str(row["created_at"]),
            current_revision_id=str(row["current_revision_id"]),
        )

    @staticmethod
    def _character_reference_from_row(row: sqlite3.Row) -> CharacterRevisionReference:
        preprocessing = json.loads(str(row["preprocessing_json"]))
        crop = preprocessing["crop"]
        return CharacterRevisionReference(
            artifact_id=str(row["artifact_id"]),
            publication_project_id=str(row["publication_project_id"]),
            artifact_digest=str(row["artifact_digest"]),
            label=str(row["label"]),
            role=str(row["role"]),
            preprocessing=ImagePreprocessing(
                crop=ImageCrop(
                    x=crop["x"],
                    y=crop["y"],
                    width=crop["width"],
                    height=crop["height"],
                ),
                rotation_degrees=preprocessing["rotation_degrees"],
                flip_horizontal=preprocessing["flip_horizontal"],
            ),
        )

    @staticmethod
    def _revision_from_row(
        connection: sqlite3.Connection, row: sqlite3.Row
    ) -> CharacterRevision:
        attribute_values = json.loads(str(row["attributes_json"]))
        reference_rows = connection.execute(
            """SELECT * FROM character_revision_references
               WHERE revision_id = ? ORDER BY ordinal""",
            (str(row["revision_id"]),),
        ).fetchall()
        return CharacterRevision(
            revision_id=str(row["revision_id"]),
            character_id=str(row["character_id"]),
            revision_number=int(row["revision_number"]),
            predecessor_revision_id=(
                None
                if row["predecessor_revision_id"] is None
                else str(row["predecessor_revision_id"])
            ),
            creation_project_id=str(row["creation_project_id"]),
            created_at=str(row["created_at"]),
            attributes=tuple(CharacterAttribute(**value) for value in attribute_values),
            references=tuple(
                SQLiteStore._character_reference_from_row(reference_row)
                for reference_row in reference_rows
            ),
            snapshot_digest=str(row["snapshot_digest"]),
            operation_key=str(row["operation_key"]),
            operation_kind=str(row["operation_kind"]),
            mutation_request_digest=str(row["mutation_request_digest"]),
        )


def _decode_stored_privacy_compliance(
    raw: object,
    adapter_id: str,
) -> dict[str, object]:
    """Decode durable privacy evidence or reject it with a typed failure."""
    try:
        payload = json.loads(str(raw))
    except (TypeError, ValueError) as error:
        raise MalformedStoredPrivacyEvidenceError(
            _MALFORMED_STORED_PRIVACY_EVIDENCE
        ) from error
    try:
        valid_record = is_privacy_compliance_record(payload)
    except (TypeError, ValueError) as error:
        raise MalformedStoredPrivacyEvidenceError(
            _MALFORMED_STORED_PRIVACY_EVIDENCE
        ) from error
    if not valid_record or payload.get("adapter_id") != adapter_id:
        raise MalformedStoredPrivacyEvidenceError(_MALFORMED_STORED_PRIVACY_EVIDENCE)
    return payload


def _claim_attention_status(
    reason_code: str,
    reason: str,
    *,
    admission_decision: object = None,
    resource_state: object = None,
) -> dict[str, object]:
    """Build a fixed-text status for evidence that cannot authorize dispatch."""
    return {
        "dispatch_state": "attention_required",
        "admission_decision": admission_decision,
        "reason_code": reason_code,
        "reason": reason,
        "actionable_reason": reason,
        "operator_action_required": True,
        "resource_state": resource_state,
    }


def _claim_blocked_status(
    reason_code: str,
    reason: str,
    admission_decision: object,
    *,
    resource_state: object = None,
) -> dict[str, object]:
    """Build a fixed-text status for valid evidence incompatible with selection."""
    return {
        "dispatch_state": "blocked",
        "admission_decision": admission_decision,
        "reason_code": reason_code,
        "reason": reason,
        "actionable_reason": reason,
        "operator_action_required": False,
        "resource_state": resource_state,
    }


def _evaluate_web_claim_compatibility(
    row: sqlite3.Row,
    *,
    connection: sqlite3.Connection,
    selected_adapter_id: str,
    selected_adapter_configuration_json: str,
    selected_privacy_compliance_json: str,
    selected_output_directory: str,
    selected_containment_contract: str | None,
    selected_profile_fingerprint: str | None,
    selected_workload_demand_json: str | None,
    allow_not_required: bool,
) -> dict[str, object]:
    """Validate durable claim evidence before classifying web compatibility."""
    decision = row["admission_decision"]
    if not isinstance(decision, str):
        return _claim_attention_status("admission_evidence_missing", "Admission evidence is missing; inspect the saved request before dispatching.")
    if row["execution_status"] != "queued" or row["generation_status"] not in {
        "queued",
        "running",
    }:
        return _claim_attention_status("job_state_mismatch", "The request and execution journal disagree; reconcile them before dispatching.", admission_decision=decision)
    if row["execution_workload_kind"] != "generation":
        return _claim_attention_status("workload_kind_mismatch", "The saved request is not a generation workload; reconcile its execution record.", admission_decision=decision)

    try:
        request_id = row["request_id"]
        request_raw = row["request_canonical_json"]
        if (
            not isinstance(request_id, str)
            or not request_id
            or row["stored_request_id"] != request_id
            or not isinstance(request_raw, str)
            or not isinstance(row["stored_request_digest"], str)
        ):
            raise ValueError("stored request identity is missing")
        request = GenerationRequest.from_dict(json.loads(request_raw))
        if (
            request.canonical_json() != request_raw
            or request.digest() != row["stored_request_digest"]
        ):
            raise ValueError("stored request identity does not match its content")

        plan_raw = row["resolved_plan_json"]
        if not isinstance(plan_raw, str):
            raise ValueError("stored resolved plan is missing")
        reconstructed_request, plan, references = SQLiteStore._reconstruct_generation_inputs(
            request_raw,
            plan_raw,
        )
        if reconstructed_request != request or _json(plan) != plan_raw:
            raise ValueError("stored resolved plan is malformed")
        for key in (
            "resolved_prompt",
            "output_slot",
            "output_slot_id",
            "resolved_output_directory",
        ):
            if not isinstance(plan.get(key), str) or not plan[key]:
                raise ValueError("stored resolved plan is malformed")
        seed = plan.get("resolved_seed")
        if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
            raise ValueError("stored resolved plan is malformed")
        for key in ("width", "height"):
            value = plan.get(key)
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError("stored resolved plan is malformed")
        if (
            plan["resolved_prompt"] != row["resolved_prompt"]
            or plan["resolved_seed"] != row["resolved_seed"]
            or plan["output_slot"] != row["output_slot"]
            or plan["output_slot_id"] != row["output_slot_id"]
        ):
            raise ValueError("stored resolved plan differs from the queued job")
        SQLiteStore._validate_character_revision_binding(
            connection,
            request,
            references,
        )
        SQLiteStore._validate_scene_revision_binding(connection, request)

        stored_adapter_id = row["adapter_id"]
        stored_configuration_raw = row["adapter_configuration_json"]
        selected_configuration = json.loads(selected_adapter_configuration_json)
        stored_configuration = json.loads(str(stored_configuration_raw))
        selected_privacy = json.loads(selected_privacy_compliance_json)
        if (
            not isinstance(stored_adapter_id, str)
            or not stored_adapter_id
            or not isinstance(selected_configuration, dict)
            or not isinstance(stored_configuration, dict)
            or _json(stored_configuration) != stored_configuration_raw
            or _json(selected_configuration) != selected_adapter_configuration_json
            or not isinstance(selected_privacy, dict)
            or not is_privacy_compliance_record(selected_privacy)
            or selected_privacy.get("adapter_id") != selected_adapter_id
            or _json(selected_privacy) != selected_privacy_compliance_json
        ):
            raise ValueError("selected or stored adapter evidence is malformed")
        stored_privacy = _decode_stored_privacy_compliance(
            row["privacy_compliance_json"], stored_adapter_id
        )
        if (
            not isinstance(row["containment_contract"], str)
            and row["containment_contract"] is not None
        ):
            raise ValueError("stored containment evidence is malformed")
        effective_parameters = json.loads(str(row["effective_parameters_json"]))
        if (
            not isinstance(effective_parameters, dict)
            or _json(effective_parameters) != row["effective_parameters_json"]
        ):
            raise ValueError("stored output parameters are malformed")
        for key in ("width", "height"):
            value = effective_parameters.get(key)
            if isinstance(value, bool) or not isinstance(value, int) or value != plan[key]:
                raise ValueError("stored resolved plan differs from effective parameters")
        stored_output_directory = effective_parameters.get(_RESOLVED_OUTPUT_DIRECTORY_KEY)
        if not isinstance(stored_output_directory, str) or not stored_output_directory:
            raise ValueError("stored output directory evidence is missing")
        output_directory = str(Path(stored_output_directory).expanduser().resolve())
        if str(Path(plan["resolved_output_directory"]).expanduser().resolve()) != output_directory:
            raise ValueError("stored output directory differs from the resolved plan")
        if decision not in {"queued", "not_required", "blocked", "denied"}:
            raise ValueError("stored admission decision is invalid")
        if not isinstance(row["admission_reason"], str) or not row["admission_reason"]:
            raise ValueError("stored admission reason is missing")
        admission_json = (
            row["admission_profile_json"],
            row["admission_demand_json"],
            row["admission_required_bytes_json"],
            row["admission_unknown_reasons_json"],
        )
        decoded_admission = []
        for raw in admission_json:
            if not isinstance(raw, str):
                raise ValueError("stored admission evidence is missing")
            value = json.loads(raw)
            if _json(value) != raw:
                raise ValueError("stored admission evidence is not canonical")
            decoded_admission.append(value)
        if (
            not isinstance(decoded_admission[3], list)
            or not all(isinstance(reason, str) and reason for reason in decoded_admission[3])
            or not isinstance(decoded_admission[2], dict)
            or not all(
                isinstance(pool_id, str)
                and pool_id
                and not isinstance(amount, bool)
                and isinstance(amount, int)
                and amount >= 0
                for pool_id, amount in decoded_admission[2].items()
            )
        ):
            raise ValueError("stored admission evidence is malformed")
        if decision == "queued":
            AdmissionPersistence.validate_claim_evidence(
                row["admission_profile_json"],
                row["admission_demand_json"],
                row["admission_profile_fingerprint"],
                row["admission_required_bytes_json"],
                row["job_id"],
            )
        elif decision == "not_required":
            if row["admission_profile_fingerprint"] is not None:
                raise ValueError("not-required admission contains profile evidence")
            if json.loads(str(row["admission_profile_json"])) is not None or json.loads(
                str(row["admission_demand_json"])
            ) is not None:
                raise ValueError("not-required admission contains profile evidence")
            required = json.loads(str(row["admission_required_bytes_json"]))
            if required != {}:
                raise ValueError("not-required admission contains resource demand")
        else:
            for raw in (row["admission_profile_json"], row["admission_demand_json"]):
                if raw is not None and not isinstance(json.loads(str(raw)), dict):
                    raise ValueError("blocked admission evidence is malformed")
    except (
        GenerationError,
        TypeError,
        ValueError,
        KeyError,
        sqlite3.Error,
        RecursionError,
    ):
        return _claim_attention_status(
            "claim_evidence_malformed",
            "Saved claim evidence is malformed; inspect and reconcile the request before dispatching.",
            admission_decision=decision,
        )

    if stored_adapter_id != selected_adapter_id:
        return _claim_blocked_status(
            "adapter_identity_mismatch",
            "Select the adapter used to queue this request before dispatching it.",
            decision,
        )
    if stored_configuration_raw != selected_adapter_configuration_json:
        return _claim_blocked_status(
            "adapter_configuration_mismatch",
            "Use matching adapter settings before dispatching this request.",
            decision,
        )
    if _json(stored_privacy) != selected_privacy_compliance_json:
        return _claim_blocked_status(
            "privacy_evidence_mismatch",
            "Restore the adapter's accepted privacy settings before dispatching this request.",
            decision,
        )
    if row["containment_contract"] != selected_containment_contract:
        return _claim_blocked_status(
            "containment_contract_mismatch",
            "Select an execution environment with the saved containment contract.",
            decision,
        )
    if output_directory != selected_output_directory:
        return _claim_blocked_status(
            "output_directory_mismatch",
            "Select the output directory captured when this request was queued.",
            decision,
        )
    if decision in {"blocked", "denied"}:
        return _claim_blocked_status(
            "admission_" + decision,
            "Resolve the saved workload admission decision before dispatching this request.",
            decision,
        )
    if decision == "not_required":
        if (
            not allow_not_required
            or not is_lightweight_cpu_adapter_id(selected_adapter_id)
            or selected_profile_fingerprint is not None
            or selected_workload_demand_json is not None
        ):
            return _claim_blocked_status(
                "admission_profile_mismatch",
                "Use the matching admission profile before dispatching this request.",
                decision,
            )
    else:
        if selected_profile_fingerprint is None or selected_workload_demand_json is None:
            return _claim_blocked_status(
                "admission_profile_mismatch",
                "Use the matching admission profile before dispatching this request.",
                decision,
            )
        if row["admission_profile_fingerprint"] != selected_profile_fingerprint:
            return _claim_blocked_status(
                "admission_profile_mismatch",
                "Use the matching admission profile before dispatching this request.",
                decision,
            )
        if row["admission_demand_json"] != selected_workload_demand_json:
            return _claim_blocked_status(
                "workload_demand_mismatch",
                "Use the matching workload demand before dispatching this request.",
                decision,
            )
        if not admission_matches_selection(
            stored_profile_fingerprint=row["admission_profile_fingerprint"],
            stored_workload_demand_json=row["admission_demand_json"],
            selected_profile_fingerprint=selected_profile_fingerprint,
            selected_workload_demand_json=selected_workload_demand_json,
        ):
            return _claim_blocked_status(
                "workload_demand_mismatch",
                "Use the matching workload demand before dispatching this request.",
                decision,
            )

    if row["admission_reason"] == "resource_busy":
        return _claim_blocked_status(
            "admission_resource_busy",
            "The saved admission is resource-busy. Re-evaluate admission and submit a new request.",
            decision,
        )
    return {
        "dispatch_state": "waiting",
        "admission_decision": decision,
        "reason_code": None,
        "reason": None,
        "actionable_reason": None,
        "operator_action_required": False,
    }


def _stored_privacy_compliance(
    row: sqlite3.Row,
    adapter_id: str,
) -> dict[str, object]:
    """Decode the required durable privacy evidence for a current job."""
    return _decode_stored_privacy_compliance(
        row["privacy_compliance_json"], adapter_id
    )


def _json(value: object) -> str:
    """Serialize a stored value using the canonical JSON conventions."""
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
