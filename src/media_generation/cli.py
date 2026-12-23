"""Command-line interface for local media generation and inference."""

from __future__ import annotations

import argparse
from collections.abc import Mapping
import getpass
import hashlib
import ipaddress
import json
import sqlite3
import sys
from pathlib import Path
from typing import Sequence

from .admission import (
    AdmissionProfile,
    WorkloadDemand,
    load_admission_profile,
    load_workload_demand,
    parse_workload_demand,
)
from .domain import GenerationRequest, ArtifactSource
from .errors import (
    BackendEvidenceError,
    BackendPreparationError,
    GenerationExecutionError,
    GenerationError,
    IdempotencyConflictError,
    InputValidationError,
    RecordNotFoundError,
    UnknownReferenceError,
    UnsupportedCapabilityError,
    PublicationError,
    PublicationIncompleteError,
    ArtifactIntegrityError,
    ResourceBusyError,
)
from .engine import StableDiffusionCppAdapter
from .comfyui import COMFYUI_BACKEND_KIND, ComfyUIAdapter
from .candidate import (
    CandidateAcquisitionError,
    CandidateOutputError,
    CandidateValidationError,
    LLAMA_CPP_BACKEND_KIND,
    candidate_exit_code,
    inspect_candidate,
    parse_trusted_evidence,
    prepare_candidate,
    verify_candidate,
)
from .service import GenerationService
from .batch_execution import GenerationBatchService
from .screening import (
    ScreeningConfigurationError,
    ScreeningError,
    ScreeningManifest,
    ScreeningManifestError,
    ScreeningRunner,
    render_summary,
)
from .screening_store import ScreeningLedger, ScreeningStoreError
from .inventory import (
    InventoryOptions,
    InventoryOutputError,
    InventoryValidationError,
    collect_inventory,
    write_inventory,
)
from .inference import (
    SCENE_PLANNING_CONTRACT_ID,
    InferenceKind,
    response_contract,
    response_contract_identity_sha256,
)
from .llama_cpp import (
    HardwareCompatibilityEvidence,
    LlamaCppComponent,
    LlamaCppConfiguration,
    LlamaCppRequest,
    ResourceDemandEvidence,
    ResponseStreamVerification,
    RuntimeBuildEvidence,
    RuntimeQualification,
)
from .privacy import (
    LLAMA_CPP_PATCH_SHA256,
    LLAMA_CPP_SCENE_PLANNING_BINARY_SHA256,
    LLAMA_CPP_SCENE_PLANNING_PATCH_SHA256,
    LLAMA_CPP_SCENE_PLANNING_SOURCE_VERSION,
    LLAMA_CPP_SOURCE_VERSION,
)


MAX_INFERENCE_REQUEST_FILE_BYTES = 128 * 1024
_MAX_INFERENCE_JSON_BYTES = 256 * 1024
_MAX_RUNTIME_RESULT_BYTES = 1024 * 1024
_MAX_RUNTIME_STDERR_BYTES = 64 * 1024
_APPROVED_CANDIDATE_ID = (
    "sha256:0a920a21d0faa744916ee0b49f8e1b2aff969c076c326c12e8efd2a4d6f578d6"
)
_APPROVED_ENGINE_VERSION = "master-1171-f93d45b"
_APPROVED_ENGINE_BUILD = "macos-arm64-relwithdebinfo-metal-embedded"
_APPROVED_EXECUTABLE_SHA256 = (
    "694e844f296c00bd867c97d540b7f7fd49009f094d27e232ec9e3e226c267c58"
)
_APPROVED_RECIPE_ID = "qwen-image-edit-2511-recipe"
_WEB_SYSTEM_MEMORY_DEMAND_BYTES = 112 * 1024**3
_WEB_SYSTEM_MEMORY_HEADROOM_BYTES = 8 * 1024**3


class _JsonArgumentParser(argparse.ArgumentParser):
    """Write parser syntax failures using the CLI's structured error format."""

    def error(self, message: str) -> None:
        _write_json(
            {"error": {"code": "argument_error", "message": message}},
            sys.stderr,
        )
        raise SystemExit(2)


def _add_admission_arguments(
    command: argparse.ArgumentParser, *, required: bool = False
) -> None:
    """Add one all-or-none capacity evidence input group."""
    command.add_argument(
        "--inventory-report",
        type=Path,
        required=required,
        help="strict T02 inventory report used to derive the capacity profile",
    )
    command.add_argument(
        "--admission-policy",
        type=Path,
        required=required,
        help="strict operator policy with explicit headroom for every pool",
    )
    command.add_argument(
        "--workload-demand",
        type=Path,
        required=required,
        help="strict versioned memory, context, offload, and residency demand",
    )


def _admission_inputs(
    options: argparse.Namespace,
) -> tuple[AdmissionProfile | None, WorkloadDemand | None]:
    """Load admission inputs only when the operator supplied capacity evidence."""
    values = (
        options.inventory_report,
        options.admission_policy,
        options.workload_demand,
    )
    if not any(values):
        return None, None
    if not all(values):
        raise InputValidationError(
            "--inventory-report, --admission-policy, and --workload-demand "
            "must be provided together"
        )
    return (
        load_admission_profile(options.inventory_report, options.admission_policy),
        load_workload_demand(options.workload_demand),
    )


def _add_batch_admission_arguments(command: argparse.ArgumentParser) -> None:
    """Add the profile and per-slot demand inputs used by batch admission."""
    command.add_argument(
        "--inventory-report",
        type=Path,
        help="strict T02 inventory report used to derive the capacity profile",
    )
    command.add_argument(
        "--admission-policy",
        type=Path,
        help="strict operator policy with explicit headroom for every pool",
    )
    command.add_argument(
        "--workload-demands",
        type=Path,
        help=(
            "versioned JSON mapping each output slot to a strict T04 workload demand"
        ),
    )


def _batch_admission_inputs(
    options: argparse.Namespace,
) -> tuple[AdmissionProfile | None, dict[str, WorkloadDemand] | None]:
    """Load one profile and an exact output-slot demand map, if supplied."""
    values = (
        options.inventory_report,
        options.admission_policy,
        options.workload_demands,
    )
    if not any(values):
        return None, None
    if not all(values):
        raise InputValidationError(
            "--inventory-report, --admission-policy, and --workload-demands "
            "must be provided together"
        )
    profile = load_admission_profile(
        options.inventory_report, options.admission_policy
    )
    demands = _load_batch_workload_demands(options.workload_demands)
    return profile, demands


def _load_batch_workload_demands(path: Path) -> dict[str, WorkloadDemand]:
    """Load a versioned map whose keys are immutable GenerationRequest slots."""
    try:
        payload = json.loads(
            path.read_text(encoding="utf-8"), object_pairs_hook=_unique_object_pairs
        )
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        raise InputValidationError(f"cannot read batch workload demands: {error}") from error
    if not isinstance(payload, dict) or set(payload) != {
        "schema",
        "schema_version",
        "demands",
    }:
        raise InputValidationError("batch workload demands have an invalid shape")
    if payload.get("schema") != "media-generation.batch-workload-demands":
        raise InputValidationError("unsupported batch workload demand schema")
    if type(payload.get("schema_version")) is not int or payload["schema_version"] != 1:
        raise InputValidationError("unsupported batch workload demand schema_version")
    raw_demands = payload.get("demands")
    if not isinstance(raw_demands, dict) or not raw_demands:
        raise InputValidationError("batch workload demands must be a non-empty object")
    parsed: dict[str, WorkloadDemand] = {}
    for output_slot, demand in raw_demands.items():
        if not isinstance(output_slot, str) or not output_slot:
            raise InputValidationError("batch demand keys must be output-slot strings")
        parsed[output_slot] = parse_workload_demand(demand)
    return parsed


def _add_engine_arguments(
    command: argparse.ArgumentParser,
    *,
    required_candidate: bool = False,
    required_trusted_evidence: bool = False,
) -> None:
    """Add the optional declared local engine selection to one command."""
    command.add_argument(
        "--engine-candidate",
        type=Path,
        required=required_candidate,
        help="strict T07 candidate declaration for pinned local inference",
    )
    command.add_argument(
        "--engine-trusted-evidence",
        type=Path,
        required=required_trusted_evidence,
        help="host-owned evidence pins; requires --engine-candidate",
    )
    command.add_argument(
        "--engine-backend",
        choices=("stable-diffusion-cpp", "comfyui"),
        default="stable-diffusion-cpp",
        help="explicit backend invoked by --engine-candidate",
    )


def _engine_adapter(
    options: argparse.Namespace, output_directory: Path
) -> StableDiffusionCppAdapter | ComfyUIAdapter | None:
    """Build the optional engine adapter without falling back on refusal."""
    if options.engine_trusted_evidence is not None and options.engine_candidate is None:
        raise InputValidationError(
            "--engine-trusted-evidence requires --engine-candidate"
        )
    if options.engine_candidate is None:
        if options.engine_backend == "comfyui":
            raise InputValidationError("--engine-backend comfyui requires --engine-candidate")
        return None
    if options.engine_backend == "comfyui":
        return ComfyUIAdapter(
            candidate_path=options.engine_candidate,
            output_directory=output_directory,
            trusted_evidence_path=options.engine_trusted_evidence,
        )
    return StableDiffusionCppAdapter(
        candidate_path=options.engine_candidate,
        output_directory=output_directory,
        trusted_evidence_path=options.engine_trusted_evidence,
    )


def _absolute_path_argument(value: str) -> Path:
    """Parse an absolute path shared by separate inference CLI processes."""
    path = Path(value)
    if not path.is_absolute():
        raise argparse.ArgumentTypeError("must be an absolute path")
    return path


def _add_protected_qualification_arguments(
    command: argparse.ArgumentParser,
) -> None:
    """Require the owner to identify the existing qualification resources."""
    command.add_argument(
        "--protected-qualification-db",
        required=True,
        type=_absolute_path_argument,
        help="existing qualification database path excluded from app storage",
    )
    command.add_argument(
        "--protected-qualification-media-dir",
        required=True,
        type=_absolute_path_argument,
        help="existing qualification media directory excluded from app storage",
    )
    command.add_argument(
        "--protected-qualification-evidence-dir",
        required=True,
        type=_absolute_path_argument,
        help="existing qualification evidence directory excluded from app storage",
    )


def _protected_qualification_paths(options: argparse.Namespace):
    """Build the explicit owner-provided protection set for web storage."""
    from .web import ProtectedQualificationPaths

    return ProtectedQualificationPaths(
        database=options.protected_qualification_db,
        media=options.protected_qualification_media_dir,
        evidence=options.protected_qualification_evidence_dir,
    )


def build_parser() -> argparse.ArgumentParser:
    """Build the documented local-only command surface."""
    parser = _JsonArgumentParser(
        prog="media-generation",
        description="Submit and inspect local image, text, and vision work.",
    )
    commands = parser.add_subparsers(dest="command", required=True)

    web_password = commands.add_parser(
        "web-password",
        help="set or reset the local browser owner password interactively",
    )
    web_password.add_argument("--db", required=True, type=Path)
    _add_protected_qualification_arguments(web_password)

    web = commands.add_parser("web", help="run the loopback local web application")
    web.add_argument("--db", required=True, type=Path)
    web.add_argument("--media-dir", required=True, type=Path)
    web.add_argument("--staging-dir", required=True, type=Path)
    _add_protected_qualification_arguments(web)
    web.add_argument("--host", default="127.0.0.1")
    web.add_argument("--port", type=int, default=8000)
    web.add_argument(
        "--public-origin",
        help="canonical HTTPS origin for an owner-managed trusted reverse proxy",
    )
    web.add_argument(
        "--trusted-proxy-ip",
        action="append",
        default=[],
        help="trusted proxy IP or CIDR; repeat for multiple proxy addresses",
    )
    _add_engine_arguments(
        web, required_candidate=True, required_trusted_evidence=True
    )
    _add_admission_arguments(web, required=True)
    web.add_argument(
        "--character-analysis-runtime-config",
        type=Path,
        help="pinned llama.cpp VISION runtime configuration for character analysis",
    )
    web.add_argument(
        "--character-analysis-runtime-qualification",
        type=Path,
        help="existing VISION qualification evidence used for character analysis",
    )
    web.add_argument(
        "--character-analysis-candidate",
        type=Path,
        help="strict candidate declaration for character-analysis inference",
    )
    web.add_argument(
        "--character-analysis-trusted-evidence",
        type=Path,
        help="host-owned trusted-evidence pins for character-analysis inference",
    )
    web.add_argument(
        "--character-analysis-workload-demands",
        type=Path,
        help="current VISION memory and context demand used for character analysis",
    )
    web.add_argument(
        "--scene-planning-runtime-config",
        type=Path,
        help="TEXT runtime configuration used for scene planning",
    )
    web.add_argument(
        "--scene-planning-runtime-qualification",
        type=Path,
        help="runtime qualification inputs used for scene planning",
    )
    web.add_argument(
        "--scene-planning-candidate",
        type=Path,
        help="strict candidate declaration for scene-planning inference",
    )
    web.add_argument(
        "--scene-planning-trusted-evidence",
        type=Path,
        help="host-owned trusted-evidence pins for scene-planning inference",
    )
    web.add_argument(
        "--scene-planning-workload-demands",
        type=Path,
        help="current TEXT memory and context demand used for scene planning",
    )

    submit = commands.add_parser("submit", help="persist and execute one generation request")
    submit.add_argument("--db", required=True, type=Path, help="SQLite database path")
    submit.add_argument("--output-dir", required=True, type=Path, help="image artifact directory")
    submit.add_argument("--idempotency-key", required=True, help="stable key for this request")
    submit.add_argument(
        "--request-json",
        required=True,
        help="engine-neutral JSON request; use - to read JSON from standard input",
    )
    _add_admission_arguments(submit)
    _add_engine_arguments(submit)

    enqueue = commands.add_parser("enqueue", help="durably admit a generation request")
    enqueue.add_argument("--db", required=True, type=Path)
    enqueue.add_argument("--output-dir", required=True, type=Path)
    enqueue.add_argument("--idempotency-key", required=True)
    enqueue.add_argument("--request-json", required=True)
    enqueue.add_argument(
        "--max-attempts",
        type=int,
        default=None,
        help="total attempts for a new admission; omit to use or preserve policy",
    )
    _add_admission_arguments(enqueue)
    _add_engine_arguments(enqueue)

    worker = commands.add_parser("worker", help="execute compatible queued jobs")
    worker.add_argument("--db", required=True, type=Path)
    worker.add_argument("--output-dir", required=True, type=Path)
    worker.add_argument("--limit", type=int, default=1)
    _add_engine_arguments(worker)

    inference = commands.add_parser(
        "inference", help="queue and supervise local text or vision inference"
    )
    inference_commands = inference.add_subparsers(
        dest="inference_command", required=True
    )

    inference_enqueue = inference_commands.add_parser(
        "enqueue", help="persist one text or vision inference request"
    )
    inference_enqueue.add_argument("--db", required=True, type=Path)
    inference_enqueue.add_argument(
        "--output-dir",
        required=True,
        type=_absolute_path_argument,
        help="absolute working directory shared with the inference worker",
    )
    inference_enqueue.add_argument("--idempotency-key", required=True)
    inference_enqueue.add_argument("--request-file", required=True, type=Path)
    inference_enqueue.add_argument("--deadline-seconds", type=float, default=300.0)
    inference_enqueue.add_argument("--runtime-config", required=True, type=Path)
    inference_enqueue.add_argument(
        "--vision-runtime-config",
        type=Path,
        help="optional runtime configuration selected for vision requests",
    )
    inference_enqueue.add_argument("--runtime-qualification", required=True, type=Path)
    inference_enqueue.add_argument(
        "--candidate",
        type=Path,
        help="candidate declaration used to match calibration evidence",
    )
    inference_enqueue.add_argument(
        "--trusted-evidence",
        type=Path,
        help="trusted candidate evidence used to match calibration evidence",
    )
    inference_enqueue.add_argument(
        "--vision-candidate",
        type=Path,
        help="vision candidate declaration used to match calibration evidence",
    )
    inference_enqueue.add_argument(
        "--vision-trusted-evidence",
        type=Path,
        help="trusted evidence for the vision candidate declaration",
    )
    inference_enqueue.add_argument("--inventory-report", required=True, type=Path)
    inference_enqueue.add_argument("--admission-policy", required=True, type=Path)
    inference_enqueue.add_argument("--workload-demands", required=True, type=Path)

    inference_worker = inference_commands.add_parser(
        "worker", help="run qualified requests using the local llama.cpp CLI"
    )
    inference_worker.add_argument("--db", required=True, type=Path)
    inference_worker.add_argument(
        "--output-dir", required=True, type=_absolute_path_argument
    )
    inference_worker.add_argument("--limit", type=int, default=1)
    inference_worker.add_argument("--runtime-config", required=True, type=Path)
    inference_worker.add_argument(
        "--vision-runtime-config",
        type=Path,
        help="optional runtime configuration selected for vision requests",
    )
    inference_worker.add_argument("--runtime-qualification", required=True, type=Path)
    inference_worker.add_argument("--candidate", required=True, type=Path)
    inference_worker.add_argument("--trusted-evidence", required=True, type=Path)
    inference_worker.add_argument("--vision-candidate", type=Path)
    inference_worker.add_argument("--vision-trusted-evidence", type=Path)
    inference_worker.add_argument("--inventory-report", required=True, type=Path)
    inference_worker.add_argument("--admission-policy", required=True, type=Path)
    inference_worker.add_argument("--workload-demands", required=True, type=Path)

    inference_calibrate = inference_commands.add_parser(
        "calibrate", help="confirm and run one single-use local Metal calibration"
    )
    inference_calibrate.add_argument("--db", required=True, type=Path)
    inference_calibrate.add_argument(
        "--output-dir", required=True, type=_absolute_path_argument
    )
    inference_calibrate.add_argument("--idempotency-key", required=True)
    inference_calibrate.add_argument("--request-file", required=True, type=Path)
    inference_calibrate.add_argument(
        "--deadline-seconds", type=float, default=300.0
    )
    inference_calibrate.add_argument("--runtime-config", required=True, type=Path)
    inference_calibrate.add_argument(
        "--vision-runtime-config",
        type=Path,
        help="optional runtime configuration selected for vision requests",
    )
    inference_calibrate.add_argument(
        "--runtime-qualification", required=True, type=Path
    )
    inference_calibrate.add_argument("--candidate", required=True, type=Path)
    inference_calibrate.add_argument("--trusted-evidence", required=True, type=Path)
    inference_calibrate.add_argument("--vision-candidate", type=Path)
    inference_calibrate.add_argument("--vision-trusted-evidence", type=Path)
    inference_calibrate.add_argument("--inventory-report", required=True, type=Path)
    inference_calibrate.add_argument("--admission-policy", required=True, type=Path)
    inference_calibrate.add_argument("--workload-demands", required=True, type=Path)
    inference_calibrate.add_argument(
        "--confirm",
        help="exact confirmation phrase returned by a prior calibration challenge",
    )

    inference_cancel = inference_commands.add_parser(
        "cancel", help="fence a queued or active inference request"
    )
    inference_cancel.add_argument("--db", required=True, type=Path)
    inference_cancel.add_argument("--job-id", required=True)

    inference_recover = inference_commands.add_parser(
        "recover", help="reconcile interrupted inference execution"
    )
    inference_recover.add_argument("--db", required=True, type=Path)
    inference_recover.add_argument("--output-dir", required=True, type=Path)

    inference_provenance = inference_commands.add_parser(
        "provenance", help="inspect one inference request and its attempts"
    )
    inference_provenance.add_argument("--db", required=True, type=Path)
    inference_provenance.add_argument("--job-id", required=True)

    cancel = commands.add_parser("cancel", help="fence a queued or active job")
    cancel.add_argument("--db", required=True, type=Path)
    cancel.add_argument("--output-dir", type=Path, default=Path.cwd())
    cancel.add_argument("--job-id", required=True)

    retry = commands.add_parser("retry", help="requeue eligible failed work")
    retry.add_argument("--db", required=True, type=Path)
    retry.add_argument("--output-dir", type=Path, default=Path.cwd())
    retry.add_argument("--job-id", required=True)

    recover = commands.add_parser("recover", help="reconcile interrupted execution")
    recover.add_argument("--db", required=True, type=Path)
    recover.add_argument("--output-dir", required=True, type=Path)
    recover.add_argument(
        "--after-host-restart", action="store_true",
        help="release a held Metal attempt after verifying a restart on the same Mac",
    )

    for name, help_text in (
        ("request", "retrieve an immutable request snapshot"),
        ("job", "retrieve durable job state"),
        ("artifact", "retrieve a logical image artifact"),
        ("integrity", "verify authoritative artifact bytes"),
        ("lineage", "inspect ordered artifact parents and children"),
    ):
        command = commands.add_parser(name, help=help_text)
        command.add_argument("--db", required=True, type=Path, help="SQLite database path")
        command.add_argument("--id", required=True, help=f"{name} ID")
        if name == "integrity":
            command.add_argument(
                "--output-dir", required=True, type=Path,
                help=("directory for legacy artifacts without publication records; "
                      "journal-backed artifacts use their recorded publication owner"),
            )

    provenance = commands.add_parser("provenance", help="retrieve request, job, attempt, and artifact")
    provenance.add_argument("--db", required=True, type=Path, help="SQLite database path")
    provenance.add_argument("--job-id", required=True, help="generation job ID")
    execution = commands.add_parser(
        "execution", help="retrieve full validated backend execution records"
    )
    execution.add_argument("--db", required=True, type=Path, help="SQLite database path")
    execution.add_argument("--job-id", required=True, help="generation job ID")
    execution.add_argument(
        "--attempt-id",
        help="attempt ID; defaults to the job's current attempt",
    )
    admission = commands.add_parser(
        "admission", help="inspect a pinned capacity decision and reservation"
    )
    admission.add_argument("--db", required=True, type=Path, help="SQLite database path")
    admission.add_argument("--job-id", required=True, help="generation job ID")
    inventory = commands.add_parser(
        "inventory",
        help="collect read-only host, runtime, and model inventory",
    )
    inventory.add_argument(
        "--output",
        required=True,
        type=Path,
        help="directory for inventory.json and transcript.txt",
    )
    inventory.add_argument(
        "--manifest",
        type=Path,
        help="strict manifest declaring model roots, bundles, and runtime probes",
    )
    inventory.add_argument(
        "--hash-components",
        action="store_true",
        help="compute bounded SHA-256 digests for declared model components",
    )
    inventory.add_argument(
        "--hash-limit-bytes",
        type=int,
        default=16 * 1024 * 1024 * 1024,
        help="maximum bytes hashed per component (default: 16 GiB)",
    )
    inventory.add_argument(
        "--replay",
        type=Path,
        help="synthetic observation replay file for deterministic testing",
    )

    ingest = commands.add_parser("import", help="operator-approved local image ingestion")
    ingest.add_argument("--db", required=True, type=Path)
    ingest.add_argument("--output-dir", required=True, type=Path)
    ingest.add_argument("--approved-root", required=True, type=Path,
                        help="explicitly authorize reads beneath this source directory")
    ingest.add_argument("--source", required=True, help="relative path beneath the approved root")
    ingest.add_argument("--sources-json", default="[]",
                        help="ordered lineage parents: [{artifact_id, role}]")
    reconcile = commands.add_parser("reconcile", help="recover owned publications and inspect integrity")
    reconcile.add_argument("--db", required=True, type=Path)
    reconcile.add_argument("--output-dir", required=True, type=Path)

    batch = commands.add_parser(
        "batch", help="run, resume, or report a durable sequential generation batch"
    )
    batch_commands = batch.add_subparsers(dest="batch_command", required=True)
    batch_run = batch_commands.add_parser("run", help="persist and execute a new batch")
    batch_run.add_argument("--db", required=True, type=Path)
    batch_run.add_argument("--output-dir", required=True, type=Path)
    batch_run.add_argument("--batch-key", required=True)
    batch_run.add_argument(
        "--requests-json",
        required=True,
        help="JSON array of engine-neutral requests; use - to read from standard input",
    )
    batch_run.add_argument("--max-attempts", type=int, default=1)
    _add_batch_admission_arguments(batch_run)
    _add_engine_arguments(batch_run)

    batch_resume = batch_commands.add_parser(
        "resume", help="resume an existing batch with its pinned execution evidence"
    )
    batch_resume.add_argument("--db", required=True, type=Path)
    batch_resume.add_argument("--output-dir", required=True, type=Path)
    batch_resume.add_argument("--batch-id", required=True)
    _add_batch_admission_arguments(batch_resume)
    _add_engine_arguments(batch_resume)

    batch_report = batch_commands.add_parser(
        "report", help="read-only execution, publication, and artifact-integrity report"
    )
    batch_report.add_argument("--db", required=True, type=Path)
    batch_report.add_argument("--batch-id", required=True)

    screen = commands.add_parser(
        "screen", help="run, resume, or report a versioned character-screening benchmark"
    )
    screen_commands = screen.add_subparsers(dest="screen_command", required=True)
    screen_run = screen_commands.add_parser("run", help="freeze and execute a new screening run")
    screen_run.add_argument("--manifest", required=True, type=Path)
    screen_run.add_argument("--data-dir", required=True, type=Path)
    screen_run.add_argument("--service-db", type=Path)
    screen_run.add_argument("--output-dir", type=Path)
    _add_admission_arguments(screen_run)
    _add_engine_arguments(screen_run, required_candidate=True)
    screen_run.add_argument("--max-cases", type=int)

    screen_resume = screen_commands.add_parser(
        "resume", help="reconcile and continue incomplete cases in an existing run"
    )
    screen_resume.add_argument("--run-id", required=True)
    screen_resume.add_argument("--data-dir", required=True, type=Path)
    screen_resume.add_argument("--service-db", type=Path)
    screen_resume.add_argument("--output-dir", type=Path)
    _add_admission_arguments(screen_resume)
    _add_engine_arguments(screen_resume)
    screen_resume.add_argument("--max-cases", type=int)

    screen_report = screen_commands.add_parser(
        "report", help="print a machine-readable report or readable case summary"
    )
    screen_report.add_argument("--run-id", required=True)
    screen_report.add_argument("--data-dir", required=True, type=Path)
    screen_report.add_argument("--service-db", type=Path)
    screen_report.add_argument("--output-dir", type=Path)
    screen_report.add_argument("--format", choices=("json", "summary"), default="json")

    candidate = commands.add_parser(
        "candidate", help="inspect, verify, or prepare an exact declared model candidate"
    )
    candidate_commands = candidate.add_subparsers(dest="candidate_command", required=True)
    for name, help_text in (
        ("inspect", "inspect one strict candidate declaration"),
        ("verify", "repeat offline static verification without writing"),
        ("prepare", "write an offline-ready manifest and acquisition journal"),
    ):
        command = candidate_commands.add_parser(name, help=help_text)
        command.add_argument(
            "--declaration",
            required=True,
            type=Path,
            help="strict T07 candidate declaration JSON",
        )
        command.add_argument(
            "--trusted-evidence",
            type=Path,
            help="separate host-owned pins for candidate evidence documents",
        )
        command.add_argument(
            "--engine-backend",
            choices=("stable-diffusion-cpp", "comfyui", "llama-cpp"),
            default="stable-diffusion-cpp",
            help="engine-specific candidate compatibility rules",
        )
        if name == "prepare":
            command.add_argument(
                "--manifest-output",
                required=True,
                type=Path,
                help="prepared manifest destination outside declared artifact paths",
            )
            command.add_argument(
                "--journal-output",
                type=Path,
                help="durable redacted journal; defaults beside the manifest",
            )
            command.add_argument(
                "--acquire",
                action="store_true",
                help="explicitly permit bounded transfer of missing declared artifacts",
            )
            command.add_argument(
                "--acquisition-config",
                type=Path,
                help="separate transport authorization and credentials file",
            )
    return parser


def main(arguments: Sequence[str] | None = None) -> int:
    """Run one CLI operation and emit a single JSON response."""
    parser = build_parser()
    options = parser.parse_args(arguments)
    try:
        if options.command == "web-password":
            return _run_web_password(options)
        if options.command == "web":
            return _run_web(options)
        if options.command == "inference":
            return _run_inference(options)
        if options.command == "candidate":
            return _run_candidate(options)
        if options.command == "inventory":
            return _run_inventory(options)
        if options.command == "screen":
            return _run_screen(options)
        if options.command == "batch":
            if options.batch_command == "report":
                report = GenerationBatchService.report_database(
                    options.db, options.batch_id
                )
            else:
                if options.batch_command == "run":
                    requests = _parse_batch_requests(options.requests_json)
                else:
                    requests = None
                profile, demands = _batch_admission_inputs(options)
                adapter = _engine_adapter(options, options.output_dir)
                service = GenerationService(
                    options.db,
                    options.output_dir,
                    adapter=adapter,
                    admission_profile=profile,
                )
                batches = GenerationBatchService(service)
                if options.batch_command == "run":
                    assert requests is not None
                    report = batches.submit(
                        options.batch_key,
                        requests,
                        workload_demands=demands,
                        max_attempts=options.max_attempts,
                    )
                else:
                    report = batches.resume(
                        options.batch_id,
                        workload_demands=demands,
                    )
            _write_json(report, sys.stdout)
            return int(report.get("report_state") != "complete")
        if options.command == "submit":
            request = _parse_request(options.request_json)
            profile, demand = _admission_inputs(options)
            adapter = _engine_adapter(options, options.output_dir)
            if adapter is None:
                service = GenerationService(
                    options.db, options.output_dir, admission_profile=profile
                )
            else:
                service = GenerationService(
                    options.db,
                    options.output_dir,
                    adapter=adapter,
                    admission_profile=profile,
                )
            result = service.submit(
                options.idempotency_key, request, workload_demand=demand
            )
            _write_json(result.to_dict(), sys.stdout)
            return 1 if result.attention_required else 0

        if options.command == "enqueue":
            request = _parse_request(options.request_json)
            profile, demand = _admission_inputs(options)
            adapter = _engine_adapter(options, options.output_dir)
            if adapter is None:
                service = GenerationService(
                    options.db, options.output_dir, admission_profile=profile
                )
            else:
                service = GenerationService(
                    options.db,
                    options.output_dir,
                    adapter=adapter,
                    admission_profile=profile,
                )
            result = service.enqueue(
                options.idempotency_key,
                request,
                max_attempts=options.max_attempts,
                workload_demand=demand,
            )
            _write_json(result.to_dict(), sys.stdout)
            return 0

        if options.command == "admission":
            service = GenerationService(options.db, Path.cwd())
            inspection = service.inspect_admission(options.job_id)
            if inspection is None:
                raise RecordNotFoundError(f"job not found: {options.job_id}")
            _write_json(inspection.to_dict(), sys.stdout)
            return 0

        if options.command == "worker":
            adapter = _engine_adapter(options, options.output_dir)
            if adapter is None:
                service = GenerationService(options.db, options.output_dir)
            else:
                service = GenerationService(
                    options.db, options.output_dir, adapter=adapter
                )
            report = service.work(limit=options.limit)
            if report["status"] == "resource_busy":
                return _write_error(
                    "resource_busy", "local generation resource is busy", 1,
                    outcomes=report.get("outcomes", []),
                    resource_state=report.get("resource_state"),
                    resource_reason=report.get("resource_reason"),
                )
            _write_json(report, sys.stdout)
            return 1 if report["status"] == "attention_required" else int(any(
                item["status"] != "succeeded"
                or not item["termination_proven"]
                or item.get("resource_state") == "quarantined"
                for item in report.get("outcomes", [])
            ))

        if options.command == "recover":
            service = GenerationService(options.db, options.output_dir)
            report = service.recover(after_host_restart=True) if options.after_host_restart else service.recover()
            if report["status"] == "resource_busy":
                return _write_error("resource_busy", "local generation resource is busy", 1)
            _write_json(report, sys.stdout)
            return 1 if report["status"] == "attention_required" else 0

        if options.command == "cancel":
            service = GenerationService(options.db, options.output_dir)
            _write_json(service.cancel(options.job_id), sys.stdout)
            return 0

        if options.command == "retry":
            service = GenerationService(options.db, options.output_dir)
            _write_json(service.retry(options.job_id).to_dict(), sys.stdout)
            return 0

        if options.command == "execution":
            service = GenerationService(options.db, Path.cwd())
            _write_json(
                service.get_execution(options.job_id, options.attempt_id),
                sys.stdout,
            )
            return 0

        if options.command in {"import", "reconcile"}:
            service = GenerationService(options.db, options.output_dir)
            if options.command == "reconcile":
                response = service.reconcile()
            else:
                try:
                    parents = json.loads(options.sources_json, object_pairs_hook=_unique_object_pairs)
                except (json.JSONDecodeError, UnicodeError) as error:
                    raise InputValidationError(f"invalid sources JSON: {error}") from error
                if not isinstance(parents, list) or not all(isinstance(item, dict) for item in parents):
                    raise InputValidationError("sources JSON must be an array of artifact_id/role objects")
                try:
                    sources = tuple(ArtifactSource(**item) for item in parents)
                except TypeError as error:
                    raise InputValidationError(f"invalid lineage source: {error}") from error
                response = service.import_image(options.approved_root, options.source, sources=sources).to_dict()
            _write_json(response, sys.stdout)
            if options.command == "reconcile" and response["status"] == "attention_required":
                return 1
            return 0

        inspection_root = options.output_dir if options.command == "integrity" else Path(".")
        service = GenerationService(options.db, inspection_root)
        if options.command == "request":
            response = service.get_request(options.id)
        elif options.command == "job":
            response = service.get_job(options.id).to_dict()
        elif options.command == "artifact":
            response = service.get_artifact(options.id).to_dict()
        elif options.command == "integrity":
            response = service.get_integrity(options.id)
        elif options.command == "lineage":
            response = service.get_lineage(options.id)
        else:
            response = service.get_provenance(options.job_id)
        _write_json(response, sys.stdout)
        return 0
    except InputValidationError as error:
        return _write_error("validation_error", str(error), 2)
    except UnsupportedCapabilityError as error:
        return _write_error("unsupported_capability", str(error), 2)
    except UnknownReferenceError as error:
        return _write_error("unknown_reference", str(error), 2)
    except IdempotencyConflictError as error:
        return _write_error("idempotency_conflict", str(error), 3)
    except BackendPreparationError as error:
        return _write_error(
                "backend_preparation_failed",
                str(error),
                1,
                backend_code=error.code,
        )
    except BackendEvidenceError as error:
        return _write_error("backend_evidence_error", str(error), 1)
    except RecordNotFoundError as error:
        return _write_error("not_found", str(error), 4)
    except ResourceBusyError as error:
        return _write_error("resource_busy", str(error), 1, job_id=error.job_id)
    except GenerationExecutionError as error:
        return _write_error(
            "generation_failed", error.safe_message, 1, job_id=error.job_id
        )
    except PublicationIncompleteError as error:
        return _write_error("publication_incomplete", error.safe_message, 1,
                            job_id=error.job_id, recovery=error.recovery)
    except PublicationError as error:
        return _write_error("publication_incomplete", str(error), 1)
    except ArtifactIntegrityError as error:
        return _write_error("artifact_integrity", str(error), 1)
    except GenerationError as error:
        return _write_error("generation_error", str(error), 1)
    except OSError as error:
        return _write_error("storage_error", str(error), 1)
    except CandidateValidationError as error:
        return _write_error("candidate_validation_error", str(error), 2)
    except CandidateOutputError as error:
        return _write_error("candidate_output_error", str(error), 7)
    except CandidateAcquisitionError as error:
        return _write_error("candidate_acquisition_error", str(error), 8)
    except InventoryValidationError as error:
        return _write_error("admission_validation_error", str(error), 2)
    except (json.JSONDecodeError, UnicodeError, ValueError) as error:
        return _write_error("validation_error", f"invalid request JSON: {error}", 2)


def _run_web_password(options: argparse.Namespace) -> int:
    """Set the owner password without accepting it in process arguments."""
    if not sys.stdin.isatty():
        return _write_error(
            "interactive_required",
            "web-password must run in an interactive terminal",
            2,
        )
    password = getpass.getpass("New owner password: ")
    confirmation = getpass.getpass("Confirm new owner password: ")
    if password != confirmation:
        return _write_error("password_mismatch", "passwords did not match", 2)
    from .store import SQLiteStore
    from .web import prepare_application_database
    from .web_auth import OwnerAuthenticator, validate_owner_password

    try:
        validate_owner_password(password)
    except ValueError as error:
        return _write_error("invalid_password", str(error), 2)

    protected = _protected_qualification_paths(options)
    database = prepare_application_database(
        options.db,
        protected_qualification_paths=protected,
    )
    version = OwnerAuthenticator(SQLiteStore(database)).set_password(password)
    _write_json(
        {"status": "updated", "credential_version": version},
        sys.stdout,
    )
    return 0


def _run_web(options: argparse.Namespace) -> int:
    """Run Uvicorn on loopback with explicitly selected proxy trust."""
    try:
        bind_address = ipaddress.ip_address(options.host)
    except ValueError as error:
        raise InputValidationError("web host must be a loopback IP address") from error
    if not bind_address.is_loopback:
        raise InputValidationError("web host must be a loopback IP address")
    if isinstance(options.port, bool) or not 1 <= options.port <= 65535:
        raise InputValidationError("web port must be between 1 and 65535")
    if options.public_origin and not options.public_origin.lower().startswith("https://"):
        raise InputValidationError("public origin must use HTTPS")
    if options.trusted_proxy_ip and not options.public_origin:
        raise InputValidationError("trusted proxies require an HTTPS public origin")
    trusted_proxies = []
    for value in options.trusted_proxy_ip:
        try:
            network = ipaddress.ip_network(value, strict=False)
        except ValueError as error:
            raise InputValidationError(
                "trusted proxy entries must be IP addresses or CIDRs"
            ) from error
        if network.prefixlen == 0:
            raise InputValidationError("trusted proxy entries must identify a restricted network")
        trusted_proxies.append(str(network))

    if options.public_origin and not trusted_proxies:
        raise InputValidationError(
            "HTTPS proxy mode requires at least one --trusted-proxy-ip"
        )
    if options.public_origin is None:
        host = f"[{options.host}]" if ":" in options.host else options.host
        public_origin = f"http://{host}:{options.port}"
    else:
        public_origin = options.public_origin

    adapter = _engine_adapter(options, options.media_dir)
    profile, workload_demand = _admission_inputs(options)
    _validate_web_runtime_configuration(adapter, profile, workload_demand)
    if not isinstance(adapter, StableDiffusionCppAdapter):
        raise InputValidationError(
            "web requires the qualified stable-diffusion.cpp Metal adapter"
        )
    adapter.verify_candidate_binding()

    analysis_options = (
        options.character_analysis_runtime_config,
        options.character_analysis_runtime_qualification,
        options.character_analysis_candidate,
        options.character_analysis_trusted_evidence,
        options.character_analysis_workload_demands,
    )
    planning_options = (
        options.scene_planning_runtime_config,
        options.scene_planning_runtime_qualification,
        options.scene_planning_candidate,
        options.scene_planning_trusted_evidence,
        options.scene_planning_workload_demands,
    )
    analysis_configured = any(value is not None for value in analysis_options)
    planning_configured = any(value is not None for value in planning_options)
    from .web import WebSettings, create_app, prepare_web_storage_paths

    protected_qualification_paths = _protected_qualification_paths(options)
    prepare_web_storage_paths(
        options.db,
        options.media_dir,
        options.staging_dir,
        protected_qualification_paths=protected_qualification_paths,
    )

    inference_service = None
    if analysis_configured:
        if any(value is None for value in analysis_options):
            raise InputValidationError(
                "character analysis requires runtime, qualification, candidate, trusted evidence, and workload-demand inputs"
            )
    if planning_configured:
        if any(value is None for value in planning_options):
            raise InputValidationError(
                "scene planning requires runtime, qualification, candidate, trusted evidence, and workload-demand inputs"
            )

    if analysis_configured or planning_configured:
        from .inference_service import InferenceService

        from .candidate import parse_trusted_evidence

        configurations_by_kind = {}
        runtime_qualifications_by_kind = {}
        workload_demands_by_kind = {}
        candidate_declarations_by_kind = {}
        candidate_trusted_evidence_by_kind = {}

        if analysis_configured:
            analysis_configuration = _load_llama_cpp_configuration(
                options.character_analysis_runtime_config
            )
            analysis_qualifications = _load_runtime_qualifications(
                options.character_analysis_runtime_qualification
            )
            analysis_demands = _load_inference_workload_demands(
                options.character_analysis_workload_demands
            )
            if InferenceKind.VISION not in analysis_qualifications:
                raise InputValidationError(
                    "character analysis requires the VISION runtime qualification"
                )
            if InferenceKind.VISION not in analysis_demands:
                raise InputValidationError(
                    "character analysis requires the VISION workload demand"
                )
            try:
                analysis_trusted_evidence = parse_trusted_evidence(
                    options.character_analysis_trusted_evidence
                )
            except (
                CandidateValidationError,
                OSError,
                UnicodeError,
                ValueError,
                TypeError,
            ) as error:
                raise InputValidationError(
                    "character analysis trusted evidence is invalid"
                ) from error
            configurations_by_kind[InferenceKind.VISION] = analysis_configuration
            candidate_declarations_by_kind[InferenceKind.VISION] = (
                options.character_analysis_candidate
            )
            candidate_trusted_evidence_by_kind[InferenceKind.VISION] = (
                analysis_trusted_evidence
            )
            if planning_configured:
                runtime_qualifications_by_kind[InferenceKind.VISION] = (
                    analysis_qualifications[InferenceKind.VISION]
                )
                workload_demands_by_kind[InferenceKind.VISION] = (
                    analysis_demands[InferenceKind.VISION]
                )
            else:
                # Keep the existing VISION-only startup inputs unchanged.
                runtime_qualifications_by_kind = analysis_qualifications
                workload_demands_by_kind = analysis_demands

        if planning_configured:
            planning_configuration = _load_llama_cpp_configuration(
                options.scene_planning_runtime_config
            )
            planning_qualifications = _load_runtime_qualifications(
                options.scene_planning_runtime_qualification
            )
            planning_demands = _load_inference_workload_demands(
                options.scene_planning_workload_demands
            )
            if InferenceKind.TEXT not in planning_qualifications:
                raise InputValidationError(
                    "scene planning requires the TEXT runtime qualification"
                )
            if InferenceKind.TEXT not in planning_demands:
                raise InputValidationError(
                    "scene planning requires the TEXT workload demand"
                )
            try:
                planning_trusted_evidence = parse_trusted_evidence(
                    options.scene_planning_trusted_evidence
                )
            except (
                CandidateValidationError,
                OSError,
                UnicodeError,
                ValueError,
                TypeError,
            ) as error:
                raise InputValidationError(
                    "scene-planning trusted evidence is invalid"
                ) from error
            configurations_by_kind[InferenceKind.TEXT] = planning_configuration
            runtime_qualifications_by_kind[InferenceKind.TEXT] = (
                planning_qualifications[InferenceKind.TEXT]
            )
            workload_demands_by_kind[InferenceKind.TEXT] = planning_demands[
                InferenceKind.TEXT
            ]
            candidate_declarations_by_kind[InferenceKind.TEXT] = (
                options.scene_planning_candidate
            )
            candidate_trusted_evidence_by_kind[InferenceKind.TEXT] = (
                planning_trusted_evidence
            )

        # The service restores contract-specific calibration receipts when admitting each kind.
        inference_service = InferenceService(
            database_path=options.db,
            output_directory=options.staging_dir,
            configurations_by_kind=configurations_by_kind,
            runtime_qualification=runtime_qualifications_by_kind,
            admission_profile=profile,
            workload_demand=workload_demands_by_kind,
            candidate_declarations_by_kind=candidate_declarations_by_kind,
            candidate_trusted_evidence_by_kind=candidate_trusted_evidence_by_kind,
        )

    import uvicorn

    app = create_app(
        WebSettings(
            database_path=options.db,
            media_directory=options.media_dir,
            staging_directory=options.staging_dir,
            protected_qualification_paths=protected_qualification_paths,
            public_origin=public_origin,
            trusted_proxy_ips=tuple(trusted_proxies),
        ),
        adapter=adapter,
        admission_profile=profile,
        workload_demand=workload_demand,
        inference_service=inference_service,
    )
    uvicorn.run(
        app,
        host=options.host,
        port=options.port,
        proxy_headers=bool(trusted_proxies),
        forwarded_allow_ips=",".join(trusted_proxies),
        workers=1,
        access_log=True,
    )
    return 0


def _validate_web_runtime_configuration(
    adapter: object,
    profile: AdmissionProfile | None,
    demand: WorkloadDemand | None,
) -> None:
    """Require the selected candidate and admission inputs to match the pinned runtime."""
    configuration = getattr(adapter, "configuration", None)
    engine = configuration.get("engine") if isinstance(configuration, dict) else None
    recipe = configuration.get("recipe") if isinstance(configuration, dict) else None
    if (
        getattr(adapter, "adapter_id", None) != StableDiffusionCppAdapter.adapter_id
        or getattr(adapter, "is_metal", False) is not True
        or not isinstance(configuration, dict)
        or configuration.get("candidate_id") != _APPROVED_CANDIDATE_ID
        or not isinstance(engine, dict)
        or engine.get("version") != _APPROVED_ENGINE_VERSION
        or engine.get("build") != _APPROVED_ENGINE_BUILD
        or engine.get("executable_sha256") != _APPROVED_EXECUTABLE_SHA256
        or not isinstance(recipe, dict)
        or recipe.get("id") != _APPROVED_RECIPE_ID
    ):
        raise InputValidationError(
            "web requires the exact qualified candidate and runtime"
        )
    if profile is None or demand is None:
        raise InputValidationError(
            "web requires the configured admission profile and workload demand"
        )
    if profile.origin != "local_host":
        raise InputValidationError(
            "web requires a local-host admission profile"
        )
    system_pools = [pool for pool in profile.pools if pool.id == "system_ram"]
    if (
        profile.status != "ready"
        or profile.topology != "unified_shared"
        or len(system_pools) != 1
        or system_pools[0].headroom_bytes != _WEB_SYSTEM_MEMORY_HEADROOM_BYTES
        or demand.system_ram_bytes != _WEB_SYSTEM_MEMORY_DEMAND_BYTES
    ):
        raise InputValidationError(
            "web requires a 112 GiB workload demand and 8 GiB system headroom"
        )
    try:
        GenerationService._verify_metal_demand(profile, demand)
    except BackendPreparationError as error:
        raise InputValidationError(
            "web admission inputs do not match the qualified Metal workload"
        ) from error


def _run_inference(options: argparse.Namespace) -> int:
    """Run one local inference queue operation and write its safe report."""
    from .inference_service import InferenceService

    command = options.inference_command
    candidate_path = getattr(options, "candidate", None)
    trusted_evidence_path = getattr(options, "trusted_evidence", None)
    vision_candidate_path = getattr(options, "vision_candidate", None)
    vision_trusted_evidence_path = getattr(options, "vision_trusted_evidence", None)
    if command == "enqueue" and (candidate_path is None) != (trusted_evidence_path is None):
        _write_json(
            {
                "status": "preflight_blocked",
                "reason": "candidate_evidence_inputs_incomplete",
            },
            sys.stdout,
        )
        return 1
    if (vision_candidate_path is None) != (vision_trusted_evidence_path is None):
        _write_json(
            {
                "status": "preflight_blocked",
                "reason": "vision_candidate_evidence_inputs_incomplete",
            },
            sys.stdout,
        )
        return 1
    output_directory = getattr(options, "output_dir", Path.cwd())
    service_arguments: dict[str, object] = {}
    if command in {"enqueue", "worker", "calibrate"}:
        profile = load_admission_profile(
            options.inventory_report, options.admission_policy
        )
        configuration = _load_llama_cpp_configuration(options.runtime_config)
        runtime_qualifications = _load_runtime_qualifications(
            options.runtime_qualification
        )
        service_arguments = {
            "configuration": configuration,
            "runtime_qualification": runtime_qualifications,
            "admission_profile": profile,
            "workload_demand": _load_inference_workload_demands(
                options.workload_demands
            ),
        }

        vision_runtime_path = getattr(options, "vision_runtime_config", None)
        vision_configuration = None
        if vision_runtime_path is not None:
            vision_configuration = _load_llama_cpp_configuration(
                vision_runtime_path
            )
            service_arguments["configurations_by_kind"] = {
                InferenceKind.VISION: vision_configuration
            }

        request = (
            _parse_inference_request_file(options.request_file)
            if command in {"enqueue", "calibrate"}
            else None
        )
        if command == "worker":
            # The service selects configuration for each queued request during preflight.
            selected_kind = None
            selected_configuration = None
        elif request is not None:
            selected_kind = request.kind
            selected_configuration = (
                vision_configuration
                if request.kind is InferenceKind.VISION
                and vision_configuration is not None
                else configuration
            )
        else:
            selected_kind = None
            selected_configuration = None
        selected_qualification = (
            runtime_qualifications.get(selected_kind)
            if selected_kind is not None
            and isinstance(runtime_qualifications, Mapping)
            else None
        )
        selected_candidate = (
            vision_candidate_path
            if selected_kind is InferenceKind.VISION
            and vision_configuration is not None
            else candidate_path
        )
        requires_candidate = command == "calibrate" or (
            selected_configuration is not None
            and getattr(selected_configuration, "metal_device", None) is not None
            and selected_qualification is not None
            and getattr(selected_qualification, "response_stream", None) is None
        )
        if (
            requires_candidate
            and selected_candidate is None
            and selected_kind is not None
            and selected_kind is InferenceKind.VISION
            and vision_configuration is not None
        ):
            reason = (
                "vision_candidate_evidence_inputs_incomplete"
            )
            _write_json(
                {"status": "preflight_blocked", "reason": reason},
                sys.stdout,
            )
            return 1

        if command == "enqueue" and candidate_path is not None:
            try:
                candidate_trusted_evidence = parse_trusted_evidence(
                    trusted_evidence_path
                )
            except (CandidateValidationError, OSError, UnicodeError, ValueError, TypeError):
                _write_json(
                    {
                        "status": "preflight_blocked",
                        "reason": "candidate_trusted_evidence_invalid",
                    },
                    sys.stdout,
                )
                return 1
            service_arguments.update(
                candidate_declaration_path=candidate_path,
                candidate_trusted_evidence=candidate_trusted_evidence,
            )
        elif command in {"worker", "calibrate"}:
            try:
                candidate_trusted_evidence = parse_trusted_evidence(
                    trusted_evidence_path
                )
            except (CandidateValidationError, OSError, UnicodeError, ValueError, TypeError):
                _write_json(
                    {
                        "status": "preflight_blocked",
                        "reason": "candidate_trusted_evidence_invalid",
                    },
                    sys.stdout,
                )
                return 1
            service_arguments.update(
                candidate_declaration_path=candidate_path,
                candidate_trusted_evidence=candidate_trusted_evidence,
            )

        if vision_candidate_path is not None:
            try:
                vision_trusted_evidence = parse_trusted_evidence(
                    vision_trusted_evidence_path
                )
            except (CandidateValidationError, OSError, UnicodeError, ValueError, TypeError):
                _write_json(
                    {
                        "status": "preflight_blocked",
                        "reason": "vision_candidate_trusted_evidence_invalid",
                    },
                    sys.stdout,
                )
                return 1
            service_arguments.update(
                candidate_declarations_by_kind={
                    InferenceKind.VISION: vision_candidate_path
                },
                candidate_trusted_evidence_by_kind={
                    InferenceKind.VISION: vision_trusted_evidence
                },
            )
    service = InferenceService(
        database_path=options.db,
        output_directory=output_directory,
        **service_arguments,
    )

    if command == "enqueue":
        response = service.enqueue(
            options.idempotency_key,
            request,
            deadline_seconds=options.deadline_seconds,
        )
    elif command == "worker":
        response = service.work(limit=options.limit)
    elif command == "calibrate":
        if options.confirm is None:
            response = service.calibration_challenge(
                request,
                idempotency_key=options.idempotency_key,
                deadline_seconds=options.deadline_seconds,
            )
        else:
            response = service.calibrate(
                options.idempotency_key,
                request,
                confirmation=options.confirm,
                deadline_seconds=options.deadline_seconds,
            )
    elif command == "cancel":
        response = service.cancel(options.job_id)
    elif command == "recover":
        response = service.recover()
    else:
        response = service.provenance(options.job_id)

    _write_json(response, sys.stdout)
    status = response.get("status") if isinstance(response, dict) else None
    if command == "worker":
        blocked = response.get("preflight_blocked", [])
        return 0 if status in {"complete", "idle"} and not blocked else 1
    if command == "recover":
        return 0 if status == "complete" else 1
    if command == "enqueue":
        return 0 if status == "queued" else 1
    if command == "calibrate":
        return 0 if status in {"confirmation_required", "calibration_complete"} else 1
    if command in {"cancel", "provenance"} and status == "not_found":
        return 4
    return 0


def _run_inventory(options: argparse.Namespace) -> int:
    """Collect and write one inventory report, preserving status exit codes."""
    try:
        result = collect_inventory(
            InventoryOptions(
                output_directory=options.output,
                manifest_path=options.manifest,
                hash_components=options.hash_components,
                hash_limit_bytes=options.hash_limit_bytes,
                replay_path=options.replay,
            )
        )
        published = write_inventory(result, options.output)
    except InventoryValidationError as error:
        return _write_error("inventory_validation_error", str(error), 2)
    except InventoryOutputError as error:
        return _write_error("inventory_output_error", str(error), 3)
    _write_json({**published.summary, **(published.publication or {})}, sys.stdout)
    return published.exit_code




def _run_screen(options: argparse.Namespace) -> int:
    """Run one headless screening operation against external durable storage."""
    try:
        data_directory = _require_external_path(options.data_dir, "screening data directory")
        ledger = ScreeningLedger(data_directory / "screening.sqlite3")

        if options.screen_command == "run":
            manifest_path = _require_external_path(options.manifest, "screening manifest")
            manifest = ScreeningManifest.from_json(manifest_path)
            service_database = options.service_db or data_directory / "generation.sqlite3"
            output_directory = options.output_dir or data_directory / "artifacts"
            profile, demand = _admission_inputs(options)
            adapter = _engine_adapter(options, output_directory)
            if adapter is None:
                raise ScreeningConfigurationError(
                    "screening runs require an explicitly selected pinned engine candidate"
                )
            identity = _screen_execution_identity(adapter, profile, demand)
            runner = ScreeningRunner(
                data_directory=data_directory,
                service_database=service_database,
                output_directory=output_directory,
                execution_identity=identity,
                service_factory=lambda: GenerationService(
                    service_database,
                    output_directory,
                    adapter=adapter,
                    admission_profile=profile,
                ),
                workload_demand=demand,
            )
            run_id = runner.create_run(manifest)
            sys.stderr.write(f"screening_run_id={run_id}\n")
            sys.stderr.flush()
            report = runner.resume(run_id, max_cases=options.max_cases)
        elif options.screen_command == "resume":
            frozen_run = ledger.get_run(options.run_id)
            frozen_identity = frozen_run["execution_identity"]
            assert isinstance(frozen_identity, dict)
            service_database = options.service_db or Path(
                str(frozen_identity.get("service_database", data_directory / "generation.sqlite3"))
            )
            output_directory = options.output_dir or Path(
                str(frozen_identity.get("output_directory", data_directory / "artifacts"))
            )
            if options.engine_candidate is None:
                if options.engine_trusted_evidence is not None:
                    raise ScreeningConfigurationError(
                        "--engine-trusted-evidence requires --engine-candidate"
                    )
                identity = None
                factory = None
                demand = None
            else:
                profile, demand = _admission_inputs(options)
                adapter = _engine_adapter(options, output_directory)
                assert adapter is not None
                identity = _screen_execution_identity(adapter, profile, demand)
                factory = lambda: GenerationService(
                    service_database,
                    output_directory,
                    adapter=adapter,
                    admission_profile=profile,
                )
            runner = ScreeningRunner(
                data_directory=data_directory,
                service_database=service_database,
                output_directory=output_directory,
                execution_identity=identity,
                service_factory=factory,
                workload_demand=demand,
            )
            report = runner.resume(options.run_id, max_cases=options.max_cases)
        else:
            frozen_run = ledger.get_run(options.run_id)
            frozen_identity = frozen_run["execution_identity"]
            assert isinstance(frozen_identity, dict)
            service_database = options.service_db or Path(
                str(frozen_identity.get("service_database", data_directory / "generation.sqlite3"))
            )
            output_directory = options.output_dir or Path(
                str(frozen_identity.get("output_directory", data_directory / "artifacts"))
            )
            runner = ScreeningRunner(
                data_directory=data_directory,
                service_database=service_database,
                output_directory=output_directory,
                execution_identity=None,
                service_factory=None,
            )
            report = runner.report(options.run_id)

        if options.screen_command == "report" and options.format == "summary":
            sys.stdout.write(render_summary(report))
        else:
            _write_json(report, sys.stdout)
        if options.screen_command == "report":
            return 0
        matrix_execution = report.get("matrix_execution")
        return (
            0
            if isinstance(matrix_execution, dict)
            and matrix_execution.get("execution_success") is True
            else 1
        )
    except ScreeningManifestError as error:
        return _write_error("screening_manifest_error", str(error), 2)
    except (ScreeningError, ScreeningStoreError, ValueError, OSError, sqlite3.Error) as error:
        return _write_error("screening_error", str(error), 2)
    except GenerationError as error:
        return _write_error("screening_execution_error", str(error), 3)


def _screen_execution_identity(
    adapter: object,
    profile: AdmissionProfile | None,
    demand: WorkloadDemand | None,
) -> dict[str, object]:
    """Freeze engine, admission evidence, and candidate identity for one run."""
    return {
        "adapter_id": adapter.adapter_id,
        "adapter_configuration": adapter.configuration,
        "admission_profile": None if profile is None else profile.to_dict(),
        "workload_demand": None if demand is None else demand.to_dict(),
    }


def _require_external_path(path: Path, label: str) -> Path:
    """Reject input paths that would bind private screening state into Git."""
    resolved = path.expanduser().resolve()
    for parent in (resolved, *resolved.parents):
        if (parent / ".git").exists():
            raise ScreeningConfigurationError(f"{label} must be outside Git worktrees")
    return resolved


def _run_candidate(options: argparse.Namespace) -> int:
    """Run one bounded candidate operation and preserve its static status."""
    trusted_evidence = (
        ()
        if options.trusted_evidence is None
        else parse_trusted_evidence(options.trusted_evidence)
    )
    selected_backend_kind = (
        COMFYUI_BACKEND_KIND
        if options.engine_backend == "comfyui"
        else LLAMA_CPP_BACKEND_KIND
        if options.engine_backend == "llama-cpp"
        else None
    )
    if options.candidate_command == "inspect":
        report = inspect_candidate(
            options.declaration,
            trusted_evidence=trusted_evidence,
            selected_backend_kind=selected_backend_kind,
        )
    elif options.candidate_command == "verify":
        report = verify_candidate(
            options.declaration,
            trusted_evidence=trusted_evidence,
            selected_backend_kind=selected_backend_kind,
        )
    else:
        report = prepare_candidate(
            options.declaration,
            manifest_output=options.manifest_output,
            journal_output=options.journal_output,
            acquire=options.acquire,
            acquisition_config=options.acquisition_config,
            trusted_evidence_path=options.trusted_evidence,
            trusted_evidence=trusted_evidence,
            selected_backend_kind=selected_backend_kind,
        )
    _write_json(report, sys.stdout)
    return candidate_exit_code(str(report["status"]))


def _parse_request(source: str) -> GenerationRequest:
    """Parse strict engine-neutral JSON into a validated immutable request."""
    raw = sys.stdin.read() if source == "-" else source
    payload = json.loads(raw, object_pairs_hook=_unique_object_pairs)
    if not isinstance(payload, dict):
        raise InputValidationError("request JSON must contain an object")
    allowed_fields = {
        "prompt",
        "seed",
        "width",
        "height",
        "reference_ids",
        "reference_roles",
        "output_slot",
        "operation",
        "character_binding",
    }
    unknown_fields = sorted(set(payload) - allowed_fields)
    if unknown_fields:
        raise InputValidationError(f"unsupported request fields: {', '.join(unknown_fields)}")
    try:
        return GenerationRequest.from_dict(payload)
    except TypeError as error:
        raise InputValidationError(f"invalid request fields: {error}") from error


def _parse_inference_request_file(source: Path) -> LlamaCppRequest:
    """Read a bounded inference request file without placing its prompt in argv."""
    try:
        with source.open("rb") as stream:
            raw = stream.read(MAX_INFERENCE_REQUEST_FILE_BYTES + 1)
    except OSError as error:
        raise InputValidationError("cannot read inference request file") from error
    if len(raw) > MAX_INFERENCE_REQUEST_FILE_BYTES:
        raise InputValidationError("inference request file exceeds the size limit")
    try:
        payload = json.loads(
            raw.decode("utf-8"), object_pairs_hook=_unique_object_pairs
        )
    except (json.JSONDecodeError, UnicodeError) as error:
        raise InputValidationError("invalid inference request JSON") from error
    if not isinstance(payload, dict) or set(payload) - {
        "kind", "prompt", "image_path", "contract_id"
    }:
        raise InputValidationError(
            "inference request contains unsupported fields"
        )
    try:
        kind = InferenceKind(payload.get("kind"))
    except (TypeError, ValueError) as error:
        raise InputValidationError("inference request kind must be text or vision") from error
    prompt = payload.get("prompt")
    image_value = payload.get("image_path")
    contract_id = payload.get("contract_id")
    if not isinstance(prompt, str):
        raise InputValidationError("inference request prompt must be text")
    if image_value is not None and not isinstance(image_value, str):
        raise InputValidationError("inference request image_path must be a string")
    image_path = None if image_value is None else Path(image_value).expanduser()
    if image_path is not None and not image_path.is_absolute():
        image_path = source.expanduser().resolve().parent / image_path
    try:
        return LlamaCppRequest(
            kind=kind,
            prompt=prompt,
            image_path=image_path,
            contract_id=contract_id,
        )
    except (TypeError, ValueError) as error:
        raise InputValidationError(f"invalid inference request: {error}") from error


def _load_llama_cpp_configuration(source: Path) -> LlamaCppConfiguration:
    """Load the exact local runtime and component paths from one JSON file."""
    payload = _load_inference_json_object(source, "runtime configuration")
    required = {"executable_path", "model_component", "projector_component"}
    optional = {
        "token_counter_executable_path",
        "max_tokens",
        "hardware_fingerprint_sha256",
        "metal_device",
        "context_tokens",
        "image_min_tokens",
        "image_max_tokens",
        "coordinate_convention",
    }
    if not required <= set(payload) or set(payload) - required - optional:
        raise InputValidationError("runtime configuration has an invalid shape")
    base = source.expanduser().resolve().parent
    try:
        return LlamaCppConfiguration(
            executable_path=_relative_path(payload["executable_path"], base),
            model_component=_parse_llama_cpp_component(
                payload["model_component"], base, "model_component"
            ),
            projector_component=_parse_llama_cpp_component(
                payload["projector_component"], base, "projector_component"
            ),
            **(
                {
                    "token_counter_executable_path": _relative_path(
                        payload["token_counter_executable_path"], base
                    )
                }
                if "token_counter_executable_path" in payload
                else {}
            ),
            **{
                name: payload[name]
                for name in optional
                if name in payload and name != "token_counter_executable_path"
            },
        )
    except (TypeError, ValueError) as error:
        raise InputValidationError(f"invalid runtime configuration: {error}") from error


def _load_runtime_evidence_document(
    source: object,
    base: Path,
    expected_sha256: object,
    label: str,
) -> dict[str, object]:
    """Read one bounded evidence file and check its declared byte digest."""
    if not isinstance(source, str) or not source:
        raise InputValidationError(f"{label} evidence path is invalid")
    try:
        path = _relative_path(source, base)
        with path.open("rb") as stream:
            raw = stream.read(_MAX_INFERENCE_JSON_BYTES + 1)
    except (OSError, TypeError, ValueError) as error:
        raise InputValidationError(f"cannot read {label} evidence") from error
    if len(raw) > _MAX_INFERENCE_JSON_BYTES:
        raise InputValidationError(f"{label} evidence exceeds the size limit")
    if (
        not isinstance(expected_sha256, str)
        or hashlib.sha256(raw).hexdigest() != expected_sha256
    ):
        raise InputValidationError(f"{label} evidence bytes do not match declared digest")
    try:
        payload = json.loads(
            raw.decode("utf-8"), object_pairs_hook=_unique_object_pairs
        )
    except (json.JSONDecodeError, UnicodeError, ValueError) as error:
        raise InputValidationError(f"invalid {label} evidence JSON") from error
    if not isinstance(payload, dict):
        raise InputValidationError(f"{label} evidence must be a JSON object")
    return payload


def _runtime_capture_digest(
    source: object, base: Path, *, max_bytes: int, label: str
) -> tuple[str, int]:
    """Hash one retained native capture without loading it all into memory."""
    if not isinstance(source, str) or not source:
        raise InputValidationError(f"{label} path is invalid")
    try:
        path = _relative_path(source, base)
        digest = hashlib.sha256()
        byte_count = 0
        with path.open("rb") as stream:
            while chunk := stream.read(65536):
                byte_count += len(chunk)
                if byte_count > max_bytes:
                    raise InputValidationError(f"{label} exceeds the size limit")
                digest.update(chunk)
    except InputValidationError:
        raise
    except (OSError, TypeError, ValueError) as error:
        raise InputValidationError(f"cannot read {label}") from error
    return digest.hexdigest(), byte_count


def _require_runtime_evidence_schema(
    payload: dict[str, object], schema: str, label: str, *, version: int = 1
) -> None:
    if payload.get("synthetic") is True or payload.get("collection_mode") in {
        "synthetic",
        "replay",
    }:
        raise InputValidationError(f"{label} evidence cannot be synthetic")
    if (
        payload.get("schema") != schema
        or type(payload.get("schema_version")) is not int
        or payload.get("schema_version") != version
    ):
        raise InputValidationError(f"{label} evidence schema does not match")


def _require_runtime_evidence_fields(
    payload: dict[str, object], expected: dict[str, object], label: str
) -> None:
    if any(payload.get(name) != value for name, value in expected.items()):
        raise InputValidationError(f"{label} evidence does not match runtime qualification")


def _verify_runtime_qualification_evidence(
    kind: InferenceKind,
    base: Path,
    build: dict[str, object],
    stream: dict[str, object] | None,
    hardware: dict[str, object] | None,
    resources: dict[str, object] | None,
    contract_id: str | None,
) -> None:
    """Match private build, run, hardware, and resource receipts to one workload."""
    deferred = stream is None and hardware is None and resources is None
    if deferred:
        references = (("build", build, "evidence_path", "evidence_sha256"),)
    else:
        if stream is None or hardware is None or resources is None:
            raise InputValidationError(
                "runtime execution evidence must be complete or deferred"
            )
        references = (
            ("build", build, "evidence_path", "evidence_sha256"),
            ("response stream", stream, "evidence_path", "evidence_sha256"),
            ("native run", stream, "run_evidence_path", "run_evidence_sha256"),
            ("hardware", hardware, "evidence_path", "evidence_sha256"),
            ("resource", resources, "evidence_path", "evidence_sha256"),
        )
    schemas = {
        "build": ("media-generation.t14-llama-cpp-build-evidence", 1),
        "response stream": ("media-generation.t14-response-stream-evidence", 1),
        "native run": ("media-generation.t14-native-stream-evidence", 2),
        "hardware": (
            "media-generation.t14-hardware-compatibility-evidence",
            1,
        ),
        "resource": ("media-generation.t14-resource-demand-evidence", 2),
    }
    documents: dict[str, dict[str, object]] = {}
    for label, record, path_key, digest_key in references:
        document = _load_runtime_evidence_document(
            record.get(path_key),
            base,
            record.get(digest_key),
            f"{kind.value} {label}",
        )
        schema, version = schemas[label]
        _require_runtime_evidence_schema(
            document, schema, label, version=version
        )
        documents[label] = document
    build_doc = documents["build"]
    stream_doc = documents.get("response stream", {})
    run_doc = documents.get("native run", {})
    hardware_doc = documents.get("hardware", {})
    resource_doc = documents.get("resource", {})
    if hardware is not None and hardware_doc.get("metal_device") != hardware.get("metal_device"):
        raise InputValidationError(
            "Metal device evidence does not match runtime qualification"
        )

    source_commit = LLAMA_CPP_SOURCE_VERSION.split("+", 1)[0]
    build_source = build_doc.get("source")
    build_patch = build_doc.get("patch")
    build_executable = build_doc.get("executable")
    build_result = build_doc.get("build")
    if not all(isinstance(value, dict) for value in (build_source, build_patch, build_executable, build_result)):
        raise InputValidationError("build evidence does not match runtime qualification")
    patch_sha256 = build_patch.get("sha256")
    planning_profile = (
        kind is InferenceKind.TEXT
        and build.get("source_version") == LLAMA_CPP_SCENE_PLANNING_SOURCE_VERSION
    )
    if planning_profile:
        if patch_sha256 != LLAMA_CPP_SCENE_PLANNING_PATCH_SHA256:
            raise InputValidationError(
                "build evidence does not match pinned scene-planning patch"
            )
        if contract_id not in {None, SCENE_PLANNING_CONTRACT_ID} or (
            not deferred and contract_id != SCENE_PLANNING_CONTRACT_ID
        ):
            raise InputValidationError(
                "scene-planning runtime evidence is bound to another contract"
            )
        expected_source_version = LLAMA_CPP_SCENE_PLANNING_SOURCE_VERSION
    else:
        if patch_sha256 != LLAMA_CPP_PATCH_SHA256:
            raise InputValidationError("build evidence does not match pinned patch")
        if contract_id == SCENE_PLANNING_CONTRACT_ID:
            raise InputValidationError(
                "scene-planning evidence requires its pinned runtime profile"
            )
        expected_source_version = LLAMA_CPP_SOURCE_VERSION
    if (
        not isinstance(patch_sha256, str)
        or len(patch_sha256) != 64
        or any(character not in "0123456789abcdef" for character in patch_sha256)
    ):
        raise InputValidationError("build evidence does not match runtime qualification")
        raise InputValidationError("build evidence does not match pinned patch")
    try:
        evidence_executable = Path(build_executable["path"]).expanduser().resolve(
            strict=True
        )
        qualified_executable = _relative_path(
            build["executable_path"], base
        ).resolve(strict=True)
    except (KeyError, OSError, TypeError, ValueError) as error:
        raise InputValidationError(
            "build evidence does not match runtime qualification"
        ) from error
    try:
        with evidence_executable.open("rb") as executable_stream:
            actual_executable_sha256 = hashlib.file_digest(
                executable_stream, "sha256"
            ).hexdigest()
    except OSError as error:
        raise InputValidationError(
            "qualified runtime executable is unavailable"
        ) from error
    if actual_executable_sha256 != build.get("binary_sha256"):
        raise InputValidationError(
            "runtime executable bytes do not match runtime qualification"
        )
    if planning_profile and actual_executable_sha256 != LLAMA_CPP_SCENE_PLANNING_BINARY_SHA256:
        raise InputValidationError(
            "scene-planning executable does not match its pinned runner"
        )
    if stream is not None and stream.get("executable_sha256") != build.get("binary_sha256"):
        raise InputValidationError(
            "response stream executable does not match build evidence"
        )
    build_id = build.get("build_id")
    if (
        build.get("source_version") != expected_source_version
        or build_source.get("commit") != source_commit
        or build_executable.get("sha256") != build.get("binary_sha256")
        or evidence_executable != qualified_executable
        or build.get("binary_sha256") != build_executable.get("sha256")
        or type(build_result.get("exit_code")) is not int
        or build_result.get("exit_code") != 0
        or not isinstance(build_id, str)
        or source_commit not in build_id
        or patch_sha256[:12] not in build_id
    ):
        raise InputValidationError("build evidence does not match runtime qualification")
    metal_enabled = build.get("metal_enabled")
    if metal_enabled is not None and (
        type(metal_enabled) is not bool
        or build_result.get("metal_enabled") is not metal_enabled
    ):
        raise InputValidationError(
            "Metal build evidence does not match runtime qualification"
        )

    if deferred:
        return

    assert stream is not None and hardware is not None and resources is not None
    identity = {
        "executable_sha256": stream.get("executable_sha256"),
        "model_sha256": stream.get("model_sha256"),
        "projector_sha256": stream.get("projector_sha256"),
        "hardware_fingerprint_sha256": hardware.get(
            "hardware_fingerprint_sha256"
        ),
    }
    _require_runtime_evidence_fields(
        hardware_doc, {**identity, "assessment": "compatible"}, "hardware"
    )
    if (
        any(hardware.get(name) != value for name, value in identity.items())
        or hardware.get("assessment") != "compatible"
        or hardware_doc.get("observed_gpu_activity") is not True
        or not all(
            isinstance(hardware_doc.get(name), str) and hardware_doc.get(name)
            for name in ("gpu", "gpu_target", "layers_offloaded")
        )
    ):
        raise InputValidationError("hardware evidence does not match runtime qualification")

    try:
        response_schema_sha256 = response_contract(kind, contract_id)["schema_sha256"]
        contract_identity_sha256 = response_contract_identity_sha256(
            kind, contract_id
        )
    except (TypeError, ValueError) as error:
        raise InputValidationError(
            "response stream contract identity is invalid"
        ) from error
    if (
        stream.get("inference_kind") != kind.value
        or stream.get("contract_id") != contract_id
        or stream.get("schema_sha256") != response_schema_sha256
        or stream_doc.get("kind") != kind.value
        or stream_doc.get("schema_sha256") != response_schema_sha256
        or (
            contract_id is not None
            and (
                stream_doc.get("contract_id") != contract_id
                or stream.get("response_contract_identity_sha256")
                != contract_identity_sha256
                or stream_doc.get("response_contract_identity_sha256")
                != contract_identity_sha256
            )
        )
        or stream_doc.get("stdout_complete") is not True
        or stream_doc.get("response_category") != "valid_output"
    ):
        raise InputValidationError("response stream evidence does not match workload")

    run_identity = {
        **identity,
        "runtime_source_commit": source_commit,
        "runtime_patch_sha256": patch_sha256,
    }
    _require_runtime_evidence_fields(run_doc, run_identity, "native run")
    attempts = run_doc.get("attempts")
    attempt = attempts.get(kind.value) if isinstance(attempts, dict) else None
    expected_bounds = {
        "max_tokens": resources.get("max_tokens"),
        "context_tokens": resources.get("context_tokens"),
        "max_image_pixels": resources.get("max_image_pixels"),
    }
    if not isinstance(attempt, dict):
        raise InputValidationError("native run evidence does not match workload bounds")
    _require_runtime_evidence_fields(
        attempt,
        {
            **expected_bounds,
            "exit_code": 0,
            "process_group_terminated": True,
            "response_category": "valid_output",
            "result_sha256": stream_doc.get("result_sha256"),
            "schema_sha256": response_schema_sha256,
            "stdout_complete": True,
            "stdout_sha256": stream_doc.get("stdout_sha256"),
            "stderr_sha256": stream_doc.get("stderr_sha256"),
        },
        "native run",
    )
    result_digest, _ = _runtime_capture_digest(
        attempt.get("result_path"),
        base,
        max_bytes=_MAX_RUNTIME_RESULT_BYTES,
        label="native run result",
    )
    if result_digest != attempt.get("result_sha256"):
        raise InputValidationError("native result bytes do not match run evidence")
    for name, max_bytes in (
        ("stdout", _MAX_RUNTIME_RESULT_BYTES),
        ("stderr", _MAX_RUNTIME_STDERR_BYTES),
    ):
        capture_digest, capture_bytes = _runtime_capture_digest(
            attempt.get(f"{name}_path"),
            base,
            max_bytes=max_bytes,
            label=f"native {name} capture",
        )
        if (
            capture_digest != attempt.get(f"{name}_sha256")
            or capture_bytes != attempt.get(f"{name}_bytes")
        ):
            raise InputValidationError(
                f"native {name} capture bytes do not match run evidence"
            )
    if (
        not isinstance(attempt.get("stdout_bytes"), int)
        or isinstance(attempt.get("stdout_bytes"), bool)
        or attempt["stdout_bytes"] <= 0
        or not isinstance(attempt.get("stderr_bytes"), int)
        or isinstance(attempt.get("stderr_bytes"), bool)
        or attempt["stderr_bytes"] < 0
        or attempt.get("stderr_classification") != "utf8"
    ):
        raise InputValidationError("native run evidence has invalid captured streams")
    if (
        stream.get("stdout_contract") != "single-json-document"
        or stream.get("stderr_contract") != "diagnostics-only"
    ):
        raise InputValidationError("response stream contract is invalid")

    _require_runtime_evidence_fields(
        resource_doc,
        {
            **identity,
            "kind": kind.value,
            "execution_bounds": expected_bounds,
            "measured_peak_bytes": resources.get("measured_peak_bytes"),
            "available_memory_bytes": resources.get("available_memory_bytes"),
            "result_sha256": stream_doc.get("result_sha256"),
            "method": "max of shared-system MemAvailable drop, GTT delta, and visible VRAM delta; counters are not added",
            "stop_reason": None,
        },
        "resource",
    )
    sample_count = resource_doc.get("sample_count")
    if isinstance(sample_count, bool) or not isinstance(sample_count, int) or sample_count <= 0:
        raise InputValidationError("resource evidence has no valid sample count")
    peaks = (
        resource_doc.get("peak_available_drop_bytes"),
        resource_doc.get("peak_gtt_delta_bytes"),
        resource_doc.get("peak_vram_delta_bytes"),
    )
    if (
        any(
            isinstance(value, bool) or not isinstance(value, int) or value < 0
            for value in peaks
        )
        or resources.get("measured_peak_bytes") != max(peaks)
        or resource_doc.get("gpu_activity_observed") is not True
    ):
        raise InputValidationError("resource measurement is inconsistent")


def _load_runtime_qualifications(
    source: Path,
) -> dict[InferenceKind, RuntimeQualification]:
    """Load kind-specific build, stream, hardware, and resource evidence."""
    payload = _load_inference_json_object(source, "runtime qualification")
    if not payload or set(payload) - {kind.value for kind in InferenceKind}:
        raise InputValidationError("runtime qualification keys must be text or vision")
    base = source.expanduser().resolve().parent
    qualifications: dict[InferenceKind, RuntimeQualification] = {}
    for name, raw in payload.items():
        kind = InferenceKind(name)
        record = _require_inference_object(
            raw,
            {"build", "response_stream", "hardware", "resources"},
            label=f"{name} qualification",
        )
        build_keys = {
            "executable_path", "source_version", "binary_sha256", "build_id",
            "evidence_path", "evidence_sha256",
        }
        if isinstance(record["build"], dict) and "metal_enabled" in record["build"]:
            build_keys.add("metal_enabled")
        build_raw = _require_inference_object(
            record["build"], build_keys, label=f"{name} build evidence"
        )
        stream_keys = {
            "executable_sha256", "source_version", "model_sha256",
            "projector_sha256", "inference_kind", "schema_sha256",
            "stdout_contract", "stderr_contract", "evidence_path",
            "run_evidence_path", "run_evidence_sha256", "evidence_sha256",
        }
        if (
            isinstance(record["response_stream"], dict)
            and "contract_id" in record["response_stream"]
        ):
            stream_keys.add("contract_id")
            stream_keys.add("response_contract_identity_sha256")
        stream_raw = (
            None
            if record["response_stream"] is None
            else _require_inference_object(
                record["response_stream"],
                stream_keys,
                label=f"{name} response-stream evidence",
            )
        )
        hardware_keys = {
            "executable_sha256", "model_sha256", "projector_sha256",
            "hardware_fingerprint_sha256", "assessment", "evidence_path",
            "evidence_sha256",
        }
        if isinstance(record["hardware"], dict) and "metal_device" in record["hardware"]:
            hardware_keys.add("metal_device")
        hardware_raw = (
            None
            if record["hardware"] is None
            else _require_inference_object(
                record["hardware"], hardware_keys, label=f"{name} hardware evidence"
            )
        )
        resources_raw = (
            None
            if record["resources"] is None
            else _require_inference_object(
                record["resources"],
                {
                    "executable_sha256", "model_sha256", "projector_sha256",
                    "hardware_fingerprint_sha256", "max_tokens", "measured_peak_bytes",
                    "available_memory_bytes", "context_tokens", "max_image_pixels",
                    "evidence_path", "evidence_sha256",
                },
                label=f"{name} resource evidence",
            )
        )
        contract_id = None if stream_raw is None else stream_raw.get("contract_id")
        if contract_id is not None and not isinstance(contract_id, str):
            raise InputValidationError("response stream contract identity is invalid")
        _verify_runtime_qualification_evidence(
            kind,
            base,
            build_raw,
            stream_raw,
            hardware_raw,
            resources_raw,
            contract_id,
        )
        try:
            build_values = {
                key: value
                for key, value in build_raw.items()
                if key not in {"executable_path", "evidence_path"}
            }
            stream_values = None
            if stream_raw is not None:
                stream_kind = InferenceKind(stream_raw["inference_kind"])
                if stream_kind is not kind:
                    raise ValueError("response stream kind does not match its key")
                stream_values = {
                    key: value
                    for key, value in stream_raw.items()
                    if key not in {
                        "evidence_path",
                        "run_evidence_path",
                        "run_evidence_sha256",
                    }
                }
                stream_values["inference_kind"] = stream_kind
            hardware_values = (
                None
                if hardware_raw is None
                else {key: value for key, value in hardware_raw.items() if key != "evidence_path"}
            )
            resource_values = (
                None
                if resources_raw is None
                else {key: value for key, value in resources_raw.items() if key != "evidence_path"}
            )
            qualifications[kind] = RuntimeQualification(
                build=RuntimeBuildEvidence(
                    executable_path=_relative_path(
                        build_raw["executable_path"], base
                    ),
                    **build_values,
                ),
                response_stream=(
                    None if stream_values is None
                    else ResponseStreamVerification(**stream_values)
                ),
                hardware=(
                    None if hardware_values is None
                    else HardwareCompatibilityEvidence(**hardware_values)
                ),
                resources=(
                    None if resource_values is None
                    else ResourceDemandEvidence(**resource_values)
                ),
            )
        except (TypeError, ValueError) as error:
            raise InputValidationError(
                f"invalid {name} runtime qualification: {error}"
            ) from error
    return qualifications


def _load_inference_json_object(source: Path, label: str) -> dict[str, object]:
    try:
        with source.open("rb") as stream:
            raw = stream.read(_MAX_INFERENCE_JSON_BYTES + 1)
    except OSError as error:
        raise InputValidationError(f"cannot read {label}") from error
    if len(raw) > _MAX_INFERENCE_JSON_BYTES:
        raise InputValidationError(f"{label} exceeds the size limit")
    try:
        payload = json.loads(raw.decode("utf-8"), object_pairs_hook=_unique_object_pairs)
    except (json.JSONDecodeError, UnicodeError, ValueError) as error:
        raise InputValidationError(f"invalid {label} JSON") from error
    if not isinstance(payload, dict):
        raise InputValidationError(f"{label} must be a JSON object")
    return payload


def _load_inference_workload_demands(
    source: Path,
) -> dict[InferenceKind, WorkloadDemand]:
    """Load a strict map of independent text and vision resource demands."""
    payload = _load_inference_json_object(source, "workload demands")
    if not payload or set(payload) - {kind.value for kind in InferenceKind}:
        raise InputValidationError("workload demand keys must be text or vision")
    demands: dict[InferenceKind, WorkloadDemand] = {}
    for name, value in payload.items():
        try:
            demand = parse_workload_demand(value)
        except (TypeError, ValueError, InventoryValidationError) as error:
            raise InputValidationError(f"invalid {name} workload demand") from error
        if demand.kind != name:
            raise InputValidationError(f"{name} workload demand has a mismatched kind")
        demands[InferenceKind(name)] = demand
    return demands


def _require_inference_object(
    value: object, keys: set[str], *, label: str
) -> dict[str, object]:
    if not isinstance(value, dict) or set(value) != keys:
        raise InputValidationError(f"{label} has an invalid shape")
    return value


def _relative_path(value: object, base: Path) -> Path:
    if not isinstance(value, str) or not value:
        raise ValueError("file path must be a non-empty string")
    path = Path(value).expanduser()
    return path if path.is_absolute() else base / path


def _parse_llama_cpp_component(
    value: object, base: Path, label: str
) -> LlamaCppComponent:
    component = _require_inference_object(
        value, {"role", "path", "sha256"}, label=label
    )
    return LlamaCppComponent(
        role=component["role"],
        path=_relative_path(component["path"], base),
        sha256=component["sha256"],
    )


def _parse_batch_requests(source: str) -> tuple[GenerationRequest, ...]:
    """Parse a strict JSON array and validate each engine-neutral request."""
    raw = sys.stdin.read() if source == "-" else source
    try:
        payload = json.loads(raw, object_pairs_hook=_unique_object_pairs)
    except (json.JSONDecodeError, UnicodeError) as error:
        raise InputValidationError(f"invalid batch requests JSON: {error}") from error
    if not isinstance(payload, list) or not payload:
        raise InputValidationError("batch requests JSON must be a non-empty array")
    requests: list[GenerationRequest] = []
    for item in payload:
        if not isinstance(item, dict):
            raise InputValidationError("each batch request must be a JSON object")
        requests.append(_parse_request(json.dumps(item, ensure_ascii=False)))
    return tuple(requests)


def _unique_object_pairs(pairs: list[tuple[str, object]]) -> dict[str, object]:
    """Reject repeated JSON keys so request intent cannot be ambiguous."""
    result: dict[str, object] = {}
    for key, value in pairs:
        if key in result:
            raise InputValidationError(f"duplicate JSON field: {key}")
        result[key] = value
    return result


def _write_json(value: object, output: object) -> None:
    """Write one deterministic JSON object followed by a newline."""
    output.write(json.dumps(value, ensure_ascii=True, sort_keys=True) + "\n")


def _write_error(code: str, message: str, exit_code: int, **details: object) -> int:
    """Write a machine-readable failure to stderr without a success-shaped response."""
    _write_json({"error": {"code": code, "message": message, **details}}, sys.stderr)
    return exit_code
