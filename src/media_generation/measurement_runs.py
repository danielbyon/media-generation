"""Versioned plans and crash-safe sidecars for repeated measurements."""

from __future__ import annotations

import hashlib
import json
import os
import random
import re
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Mapping

from .domain import GenerationRequest


MEASUREMENT_PLAN_SCHEMA = "media-generation.measurement-plan"
MEASUREMENT_RUN_SCHEMA = "media-generation.measurement-run"
MEASUREMENT_SAMPLE_SCHEMA = "media-generation.measurement-sample"
MEASUREMENT_SCHEMA_VERSION = 1
MAX_ATTEMPT_BUDGET_SECONDS = 30 * 60
MAX_RUN_BUDGET_SECONDS = 36 * 60 * 60
MAX_ARTIFACT_BYTES = 1024 * 1024 * 1024
PILOT_PROFILE_COUNT = 4
_MAX_PLAN_BYTES = 2 * 1024 * 1024
_IDENTIFIER = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,63}\Z")


class MeasurementError(ValueError):
    """A measurement plan or its durable records are invalid."""


@dataclass(frozen=True, slots=True)
class ResolutionProfile:
    """A named output size used to compare generation trade-offs."""

    profile_id: str
    width: int
    height: int


@dataclass(frozen=True, slots=True)
class MeasurementWorkload:
    """One fixed generation request and its per-profile admission demands."""

    workload_id: str
    request: GenerationRequest
    demands: Mapping[str, Mapping[str, object]]


@dataclass(frozen=True, slots=True)
class MeasurementSample:
    """One scheduled smoke or measured generation request."""

    sample_id: str
    sample_type: str
    block_number: int | None
    workload_id: str
    profile_id: str
    request: GenerationRequest
    workload_demand: Mapping[str, object]


@dataclass(frozen=True, slots=True)
class MeasurementPlan:
    """Validated inputs and a reproducible randomized sample schedule."""

    run_id: str
    schedule_seed: int
    repetitions: int
    smoke_workload_id: str
    attempt_budget_seconds: int
    pilot_sample_limit_seconds: int
    run_budget_seconds: int
    artifact_limit_bytes: int
    profiles: tuple[ResolutionProfile, ...]
    workloads: tuple[MeasurementWorkload, ...]
    samples: tuple[MeasurementSample, ...]

    @classmethod
    def from_file(cls, path: Path) -> MeasurementPlan:
        """Read one bounded JSON plan and reject duplicate object keys."""
        try:
            content = Path(path).expanduser().read_bytes()
        except OSError as error:
            raise MeasurementError(f"cannot read measurement plan: {error}") from error
        if len(content) > _MAX_PLAN_BYTES:
            raise MeasurementError("measurement plan exceeds the 2 MiB limit")
        try:
            document = json.loads(
                content.decode("utf-8"), object_pairs_hook=_unique_object_pairs
            )
        except (UnicodeError, json.JSONDecodeError, MeasurementError) as error:
            raise MeasurementError(f"measurement plan is not valid JSON: {error}") from error
        if not isinstance(document, Mapping):
            raise MeasurementError("measurement plan must be a JSON object")
        return cls.from_mapping(document)

    @classmethod
    def from_mapping(cls, document: Mapping[str, object]) -> MeasurementPlan:
        """Validate a plan, then freeze its sample order before execution."""
        expected_keys = {
            "schema",
            "schema_version",
            "run_id",
            "schedule_seed",
            "repetitions",
            "smoke_workload_id",
            "attempt_budget_seconds",
            "pilot_sample_limit_seconds",
            "run_budget_seconds",
            "artifact_limit_bytes",
            "profiles",
            "workloads",
        }
        if set(document) != expected_keys:
            raise MeasurementError("measurement plan has an invalid set of fields")
        if document.get("schema") != MEASUREMENT_PLAN_SCHEMA:
            raise MeasurementError("unsupported measurement plan schema")
        if type(document.get("schema_version")) is not int or document["schema_version"] != 1:
            raise MeasurementError("unsupported measurement plan schema version")

        run_id = _identifier(document.get("run_id"), "run_id")
        schedule_seed = _integer(document.get("schedule_seed"), "schedule_seed", minimum=0)
        repetitions = _integer(document.get("repetitions"), "repetitions", minimum=1)
        attempt_budget = _integer(
            document.get("attempt_budget_seconds"), "attempt_budget_seconds", minimum=1
        )
        pilot_sample_limit = _integer(
            document.get("pilot_sample_limit_seconds"),
            "pilot_sample_limit_seconds",
            minimum=1,
        )
        run_budget = _integer(
            document.get("run_budget_seconds"), "run_budget_seconds", minimum=1
        )
        artifact_limit = _integer(
            document.get("artifact_limit_bytes"), "artifact_limit_bytes", minimum=1
        )
        if attempt_budget > MAX_ATTEMPT_BUDGET_SECONDS:
            raise MeasurementError("attempt budget exceeds the 30-minute limit")
        if pilot_sample_limit > attempt_budget:
            raise MeasurementError("pilot sample limit cannot exceed the attempt budget")
        if run_budget > MAX_RUN_BUDGET_SECONDS:
            raise MeasurementError("run budget exceeds the 36-hour limit")
        if artifact_limit > MAX_ARTIFACT_BYTES:
            raise MeasurementError("artifact limit exceeds 1 GiB")

        raw_profiles = document.get("profiles")
        if (
            not isinstance(raw_profiles, list)
            or len(raw_profiles) != PILOT_PROFILE_COUNT
        ):
            raise MeasurementError("profiles must contain exactly four pilot dimensions")
        profiles = tuple(_profile(value) for value in raw_profiles)
        profile_ids = [profile.profile_id for profile in profiles]
        if len(set(profile_ids)) != len(profile_ids):
            raise MeasurementError("profile identifiers must be unique")
        dimensions = [(profile.width, profile.height) for profile in profiles]
        if len(set(dimensions)) != len(dimensions):
            raise MeasurementError("profile dimensions must be unique")

        raw_workloads = document.get("workloads")
        if not isinstance(raw_workloads, list) or len(raw_workloads) < 2:
            raise MeasurementError("workloads must contain at least two fixed requests")
        workloads = tuple(_workload(value, set(profile_ids), profiles[0]) for value in raw_workloads)
        workload_ids = [workload.workload_id for workload in workloads]
        if len(set(workload_ids)) != len(workload_ids):
            raise MeasurementError("workload identifiers must be unique")
        smoke_workload_id = _identifier(
            document.get("smoke_workload_id"), "smoke_workload_id"
        )
        if smoke_workload_id not in set(workload_ids):
            raise MeasurementError("smoke_workload_id must name a declared workload")

        samples = _build_schedule(
            profiles=profiles,
            workloads=workloads,
            smoke_workload_id=smoke_workload_id,
            repetitions=repetitions,
            schedule_seed=schedule_seed,
        )
        return cls(
            run_id=run_id,
            schedule_seed=schedule_seed,
            repetitions=repetitions,
            smoke_workload_id=smoke_workload_id,
            attempt_budget_seconds=attempt_budget,
            pilot_sample_limit_seconds=pilot_sample_limit,
            run_budget_seconds=run_budget,
            artifact_limit_bytes=artifact_limit,
            profiles=profiles,
            workloads=workloads,
            samples=samples,
        )

    def to_document(self) -> dict[str, object]:
        """Return the canonical, immutable inputs and frozen slot order."""
        return {
            "schema": MEASUREMENT_PLAN_SCHEMA,
            "schema_version": MEASUREMENT_SCHEMA_VERSION,
            "run_id": self.run_id,
            "schedule_seed": self.schedule_seed,
            "repetitions": self.repetitions,
            "smoke_workload_id": self.smoke_workload_id,
            "attempt_budget_seconds": self.attempt_budget_seconds,
            "pilot_sample_limit_seconds": self.pilot_sample_limit_seconds,
            "run_budget_seconds": self.run_budget_seconds,
            "artifact_limit_bytes": self.artifact_limit_bytes,
            "profiles": [asdict(profile) for profile in self.profiles],
            "workloads": [
                {
                    "workload_id": workload.workload_id,
                    "request": asdict(workload.request),
                    "demands": workload.demands,
                }
                for workload in self.workloads
            ],
            "samples": [
                {
                    "sample_id": sample.sample_id,
                    "sample_type": sample.sample_type,
                    "block_number": sample.block_number,
                    "workload_id": sample.workload_id,
                    "profile_id": sample.profile_id,
                    "request": asdict(sample.request),
                    "workload_demand": sample.workload_demand,
                }
                for sample in self.samples
            ],
        }


def _profile(value: object) -> ResolutionProfile:
    if not isinstance(value, Mapping) or set(value) != {"profile_id", "width", "height"}:
        raise MeasurementError("each profile must contain profile_id, width, and height")
    return ResolutionProfile(
        profile_id=_identifier(value.get("profile_id"), "profile_id"),
        width=_integer(value.get("width"), "profile width", minimum=1),
        height=_integer(value.get("height"), "profile height", minimum=1),
    )


def _workload(
    value: object,
    profile_ids: set[str],
    default_profile: ResolutionProfile,
) -> MeasurementWorkload:
    if not isinstance(value, Mapping) or set(value) != {
        "workload_id",
        "request",
        "demands",
    }:
        raise MeasurementError("each workload must contain workload_id, request, and demands")
    workload_id = _identifier(value.get("workload_id"), "workload_id")
    raw_request = value.get("request")
    if not isinstance(raw_request, Mapping):
        raise MeasurementError(f"workload {workload_id} request must be an object")
    request_document = dict(raw_request)
    request_document.setdefault("width", default_profile.width)
    request_document.setdefault("height", default_profile.height)
    request_document.setdefault("output_slot", workload_id)
    try:
        request = GenerationRequest(**request_document)
    except (TypeError, ValueError) as error:
        raise MeasurementError(f"workload {workload_id} request is invalid: {error}") from error

    raw_demands = value.get("demands")
    if not isinstance(raw_demands, Mapping) or set(raw_demands) != profile_ids:
        raise MeasurementError(
            f"workload {workload_id} must define a demand for every profile"
        )
    demands: dict[str, Mapping[str, object]] = {}
    for profile_id, demand in raw_demands.items():
        if not isinstance(profile_id, str) or not isinstance(demand, Mapping):
            raise MeasurementError(f"workload {workload_id} demand entries must be objects")
        demands[profile_id] = dict(demand)
    return MeasurementWorkload(workload_id, request, demands)


def _build_schedule(
    *,
    profiles: tuple[ResolutionProfile, ...],
    workloads: tuple[MeasurementWorkload, ...],
    smoke_workload_id: str,
    repetitions: int,
    schedule_seed: int,
) -> tuple[MeasurementSample, ...]:
    """Freeze four profile smoke checks followed by randomized complete blocks."""
    by_id = {workload.workload_id: workload for workload in workloads}
    rng = random.Random(schedule_seed)
    ordered: list[tuple[str, int | None, MeasurementWorkload, ResolutionProfile]] = []
    smoke_cells = [(by_id[smoke_workload_id], profile) for profile in profiles]
    rng.shuffle(smoke_cells)
    ordered.extend(("smoke", None, workload, profile) for workload, profile in smoke_cells)
    cells = [(workload, profile) for workload in workloads for profile in profiles]
    for block_number in range(1, repetitions + 1):
        block = list(cells)
        rng.shuffle(block)
        ordered.extend(
            ("measurement", block_number, workload, profile)
            for workload, profile in block
        )

    samples: list[MeasurementSample] = []
    for sample_type, block_number, workload, profile in ordered:
        if sample_type == "smoke":
            sample_id = f"smoke-{profile.profile_id}"
        else:
            assert block_number is not None
            sample_id = f"block-{block_number:02d}-{workload.workload_id}-{profile.profile_id}"
        request_values = asdict(workload.request)
        request_values.update(
            width=profile.width,
            height=profile.height,
            output_slot=sample_id,
        )
        request = GenerationRequest(**request_values)
        samples.append(
            MeasurementSample(
                sample_id=sample_id,
                sample_type=sample_type,
                block_number=block_number,
                workload_id=workload.workload_id,
                profile_id=profile.profile_id,
                request=request,
                workload_demand=workload.demands[profile.profile_id],
            )
        )
    if len({sample.sample_id for sample in samples}) != len(samples):
        raise MeasurementError("the generated measurement schedule has duplicate sample IDs")
    return tuple(samples)


class MeasurementRunStore:
    """Persist one frozen run plan and one atomic sidecar per scheduled sample."""

    def __init__(self, root: Path) -> None:
        self.root = Path(root).expanduser().resolve()

    def run_directory(self, run_id: str) -> Path:
        return self.root / _identifier(run_id, "run_id")

    def manifest_path(self, run_id: str) -> Path:
        return self.run_directory(run_id) / "run.json"

    def sample_path(self, run_id: str, sample_id: str) -> Path:
        return self.run_directory(run_id) / "samples" / f"{_identifier(sample_id, 'sample_id')}.json"

    def create(
        self,
        plan: MeasurementPlan,
        *,
        execution_identity: Mapping[str, object],
        boot_id: str,
        now_monotonic_ns: int,
        created_at: str,
    ) -> dict[str, object]:
        """Write the immutable schedule and its full monotonic run deadline."""
        if not isinstance(execution_identity, Mapping):
            raise MeasurementError("execution_identity must be an object")
        if not isinstance(boot_id, str) or not boot_id.strip():
            raise MeasurementError("boot_id must be a non-empty string")
        if type(now_monotonic_ns) is not int or now_monotonic_ns < 0:
            raise MeasurementError("now_monotonic_ns must be a non-negative integer")
        if not isinstance(created_at, str) or not created_at:
            raise MeasurementError("created_at must be a non-empty timestamp")

        directory = self.run_directory(plan.run_id)
        try:
            directory.parent.mkdir(parents=True, exist_ok=True)
            directory.mkdir(exist_ok=False)
            (directory / "samples").mkdir()
        except FileExistsError as error:
            raise MeasurementError(f"measurement run already exists: {plan.run_id}") from error
        plan_document = plan.to_document()
        manifest: dict[str, object] = {
            "schema": MEASUREMENT_RUN_SCHEMA,
            "schema_version": MEASUREMENT_SCHEMA_VERSION,
            "run_id": plan.run_id,
            "plan_sha256": _sha256(_canonical_json(plan_document)),
            "plan": plan_document,
            "execution_identity": dict(execution_identity),
            "batch_key": f"measurement:{plan.run_id}",
            "batch_id": None,
            "boot_id": boot_id,
            "created_at": created_at,
            "run_started_monotonic_ns": now_monotonic_ns,
            "run_deadline_monotonic_ns": (
                now_monotonic_ns + plan.run_budget_seconds * 1_000_000_000
            ),
            "run_status": "planned",
            "artifact_bytes": 0,
        }
        self._atomic_json(self.manifest_path(plan.run_id), manifest)
        for sample in plan.samples:
            self.write_sample(
                plan.run_id,
                sample.sample_id,
                {
                    "status": "scheduled",
                    "sample_type": sample.sample_type,
                    "workload_id": sample.workload_id,
                    "profile_id": sample.profile_id,
                    "block_number": sample.block_number,
                },
            )
        return manifest

    def load(self, run_id: str) -> dict[str, object]:
        """Read a run and verify the digest of its immutable plan."""
        path = self.manifest_path(run_id)
        try:
            document = json.loads(
                path.read_text(encoding="utf-8"), object_pairs_hook=_unique_object_pairs
            )
        except (OSError, UnicodeError, json.JSONDecodeError, MeasurementError) as error:
            raise MeasurementError(f"cannot read measurement run {run_id}: {error}") from error
        if not isinstance(document, dict) or document.get("schema") != MEASUREMENT_RUN_SCHEMA:
            raise MeasurementError("measurement run has an unsupported schema")
        if (
            type(document.get("schema_version")) is not int
            or document["schema_version"] != MEASUREMENT_SCHEMA_VERSION
        ):
            raise MeasurementError("measurement run has an unsupported schema version")
        if document.get("run_id") != run_id or not isinstance(document.get("plan"), Mapping):
            raise MeasurementError("measurement run identity or plan is invalid")
        if document.get("plan_sha256") != _sha256(_canonical_json(document["plan"])):
            raise MeasurementError("measurement plan digest does not match the frozen run")
        return document

    def update_manifest(self, run_id: str, values: Mapping[str, object]) -> dict[str, object]:
        """Atomically update run status while retaining its frozen plan."""
        manifest = self.load(run_id)
        protected = {
            "schema",
            "schema_version",
            "run_id",
            "plan_sha256",
            "plan",
            "execution_identity",
            "batch_key",
            "boot_id",
            "created_at",
            "run_started_monotonic_ns",
            "run_deadline_monotonic_ns",
        }
        if protected.intersection(values):
            raise MeasurementError("run updates cannot replace immutable plan fields")
        manifest.update(values)
        self._atomic_json(self.manifest_path(run_id), manifest)
        return manifest

    def write_sample(
        self,
        run_id: str,
        sample_id: str,
        values: Mapping[str, object],
    ) -> dict[str, object]:
        """Atomically replace one scheduled sample record."""
        manifest = self.load(run_id)
        plan = manifest.get("plan")
        samples = plan.get("samples") if isinstance(plan, Mapping) else None
        if not isinstance(samples, list) or sample_id not in {
            sample.get("sample_id")
            for sample in samples
            if isinstance(sample, Mapping)
        }:
            raise MeasurementError(f"unknown measurement sample: {sample_id}")
        reserved = {"schema", "schema_version", "run_id", "sample_id"}
        if reserved.intersection(values):
            raise MeasurementError("sample updates cannot replace identity fields")
        record: dict[str, object] = {
            "schema": MEASUREMENT_SAMPLE_SCHEMA,
            "schema_version": MEASUREMENT_SCHEMA_VERSION,
            "run_id": run_id,
            "sample_id": sample_id,
            **dict(values),
        }
        self._atomic_json(self.sample_path(run_id, sample_id), record)
        return record

    def read_sample(self, run_id: str, sample_id: str) -> dict[str, object]:
        """Read one sample sidecar and verify its run and sample identity."""
        path = self.sample_path(run_id, sample_id)
        try:
            record = json.loads(
                path.read_text(encoding="utf-8"), object_pairs_hook=_unique_object_pairs
            )
        except (OSError, UnicodeError, json.JSONDecodeError, MeasurementError) as error:
            raise MeasurementError(f"cannot read sample record {sample_id}: {error}") from error
        if (
            not isinstance(record, dict)
            or record.get("schema") != MEASUREMENT_SAMPLE_SCHEMA
            or type(record.get("schema_version")) is not int
            or record.get("schema_version") != MEASUREMENT_SCHEMA_VERSION
            or record.get("run_id") != run_id
            or record.get("sample_id") != sample_id
        ):
            raise MeasurementError(f"sample record identity is invalid: {sample_id}")
        return record

    def list_samples(self, run_id: str) -> list[dict[str, object]]:
        """Return records in the frozen plan order, reporting missing entries."""
        manifest = self.load(run_id)
        plan = manifest["plan"]
        assert isinstance(plan, Mapping)
        samples = plan.get("samples")
        assert isinstance(samples, list)
        records: list[dict[str, object]] = []
        for sample in samples:
            assert isinstance(sample, Mapping)
            sample_id = str(sample["sample_id"])
            try:
                records.append(self.read_sample(run_id, sample_id))
            except MeasurementError as error:
                status = (
                    "record_invalid"
                    if self.sample_path(run_id, sample_id).exists()
                    else "record_missing"
                )
                records.append(
                    {
                        "sample_id": sample_id,
                        "status": status,
                        "record_error": str(error),
                    }
                )
        return records

    def remaining_run_budget_ns(
        self,
        manifest: Mapping[str, object],
        *,
        boot_id: str,
        now_monotonic_ns: int,
    ) -> int:
        """Return the persisted budget or refuse resume after a boot change."""
        if manifest.get("boot_id") != boot_id:
            raise MeasurementError("host boot changed; run deadline cannot be reconstructed")
        deadline = manifest.get("run_deadline_monotonic_ns")
        if type(deadline) is not int or type(now_monotonic_ns) is not int:
            raise MeasurementError("run deadline clock values are invalid")
        return max(0, deadline - now_monotonic_ns)

    @staticmethod
    def _atomic_json(path: Path, document: Mapping[str, object]) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        descriptor, temporary_name = tempfile.mkstemp(
            prefix=f".{path.name}.", suffix=".tmp", dir=path.parent
        )
        try:
            with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
                stream.write(_canonical_json(document))
                stream.write("\n")
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temporary_name, path)
            directory_fd = os.open(path.parent, os.O_RDONLY)
            try:
                os.fsync(directory_fd)
            finally:
                os.close(directory_fd)
        finally:
            try:
                os.unlink(temporary_name)
            except FileNotFoundError:
                pass


def _identifier(value: object, label: str) -> str:
    if not isinstance(value, str) or _IDENTIFIER.fullmatch(value) is None:
        raise MeasurementError(f"{label} must be a short filesystem-safe identifier")
    return value


def _integer(value: object, label: str, *, minimum: int) -> int:
    if type(value) is not int or value < minimum:
        raise MeasurementError(f"{label} must be an integer of at least {minimum}")
    return value


def _unique_object_pairs(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result: dict[str, object] = {}
    for key, value in pairs:
        if key in result:
            raise MeasurementError(f"duplicate JSON object key: {key}")
        result[key] = value
    return result


def _canonical_json(document: object) -> str:
    return json.dumps(document, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _sha256(content: str) -> str:
    return hashlib.sha256(content.encode("utf-8")).hexdigest()
