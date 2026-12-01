"""Record sample timing and host snapshots around durable generation slots."""

from __future__ import annotations

import math
import time
from collections.abc import Callable, Mapping
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .batch_execution_observer import BatchExecutionContext
from .execution_deadline import ExecutionDeadline
from .inventory import InventoryOptions, collect_inventory
from .measurement_runs import MeasurementError, MeasurementPlan, MeasurementRunStore

_RESERVED_SAMPLE_FIELDS = {"schema", "schema_version", "run_id", "sample_id"}
_DEADLINE_ERRORS = {
    "execution_deadline_exceeded",
    "execution_deadline_termination_unconfirmed",
    "execution_deadline_outcome_ambiguous",
}


def utc_timestamp() -> str:
    """Return a UTC timestamp with millisecond precision."""
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")


def collect_environment_snapshot(output_directory: Path) -> dict[str, object]:
    """Collect the existing read-only host inventory used for sample context."""
    result = collect_inventory(InventoryOptions(output_directory=output_directory))
    return {
        "status": "collected",
        "collector": "media_generation.inventory.collect_inventory",
        "started_at": result.inventory["run"]["started_at"],
        "finished_at": result.inventory["run"]["finished_at"],
        "duration_ms": result.inventory["run"]["duration_ms"],
        "inventory_status": result.host_inventory_status,
        "host": result.inventory["host"],
        "environment_fingerprint": result.inventory["environment_fingerprint"],
        "probes": result.inventory["probes"],
        "units": {
            "memory_fields_suffix_bytes": "bytes",
            "run_duration_ms": "milliseconds",
            "probe_duration_ms": "milliseconds",
        },
    }


def evaluate_pilot_gate(
    plan: MeasurementPlan,
    store: MeasurementRunStore,
    *,
    require_complete: bool = True,
) -> dict[str, object]:
    """Summarize completed smoke samples before releasing measured slots."""
    samples: list[dict[str, object]] = []
    expected_count = sum(sample.sample_type == "smoke" for sample in plan.samples)
    for sample in plan.samples:
        if sample.sample_type != "smoke":
            continue
        record = store.read_sample(plan.run_id, sample.sample_id)
        status = record.get("status")
        if status in {"scheduled", "running"}:
            if require_complete:
                return {
                    "status": "evidence_unavailable",
                    "reason": "pilot_sample_incomplete",
                    "sample_id": sample.sample_id,
                    "pilot_sample_limit_seconds": plan.pilot_sample_limit_seconds,
                    "samples": samples,
                }
            continue
        timings = record.get("timings_seconds")
        duration_seconds = (
            timings.get("end_to_end") if isinstance(timings, Mapping) else None
        )
        if (
            status not in {"succeeded", "failed", "timed_out", "canceled"}
            or not isinstance(duration_seconds, (int, float))
            or isinstance(duration_seconds, bool)
            or not math.isfinite(float(duration_seconds))
            or duration_seconds < 0
        ):
            return {
                "status": "evidence_unavailable",
                "reason": "pilot_sample_outcome_or_duration_unavailable",
                "sample_id": sample.sample_id,
                "pilot_sample_limit_seconds": plan.pilot_sample_limit_seconds,
                "samples": samples,
            }
        samples.append(
            {
                "sample_id": sample.sample_id,
                "profile_id": sample.profile_id,
                "status": status,
                "duration_seconds": float(duration_seconds),
            }
        )

    if len(samples) != expected_count:
        if not require_complete:
            if any(
                float(sample["duration_seconds"]) >= plan.pilot_sample_limit_seconds
                for sample in samples
            ):
                return {
                    "status": "threshold_exceeded",
                    "pilot_sample_limit_seconds": plan.pilot_sample_limit_seconds,
                    "samples": samples,
                }
            return {
                "status": "in_progress",
                "pilot_sample_limit_seconds": plan.pilot_sample_limit_seconds,
                "samples": samples,
            }
        return {
            "status": "evidence_unavailable",
            "reason": "pilot_sample_schedule_incomplete",
            "pilot_sample_limit_seconds": plan.pilot_sample_limit_seconds,
            "samples": samples,
        }
    status = (
        "threshold_exceeded"
        if any(
            float(sample["duration_seconds"]) >= plan.pilot_sample_limit_seconds
            for sample in samples
        )
        else "awaiting_review"
    )
    return {
        "status": status,
        "pilot_sample_limit_seconds": plan.pilot_sample_limit_seconds,
        "samples": samples,
    }


class MeasurementExecutionObserver:
    """Persist measurement evidence without controlling batch execution."""

    def __init__(
        self,
        *,
        store: MeasurementRunStore,
        plan: MeasurementPlan,
        manifest: Mapping[str, object],
        service: object,
        snapshot_collector: Callable[[], Mapping[str, object]],
        monotonic_ns: Callable[[], int] = time.monotonic_ns,
        wall_clock: Callable[[], str] = utc_timestamp,
    ) -> None:
        self.store = store
        self.plan = plan
        self.manifest = dict(manifest)
        self.service = service
        self.snapshot_collector = snapshot_collector
        self._monotonic_ns = monotonic_ns
        self._wall_clock = wall_clock
        self._samples = {sample.sample_id: sample for sample in plan.samples}
        self._active: dict[str, dict[str, Any]] = {}
        self._unavailable_reason: str | None = None
        self._stop_reason: str | None = None

    @property
    def unavailable_reason(self) -> str | None:
        """Return the first measurement recording failure, if one occurred."""
        return self._unavailable_reason

    @property
    def stop_reason(self) -> str | None:
        """Return the limit or execution condition that stopped scheduling."""
        return self._stop_reason

    def on_batch_created(self, batch_id: str) -> None:
        """Link the durable generation batch to its measurement run."""
        self.manifest = self.store.update_manifest(
            self.plan.run_id,
            {"batch_id": batch_id, "run_status": "running"},
        )

    def should_skip_slot(self, slot: Mapping[str, object]) -> bool:
        """Leave terminal samples untouched when resuming an observed batch."""
        if self._unavailable_reason is not None:
            return False
        status = self.store.read_sample(
            self.plan.run_id, self._sample_id(slot)
        ).get("status")
        return status in {"succeeded", "failed", "timed_out", "canceled"}

    def should_stop_scheduling(
        self, slot: Mapping[str, object] | None = None
    ) -> bool:
        """Stop before another sample when a persisted run limit is reached."""
        if self._unavailable_reason is not None:
            return True
        if slot is not None and self._reconcile_completed_storage_sample(slot):
            return True
        if slot is not None:
            status = self.store.read_sample(
                self.plan.run_id, self._sample_id(slot)
            ).get("status")
            if status == "running":
                return False
            if status in {
                "attention_required",
                "deadline_termination_uncertain",
                "measurement_unavailable",
                "record_missing",
                "record_invalid",
            }:
                return True
        if self._stop_reason is not None:
            return True
        deadline = self.manifest.get("run_deadline_monotonic_ns")
        if type(deadline) is not int:
            self.mark_unavailable("run_deadline_missing")
            return True
        if self._monotonic_ns() >= deadline:
            self._stop_reason = "run_budget_exhausted"
            self._update_run_status(self._stop_reason)
            return True
        artifact_bytes = self._artifact_bytes()
        if artifact_bytes >= self.plan.artifact_limit_bytes:
            self._stop_reason = "artifact_limit_reached"
            self._update_run_status(self._stop_reason)
            return True
        if slot is not None:
            allowance = self._next_sample_allowance(slot)
            projected_bytes = artifact_bytes + allowance
            storage_check = {
                "next_sample_id": self._sample_id(slot),
                "measured_artifact_bytes": artifact_bytes,
                "next_sample_allowance_bytes": allowance,
                "projected_bytes": projected_bytes,
                "limit_bytes": self.plan.artifact_limit_bytes,
            }
            if projected_bytes > self.plan.artifact_limit_bytes:
                self._stop_reason = "artifact_limit_reached"
                self.manifest = self.store.update_manifest(
                    self.plan.run_id,
                    {
                        "run_status": self._stop_reason,
                        "stop_reason": self._stop_reason,
                        "storage_budget_check": storage_check,
                    },
                )
                return True
            self.manifest = self.store.update_manifest(
                self.plan.run_id, {"storage_budget_check": storage_check}
            )
            sample = self._samples.get(self._sample_id(slot))
            gate = self.manifest.get("pilot_gate")
            gate_status = gate.get("status") if isinstance(gate, Mapping) else None
            if sample is not None and sample.sample_type in {"smoke", "measurement"}:
                if gate_status == "continuation_approved":
                    return False
                if gate_status == "threshold_exceeded":
                    self._stop_reason = "pilot_threshold_exceeded"
                    return True
                if gate_status == "evidence_unavailable":
                    self.mark_unavailable("pilot_evidence_unavailable")
                    return True
                pilot_gate = evaluate_pilot_gate(
                    self.plan,
                    self.store,
                    require_complete=sample.sample_type == "measurement",
                )
                gate_status = pilot_gate.get("status")
                if gate_status == "evidence_unavailable":
                    self.manifest = self.store.update_manifest(
                        self.plan.run_id,
                        {
                            "run_status": "measurement_unavailable",
                            "pilot_gate": pilot_gate,
                        },
                    )
                    self.mark_unavailable("pilot_evidence_unavailable")
                    return True
                if sample.sample_type == "smoke" and gate_status == "in_progress":
                    return False
                if sample.sample_type == "measurement" and gate_status == "in_progress":
                    self.manifest = self.store.update_manifest(
                        self.plan.run_id,
                        {
                            "run_status": "measurement_unavailable",
                            "pilot_gate": {
                                **pilot_gate,
                                "status": "evidence_unavailable",
                                "reason": "pilot_sample_schedule_incomplete",
                            },
                        },
                    )
                    self.mark_unavailable("pilot_evidence_unavailable")
                    return True
                if sample.sample_type == "measurement" and gate_status == "awaiting_review":
                    self._stop_reason = "pilot_review_required"
                    self.manifest = self.store.update_manifest(
                        self.plan.run_id,
                        {
                            "run_status": self._stop_reason,
                            "stop_reason": self._stop_reason,
                            "pilot_gate": pilot_gate,
                        },
                    )
                    return True
                self._stop_reason = (
                    "pilot_threshold_exceeded"
                    if gate_status == "threshold_exceeded"
                    else "pilot_review_required"
                )
                self.manifest = self.store.update_manifest(
                    self.plan.run_id,
                    {
                        "run_status": self._stop_reason,
                        "stop_reason": self._stop_reason,
                        "pilot_gate": pilot_gate,
                    },
                )
                return True
        return False

    def begin_slot(self, slot: Mapping[str, object]) -> BatchExecutionContext:
        """Persist the pre-sample state and return the existing stop hook."""
        sample_id = self._sample_id(slot)
        record = self.store.read_sample(self.plan.run_id, sample_id)
        status = record.get("status")
        if status == "running":
            return self._resume_slot(sample_id, record)
        if status != "scheduled":
            raise MeasurementError(
                f"sample {sample_id} cannot start from sidecar state {status!r}"
            )

        before = self._collect_snapshot()
        started_ns = self._monotonic_ns()
        attempt_deadline_ns = (
            started_ns + self.plan.attempt_budget_seconds * 1_000_000_000
        )
        run_deadline_ns = self.manifest.get("run_deadline_monotonic_ns")
        if type(run_deadline_ns) is not int:
            raise MeasurementError("measurement run deadline is missing")
        deadline = ExecutionDeadline.earlier(
            attempt_deadline_ns=attempt_deadline_ns,
            run_deadline_ns=run_deadline_ns,
        )
        self._active[sample_id] = {
            "started_monotonic_ns": started_ns,
            "events": [],
            "deadline": deadline,
        }
        self._write_sample(
            sample_id,
            {
                "status": "running",
                "started_at": self._wall_clock(),
                "started_monotonic_ns": started_ns,
                "attempt_deadline_monotonic_ns": attempt_deadline_ns,
                "deadline_monotonic_ns": deadline.deadline_monotonic_ns,
                "deadline_reason": deadline.reason,
                "resource_snapshots": {"before": before},
                "timing_events": [],
                "measurement_warnings": [],
            },
        )
        return BatchExecutionContext(execution_deadline=deadline, timing_observer=self)

    def record(
        self,
        event: str,
        monotonic_ns: int,
        details: Mapping[str, object],
    ) -> None:
        """Keep one timing event for the sample currently in batch execution."""
        if not isinstance(event, str) or not event:
            raise ValueError("timing event name must be non-empty")
        if type(monotonic_ns) is not int or monotonic_ns < 0:
            raise ValueError("timing event must use a non-negative monotonic time")
        active = next(reversed(self._active.values()), None)
        if active is None:
            raise MeasurementError("timing event arrived without an active sample")
        active["events"].append(
            {
                "event": event,
                "monotonic_ns": monotonic_ns,
                "details": dict(details),
            }
        )

    def mark_unavailable(self, reason: str) -> None:
        """Remember a measurement write failure and block later samples."""
        if self._unavailable_reason is None:
            self._unavailable_reason = reason
        try:
            self._update_run_status("measurement_unavailable", reason=reason)
        except Exception:
            pass

    def finish_slot(
        self,
        slot: Mapping[str, object],
        updated_slot: Mapping[str, object],
    ) -> bool:
        """Persist outcome, snapshots, phase timings, and termination evidence."""
        sample_id = self._sample_id(slot)
        active = self._active.pop(sample_id, None)
        record = self.store.read_sample(self.plan.run_id, sample_id)
        if active is None:
            active = self._restore_active(sample_id, record)
        events = active["events"]
        after = self._collect_snapshot()
        job_id = updated_slot.get("service_job_id") or slot.get("service_job_id")
        provenance: Mapping[str, object] | None = None
        if isinstance(job_id, str) and job_id:
            try:
                observed = self.service.get_provenance(job_id)  # type: ignore[attr-defined]
                if isinstance(observed, Mapping):
                    provenance = observed
            except Exception as error:
                self.mark_unavailable("service_provenance_unavailable")
                self._write_sample(
                    sample_id,
                    {
                        "status": "measurement_unavailable",
                        "finished_at": self._wall_clock(),
                        "measurement_error": f"{type(error).__name__}: {error}"[:500],
                        "resource_snapshots": {**self._snapshots(record), "after": after},
                        "timing_events": events,
                    },
                )
                return False

        artifact, artifact_bytes = self._artifact(provenance)
        attempts = provenance.get("attempts") if provenance is not None else None
        latest_attempt = provenance.get("attempt") if provenance is not None else None
        if not isinstance(latest_attempt, Mapping):
            latest_attempt = (
                attempts[-1]
                if isinstance(attempts, list)
                and attempts
                and isinstance(attempts[-1], Mapping)
                else {}
            )
        execution = provenance.get("execution") if provenance is not None else None
        execution_status = (
            execution.get("status")
            if isinstance(execution, Mapping)
            else provenance.get("status") if provenance is not None else None
        )
        error_message = latest_attempt.get("error_message")
        deadline = active.get("deadline")
        if not isinstance(deadline, ExecutionDeadline):
            deadline = self._deadline_from_record(record)
        deadline_requested = (
            deadline.requested_at_monotonic_ns is not None
            or error_message in _DEADLINE_ERRORS
        )
        process_group_terminated = self._event_detail(
            events, "supervisor_return", "process_group_terminated"
        )
        termination_proven = latest_attempt.get("termination_proven") is True
        coordinator_state = updated_slot.get("coordinator_state")
        uncertain = (
            execution_status == "ambiguous"
            or coordinator_state == "attention_required"
            or (
                deadline_requested
                and process_group_terminated is False
                and latest_attempt.get("attempt_id") is not None
            )
            or (
                deadline_requested
                and not termination_proven
                and latest_attempt.get("attempt_id") is not None
            )
        )
        if uncertain:
            sample_status = (
                "deadline_termination_uncertain" if deadline_requested else "attention_required"
            )
        elif execution_status == "canceled":
            sample_status = "canceled"
        elif deadline_requested:
            sample_status = "timed_out"
        elif execution_status == "succeeded":
            sample_status = "succeeded"
        else:
            sample_status = "failed"

        supervisor_return = self._event_time(events, "supervisor_return")
        overrun = None
        detection_delay = None
        if deadline_requested:
            if deadline.requested_at_monotonic_ns is not None:
                detection_delay = max(
                    0,
                    deadline.requested_at_monotonic_ns
                    - deadline.deadline_monotonic_ns,
                ) / 1_000_000_000
            if supervisor_return is not None:
                overrun = max(
                    0, supervisor_return - deadline.deadline_monotonic_ns
                ) / 1_000_000_000

        timings = self._timings(
            events,
            int(active.get("started_monotonic_ns", record.get("started_monotonic_ns", 0))),
        )
        finished_at_ns = self._monotonic_ns()
        updated: dict[str, object] = {
            "status": sample_status,
            "finished_at": self._wall_clock(),
            "finished_monotonic_ns": finished_at_ns,
            "service_job_id": job_id,
            "execution_status": execution_status,
            "attempt_id": latest_attempt.get("attempt_id"),
            "failure_message": error_message,
            "termination_proven": termination_proven,
            "process_group_terminated": process_group_terminated,
            "deadline_triggered": deadline_requested,
            "deadline_monotonic_ns": deadline.deadline_monotonic_ns,
            "deadline_reason": deadline.reason,
            "deadline_detection_delay_seconds": detection_delay,
            "termination_overrun_seconds": overrun,
            "timing_events": events,
            "timings_seconds": timings,
            "resource_snapshots": {**self._snapshots(record), "after": after},
            "artifact": artifact,
            "artifact_bytes": artifact_bytes,
            "coordinator_state": coordinator_state,
        }
        if self._unavailable_reason is not None:
            updated["measurement_warnings"] = [self._unavailable_reason]
        self._write_sample(sample_id, updated)

        total_artifact_bytes = self._artifact_bytes()
        previous_storage_check = self.manifest.get("storage_budget_check")
        storage_check = (
            dict(previous_storage_check)
            if isinstance(previous_storage_check, Mapping)
            else None
        )
        allowance_overrun = 0
        if (
            storage_check is not None
            and storage_check.get("next_sample_id") == sample_id
            and type(artifact_bytes) is int
        ):
            allowance = storage_check.get("next_sample_allowance_bytes")
            if type(allowance) is int:
                allowance_overrun = max(0, artifact_bytes - allowance)
            storage_check.update(
                {
                    "actual_sample_artifact_bytes": artifact_bytes,
                    "actual_total_artifact_bytes": total_artifact_bytes,
                    "sample_allowance_overrun_bytes": allowance_overrun,
                }
            )
        manifest_update: dict[str, object] = {
            "artifact_bytes": total_artifact_bytes,
        }
        if storage_check is not None:
            manifest_update["storage_budget_check"] = storage_check
        self.manifest = self.store.update_manifest(
            self.plan.run_id,
            manifest_update,
        )
        if artifact_bytes is None and artifact is not None:
            self._stop_reason = "artifact_size_unavailable"
            self._update_run_status(self._stop_reason)
            return False
        if total_artifact_bytes > self.plan.artifact_limit_bytes:
            self._stop_reason = "artifact_limit_exceeded"
            self._update_run_status(
                self._stop_reason,
                artifact_limit_overrun_bytes=(
                    total_artifact_bytes - self.plan.artifact_limit_bytes
                ),
            )
            return False
        if allowance_overrun > 0:
            self._stop_reason = "artifact_allowance_exceeded"
            self._update_run_status(
                self._stop_reason,
                artifact_allowance_overrun_bytes=allowance_overrun,
            )
            return False
        if uncertain:
            self._stop_reason = "termination_unconfirmed"
            self._update_run_status("attention_required", reason=self._stop_reason)
            return False
        sample = self._samples.get(sample_id)
        if sample is not None and sample.sample_type == "smoke":
            pilot_gate = evaluate_pilot_gate(
                self.plan,
                self.store,
                require_complete=False,
            )
            gate_status = pilot_gate.get("status")
            if gate_status == "evidence_unavailable":
                self.manifest = self.store.update_manifest(
                    self.plan.run_id,
                    {
                        "pilot_gate": pilot_gate,
                        "run_status": "measurement_unavailable",
                    },
                )
                self.mark_unavailable("pilot_evidence_unavailable")
                return False
            if gate_status in {"threshold_exceeded", "awaiting_review"}:
                self._stop_reason = (
                    "pilot_threshold_exceeded"
                    if gate_status == "threshold_exceeded"
                    else "pilot_review_required"
                )
                self.manifest = self.store.update_manifest(
                    self.plan.run_id,
                    {
                        "run_status": self._stop_reason,
                        "stop_reason": self._stop_reason,
                        "pilot_gate": pilot_gate,
                    },
                )
                return False
        return not self.should_stop_scheduling()

    def reconcile_completed_storage(self) -> bool:
        """Reconcile the last durable sample before reporting run completion."""
        return self._reconcile_completed_storage_sample(None)

    def _resume_slot(
        self,
        sample_id: str,
        record: Mapping[str, object],
    ) -> BatchExecutionContext:
        """Reuse the original deadline when a process resumes a running slot."""
        started_ns = record.get("started_monotonic_ns")
        if type(started_ns) is not int:
            raise MeasurementError(f"running sample {sample_id} has no start time")
        deadline = self._deadline_from_record(record)
        self._active[sample_id] = {
            "started_monotonic_ns": started_ns,
            "events": [],
            "deadline": deadline,
        }
        warnings = record.get("measurement_warnings", [])
        warning_list = list(warnings) if isinstance(warnings, list) else []
        if "timing_events_lost_after_restart" not in warning_list:
            warning_list.append("timing_events_lost_after_restart")
        self._write_sample(
            sample_id,
            {
                "status": "running",
                "resumed_at": self._wall_clock(),
                "measurement_warnings": warning_list,
            },
        )
        return BatchExecutionContext(execution_deadline=deadline, timing_observer=self)

    def _deadline_from_record(self, record: Mapping[str, object]) -> ExecutionDeadline:
        deadline_ns = record.get("deadline_monotonic_ns")
        reason = record.get("deadline_reason")
        if type(deadline_ns) is not int or reason not in {
            "attempt_deadline",
            "run_budget",
        }:
            raise MeasurementError("sample deadline record is invalid")
        return ExecutionDeadline(deadline_ns, reason)  # type: ignore[arg-type]

    def _restore_active(
        self, sample_id: str, record: Mapping[str, object]
    ) -> dict[str, Any]:
        started_ns = record.get("started_monotonic_ns")
        if type(started_ns) is not int:
            raise MeasurementError(f"sample {sample_id} has no persisted start time")
        return {
            "started_monotonic_ns": started_ns,
            "events": list(record.get("timing_events", []))
            if isinstance(record.get("timing_events"), list)
            else [],
            "deadline": self._deadline_from_record(record),
        }

    def _collect_snapshot(self) -> dict[str, object]:
        started_ns = self._monotonic_ns()
        try:
            snapshot = self.snapshot_collector()
            if not isinstance(snapshot, Mapping):
                raise TypeError("snapshot collector must return an object")
            result: dict[str, object] = dict(snapshot)
        except Exception as error:
            result = {
                "status": "unavailable",
                "reason": "inventory_snapshot_failed",
                "error": f"{type(error).__name__}: {error}"[:500],
            }
        result["observer_started_at"] = self._wall_clock()
        result["observer_duration_ms"] = max(
            0, self._monotonic_ns() - started_ns
        ) / 1_000_000
        return result

    def _sample_id(self, slot: Mapping[str, object]) -> str:
        output_slot = slot.get("output_slot")
        if not isinstance(output_slot, str) or output_slot not in self._samples:
            raise MeasurementError("batch slot does not identify a planned sample")
        return output_slot

    def _write_sample(self, sample_id: str, updates: Mapping[str, object]) -> None:
        current = self.store.read_sample(self.plan.run_id, sample_id)
        values = {key: value for key, value in current.items() if key not in _RESERVED_SAMPLE_FIELDS}
        values.update(updates)
        self.store.write_sample(self.plan.run_id, sample_id, values)

    def _update_run_status(self, status: str, **values: object) -> None:
        self.manifest = self.store.update_manifest(
            self.plan.run_id,
            {"run_status": status, **values},
        )

    def _snapshots(self, record: Mapping[str, object]) -> dict[str, object]:
        snapshots = record.get("resource_snapshots")
        return dict(snapshots) if isinstance(snapshots, Mapping) else {}

    def _artifact(
        self,
        provenance: Mapping[str, object] | None,
    ) -> tuple[dict[str, object] | None, int | None]:
        value = provenance.get("artifact") if provenance is not None else None
        if not isinstance(value, Mapping):
            return None, None
        path_value = value.get("path")
        artifact: dict[str, object] = {
            key: value[key]
            for key in (
                "artifact_id",
                "path",
                "media_type",
                "format",
                "width",
                "height",
                "sha256",
                "content_sha256",
            )
            if key in value
        }
        size = next(
            (
                value[key]
                for key in ("byte_size", "size_bytes", "bytes")
                if type(value.get(key)) is int and value[key] >= 0
            ),
            None,
        )
        if isinstance(path_value, str):
            try:
                size = Path(path_value).stat().st_size
            except OSError:
                pass
        if size is not None:
            artifact["size_bytes"] = size
        return artifact, size if type(size) is int else None

    def _artifact_bytes(self) -> int:
        total = 0
        for record in self.store.list_samples(self.plan.run_id):
            value = record.get("artifact_bytes")
            if type(value) is int and value >= 0:
                total += value
        return total

    def _next_sample_allowance(self, slot: Mapping[str, object]) -> int:
        """Reserve one plausible encoded image before allowing another slot."""
        sample = self._samples.get(self._sample_id(slot))
        if sample is None:
            return 0
        observed_max = max(
            (
                value
                for record in self.store.list_samples(self.plan.run_id)
                if type(value := record.get("artifact_bytes")) is int and value >= 0
            ),
            default=0,
        )
        rgba_bytes = sample.request.width * sample.request.height * 4
        encoded_image_allowance = rgba_bytes + sample.request.height + 65_536
        return max(observed_max, encoded_image_allowance)

    def _reconcile_completed_storage_sample(
        self,
        next_slot: Mapping[str, object] | None,
    ) -> bool:
        """Recover an allowance check if a process stopped before its manifest update."""
        check = self.manifest.get("storage_budget_check")
        if not isinstance(check, Mapping):
            return False
        completed_sample_id = check.get("next_sample_id")
        if not isinstance(completed_sample_id, str) or not completed_sample_id:
            self.mark_unavailable("storage_budget_sample_id_missing")
            return True
        if next_slot is not None and completed_sample_id == self._sample_id(next_slot):
            return False

        actual_bytes = check.get("actual_sample_artifact_bytes")
        actual_total = check.get("actual_total_artifact_bytes")
        allowance = check.get("next_sample_allowance_bytes")
        sample_record = self.store.read_sample(self.plan.run_id, completed_sample_id)
        sample_status = sample_record.get("status")
        if sample_status in {"scheduled", "running"}:
            return False
        if type(actual_bytes) is not int:
            actual_bytes = sample_record.get("artifact_bytes")
        if (
            type(actual_bytes) is not int
            and sample_record.get("artifact") is None
            and sample_status in {"failed", "timed_out", "canceled"}
        ):
            actual_bytes = 0
        if type(actual_bytes) is not int or actual_bytes < 0:
            self._stop_reason = "artifact_size_unavailable"
            self._update_run_status(
                self._stop_reason,
                storage_budget_sample_id=completed_sample_id,
            )
            return True

        actual_total = self._artifact_bytes()
        overrun = (
            max(0, actual_bytes - allowance)
            if type(allowance) is int
            else None
        )
        recovered_check = {
            **check,
            "actual_sample_artifact_bytes": actual_bytes,
            "actual_total_artifact_bytes": actual_total,
        }
        if overrun is not None:
            recovered_check["sample_allowance_overrun_bytes"] = overrun
        self.manifest = self.store.update_manifest(
            self.plan.run_id,
            {
                "artifact_bytes": actual_total,
                "storage_budget_check": recovered_check,
            },
        )
        if actual_total > self.plan.artifact_limit_bytes:
            self._stop_reason = "artifact_limit_exceeded"
            self._update_run_status(
                self._stop_reason,
                artifact_limit_overrun_bytes=(
                    actual_total - self.plan.artifact_limit_bytes
                ),
            )
            return True
        if overrun is None:
            self.mark_unavailable("storage_allowance_unavailable")
            return True
        if overrun > 0:
            self._stop_reason = "artifact_allowance_exceeded"
            self._update_run_status(
                self._stop_reason,
                artifact_allowance_overrun_bytes=overrun,
            )
            return True
        return False

    @staticmethod
    def _event_time(events: list[dict[str, object]], name: str) -> int | None:
        return next(
            (
                int(event["monotonic_ns"])
                for event in reversed(events)
                if event.get("event") == name
                and type(event.get("monotonic_ns")) is int
            ),
            None,
        )

    @staticmethod
    def _event_detail(
        events: list[dict[str, object]], name: str, detail: str
    ) -> object:
        for event in reversed(events):
            value = event.get("details")
            if event.get("event") == name and isinstance(value, Mapping):
                return value.get(detail)
        return None

    def _timings(
        self,
        events: list[dict[str, object]],
        started_ns: int,
    ) -> dict[str, float | None]:
        event_names = (
            "attempt_claimed",
            "child_launched",
            "supervisor_return",
            "backend_output_complete",
            "publication_entry",
            "writer_entry",
            "writer_exit",
            "publication_return",
            "durable_terminal",
        )
        points = {name: self._event_time(events, name) for name in event_names}
        points["sample_started"] = started_ns

        def duration(start: str, end: str) -> float | None:
            first, last = points.get(start), points.get(end)
            if first is None or last is None or last < first:
                return None
            return (last - first) / 1_000_000_000

        publish_before = duration("publication_entry", "writer_entry")
        publish_after = duration("writer_exit", "publication_return")
        publisher_overhead = (
            None
            if publish_before is None or publish_after is None
            else publish_before + publish_after
        )
        backend_duration = self._event_detail(
            events, "supervisor_return", "supervised_backend_duration_seconds"
        )
        if not isinstance(backend_duration, (int, float)):
            backend_duration = duration("child_launched", "supervisor_return")
        return {
            "queue_wait": duration("sample_started", "attempt_claimed"),
            "service_preparation": duration("attempt_claimed", "child_launched"),
            "supervised_backend_invocation": (
                float(backend_duration) if backend_duration is not None else None
            ),
            "output_validation_and_copy": duration(
                "supervisor_return", "backend_output_complete"
            ),
            "publisher_overhead": publisher_overhead,
            "end_to_end": duration("sample_started", "durable_terminal"),
        }
