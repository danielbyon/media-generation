"""Run and resume opt-in performance measurements through durable generation batches."""

from __future__ import annotations

import json
import re
import subprocess
import sys
import time
from collections.abc import Callable, Mapping
from pathlib import Path

from .admission import (
    AdmissionProfile,
    WorkloadDemand,
    evaluate_admission,
    is_lightweight_cpu_adapter,
    parse_workload_demand,
)
from .batch_execution import GenerationBatchService
from .engine import NATIVE_IMAGE_ADAPTER_ID
from .measurement_execution import (
    MeasurementExecutionObserver,
    collect_environment_snapshot,
    evaluate_pilot_gate,
    utc_timestamp,
)
from .measurement_report import build_measurement_report
from .measurement_runs import MeasurementError, MeasurementPlan, MeasurementRunStore
from .service import GenerationService

_NONRESUMABLE_RUN_STATUSES = {
    "attention_required",
    "measurement_unavailable",
    "artifact_limit_exceeded",
    "artifact_limit_reached",
    "artifact_allowance_exceeded",
    "artifact_size_unavailable",
    "run_budget_exhausted",
    "pilot_threshold_exceeded",
    "complete",
    "complete_with_failures",
}
_TERMINAL_SAMPLE_STATUSES = {
    "succeeded",
    "failed",
    "timed_out",
    "deadline_termination_uncertain",
    "attention_required",
    "canceled",
    "measurement_unavailable",
}
_TERMINAL_EXECUTION_STATUSES = {"succeeded", "failed", "canceled", "ambiguous"}


def read_boot_id() -> str:
    """Return an identity for this operating-system boot session."""
    if sys.platform.startswith("linux"):
        try:
            value = Path("/proc/sys/kernel/random/boot_id").read_text(
                encoding="ascii"
            ).strip()
        except OSError as error:
            raise MeasurementError(f"cannot read the Linux boot identifier: {error}") from error
        if value:
            return f"linux:{value}"
        raise MeasurementError("the Linux boot identifier is empty")
    if sys.platform == "darwin":
        try:
            result = subprocess.run(
                ["sysctl", "-n", "kern.boottime"],
                check=True,
                capture_output=True,
                text=True,
                timeout=2,
            )
        except (OSError, subprocess.SubprocessError) as error:
            raise MeasurementError(f"cannot read the macOS boot identifier: {error}") from error
        match = re.search(r"sec\s*=\s*(\d+).*?usec\s*=\s*(\d+)", result.stdout)
        if match is not None:
            return f"darwin:{match.group(1)}:{match.group(2)}"
        raise MeasurementError("the macOS boot identifier has an unsupported format")
    raise MeasurementError(f"boot identity is unsupported on {sys.platform}")


def _parse_plan_demands(
    plan: MeasurementPlan,
) -> dict[str, WorkloadDemand]:
    """Validate each workload demand before a run ID is reserved."""
    return {
        sample.request.output_slot: parse_workload_demand(sample.workload_demand)
        for sample in plan.samples
    }


class MeasurementRunner:
    """Manage measurement manifests and delegate execution to generation batches."""

    def __init__(
        self,
        *,
        store: MeasurementRunStore,
        database_path: Path,
        output_directory: Path,
        adapter: object,
        admission_profile: AdmissionProfile,
        boot_id: str | None = None,
        monotonic_ns: Callable[[], int] = time.monotonic_ns,
        wall_clock: Callable[[], str] = utc_timestamp,
        snapshot_collector: Callable[[], Mapping[str, object]] | None = None,
        inventory_manifest_path: Path | None = None,
    ) -> None:
        self.store = store
        self.database_path = Path(database_path).expanduser().resolve()
        self.output_directory = Path(output_directory).expanduser().resolve()
        self._boot_id = boot_id
        self._monotonic_ns = monotonic_ns
        self._wall_clock = wall_clock
        self._snapshot_collector = snapshot_collector
        self.inventory_manifest_path = (
            Path(inventory_manifest_path).expanduser().resolve()
            if inventory_manifest_path is not None
            else None
        )
        self.service = GenerationService(
            self.database_path,
            self.output_directory,
            adapter=adapter,  # type: ignore[arg-type]
            admission_profile=admission_profile,
        )
        if self.service.adapter.adapter_id != NATIVE_IMAGE_ADAPTER_ID:
            raise MeasurementError(
                "measurement deadlines require the native image adapter"
            )
        self.batches = GenerationBatchService(self.service)

    def run(self, plan: MeasurementPlan) -> dict[str, object]:
        """Persist a new run before submitting its one-attempt generation batch."""
        if not isinstance(plan, MeasurementPlan):
            raise MeasurementError("run requires a validated measurement plan")
        workload_demands = _parse_plan_demands(plan)
        manifest = self.store.create(
            plan,
            execution_identity=self.service.execution_identity,
            boot_id=self._current_boot_id(),
            now_monotonic_ns=self._monotonic_ns(),
            created_at=self._wall_clock(),
        )
        manifest = self.store.update_manifest(
            plan.run_id,
            {
                "environment_inventory_manifest_path": (
                    str(self.inventory_manifest_path)
                    if self.inventory_manifest_path is not None
                    else None
                )
            },
        )
        admission_preflight = self._admission_preflight(plan, workload_demands)
        manifest = self.store.update_manifest(
            plan.run_id, {"admission_preflight": admission_preflight}
        )
        if admission_preflight["status"] == "blocked":
            self.store.update_manifest(
                plan.run_id,
                {
                    "run_status": "attention_required",
                    "stop_reason": "admission_preflight_blocked",
                    "finished_at": self._wall_clock(),
                },
            )
            return self.report(plan.run_id)
        return self._execute(
            plan, manifest, resume=False, workload_demands=workload_demands
        )

    def _admission_preflight(
        self,
        plan: MeasurementPlan,
        workload_demands: Mapping[str, WorkloadDemand],
    ) -> dict[str, object]:
        """Record capacity decisions for every planned workload/profile cell."""
        cells: dict[tuple[str, str], WorkloadDemand] = {}
        for sample in plan.samples:
            key = (sample.workload_id, sample.profile_id)
            cells.setdefault(key, workload_demands[sample.request.output_slot])

        decisions: list[dict[str, object]] = []
        allow_not_required = is_lightweight_cpu_adapter(self.service.adapter)
        blocked = False
        accepted_statuses = {"queued", "not_required"}
        for (workload_id, profile_id), demand in sorted(cells.items()):
            decision = evaluate_admission(
                self.service.admission_profile,
                demand,
                allow_not_required=allow_not_required,
            )
            blocked = blocked or decision.status not in accepted_statuses
            decisions.append(
                {
                    "workload_id": workload_id,
                    "profile_id": profile_id,
                    "decision": decision.to_dict(),
                }
            )
        return {"status": "blocked" if blocked else "ready", "cells": decisions}

    @staticmethod
    def _admission_preflight_state(
        plan: MeasurementPlan, evidence: object
    ) -> str:
        """Validate that persisted admission evidence covers every plan cell."""
        if not isinstance(evidence, Mapping):
            return "incomplete"
        status = evidence.get("status")
        if status == "blocked":
            return "blocked"
        if status != "ready":
            return "incomplete"

        expected = {
            (sample.workload_id, sample.profile_id) for sample in plan.samples
        }
        cells = evidence.get("cells")
        if not isinstance(cells, list):
            return "incomplete"
        recorded: set[tuple[str, str]] = set()
        for cell in cells:
            if not isinstance(cell, Mapping):
                return "incomplete"
            workload_id = cell.get("workload_id")
            profile_id = cell.get("profile_id")
            decision = cell.get("decision")
            if (
                not isinstance(workload_id, str)
                or not isinstance(profile_id, str)
                or not isinstance(decision, Mapping)
            ):
                return "incomplete"
            key = (workload_id, profile_id)
            if key not in expected or key in recorded:
                return "incomplete"
            if decision.get("status") not in {"queued", "not_required"}:
                return "blocked"
            recorded.add(key)
        return "ready" if recorded == expected else "incomplete"

    def resume(
        self,
        run_id: str,
        *,
        continue_after_pilot: bool = False,
    ) -> dict[str, object]:
        """Continue a same-boot run without resetting its deadlines."""
        manifest = self.store.load(run_id)
        saved_manifest_path = manifest.get("environment_inventory_manifest_path")
        if self.inventory_manifest_path is not None:
            if saved_manifest_path != str(self.inventory_manifest_path):
                raise MeasurementError(
                    "inventory manifest differs from the frozen measurement run"
                )
        elif isinstance(saved_manifest_path, str) and saved_manifest_path:
            self.inventory_manifest_path = Path(saved_manifest_path)
        if manifest.get("run_status") in _NONRESUMABLE_RUN_STATUSES:
            return self.report(run_id)
        if manifest.get("run_status") == "pilot_review_required" and not continue_after_pilot:
            return self.report(run_id)
        if continue_after_pilot and manifest.get("run_status") != "pilot_review_required":
            raise MeasurementError("run is not waiting for pilot continuation")
        plan = self._plan_from_manifest(manifest)
        workload_demands = _parse_plan_demands(plan)
        try:
            remaining = self.store.remaining_run_budget_ns(
                manifest,
                boot_id=self._current_boot_id(),
                now_monotonic_ns=self._monotonic_ns(),
            )
        except MeasurementError as error:
            self.store.update_manifest(
                run_id,
                {"run_status": "attention_required", "resume_blocker": str(error)},
            )
            return self.report(run_id)
        if self._canonical(self.service.execution_identity) != self._canonical(
            manifest.get("execution_identity")
        ):
            self.store.update_manifest(
                run_id,
                {
                    "run_status": "attention_required",
                    "resume_blocker": "execution_identity_changed",
                },
            )
            return self.report(run_id)

        batch_id = manifest.get("batch_id")
        if isinstance(batch_id, str) and batch_id:
            mismatch = self._reconcile_batch(plan, batch_id)
            if mismatch is not None:
                self.store.update_manifest(
                    run_id,
                    {"run_status": "attention_required", "resume_blocker": mismatch},
                )
                return self.report(run_id)
        if remaining == 0:
            has_inflight_sample = any(
                record.get("status") == "running"
                for record in self.store.list_samples(run_id)
            )
            if isinstance(batch_id, str) and batch_id and has_inflight_sample:
                return self._execute(
                    plan, manifest, resume=True, workload_demands=workload_demands
                )
            observer = self._execution_observer(plan, manifest)
            observer.reconcile_completed_storage()
            if (
                observer.unavailable_reason is not None
                or observer.stop_reason == "artifact_size_unavailable"
            ):
                run_status = "attention_required"
            else:
                run_status = observer.stop_reason or "run_budget_exhausted"
            self.store.update_manifest(
                run_id,
                {"run_status": run_status, "resume_blocker": None},
            )
            return self.report(run_id)
        if not (isinstance(batch_id, str) and batch_id):
            preflight = manifest.get("admission_preflight")
            preflight_state = self._admission_preflight_state(plan, preflight)
            if preflight_state == "incomplete":
                preflight = self._admission_preflight(plan, workload_demands)
                manifest = self.store.update_manifest(
                    run_id, {"admission_preflight": preflight}
                )
                preflight_state = self._admission_preflight_state(plan, preflight)
            if preflight_state != "ready":
                self.store.update_manifest(
                    run_id,
                    {
                        "run_status": "attention_required",
                        "stop_reason": "admission_preflight_blocked",
                        "finished_at": self._wall_clock(),
                    },
                )
                return self.report(run_id)
        if continue_after_pilot:
            pilot_gate = evaluate_pilot_gate(plan, self.store)
            if pilot_gate.get("status") == "evidence_unavailable":
                self.store.update_manifest(
                    run_id,
                    {
                        "run_status": "measurement_unavailable",
                        "resume_blocker": "pilot_evidence_unavailable",
                        "pilot_gate": pilot_gate,
                    },
                )
                return self.report(run_id)
            if pilot_gate.get("status") == "threshold_exceeded":
                self.store.update_manifest(
                    run_id,
                    {
                        "run_status": "pilot_threshold_exceeded",
                        "stop_reason": "pilot_threshold_exceeded",
                        "pilot_gate": pilot_gate,
                    },
                )
                return self.report(run_id)
            manifest = self.store.update_manifest(
                run_id,
                {
                    "run_status": "running",
                    "pilot_gate": {
                        **pilot_gate,
                        "status": "continuation_approved",
                        "continued_at": self._wall_clock(),
                    },
                    "resume_blocker": None,
                },
            )
        return self._execute(
            plan, manifest, resume=True, workload_demands=workload_demands
        )

    def report(self, run_id: str) -> dict[str, object]:
        """Build a report from run sidecars and its durable generation batch."""
        return build_measurement_report(
            store=self.store,
            run_id=run_id,
            database_path=self.database_path,
            output_directory=self.output_directory,
        )

    def _execution_observer(
        self,
        plan: MeasurementPlan,
        manifest: Mapping[str, object],
    ) -> MeasurementExecutionObserver:
        """Create the observer that persists one run's execution evidence."""
        return MeasurementExecutionObserver(
            store=self.store,
            plan=plan,
            manifest=manifest,
            service=self.service,
            snapshot_collector=self._snapshot_collector
            or (
                lambda: collect_environment_snapshot(
                    self.output_directory, self.inventory_manifest_path
                )
            ),
            monotonic_ns=self._monotonic_ns,
            wall_clock=self._wall_clock,
        )

    def _execute(
        self,
        plan: MeasurementPlan,
        manifest: Mapping[str, object],
        *,
        resume: bool,
        workload_demands: Mapping[str, WorkloadDemand],
    ) -> dict[str, object]:
        observer = self._execution_observer(plan, manifest)
        demands = dict(workload_demands)
        try:
            batch_id = manifest.get("batch_id")
            if resume and isinstance(batch_id, str) and batch_id:
                batch_report = self.batches.resume(
                    batch_id,
                    workload_demands=demands,
                    observer=observer,
                )
            else:
                batch_report = self.batches.submit(
                    str(manifest["batch_key"]),
                    [sample.request for sample in plan.samples],
                    workload_demands=demands,
                    max_attempts=1,
                    observer=observer,
                )
        except Exception as error:
            try:
                self.store.update_manifest(
                    plan.run_id,
                    {
                        "run_status": "attention_required",
                        "run_error": f"{type(error).__name__}: {error}"[:500],
                    },
                )
            except Exception:
                pass
            raise

        records = self.store.list_samples(plan.run_id)
        statuses = [str(record.get("status", "unknown")) for record in records]
        pending = any(
            status not in _TERMINAL_SAMPLE_STATUSES
            for status in statuses
        )
        if not pending:
            observer.reconcile_completed_storage()
        attention = any(
            status in {"deadline_termination_uncertain", "attention_required", "measurement_unavailable", "record_missing", "record_invalid"}
            for status in statuses
        ) or (
            batch_report.get("requires_attention") is True
            or observer.unavailable_reason is not None
            or observer.stop_reason
            in {
                "artifact_size_unavailable",
                "termination_or_ownership_uncertain",
                "systemic_failure_stop",
            }
        )
        if attention:
            run_status = "attention_required"
        elif observer.stop_reason is not None:
            run_status = observer.stop_reason
        elif pending:
            run_status = "partial"
        elif any(status in {"failed", "timed_out", "canceled"} for status in statuses):
            run_status = "complete_with_failures"
        else:
            run_status = "complete"
        update: dict[str, object] = {
            "run_status": run_status,
            "finished_at": self._wall_clock(),
            "batch_report_state": batch_report.get("report_state"),
        }
        if observer.stop_reason is not None:
            update["stop_reason"] = observer.stop_reason
        self.store.update_manifest(plan.run_id, update)
        return self.report(plan.run_id)

    def _reconcile_batch(self, plan: MeasurementPlan, batch_id: str) -> str | None:
        """Refuse resume when SQLite and sample sidecars disagree."""
        report = self.batches.report(batch_id)
        slots = report.get("slots")
        if not isinstance(slots, list):
            return "batch_slot_report_missing"
        database_by_slot = {
            str(slot.get("output_slot")): slot
            for slot in slots
            if isinstance(slot, Mapping) and isinstance(slot.get("output_slot"), str)
        }
        for sample, record in zip(plan.samples, self.store.list_samples(plan.run_id), strict=True):
            database_slot = database_by_slot.get(sample.sample_id)
            if database_slot is None:
                return f"batch_slot_missing:{sample.sample_id}"
            if record.get("status") in {"record_missing", "record_invalid"}:
                return f"measurement_record_unavailable:{sample.sample_id}"
            execution_status = database_slot.get("execution_status")
            sample_terminal = record.get("status") in _TERMINAL_SAMPLE_STATUSES
            database_terminal = execution_status in _TERMINAL_EXECUTION_STATUSES
            if sample_terminal != database_terminal:
                return f"sample_database_state_mismatch:{sample.sample_id}"
            if sample_terminal and database_terminal:
                measured_execution_status = record.get("execution_status")
                if measured_execution_status != execution_status:
                    return f"sample_database_outcome_mismatch:{sample.sample_id}"
            if database_slot.get("coordinator_state") == "attention_required":
                return f"batch_requires_attention:{sample.sample_id}"
        return None

    def _plan_from_manifest(self, manifest: Mapping[str, object]) -> MeasurementPlan:
        """Validate the frozen plan and reproduce its persisted sample order."""
        saved = manifest.get("plan")
        if not isinstance(saved, Mapping):
            raise MeasurementError("measurement run does not contain a plan")
        base = {key: value for key, value in saved.items() if key != "samples"}
        plan = MeasurementPlan.from_mapping(base)
        if self._canonical(plan.to_document()) != self._canonical(saved):
            raise MeasurementError("persisted sample schedule differs from its plan")
        return plan

    def _current_boot_id(self) -> str:
        return self._boot_id if self._boot_id is not None else read_boot_id()

    @staticmethod
    def _canonical(value: object) -> str:
        return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
