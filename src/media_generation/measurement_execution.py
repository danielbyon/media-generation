"""Record sample timing and host snapshots around durable generation slots."""

from __future__ import annotations

import csv
import math
import os
import time
from collections.abc import Callable, Mapping
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .batch_execution_observer import BatchExecutionContext
from .execution_deadline import ExecutionDeadline
from .inventory import InventoryOptions, collect_inventory
from .inventory.manifest import parse_manifest
from .inventory.probes import LocalObservationSource, ProbeLedger, ProbeSpec
from .inventory.schema import InventoryValidationError, Observation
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


def collect_environment_snapshot(
    output_directory: Path,
    inventory_manifest_path: Path | None = None,
) -> dict[str, object]:
    """Collect bounded host and opt-in accelerator observations for a sample."""
    result = collect_inventory(
        InventoryOptions(
            output_directory=output_directory,
            manifest_path=inventory_manifest_path,
        )
    )
    return {
        "status": "collected",
        "collector": "media_generation.measurement_execution.collect_environment_snapshot",
        "started_at": result.inventory["run"]["started_at"],
        "finished_at": result.inventory["run"]["finished_at"],
        "duration_ms": result.inventory["run"]["duration_ms"],
        "inventory_status": result.host_inventory_status,
        "host": result.inventory["host"],
        "environment_fingerprint": result.inventory["environment_fingerprint"],
        "probes": result.inventory["probes"],
        "system_load": _system_load_observation(),
        "accelerator_observations": _accelerator_observations(
            inventory_manifest_path
        ),
        "units": {
            "memory_fields_suffix_bytes": "bytes",
            "run_duration_ms": "milliseconds",
            "probe_duration_ms": "milliseconds",
        },
    }


def _system_load_observation() -> dict[str, object]:
    """Capture the platform load average with an explicit unsupported reason."""
    started = time.monotonic()
    observed_at = utc_timestamp()
    try:
        values = os.getloadavg()
    except (AttributeError, OSError) as error:
        return {
            "status": "unavailable",
            "reason": "unsupported_platform"
            if isinstance(error, AttributeError)
            else "load_average_unavailable",
            "source": "os.getloadavg",
            "observed_at": observed_at,
            "overhead_ms": int((time.monotonic() - started) * 1000),
            "unit": "runnable_processes",
        }
    return {
        "status": "ok",
        "values": {
            "1m": float(values[0]),
            "5m": float(values[1]),
            "15m": float(values[2]),
        },
        "source": "os.getloadavg",
        "observed_at": observed_at,
        "overhead_ms": int((time.monotonic() - started) * 1000),
        "unit": "runnable_processes",
    }


_ACCELERATOR_METRIC_UNITS = {
    "temperature": "C",
    "power": "W",
    "utilization": "percent",
    "memory_used": "MiB",
    "memory_total": "MiB",
    "memory_free": "MiB",
}


def _accelerator_observations(
    inventory_manifest_path: Path | None,
) -> dict[str, object]:
    """Query supported device telemetry only when its manifest policy opts in."""
    unavailable_reason = "inventory_manifest_not_supplied"
    if inventory_manifest_path is not None:
        try:
            policy = parse_manifest(inventory_manifest_path).policy
        except (OSError, ValueError, InventoryValidationError) as error:
            return _unavailable_accelerator_observations(
                "inventory_manifest_invalid",
                detail=f"{type(error).__name__}: {error}"[:300],
            )
        if not policy.device_queries:
            unavailable_reason = "disabled_by_policy"
        else:
            return _query_accelerator_observations(policy.timeout_seconds)
    return _unavailable_accelerator_observations(unavailable_reason)


def _unavailable_accelerator_observations(
    reason: str,
    *,
    detail: str | None = None,
    source: str | None = None,
    probe: Mapping[str, object] | None = None,
) -> dict[str, object]:
    """Return explicit per-metric reasons when device readings are unavailable."""
    probe_started_at = probe.get("started_at") if probe is not None else None
    observed_at = (
        probe_started_at if isinstance(probe_started_at, str) else utc_timestamp()
    )
    probe_duration = probe.get("duration_ms") if probe is not None else None
    overhead_ms = (
        probe_duration
        if type(probe_duration) is int and probe_duration >= 0
        else 0
    )
    observation_source = source or (
        "inventory_manifest.policy"
        if reason in {"disabled_by_policy", "inventory_manifest_not_supplied"}
        else "measurement.device_query"
    )
    status = (
        "skipped"
        if reason in {"disabled_by_policy", "inventory_manifest_not_supplied"}
        else "unavailable"
    )
    return {
        "status": status,
        "reason": reason,
        **({"detail": detail} if detail is not None else {}),
        **({"probe": dict(probe)} if probe is not None else {}),
        "accelerators": [],
        "metrics": {
            name: {
                "status": status,
                "reason": reason,
                "unit": unit,
                "source": observation_source,
                "observed_at": observed_at,
                "overhead_ms": overhead_ms,
            }
            for name, unit in _ACCELERATOR_METRIC_UNITS.items()
        },
    }


def _query_accelerator_observations(timeout_seconds: float) -> dict[str, object]:
    """Run one fixed, bounded vendor query and retain metric-level provenance."""
    ledger = ProbeLedger(LocalObservationSource())
    nvidia_path = ledger.which(
        ProbeSpec("measurement:nvidia-smi", "measurement-environment"),
        "nvidia-smi",
    )
    if nvidia_path.ok:
        command = [
            nvidia_path.text,
            "--query-gpu=temperature.gpu,power.draw,utilization.gpu,memory.used,memory.total,memory.free,name,pci.bus_id",
            "--format=csv,noheader,nounits",
        ]
        observation = ledger.run(
            ProbeSpec("measurement:nvidia-telemetry", "measurement-environment"),
            command,
            timeout_seconds=timeout_seconds,
            output_limit=32 * 1024,
        )
        if observation.ok:
            return _parse_nvidia_observations(ledger, observation)
        return _failed_accelerator_query(ledger, observation, "nvidia-smi")

    rocm_path = ledger.which(
        ProbeSpec("measurement:rocm-smi", "measurement-environment"), "rocm-smi"
    )
    if rocm_path.ok:
        command = [
            rocm_path.text,
            "--showtemp",
            "--showpower",
            "--showuse",
            "--showmemuse",
            "--showmeminfo",
            "vram",
            "--json",
        ]
        observation = ledger.run(
            ProbeSpec("measurement:rocm-telemetry", "measurement-environment"),
            command,
            timeout_seconds=timeout_seconds,
            output_limit=32 * 1024,
        )
        if observation.ok:
            return _parse_rocm_observations(ledger, observation)
        return _failed_accelerator_query(ledger, observation, "rocm-smi")
    amd_path = ledger.which(
        ProbeSpec("measurement:amd-smi", "measurement-environment"), "amd-smi"
    )
    if amd_path.ok:
        observation = ledger.run(
            ProbeSpec("measurement:amd-telemetry", "measurement-environment"),
            [amd_path.text, "metric", "--json"],
            timeout_seconds=timeout_seconds,
            output_limit=32 * 1024,
        )
        if observation.truncated and observation.status != "timeout":
            return _unavailable_accelerator_observations(
                "device_output_truncated", source="amd-smi", probe=_probe_dict(ledger)
            )
        if not observation.ok:
            return _failed_accelerator_query(ledger, observation, "amd-smi")
        return _parse_amd_smi_observations(ledger, observation)
    return _unavailable_accelerator_observations("supported_query_tool_unavailable")


def _probe_provenance(ledger: ProbeLedger) -> tuple[str, int]:
    record = ledger.records[-1]
    return record.started_at, record.duration_ms


def _parse_nvidia_observations(
    ledger: ProbeLedger, observation: Observation
) -> dict[str, object]:
    rows: list[dict[str, object]] = []
    try:
        parsed_rows = list(csv.reader(observation.text.splitlines()))
    except csv.Error:
        return _unavailable_accelerator_observations(
            "malformed_device_output",
            source="nvidia-smi",
            probe=_probe_dict(ledger),
        )
    observed_at, overhead_ms = _probe_provenance(ledger)
    for index, fields in enumerate(parsed_rows):
        if len(fields) != 8:
            continue
        metrics: dict[str, object] = {}
        names = (
            "temperature",
            "power",
            "utilization",
            "memory_used",
            "memory_total",
            "memory_free",
        )
        units = ("C", "W", "percent", "MiB", "MiB", "MiB")
        for metric, raw_value, metric_unit in zip(names, fields[:6], units, strict=True):
            metrics[metric] = _parsed_device_metric(
                raw_value,
                unit=metric_unit,
                source="nvidia-smi",
                observed_at=observed_at,
                overhead_ms=overhead_ms,
            )
        rows.append(
            {
                "device_id": fields[7].strip() or f"nvidia:{index}",
                "name": fields[6].strip() or "nvidia-smi",
                "source": "nvidia-smi",
                "metrics": metrics,
            }
        )
    if not rows:
        return _unavailable_accelerator_observations(
            "malformed_device_output",
            source="nvidia-smi",
            probe=_probe_dict(ledger),
        )
    return {"status": "ok", "accelerators": rows, "probe": _probe_dict(ledger)}


def _parse_rocm_observations(
    ledger: ProbeLedger, observation: Observation
) -> dict[str, object]:
    import json

    try:
        payload = json.loads(observation.text)
    except json.JSONDecodeError:
        return _unavailable_accelerator_observations(
            "malformed_device_output",
            source="rocm-smi",
            probe=_probe_dict(ledger),
        )
    if not isinstance(payload, Mapping):
        return _unavailable_accelerator_observations(
            "malformed_device_output",
            source="rocm-smi",
            probe=_probe_dict(ledger),
        )
    observed_at, overhead_ms = _probe_provenance(ledger)
    rows: list[dict[str, object]] = []
    for device_id, raw in payload.items():
        if not isinstance(raw, Mapping):
            continue
        fields = {str(key).casefold(): value for key, value in raw.items()}
        raw_values = {
            "temperature": _first_device_value(fields, ("temperature", "(c)")),
            "power": _first_device_value(fields, ("power", "(w)")),
            "utilization": _first_device_value(fields, ("gpu use", "gpu utilization")),
            "memory_used": _first_device_value(fields, ("vram total used memory",)),
            "memory_total": _first_device_value(fields, ("vram total memory",)),
        }
        total = _number_or_none(raw_values["memory_total"])
        used = _number_or_none(raw_values["memory_used"])
        raw_values["memory_total"] = (
            total / (1024 * 1024) if total is not None else None
        )
        raw_values["memory_used"] = (
            used / (1024 * 1024) if used is not None else None
        )
        raw_values["memory_free"] = (
            (total - used) / (1024 * 1024)
            if total is not None and used is not None and total >= used
            else None
        )
        metrics = {
            metric: _parsed_device_metric(
                value,
                unit="MiB" if metric.startswith("memory_") else _ACCELERATOR_METRIC_UNITS[metric],
                source="rocm-smi",
                observed_at=observed_at,
                overhead_ms=overhead_ms,
            )
            for metric, value in raw_values.items()
        }
        rows.append(
            {
                "device_id": str(device_id),
                "name": str(fields.get("card series") or fields.get("card model") or device_id),
                "source": "rocm-smi",
                "metrics": metrics,
            }
        )
    if not rows:
        return _unavailable_accelerator_observations(
            "accelerator_not_reported",
            source="rocm-smi",
            probe=_probe_dict(ledger),
        )
    return {"status": "ok", "accelerators": rows, "probe": _probe_dict(ledger)}


def _parse_amd_smi_observations(
    ledger: ProbeLedger, observation: Observation
) -> dict[str, object]:
    """Parse the AMD SMI metric JSON and retain the vendor field for each reading."""
    import json

    source = "amd-smi"
    probe = _probe_dict(ledger)
    try:
        payload = json.loads(observation.text)
    except (ValueError, RecursionError):
        payload = None
    devices = payload.get("gpu_data") if isinstance(payload, Mapping) else None
    if not isinstance(devices, list):
        return _unavailable_accelerator_observations(
            "malformed_device_output", source=source, probe=probe
        )

    # AMD SMI's VRAM fields divide bytes by 1024² before labeling the result MB.
    fields = {
        "temperature": ("temperature", "edge", "C"),
        "power": ("power", "socket_power", "W"),
        "utilization": ("usage", "gfx_activity", "%"),
        "memory_used": ("mem_usage", "used_vram", "MB"),
        "memory_total": ("mem_usage", "total_vram", "MB"),
        "memory_free": ("mem_usage", "free_vram", "MB"),
    }
    observed_at, overhead_ms = _probe_provenance(ledger)
    rows: list[dict[str, object]] = []
    ordinals: set[int] = set()
    for device in devices:
        ordinal = device.get("gpu") if isinstance(device, Mapping) else None
        if type(ordinal) is not int or ordinal < 0 or ordinal in ordinals:
            return _unavailable_accelerator_observations(
                "malformed_device_output", source=source, probe=probe
            )
        ordinals.add(ordinal)
        metrics: dict[str, object] = {}
        for name, (group, field, expected_unit) in fields.items():
            section = device.get(group)
            reading = section.get(field) if isinstance(section, Mapping) else None
            reported_unit = reading.get("unit") if isinstance(reading, Mapping) else None
            value = reading.get("value") if isinstance(reading, Mapping) else reading
            if value is not None and type(value) not in (int, float):
                value = "N/A"
            if name == "utilization" and type(value) in (int, float) and not 0 <= value <= 100:
                value = "N/A"
            metric = _parsed_device_metric(
                value,
                unit=_ACCELERATOR_METRIC_UNITS[name],
                source=source,
                observed_at=observed_at,
                overhead_ms=overhead_ms,
            )
            if reported_unit != expected_unit and (
                reported_unit is not None or metric["status"] == "ok"
            ):
                metric.update(status="unavailable", reason="unsupported_unit")
                metric.pop("value", None)
            metric["field"] = f"{group}.{field}"
            if isinstance(reported_unit, str):
                metric["reported_unit"] = reported_unit
            metrics[name] = metric
        rows.append(
            {
                "device_id": f"amd-smi:{ordinal}",
                "name": f"AMD SMI GPU {ordinal}",
                "source": source,
                "metrics": metrics,
            }
        )
    if not rows:
        return _unavailable_accelerator_observations(
            "accelerator_not_reported", source=source, probe=probe
        )
    return {"status": "ok", "accelerators": rows, "probe": probe}


def _first_device_value(
    fields: Mapping[str, object], fragments: tuple[str, ...]
) -> object | None:
    return next(
        (value for key, value in fields.items() if all(part in key for part in fragments)),
        None,
    )


def _number_or_none(value: object) -> float | None:
    try:
        return float(str(value).strip().removesuffix("%").strip())
    except (TypeError, ValueError):
        return None


def _parsed_device_metric(
    raw_value: object,
    *,
    unit: str,
    source: str,
    observed_at: str,
    overhead_ms: int,
) -> dict[str, object]:
    value = _number_or_none(raw_value)
    if value is None or not math.isfinite(value) or value < 0:
        return {
            "status": "unavailable",
            "reason": "field_not_reported" if raw_value is None else "unsupported_value",
            "unit": unit,
            "source": source,
            "observed_at": observed_at,
            "overhead_ms": overhead_ms,
        }
    return {
        "status": "ok",
        "value": value,
        "unit": unit,
        "source": source,
        "observed_at": observed_at,
        "overhead_ms": overhead_ms,
    }


def _failed_accelerator_query(
    ledger: ProbeLedger, observation: Observation, source: str
) -> dict[str, object]:
    probe = _probe_dict(ledger)
    reason = observation.reason or observation.status
    return {
        "status": "unavailable",
        "reason": reason,
        "probe": probe,
        "accelerators": [],
        "metrics": {
            metric: {
                "status": "unavailable",
                "reason": reason,
                "source": source,
                "observed_at": probe["started_at"],
                "overhead_ms": probe["duration_ms"],
                "unit": unit,
            }
            for metric, unit in _ACCELERATOR_METRIC_UNITS.items()
        },
    }


def _probe_dict(ledger: ProbeLedger) -> dict[str, object]:
    record = ledger.records[-1]
    return {
        "probe_id": record.probe_id,
        "status": record.status,
        "source": record.source,
        "started_at": record.started_at,
        "duration_ms": record.duration_ms,
        "reason": record.reason,
    }


def evaluate_pilot_gate(
    plan: MeasurementPlan,
    store: MeasurementRunStore,
    *,
    require_complete: bool = True,
) -> dict[str, object]:
    """Require successful authoritative smoke outcomes before measured slots."""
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
                    "sample_status": status,
                    "execution_status": record.get("execution_status"),
                    "coordinator_state": record.get("coordinator_state"),
                    "pilot_sample_limit_seconds": plan.pilot_sample_limit_seconds,
                    "samples": samples,
                }
            continue
        execution_status = record.get("execution_status")
        coordinator_state = record.get("coordinator_state")
        if (
            status != "succeeded"
            or execution_status != "succeeded"
            or coordinator_state != "succeeded"
        ):
            return {
                "status": "evidence_unavailable",
                "reason": (
                    "pilot_sample_incomplete"
                    if status in {"scheduled", "running"}
                    else "pilot_sample_not_successful"
                ),
                "sample_id": sample.sample_id,
                "sample_status": status,
                "execution_status": execution_status,
                "coordinator_state": coordinator_state,
                "pilot_sample_limit_seconds": plan.pilot_sample_limit_seconds,
                "samples": samples,
            }
        timings = record.get("timings_seconds")
        duration_seconds = (
            timings.get("end_to_end") if isinstance(timings, Mapping) else None
        )
        if (
            not isinstance(duration_seconds, (int, float))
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
                "execution_status": execution_status,
                "coordinator_state": coordinator_state,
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
            systemic_stop = self._repeated_systemic_failure_stop(slot)
            if systemic_stop is not None:
                uncertain = (
                    systemic_stop.get("classification")
                    == "termination_or_ownership_uncertain"
                )
                self._stop_reason = (
                    "termination_or_ownership_uncertain"
                    if uncertain
                    else "systemic_failure_stop"
                )
                self.manifest = self.store.update_manifest(
                    self.plan.run_id,
                    {
                        "run_status": "attention_required",
                        "stop_reason": self._stop_reason,
                    },
                )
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

    def _repeated_systemic_failure_stop(
        self, slot: Mapping[str, object]
    ) -> dict[str, object] | None:
        """Rebuild a same-class backend failure streak from earlier sidecars."""
        current_id = self._sample_id(slot)
        current_index = next(
            (index for index, sample in enumerate(self.plan.samples) if sample.sample_id == current_id),
            None,
        )
        if current_index is None:
            return None

        streak: list[str] = []
        classification: str | None = None
        for sample in reversed(self.plan.samples[:current_index]):
            record = self.store.read_sample(self.plan.run_id, sample.sample_id)
            status = record.get("status")
            if status in {
                "attention_required",
                "deadline_termination_uncertain",
                "measurement_unavailable",
                "record_missing",
                "record_invalid",
            }:
                return {
                    "classification": "termination_or_ownership_uncertain",
                    "consecutive_count": len(streak),
                    "sample_ids": list(reversed(streak)),
                    "blocking_sample_id": sample.sample_id,
                }
            if (
                status in {"failed", "timed_out"}
                and isinstance(record.get("attempt_id"), str)
                and bool(record.get("attempt_id"))
                and (
                    record.get("execution_status") == "ambiguous"
                    or record.get("coordinator_state") == "attention_required"
                    or record.get("termination_proven") is not True
                    or record.get("process_group_terminated") is False
                )
            ):
                return {
                    "classification": "termination_or_ownership_uncertain",
                    "consecutive_count": len(streak),
                    "sample_ids": list(reversed(streak)),
                    "blocking_sample_id": sample.sample_id,
                }
            candidate = self._systemic_failure_class(record)
            if candidate is None or status != "failed":
                break
            if classification is None:
                classification = candidate
            elif candidate != classification:
                break
            streak.append(sample.sample_id)
            if len(streak) == 2:
                return {
                    "classification": classification,
                    "consecutive_count": len(streak),
                    "sample_ids": list(reversed(streak)),
                }
        return None

    @staticmethod
    def _systemic_failure_class(record: Mapping[str, object]) -> str | None:
        """Name only backend failures supported by existing attempt evidence."""
        message = record.get("failure_message")
        if message == "execution_preparation_failed: engine_launch_failed":
            return "engine_launch_failed"
        failure_class = record.get("failure_class")
        termination_messages = {
            "retryable": "execution_retryable",
            "crash": "worker process ended after adapter termination evidence was validated",
        }
        if (
            record.get("execution_status") in {"queued", "failed"}
            and isinstance(record.get("attempt_id"), str)
            and bool(record.get("attempt_id"))
            and record.get("termination_proven") is True
            and record.get("process_group_terminated") is True
            and failure_class in termination_messages
            and message == termination_messages[failure_class]
        ):
            return f"backend_termination_{failure_class}"
        return None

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
        if not isinstance(error_message, str) and isinstance(execution, Mapping):
            error_message = execution.get("failure_message")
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
            "failure_class": latest_attempt.get("failure_class"),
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
