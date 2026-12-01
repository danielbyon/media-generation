from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

import media_generation.measurement_execution as execution_module
from media_generation.measurement_execution import (
    MeasurementExecutionObserver,
    collect_environment_snapshot,
    utc_timestamp,
)
from media_generation.measurement_runs import (
    MeasurementError,
    MeasurementPlan,
    MeasurementRunStore,
)
from test_measurement_runs import _plan_document


class _Service:
    def __init__(self, provenance: dict[str, object]) -> None:
        self.provenance = provenance

    def get_provenance(self, job_id: str) -> dict[str, object]:
        assert job_id == "job-1"
        return self.provenance


def _stub_inventory(monkeypatch) -> None:
    inventory = {
        "run": {
            "started_at": "2026-11-30T10:00:00Z",
            "finished_at": "2026-11-30T10:00:00Z",
            "duration_ms": 2,
        },
        "host": {},
        "environment_fingerprint": "sha256:host",
        "probes": [],
    }
    monkeypatch.setattr(
        execution_module,
        "collect_inventory",
        lambda options: SimpleNamespace(
            inventory=inventory,
            host_inventory_status="ok",
        ),
    )


def test_environment_snapshot_records_opt_in_device_metrics_and_load(
    tmp_path, monkeypatch
) -> None:
    from media_generation.inventory.schema import Observation

    class Source:
        def which(self, name):
            return Observation(
                status="ok" if name == "nvidia-smi" else "unavailable",
                text="/usr/bin/nvidia-smi" if name == "nvidia-smi" else "",
                reason=None if name == "nvidia-smi" else "binary_not_found",
            )

        def run(self, argv, *, timeout_seconds, output_limit):
            return Observation(
                status="ok",
                text="45, N/A, 72, 1024, 8192, 7168, Test GPU, 0000:01:00.0\n",
            )

    _stub_inventory(monkeypatch)
    monkeypatch.setattr(execution_module, "LocalObservationSource", Source)
    monkeypatch.setattr(
        execution_module,
        "parse_manifest",
        lambda path: SimpleNamespace(
            policy=SimpleNamespace(device_queries=True, timeout_seconds=2.0)
        ),
    )
    monkeypatch.setattr(execution_module.os, "getloadavg", lambda: (1.0, 2.0, 3.0))

    snapshot = collect_environment_snapshot(tmp_path, Path("/tmp/inventory.json"))

    assert snapshot["system_load"]["values"] == {"1m": 1.0, "5m": 2.0, "15m": 3.0}
    metrics = snapshot["accelerator_observations"]["accelerators"][0]["metrics"]
    assert metrics["temperature"]["value"] == 45.0
    assert metrics["temperature"]["unit"] == "C"
    assert metrics["power"]["status"] == "unavailable"
    assert metrics["power"]["reason"] == "unsupported_value"
    assert metrics["utilization"]["unit"] == "percent"
    assert metrics["memory_used"]["value"] == 1024.0
    assert metrics["memory_total"]["unit"] == "MiB"
    for observation in metrics.values():
        assert observation["source"] == "nvidia-smi"
        assert observation["observed_at"].endswith("Z")
        assert isinstance(observation["overhead_ms"], int)


@pytest.mark.parametrize(
    ("tool_name", "output"),
    [
        ("nvidia-smi", "malformed output\n"),
        ("rocm-smi", "{"),
        ("amd-smi", "{"),
        ("amd-smi", '{"gpu_data": {"gpu": 0}}'),
        ("amd-smi", '{"gpu_data": [{"gpu": "0"}]}'),
        pytest.param("amd-smi", "[" * 1500 + "]" * 1500, id="amd-smi-deep-json"),
        pytest.param("amd-smi", '{"gpu_data": [{"gpu": ' + "1" * 5000 + "}]}",
                     id="amd-smi-oversized-integer"),
    ],
)
def test_malformed_device_output_preserves_query_provenance(
    tmp_path, monkeypatch, tool_name, output
) -> None:
    from media_generation.inventory.schema import Observation

    class Source:
        def which(self, name):
            available = name == tool_name
            return Observation(
                status="ok" if available else "unavailable",
                text=f"/usr/bin/{name}" if available else "",
                reason=None if available else "binary_not_found",
            )

        def run(self, argv, *, timeout_seconds, output_limit):
            return Observation(status="ok", text=output)

    _stub_inventory(monkeypatch)
    monkeypatch.setattr(execution_module, "LocalObservationSource", Source)
    monkeypatch.setattr(
        execution_module,
        "parse_manifest",
        lambda path: SimpleNamespace(
            policy=SimpleNamespace(device_queries=True, timeout_seconds=2.0)
        ),
    )

    snapshot = collect_environment_snapshot(tmp_path, Path("/tmp/inventory.json"))

    observations = snapshot["accelerator_observations"]
    assert observations["reason"] == "malformed_device_output"
    probe = observations["probe"]
    assert probe["status"] == "ok"
    assert probe["source"]
    for metric in observations["metrics"].values():
        assert metric["source"] == tool_name
        assert metric["observed_at"] == probe["started_at"]
        assert metric["overhead_ms"] == probe["duration_ms"]


def test_environment_snapshot_explains_disabled_device_queries(tmp_path, monkeypatch) -> None:
    _stub_inventory(monkeypatch)

    def unexpected_source():
        raise AssertionError("device queries must remain disabled without a manifest")

    monkeypatch.setattr(execution_module, "LocalObservationSource", unexpected_source)
    snapshot = collect_environment_snapshot(tmp_path)

    observations = snapshot["accelerator_observations"]
    assert observations["status"] == "skipped"
    assert observations["reason"] == "inventory_manifest_not_supplied"
    assert observations["metrics"]["temperature"]["reason"] == (
        "inventory_manifest_not_supplied"
    )


def _stub_amd_smi(monkeypatch, observation, *, enabled=True):
    from media_generation.inventory.schema import Observation

    class Source:
        def which(self, name):
            assert enabled, "disabled policy must not look up a vendor tool"
            if name == "amd-smi":
                return Observation(status="ok", text="/opt/rocm/bin/amd-smi")
            return Observation(status="unavailable", reason="binary_not_found")

        def run(self, argv, *, timeout_seconds, output_limit):
            assert enabled, "disabled policy must not run a vendor tool"
            assert list(argv) == ["/opt/rocm/bin/amd-smi", "metric", "--json"]
            assert timeout_seconds == 2.0
            assert output_limit == 32 * 1024
            return observation

    _stub_inventory(monkeypatch)
    monkeypatch.setattr(execution_module, "LocalObservationSource", Source)
    monkeypatch.setattr(
        execution_module,
        "parse_manifest",
        lambda path: SimpleNamespace(
            policy=SimpleNamespace(device_queries=enabled, timeout_seconds=2.0)
        ),
    )


def test_amd_smi_snapshot_uses_captured_apex_metric_fields(tmp_path, monkeypatch):
    from media_generation.inventory.schema import Observation

    capture = Path(__file__).with_name("fixtures") / "amd-smi-metric-apex.json"
    _stub_amd_smi(monkeypatch, Observation(status="ok", text=capture.read_text()))

    observations = collect_environment_snapshot(
        tmp_path, tmp_path / "manifest.json"
    )["accelerator_observations"]

    assert observations["status"] == "ok"
    device, = observations["accelerators"]
    assert device["device_id"] == "amd-smi:0"
    expected = {
        "temperature": (40, "C", "temperature.edge", "C"),
        "power": (10, "W", "power.socket_power", "W"),
        "utilization": (0, "percent", "usage.gfx_activity", "%"),
        "memory_used": (365, "MiB", "mem_usage.used_vram", "MB"),
        "memory_total": (512, "MiB", "mem_usage.total_vram", "MB"),
        "memory_free": (147, "MiB", "mem_usage.free_vram", "MB"),
    }
    for name, (value, unit, field, reported_unit) in expected.items():
        assert device["metrics"][name] == {
            "status": "ok",
            "value": value,
            "unit": unit,
            "source": "amd-smi",
            "field": field,
            "reported_unit": reported_unit,
            "observed_at": observations["probe"]["started_at"],
            "overhead_ms": observations["probe"]["duration_ms"],
        }


def test_amd_smi_keeps_device_ordinals_and_unavailable_fields(tmp_path, monkeypatch):
    from media_generation.inventory.schema import Observation

    payload = {"gpu_data": [
        {"gpu": 2, "power": {"socket_power": {"value": 12, "unit": "mW"}},
         "mem_usage": {"used_gtt": {"value": 512, "unit": "MB"}}},
        {"gpu": 5, "temperature": {"edge": "N/A"},
         "power": {"socket_power": {"value": "N/A", "unit": "mW"}},
         "usage": {"gfx_activity": {"value": 115, "unit": "%"}}},
    ]}
    _stub_amd_smi(monkeypatch, Observation(status="ok", text=json.dumps(payload)))

    readings = collect_environment_snapshot(
        tmp_path, tmp_path / "manifest.json"
    )["accelerator_observations"]["accelerators"]

    first, second = readings
    assert (first["device_id"], second["device_id"]) == ("amd-smi:2", "amd-smi:5")
    assert first["metrics"]["power"]["reason"] == "unsupported_unit"
    assert first["metrics"]["memory_used"]["reason"] == "field_not_reported"
    assert second["metrics"]["temperature"]["reason"] == "unsupported_value"
    assert second["metrics"]["power"]["reason"] == "unsupported_unit"
    assert second["metrics"]["utilization"]["reason"] == "unsupported_value"


@pytest.mark.parametrize(
    ("status", "reason", "truncated", "expected"),
    [
        ("timeout", "timeout", False, "timeout"),
        ("error", "nonzero_exit", False, "nonzero_exit"),
        ("error", "nonzero_exit", True, "device_output_truncated"),
        ("timeout", "timeout", True, "timeout"),
        ("ok", None, True, "device_output_truncated"),
    ],
)
def test_amd_smi_query_failure_reports_reason(tmp_path, monkeypatch, status, reason,
                                             truncated, expected):
    from media_generation.inventory.schema import Observation

    _stub_amd_smi(monkeypatch, Observation(status=status, reason=reason, truncated=truncated))
    result = collect_environment_snapshot(
        tmp_path, tmp_path / "manifest.json"
    )["accelerator_observations"]

    assert result["status"] == "unavailable"
    assert result["reason"] == expected
    assert result["accelerators"] == []
    assert result["metrics"]["temperature"]["source"] == "amd-smi"
    assert result["metrics"]["temperature"]["observed_at"] == result["probe"]["started_at"]


def test_manifest_explicitly_disables_amd_smi_query(tmp_path, monkeypatch):
    _stub_amd_smi(monkeypatch, None, enabled=False)
    result = collect_environment_snapshot(
        tmp_path, tmp_path / "manifest.json"
    )["accelerator_observations"]

    assert result["status"] == "skipped"
    assert result["reason"] == "disabled_by_policy"


def _run(
    tmp_path: Path,
    *,
    provenance: dict[str, object] | None = None,
    artifact_limit_bytes: int = 1_073_741_824,
    run_budget_seconds: int = 129_600,
    monotonic_ns=lambda: 1_000,
    snapshot_collector=None,
):
    plan_document = _plan_document()
    plan_document["artifact_limit_bytes"] = artifact_limit_bytes
    plan_document["run_budget_seconds"] = run_budget_seconds
    plan = MeasurementPlan.from_mapping(plan_document)
    store = MeasurementRunStore(tmp_path / "runs")
    manifest = store.create(
        plan,
        execution_identity={"adapter_id": "stable-diffusion-cpp"},
        boot_id="boot-a",
        now_monotonic_ns=100,
        created_at="2026-11-30T10:00:00Z",
    )
    snapshots = iter(
        [
            {
                "status": "collected",
                "started_at": "2026-11-30T10:00:01Z",
                "finished_at": "2026-11-30T10:00:02Z",
                "duration_ms": 1000,
                "host": {"memory": {"system": {"available_bytes": 9000}}},
                "probes": [],
            },
            {
                "status": "collected",
                "started_at": "2026-11-30T10:01:01Z",
                "finished_at": "2026-11-30T10:01:02Z",
                "duration_ms": 1000,
                "host": {"memory": {"system": {"available_bytes": 8000}}},
                "probes": [],
            },
        ]
    )
    observer = MeasurementExecutionObserver(
        store=store,
        plan=plan,
        manifest=manifest,
        service=_Service(provenance or {}),
        snapshot_collector=lambda: next(snapshots),
        monotonic_ns=monotonic_ns,
        wall_clock=lambda: "2026-11-30T10:00:00Z",
    )
    if snapshot_collector is not None:
        observer.snapshot_collector = snapshot_collector
    return plan, store, observer


def test_observer_records_sample_phases_and_a_successful_artifact(tmp_path) -> None:
    plan, store, observer = _run(
        tmp_path,
        provenance={
            "status": "succeeded",
            "execution": {"status": "succeeded"},
            "attempt": {
                "attempt_id": "attempt-1",
                "termination_proven": True,
                "status": "succeeded",
            },
            "attempts": [
                {
                    "attempt_id": "attempt-1",
                    "termination_proven": True,
                    "status": "succeeded",
                }
            ],
            "artifact": {
                "artifact_id": "artifact-1",
                "path": "/tmp/result.png",
                "byte_size": 12,
                "sha256": "ab" * 32,
            },
        },
    )
    sample = plan.samples[0]
    context = observer.begin_slot(
        {"output_slot": sample.sample_id, "coordinator_state": "planned"}
    )
    assert context.execution_deadline is not None
    assert context.execution_deadline.deadline_monotonic_ns == 1_800_000_001_000

    observer.record("attempt_claimed", 2_000, {})
    observer.record("child_launched", 3_000, {})
    observer.record("supervisor_return", 4_000, {"process_group_terminated": True})
    observer.record("backend_output_complete", 5_000, {})
    observer.record("publication_entry", 6_000, {})
    observer.record("writer_entry", 7_000, {})
    observer.record("writer_exit", 8_000, {})
    observer.record("publication_return", 9_000, {})
    observer.record("durable_terminal", 10_000, {})

    may_continue = observer.finish_slot(
        {"output_slot": sample.sample_id, "service_job_id": "job-1"},
        {
            "output_slot": sample.sample_id,
            "service_job_id": "job-1",
            "coordinator_state": "succeeded",
        },
    )
    record = store.read_sample(plan.run_id, sample.sample_id)

    assert may_continue
    assert record["status"] == "succeeded"
    assert record["attempt_id"] == "attempt-1"
    assert record["artifact"]["artifact_id"] == "artifact-1"
    assert record["resource_snapshots"]["before"]["host"]["memory"]["system"]["available_bytes"] == 9000
    assert record["resource_snapshots"]["after"]["host"]["memory"]["system"]["available_bytes"] == 8000
    assert record["timings_seconds"]["queue_wait"] == pytest.approx(1e-6)
    assert record["timings_seconds"]["end_to_end"] == pytest.approx(9e-6)


def test_uncertain_deadline_termination_marks_attention_and_stops_scheduling(
    tmp_path,
) -> None:
    plan, store, observer = _run(
        tmp_path,
        provenance={
            "status": "ambiguous",
            "execution": {"status": "ambiguous"},
            "attempt": {
                "attempt_id": "attempt-1",
                "termination_proven": False,
                "status": "failed",
                "error_message": "execution_deadline_termination_unconfirmed",
            },
            "attempts": [
                {
                    "attempt_id": "attempt-1",
                    "termination_proven": False,
                    "status": "failed",
                    "error_message": "execution_deadline_termination_unconfirmed",
                }
            ],
        },
    )
    sample = plan.samples[0]
    context = observer.begin_slot({"output_slot": sample.sample_id})
    assert context.execution_deadline is not None
    context.execution_deadline.request_if_expired(
        now_ns=context.execution_deadline.deadline_monotonic_ns + 50_000_000
    )
    observer.record(
        "supervisor_return",
        context.execution_deadline.deadline_monotonic_ns + 75_000_000,
        {"process_group_terminated": False},
    )

    may_continue = observer.finish_slot(
        {"output_slot": sample.sample_id, "service_job_id": "job-1"},
        {
            "output_slot": sample.sample_id,
            "service_job_id": "job-1",
            "coordinator_state": "attention_required",
        },
    )

    record = store.read_sample(plan.run_id, sample.sample_id)
    assert not may_continue
    assert record["status"] == "deadline_termination_uncertain"
    assert record["termination_proven"] is False
    assert record["termination_overrun_seconds"] == pytest.approx(0.075)
    assert observer.should_stop_scheduling()


def test_durable_cancellation_wins_when_timeout_cleanup_is_also_recorded(
    tmp_path,
) -> None:
    plan, store, observer = _run(
        tmp_path,
        provenance={
            "execution": {"status": "canceled"},
            "attempt": {
                "attempt_id": "attempt-1",
                "termination_proven": True,
                "error_message": "generation canceled by request",
            },
        },
    )
    sample = plan.samples[0]
    slot = {"output_slot": sample.sample_id, "service_job_id": "job-1"}
    context = observer.begin_slot(slot)
    deadline = context.execution_deadline.deadline_monotonic_ns
    context.execution_deadline.request_if_expired(now_ns=deadline + 1)
    observer.record(
        "supervisor_return",
        deadline + 5_000_000,
        {"process_group_terminated": True},
    )

    observer.finish_slot(
        slot,
        {**slot, "coordinator_state": "canceled"},
    )

    record = store.read_sample(plan.run_id, sample.sample_id)
    assert record["status"] == "canceled"
    assert record["deadline_triggered"] is True
    assert record["termination_proven"] is True


def test_running_measurement_sidecar_does_not_skip_an_unsubmitted_slot(
    tmp_path,
) -> None:
    plan, store, observer = _run(tmp_path)
    sample = plan.samples[0]
    slot = {"output_slot": sample.sample_id}

    observer.begin_slot(slot)

    assert store.read_sample(plan.run_id, sample.sample_id)["status"] == "running"
    assert not observer.should_skip_slot(slot)
    assert not observer.should_stop_scheduling(slot)


def test_resumed_running_sample_keeps_its_original_deadline(tmp_path) -> None:
    plan, store, observer = _run(tmp_path)
    sample = plan.samples[0]
    first_context = observer.begin_slot({"output_slot": sample.sample_id})
    assert first_context.execution_deadline is not None
    original_deadline = first_context.execution_deadline.deadline_monotonic_ns

    resumed = MeasurementExecutionObserver(
        store=store,
        plan=plan,
        manifest=store.load(plan.run_id),
        service=_Service({}),
        snapshot_collector=lambda: pytest.fail("resume must retain the saved snapshot"),
        monotonic_ns=lambda: original_deadline + 100,
        wall_clock=lambda: "2026-11-30T10:05:00Z",
    )
    context = resumed.begin_slot({"output_slot": sample.sample_id})

    assert context.execution_deadline is not None
    assert context.execution_deadline.deadline_monotonic_ns == original_deadline
    record = store.read_sample(plan.run_id, sample.sample_id)
    assert "timing_events_lost_after_restart" in record["measurement_warnings"]
    assert record["started_monotonic_ns"] == 1_000


def test_artifact_limit_overrun_is_recorded_and_stops_the_next_sample(tmp_path) -> None:
    plan, store, observer = _run(
        tmp_path,
        artifact_limit_bytes=10,
        provenance={
            "status": "succeeded",
            "execution": {"status": "succeeded"},
            "attempt": {"attempt_id": "attempt-1", "termination_proven": True},
            "artifact": {
                "artifact_id": "artifact-1",
                "path": "/tmp/not-present.png",
                "byte_size": 11,
            },
        },
    )
    sample = plan.samples[0]
    observer.begin_slot({"output_slot": sample.sample_id})

    may_continue = observer.finish_slot(
        {"output_slot": sample.sample_id, "service_job_id": "job-1"},
        {
            "output_slot": sample.sample_id,
            "service_job_id": "job-1",
            "coordinator_state": "succeeded",
        },
    )

    assert not may_continue
    assert store.load(plan.run_id)["run_status"] == "artifact_limit_exceeded"
    assert store.load(plan.run_id)["artifact_limit_overrun_bytes"] == 1
    assert store.load(plan.run_id)["artifact_bytes"] == 11


def test_artifact_larger_than_the_reserved_allowance_stops_the_run(tmp_path) -> None:
    plan, store, observer = _run(
        tmp_path,
        provenance={
            "status": "succeeded",
            "execution": {"status": "succeeded"},
            "attempt": {"attempt_id": "attempt-1", "termination_proven": True},
            "artifact": {
                "artifact_id": "artifact-1",
                "path": "/tmp/not-present.png",
                "byte_size": 11,
            },
        },
    )
    sample = plan.samples[0]
    observer.begin_slot({"output_slot": sample.sample_id})
    observer.manifest = store.update_manifest(
        plan.run_id,
        {
            "storage_budget_check": {
                "next_sample_id": sample.sample_id,
                "next_sample_allowance_bytes": 10,
            }
        },
    )

    may_continue = observer.finish_slot(
        {"output_slot": sample.sample_id, "service_job_id": "job-1"},
        {
            "output_slot": sample.sample_id,
            "service_job_id": "job-1",
            "coordinator_state": "succeeded",
        },
    )

    manifest = store.load(plan.run_id)
    assert not may_continue
    assert manifest["run_status"] == "artifact_allowance_exceeded"
    assert manifest["artifact_allowance_overrun_bytes"] == 1
    assert manifest["storage_budget_check"]["sample_allowance_overrun_bytes"] == 1


def test_pilot_at_continuation_limit_stops_before_another_pilot(tmp_path) -> None:
    start_ns = 1_000
    clock = {"now": start_ns}
    plan, store, observer = _run(
        tmp_path,
        provenance={
            "status": "succeeded",
            "execution": {"status": "succeeded"},
            "attempt": {"attempt_id": "attempt-1", "termination_proven": True},
        },
        monotonic_ns=lambda: clock["now"],
    )
    sample = plan.samples[0]
    observer.begin_slot({"output_slot": sample.sample_id})
    clock["now"] += 1500 * 1_000_000_000
    observer.record("durable_terminal", clock["now"], {})

    may_continue = observer.finish_slot(
        {"output_slot": sample.sample_id, "service_job_id": "job-1"},
        {
            "output_slot": sample.sample_id,
            "service_job_id": "job-1",
            "coordinator_state": "succeeded",
        },
    )

    assert not may_continue
    manifest = store.load(plan.run_id)
    assert manifest["run_status"] == "pilot_threshold_exceeded"
    assert manifest["pilot_gate"]["status"] == "threshold_exceeded"
    assert len(manifest["pilot_gate"]["samples"]) == 1


def test_pilot_threshold_excludes_after_sample_inventory_overhead(tmp_path) -> None:
    start_ns = 1_000
    clock = {"now": start_ns}
    plan, store, observer = _run(
        tmp_path,
        provenance={
            "status": "succeeded",
            "execution": {"status": "succeeded"},
            "attempt": {"attempt_id": "attempt-1", "termination_proven": True},
        },
        monotonic_ns=lambda: clock["now"],
    )
    sample = plan.samples[0]
    observer.begin_slot({"output_slot": sample.sample_id})
    clock["now"] += 1499 * 1_000_000_000
    observer.record("durable_terminal", clock["now"], {})
    clock["now"] += 100 * 1_000_000_000

    may_continue = observer.finish_slot(
        {"output_slot": sample.sample_id, "service_job_id": "job-1"},
        {
            "output_slot": sample.sample_id,
            "service_job_id": "job-1",
            "coordinator_state": "succeeded",
        },
    )

    assert may_continue
    assert store.load(plan.run_id).get("pilot_gate") is None


@pytest.mark.parametrize(
    ("sample_status", "execution_status", "coordinator_state", "reason"),
    [
        ("failed", "failed", "failed", "pilot_sample_not_successful"),
        ("canceled", "canceled", "canceled", "pilot_sample_not_successful"),
        ("timed_out", "failed", "failed", "pilot_sample_not_successful"),
        (
            "attention_required",
            "ambiguous",
            "attention_required",
            "pilot_sample_not_successful",
        ),
        ("unsupported", "unsupported", "failed", "pilot_sample_not_successful"),
        ("scheduled", "not_accepted", "planned", "pilot_sample_incomplete"),
        ("succeeded", "failed", "succeeded", "pilot_sample_not_successful"),
        (
            "succeeded",
            "succeeded",
            "attention_required",
            "pilot_sample_not_successful",
        ),
    ],
)
def test_pilot_gate_requires_successful_authoritative_execution(
    tmp_path,
    sample_status,
    execution_status,
    coordinator_state,
    reason,
) -> None:
    plan = MeasurementPlan.from_mapping(_plan_document())
    store = MeasurementRunStore(tmp_path / "runs")
    store.create(
        plan,
        execution_identity={"adapter_id": "stable-diffusion-cpp"},
        boot_id="boot-a",
        now_monotonic_ns=100,
        created_at="2026-11-30T10:00:00Z",
    )
    smoke_samples = [sample for sample in plan.samples if sample.sample_type == "smoke"]
    for sample in smoke_samples:
        outcome = {
            "status": "succeeded",
            "execution_status": "succeeded",
            "coordinator_state": "succeeded",
            "timings_seconds": {"end_to_end": 300.0},
        }
        if sample == smoke_samples[0]:
            outcome.update(
                status=sample_status,
                execution_status=execution_status,
                coordinator_state=coordinator_state,
            )
        store.write_sample(plan.run_id, sample.sample_id, outcome)

    gate = execution_module.evaluate_pilot_gate(plan, store)

    assert gate["status"] == "evidence_unavailable"
    assert gate["reason"] == reason
    assert gate["sample_id"] == smoke_samples[0].sample_id
    assert gate["sample_status"] == sample_status
    assert gate["execution_status"] == execution_status
    assert gate["coordinator_state"] == coordinator_state


def test_expired_run_budget_stops_scheduling_before_a_slot_starts(tmp_path) -> None:
    plan, store, observer = _run(
        tmp_path,
        run_budget_seconds=1,
        monotonic_ns=lambda: 1_000_000_100,
    )

    assert observer.should_stop_scheduling()
    assert store.load(plan.run_id)["run_status"] == "run_budget_exhausted"


def test_inventory_snapshot_failure_is_recorded_without_stopping_generation(tmp_path) -> None:
    def fail_snapshot():
        raise OSError("inventory unavailable")

    plan, store, observer = _run(
        tmp_path,
        snapshot_collector=fail_snapshot,
    )
    sample = next(sample for sample in plan.samples if sample.sample_type == "measurement")

    observer.begin_slot({"output_slot": sample.sample_id})
    may_continue = observer.finish_slot(
        {"output_slot": sample.sample_id},
        {"output_slot": sample.sample_id, "coordinator_state": "failed"},
    )

    record = store.read_sample(plan.run_id, sample.sample_id)
    assert may_continue
    assert record["resource_snapshots"]["before"]["status"] == "unavailable"
    assert record["resource_snapshots"]["after"]["reason"] == "inventory_snapshot_failed"


def test_measurement_sink_failure_blocks_later_slots(tmp_path) -> None:
    plan, store, observer = _run(tmp_path)

    observer.mark_unavailable("sample_record_write_failed")

    assert observer.unavailable_reason == "sample_record_write_failed"
    assert observer.should_stop_scheduling()
    assert store.load(plan.run_id)["run_status"] == "measurement_unavailable"


def test_environment_snapshot_maps_the_existing_inventory_result(
    tmp_path, monkeypatch
) -> None:
    inventory = {
        "run": {
            "started_at": "2026-11-30T10:00:00Z",
            "finished_at": "2026-11-30T10:00:01Z",
            "duration_ms": 1000,
        },
        "host": {"os": {"name": "test-os"}},
        "environment_fingerprint": "fingerprint-1",
        "probes": [{"name": "memory", "duration_ms": 2}],
    }
    options_seen = []
    monkeypatch.setattr(
        execution_module,
        "collect_inventory",
        lambda options: (options_seen.append(options) or SimpleNamespace(
            inventory=inventory,
            host_inventory_status="complete",
        )),
    )

    snapshot = collect_environment_snapshot(tmp_path)

    assert options_seen[0].output_directory == tmp_path
    assert snapshot["collector"] == (
        "media_generation.measurement_execution.collect_environment_snapshot"
    )
    assert snapshot["inventory_status"] == "complete"
    assert snapshot["environment_fingerprint"] == "fingerprint-1"
    assert snapshot["units"]["probe_duration_ms"] == "milliseconds"
    assert utc_timestamp().endswith("Z")


def test_provenance_failure_is_recorded_and_prevents_next_sample(tmp_path) -> None:
    plan, store, observer = _run(tmp_path)

    class _FailingService:
        def get_provenance(self, job_id: str) -> dict[str, object]:
            raise OSError("provenance database unavailable")

    observer.service = _FailingService()
    sample = plan.samples[0]
    slot = {"output_slot": sample.sample_id, "service_job_id": "job-1"}
    observer.begin_slot(slot)

    may_continue = observer.finish_slot(
        slot,
        {**slot, "coordinator_state": "failed"},
    )

    record = store.read_sample(plan.run_id, sample.sample_id)
    assert not may_continue
    assert record["status"] == "measurement_unavailable"
    assert "provenance database unavailable" in record["measurement_error"]
    assert observer.unavailable_reason == "service_provenance_unavailable"


@pytest.mark.parametrize(
    ("second_failure_class", "second_failure_message", "should_stop"),
    [
        (
            "terminal",
            "execution_preparation_failed: engine_launch_failed",
            True,
        ),
        ("crash", "backend_process_failed", False),
        ("terminal", "unsupported_configuration", False),
    ],
)
def test_repeated_systemic_failures_are_reconstructed_from_sample_sidecars(
    tmp_path,
    second_failure_class,
    second_failure_message,
    should_stop,
) -> None:
    plan, store, _observer = _run(tmp_path)
    store.update_manifest(
        plan.run_id,
        {"pilot_gate": {"status": "continuation_approved"}},
    )
    next_sample = plan.samples[-1]
    preceding = plan.samples[:-1]
    for sample in preceding[:-2]:
        store.write_sample(
            plan.run_id,
            sample.sample_id,
            {
                "status": "succeeded",
                "execution_status": "succeeded",
                "coordinator_state": "succeeded",
                "timings_seconds": {"end_to_end": 300.0},
                "termination_proven": True,
            },
        )
    for sample, failure_class, failure_message in (
        (
            preceding[-2],
            "terminal",
            "execution_preparation_failed: engine_launch_failed",
        ),
        (preceding[-1], second_failure_class, second_failure_message),
    ):
        store.write_sample(
            plan.run_id,
            sample.sample_id,
            {
                "status": "failed",
                "execution_status": "failed",
                "coordinator_state": "failed",
                "failure_class": failure_class,
                "failure_message": failure_message,
                "termination_proven": True,
                "process_group_terminated": True,
                "attempt_id": (
                    "attempt-1"
                    if failure_message
                    != "execution_preparation_failed: engine_launch_failed"
                    else None
                ),
            },
        )

    resumed_observer = MeasurementExecutionObserver(
        store=store,
        plan=plan,
        manifest=store.load(plan.run_id),
        service=_Service({}),
        snapshot_collector=lambda: {"status": "collected"},
        monotonic_ns=lambda: 200,
        wall_clock=lambda: "2026-11-30T10:00:00Z",
    )

    slot = {"output_slot": next_sample.sample_id}
    stop = resumed_observer._repeated_systemic_failure_stop(slot)
    stopped = resumed_observer.should_stop_scheduling(slot)

    assert stopped is should_stop
    if should_stop:
        assert stop is not None
        assert stop["classification"] == "engine_launch_failed"
        assert stop["consecutive_count"] == 2
        assert stop["sample_ids"] == [preceding[-2].sample_id, preceding[-1].sample_id]
        manifest = store.load(plan.run_id)
        assert manifest["run_status"] == "attention_required"
        assert manifest["stop_reason"] == "systemic_failure_stop"


@pytest.mark.parametrize(
    ("failure_class", "failure_message", "execution_status", "expected_class"),
    [
        (
            "retryable",
            "execution_retryable",
            "queued",
            "backend_termination_retryable",
        ),
        (
            "crash",
            "worker process ended after adapter termination evidence was validated",
            "queued",
            "backend_termination_crash",
        ),
        (
            "retryable",
            "execution_retryable",
            "failed",
            "backend_termination_retryable",
        ),
    ],
)
def test_confirmed_termination_failure_streak_stops_after_resume(
    tmp_path, failure_class, failure_message, execution_status, expected_class
) -> None:
    plan, store, _observer = _run(tmp_path)
    store.update_manifest(
        plan.run_id,
        {"pilot_gate": {"status": "continuation_approved"}},
    )
    preceding = plan.samples[:-1]
    for sample in preceding[:-2]:
        store.write_sample(
            plan.run_id,
            sample.sample_id,
            {"status": "succeeded", "execution_status": "succeeded"},
        )
    for index, sample in enumerate(preceding[-2:]):
        store.write_sample(
            plan.run_id,
            sample.sample_id,
            {
                "status": "failed",
                "execution_status": execution_status,
                "coordinator_state": "failed",
                "attempt_id": f"attempt-{index}",
                "failure_class": failure_class,
                "failure_message": failure_message,
                "termination_proven": True,
                "process_group_terminated": True,
            },
        )

    resumed_observer = MeasurementExecutionObserver(
        store=store,
        plan=plan,
        manifest=store.load(plan.run_id),
        service=_Service({}),
        snapshot_collector=lambda: {"status": "collected"},
        monotonic_ns=lambda: 200,
        wall_clock=lambda: "2026-11-30T10:00:00Z",
    )

    slot = {"output_slot": plan.samples[-1].sample_id}
    stop = resumed_observer._repeated_systemic_failure_stop(slot)
    assert stop is not None
    assert resumed_observer.should_stop_scheduling(slot)
    assert stop["classification"] == expected_class
    assert stop["consecutive_count"] == 2


def test_unrelated_terminal_failures_do_not_form_a_systemic_streak(tmp_path) -> None:
    plan, store, _observer = _run(tmp_path)
    store.update_manifest(
        plan.run_id,
        {"pilot_gate": {"status": "continuation_approved"}},
    )
    preceding = plan.samples[:-1]
    for sample in preceding[:-2]:
        store.write_sample(
            plan.run_id,
            sample.sample_id,
            {"status": "succeeded", "execution_status": "succeeded"},
        )
    for index, sample in enumerate(preceding[-2:]):
        store.write_sample(
            plan.run_id,
            sample.sample_id,
            {
                "status": "failed",
                "execution_status": "failed",
                "coordinator_state": "failed",
                "attempt_id": f"attempt-{index}",
                "failure_class": "terminal",
                "failure_message": (
                    "unsupported_configuration"
                    if index == 0
                    else "execution_failed"
                ),
                "termination_proven": True,
                "process_group_terminated": True,
            },
        )

    resumed_observer = MeasurementExecutionObserver(
        store=store,
        plan=plan,
        manifest=store.load(plan.run_id),
        service=_Service({}),
        snapshot_collector=lambda: {"status": "collected"},
        monotonic_ns=lambda: 200,
        wall_clock=lambda: "2026-11-30T10:00:00Z",
    )

    slot = {"output_slot": plan.samples[-1].sample_id}
    assert resumed_observer._repeated_systemic_failure_stop(slot) is None
    assert not resumed_observer.should_stop_scheduling(slot)


def test_uncertain_prior_termination_blocks_dispatch_on_resume(tmp_path) -> None:
    plan, store, _observer = _run(tmp_path)
    store.update_manifest(
        plan.run_id,
        {"pilot_gate": {"status": "continuation_approved"}},
    )
    preceding = plan.samples[:-1]
    for sample in preceding[:-1]:
        store.write_sample(
            plan.run_id,
            sample.sample_id,
            {"status": "succeeded", "execution_status": "succeeded"},
        )
    uncertain = preceding[-1]
    store.write_sample(
        plan.run_id,
        uncertain.sample_id,
        {
            "status": "failed",
            "execution_status": "failed",
            "coordinator_state": "failed",
            "attempt_id": "attempt-uncertain",
            "failure_class": "terminal",
            "termination_proven": False,
            "process_group_terminated": False,
        },
    )
    resumed_observer = MeasurementExecutionObserver(
        store=store,
        plan=plan,
        manifest=store.load(plan.run_id),
        service=_Service({}),
        snapshot_collector=lambda: {"status": "collected"},
        monotonic_ns=lambda: 200,
        wall_clock=lambda: "2026-11-30T10:00:00Z",
    )

    slot = {"output_slot": plan.samples[-1].sample_id}
    stop = resumed_observer._repeated_systemic_failure_stop(slot)
    assert stop is not None
    assert stop["classification"] == "termination_or_ownership_uncertain"
    assert resumed_observer.should_stop_scheduling(slot)
    manifest = store.load(plan.run_id)
    assert manifest["run_status"] == "attention_required"
    assert manifest["stop_reason"] == "termination_or_ownership_uncertain"


def test_observer_validates_slot_and_timing_event_inputs(tmp_path) -> None:
    plan, _, observer = _run(tmp_path)

    with pytest.raises(MeasurementError, match="does not identify"):
        observer.begin_slot({"output_slot": "unknown"})
    with pytest.raises(MeasurementError, match="without an active sample"):
        observer.record("child_launched", 1000, {})

    sample = plan.samples[0]
    observer.begin_slot({"output_slot": sample.sample_id})
    with pytest.raises(ValueError, match="event name"):
        observer.record("", 1000, {})
    with pytest.raises(ValueError, match="non-negative monotonic"):
        observer.record("child_launched", -1, {})


def test_scheduling_stops_on_missing_run_deadline_or_artifact_cap(tmp_path) -> None:
    plan, store, observer = _run(tmp_path)
    observer.manifest.pop("run_deadline_monotonic_ns")

    assert observer.should_stop_scheduling()
    assert observer.unavailable_reason == "run_deadline_missing"
    assert store.load(plan.run_id)["run_status"] == "measurement_unavailable"

    capped_plan, capped_store, capped_observer = _run(
        tmp_path / "capped", artifact_limit_bytes=1
    )
    capped_store.write_sample(
        capped_plan.run_id,
        capped_plan.samples[0].sample_id,
        {"artifact_bytes": 1},
    )

    assert capped_observer.should_stop_scheduling()
    assert capped_observer.stop_reason == "artifact_limit_reached"
    assert capped_store.load(capped_plan.run_id)["run_status"] == "artifact_limit_reached"


def test_artifact_budget_reserves_space_for_the_next_sample(tmp_path) -> None:
    plan, store, observer = _run(tmp_path, artifact_limit_bytes=1_000_000)
    store.write_sample(
        plan.run_id,
        plan.samples[0].sample_id,
        {"status": "succeeded", "artifact_bytes": 1},
    )
    next_sample = plan.samples[1]

    assert observer.should_stop_scheduling(
        {"output_slot": next_sample.sample_id}
    )

    budget = store.load(plan.run_id)["storage_budget_check"]
    assert budget["measured_artifact_bytes"] == 1
    assert budget["projected_bytes"] > budget["limit_bytes"]


@pytest.mark.parametrize(
    ("artifact_bytes", "artifact", "expected_status"),
    [
        (11, {"artifact_id": "artifact-1"}, "artifact_allowance_exceeded"),
        (None, {"artifact_id": "artifact-1"}, "artifact_size_unavailable"),
    ],
)
def test_resume_reconciles_completed_sample_storage_before_next_dispatch(
    tmp_path,
    artifact_bytes,
    artifact,
    expected_status,
) -> None:
    plan, store, observer = _run(tmp_path)
    completed_sample = plan.samples[0]
    next_sample = plan.samples[1]
    store.write_sample(
        plan.run_id,
        completed_sample.sample_id,
        {
            "status": "succeeded",
            "artifact_bytes": artifact_bytes,
            "artifact": artifact,
        },
    )
    observer.manifest = store.update_manifest(
        plan.run_id,
        {
            "storage_budget_check": {
                "next_sample_id": completed_sample.sample_id,
                "measured_artifact_bytes": 0,
                "next_sample_allowance_bytes": 10,
                "projected_bytes": 10,
                "limit_bytes": plan.artifact_limit_bytes,
            }
        },
    )

    must_stop = observer.should_stop_scheduling(
        {"output_slot": next_sample.sample_id}
    )

    assert must_stop
    assert store.load(plan.run_id)["run_status"] == expected_status


def test_slot_start_requires_a_persisted_run_deadline(tmp_path) -> None:
    plan, _, observer = _run(tmp_path)
    observer.manifest.pop("run_deadline_monotonic_ns")

    with pytest.raises(MeasurementError, match="run deadline is missing"):
        observer.begin_slot({"output_slot": plan.samples[0].sample_id})
