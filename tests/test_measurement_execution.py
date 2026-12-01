from __future__ import annotations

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
    assert snapshot["collector"] == "media_generation.inventory.collect_inventory"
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
