from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

from PIL import Image
import pytest

import media_generation.measurement_runner as runner_module
from media_generation.admission import parse_workload_demand
from media_generation.engine import NATIVE_IMAGE_ADAPTER_ID
from media_generation.inventory.schema import InventoryValidationError
from media_generation.measurement_report import build_measurement_report
from media_generation.measurement_runs import (
    MeasurementError,
    MeasurementPlan,
    MeasurementRunStore,
)
from test_measurement_runs import _plan_document
from test_resource_admission import workload_demand


class _Adapter:
    adapter_id = NATIVE_IMAGE_ADAPTER_ID


class _FakeBatches:
    def __init__(self, report=None) -> None:
        self.report_value = report or {"report_state": "partial", "requires_attention": False}
        self.submit_arguments = None
        self.resume_calls = 0

    def submit(self, batch_key, requests, *, workload_demands, max_attempts, observer):
        self.submit_arguments = {
            "batch_key": batch_key,
            "requests": requests,
            "workload_demands": workload_demands,
            "max_attempts": max_attempts,
        }
        observer.on_batch_created("batch-1")
        return self.report_value

    def resume(self, batch_id, *, workload_demands, observer):
        self.resume_calls += 1
        return self.report_value

    def report(self, batch_id):
        return self.report_value


class _AdmissionObservingBatches(_FakeBatches):
    def __init__(self) -> None:
        super().__init__()
        self.preflight_at_submit = None

    def submit(self, batch_key, requests, *, workload_demands, max_attempts, observer):
        self.preflight_at_submit = observer.store.load(observer.plan.run_id).get(
            "admission_preflight"
        )
        return super().submit(
            batch_key,
            requests,
            workload_demands=workload_demands,
            max_attempts=max_attempts,
            observer=observer,
        )


class _PilotBatches(_FakeBatches):
    def __init__(self, *, pilot_duration_seconds=1200, pilot_status="succeeded") -> None:
        super().__init__()
        self.pilot_duration_seconds = pilot_duration_seconds
        self.pilot_status = pilot_status
        self.stopped_before_measurements = False

    def submit(self, batch_key, requests, *, workload_demands, max_attempts, observer):
        self.submit_arguments = {
            "batch_key": batch_key,
            "requests": requests,
            "workload_demands": workload_demands,
            "max_attempts": max_attempts,
        }
        observer.on_batch_created("batch-1")
        for sample in observer.plan.samples:
            if sample.sample_type != "smoke":
                break
            observer.store.write_sample(
                observer.plan.run_id,
                sample.sample_id,
                {
                    "status": self.pilot_status,
                    "execution_status": self.pilot_status,
                    "coordinator_state": self.pilot_status,
                    "started_monotonic_ns": 100,
                    "finished_monotonic_ns": (
                        100 + self.pilot_duration_seconds * 1_000_000_000
                    ),
                    "timings_seconds": {
                        "end_to_end": float(self.pilot_duration_seconds)
                    },
                },
            )
        first_measurement = next(
            sample for sample in observer.plan.samples
            if sample.sample_type == "measurement"
        )
        self.stopped_before_measurements = observer.should_stop_scheduling(
            {"output_slot": first_measurement.sample_id}
        )
        self.report_value = {
            "slots": [
                {
                    "output_slot": sample.sample_id,
                    "execution_status": (
                        self.pilot_status
                        if sample.sample_type == "smoke"
                        else "not_accepted"
                    ),
                    "coordinator_state": (
                        self.pilot_status if sample.sample_type == "smoke" else "planned"
                    ),
                }
                for sample in observer.plan.samples
            ],
            "report_state": "partial",
            "requires_attention": False,
        }
        return self.report_value


def _fake_runner(tmp_path, monkeypatch, batches, *, boot_id="boot-a", now_ns=200):
    class _Service:
        def __init__(self, database_path, output_directory, *, adapter, admission_profile):
            self.database_path = Path(database_path)
            self.output_directory = Path(output_directory)
            self.adapter = adapter
            self.admission_profile = admission_profile
            self.execution_identity = {"adapter_id": adapter.adapter_id}

        def get_provenance(self, job_id):
            return {}

    monkeypatch.setattr(runner_module, "GenerationService", _Service)
    monkeypatch.setattr(runner_module, "GenerationBatchService", lambda _service: batches)
    monkeypatch.setattr(runner_module, "parse_workload_demand", lambda _value: object())
    monkeypatch.setattr(
        runner_module,
        "evaluate_admission",
        lambda *_args, **_kwargs: SimpleNamespace(
            status="queued",
            reason="capacity_fit",
            to_dict=lambda: {
                "status": "queued",
                "reason": "capacity_fit",
                "required_bytes": {},
                "profile_fingerprint": "profile-1",
                "unknown_reasons": [],
            },
        ),
        raising=False,
    )
    monkeypatch.setattr(
        runner_module,
        "build_measurement_report",
        lambda **values: {
            "run_status": values["store"].load(values["run_id"])["run_status"]
        },
    )
    return runner_module.MeasurementRunner(
        store=MeasurementRunStore(tmp_path / "runs"),
        database_path=tmp_path / "generation.sqlite",
        output_directory=tmp_path / "artifacts",
        adapter=_Adapter(),
        admission_profile=object(),
        boot_id=boot_id,
        monotonic_ns=lambda: now_ns,
        wall_clock=lambda: "2026-11-30T10:00:00Z",
        snapshot_collector=lambda: {"status": "collected"},
    )


def _persist_unsubmitted_manifest(runner, plan) -> None:
    runner.store.create(
        plan,
        execution_identity=runner.service.execution_identity,
        boot_id=runner._current_boot_id(),
        now_monotonic_ns=runner._monotonic_ns(),
        created_at="2026-11-30T10:00:00Z",
    )


def test_report_separates_success_and_failure_samples_and_excludes_smokes(
    tmp_path: Path,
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
    cell_samples = [
        sample
        for sample in plan.samples
        if sample.sample_type == "measurement"
        and sample.workload_id == "workshop"
        and sample.profile_id == "square-512"
    ]
    for index, sample in enumerate(cell_samples[:6], start=1):
        store.write_sample(
            plan.run_id,
            sample.sample_id,
            {
                "status": "succeeded",
                "timings_seconds": {
                    "end_to_end": float(index),
                    "publisher_overhead": float(index) / 10,
                },
            },
        )
    failed = cell_samples[6]
    store.write_sample(
        plan.run_id,
        failed.sample_id,
        {
            "status": "timed_out",
            "timings_seconds": {"end_to_end": 12.0},
        },
    )

    report = build_measurement_report(
        store=store,
        run_id=plan.run_id,
        database_path=None,
        output_directory=tmp_path / "output",
        create_contact_sheets=False,
    )

    key = "workshop/square-512"
    cell = report["statistics"][key]
    assert cell["successful_generation"]["sample_count"] == 6
    assert cell["successful_generation"]["metrics"]["end_to_end"]["count"] == 6
    assert cell["successful_generation"]["metrics"]["end_to_end"]["minimum"] == 1.0
    assert cell["successful_generation"]["metrics"]["end_to_end"]["maximum"] == 6.0
    assert (
        cell["successful_generation"]["metrics"]["end_to_end"]
        ["median_confidence_interval"]["coverage_percent"]
        == 96.875
    )
    assert cell["failed_attempts"]["sample_count"] == 1
    assert cell["failed_attempts"]["metrics"]["end_to_end"]["count"] == 1
    assert report["status_counts"]["scheduled"] == 77
    assert "p95" not in str(report["statistics"]).lower()


def test_report_includes_unobserved_cells_metric_reasons_and_sidecar_references(
    tmp_path: Path,
) -> None:
    plan = MeasurementPlan.from_mapping(_plan_document())
    store = MeasurementRunStore(tmp_path / "runs")
    store.create(
        plan,
        execution_identity={},
        boot_id="boot-a",
        now_monotonic_ns=100,
        created_at="2026-11-30T10:00:00Z",
    )
    sample = next(
        item
        for item in plan.samples
        if item.sample_type == "measurement"
        and item.block_number == 1
        and item.workload_id == "workshop"
        and item.profile_id == "square-512"
    )
    store.write_sample(
        plan.run_id,
        sample.sample_id,
        {
            "status": "succeeded",
            "timings_seconds": {"end_to_end": 4.0},
            "artifact_bytes": 120,
        },
    )

    report = build_measurement_report(
        store=store,
        run_id=plan.run_id,
        database_path=None,
        output_directory=tmp_path / "output",
        create_contact_sheets=False,
    )

    empty_key = "rainy-city/portrait-768"
    empty_cell = report["statistics"][empty_key]
    assert empty_cell["successful_generation"]["sample_count"] == 0
    assert empty_cell["successful_generation"]["metrics"]["end_to_end"]["count"] == 0
    assert empty_cell["successful_generation"]["metrics"]["end_to_end"][
        "unavailable_reasons"
    ] == {"no_completed_observations": 10}
    assert empty_key in report["planned_cells_without_observations"]

    cell = report["statistics"]["workshop/square-512"]
    queue_wait = cell["successful_generation"]["metrics"]["queue_wait"]
    assert queue_wait["count"] == 0
    assert queue_wait["unavailable_reasons"] == {"metric_not_recorded": 1}
    reference = next(
        item for item in report["sample_references"] if item["sample_id"] == sample.sample_id
    )
    assert reference["sidecar_path"] == str(store.sample_path(plan.run_id, sample.sample_id))
    assert reference["artifact_path"] is None


def test_report_flags_missing_sidecars_instead_of_treating_them_as_retries(
    tmp_path: Path,
) -> None:
    plan = MeasurementPlan.from_mapping(_plan_document())
    store = MeasurementRunStore(tmp_path / "runs")
    store.create(
        plan,
        execution_identity={},
        boot_id="boot-a",
        now_monotonic_ns=100,
        created_at="2026-11-30T10:00:00Z",
    )
    sample = next(
        item
        for item in plan.samples
        if item.sample_type == "measurement"
        and item.block_number == 1
        and item.workload_id == "workshop"
        and item.profile_id == "square-512"
    )
    store.sample_path(plan.run_id, sample.sample_id).unlink()

    report = build_measurement_report(
        store=store,
        run_id=plan.run_id,
        database_path=None,
        output_directory=tmp_path / "output",
        create_contact_sheets=False,
    )

    assert report["status_counts"]["record_missing"] == 1
    assert report["attention_required"] is True
    assert any(
        issue["sample_id"] == sample.sample_id
        for issue in report["record_issues"]
    )


def test_report_exposes_deadline_reason_and_termination_overrun(tmp_path) -> None:
    plan = MeasurementPlan.from_mapping(_plan_document())
    store = MeasurementRunStore(tmp_path / "runs")
    store.create(
        plan,
        execution_identity={"adapter_id": NATIVE_IMAGE_ADAPTER_ID},
        boot_id="boot-a",
        now_monotonic_ns=100,
        created_at="2026-11-30T10:00:00Z",
    )
    sample = plan.samples[0]
    store.write_sample(
        plan.run_id,
        sample.sample_id,
        {
            "status": "timed_out",
            "deadline_triggered": True,
            "deadline_reason": "attempt_deadline",
            "deadline_detection_delay_seconds": 0.25,
            "termination_overrun_seconds": 2.75,
            "termination_proven": True,
            "process_group_terminated": True,
        },
    )

    report = build_measurement_report(
        store=store,
        run_id=plan.run_id,
        database_path=None,
        output_directory=tmp_path / "artifacts",
        create_contact_sheets=False,
    )

    assert report["deadline_events"] == [
        {
            "sample_id": sample.sample_id,
            "status": "timed_out",
            "deadline_reason": "attempt_deadline",
            "deadline_detection_delay_seconds": 0.25,
            "termination_overrun_seconds": 2.75,
            "termination_proven": True,
            "process_group_terminated": True,
        }
    ]


def test_report_pairs_preview_and_final_profiles_by_randomized_block(tmp_path) -> None:
    plan = MeasurementPlan.from_mapping(_plan_document())
    store = MeasurementRunStore(tmp_path / "runs")
    store.create(
        plan,
        execution_identity={},
        boot_id="boot-a",
        now_monotonic_ns=100,
        created_at="2026-11-30T10:00:00Z",
    )
    for sample in plan.samples:
        if (
            sample.sample_type != "measurement"
            or sample.workload_id != "workshop"
            or sample.profile_id not in {"square-512", "square-1024"}
        ):
            continue
        final = sample.profile_id == "square-1024"
        store.write_sample(
            plan.run_id,
            sample.sample_id,
            {
                "status": "succeeded",
                "timings_seconds": {"end_to_end": 2.0 if final else 1.0},
                "artifact_bytes": 200 if final else 100,
            },
        )

    report = build_measurement_report(
        store=store,
        run_id=plan.run_id,
        database_path=None,
        output_directory=tmp_path / "output",
        create_contact_sheets=False,
    )

    comparison = next(
        item
        for item in report["preview_final_comparisons"]
        if item["workload_id"] == "workshop"
    )
    assert comparison["paired_success_count"] == 10
    assert comparison["median_final_to_preview_end_to_end_ratio"] == 2.0
    assert comparison["median_final_to_preview_artifact_size_ratio"] == 2.0
    assert comparison["quality_assessment"].startswith("not_measured")


def test_report_compares_square_and_landscape_profiles_with_metric_specific_pairs(
    tmp_path: Path,
) -> None:
    plan = MeasurementPlan.from_mapping(_plan_document())
    store = MeasurementRunStore(tmp_path / "runs")
    store.create(
        plan,
        execution_identity={},
        boot_id="boot-a",
        now_monotonic_ns=100,
        created_at="2026-11-30T10:00:00Z",
    )
    for sample in plan.samples:
        if sample.sample_type != "measurement" or sample.workload_id != "workshop":
            continue
        wide_or_final = sample.profile_id in {"square-1024", "portrait-768"}
        store.write_sample(
            plan.run_id,
            sample.sample_id,
            {
                "status": "succeeded",
                "timings_seconds": {"end_to_end": 2.0 if wide_or_final else 1.0},
                "artifact_bytes": 200 if wide_or_final else 100,
            },
        )

    report = build_measurement_report(
        store=store,
        run_id=plan.run_id,
        database_path=None,
        output_directory=tmp_path / "output",
        create_contact_sheets=False,
    )
    comparisons = {
        item["comparison_id"]: item
        for item in report["paired_block_comparisons"]
        if item["workload_id"] == "workshop"
    }

    square = comparisons["square_preview_final"]["metrics"]
    landscape = comparisons["landscape_portrait"]["metrics"]
    for metrics in (square, landscape):
        duration = metrics["end_to_end"]
        assert duration["paired_count"] == 10
        assert duration["difference_summary"]["count"] == 10
        assert duration["difference_summary"]["median_confidence_interval"] is not None
        assert metrics["artifact_bytes"]["paired_count"] == 10


def test_invalid_workload_demand_does_not_reserve_run_id(tmp_path, monkeypatch) -> None:
    document = _plan_document()
    workloads = document["workloads"]
    assert isinstance(workloads, list)
    for workload in workloads:
        assert isinstance(workload, dict)
        demands = workload["demands"]
        assert isinstance(demands, dict)
        for profile_id in demands:
            demands[profile_id] = workload_demand()
    invalid_demands = workloads[0]["demands"]
    assert isinstance(invalid_demands, dict)
    invalid_demands["square-512"] = {"schema": "unsupported"}
    plan = MeasurementPlan.from_mapping(document)
    batches = _FakeBatches()
    runner = _fake_runner(tmp_path, monkeypatch, batches)
    monkeypatch.setattr(runner_module, "parse_workload_demand", parse_workload_demand)

    with pytest.raises(InventoryValidationError, match="workload demand schema"):
        runner.run(plan)

    assert not runner.store.manifest_path(plan.run_id).exists()
    assert batches.submit_arguments is None


def test_admission_preflights_every_planned_cell_before_pilot_submission(
    tmp_path, monkeypatch
) -> None:
    plan = MeasurementPlan.from_mapping(_plan_document())
    batches = _FakeBatches()
    runner = _fake_runner(tmp_path, monkeypatch, batches)
    decisions = []

    def evaluate(profile, demand, *, allow_not_required):
        index = len(decisions)
        status = "denied" if index == 7 else "queued"
        reason = "capacity_exceeded" if status == "denied" else "capacity_fit"
        decision = {
            "status": status,
            "reason": reason,
            "required_bytes": {"accelerator-0": 100},
            "profile_fingerprint": "profile-1",
            "unknown_reasons": [],
        }
        decisions.append((profile, demand, allow_not_required, decision))
        return SimpleNamespace(
            status=status,
            reason=reason,
            to_dict=lambda decision=decision: decision,
        )

    monkeypatch.setattr(runner_module, "evaluate_admission", evaluate)
    expected_cells = {
        (workload.workload_id, profile.profile_id)
        for workload in plan.workloads
        for profile in plan.profiles
    }

    result = runner.run(plan)
    manifest = runner.store.load(plan.run_id)

    assert len(decisions) == len(expected_cells) == 8
    assert batches.submit_arguments is None
    assert result["run_status"] == "attention_required"
    preflight = manifest["admission_preflight"]
    assert preflight["status"] == "blocked"
    assert len(preflight["cells"]) == 8
    denied = [cell for cell in preflight["cells"] if cell["decision"]["status"] == "denied"]
    assert len(denied) == 1
    assert denied[0]["decision"]["reason"] == "capacity_exceeded"
    assert denied[0]["decision"]["required_bytes"] == {"accelerator-0": 100}

    runner.resume(plan.run_id, continue_after_pilot=True)

    assert batches.resume_calls == 0


def test_resume_preflights_all_cells_after_manifest_creation_before_submit(
    tmp_path, monkeypatch
) -> None:
    plan = MeasurementPlan.from_mapping(_plan_document())
    batches = _AdmissionObservingBatches()
    runner = _fake_runner(tmp_path, monkeypatch, batches)
    _persist_unsubmitted_manifest(runner, plan)
    expected_cells = {
        (workload.workload_id, profile.profile_id)
        for workload in plan.workloads
        for profile in plan.profiles
    }

    result = runner.resume(plan.run_id)

    preflight = batches.preflight_at_submit
    assert isinstance(preflight, dict)
    assert preflight["status"] == "ready"
    assert {
        (cell["workload_id"], cell["profile_id"])
        for cell in preflight["cells"]
    } == expected_cells
    assert result["run_status"] == "partial"


def test_resume_replaces_incomplete_admission_preflight_before_submit(
    tmp_path, monkeypatch
) -> None:
    plan = MeasurementPlan.from_mapping(_plan_document())
    batches = _AdmissionObservingBatches()
    runner = _fake_runner(tmp_path, monkeypatch, batches)
    _persist_unsubmitted_manifest(runner, plan)
    workload_demands = {
        sample.request.output_slot: object() for sample in plan.samples
    }
    incomplete = runner._admission_preflight(plan, workload_demands)
    incomplete["cells"] = incomplete["cells"][:-1]
    runner.store.update_manifest(
        plan.run_id, {"admission_preflight": incomplete}
    )
    expected_cells = {
        (workload.workload_id, profile.profile_id)
        for workload in plan.workloads
        for profile in plan.profiles
    }

    result = runner.resume(plan.run_id)

    preflight = batches.preflight_at_submit
    assert isinstance(preflight, dict)
    assert preflight["status"] == "ready"
    assert {
        (cell["workload_id"], cell["profile_id"])
        for cell in preflight["cells"]
    } == expected_cells
    assert result["run_status"] == "partial"


def test_resume_fails_closed_after_persisted_blocked_admission_preflight(
    tmp_path, monkeypatch
) -> None:
    plan = MeasurementPlan.from_mapping(_plan_document())
    batches = _AdmissionObservingBatches()
    runner = _fake_runner(tmp_path, monkeypatch, batches)
    _persist_unsubmitted_manifest(runner, plan)
    decisions = []

    def evaluate(profile, demand, *, allow_not_required):
        status = "denied" if not decisions else "queued"
        reason = "capacity_exceeded" if status == "denied" else "capacity_fit"
        decision = {
            "status": status,
            "reason": reason,
            "required_bytes": {"accelerator-0": 100},
            "profile_fingerprint": "profile-1",
            "unknown_reasons": [],
        }
        decisions.append((profile, demand, allow_not_required))
        return SimpleNamespace(
            status=status,
            to_dict=lambda decision=decision: decision,
        )

    monkeypatch.setattr(runner_module, "evaluate_admission", evaluate)
    workload_demands = {
        sample.request.output_slot: object() for sample in plan.samples
    }
    preflight = runner._admission_preflight(plan, workload_demands)
    runner.store.update_manifest(
        plan.run_id, {"admission_preflight": preflight}
    )
    assert preflight["status"] == "blocked"
    assert len(decisions) == 8

    result = runner.resume(plan.run_id)

    manifest = runner.store.load(plan.run_id)
    assert batches.submit_arguments is None
    assert batches.preflight_at_submit is None
    assert len(decisions) == 8
    assert result["run_status"] == "attention_required"
    assert manifest["stop_reason"] == "admission_preflight_blocked"
    assert manifest["admission_preflight"] == preflight


def test_new_run_persists_batch_before_execution_with_one_attempt_per_slot(
    tmp_path, monkeypatch
) -> None:
    batches = _FakeBatches()
    runner = _fake_runner(tmp_path, monkeypatch, batches)
    plan = MeasurementPlan.from_mapping(_plan_document())

    result = runner.run(plan)

    assert result["run_status"] == "partial"
    assert batches.submit_arguments["max_attempts"] == 1
    assert len(batches.submit_arguments["requests"]) == 84
    assert len(batches.submit_arguments["workload_demands"]) == 84
    manifest = runner.store.load(plan.run_id)
    assert manifest["batch_id"] == "batch-1"
    assert manifest["run_status"] == "partial"
    restored = runner._plan_from_manifest(manifest)
    assert [sample.sample_id for sample in restored.samples] == [
        sample.sample_id for sample in plan.samples
    ]
    invalid = dict(manifest)
    invalid_plan = dict(manifest["plan"])
    invalid_samples = list(invalid_plan["samples"])
    invalid_samples[0] = {**invalid_samples[0], "profile_id": "different-profile"}
    invalid_plan["samples"] = invalid_samples
    invalid["plan"] = invalid_plan
    with pytest.raises(MeasurementError, match="schedule differs"):
        runner._plan_from_manifest(invalid)


@pytest.mark.parametrize(
    ("run_budget_seconds", "now_ns", "expected_resume_calls"),
    ((3600, 200, 1), (1, 2_000_000_000, 0)),
)
def test_resume_reconciles_final_sample_storage_overrun(
    tmp_path, monkeypatch, run_budget_seconds, now_ns, expected_resume_calls
) -> None:
    plan_document = _plan_document()
    plan_document["artifact_limit_bytes"] = 10
    plan_document["run_budget_seconds"] = run_budget_seconds
    plan = MeasurementPlan.from_mapping(plan_document)
    final_sample = plan.samples[-1]
    slots = [
        {
            "output_slot": sample.sample_id,
            "execution_status": "succeeded",
            "coordinator_state": "complete",
        }
        for sample in plan.samples
    ]
    batches = _FakeBatches(
        {
            "report_state": "complete",
            "requires_attention": False,
            "slots": slots,
        }
    )
    runner = _fake_runner(tmp_path, monkeypatch, batches, now_ns=now_ns)
    runner.store.create(
        plan,
        execution_identity=runner.service.execution_identity,
        boot_id="boot-a",
        now_monotonic_ns=100,
        created_at="2026-11-30T10:00:00Z",
    )
    runner.store.update_manifest(
        plan.run_id,
        {
            "batch_id": "batch-final",
            "run_status": "running",
            "storage_budget_check": {
                "next_sample_id": final_sample.sample_id,
                "measured_artifact_bytes": 0,
                "next_sample_allowance_bytes": 20,
                "projected_bytes": 20,
                "limit_bytes": plan.artifact_limit_bytes,
            },
        },
    )
    for sample in plan.samples:
        runner.store.write_sample(
            plan.run_id,
            sample.sample_id,
            {
                "status": "succeeded",
                "execution_status": "succeeded",
                "artifact_bytes": 11 if sample.sample_id == final_sample.sample_id else 0,
            },
        )

    result = runner.resume(plan.run_id)
    manifest = runner.store.load(plan.run_id)

    assert batches.resume_calls == expected_resume_calls
    assert result["run_status"] == "artifact_limit_exceeded"
    assert manifest["run_status"] == "artifact_limit_exceeded"
    assert manifest["artifact_bytes"] == 11
    assert manifest["artifact_limit_overrun_bytes"] == 1
    assert manifest["storage_budget_check"]["actual_sample_artifact_bytes"] == 11


def test_pilot_stops_before_measurements_and_requires_explicit_continuation(
    tmp_path, monkeypatch
) -> None:
    batches = _PilotBatches()
    runner = _fake_runner(tmp_path, monkeypatch, batches)
    plan = MeasurementPlan.from_mapping(_plan_document())

    result = runner.run(plan)

    assert batches.stopped_before_measurements is True
    assert result["run_status"] == "pilot_review_required"
    assert runner.store.load(plan.run_id)["pilot_gate"]["status"] == "awaiting_review"
    assert runner.resume(plan.run_id)["run_status"] == "pilot_review_required"
    assert batches.resume_calls == 0

    continued = runner.resume(plan.run_id, continue_after_pilot=True)

    assert continued["run_status"] == "partial"
    assert batches.resume_calls == 1
    assert runner.store.load(plan.run_id)["pilot_gate"]["status"] == "continuation_approved"


def test_failed_smoke_below_limit_cannot_release_measured_schedule(
    tmp_path, monkeypatch
) -> None:
    batches = _PilotBatches(pilot_duration_seconds=300, pilot_status="failed")
    runner = _fake_runner(tmp_path, monkeypatch, batches)
    plan = MeasurementPlan.from_mapping(_plan_document())

    runner.run(plan)
    gate = runner.store.load(plan.run_id)["pilot_gate"]

    assert gate["status"] == "evidence_unavailable"
    assert gate["reason"] == "pilot_sample_not_successful"
    assert gate["sample_status"] == "failed"
    assert gate["execution_status"] == "failed"
    assert gate["coordinator_state"] == "failed"

    runner.resume(plan.run_id, continue_after_pilot=True)

    assert batches.resume_calls == 0


def test_pilot_at_continuation_limit_stops_the_run_permanently(
    tmp_path, monkeypatch
) -> None:
    batches = _PilotBatches(pilot_duration_seconds=1500)
    runner = _fake_runner(tmp_path, monkeypatch, batches)
    plan = MeasurementPlan.from_mapping(_plan_document())

    result = runner.run(plan)
    continued = runner.resume(plan.run_id, continue_after_pilot=True)

    assert result["run_status"] == "pilot_threshold_exceeded"
    assert continued["run_status"] == "pilot_threshold_exceeded"
    assert batches.resume_calls == 0


def test_resume_after_boot_change_blocks_execution(tmp_path, monkeypatch) -> None:
    batches = _FakeBatches()
    runner = _fake_runner(tmp_path, monkeypatch, batches, boot_id="boot-b")
    plan = MeasurementPlan.from_mapping(_plan_document())
    runner.store.create(
        plan,
        execution_identity=runner.service.execution_identity,
        boot_id="boot-a",
        now_monotonic_ns=100,
        created_at="2026-11-30T10:00:00Z",
    )

    result = runner.resume(plan.run_id)

    assert result["run_status"] == "attention_required"
    assert runner.store.load(plan.run_id)["resume_blocker"].startswith("host boot changed")
    assert batches.resume_calls == 0


def test_resume_blocks_when_sqlite_has_a_terminal_sample_without_a_sidecar(
    tmp_path, monkeypatch
) -> None:
    batches = _FakeBatches()
    runner = _fake_runner(tmp_path, monkeypatch, batches)
    plan = MeasurementPlan.from_mapping(_plan_document())
    runner.store.create(
        plan,
        execution_identity=runner.service.execution_identity,
        boot_id="boot-a",
        now_monotonic_ns=100,
        created_at="2026-11-30T10:00:00Z",
    )
    runner.store.update_manifest(
        plan.run_id,
        {"batch_id": "batch-1", "run_status": "running"},
    )
    slots = [
        {
            "output_slot": sample.sample_id,
            "execution_status": "not_accepted",
            "coordinator_state": "planned",
        }
        for sample in plan.samples
    ]
    slots[0]["execution_status"] = "succeeded"
    slots[0]["coordinator_state"] = "succeeded"
    batches.report_value = {
        "slots": slots,
        "report_state": "partial",
        "requires_attention": False,
    }

    result = runner.resume(plan.run_id)

    assert result["run_status"] == "attention_required"
    assert runner.store.load(plan.run_id)["resume_blocker"].startswith(
        "sample_database_state_mismatch:"
    )
    assert batches.resume_calls == 0
    assert batches.report_value["slots"][0]["execution_status"] == "succeeded"
    assert batches.report_value["slots"][0]["coordinator_state"] == "succeeded"


def test_resume_blocks_when_terminal_sample_outcome_disagrees_with_sqlite(
    tmp_path, monkeypatch
) -> None:
    batches = _FakeBatches()
    runner = _fake_runner(tmp_path, monkeypatch, batches)
    plan = MeasurementPlan.from_mapping(_plan_document())
    runner.store.create(
        plan,
        execution_identity=runner.service.execution_identity,
        boot_id="boot-a",
        now_monotonic_ns=100,
        created_at="2026-11-30T10:00:00Z",
    )
    runner.store.update_manifest(
        plan.run_id,
        {"batch_id": "batch-1", "run_status": "running"},
    )
    completed = plan.samples[0]
    runner.store.write_sample(
        plan.run_id,
        completed.sample_id,
        {"status": "succeeded", "execution_status": "succeeded"},
    )
    batches.report_value = {
        "slots": [
            {
                "output_slot": sample.sample_id,
                "execution_status": "failed" if sample == completed else "not_accepted",
                "coordinator_state": "failed" if sample == completed else "planned",
            }
            for sample in plan.samples
        ],
        "report_state": "partial",
        "requires_attention": False,
    }

    result = runner.resume(plan.run_id)

    assert result["run_status"] == "attention_required"
    assert runner.store.load(plan.run_id)["resume_blocker"] == (
        f"sample_database_outcome_mismatch:{completed.sample_id}"
    )
    assert batches.resume_calls == 0


def test_resume_with_consistent_pending_slots_keeps_frozen_run_deadline(
    tmp_path, monkeypatch
) -> None:
    batches = _FakeBatches()
    runner = _fake_runner(tmp_path, monkeypatch, batches)
    plan = MeasurementPlan.from_mapping(_plan_document())
    manifest = runner.store.create(
        plan,
        execution_identity=runner.service.execution_identity,
        boot_id="boot-a",
        now_monotonic_ns=100,
        created_at="2026-11-30T10:00:00Z",
    )
    deadline = manifest["run_deadline_monotonic_ns"]
    runner.store.update_manifest(
        plan.run_id,
        {"batch_id": "batch-1", "run_status": "running"},
    )
    batches.report_value = {
        "slots": [
            {
                "output_slot": sample.sample_id,
                "execution_status": "not_accepted",
                "coordinator_state": "planned",
            }
            for sample in plan.samples
        ],
        "report_state": "partial",
        "requires_attention": False,
    }

    result = runner.resume(plan.run_id)

    assert result["run_status"] == "partial"
    assert batches.resume_calls == 1
    assert runner.store.load(plan.run_id)["run_deadline_monotonic_ns"] == deadline


def test_resume_stops_when_the_persisted_run_budget_is_exhausted(
    tmp_path, monkeypatch
) -> None:
    batches = _FakeBatches()
    runner = _fake_runner(tmp_path, monkeypatch, batches, now_ns=2_000_000_000)
    plan_document = _plan_document()
    plan_document["run_budget_seconds"] = 1
    plan = MeasurementPlan.from_mapping(plan_document)
    runner.store.create(
        plan,
        execution_identity=runner.service.execution_identity,
        boot_id="boot-a",
        now_monotonic_ns=100,
        created_at="2026-11-30T10:00:00Z",
    )

    result = runner.resume(plan.run_id)

    assert result["run_status"] == "run_budget_exhausted"
    assert batches.resume_calls == 0


@pytest.mark.parametrize(
    "run_status",
    ["complete", "attention_required", "artifact_size_unavailable"],
)
def test_expired_resume_preserves_completed_or_blocked_run_state(
    tmp_path, monkeypatch, run_status
) -> None:
    batches = _FakeBatches()
    runner = _fake_runner(tmp_path, monkeypatch, batches, now_ns=2_000_000_000)
    plan_document = _plan_document()
    plan_document["run_budget_seconds"] = 1
    plan = MeasurementPlan.from_mapping(plan_document)
    runner.store.create(
        plan,
        execution_identity=runner.service.execution_identity,
        boot_id="boot-a",
        now_monotonic_ns=100,
        created_at="2026-11-30T10:00:00Z",
    )
    values = {"run_status": run_status}
    if run_status == "attention_required":
        values["resume_blocker"] = "operator_review_required"
    runner.store.update_manifest(plan.run_id, values)

    result = runner.resume(plan.run_id)

    assert result["run_status"] == run_status
    assert runner.store.load(plan.run_id).get("resume_blocker") == values.get(
        "resume_blocker"
    )
    assert batches.resume_calls == 0


def test_report_flags_unknown_artifact_size_as_attention(tmp_path) -> None:
    plan = MeasurementPlan.from_mapping(_plan_document())
    store = MeasurementRunStore(tmp_path / "runs")
    store.create(
        plan,
        execution_identity={},
        boot_id="boot-a",
        now_monotonic_ns=100,
        created_at="2026-11-30T10:00:00Z",
    )
    store.update_manifest(
        plan.run_id,
        {"run_status": "artifact_size_unavailable"},
    )

    report = build_measurement_report(
        store=store,
        run_id=plan.run_id,
        database_path=None,
        output_directory=tmp_path / "output",
        create_contact_sheets=False,
    )

    assert report["attention_required"] is True


def test_expired_resume_recovers_inflight_sample_before_stopping_later_slots(
    tmp_path, monkeypatch
) -> None:
    class _RecoveringBatches(_FakeBatches):
        def __init__(self) -> None:
            super().__init__()
            self.slots = []
            self.scheduling_stopped_before_later_slot = None

        def report(self, batch_id):
            return {
                "slots": self.slots,
                "report_state": "partial",
                "requires_attention": False,
            }

        def resume(self, batch_id, *, workload_demands, observer):
            self.resume_calls += 1
            active_index = 1
            for index, sample in enumerate(observer.plan.samples):
                slot = {
                    "output_slot": sample.sample_id,
                    "coordinator_state": "running" if index == active_index else "failed",
                }
                if observer.should_skip_slot(slot):
                    continue
                if observer.should_stop_scheduling(slot):
                    break
                assert index == active_index
                break
            sample = observer.plan.samples[active_index]
            slot = {"output_slot": sample.sample_id, "coordinator_state": "running"}
            context = observer.begin_slot(slot)
            deadline = context.execution_deadline.deadline_monotonic_ns
            assert context.execution_deadline.request_if_expired(now_ns=deadline)
            observer.record(
                "supervisor_return",
                deadline + 5_000_000,
                {"process_group_terminated": False},
            )
            assert not observer.finish_slot(
                slot,
                {
                    **slot,
                    "service_job_id": "job-1",
                    "coordinator_state": "attention_required",
                },
            )
            self.scheduling_stopped_before_later_slot = observer.should_stop_scheduling(
                {"output_slot": observer.plan.samples[active_index + 1].sample_id}
            )
            return {"report_state": "attention_required", "requires_attention": True}

    batches = _RecoveringBatches()
    runner = _fake_runner(tmp_path, monkeypatch, batches, now_ns=2_000_000_000)
    plan_document = _plan_document()
    plan_document["run_budget_seconds"] = 1
    plan = MeasurementPlan.from_mapping(plan_document)
    manifest = runner.store.create(
        plan,
        execution_identity=runner.service.execution_identity,
        boot_id="boot-a",
        now_monotonic_ns=100,
        created_at="2026-11-30T10:00:00Z",
    )
    deadline = manifest["run_deadline_monotonic_ns"]
    runner.store.update_manifest(
        plan.run_id,
        {"batch_id": "batch-1", "run_status": "running"},
    )
    first = plan.samples[0]
    active = plan.samples[1]
    runner.store.write_sample(
        plan.run_id,
        first.sample_id,
        {"status": "failed", "execution_status": "failed"},
    )
    runner.store.write_sample(
        plan.run_id,
        active.sample_id,
        {
            "status": "running",
            "started_monotonic_ns": 100,
            "deadline_monotonic_ns": deadline,
            "deadline_reason": "run_budget",
        },
    )
    batches.slots = [
        {
            "output_slot": sample.sample_id,
            "execution_status": (
                "failed" if index == 0 else "running" if index == 1 else "not_accepted"
            ),
            "coordinator_state": "failed" if index == 0 else "running" if index == 1 else "planned",
        }
        for index, sample in enumerate(plan.samples)
    ]

    result = runner.resume(plan.run_id)

    record = runner.store.read_sample(plan.run_id, active.sample_id)
    assert result["run_status"] == "attention_required"
    assert batches.resume_calls == 1
    assert batches.scheduling_stopped_before_later_slot is True
    assert record["status"] == "deadline_termination_uncertain"
    assert record["termination_overrun_seconds"] == pytest.approx(0.005)


def test_resume_does_not_run_nonresumable_measurement_status(
    tmp_path, monkeypatch
) -> None:
    batches = _FakeBatches()
    runner = _fake_runner(tmp_path, monkeypatch, batches)
    plan = MeasurementPlan.from_mapping(_plan_document())
    runner.store.create(
        plan,
        execution_identity=runner.service.execution_identity,
        boot_id="boot-a",
        now_monotonic_ns=100,
        created_at="2026-11-30T10:00:00Z",
    )
    runner.store.update_manifest(
        plan.run_id, {"run_status": "measurement_unavailable"}
    )

    runner.resume(plan.run_id)

    assert batches.resume_calls == 0
    assert runner.store.load(plan.run_id)["run_status"] == "measurement_unavailable"


def test_resume_blocks_when_execution_identity_changes(tmp_path, monkeypatch) -> None:
    batches = _FakeBatches()
    runner = _fake_runner(tmp_path, monkeypatch, batches)
    plan = MeasurementPlan.from_mapping(_plan_document())
    runner.store.create(
        plan,
        execution_identity=runner.service.execution_identity,
        boot_id="boot-a",
        now_monotonic_ns=100,
        created_at="2026-11-30T10:00:00Z",
    )
    runner.service.execution_identity = {"adapter_id": "different-adapter"}

    result = runner.resume(plan.run_id)

    assert result["run_status"] == "attention_required"
    assert runner.store.load(plan.run_id)["resume_blocker"] == "execution_identity_changed"
    assert batches.resume_calls == 0


def test_resume_blocks_when_batch_report_omits_a_planned_slot(
    tmp_path, monkeypatch
) -> None:
    batches = _FakeBatches(
        {"slots": [], "report_state": "partial", "requires_attention": False}
    )
    runner = _fake_runner(tmp_path, monkeypatch, batches)
    plan = MeasurementPlan.from_mapping(_plan_document())
    runner.store.create(
        plan,
        execution_identity=runner.service.execution_identity,
        boot_id="boot-a",
        now_monotonic_ns=100,
        created_at="2026-11-30T10:00:00Z",
    )
    runner.store.update_manifest(
        plan.run_id, {"batch_id": "batch-1", "run_status": "running"}
    )

    result = runner.resume(plan.run_id)

    assert result["run_status"] == "attention_required"
    assert runner.store.load(plan.run_id)["resume_blocker"].startswith(
        "batch_slot_missing:"
    )
    assert batches.resume_calls == 0


def test_batch_submit_failure_marks_the_run_for_attention(tmp_path, monkeypatch) -> None:
    class _FailingBatches(_FakeBatches):
        def submit(self, *args, **kwargs):
            raise OSError("batch database unavailable")

    runner = _fake_runner(tmp_path, monkeypatch, _FailingBatches())
    plan = MeasurementPlan.from_mapping(_plan_document())

    with pytest.raises(OSError, match="batch database unavailable"):
        runner.run(plan)

    manifest = runner.store.load(plan.run_id)
    assert manifest["run_status"] == "attention_required"
    assert manifest["run_error"] == "OSError: batch database unavailable"


def test_macos_boot_identifier_uses_the_recorded_kernel_boot_time(monkeypatch) -> None:
    monkeypatch.setattr(runner_module.sys, "platform", "darwin")
    monkeypatch.setattr(
        runner_module.subprocess,
        "run",
        lambda *args, **kwargs: type("Result", (), {"stdout": "{ sec = 123, usec = 456 }"})(),
    )

    assert runner_module.read_boot_id() == "darwin:123:456"


def test_linux_boot_identifier_uses_the_kernel_uuid(monkeypatch) -> None:
    monkeypatch.setattr(runner_module.sys, "platform", "linux")
    monkeypatch.setattr(
        runner_module.Path,
        "read_text",
        lambda _path, encoding: "1234-boot-uuid\n",
    )

    assert runner_module.read_boot_id() == "linux:1234-boot-uuid"


def test_boot_identifier_reports_unavailable_and_unsupported_platforms(monkeypatch) -> None:
    monkeypatch.setattr(runner_module.sys, "platform", "linux")

    def fail_read(_path, encoding):
        raise OSError("procfs unavailable")

    monkeypatch.setattr(runner_module.Path, "read_text", fail_read)
    with pytest.raises(MeasurementError, match="cannot read the Linux boot identifier"):
        runner_module.read_boot_id()

    monkeypatch.setattr(runner_module.sys, "platform", "freebsd")
    with pytest.raises(MeasurementError, match="unsupported on freebsd"):
        runner_module.read_boot_id()


def test_macos_boot_identifier_rejects_unrecognized_output(monkeypatch) -> None:
    monkeypatch.setattr(runner_module.sys, "platform", "darwin")
    monkeypatch.setattr(
        runner_module.subprocess,
        "run",
        lambda *args, **kwargs: type("Result", (), {"stdout": "unexpected"})(),
    )

    with pytest.raises(MeasurementError, match="unsupported format"):
        runner_module.read_boot_id()


def test_report_builds_contact_sheet_only_from_artifacts_inside_output_root(
    tmp_path: Path,
) -> None:
    plan = MeasurementPlan.from_mapping(_plan_document())
    store = MeasurementRunStore(tmp_path / "runs")
    store.create(
        plan,
        execution_identity={},
        boot_id="boot-a",
        now_monotonic_ns=100,
        created_at="2026-11-30T10:00:00Z",
    )
    output_root = tmp_path / "output"
    output_root.mkdir()
    image_path = output_root / "sample.png"
    Image.new("RGB", (16, 16), "navy").save(image_path)
    sample = next(
        item
        for item in plan.samples
        if item.sample_type == "measurement"
        and item.block_number == 1
        and item.workload_id == "workshop"
        and item.profile_id == "square-512"
    )
    store.write_sample(
        plan.run_id,
        sample.sample_id,
        {
            "status": "succeeded",
            "artifact": {
                "artifact_id": "artifact-1",
                "path": str(image_path),
            },
        },
    )
    second = next(
        item
        for item in plan.samples
        if item.sample_type == "measurement"
        and item.block_number == 1
        and item.workload_id == "workshop"
        and item.profile_id == "square-1024"
    )
    outside_path = tmp_path / "outside.png"
    Image.new("RGB", (16, 16), "red").save(outside_path)
    store.write_sample(
        plan.run_id,
        second.sample_id,
        {
            "status": "succeeded",
            "artifact": {
                "artifact_id": "artifact-2",
                "path": str(outside_path),
            },
        },
    )

    report = build_measurement_report(
        store=store,
        run_id=plan.run_id,
        database_path=None,
        output_directory=output_root,
        create_contact_sheets=True,
    )

    contact_sheets = report["contact_sheets"]
    assert contact_sheets["status"] == "generated"
    assert len(contact_sheets["sheets"]) == 2
    workshop_sheet = next(
        item for item in contact_sheets["sheets"] if item["workload_id"] == "workshop"
    )
    assert workshop_sheet["designated_block_number"] == 1
    assert workshop_sheet["tile_count"] == 4
    assert workshop_sheet["placeholder_count"] == 3
    assert len(workshop_sheet["tiles"]) == 4
    assert any(
        item["sample_id"] == second.sample_id
        and item["reason"] == "artifact_path_unavailable"
        for item in contact_sheets["skipped_artifacts"]
    )
    assert any(
        item["profile_id"] == "portrait-768"
        and item["placeholder_reason"] == "sample_not_completed"
        for item in workshop_sheet["tiles"]
    )
    references = {item["sample_id"]: item for item in report["sample_references"]}
    assert references[sample.sample_id]["artifact_path"] == str(image_path)
    assert references[second.sample_id]["artifact_path"] == str(outside_path)
    assert Path(workshop_sheet["path"]).is_file()
