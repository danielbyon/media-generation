from __future__ import annotations

import json

import pytest

from media_generation.measurement_runs import (
    MAX_ATTEMPT_BUDGET_SECONDS,
    MAX_RUN_BUDGET_SECONDS,
    MeasurementError,
    MeasurementPlan,
    MeasurementRunStore,
)


def _plan_document() -> dict[str, object]:
    profiles = [
        {"profile_id": "square-512", "width": 512, "height": 512},
        {"profile_id": "square-1024", "width": 1024, "height": 1024},
        {"profile_id": "landscape-768", "width": 768, "height": 512},
        {"profile_id": "portrait-768", "width": 512, "height": 768},
    ]
    workloads = []
    for workload_id, prompt in (
        ("workshop", "a painter at a workbench"),
        ("rainy-city", "a rainy street at dusk"),
    ):
        workloads.append(
            {
                "workload_id": workload_id,
                "request": {
                    "prompt": prompt,
                    "seed": 29,
                    "width": 512,
                    "height": 512,
                    "output_slot": "template",
                },
                "demands": {profile["profile_id"]: {} for profile in profiles},
            }
        )
    return {
        "schema": "media-generation.measurement-plan",
        "schema_version": 1,
        "run_id": "run-2026-11-30-a",
        "schedule_seed": 493,
        "repetitions": 10,
        "smoke_workload_id": "workshop",
        "attempt_budget_seconds": 1800,
        "pilot_sample_limit_seconds": 1500,
        "run_budget_seconds": 129600,
        "artifact_limit_bytes": 1_073_741_824,
        "profiles": profiles,
        "workloads": workloads,
    }


def test_plan_builds_four_smokes_and_ten_randomized_complete_blocks() -> None:
    plan = MeasurementPlan.from_mapping(_plan_document())

    assert len(plan.samples) == 84
    smoke = [sample for sample in plan.samples if sample.sample_type == "smoke"]
    measured = [sample for sample in plan.samples if sample.sample_type == "measurement"]
    assert len(smoke) == 4
    assert {sample.profile_id for sample in smoke} == {
        "square-512",
        "square-1024",
        "landscape-768",
        "portrait-768",
    }
    assert len(measured) == 80
    for block_number in range(1, 11):
        block = [sample for sample in measured if sample.block_number == block_number]
        assert len(block) == 8
        assert {
            (sample.workload_id, sample.profile_id) for sample in block
        } == {
            (workload_id, profile_id)
            for workload_id in ("workshop", "rainy-city")
            for profile_id in (
                "square-512",
                "square-1024",
                "landscape-768",
                "portrait-768",
            )
        }

    repeated = MeasurementPlan.from_mapping(_plan_document())
    assert [item.sample_id for item in plan.samples] == [
        item.sample_id for item in repeated.samples
    ]
    assert len({sample.sample_id for sample in plan.samples}) == 84
    for sample in plan.samples:
        profile = next(item for item in plan.profiles if item.profile_id == sample.profile_id)
        assert sample.request.width == profile.width
        assert sample.request.height == profile.height
        assert sample.request.output_slot == sample.sample_id


@pytest.mark.parametrize("profile_count", [2, 3])
def test_plan_requires_four_profiles_for_the_pilot_schedule(profile_count: int) -> None:
    document = _plan_document()
    document["profiles"] = document["profiles"][:profile_count]

    with pytest.raises(MeasurementError, match="exactly four pilot dimensions"):
        MeasurementPlan.from_mapping(document)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("attempt_budget_seconds", MAX_ATTEMPT_BUDGET_SECONDS + 1),
        ("run_budget_seconds", MAX_RUN_BUDGET_SECONDS + 1),
        ("artifact_limit_bytes", 1_073_741_825),
    ],
)
def test_plan_rejects_budgets_above_approved_software_limits(
    field: str,
    value: int,
) -> None:
    document = _plan_document()
    document[field] = value

    with pytest.raises(MeasurementError):
        MeasurementPlan.from_mapping(document)


def test_plan_rejects_pilot_limit_above_attempt_deadline() -> None:
    document = _plan_document()
    document["pilot_sample_limit_seconds"] = 1801

    with pytest.raises(MeasurementError, match="cannot exceed the attempt budget"):
        MeasurementPlan.from_mapping(document)


def test_plan_rejects_duplicate_or_incomplete_cell_inputs() -> None:
    duplicate_profile = _plan_document()
    profiles = duplicate_profile["profiles"]
    assert isinstance(profiles, list)
    profiles[1] = dict(profiles[0])
    with pytest.raises(MeasurementError, match="profile"):
        MeasurementPlan.from_mapping(duplicate_profile)

    incomplete_demand = _plan_document()
    workloads = incomplete_demand["workloads"]
    assert isinstance(workloads, list)
    workloads[0]["demands"] = {"square-512": {}}
    with pytest.raises(MeasurementError, match="demand"):
        MeasurementPlan.from_mapping(incomplete_demand)


def test_plan_file_reader_handles_valid_duplicate_oversized_and_missing_files(
    tmp_path,
) -> None:
    plan_path = tmp_path / "plan.json"
    plan_path.write_text(json.dumps(_plan_document()), encoding="utf-8")
    assert len(MeasurementPlan.from_file(plan_path).samples) == 84

    plan_path.write_text('{"schema":"first","schema":"second"}', encoding="utf-8")
    with pytest.raises(MeasurementError, match="duplicate JSON object key"):
        MeasurementPlan.from_file(plan_path)

    plan_path.write_bytes(b" " * (2 * 1024 * 1024 + 1))
    with pytest.raises(MeasurementError, match="2 MiB"):
        MeasurementPlan.from_file(plan_path)

    with pytest.raises(MeasurementError, match="cannot read"):
        MeasurementPlan.from_file(tmp_path / "missing.json")


def test_plan_rejects_wrong_schema_keys_and_versions() -> None:
    extra_field = _plan_document()
    extra_field["unexpected"] = True
    with pytest.raises(MeasurementError, match="invalid set"):
        MeasurementPlan.from_mapping(extra_field)

    wrong_schema = _plan_document()
    wrong_schema["schema"] = "other"
    with pytest.raises(MeasurementError, match="unsupported measurement plan schema"):
        MeasurementPlan.from_mapping(wrong_schema)

    wrong_version = _plan_document()
    wrong_version["schema_version"] = 2
    with pytest.raises(MeasurementError, match="schema version"):
        MeasurementPlan.from_mapping(wrong_version)


def test_run_store_persists_original_monotonic_budget_and_sidecar_samples(
    tmp_path,
) -> None:
    plan = MeasurementPlan.from_mapping(_plan_document())
    store = MeasurementRunStore(tmp_path / "runs")

    manifest = store.create(
        plan,
        execution_identity={"adapter_id": "stable-diffusion-cpp"},
        boot_id="boot-a",
        now_monotonic_ns=50_000,
        created_at="2026-11-30T10:00:00Z",
    )

    expected_deadline = 50_000 + MAX_RUN_BUDGET_SECONDS * 1_000_000_000
    assert manifest["run_deadline_monotonic_ns"] == expected_deadline
    loaded = store.load(plan.run_id)
    assert loaded["run_deadline_monotonic_ns"] == expected_deadline
    assert store.remaining_run_budget_ns(
        loaded,
        boot_id="boot-a",
        now_monotonic_ns=60_000,
    ) == expected_deadline - 60_000
    assert store.remaining_run_budget_ns(
        loaded,
        boot_id="boot-a",
        now_monotonic_ns=expected_deadline + 1,
    ) == 0
    with pytest.raises(MeasurementError, match="boot"):
        store.remaining_run_budget_ns(
            loaded,
            boot_id="boot-b",
            now_monotonic_ns=60_000,
        )

    first = plan.samples[0]
    store.write_sample(plan.run_id, first.sample_id, {"status": "running"})
    sample_record = store.read_sample(plan.run_id, first.sample_id)
    assert sample_record["sample_id"] == first.sample_id
    assert sample_record["status"] == "running"
    assert sample_record["schema"] == "media-generation.measurement-sample"
    assert json.loads(
        store.manifest_path(plan.run_id).read_text(encoding="utf-8")
    )["boot_id"] == "boot-a"


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("execution_identity", [], "execution_identity"),
        ("boot_id", "", "boot_id"),
        ("now_monotonic_ns", True, "now_monotonic_ns"),
        ("created_at", "", "created_at"),
    ],
)
def test_run_store_rejects_invalid_creation_identity(
    tmp_path,
    field: str,
    value: object,
    message: str,
) -> None:
    plan = MeasurementPlan.from_mapping(_plan_document())
    store = MeasurementRunStore(tmp_path / "runs")
    values: dict[str, object] = {
        "execution_identity": {},
        "boot_id": "boot-a",
        "now_monotonic_ns": 100,
        "created_at": "2026-11-30T10:00:00Z",
    }
    values[field] = value
    with pytest.raises(MeasurementError, match=message):
        store.create(plan, **values)


def test_run_store_rejects_unknown_samples_and_existing_run_ids(tmp_path) -> None:
    plan = MeasurementPlan.from_mapping(_plan_document())
    store = MeasurementRunStore(tmp_path / "runs")
    store.create(
        plan,
        execution_identity={},
        boot_id="boot-a",
        now_monotonic_ns=100,
        created_at="2026-11-30T10:00:00Z",
    )

    with pytest.raises(MeasurementError, match="sample"):
        store.write_sample(plan.run_id, "unknown", {"status": "running"})
    with pytest.raises(MeasurementError, match="exists"):
        store.create(
            plan,
            execution_identity={},
            boot_id="boot-a",
            now_monotonic_ns=200,
            created_at="2026-11-30T10:01:00Z",
        )


def test_run_store_rejects_partial_existing_run_and_reserved_identity_overrides(
    tmp_path,
) -> None:
    plan = MeasurementPlan.from_mapping(_plan_document())
    store = MeasurementRunStore(tmp_path / "runs")
    run_directory = store.run_directory(plan.run_id)
    run_directory.mkdir(parents=True)

    with pytest.raises(MeasurementError, match="already exists"):
        store.create(
            plan,
            execution_identity={},
            boot_id="boot-a",
            now_monotonic_ns=100,
            created_at="2026-11-30T10:00:00Z",
        )

    run_directory.rmdir()
    store.create(
        plan,
        execution_identity={},
        boot_id="boot-a",
        now_monotonic_ns=100,
        created_at="2026-11-30T10:00:00Z",
    )
    sample = plan.samples[0]
    with pytest.raises(MeasurementError, match="identity fields"):
        store.write_sample(
            plan.run_id,
            sample.sample_id,
            {"status": "running", "run_id": "other-run"},
        )
    with pytest.raises(MeasurementError, match="immutable plan fields"):
        store.update_manifest(
            plan.run_id,
            {"run_deadline_monotonic_ns": 1},
        )


def test_run_store_validates_schema_version_and_separates_corrupt_records(
    tmp_path,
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

    manifest_path = store.manifest_path(plan.run_id)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["schema_version"] = 99
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(MeasurementError, match="schema version"):
        store.load(plan.run_id)

    manifest["schema_version"] = 1
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    first = plan.samples[0]
    sample_path = store.sample_path(plan.run_id, first.sample_id)
    sample_path.write_text("{broken", encoding="utf-8")
    records = store.list_samples(plan.run_id)
    assert records[0]["status"] == "record_invalid"
    assert "record_error" in records[0]

    store.write_sample(plan.run_id, first.sample_id, {"status": "scheduled"})
    sample_record = json.loads(sample_path.read_text(encoding="utf-8"))
    sample_record["schema_version"] = 99
    sample_path.write_text(json.dumps(sample_record), encoding="utf-8")
    assert store.list_samples(plan.run_id)[0]["status"] == "record_invalid"
