from __future__ import annotations

import time
from pathlib import Path

import pytest

from media_generation import engine
from media_generation.domain import GenerationRequest
from media_generation.errors import GenerationExecutionError, PublicationIncompleteError
from media_generation.execution_deadline import ExecutionDeadline
from media_generation.service import GenerationService
from media_generation.supervisor import ProcessSupervisor
from test_engine_adapter import (
    RUNTIME,
    _adapter,
    build_bundle,
    heavy_admission_profile,
    heavy_workload_demand,
)


@pytest.fixture(autouse=True)
def synthetic_runtime(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(engine, "capture_runtime_fingerprint", lambda: dict(RUNTIME))


def _service(tmp_path: Path, bundle) -> GenerationService:
    output = tmp_path / "images"
    return GenerationService(
        tmp_path / "generation.sqlite3",
        output,
        adapter=_adapter(bundle, output),
        admission_profile=heavy_admission_profile(),
    )


def _request() -> GenerationRequest:
    return GenerationRequest("a red cube", seed=7, width=64, height=64)


def test_expired_deadline_stops_native_execution_before_child_launch(tmp_path: Path) -> None:
    bundle = build_bundle(tmp_path)
    service = _service(tmp_path, bundle)
    deadline = ExecutionDeadline(
        deadline_monotonic_ns=time.monotonic_ns() - 1,
        reason="attempt_deadline",
    )
    queued = service.enqueue(
        "deadline-before-launch",
        _request(),
        max_attempts=2,
        workload_demand=heavy_workload_demand(),
    )

    with pytest.raises(GenerationExecutionError):
        service.submit(
            "deadline-before-launch",
            _request(),
            workload_demand=heavy_workload_demand(),
            execution_deadline=deadline,
        )

    provenance = service.get_provenance(queued.job_id)
    assert deadline.requested_at_monotonic_ns is not None
    assert provenance["status"] == "failed"
    assert provenance["artifact"] is None
    assert len(provenance["attempts"]) == 1
    attempt = provenance["attempts"][0]
    assert attempt["failure_class"] == "terminal"
    assert attempt["termination_proven"] is True
    assert service.get_execution(queued.job_id)["launch"] is None
    assert service._store.resource_snapshot()["state"] == "available"


def test_deadline_terminates_running_native_process_and_prevents_retry(
    tmp_path: Path,
) -> None:
    bundle = build_bundle(tmp_path)
    bundle.set_mode(behavior="sleep", sleep_seconds=30)
    service = _service(tmp_path, bundle)
    deadline = ExecutionDeadline(
        deadline_monotonic_ns=time.monotonic_ns() + 150_000_000,
        reason="attempt_deadline",
    )
    queued = service.enqueue(
        "deadline-during-run",
        _request(),
        max_attempts=2,
        workload_demand=heavy_workload_demand(),
    )

    with pytest.raises(GenerationExecutionError):
        service.submit(
            "deadline-during-run",
            _request(),
            workload_demand=heavy_workload_demand(),
            execution_deadline=deadline,
        )

    provenance = service.get_provenance(queued.job_id)
    assert deadline.requested_at_monotonic_ns is not None
    assert provenance["status"] == "failed"
    assert provenance["artifact"] is None
    assert len(provenance["attempts"]) == 1
    assert provenance["attempts"][0]["failure_class"] == "terminal"
    execution = service.get_execution(queued.job_id)
    assert execution["observed"]["process_group_terminated"] is True
    assert service._store.resource_snapshot()["state"] == "available"


def test_uncertain_group_termination_keeps_resource_quarantined(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    bundle = build_bundle(tmp_path)
    bundle.set_mode(behavior="sleep", sleep_seconds=30)
    service = _service(tmp_path, bundle)
    deadline = ExecutionDeadline(
        deadline_monotonic_ns=time.monotonic_ns() + 100_000_000,
        reason="attempt_deadline",
    )
    queued = service.enqueue(
        "deadline-uncertain-termination",
        _request(),
        max_attempts=2,
        workload_demand=heavy_workload_demand(),
    )
    monkeypatch.setattr(
        ProcessSupervisor,
        "_wait_group_empty",
        staticmethod(lambda _pid: False),
    )

    with pytest.raises(GenerationExecutionError):
        service.submit(
            "deadline-uncertain-termination",
            _request(),
            workload_demand=heavy_workload_demand(),
            execution_deadline=deadline,
        )

    provenance = service.get_provenance(queued.job_id)
    assert deadline.requested_at_monotonic_ns is not None
    assert len(provenance["attempts"]) == 1
    assert provenance["attempts"][0]["failure_class"] == "ambiguous"
    assert service._store.resource_snapshot()["state"] == "quarantined"


def test_deadline_option_rejects_adapters_without_native_stop_support(
    tmp_path: Path,
) -> None:
    service = GenerationService(
        tmp_path / "generation.sqlite3",
        tmp_path / "images",
    )
    deadline = ExecutionDeadline(deadline_monotonic_ns=1, reason="attempt_deadline")

    with pytest.raises(ValueError, match="native image"):
        service.submit("unsupported-deadline", _request(), execution_deadline=deadline)


def test_timing_observer_records_native_boundaries_without_changing_success(
    tmp_path: Path,
) -> None:
    class Observer:
        def __init__(self) -> None:
            self.events: list[str] = []
            self.unavailable: list[str] = []

        def record(self, event, monotonic_ns, details) -> None:
            self.events.append(event)

        def mark_unavailable(self, reason: str) -> None:
            self.unavailable.append(reason)

    bundle = build_bundle(tmp_path)
    service = _service(tmp_path, bundle)
    observer = Observer()

    result = service.submit(
        "timing-observed-native-success",
        _request(),
        workload_demand=heavy_workload_demand(),
        timing_observer=observer,
    )

    assert result.status == "succeeded"
    assert {
        "attempt_claimed",
        "writer_entry",
        "child_launched",
        "supervisor_return",
        "backend_output_complete",
        "writer_exit",
        "publication_entry",
        "publication_return",
        "durable_terminal",
    } <= set(observer.events)
    assert observer.unavailable == []


def test_durable_terminal_event_is_omitted_when_failure_cannot_be_persisted(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class Observer:
        def __init__(self) -> None:
            self.events: list[str] = []
            self.unavailable: list[str] = []

        def record(self, event, monotonic_ns, details) -> None:
            self.events.append(event)

        def mark_unavailable(self, reason: str) -> None:
            self.unavailable.append(reason)

    bundle = build_bundle(tmp_path)
    service = _service(tmp_path, bundle)
    observer = Observer()

    def fail_publication(*args, **kwargs):
        raise OSError("publication finalization failed")

    monkeypatch.setattr(service._publication, "publish", fail_publication)
    monkeypatch.setattr(service._store, "fail_execution", lambda *args, **kwargs: False)

    with pytest.raises(PublicationIncompleteError):
        service.submit(
            "timing-without-durable-terminal",
            _request(),
            workload_demand=heavy_workload_demand(),
            timing_observer=observer,
        )

    assert "durable_terminal" not in observer.events


def test_timing_observer_errors_do_not_fail_generation(tmp_path: Path) -> None:
    class BrokenObserver:
        def __init__(self) -> None:
            self.unavailable: list[str] = []

        def record(self, event, monotonic_ns, details) -> None:
            raise OSError("observer storage failed")

        def mark_unavailable(self, reason: str) -> None:
            self.unavailable.append(reason)

    bundle = build_bundle(tmp_path)
    service = _service(tmp_path, bundle)
    observer = BrokenObserver()

    result = service.submit(
        "timing-observer-failure",
        _request(),
        workload_demand=heavy_workload_demand(),
        timing_observer=observer,
    )

    assert result.status == "succeeded"
    assert observer.unavailable
    assert service._store.resource_snapshot()["state"] == "available"
