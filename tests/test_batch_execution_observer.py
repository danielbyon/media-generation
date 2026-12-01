from __future__ import annotations

from pathlib import Path
from typing import Mapping

from media_generation.batch_execution import GenerationBatchService
from media_generation.domain import GenerationRequest
from media_generation.service import GenerationService
from media_generation.batch_execution_observer import BatchExecutionContext


class _Observer:
    def __init__(self, *, stop_after_first: bool = False, fail_before_first: bool = False) -> None:
        self.created: list[str] = []
        self.begun: list[str] = []
        self.finished: list[tuple[str, str]] = []
        self.unavailable: list[str] = []
        self.stop_after_first = stop_after_first
        self.fail_before_first = fail_before_first

    def on_batch_created(self, batch_id: str) -> None:
        self.created.append(batch_id)

    def should_skip_slot(self, slot: Mapping[str, object]) -> bool:
        return False

    def should_stop_scheduling(self, slot: Mapping[str, object]) -> bool:
        return False

    def begin_slot(self, slot: Mapping[str, object]) -> BatchExecutionContext:
        sample_id = str(slot["output_slot"])
        if self.fail_before_first:
            raise OSError("measurement sidecar unavailable")
        self.begun.append(sample_id)
        return BatchExecutionContext()

    def finish_slot(
        self,
        slot: Mapping[str, object],
        updated_slot: Mapping[str, object],
    ) -> bool:
        self.finished.append(
            (str(slot["output_slot"]), str(updated_slot["coordinator_state"]))
        )
        return not self.stop_after_first or len(self.finished) < 1

    def mark_unavailable(self, reason: str) -> None:
        self.unavailable.append(reason)


def _requests() -> tuple[GenerationRequest, ...]:
    return (
        GenerationRequest("first sample", seed=1, width=64, height=64, output_slot="one"),
        GenerationRequest("second sample", seed=2, width=64, height=64, output_slot="two"),
    )


def _batch_service(tmp_path: Path) -> GenerationBatchService:
    return GenerationBatchService(
        GenerationService(tmp_path / "generation.sqlite3", tmp_path / "images")
    )


def test_batch_observer_sees_persisted_run_and_each_durable_slot(tmp_path: Path) -> None:
    observer = _Observer()

    report = _batch_service(tmp_path).submit(
        "observed-batch",
        _requests(),
        observer=observer,
    )

    assert observer.created == [report["batch_id"]]
    assert observer.begun == ["one", "two"]
    assert observer.finished == [("one", "succeeded"), ("two", "succeeded")]
    assert report["report_state"] == "complete"
    assert observer.unavailable == []


def test_observer_can_stop_later_slots_without_changing_completed_generation(
    tmp_path: Path,
) -> None:
    observer = _Observer(stop_after_first=True)

    report = _batch_service(tmp_path).submit(
        "stop-after-one",
        _requests(),
        observer=observer,
    )

    assert observer.begun == ["one"]
    assert observer.finished == [("one", "succeeded")]
    assert report["slots"][0]["coordinator_state"] == "succeeded"
    assert report["slots"][1]["coordinator_state"] == "planned"


def test_observer_can_stop_before_authorizing_the_next_slot(tmp_path: Path) -> None:
    class _StopBeforeSecond(_Observer):
        def should_stop_scheduling(self, slot: Mapping[str, object]) -> bool:
            return slot.get("output_slot") == "two"

    observer = _StopBeforeSecond()

    report = _batch_service(tmp_path).submit(
        "stop-before-second",
        _requests(),
        observer=observer,
    )

    assert observer.begun == ["one"]
    assert observer.finished == [("one", "succeeded")]
    assert report["slots"][1]["coordinator_state"] == "planned"


def test_observer_can_skip_a_terminal_slot_and_continue_the_batch(
    tmp_path: Path,
) -> None:
    class _SkipFirst(_Observer):
        def should_skip_slot(self, slot: Mapping[str, object]) -> bool:
            return slot.get("output_slot") == "one"

    observer = _SkipFirst()

    report = _batch_service(tmp_path).submit(
        "skip-terminal-slot",
        _requests(),
        max_attempts=1,
        observer=observer,
    )

    assert observer.begun == ["two"]
    assert report["slots"][0]["execution_status"] == "not_accepted"
    assert report["slots"][1]["execution_status"] == "succeeded"


def test_begin_observer_failure_prevents_admission_without_raising(tmp_path: Path) -> None:
    observer = _Observer(fail_before_first=True)

    report = _batch_service(tmp_path).submit(
        "observer-failed-before-slot",
        _requests(),
        observer=observer,
    )

    assert report["slots"][0]["coordinator_state"] == "planned"
    assert observer.unavailable == ["measurement_observer_failed"]
