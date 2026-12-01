from __future__ import annotations

from media_generation.execution_timing import notify_timing


class _Observer:
    def __init__(self) -> None:
        self.events: list[tuple[str, int, dict[str, object]]] = []
        self.unavailable: list[str] = []

    def record(
        self,
        event: str,
        monotonic_ns: int,
        details: dict[str, object],
    ) -> None:
        self.events.append((event, monotonic_ns, details))

    def mark_unavailable(self, reason: str) -> None:
        self.unavailable.append(reason)


def test_notify_timing_records_events_without_changing_the_caller() -> None:
    observer = _Observer()

    assert notify_timing(observer, "child_launched", 123, {"pid": 7}) is True
    assert observer.events == [("child_launched", 123, {"pid": 7})]


def test_timing_observer_failure_is_swallowed_and_marked_unavailable() -> None:
    class BrokenObserver(_Observer):
        def record(self, event, monotonic_ns, details) -> None:
            raise OSError("sidecar is unavailable")

    observer = BrokenObserver()

    assert notify_timing(observer, "child_launched", 123, {}) is False
    assert observer.unavailable == ["timing_observer_failed"]


def test_absent_timing_observer_has_no_effect() -> None:
    assert notify_timing(None, "child_launched", 123, {}) is True


def test_failure_to_mark_timing_unavailable_is_also_contained() -> None:
    class BrokenObserver(_Observer):
        def record(self, event, monotonic_ns, details) -> None:
            raise OSError("timing sink failed")

        def mark_unavailable(self, reason: str) -> None:
            raise OSError("status sink failed")

    assert notify_timing(BrokenObserver(), "child_launched", 123, {}) is False
