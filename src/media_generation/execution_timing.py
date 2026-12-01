"""Optional timing events that cannot change generation outcomes."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Protocol


class ExecutionTimingObserver(Protocol):
    """Receive monotonic execution events for measurement records."""

    def record(
        self,
        event: str,
        monotonic_ns: int,
        details: Mapping[str, object],
    ) -> None:
        """Store one timing event in the observer's in-memory record."""

    def mark_unavailable(self, reason: str) -> None:
        """Mark the current measurement as incomplete after an observer error."""


def notify_timing(
    observer: ExecutionTimingObserver | None,
    event: str,
    monotonic_ns: int,
    details: Mapping[str, object],
) -> bool:
    """Send one event and contain observer errors outside generation logic."""
    if observer is None:
        return True
    try:
        observer.record(event, monotonic_ns, details)
    except Exception:
        try:
            observer.mark_unavailable("timing_observer_failed")
        except Exception:
            pass
        return False
    return True
