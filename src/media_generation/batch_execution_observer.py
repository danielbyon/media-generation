"""Optional observer hooks for durable batch execution."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Protocol

from .execution_deadline import ExecutionDeadline
from .execution_timing import ExecutionTimingObserver


@dataclass(frozen=True, slots=True)
class BatchExecutionContext:
    """Per-slot deadline and timing observer supplied by an opt-in run."""

    execution_deadline: ExecutionDeadline | None = None
    timing_observer: ExecutionTimingObserver | None = None


class BatchExecutionObserver(Protocol):
    """Observe batch and slot boundaries without owning execution state."""

    def on_batch_created(self, batch_id: str) -> None:
        """Persist the service batch identity before any slot is advanced."""

    def should_skip_slot(self, slot: Mapping[str, object]) -> bool:
        """Return whether a finished observed sample must not be retried."""

    def should_stop_scheduling(self, slot: Mapping[str, object]) -> bool:
        """Return whether a new sample should remain pending under run limits."""

    def begin_slot(self, slot: Mapping[str, object]) -> BatchExecutionContext:
        """Persist sample start state and return its optional execution hooks."""

    def finish_slot(
        self,
        slot: Mapping[str, object],
        updated_slot: Mapping[str, object],
    ) -> bool:
        """Persist one completed sample and return whether scheduling may continue."""

    def mark_unavailable(self, reason: str) -> None:
        """Record that the measurement observer cannot produce reliable data."""
