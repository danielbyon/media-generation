"""Monotonic deadlines polled by supervised execution."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Literal


DeadlineReason = Literal["attempt_deadline", "run_budget"]


@dataclass(slots=True)
class ExecutionDeadline:
    """Describe a deadline for an existing stop predicate to enforce.

    This value starts no timer and creates no worker. The supervisor's normal
    stop poll calls :meth:`request_if_expired`; the first observed expiry is
    retained so later code can report the request and cleanup overrun.
    """

    deadline_monotonic_ns: int
    reason: DeadlineReason
    requested_at_monotonic_ns: int | None = field(default=None, init=False)

    def __post_init__(self) -> None:
        if (
            type(self.deadline_monotonic_ns) is not int
            or self.deadline_monotonic_ns < 0
        ):
            raise ValueError("deadline_monotonic_ns must be a non-negative integer")
        if self.reason not in {"attempt_deadline", "run_budget"}:
            raise ValueError("reason must identify an attempt or run budget deadline")

    @classmethod
    def earlier(
        cls,
        *,
        attempt_deadline_ns: int,
        run_deadline_ns: int,
    ) -> ExecutionDeadline:
        """Return the earlier deadline, preferring the run limit when equal."""
        for value in (attempt_deadline_ns, run_deadline_ns):
            if type(value) is not int or value < 0:
                raise ValueError("deadlines must be non-negative integers")
        if run_deadline_ns <= attempt_deadline_ns:
            return cls(run_deadline_ns, "run_budget")
        return cls(attempt_deadline_ns, "attempt_deadline")

    def request_if_expired(self, *, now_ns: int | None = None) -> bool:
        """Return true once the monotonic clock reaches this deadline."""
        current = time.monotonic_ns() if now_ns is None else now_ns
        if type(current) is not int or current < 0:
            raise ValueError("now_ns must be a non-negative integer")
        if current < self.deadline_monotonic_ns:
            return False
        if self.requested_at_monotonic_ns is None:
            self.requested_at_monotonic_ns = current
        return True

    def overrun_seconds(self, completed_at_ns: int) -> float:
        """Return time elapsed beyond the deadline when cleanup completed."""
        if type(completed_at_ns) is not int or completed_at_ns < 0:
            raise ValueError("completed_at_ns must be a non-negative integer")
        return max(0, completed_at_ns - self.deadline_monotonic_ns) / 1_000_000_000
