from __future__ import annotations

import pytest

from media_generation.execution_deadline import ExecutionDeadline


def test_deadline_uses_earlier_attempt_or_run_limit() -> None:
    attempt_first = ExecutionDeadline.earlier(
        attempt_deadline_ns=30,
        run_deadline_ns=40,
    )
    run_first = ExecutionDeadline.earlier(
        attempt_deadline_ns=40,
        run_deadline_ns=30,
    )

    assert attempt_first.deadline_monotonic_ns == 30
    assert attempt_first.reason == "attempt_deadline"
    assert run_first.deadline_monotonic_ns == 30
    assert run_first.reason == "run_budget"


def test_expiry_is_observed_by_poll_and_keeps_first_observation() -> None:
    deadline = ExecutionDeadline(
        deadline_monotonic_ns=100,
        reason="attempt_deadline",
    )

    assert deadline.request_if_expired(now_ns=99) is False
    assert deadline.requested_at_monotonic_ns is None
    assert deadline.request_if_expired(now_ns=100) is True
    assert deadline.requested_at_monotonic_ns == 100
    assert deadline.request_if_expired(now_ns=125) is True
    assert deadline.requested_at_monotonic_ns == 100


def test_deadline_reports_cleanup_overrun_after_expiry() -> None:
    deadline = ExecutionDeadline(deadline_monotonic_ns=100, reason="run_budget")

    assert deadline.overrun_seconds(90) == 0.0
    assert deadline.overrun_seconds(150_000_100) == pytest.approx(0.15)


@pytest.mark.parametrize(
    ("attempt_deadline_ns", "run_deadline_ns"),
    [(None, None), (True, 10), (10, False)],
)
def test_earlier_rejects_missing_and_boolean_deadlines(
    attempt_deadline_ns: object,
    run_deadline_ns: object,
) -> None:
    with pytest.raises(ValueError):
        ExecutionDeadline.earlier(
            attempt_deadline_ns=attempt_deadline_ns,
            run_deadline_ns=run_deadline_ns,
        )


def test_direct_deadline_rejects_invalid_values() -> None:
    with pytest.raises(ValueError):
        ExecutionDeadline(deadline_monotonic_ns=True, reason="attempt")
    with pytest.raises(ValueError):
        ExecutionDeadline(deadline_monotonic_ns=0, reason="")


def test_deadline_rejects_invalid_reason_clock_and_completion_values() -> None:
    with pytest.raises(ValueError, match="non-negative"):
        ExecutionDeadline(deadline_monotonic_ns=-1, reason="attempt_deadline")
    with pytest.raises(ValueError, match="reason"):
        ExecutionDeadline(deadline_monotonic_ns=1, reason="unknown")
    deadline = ExecutionDeadline(deadline_monotonic_ns=1, reason="attempt_deadline")
    with pytest.raises(ValueError, match="now_ns"):
        deadline.request_if_expired(now_ns=True)
    with pytest.raises(ValueError, match="completed_at_ns"):
        deadline.overrun_seconds(True)


def test_equal_deadlines_are_attributed_to_the_run_budget() -> None:
    deadline = ExecutionDeadline.earlier(
        attempt_deadline_ns=10,
        run_deadline_ns=10,
    )

    assert deadline.reason == "run_budget"
