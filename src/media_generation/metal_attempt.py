"""Pressure and deadline checks for a transient Metal image attempt."""

from __future__ import annotations

import threading
import time
from collections.abc import Callable

from .darwin import PressureSample, physical_memory_bytes, read_pressure
from .errors import BackendPreparationError
from .supervisor import StopReason

_SAMPLE_SECONDS = 5
_DEADLINE_NS = 30 * 60 * 1_000_000_000
_STALE_NS = 2 * _SAMPLE_SECONDS * 1_000_000_000


def _continuous_time_ns() -> int:
    """Use the Darwin monotonic clock that advances during workstation sleep."""
    return time.clock_gettime_ns(time.CLOCK_MONOTONIC)


def _paging_delta(previous: PressureSample, sample: PressureSample) -> tuple[int, int]:
    return (
        sample.swap_in_pages - previous.swap_in_pages,
        sample.swap_out_pages - previous.swap_out_pages,
    )


class _PressureAssessment:
    """Track consecutive unavailable readings or warning-level paging."""

    def __init__(self, idle: tuple[int, int] = (0, 0)) -> None:
        self.idle = idle
        self.previous: PressureSample | None = None
        self.missing = 0
        self.warning_paging = 0
        self.stop_reason: StopReason | None = None

    def observe(self, sample: PressureSample | None) -> None:
        if self.stop_reason is not None:
            return
        if sample is None:
            self.missing += 1
            self.warning_paging = 0
            self.previous = None
            if self.missing >= 2:
                self.stop_reason = "pressure_unavailable"
            return
        delta = (0, 0) if self.previous is None else _paging_delta(self.previous, sample)
        self.missing = 0
        self.previous = sample
        if sample.level == "critical" or (sample.swap_free_bytes == 0 and max(delta) > 0):
            self.stop_reason = "resource_pressure"
            return
        if sample.level == "warning" and any(
            current > idle for current, idle in zip(delta, self.idle, strict=True)
        ):
            self.warning_paging += 1
            if self.warning_paging >= 2:
                self.stop_reason = "resource_pressure"
        else:
            self.warning_paging = 0


class MetalAttempt:
    """Sample outside the drain loop and keep only the current stop decision."""

    def __init__(self, authority_stop: Callable[[], StopReason | None]) -> None:
        self._authority_stop = authority_stop
        self._done = threading.Event()
        self._sampler: threading.Thread | None = None
        self._pressure_state: tuple[int, StopReason | None] | None = None
        self.deadline_ns: int | None = None

    def start(self, *, expected_memory_bytes: int) -> None:
        """Measure idle paging and check current pressure just before launch."""
        try:
            actual_memory = physical_memory_bytes()
        except (OSError, ValueError) as error:
            raise BackendPreparationError(
                "admission_mismatch", "Mac physical memory could not be verified"
            ) from error
        if actual_memory != expected_memory_bytes:
            raise BackendPreparationError(
                "admission_mismatch", "Mac physical memory differs from the admission profile"
            )
        assessment = _PressureAssessment()
        normal_deltas: list[tuple[int, int]] = []
        for index in range(3):
            authority_stop = self._authority_stop()
            if authority_stop is not None:
                raise BackendPreparationError(authority_stop, "Metal launch authority is unavailable")
            sample = self._read()
            if sample is None:
                raise BackendPreparationError("pressure_unavailable", "Mac pressure preflight is unavailable")
            previous = assessment.previous
            if previous is not None and previous.level == sample.level == "normal":
                normal_deltas.append(_paging_delta(previous, sample))
                incoming, outgoing = zip(*normal_deltas, strict=True)
                assessment.idle = (max(0, *incoming), max(0, *outgoing))
            assessment.observe(sample)
            if assessment.stop_reason is not None:
                raise BackendPreparationError(assessment.stop_reason, "Mac pressure preflight refused launch")
            if index < 2:
                self._done.wait(_SAMPLE_SECONDS)

        started = _continuous_time_ns()
        self.deadline_ns = started + _DEADLINE_NS
        self._pressure_state = (started, None)
        self._sampler = threading.Thread(
            target=self._sample, args=(assessment,), name="metal-attempt-pressure", daemon=True
        )
        self._sampler.start()

    def _sample(self, assessment: _PressureAssessment) -> None:
        while not self._done.wait(_SAMPLE_SECONDS):
            sample = self._read()
            assessment.observe(sample)
            self._pressure_state = (_continuous_time_ns(), assessment.stop_reason)
            if assessment.stop_reason is not None:
                return

    @staticmethod
    def _read() -> PressureSample | None:
        try:
            return read_pressure()
        except (OSError, ValueError):
            return None

    def stop_reason(self, *, now_ns: int | None = None) -> StopReason | None:
        """Resolve authority, deadline, then the latest bounded pressure result."""
        authority_stop = self._authority_stop()
        if authority_stop is not None:
            return authority_stop
        now = _continuous_time_ns() if now_ns is None else now_ns
        if self.deadline_ns is not None and now >= self.deadline_ns:
            return "deadline"
        pressure = self._pressure_state
        if pressure is None:
            return None
        observed_at, reason = pressure
        if reason is not None:
            return reason
        return "pressure_unavailable" if now - observed_at >= _STALE_NS else None

    def close(self) -> None:
        """Stop sampling without waiting on an in-flight native observation."""
        self._done.set()
