from __future__ import annotations

import os
import subprocess
import sys
import time
from pathlib import Path

import pytest

import media_generation.darwin as darwin_module
from media_generation.darwin import (
    DarwinProcessFootprint,
    process_lifetime_max_phys_footprint,
)
from media_generation.supervisor import (
    ExecutionEvidenceAuthority,
    LaunchFact,
    ProcessObservation,
    ProcessSupervisor,
    _DarwinChildReaper,
)


class _Authority(ExecutionEvidenceAuthority):
    @property
    def attempt_id(self) -> str:
        return "attempt-darwin-footprint"

    def verify_current(self) -> bool:
        return True

    def record_launch(self, fact: LaunchFact) -> None:
        self.launch = fact

    def record_observation(self, fact: ProcessObservation) -> None:
        self.observation = fact


def test_process_footprint_uses_lifetime_max_and_requires_exit_sample() -> None:
    values = iter((4096, 2048))
    footprint = DarwinProcessFootprint(query=lambda _pid: next(values))

    footprint.observe(123, exited=False)
    footprint.observe(123, exited=True)

    assert footprint.to_dict() == {
        "method": "proc_pid_rusage-v4-lifetime-max-phys-footprint",
        "status": "complete",
        "lifetime_max_phys_footprint_bytes": 4096,
        "sample_count": 2,
        "exit_sample_attempted": True,
        "exit_sample_succeeded": True,
    }


def test_failed_exit_footprint_sample_cannot_qualify_an_earlier_peak() -> None:
    values = iter((4096, OSError("sample unavailable")))

    def query(_pid: int) -> int:
        value = next(values)
        if isinstance(value, OSError):
            raise value
        return value

    footprint = DarwinProcessFootprint(query=query)
    footprint.observe(123, exited=False)
    footprint.observe(123, exited=True)

    evidence = footprint.to_dict()
    assert evidence["status"] == "unavailable"
    assert evidence["lifetime_max_phys_footprint_bytes"] is None
    assert evidence["exit_sample_attempted"] is True
    assert evidence["exit_sample_succeeded"] is False


def test_falsey_injected_footprint_query_is_preserved() -> None:
    class _FalseyQuery:
        def __bool__(self) -> bool:
            return False

        def __call__(self, _pid: int) -> int:
            return 37

    footprint = DarwinProcessFootprint(query=_FalseyQuery())

    assert footprint.observe(123, exited=True)
    assert footprint.to_dict()["lifetime_max_phys_footprint_bytes"] == 37


def test_libproc_entry_point_is_loaded_once_for_repeated_samples(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[str] = []

    class _ProcPidRusage:
        def __call__(self, pid: int, flavor: int, pointer: object) -> int:
            assert flavor == 4
            usage = darwin_module.ctypes.cast(
                pointer, darwin_module.ctypes.POINTER(darwin_module._RUsageInfoV4)
            ).contents
            usage.ri_lifetime_max_phys_footprint = pid * 1024
            return 0

    class _Library:
        proc_pid_rusage = _ProcPidRusage()

    def load_library(_path: str, *, use_errno: bool) -> _Library:
        assert use_errno is True
        calls.append("load")
        return _Library()

    darwin_module._proc_pid_rusage_api.cache_clear()
    monkeypatch.setattr(darwin_module, "_require_darwin_arm64", lambda: None)
    monkeypatch.setattr(darwin_module.ctypes, "CDLL", load_library)
    try:
        assert process_lifetime_max_phys_footprint(2) == 2 * 1024
        assert process_lifetime_max_phys_footprint(3) == 3 * 1024
        assert calls == ["load"]
    finally:
        darwin_module._proc_pid_rusage_api.cache_clear()


def test_timeout_cleanup_samples_exited_child_before_final_poll(monkeypatch: pytest.MonkeyPatch) -> None:
    events: list[str] = []

    class _Child:
        pid = 123
        returncode: int | None = None

        def poll(self) -> int:
            events.append("poll")
            self.returncode = 0
            return 0

    def waitid(_idtype: int, _id: int, _options: int) -> object:
        events.append("waitid")
        return type("Status", (), {"si_pid": 123})()

    monkeypatch.setattr(os, "waitid", waitid)
    footprint = DarwinProcessFootprint(
        query=lambda _pid: events.append("sample") or 4096
    )
    reaper = _DarwinChildReaper(_Child(), footprint)  # type: ignore[arg-type]

    assert reaper.final_poll_after_timeout() == 0
    assert events == ["waitid", "sample", "poll"]
    assert footprint.to_dict()["status"] == "complete"


@pytest.mark.skipif(sys.platform != "darwin", reason="requires macOS libproc")
def test_proc_rusage_reads_exited_unreaped_child() -> None:
    child = subprocess.Popen(
        [sys.executable, "-c", "buffer = bytearray(4 * 1024 * 1024)"],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    try:
        deadline = time.monotonic() + 5.0
        status = None
        while time.monotonic() < deadline:
            status = os.waitid(
                os.P_PID,
                child.pid,
                os.WEXITED | os.WNOHANG | os.WNOWAIT,
            )
            if status is not None and status.si_pid == child.pid:
                break
            time.sleep(0.01)

        assert status is not None and status.si_pid == child.pid
        assert child.returncode is None
        peak = process_lifetime_max_phys_footprint(child.pid)
        assert peak > 0
        assert child.returncode is None
    finally:
        child.wait(timeout=5.0)


@pytest.mark.skipif(sys.platform != "darwin", reason="requires macOS libproc")
def test_supervisor_records_footprint_for_a_lightweight_child(tmp_path: Path) -> None:
    command = (
        sys.executable,
        "-c",
        "buffer = bytearray(4 * 1024 * 1024); print('{}')",
    )
    supervisor = ProcessSupervisor(
        _Authority(),
        expected_argv=command,
        expected_environment={},
        darwin_process_footprint=DarwinProcessFootprint(),
    )

    captured = supervisor.run_capturing_streams(
        command,
        env={},
        cwd=tmp_path,
        max_stdout_bytes=1024,
    )

    evidence = captured.observation.darwin_process_resource
    assert evidence is not None
    assert evidence["status"] == "complete"
    assert evidence["lifetime_max_phys_footprint_bytes"] > 0
    assert evidence["exit_sample_succeeded"] is True
