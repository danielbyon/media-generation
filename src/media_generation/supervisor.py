"""Application-owned supervision of one direct local inference process.

The supervisor starts exactly one direct child without a shell, drains both
output pipes while the child runs, reaps the child, and records transport-level
facts: exit status, byte counts, complete output digests, and a bounded
text-free output classification. Captured output never reaches a persisted
record. For the local process-group contract, it also checks that the original
group is empty after reaping. This does not establish filesystem or network
isolation or account for processes that leave the group.

The execution service constructs the supervisor and binds it to one claimed
attempt, the exact argument vector and child environment produced by pre-dispatch
resolution, and an application-owned evidence authority. Adapter code receives
the bound supervisor and calls one of its process execution methods. The
supervisor itself spawns the process and writes launch and observation evidence;
an adapter cannot supply those facts or substitute a different invocation.
"""

from __future__ import annotations

import hashlib
import os
import selectors
import signal
import subprocess
import threading
import time
from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import BinaryIO, Callable, Literal

from .backend_provenance import (
    DARWIN_PROCESS_RESOURCE_OBSERVED_RECORD_SCHEMA_VERSION,
    METAL_OBSERVED_RECORD_SCHEMA_VERSION,
    LAUNCH_SCHEMA,
    OBSERVED_SCHEMA,
    RECORD_SCHEMA_VERSION,
    OutputClassification,
    classify_output,
)
from .darwin import DarwinProcessFootprint
from .errors import BackendEvidenceError, BackendPreparationError

_CAPTURE_BYTES = 2048
_MAX_STDOUT_CAPTURE_BYTES = 1024 * 1024
_MAX_STDERR_CAPTURE_BYTES = 64 * 1024
_MAX_METAL_CALIBRATION_STDERR_CAPTURE_BYTES = 128 * 1024
_READ_BYTES = 65536
_PROBE_BYTES = 262144
_DEFAULT_DRAIN_TIMEOUT_SECONDS = 1.0
_PROMPT_ARGUMENTS = frozenset({"-p", "--prompt"})

StopReason = Literal[
    "canceled", "authority_lost", "deadline", "resource_pressure", "pressure_unavailable"
]


@dataclass(frozen=True, slots=True)
class LaunchFact:
    """The observable fact that one direct child process started.

    ``pid`` identifies the application process supervising the direct child.
    The child's own process identifier is deliberately not part of the durable
    record because process identifiers are reused by the operating system and
    cannot prove identity later. ``argv`` and ``environment`` are the exact
    values passed to the spawn call, retained so a reader can compare them with
    the resolved pre-dispatch plan.
    """

    attempt_id: str
    pid: int
    monotonic_start_ns: int
    argv: tuple[str, ...]
    environment: tuple[tuple[str, str], ...]

    def to_mapping(self) -> dict[str, object]:
        """Return the versioned launch record persisted by the service."""
        return {
            "schema": LAUNCH_SCHEMA,
            "schema_version": RECORD_SCHEMA_VERSION,
            "attempt_id": self.attempt_id,
            "listener_pid": self.pid,
            "monotonic_start_ns": self.monotonic_start_ns,
            "launched": True,
            "argv": list(self.argv),
            "environment": dict(self.environment),
        }


@dataclass(frozen=True, slots=True)
class ProcessObservation:
    """Facts measured for one reaped direct child.

    The observation holds no captured output. It records byte counts, complete
    stream digests, and a bounded text-free classification, because subprocess
    stdout and stderr may repeat prompts or credentials. Stream fields describe
    only pipes the direct child inherited; nothing here identifies or counts
    descendant processes.
    """

    attempt_id: str
    exit_code: int | None
    signal: int | None
    duration_seconds: float
    stdout_bytes: int
    stderr_bytes: int
    stdout_sha256: str
    stderr_sha256: str
    stdout_classification: str
    stderr_classification: str
    stdout_codes: tuple[str, ...]
    stderr_codes: tuple[str, ...]
    inherited_streams_retained_after_reap: bool
    stream_state_unknown: bool
    process_group_terminated: bool | None = None
    schema_version: int = RECORD_SCHEMA_VERSION
    stop_reason: StopReason | None = None
    metal_diagnostics: dict[str, object] | None = None
    darwin_process_resource: dict[str, object] | None = None

    def to_mapping(self) -> dict[str, object]:
        """Return the versioned observation record persisted by the service."""

        return {
            "schema": OBSERVED_SCHEMA,
            "schema_version": self.schema_version,
            "attempt_id": self.attempt_id,
            "exit_code": self.exit_code,
            "signal": self.signal,
            "direct_child_reaped": True,
            "duration_seconds": self.duration_seconds,
            "stdout_bytes": self.stdout_bytes,
            "stderr_bytes": self.stderr_bytes,
            "stdout_sha256": self.stdout_sha256,
            "stderr_sha256": self.stderr_sha256,
            "stdout_classification": self.stdout_classification,
            "stderr_classification": self.stderr_classification,
            "stdout_codes": list(self.stdout_codes),
            "stderr_codes": list(self.stderr_codes),
            "process_tree_containment": False,
            "inherited_streams_retained_after_reap": (
                self.inherited_streams_retained_after_reap
            ),
            "stream_state_unknown": self.stream_state_unknown,
            **({"process_group_terminated": self.process_group_terminated}
               if self.process_group_terminated is not None else {}),
            **(
                {"stop_reason": self.stop_reason}
                if self.schema_version in (
                    METAL_OBSERVED_RECORD_SCHEMA_VERSION,
                    DARWIN_PROCESS_RESOURCE_OBSERVED_RECORD_SCHEMA_VERSION,
                ) else {}
            ),
            **(
                {"metal_diagnostics": self.metal_diagnostics}
                if self.metal_diagnostics is not None else {}
            ),
            **(
                {"darwin_process_resource": self.darwin_process_resource}
                if self.darwin_process_resource is not None else {}
            ),
        }


@dataclass(frozen=True, slots=True)
class CapturedStreams:
    """Return bounded stream prefixes beside text-free process evidence."""

    observation: ProcessObservation
    stdout_prefix: bytes
    stderr_prefix: bytes = b""

    def __post_init__(self) -> None:
        if not isinstance(self.stdout_prefix, bytes):
            raise TypeError("stdout_prefix must be bytes")
        if not isinstance(self.stderr_prefix, bytes):
            raise TypeError("stderr_prefix must be bytes")
        if len(self.stderr_prefix) > _MAX_METAL_CALIBRATION_STDERR_CAPTURE_BYTES:
            raise ValueError("stderr_prefix exceeds the diagnostic capture limit")


class ExecutionEvidenceAuthority(ABC):
    """Application-owned persistence bound to one claimed attempt."""

    @property
    @abstractmethod
    def attempt_id(self) -> str:
        """Return the claimed attempt this authority is bound to."""

    @abstractmethod
    def verify_current(self) -> bool:
        """Return whether the bound claim still has current execution authority."""

    @abstractmethod
    def record_launch(self, fact: LaunchFact) -> None:
        """Persist one validated launch fact for the bound attempt."""

    @abstractmethod
    def record_observation(self, fact: ProcessObservation) -> None:
        """Persist one validated reaped-child fact for the bound attempt."""


class _DarwinChildReaper:
    """Sample a Darwin child before any wait operation can reap it."""

    def __init__(
        self,
        process: subprocess.Popen[bytes],
        footprint: DarwinProcessFootprint,
    ) -> None:
        self._process = process
        self._footprint = footprint
        self._lock = threading.Lock()

    def poll(self) -> int | None:
        """Return the exit status, sampling a zombie before reaping it."""
        with self._lock:
            return self._poll_locked()

    def signal(self, signum: int) -> bool:
        """Signal the child only while its PID is still owned by this Popen."""
        with self._lock:
            if self._poll_locked() is not None:
                return False
            os.kill(self._process.pid, signum)
            return True

    def wait(self, timeout_seconds: float) -> int | None:
        """Wait within a bound while preserving the final pre-reap sample."""
        deadline = time.monotonic() + timeout_seconds
        while True:
            returncode = self.poll()
            if returncode is not None:
                return returncode
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return None
            time.sleep(min(0.01, remaining))

    def final_poll_after_timeout(self) -> int | None:
        """Make one last pre-reap observation after bounded cleanup expires."""
        with self._lock:
            return self._poll_locked()

    def resource_evidence(self) -> dict[str, object]:
        """Return the footprint record accumulated for this direct child."""
        return self._footprint.to_dict()

    def _poll_locked(self) -> int | None:
        if self._process.returncode is not None:
            self._footprint.mark_exit_sample_unavailable(self._process.pid)
            return self._process.returncode
        try:
            status = os.waitid(
                os.P_PID,
                self._process.pid,
                os.WEXITED | os.WNOHANG | os.WNOWAIT,
            )
        except (ChildProcessError, OSError):
            self._footprint.observe(self._process.pid, exited=False)
            returncode = self._process.poll()
            if returncode is not None:
                self._footprint.mark_exit_sample_unavailable(self._process.pid)
            return returncode
        if status is None or status.si_pid == 0:
            self._footprint.observe(self._process.pid, exited=False)
            return None
        if status.si_pid != self._process.pid:
            returncode = self._process.poll()
            if returncode is not None:
                self._footprint.mark_exit_sample_unavailable(self._process.pid)
            return returncode
        self._footprint.observe(self._process.pid, exited=True)
        return self._process.poll()


class ManagedProcessControl:
    """Control one live direct child owned by a managed supervisor call.

    The control exposes only liveness, authority verification, and direct-child
    termination. It never reports process-tree containment or persists facts.
    """

    def __init__(
        self,
        process: subprocess.Popen[bytes],
        authority: ExecutionEvidenceAuthority,
        listener_owner_pid: Callable[[str, int], int] | None = None,
        child_reaper: _DarwinChildReaper | None = None,
    ) -> None:
        self._process = process
        self._authority = authority
        self._listener_owner_pid = listener_owner_pid
        self._child_reaper = child_reaper
        self._lock = threading.Lock()
        self._termination_requested = False

    @property
    def pid(self) -> int:
        """Return the operating-system identifier of the direct child."""
        return self._process.pid

    def is_running(self) -> bool:
        """Return whether the direct child has not yet exited."""
        return self._poll_child() is None

    def require_listener_owner(self, host: str, port: int) -> None:
        """Require that the direct child uniquely owns one requested listener."""
        self.require_current()
        if not self.is_running():
            raise BackendEvidenceError("managed child exited before listener identity check")
        if self._listener_owner_pid is None:
            raise BackendEvidenceError("listener ownership proof is unavailable")
        try:
            owner_pid = self._listener_owner_pid(host, port)
        except BackendEvidenceError:
            raise
        except Exception as error:
            raise BackendEvidenceError("listener ownership proof failed") from error
        if (
            isinstance(owner_pid, bool)
            or not isinstance(owner_pid, int)
            or owner_pid != self._process.pid
        ):
            raise BackendEvidenceError(
                "loopback listener is not owned by the managed direct child"
            )
        self.require_current()
        if not self.is_running():
            raise BackendEvidenceError("managed child exited during listener identity check")

    def require_current(self) -> None:
        """Refuse a later protocol step after attempt authority is revoked."""
        if not self._authority.verify_current():
            raise BackendEvidenceError(
                "attempt authority was revoked while the managed child was live"
            )

    def terminate(self, *, timeout_seconds: float = 5.0) -> None:
        """Terminate and reap the direct child, escalating after one timeout."""
        if (
            isinstance(timeout_seconds, bool)
            or not isinstance(timeout_seconds, (int, float))
            or not 0.0 <= float(timeout_seconds) <= 60.0
        ):
            raise ValueError("timeout_seconds must be between 0 and 60")
        with self._lock:
            if self._termination_requested:
                return
            self._termination_requested = True
        if self._poll_child() is not None:
            return
        try:
            self._signal_child(signal.SIGTERM)
        except OSError:
            pass
        deadline = time.monotonic() + float(timeout_seconds)
        while self._poll_child() is None and time.monotonic() < deadline:
            time.sleep(0.01)
        if self._poll_child() is None:
            try:
                self._signal_child(signal.SIGKILL)
            except OSError:
                pass

    def _poll_child(self) -> int | None:
        if self._child_reaper is not None:
            return self._child_reaper.poll()
        return self._process.poll()

    def _signal_child(self, signum: int) -> bool:
        if self._child_reaper is not None:
            return self._child_reaper.signal(signum)
        if signum == signal.SIGTERM:
            if self._process.poll() is not None:
                return False
            self._process.terminate()
        elif signum == signal.SIGKILL:
            if self._process.poll() is not None:
                return False
            self._process.kill()
        else:
            raise ValueError("managed child control supports only terminate and kill")
        return True


class _PipeCapture:
    """Drain one pipe while retaining a bounded prefix and a full digest."""

    def __init__(self, prefix_limit_bytes: int = _CAPTURE_BYTES) -> None:
        self.byte_count = 0
        self._prefix = bytearray()
        self._digest = hashlib.sha256()
        self._prefix_limit_bytes = prefix_limit_bytes

    def consume(self, chunk: bytes) -> None:
        """Record one chunk without unbounded buffering."""

        self.byte_count += len(chunk)
        self._digest.update(chunk)
        remaining = self._prefix_limit_bytes - len(self._prefix)
        if remaining > 0:
            self._prefix.extend(chunk[:remaining])

    @property
    def sha256(self) -> str:
        """Return the digest of every byte read from the pipe."""

        return self._digest.hexdigest()

    @property
    def prefix(self) -> bytes:
        """Return the retained leading bytes, used only for classification.

        The prefix never reaches a persisted record. It exists so the
        supervisor can classify output in memory and then discard the text.
        """

        return bytes(self._prefix)

    def classification(
        self, *, prompt_markers: Sequence[str] = ()
    ) -> OutputClassification:
        """Return the bounded, text-free description of the captured prefix."""

        return classify_output(
            self.prefix,
            total_bytes=self.byte_count,
            prompt_markers=prompt_markers,
        )


class ProcessSupervisor:
    """Run one direct child and report post-reap evidence about it.

    Pipes are drained by non-blocking reads in a dedicated drain thread. After
    the direct child is reaped, the supervisor keeps reading for at most
    ``drain_timeout_seconds``. A descendant that inherited a pipe can keep it
    open indefinitely; the supervisor stops observing and closes its own ends
    instead of waiting for that descendant. No containment is claimed.

    The supervisor is bound to the exact argv and environment produced by the
    resolved execution plan. A different invocation is refused before a spawn.
    """

    def __init__(
        self,
        authority: ExecutionEvidenceAuthority,
        *,
        expected_argv: Sequence[str],
        expected_environment: Mapping[str, str],
        drain_timeout_seconds: float = _DEFAULT_DRAIN_TIMEOUT_SECONDS,
        stop_requested: Callable[[], bool] | None = None,
        stop_reason_requested: Callable[[], StopReason | None] | None = None,
        on_settled: Callable[[], None] | None = None,
        darwin_process_footprint: DarwinProcessFootprint | None = None,
    ) -> None:
        if not isinstance(authority, ExecutionEvidenceAuthority):
            raise TypeError("authority must implement ExecutionEvidenceAuthority")
        if not isinstance(authority.attempt_id, str) or not authority.attempt_id:
            raise ValueError("authority must expose a non-empty attempt_id")
        argv = tuple(expected_argv)
        if not argv or any(not isinstance(item, str) or not item for item in argv):
            raise ValueError("expected argv must contain non-empty strings")
        if not isinstance(expected_environment, Mapping) or any(
            not isinstance(name, str) or not name or not isinstance(value, str)
            for name, value in expected_environment.items()
        ):
            raise ValueError("expected environment must map names to strings")
        if (
            isinstance(drain_timeout_seconds, bool)
            or not isinstance(drain_timeout_seconds, (int, float))
            or not 0.0 <= float(drain_timeout_seconds) <= 60.0
        ):
            raise ValueError("drain_timeout_seconds must be between 0 and 60")
        self._authority = authority
        self._expected_argv = argv
        self._expected_environment = dict(expected_environment)
        self._drain_timeout_seconds = float(drain_timeout_seconds)
        self._stop_requested = stop_requested
        if stop_requested is not None and stop_reason_requested is not None:
            raise ValueError("provide one process stop callback")
        self._stop_reason_requested = stop_reason_requested
        self._stop_reason: StopReason | None = None
        self._on_settled = on_settled
        if darwin_process_footprint is not None and not isinstance(
            darwin_process_footprint, DarwinProcessFootprint
        ):
            raise TypeError("darwin_process_footprint must be DarwinProcessFootprint")
        self._darwin_process_footprint = darwin_process_footprint
        self._child_reaper: _DarwinChildReaper | None = None
        self._stops_process_group = stop_requested is not None or stop_reason_requested is not None
        self._group_signal_safe = False
        self._used = False
        self._process_started = False
        self._lock = threading.Lock()

    @property
    def attempt_id(self) -> str:
        """Return the claimed attempt this supervisor is bound to."""
        return self._authority.attempt_id

    @property
    def process_started(self) -> bool:
        """Return whether this supervisor successfully started a direct child."""
        return self._process_started

    @property
    def stop_reason(self) -> StopReason | None:
        """Return the first stop accepted for this invocation."""
        return self._stop_reason

    def _poll_stop(self) -> bool:
        if self._stop_reason_requested is not None:
            if self._stop_reason is None:
                self._stop_reason = self._stop_reason_requested()
            return self._stop_reason is not None
        return self._stop_requested is not None and self._stop_requested()

    def run(
        self,
        argv: Sequence[str],
        *,
        env: Mapping[str, str],
        cwd: Path,
    ) -> ProcessObservation:
        """Spawn, drain, reap, and persist facts for one direct child.

        The launch recorder runs immediately after a successful spawn and
        before the supervisor waits. If it raises, the child is killed and
        reaped before the original error is re-raised. The observation recorder
        runs only after the direct child is reaped. A second call is refused.
        """
        actual_argv, actual_environment, started = self._begin_invocation(
            argv, env, already_used_message="supervisor run may be called only once"
        )
        process = self._spawn_and_record_launch(actual_argv, actual_environment, cwd)
        _, observation, _, _ = self._finish_child(
            process,
            actual_argv,
            started,
        )
        return observation

    def run_capturing_streams(
        self,
        argv: Sequence[str],
        *,
        env: Mapping[str, str],
        cwd: Path,
        max_stdout_bytes: int,
        max_stderr_bytes: int = 0,
        metal_calibration_diagnostics: bool = False,
        observation_enricher: Callable[
            [ProcessObservation, bytes, bytes], dict[str, object]
        ] | None = None,
    ) -> CapturedStreams:
        """Run once with bounded in-memory stream prefixes.

        The observation keeps full-stream byte counts and digests without stream
        text. Ordinary calls retain at most 64 KiB of stderr. Metal calibration
        may opt into a 128 KiB limit so its parser can validate complete
        diagnostics. Callers must compare stream byte counts with retained
        prefix lengths before parsing either possibly truncated stream.
        """
        if type(metal_calibration_diagnostics) is not bool:
            raise TypeError("metal_calibration_diagnostics must be a bool")
        if (
            isinstance(max_stdout_bytes, bool)
            or not isinstance(max_stdout_bytes, int)
            or not 1 <= max_stdout_bytes <= _MAX_STDOUT_CAPTURE_BYTES
        ):
            raise ValueError(
                f"max_stdout_bytes must be between 1 and {_MAX_STDOUT_CAPTURE_BYTES}"
            )
        stderr_capture_limit = (
            _MAX_METAL_CALIBRATION_STDERR_CAPTURE_BYTES
            if metal_calibration_diagnostics
            else _MAX_STDERR_CAPTURE_BYTES
        )
        if (
            isinstance(max_stderr_bytes, bool)
            or not isinstance(max_stderr_bytes, int)
            or not 0 <= max_stderr_bytes <= stderr_capture_limit
        ):
            raise ValueError(
                f"max_stderr_bytes must be between 0 and {stderr_capture_limit}"
            )
        actual_argv, actual_environment, started = self._begin_invocation(
            argv, env, already_used_message="supervisor run may be called only once"
        )
        process = self._spawn_and_record_launch(actual_argv, actual_environment, cwd)
        _, observation, stdout_prefix, stderr_prefix = self._finish_child(
            process,
            actual_argv,
            started,
            stdout_capture_bytes=max_stdout_bytes,
            stderr_capture_bytes=max_stderr_bytes,
            observation_enricher=observation_enricher,
        )
        return CapturedStreams(observation, stdout_prefix, stderr_prefix)

    def run_managed(
        self,
        argv: Sequence[str],
        *,
        env: Mapping[str, str],
        cwd: Path,
        session: Callable[[ManagedProcessControl], object],
        shutdown_timeout_seconds: float = 5.0,
        listener_owner_pid: Callable[[str, int], int] | None = None,
    ) -> tuple[object, ProcessObservation]:
        """Run one live direct child while an application callback owns IPC.

        Existing callers retain the finite ``run`` behavior. This additive path
        drains both streams concurrently, gives the callback only liveness and
        direct-child termination control, then reaps the exact child and writes
        the same launch and observation records. A failure after spawn still
        attempts bounded termination and records observation when reaping is
        proven. Descendant containment is never claimed.
        """
        if not callable(session):
            raise TypeError("session must be callable")
        if (
            isinstance(shutdown_timeout_seconds, bool)
            or not isinstance(shutdown_timeout_seconds, (int, float))
            or not 0.0 <= float(shutdown_timeout_seconds) <= 60.0
        ):
            raise ValueError("shutdown_timeout_seconds must be between 0 and 60")
        if self._stops_process_group:
            raise ValueError("process-group supervision requires a finite child invocation")
        actual_argv, actual_environment, started = self._begin_invocation(
            argv,
            env,
            already_used_message="supervisor execution may be called only once",
        )
        process = self._spawn_and_record_launch(actual_argv, actual_environment, cwd)
        callback_result, observation, _, _ = self._finish_child(
            process,
            actual_argv,
            started,
            session=session,
            listener_owner_pid=listener_owner_pid,
            shutdown_timeout_seconds=float(shutdown_timeout_seconds),
        )
        return callback_result, observation

    def _begin_invocation(
        self,
        argv: Sequence[str],
        env: Mapping[str, str],
        *,
        already_used_message: str,
    ) -> tuple[tuple[str, ...], dict[str, str], float]:
        """Validate and claim the one exact invocation owned by this supervisor."""
        actual_argv = tuple(argv)
        if not actual_argv or any(
            not isinstance(item, str) or not item for item in actual_argv
        ):
            raise ValueError("process argv must contain non-empty strings")
        if not isinstance(env, Mapping) or any(
            not isinstance(name, str) or not name or not isinstance(value, str)
            for name, value in env.items()
        ):
            raise ValueError("process environment must map names to strings")
        actual_environment = dict(env)
        if actual_argv != self._expected_argv:
            raise BackendEvidenceError(
                "supervisor argv does not match the resolved pre-dispatch plan"
            )
        if actual_environment != self._expected_environment:
            raise BackendEvidenceError(
                "supervisor environment does not match the resolved pre-dispatch plan"
            )
        with self._lock:
            if self._used:
                raise RuntimeError(already_used_message)
            self._used = True
        if not self._authority.verify_current():
            raise BackendEvidenceError(
                "attempt ownership, epoch, or current-job authority is stale; "
                "no process was started"
            )
        if self._poll_stop():
            if self.stop_reason is not None:
                raise BackendPreparationError(self.stop_reason, "execution stopped before child start")
            raise TimeoutError("execution stopped before child start")
        return actual_argv, actual_environment, time.monotonic()

    def _spawn_and_record_launch(
        self,
        argv: tuple[str, ...],
        environment: Mapping[str, str],
        cwd: Path,
    ) -> subprocess.Popen[bytes]:
        """Start the direct child and persist its exact launch facts once."""
        try:
            process = subprocess.Popen(
                list(argv),
                shell=False,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                env=dict(environment),
                cwd=str(cwd),
                start_new_session=True,
                close_fds=True,
                bufsize=0,
            )
        except (OSError, ValueError) as error:
            raise BackendPreparationError(
                "engine_launch_failed",
                "the resolved engine invocation could not be started",
            ) from error
        if self._darwin_process_footprint is not None:
            self._child_reaper = _DarwinChildReaper(
                process, self._darwin_process_footprint
            )
        self._process_started = True
        self._group_signal_safe = self._stops_process_group
        try:
            self._authority.record_launch(
                LaunchFact(
                    attempt_id=self._authority.attempt_id,
                    pid=os.getpid(),
                    monotonic_start_ns=time.monotonic_ns(),
                    argv=argv,
                    environment=tuple(sorted(environment.items())),
                )
            )
        except BaseException as error:
            if not self._abort_child(process):
                raise BackendEvidenceError(
                    "direct child termination could not be proven after launch recording failed"
                ) from error
            raise
        return process

    def _finish_child(
        self,
        process: subprocess.Popen[bytes],
        argv: tuple[str, ...],
        started: float,
        *,
        session: Callable[[ManagedProcessControl], object] | None = None,
        listener_owner_pid: Callable[[str, int], int] | None = None,
        shutdown_timeout_seconds: float = 5.0,
        stdout_capture_bytes: int = 0,
        stderr_capture_bytes: int = 0,
        observation_enricher: Callable[
            [ProcessObservation, bytes, bytes], dict[str, object]
        ] | None = None,
    ) -> tuple[object, ProcessObservation, bytes, bytes]:
        """Drain, reap, and persist common direct-child completion evidence.

        ``run`` leaves a finite process to exit on its own. ``run_managed``
        executes its protocol callback while this same drain and evidence path
        runs, then terminates the direct child within the supplied bound.
        """
        stdout_capture = _PipeCapture(
            stdout_capture_bytes if stdout_capture_bytes else _CAPTURE_BYTES
        )
        stderr_capture = _PipeCapture(
            stderr_capture_bytes if stderr_capture_bytes else _CAPTURE_BYTES
        )
        drain_result: list[tuple[int, bool, bool]] = []
        drain_error: list[BaseException] = []

        def drain() -> None:
            try:
                drain_result.append(
                    self._drain_until_reaped(
                        process,
                        stdout_capture=stdout_capture,
                        stderr_capture=stderr_capture,
                    )
                )
            except BaseException as error:
                drain_error.append(error)

        callback_result: object = None
        callback_error: BaseException | None = None
        termination_error: BaseException | None = None
        if self._stops_process_group:
            # The finite invocation has no concurrent protocol callback.
            # Keep signaling, pipe draining, and reaping with one owner.
            drain()
        else:
            drain_thread = threading.Thread(
                target=drain,
                name=f"managed-process-drain-{self._authority.attempt_id}",
                daemon=True,
            )
            try:
                drain_thread.start()
            except BaseException as error:
                if not self._terminate_after_drain_failure(process, self._child_reaper):
                    raise BackendEvidenceError(
                        "direct child termination could not be proven after drain startup failed"
                    ) from error
                raise
            if session is None:
                try:
                    drain_thread.join()
                except BaseException:
                    self._terminate_after_drain_failure(process, self._child_reaper)
                    raise
            else:
                control = ManagedProcessControl(
                    process,
                    self._authority,
                    listener_owner_pid,
                    child_reaper=self._child_reaper,
                )
                try:
                    callback_result = session(control)
                except BaseException as error:
                    callback_error = error
                finally:
                    try:
                        control.terminate(timeout_seconds=shutdown_timeout_seconds)
                    except BaseException as error:
                        termination_error = error
                    drain_thread.join(
                        timeout=shutdown_timeout_seconds + self._drain_timeout_seconds + 5.0
                    )
                    if drain_thread.is_alive():
                        try:
                            self._signal_child(process, signal.SIGKILL)
                        except OSError:
                            pass
                        drain_thread.join(timeout=2.0)

        if drain_error:
            self._abort_child(process)
            raise drain_error[0]
        if not drain_result:
            raise BackendEvidenceError(
                "direct-child stream draining did not reach a reaped result"
            )
        if termination_error is not None and callback_error is None:
            raise termination_error
        returncode, inherited_streams_retained, stream_state_unknown = drain_result[0]
        duration = max(0.0, time.monotonic() - started)
        exit_code = returncode if returncode >= 0 else None
        signal_number = -returncode if returncode < 0 else None
        prompt_markers = _prompt_markers(argv)
        stdout_classification = stdout_capture.classification(
            prompt_markers=prompt_markers
        )
        stderr_classification = stderr_capture.classification(
            prompt_markers=prompt_markers
        )
        group_terminated = self._wait_group_empty(process.pid) if self._stops_process_group else None
        if self._stop_reason_requested is not None:
            # A stop can arrive after the last poll, including during the bounded drain.
            self._poll_stop()
        if self._on_settled is not None:
            self._on_settled()
        observation = ProcessObservation(
            attempt_id=self._authority.attempt_id,
            exit_code=exit_code,
            signal=signal_number,
            duration_seconds=duration,
            stdout_bytes=stdout_capture.byte_count,
            stderr_bytes=stderr_capture.byte_count,
            stdout_sha256=stdout_capture.sha256,
            stderr_sha256=stderr_capture.sha256,
            stdout_classification=stdout_classification.classification,
            stderr_classification=stderr_classification.classification,
            stdout_codes=stdout_classification.codes,
            stderr_codes=stderr_classification.codes,
            inherited_streams_retained_after_reap=inherited_streams_retained,
            stream_state_unknown=stream_state_unknown,
            process_group_terminated=group_terminated,
            schema_version=(
                DARWIN_PROCESS_RESOURCE_OBSERVED_RECORD_SCHEMA_VERSION
                if self._child_reaper is not None
                else (
                    METAL_OBSERVED_RECORD_SCHEMA_VERSION
                    if self._stop_reason_requested is not None else RECORD_SCHEMA_VERSION
                )
            ),
            stop_reason=self._stop_reason,
            darwin_process_resource=(
                self._child_reaper.resource_evidence()
                if self._child_reaper is not None else None
            ),
        )
        captured_prefix = (
            stdout_capture.prefix if stdout_capture_bytes else b""
        )
        captured_stderr_prefix = (
            stderr_capture.prefix if stderr_capture_bytes else b""
        )
        if observation_enricher is not None:
            try:
                diagnostics = observation_enricher(
                    observation, captured_prefix, captured_stderr_prefix
                )
                observation = replace(observation, metal_diagnostics=diagnostics)
            except Exception:
                # A missing parse result does not erase process reaping evidence.
                pass
        self._authority.record_observation(observation)
        if callback_error is not None:
            raise callback_error
        return callback_result, observation, captured_prefix, captured_stderr_prefix

    def _poll_child(self, process: subprocess.Popen[bytes]) -> int | None:
        """Observe or reap the child through its shared exit authority."""
        if self._child_reaper is not None:
            return self._child_reaper.poll()
        return process.poll()

    def _signal_child(self, process: subprocess.Popen[bytes], signum: int) -> bool:
        """Signal a direct child without bypassing the pre-reap resource sample."""
        if self._child_reaper is not None:
            return self._child_reaper.signal(signum)
        if signum == signal.SIGTERM:
            process.terminate()
        elif signum == signal.SIGKILL:
            process.kill()
        else:
            raise ValueError("supervisor supports only terminate and kill signals")
        return True

    def _drain_until_reaped(
        self,
        process: subprocess.Popen[bytes],
        *,
        stdout_capture: _PipeCapture,
        stderr_capture: _PipeCapture,
    ) -> tuple[int, bool, bool]:
        """Drain pipes until the child is reaped and report stream state.

        Returns the waited process status, whether an inherited pipe still had
        a live writer after the bounded post-reap drain, and whether any read
        failed in a way that left stream state unknown. Output read after the
        child is reaped is recorded only while the deadline is open; bytes
        still buffered by a surviving process never have to be read for
        supervision to finish.

        Only an empty read establishes end of stream. Any other read failure
        leaves uncertainty for its affected pipe and prevents the attempt from
        serving as termination proof. The selector is created inside the
        protected block, so construction or registration failure still runs
        cleanup when a selector exists. The supervisor's outer failure path
        kills, reaps, and closes the direct child.
        """

        stdout = process.stdout
        stderr = process.stderr
        if stdout is None or stderr is None:
            raise RuntimeError("supervised process is missing an output pipe")
        os.set_blocking(stdout.fileno(), False)
        os.set_blocking(stderr.fileno(), False)
        selector: selectors.BaseSelector | None = None
        open_streams = 0
        returncode: int | None = None
        deadline: float | None = None
        stop_at: float | None = None
        kill_sent = False
        next_check = 0.0
        stream_state_unknown = False
        try:
            selector = selectors.DefaultSelector()
            selector.register(stdout, selectors.EVENT_READ, stdout_capture)
            selector.register(stderr, selectors.EVENT_READ, stderr_capture)
            open_streams = 2
            while True:
                if returncode is None:
                    now = time.monotonic()
                    if self._stops_process_group and now >= next_check:
                        next_check = now + 0.25
                        if stop_at is None and self._poll_stop():
                            self._signal_group(process.pid, signal.SIGTERM)
                            stop_at = time.monotonic()
                        elif stop_at is not None and now >= stop_at + 10:
                            raise TimeoutError("attempt process did not exit after cancellation")
                        elif stop_at is not None and not kill_sent and now >= stop_at + 5:
                            self._signal_group(process.pid, signal.SIGKILL)
                            kill_sent = True
                    # An unreaped leader pins the group through escalation,
                    # even if the leader exits before its helpers do.
                    if stop_at is None or kill_sent:
                        # poll() can reap before setting Popen.returncode.
                        # An interrupt in that window must revoke signal authority.
                        self._group_signal_safe = False
                        returncode = self._poll_child(process)
                        self._group_signal_safe = self._stops_process_group and returncode is None
                    if returncode is not None:
                        deadline = time.monotonic() + self._drain_timeout_seconds
                timeout = 0.05
                if returncode is not None and deadline is not None:
                    remaining = deadline - time.monotonic()
                    if open_streams == 0 or remaining <= 0:
                        break
                    timeout = min(timeout, remaining)
                for key, _ in selector.select(timeout):
                    stream = key.fileobj
                    try:
                        chunk = os.read(stream.fileno(), _READ_BYTES)
                    except BlockingIOError:
                        continue
                    except Exception:
                        stream_state_unknown = True
                        selector.unregister(stream)
                        open_streams -= 1
                        continue
                    if not chunk:
                        selector.unregister(stream)
                        open_streams -= 1
                    else:
                        key.data.consume(chunk)
            inherited, probe_unknown = self._streams_still_open(
                ((stdout, stdout_capture), (stderr, stderr_capture))
            )
            if returncode is None:
                raise BackendEvidenceError(
                    "direct-child drain ended without a reaped process status"
                )
            return returncode, inherited, stream_state_unknown or probe_unknown
        finally:
            if selector is not None:
                selector.close()
            for stream in (stdout, stderr):
                try:
                    stream.close()
                except OSError:
                    pass

    @staticmethod
    def _streams_still_open(
        streams: Sequence[tuple[BinaryIO, _PipeCapture]],
    ) -> tuple[bool, bool]:
        """Probe pipes after reaping, reporting a live writer and uncertainty.

        Every chunk read by the probe is consumed by the same capture used
        during normal draining, so recorded byte counts and SHA-256 values
        cover every byte the supervisor read from the pipes. The probe stays
        bounded and never blocks: a blocking read on a pipe with a live writer,
        or an exhausted probe budget, means a writer is still attached.

        Only an empty read establishes end of stream. ``EOFError``,
        ``ValueError``, ``EBADF``, and every other unexpected read failure leave
        stream state unknown, so an unsuccessful read is not evidence that the
        pipe closed normally.
        """

        stream_state_unknown = False
        for stream, capture in streams:
            budget = _PROBE_BYTES
            while True:
                try:
                    chunk = os.read(stream.fileno(), _READ_BYTES)
                except BlockingIOError:
                    return True, stream_state_unknown
                except Exception:
                    stream_state_unknown = True
                    break
                if not chunk:
                    break
                capture.consume(chunk)
                budget -= len(chunk)
                if budget <= 0:
                    return True, stream_state_unknown
        return False, stream_state_unknown

    @staticmethod
    def _signal_group(pid: int, signum: int) -> None:
        try:
            os.killpg(pid, signum)
        except (ProcessLookupError, PermissionError):
            # Some systems reject signals to a group containing only zombies.
            # Even a successful signal can leave members, so the later probe
            # controls whether termination is recorded.
            pass

    @staticmethod
    def _group_is_empty(pid: int) -> bool:
        # Group IDs cannot be reused while the old group has members.
        # Reuse can make this check conservatively reject release. An absent
        # group cannot hide surviving members of the original group.
        try:
            os.killpg(pid, 0)
        except ProcessLookupError:
            return True
        except OSError:
            return False
        return False

    def _wait_group_empty(self, pid: int) -> bool:
        deadline = time.monotonic() + self._drain_timeout_seconds
        while not self._group_is_empty(pid):
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return False
            time.sleep(min(0.05, remaining))
        return True

    def _abort_child(self, process: subprocess.Popen[bytes]) -> bool:
        if self._group_signal_safe:
            try:
                self._signal_group(process.pid, signal.SIGKILL)
            except OSError:
                pass
        return self._terminate_after_drain_failure(process, self._child_reaper)

    @staticmethod
    def _terminate_after_drain_failure(
        process: subprocess.Popen[bytes],
        child_reaper: _DarwinChildReaper | None = None,
    ) -> bool:
        """Kill and reap the direct child, returning whether reaping was proven."""
        try:
            if child_reaper is None:
                process.kill()
            else:
                child_reaper.signal(signal.SIGKILL)
        except OSError:
            pass
        if child_reaper is None:
            try:
                process.wait(timeout=5.0)
            except (OSError, subprocess.TimeoutExpired):
                try:
                    reaped = process.poll() is not None
                except OSError:
                    reaped = False
            else:
                reaped = process.returncode is not None
        else:
            try:
                returncode = child_reaper.wait(5.0)
                if returncode is None:
                    returncode = child_reaper.final_poll_after_timeout()
                reaped = returncode is not None
            except OSError:
                reaped = False
        for stream in (process.stdout, process.stderr):
            if stream is not None:
                try:
                    stream.close()
                except OSError:
                    pass
        return reaped


def _prompt_markers(argv: Sequence[str]) -> tuple[str, ...]:
    """Return request text carried on the command line, for in-memory checks.

    Only argument values are returned. The supervisor compares them with
    captured output to decide whether the engine echoed the request, and never
    persists them.
    """

    markers = []
    for index in range(len(argv) - 1):
        if argv[index] in _PROMPT_ARGUMENTS:
            markers.append(argv[index + 1])
    return tuple(markers)
