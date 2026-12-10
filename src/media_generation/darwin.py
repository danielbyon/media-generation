"""Bounded hardware identity and memory pressure observations for Apple silicon."""

from __future__ import annotations

import ctypes
import hashlib
import json
import os
import re
import struct
import subprocess
import threading
from dataclasses import dataclass
from functools import lru_cache
from typing import TYPE_CHECKING, Callable, Literal
from uuid import UUID

if TYPE_CHECKING:
    from .inventory.schema import Observation


SYSCTL = "/usr/sbin/sysctl"
DISPLAY_COMMAND = (
    "/usr/sbin/system_profiler", "-json", "-detailLevel", "mini", "-timeout", "3",
    "SPDisplaysDataType",
)
DISPLAY_TIMEOUT_SECONDS = 4.0
DISPLAY_OUTPUT_LIMIT = 32 * 1024
SYSCTL_TIMEOUT_SECONDS = 0.5
SYSCTL_OUTPUT_LIMIT = 1024
PRESSURE_COMMAND_TIMEOUT_SECONDS = 0.5
MEMORY_SOURCE = "sysctl:hw.memsize"
UNIFIED_POOL_KIND = "shared_unified"
UNIFIED_POOL_NAME = "unified_memory"
UNIFIED_MEMORY_RELATIONSHIP = "unified_system_memory"

_VM_STAT = ("/usr/bin/vm_stat",)
_SWAP_PRESSURE_COMMAND = (
    SYSCTL, "-b", "-B", "32", "kern.memorystatus_vm_pressure_level", "vm.swapusage",
)
# XNU int followed by struct xsw_usage, emitted consecutively by sysctl -b.
_SWAP_PRESSURE_LAYOUT = struct.Struct("<IQQQII")
_GPU_NAME = re.compile(r"Apple [A-Za-z0-9][A-Za-z0-9 -]{0,123}")
_METAL_SUPPORT = re.compile(r"spdisplays_metal(?:[1-9][0-9]*|_supported)")
_OS_BUILD = re.compile(r"[0-9]{1,3}[A-Z][0-9]{1,8}[a-z]?")
_UUID = re.compile(r"[0-9a-fA-F]{8}(?:-[0-9a-fA-F]{4}){3}-[0-9a-fA-F]{12}")

PressureLevel = Literal["normal", "warning", "critical"]
# XNU exports dispatch level bits through this sysctl.
_PRESSURE_LEVELS: dict[int, PressureLevel] = {1: "normal", 2: "warning", 4: "critical"}
_RUSAGE_INFO_V4_UINT64_FIELDS = (
    "ri_user_time",
    "ri_system_time",
    "ri_pkg_idle_wkups",
    "ri_interrupt_wkups",
    "ri_pageins",
    "ri_wired_size",
    "ri_resident_size",
    "ri_phys_footprint",
    "ri_proc_start_abstime",
    "ri_proc_exit_abstime",
    "ri_child_user_time",
    "ri_child_system_time",
    "ri_child_pkg_idle_wkups",
    "ri_child_interrupt_wkups",
    "ri_child_pageins",
    "ri_child_elapsed_abstime",
    "ri_diskio_bytesread",
    "ri_diskio_byteswritten",
    "ri_cpu_time_qos_default",
    "ri_cpu_time_qos_maintenance",
    "ri_cpu_time_qos_background",
    "ri_cpu_time_qos_utility",
    "ri_cpu_time_qos_legacy",
    "ri_cpu_time_qos_user_initiated",
    "ri_cpu_time_qos_user_interactive",
    "ri_billed_system_time",
    "ri_serviced_system_time",
    "ri_logical_writes",
    "ri_lifetime_max_phys_footprint",
    "ri_instructions",
    "ri_cycles",
    "ri_billed_energy",
    "ri_serviced_energy",
    "ri_interval_max_phys_footprint",
    "ri_runnable_time",
)
_DARWIN_FOOTPRINT_METHOD = "proc_pid_rusage-v4-lifetime-max-phys-footprint"


@dataclass(frozen=True, slots=True)
class PressureSample:
    """Current pressure and free swap bytes, with cumulative swap page counts."""

    level: PressureLevel
    swap_in_pages: int
    swap_out_pages: int
    swap_free_bytes: int


class _RUsageInfoV4(ctypes.Structure):
    """Full Darwin rusage_info_v4 layout passed to libproc."""

    _fields_ = [
        ("ri_uuid", ctypes.c_uint8 * 16),
        *((name, ctypes.c_uint64) for name in _RUSAGE_INFO_V4_UINT64_FIELDS),
    ]


def process_lifetime_max_phys_footprint(pid: int) -> int:
    """Read a process's lifetime high-water physical footprint from libproc.

    Darwin can query a process while it is still an unreaped child. Callers
    that need the final value must make this call before ``Popen.poll()`` or
    another wait operation reaps that child.
    """
    _require_darwin_arm64()
    if isinstance(pid, bool) or not isinstance(pid, int) or not 0 < pid < (1 << 31):
        raise ValueError("pid must be a positive Darwin process identifier")
    _, proc_pid_rusage = _proc_pid_rusage_api()
    usage = _RUsageInfoV4()
    if proc_pid_rusage(
        pid,
        4,  # RUSAGE_INFO_V4 from sys/resource.h.
        ctypes.cast(ctypes.byref(usage), ctypes.c_void_p),
    ) != 0:
        raise OSError(ctypes.get_errno(), "proc_pid_rusage failed")
    value = usage.ri_lifetime_max_phys_footprint
    if value > (1 << 64) - 1:
        raise ValueError("Darwin physical footprint exceeds uint64")
    return int(value)


@lru_cache(maxsize=1)
def _proc_pid_rusage_api() -> tuple[
    ctypes.CDLL, Callable[[int, int, ctypes.c_void_p], int]
]:
    """Load and type the libproc entry point once for repeated child samples."""
    library = ctypes.CDLL("/usr/lib/libproc.dylib", use_errno=True)
    proc_pid_rusage = library.proc_pid_rusage
    proc_pid_rusage.argtypes = (ctypes.c_int, ctypes.c_int, ctypes.c_void_p)
    proc_pid_rusage.restype = ctypes.c_int
    return library, proc_pid_rusage


class DarwinProcessFootprint:
    """Collect lifetime-max footprint samples for one direct child process.

    Only evidence with a successful sample after exit is complete. The final
    libproc value is a cumulative process high-water mark, so earlier failed
    samples do not invalidate a successful exit sample.
    """

    def __init__(self, *, query: Callable[[int], int] | None = None) -> None:
        if query is not None and not callable(query):
            raise TypeError("query must be callable")
        self._query = (
            process_lifetime_max_phys_footprint if query is None else query
        )
        self._lock = threading.Lock()
        self._pid: int | None = None
        self._maximum: int | None = None
        self._sample_count = 0
        self._exit_sample_attempted = False
        self._exit_sample_succeeded = False

    def observe(self, pid: int, *, exited: bool) -> bool:
        """Record one live or pre-reap exit sample, returning query success."""
        if isinstance(pid, bool) or not isinstance(pid, int) or pid <= 0:
            raise ValueError("pid must be a positive process identifier")
        if not isinstance(exited, bool):
            raise TypeError("exited must be a bool")
        with self._lock:
            self._bind_pid(pid)
            if exited:
                if self._exit_sample_attempted:
                    return False
                self._exit_sample_attempted = True
            try:
                value = self._query(pid)
            except Exception:
                return False
            if (
                isinstance(value, bool)
                or not isinstance(value, int)
                or not 0 <= value <= (1 << 64) - 1
            ):
                return False
            self._sample_count += 1
            self._maximum = value if self._maximum is None else max(self._maximum, value)
            if exited:
                self._exit_sample_succeeded = True
            return True

    def mark_exit_sample_unavailable(self, pid: int) -> None:
        """Record that the child had to be reaped without a final libproc read."""
        if isinstance(pid, bool) or not isinstance(pid, int) or pid <= 0:
            raise ValueError("pid must be a positive process identifier")
        with self._lock:
            self._bind_pid(pid)
            if not self._exit_sample_attempted:
                self._exit_sample_attempted = True
                self._exit_sample_succeeded = False

    def to_dict(self) -> dict[str, object]:
        """Return the bounded, text-free resource evidence record."""
        with self._lock:
            complete = self._exit_sample_succeeded
            return {
                "method": _DARWIN_FOOTPRINT_METHOD,
                "status": "complete" if complete else "unavailable",
                "lifetime_max_phys_footprint_bytes": self._maximum if complete else None,
                "sample_count": self._sample_count,
                "exit_sample_attempted": self._exit_sample_attempted,
                "exit_sample_succeeded": self._exit_sample_succeeded,
            }

    def _bind_pid(self, pid: int) -> None:
        if self._pid is None:
            self._pid = pid
        elif self._pid != pid:
            raise ValueError("Darwin footprint collector is bound to another process")


def checked_command_text(result: Observation, *, output_limit: int) -> str:
    """Accept complete command output with a clean exit and no stderr."""
    if not result.ok or result.exit_code not in (0, None):
        raise OSError(f"Darwin command failed ({result.status})")
    if (
        result.truncated
        or result.detail
        or result.reason
        or len(result.text.encode("utf-8")) > output_limit
    ):
        raise ValueError("Darwin command output was truncated or accompanied by a warning")
    return result.text.strip()


def _display_object(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("duplicate key in the Darwin display report")
    return result


def parse_apple_metal_gpu(text: str) -> tuple[str, str]:
    """Return the model and Metal support for one built-in Apple GPU."""
    try:
        report = json.loads(text, object_pairs_hook=_display_object)
    except RecursionError as error:
        raise ValueError("Darwin display report is nested too deeply") from error
    if not isinstance(report, dict) or set(report) != {"SPDisplaysDataType"}:
        raise ValueError("unexpected Darwin display report")
    rows = report["SPDisplaysDataType"]
    if not isinstance(rows, list) or len(rows) != 1 or not isinstance(rows[0], dict):
        raise ValueError("expected exactly one GPU in the Darwin display report")
    gpu = rows[0]
    name = gpu.get("sppci_model")
    metal = gpu.get("spdisplays_mtlgpufamilysupport")
    if (
        gpu.get("sppci_device_type") != "spdisplays_gpu"
        or gpu.get("sppci_bus") != "spdisplays_builtin"
        or gpu.get("spdisplays_vendor") != "sppci_vendor_Apple"
        or "spdisplays_vram" in gpu
        or not isinstance(name, str)
        or name != name.strip()
        or _GPU_NAME.fullmatch(name) is None
        or gpu.get("_name", name) != name
        or not isinstance(metal, str)
        or _METAL_SUPPORT.fullmatch(metal) is None
    ):
        raise ValueError("Darwin display report does not establish a built-in Apple Metal GPU")
    return name, metal


def _require_darwin_arm64() -> None:
    system = os.uname()
    if system.sysname != "Darwin" or system.machine != "arm64":
        raise OSError("native observations require Darwin arm64")


def _read_command(argv: tuple[str, ...], *, timeout_seconds: float, output_limit: int) -> str:
    # Import here because the inventory collector imports the Darwin parsers.
    from .inventory.probes import LocalObservationSource

    result = LocalObservationSource().run(argv, timeout_seconds=timeout_seconds, output_limit=output_limit)
    return checked_command_text(result, output_limit=output_limit)


def _sysctl(name: str) -> str:
    return _read_command(
        (SYSCTL, "-n", name),
        timeout_seconds=SYSCTL_TIMEOUT_SECONDS,
        output_limit=SYSCTL_OUTPUT_LIMIT,
    )


def physical_memory_bytes() -> int:
    """Read the live unified RAM capacity before a Metal attempt starts."""
    _require_darwin_arm64()
    value = _sysctl("hw.memsize")
    if re.fullmatch(r"[1-9][0-9]{0,18}", value) is None or int(value) >= 1 << 63:
        raise ValueError("invalid Darwin physical memory capacity")
    return int(value)


class _Timespec(ctypes.Structure):
    _fields_ = [("tv_sec", ctypes.c_long), ("tv_nsec", ctypes.c_long)]


def _host_uuid() -> UUID:
    gethostuuid = ctypes.CDLL("/usr/lib/libSystem.B.dylib", use_errno=True).gethostuuid
    gethostuuid.argtypes = (ctypes.POINTER(ctypes.c_ubyte), ctypes.POINTER(_Timespec))
    gethostuuid.restype = ctypes.c_int
    identifier = (ctypes.c_ubyte * 16)()
    wait = _Timespec(0, 500_000_000)  # A zero timespec would wait indefinitely.
    if gethostuuid(identifier, ctypes.byref(wait)) != 0:
        raise OSError(ctypes.get_errno(), "gethostuuid failed")
    return UUID(bytes=bytes(identifier))


def _uuid_digest(identifier: UUID) -> str:
    if not 0 < identifier.int < (1 << 128) - 1:
        raise ValueError("Darwin UUID is a placeholder")
    return hashlib.sha256(str(identifier).encode("ascii")).hexdigest()


def boot_identity() -> tuple[str, str]:
    """Return host and boot-session SHA-256 hex digests without probing the GPU."""
    _require_darwin_arm64()
    host = _uuid_digest(_host_uuid())
    boot = _sysctl("kern.bootsessionuuid")
    if _UUID.fullmatch(boot) is None:
        raise ValueError("invalid Darwin boot session UUID")
    return host, _uuid_digest(UUID(boot))


def runtime_identity() -> dict[str, str]:
    """Return the observed Mac build, GPU model, and hashed host and boot identities."""
    host, boot = boot_identity()
    build = _sysctl("kern.osversion")
    if _OS_BUILD.fullmatch(build) is None:
        raise ValueError("invalid Darwin OS build")
    display = _read_command(
        DISPLAY_COMMAND,
        timeout_seconds=DISPLAY_TIMEOUT_SECONDS,
        output_limit=DISPLAY_OUTPUT_LIMIT,
    )
    gpu_name, _ = parse_apple_metal_gpu(display)
    return {
        "platform": "darwin",
        "machine": "arm64",
        "os_build": build,
        "gpu_name": gpu_name,
        "host_sha256": host,
        "boot_session_sha256": boot,
    }


def _read_pressure_sysctl() -> bytes:
    try:
        result = subprocess.run(
            _SWAP_PRESSURE_COMMAND,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            timeout=PRESSURE_COMMAND_TIMEOUT_SECONDS,
            env={"LANG": "C", "LC_ALL": "C"},
        )
    except subprocess.TimeoutExpired as error:
        raise TimeoutError("Darwin swap and pressure sysctl timed out") from error
    if result.returncode or result.stderr:
        raise OSError("Darwin swap and pressure sysctl failed")
    return result.stdout


def read_pressure() -> PressureSample:
    """Read swap counters and pressure with two 500 ms command timeouts.

    Process startup and cleanup add to these timeouts. Callers can measure
    elapsed time to decide whether the sample is fresh enough to use.
    """
    _require_darwin_arm64()
    vm_stat = _read_command(
        _VM_STAT,
        timeout_seconds=PRESSURE_COMMAND_TIMEOUT_SECONDS,
        output_limit=8192,
    )
    counters = []
    for label in ("Swapins", "Swapouts"):
        rows = [line for line in vm_stat.splitlines() if line.startswith(f"{label}:")]
        if len(rows) != 1 or (match := re.fullmatch(rf"{label}:[ \t]+([0-9]{{1,20}})\.", rows[0])) is None:
            raise ValueError(f"invalid Darwin vm_stat {label} counter")
        count = int(match[1])
        if count >= 1 << 64:
            raise ValueError(f"Darwin vm_stat {label} counter exceeds uint64")
        counters.append(count)

    raw = _read_pressure_sysctl()
    if len(raw) != _SWAP_PRESSURE_LAYOUT.size:
        raise ValueError("unexpected Darwin pressure sysctl size")
    bits, total, free, used, _, _ = _SWAP_PRESSURE_LAYOUT.unpack(raw)
    level = _PRESSURE_LEVELS.get(bits)
    if level is None:
        raise ValueError("unknown Darwin memory pressure level")
    if free + used != total:
        raise ValueError("inconsistent Darwin swap usage")
    return PressureSample(level, counters[0], counters[1], free)
