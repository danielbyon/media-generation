"""Read-only Darwin inventory, identity, and memory pressure coverage."""

from __future__ import annotations

import hashlib
import json
import struct
import subprocess
from dataclasses import fields
from pathlib import Path
from types import SimpleNamespace
from uuid import UUID

import pytest

from media_generation.admission import AdmissionPolicy, build_admission_profile
from media_generation.inventory import validate_inventory_report
from media_generation.inventory.fingerprint import build_environment_fingerprint
from media_generation.inventory.probes import LocalObservationSource
from media_generation.inventory.report import InventoryOptions, collect_inventory

from inventory_support import observation, write_replay


MEMORY = 128 * 1024**3
PLATFORM = {
    "system": "Darwin",
    "release": "26.1.0",
    "machine": "arm64",
    "mac_version": "27.1",
    "physical_memory_bytes": 42,
}
PROFILER = [
    "/usr/sbin/system_profiler", "-json", "-detailLevel", "mini", "-timeout", "3",
    "SPDisplaysDataType",
]
GPU = {
    "_name": "Apple M14 Max",
    "sppci_model": "Apple M14 Max",
    "sppci_device_type": "spdisplays_gpu",
    "sppci_bus": "spdisplays_builtin",
    "spdisplays_vendor": "sppci_vendor_Apple",
    "spdisplays_mtlgpufamilysupport": "spdisplays_metal4",
}


def _profiler(*rows: dict[str, object]) -> str:
    return json.dumps({"SPDisplaysDataType": list(rows)})


def _report(
    tmp_path: Path,
    display: dict[str, object],
    *,
    memory: dict[str, object] | None = None,
) -> dict:
    return _inventory(tmp_path, display, memory=memory).inventory


def _inventory(tmp_path, display, *, memory=None):
    commands = {
        tuple(PROFILER): display,
        ("/usr/sbin/sysctl", "-n", "hw.memsize"): (
            observation(str(MEMORY)) if memory is None else memory
        ),
    }
    replay = write_replay(
        tmp_path / "replay.json",
        {"run:" + json.dumps(argv, separators=(",", ":")): value for argv, value in commands.items()},
        PLATFORM,
    )
    return collect_inventory(InventoryOptions(output_directory=tmp_path, replay_path=replay))


def test_darwin_replay_has_one_allocatable_pool_and_stable_fingerprint(tmp_path, monkeypatch):
    def unexpected_local_run(*args, **kwargs):
        pytest.fail("Darwin replay tried to run a native tool")

    monkeypatch.setattr(LocalObservationSource, "run", unexpected_local_run)
    report = _report(tmp_path, observation(_profiler(GPU)))
    topology = report["host"]["memory"]["topology"]
    assert topology["class"] == "unified_shared"
    assert topology["reported_total_bytes"] == MEMORY
    assert topology["reported_total_is_allocatable_pool"] is False
    assert [(p["id"], p["kind"], p["total_bytes"]) for p in topology["allocatable_pools"]] == [
        ("system_ram", "system_ram", MEMORY)
    ]
    assert {r["relationship"] for r in topology["sharing_relationships"]} == {"unified_system_memory"}
    accelerator, = report["host"]["accelerators"]
    assert accelerator["name"] == GPU["sppci_model"]
    pool, = accelerator["pools"]
    assert pool["additive"] is False
    assert report["host"]["memory"]["system"]["source"] == "sysctl:hw.memsize"
    assert report["evidence_gate"]["evidence_origin"] == "synthetic_replay"
    assert report["evidence_gate"]["apex_verification"] == "unverified"
    assert any(probe["command"] == PROFILER for probe in report["probes"])
    assert not any(probe["probe_id"].startswith(("gpu-tool:", "gpu:rocm")) for probe in report["probes"])
    assert validate_inventory_report(report).sharing_issues == ()
    admission = build_admission_profile(report, AdmissionPolicy(1, {"system_ram": 8 * 1024**3}))
    assert admission.status == "ready"
    assert admission.pools[0].available_bytes == 120 * 1024**3
    same_host = _report(tmp_path, observation(_profiler({**GPU, "spdisplays_ndrvs": [{"_name": "Display"}]})))
    assert same_host["environment_fingerprint"] == report["environment_fingerprint"]


def test_probe_transcript_omits_raw_display_identifiers(tmp_path):
    gpu = {**GPU, "spdisplays_ndrvs": [{"_spdisplays_display-serial-number": "display-secret"}]}
    result = _inventory(tmp_path, observation(_profiler(gpu)))
    assert "gpu:darwin-system-profiler" in result.transcript
    assert "display-secret" not in result.transcript


@pytest.mark.parametrize(
    "display",
    [
        observation(_profiler(GPU), detail="profiler warning"),
        observation(_profiler(GPU), truncated=True),
        observation(_profiler(GPU), status="timeout"),
        observation(_profiler(GPU, {**GPU, "sppci_bus": "spdisplays_pcie_device"})),
        observation(_profiler({**GPU, "sppci_model": "Apple M99"})),
        observation(_profiler({**GPU, "spdisplays_mtlgpufamilysupport": "spdisplays_unsupported"})),
        observation(_profiler({**GPU, "spdisplays_vram": "16 GB"})),
        observation(_profiler(GPU).replace('"sppci_bus":', '"sppci_bus":"external","sppci_bus":')),
        observation(_profiler()),
    ],
)
def test_unavailable_or_conflicting_gpu_never_establishes_shared_memory(tmp_path, display):
    report = _report(tmp_path, display)
    assert report["host"]["memory"]["topology"]["class"] != "unified_shared"
    assert report["host"]["accelerator_enumeration"]["status"] != "observed"
    probe = next(p for p in report["probes"] if p["command"] == PROFILER)
    assert probe["status"] != "ok"
    assert report["evidence_gate"]["host_inventory_status"] == "partial"
    assert build_admission_profile(report, AdmissionPolicy(1, {"system_ram": 0})).status == "unknown"


@pytest.mark.parametrize("memory", [observation("0"), observation("-1"), observation("2", detail="warning")])
def test_darwin_memory_must_have_positive_clean_sysctl_evidence(tmp_path, memory):
    report = _report(tmp_path, observation(_profiler(GPU)), memory=memory)
    assert report["host"]["memory"]["system"]["total_bytes"] is None
    assert report["host"]["memory"]["topology"]["class"] != "unified_shared"
    assert report["host"]["memory"]["topology"]["allocatable_pools"] == []
    validate_inventory_report(report)


def test_conflicting_report_cannot_promote_apple_shared_pool(tmp_path):
    report = _report(tmp_path, observation(_profiler(GPU)))
    topology = report["host"]["memory"]["topology"]
    topology["warnings"].append("evidence_conflict")
    assert build_admission_profile(report, AdmissionPolicy(1, {"system_ram": 0})).status == "unknown"
    topology["warnings"].clear()
    report["host"]["kernel"]["machine"] = "x86_64"
    report["environment_fingerprint"] = build_environment_fingerprint(report["host"], report["runtimes"])
    assert build_admission_profile(report, AdmissionPolicy(1, {"system_ram": 0})).status == "unknown"


def test_runtime_and_boot_identity_share_validated_digests(monkeypatch):
    from media_generation import darwin

    host = UUID("deadbeef-1234-4234-8123-000000000001")
    boot = UUID("deadbeef-1234-4234-8123-000000000002")
    commands = []

    def read(argv, **kwargs):
        commands.append(argv)
        if list(argv) == PROFILER:
            return _profiler(GPU)
        return {"kern.osversion": "26B1234", "kern.bootsessionuuid": str(boot).upper()}[argv[-1]]

    monkeypatch.setattr(darwin, "_require_darwin_arm64", lambda: None)
    monkeypatch.setattr(darwin, "_host_uuid", lambda: host)
    monkeypatch.setattr(darwin, "_read_command", read)
    digests = tuple(hashlib.sha256(str(value).encode("ascii")).hexdigest() for value in (host, boot))
    assert darwin.boot_identity() == digests
    assert commands == [("/usr/sbin/sysctl", "-n", "kern.bootsessionuuid")]
    assert darwin.runtime_identity() == {
        "platform": "darwin",
        "machine": "arm64",
        "os_build": "26B1234",
        "gpu_name": GPU["sppci_model"],
        "host_sha256": digests[0],
        "boot_session_sha256": digests[1],
    }
    monkeypatch.setattr(darwin, "_read_command", lambda *args, **kwargs: "invalid UUID")
    with pytest.raises(ValueError, match="boot session UUID"):
        darwin.boot_identity()


def test_gethostuuid_has_a_nonzero_bounded_wait(monkeypatch):
    from media_generation import darwin

    host = UUID("deadbeef-1234-4234-8123-000000000001")

    def gethostuuid(identifier, wait_pointer):
        wait = wait_pointer._obj
        assert wait.tv_sec == 0
        assert wait.tv_nsec == 500_000_000
        identifier[:] = host.bytes
        return 0

    def load_library(path, *, use_errno):
        assert path == "/usr/lib/libSystem.B.dylib"
        assert use_errno
        return SimpleNamespace(gethostuuid=gethostuuid)

    monkeypatch.setattr(darwin.ctypes, "CDLL", load_library)
    assert darwin._host_uuid() == host


@pytest.mark.parametrize("bits,level", [(1, "normal"), (2, "warning"), (4, "critical")])
def test_pressure_reads_dispatch_level_and_exact_swap_bytes(monkeypatch, bits, level):
    from media_generation import darwin

    monkeypatch.setattr(darwin, "_require_darwin_arm64", lambda: None)
    monkeypatch.setattr(darwin, "_read_pressure_sysctl", lambda: struct.pack("<IQQQII", bits, 20001, 17001, 3000, 16384, 1))

    def vm_stat(argv, *, timeout_seconds, output_limit):
        assert argv == ("/usr/bin/vm_stat",)
        assert timeout_seconds == 0.5
        assert output_limit == 8192
        return "Pageins: 10.\nSwapins: 27.\nSwapouts: 32.\n"

    monkeypatch.setattr(darwin, "_read_command", vm_stat)
    sample = darwin.read_pressure()
    assert [field.name for field in fields(sample)] == ["level", "swap_in_pages", "swap_out_pages", "swap_free_bytes"]
    assert sample == darwin.PressureSample(level, 27, 32, 17001)


@pytest.mark.parametrize(
    "level,stats",
    [
        (0, "Swapins: 0.\nSwapouts: 0."),
        (3, "Swapins: 0.\nSwapouts: 0."),
        (1, "Swapins: -1.\nSwapouts: 0."),
        (1, "Swapins: 1.\nSwapins: 2.\nSwapouts: 0."),
        (1, "Swapins: 2.\n"),
    ],
)
def test_unknown_pressure_is_an_error(monkeypatch, level, stats):
    from media_generation import darwin

    monkeypatch.setattr(darwin, "_require_darwin_arm64", lambda: None)
    monkeypatch.setattr(darwin, "_read_pressure_sysctl", lambda: struct.pack("<IQQQII", level, 0, 0, 0, 16384, 1))
    monkeypatch.setattr(darwin, "_read_command", lambda *args, **kwargs: stats)
    with pytest.raises(ValueError):
        darwin.read_pressure()


def test_pressure_binary_sysctl_timeout_is_os_error(monkeypatch):
    from media_generation import darwin

    def timeout(argv, *, timeout, **kwargs):
        assert argv == (
            "/usr/sbin/sysctl", "-b", "-B", "32", "kern.memorystatus_vm_pressure_level", "vm.swapusage",
        )
        assert timeout == 0.5
        raise subprocess.TimeoutExpired(argv, timeout)

    monkeypatch.setattr(darwin, "_require_darwin_arm64", lambda: None)
    monkeypatch.setattr(darwin, "_read_command", lambda *args, **kwargs: "Swapins: 0.\nSwapouts: 0.")
    monkeypatch.setattr(darwin.subprocess, "run", timeout)
    with pytest.raises(OSError, match="timed out"):
        darwin.read_pressure()
