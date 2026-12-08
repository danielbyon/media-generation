"""Exercise Metal stop policy without loading an inference runtime."""

import json
import sys
import threading
from pathlib import Path

import pytest

from media_generation.supervisor import ExecutionEvidenceAuthority, ProcessSupervisor
from test_metal_recovery import _queued_metal, prepared_metal


class _Authority(ExecutionEvidenceAuthority):
    attempt_id = property(lambda self: "test-attempt")

    def __init__(self) -> None:
        self.observations = []

    def verify_current(self) -> bool:
        return True

    def record_launch(self, fact) -> None:
        pass

    def record_observation(self, fact) -> None:
        self.observations.append(fact.to_mapping())


def test_supervisor_latches_stop_before_graceful_exit(tmp_path: Path) -> None:
    ready = tmp_path / "child-ready"
    output = tmp_path / "child-output"
    script = (
        "import pathlib,signal,sys,time\n"
        "def stop(*args):\n"
        " pathlib.Path(sys.argv[2]).write_bytes(b'finished output')\n"
        " raise SystemExit(0)\n"
        "signal.signal(signal.SIGTERM, stop)\n"
        "pathlib.Path(sys.argv[1]).touch()\n"
        "time.sleep(20)\n"
    )
    argv = (sys.executable, "-c", script, str(ready), str(output))
    authority = _Authority()
    supervisor = ProcessSupervisor(
        authority,
        expected_argv=argv,
        expected_environment={},
        stop_reason_requested=lambda: "resource_pressure" if ready.exists() else None,
    )

    observed = supervisor.run(argv, env={}, cwd=tmp_path)

    assert output.read_bytes() == b"finished output"
    assert observed.exit_code == 0
    assert observed.process_group_terminated is True
    assert supervisor.stop_reason == "resource_pressure"
    assert authority.observations[0]["stop_reason"] == "resource_pressure"


def test_stop_at_settlement_is_recorded_even_if_child_already_exited(tmp_path: Path) -> None:
    argv = (sys.executable, "-c", "pass")
    calls = 0

    def stop():
        nonlocal calls
        calls += 1
        return "deadline" if calls >= 3 else None

    authority = _Authority()
    supervisor = ProcessSupervisor(
        authority, expected_argv=argv, expected_environment={}, stop_reason_requested=stop
    )
    observed = supervisor.run(argv, env={}, cwd=tmp_path)

    assert observed.exit_code == 0
    assert observed.process_group_terminated is True
    assert authority.observations[0]["stop_reason"] == "deadline"


@pytest.mark.parametrize(
    ("history", "expected"),
    [
        ([("normal", 0, 0, 10), ("warning", 0, 0, 10), ("warning", 0, 0, 10)], None),
        ([("normal", 0, 0, 10), ("warning", 4, 4, 9), ("warning", 8, 8, 8)], "resource_pressure"),
        ([("normal", 0, 0, 10), ("normal", 0, 0, 0), ("normal", 0, 1, 0)], "resource_pressure"),
        ([("normal", 0, 0, 10), ("critical", 0, 0, 10)], "resource_pressure"),
        ([("normal", 0, 0, 10), None, None], "pressure_unavailable"),
        ([("normal", 0, 0, 10), ("normal", 0, 0, 9)], None),
    ],
)
def test_pressure_policy_uses_deltas_and_two_unavailable_samples(history, expected) -> None:
    from media_generation.darwin import PressureSample
    from media_generation.metal_attempt import _PressureAssessment

    assessment = _PressureAssessment()
    for sample in history:
        assessment.observe(None if sample is None else PressureSample(*sample))

    assert assessment.stop_reason == expected


@pytest.mark.parametrize(
    ("paging_delta", "expected"),
    [
        pytest.param((3, 2), "resource_pressure", id="sustained-swap-in-only"),
        pytest.param((2, 3), "resource_pressure", id="sustained-swap-out-only"),
        pytest.param((2, 2), None, id="ordinary-idle-paging"),
    ],
)
def test_warning_pressure_compares_each_paging_direction_to_idle(
    paging_delta: tuple[int, int], expected: str | None,
) -> None:
    from media_generation.darwin import PressureSample
    from media_generation.metal_attempt import _PressureAssessment

    assessment = _PressureAssessment(idle=(2, 2))
    samples = (
        PressureSample("normal", 100, 200, 10_000),
        PressureSample(
            "warning", 100 + paging_delta[0], 200 + paging_delta[1], 9_000,
        ),
        PressureSample(
            "warning", 100 + 2 * paging_delta[0], 200 + 2 * paging_delta[1], 8_000,
        ),
    )
    for sample in samples:
        assessment.observe(sample)

    assert assessment.stop_reason == expected


def test_warning_pressure_resets_after_transient_paging() -> None:
    from media_generation.darwin import PressureSample
    from media_generation.metal_attempt import _PressureAssessment

    assessment = _PressureAssessment(idle=(2, 2))
    samples = (
        PressureSample("normal", 100, 200, 10_000),
        PressureSample("warning", 103, 202, 9_000),
        PressureSample("warning", 105, 204, 8_000),
        PressureSample("warning", 108, 206, 7_000),
    )
    for sample in samples:
        assessment.observe(sample)

    assert assessment.stop_reason is None


def test_resume_past_metal_deadline_stops_before_checking_pressure() -> None:
    from media_generation.metal_attempt import MetalAttempt

    attempt = MetalAttempt(lambda: None)
    attempt.deadline_ns = 10
    assert attempt.stop_reason(now_ns=11) == "deadline"


def test_runtime_preflight_blocks_when_physical_memory_differs(monkeypatch) -> None:
    from media_generation import metal_attempt
    from media_generation.errors import BackendPreparationError

    monkeypatch.setattr(metal_attempt, "physical_memory_bytes", lambda: 64 * 1024**3, raising=False)
    with pytest.raises(BackendPreparationError, match="physical memory"):
        metal_attempt.MetalAttempt(lambda: None).start(expected_memory_bytes=128 * 1024**3)


def test_preflight_accepts_warning_after_bounded_sampling_when_paging_is_idle(monkeypatch) -> None:
    from media_generation import metal_attempt
    from media_generation.darwin import PressureSample

    samples = iter([
        PressureSample("normal", 0, 0, 10),
        PressureSample("normal", 2, 2, 10),
        PressureSample("warning", 4, 4, 10),
    ])
    monkeypatch.setattr(metal_attempt, "physical_memory_bytes", lambda: 128 * 1024**3)
    monkeypatch.setattr(metal_attempt, "read_pressure", lambda: next(samples))
    attempt = metal_attempt.MetalAttempt(lambda: None)
    preflight_waits = []
    monkeypatch.setattr(attempt._done, "wait", lambda seconds: preflight_waits.append(seconds))
    monkeypatch.setattr(threading.Thread, "start", lambda self: None)
    try:
        attempt.start(expected_memory_bytes=128 * 1024**3)
        assert preflight_waits == [5, 5]
        assert attempt.deadline_ns is not None
        assert attempt.stop_reason() is None
    finally:
        attempt.close()


def test_blocked_pressure_sampler_does_not_delay_the_deadline(monkeypatch) -> None:
    from media_generation import metal_attempt
    from media_generation.darwin import PressureSample

    sampling = threading.Event()
    resume_sampler = threading.Event()
    sampling_finished = threading.Event()
    checked = threading.Event()
    result = []
    reads = 0

    def read_pressure():
        nonlocal reads
        reads += 1
        if reads == 4:
            sampling.set()
            resume_sampler.wait(3)
            sampling_finished.set()
        return PressureSample("normal", 0, 0, 10)

    monkeypatch.setattr(metal_attempt, "_SAMPLE_SECONDS", 0)
    monkeypatch.setattr(metal_attempt, "physical_memory_bytes", lambda: 128 * 1024**3)
    monkeypatch.setattr(metal_attempt, "read_pressure", read_pressure)
    attempt = metal_attempt.MetalAttempt(lambda: None)
    attempt.start(expected_memory_bytes=128 * 1024**3)
    checker = None
    try:
        assert sampling.wait(1)
        def check_deadline():
            result.append(attempt.stop_reason(now_ns=attempt.deadline_ns + 1))
            checked.set()

        checker = threading.Thread(target=check_deadline)
        checker.start()
        assert checked.wait(1), "deadline check waited for the blocked pressure query"
        assert not sampling_finished.is_set()
        assert result == ["deadline"]
    finally:
        attempt.close()
        resume_sampler.set()
        attempt._sampler.join(1)
        if checker is not None:
            checker.join(1)
    assert not attempt._sampler.is_alive()


@pytest.mark.parametrize(
    ("sample", "reason"),
    [(None, "pressure_unavailable"), ("critical", "resource_pressure")],
)
def test_preflight_refuses_unknown_or_critical_pressure(monkeypatch, sample, reason) -> None:
    from media_generation import metal_attempt
    from media_generation.darwin import PressureSample
    from media_generation.errors import BackendPreparationError

    def read_pressure():
        if sample is None:
            raise TimeoutError("native pressure query timed out")
        return PressureSample(sample, 0, 0, 10)

    monkeypatch.setattr(metal_attempt, "physical_memory_bytes", lambda: 128 * 1024**3)
    monkeypatch.setattr(metal_attempt, "read_pressure", read_pressure)
    with pytest.raises(BackendPreparationError) as error:
        metal_attempt.MetalAttempt(lambda: None).start(expected_memory_bytes=128 * 1024**3)
    assert error.value.code == reason


def test_restart_recovery_with_no_held_resource_leaves_other_publications_alone(
    tmp_path, monkeypatch,
) -> None:
    from media_generation.service import GenerationService

    service = GenerationService(tmp_path / "db", tmp_path / "output")

    def refuse_global_reconcile():
        pytest.fail("restart recovery cannot reconcile unrelated publications")

    monkeypatch.setattr(service._publication, "reconcile", refuse_global_reconcile)
    response = service.recover(after_host_restart=True)
    assert response["resource_state"] == "available"
    assert response["restart_recovery"] == "no_held_attempt"


@pytest.mark.parametrize("restart", [False, True])
def test_restart_recovery_from_service_requires_a_different_boot(
    prepared_metal, monkeypatch, restart,
) -> None:
    from media_generation import service as service_module
    from test_metal_recovery import CURRENT_BOOT, HOST, PREVIOUS_BOOT, _record_launch

    service, claim, prepared = prepared_metal
    _record_launch(service._store, claim, prepared)
    monkeypatch.setattr(
        service_module, "boot_identity",
        lambda: (HOST, CURRENT_BOOT if restart else PREVIOUS_BOOT),
    )
    response = service.recover(after_host_restart=True)
    assert service.get_provenance(claim.job_id)["artifact"] is None
    assert service.get_job(claim.job_id).retry_eligible is False
    if restart:
        assert response["resource_state"] == "available"
        assert response["restart_recovery"] == "verified_host_restart"
        evidence = service.get_provenance(claim.job_id)["attempt"]["recovery_evidence"]
        assert evidence["attempt_id"] == claim.attempt_id
        assert evidence["boot_session_sha256"] == CURRENT_BOOT
    else:
        assert response["resource_state"] == "claimed"
        assert response["restart_recovery"] == "restart_or_claim_unverified"


@pytest.mark.parametrize(
    ("change", "diagnostic"),
    [
        ("output", "supports width up to 512"),
        ("input", "512 conditioning image"),
        ("count", "exactly one reference"),
        ("prompt", "512 printable ASCII"),
        ("demand", "does not cover"),
        ("offload", "does not cover"),
        ("none", None),
    ],
)
def test_metal_request_admission_binds_the_reservation(tmp_path, monkeypatch, change, diagnostic) -> None:
    from dataclasses import replace

    from PIL import Image

    from media_generation.admission import DemandRequirement, build_admission_profile
    from media_generation.domain import GenerationRequest
    from media_generation.engine import StableDiffusionCppAdapter
    from media_generation.errors import InputValidationError, UnsupportedCapabilityError
    from media_generation.service import GenerationService
    from test_resource_admission import GIB, inventory_report
    from test_t08_support import build_bundle, heavy_workload_demand

    bundle = build_bundle(tmp_path)
    adapter = StableDiffusionCppAdapter(
        candidate_path=bundle.declaration_path, output_directory=tmp_path / "output",
        trusted_evidence_path=bundle.trusted_evidence_path,
    )
    monkeypatch.setattr(StableDiffusionCppAdapter, "is_metal", property(lambda self: True), raising=False)
    from media_generation.admission import parse_admission_policy

    profile = build_admission_profile(
        inventory_report(system_total_bytes=128 * GIB, mode="local"),
        parse_admission_policy({
            "schema": "media-generation.admission-policy", "schema_version": 1,
            "pool_headroom_bytes": {"system_ram": 8 * GIB},
        }),
    )
    service = GenerationService(tmp_path / "db", tmp_path / "output", adapter=adapter, admission_profile=profile)
    Image.new("RGB", (512 if change != "input" else 511, 512)).save(tmp_path / "input.png")
    reference = service.import_image(tmp_path.resolve(), "input.png")
    request = GenerationRequest(
        prompt="x" * (513 if change == "prompt" else 1),
        width=520 if change == "output" else 512,
        height=512,
        reference_ids=() if change == "count" else (reference.artifact_id,),
    )
    demand = replace(
        heavy_workload_demand(),
        system_ram_bytes=112 * 1024**3 - int(change == "demand"),
        accelerator_memory_bytes=0,
        context=DemandRequirement("known", 2048),
        offload=DemandRequirement("known", "partial" if change == "offload" else "none"),
        residency=DemandRequirement("known", "transient"),
    )
    if diagnostic is None:
        assert service.enqueue("metal-valid", request, workload_demand=demand).status == "queued"
        return
    error_type = UnsupportedCapabilityError if change == "output" else InputValidationError
    with pytest.raises(error_type, match=diagnostic):
        service.enqueue("metal-mismatch", request, workload_demand=demand)


@pytest.mark.parametrize("case", ["normal", "resource_pressure", "settled", "canceled"])
def test_service_owns_metal_publication_after_child_exit(tmp_path, monkeypatch, case) -> None:
    import base64
    from dataclasses import replace

    from PIL import Image

    from media_generation import engine, service as service_module
    from media_generation.admission import (
        DemandRequirement, build_admission_profile, parse_admission_policy,
    )
    from media_generation.domain import GenerationRequest
    from test_metal_engine import _DARWIN_RUNTIME, _recipe
    from test_resource_admission import GIB, inventory_report
    import test_t08_support as support

    image = tmp_path / "input.png"
    Image.new("RGB", (512, 512), "red").save(image)
    output_bytes = base64.b64encode(image.read_bytes())
    ready = tmp_path / "child-ready"
    stop = "resource_pressure" if case == "resource_pressure" else None
    settled = False
    fixture = tmp_path / "metal-fixture.py"
    fixture.write_text(
        f"#!{sys.executable}\n"
        "import base64,pathlib,signal,sys,time\n"
        "def finish(*args):\n"
        " path = pathlib.Path(sys.argv[sys.argv.index('-o') + 1])\n"
        f" path.write_bytes(base64.b64decode({output_bytes!r}))\n"
        " raise SystemExit(0)\n"
        "signal.signal(signal.SIGTERM, finish)\n"
        f"pathlib.Path({str(ready)!r}).touch()\n"
        + ("time.sleep(20)\n" if stop else "finish()\n"),
        encoding="utf-8",
    )
    monkeypatch.setattr(support, "CONFORMANCE_SOURCE", fixture)
    bundle = support.build_bundle(tmp_path, backend="metal", recipe_document=_recipe())
    monkeypatch.setattr(engine, "_capture_metal_runtime", lambda: dict(_DARWIN_RUNTIME))

    class FastAttempt:
        def __init__(self, authority_stop):
            self.authority_stop = authority_stop

        def start(self, *, expected_memory_bytes):
            assert expected_memory_bytes == 128 * 1024**3
            pass

        def close(self):
            nonlocal settled
            settled = True

        def stop_reason(self):
            return self.authority_stop() or (stop if ready.exists() else None)

    monkeypatch.setattr(service_module, "MetalAttempt", FastAttempt)
    profile = build_admission_profile(
        inventory_report(system_total_bytes=128 * GIB, mode="local"),
        parse_admission_policy({
            "schema": "media-generation.admission-policy", "schema_version": 1,
            "pool_headroom_bytes": {"system_ram": 8 * GIB},
        }),
    )
    demand = replace(
        support.heavy_workload_demand(), system_ram_bytes=112 * GIB, accelerator_memory_bytes=0,
        context=DemandRequirement("known", 2048), residency=DemandRequirement("known", "transient"),
    )
    root = tmp_path / "media"
    adapter = engine.StableDiffusionCppAdapter(
        candidate_path=bundle.declaration_path, output_directory=root,
        trusted_evidence_path=bundle.trusted_evidence_path,
    )
    service = service_module.GenerationService(tmp_path / "db", root, adapter=adapter, admission_profile=profile)
    reference = service.import_image(tmp_path.resolve(), "input.png")
    request = GenerationRequest(
        prompt="Recolor the reference", width=512, height=512, reference_ids=(reference.artifact_id,),
    )
    queued = service.enqueue("metal-service", request, workload_demand=demand, max_attempts=2)
    cancellation = []

    def checkpoint(name):
        if name == "before_publish" and case in {"settled", "canceled"}:
            assert settled, "backend monitoring must end at settlement"
            if case == "canceled":
                cancellation.append(service.cancel(queued.job_id)["outcome"])

    service_module.GenerationService(
        tmp_path / "db", root, adapter=adapter, publication_checkpoint=checkpoint,
    ).work()
    provenance = service.get_provenance(queued.job_id)
    attempt = provenance["attempts"][0]
    observed = service._store.get_backend_execution(queued.job_id, attempt["attempt_id"])["observed"]

    assert observed["exit_code"] == 0
    assert observed["stop_reason"] == stop
    assert attempt["termination_proven"] is True
    assert service._store.resource_snapshot()["state"] == "available"
    if stop:
        assert provenance["artifact"] is None
        assert provenance["status"] == "failed"
        assert service.get_job(queued.job_id).failure_message == stop
        assert service.get_job(queued.job_id).retry_eligible is False
    elif case == "canceled":
        assert cancellation == ["requested"]
        assert provenance["artifact"] is None
        assert provenance["status"] == "canceled"
    else:
        assert provenance["status"] == "succeeded"
        assert service.get_integrity(provenance["artifact"]["artifact_id"])["status"] == "ok"


def test_worker_refuses_mismatched_durable_reservation_before_spawning_child(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from media_generation import service as service_module
    from test_resource_admission import GIB

    service, queued, _ = _queued_metal(tmp_path, monkeypatch)
    original_claim = service._store.claim_next_execution

    def claim_with_mismatched_reservation(**kwargs):
        claim = original_claim(**kwargs)
        if claim is not None:
            with service._store._connection(transaction=True) as connection:
                connection.execute(
                    "UPDATE execution_admissions SET reserved_bytes_json = ? WHERE job_id = ?",
                    (json.dumps({"system_ram": 111 * GIB}), queued.job_id),
                )
        return claim

    monkeypatch.setattr(service._store, "claim_next_execution", claim_with_mismatched_reservation)
    attempts_started = []
    spawned_children = []

    class NoOpAttempt:
        def __init__(self, authority_stop):
            self.authority_stop = authority_stop

        def start(self, *, expected_memory_bytes):
            attempts_started.append(expected_memory_bytes)

        def close(self):
            pass

        def stop_reason(self):
            return self.authority_stop()

    def refuse_child_spawn(*args, **kwargs):
        spawned_children.append((args, kwargs))
        raise AssertionError("mismatched reservation must be rejected before child spawn")

    monkeypatch.setattr(service_module, "MetalAttempt", NoOpAttempt)
    monkeypatch.setattr(ProcessSupervisor, "_spawn_and_record_launch", refuse_child_spawn)

    response = service.work()

    provenance = service.get_provenance(queued.job_id)
    attempt = provenance["attempts"][0]
    assert response["status"] == "complete"
    assert attempts_started == []
    assert spawned_children == []
    assert provenance["status"] == "failed"
    assert provenance["artifact"] is None
    assert attempt["failure_class"] == "terminal"
    assert attempt["termination_proven"] is True


def test_worker_refuses_synthetic_admission_origin_before_resolution_or_spawn(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    service, queued, adapter = _queued_metal(
        tmp_path, monkeypatch, evidence_origin="synthetic_replay"
    )
    resolution_attempts = []
    spawned_children = []

    def refuse_resolution(plan: object) -> object:
        resolution_attempts.append(plan)
        raise AssertionError("synthetic admission evidence reached resolution")

    def refuse_child_spawn(*args: object, **kwargs: object) -> None:
        spawned_children.append((args, kwargs))
        raise AssertionError("synthetic admission evidence reached child spawn")

    monkeypatch.setattr(adapter, "resolve_execution", refuse_resolution)
    monkeypatch.setattr(
        ProcessSupervisor, "_spawn_and_record_launch", refuse_child_spawn
    )

    response = service.work()

    provenance = service.get_provenance(queued.job_id)
    attempt = provenance["attempts"][0]
    assert response["status"] == "complete"
    assert resolution_attempts == []
    assert spawned_children == []
    assert provenance["status"] == "failed"
    assert provenance["artifact"] is None
    assert attempt["failure_class"] == "terminal"
    assert attempt["termination_proven"] is True
    assert service._store.resource_snapshot()["state"] == "available"
