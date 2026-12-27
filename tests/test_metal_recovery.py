"""SQLite and publication contracts for verified Metal restart recovery."""

from __future__ import annotations

import json
import os
import sqlite3
import threading
from contextlib import contextmanager
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from media_generation import engine, publication as publication_module
from media_generation.admission import parse_workload_demand
from media_generation.adapters import trusted_containment_contract
from media_generation.errors import BackendEvidenceError, PublicationError
from media_generation.publication import PublicationManager
from media_generation.service import GenerationService, _canonical_json, _lease_deadline
from media_generation.store import SQLiteStore
from media_generation.web import WebSettings, create_app
from media_generation.web_auth import OwnerAuthenticator
from test_backend_evidence import _claim, _launch, _observed, _plan, _raw_connection, _request, _service
import test_scene_web_api as scene_web_api
from test_scene_web_api import _project_and_character
from test_engine_adapter import RUNTIME
from test_web_api import ORIGIN, PASSWORD, _login, _protected_qualification_paths
from test_t08_support import build_bundle, heavy_workload_demand


STAMP = "2026-12-01T19:00:00+00:00"
HOST = "1" * 64
PREVIOUS_BOOT = "2" * 64
CURRENT_BOOT = "3" * 64


@contextmanager
def _renumber_destination_device(monkeypatch: pytest.MonkeyPatch, root: Path):
    """Simulate a reboot that changes st_dev while preserving directory entries."""
    recorded_device = os.stat(root).st_dev
    current_device = recorded_device + 1
    native_stat = os.stat
    native_fstat = os.fstat

    def renumber(value: os.stat_result) -> os.stat_result:
        if value.st_dev != recorded_device:
            return value
        fields = list(value)
        fields[2] = current_device
        return os.stat_result(fields)

    def stat(path, *args, **kwargs):
        return renumber(native_stat(path, *args, **kwargs))

    def fstat(descriptor: int) -> os.stat_result:
        return renumber(native_fstat(descriptor))

    with monkeypatch.context() as scoped:
        scoped.setattr(publication_module.os, "stat", stat)
        scoped.setattr(publication_module.os, "fstat", fstat)
        scoped.setattr(
            publication_module, "sys", SimpleNamespace(platform="darwin"), raising=False,
        )
        yield recorded_device, current_device


@pytest.fixture
def claimed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(engine, "capture_runtime_fingerprint", lambda: dict(RUNTIME))
    service = _service(tmp_path, build_bundle(tmp_path))
    queued = service.enqueue("restart", _request(), workload_demand=heavy_workload_demand(),
                             max_attempts=2)
    return service, _claim(service, queued.job_id)


def _identity(claim) -> dict[str, object]:
    return {
        "job_id": claim.job_id,
        "attempt_id": claim.attempt_id,
        "owner_id": claim.owner_id,
        "claim_epoch": claim.claim_epoch,
    }


def _prepare(store, claim, **changes):
    arguments = {
        **_identity(claim),
        "fence_epoch": store.current_attempt(claim.job_id)["fence_epoch"],
        "host_sha256": HOST,
        "boot_session_sha256": CURRENT_BOOT,
        "timestamp": STAMP,
    }
    arguments.update(changes)
    return store.prepare_metal_restart_recovery(**arguments)


def test_current_schema_preserves_write_once_recovery_evidence(tmp_path: Path) -> None:
    path = tmp_path / "studio.sqlite3"
    SQLiteStore(path)
    with sqlite3.connect(path) as connection:
        assert connection.execute("PRAGMA user_version").fetchone() == (18,)
        columns = {row[1] for row in connection.execute("PRAGMA table_info(execution_attempts)")}
        assert "recovery_evidence_json" in columns
        connection.execute("PRAGMA user_version = 13")
    before = path.read_bytes()
    for read_only in (True, False):
        with pytest.raises(RuntimeError, match="expected 18"):
            SQLiteStore(path, read_only=read_only)
        assert path.read_bytes() == before


def test_claim_without_resolved_boot_remains_held(prepared_metal) -> None:
    service, claim, _ = prepared_metal
    store = service._store
    assert hasattr(store, "prepare_metal_restart_recovery")
    original_resource = store.resource_snapshot()
    original_attempt = store.current_attempt(claim.job_id)
    with store.resource_lock() as locked:
        assert locked
        assert _prepare(store, claim) is None
    assert store.resource_snapshot() == original_resource
    assert store.current_attempt(claim.job_id) == original_attempt


def _queued_metal(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    evidence_origin: str = "local_host",
):
    from dataclasses import replace

    from PIL import Image

    from media_generation.admission import (
        DemandRequirement, build_admission_profile, parse_admission_policy,
    )
    from media_generation.domain import GenerationRequest
    from media_generation.service import GenerationService
    from inventory_support import observation
    from test_darwin_platform import GPU, _profiler, _report
    from test_engine_adapter import _adapter
    from test_metal_engine import _DARWIN_RUNTIME, _recipe
    from test_resource_admission import GIB

    metal_root = tmp_path / "metal"
    metal_root.mkdir()
    bundle = build_bundle(metal_root, backend="metal", recipe_document=_recipe())
    output_root = metal_root / "output"
    adapter = _adapter(bundle, output_root)
    monkeypatch.setattr(engine, "_capture_metal_runtime", lambda: dict(_DARWIN_RUNTIME))
    gpu_name = _DARWIN_RUNTIME["gpu_name"]
    report = _report(metal_root, observation(_profiler({**GPU, "sppci_model": gpu_name, "_name": gpu_name})))
    if evidence_origin == "local_host":
        report["run"]["mode"] = "local"
    report["evidence_gate"]["evidence_origin"] = evidence_origin
    profile = build_admission_profile(
        report, parse_admission_policy({
            "schema": "media-generation.admission-policy",
            "schema_version": 1,
            "pool_headroom_bytes": {"system_ram": 8 * GIB},
        }),
    )
    demand = replace(
        heavy_workload_demand(),
        system_ram_bytes=112 * GIB,
        accelerator_memory_bytes=0,
        context=DemandRequirement("known", 2048),
        offload=DemandRequirement("known", "none"),
        residency=DemandRequirement("known", "transient"),
    )
    service = GenerationService(
        metal_root / "db", output_root, adapter=adapter, admission_profile=profile,
    )
    Image.new("RGB", (512, 512)).save(metal_root / "conditioning.png")
    reference = service.import_image(metal_root, "conditioning.png")
    request = GenerationRequest(
        "Recolor the reference", seed=7, width=512, height=512,
        reference_ids=(reference.artifact_id,),
    )
    queued = service.enqueue("metal-restart", request, workload_demand=demand, max_attempts=2)

    return service, queued, adapter


@pytest.fixture
def prepared_metal(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    from test_resource_admission import GIB

    service, queued, adapter = _queued_metal(tmp_path, monkeypatch)
    claim = _claim(service, queued.job_id)
    assert service._store.inspect_admission(claim.job_id).admission.reserved_bytes == {
        "system_ram": 112 * GIB,
    }
    prepared = service.adapter.resolve_execution(_plan(claim))
    try:
        yield service, claim, prepared
    finally:
        adapter.cleanup_execution(prepared)


def _record_launch(store, claim, prepared) -> None:
    store.insert_resolved_execution(
        **_identity(claim), record=dict(prepared.resolved_record), timestamp=STAMP,
    )
    store.mark_execution_launched(
        **_identity(claim), record=_launch(prepared), timestamp=STAMP,
    )


def test_metal_resolved_argv_cannot_substitute_the_diffusion_path(prepared_metal) -> None:
    service, claim, prepared = prepared_metal
    record = dict(prepared.resolved_record)
    argv = list(record["argv"])
    argv[argv.index("--diffusion-model") + 1] = "/unreviewed/other-model.safetensors"
    record["argv"] = argv
    with pytest.raises(BackendEvidenceError, match="selected Metal configuration"):
        service._store.insert_resolved_execution(
            **_identity(claim), record=record, timestamp=STAMP,
        )


def _stopped_observation(claim) -> dict[str, object]:
    return dict(
        _observed(claim.attempt_id),
        schema_version=3,
        stop_reason="resource_pressure",
        process_group_terminated=True,
    )


class PublicationInterrupted(BaseException):
    """Interrupt a publisher at a checkpoint and leave its journal in place."""


def _interrupted_stage(service, claim, checkpoint: str):
    from media_generation.adapters import DeterministicCpuAdapter
    from media_generation.domain import GenerationArtifact

    def interrupt(name: str) -> None:
        if name == checkpoint:
            raise PublicationInterrupted

    def artifact(info, path):
        return GenerationArtifact(
            artifact_id="art_" + "a" * 32, job_id=claim.job_id, attempt_id=claim.attempt_id,
            output_slot_id=claim.output_slot_id, path=str(path), media_type=info.media_type,
            image_format=info.image_format, width=info.width, height=info.height,
            file_size=info.file_size, sha256=info.sha256, created_at=STAMP,
        )

    publisher = PublicationManager(service._store, service.output_directory, interrupt)
    with pytest.raises(PublicationInterrupted):
        publisher.publish(
            lambda _, file: DeterministicCpuAdapter().generate(_plan(claim), file),
            artifact, artifact_id="art_" + "a" * 32, job_id=claim.job_id,
            attempt_id=claim.attempt_id, attempt_owner_id=claim.owner_id,
            claim_epoch=claim.claim_epoch,
        )
    return next(
        record for record in service._store.publications(str(service.output_directory))
        if record["attempt_id"] == claim.attempt_id
    )


def test_restart_quarantines_before_owned_cleanup_and_commits_evidence(prepared_metal) -> None:
    service, claim, prepared = prepared_metal
    store = service._store
    assert hasattr(store, "prepare_metal_restart_recovery")
    _record_launch(store, claim, prepared)
    journal = _interrupted_stage(service, claim, "stage_created")
    stage = service.output_directory / str(journal["stage_name"])
    unrelated = service.output_directory / "keep.png"
    unrelated.write_bytes(b"unrelated")
    original_execution = store.get_backend_execution(claim.job_id)
    with store.resource_lock() as locked:
        assert locked
        assert _prepare(store, claim, host_sha256="4" * 64) is None
        assert _prepare(store, claim, boot_session_sha256=PREVIOUS_BOOT) is None
        assert _prepare(store, claim, owner_id="stale") is None
        assert _prepare(store, claim, claim_epoch=claim.claim_epoch + 1) is None
        assert _prepare(store, claim, fence_epoch=claim.claim_epoch + 1) is None
        assert store.publication(journal["publication_id"])["state"] == "allocated"
        evidence = _prepare(store, claim)
        assert evidence is not None
        assert evidence["fence_epoch"] == claim.claim_epoch + 1
        assert store.resource_snapshot()["state"] == "quarantined"
        assert store.inspect_admission(claim.job_id).admission.decision == "quarantined"
        assert store.publication(journal["publication_id"])["state"] == "abandoned"
        assert stage.is_file()
        assert not store.release_metal_restart_recovery(evidence=evidence, cleanup={}, timestamp=STAMP)
        assert not store.release_metal_restart_recovery(
            evidence=evidence, cleanup={journal["publication_id"]: "absent"}, timestamp=STAMP,
        )

    restarted = SQLiteStore(store.database_path)
    publisher = PublicationManager(restarted, service.output_directory)
    with restarted.resource_lock() as locked:
        assert locked
        assert _prepare(restarted, claim, fence_epoch=claim.claim_epoch) is None
        assert _prepare(restarted, claim) == evidence
        cleanup = publisher.cleanup_metal_restart_recovery(evidence=evidence)
        assert cleanup == {journal["publication_id"]: "removed_owned_stage"}
        assert not stage.exists()
        assert unrelated.read_bytes() == b"unrelated"
        cleanup = publisher.cleanup_metal_restart_recovery(evidence=evidence)
        assert cleanup == {journal["publication_id"]: "absent"}
        assert restarted.release_metal_restart_recovery(
            evidence=evidence, cleanup=cleanup, timestamp=STAMP,
        )
        assert restarted.release_metal_restart_recovery(
            evidence=evidence, cleanup=cleanup, timestamp=STAMP,
        )
    assert restarted.get_backend_execution(claim.job_id) == original_execution
    assert restarted.resource_snapshot()["state"] == "available"
    assert restarted.inspect_admission(claim.job_id).admission.decision == "released"
    provenance = restarted.get_provenance(claim.job_id)
    assert provenance["status"] == "ambiguous"
    assert provenance["execution"]["retry_eligible"] is False
    recovered = provenance["attempt"]["recovery_evidence"]
    assert recovered["schema_version"] == 1
    assert recovered["prior_boot_session_sha256"] == PREVIOUS_BOOT
    assert recovered["boot_session_sha256"] == CURRENT_BOOT
    assert recovered["released_at"] == STAMP
    assert provenance["attempts"] == [provenance["attempt"]]
    controls = restarted.web_job_controls(claim.job_id, targeted=True)
    assert controls["execution_status"] == "ambiguous"
    assert controls["attempt_id"] == claim.attempt_id
    assert controls["resource_state"] == "available"
    assert controls["settled"] is False
    reopened = SQLiteStore(restarted.database_path, read_only=True)
    assert reopened.get_provenance(claim.job_id)["attempt"]["recovery_evidence"] == recovered
    assert not restarted.retry_execution(claim.job_id, STAMP)
    with _raw_connection(restarted.database_path) as connection:
        with pytest.raises(sqlite3.IntegrityError):
            connection.execute("UPDATE execution_attempts SET recovery_evidence_json = NULL")
        with pytest.raises(sqlite3.IntegrityError):
            connection.execute("UPDATE execution_attempts SET recovery_evidence_json = '{}'")
        columns = ", ".join(
            row[1] for row in connection.execute("PRAGMA table_info(execution_attempts)")
            if row[1] != "recovery_evidence_json"
        )
        with pytest.raises(sqlite3.IntegrityError):
            connection.execute(
                f"INSERT OR REPLACE INTO execution_attempts ({columns}) "
                f"SELECT {columns} FROM execution_attempts"
            )


def test_restart_evidence_is_readable_through_project_receipt_endpoint(
    prepared_metal, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    source_service, source_claim, _ = prepared_metal
    profile = source_service._admission_profile
    admission = source_service._store.inspect_admission(source_claim.job_id).admission
    demand = parse_workload_demand(admission.demand)
    assert profile is not None and demand is not None

    root = tmp_path / "receipt-app"
    application = root / "application"
    application.mkdir(parents=True, mode=0o700)
    database = application / "studio.sqlite3"
    initialized = SQLiteStore(database)
    os.chmod(database, 0o600)
    OwnerAuthenticator(initialized).set_password(PASSWORD)
    assets = root / "assets"
    assets.mkdir(mode=0o700)
    (assets / "index.html").write_text("<!doctype html><title>Receipt fixture</title>")
    app = create_app(
        WebSettings(
            database_path=database,
            media_directory=root / "media",
            staging_directory=root / "staging",
            protected_qualification_paths=_protected_qualification_paths(root / "qualification"),
            public_origin=ORIGIN,
            assets_directory=assets,
        ),
        adapter=source_service.adapter,
        admission_profile=profile,
        workload_demand=demand,
    )

    worker_entered = threading.Event()
    release_worker = threading.Event()

    def conditioning_png() -> bytes:
        image = BytesIO()
        Image.new("RGB", (512, 512), color=(24, 48, 72)).save(image, format="PNG")
        return image.getvalue()

    monkeypatch.setattr(scene_web_api, "_png_bytes", conditioning_png)

    def park_web_worker(service, *, workload_demand, claim_control):
        del service, workload_demand, claim_control
        worker_entered.set()
        release_worker.wait(timeout=10)
        return {"status": "waiting", "processed": 0}

    monkeypatch.setattr(GenerationService, "work_web_queue", park_web_worker)
    prepared = None
    try:
        with TestClient(app, base_url=ORIGIN) as client:
            csrf = _login(client)
            project, character = _project_and_character(client, csrf)
            project_id = project["project_id"]
            scene_response = client.post(
                f"/api/projects/{project_id}/scenes",
                headers={
                    "Origin": ORIGIN,
                    "X-CSRF-Token": csrf,
                    "Idempotency-Key": str(uuid4()),
                },
                json={
                    "character_id": character["character"]["character_id"],
                    "character_revision_id": character["revision"]["revision_id"],
                    "activity": "walking beside a quiet river",
                },
            )
            assert scene_response.status_code == 201, scene_response.text
            scene = scene_response.json()
            operation_key = str(uuid4())
            accepted = client.post(
                f"/api/projects/{project_id}/scenes/{scene['scene']['scene_id']}/generations",
                headers={
                    "Origin": ORIGIN,
                    "X-CSRF-Token": csrf,
                    "Idempotency-Key": operation_key,
                },
                json={
                    "scene_revision_id": scene["revision"]["revision_id"],
                    "preview_digest": scene["preview_digest"],
                    "prompt_override": "manual restart receipt test",
                    "seed": 7,
                    "width": 512,
                    "height": 512,
                },
            )
            assert accepted.status_code == 202, accepted.text
            assert worker_entered.wait(timeout=3)
            service = client.app.state.service
            store = service._store
            _, configuration_json, _, privacy_json = service._current_privacy_snapshot()
            containment = trusted_containment_contract(service.adapter)
            claim = store.claim_next_execution(
                attempt_id=f"att-receipt-{uuid4()}",
                owner_id=f"owner-receipt-{uuid4()}",
                adapter_id=service.adapter.adapter_id,
                adapter_configuration_json=configuration_json,
                privacy_compliance_json=privacy_json,
                resolved_output_directory=str(service.output_directory),
                process_contained=containment is not None,
                containment_contract=containment,
                timestamp=STAMP,
                lease_expires_at=_lease_deadline(service._lease),
                job_id=accepted.json()["job_id"],
                allow_not_required=False,
                web_selection=True,
                selected_profile_fingerprint=profile.fingerprint,
                selected_workload_demand_json=_canonical_json(demand.to_dict()),
            )
            assert claim is not None
            prepared = service.adapter.resolve_execution(_plan(claim))
            _record_launch(store, claim, prepared)
            with store.resource_lock() as locked:
                assert locked
                evidence = _prepare(store, claim)
                assert evidence is not None
                cleanup = PublicationManager(store, service.output_directory).cleanup_metal_restart_recovery(
                    evidence=evidence
                )
                assert store.release_metal_restart_recovery(
                    evidence=evidence, cleanup=cleanup, timestamp=STAMP,
                )
            stored_recovery = store.get_provenance(claim.job_id)["attempt"]["recovery_evidence"]
            assert stored_recovery["attempt_id"] == claim.attempt_id
            assert stored_recovery["released_at"] == STAMP

            release_worker.set()
            receipt = client.get(
                f"/api/projects/{project_id}/generation-operations/{operation_key}"
            )
            assert receipt.status_code == 200, receipt.text
            payload = receipt.json()
            assert payload["execution_status"] == "ambiguous"
            assert payload["settled"] is False
            attempt = payload["execution_provenance"]["attempts"][-1]
            assert attempt["attempt_id"] == claim.attempt_id
            assert "recovery_evidence" not in attempt
    finally:
        release_worker.set()
        if prepared is not None:
            source_service.adapter.cleanup_execution(prepared)


def test_restart_preserves_a_terminal_quarantined_attempt(prepared_metal) -> None:
    service, claim, prepared = prepared_metal
    store = service._store
    assert hasattr(store, "prepare_metal_restart_recovery")
    _record_launch(store, claim, prepared)
    assert store.fail_execution(
        claim.job_id, claim.attempt_id, "original failure", STAMP,
        attempt_owner_id=claim.owner_id, claim_epoch=claim.claim_epoch,
        failure_class="ambiguous", termination_proven=False,
    )
    original = store.current_attempt(claim.job_id)
    with store.resource_lock() as locked:
        assert locked
        evidence = _prepare(store, claim)
        assert evidence is not None
        assert store.current_attempt(claim.job_id) == original
        mismatched = dict(evidence, boot_session_sha256="4" * 64)
        assert not store.release_metal_restart_recovery(
            evidence=mismatched, cleanup={}, timestamp=STAMP,
        )
        assert store.release_metal_restart_recovery(
            evidence=evidence, cleanup={}, timestamp=STAMP,
        )
    attempt = store.current_attempt(claim.job_id)
    assert json.loads(attempt.pop("recovery_evidence_json"))["released_at"] == STAMP
    assert original.pop("recovery_evidence_json") is None
    assert attempt == original


def test_stopped_observation_prevents_ready_replay_and_retry(prepared_metal) -> None:
    service, claim, prepared = prepared_metal
    store = service._store
    _record_launch(store, claim, prepared)
    journal = _interrupted_stage(service, claim, "ready_committed")
    store.mark_execution_observed(
        **_identity(claim), record=_stopped_observation(claim), timestamp=STAMP,
    )
    assert store.attempt_termination_proven(claim.job_id, claim.attempt_id)
    assert not store.publication_authority_current(journal["publication_id"])
    artifact = PublicationManager._artifact(journal)
    with pytest.raises(BackendEvidenceError, match="stopped"):
        store.complete_execution(
            artifact, STAMP, publication_id=journal["publication_id"],
            attempt_owner_id=claim.owner_id, claim_epoch=claim.claim_epoch,
        )
    report = PublicationManager(store, service.output_directory).reconcile()
    assert store.publication(journal["publication_id"])["state"] == "abandoned"
    assert not Path(artifact.path).exists()
    provenance = store.get_provenance(claim.job_id)
    assert provenance["status"] == "failed"
    assert provenance["execution"]["retry_eligible"] is False
    assert store.resource_snapshot()["state"] == "available"


def test_metal_observation_version_must_match_resolved_version(prepared_metal) -> None:
    service, claim, prepared = prepared_metal
    store = service._store
    _record_launch(store, claim, prepared)
    legacy = _observed(claim.attempt_id)
    with pytest.raises(BackendEvidenceError, match="observation version"):
        store.mark_execution_observed(**_identity(claim), record=legacy, timestamp=STAMP)
    assert store.get_backend_execution(claim.job_id)["state"] == "launched"
    store.mark_execution_observed(
        **_identity(claim), record=_stopped_observation(claim), timestamp=STAMP,
    )
    with _raw_connection(store.database_path) as connection:
        connection.execute("DROP TRIGGER backend_executions_stage_transition")
        connection.execute("UPDATE backend_executions SET observed_json = ?", (json.dumps(legacy),))
    with pytest.raises(BackendEvidenceError, match="observation version"):
        store.get_backend_execution(claim.job_id)
    with pytest.raises(BackendEvidenceError, match="observation version"):
        store.attempt_termination_proven(claim.job_id, claim.attempt_id)


def test_legacy_observation_rejects_metal_version(claimed) -> None:
    service, claim = claimed
    store = service._store
    prepared = service.adapter.resolve_execution(_plan(claim))
    try:
        _record_launch(store, claim, prepared)
        with store.resource_lock() as locked:
            assert locked
            assert _prepare(store, claim) is None
        with pytest.raises(BackendEvidenceError, match="observation version"):
            store.mark_execution_observed(
                **_identity(claim), record=_stopped_observation(claim), timestamp=STAMP,
            )
        assert store.get_backend_execution(claim.job_id)["state"] == "launched"
    finally:
        service.adapter.cleanup_execution(prepared)


def test_stopped_attempt_cannot_mark_an_allocated_publication_ready(prepared_metal) -> None:
    service, claim, prepared = prepared_metal
    store = service._store
    _record_launch(store, claim, prepared)
    journal = _interrupted_stage(service, claim, "stage_created")
    store.mark_execution_observed(
        **_identity(claim), record=_stopped_observation(claim), timestamp=STAMP,
    )
    with pytest.raises(BackendEvidenceError, match="stopped"):
        store.mark_publication_ready(journal["publication_id"], "unexpected.png", "{}")
    assert store.publication(journal["publication_id"])["state"] == "allocated"


def test_restart_leaves_valid_ready_journal_for_ordinary_recovery(prepared_metal) -> None:
    service, claim, prepared = prepared_metal
    store = service._store
    _record_launch(store, claim, prepared)
    journal = _interrupted_stage(service, claim, "ready_committed")
    observation = dict(_stopped_observation(claim), stop_reason=None)
    store.mark_execution_observed(**_identity(claim), record=observation, timestamp=STAMP)
    with store.resource_lock() as locked:
        assert locked
        assert _prepare(store, claim) is None
        assert store.publication(journal["publication_id"])["state"] == "ready"
        wrong_root = service.output_directory.parent
        with pytest.raises(PublicationError, match="different destination"):
            PublicationManager(store, wrong_root).reconcile_metal_ready(journal["publication_id"])
        assert not (wrong_root / ".artifact-publication.lock").exists()
        PublicationManager(store, service.output_directory).reconcile_metal_ready(journal["publication_id"])
    provenance = store.get_provenance(claim.job_id)
    assert provenance["status"] == "succeeded"
    assert "recovery_evidence" not in provenance["attempt"]
    assert store.resource_snapshot()["state"] == "available"


def test_public_restart_recovery_replays_eligible_ready_publication(
    prepared_metal, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from media_generation import service as service_module

    service, claim, prepared = prepared_metal
    store = service._store
    _record_launch(store, claim, prepared)
    journal = _interrupted_stage(service, claim, "ready_committed")
    observation = dict(_stopped_observation(claim), stop_reason=None)
    store.mark_execution_observed(**_identity(claim), record=observation, timestamp=STAMP)
    monkeypatch.setattr(service_module, "boot_identity", lambda: (HOST, CURRENT_BOOT))

    historical_identity = {
        key: journal[key]
        for key in ("root_dev", "root_ino", "root_token", "stage_dev", "stage_ino")
    }
    with _renumber_destination_device(monkeypatch, service.output_directory) as (
        recorded_device, current_device,
    ):
        assert recorded_device == journal["root_dev"]
        assert current_device != recorded_device
        response = service.recover(after_host_restart=True)

    provenance = store.get_provenance(claim.job_id)
    assert response["status"] == "recovered"
    assert provenance["status"] == "succeeded"
    assert provenance["artifact"]["artifact_id"] == journal["artifact_id"]
    assert Path(provenance["artifact"]["path"]).is_file()
    assert store.resource_snapshot()["state"] == "available"
    assert "recovery_evidence" not in provenance["attempt"]
    replayed = store.publication(journal["publication_id"])
    assert {key: replayed[key] for key in historical_identity} == historical_identity


def test_public_restart_recovery_cleans_owned_stage_after_device_renumbering(
    prepared_metal, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from media_generation import service as service_module

    service, claim, prepared = prepared_metal
    store = service._store
    _record_launch(store, claim, prepared)
    journal = _interrupted_stage(service, claim, "stage_created")
    stage = service.output_directory / str(journal["stage_name"])
    historical_identity = {
        key: journal[key]
        for key in ("root_dev", "root_ino", "root_token", "stage_dev", "stage_ino")
    }
    monkeypatch.setattr(service_module, "boot_identity", lambda: (HOST, CURRENT_BOOT))

    with _renumber_destination_device(monkeypatch, service.output_directory) as (
        recorded_device, current_device,
    ):
        assert recorded_device == journal["root_dev"]
        assert current_device != recorded_device
        response = service.recover(after_host_restart=True)

    provenance = store.get_provenance(claim.job_id)
    assert response["status"] == "recovered"
    assert provenance["status"] == "ambiguous"
    assert provenance["execution"]["retry_eligible"] is False
    assert "recovery_evidence" in provenance["attempt"]
    assert store.resource_snapshot()["state"] == "available"
    assert not stage.exists()
    recovered = store.publication(journal["publication_id"])
    assert {key: recovered[key] for key in historical_identity} == historical_identity


def test_canceled_restart_keeps_fence_and_preserves_final_link(prepared_metal) -> None:
    service, claim, prepared = prepared_metal
    store = service._store
    _record_launch(store, claim, prepared)
    journal = _interrupted_stage(service, claim, "file_published")
    final = service.output_directory / journal["final_name"]
    original_bytes = final.read_bytes()
    assert store.cancel_execution(claim.job_id, STAMP) == "requested"
    with store.resource_lock() as locked:
        assert locked
        evidence = _prepare(store, claim)
        assert evidence is not None
        assert evidence["fence_epoch"] == claim.claim_epoch + 1
        cleanup = PublicationManager(store, service.output_directory).cleanup_metal_restart_recovery(evidence)
        assert cleanup == {journal["publication_id"]: "removed_owned_stage"}
        assert store.release_metal_restart_recovery(evidence=evidence, cleanup=cleanup, timestamp=STAMP)
    assert final.read_bytes() == original_bytes
    provenance = store.get_provenance(claim.job_id)
    assert provenance["artifact"] is None
    assert provenance["status"] == "canceled"
    assert provenance["attempt"]["status"] == "canceled"
    assert provenance["execution"]["fence_epoch"] == claim.claim_epoch + 1
    assert store.cancel_execution(claim.job_id, STAMP) == "acknowledged"


def test_restart_preserves_uncertain_stage_and_keeps_resource_quarantined(prepared_metal) -> None:
    service, claim, prepared = prepared_metal
    store = service._store
    _record_launch(store, claim, prepared)
    journal = _interrupted_stage(service, claim, "stage_created")
    stage = service.output_directory / journal["stage_name"]
    stage.unlink()
    stage.write_bytes(b"unowned")
    with pytest.raises(RuntimeError, match="held resource lock"):
        _prepare(store, claim)
    with store.resource_lock() as locked:
        assert locked
        evidence = _prepare(store, claim)
        assert evidence is not None
        with pytest.raises(PublicationError, match="different destination"):
            PublicationManager(store, service.output_directory.parent).cleanup_metal_restart_recovery(evidence)
        cleanup = PublicationManager(store, service.output_directory).cleanup_metal_restart_recovery(evidence)
        assert "ownership_uncertain" in cleanup[journal["publication_id"]]
        assert not store.release_metal_restart_recovery(evidence=evidence, cleanup=cleanup, timestamp=STAMP)
    assert stage.read_bytes() == b"unowned"
    assert store.resource_snapshot()["state"] == "quarantined"
    assert "recovery_evidence" not in store.get_provenance(claim.job_id)["attempt"]


def test_release_failure_rolls_back_recovery_evidence(prepared_metal) -> None:
    service, claim, prepared = prepared_metal
    store = service._store
    _record_launch(store, claim, prepared)
    with store.resource_lock() as locked:
        assert locked
        evidence = _prepare(store, claim)
        assert evidence is not None
        with _raw_connection(store.database_path) as connection:
            connection.execute(
                """CREATE TRIGGER test_reject_release BEFORE UPDATE OF decision ON execution_admissions
                   WHEN NEW.decision = 'released' BEGIN SELECT RAISE(ABORT, 'blocked release'); END"""
            )
            with pytest.raises(sqlite3.IntegrityError, match="invalid restart recovery evidence"):
                connection.execute("UPDATE execution_attempts SET recovery_evidence_json = 'not json'")
        with pytest.raises(sqlite3.IntegrityError, match="blocked release"):
            store.release_metal_restart_recovery(evidence=evidence, cleanup={}, timestamp=STAMP)
    assert store.current_attempt(claim.job_id)["recovery_evidence_json"] is None
    assert store.resource_snapshot()["state"] == "quarantined"
    assert store.inspect_admission(claim.job_id).admission.decision == "quarantined"


def test_rocm_claim_rejects_resolved_metal_record(claimed, prepared_metal) -> None:
    service, claim = claimed
    _, _, prepared = prepared_metal
    resolved = dict(prepared.resolved_record, attempt_id=claim.attempt_id)
    with pytest.raises(BackendEvidenceError, match="selected Metal"):
        service._store.insert_resolved_execution(**_identity(claim), record=resolved, timestamp=STAMP)
    assert service._store.get_backend_execution(claim.job_id) is None


@pytest.mark.parametrize("field", ["candidate_id", "backend_flags", "executable"])
def test_resolved_metal_record_must_match_admitted_selection(prepared_metal, field) -> None:
    service, claim, prepared = prepared_metal
    record = dict(prepared.resolved_record)
    argv = list(record["argv"])
    if field == "candidate_id":
        record["candidate_id"] = "sha256:" + "f" * 64
    elif field == "backend_flags":
        argv[argv.index("--verbose")] = "-v"
    else:
        argv[0] = str(Path(argv[0]).with_name("other-sd-cli"))
    record["argv"] = argv
    with pytest.raises(BackendEvidenceError, match="selected Metal"):
        service._store.insert_resolved_execution(**_identity(claim), record=record, timestamp=STAMP)
    assert service._store.get_backend_execution(claim.job_id) is None


def test_metal_launch_must_match_persisted_argv(prepared_metal) -> None:
    service, claim, prepared = prepared_metal
    store = service._store
    store.insert_resolved_execution(**_identity(claim), record=dict(prepared.resolved_record), timestamp=STAMP)
    launch = _launch(prepared)
    argv = list(launch["argv"])
    argv[argv.index("-r") + 1] = "/wrong-reference.png"
    launch["argv"] = argv
    with pytest.raises(BackendEvidenceError, match="launch argv"):
        store.mark_execution_launched(**_identity(claim), record=launch, timestamp=STAMP)
    assert store.get_backend_execution(claim.job_id)["state"] == "resolved"


def test_metal_record_read_rechecks_the_selected_candidate(prepared_metal) -> None:
    from media_generation.backend_provenance import digest

    service, claim, prepared = prepared_metal
    store = service._store
    _record_launch(store, claim, prepared)
    substituted = dict(prepared.resolved_record, candidate_id="sha256:" + "f" * 64)
    with _raw_connection(store.database_path) as connection:
        connection.execute("DROP TRIGGER backend_executions_stage_transition")
        connection.execute(
            "UPDATE backend_executions SET resolved_json = ?, resolved_digest = ?, candidate_id = ?",
            (json.dumps(substituted), digest(substituted), substituted["candidate_id"]),
        )
    with pytest.raises(BackendEvidenceError, match="selected Metal"):
        store.get_backend_execution(claim.job_id)


def test_standalone_reconcile_never_retries_interrupted_metal(prepared_metal) -> None:
    service, claim, prepared = prepared_metal
    store = service._store
    _record_launch(store, claim, prepared)
    journal = _interrupted_stage(service, claim, "stage_created")
    observed = dict(_stopped_observation(claim), stop_reason=None)
    store.mark_execution_observed(**_identity(claim), record=observed, timestamp=STAMP)
    assert store.attempt_termination_proven(claim.job_id, claim.attempt_id)

    PublicationManager(store, service.output_directory).reconcile()

    assert store.publication(journal["publication_id"])["state"] == "abandoned"
    provenance = store.get_provenance(claim.job_id)
    assert provenance["status"] == "failed"
    assert provenance["attempt"]["failure_class"] == "terminal"
    assert provenance["execution"]["retry_eligible"] is False
    assert store.resource_snapshot()["state"] == "available"
