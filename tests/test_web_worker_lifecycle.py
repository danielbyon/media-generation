from __future__ import annotations

from threading import Event, Thread
from types import SimpleNamespace
from datetime import datetime, timezone
import os
import time

import pytest
from fastapi.testclient import TestClient
import media_generation.web as web
from media_generation.admission import (
    build_admission_profile,
    parse_admission_policy,
    parse_workload_demand,
)
from media_generation.adapters import DeterministicCpuAdapter
from media_generation.domain import GenerationRequest
from media_generation.errors import InputValidationError
from media_generation.privacy import (
    PRIVACY_PROFILE_SCHEMA_VERSION,
    PrivacyCompliancePolicy,
    PrivacyProfile,
)
from media_generation.inference_service import InferenceService
from media_generation.service import ExecutionClaimControl, GenerationService
from media_generation.store import InferenceExecutionClaim, SQLiteStore
from media_generation.web_auth import OwnerAuthenticator
from test_resource_admission import GIB, inventory_report, workload_demand
from test_web_api import ORIGIN, PASSWORD, _client, _protected_qualification_paths


def _admission_profile(headroom_bytes: int):
    return build_admission_profile(
        inventory_report(system_total_bytes=64 * GIB),
        parse_admission_policy(
            {
                "schema": "media-generation.admission-policy",
                "schema_version": 1,
                "pool_headroom_bytes": {"system_ram": headroom_bytes},
            }
        ),
    )


def _demand():
    return parse_workload_demand(workload_demand())


def _queue_generation(service: GenerationService, key: str):
    return service.enqueue(
        key,
        GenerationRequest("A small test image", seed=1, width=8, height=8),
        workload_demand=_demand(),
    )


def _inference_claim() -> InferenceExecutionClaim:
    return InferenceExecutionClaim(
        job_id="inference-job-1",
        attempt_id="inference-attempt-1",
        attempt_number=1,
        owner_id="inference-owner-1",
        claim_epoch=1,
        max_attempts=1,
        request_json="{}",
        deadline_at="2026-12-12T00:00:00Z",
        adapter_id="llama.cpp",
        adapter_configuration_json="{}",
        resolved_working_directory="/tmp/inference-work",
        process_contained=True,
        containment_contract="process-contained/v1",
        lease_expires_at="2026-12-12T00:01:00Z",
    )


def _client_with_inference_service(tmp_path) -> TestClient:
    application_directory = tmp_path / "application"
    application_directory.mkdir(mode=0o700)
    os.chmod(application_directory, 0o700)
    database = application_directory / "studio.sqlite3"
    store = SQLiteStore(database)
    os.chmod(database, 0o600)
    OwnerAuthenticator(store).set_password(PASSWORD)
    assets = tmp_path / "assets"
    assets.mkdir()
    (assets / "index.html").write_text("<!doctype html><title>Studio</title>")
    staging = tmp_path / "staging"
    staging.mkdir(mode=0o700)
    inference_service = InferenceService(
        database_path=database,
        output_directory=staging,
    )
    app = web.create_app(
        web.WebSettings(
            database_path=database,
            media_directory=tmp_path / "media",
            staging_directory=staging,
            protected_qualification_paths=_protected_qualification_paths(
                tmp_path / "qualification"
            ),
            public_origin=ORIGIN,
            assets_directory=assets,
        ),
        adapter=DeterministicCpuAdapter(),
        inference_service=inference_service,
    )
    return TestClient(app, base_url=ORIGIN)


def test_recovery_routes_one_service_from_durable_workload_identity() -> None:
    for workload_kind in ("generation", "inference"):
        calls: list[tuple[str, dict[str, object]]] = []

        class Store:
            def resource_snapshot(self):
                return {
                    "state": "claimed",
                    "job_id": "job-1",
                    "attempt_id": "attempt-1",
                }

            def claimed_workload_kind(self, resource):
                assert resource["job_id"] == "job-1"
                return workload_kind

        class Generation:
            def recover(self, **options):
                calls.append(("generation", options))
                return {"status": "complete"}

        class Inference:
            def recover(self, **options):
                calls.append(("inference", options))
                return {"status": "recovered"}

        result = web._recover_shared_execution_resource(
            Store(), Generation(), Inference()
        )

        expected_options = (
            {"after_host_restart": False, "expected_workload_kind": "generation"}
            if workload_kind == "generation"
            else {"expected_workload_kind": "inference"}
        )
        expected_status = "complete" if workload_kind == "generation" else "recovered"
        assert result == {"status": expected_status, "workload_kind": workload_kind}
        assert calls == [(workload_kind, expected_options)]


def test_inference_owned_recovery_reconciles_incomplete_publication_before_ready(
    tmp_path, monkeypatch
) -> None:
    monkeypatch.setattr(web, "WEB_WORKER_RESCAN_SECONDS", 10)
    resource = {
        "state": "claimed",
        "job_id": "inference-job-1",
        "attempt_id": "inference-attempt-1",
    }
    monkeypatch.setattr(SQLiteStore, "resource_snapshot", lambda _self: resource)
    monkeypatch.setattr(
        SQLiteStore,
        "claimed_workload_kind",
        lambda _self, _resource: "inference",
    )
    recovery_calls: list[str] = []

    def recover(_service, *, expected_workload_kind: str):
        recovery_calls.append(expected_workload_kind)
        return {"status": "recovered", "workload_kind": expected_workload_kind}

    monkeypatch.setattr(InferenceService, "recover", recover)
    monkeypatch.setattr(
        GenerationService,
        "recover",
        lambda *_args, **_kwargs: pytest.fail(
            "generation recovery must not inspect an inference-owned attempt"
        ),
    )
    client = _client_with_inference_service(tmp_path)
    publication_reconciliations: list[object] = []

    def incomplete_publication_reconciliation():
        publication_reconciliations.append(True)
        return {"status": "incomplete", "pending_publications": 1}

    monkeypatch.setattr(
        client.app.state.service._publication,
        "reconcile",
        incomplete_publication_reconciliation,
    )

    with client:
        deadline = time.monotonic() + 2
        snapshot = {}
        while time.monotonic() < deadline:
            snapshot = dict(client.app.state.reconciliation)
            if snapshot.get("reason_code") == "reconciliation_incomplete":
                break
            time.sleep(0.005)

        assert recovery_calls == ["inference"]
        assert publication_reconciliations == [True]
        assert snapshot.get("status") == "attention_required"
        assert snapshot.get("imports_blocked") is True
        assert snapshot.get("reason_code") == "reconciliation_incomplete"
        assert client.app.state.service._project_reference_imports_blocked.is_set()


def test_generation_recovery_refuses_an_inference_owned_shared_attempt(
    tmp_path, monkeypatch
) -> None:
    service = GenerationService(
        tmp_path / "studio.sqlite3",
        tmp_path / "media",
        DeterministicCpuAdapter(),
    )
    resource = {
        "state": "claimed",
        "job_id": "inference-job-1",
        "attempt_id": "inference-attempt-1",
    }
    monkeypatch.setattr(service._store, "resource_snapshot", lambda: resource)
    monkeypatch.setattr(
        service._store,
        "claimed_workload_kind",
        lambda current: "inference" if current is resource else None,
    )
    monkeypatch.setattr(
        service,
        "_recover_attempt",
        lambda *_args: pytest.fail("generation recovery must not touch an inference attempt"),
    )

    result = service.recover(expected_workload_kind="generation")

    assert result == {
        "status": "resource_identity_changed",
        "resource_state": "claimed",
    }


def test_shutdown_claim_gate_tracks_an_inference_claim_created_during_stop() -> None:
    control = ExecutionClaimControl()
    entered_claim = Event()
    release_claim = Event()
    claim = _inference_claim()
    returned: list[object] = []
    shutdown: list[tuple[bool, object | None]] = []

    def claim_factory():
        entered_claim.set()
        assert release_claim.wait(timeout=2)
        return claim

    worker = Thread(target=lambda: returned.append(control.claim(claim_factory)))
    worker.start()
    assert entered_claim.wait(timeout=1)
    stopper = Thread(target=lambda: shutdown.append(control.stop_claims(timeout=1)))
    stopper.start()
    deadline = time.monotonic() + 1
    while not control.is_stopping and time.monotonic() < deadline:
        time.sleep(0.001)
    assert control.is_stopping
    release_claim.set()
    worker.join(timeout=2)
    stopper.join(timeout=2)

    assert not worker.is_alive()
    assert not stopper.is_alive()
    assert returned == [claim]
    assert shutdown == [(True, claim)]
    assert control.has_unsettled_claim
    assert control.stop_claims(timeout=1) == (True, claim)


def test_shutdown_observes_claim_that_was_already_inside_atomic_claim() -> None:
    control = ExecutionClaimControl()
    entered_claim = Event()
    release_claim = Event()
    claim = SimpleNamespace(job_id="job-1", attempt_id="attempt-1")
    returned: list[object] = []
    shutdown: list[tuple[bool, object | None]] = []

    def claim_factory():
        entered_claim.set()
        assert release_claim.wait(timeout=2)
        return claim

    worker = Thread(target=lambda: returned.append(control.claim(claim_factory)))
    worker.start()
    assert entered_claim.wait(timeout=1)

    stopper = Thread(target=lambda: shutdown.append(control.stop_claims(timeout=1)))
    stopper.start()
    release_claim.set()
    worker.join(timeout=2)
    stopper.join(timeout=2)

    assert not worker.is_alive()
    assert not stopper.is_alive()
    assert returned == [claim]
    assert shutdown == [(True, claim)]
    assert control.is_stopping
    assert control.has_unsettled_claim
    assert control.claim(lambda: claim) is None


def test_shutdown_claim_observation_timeout_does_not_cancel_claim_owner() -> None:
    control = ExecutionClaimControl()
    entered_claim = Event()
    release_claim = Event()
    claim = SimpleNamespace(job_id="job-2", attempt_id="attempt-2")
    returned: list[object] = []

    def claim_factory():
        entered_claim.set()
        assert release_claim.wait(timeout=2)
        return claim

    worker = Thread(target=lambda: returned.append(control.claim(claim_factory)))
    worker.start()
    assert entered_claim.wait(timeout=1)

    settled, active = control.stop_claims(timeout=0.01)
    assert settled is False
    assert active is None
    assert control.has_unsettled_claim

    release_claim.set()
    worker.join(timeout=2)
    assert not worker.is_alive()
    assert returned == [claim]
    assert control.stop_claims(timeout=1) == (True, claim)


def test_attempt_specific_cancellation_refuses_a_different_claim(tmp_path) -> None:
    adapter = DeterministicCpuAdapter()
    started = Event()
    release = Event()
    generate = adapter.generate

    def blocked_generate(plan, destination):
        started.set()
        assert release.wait(timeout=3)
        return generate(plan, destination)

    adapter.generate = blocked_generate
    service = GenerationService(tmp_path / "studio.sqlite3", tmp_path / "media", adapter)
    submission = service.enqueue(
        "shutdown-claim",
        GenerationRequest("A small test image", seed=1, width=8, height=8),
    )
    worker = Thread(target=service.work)
    worker.start()
    assert started.wait(timeout=2)
    attempt = service._store.current_attempt(submission.job_id)
    assert attempt is not None
    timestamp = datetime.now(timezone.utc).isoformat()

    stale = service._store.cancel_execution(
        submission.job_id,
        timestamp,
        expected_attempt_id=attempt["attempt_id"],
        expected_owner_id=attempt["owner_id"],
        expected_claim_epoch=int(attempt["claim_epoch"]) + 1,
    )
    assert stale == "claim_mismatch"
    assert service._store.resource_snapshot()["state"] == "claimed"

    try:
        outcome = service._store.cancel_execution(
            submission.job_id,
            datetime.now(timezone.utc).isoformat(),
            expected_attempt_id=attempt["attempt_id"],
            expected_owner_id=attempt["owner_id"],
            expected_claim_epoch=int(attempt["claim_epoch"]),
        )
        assert outcome != "claim_mismatch"
        assert service._store.resource_snapshot()["state"] == "claimed"
    finally:
        release.set()
        worker.join(timeout=5)

    assert not worker.is_alive()
    assert service._store.resource_snapshot()["state"] == "available"


def test_web_worker_skips_valid_incompatible_admission_and_claims_next(tmp_path) -> None:
    adapter = DeterministicCpuAdapter()
    database = tmp_path / "studio.sqlite3"
    earlier_profile = _admission_profile(9 * GIB)
    web_profile = _admission_profile(8 * GIB)
    earlier = GenerationService(
        database,
        tmp_path / "media",
        adapter,
        admission_profile=earlier_profile,
    )
    web_service = GenerationService(
        database,
        tmp_path / "media",
        adapter,
        admission_profile=web_profile,
    )
    web_service._web_owned = True
    incompatible = _queue_generation(earlier, "earlier-profile")
    compatible = _queue_generation(web_service, "web-profile")
    control = ExecutionClaimControl()

    assert web_service.web_dispatch_state(incompatible.job_id, _demand()) == "blocked"
    assert web_service.web_dispatch_state(compatible.job_id, _demand()) == "waiting"
    result = web_service.work_web_queue(
        workload_demand=_demand(),
        claim_control=control,
    )

    assert result["status"] == "complete"
    assert result["processed"] == 1
    assert result["outcomes"][0]["job_id"] == compatible.job_id
    assert web_service.get_provenance(incompatible.job_id)["status"] == "queued"
    assert web_service.get_provenance(compatible.job_id)["status"] == "succeeded"


def test_web_worker_skips_valid_incompatible_adapter_configuration(tmp_path) -> None:
    database = tmp_path / "studio.sqlite3"
    profile = _admission_profile(8 * GIB)
    earlier_adapter = DeterministicCpuAdapter()
    earlier_adapter.configuration["pattern_version"] = 2
    earlier = GenerationService(
        database,
        tmp_path / "media",
        earlier_adapter,
        admission_profile=profile,
    )
    selected = GenerationService(
        database,
        tmp_path / "media",
        DeterministicCpuAdapter(),
        admission_profile=profile,
    )
    selected._web_owned = True
    incompatible = _queue_generation(earlier, "different-adapter-configuration")
    compatible = _queue_generation(selected, "selected-adapter-configuration")

    status = selected.web_dispatch_status(incompatible.job_id, _demand())
    assert status["dispatch_state"] == "blocked"
    assert status["admission_decision"] == "queued"
    assert status["reason_code"] == "adapter_configuration_mismatch"
    assert "matching adapter settings" in status["reason"]

    result = selected.work_web_queue(
        workload_demand=_demand(),
        claim_control=ExecutionClaimControl(),
    )

    assert result["status"] == "complete"
    assert result["outcomes"][0]["job_id"] == compatible.job_id
    assert selected.get_provenance(incompatible.job_id)["status"] == "queued"
    assert selected.get_provenance(compatible.job_id)["status"] == "succeeded"


def test_web_worker_skips_valid_incompatible_adapter_identity(tmp_path) -> None:
    class AlternateCpuAdapter(DeterministicCpuAdapter):
        adapter_id = "alternate-deterministic-cpu-v1"

    database = tmp_path / "studio.sqlite3"
    profile = _admission_profile(8 * GIB)
    earlier = GenerationService(
        database,
        tmp_path / "media",
        AlternateCpuAdapter(),
        admission_profile=profile,
    )
    selected = GenerationService(
        database,
        tmp_path / "media",
        DeterministicCpuAdapter(),
        admission_profile=profile,
    )
    selected._web_owned = True
    incompatible = _queue_generation(earlier, "different-adapter-identity")
    compatible = _queue_generation(selected, "selected-adapter-identity")

    status = selected.web_dispatch_status(incompatible.job_id, _demand())
    assert status["dispatch_state"] == "blocked"
    assert status["reason_code"] == "adapter_identity_mismatch"

    result = selected.work_web_queue(
        workload_demand=_demand(),
        claim_control=ExecutionClaimControl(),
    )

    assert result["status"] == "complete"
    assert result["outcomes"][0]["job_id"] == compatible.job_id
    assert selected.get_provenance(incompatible.job_id)["status"] == "queued"


def test_web_worker_skips_valid_incompatible_privacy_evidence(tmp_path) -> None:
    adapter_id = DeterministicCpuAdapter.adapter_id
    unqualified_profile = PrivacyProfile(
        schema_version=PRIVACY_PROFILE_SCHEMA_VERSION,
        profile_id="test-unqualified-cpu-profile",
        profile_version=1,
        adapter_id=adapter_id,
        tool_id="deterministic-cpu-png",
        tool_version="1",
        configuration_version=1,
        requirements=(),
        supports_configuration_compliance=False,
    )
    earlier = GenerationService(
        tmp_path / "studio.sqlite3",
        tmp_path / "media",
        DeterministicCpuAdapter(),
        privacy_policy=PrivacyCompliancePolicy((unqualified_profile,)),
        admission_profile=_admission_profile(8 * GIB),
    )
    selected = GenerationService(
        tmp_path / "studio.sqlite3",
        tmp_path / "media",
        DeterministicCpuAdapter(),
        admission_profile=_admission_profile(8 * GIB),
    )
    selected._web_owned = True
    incompatible = _queue_generation(earlier, "different-privacy-evidence")
    compatible = _queue_generation(selected, "selected-privacy-evidence")

    status = selected.web_dispatch_status(incompatible.job_id, _demand())
    assert status["dispatch_state"] == "blocked"
    assert status["reason_code"] == "privacy_evidence_mismatch"

    result = selected.work_web_queue(
        workload_demand=_demand(),
        claim_control=ExecutionClaimControl(),
    )

    assert result["status"] == "complete"
    assert result["outcomes"][0]["job_id"] == compatible.job_id
    assert selected.get_provenance(incompatible.job_id)["status"] == "queued"


def test_web_worker_skips_valid_incompatible_containment_contract(tmp_path) -> None:
    class UncontainedCpuAdapter(DeterministicCpuAdapter):
        pass

    database = tmp_path / "studio.sqlite3"
    profile = _admission_profile(8 * GIB)
    earlier = GenerationService(
        database, tmp_path / "media", UncontainedCpuAdapter(),
        admission_profile=profile,
    )
    selected = GenerationService(
        database, tmp_path / "media", DeterministicCpuAdapter(),
        admission_profile=profile,
    )
    selected._web_owned = True
    incompatible = _queue_generation(earlier, "different-containment")
    compatible = _queue_generation(selected, "selected-containment")

    status = selected.web_dispatch_status(incompatible.job_id, _demand())
    assert status["dispatch_state"] == "blocked"
    assert status["reason_code"] == "containment_contract_mismatch"

    result = selected.work_web_queue(
        workload_demand=_demand(),
        claim_control=ExecutionClaimControl(),
    )

    assert result["status"] == "complete"
    assert result["outcomes"][0]["job_id"] == compatible.job_id
    assert selected.get_provenance(incompatible.job_id)["status"] == "queued"


def test_web_worker_skips_valid_incompatible_output_directory(tmp_path) -> None:
    database = tmp_path / "studio.sqlite3"
    profile = _admission_profile(8 * GIB)
    earlier = GenerationService(
        database, tmp_path / "media-first", DeterministicCpuAdapter(),
        admission_profile=profile,
    )
    selected = GenerationService(
        database, tmp_path / "media-selected", DeterministicCpuAdapter(),
        admission_profile=profile,
    )
    selected._web_owned = True
    incompatible = _queue_generation(earlier, "different-output-directory")
    compatible = _queue_generation(selected, "selected-output-directory")

    status = selected.web_dispatch_status(incompatible.job_id, _demand())
    assert status["dispatch_state"] == "blocked"
    assert status["reason_code"] == "output_directory_mismatch"

    result = selected.work_web_queue(
        workload_demand=_demand(),
        claim_control=ExecutionClaimControl(),
    )

    assert result["status"] == "complete"
    assert result["outcomes"][0]["job_id"] == compatible.job_id
    assert selected.get_provenance(incompatible.job_id)["status"] == "queued"


def test_web_dispatch_status_reports_admission_and_actionable_reason(tmp_path) -> None:
    earlier = GenerationService(
        tmp_path / "studio.sqlite3",
        tmp_path / "media",
        DeterministicCpuAdapter(),
        admission_profile=_admission_profile(9 * GIB),
    )
    selected = GenerationService(
        tmp_path / "studio.sqlite3",
        tmp_path / "media",
        DeterministicCpuAdapter(),
        admission_profile=_admission_profile(8 * GIB),
    )
    selected._web_owned = True
    incompatible = _queue_generation(earlier, "different-admission-profile")

    status = selected.web_dispatch_status(incompatible.job_id, _demand())

    assert status["dispatch_state"] == "blocked"
    assert status["admission_decision"] == "queued"
    assert status["reason_code"] == "admission_profile_mismatch"
    assert "matching admission profile" in status["reason"]


def test_web_dispatch_status_distinguishes_saved_busy_admission_from_active_claim(
    tmp_path,
) -> None:
    from media_generation.adapters import PROCESS_CONTAINED_CONTRACT

    service = GenerationService(
        tmp_path / "studio.sqlite3",
        tmp_path / "media",
        DeterministicCpuAdapter(),
        admission_profile=_admission_profile(8 * GIB),
    )
    saved_busy = _queue_generation(service, "saved-resource-busy")
    with service._store._connection(transaction=True) as connection:
        connection.execute(
            "UPDATE execution_admissions SET decision_reason = 'resource_busy' "
            "WHERE job_id = ?",
            (saved_busy.job_id,),
        )

    saved_status = service.web_dispatch_status(saved_busy.job_id, _demand())

    assert saved_status["dispatch_state"] == "blocked"
    assert saved_status["admission_decision"] == "queued"
    assert saved_status["reason_code"] == "admission_resource_busy"
    assert "submit a new request" in saved_status["actionable_reason"]

    active = _queue_generation(service, "active-reservation")
    waiting = _queue_generation(service, "waiting-for-reservation")
    web_service = GenerationService(
        tmp_path / "studio.sqlite3",
        tmp_path / "media",
        DeterministicCpuAdapter(),
        admission_profile=_admission_profile(8 * GIB),
    )
    web_service._web_owned = True
    web_waiting = _queue_generation(web_service, "web-waiting-for-reservation")

    available_status = service.web_dispatch_status(waiting.job_id, _demand())
    assert available_status["dispatch_state"] == "blocked"
    assert available_status["reason_code"] == "different_owner"
    assert available_status["actionable_reason"] == (
        "Use the authorized headless worker for this generation."
    )
    web_available_status = web_service.web_dispatch_status(web_waiting.job_id, _demand())
    assert web_available_status["dispatch_state"] == "waiting"

    _, adapter_configuration_json, _, privacy_compliance_json = (
        service._current_privacy_snapshot()
    )
    claim = service._store.claim_next_execution(
        attempt_id="att_0123456789abcdef0123456789abcdef",
        owner_id="worker_active_reservation",
        adapter_id=service.adapter.adapter_id,
        adapter_configuration_json=adapter_configuration_json,
        privacy_compliance_json=privacy_compliance_json,
        resolved_output_directory=str(tmp_path / "media"),
        process_contained=True,
        containment_contract=PROCESS_CONTAINED_CONTRACT,
        timestamp="2026-10-27T00:00:00Z",
        lease_expires_at="2026-10-27T00:01:00Z",
        job_id=active.job_id,
    )
    assert claim is not None

    waiting_status = service.web_dispatch_status(waiting.job_id, _demand())

    assert waiting_status["dispatch_state"] == "blocked"
    assert waiting_status["reason_code"] == "different_owner"
    assert waiting_status["actionable_reason"] == (
        "Use the authorized headless worker for this generation."
    )

    web_waiting_status = web_service.web_dispatch_status(web_waiting.job_id, _demand())
    assert web_waiting_status["dispatch_state"] == "waiting"
    assert web_waiting_status["reason_code"] == "resource_busy"
    assert web_waiting_status["actionable_reason"] == (
        "Wait for the active execution to release the shared resource."
    )
    assert web_waiting_status["operator_action_required"] is False

    active_status = service.web_dispatch_status(active.job_id, _demand())
    assert active_status["dispatch_state"] == "active"
    assert active_status["resource_state"] == "claimed"

    with service._store._connection(transaction=True) as connection:
        resource = connection.execute(
            "SELECT state, job_id, attempt_id, owner_id, reason, updated_at "
            "FROM execution_resource WHERE id=1"
        ).fetchone()
        assert resource is not None
        resource_values = tuple(resource[key] for key in (
            "state", "job_id", "attempt_id", "owner_id", "reason", "updated_at"
        ))
        connection.execute(
            "UPDATE execution_resource SET state='quarantined', reason=? WHERE id=1",
            ("controlled quarantine",),
        )
    try:
        quarantined_status = web_service.web_dispatch_status(web_waiting.job_id, _demand())
        assert quarantined_status["dispatch_state"] == "attention_required"
        assert quarantined_status["reason_code"] == "resource_quarantined"
        assert quarantined_status["operator_action_required"] is True

        running_quarantined = service.web_dispatch_status(active.job_id, _demand())
        assert running_quarantined["dispatch_state"] == "attention_required"
        assert running_quarantined["reason_code"] == "resource_quarantined"
        assert running_quarantined["operator_action_required"] is True

        with service._store._connection(transaction=True) as connection:
            connection.execute("DELETE FROM execution_resource WHERE id=1")
        running_unavailable = service.web_dispatch_status(active.job_id, _demand())
        assert running_unavailable["dispatch_state"] == "attention_required"
        assert running_unavailable["reason_code"] == "execution_resource_unavailable"
        assert running_unavailable["operator_action_required"] is True
    finally:
        with service._store._connection(transaction=True) as connection:
            resource = connection.execute(
                "SELECT 1 FROM execution_resource WHERE id=1"
            ).fetchone()
            if resource is None:
                connection.execute(
                    "INSERT INTO execution_resource "
                    "(id, state, job_id, attempt_id, owner_id, reason, updated_at) "
                    "VALUES (1, ?, ?, ?, ?, ?, ?)" ,
                    resource_values,
                )
            else:
                connection.execute(
                    "UPDATE execution_resource SET state=?, job_id=?, attempt_id=?, "
                    "owner_id=?, reason=?, updated_at=? WHERE id=1",
                    resource_values,
                )


def test_web_worker_fails_closed_on_malformed_incompatible_admission(tmp_path) -> None:
    adapter = DeterministicCpuAdapter()
    database = tmp_path / "studio.sqlite3"
    earlier = GenerationService(
        database,
        tmp_path / "media",
        adapter,
        admission_profile=_admission_profile(9 * GIB),
    )
    web_service = GenerationService(
        database,
        tmp_path / "media",
        adapter,
        admission_profile=_admission_profile(8 * GIB),
    )
    web_service._web_owned = True
    incompatible = _queue_generation(earlier, "malformed-earlier")
    compatible = _queue_generation(web_service, "later-compatible")
    with web_service._store._connection(transaction=True) as connection:
        connection.execute(
            "UPDATE execution_admissions SET admission_profile_json = '{}' WHERE job_id = ?",
            (incompatible.job_id,),
        )

    assert web_service.web_dispatch_state(incompatible.job_id, _demand()) == "attention_required"
    web_service.work_web_queue(
        workload_demand=_demand(),
        claim_control=ExecutionClaimControl(),
    )
    assert web_service.get_provenance(compatible.job_id)["status"] == "succeeded"
    with web_service._store._connection() as connection:
        assert connection.execute(
            "SELECT status FROM execution_jobs WHERE job_id = ?", (incompatible.job_id,)
        ).fetchone()["status"] == "queued"


@pytest.mark.parametrize(
    ("column", "value", "web_owned"),
    [
        ("canonical_json", "{", False),
        ("request_digest", "0" * 64, False),
        ("canonical_json", "{", True),
    ],
)
def test_web_worker_fails_closed_on_malformed_request_before_skipping_incompatible(
    tmp_path, column, value, web_owned
) -> None:
    database = tmp_path / "studio.sqlite3"
    profile = _admission_profile(8 * GIB)
    earlier_adapter = DeterministicCpuAdapter()
    earlier_adapter.configuration["pattern_version"] = 2
    earlier = GenerationService(
        database,
        tmp_path / "media",
        earlier_adapter,
        admission_profile=profile,
    )
    web_service = GenerationService(
        database,
        tmp_path / "media",
        DeterministicCpuAdapter(),
        admission_profile=profile,
    )
    earlier._web_owned = web_owned
    web_service._web_owned = True
    incompatible = _queue_generation(earlier, "malformed-incompatible-request")
    compatible = _queue_generation(web_service, "valid-compatible-request")

    with web_service._store._connection(transaction=True) as connection:
        connection.execute("DROP TRIGGER generation_requests_immutable_update")
        connection.execute(
            f"UPDATE generation_requests SET {column} = ? "
            "WHERE request_id = (SELECT request_id FROM generation_jobs WHERE job_id = ?)",
            (value, incompatible.job_id),
        )
        connection.execute(
            "CREATE TRIGGER generation_requests_immutable_update "
            "BEFORE UPDATE ON generation_requests BEGIN "
            "SELECT RAISE(ABORT, 'generation requests immutable'); END"
        )

    status = web_service.web_dispatch_status(incompatible.job_id, _demand())
    assert status["dispatch_state"] == "attention_required"
    assert status["reason_code"] == "claim_evidence_malformed"
    with web_service._store._connection() as connection:
        assert connection.execute(
            "SELECT count(*) FROM execution_attempts WHERE job_id = ?", (incompatible.job_id,)
        ).fetchone()[0] == 0

    if web_owned:
        with pytest.raises(RuntimeError, match="web queue claim evidence is malformed"):
            web_service.work_web_queue(
                workload_demand=_demand(), claim_control=ExecutionClaimControl()
            )
    else:
        web_service.work_web_queue(
            workload_demand=_demand(),
            claim_control=ExecutionClaimControl(),
        )
        assert web_service.get_provenance(compatible.job_id)["status"] == "succeeded"
    with web_service._store._connection() as connection:
        assert connection.execute(
            "SELECT status FROM execution_jobs WHERE job_id = ?", (incompatible.job_id,)
        ).fetchone()["status"] == "queued"
        assert connection.execute(
            "SELECT count(*) FROM execution_attempts WHERE job_id = ?", (incompatible.job_id,)
        ).fetchone()[0] == 0
        if web_owned:
            assert connection.execute(
                "SELECT status FROM execution_jobs WHERE job_id = ?", (compatible.job_id,)
            ).fetchone()["status"] == "queued"


def test_web_dispatch_and_claim_inputs_fail_closed(tmp_path, monkeypatch) -> None:
    cpu_service = GenerationService(
        tmp_path / "cpu.sqlite3",
        tmp_path / "cpu-media",
        DeterministicCpuAdapter(),
    )
    cpu_service._web_owned = True
    control = ExecutionClaimControl()

    assert cpu_service.web_dispatch_state("missing", None) == "waiting"
    assert cpu_service.web_dispatch_state("missing", _demand()) == "attention_required"
    with pytest.raises(TypeError, match="claim_control"):
        cpu_service.work_web_queue(workload_demand=None, claim_control=object())
    with pytest.raises(InputValidationError, match="selected profile"):
        cpu_service.work_web_queue(workload_demand=_demand(), claim_control=control)

    profiled_service = GenerationService(
        tmp_path / "profiled.sqlite3",
        tmp_path / "profiled-media",
        DeterministicCpuAdapter(),
        admission_profile=_admission_profile(8 * GIB),
    )
    profiled_service._web_owned = True
    assert profiled_service.web_dispatch_state("missing", None) == "attention_required"
    assert profiled_service.web_dispatch_state("missing", _demand()) == "attention_required"

    def invalid_admission(*_args, **_kwargs):
        raise ValueError("malformed admission")

    monkeypatch.setattr(
        profiled_service._store, "web_claim_dispatch_status", invalid_admission
    )
    assert profiled_service.web_dispatch_state("missing", _demand()) == "attention_required"
    with pytest.raises(InputValidationError, match="profile and workload demand"):
        profiled_service.work_web_queue(
            workload_demand=object(), claim_control=control  # type: ignore[arg-type]
        )
    with pytest.raises(TypeError, match="claim must be an ExecutionClaim"):
        profiled_service.cancel_claim(object())  # type: ignore[arg-type]


def test_lifespan_shutdown_reports_unresolved_until_claim_naturally_settles(
    tmp_path, monkeypatch,
) -> None:
    adapter = DeterministicCpuAdapter()
    generation_started = Event()
    release_generation = Event()
    original_generate = adapter.generate

    def blocked_generate(plan, destination):
        generation_started.set()
        assert release_generation.wait(timeout=3)
        return original_generate(plan, destination)

    monkeypatch.setattr(adapter, "generate", blocked_generate)
    monkeypatch.setattr(web, "WEB_SHUTDOWN_SETTLEMENT_SECONDS", 0.05)
    monkeypatch.setattr(web, "WEB_CANCEL_OBSERVATION_SECONDS", 0.01)
    client = _client(tmp_path, adapter=adapter)
    service = client.app.state.service
    submission = service.enqueue(
        "bounded-shutdown",
        GenerationRequest("A small test image", seed=1, width=8, height=8),
    )
    client.__enter__()
    shutdown_errors: list[BaseException] = []

    def close_client() -> None:
        try:
            client.__exit__(None, None, None)
        except BaseException as error:
            shutdown_errors.append(error)

    try:
        assert generation_started.wait(timeout=2)
        attempt = service._store.current_attempt(submission.job_id)
        assert attempt is not None

        shutdown_thread = Thread(target=close_client)
        shutdown_thread.start()
        deadline = time.monotonic() + 2
        while time.monotonic() < deadline:
            if client.app.state.reconciliation.get("shutdown_state") == "unresolved":
                break
            time.sleep(0.005)

        assert client.app.state.reconciliation["shutdown_state"] == "unresolved"
        assert service._store.resource_snapshot()["state"] == "claimed"
        assert service._store.current_attempt(submission.job_id)["attempt_id"] == attempt[
            "attempt_id"
        ]
    finally:
        release_generation.set()
        if "shutdown_thread" in locals():
            shutdown_thread.join(timeout=4)

    assert "shutdown_thread" in locals()
    assert not shutdown_thread.is_alive()
    assert shutdown_errors == []
    settlement_deadline = time.monotonic() + 2
    resource = service._store.resource_snapshot()
    while resource["state"] != "available" and time.monotonic() < settlement_deadline:
        time.sleep(0.01)
        resource = service._store.resource_snapshot()
    provenance = service.get_provenance(submission.job_id)
    assert resource["state"] == "available", {
        "resource_state": resource["state"],
        "execution_status": provenance["status"],
        "attempt_status": provenance["attempts"][-1]["status"],
    }
    assert provenance["status"] == "canceled"
    assert provenance["attempts"][-1]["attempt_id"] == attempt["attempt_id"]
    assert client.app.state.reconciliation["shutdown_state"] == "unresolved"


@pytest.mark.parametrize(
    ("stage", "outcome", "status", "error_class", "imports_blocked"),
    [
        ("recover", "raise", "attention_required", "RuntimeError", True),
        ("recover", "unknown", "attention_required", None, True),
        ("reconcile", "raise", "attention_required", "RuntimeError", True),
        ("reconcile", "incomplete", "attention_required", None, True),
        ("dispatch", "raise", "attention_required", "RuntimeError", False),
        ("dispatch", "busy", "resource_busy", None, True),
        ("dispatch", "unknown", "attention_required", None, False),
    ],
)
def test_web_worker_publishes_fail_closed_recovery_and_dispatch_states(
    tmp_path,
    monkeypatch,
    stage: str,
    outcome: str,
    status: str,
    error_class: str | None,
    imports_blocked: bool,
) -> None:
    monkeypatch.setattr(web, "WEB_WORKER_RESCAN_SECONDS", 10)

    def recover(_service, *, after_host_restart: bool):
        if stage == "recover":
            if outcome == "raise":
                raise RuntimeError("private recovery detail")
            return {"status": outcome}
        return {"status": "complete"}

    def reconcile(_service):
        if stage == "reconcile":
            if outcome == "raise":
                raise RuntimeError("private reconciliation detail")
            return {"status": outcome}
        return {"status": "complete"}

    def dispatch(_service, *, workload_demand, claim_control):
        if outcome == "raise":
            raise RuntimeError("private dispatch detail")
        return {"status": "resource_busy" if outcome == "busy" else outcome}

    monkeypatch.setattr(GenerationService, "recover", recover)
    monkeypatch.setattr(GenerationService, "reconcile", reconcile)
    monkeypatch.setattr(GenerationService, "work_web_queue", dispatch)

    with _client(tmp_path) as client:
        deadline = time.monotonic() + 2
        snapshot = {}
        while time.monotonic() < deadline:
            snapshot = dict(client.app.state.reconciliation)
            if snapshot.get("status") == status and (
                error_class is None or snapshot.get("error_class") == error_class
            ):
                break
            time.sleep(0.005)

        assert snapshot.get("status") == status
        assert snapshot.get("worker_state") in {"attention_required", "recovering"}
        assert snapshot.get("imports_blocked") is imports_blocked
        if error_class is not None:
            assert snapshot.get("error_class") == error_class


def test_web_worker_stays_suspended_after_recovery_requires_operator_action(
    tmp_path, monkeypatch,
) -> None:
    monkeypatch.setattr(web, "WEB_WORKER_RESCAN_SECONDS", 0.01)
    second_recovery = Event()
    recovery_calls = 0
    dispatch_calls = 0

    def recover(_service, *, after_host_restart: bool):
        nonlocal recovery_calls
        recovery_calls += 1
        if recovery_calls > 1:
            second_recovery.set()
            return {"status": "complete"}
        return {"status": "attention_required"}

    def dispatch(_service, *, workload_demand, claim_control):
        nonlocal dispatch_calls
        dispatch_calls += 1
        return {"status": "idle"}

    monkeypatch.setattr(GenerationService, "recover", recover)
    monkeypatch.setattr(GenerationService, "work_web_queue", dispatch)

    with _client(tmp_path) as client:
        deadline = time.monotonic() + 2
        snapshot = {}
        while time.monotonic() < deadline:
            snapshot = dict(client.app.state.reconciliation)
            if snapshot.get("status") == "attention_required":
                break
            time.sleep(0.005)

        assert snapshot.get("status") == "attention_required"
        assert snapshot.get("reason_code") == "recovery_operator_action_required"
        assert "inspect the durable attempt" in snapshot.get("actionable_reason", "")
        assert second_recovery.wait(timeout=0.05) is False
        assert recovery_calls == 1
        assert dispatch_calls == 0
