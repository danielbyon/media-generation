"""Selective batch API regressions using the application worker and SQLite ledger."""

from __future__ import annotations

import concurrent.futures
import hashlib
import json
import sqlite3
import threading
from urllib.parse import quote
import time
from contextlib import contextmanager
from uuid import uuid4

import pytest

from media_generation.adapters import DeterministicCpuAdapter
from media_generation.batch_execution import GenerationBatchService, _service_idempotency_key
from media_generation.domain import GenerationRequest
from media_generation.errors import BackendEvidenceError, InputValidationError, RecordNotFoundError
from media_generation.scene_service import SceneService
from media_generation.scenes import SceneFieldState
from media_generation.service import GenerationService
from media_generation.store import SQLiteStore
from test_scene_web_api import _project_and_character
from test_web_api import ORIGIN, _client, _login


def _headers(csrf, key=None):
    headers = {"Origin": ORIGIN, "X-CSRF-Token": csrf}
    if key is not None:
        headers["Idempotency-Key"] = key
    return headers


def _scenes(client, csrf, count=3):
    project, character = _project_and_character(client, csrf)
    project_id = project["project_id"]
    documents = []
    for ordinal in range(count):
        response = client.post(
            f"/api/projects/{project_id}/scenes",
            headers=_headers(csrf, str(uuid4())),
            json={
                "character_id": character["character"]["character_id"],
                "character_revision_id": character["revision"]["revision_id"],
                "activity": f"walking through garden {ordinal}",
            },
        )
        assert response.status_code == 201, response.text
        documents.append(response.json())
    return project_id, documents


def _item(document, **changes):
    return {
        "scene_id": document["scene"]["scene_id"],
        "scene_revision_id": document["revision"]["revision_id"],
        "preview_digest": document["preview_digest"],
        **changes,
    }


def _endpoint(project_id):
    return f"/api/projects/{project_id}/generation-batches"


def _submit(client, csrf, project_id, items, key=None):
    return client.post(
        _endpoint(project_id),
        headers=_headers(csrf, key or str(uuid4())),
        json={"items": items},
    )


def _recover(client, csrf, project_id, key):
    return client.post(
        f"{_endpoint(project_id)}/recover",
        headers=_headers(csrf, key),
    )


def _accepted(response):
    assert response.status_code == 202, response.text
    return response.json()


def test_recovery_discard_is_project_scoped_persistent_and_fences_late_admission(tmp_path):
    with _client(tmp_path) as client:
        csrf = _login(client)
        project_id, documents = _scenes(client, csrf, 1)
        other_project_id, other_documents = _scenes(client, csrf, 1)
        service = client.app.state.service
        key = "  pending/batch key  "

        client.cookies.clear()
        rejected = _recover(client, csrf, project_id, key)
        assert rejected.status_code == 401
        csrf = _login(client)
        rejected_csrf = client.post(
            f"{_endpoint(project_id)}/recover",
            headers={"Origin": ORIGIN, "X-CSRF-Token": "wrong", "Idempotency-Key": key},
        )
        assert rejected_csrf.status_code == 403
        blank_key = _recover(client, csrf, project_id, "  ")
        assert blank_key.status_code == 422

        discarded = _recover(client, csrf, project_id, key)
        assert discarded.status_code == 200
        assert discarded.json() == {
            "status": "discarded", "project_id": project_id, "operation_key": "pending/batch key",
        }
        assert _recover(client, csrf, project_id, key).json() == discarded.json()
        assert service._store.web_batch_operation_discarded(project_id, "pending/batch key")
        reopened = SQLiteStore(service._store.database_path)
        assert reopened.web_batch_operation_discarded(project_id, "pending/batch key")

        late = _submit(client, csrf, project_id, [_item(documents[0])], key=key)
        assert late.status_code == 409
        assert late.json()["detail"]["code"] == "generation_operation_discarded"
        assert client.get(_endpoint(project_id)).json()["batches"] == []
        with service._store._connection() as db:
            assert db.execute("SELECT count(*) FROM generation_batches").fetchone()[0] == 0
            assert db.execute("SELECT count(*) FROM generation_batch_slots").fetchone()[0] == 0
            assert db.execute("SELECT count(*) FROM generation_jobs").fetchone()[0] == 0

        assert client.get(
            f"{_endpoint(other_project_id)}/operations/pending%2Fbatch%20key"
        ).json() == {"status": "absent"}
        other = _submit(client, csrf, other_project_id, [_item(other_documents[0])], key=key)
        assert other.status_code == 202, other.text


def test_recovery_returns_existing_batch_without_writing_tombstone(tmp_path):
    with _client(tmp_path) as client:
        csrf = _login(client)
        project_id, documents = _scenes(client, csrf, 1)
        key = "already/accepted"
        accepted = _accepted(_submit(client, csrf, project_id, [_item(documents[0])], key=key))
        recovered = _recover(client, csrf, project_id, key)
        assert recovered.status_code == 200, recovered.text
        assert recovered.json()["status"] == "accepted"
        receipt = recovered.json()["batch"]
        assert receipt["batch_id"] == accepted["batch_id"]
        assert [slot["job_id"] for slot in receipt["slots"]] == [
            slot["job_id"] for slot in accepted["slots"]
        ]
        assert _recover(client, csrf, project_id, key).json()["batch"]["batch_id"] == accepted["batch_id"]
        assert not client.app.state.service._store.web_batch_operation_discarded(project_id, key)


def test_recovery_winning_before_batch_writer_fences_admission_after_early_check(
    tmp_path, monkeypatch
):
    with _client(tmp_path) as client:
        csrf = _login(client)
        project_id, documents = _scenes(client, csrf, 1)
        service = client.app.state.service
        original_resolve = service._resolve_scene_request
        entered, release = threading.Event(), threading.Event()

        def hold_after_early_reconciliation(request):
            entered.set()
            if not release.wait(timeout=5):
                raise TimeoutError("controlled batch admission was not released")
            return original_resolve(request)

        monkeypatch.setattr(service, "_resolve_scene_request", hold_after_early_reconciliation)
        key = str(uuid4())
        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
            submitted = pool.submit(_submit, client, csrf, project_id, [_item(documents[0])], key)
            assert entered.wait(timeout=3)
            discarded = _recover(client, csrf, project_id, key)
            assert discarded.status_code == 200 and discarded.json()["status"] == "discarded"
            release.set()
            late = submitted.result(timeout=5)
        assert late.status_code == 409
        assert late.json()["detail"]["code"] == "generation_operation_discarded"
        assert client.get(_endpoint(project_id)).json()["batches"] == []


def test_batch_writer_winning_recovery_race_returns_same_admitted_receipt(
    tmp_path, monkeypatch
):
    with _client(tmp_path) as client:
        csrf = _login(client)
        project_id, documents = _scenes(client, csrf, 1)
        service = client.app.state.service
        original_prepare = GenerationBatchService._prepare_resolved_web_selection
        original_recover = service.recover_web_batch_operation
        entered, release = threading.Event(), threading.Event()
        recovery_entered = threading.Event()

        def hold_inside_admission_writer(instance, *args, **kwargs):
            entered.set()
            if not release.wait(timeout=5):
                raise TimeoutError("controlled batch writer was not released")
            return original_prepare(instance, *args, **kwargs)

        def observe_recovery_start(project_id, operation_key):
            recovery_entered.set()
            return original_recover(project_id, operation_key)

        monkeypatch.setattr(
            GenerationBatchService, "_prepare_resolved_web_selection", hold_inside_admission_writer
        )
        monkeypatch.setattr(service, "recover_web_batch_operation", observe_recovery_start)
        key = str(uuid4())
        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
            submitted = pool.submit(_submit, client, csrf, project_id, [_item(documents[0])], key)
            assert entered.wait(timeout=3)
            recovered = pool.submit(service.recover_web_batch_operation, project_id, key)
            assert recovery_entered.wait(timeout=3)
            assert not recovered.done()
            release.set()
            accepted_response = submitted.result(timeout=10)
            recovered_response = recovered.result(timeout=10)
        assert accepted_response.status_code == 202
        assert recovered_response[0] == "accepted"
        assert recovered_response[1]["batch_id"] == accepted_response.json()["batch_id"]
        assert not service._store.web_batch_operation_discarded(project_id, key)


def test_recovery_storage_failure_does_not_clear_or_admit_operation(tmp_path):
    with _client(tmp_path) as client:
        csrf = _login(client)
        project_id, _ = _scenes(client, csrf, 1)
        store = client.app.state.service._store
        key = str(uuid4())
        trigger = "fail_web_batch_operation_tombstone_insert"
        with store._connection(transaction=True) as db:
            db.execute(
                f"""CREATE TRIGGER {trigger}
                    BEFORE INSERT ON web_batch_operation_tombstones
                    BEGIN SELECT RAISE(ABORT, 'controlled storage failure'); END"""
            )
        try:
            with pytest.raises(sqlite3.IntegrityError, match="controlled storage failure"):
                client.app.state.service.recover_web_batch_operation(project_id, key)
        finally:
            with store._connection(transaction=True) as db:
                db.execute(f"DROP TRIGGER {trigger}")
        assert not store.web_batch_operation_discarded(project_id, key)
        assert client.get(_endpoint(project_id)).json()["batches"] == []
        with store._connection() as db:
            assert db.execute("SELECT count(*) FROM generation_jobs").fetchone()[0] == 0


def _read(client, project_id, batch_id):
    response = client.get(f"{_endpoint(project_id)}/{batch_id}")
    assert response.status_code == 200, response.text
    return response.json()


def _wait(client, project_id, batch_id, predicate, timeout=5):
    """Wait for a matching batch receipt, skipping samples with unresolved slots.

    Unresolved slot projections may omit fields used by the predicate. The existing
    deadline still bounds the wait while those slots reconcile.
    """
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        batch = _read(client, project_id, batch_id)
        slots = batch["slots"]
        has_unresolved_slot = any(
            slot.get("receipt_unresolved") is True for slot in slots
        )
        if not has_unresolved_slot and predicate(slots):
            return batch
        time.sleep(0.01)
    raise AssertionError(f"batch did not reach expected state: {batch!r}")


def _settled(client, project_id, batch_id):
    return _wait(client, project_id, batch_id, lambda slots: all(
        s["settled"] and s["execution_status"] not in {"queued", "running"} for s in slots
    ))


def test_settled_wait_skips_unresolved_receipt_sample():
    batches = iter((
        {"slots": [{"slot_id": "slot-a", "receipt_unresolved": True}]},
        {"slots": [{
            "slot_id": "slot-a",
            "receipt_unresolved": False,
            "settled": True,
            "execution_status": "succeeded",
        }]},
    ))

    class Response:
        status_code = 200

        def json(self):
            return next(batches)

    class Client:
        reads = 0

        def get(self, _path):
            self.reads += 1
            return Response()

    client = Client()
    result = _settled(client, "project-a", "batch-a")

    assert client.reads == 2
    assert result["slots"][0]["execution_status"] == "succeeded"


def _identity(batch):
    return batch["batch_id"], [
        (slot["slot_id"], slot["job_id"], slot["request_id"], slot["ordinal"])
        for slot in batch["slots"]
    ]


def _stable_identity(batch):
    """Return durable batch and slot identifiers available before reconciliation."""
    return batch["batch_id"], [
        (slot["slot_id"], slot["job_id"], slot["ordinal"])
        for slot in batch["slots"]
    ]


def _same_identity(first, second):
    """Allow omitted request IDs only on explicitly unresolved receipt slots."""
    if _stable_identity(first) != _stable_identity(second):
        return False
    for first_slot, second_slot in zip(first["slots"], second["slots"]):
        for slot in (first_slot, second_slot):
            if "request_id" not in slot and not (
                slot.get("receipt_unresolved") is True
                and slot.get("status") == "unresolved"
                and slot.get("execution_status") == "unresolved"
            ):
                return False
        if (
            "request_id" in first_slot
            and "request_id" in second_slot
            and first_slot["request_id"] != second_slot["request_id"]
        ):
            return False
    return True


def _history(client, project_id, document):
    response = client.get(
        f"/api/projects/{project_id}/scenes/{document['scene']['scene_id']}/generations"
    )
    assert response.status_code == 200, response.text
    return response.json()


def _mutate(client, csrf, project_id, slot, action, **changes):
    return client.post(
        f"/api/projects/{project_id}/generation-jobs/{slot['job_id']}/{action}",
        headers=_headers(csrf),
        json={
            "attempt_id": slot["attempt_id"],
            "execution_status": slot["execution_status"],
            **changes,
        },
    )


@contextmanager
def _blocked_client(tmp_path, monkeypatch):
    """Hold the first adapter call so queued siblings remain observable."""
    adapter = DeterministicCpuAdapter()
    started, release = threading.Event(), threading.Event()
    generate = adapter.generate

    def blocked(plan, destination):
        started.set()
        if not release.wait(timeout=10):
            raise TimeoutError("controlled adapter call was not released")
        return generate(plan, destination)

    monkeypatch.setattr(adapter, "generate", blocked)
    with _client(tmp_path, adapter=adapter) as client:
        try:
            yield client, started, release
        finally:
            release.set()


def test_batch_selects_only_submitted_revisions_and_preserves_order(tmp_path):
    with _client(tmp_path) as client:
        csrf = _login(client)
        project_id, documents = _scenes(client, csrf)
        items = [_item(documents[2], prompt_override="  Café 雪\nexact  "), _item(documents[0])]
        batch = _accepted(_submit(client, csrf, project_id, items))
        result = _settled(client, project_id, batch["batch_id"])
        assert _stable_identity(batch) == _stable_identity(result)
        assert [s["scene_id"] for s in result["slots"]] == [i["scene_id"] for i in items]
        assert [s["ordinal"] for s in result["slots"]] == sorted(s["ordinal"] for s in result["slots"])
        assert len({s["ordinal"] for s in result["slots"]}) == 2
        assert all(s["execution_status"] == "succeeded" for s in result["slots"])
        assert all(s["attempt_count"] == 1 and s["max_attempts"] == 2 for s in result["slots"])
        assert result["slots"][0]["effective_prompt"] == items[0]["prompt_override"]
        assert _history(client, project_id, documents[1]) == []
        for document in documents:
            saved = client.get(f"/api/projects/{project_id}/scenes/{document['scene']['scene_id']}")
            assert saved.status_code == 200
            assert saved.json()["revision"] == document["revision"]
        listing = client.get(_endpoint(project_id))
        assert listing.status_code == 200
        assert [_identity(b) for b in listing.json()["batches"]] == [_identity(result)]


def test_lifespan_worker_orders_priority_and_claims_eligible_inference(tmp_path, monkeypatch):
    """The lifespan worker preserves priority, ordinal, and inference turns."""
    from datetime import datetime, timedelta, timezone
    from hashlib import sha256

    from media_generation.admission import evaluate_admission
    from media_generation.admission_store import PendingAdmission
    from media_generation.inference import InferenceKind
    from media_generation.inference_service import (
        InferenceService,
        _canonical_json,
        _request_digest,
    )
    from media_generation.llama_cpp import (
        LlamaCppRequest,
        prepare_invocation,
        private_workspace,
    )
    from media_generation.service import GenerationService
    from test_inference_service import (
        _admission as inference_admission,
        _configuration as inference_configuration,
    )

    profile, demand = inference_admission(InferenceKind.TEXT)
    configuration = inference_configuration(tmp_path / "inference", profile)
    inference_output = tmp_path / "staging"
    inference_holder = {}

    def inference_factory(database, _tmp_path):
        inference_output.mkdir(mode=0o700, parents=True, exist_ok=True)
        inference_output.chmod(0o700)
        inference = InferenceService(
            database_path=database,
            output_directory=inference_output,
            configuration=configuration,
            admission_profile=profile,
            workload_demand={InferenceKind.TEXT: demand},
        )
        inference_holder["service"] = inference
        return inference

    worker_entered, release_worker = threading.Event(), threading.Event()
    original_generation_work = GenerationService.work_web_queue

    def hold_first_generation_claim(service, **kwargs):
        worker_entered.set()
        if not release_worker.wait(timeout=10):
            raise TimeoutError("controlled lifespan worker was not released")
        return original_generation_work(service, **kwargs)

    monkeypatch.setattr(GenerationService, "work_web_queue", hold_first_generation_claim)
    timeline = []
    inference_claimed = threading.Event()
    try:
      with _client(tmp_path, inference_service_factory=inference_factory) as client:
        assert worker_entered.wait(timeout=3)
        csrf = _login(client)
        project_id, documents = _scenes(client, csrf, 3)
        service = client.app.state.service
        inference = inference_holder["service"]
        generate = service.adapter.generate

        def record_prompt(plan, destination):
            timeline.append(plan.resolved_prompt)
            return generate(plan, destination)

        monkeypatch.setattr(service.adapter, "generate", record_prompt)

        inference_request = LlamaCppRequest(InferenceKind.TEXT, "eligible queued inference")
        now = datetime.now(timezone.utc)
        timestamp = now.isoformat().replace("+00:00", "Z")
        deadline_at = (now + timedelta(minutes=2)).isoformat().replace("+00:00", "Z")
        with private_workspace(inference_output) as workspace:
            prepared = prepare_invocation(configuration, inference_request, workspace=workspace)
            privacy = inference._privacy_result(prepared)
        decision = evaluate_admission(profile, demand)
        assert decision.status == "queued"
        admission = PendingAdmission(
            profile=profile,
            demand=demand,
            decision=decision.status,
            reason=decision.reason,
            required_bytes=decision.required_bytes,
            unknown_reasons=decision.unknown_reasons,
        )
        request_document = inference._request_document(inference_request, deadline_at)
        inference_job_id = f"order-{uuid4().hex}"
        queued_inference = inference._store.create_queued_inference(
            request_json=_canonical_json(request_document),
            request_digest=_request_digest(request_document),
            idempotency_key=f"order-{uuid4().hex}",
            job_id=inference_job_id,
            adapter_id=prepared.adapter_id,
            adapter_configuration_json=_canonical_json(prepared.configuration),
            resolved_working_directory=str(inference_output.resolve()),
            privacy_compliance_json=_canonical_json(privacy.to_dict()),
            containment_contract="process-contained/v1",
            deadline_at=deadline_at,
            timestamp=timestamp,
            admission=admission,
        )
        assert queued_inference.status == "queued"

        def claim_eligible_inference(*, limit=1, job_id=None, claim_control=None):
            assert limit == 1
            assert job_id is None
            assert claim_control is not None
            claim_timestamp = datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
            owner_id = f"test-inference-worker-{uuid4().hex}"
            attempt_id = f"test-inference-attempt-{uuid4().hex}"

            def create_claim():
                return inference._store.claim_next_inference_execution(
                    attempt_id=attempt_id,
                    owner_id=owner_id,
                    adapter_id=prepared.adapter_id,
                    adapter_configuration_json=_canonical_json(prepared.configuration),
                    resolved_working_directory=str(inference_output.resolve()),
                    privacy_compliance_json=_canonical_json(privacy.to_dict()),
                    containment_contract="process-contained/v1",
                    timestamp=claim_timestamp,
                    lease_expires_at=deadline_at,
                    expected_admission=admission,
                )

            claim = claim_control.claim(create_claim)
            if claim is None:
                return {"status": "idle", "jobs": []}
            response = b"synthetic refusal"
            finalized = inference._store.finalize_inference_attempt(
                job_id=claim.job_id,
                attempt_id=claim.attempt_id,
                outcome="refused",
                completion_reason="end_of_sequence",
                response_bytes=response,
                response_size=len(response),
                response_sha256=sha256(response).hexdigest(),
                validation_json=_canonical_json({"category": "refusal"}),
                result_json=_canonical_json({"status": "refused"}),
                timestamp=claim_timestamp,
                attempt_owner_id=claim.owner_id,
                claim_epoch=claim.claim_epoch,
                termination_proven=True,
                prelaunch_refusal=True,
            )
            assert finalized
            claim_control.settled(claim)
            assert inference._store.resource_snapshot()["state"] == "available"
            timeline.append("inference-claimed")
            inference_claimed.set()
            return {"status": "complete", "job_id": claim.job_id, "attempts": 1}

        monkeypatch.setattr(inference, "work", claim_eligible_inference)

        items = [
            _item(documents[0], prompt_override="normal ordinal first"),
            _item(documents[1], prompt_override="elevated ordinal second"),
            _item(documents[2], prompt_override="elevated ordinal third"),
        ]
        batch = _accepted(_submit(client, csrf, project_id, items))
        for slot in batch["slots"][1:]:
            response = _mutate(client, csrf, project_id, slot, "priority", priority="elevated")
            assert response.status_code == 200, response.text
        release_worker.set()
        assert inference_claimed.wait(timeout=3)
        final = _settled(client, project_id, batch["batch_id"])
        assert [slot["ordinal"] for slot in final["slots"]] == [0, 1, 2]
        assert timeline == [
            "elevated ordinal second",
            "inference-claimed",
            "elevated ordinal third",
            "normal ordinal first",
        ]
        assert inference._store.peek_next_inference_request(
            adapter_id=prepared.adapter_id,
            containment_contract="process-contained/v1",
            timestamp=timestamp,
            job_id=inference_job_id,
        ) is None
    finally:
        release_worker.set()


def _inherited_item(client, csrf):
    project, character = _project_and_character(client, csrf)
    project_id = project["project_id"]
    scenes = SceneService(client.app.state.service._store)
    character_id = character["character"]["character_id"]
    revision_id = character["revision"]["revision_id"]
    parent = scenes.create_scene(
        project_id=project_id, character_id=character_id,
        character_revision_id=revision_id, operation_key=str(uuid4()), activity="walking",
    )
    child = scenes.create_scene(
        project_id=project_id, character_id=character_id,
        character_revision_id=revision_id, operation_key=str(uuid4()),
        parent_scene_id=parent.scene_id, activity_state=SceneFieldState.INHERIT,
    )
    preview, prompt = scenes.preview(project_id, child.scene_id, child.revision_id)

    def edit_parent():
        scenes.save_revision(
            project_id=project_id, scene_id=parent.scene_id,
            expected_current_revision_id=parent.revision_id, character_id=character_id,
            character_revision_id=revision_id, operation_key=str(uuid4()), activity="walking",
        )
        changed, changed_prompt = scenes.preview(project_id, child.scene_id, child.revision_id)
        assert changed.snapshot_digest != preview.snapshot_digest
        assert changed_prompt == prompt

    return project_id, {
        "scene_id": child.scene_id, "scene_revision_id": child.revision_id,
        "preview_digest": preview.snapshot_digest,
    }, edit_parent


def test_batch_replay_after_parent_edit_and_lost_client_acknowledgment(tmp_path):
    with _client(tmp_path) as client:
        csrf = _login(client)
        project_id, item, edit_parent = _inherited_item(client, csrf)
        key = str(uuid4())
        # Discard the POST response as a client that lost its acknowledgment would.
        _submit(client, csrf, project_id, [item], key)
        operation = client.get(f"{_endpoint(project_id)}/operations/{key}")
        assert operation.status_code == 200, operation.text
        accepted = operation.json()
        edit_parent()
        replay = _accepted(_submit(client, csrf, project_id, [item], key))
        assert _same_identity(replay, accepted)
        assert replay["slots"][0]["preview_digest"] == item["preview_digest"]
        fresh = _submit(client, csrf, project_id, [item])
        assert fresh.status_code == 409, fresh.text
        assert len(client.get(_endpoint(project_id)).json()["batches"]) == 1


def test_historical_ancestry_cycle_is_typed_nonadmission_and_allows_corrected_key(tmp_path):
    with _client(tmp_path) as client:
        csrf = _login(client)
        project, character = _project_and_character(client, csrf)
        project_id = project["project_id"]
        service = SceneService(client.app.state.service._store)
        character_id = character["character"]["character_id"]
        revision_id = character["revision"]["revision_id"]
        parent_a = service.create_scene(
            project_id=project_id, character_id=character_id,
            character_revision_id=revision_id, operation_key=str(uuid4()), activity="A",
        )
        child_b = service.create_scene(
            project_id=project_id, character_id=character_id,
            character_revision_id=revision_id, operation_key=str(uuid4()),
            parent_scene_id=parent_a.scene_id, activity="B",
        )
        preview_b1, _ = service.preview(project_id, child_b.scene_id, child_b.revision_id)
        child_b2 = service.save_revision(
            project_id=project_id, scene_id=child_b.scene_id,
            expected_current_revision_id=child_b.revision_id, character_id=character_id,
            character_revision_id=revision_id, operation_key=str(uuid4()), parent_scene_id=None,
            activity="B2",
        )
        parent_a2 = service.save_revision(
            project_id=project_id, scene_id=parent_a.scene_id,
            expected_current_revision_id=parent_a.revision_id, character_id=character_id,
            character_revision_id=revision_id, operation_key=str(uuid4()),
            parent_scene_id=child_b.scene_id, activity="A2",
        )
        key = str(uuid4())
        stale = _submit(client, csrf, project_id, [
            {"scene_id": child_b.scene_id, "scene_revision_id": child_b.revision_id,
             "preview_digest": preview_b1.snapshot_digest, "prompt_override": "cycle check"}
        ], key)
        assert stale.status_code == 422, stale.text
        assert stale.json()["detail"]["code"] == "generation_request_rejected"
        assert client.get(_endpoint(project_id)).json()["batches"] == []
        assert client.get(f"{_endpoint(project_id)}/operations/{key}").json() == {"status": "absent"}
        fresh, _ = service.preview(project_id, child_b.scene_id, child_b2.revision_id)
        corrected = _accepted(_submit(client, csrf, project_id, [
            {"scene_id": child_b.scene_id, "scene_revision_id": child_b2.revision_id,
             "preview_digest": fresh.snapshot_digest, "prompt_override": "corrected"}
        ], key))
        assert corrected["slots"]
        assert parent_a2.scene_id == parent_a.scene_id


def test_locked_inherited_field_conflict_is_typed_nonadmission_and_key_reusable(tmp_path):
    with _client(tmp_path) as client:
        csrf = _login(client)
        project, parent_character = _project_and_character(client, csrf)
        project_id = project["project_id"]
        child_response = client.post(
            f"/api/projects/{project_id}/characters",
            headers=_headers(csrf, str(uuid4())),
            json={
                "name": "Locked activity character",
                "attributes": [{"key": "Activity", "value": "walking", "locked": True}],
                "references": [{
                    "artifact_id": parent_character["revision"]["references"][0]["artifact_id"]
                }],
            },
        )
        assert child_response.status_code == 201, child_response.text
        child_character = child_response.json()
        scenes = SceneService(client.app.state.service._store)
        parent = scenes.create_scene(
            project_id=project_id,
            character_id=parent_character["character"]["character_id"],
            character_revision_id=parent_character["revision"]["revision_id"],
            operation_key=str(uuid4()), activity="walking",
        )
        child = scenes.create_scene(
            project_id=project_id,
            character_id=child_character["character"]["character_id"],
            character_revision_id=child_character["revision"]["revision_id"],
            operation_key=str(uuid4()), parent_scene_id=parent.scene_id,
            activity_state=SceneFieldState.INHERIT,
        )
        initial, _ = scenes.preview(project_id, child.scene_id, child.revision_id)
        key = str(uuid4())
        scenes.save_revision(
            project_id=project_id, scene_id=parent.scene_id,
            expected_current_revision_id=parent.revision_id,
            character_id=parent_character["character"]["character_id"],
            character_revision_id=parent_character["revision"]["revision_id"],
            operation_key=str(uuid4()), activity="running",
        )

        rejected = _submit(client, csrf, project_id, [{
            "scene_id": child.scene_id,
            "scene_revision_id": child.revision_id,
            "preview_digest": initial.snapshot_digest,
            "prompt_override": "locked ancestry control",
        }], key)
        assert rejected.status_code == 422, rejected.text
        assert rejected.json()["detail"]["code"] == "generation_request_rejected"
        assert client.get(_endpoint(project_id)).json()["batches"] == []
        assert client.get(f"{_endpoint(project_id)}/operations/{key}").json() == {"status": "absent"}
        assert _history(client, project_id, {"scene": {"scene_id": child.scene_id}}) == []

        current_parent = client.get(f"/api/projects/{project_id}/scenes/{parent.scene_id}").json()
        scenes.save_revision(
            project_id=project_id, scene_id=parent.scene_id,
            expected_current_revision_id=current_parent["revision"]["revision_id"],
            character_id=parent_character["character"]["character_id"],
            character_revision_id=parent_character["revision"]["revision_id"],
            operation_key=str(uuid4()), activity="walking",
        )
        fresh, _ = scenes.preview(project_id, child.scene_id, child.revision_id)
        accepted = _accepted(_submit(client, csrf, project_id, [{
            "scene_id": child.scene_id,
            "scene_revision_id": child.revision_id,
            "preview_digest": fresh.snapshot_digest,
            "prompt_override": "corrected locked ancestry control",
        }], key))
        replay = _accepted(_submit(client, csrf, project_id, [{
            "scene_id": child.scene_id,
            "scene_revision_id": child.revision_id,
            "preview_digest": fresh.snapshot_digest,
            "prompt_override": "corrected locked ancestry control",
        }], key))
        assert _same_identity(replay, accepted)


@pytest.mark.parametrize("edit_during_resolution", [False, True])
def test_batch_concurrent_duplicate_rechecks_acceptance_after_resolution_race(
    tmp_path, monkeypatch, edit_during_resolution,
):
    with _client(tmp_path) as client:
        csrf = _login(client)
        project_id, item, edit_parent = _inherited_item(client, csrf)
        key = str(uuid4())
        entered, release = threading.Event(), threading.Event()
        lock = threading.Lock()
        first = True
        resolve = GenerationService._resolve_scene_request

        def pause_first(service, request):
            nonlocal first
            with lock:
                pause, first = first, False
            if pause:
                entered.set()
                if not release.wait(timeout=5):
                    raise TimeoutError("controlled resolution was not released")
            return resolve(service, request)

        monkeypatch.setattr(GenerationService, "_resolve_scene_request", pause_first)
        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
            pending = pool.submit(_submit, client, csrf, project_id, [item], key)
            try:
                assert entered.wait(timeout=3)
                winner = _accepted(_submit(client, csrf, project_id, [item], key))
                if edit_during_resolution:
                    edit_parent()
            finally:
                release.set()
            recovered = _accepted(pending.result(timeout=5))
        assert _same_identity(recovered, winner)
        result = _settled(client, project_id, winner["batch_id"])
        assert result["slots"][0]["attempt_count"] == 1
        assert len(client.get(_endpoint(project_id)).json()["batches"]) == 1


@pytest.mark.parametrize("winner_matches_intent", [True, False])
def test_batch_reconciles_concurrent_winner_after_historical_cycle_conflict(
    tmp_path, monkeypatch, winner_matches_intent,
):
    with _client(tmp_path) as client:
        csrf = _login(client)
        project, character = _project_and_character(client, csrf)
        project_id = project["project_id"]
        service = SceneService(client.app.state.service._store)
        character_id = character["character"]["character_id"]
        character_revision_id = character["revision"]["revision_id"]
        parent_a = service.create_scene(
            project_id=project_id, character_id=character_id,
            character_revision_id=character_revision_id, operation_key=str(uuid4()),
            activity="A",
        )
        child_b1 = service.create_scene(
            project_id=project_id, character_id=character_id,
            character_revision_id=character_revision_id, operation_key=str(uuid4()),
            parent_scene_id=parent_a.scene_id, activity_state=SceneFieldState.INHERIT,
        )
        preview_b1, _ = service.preview(project_id, child_b1.scene_id, child_b1.revision_id)
        item = {
            "scene_id": child_b1.scene_id,
            "scene_revision_id": child_b1.revision_id,
            "preview_digest": preview_b1.snapshot_digest,
            "prompt_override": "original operation intent",
        }
        winner_item = item if winner_matches_intent else {
            **item, "prompt_override": "different accepted intent",
        }
        key = str(uuid4())
        entered, release = threading.Event(), threading.Event()
        lock = threading.Lock()
        first = True
        resolve = GenerationService._resolve_scene_request

        def pause_first(service, request):
            nonlocal first
            with lock:
                pause, first = first, False
            if pause:
                entered.set()
                if not release.wait(timeout=5):
                    raise TimeoutError("controlled resolution was not released")
            return resolve(service, request)

        monkeypatch.setattr(GenerationService, "_resolve_scene_request", pause_first)
        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
            pending = pool.submit(_submit, client, csrf, project_id, [item], key)
            try:
                assert entered.wait(timeout=3)
                winner = _accepted(_submit(client, csrf, project_id, [winner_item], key))
                child_b2 = service.save_revision(
                    project_id=project_id, scene_id=child_b1.scene_id,
                    expected_current_revision_id=child_b1.revision_id,
                    character_id=character_id, character_revision_id=character_revision_id,
                    operation_key=str(uuid4()), parent_scene_id=None, activity="B2",
                )
                service.save_revision(
                    project_id=project_id, scene_id=parent_a.scene_id,
                    expected_current_revision_id=parent_a.revision_id,
                    character_id=character_id, character_revision_id=character_revision_id,
                    operation_key=str(uuid4()), parent_scene_id=child_b1.scene_id,
                    activity="A2",
                )
                assert child_b2.scene_id == child_b1.scene_id
            finally:
                release.set()
            reconciled = pending.result(timeout=5)

        if winner_matches_intent:
            assert _same_identity(_accepted(reconciled), winner)
        else:
            assert reconciled.status_code == 409, reconciled.text
            operation = client.get(f"{_endpoint(project_id)}/operations/{quote(key, safe='')}")
            assert operation.status_code == 200, operation.text
            assert _same_identity(operation.json(), winner)
        assert len(client.get(_endpoint(project_id)).json()["batches"]) == 1
        assert len(_history(client, project_id, {"scene": {"scene_id": child_b1.scene_id}})) == 1


def test_batch_key_rejects_changed_order_or_intent_without_admitting_more_jobs(tmp_path):
    with _client(tmp_path) as client:
        csrf = _login(client)
        project_id, documents = _scenes(client, csrf, 2)
        items, key = [_item(d) for d in documents], str(uuid4())
        accepted = _accepted(_submit(client, csrf, project_id, items, key))
        for changed in (list(reversed(items)), [items[0], {**items[1], "seed": 42}]):
            response = _submit(client, csrf, project_id, changed, key)
            assert response.status_code == 409, response.text
        assert _same_identity(_read(client, project_id, accepted["batch_id"]), accepted)
        assert all(len(_history(client, project_id, d)) == 1 for d in documents)


def test_batch_operation_lookup_normalizes_accepted_whitespace_key(tmp_path):
    with _client(tmp_path) as client:
        csrf = _login(client)
        project_id, documents = _scenes(client, csrf, 1)
        raw_key = f"  {uuid4()}  "
        accepted = _accepted(_submit(client, csrf, project_id, [_item(documents[0])], raw_key))
        lookup = client.get(
            f"{_endpoint(project_id)}/operations/{quote(raw_key, safe='')}",
        )
        assert lookup.status_code == 200, lookup.text
        assert _same_identity(lookup.json(), accepted)
        assert lookup.json()["operation_key"] == raw_key.strip()

        history = _read(client, project_id, accepted["batch_id"])
        slot = history["slots"][0]
        with client.app.state.service._store._connection(
            read_transaction=True
        ) as connection:
            persisted = connection.execute(
                "SELECT web_owned, web_operation_key, idempotency_key "
                "FROM generation_jobs WHERE job_id = ?",
                (slot["job_id"],),
            ).fetchone()
        assert persisted is not None
        assert persisted["web_owned"] == 1
        assert persisted["web_operation_key"] == slot["operation_key"]
        assert persisted["idempotency_key"] == slot["operation_key"]


@pytest.mark.parametrize("single_first", [False, True])
def test_single_caller_key_cannot_alias_a_batch_slot(tmp_path, single_first):
    with _client(tmp_path) as client:
        csrf = _login(client)
        project_id, documents = _scenes(client, csrf, 2)
        key = str(uuid4())
        single_key = _service_idempotency_key(key, 0)

        def single():
            item = _item(documents[1])
            scene_id = item.pop("scene_id")
            return client.post(
                f"/api/projects/{project_id}/scenes/{scene_id}/generations",
                headers=_headers(csrf, single_key), json=item,
            )

        if single_first:
            single_receipt = _accepted(single())
        batch = _accepted(_submit(client, csrf, project_id, [_item(documents[0])], key))
        if not single_first:
            single_receipt = _accepted(single())
        slot = batch["slots"][0]
        assert slot["job_id"] != single_receipt["job_id"]
        assert slot["request_id"] != single_receipt["request_id"]
        assert all(len(_history(client, project_id, d)) == 1 for d in documents)


def test_direct_batch_prepare_cannot_claim_project_scoped_web_slot_identity(tmp_path):
    with _client(tmp_path) as client:
        csrf = _login(client)
        project_id, documents = _scenes(client, csrf, 1)
        other_project_id, other_documents = _scenes(client, csrf, 1)
        operation_key = str(uuid4())
        web_batch_key = "web-selection:" + hashlib.sha256(
            json.dumps([project_id, operation_key], separators=(",", ":")).encode()
        ).hexdigest()
        assert _service_idempotency_key(web_batch_key, 0).startswith("web-slot-")
        service = client.app.state.service
        direct = GenerationBatchService(service)
        request = GenerationRequest("direct prepare probe", width=64, height=64, output_slot="card-0")

        with pytest.raises(InputValidationError, match="reserved web selection identity"):
            direct.prepare(web_batch_key, (request,), workload_demands=None, max_attempts=2)
        with pytest.raises(InputValidationError, match="reserved web selection identity"):
            direct.prepare(
                "direct identity probe", (request,), workload_demands=None, max_attempts=2,
                web_identity=(project_id, operation_key, "d" * 64),
            )
        with pytest.raises(RecordNotFoundError):
            service._store.get_generation_batch(web_batch_key)

        accepted = _accepted(_submit(client, csrf, project_id, [_item(documents[0])], operation_key))
        slots = service._store.get_generation_batch_slots(accepted["batch_id"])
        assert slots[0]["idempotency_key"].startswith("web-slot-")
        replay = _accepted(_submit(client, csrf, project_id, [_item(documents[0])], operation_key))
        assert _same_identity(replay, accepted)
        other = _accepted(_submit(client, csrf, other_project_id, [_item(other_documents[0])], operation_key))
        assert other["batch_id"] != accepted["batch_id"]
        other_slot = service._store.get_generation_batch_slots(other["batch_id"])[0]
        assert other_slot["idempotency_key"] != slots[0]["idempotency_key"]


def test_batch_lookup_replay_and_mutations_are_project_scoped(tmp_path, monkeypatch):
    with _blocked_client(tmp_path, monkeypatch) as (client, started, release):
        csrf = _login(client)
        project_id, documents = _scenes(client, csrf, 2)
        other_project, other_documents = _scenes(client, csrf, 1)
        key = str(uuid4())
        batch = _accepted(_submit(client, csrf, project_id, [_item(d) for d in documents], key))
        assert started.wait(timeout=3)
        current = _wait(client, project_id, batch["batch_id"], lambda s: s[0]["execution_status"] == "running")
        queued = current["slots"][1]
        assert client.get(f"{_endpoint(other_project)}/{batch['batch_id']}").status_code == 404
        assert client.get(f"{_endpoint(other_project)}/operations/{key}").json() == {"status": "absent"}
        response = _submit(client, csrf, other_project, [_item(documents[0])], key)
        assert response.status_code in {404, 409, 422}
        assert client.get(_endpoint(other_project)).json()["batches"] == []
        for action in ("cancel", "retry", "priority"):
            extra = {"priority": "elevated"} if action == "priority" else {}
            response = _mutate(client, csrf, other_project, queued, action, **extra)
            assert response.status_code == 404, response.text
        unchanged = _read(client, project_id, batch["batch_id"])["slots"][1]
        assert unchanged == queued
        independent = _accepted(_submit(client, csrf, other_project, [_item(other_documents[0])], key))
        assert independent["batch_id"] != batch["batch_id"]
        assert independent["slots"][0]["job_id"] != queued["job_id"]
        release.set()


@pytest.mark.parametrize("invalid", ["missing_scene", "stale_preview"])
def test_invalid_final_item_rejects_entire_batch_without_runnable_prefix(tmp_path, invalid):
    with _client(tmp_path) as client:
        csrf = _login(client)
        project_id, documents = _scenes(client, csrf, 2)
        items = [_item(d) for d in documents]
        if invalid == "missing_scene":
            items[-1]["scene_id"] = str(uuid4())
        else:
            items[-1]["preview_digest"] = "0" * 64
        key = str(uuid4())
        response = _submit(client, csrf, project_id, items, key)
        if invalid == "stale_preview":
            assert response.status_code == 409, response.text
            assert response.json()["detail"]["code"] == "scene_preview_stale"
        else:
            assert response.status_code == 404, response.text
        assert client.get(_endpoint(project_id)).json()["batches"] == []
        assert client.get(f"{_endpoint(project_id)}/operations/{key}").json() == {"status": "absent"}
        assert all(_history(client, project_id, d) == [] for d in documents)
        repaired = _accepted(_submit(client, csrf, project_id, [_item(d) for d in documents], key))
        assert len(repaired["slots"]) == 2


def test_web_batch_admission_rolls_back_when_second_slot_admission_fails(tmp_path, monkeypatch):
    with _client(tmp_path) as client:
        csrf = _login(client)
        project_id, documents = _scenes(client, csrf, 2)
        service = client.app.state.service
        operation_key = str(uuid4())
        admit = service._admit_canonical_request
        calls = 0

        def fail_second_admission(*args, **kwargs):
            nonlocal calls
            calls += 1
            if calls == 2:
                raise RuntimeError("injected second slot admission failure")
            result = admit(*args, **kwargs)
            if calls == 1:
                assert result.created
            return result

        monkeypatch.setattr(service, "_admit_canonical_request", fail_second_admission)
        with pytest.raises(RuntimeError, match="injected second slot admission failure"):
            _submit(
                client,
                csrf,
                project_id,
                [_item(document) for document in documents],
                operation_key,
            )

        assert calls == 2
        assert client.get(_endpoint(project_id)).json()["batches"] == []
        assert client.get(f"{_endpoint(project_id)}/operations/{operation_key}").json() == {
            "status": "absent",
        }
        assert all(_history(client, project_id, document) == [] for document in documents)
        with service._store._connection() as connection:
            assert connection.execute(
                "SELECT count(*) FROM generation_batches"
            ).fetchone()[0] == 0
            assert connection.execute(
                "SELECT count(*) FROM generation_batch_slots"
            ).fetchone()[0] == 0
            assert connection.execute(
                "SELECT count(*) FROM generation_jobs"
            ).fetchone()[0] == 0
            for table in (
                "generation_requests",
                "generation_scene_bindings",
                "execution_jobs",
                "execution_admissions",
            ):
                assert connection.execute(
                    f"SELECT count(*) FROM {table}"
                ).fetchone()[0] == 0, f"{table} rows survived rollback"

        monkeypatch.setattr(service, "_admit_canonical_request", admit)
        repaired = _accepted(
            _submit(
                client,
                csrf,
                project_id,
                [_item(document) for document in documents],
                operation_key,
            )
        )
        assert len(repaired["slots"]) == 2
        replayed = client.get(f"{_endpoint(project_id)}/operations/{operation_key}")
        assert replayed.status_code == 200, replayed.text
        assert _same_identity(replayed.json(), repaired)


def test_batch_receipt_keeps_readable_siblings_when_one_output_needs_reconciliation(
    tmp_path, monkeypatch,
):
    with _client(tmp_path) as client:
        csrf = _login(client)
        project_id, documents = _scenes(client, csrf, 2)
        batch = _accepted(_submit(client, csrf, project_id, [_item(d) for d in documents]))
        final = _settled(client, project_id, batch["batch_id"])
        target_job = final["slots"][1]["job_id"]
        original = GenerationService.get_scene_generation_provenance
        target_reads = 0

        def mismatched_output(service, job_id):
            nonlocal target_reads
            provenance = original(service, job_id)
            if job_id == target_job:
                target_reads += 1
                if target_reads == 1:
                    provenance["output"] = {"artifact_id": "unverified-output"}
                else:
                    raise BackendEvidenceError("private backend diagnostic")
            return provenance

        monkeypatch.setattr(GenerationService, "get_scene_generation_provenance", mismatched_output)
        response = client.get(f"{_endpoint(project_id)}/{batch['batch_id']}")
        assert response.status_code == 200, response.text
        slots = response.json()["slots"]
        assert slots[0]["artifact_id"] == final["slots"][0]["artifact_id"]
        assert slots[0].get("receipt_unresolved") is not True
        assert slots[0]["can_cancel"] in (True, False)
        assert slots[1]["receipt_unresolved"] is True
        assert "request_id" not in slots[1]
        assert _same_identity(response.json(), final)
        resolved_without_request_id = {
            **final,
            "slots": [dict(slot) for slot in final["slots"]],
        }
        resolved_without_request_id["slots"][1].pop("request_id")
        assert not _same_identity(resolved_without_request_id, final)
        assert slots[1]["artifact_id"] is None
        assert slots[1]["can_cancel"] is False
        assert slots[1]["can_retry"] is False
        for unavailable in (
            "scene_id", "scene_revision_id", "seed", "width", "height",
            "compiled_prompt", "prompt_override", "effective_prompt",
        ):
            assert unavailable not in slots[1]
        assert "private backend diagnostic" not in response.text


@pytest.mark.parametrize("malformation", ["unknown field", "invalid JSON"])
def test_batch_receipt_keeps_readable_sibling_when_stored_request_is_malformed(
    tmp_path, malformation
):
    with _client(tmp_path) as client:
        csrf = _login(client)
        project_id, documents = _scenes(client, csrf, 2)
        batch = _accepted(_submit(client, csrf, project_id, [_item(d) for d in documents]))
        final = _settled(client, project_id, batch["batch_id"])
        service = client.app.state.service
        unreadable_slot = final["slots"][1]
        operation = service.get_scene_generation_operation(
            project_id, unreadable_slot["operation_key"]
        )
        assert operation is not None
        request_record, _ = operation
        malformed_request = request_record.request.to_dict()
        malformed_request["unexpected_field"] = "invalid persisted request"
        malformed_json = (
            "{"
            if malformation == "invalid JSON"
            else json.dumps(malformed_request, ensure_ascii=False, sort_keys=True)
        )
        with service._store._connection(transaction=True) as connection:
            trigger = connection.execute(
                "SELECT sql FROM sqlite_master WHERE type = 'trigger' "
                "AND name = 'generation_requests_immutable_update'"
            ).fetchone()
            assert trigger is not None
            connection.execute("DROP TRIGGER generation_requests_immutable_update")
            connection.execute(
                "UPDATE generation_requests SET canonical_json = ? WHERE request_id = ?",
                (malformed_json, request_record.request_id),
            )
            connection.execute(trigger[0])

        response = client.get(_endpoint(project_id))
        assert response.status_code == 200, response.text
        observed = next(
            item for item in response.json()["batches"]
            if item["batch_id"] == batch["batch_id"]
        )
        readable = observed["slots"][0]
        unresolved = observed["slots"][1]
        assert readable["artifact_id"] == final["slots"][0]["artifact_id"]
        assert readable.get("receipt_unresolved") is not True
        assert unresolved["slot_id"] == unreadable_slot["slot_id"]
        assert unresolved["job_id"] == unreadable_slot["job_id"]
        assert unresolved["receipt_unresolved"] is True
        assert unresolved["artifact_id"] is None
        assert unresolved["can_retry"] is False
        assert "generation request contains unknown fields" not in response.text


@pytest.mark.parametrize("status", ["queued", "running", "succeeded"])
@pytest.mark.parametrize(
    "table, column, persisted_value",
    [
        ("generation_jobs", "effective_parameters_json", "null"),
        ("generation_jobs", "effective_parameters_json", "3"),
        ("execution_jobs", "privacy_compliance_json", "{"),
        ("execution_jobs", "privacy_compliance_json", "null"),
        pytest.param(
            "execution_jobs",
            "privacy_compliance_json",
            {"status": []},
            id="unhashable-privacy-status",
        ),
    ],
)
def test_batch_receipt_keeps_readable_sibling_when_job_evidence_is_malformed(
    tmp_path, monkeypatch, status, table, column, persisted_value
):
    with _blocked_client(tmp_path, monkeypatch) as (client, started, release):
        csrf = _login(client)
        project_id, documents = _scenes(client, csrf, 2)
        batch = _accepted(_submit(client, csrf, project_id, [_item(doc) for doc in documents]))
        assert started.wait(timeout=3)
        service = client.app.state.service
        if status == "succeeded":
            release.set()
            current = _settled(client, project_id, batch["batch_id"])
        elif status == "running":
            current = _read(client, project_id, batch["batch_id"])
        else:
            current = _read(client, project_id, batch["batch_id"])

        target = 0 if status == "running" else 1
        malformed_slot = current["slots"][target]
        sibling = current["slots"][1 - target]
        assert malformed_slot["execution_status"] == status
        job_id = malformed_slot["job_id"]
        with service._store._connection(transaction=True) as connection:
            original = connection.execute(
                f"SELECT {column} FROM {table} WHERE job_id = ?", (job_id,)
            ).fetchone()[0]
            stored_value = persisted_value
            if isinstance(persisted_value, dict):
                malformed_record = json.loads(original)
                malformed_record.update(persisted_value)
                stored_value = json.dumps(malformed_record, separators=(",", ":"))
            connection.execute(
                f"UPDATE {table} SET {column} = ? WHERE job_id = ?",
                (stored_value, job_id),
            )
        try:
            response = client.get(_endpoint(project_id))
        finally:
            with service._store._connection(transaction=True) as connection:
                connection.execute(
                    f"UPDATE {table} SET {column} = ? WHERE job_id = ?",
                    (original, job_id),
                )

        assert response.status_code == 200, response.text
        observed = response.json()["batches"][0]["slots"]
        readable, unresolved = observed[1 - target], observed[target]
        assert readable["job_id"] == sibling["job_id"]
        assert readable["execution_status"] == sibling["execution_status"]
        assert readable["artifact_id"] == sibling["artifact_id"]
        assert readable.get("receipt_unresolved") is not True
        assert unresolved["slot_id"] == malformed_slot["slot_id"]
        assert unresolved["job_id"] == job_id
        assert unresolved["receipt_unresolved"] is True
        assert unresolved["artifact_id"] is None
        assert unresolved["can_retry"] is False
        assert unresolved["can_cancel"] is False
        assert unresolved["can_prioritize"] is False


@pytest.mark.parametrize("status", ["queued", "running", "succeeded", "failed", "canceled"])
@pytest.mark.parametrize(
    "column, persisted_value, should_be_unresolved",
    [
        ("admission_profile_json", "{", True),
        ("unknown_reasons_json", "null", True),
        ("required_bytes_json", "null", True),
        ("required_bytes_json", "3", True),
        ("required_bytes_json", "{}", False),
    ],
)
def test_batch_receipt_keeps_readable_sibling_when_admission_evidence_is_malformed(
    tmp_path, monkeypatch, status, column, persisted_value, should_be_unresolved
):
    with _blocked_client(tmp_path, monkeypatch) as (client, started, release):
        csrf = _login(client)
        project_id, documents = _scenes(client, csrf, 2)
        batch = _accepted(_submit(client, csrf, project_id, [_item(d) for d in documents]))
        assert started.wait(timeout=3)
        service = client.app.state.service
        if status == "failed":
            from media_generation.errors import RetryableGenerationError

            def fail_second(plan, destination):
                raise RetryableGenerationError("controlled second slot failure")

            monkeypatch.setattr(service.adapter, "generate", fail_second)
        if status == "canceled":
            queued = _read(client, project_id, batch["batch_id"])["slots"][1]
            assert _mutate(client, csrf, project_id, queued, "cancel").status_code == 200
        if status in {"queued", "running"}:
            current = _read(client, project_id, batch["batch_id"])
        else:
            release.set()
            current = _settled(client, project_id, batch["batch_id"])

        target = 0 if status == "running" else 1
        malformed_slot = current["slots"][target]
        sibling = current["slots"][1 - target]
        assert malformed_slot["execution_status"] == status
        malformed_job_id = malformed_slot["job_id"]
        with service._store._connection(transaction=True) as connection:
            original = connection.execute(
                f"SELECT {column} FROM execution_admissions WHERE job_id = ?",
                (malformed_job_id,),
            ).fetchone()[0]
            connection.execute(
                f"UPDATE execution_admissions SET {column} = ? WHERE job_id = ?",
                (persisted_value, malformed_job_id),
            )
        try:
            response = client.get(_endpoint(project_id))
        finally:
            with service._store._connection(transaction=True) as connection:
                connection.execute(
                    f"UPDATE execution_admissions SET {column} = ? WHERE job_id = ?",
                    (original, malformed_job_id),
                )

        assert response.status_code == 200, response.text
        slots = response.json()["batches"][0]["slots"]
        readable, unresolved = slots[1 - target], slots[target]
        assert readable["job_id"] == sibling["job_id"]
        assert readable["execution_status"] == sibling["execution_status"]
        assert readable["artifact_id"] == sibling["artifact_id"]
        assert readable.get("receipt_unresolved") is not True
        if not should_be_unresolved:
            assert unresolved["job_id"] == malformed_job_id
            assert unresolved["execution_status"] == status
            assert unresolved.get("receipt_unresolved") is not True
            return
        assert unresolved["slot_id"] == malformed_slot["slot_id"]
        assert unresolved["job_id"] == malformed_job_id
        assert unresolved["receipt_unresolved"] is True
        assert unresolved["artifact_id"] is None
        assert unresolved["can_retry"] is False
        assert unresolved["can_cancel"] is False
        assert unresolved["can_prioritize"] is False


def test_batch_operation_receipt_accepts_encoded_slash_key_with_project_scope(tmp_path):
    with _client(tmp_path) as client:
        csrf = _login(client)
        project_id, documents = _scenes(client, csrf, 1)
        other_project_id, _ = _scenes(client, csrf, 1)
        operation_key = "owner/replay/with/slashes"
        batch = _accepted(_submit(client, csrf, project_id, [_item(documents[0])], operation_key))

        receipt = client.get(f"{_endpoint(project_id)}/operations/{quote(operation_key, safe='')}")
        assert receipt.status_code == 200, receipt.text
        assert receipt.json()["batch_id"] == batch["batch_id"]

        other = client.get(f"{_endpoint(other_project_id)}/operations/{quote(operation_key, safe='')}")
        assert other.status_code == 200
        assert other.json() == {"status": "absent"}


@pytest.mark.parametrize("prompt_review_digest", [None, "a" * 64])
def test_batch_rejects_explicit_prompt_review_digest_without_admission(
    tmp_path, prompt_review_digest
):
    with _client(tmp_path) as client:
        csrf = _login(client)
        project_id, documents = _scenes(client, csrf, 1)
        operation_key = str(uuid4())
        response = _submit(client, csrf, project_id, [
            _item(documents[0], prompt_review_digest=prompt_review_digest),
        ], operation_key)
        assert response.status_code == 422
        assert client.get(_endpoint(project_id)).json()["batches"] == []
        lookup = client.get(
            f"{_endpoint(project_id)}/operations/{quote(operation_key, safe='')}"
        )
        assert lookup.status_code == 200
        assert lookup.json() == {"status": "absent"}


def test_batch_item_model_dump_preserves_legacy_request_shape():
    from media_generation.web import _GenerationBatchItem

    item = _GenerationBatchItem(
        scene_id="scene-a", scene_revision_id="revision-a", preview_digest="a" * 64
    )
    assert item.model_dump() == {
        "scene_revision_id": "revision-a", "preview_digest": "a" * 64,
        "prompt_override": None, "seed": None, "width": 64, "height": 64,
        "scene_id": "scene-a",
    }


def test_batch_route_returns_typed_dimension_rejection_without_admission(tmp_path):
    with _client(tmp_path) as client:
        csrf = _login(client)
        project_id, documents = _scenes(client, csrf, 2)
        operation_key = str(uuid4())
        response = _submit(client, csrf, project_id, [
            _item(documents[0]),
            _item(documents[1], width=8193),
        ], operation_key)

        assert response.status_code == 422
        assert response.json()["detail"]["code"] == "generation_request_rejected"
        assert client.get(_endpoint(project_id)).json()["batches"] == []
        operation = client.get(
            f"{_endpoint(project_id)}/operations/{operation_key}"
        )
        assert operation.status_code == 200
        assert operation.json() == {"status": "absent"}


def test_batch_rejects_non_object_body_without_echo_or_admission(tmp_path):
    with _client(tmp_path) as client:
        csrf = _login(client)
        project_id, _ = _scenes(client, csrf, 1)
        operation_key = str(uuid4())
        private_marker = "private-malformed-batch-body"
        response = client.post(
            _endpoint(project_id),
            headers=_headers(csrf, operation_key),
            json=[{"prompt": private_marker}],
        )

        assert response.status_code == 422
        assert response.json() == {
            "detail": {
                "code": "generation_request_rejected",
                "message": "generation selection was rejected",
            }
        }
        assert private_marker not in response.text
        assert client.get(_endpoint(project_id)).json()["batches"] == []
        operation = client.get(
            f"{_endpoint(project_id)}/operations/{quote(operation_key, safe='')}"
        )
        assert operation.status_code == 200
        assert operation.json() == {"status": "absent"}


def test_receipt_refreshes_same_attempt_status_before_returning_failure(tmp_path, monkeypatch):
    from media_generation.errors import RetryableGenerationError

    adapter = DeterministicCpuAdapter()

    def fail_generation(plan, destination):
        raise RetryableGenerationError("controlled safe failure")

    monkeypatch.setattr(adapter, "generate", fail_generation)
    with _client(tmp_path, adapter=adapter) as client:
        csrf = _login(client)
        project_id, documents = _scenes(client, csrf, 1)
        batch = _accepted(_submit(client, csrf, project_id, [
            _item(documents[0], prompt_override="fail receipt coherence check"),
        ]))
        failed = _settled(client, project_id, batch["batch_id"])["slots"][0]
        assert failed["execution_status"] == "failed"

        original = GenerationService.get_scene_generation_provenance
        target_reads = 0

        def stale_running(service, job_id):
            nonlocal target_reads
            provenance = original(service, job_id)
            if job_id == failed["job_id"]:
                target_reads += 1
                if target_reads == 1:
                    provenance["attempts"][-1]["status"] = "running"
            return provenance

        monkeypatch.setattr(GenerationService, "get_scene_generation_provenance", stale_running)
        response = client.get(f"{_endpoint(project_id)}/{batch['batch_id']}")
        assert response.status_code == 200, response.text
        reconciled = response.json()["slots"][0]
        assert reconciled["attempt_id"] == failed["attempt_id"]
        assert reconciled["execution_status"] == "failed"
        assert reconciled["execution_provenance"]["attempts"][-1]["status"] == "failed"
        assert target_reads == 2


def test_succeeded_job_with_quarantined_resource_is_not_settled(tmp_path):
    with _client(tmp_path) as client:
        csrf = _login(client)
        project_id, documents = _scenes(client, csrf, 1)
        batch = _accepted(_submit(client, csrf, project_id, [_item(documents[0])]))
        final = _settled(client, project_id, batch["batch_id"])["slots"][0]
        service = client.app.state.service
        healthy = service.web_job_controls(final["job_id"])
        assert healthy["execution_status"] == "succeeded"
        assert healthy["settled"] is True
        assert healthy["artifact_id"] == final["artifact_id"]
        store = service._store
        with store._connection(transaction=True) as connection:
            connection.execute(
                "UPDATE execution_resource SET state='quarantined', job_id=?, attempt_id=?, "
                "reason=? WHERE id=1",
                (final["job_id"], final["attempt_id"], "controlled unresolved release"),
            )
        try:
            quarantined = service.web_job_controls(final["job_id"])
            assert quarantined["execution_status"] == "succeeded"
            assert quarantined["settled"] is False
            assert quarantined["artifact_id"] == final["artifact_id"]
        finally:
            with store._connection(transaction=True) as connection:
                connection.execute(
                    "UPDATE execution_resource SET state='available', job_id=NULL, "
                    "attempt_id=NULL, owner_id=NULL, reason=NULL WHERE id=1"
                )


def test_receipt_uses_current_execution_and_admission_after_dispatch_race(tmp_path, monkeypatch):
    with _client(tmp_path) as client:
        csrf = _login(client)
        project_id, documents = _scenes(client, csrf, 1)
        batch = _accepted(_submit(client, csrf, project_id, [_item(documents[0])]))
        final = _settled(client, project_id, batch["batch_id"])["slots"][0]
        service = client.app.state.service
        controls = service.web_job_controls(final["job_id"])
        assert controls["execution_status"] == "succeeded"
        original = service.web_dispatch_snapshot

        def stale_dispatch(job_id, workload_demand):
            if job_id != final["job_id"]:
                return original(job_id, workload_demand)
            return "queued", {
                "dispatch_state": "waiting",
                "admission_decision": "queued",
                "resource_state": "available",
                "reason_code": "resource_busy",
                "reason": "stale queue view",
                "actionable_reason": "stale queue view",
                "operator_action_required": False,
                "_receipt_observation": {
                    "execution_status": "queued",
                    "attempt_id": None,
                    "admission_decision": "queued",
                    "resource_state": "available",
                },
            }

        monkeypatch.setattr(service, "web_dispatch_snapshot", stale_dispatch)
        response = client.get(f"{_endpoint(project_id)}/{batch['batch_id']}")
        assert response.status_code == 200, response.text
        slot = response.json()["slots"][0]
        assert slot["execution_status"] == "succeeded"
        assert slot["dispatch_state"] == "terminal"
        assert slot["admission_decision"] == controls["admission_decision"]
        assert slot["resource_state"] == controls["resource_state"]
        assert slot["artifact_id"] == final["artifact_id"]


@pytest.mark.parametrize("streamed", [False, True])
@pytest.mark.parametrize("ascii_escaped", [False, True])
def test_encoded_aggregate_limit_rejects_without_prefix_and_accepts_smaller_submission(
    tmp_path, streamed, ascii_escaped,
):
    with _client(tmp_path) as client:
        csrf = _login(client)
        project_id, documents = _scenes(client, csrf, 2)
        items = [_item(d, prompt_override='雪"\n' * 5000) for d in documents]
        body = json.dumps({"items": items}, ensure_ascii=ascii_escaped).encode("utf-8")
        assert sum(len(i["prompt_override"]) for i in items) < 64 * 1024
        assert len(body) > 64 * 1024
        for item in items:
            assert len(json.dumps({"items": [item]}, ensure_ascii=ascii_escaped).encode("utf-8")) < 64 * 1024
        key = str(uuid4())
        headers = {**_headers(csrf, key), "Content-Type": "application/json"}
        content = (body[n:n + 4096] for n in range(0, len(body), 4096)) if streamed else body
        response = client.post(_endpoint(project_id), headers=headers, content=content)
        assert ("content-length" not in response.request.headers) is streamed
        assert response.status_code == 413, response.text
        assert client.get(_endpoint(project_id)).json()["batches"] == []
        assert all(_history(client, project_id, d) == [] for d in documents)
        assert client.get(f"{_endpoint(project_id)}/operations/{key}").json() == {"status": "absent"}
        smaller = _accepted(_submit(client, csrf, project_id, items[:1], key))
        assert len(smaller["slots"]) == 1
        assert _history(client, project_id, documents[1]) == []


def test_queued_cancellation_settles_without_attempt_or_sibling_interruption(tmp_path, monkeypatch):
    with _blocked_client(tmp_path, monkeypatch) as (client, started, release):
        csrf = _login(client)
        project_id, documents = _scenes(client, csrf, 2)
        batch = _accepted(_submit(client, csrf, project_id, [_item(d) for d in documents]))
        assert started.wait(timeout=3)
        current = _read(client, project_id, batch["batch_id"])
        active, queued = current["slots"]
        assert active["execution_status"] == "running"
        assert queued["execution_status"] == "queued"
        assert queued["can_cancel"] is True
        response = _mutate(client, csrf, project_id, queued, "cancel")
        assert response.status_code == 200, response.text
        canceled = response.json()
        assert canceled["execution_status"] == "canceled"
        assert canceled["settled"] is True
        assert canceled["attempt_count"] == 0
        assert canceled["artifact_id"] is None
        assert _read(client, project_id, batch["batch_id"])["slots"][0]["execution_status"] == "running"
        release.set()
        final = _settled(client, project_id, batch["batch_id"])
        assert final["slots"][0]["execution_status"] == "succeeded"
        assert final["slots"][1]["attempt_count"] == 0


def test_unsupported_active_cancellation_explains_and_rejects_unsafe_interruption(tmp_path, monkeypatch):
    with _blocked_client(tmp_path, monkeypatch) as (client, started, release):
        csrf = _login(client)
        project_id, documents = _scenes(client, csrf, 2)
        batch = _accepted(_submit(client, csrf, project_id, [_item(d) for d in documents]))
        assert started.wait(timeout=3)
        store = client.app.state.service._store
        active_before = _read(client, project_id, batch["batch_id"])["slots"][0]
        with store._connection(transaction=True) as connection:
            original_adapter = connection.execute(
                "SELECT adapter_id FROM generation_attempts WHERE job_id=? AND attempt_id=?",
                (active_before["job_id"], active_before["attempt_id"]),
            ).fetchone()[0]
            connection.execute(
                "UPDATE generation_attempts SET adapter_id='comfyui' WHERE job_id=? AND attempt_id=?",
                (active_before["job_id"], active_before["attempt_id"]),
            )
        try:
            before = _read(client, project_id, batch["batch_id"])
            active = before["slots"][0]
            assert active["execution_status"] == "running"
            assert active["can_cancel"] is False
            assert active["control_reason"]
            assert active["settled"] is False
            response = _mutate(client, csrf, project_id, active, "cancel")
            assert response.status_code in {409, 422}, response.text
            after = _read(client, project_id, batch["batch_id"])
            assert after["slots"] == before["slots"]

            with store._connection(transaction=True) as connection:
                connection.execute(
                    "UPDATE generation_attempts SET adapter_id=? WHERE job_id=? AND attempt_id=?",
                    (original_adapter, active_before["job_id"], active_before["attempt_id"]),
                )
            restored = _read(client, project_id, batch["batch_id"])["slots"][0]
            assert restored["job_id"] == active_before["job_id"]
            assert restored["attempt_id"] == active_before["attempt_id"]
            assert restored["execution_status"] == "running"
            assert restored["can_cancel"] is True
        finally:
            with store._connection(transaction=True) as connection:
                connection.execute(
                    "UPDATE generation_attempts SET adapter_id=? WHERE job_id=? AND attempt_id=?",
                    (original_adapter, active_before["job_id"], active_before["attempt_id"]),
                )
            release.set()
        final = _settled(client, project_id, batch["batch_id"])
        assert all(s["execution_status"] == "succeeded" for s in final["slots"])
        assert all(s["attempt_count"] == 1 for s in final["slots"])


def test_post_publication_cancellation_preserves_success_and_artifact(tmp_path):
    with _client(tmp_path) as client:
        csrf = _login(client)
        project_id, documents = _scenes(client, csrf, 1)
        batch = _accepted(_submit(client, csrf, project_id, [_item(documents[0])]))
        succeeded = _settled(client, project_id, batch["batch_id"])["slots"][0]
        assert succeeded["execution_status"] == "succeeded"
        assert succeeded["can_cancel"] is False
        assert succeeded["control_reason"]
        response = _mutate(client, csrf, project_id, succeeded, "cancel")
        assert response.status_code == 200, response.text
        assert response.json()["execution_status"] == "succeeded"
        assert response.json()["cancellation_state"] == "too_late"
        assert response.json()["settled"] is True
        after = _read(client, project_id, batch["batch_id"])["slots"][0]
        assert after["execution_status"] == succeeded["execution_status"]
        assert after["artifact_id"] == succeeded["artifact_id"]
        assert after["output_slot_id"] == succeeded["output_slot_id"]
        assert after["execution_provenance"]["output"]["artifact_id"] == succeeded["artifact_id"]
        artifact = client.get(
            f"/api/projects/{project_id}/scenes/{succeeded['scene_id']}"
            f"/artifacts/{succeeded['artifact_id']}/image"
        )
        assert artifact.status_code == 200


def test_canceling_a_queued_retry_is_acknowledged_without_another_claim(tmp_path, monkeypatch):
    from media_generation.errors import RetryableGenerationError

    adapter = DeterministicCpuAdapter()
    generate = adapter.generate
    failed_calls = 0
    hold_worker_after_failure = threading.Event()
    worker_paused = threading.Event()
    release_worker = threading.Event()
    post_release_scan_returned = threading.Event()
    post_release_results = []

    def controlled_generate(plan, destination):
        nonlocal failed_calls
        if plan.resolved_prompt == "fail once before retry":
            failed_calls += 1
            if failed_calls == 1:
                hold_worker_after_failure.set()
                raise RetryableGenerationError("controlled retryable failure")
        return generate(plan, destination)

    monkeypatch.setattr(adapter, "generate", controlled_generate)
    with _client(tmp_path, adapter=adapter) as client:
        service = client.app.state.service
        work_web_queue = service.work_web_queue

        def pause_after_failure(*, workload_demand, claim_control):
            released_before_call = release_worker.is_set()
            result = work_web_queue(
                workload_demand=workload_demand, claim_control=claim_control,
            )
            if released_before_call:
                post_release_results.append(result)
                post_release_scan_returned.set()
            elif hold_worker_after_failure.is_set() and result.get("status") == "complete":
                worker_paused.set()
                if not release_worker.wait(timeout=10):
                    raise TimeoutError("controlled worker pause was not released")
            return result

        service.work_web_queue = pause_after_failure
        try:
            csrf = _login(client)
            project_id, documents = _scenes(client, csrf, 2)
            retry_batch = _accepted(_submit(client, csrf, project_id, [
                _item(documents[0], prompt_override="fail once before retry"),
            ]))
            failed = _settled(client, project_id, retry_batch["batch_id"])["slots"][0]
            assert failed["execution_status"] == "failed"
            assert failed["failure_class"] == "retryable"
            assert failed["failure"] == "Generation failed."
            assert failed["can_retry"] is True
            assert failed["attempt_count"] == 1
            assert worker_paused.wait(timeout=3)

            retried = _mutate(client, csrf, project_id, failed, "retry")
            assert retried.status_code == 200, retried.text
            queued = _read(client, project_id, retry_batch["batch_id"])["slots"][0]
            assert queued["execution_status"] == "queued"
            assert queued["can_retry"] is False
            assert queued["attempt_id"] == failed["attempt_id"]
            duplicate_retry = _mutate(client, csrf, project_id, queued, "retry")
            assert duplicate_retry.status_code in {409, 422}, duplicate_retry.text
            still_queued = _read(client, project_id, retry_batch["batch_id"])["slots"][0]
            assert still_queued["execution_status"] == "queued"
            assert still_queued["attempt_count"] == 1
            canceled = _mutate(client, csrf, project_id, queued, "cancel")
            assert canceled.status_code == 200, canceled.text
            canceled_receipt = canceled.json()
            assert canceled_receipt["execution_status"] == "canceled"
            assert canceled_receipt["cancellation_state"] == "acknowledged"
            assert canceled_receipt["settled"] is True
            assert canceled_receipt["attempt_count"] == 1

            release_worker.set()
            assert post_release_scan_returned.wait(timeout=3)
            assert post_release_results[0]["status"] == "idle"
            after = _read(client, project_id, retry_batch["batch_id"])["slots"][0]
            assert after["execution_status"] == "canceled"
            assert after["cancellation_state"] == "acknowledged"
            assert after["attempt_count"] == 1
            assert failed_calls == 1
        finally:
            release_worker.set()


def test_single_generation_cancel_reports_requested_then_settled(tmp_path, monkeypatch):
    adapter = DeterministicCpuAdapter()
    started, release = threading.Event(), threading.Event()
    generate = adapter.generate

    def blocked_generate(plan, destination):
        started.set()
        if not release.wait(timeout=10):
            raise TimeoutError("controlled single generation was not released")
        return generate(plan, destination)

    monkeypatch.setattr(adapter, "generate", blocked_generate)
    with _client(tmp_path, adapter=adapter) as client:
        try:
            csrf = _login(client)
            project_id, documents = _scenes(client, csrf, 1)
            document = documents[0]
            scene_id = document["scene"]["scene_id"]
            operation_key = str(uuid4())
            endpoint = f"/api/projects/{project_id}/scenes/{scene_id}/generations"
            accepted = client.post(
                endpoint,
                headers=_headers(csrf, operation_key),
                json={
                    "scene_revision_id": document["revision"]["revision_id"],
                    "preview_digest": document["preview_digest"],
                },
            )
            assert accepted.status_code == 202, accepted.text
            assert started.wait(timeout=3)
            operation = client.get(
                f"/api/projects/{project_id}/generation-operations/{operation_key}"
            ).json()
            assert operation["execution_status"] == "running"
            canceled = client.post(
                f"/api/projects/{project_id}/generation-jobs/{operation['job_id']}/cancel",
                headers=_headers(csrf),
                json={
                    "attempt_id": operation["attempt_id"],
                    "execution_status": operation["execution_status"],
                },
            )
            assert canceled.status_code == 200, canceled.text
            pending = canceled.json()
            assert pending["execution_status"] == "canceled"
            assert pending["cancellation_state"] == "requested"
            assert pending["settled"] is False
            assert pending["resource_state"] == "claimed"
            assert pending["operator_action_required"] is False

            store = client.app.state.service._store
            with store._connection(transaction=True) as connection:
                connection.execute(
                    "UPDATE execution_resource SET state='quarantined', reason=? WHERE id=1",
                    ("controlled unproven termination",),
                )
            quarantined = client.get(
                f"/api/projects/{project_id}/generation-operations/{operation_key}"
            ).json()
            assert quarantined["execution_status"] == "canceled"
            assert quarantined["cancellation_state"] == "requested"
            assert quarantined["settled"] is False
            assert quarantined["resource_state"] == "quarantined"
            assert quarantined["dispatch_state"] == "attention_required"
            assert quarantined["operator_action_required"] is True
            with store._connection(transaction=True) as connection:
                connection.execute(
                    "UPDATE execution_resource SET state='claimed', reason=NULL WHERE id=1"
                )

            release.set()
            deadline = time.monotonic() + 5
            while time.monotonic() < deadline:
                settled = client.get(
                    f"/api/projects/{project_id}/generation-operations/{operation_key}"
                ).json()
                if settled["settled"]:
                    break
                time.sleep(0.01)
            assert settled["execution_status"] == "canceled"
            assert settled["cancellation_state"] == "acknowledged"
            assert settled["settled"] is True
            assert settled["artifact_id"] is None
        finally:
            release.set()


@pytest.mark.parametrize("fail_retry", [False, True])
def test_explicit_retry_preserves_logical_slot_and_successful_sibling(tmp_path, monkeypatch, fail_retry):
    from media_generation.errors import RetryableGenerationError

    adapter = DeterministicCpuAdapter()
    generate = adapter.generate
    calls = []

    def fail_selected(plan, destination):
        calls.append(plan.resolved_prompt)
        if plan.resolved_prompt == "retry this scene":
            if fail_retry or calls.count(plan.resolved_prompt) == 1:
                raise RetryableGenerationError("controlled safe failure")
        return generate(plan, destination)

    monkeypatch.setattr(adapter, "generate", fail_selected)
    with _client(tmp_path, adapter=adapter) as client:
        csrf = _login(client)
        project_id, documents = _scenes(client, csrf, 2)
        batch = _accepted(_submit(client, csrf, project_id, [
            _item(documents[0], prompt_override="preserve this success"),
            _item(documents[1], prompt_override="retry this scene"),
        ]))
        partial = _settled(client, project_id, batch["batch_id"])
        assert _stable_identity(batch) == _stable_identity(partial)
        successful, failed = partial["slots"]
        assert successful["execution_status"] == "succeeded"
        assert failed["execution_status"] == "failed"
        assert failed["can_retry"] is True
        assert failed["attempt_count"] == 1
        assert failed["failure"]
        store = client.app.state.service._store
        publication = store.publication_for_artifact(successful["artifact_id"])
        lineage = store.get_lineage(successful["artifact_id"])
        # Reads and an idempotent admission replay must not authorize a retry.
        replay = _accepted(_submit(client, csrf, project_id, [
            _item(documents[0], prompt_override="preserve this success"),
            _item(documents[1], prompt_override="retry this scene"),
        ], batch["operation_key"]))
        assert _same_identity(replay, partial)
        assert replay["slots"][1]["attempt_count"] == 1
        assert calls.count("retry this scene") == 1
        retried = _mutate(client, csrf, project_id, failed, "retry")
        assert retried.status_code == 200, retried.text
        final = _wait(client, project_id, batch["batch_id"], lambda slots: (
            slots[1]["attempt_count"] == 2 and slots[1]["settled"]
        ))
        after_success, after_retry = final["slots"]
        for field in ("execution_status", "artifact_id", "output_slot_id", "job_id", "request_id"):
            assert after_success[field] == successful[field]
        assert store.publication_for_artifact(successful["artifact_id"]) == publication
        assert store.get_lineage(successful["artifact_id"]) == lineage
        for field in ("slot_id", "output_slot_id", "job_id", "request_id"):
            assert after_retry[field] == failed[field]
        assert after_retry["attempt_id"] != failed["attempt_id"]
        assert after_retry["execution_status"] == ("failed" if fail_retry else "succeeded")
        assert after_retry["can_retry"] is False
        assert calls.count("preserve this success") == 1
        assert calls.count("retry this scene") == 2
        for action in ("retry", "cancel", "priority"):
            extra = {"priority": "elevated"} if action == "priority" else {}
            stale = _mutate(client, csrf, project_id, failed, action, **extra)
            assert stale.status_code == 409, stale.text
        exhausted = _mutate(client, csrf, project_id, after_retry, "retry")
        assert exhausted.status_code == 409, exhausted.text
        repeated = _read(client, project_id, batch["batch_id"])["slots"]
        for before, after in zip(final["slots"], repeated, strict=True):
            for field in ("execution_status", "attempt_count", "attempt_id", "artifact_id", "output_slot_id"):
                assert before[field] == after[field]
        assert all(len(_history(client, project_id, d)) == 1 for d in documents)


def test_retry_reason_identifies_another_jobs_claimed_resource(tmp_path, monkeypatch):
    from media_generation.errors import RetryableGenerationError

    adapter = DeterministicCpuAdapter()
    generate = adapter.generate
    failed_calls = 0
    sibling_started = threading.Event()
    release_sibling = threading.Event()

    def controlled_generate(plan, destination):
        nonlocal failed_calls
        if plan.resolved_prompt == "fail before sibling claims resource":
            failed_calls += 1
            if failed_calls == 1:
                raise RetryableGenerationError("controlled retryable failure")
        if plan.resolved_prompt == "hold sibling resource":
            sibling_started.set()
            if not release_sibling.wait(timeout=10):
                raise TimeoutError("controlled sibling was not released")
        return generate(plan, destination)

    monkeypatch.setattr(adapter, "generate", controlled_generate)
    with _client(tmp_path, adapter=adapter) as client:
        try:
            csrf = _login(client)
            project_id, documents = _scenes(client, csrf, 2)
            batch = _accepted(_submit(client, csrf, project_id, [
                _item(documents[0], prompt_override="fail before sibling claims resource"),
                _item(documents[1], prompt_override="hold sibling resource"),
            ]))
            assert sibling_started.wait(timeout=3)
            failed, active_sibling = _read(client, project_id, batch["batch_id"])["slots"]
            assert failed["execution_status"] == "failed"
            assert failed["settled"] is True
            assert active_sibling["execution_status"] == "running"
            assert failed["resource_state"] == "claimed"
            assert failed["can_retry"] is False
            assert failed["control_reason"] == (
                "The shared generation resource is claimed by another job; retry when it is released."
            )
        finally:
            release_sibling.set()


def test_batch_and_job_controls_require_authentication_origin_and_csrf(tmp_path, monkeypatch):
    with _blocked_client(tmp_path, monkeypatch) as (client, started, release):
        csrf = _login(client)
        project_id, documents = _scenes(client, csrf, 2)
        batch = _accepted(_submit(client, csrf, project_id, [_item(d) for d in documents]))
        assert started.wait(timeout=3)
        queued = _read(client, project_id, batch["batch_id"])["slots"][1]
        for headers in ({}, {"Origin": ORIGIN}, {"Origin": "https://other.invalid", "X-CSRF-Token": csrf}):
            response = client.post(
                _endpoint(project_id), headers={**headers, "Idempotency-Key": str(uuid4())},
                json={"items": [_item(documents[0])]},
            )
            assert response.status_code == 403, response.text
            for action in ("cancel", "retry", "priority"):
                body = {"attempt_id": queued["attempt_id"], "execution_status": queued["execution_status"]}
                if action == "priority":
                    body["priority"] = "elevated"
                response = client.post(
                    f"/api/projects/{project_id}/generation-jobs/{queued['job_id']}/{action}",
                    headers=headers, json=body,
                )
                assert response.status_code == 403, response.text
        assert _read(client, project_id, batch["batch_id"])["slots"][1] == queued
        client.cookies.clear()
        for endpoint in (
            _endpoint(project_id),
            f"{_endpoint(project_id)}/{batch['batch_id']}",
            f"{_endpoint(project_id)}/operations/{batch['operation_key']}",
        ):
            assert client.get(endpoint).status_code == 401
        assert _submit(client, csrf, project_id, [_item(documents[0])]).status_code == 401
        for action in ("cancel", "retry", "priority"):
            extra = {"priority": "elevated"} if action == "priority" else {}
            assert _mutate(client, csrf, project_id, queued, action, **extra).status_code == 401
        release.set()
