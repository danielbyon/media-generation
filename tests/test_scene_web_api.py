from __future__ import annotations

import asyncio
import concurrent.futures
import hashlib
import json
import sqlite3
import threading
import time
from dataclasses import replace
from urllib.parse import quote
from uuid import uuid4

import pytest
from pydantic import ValidationError

import media_generation.web as web
from media_generation.adapters import DeterministicCpuAdapter
from media_generation.domain import (
    CharacterRevisionBinding,
    GenerationRequest,
    SceneRevisionBinding,
)
from media_generation.errors import BackendEvidenceError, GenerationError
from media_generation.inference import InferenceKind
from media_generation.inference_service import InferenceService
from media_generation.llama_cpp import LlamaCppComponent, LlamaCppConfiguration
from media_generation.scene_planning import (
    ScenePlanningContextOverflow,
    ScenePlanningPrompt,
    build_scene_planning_prompt,
    make_scene_planning_marker,
    scene_planning_intent_sha256,
    validate_scene_planning_turns,
)
from media_generation.scene_service import SceneService
from media_generation.service import GenerationService
from media_generation.scenes import SceneFieldState
from media_generation.store import SQLiteStore
from test_web_api import (
    ORIGIN,
    _client,
    _login,
    _png_bytes,
    _wait_for_startup_reconciliation,
)


def _project_and_character(client, csrf: str) -> tuple[dict, dict]:
    headers = {"Origin": ORIGIN, "X-CSRF-Token": csrf}
    project = client.post(
        "/api/projects", headers=headers, json={"name": "Scene project"}
    ).json()
    _wait_for_startup_reconciliation(client)
    uploaded = client.post(
        f"/api/projects/{project['project_id']}/reference-imports",
        headers={**headers, "X-Reference-Import-ID": str(uuid4())},
        files={"file": ("reference.png", _png_bytes(), "image/png")},
    )
    assert uploaded.status_code == 201
    character_response = client.post(
        f"/api/projects/{project['project_id']}/characters",
        headers={**headers, "Idempotency-Key": str(uuid4())},
        json={
            "name": "Mira",
            "attributes": [{"key": "species", "value": "fox", "locked": True}],
            "references": [{"artifact_id": uploaded.json()["artifact"]["artifact_id"]}],
        },
    )
    assert character_response.status_code == 201
    return project, character_response.json()


def _synthetic_runtime_configuration(root, name: str) -> LlamaCppConfiguration:
    runtime_root = root / f"{name}-runtime"
    runtime_root.mkdir(mode=0o700, exist_ok=True)
    executable = runtime_root / "llama-cli"
    model = runtime_root / "model.gguf"
    projector = runtime_root / "projector.gguf"
    executable.write_bytes(b"synthetic runtime executable")
    executable.chmod(0o700)
    model.write_bytes(b"synthetic model component")
    projector.write_bytes(b"synthetic projector component")
    return LlamaCppConfiguration(
        executable_path=executable,
        model_component=LlamaCppComponent(
            role="checkpoint",
            path=model,
            sha256=hashlib.sha256(model.read_bytes()).hexdigest(),
        ),
        projector_component=LlamaCppComponent(
            role="vision_encoder",
            path=projector,
            sha256=hashlib.sha256(projector.read_bytes()).hexdigest(),
        ),
        max_tokens=32,
    )


def _planning_service_factory(
    operations: dict,
    enqueue_calls: list,
    *,
    runtime_kind: InferenceKind = InferenceKind.TEXT,
    prompt_calls: list | None = None,
):
    def factory(database_path, root):
        staging = root / "staging"
        staging.mkdir(mode=0o700, exist_ok=True)
        staging.chmod(0o700)
        inference = InferenceService(
            database_path=database_path,
            output_directory=staging,
            configurations_by_kind={
                runtime_kind: _synthetic_runtime_configuration(root, runtime_kind.value)
            },
        )

        def build_prompt(**values):
            if prompt_calls is not None:
                prompt_calls.append(values)
            turns = tuple(dict(turn) for turn in values["turns"])
            validate_scene_planning_turns([dict(turn) for turn in turns])
            return ScenePlanningPrompt(
                prompt='{"mode":"' + values["mode"] + '"}',
                turns=turns,
                trimmed_pairs=0,
                input_tokens=32,
            )

        def enqueue(operation_key, request, *, scene_planning_marker):
            enqueue_calls.append((operation_key, request.prompt))
            operations[operation_key] = {
                "job_id": f"planning-job-{len(enqueue_calls)}",
                "status": "queued",
                "max_attempts": 2,
                "retry_eligible": False,
                "request_digest": "d" * 64,
                "marker": dict(scene_planning_marker),
                "response": None,
            }
            return {"status": "queued", "job_id": operations[operation_key]["job_id"]}

        inference.build_scene_planning_prompt = build_prompt
        inference.enqueue = enqueue
        inference.scene_planning_operation = lambda key: operations.get(key)
        return inference

    return factory


def test_scene_planning_without_text_binding_rejects_new_turn_without_enqueue(
    tmp_path,
) -> None:
    operations: dict[str, dict] = {}
    enqueue_calls: list[tuple[str, str]] = []
    prompt_calls: list[dict] = []
    with _client(
        tmp_path,
        inference_service_factory=_planning_service_factory(
            operations,
            enqueue_calls,
            runtime_kind=InferenceKind.VISION,
            prompt_calls=prompt_calls,
        ),
    ) as client:
        csrf = _login(client)
        project, created_character = _project_and_character(client, csrf)
        project_id = project["project_id"]
        character_id = created_character["character"]["character_id"]
        revision = created_character["revision"]
        inference = client.app.state.inference_service
        assert InferenceKind.VISION in inference.configurations_by_kind
        assert not inference.has_scene_planning_text_binding
        runtime = client.get(f"/api/projects/{project_id}/scene-runtime").json()
        assert runtime["scene_planning_enabled"] is False

        endpoint = (
            f"/api/projects/{project_id}/characters/{character_id}/scene-planning"
        )
        headers = {"Origin": ORIGIN, "X-CSRF-Token": csrf}
        body = {
            "character_revision_id": revision["revision_id"],
            "mode": "director",
            "original_brief": "A quiet scene beside a mountain lake.",
            "turns": [],
            "active_proposal": None,
            "creator_edits": {},
        }

        rejected = client.post(
            endpoint,
            headers={**headers, "Idempotency-Key": "no-text-binding"},
            json=body,
        )
        assert rejected.status_code == 503
        assert rejected.json() == {"detail": "scene planning is not configured"}
        assert inference.scene_planning_operation("no-text-binding") is None
        assert inference._store.get_scene_planning_operation("no-text-binding") is None
        assert prompt_calls == []
        assert enqueue_calls == []


def _wait_for_generation_operation(
    client, project_id: str, operation_key: str, timeout: float = 5.0
) -> dict:
    deadline = time.monotonic() + timeout
    endpoint = f"/api/projects/{project_id}/generation-operations/{operation_key}"
    operation = None
    while time.monotonic() < deadline:
        response = client.get(endpoint)
        assert response.status_code == 200
        operation = response.json()
        if operation.get("execution_status") in {"succeeded", "failed", "canceled"}:
            return operation
        time.sleep(0.02)
    raise AssertionError(
        "generation operation did not reach a terminal state: "
        f"{None if operation is None else operation.get('execution_status')}"
    )


def _scene_generation_with_artifact(client, csrf: str) -> tuple[dict, dict, dict]:
    headers = {"Origin": ORIGIN, "X-CSRF-Token": csrf}
    project, character = _project_and_character(client, csrf)
    project_id = project["project_id"]
    created = client.post(
        f"/api/projects/{project_id}/scenes",
        headers={**headers, "Idempotency-Key": str(uuid4())},
        json={
            "character_id": character["character"]["character_id"],
            "character_revision_id": character["revision"]["revision_id"],
            "activity": "standing",
        },
    )
    assert created.status_code == 201
    scene = created.json()["scene"]
    operation_key = str(uuid4())
    accepted = client.post(
        f"/api/projects/{project_id}/scenes/{scene['scene_id']}/generations",
        headers={**headers, "Idempotency-Key": operation_key},
        json={
            "scene_revision_id": created.json()["revision"]["revision_id"],
            "preview_digest": created.json()["preview_digest"],
        },
    )
    assert accepted.status_code == 202
    assert accepted.json()["durable_admission"] is True
    generated = _wait_for_generation_operation(client, project_id, operation_key)
    return project, scene, generated


def test_generation_operation_lookup_preserves_owner_key_and_nullable_fallback(
    tmp_path,
) -> None:
    with _client(tmp_path, adapter=DeterministicCpuAdapter()) as client:
        csrf = _login(client)
        project, _, receipt = _scene_generation_with_artifact(client, csrf)
        service = client.app.state.service
        store = service._store
        project_id = project["project_id"]
        operation_key = receipt["operation_key"]

        operation = service.get_scene_generation_operation(project_id, operation_key)
        assert operation is not None
        request_record, job = operation
        with store._connection(read_transaction=True) as connection:
            persisted = connection.execute(
                "SELECT web_owned, web_operation_key, idempotency_key "
                "FROM generation_jobs WHERE job_id = ?",
                (job.job_id,),
            ).fetchone()
        assert persisted is not None
        assert persisted["web_owned"] == 1
        assert persisted["web_operation_key"] == operation_key
        legacy_key = str(persisted["idempotency_key"])
        assert legacy_key != operation_key

        assert store.get_scene_generation_operation(
            project_id, legacy_key, web_owned=True
        ) is None
        assert store.get_scene_generation_operation(
            project_id, operation_key, web_owned=False
        ) is None
        other_project, _ = _project_and_character(client, csrf)
        assert store.get_scene_generation_operation(
            other_project["project_id"], operation_key, web_owned=True
        ) is None

        with store._connection(transaction=True) as connection:
            trigger = connection.execute(
                "SELECT sql FROM sqlite_master WHERE type = 'trigger' "
                "AND name = 'generation_web_identity_immutable'"
            ).fetchone()
            assert trigger is not None
            connection.execute("DROP TRIGGER generation_web_identity_immutable")
            connection.execute(
                "UPDATE generation_jobs SET web_operation_key = NULL WHERE job_id = ?",
                (job.job_id,),
            )
            connection.execute(trigger[0])

        legacy_operation = store.get_scene_generation_operation(
            project_id, legacy_key, web_owned=True
        )
        assert legacy_operation is not None
        assert legacy_operation[0].request_id == request_record.request_id
        assert legacy_operation[1].job_id == job.job_id
        assert store.get_scene_generation_operation(
            project_id, operation_key, web_owned=True
        ) is None
        assert store.get_scene_generation_operation(
            project_id, legacy_key, web_owned=False
        ) is None


def test_legacy_scene_generation_receipts_without_snapshots_remain_readable(
    tmp_path, monkeypatch,
) -> None:
    with _client(tmp_path, adapter=DeterministicCpuAdapter()) as client:
        csrf = _login(client)
        project, scene, accepted = _scene_generation_with_artifact(client, csrf)
        service = client.app.state.service
        operation_key = accepted["operation_key"]

        def legacy_record(record):
            return replace(
                record,
                request=replace(
                    record.request,
                    scene_preview_digest=None,
                    effective_scene_snapshot_json=None,
                ),
            )

        original_operation = service.get_scene_generation_operation

        def legacy_operation(project_id, key):
            result = original_operation(project_id, key)
            return None if result is None else (legacy_record(result[0]), result[1])

        original_history = service.list_scene_generations

        def legacy_history(project_id, scene_id):
            return tuple(
                (legacy_record(record), job)
                for record, job in original_history(project_id, scene_id)
            )

        original_provenance = service.get_scene_generation_provenance

        def legacy_provenance(job_id):
            provenance = dict(original_provenance(job_id))
            provenance.pop("preview_digest", None)
            provenance.pop("effective_scene_snapshot", None)
            return provenance

        monkeypatch.setattr(service, "get_scene_generation_operation", legacy_operation)
        monkeypatch.setattr(service, "list_scene_generations", legacy_history)
        monkeypatch.setattr(service, "get_scene_generation_provenance", legacy_provenance)

        receipt = client.get(
            f"/api/projects/{project['project_id']}/generation-operations/{operation_key}"
        )
        assert receipt.status_code == 200
        assert receipt.json()["effective_scene_snapshot"] is None
        assert "preview_digest" not in receipt.json()

        history = client.get(
            f"/api/projects/{project['project_id']}/scenes/{scene['scene_id']}/generations"
        )
        assert history.status_code == 200
        assert len(history.json()) == 1
        assert history.json()[0]["effective_scene_snapshot"] is None
        assert "preview_digest" not in history.json()[0]


def test_generation_admission_returns_before_the_lifespan_worker_finishes(
    tmp_path, monkeypatch,
) -> None:
    adapter = DeterministicCpuAdapter()
    started = threading.Event()
    release = threading.Event()
    generate = adapter.generate

    def blocked_generate(plan, destination):
        started.set()
        if not release.wait(timeout=3):
            raise TimeoutError("test generation was not released")
        return generate(plan, destination)

    monkeypatch.setattr(adapter, "generate", blocked_generate)
    original_dispatch_status = SQLiteStore.web_claim_dispatch_status

    def dispatch_status_after_worker_claim(store, job_id, **kwargs):
        assert started.wait(timeout=2)
        return original_dispatch_status(store, job_id, **kwargs)

    monkeypatch.setattr(
        SQLiteStore,
        "web_claim_dispatch_status",
        dispatch_status_after_worker_claim,
    )
    with _client(tmp_path, adapter=adapter) as client:
        csrf = _login(client)
        headers = {"Origin": ORIGIN, "X-CSRF-Token": csrf}
        project, character = _project_and_character(client, csrf)
        created = client.post(
            f"/api/projects/{project['project_id']}/scenes",
            headers={**headers, "Idempotency-Key": str(uuid4())},
            json={
                "character_id": character["character"]["character_id"],
                "character_revision_id": character["revision"]["revision_id"],
                "activity": "standing",
            },
        )
        scene_id = created.json()["scene"]["scene_id"]
        operation_key = str(uuid4())
        generation_path = (
            f"/api/projects/{project['project_id']}/scenes/{scene_id}/generations"
        )
        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
            pending = pool.submit(
                client.post,
                generation_path,
                headers={**headers, "Idempotency-Key": operation_key},
            json={
                "scene_revision_id": created.json()["revision"]["revision_id"],
                "preview_digest": created.json()["preview_digest"],
            },
            )
            try:
                accepted = pending.result(timeout=0.5)
            except TimeoutError:
                release.set()
                pending.result(timeout=5)
                raise AssertionError("HTTP admission waited for image generation")
            try:
                assert started.wait(timeout=2)
                assert accepted.status_code == 202
                assert accepted.json()["durable_admission"] is True
                assert accepted.json()["execution_status"] == "running"
                assert accepted.json()["dispatch_state"] == "active"
                assert accepted.json()["operator_action_required"] is False
                operation = client.get(
                    f"/api/projects/{project['project_id']}/generation-operations/{operation_key}"
                )
                assert operation.json()["execution_status"] == "running"
                assert operation.json()["dispatch_state"] == "active"
            finally:
                release.set()

            deadline = time.monotonic() + 3
            operation = None
            while time.monotonic() < deadline:
                operation = client.get(
                    f"/api/projects/{project['project_id']}/generation-operations/{operation_key}"
                ).json()
                if operation.get("execution_status") == "succeeded":
                    break
                time.sleep(0.02)
            assert operation is not None
            assert operation["execution_status"] == "succeeded"


@pytest.mark.parametrize("key, neighbor", [(".", "..."), ("..", ".scene")])
def test_scene_planning_dot_segments_reject_only_new_starts(
    tmp_path, key, neighbor,
) -> None:
    operations: dict[str, dict] = {}
    enqueue_calls: list[tuple[str, str]] = []
    prompt_calls: list[dict] = []
    with _client(
        tmp_path,
        inference_service_factory=_planning_service_factory(
            operations, enqueue_calls, prompt_calls=prompt_calls
        ),
    ) as client:
        csrf = _login(client)
        project, character = _project_and_character(client, csrf)
        project_id = project["project_id"]
        character_id = character["character"]["character_id"]
        revision = character["revision"]
        endpoint = f"/api/projects/{project_id}/characters/{character_id}/scene-planning"
        headers = {"Origin": ORIGIN, "X-CSRF-Token": csrf, "Idempotency-Key": key}
        body = {
            "character_revision_id": revision["revision_id"],
            "mode": "director",
            "original_brief": "A quiet scene at dawn.",
        }

        rejected = client.post(endpoint, headers=headers, json=body)
        assert rejected.status_code == 422
        assert rejected.json() == {"detail": "scene planning operation key invalid"}
        assert operations == {}

        # An older client could already have a receipt under this exact key.
        operations[key] = {
            "job_id": "prior-planning-job",
            "status": "queued",
            "max_attempts": 2,
            "retry_eligible": False,
            "request_digest": "d" * 64,
            "marker": make_scene_planning_marker(
                project_id=project_id,
                character_id=character_id,
                character_revision_id=revision["revision_id"],
                character_revision_digest=revision["snapshot_digest"],
                mode=body["mode"],
                idempotency_key=key,
                intent_sha256=scene_planning_intent_sha256(
                    **body,
                    character_revision_digest=revision["snapshot_digest"],
                    turns=(),
                    active_proposal=None,
                    creator_edits={},
                ),
            ),
            "response": None,
        }
        replay = client.post(endpoint, headers=headers, json=body)
        assert replay.status_code == 200
        assert replay.json()["replayed"] is True
        assert replay.json()["operation"]["job_id"] == "prior-planning-job"
        conflict = client.post(
            endpoint, headers=headers, json={**body, "original_brief": "A new scene."}
        )
        assert conflict.status_code == 409
        assert conflict.json()["accepted"] is False
        assert prompt_calls == []
        assert enqueue_calls == []

        created = client.post(
            endpoint, headers={**headers, "Idempotency-Key": neighbor}, json=body
        )
        assert created.status_code == 202
        assert [k for k, _ in enqueue_calls] == [neighbor]


def test_scene_planning_enqueue_replays_after_character_head_advances(
    tmp_path,
) -> None:
    operations: dict[str, dict] = {}
    enqueue_calls: list[tuple[str, str]] = []
    with _client(
        tmp_path,
        inference_service_factory=_planning_service_factory(operations, enqueue_calls),
    ) as client:
        csrf = _login(client)
        project, created_character = _project_and_character(client, csrf)
        project_id = project["project_id"]
        character_id = created_character["character"]["character_id"]
        revision_id = created_character["revision"]["revision_id"]
        headers = {"Origin": ORIGIN, "X-CSRF-Token": csrf, "Idempotency-Key": "turn-1"}
        body = {
            "character_revision_id": revision_id,
            "mode": "director",
            "original_brief": "A quiet scene at dawn.",
            "turns": [],
            "active_proposal": None,
            "creator_edits": {},
        }
        endpoint = (
            f"/api/projects/{project_id}/characters/{character_id}/scene-planning"
        )

        first = client.post(endpoint, headers=headers, json=body)
        assert first.status_code == 202
        marker = first.json()["operation"]["marker"]
        assert marker["character_revision_id"] == revision_id

        advanced = client.post(
            f"/api/projects/{project_id}/characters/{character_id}/revisions",
            headers={**headers, "Idempotency-Key": "character-revision-2"},
            json={
                "expected_current_revision_id": revision_id,
                "attributes": [
                    {"key": "species", "value": "fox", "locked": True}
                ],
            },
        )
        assert advanced.status_code == 201

        rejected = client.post(
            endpoint, headers={**headers, "Idempotency-Key": "stale-new-turn"}, json=body
        )
        assert rejected.status_code == 409
        assert rejected.json() == {
            "accepted": False,
            "reason": "scene_planning_character_revision_stale",
            "detail": "character revision changed; refresh before planning",
        }
        absent = client.get(f"{endpoint}/operations/stale-new-turn")
        assert absent.status_code == 404
        assert absent.json() == {"detail": "scene planning operation not found"}
        assert "stale-new-turn" not in operations

        replay = client.post(endpoint, headers=headers, json=body)
        assert replay.status_code == 200
        assert replay.json()["replayed"] is True
        assert replay.json()["operation"]["marker"] == marker
        assert len(enqueue_calls) == 1


def test_scene_planning_rejects_malformed_history_before_consuming_operation_key(
    tmp_path,
) -> None:
    operations: dict[str, dict] = {}
    enqueue_calls: list[tuple[str, str]] = []
    with _client(
        tmp_path,
        inference_service_factory=_planning_service_factory(operations, enqueue_calls),
    ) as client:
        csrf = _login(client)
        project, created_character = _project_and_character(client, csrf)
        project_id = project["project_id"]
        character_id = created_character["character"]["character_id"]
        revision_id = created_character["revision"]["revision_id"]
        endpoint = (
            f"/api/projects/{project_id}/characters/{character_id}/scene-planning"
        )
        headers = {"Origin": ORIGIN, "X-CSRF-Token": csrf}
        body = {
            "character_revision_id": revision_id,
            "mode": "assisted",
            "original_brief": "Plan a quiet forest scene.",
            "turns": [],
            "active_proposal": None,
            "creator_edits": {},
        }
        operation_headers = {**headers, "Idempotency-Key": "valid-after-invalid"}

        odd_history = client.post(
            endpoint,
            headers=operation_headers,
            json={
                **body,
                "turns": [{"role": "assistant", "content": "previous result"}],
            },
        )
        assistant = {"role": "assistant", "content": "Which view?"}
        creator = {"role": "creator", "content": "Please change the camera."}
        creator_operation_metadata = client.post(
            endpoint,
            headers=operation_headers,
            json={
                **body,
                "turns": [assistant, {**creator, "operation_key": "forbidden-creator-key"}],
            },
        )

        assert odd_history.status_code == 422
        assert creator_operation_metadata.status_code == 422
        assert enqueue_calls == []
        assert "valid-after-invalid" not in operations

        valid = client.post(
            endpoint, headers=operation_headers, json={**body, "turns": [assistant, creator]}
        )

        assert valid.status_code == 202
        assert len(enqueue_calls) == 1
        assert "valid-after-invalid" in operations


def test_scene_planning_rejects_non_finite_nested_values_without_echo_or_enqueue(
    tmp_path,
) -> None:
    operations: dict[str, dict] = {}
    enqueue_calls: list[tuple[str, str]] = []
    with _client(
        tmp_path,
        inference_service_factory=_planning_service_factory(operations, enqueue_calls),
    ) as client:
        csrf = _login(client)
        project, character = _project_and_character(client, csrf)
        project_id = project["project_id"]
        character_id = character["character"]["character_id"]
        endpoint = (
            f"/api/projects/{project_id}/characters/{character_id}/scene-planning"
        )
        headers = {"Origin": ORIGIN, "X-CSRF-Token": csrf}
        body = {
            "character_revision_id": character["revision"]["revision_id"],
            "mode": "assisted",
            "original_brief": "Plan a quiet forest scene.",
            "turns": [],
            "active_proposal": None,
            "creator_edits": {},
        }
        invalid_body = json.dumps({
            **body,
            "active_proposal": {"unexpected": {"numeric_value": "FINITE_VALUE"}},
        }).replace(
            '"numeric_value": "FINITE_VALUE"',
            '"numeric_value": 1e400',
        )

        new_start = client.post(
            endpoint,
            headers={
                **headers,
                "Content-Type": "application/json",
                "Idempotency-Key": "non-finite-new-start",
            },
            content=invalid_body,
        )
        assert new_start.status_code == 422
        assert new_start.json() == {
            "detail": "scene planning input contains non-finite numbers"
        }
        assert "Infinity" not in new_start.text
        assert operations == {}
        assert enqueue_calls == []

        operation_key = "non-finite-replay"
        accepted = client.post(
            endpoint,
            headers={**headers, "Idempotency-Key": operation_key},
            json=body,
        )
        assert accepted.status_code == 202
        assert operation_key in operations
        assert len(enqueue_calls) == 1

        invalid_replay = client.post(
            endpoint,
            headers={
                **headers,
                "Content-Type": "application/json",
                "Idempotency-Key": operation_key,
            },
            content=invalid_body,
        )
        assert invalid_replay.status_code == 422
        assert invalid_replay.json() == {
            "detail": "scene planning input contains non-finite numbers"
        }
        assert "Infinity" not in invalid_replay.text
        assert set(operations) == {operation_key}
        assert len(enqueue_calls) == 1

        acceptance_endpoint = f"/api/projects/{project_id}/scene-planning/accept"
        acceptance_body = {
            **body,
            "character_id": character_id,
            "source_operation_key": operation_key,
            "proposal_index": 0,
            "activity": "FINITE_VALUE",
            "location": "a quiet trail",
            "camera": "wide view",
            "lighting": "soft morning light",
            "mood": "calm",
        }
        invalid_acceptance_body = json.dumps(acceptance_body).replace(
            '"activity": "FINITE_VALUE"',
            '"activity": 1e400',
        )
        assert '"activity": 1e400' in invalid_acceptance_body
        invalid_acceptance = client.post(
            acceptance_endpoint,
            headers={
                **headers,
                "Content-Type": "application/json",
                "Idempotency-Key": "non-finite-acceptance",
            },
            content=invalid_acceptance_body,
        )
        assert invalid_acceptance.status_code == 422
        assert invalid_acceptance.json() == {
            "detail": "scene planning input contains non-finite numbers"
        }
        assert "Infinity" not in invalid_acceptance.text
        assert client.app.state.scene_profiles.list_scenes(project_id) == ()
        assert set(operations) == {operation_key}
        assert len(enqueue_calls) == 1


def test_scene_planning_rejects_boolean_proposal_indices_at_api_boundary(tmp_path) -> None:
    operations: dict[str, dict] = {}
    enqueue_calls: list[tuple[str, str]] = []
    with _client(
        tmp_path,
        inference_service_factory=_planning_service_factory(operations, enqueue_calls),
    ) as client:
        csrf = _login(client)
        project, created_character = _project_and_character(client, csrf)
        project_id = project["project_id"]
        character_id = created_character["character"]["character_id"]
        revision = created_character["revision"]
        endpoint = (
            f"/api/projects/{project_id}/characters/{character_id}/scene-planning"
        )
        headers = {"Origin": ORIGIN, "X-CSRF-Token": csrf}
        refinement = _start_refinable_proposal(
            client, endpoint, headers, revision, operations, index=1
        )
        refinement_headers = {**headers, "Idempotency-Key": "boolean-refinement-index"}
        start = client.post(
            endpoint, headers=refinement_headers, json={**refinement, "proposal_index": True}
        )
        acceptance_endpoint = f"/api/projects/{project_id}/scene-planning/accept"
        acceptance_headers = {**headers, "Idempotency-Key": "boolean-acceptance-index"}
        acceptance_body = {
            "character_id": character_id,
            "character_revision_id": revision["revision_id"],
            "source_operation_key": refinement["proposal_source_operation_key"],
            "proposal_index": refinement["proposal_index"],
            **{
                key: refinement["active_proposal"][key]
                for key in ("activity", "location", "camera", "lighting", "mood")
            },
        }
        acceptance = client.post(
            acceptance_endpoint,
            headers=acceptance_headers,
            json={**acceptance_body, "proposal_index": True},
        )

        assert start.status_code == 422
        assert acceptance.status_code == 422
        assert len(enqueue_calls) == 1
        assert set(operations) == {refinement["proposal_source_operation_key"]}
        assert client.post(endpoint, headers=refinement_headers, json=refinement).status_code == 202
        assert client.post(
            acceptance_endpoint, headers=acceptance_headers, json=acceptance_body
        ).status_code == 201


def _start_refinable_proposal(client, endpoint, headers, revision, operations, *, index=0):
    source_key = "refinement-source"
    source = client.post(
        endpoint,
        headers={**headers, "Idempotency-Key": source_key},
        json={
            "character_revision_id": revision["revision_id"],
            "mode": "assisted",
            "original_brief": "Plan a quiet forest scene.",
            "turns": [],
            "active_proposal": None,
            "creator_edits": {},
        },
    )
    assert source.status_code == 202
    proposal = {
        "title": "Forest pause",
        "summary": "A quiet pause among the trees.",
        "theme": None,
        "fields": {
            "activity": "standing",
            "location": "forest",
            "camera": "wide view",
            "lighting": "soft light",
            "mood": "calm",
        },
    }
    proposal_response = {
        "status": "proposals",
        "message": "Choose a direction.",
        "proposals": [proposal, {**proposal, "title": "Forest lookout"}],
    }
    operations[source_key].update(
        status="succeeded",
        response=proposal_response,
    )

    selected = proposal_response["proposals"][index]
    return {
        "character_revision_id": revision["revision_id"],
        "mode": "assisted",
        "original_brief": "Plan a quiet forest scene.",
        "turns": [
            {
                "role": "assistant",
                "content": json.dumps(proposal_response),
                "operation_key": source_key,
            },
            {"role": "creator", "content": "Move the camera closer."},
        ],
        "active_proposal": {
            **selected["fields"],
            "title": selected["title"],
            "summary": selected["summary"],
            "theme": selected["theme"],
        },
        "proposal_source_operation_key": source_key,
        "proposal_index": index,
        "allowed_fields": ["camera"],
        "creator_edits": {},
    }


def test_scene_planning_replay_binds_refinement_target_and_allowlist(tmp_path) -> None:
    operations: dict[str, dict] = {}
    enqueue_calls: list[tuple[str, str]] = []
    with _client(
        tmp_path,
        inference_service_factory=_planning_service_factory(operations, enqueue_calls),
    ) as client:
        csrf = _login(client)
        project, created_character = _project_and_character(client, csrf)
        project_id = project["project_id"]
        character_id = created_character["character"]["character_id"]
        revision = created_character["revision"]
        endpoint = (
            f"/api/projects/{project_id}/characters/{character_id}/scene-planning"
        )
        headers = {"Origin": ORIGIN, "X-CSRF-Token": csrf}
        refinement = _start_refinable_proposal(client, endpoint, headers, revision, operations)
        first = client.post(
            endpoint,
            headers={**headers, "Idempotency-Key": "refinement-turn"},
            json=refinement,
        )

        tampered_fields = client.post(
            endpoint,
            headers={**headers, "Idempotency-Key": "tampered-fields"},
            json={
                **refinement,
                "active_proposal": {
                    **refinement["active_proposal"],
                    "location": "beach",
                },
            },
        )

        changed_target = client.post(
            endpoint,
            headers={**headers, "Idempotency-Key": "refinement-turn"},
            json={**refinement, "proposal_index": 1},
        )
        changed_allowlist = client.post(
            endpoint,
            headers={**headers, "Idempotency-Key": "refinement-turn"},
            json={**refinement, "allowed_fields": ["lighting"]},
        )

        assert first.status_code == 202
        assert tampered_fields.status_code == 409
        assert tampered_fields.json()["detail"] == (
            "Planning history was rejected before enqueue."
        )
        assert changed_target.status_code == 409
        assert changed_allowlist.status_code == 409
        assert len(enqueue_calls) == 2


@pytest.mark.parametrize(
    "status, mismatch",
    [(status, None) for status in (
        "queued", "blocked", "running", "succeeded", "failed", "canceled", "ambiguous"
    )] + [("running", "intent_sha256"), ("running", "job_id")],
)
def test_scene_planning_duplicate_at_admission_returns_stored_receipt(
    tmp_path, status, mismatch
) -> None:
    operations: dict[str, dict] = {}
    enqueue_calls: list[tuple[str, str]] = []
    with _client(
        tmp_path,
        inference_service_factory=_planning_service_factory(operations, enqueue_calls),
    ) as client:
        csrf = _login(client)
        project, character = _project_and_character(client, csrf)
        endpoint = (
            f"/api/projects/{project['project_id']}/characters/"
            f"{character['character']['character_id']}/scene-planning"
        )
        key = "overlapping-planning-start"
        headers = {"Origin": ORIGIN, "X-CSRF-Token": csrf, "Idempotency-Key": key}
        body = {
            "character_revision_id": character["revision"]["revision_id"],
            "mode": "director",
            "original_brief": "A quiet scene at dawn.",
        }
        inference = client.app.state.inference_service
        create = inference.enqueue

        def concurrent_start(operation_key, request, *, scene_planning_marker):
            # The other start won after this request's initial lookup.
            create(operation_key, request, scene_planning_marker=scene_planning_marker)
            operation = operations[operation_key]
            operation["status"] = status
            if status == "succeeded":
                operation["response"] = {"status": "refused", "reason": "Revise the brief."}
            if mismatch == "intent_sha256":
                operation["marker"]["intent_sha256"] = "f" * 64
            job_id = "other-job" if mismatch == "job_id" else operation["job_id"]
            return {"created": False, "job_id": job_id, "status": status}

        inference.enqueue = concurrent_start
        replay = client.post(endpoint, headers=headers, json=body)
        assert len(enqueue_calls) == 1
        if mismatch:
            assert replay.status_code == 409
            assert replay.json()["accepted"] is False
            assert "operation" not in replay.json()
            return
        receipt = client.get(f"{endpoint}/operations/{key}")
        assert replay.status_code == receipt.status_code == 200
        assert replay.json() == {
            "accepted": True,
            "replayed": True,
            "operation": receipt.json()["operation"],
        }
        assert replay.json()["operation"]["status"] == status


def test_scene_planning_enqueue_idempotency_conflict_returns_409(tmp_path) -> None:
    operations: dict[str, dict] = {}
    enqueue_calls: list[tuple[str, str]] = []
    with _client(
        tmp_path,
        inference_service_factory=_planning_service_factory(operations, enqueue_calls),
    ) as client:
        csrf = _login(client)
        project, created_character = _project_and_character(client, csrf)
        project_id = project["project_id"]
        character_id = created_character["character"]["character_id"]
        inference = client.app.state.inference_service

        def enqueue_conflict(_key, _request, *, scene_planning_marker):
            return {"status": "preflight_blocked", "reason": "idempotency_conflict"}

        inference.enqueue = enqueue_conflict
        response = client.post(
            f"/api/projects/{project_id}/characters/{character_id}/scene-planning",
            headers={
                "Origin": ORIGIN,
                "X-CSRF-Token": csrf,
                "Idempotency-Key": "conflicting-turn-key",
            },
            json={
                "character_revision_id": created_character["revision"]["revision_id"],
                "mode": "assisted",
                "original_brief": "Plan a quiet forest scene.",
                "turns": [],
                "active_proposal": None,
                "creator_edits": {},
            },
        )

        assert response.status_code == 409
        assert response.json() == {
            "accepted": False,
            "reason": "idempotency_conflict",
        }
        assert operations == {}
        assert enqueue_calls == []


def test_scene_planning_refinement_replays_authorized_changes_and_creator_edits(
    tmp_path,
) -> None:
    operations: dict[str, dict] = {}
    enqueue_calls: list[tuple[str, str]] = []
    with _client(
        tmp_path,
        inference_service_factory=_planning_service_factory(operations, enqueue_calls),
    ) as client:
        csrf = _login(client)
        project, created_character = _project_and_character(client, csrf)
        project_id = project["project_id"]
        character_id = created_character["character"]["character_id"]
        revision = created_character["revision"]
        endpoint = (
            f"/api/projects/{project_id}/characters/{character_id}/scene-planning"
        )
        headers = {"Origin": ORIGIN, "X-CSRF-Token": csrf}
        brief = "Plan a quiet forest scene."
        source_key = "proposal-source"
        source = client.post(
            endpoint,
            headers={**headers, "Idempotency-Key": source_key},
            json={
                "character_revision_id": revision["revision_id"],
                "mode": "assisted",
                "original_brief": brief,
                "turns": [],
                "active_proposal": None,
                "creator_edits": {},
            },
        )
        assert source.status_code == 202
        proposal_response = {
            "status": "proposals",
            "message": "Choose a direction.",
            "proposals": [
                {
                    "title": "Forest pause",
                    "summary": "A quiet pause among the trees.",
                    "theme": None,
                    "fields": {
                        "activity": "standing",
                        "location": "forest",
                        "camera": "wide view",
                        "lighting": "soft light",
                        "mood": "calm",
                    },
                }
            ],
        }
        operations[source_key].update(
            status="succeeded",
            response=proposal_response,
        )
        proposal = proposal_response["proposals"][0]
        fields = proposal["fields"]
        first_refinement_key = "camera-refinement"
        first_turn = {
            "character_revision_id": revision["revision_id"],
            "mode": "assisted",
            "original_brief": brief,
            "turns": [
                {
                    "role": "assistant",
                    "content": json.dumps(proposal_response),
                    "operation_key": source_key,
                },
                {"role": "creator", "content": "Bring the camera closer."},
            ],
            "active_proposal": {
                **fields,
                "title": proposal["title"],
                "summary": proposal["summary"],
                "theme": proposal["theme"],
            },
            "proposal_source_operation_key": source_key,
            "proposal_index": 0,
            "allowed_fields": ["camera"],
            "creator_edits": {"location": "woodland clearing"},
        }
        first = client.post(
            endpoint,
            headers={**headers, "Idempotency-Key": first_refinement_key},
            json=first_turn,
        )
        assert first.status_code == 202
        first_response = {
            "status": "refinement",
            "message": "Camera updated.",
            "changes": {"camera": "medium close-up"},
        }
        operations[first_refinement_key].update(
            status="succeeded",
            response=first_response,
        )

        second_turn = {
            **first_turn,
            "turns": [
                first_turn["turns"][0],
                first_turn["turns"][1],
                {
                    "role": "assistant",
                    "content": json.dumps(first_response),
                    "operation_key": first_refinement_key,
                },
                {"role": "creator", "content": "Keep the light soft."},
            ],
            "active_proposal": {
                **first_turn["active_proposal"],
                "location": "woodland clearing",
                "camera": "medium close-up",
            },
            "allowed_fields": ["lighting"],
            "creator_edits": {
                "location": "woodland clearing",
                "mood": "a quiet sense of discovery",
            },
        }
        operations[source_key]["status"] = "queued"
        pending_history = client.post(
            endpoint,
            headers={**headers, "Idempotency-Key": "pending-history-refinement"},
            json=second_turn,
        )
        assert pending_history.status_code == 409
        assert pending_history.json() == {
            "reason": "scene_planning_history_unavailable",
            "detail": "Planning history is not yet available; reconcile before retrying.",
        }
        assert "accepted" not in pending_history.json()
        assert "pending-history-refinement" not in operations
        assert len(enqueue_calls) == 2

        operations[source_key]["status"] = "succeeded"
        pending_history_replay = client.post(
            endpoint,
            headers={**headers, "Idempotency-Key": "pending-history-refinement"},
            json=second_turn,
        )
        assert pending_history_replay.status_code == 202
        assert pending_history_replay.json()["accepted"] is True
        assert len(enqueue_calls) == 3

        invalid_after_reload = {
            **second_turn,
            "active_proposal": {
                **second_turn["active_proposal"],
                "mood": "a quiet sense of discovery",
            },
        }
        invalid = client.post(
            endpoint,
            headers={**headers, "Idempotency-Key": "lighting-refinement"},
            json=invalid_after_reload,
        )

        assert invalid.status_code == 409
        assert invalid.json() == {
            "accepted": False,
            "reason": "scene_planning_history_rejected",
            "detail": "Planning history was rejected before enqueue.",
        }
        first_marker = first.json()["operation"]["marker"]
        assert "creator_edits" not in first_marker
        assert operations[first_refinement_key]["marker"]["creator_edits"] == {
            "location": "woodland clearing"
        }
        assert "lighting-refinement" not in operations
        assert len(enqueue_calls) == 3

        second = client.post(
            endpoint,
            headers={**headers, "Idempotency-Key": "lighting-refinement"},
            json=second_turn,
        )

        assert second.status_code == 202
        assert operations[first_refinement_key]["marker"]["creator_edits"] == {
            "location": "woodland clearing"
        }
        assert operations["lighting-refinement"]["marker"]["creator_edits"] == {
            "location": "woodland clearing",
            "mood": "a quiet sense of discovery",
        }
        assert len(enqueue_calls) == 4

        # A committed exact-key replay resolves before history reconstruction.
        operations.pop(source_key)
        replay = client.post(
            endpoint,
            headers={**headers, "Idempotency-Key": "lighting-refinement"},
            json=second_turn,
        )
        assert replay.status_code == 200
        assert replay.json()["replayed"] is True
        assert len(enqueue_calls) == 4


def test_failed_planning_turn_can_be_followed_by_backend_valid_creator_turn(
    tmp_path,
) -> None:
    operations: dict[str, dict] = {}
    enqueue_calls: list[tuple[str, str]] = []
    with _client(
        tmp_path,
        inference_service_factory=_planning_service_factory(operations, enqueue_calls),
    ) as client:
        csrf = _login(client)
        project, created_character = _project_and_character(client, csrf)
        project_id = project["project_id"]
        character_id = created_character["character"]["character_id"]
        revision = created_character["revision"]
        inference = client.app.state.inference_service
        inference.build_scene_planning_prompt = lambda **values: build_scene_planning_prompt(
            **values,
            count_rendered_tokens=lambda prompts: tuple(32 for _prompt in prompts),
            context_tokens=4096,
            output_tokens=512,
        )
        endpoint = (
            f"/api/projects/{project_id}/characters/{character_id}/scene-planning"
        )
        headers = {"Origin": ORIGIN, "X-CSRF-Token": csrf}
        original_brief = "Plan a quiet fox scene beside a trail."
        source_key = "failed-turn-source"
        source = {
            "status": "proposals",
            "message": "Choose a scene direction.",
            "proposals": [{
                "title": "Woodland pause",
                "summary": "The fox pauses beside the path.",
                "theme": "Quiet focus",
                "fields": {
                    "activity": "watching the trail",
                    "location": "woodland path",
                    "camera": "wide view",
                    "lighting": "soft afternoon light",
                    "mood": "calm",
                },
            }],
        }
        initial = client.post(
            endpoint,
            headers={**headers, "Idempotency-Key": source_key},
            json={
                "character_revision_id": revision["revision_id"],
                "mode": "assisted",
                "original_brief": original_brief,
                "turns": [],
                "active_proposal": None,
                "creator_edits": {},
            },
        )
        assert initial.status_code == 202
        operations[source_key].update(status="succeeded", response=source)
        active_proposal = {
            **source["proposals"][0]["fields"],
            "title": source["proposals"][0]["title"],
            "summary": source["proposals"][0]["summary"],
            "theme": source["proposals"][0]["theme"],
        }
        failed_instruction = "Put the fox beside the old stone marker."
        failed_body = {
            "character_revision_id": revision["revision_id"],
            "mode": "assisted",
            "original_brief": original_brief,
            "turns": [
                {"role": "assistant", "content": json.dumps(source), "operation_key": source_key},
                {"role": "creator", "content": failed_instruction},
            ],
            "active_proposal": active_proposal,
            "proposal_source_operation_key": source_key,
            "proposal_index": 0,
            "allowed_fields": ["camera"],
            "creator_edits": {"camera": "creator framing"},
        }
        failed = client.post(
            endpoint,
            headers={**headers, "Idempotency-Key": "failed-turn-operation"},
            json=failed_body,
        )
        assert failed.status_code == 202
        operations["failed-turn-operation"].update(
            status="failed",
            reason="runtime_failed",
            response=None,
        )

        follow_up_instruction = "Keep the camera low and the scene quiet."
        recovered_body = {
            **failed_body,
            "turns": [
                failed_body["turns"][0],
                {"role": "creator", "content": follow_up_instruction},
            ],
        }
        recovered = client.post(
            endpoint,
            headers={**headers, "Idempotency-Key": "valid-follow-up"},
            json=recovered_body,
        )

        assert recovered.status_code == 202
        assert [key for key, _prompt in enqueue_calls] == [
            source_key,
            "failed-turn-operation",
            "valid-follow-up",
        ]
        prompt = json.loads(enqueue_calls[-1][1])
        assert prompt["turns"][-1] == {
            "role": "creator",
            "content": follow_up_instruction,
        }
        assert all(turn["content"] != failed_instruction for turn in prompt["turns"])
        assert prompt["active_proposal"]["title"] == "Woodland pause"
        assert prompt["creator_edits"] == {"camera": "creator framing"}


def test_scene_planning_persisted_blocked_enqueue_has_replayable_acceptance(
    tmp_path, monkeypatch,
) -> None:
    operations: dict[str, dict] = {}
    enqueue_calls: list[tuple[str, str]] = []
    with _client(
        tmp_path,
        inference_service_factory=_planning_service_factory(operations, enqueue_calls),
    ) as client:
        csrf = _login(client)
        project, created_character = _project_and_character(client, csrf)
        project_id = project["project_id"]
        character_id = created_character["character"]["character_id"]
        revision = created_character["revision"]
        inference = client.app.state.inference_service

        def enqueue_blocked(operation_key, request, *, scene_planning_marker):
            enqueue_calls.append((operation_key, request.prompt))
            operations[operation_key] = {
                "job_id": "blocked-planning-job",
                "status": "blocked",
                "reason": "admission_blocked",
                "max_attempts": 2,
                "retry_eligible": False,
                "request_digest": "c" * 64,
                "marker": dict(scene_planning_marker),
                "response": None,
            }
            return {
                "status": "blocked",
                "reason": "admission_blocked",
                "job_id": "blocked-planning-job",
                "created": True,
            }

        monkeypatch.setattr(inference, "enqueue", enqueue_blocked)
        endpoint = (
            f"/api/projects/{project_id}/characters/{character_id}/scene-planning"
        )
        headers = {
            "Origin": ORIGIN,
            "X-CSRF-Token": csrf,
            "Idempotency-Key": "blocked-planning-turn",
        }
        body = {
            "character_revision_id": revision["revision_id"],
            "mode": "assisted",
            "original_brief": "Plan a quiet forest scene.",
            "turns": [],
            "active_proposal": None,
            "creator_edits": {},
        }

        first = client.post(endpoint, headers=headers, json=body)
        replay = client.post(endpoint, headers=headers, json=body)

        assert first.status_code == 202
        assert first.json()["accepted"] is True
        assert first.json()["operation"]["status"] == "blocked"
        assert replay.status_code == 200
        assert replay.json()["accepted"] is True
        assert replay.json()["replayed"] is True
        assert replay.json()["operation"]["status"] == "blocked"
        assert len(enqueue_calls) == 1


def test_scene_planning_denied_admission_replays_without_text_binding(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from media_generation.admission import evaluate_admission
    from media_generation.admission_store import PendingAdmission
    from media_generation.llama_cpp import InferenceKind
    from media_generation import inference_service as inference_service_module
    from test_inference_service import _admission, _configuration

    profile, demand = _admission(InferenceKind.TEXT, inventory_mode="local")
    denied = PendingAdmission(
        profile=profile,
        demand=demand,
        decision="denied",
        reason="capacity_denied",
        required_bytes=evaluate_admission(profile, demand).required_bytes,
    )
    dispatches: list[str] = []

    def factory(database_path, root):
        staging = root / "staging"
        staging.mkdir(mode=0o700, exist_ok=True)
        staging.chmod(0o700)
        planning_configuration = replace(
            _configuration(root / "runtime", profile), max_tokens=512
        )
        service = InferenceService(
            database_path=database_path,
            output_directory=staging,
            configurations_by_kind={
                InferenceKind.TEXT: planning_configuration
            },
            admission_profile=profile,
            workload_demand={InferenceKind.TEXT: demand},
        )
        monkeypatch.setattr(
            service,
            "build_scene_planning_prompt",
            lambda **values: ScenePlanningPrompt(
                prompt="synthetic planning input",
                turns=tuple(dict(turn) for turn in values["turns"]),
                trimmed_pairs=0,
                input_tokens=1,
            ),
        )
        monkeypatch.setattr(
            service,
            "_admission_for",
            lambda *_args, **_kwargs: denied,
        )
        return service

    monkeypatch.setattr(
        inference_service_module,
        "count_scene_planning_token_batch",
        lambda *_args, **_kwargs: [1],
    )
    monkeypatch.setattr(
        inference_service_module,
        "execute_invocation",
        lambda *_args, **_kwargs: dispatches.append("unexpected dispatch"),
    )

    with _client(tmp_path, inference_service_factory=factory) as client:
        csrf = _login(client)
        project, created_character = _project_and_character(client, csrf)
        project_id = project["project_id"]
        character_id = created_character["character"]["character_id"]
        revision = created_character["revision"]
        inference = client.app.state.inference_service
        endpoint = (
            f"/api/projects/{project_id}/characters/{character_id}/scene-planning"
        )
        operation_key = "persisted-denied-planning-turn"
        headers = {
            "Origin": ORIGIN,
            "X-CSRF-Token": csrf,
            "Idempotency-Key": operation_key,
        }
        body = {
            "character_revision_id": revision["revision_id"],
            "mode": "assisted",
            "original_brief": "Plan a quiet forest scene.",
            "turns": [],
            "active_proposal": None,
            "creator_edits": {},
        }

        first = client.post(endpoint, headers=headers, json=body)
        assert first.status_code == 202
        assert first.json()["operation"]["status"] == "blocked"

        inference.configurations_by_kind = {
            InferenceKind.VISION: _synthetic_runtime_configuration(
                tmp_path, "vision-only"
            )
        }
        assert InferenceKind.VISION in inference.configurations_by_kind
        assert not inference.has_scene_planning_text_binding

        fresh_headers = {**headers, "Idempotency-Key": "new-turn-without-text"}
        fresh = client.post(endpoint, headers=fresh_headers, json=body)
        replay = client.post(endpoint, headers=headers, json=body)
        status = client.get(
            f"{endpoint}/operations/{operation_key}",
        )
        intent_conflict = client.post(
            endpoint,
            headers=headers,
            json={**body, "original_brief": "A different synthetic brief."},
        )

        assert fresh.status_code == 503
        assert fresh.json() == {"detail": "scene planning is not configured"}
        assert inference._store.get_scene_planning_operation(
            "new-turn-without-text"
        ) is None
        assert replay.status_code == 200
        assert replay.json()["replayed"] is True
        assert replay.json()["operation"]["status"] == "blocked"
        assert status.status_code == 200
        assert status.json()["operation"]["status"] == "blocked"
        assert intent_conflict.status_code == 409
        assert intent_conflict.json()["accepted"] is False
        stored = inference._store.get_scene_planning_operation(operation_key)
        assert stored is not None
        admission = inference._store.inspect_admission(stored["job_id"])
        assert admission is not None
        assert admission.admission.decision == "denied"

    assert dispatches == []


@pytest.mark.parametrize("operation_key", ["queued-cancel-operation", "plan/1", "plan/1/retry"])
def test_scene_planning_cancel_route_returns_persisted_state_for_queued_operation(
    tmp_path, monkeypatch: pytest.MonkeyPatch, operation_key: str
) -> None:
    from media_generation.admission import evaluate_admission
    from media_generation.admission_store import PendingAdmission
    from media_generation.llama_cpp import InferenceKind
    from media_generation import inference_service as inference_service_module
    from test_inference_service import _admission, _configuration

    profile, demand = _admission(InferenceKind.TEXT, inventory_mode="local")
    queued = PendingAdmission(
        profile=profile,
        demand=demand,
        decision="queued",
        reason="synthetic capacity available",
        required_bytes=evaluate_admission(profile, demand).required_bytes,
    )
    cancel_calls: list[str] = []
    dispatches: list[str] = []

    def factory(database_path, root):
        staging = root / "staging"
        staging.mkdir(mode=0o700, exist_ok=True)
        staging.chmod(0o700)
        planning_configuration = replace(
            _configuration(root / "runtime", profile), max_tokens=512
        )
        service = InferenceService(
            database_path=database_path,
            output_directory=staging,
            configurations_by_kind={
                InferenceKind.TEXT: planning_configuration
            },
            admission_profile=profile,
            workload_demand={InferenceKind.TEXT: demand},
        )
        monkeypatch.setattr(
            service,
            "build_scene_planning_prompt",
            lambda **values: ScenePlanningPrompt(
                prompt="synthetic planning input",
                turns=tuple(dict(turn) for turn in values["turns"]),
                trimmed_pairs=0,
                input_tokens=1,
            ),
        )
        monkeypatch.setattr(
            service, "_admission_for", lambda *_args, **_kwargs: queued
        )
        original_cancel = service.cancel

        def record_cancel(job_id: str) -> dict[str, object]:
            cancel_calls.append(job_id)
            return original_cancel(job_id)

        service.cancel = record_cancel
        return service

    monkeypatch.setattr(
        inference_service_module,
        "count_scene_planning_token_batch",
        lambda *_args, **_kwargs: [1],
    )
    monkeypatch.setattr(
        inference_service_module,
        "execute_invocation",
        lambda *_args, **_kwargs: dispatches.append("unexpected dispatch"),
    )

    with _client(tmp_path, inference_service_factory=factory) as client:
        csrf = _login(client)
        headers = {"Origin": ORIGIN, "X-CSRF-Token": csrf}
        project, created_character = _project_and_character(client, csrf)
        project_id = project["project_id"]
        character_id = created_character["character"]["character_id"]
        revision = created_character["revision"]
        endpoint = (
            f"/api/projects/{project_id}/characters/{character_id}/scene-planning"
        )
        headers["Idempotency-Key"] = operation_key
        body = {
            "character_revision_id": revision["revision_id"],
            "mode": "assisted",
            "original_brief": "Plan a quiet forest scene.",
            "turns": [],
            "active_proposal": None,
            "creator_edits": {"camera": "Keep the ridge in frame."},
        }

        accepted = client.post(endpoint, headers=headers, json=body)
        assert accepted.status_code == 202
        assert accepted.json()["operation"]["status"] == "queued"

        operation_path = f"{endpoint}/operations/{quote(operation_key, safe='')}"
        assert client.get(operation_path).json()["operation"] == accepted.json()["operation"]
        retry = client.post(f"{operation_path}/retry", headers=headers)
        assert retry.status_code == 409
        assert retry.json()["detail"] == "scene planning operation is not retryable"
        canceled = client.post(f"{operation_path}/cancel", headers=headers)
        assert canceled.status_code == 200
        canceled_operation = canceled.json()["operation"]
        assert canceled_operation["job_id"] == accepted.json()["operation"]["job_id"]
        assert canceled_operation["status"] == "canceled"
        assert canceled_operation["cancellation_state"] == "acknowledged"
        assert "creator_edits" not in canceled_operation["marker"]
        assert client.get(operation_path).json()["operation"] == canceled_operation

        repeated_cancel = client.post(f"{operation_path}/cancel", headers=headers)
        assert repeated_cancel.status_code == 200
        assert repeated_cancel.json()["operation"] == canceled_operation
        assert cancel_calls == [canceled_operation["job_id"]] * 2
        assert dispatches == []


def test_scene_planning_context_overflow_prevents_enqueue(tmp_path, monkeypatch) -> None:
    operations: dict[str, dict] = {}
    enqueue_calls: list[tuple[str, str]] = []
    with _client(
        tmp_path,
        inference_service_factory=_planning_service_factory(operations, enqueue_calls),
    ) as client:
        csrf = _login(client)
        project, created_character = _project_and_character(client, csrf)
        inference = client.app.state.inference_service

        def overflow(**_values):
            raise ScenePlanningContextOverflow(input_tokens=3585, input_limit=3584)

        monkeypatch.setattr(inference, "build_scene_planning_prompt", overflow)
        response = client.post(
            f"/api/projects/{project['project_id']}/characters/"
            f"{created_character['character']['character_id']}/scene-planning",
            headers={
                "Origin": ORIGIN,
                "X-CSRF-Token": csrf,
                "Idempotency-Key": "overflow-before-enqueue",
            },
            json={
                "character_revision_id": created_character["revision"]["revision_id"],
                "mode": "assisted",
                "original_brief": "Keep the scene quiet.",
                "turns": [],
                "active_proposal": None,
                "creator_edits": {},
            },
        )

        assert response.status_code == 422
        assert response.json()["reason"] == "scene_planning_context_exceeded"
        assert enqueue_calls == []


def test_failed_planning_turn_can_be_followed_by_valid_creator_turn(tmp_path) -> None:
    operations: dict[str, dict] = {}
    enqueue_calls: list[tuple[str, str]] = []
    with _client(
        tmp_path,
        inference_service_factory=_planning_service_factory(operations, enqueue_calls),
    ) as client:
        csrf = _login(client)
        project, created_character = _project_and_character(client, csrf)
        project_id = project["project_id"]
        character_id = created_character["character"]["character_id"]
        revision = created_character["revision"]
        endpoint = (
            f"/api/projects/{project_id}/characters/{character_id}/scene-planning"
        )
        headers = {"Origin": ORIGIN, "X-CSRF-Token": csrf}
        base_body = {
            "character_revision_id": revision["revision_id"],
            "mode": "assisted",
            "original_brief": "Plan a quiet forest scene.",
            "turns": [],
            "active_proposal": None,
            "creator_edits": {},
        }
        first = client.post(
            endpoint,
            headers={**headers, "Idempotency-Key": "initial-plan"},
            json=base_body,
        )
        assert first.status_code == 202
        source_marker = first.json()["operation"]["marker"]
        proposal_response = {
            "status": "proposals",
            "message": "Choose a direction.",
            "proposals": [
                {
                    "title": "Forest pause",
                    "summary": "A quiet pause among the trees.",
                    "theme": None,
                    "fields": {
                        "activity": "standing",
                        "location": "forest",
                        "camera": "wide view",
                        "lighting": "soft light",
                        "mood": "calm",
                    },
                }
            ],
        }
        operations["initial-plan"].update(
            status="succeeded",
            response=proposal_response,
        )
        target = {
            "character_revision_id": revision["revision_id"],
            "mode": "assisted",
            "original_brief": base_body["original_brief"],
            "turns": [
                {
                    "role": "assistant",
                    "content": json.dumps(proposal_response),
                    "operation_key": "initial-plan",
                },
                {"role": "creator", "content": "This request failed."},
            ],
            "active_proposal": {
                "title": "Forest pause",
                "summary": "A quiet pause among the trees.",
                "theme": None,
                "activity": "standing",
                "location": "forest",
                "camera": "wide view",
                "lighting": "soft light",
                "mood": "calm",
            },
            "proposal_source_operation_key": "initial-plan",
            "proposal_index": 0,
            "allowed_fields": ["camera"],
            "creator_edits": {},
        }
        failed = client.post(
            endpoint,
            headers={**headers, "Idempotency-Key": "failed-turn"},
            json=target,
        )
        assert failed.status_code == 202
        operations["failed-turn"].update(status="failed", response=None)
        recovered = {
            **target,
            "turns": [
                target["turns"][0],
                {"role": "creator", "content": "A shorter new instruction."},
            ],
        }

        next_turn = client.post(
            endpoint,
            headers={**headers, "Idempotency-Key": "turn-after-failure"},
            json=recovered,
        )

        assert next_turn.status_code == 202
        assert len(enqueue_calls) == 3
        stored_source_marker = operations["initial-plan"]["marker"]
        assert "creator_edits" not in source_marker
        assert stored_source_marker["creator_edits"] == {}
        assert {
            key: value
            for key, value in stored_source_marker.items()
            if key != "creator_edits"
        } == source_marker


def test_refinement_output_cannot_change_fields_outside_submitted_allowlist(
    tmp_path,
) -> None:
    operations: dict[str, dict] = {}
    enqueue_calls: list[tuple[str, str]] = []
    with _client(
        tmp_path,
        inference_service_factory=_planning_service_factory(operations, enqueue_calls),
    ) as client:
        csrf = _login(client)
        project, created_character = _project_and_character(client, csrf)
        project_id = project["project_id"]
        character_id = created_character["character"]["character_id"]
        revision = created_character["revision"]
        source_key = "proposal-source"
        source_proposal = {
            "title": "Forest pause",
            "summary": "A quiet pause among the trees.",
            "theme": None,
            "fields": {
                "activity": "standing",
                "location": "forest",
                "camera": "wide view",
                "lighting": "soft light",
                "mood": "calm",
            },
        }
        source_response = {
            "status": "proposals",
            "message": "Choose a direction.",
            "proposals": [source_proposal],
        }
        operations[source_key] = {
            "job_id": "proposal-job",
            "status": "succeeded",
            "max_attempts": 2,
            "retry_eligible": False,
            "request_digest": "a" * 64,
            "marker": make_scene_planning_marker(
                project_id=project_id,
                character_id=character_id,
                character_revision_id=revision["revision_id"],
                character_revision_digest=revision["snapshot_digest"],
                mode="assisted",
                idempotency_key=source_key,
                intent_sha256="b" * 64,
            ),
            "response": source_response,
        }
        endpoint = (
            f"/api/projects/{project_id}/characters/{character_id}/scene-planning"
        )
        headers = {
            "Origin": ORIGIN,
            "X-CSRF-Token": csrf,
            "Idempotency-Key": "refinement-turn",
        }
        body = {
            "character_revision_id": revision["revision_id"],
            "mode": "assisted",
            "original_brief": "Plan a quiet forest scene.",
            "turns": [
                {
                    "role": "assistant",
                    "content": json.dumps(source_response),
                    "operation_key": source_key,
                },
                {"role": "creator", "content": "Change the camera."},
            ],
            "active_proposal": {
                "title": "Forest pause",
                "summary": "A quiet pause among the trees.",
                "theme": None,
                "activity": "standing",
                "location": "forest",
                "camera": "wide view",
                "lighting": "soft light",
                "mood": "calm",
            },
            "proposal_source_operation_key": source_key,
            "proposal_index": 0,
            "allowed_fields": ["camera"],
            "creator_edits": {},
        }
        mismatched_target = {
            **body,
            "active_proposal": {**body["active_proposal"], "title": "Different scene"},
        }
        rejected_target = client.post(
            endpoint,
            headers={**headers, "Idempotency-Key": "wrong-proposal-target"},
            json=mismatched_target,
        )
        assert rejected_target.status_code == 409
        assert rejected_target.json()["detail"] == "Planning history was rejected before enqueue."
        assert enqueue_calls == []

        missing_target = {**body, "proposal_source_operation_key": None}
        rejected = client.post(endpoint, headers=headers, json=missing_target)
        assert rejected.status_code == 422

        accepted = client.post(endpoint, headers=headers, json=body)
        assert accepted.status_code == 202
        operations["refinement-turn"].update(
            status="succeeded",
            response={
                "status": "refinement",
                "message": "Changed more than allowed.",
                "changes": {"camera": "close view", "location": "clearing"},
            },
        )
        receipt = client.get(
            f"{endpoint}/operations/refinement-turn",
            headers={"Origin": ORIGIN},
        )

        assert receipt.status_code == 200
        assert receipt.json()["operation"]["status"] == "failed"
        assert receipt.json()["operation"]["response"] is None
        assert receipt.json()["operation"]["reason"] == "scene_planning_refinement_not_authorized"


@pytest.mark.parametrize(
    "source_key",
    [".", "..", "plan source", "plan-雪", "p" * 200, "é" * 127 + "a"],
)
def test_scene_planning_acceptance_replay_after_head_advance_and_no_dispatch(
    tmp_path, monkeypatch, source_key,
) -> None:
    operations: dict[str, dict] = {}
    enqueue_calls: list[tuple[str, str]] = []
    with _client(
        tmp_path,
        inference_service_factory=_planning_service_factory(operations, enqueue_calls),
    ) as client:
        csrf = _login(client)
        project, created_character = _project_and_character(client, csrf)
        project_id = project["project_id"]
        character_id = created_character["character"]["character_id"]
        revision_id = created_character["revision"]["revision_id"]
        revision_digest = created_character["revision"]["snapshot_digest"]
        operations[source_key] = {
            "job_id": "planning-job-source",
            "status": "succeeded",
            "max_attempts": 2,
            "retry_eligible": False,
            "request_digest": "f" * 64,
            "marker": make_scene_planning_marker(
                project_id=project_id,
                character_id=character_id,
                character_revision_id=revision_id,
                character_revision_digest=revision_digest,
                mode="director",
                idempotency_key=source_key,
                intent_sha256="e" * 64,
            ),
            "response": {
                "status": "proposals",
                "proposals": [{"title": "Pause"}, {"title": "Alternate pause"}],
            },
        }
        headers = {"Origin": ORIGIN, "X-CSRF-Token": csrf, "Idempotency-Key": "accept-1"}
        body = {
            "character_id": character_id,
            "character_revision_id": revision_id,
            "source_operation_key": source_key,
            "proposal_index": 0,
            "activity": "x" * 4000,
            "location": "a quiet ridge",
            "camera": "wide view",
            "lighting": "soft gold dawn",
            "mood": "calm anticipation",
        }
        endpoint = f"/api/projects/{project_id}/scene-planning/accept"

        scene_profiles = client.app.state.scene_profiles
        over_limit = client.post(
            endpoint,
            headers=headers,
            json={**body, "activity": "x" * 4001},
        )
        assert over_limit.status_code == 422
        assert scene_profiles.list_scenes(project_id) == ()
        assert scene_profiles.get_operation(project_id, "accept-1") is None
        for invalid_source_key in ("p" * 201, "é" * 128):
            invalid_source_key_header = f"reject-source-{len(invalid_source_key)}"
            invalid_source_key_response = client.post(
                endpoint,
                headers={**headers, "Idempotency-Key": invalid_source_key_header},
                json={**body, "source_operation_key": invalid_source_key},
            )
            assert invalid_source_key_response.status_code == 422
            assert scene_profiles.get_operation(project_id, invalid_source_key_header) is None
            assert scene_profiles.list_scenes(project_id) == ()

        create_scene = scene_profiles.create_scene_with_replay
        lose_acknowledgment = True

        def commit_then_lose_response(**values):
            nonlocal lose_acknowledgment
            result = create_scene(**values)
            if values["operation_key"] == "accept-1" and lose_acknowledgment:
                lose_acknowledgment = False
                raise web.HTTPException(
                    status_code=503, detail="simulated lost acceptance response"
                )
            return result

        monkeypatch.setattr(
            scene_profiles,
            "create_scene_with_replay",
            commit_then_lose_response,
        )
        lost_response = client.post(endpoint, headers=headers, json=body)
        assert lost_response.status_code == 503
        committed_scenes = scene_profiles.list_scenes(project_id)
        assert len(committed_scenes) == 1
        scene_id = committed_scenes[0].scene_id
        committed_revisions = scene_profiles.list_revisions(project_id, scene_id)
        assert len(committed_revisions) == 1
        revision_scene_id = committed_revisions[0].revision_id

        alternate_body = {
            **body,
            "proposal_index": 1,
            "activity": "watching the valley",
            "location": "a sheltered valley",
        }
        alternate_headers = {**headers, "Idempotency-Key": "accept-2"}
        alternate_acceptance = client.post(
            endpoint, headers=alternate_headers, json=alternate_body
        )
        assert alternate_acceptance.status_code == 201
        assert alternate_acceptance.json()["replayed"] is False
        alternate_scene_id = alternate_acceptance.json()["scene"]["scene_id"]
        alternate_revision_id = alternate_acceptance.json()["revision"]["revision_id"]
        alternate_replay = client.post(
            endpoint, headers=alternate_headers, json=alternate_body
        )
        assert alternate_replay.status_code == 200
        assert alternate_replay.json()["replayed"] is True
        assert alternate_replay.json()["scene"]["scene_id"] == alternate_scene_id
        assert alternate_replay.json()["revision"]["revision_id"] == alternate_revision_id

        inference = client.app.state.inference_service
        inference.configurations_by_kind = {
            InferenceKind.VISION: _synthetic_runtime_configuration(
                tmp_path, "vision-only-acceptance"
            )
        }
        assert not inference.has_scene_planning_text_binding
        unavailable_headers = {**headers, "Idempotency-Key": "accept-without-text"}
        unavailable = client.post(
            endpoint, headers=unavailable_headers, json=body
        )
        assert unavailable.status_code == 503
        assert unavailable.json() == {"detail": "scene planning is not configured"}
        assert scene_profiles.get_operation(project_id, "accept-without-text") is None
        assert len(scene_profiles.list_scenes(project_id)) == 2

        advanced = client.post(
            f"/api/projects/{project_id}/characters/{character_id}/revisions",
            headers={**headers, "Idempotency-Key": "character-revision-2"},
            json={
                "expected_current_revision_id": revision_id,
                "attributes": [
                    {"key": "species", "value": "fox", "locked": True}
                ],
            },
        )
        assert advanced.status_code == 201

        replay = client.post(endpoint, headers=headers, json=body)
        assert replay.status_code == 200
        assert replay.json()["replayed"] is True
        assert replay.json()["scene"]["scene_id"] == scene_id
        assert replay.json()["revision"]["revision_id"] == revision_scene_id

        alternate_replay_after_advance = client.post(
            endpoint, headers=alternate_headers, json=alternate_body
        )
        assert alternate_replay_after_advance.status_code == 200
        assert alternate_replay_after_advance.json()["replayed"] is True
        assert alternate_replay_after_advance.json()["scene"]["scene_id"] == alternate_scene_id
        assert alternate_replay_after_advance.json()["revision"]["revision_id"] == alternate_revision_id
        persisted_alternate_revisions = scene_profiles.list_revisions(
            project_id, alternate_scene_id
        )
        assert len(persisted_alternate_revisions) == 1
        persisted_alternate_revision = persisted_alternate_revisions[0]
        assert (
            persisted_alternate_revision.activity,
            persisted_alternate_revision.location,
            persisted_alternate_revision.camera,
            persisted_alternate_revision.lighting,
            persisted_alternate_revision.mood,
        ) == tuple(
            alternate_body[field]
            for field in ("activity", "location", "camera", "lighting", "mood")
        )
        assert persisted_alternate_revision.character_binding.to_dict() == {
            "project_id": project_id,
            "character_id": character_id,
            "revision_id": revision_id,
            "revision_digest": revision_digest,
        }
        locked_species = next(
            attribute
            for attribute in created_character["revision"]["attributes"]
            if attribute["key"] == "species"
        )
        assert locked_species == {"key": "species", "value": "fox", "locked": True}

        changed_proposal_identity = client.post(
            endpoint,
            headers=headers,
            json={**body, "proposal_index": 1},
        )
        assert changed_proposal_identity.status_code == 409
        stale_new = client.post(
            endpoint,
            headers={**headers, "Idempotency-Key": "accept-3"},
            json=body,
        )
        assert stale_new.status_code == 409
        scenes = client.app.state.scene_profiles.list_scenes(project_id)
        assert len(scenes) == 2
        assert {scene.scene_id for scene in scenes} == {scene_id, alternate_scene_id}
        assert client.app.state.service.list_scene_generations(project_id, scene_id) == ()
        assert client.app.state.service.list_scene_generations(project_id, alternate_scene_id) == ()


@pytest.mark.parametrize(
    ("transition", "expected_status"),
    [
        ("running", 200),
        ("succeeded", 200),
        ("ambiguous", 200),
        ("not_found", 404),
        ("missing_receipt", 404),
        ("changed_scope", 404),
        ("changed_job", 409),
        ("wrong_ack_job", 409),
        ("unknown_ack", 503),
    ],
)
def test_scene_planning_retry_requires_the_same_persisted_operation(
    tmp_path, monkeypatch, transition, expected_status,
) -> None:
    operations: dict[str, dict] = {}
    enqueue_calls: list[tuple[str, str]] = []
    with _client(
        tmp_path,
        inference_service_factory=_planning_service_factory(operations, enqueue_calls),
    ) as client:
        csrf = _login(client)
        project, character = _project_and_character(client, csrf)
        endpoint = (
            f"/api/projects/{project['project_id']}/characters/"
            f"{character['character']['character_id']}/scene-planning"
        )
        key = "retry-turn"
        headers = {"Origin": ORIGIN, "X-CSRF-Token": csrf}
        start = client.post(
            endpoint,
            headers={**headers, "Idempotency-Key": key},
            json={
                "character_revision_id": character["revision"]["revision_id"],
                "mode": "director",
                "original_brief": "A quiet morning.",
            },
        )
        assert start.status_code == 202
        operation = operations[key]
        operation.update(status="failed", retry_eligible=True)
        job_id = operation["job_id"]
        retries = []

        def retry(operation_key):
            retries.append(operation_key)
            if transition == "not_found":
                return {"status": "not_found"}
            if transition == "unknown_ack":
                return {"status": "unknown", "job_id": job_id}
            if transition == "wrong_ack_job":
                return {"status": "queued", "job_id": "other-job"}
            if transition == "missing_receipt":
                del operations[key]
            elif transition == "changed_scope":
                operations[key] = {
                    **operation,
                    "marker": {**operation["marker"], "project_id": "other-project"},
                }
            elif transition == "changed_job":
                operations[key] = {**operation, "job_id": "other-job"}
            else:
                # The worker may advance the job before the web route reads it.
                operations[key] = {**operation, "status": transition, "retry_eligible": False}
                if transition == "succeeded":
                    operations[key]["response"] = {
                        "status": "clarification", "question": "Where is the scene?",
                    }
            return {"status": "queued", "job_id": job_id}

        monkeypatch.setattr(
            client.app.state.inference_service, "retry_scene_planning_operation", retry
        )
        path = f"{endpoint}/operations/{key}"
        result = client.post(f"{path}/retry", headers=headers)
        assert result.status_code == expected_status
        if expected_status == 200:
            assert result.json() == client.get(path).json()
            assert result.json()["operation"]["status"] == transition
        else:
            assert "operation" not in result.json()
        assert retries == [key]
        assert len(enqueue_calls) == 1


@pytest.mark.parametrize("operation_key", ["project-a-planning-operation", "plan/1/cancel"])
def test_scene_planning_operation_routes_enforce_project_and_character_association(
    tmp_path, monkeypatch, operation_key: str,
) -> None:
    operations: dict[str, dict] = {}
    enqueue_calls: list[tuple[str, str]] = []
    retry_calls: list[str] = []
    cancel_calls: list[str] = []
    with _client(
        tmp_path,
        inference_service_factory=_planning_service_factory(operations, enqueue_calls),
    ) as client:
        csrf = _login(client)
        headers = {"Origin": ORIGIN, "X-CSRF-Token": csrf}
        project_a, created_character = _project_and_character(client, csrf)
        project_b = client.post(
            "/api/projects", headers=headers, json={"name": "Second scene project"}
        ).json()
        character_id = created_character["character"]["character_id"]
        revision = created_character["revision"]
        linked = client.post(
            f"/api/projects/{project_b['project_id']}/characters/{character_id}/association",
            headers=headers,
        )
        assert linked.status_code == 200

        operations[operation_key] = {
            "job_id": "project-a-planning-job",
            "status": "failed",
            "max_attempts": 2,
            "retry_eligible": True,
            "request_digest": "d" * 64,
            "marker": make_scene_planning_marker(
                project_id=project_a["project_id"],
                character_id=character_id,
                character_revision_id=revision["revision_id"],
                character_revision_digest=revision["snapshot_digest"],
                mode="assisted",
                idempotency_key=operation_key,
                intent_sha256="e" * 64,
                creator_edits={"camera": "Synthetic creator framing."},
            ),
            "response": None,
        }
        inference = client.app.state.inference_service

        def retry_lookup(key: str) -> dict:
            retry_calls.append(key)
            return operations[key]

        def retry_execution(job_id, timestamp):
            assert job_id == operations[operation_key]["job_id"]
            operations[operation_key] = {
                **operations[operation_key], "status": "queued", "retry_eligible": False,
            }
            return True

        def cancel(job_id: str) -> dict:
            cancel_calls.append(job_id)
            return {"job_id": job_id, "status": "canceled"}

        monkeypatch.setattr(inference._store, "get_scene_planning_operation", retry_lookup)
        monkeypatch.setattr(inference._store, "retry_execution", retry_execution)
        monkeypatch.setattr(inference, "cancel", cancel)

        path_a = (
            f"/api/projects/{project_a['project_id']}/characters/{character_id}"
            f"/scene-planning/operations/{quote(operation_key, safe='')}"
        )
        path_b = (
            f"/api/projects/{project_b['project_id']}/characters/{character_id}"
            f"/scene-planning/operations/{quote(operation_key, safe='')}"
        )
        status_operation = client.get(path_a).json()["operation"]
        assert "creator_edits" not in status_operation["marker"]
        retry = client.post(f"{path_a}/retry", headers=headers)
        assert retry.status_code == 200
        retry_operation = retry.json()["operation"]
        assert retry_operation == client.get(path_a).json()["operation"]
        assert retry_operation == {**status_operation, "status": "queued", "retry_eligible": False}
        assert "creator_edits" not in retry_operation["marker"]
        cancel_operation = client.post(f"{path_a}/cancel", headers=headers).json()["operation"]
        assert "creator_edits" not in cancel_operation.get("marker", {})
        assert operations[operation_key]["marker"]["creator_edits"] == {
            "camera": "Synthetic creator framing."
        }
        assert retry_calls == [operation_key]
        assert cancel_calls == [operations[operation_key]["job_id"]]
        assert client.get(path_b).status_code == 404
        assert client.post(f"{path_b}/retry", headers=headers).status_code == 404
        assert client.post(f"{path_b}/cancel", headers=headers).status_code == 404
        assert retry_calls == [operation_key]
        assert cancel_calls == [operations[operation_key]["job_id"]]


def test_scene_planning_operation_key_body_fields_enforce_utf8_byte_limit() -> None:
    valid_ascii_key = "k" * 200
    invalid_ascii_key = "k" * 201
    valid_multibyte_key = "é" * 127 + "a"
    invalid_multibyte_key = "é" * 128
    valid_untrimmed_key = " \tkey "
    assert len(valid_multibyte_key.encode("utf-8")) == 255
    assert len(invalid_multibyte_key.encode("utf-8")) == 256

    model_inputs = (
        (
            web._ScenePlanningTurnBody,
            {"role": "assistant", "content": "Synthetic proposal."},
            "operation_key",
        ),
        (
            web._ScenePlanningStartBody,
            {
                "character_revision_id": "revision-1",
                "mode": "assisted",
                "original_brief": "Synthetic brief.",
            },
            "proposal_source_operation_key",
        ),
        (
            web._ScenePlanningAcceptBody,
            {
                "character_id": "character-1",
                "character_revision_id": "revision-1",
                "proposal_index": 0,
                "activity": None,
                "location": None,
                "camera": None,
                "lighting": None,
                "mood": None,
            },
            "source_operation_key",
        ),
    )

    for model, base, field_name in model_inputs:
        for key in (valid_ascii_key, valid_multibyte_key, valid_untrimmed_key):
            body = model.model_validate({**base, field_name: key})
            assert getattr(body, field_name) == key
        for key in (invalid_ascii_key, invalid_multibyte_key):
            with pytest.raises(ValidationError):
                model.model_validate({**base, field_name: key})


def test_scene_planning_operation_routes_enforce_utf8_byte_limit(
    tmp_path, monkeypatch,
) -> None:
    operations: dict[str, dict] = {}
    enqueue_calls: list[tuple[str, str]] = []
    retry_calls: list[str] = []
    cancel_calls: list[str] = []
    with _client(
        tmp_path,
        inference_service_factory=_planning_service_factory(operations, enqueue_calls),
    ) as client:
        csrf = _login(client)
        project, created_character = _project_and_character(client, csrf)
        project_id = project["project_id"]
        character_id = created_character["character"]["character_id"]
        revision_id = created_character["revision"]["revision_id"]
        base_headers = {"Origin": ORIGIN, "X-CSRF-Token": csrf}
        endpoint = (
            f"/api/projects/{project_id}/characters/{character_id}/scene-planning"
        )
        body = {
            "character_revision_id": revision_id,
            "mode": "assisted",
            "original_brief": "A synthetic scene at dusk.",
            "turns": [],
            "active_proposal": None,
            "creator_edits": {},
        }
        boundary_key = "k" * 200
        invalid_header_key = "h" * 201
        invalid_path_key = "k" * 256
        invalid_multibyte_key = "é" * 128

        created = client.post(
            endpoint,
            headers={**base_headers, "Idempotency-Key": boundary_key},
            json=body,
        )
        assert created.status_code == 202
        assert len(enqueue_calls) == 1

        status_path = f"{endpoint}/operations/{boundary_key}"
        assert client.get(status_path).status_code == 200
        untrimmed_key = " planning-key "
        operations[untrimmed_key] = {
            "job_id": "planning-job-untrimmed-key",
            "status": "queued",
            "max_attempts": 2,
            "retry_eligible": False,
            "request_digest": "d" * 64,
            "marker": make_scene_planning_marker(
                project_id=project_id,
                character_id=character_id,
                character_revision_id=revision_id,
                character_revision_digest=created_character["revision"][
                    "snapshot_digest"
                ],
                mode="assisted",
                idempotency_key=untrimmed_key,
                intent_sha256="e" * 64,
                creator_edits={},
            ),
            "response": None,
        }
        assert (
            client.get(f"{endpoint}/operations/%20planning-key%20").status_code
            == 200
        )
        response = client.post(
            endpoint,
            headers={**base_headers, "Idempotency-Key": invalid_header_key},
            json=body,
        )
        assert response.status_code == 422
        assert client.get(f"{endpoint}/operations/{'u' * 255}").status_code == 404
        invalid_body_references = (
            {
                "turns": [
                    {
                        "role": "assistant",
                        "content": "Synthetic prior proposal.",
                        "operation_key": invalid_multibyte_key,
                    }
                ]
            },
            {"proposal_source_operation_key": invalid_multibyte_key},
        )
        for index, invalid_reference in enumerate(invalid_body_references):
            operation_key = f"invalid-body-reference-{index}"
            response = client.post(
                endpoint,
                headers={
                    **base_headers,
                    "Idempotency-Key": operation_key,
                },
                json={**body, **invalid_reference},
            )
            assert response.status_code == 422
            assert operation_key not in operations

        inference = client.app.state.inference_service

        def retry(key: str) -> dict:
            retry_calls.append(key)
            return operations[key]

        def cancel(job_id: str) -> dict:
            cancel_calls.append(job_id)
            return {"job_id": job_id, "status": "canceled"}

        monkeypatch.setattr(inference, "retry_scene_planning_operation", retry)
        monkeypatch.setattr(inference, "cancel", cancel)
        for route in (
            "",
            "/retry",
            "/cancel",
        ):
            for invalid_key in (invalid_path_key, invalid_multibyte_key):
                path = f"{endpoint}/operations/{invalid_key}{route}"
                response = (
                    client.get(path)
                    if not route
                    else client.post(path, headers=base_headers)
                )
                assert response.status_code == 422
        assert retry_calls == []
        assert cancel_calls == []
        assert len(enqueue_calls) == 1


@pytest.mark.parametrize("brief", ["", " \t\n", "\u2003"])
def test_scene_planning_rejects_blank_brief_before_enqueue(tmp_path, brief: str) -> None:
    operations: dict[str, dict] = {}
    enqueue_calls: list[tuple[str, str]] = []
    with _client(
        tmp_path,
        inference_service_factory=_planning_service_factory(operations, enqueue_calls),
    ) as client:
        csrf = _login(client)
        project, created_character = _project_and_character(client, csrf)
        project_id = project["project_id"]
        character_id = created_character["character"]["character_id"]
        endpoint = (
            f"/api/projects/{project_id}/characters/{character_id}/scene-planning"
        )
        response = client.post(
            endpoint,
            headers={
                "Origin": ORIGIN,
                "X-CSRF-Token": csrf,
                "Idempotency-Key": "blank-brief",
            },
            json={
                "character_revision_id": created_character["revision"]["revision_id"],
                "mode": "assisted",
                "original_brief": brief,
            },
        )
        assert response.status_code == 422
        assert enqueue_calls == []
        assert operations == {}


@pytest.mark.parametrize("error_type", ["string_unicode", "value_error"])
def test_scene_acceptance_validation_does_not_echo_invalid_text(tmp_path, error_type) -> None:
    with _client(tmp_path) as client:
        csrf = _login(client)
        project, _ = _project_and_character(client, csrf)
        project_id = project["project_id"]
        request = web.Request({
            "type": "http", "method": "POST", "headers": [],
            "path": f"/api/projects/{project_id}/scene-planning/accept",
        })
        issue = {
            "type": error_type, "loc": ("body", "activity"),
            "input": "synthetic field", "msg": "synthetic validation error",
        }
        if error_type == "value_error":
            issue["ctx"] = {"error": UnicodeEncodeError("utf-8", "x", 0, 1, "fixture")}
        handler = client.app.exception_handlers[web.RequestValidationError]
        response = asyncio.run(handler(request, web.RequestValidationError([issue])))
        assert response.status_code == 422
        assert json.loads(response.body) == {"detail": "invalid scene planning text"}
        assert client.app.state.scene_profiles.list_scenes(project_id) == ()


def test_scene_planning_rejects_unencodable_text_before_enqueue_and_replay(tmp_path) -> None:
    operations: dict[str, dict] = {}
    calls = []
    with _client(tmp_path, inference_service_factory=_planning_service_factory(operations, calls)) as client:
        csrf = _login(client)
        project, character = _project_and_character(client, csrf)
        project_id = project["project_id"]
        character_id = character["character"]["character_id"]
        path = f"/api/projects/{project_id}/characters/{character_id}/scene-planning"
        headers = {
            "Origin": ORIGIN, "X-CSRF-Token": csrf, "Content-Type": "application/json",
            "Idempotency-Key": "planning-text",
        }
        body = {
            "character_revision_id": character["revision"]["revision_id"],
            "mode": "director",
            "original_brief": "A quiet forest 🦊",
        }
        invalid = "synthetic-invalid-\ud800"
        for expected_status in (202, 200):
            for change in (
                {"original_brief": invalid},
                {"turns": [{"role": "assistant", "content": "Where?"},
                           {"role": "creator", "content": invalid}]},
                {"creator_edits": {"camera": invalid}},
            ):
                rejected = client.post(path, headers=headers, content=json.dumps({**body, **change}))
                assert rejected.status_code == 422
                assert "synthetic-invalid-" not in rejected.text
            assert len(calls) == (0 if expected_status == 202 else 1)
            assert client.post(path, headers=headers, json=body).status_code == expected_status
        assert len(calls) == 1


def test_scene_planning_preserves_nonblank_brief_for_replay_identity(
    tmp_path, monkeypatch,
) -> None:
    operations: dict[str, dict] = {}
    enqueue_calls: list[tuple[str, str]] = []
    with _client(
        tmp_path,
        inference_service_factory=_planning_service_factory(operations, enqueue_calls),
    ) as client:
        csrf = _login(client)
        project, created_character = _project_and_character(client, csrf)
        project_id = project["project_id"]
        character_id = created_character["character"]["character_id"]
        endpoint = (
            f"/api/projects/{project_id}/characters/{character_id}/scene-planning"
        )
        headers = {
            "Origin": ORIGIN,
            "X-CSRF-Token": csrf,
            "Idempotency-Key": "exact-brief-replay",
        }
        original_brief = "  A synthetic scene at dusk.  "
        runtime = client.get(f"/api/projects/{project_id}/scene-runtime").json()
        assert runtime["scene_planning_enabled"] is True
        body = {
            "character_revision_id": created_character["revision"]["revision_id"],
            "mode": "director",
            "original_brief": original_brief,
        }
        inference = client.app.state.inference_service
        observed_briefs: list[str] = []
        original_builder = inference.build_scene_planning_prompt

        def record_brief(**values):
            observed_briefs.append(values["original_brief"])
            return original_builder(**values)

        monkeypatch.setattr(inference, "build_scene_planning_prompt", record_brief)

        first = client.post(endpoint, headers=headers, json=body)
        replay = client.post(endpoint, headers=headers, json=body)
        changed = client.post(
            endpoint,
            headers=headers,
            json={**body, "original_brief": original_brief.strip()},
        )

        assert first.status_code == 202
        assert replay.status_code == 200
        assert changed.status_code == 409
        assert observed_briefs == [original_brief]
        assert len(enqueue_calls) == 1


def test_scene_planning_acceptance_rejects_locked_field_conflict_before_publication(
    tmp_path,
) -> None:
    operations: dict[str, dict] = {}
    enqueue_calls: list[tuple[str, str]] = []
    with _client(
        tmp_path,
        inference_service_factory=_planning_service_factory(operations, enqueue_calls),
    ) as client:
        csrf = _login(client)
        project, created_character = _project_and_character(client, csrf)
        project_id = project["project_id"]
        character_id = created_character["character"]["character_id"]
        original_revision = created_character["revision"]["revision_id"]
        headers = {"Origin": ORIGIN, "X-CSRF-Token": csrf}
        revised = client.post(
            f"/api/projects/{project_id}/characters/{character_id}/revisions",
            headers={**headers, "Idempotency-Key": "lock-location-revision"},
            json={
                "expected_current_revision_id": original_revision,
                "attributes": [
                    {"key": "species", "value": "fox", "locked": True},
                    {"key": "location", "value": "forest", "locked": True},
                ],
            },
        )
        assert revised.status_code == 201
        character_revision = revised.json()["revision"]

        source_key = "locked-field-planning-source"
        operations[source_key] = {
            "job_id": "locked-field-planning-job",
            "status": "succeeded",
            "max_attempts": 2,
            "retry_eligible": False,
            "request_digest": "d" * 64,
            "marker": make_scene_planning_marker(
                project_id=project_id,
                character_id=character_id,
                character_revision_id=character_revision["revision_id"],
                character_revision_digest=character_revision["snapshot_digest"],
                mode="assisted",
                idempotency_key=source_key,
                intent_sha256="e" * 64,
            ),
            "response": {
                "status": "proposals",
                "proposals": [{"title": "Beach visit"}],
            },
        }
        accepted = client.post(
            f"/api/projects/{project_id}/scene-planning/accept",
            headers={**headers, "Idempotency-Key": "locked-field-acceptance"},
            json={
                "character_id": character_id,
                "character_revision_id": character_revision["revision_id"],
                "source_operation_key": source_key,
                "proposal_index": 0,
                "activity": "walking",
                "location": "beach",
                "camera": "wide view",
                "lighting": "morning sun",
                "mood": "curious",
            },
        )

        assert accepted.status_code == 409
        assert client.app.state.scene_profiles.list_scenes(project_id) == ()
        assert client.app.state.scene_profiles.get_operation(
            project_id, "locked-field-acceptance"
        ) is None
        assert enqueue_calls == []


def test_generation_receipt_recovers_when_enqueue_raises_after_durable_admission(
    tmp_path, monkeypatch,
) -> None:
    adapter = DeterministicCpuAdapter()
    generation_started = threading.Event()
    release_generation = threading.Event()
    original_generate = adapter.generate

    def blocked_generate(plan, destination):
        generation_started.set()
        if not release_generation.wait(timeout=3):
            raise TimeoutError("test generation was not released")
        return original_generate(plan, destination)

    monkeypatch.setattr(adapter, "generate", blocked_generate)
    original_enqueue = GenerationService.enqueue
    persisted_admissions = []

    def enqueue_then_lose_acknowledgment(
        service, operation_key, request, *, max_attempts=None, workload_demand=None
    ):
        submission = original_enqueue(
            service,
            operation_key,
            request,
            max_attempts=max_attempts,
            workload_demand=workload_demand,
        )
        saved_request = service._store.get_request(submission.request_id)
        persisted_admissions.append(
            (operation_key, saved_request.request_digest, submission)
        )
        raise GenerationError("simulated acknowledgment loss after admission")

    monkeypatch.setattr(
        GenerationService, "enqueue", enqueue_then_lose_acknowledgment
    )
    original_dispatch_status = SQLiteStore.web_claim_dispatch_status

    def dispatch_status_after_worker_claim(store, job_id, **kwargs):
        assert generation_started.wait(timeout=2)
        return original_dispatch_status(store, job_id, **kwargs)

    monkeypatch.setattr(
        SQLiteStore,
        "web_claim_dispatch_status",
        dispatch_status_after_worker_claim,
    )

    with _client(tmp_path, adapter=adapter) as client:
        csrf = _login(client)
        headers = {"Origin": ORIGIN, "X-CSRF-Token": csrf}
        project, character = _project_and_character(client, csrf)
        created = client.post(
            f"/api/projects/{project['project_id']}/scenes",
            headers={**headers, "Idempotency-Key": str(uuid4())},
            json={
                "character_id": character["character"]["character_id"],
                "character_revision_id": character["revision"]["revision_id"],
                "activity": "standing",
            },
        )
        scene = created.json()["scene"]
        operation_key = str(uuid4())
        endpoint = (
            f"/api/projects/{project['project_id']}/scenes/{scene['scene_id']}"
            "/generations"
        )
        try:
            accepted = client.post(
                endpoint,
                headers={**headers, "Idempotency-Key": operation_key},
            json={
                "scene_revision_id": created.json()["revision"]["revision_id"],
                "preview_digest": created.json()["preview_digest"],
            },
            )
        finally:
            release_generation.set()

        assert accepted.status_code == 202
        receipt = accepted.json()
        assert len(persisted_admissions) == 1
        persisted_operation, request_digest, submission = persisted_admissions[0]
        assert persisted_operation == operation_key
        assert receipt["request_id"] == submission.request_id
        assert receipt["job_id"] == submission.job_id
        assert receipt["request_digest"] == request_digest
        assert receipt["operation_key"] == operation_key
        assert receipt["dispatch_state"] == "active"
        assert receipt["execution_status"] == "running"
        assert len(receipt["execution_provenance"]["attempts"]) == 1

        operation_endpoint = (
            f"/api/projects/{project['project_id']}/generation-operations/"
            f"{operation_key}"
        )
        operation = client.get(operation_endpoint)
        assert operation.status_code == 200
        assert operation.json()["request_id"] == receipt["request_id"]
        assert operation.json()["job_id"] == receipt["job_id"]
        history_endpoint = (
            f"/api/projects/{project['project_id']}/scenes/"
            f"{scene['scene_id']}/generations"
        )
        history = client.get(history_endpoint)
        assert history.status_code == 200
        assert len(history.json()) == 1
        assert history.json()[0]["request_id"] == receipt["request_id"]
        assert history.json()[0]["job_id"] == receipt["job_id"]
        assert len(history.json()[0]["execution_provenance"]["attempts"]) == 1


@pytest.mark.parametrize("entrypoint", ["direct", "http"])
def test_stale_scene_preview_race_reconciles_matching_operation(
    tmp_path, monkeypatch, entrypoint: str
) -> None:
    with _client(tmp_path) as client:
        csrf = _login(client)
        headers = {"Origin": ORIGIN, "X-CSRF-Token": csrf}
        project, character_document = _project_and_character(client, csrf)
        project_id = project["project_id"]
        service = client.app.state.service
        character_summary = character_document["character"]
        character = service._store.get_character_revision(
            project_id,
            character_summary["character_id"],
            character_document["revision"]["revision_id"],
        )
        scenes = SceneService(service._store)
        parent = scenes.create_scene(
            project_id=project_id,
            character_id=character.character_id,
            character_revision_id=character.revision_id,
            operation_key=f"{uuid4()}-parent-create",
            activity="walking",
        )
        child = scenes.create_scene(
            project_id=project_id,
            character_id=character.character_id,
            character_revision_id=character.revision_id,
            operation_key=f"{uuid4()}-child-create",
            parent_scene_id=parent.scene_id,
            activity_state=SceneFieldState.INHERIT,
        )
        preview, compiled_prompt = scenes.preview(project_id, child.scene_id, child.revision_id)
        operation_key = str(uuid4())
        prompt_override = "preserve this exact caller prompt"
        submitted_body = {
            "scene_revision_id": child.revision_id,
            "preview_digest": preview.snapshot_digest,
            "prompt_override": prompt_override,
            "seed": 71,
        }
        submitted_request = GenerationRequest(
            "caller prompt is resolved from the selected Scene",
            seed=71,
            reference_ids=tuple(item.artifact_id for item in character.references),
            reference_roles=tuple(item.role for item in character.references),
            character_binding=CharacterRevisionBinding(
                project_id,
                character.character_id,
                character.revision_id,
                character.snapshot_digest,
            ),
            prompt_override=prompt_override,
            scene_revision_binding=SceneRevisionBinding(
                project_id,
                child.scene_id,
                child.revision_id,
                child.snapshot_digest,
            ),
            scene_preview_digest=preview.snapshot_digest,
        )
        endpoint = (
            f"/api/projects/{project_id}/scenes/{child.scene_id}/generations"
        )
        entered_resolution = threading.Event()
        release_resolution = threading.Event()
        first_call_lock = threading.Lock()
        first_call = True
        original_resolve = GenerationService._resolve_scene_request

        def pause_first_resolution(service_instance, request):
            nonlocal first_call
            with first_call_lock:
                pause = first_call
                first_call = False
            if pause:
                entered_resolution.set()
                if not release_resolution.wait(timeout=5):
                    raise TimeoutError("the controlled Scene resolution was not released")
            return original_resolve(service_instance, request)

        monkeypatch.setattr(
            GenerationService, "_resolve_scene_request", pause_first_resolution
        )

        def submit_original_intent():
            if entrypoint == "direct":
                return service.enqueue(operation_key, submitted_request)
            return client.post(
                endpoint,
                headers={**headers, "Idempotency-Key": operation_key},
                json=submitted_body,
            )

        def assert_accepted(result):
            if entrypoint == "direct":
                return result.request_id, result.job_id
            assert result.status_code == 202
            receipt = result.json()
            return receipt["request_id"], receipt["job_id"]

        try:
            with concurrent.futures.ThreadPoolExecutor(max_workers=2) as workers:
                first = workers.submit(submit_original_intent)
                assert entered_resolution.wait(timeout=3)
                accepted = submit_original_intent()
                accepted_ids = assert_accepted(accepted)
                revised_parent = scenes.save_revision(
                    project_id=project_id,
                    scene_id=parent.scene_id,
                    expected_current_revision_id=parent.revision_id,
                    character_id=character.character_id,
                    character_revision_id=character.revision_id,
                    operation_key=f"{operation_key}-parent-revision",
                    activity="walking",
                )
                assert revised_parent.revision_id != parent.revision_id
                revised_preview, revised_prompt = scenes.preview(
                    project_id, child.scene_id, child.revision_id
                )
                assert revised_prompt == compiled_prompt
                assert revised_preview.snapshot_digest != preview.snapshot_digest
                release_resolution.set()
                recovered = first.result(timeout=5)
        finally:
            release_resolution.set()

        assert assert_accepted(recovered) == accepted_ids
        receipt = service.get_scene_generation_operation(project_id, operation_key)
        assert receipt is not None
        request_record, job = receipt
        snapshot = request_record.request.effective_scene_snapshot
        assert snapshot is not None
        assert snapshot["activity"] == "walking"
        assert snapshot["contributing_revisions"][1]["revision_id"] == parent.revision_id
        assert request_record.request.scene_preview_digest == preview.snapshot_digest
        assert request_record.request.effective_prompt == prompt_override
        assert job.resolved_prompt == prompt_override
        assert len(service._store.list_scene_generations(project_id, child.scene_id)) == 1


@pytest.mark.parametrize(
    "receipt_path",
    ["submission", "acknowledgment_loss", "operation_lookup", "generation_history"],
)
@pytest.mark.parametrize("publication_phase", ["dispatch", "provenance"])
def test_scene_generation_receipts_reconcile_publication_across_read_boundaries(
    tmp_path, monkeypatch, receipt_path: str, publication_phase: str,
) -> None:
    adapter = DeterministicCpuAdapter()
    generation_started = threading.Event()
    release_generation = threading.Event()
    publication_committed = threading.Event()
    force_publication = threading.Event()
    publication_forced = threading.Event()
    stale_provenance = []
    original_generate = adapter.generate

    def blocked_generate(plan, destination):
        generation_started.set()
        if not release_generation.wait(timeout=5):
            raise TimeoutError("test generation was not released")
        return original_generate(plan, destination)

    monkeypatch.setattr(adapter, "generate", blocked_generate)
    original_complete = SQLiteStore.complete_execution

    def complete_then_signal(store, *args, **kwargs):
        result = original_complete(store, *args, **kwargs)
        publication_committed.set()
        return result

    monkeypatch.setattr(SQLiteStore, "complete_execution", complete_then_signal)
    original_dispatch = SQLiteStore.web_claim_dispatch_status

    def publish_before_dispatch_read(store, job_id, **kwargs):
        if (
            publication_phase == "dispatch"
            and force_publication.is_set()
            and not publication_forced.is_set()
        ):
            assert generation_started.wait(timeout=2)
            release_generation.set()
            assert publication_committed.wait(timeout=5)
            publication_forced.set()
        return original_dispatch(store, job_id, **kwargs)

    monkeypatch.setattr(
        SQLiteStore, "web_claim_dispatch_status", publish_before_dispatch_read
    )
    original_provenance = GenerationService.get_scene_generation_provenance

    def publish_after_provenance_read(service, job_id):
        provenance = original_provenance(service, job_id)
        if (
            publication_phase == "provenance"
            and force_publication.is_set()
            and not publication_forced.is_set()
        ):
            stale_provenance.append(provenance)
            assert provenance["output"] is None
            assert generation_started.wait(timeout=2)
            release_generation.set()
            assert publication_committed.wait(timeout=5)
            publication_forced.set()
        return provenance

    monkeypatch.setattr(
        GenerationService,
        "get_scene_generation_provenance",
        publish_after_provenance_read,
    )
    original_enqueue = GenerationService.enqueue
    admissions = []

    def enqueue_once(
        service, operation_key, request, *, max_attempts=None, workload_demand=None
    ):
        submission = original_enqueue(
            service,
            operation_key,
            request,
            max_attempts=max_attempts,
            workload_demand=workload_demand,
        )
        admissions.append(submission)
        if receipt_path == "acknowledgment_loss":
            raise GenerationError("simulated acknowledgment loss after admission")
        return submission

    monkeypatch.setattr(GenerationService, "enqueue", enqueue_once)

    with _client(tmp_path, adapter=adapter) as client:
        csrf = _login(client)
        headers = {"Origin": ORIGIN, "X-CSRF-Token": csrf}
        project, character = _project_and_character(client, csrf)
        project_id = project["project_id"]
        created = client.post(
            f"/api/projects/{project_id}/scenes",
            headers={**headers, "Idempotency-Key": str(uuid4())},
            json={
                "character_id": character["character"]["character_id"],
                "character_revision_id": character["revision"]["revision_id"],
                "activity": "standing",
            },
        )
        assert created.status_code == 201
        scene = created.json()["scene"]
        operation_key = str(uuid4())
        generation_path = (
            f"/api/projects/{project_id}/scenes/{scene['scene_id']}/generations"
        )
        operation_path = (
            f"/api/projects/{project_id}/generation-operations/{operation_key}"
        )
        history_path = (
            f"/api/projects/{project_id}/scenes/{scene['scene_id']}/generations"
        )
        if receipt_path in {"submission", "acknowledgment_loss"}:
            force_publication.set()

        try:
            initial = client.post(
                generation_path,
                headers={**headers, "Idempotency-Key": operation_key},
            json={
                "scene_revision_id": created.json()["revision"]["revision_id"],
                "preview_digest": created.json()["preview_digest"],
            },
            )
            assert initial.status_code == 202
            assert admissions and admissions[0].artifact_id is None

            if receipt_path in {"operation_lookup", "generation_history"}:
                assert initial.json()["artifact_id"] is None
                force_publication.set()
                target = client.get(
                    operation_path
                    if receipt_path == "operation_lookup"
                    else history_path
                )
            else:
                target = initial
        finally:
            release_generation.set()

        assert publication_forced.is_set()
        if publication_phase == "provenance":
            assert len(stale_provenance) == 1
        if receipt_path == "generation_history":
            assert target.status_code == 200
            history = target.json()
            assert len(history) == 1
            receipt = history[0]
        else:
            if receipt_path in {"submission", "acknowledgment_loss"}:
                assert target.status_code == 202
            else:
                assert target.status_code == 200
            receipt = target.json()

        assert receipt["status"] == "succeeded"
        assert receipt["execution_status"] == "succeeded"
        assert receipt["dispatch_state"] == "terminal"
        assert isinstance(receipt["artifact_id"], str)
        assert receipt["execution_provenance"]["output"]["artifact_id"] == receipt["artifact_id"]
        assert len(receipt["execution_provenance"]["attempts"]) == 1
        assert (
            receipt["execution_provenance"]["output"]["attempt_id"]
            == receipt["execution_provenance"]["attempts"][0]["attempt_id"]
        )
        assert len(admissions) == 1
        assert receipt["operation_key"] == operation_key

        service = GenerationService(
            tmp_path / "application" / "studio.sqlite3",
            tmp_path / "media",
            adapter,
            web_owned=True,
        )
        persisted = service.get_scene_generation_operation(project_id, operation_key)
        assert persisted is not None
        request_record, job = persisted
        assert receipt["project_id"] == project_id
        assert receipt["scene_id"] == scene["scene_id"]
        assert receipt["scene_revision_id"] == created.json()["revision"]["revision_id"]
        assert receipt["request_id"] == request_record.request_id
        assert receipt["request_digest"] == request_record.request_digest
        assert receipt["job_id"] == job.job_id
        assert job.execution_status == "succeeded"
        assert job.artifact_id == receipt["artifact_id"]


def test_startup_retries_busy_recovery_before_claiming_queued_generation(
    tmp_path, monkeypatch,
) -> None:
    adapter = DeterministicCpuAdapter()
    generation_started = threading.Event()
    release_generation = threading.Event()
    original_generate = adapter.generate

    def blocked_generate(plan, destination):
        generation_started.set()
        assert release_generation.wait(timeout=3)
        return original_generate(plan, destination)

    monkeypatch.setattr(adapter, "generate", blocked_generate)
    monkeypatch.setattr(web, "WEB_WORKER_RESCAN_SECONDS", 0.02)
    busy_returned = threading.Event()
    allow_recovery = threading.Event()
    recovery_calls = 0

    def controlled_recovery(self, *, after_host_restart=False):
        nonlocal recovery_calls
        recovery_calls += 1
        if recovery_calls == 1:
            busy_returned.set()
            return {"status": "resource_busy"}
        assert allow_recovery.wait(timeout=3)
        return {"status": "complete"}

    monkeypatch.setattr(GenerationService, "recover", controlled_recovery)
    client = _client(tmp_path, adapter=adapter)
    service = GenerationService(
        tmp_path / "application" / "studio.sqlite3",
        tmp_path / "media",
        adapter,
        web_owned=True,
    )
    service.enqueue(str(uuid4()), GenerationRequest("queued before startup"))
    with client:
        try:
            assert busy_returned.wait(timeout=2)
            assert not generation_started.wait(timeout=0.1)

            allow_recovery.set()
            assert generation_started.wait(timeout=2)
        finally:
            allow_recovery.set()
            release_generation.set()

    assert recovery_calls >= 2


def test_scene_save_operation_receipt_and_revision_history_are_project_scoped(tmp_path) -> None:
    with _client(tmp_path) as client:
        csrf = _login(client)
        headers = {"Origin": ORIGIN, "X-CSRF-Token": csrf}
        project, character = _project_and_character(client, csrf)
        project_id = project["project_id"]
        first_key = str(uuid4())
        created = client.post(
            f"/api/projects/{project_id}/scenes",
            headers={**headers, "Idempotency-Key": first_key},
            json={
                "character_id": character["character"]["character_id"],
                "character_revision_id": character["revision"]["revision_id"],
                "activity": "walking",
            },
        )
        assert created.status_code == 201
        first = created.json()
        scene_id = first["scene"]["scene_id"]
        first_revision = first["revision"]
        assert first["compiled_prompt"] == "Character: species — fox\nActivity: walking"

        replay = client.post(
            f"/api/projects/{project_id}/scenes",
            headers={**headers, "Idempotency-Key": first_key},
            json={
                "character_id": character["character"]["character_id"],
                "character_revision_id": character["revision"]["revision_id"],
                "activity": "walking",
            },
        )
        assert replay.status_code == 200
        assert replay.json()["scene"]["scene_id"] == scene_id
        assert client.get(
            f"/api/projects/{project_id}/scene-operations/{first_key}"
        ).json()["revision"]["revision_id"] == first_revision["revision_id"]

        second_key = str(uuid4())
        updated = client.post(
            f"/api/projects/{project_id}/scenes/{scene_id}/revisions",
            headers={**headers, "Idempotency-Key": second_key},
            json={
                "expected_current_revision_id": first_revision["revision_id"],
                "character_id": character["character"]["character_id"],
                "character_revision_id": character["revision"]["revision_id"],
                "activity": "running",
            },
        )
        assert updated.status_code == 201
        revisions = client.get(
            f"/api/projects/{project_id}/scenes/{scene_id}/revisions"
        ).json()
        assert [item["revision_id"] for item in revisions] == [
            first_revision["revision_id"],
            updated.json()["revision"]["revision_id"],
        ]
        assert client.get(
            f"/api/projects/{uuid4()}/scenes/{scene_id}"
        ).status_code == 404


def test_scene_create_and_revision_replays_reject_changed_payloads(tmp_path) -> None:
    with _client(tmp_path) as client:
        csrf = _login(client)
        headers = {"Origin": ORIGIN, "X-CSRF-Token": csrf}
        project, character = _project_and_character(client, csrf)
        project_id = project["project_id"]
        scene_body = {
            "character_id": character["character"]["character_id"],
            "character_revision_id": character["revision"]["revision_id"],
            "activity": "walking",
        }
        create_key = str(uuid4())
        endpoint = f"/api/projects/{project_id}/scenes"
        created = client.post(
            endpoint,
            headers={**headers, "Idempotency-Key": create_key},
            json=scene_body,
        )
        assert created.status_code == 201
        replay = client.post(
            endpoint,
            headers={**headers, "Idempotency-Key": create_key},
            json=scene_body,
        )
        assert replay.status_code == 200
        assert replay.json()["revision"]["revision_id"] == created.json()["revision"]["revision_id"]
        conflict = client.post(
            endpoint,
            headers={**headers, "Idempotency-Key": create_key},
            json={**scene_body, "activity": "running"},
        )
        assert conflict.status_code == 409

        scene_id = created.json()["scene"]["scene_id"]
        first_revision_id = created.json()["revision"]["revision_id"]
        revision_body = {
            **scene_body,
            "expected_current_revision_id": first_revision_id,
        }
        revision_key = str(uuid4())
        revision_endpoint = f"{endpoint}/{scene_id}/revisions"
        revised = client.post(
            revision_endpoint,
            headers={**headers, "Idempotency-Key": revision_key},
            json=revision_body,
        )
        assert revised.status_code == 201
        revision_replay = client.post(
            revision_endpoint,
            headers={**headers, "Idempotency-Key": revision_key},
            json=revision_body,
        )
        assert revision_replay.status_code == 200
        assert revision_replay.json()["revision"]["revision_id"] == revised.json()["revision"]["revision_id"]
        revision_conflict = client.post(
            revision_endpoint,
            headers={**headers, "Idempotency-Key": revision_key},
            json={**revision_body, "activity": "flying"},
        )
        assert revision_conflict.status_code == 409
        revisions = client.get(f"{endpoint}/{scene_id}/revisions")
        assert len(revisions.json()) == 2
        assert len(client.get(endpoint).json()) == 1


def test_scene_reads_require_authentication_and_saves_require_origin_and_csrf(tmp_path) -> None:
    with _client(tmp_path) as client:
        assert client.get("/api/projects/proj_0123456789abcdef0123456789abcdef/scenes").status_code == 401

        csrf = _login(client)
        headers = {"Origin": ORIGIN, "X-CSRF-Token": csrf}
        project, character = _project_and_character(client, csrf)
        endpoint = f"/api/projects/{project['project_id']}/scenes"
        body = {
            "character_id": character["character"]["character_id"],
            "character_revision_id": character["revision"]["revision_id"],
            "activity": "walking",
        }
        missing_csrf = client.post(
            endpoint,
            headers={"Origin": ORIGIN, "Idempotency-Key": str(uuid4())},
            json=body,
        )
        assert missing_csrf.status_code == 403
        wrong_origin = client.post(
            endpoint,
            headers={
                **headers,
                "Origin": "https://untrusted.example",
                "Idempotency-Key": str(uuid4()),
            },
            json=body,
        )
        assert wrong_origin.status_code == 403
        assert client.get(endpoint).json() == []


def test_scene_planning_requires_auth_and_stays_unpersisted_without_service(
    tmp_path,
) -> None:
    with _client(tmp_path) as client:
        csrf = _login(client)
        project, created_character = _project_and_character(client, csrf)
        project_id = project["project_id"]
        character_id = created_character["character"]["character_id"]
        revision_id = created_character["revision"]["revision_id"]
        operation_key = "planning-disabled-operation"
        endpoint = (
            f"/api/projects/{project_id}/characters/{character_id}/scene-planning"
        )
        body = {
            "character_revision_id": revision_id,
            "mode": "assisted",
            "original_brief": "A quiet scene at dawn.",
            "turns": [],
            "active_proposal": None,
            "creator_edits": {},
        }
        database = tmp_path / "application" / "studio.sqlite3"

        def inference_request_count() -> int:
            with sqlite3.connect(f"file:{database}?mode=ro", uri=True) as connection:
                return int(
                    connection.execute(
                        "SELECT COUNT(*) FROM inference_requests"
                    ).fetchone()[0]
                )

        before = inference_request_count()

        client.cookies.clear()
        unauthenticated = client.post(
            endpoint,
            headers={"Origin": ORIGIN, "Idempotency-Key": operation_key},
            json=body,
        )
        assert unauthenticated.status_code == 401

        csrf = _login(client)
        unavailable = client.post(
            endpoint,
            headers={
                "Origin": ORIGIN,
                "X-CSRF-Token": csrf,
                "Idempotency-Key": operation_key,
            },
            json=body,
        )
        assert unavailable.status_code == 503
        assert inference_request_count() == before


def test_scene_runtime_exposes_only_safe_adapter_identity(tmp_path) -> None:
    with _client(tmp_path) as client:
        project, _character = _project_and_character(client, _login(client))
        response = client.get(
            f"/api/projects/{project['project_id']}/scene-runtime"
        )
        assert response.status_code == 200
        runtime = response.json()
        assert "prompt_formatter_version" not in runtime
        assert runtime == {
            "scene_planning_enabled": False,
            "adapter_id": "deterministic-cpu-png-v1",
            "display_name": "Deterministic CPU test adapter",
            "backend_prompt_template": "none",
            "applicable_prompt_transformation": "identity",
            "configuration_identity": {
                "candidate_id": None,
                "configuration_sha256": runtime["configuration_identity"]["configuration_sha256"],
            },
            "workload_limits": {
                "min_width": 1,
                "min_height": 1,
                "max_width": 256,
                "max_height": 256,
                "default_width": 64,
                "default_height": 64,
                "dimension_multiple": 1,
                "supports_references": True,
                "max_references": 4,
                "supports_editing": False,
                "max_source_images": 0,
                "supported_operations": ["generate"],
            },
        }
        assert runtime["configuration_identity"]["configuration_sha256"].startswith("sha256:")
        assert "configuration" not in runtime


def test_scene_runtime_uses_metal_default_only_when_supported(tmp_path, monkeypatch) -> None:
    with _client(tmp_path) as client:
        project, _character = _project_and_character(client, _login(client))
        service = client.app.state.service
        monkeypatch.setattr(service, "_supports_metal_scene_prompt_review", lambda: True)
        unsupported = client.get(
            f"/api/projects/{project['project_id']}/scene-runtime"
        ).json()
        assert unsupported["workload_limits"]["default_width"] is None
        assert unsupported["workload_limits"]["default_height"] is None
        monkeypatch.setattr(
            service.adapter,
            "capabilities",
            replace(
                service.adapter.capabilities,
                max_width=512,
                max_height=512,
                dimension_multiple=8,
            ),
        )
        metal = client.get(
            f"/api/projects/{project['project_id']}/scene-runtime"
        ).json()
        assert metal["workload_limits"]["default_width"] == 512
        assert metal["workload_limits"]["default_height"] == 512

        monkeypatch.setattr(service, "_supports_metal_scene_prompt_review", lambda: False)
        monkeypatch.setattr(service.adapter, "adapter_id", "unrecognized-adapter")
        unknown = client.get(
            f"/api/projects/{project['project_id']}/scene-runtime"
        ).json()
        assert unknown["workload_limits"]["default_width"] is None
        assert unknown["workload_limits"]["default_height"] is None


def test_scene_runtime_exposes_metal_prompt_formatter_version(
    tmp_path, monkeypatch
) -> None:
    with _client(tmp_path) as client:
        project, _character = _project_and_character(client, _login(client))
        service = client.app.state.service
        monkeypatch.setattr(
            service, "_supports_metal_scene_prompt_review", lambda: True
        )

        response = client.get(
            f"/api/projects/{project['project_id']}/scene-runtime"
        )

    assert response.status_code == 200
    assert response.json()["prompt_formatter_version"] == "metal-scene/v1"


def test_execution_provenance_uses_each_attempts_own_backend_resolution(
    tmp_path, monkeypatch,
) -> None:
    service = GenerationService(
        tmp_path / "studio.sqlite3",
        tmp_path / "media",
        DeterministicCpuAdapter(),
    )
    submission = service.enqueue(
        "attempt-specific-provenance",
        GenerationRequest("effective prompt", seed=7, width=8, height=8),
    )
    service.work()
    snapshot = service._store.get_provenance(submission.job_id)
    snapshot["adapter_id"] = "stable-diffusion-cpp"
    snapshot["attempts"] = [
        {"attempt_id": "attempt-old", "attempt_number": 1, "status": "failed"},
        {"attempt_id": "attempt-new", "attempt_number": 2, "status": "succeeded"},
    ]
    records = {
        "attempt-old": {
            "backend_kind": "stable-diffusion-cpp",
            "candidate_id": "sha256:" + "a" * 64,
            "resolved_digest": "b" * 64,
            "resolved": {
                "engine": {
                    "id": "sd-cpp",
                    "version": "old-runtime",
                    "build": "old-build",
                    "executable_sha256": "c" * 64,
                },
                "recipe": {"id": "old-recipe", "document_sha256": "d" * 64},
                "prompt": "old model-facing prompt",
                "seed": 41,
                "width": 512,
                "height": 512,
                "sampling": {"sampler": "Euler", "steps": 20},
                "conditioning": [
                    {
                        "artifact_id": "reference-old",
                        "role": "reference",
                        "content_sha256": "e" * 64,
                    }
                ],
                "argv": ["private-local-path"],
            },
        "observed": {
            "metal_diagnostics": {
                "schema": "media-generation.metal-diagnostics",
                "schema_version": 1,
                "capture_complete": True,
                "operation_compute_marker_seen": True,
                "fallback_marker_seen": False,
                "principal_compute_evidence": True,
                "classification": "operation_compute_marker",
            }
        },
        },
        "attempt-new": {
            "backend_kind": "stable-diffusion-cpp",
            "candidate_id": "sha256:" + "f" * 64,
            "resolved_digest": "1" * 64,
            "resolved": {
                "engine": {
                    "id": "sd-cpp",
                    "version": "new-runtime",
                    "build": "new-build",
                    "executable_sha256": "2" * 64,
                },
                "recipe": {"id": "new-recipe", "document_sha256": "3" * 64},
                "prompt": "new model-facing prompt",
                "seed": 42,
                "width": 512,
                "height": 512,
                "sampling": {"sampler": "Euler", "steps": 20},
                "conditioning": [
                    {
                        "artifact_id": "reference-new",
                        "role": "reference",
                        "content_sha256": "4" * 64,
                    }
                ],
            },
            "observed": {},
        },
    }
    monkeypatch.setattr(
        service._store,
        "get_provenance",
        lambda _job_id: snapshot,
    )
    monkeypatch.setattr(
        service._store,
        "get_backend_execution",
        lambda _job_id, attempt_id: records[attempt_id],
    )

    provenance = service.get_scene_generation_provenance(submission.job_id)

    assert provenance["effective_pre_transform_prompt"] == "effective prompt"
    assert provenance["output"]["artifact_id"] == snapshot["artifact"]["artifact_id"]
    assert provenance["output"]["sha256"] == service._store.get_artifact(
        snapshot["artifact"]["artifact_id"]
    ).sha256
    assert provenance["output"]["integrity_status"] == "ok"
    assert provenance["attempts"][0]["model_facing_prompt"] == "old model-facing prompt"
    assert provenance["attempts"][0]["metal_diagnostics"]["principal_compute_evidence"] is False
    assert provenance["attempts"][0]["metal_diagnostics"]["classification"] == "legacy_unverified"
    assert records["attempt-old"]["observed"]["metal_diagnostics"]["principal_compute_evidence"] is True
    assert provenance["attempts"][0]["candidate_id"] == "sha256:" + "a" * 64
    assert provenance["attempts"][0]["engine"]["version"] == "old-runtime"
    assert provenance["attempts"][0]["recipe"]["id"] == "old-recipe"
    assert provenance["attempts"][0]["parameters"]["seed"] == 41
    assert provenance["attempts"][0]["ordered_inputs"][0]["artifact_id"] == "reference-old"
    assert provenance["attempts"][1]["model_facing_prompt"] == "new model-facing prompt"
    assert provenance["attempts"][1]["candidate_id"] == "sha256:" + "f" * 64
    assert provenance["attempts"][1]["engine"]["version"] == "new-runtime"
    assert provenance["attempts"][1]["recipe"]["id"] == "new-recipe"
    assert provenance["attempts"][1]["parameters"]["seed"] == 42
    assert "argv" not in provenance["attempts"][0]
    assert "private-local-path" not in repr(provenance)


def test_generation_uses_saved_revision_exact_override_and_verified_artifact_route(tmp_path) -> None:
    override = "  Café 雪\r\nexact second line  "
    with _client(tmp_path) as client:
        csrf = _login(client)
        headers = {"Origin": ORIGIN, "X-CSRF-Token": csrf}
        project, character = _project_and_character(client, csrf)
        project_id = project["project_id"]
        character_id = character["character"]["character_id"]
        character_revision_id = character["revision"]["revision_id"]
        created = client.post(
            f"/api/projects/{project_id}/scenes",
            headers={**headers, "Idempotency-Key": str(uuid4())},
            json={
                "character_id": character_id,
                "character_revision_id": character_revision_id,
                "activity": "walking",
            },
        )
        assert created.status_code == 201
        scene = created.json()["scene"]
        saved_revision = created.json()["revision"]
        preview = created.json()
        assert preview["preview_digest"] == preview["effective_scene_snapshot"]["snapshot_digest"]
        assert preview["effective_scene_snapshot"]["activity"] == "walking"
        assert preview["effective_scene_snapshot"]["field_sources"]["activity"] == saved_revision["revision_id"]
        assert preview["effective_scene_snapshot"]["field_states"]["activity"] == "replace"
        changed = client.post(
            f"/api/projects/{project_id}/scenes/{scene['scene_id']}/revisions",
            headers={**headers, "Idempotency-Key": str(uuid4())},
            json={
                "expected_current_revision_id": saved_revision["revision_id"],
                "character_id": character_id,
                "character_revision_id": character_revision_id,
                "activity": "running",
            },
        )
        assert changed.status_code == 201

        operation_key = str(uuid4())
        generated = client.post(
            f"/api/projects/{project_id}/scenes/{scene['scene_id']}/generations",
            headers={**headers, "Idempotency-Key": operation_key},
            json={
                "scene_revision_id": saved_revision["revision_id"],
                "preview_digest": preview["preview_digest"],
                "prompt_override": override,
            },
        )
        assert generated.status_code == 202
        assert generated.json()["durable_admission"] is True
        result = _wait_for_generation_operation(client, project_id, operation_key)
        assert result["scene_revision_id"] == saved_revision["revision_id"]
        assert result["compiled_prompt"] == "Character: species — fox\nActivity: walking"
        assert result["preview_digest"] == preview["preview_digest"]
        assert result["effective_scene_snapshot"] == preview["effective_scene_snapshot"]
        assert result["prompt_override"] == override
        assert result["effective_prompt"] == override
        provenance = result["execution_provenance"]
        assert provenance["preview_digest"] == preview["preview_digest"]
        assert provenance["effective_scene_snapshot"] == preview["effective_scene_snapshot"]
        assert provenance["compiled_prompt"] == result["compiled_prompt"]
        assert provenance["effective_pre_transform_prompt"] == override
        assert provenance["attempts"][0]["backend_prompt_template"] == "none"
        assert provenance["attempts"][0]["model_facing_prompt"] is None
        assert type(provenance["attempts"][0]["parameters"]["seed"]) is int
        assert "argv" not in provenance["attempts"][0]
        assert "environment" not in provenance["attempts"][0]
        assert "raw_streams" not in provenance["attempts"][0]

        receipt = client.get(
            f"/api/projects/{project_id}/generation-operations/{operation_key}"
        )
        assert receipt.status_code == 200
        assert receipt.json()["effective_prompt"] == override
        assert receipt.json()["preview_digest"] == preview["preview_digest"]
        assert receipt.json()["effective_scene_snapshot"] == preview["effective_scene_snapshot"]
        history = client.get(
            f"/api/projects/{project_id}/scenes/{scene['scene_id']}/generations"
        )
        assert len(history.json()) == 1
        assert history.json()[0]["scene_revision_id"] == saved_revision["revision_id"]
        assert history.json()[0]["preview_digest"] == preview["preview_digest"]
        assert history.json()[0]["effective_scene_snapshot"] == preview["effective_scene_snapshot"]

        artifact_id = result["artifact_id"]
        image = client.get(
            f"/api/projects/{project_id}/scenes/{scene['scene_id']}"
            f"/artifacts/{artifact_id}/image"
        )
        assert image.status_code == 200
        assert image.headers["content-type"].startswith("image/png")
        assert "no-store" in image.headers["cache-control"]
        assert client.get(
            f"/api/projects/{uuid4()}/scenes/{scene['scene_id']}"
            f"/artifacts/{artifact_id}/image"
        ).status_code == 404
        other_scene = client.post(
            f"/api/projects/{project_id}/scenes",
            headers={**headers, "Idempotency-Key": str(uuid4())},
            json={
                "character_id": character_id,
                "character_revision_id": character_revision_id,
                "activity": "sleeping",
            },
        )
        assert other_scene.status_code == 201
        assert client.get(
            f"/api/projects/{project_id}/scenes/{other_scene.json()['scene']['scene_id']}"
            f"/artifacts/{artifact_id}/image"
        ).status_code == 404


def test_scene_artifact_route_rejects_missing_or_invalid_publication_integrity(tmp_path, monkeypatch) -> None:
    with _client(tmp_path) as client:
        csrf = _login(client)
        project, scene, generated = _scene_generation_with_artifact(client, csrf)
        service = client.app.state.service
        artifact_id = generated["artifact_id"]
        endpoint = (
            f"/api/projects/{project['project_id']}/scenes/{scene['scene_id']}"
            f"/artifacts/{artifact_id}/image"
        )
        original_lookup = service._store.publication_for_artifact
        publication = original_lookup(artifact_id)
        assert publication is not None

        monkeypatch.setattr(service._store, "publication_for_artifact", lambda _artifact_id: None)
        assert client.get(endpoint).status_code == 503

        invalid = dict(publication)
        invalid["artifact_json"] = "{}"
        monkeypatch.setattr(
            service._store,
            "publication_for_artifact",
            lambda _artifact_id: invalid,
        )
        assert client.get(endpoint).status_code == 503


def test_scene_artifact_reads_are_bounded_by_shared_transfer_slots(tmp_path, monkeypatch) -> None:
    with _client(tmp_path) as client:
        csrf = _login(client)
        project, scene, generated = _scene_generation_with_artifact(client, csrf)
        service = client.app.state.service
        original_read = service.get_scene_generation_image
        both_transfers_active = threading.Event()
        queued_transfer = threading.Event()
        release_transfers = threading.Event()
        active_lock = threading.Lock()
        active = 0
        maximum_active = 0

        def block_image_read(project_id: str, scene_id: str, artifact_id: str):
            nonlocal active, maximum_active
            with active_lock:
                active += 1
                maximum_active = max(maximum_active, active)
                if active == 2:
                    both_transfers_active.set()
            try:
                if not release_transfers.wait(timeout=5):
                    raise TimeoutError("test did not release Scene image reads")
                return original_read(project_id, scene_id, artifact_id)
            finally:
                with active_lock:
                    active -= 1

        monkeypatch.setattr(service, "get_scene_generation_image", block_image_read)
        slots = client.app.state.transfer_slots
        original_acquire = slots.acquire
        queued_acquisitions = 0

        async def observe_waiting_acquire() -> bool:
            nonlocal queued_acquisitions
            if slots.locked():
                queued_acquisitions += 1
                queued_transfer.set()
            return await original_acquire()

        monkeypatch.setattr(slots, "acquire", observe_waiting_acquire)
        endpoint = (
            f"/api/projects/{project['project_id']}/scenes/{scene['scene_id']}"
            f"/artifacts/{generated['artifact_id']}/image"
        )
        try:
            with concurrent.futures.ThreadPoolExecutor(max_workers=3) as workers:
                responses = [workers.submit(client.get, endpoint) for _ in range(3)]
                assert both_transfers_active.wait(timeout=5)
                assert queued_transfer.wait(timeout=5)
                release_transfers.set()
                results = [response.result(timeout=5) for response in responses]
        finally:
            release_transfers.set()

        assert [response.status_code for response in results] == [200, 200, 200]
        assert maximum_active == 2
        assert queued_acquisitions == 1
        assert slots._value == 2


def test_generation_idempotency_conflicts_do_not_return_or_create_a_receipt(tmp_path) -> None:
    with _client(tmp_path) as client:
        csrf = _login(client)
        headers = {"Origin": ORIGIN, "X-CSRF-Token": csrf}
        project, character = _project_and_character(client, csrf)
        project_id = project["project_id"]
        character_id = character["character"]["character_id"]
        character_revision_id = character["revision"]["revision_id"]
        created = client.post(
            f"/api/projects/{project_id}/scenes",
            headers={**headers, "Idempotency-Key": str(uuid4())},
            json={
                "character_id": character_id,
                "character_revision_id": character_revision_id,
                "activity": "walking",
            },
        )
        assert created.status_code == 201
        scene = created.json()["scene"]
        first_revision = created.json()["revision"]
        changed = client.post(
            f"/api/projects/{project_id}/scenes/{scene['scene_id']}/revisions",
            headers={**headers, "Idempotency-Key": str(uuid4())},
            json={
                "expected_current_revision_id": first_revision["revision_id"],
                "character_id": character_id,
                "character_revision_id": character_revision_id,
                "activity": "running",
            },
        )
        assert changed.status_code == 201
        second_revision = changed.json()["revision"]

        original = {
            "scene_revision_id": first_revision["revision_id"],
        "preview_digest": created.json()["preview_digest"],
            "prompt_override": "the exact first prompt",
            "seed": 7,
            "width": 64,
            "height": 64,
        }
        conflicts = [
            {**original, "prompt_override": "a different exact prompt"},
            {**original, "seed": 8},
            {**original, "width": 65},
            {**original, "height": 65},
            {**original, "scene_revision_id": second_revision["revision_id"]},
        ]

        for expected_count, conflicting_body in enumerate(conflicts, start=1):
            operation_key = str(uuid4())
            endpoint = (
                f"/api/projects/{project_id}/scenes/{scene['scene_id']}/generations"
            )
            first = client.post(
                endpoint,
                headers={**headers, "Idempotency-Key": operation_key},
                json=original,
            )
            assert first.status_code == 202
            duplicate = client.post(
                endpoint,
                headers={**headers, "Idempotency-Key": operation_key},
                json=original,
            )
            assert duplicate.status_code == 202
            assert duplicate.json()["request_id"] == first.json()["request_id"]

            conflict = client.post(
                endpoint,
                headers={**headers, "Idempotency-Key": operation_key},
                json=conflicting_body,
            )
            assert conflict.status_code == 409

            receipt = client.get(
                f"/api/projects/{project_id}/generation-operations/{operation_key}"
            )
            assert receipt.status_code == 200
            assert receipt.json()["request_id"] == first.json()["request_id"]
            assert receipt.json()["job_id"] == first.json()["job_id"]
            assert receipt.json()["prompt_override"] == original["prompt_override"]
            assert receipt.json()["seed"] == original["seed"]
            assert receipt.json()["width"] == original["width"]
            assert receipt.json()["height"] == original["height"]
            history = client.get(
                f"/api/projects/{project_id}/scenes/{scene['scene_id']}/generations"
            )
            assert len(history.json()) == expected_count


def test_compiled_prompt_preview_matches_the_normalized_admitted_prompt(tmp_path) -> None:
    with _client(tmp_path) as client:
        csrf = _login(client)
        headers = {"Origin": ORIGIN, "X-CSRF-Token": csrf}
        project, character = _project_and_character(client, csrf)
        project_id = project["project_id"]
        created = client.post(
            f"/api/projects/{project_id}/scenes",
            headers={**headers, "Idempotency-Key": str(uuid4())},
            json={
                "character_id": character["character"]["character_id"],
                "character_revision_id": character["revision"]["revision_id"],
                "activity": "\tCafe\u0301\r\nsnow  ",
            },
        )
        assert created.status_code == 201
        scene = created.json()["scene"]
        revision = created.json()["revision"]
        expected = "Character: species — fox\nActivity: \tCafé\nsnow"
        assert created.json()["compiled_prompt"] == expected

        preview = client.get(
            f"/api/projects/{project_id}/scenes/{scene['scene_id']}"
        )
        assert preview.status_code == 200
        assert preview.json()["compiled_prompt"] == expected

        operation_key = str(uuid4())
        generated = client.post(
            f"/api/projects/{project_id}/scenes/{scene['scene_id']}/generations",
            headers={**headers, "Idempotency-Key": operation_key},
        json={
            "scene_revision_id": revision["revision_id"],
            "preview_digest": created.json()["preview_digest"],
        },
        )
        assert generated.status_code == 202
        assert generated.json()["durable_admission"] is True
        operation = _wait_for_generation_operation(
            client, project_id, operation_key
        )
        assert operation["compiled_prompt"] == expected
        assert operation["effective_prompt"] == expected
        assert operation["prompt_override"] is None
        assert client.get(
            f"/api/projects/{project_id}/scenes/{scene['scene_id']}"
        ).json()["revision"]["snapshot_digest"] == revision["snapshot_digest"]


def test_whitespace_only_scene_descriptors_are_saved_as_absent(tmp_path) -> None:
    with _client(tmp_path) as client:
        csrf = _login(client)
        headers = {"Origin": ORIGIN, "X-CSRF-Token": csrf}
        project, character = _project_and_character(client, csrf)
        project_id = project["project_id"]
        created = client.post(
            f"/api/projects/{project_id}/scenes",
            headers={**headers, "Idempotency-Key": str(uuid4())},
            json={
                "character_id": character["character"]["character_id"],
                "character_revision_id": character["revision"]["revision_id"],
                "activity": " \t\r\n ",
                "location": "   ",
                "camera": "close-up",
            },
        )
        assert created.status_code == 201
        revision = created.json()["revision"]
        assert revision["activity"] is None
        assert revision["location"] is None
        assert revision["camera"] == "close-up"
        assert created.json()["compiled_prompt"] == "Character: species — fox\nCamera: close-up"


def test_generation_body_cannot_supply_compiled_prompt_or_references(tmp_path) -> None:
    with _client(tmp_path) as client:
        csrf = _login(client)
        headers = {"Origin": ORIGIN, "X-CSRF-Token": csrf}
        project, character = _project_and_character(client, csrf)
        created = client.post(
            f"/api/projects/{project['project_id']}/scenes",
            headers={**headers, "Idempotency-Key": str(uuid4())},
            json={
                "character_id": character["character"]["character_id"],
                "character_revision_id": character["revision"]["revision_id"],
            },
        )
        body = {
            "scene_revision_id": created.json()["revision"]["revision_id"],
        "preview_digest": created.json()["preview_digest"],
            "compiled_prompt": "caller-controlled",
            "reference_ids": [],
        }

        response = client.post(
            f"/api/projects/{project['project_id']}/scenes/{created.json()['scene']['scene_id']}/generations",
            headers={**headers, "Idempotency-Key": str(uuid4())},
            json=body,
        )

    assert response.status_code == 422


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("scene_authored_intent_digest", "a" * 64),
        ("effective_scene_snapshot", {"snapshot_digest": "a" * 64}),
        ("scene_effective_prompt", "caller-selected prompt"),
        ("scene_prompt_formatter_version", "metal-scene/v1"),
        ("scene_prompt_mode", "structured"),
        ("scene_prompt_adapter_id", "metal-test"),
        ("scene_prompt_adapter_configuration_fingerprint", "c" * 64),
    ],
)
def test_public_scene_generation_body_rejects_server_accepted_metadata(
    field: str, value: object
) -> None:
    with pytest.raises(ValidationError):
        web._SceneGenerationBody.model_validate(
            {
                "scene_revision_id": "scene-revision-1",
                "preview_digest": "b" * 64,
                field: value,
            }
        )


def test_scene_generation_preview_route_returns_review_binding_fields(
    tmp_path, monkeypatch
) -> None:
    with _client(tmp_path) as client:
        csrf = _login(client)
        headers = {"Origin": ORIGIN, "X-CSRF-Token": csrf}
        project, character = _project_and_character(client, csrf)
        created = client.post(
            f"/api/projects/{project['project_id']}/scenes",
            headers={**headers, "Idempotency-Key": str(uuid4())},
            json={
                "character_id": character["character"]["character_id"],
                "character_revision_id": character["revision"]["revision_id"],
                "activity": "walking",
            },
        )
        revision = created.json()["revision"]
        service = client.app.state.service
        captured: list[GenerationRequest] = []

        def reviewed(request: GenerationRequest) -> GenerationRequest:
            captured.append(request)
            return replace(
                request,
                prompt="Character: species — fox\nActivity: walking",
                scene_preview_digest="a" * 64,
                scene_authored_intent_digest=request.authored_scene_intent_digest(),
                prompt_review_digest="b" * 64,
                scene_effective_prompt="Character: species - fox; Activity: walking",
                scene_prompt_formatter_version="metal-scene/v1",
                scene_prompt_mode="exact_override",
                scene_prompt_adapter_id="metal-test",
                scene_prompt_adapter_configuration_fingerprint="c" * 64,
            )

        monkeypatch.setattr(service, "preview_scene_generation", reviewed)
        override = "  exact override  "
        response = client.post(
            f"/api/projects/{project['project_id']}/scenes/{created.json()['scene']['scene_id']}/generation-preview",
            headers=headers,
            json={
                "scene_revision_id": revision["revision_id"],
                "prompt_override": override,
            },
        )

        def conflicting_scene(_request: GenerationRequest) -> GenerationRequest:
            raise web.SceneConflictError("scene ancestry is unavailable")

        monkeypatch.setattr(service, "preview_scene_generation", conflicting_scene)
        conflict_response = client.post(
            f"/api/projects/{project['project_id']}/scenes/{created.json()['scene']['scene_id']}/generation-preview",
            headers=headers,
            json={"scene_revision_id": revision["revision_id"]},
        )

    assert response.status_code == 200
    assert len(captured) == 1
    assert captured[0].width == captured[0].height == 512
    assert captured[0].prompt_override == override
    assert response.json() == {
        "scene_revision_id": revision["revision_id"],
        "preview_digest": "a" * 64,
        "compiled_prompt": "Character: species — fox\nActivity: walking",
        "effective_prompt": "Character: species - fox; Activity: walking",
        "prompt_review_digest": "b" * 64,
        "prompt_formatter_version": "metal-scene/v1",
        "prompt_bytes": len("Character: species - fox; Activity: walking".encode("utf-8")),
    }
    assert conflict_response.status_code == 409


def test_scene_generation_post_replays_receipt_before_loading_revisions(
    tmp_path, monkeypatch
) -> None:
    with _client(tmp_path) as client:
        csrf = _login(client)
        headers = {"Origin": ORIGIN, "X-CSRF-Token": csrf}
        project, character = _project_and_character(client, csrf)
        created = client.post(
            f"/api/projects/{project['project_id']}/scenes",
            headers={**headers, "Idempotency-Key": str(uuid4())},
            json={
                "character_id": character["character"]["character_id"],
                "character_revision_id": character["revision"]["revision_id"],
                "activity": "walking",
            },
        ).json()
        scene_id = created["scene"]["scene_id"]
        revision_id = created["revision"]["revision_id"]
        operation_key = str(uuid4())
        url = (
            f"/api/projects/{project['project_id']}/scenes/{scene_id}/generations"
        )
        body = {
            "scene_revision_id": revision_id,
            "preview_digest": created["preview_digest"],
        }
        first = client.post(
            url,
            headers={**headers, "Idempotency-Key": operation_key},
            json=body,
        )
        assert first.status_code == 202
        for reviewed_field in (
            "prompt_review_digest",
            "prompt_formatter_version",
            "prompt_bytes",
        ):
            assert reviewed_field not in first.json()
        original_job_id = first.json()["job_id"]
        original_request_id = first.json()["request_id"]

        def refuse_revision_load(*_args, **_kwargs):
            raise AssertionError("a matching receipt must precede revision lookup")

        monkeypatch.setattr(
            client.app.state.scene_profiles, "get_revision", refuse_revision_load
        )
        replay = client.post(
            url,
            headers={**headers, "Idempotency-Key": operation_key},
            json=body,
        )
        empty_override = client.post(
            url,
            headers={**headers, "Idempotency-Key": operation_key},
            json={**body, "prompt_override": ""},
        )
        malformed_override = client.post(
            url,
            headers={**headers, "Idempotency-Key": operation_key},
            json={**body, "prompt_override": "private rejected marker\u0000"},
        )
        changed_revision = client.post(
            url,
            headers={**headers, "Idempotency-Key": operation_key},
            json={**body, "scene_revision_id": "scene_rev_missing"},
        )

    assert replay.status_code == 202
    assert replay.json()["job_id"] == original_job_id
    assert replay.json()["request_id"] == original_request_id
    assert "prompt_review_digest" not in replay.json()
    assert "prompt_formatter_version" not in replay.json()
    assert "prompt_bytes" not in replay.json()
    assert empty_override.status_code == 409
    assert empty_override.json()["code"] == "scene_operation_conflict"
    assert malformed_override.status_code == 409
    assert malformed_override.json()["code"] == "scene_operation_conflict"
    assert "private rejected marker" not in malformed_override.text
    assert changed_revision.status_code == 409
    assert changed_revision.json()["code"] == "scene_operation_conflict"


def test_scene_generation_post_recovers_a_concurrent_receipt_winner(
    tmp_path, monkeypatch
) -> None:
    adapter = DeterministicCpuAdapter()
    release_generation = threading.Event()
    generation_gate_expired = threading.Event()
    original_generate = adapter.generate

    def blocked_generate(plan, destination):
        if not release_generation.wait(timeout=3):
            generation_gate_expired.set()
            raise TimeoutError("test generation was not released")
        return original_generate(plan, destination)

    monkeypatch.setattr(adapter, "generate", blocked_generate)
    with _client(tmp_path, adapter=adapter) as client:
        csrf = _login(client)
        headers = {"Origin": ORIGIN, "X-CSRF-Token": csrf}
        project, character = _project_and_character(client, csrf)
        created = client.post(
            f"/api/projects/{project['project_id']}/scenes",
            headers={**headers, "Idempotency-Key": str(uuid4())},
            json={
                "character_id": character["character"]["character_id"],
                "character_revision_id": character["revision"]["revision_id"],
                "activity": "walking",
            },
        ).json()
        project_id = project["project_id"]
        scene_id = created["scene"]["scene_id"]
        revision_id = created["revision"]["revision_id"]
        operation_key = str(uuid4())
        service = client.app.state.service
        scene_profiles = client.app.state.scene_profiles
        original_get_revision = scene_profiles.get_revision
        winner_ids: list[str] = []

        def winner_then_missing(selected_project, selected_scene, selected_revision):
            revision = original_get_revision(
                selected_project, selected_scene, selected_revision
            )
            snapshot, prompt = service._scene_service.preview(
                selected_project, selected_scene, selected_revision
            )
            character_revision = service._store.get_character_revision(
                selected_project,
                revision.character_binding.character_id,
                revision.character_binding.revision_id,
            )
            request = GenerationRequest(
                prompt,
                width=64,
                height=64,
                reference_ids=tuple(
                    item.artifact_id for item in character_revision.references
                ),
                reference_roles=tuple(
                    item.role for item in character_revision.references
                ),
                character_binding=CharacterRevisionBinding(
                    selected_project,
                    character_revision.character_id,
                    character_revision.revision_id,
                    character_revision.snapshot_digest,
                ),
                scene_revision_binding=SceneRevisionBinding(
                    selected_project,
                    selected_scene,
                    revision.revision_id,
                    revision.snapshot_digest,
                ),
                scene_preview_digest=snapshot.snapshot_digest,
            )
            winner = service.enqueue(operation_key, request)
            winner_ids.append(winner.job_id)
            raise web.SceneNotFoundError("revision lookup raced with receipt creation")

        monkeypatch.setattr(scene_profiles, "get_revision", winner_then_missing)
        try:
            response = client.post(
                f"/api/projects/{project_id}/scenes/{scene_id}/generations",
                headers={**headers, "Idempotency-Key": operation_key},
                json={
                    "scene_revision_id": revision_id,
                    "preview_digest": created["preview_digest"],
                },
            )
        finally:
            release_generation.set()

    assert len(winner_ids) == 1
    assert not generation_gate_expired.is_set(), "worker completion raced the accepted receipt"
    assert response.status_code == 202, response.text
    assert response.json()["job_id"] == winner_ids[0]


def test_scene_generation_rechecks_invalid_override_after_concurrent_winner(
    tmp_path, monkeypatch
) -> None:
    from media_generation.errors import InputValidationError

    with _client(tmp_path) as client:
        csrf = _login(client)
        headers = {"Origin": ORIGIN, "X-CSRF-Token": csrf}
        project, character = _project_and_character(client, csrf)
        created = client.post(
            f"/api/projects/{project['project_id']}/scenes",
            headers={**headers, "Idempotency-Key": str(uuid4())},
            json={
                "character_id": character["character"]["character_id"],
                "character_revision_id": character["revision"]["revision_id"],
                "activity": "walking",
            },
        ).json()
        service = client.app.state.service
        revision = client.app.state.scene_profiles.get_revision(
            project["project_id"],
            created["scene"]["scene_id"],
            created["revision"]["revision_id"],
        )
        snapshot, prompt = service._scene_service.preview(
            project["project_id"], revision.scene_id, revision.revision_id
        )
        character_revision = service._store.get_character_revision(
            project["project_id"],
            revision.character_binding.character_id,
            revision.character_binding.revision_id,
        )
        winning_request = GenerationRequest(
            prompt,
            reference_ids=tuple(item.artifact_id for item in character_revision.references),
            reference_roles=tuple(item.role for item in character_revision.references),
            character_binding=CharacterRevisionBinding(
                project["project_id"],
                character_revision.character_id,
                character_revision.revision_id,
                character_revision.snapshot_digest,
            ),
            scene_revision_binding=SceneRevisionBinding(
                project["project_id"],
                revision.scene_id,
                revision.revision_id,
                revision.snapshot_digest,
            ),
            scene_preview_digest=snapshot.snapshot_digest,
        )
        operation_key = str(uuid4())
        winner_ids: list[str] = []

        def fail_after_winner(*_args, **_kwargs):
            winner = service.enqueue(operation_key, winning_request)
            winner_ids.append(winner.job_id)
            raise InputValidationError("empty override rejected after receipt race")

        monkeypatch.setattr(web, "GenerationRequest", fail_after_winner)
        response = client.post(
            f"/api/projects/{project['project_id']}/scenes/{revision.scene_id}/generations",
            headers={**headers, "Idempotency-Key": operation_key},
            json={
                "scene_revision_id": revision.revision_id,
                "preview_digest": created["preview_digest"],
                "prompt_override": "",
            },
        )
        operation = client.get(
            f"/api/projects/{project['project_id']}/generation-operations/{operation_key}"
        )

    assert len(winner_ids) == 1
    assert response.status_code == 409
    assert response.json()["code"] == "scene_operation_conflict"
    assert operation.status_code == 200
    assert operation.json()["job_id"] == winner_ids[0]


@pytest.mark.parametrize("route", ["generation-preview", "generations"])
def test_scene_generation_validation_errors_hide_rejected_unicode(
    tmp_path, route: str
) -> None:
    with _client(tmp_path) as client:
        csrf = _login(client)
        headers = {
            "Origin": ORIGIN,
            "X-CSRF-Token": csrf,
            "Content-Type": "application/json",
        }
        project, character = _project_and_character(client, csrf)
        created = client.post(
            f"/api/projects/{project['project_id']}/scenes",
            headers={**headers, "Idempotency-Key": str(uuid4())},
            json={
                "character_id": character["character"]["character_id"],
                "character_revision_id": character["revision"]["revision_id"],
            },
        ).json()
        body = {
            "scene_revision_id": created["revision"]["revision_id"],
            "prompt_override": "private rejected marker \ud800",
        }
        if route == "generations":
            body["preview_digest"] = created["preview_digest"]
        url = (
            f"/api/projects/{project['project_id']}/scenes/"
            f"{created['scene']['scene_id']}/{route}"
        )
        headers["Idempotency-Key"] = str(uuid4())
        response = client.post(
            url,
            headers=headers,
            content=json.dumps(body, ensure_ascii=True),
        )

    assert response.status_code == 422
    assert response.json() == {"detail": "scene generation request is invalid"}
    assert "private rejected marker" not in response.text
    assert "\\ud800" not in response.text


@pytest.mark.parametrize("route", ["generation-preview", "generations"])
def test_scene_generation_routes_redact_non_utf8_saved_scene_text(
    tmp_path, monkeypatch, route: str
) -> None:
    with _client(tmp_path) as client:
        csrf = _login(client)
        headers = {"Origin": ORIGIN, "X-CSRF-Token": csrf}
        project, character = _project_and_character(client, csrf)
        created = client.post(
            f"/api/projects/{project['project_id']}/scenes",
            headers={**headers, "Idempotency-Key": str(uuid4())},
            json={
                "character_id": character["character"]["character_id"],
                "character_revision_id": character["revision"]["revision_id"],
                "activity": "walking",
            },
        ).json()
        revision = created["revision"]

        def decode_malformed_ancestor_text(*_args, **_kwargs):
            raise ValueError("private stored marker could not be decoded")

        monkeypatch.setattr(
            client.app.state.service._scene_service,
            "preview",
            decode_malformed_ancestor_text,
        )
        body = {"scene_revision_id": revision["revision_id"]}
        if route == "generations":
            body["preview_digest"] = created["preview_digest"]
        endpoint = (
            f"/api/projects/{project['project_id']}/scenes/"
            f"{created['scene']['scene_id']}/{route}"
        )
        response = client.post(
            endpoint,
            headers={**headers, "Idempotency-Key": str(uuid4())},
            json=body,
        )

    assert response.status_code == 422
    assert response.json() == {"detail": "generation request was rejected" if route == "generations" else "generation preview was rejected"}
    assert "private stored marker" not in response.text


def test_scene_receipt_routes_redact_malformed_persisted_prompt_text(
    tmp_path, monkeypatch
) -> None:
    from media_generation.errors import InputValidationError

    with _client(tmp_path) as client:
        csrf = _login(client)
        headers = {"Origin": ORIGIN, "X-CSRF-Token": csrf}
        project, character = _project_and_character(client, csrf)
        created = client.post(
            f"/api/projects/{project['project_id']}/scenes",
            headers={**headers, "Idempotency-Key": str(uuid4())},
            json={
                "character_id": character["character"]["character_id"],
                "character_revision_id": character["revision"]["revision_id"],
                "activity": "walking",
            },
        ).json()
        operation_key = str(uuid4())
        endpoint = (
            f"/api/projects/{project['project_id']}/scenes/"
            f"{created['scene']['scene_id']}/generations"
        )
        body = {
            "scene_revision_id": created["revision"]["revision_id"],
            "preview_digest": created["preview_digest"],
        }
        accepted = client.post(
            endpoint,
            headers={**headers, "Idempotency-Key": operation_key},
            json=body,
        )
        assert accepted.status_code == 202
        request_id = accepted.json()["request_id"]
        service = client.app.state.service

        def decode_malformed_receipt(_request_id: str):
            raise InputValidationError("private stored receipt marker is invalid UTF-8")

        monkeypatch.setattr(service._store, "get_request", decode_malformed_receipt)
        operation = client.get(
            f"/api/projects/{project['project_id']}/generation-operations/{operation_key}"
        )
        replay = client.post(
            endpoint,
            headers={**headers, "Idempotency-Key": operation_key},
            json=body,
        )

    assert operation.status_code == 503
    assert operation.json() == {"detail": "generation receipt could not be read"}
    assert replay.status_code == 422
    assert replay.json() == {"detail": "generation request was rejected"}
    assert "private stored receipt marker" not in operation.text
    assert "private stored receipt marker" not in replay.text


def test_dispatch_privacy_failure_projects_attention_without_replacing_receipt(
    tmp_path, monkeypatch
) -> None:
    from media_generation.errors import PrivacyComplianceError

    with _client(tmp_path) as client:
        csrf = _login(client)
        headers = {"Origin": ORIGIN, "X-CSRF-Token": csrf}
        project, character = _project_and_character(client, csrf)
        created = client.post(
            f"/api/projects/{project['project_id']}/scenes",
            headers={**headers, "Idempotency-Key": str(uuid4())},
            json={
                "character_id": character["character"]["character_id"],
                "character_revision_id": character["revision"]["revision_id"],
                "activity": "walking",
            },
        ).json()
        project_id = project["project_id"]
        scene_id = created["scene"]["scene_id"]
        operation_key = str(uuid4())
        url = f"/api/projects/{project_id}/scenes/{scene_id}/generations"
        post_headers = {**headers, "Idempotency-Key": operation_key}
        body = {
            "scene_revision_id": created["revision"]["revision_id"],
            "preview_digest": created["preview_digest"],
        }
        service = client.app.state.service
        generation_started = threading.Event()
        release_generation = threading.Event()
        original_generate = service.adapter.generate

        def hold_generation(plan, destination):
            generation_started.set()
            if not release_generation.wait(timeout=3):
                raise TimeoutError("test generation was not released")
            return original_generate(plan, destination)

        monkeypatch.setattr(service.adapter, "generate", hold_generation)
        accepted = client.post(url, headers=post_headers, json=body)
        assert accepted.status_code == 202
        original_request_id = accepted.json()["request_id"]
        original_job_id = accepted.json()["job_id"]
        assert generation_started.wait(timeout=2)
        original_privacy_snapshot = service._current_privacy_snapshot
        privacy_result = service._privacy_policy.evaluate(
            service.adapter.adapter_id,
            service.adapter.configuration,
        )

        def reject_current_privacy_configuration():
            raise PrivacyComplianceError(privacy_result)

        monkeypatch.setattr(
            service, "_current_privacy_snapshot", reject_current_privacy_configuration
        )
        replay = client.post(url, headers=post_headers, json=body)
        operation = client.get(
            f"/api/projects/{project_id}/generation-operations/{operation_key}"
        )
        monkeypatch.setattr(
            service, "_current_privacy_snapshot", original_privacy_snapshot
        )
        release_generation.set()

    assert replay.status_code == 202
    assert operation.status_code == 200
    for receipt in (replay.json(), operation.json()):
        assert receipt["request_id"] == original_request_id
        assert receipt["job_id"] == original_job_id
        assert receipt["dispatch_state"] == "attention_required"
        assert receipt["operator_action_required"] is True
        assert receipt["dispatch_reason_code"] == "selected_privacy_review_required"


@pytest.mark.parametrize(
    ("snapshot", "message"),
    [
        ({}, "no request snapshot"),
        ({"request": {"prompt": 42}}, "prompt snapshot is malformed"),
        (
            {"request": {"prompt": "prompt", "reference_ids": "not-a-list"}},
            "lists are malformed",
        ),
        (
            {"request": {"prompt": "prompt"}, "attempts": [{"attempt_id": 7}]},
            "attempt identity is malformed",
        ),
    ],
)
def test_generation_provenance_rejects_malformed_authoritative_snapshots(
    tmp_path, monkeypatch, snapshot: dict[str, object], message: str
) -> None:
    service = GenerationService(
        tmp_path / "studio.sqlite3",
        tmp_path / "media",
        DeterministicCpuAdapter(),
    )
    monkeypatch.setattr(service._store, "get_provenance", lambda _job_id: snapshot)

    with pytest.raises(BackendEvidenceError, match=message):
        service.get_scene_generation_provenance("job-with-malformed-snapshot")


def test_generation_provenance_skips_malformed_and_missing_reference_evidence(
    tmp_path, monkeypatch
) -> None:
    service = GenerationService(
        tmp_path / "studio.sqlite3",
        tmp_path / "media",
        DeterministicCpuAdapter(),
    )
    snapshot = {
        "adapter_id": "stable-diffusion-cpp",
        "request": {
            "prompt": "compiled prompt",
            "reference_ids": ["missing-reference", 7],
            "reference_roles": [],
        },
        "attempts": [
            {
                "attempt_id": "attempt-with-malformed-conditioning",
                "attempt_number": 1,
                "status": "failed",
            },
            {
                "attempt_id": "attempt-without-backend-record",
                "attempt_number": 2,
                "status": "succeeded",
            },
        ],
    }
    backend_records = {
        "attempt-with-malformed-conditioning": {
            "resolved": {"conditioning": [None]},
            "observed": {},
        }
    }
    monkeypatch.setattr(service._store, "get_provenance", lambda _job_id: snapshot)
    monkeypatch.setattr(
        service._store,
        "get_backend_execution",
        lambda _job_id, attempt_id: backend_records.get(attempt_id),
    )

    result = service.get_scene_generation_provenance("job-with-partial-evidence")

    assert result["compiled_prompt"] == "compiled prompt"
    assert [attempt["ordered_inputs"] for attempt in result["attempts"]] == [[], []]


def test_web_generation_rejects_missing_or_malformed_preview_digest_before_admission(tmp_path) -> None:
    with _client(tmp_path) as client:
        csrf = _login(client)
        headers = {"Origin": ORIGIN, "X-CSRF-Token": csrf}
        project, character = _project_and_character(client, csrf)
        project_id = project["project_id"]
        created = client.post(
            f"/api/projects/{project_id}/scenes",
            headers={**headers, "Idempotency-Key": str(uuid4())},
            json={
                "character_id": character["character"]["character_id"],
                "character_revision_id": character["revision"]["revision_id"],
                "activity": "standing",
            },
        )
        assert created.status_code == 201
        scene_id = created.json()["scene"]["scene_id"]
        revision_id = created.json()["revision"]["revision_id"]

        for body in (
            {"scene_revision_id": revision_id},
            {"scene_revision_id": revision_id, "preview_digest": None},
            {"scene_revision_id": revision_id, "preview_digest": "not-a-sha256-digest"},
        ):
            response = client.post(
                f"/api/projects/{project_id}/scenes/{scene_id}/generations",
                headers={**headers, "Idempotency-Key": str(uuid4())},
                json=body,
            )
            assert response.status_code == 422
            history = client.get(
                f"/api/projects/{project_id}/scenes/{scene_id}/generations"
            )
            assert history.status_code == 200
            assert history.json() == []


def test_invalid_child_preview_preserves_scene_access_mutation_receipts_and_history(tmp_path) -> None:
    with _client(tmp_path) as client:
        csrf = _login(client)
        headers = {"Origin": ORIGIN, "X-CSRF-Token": csrf}
        project, parent_character = _project_and_character(client, csrf)
        project_id = project["project_id"]
        child_character_response = client.post(
            f"/api/projects/{project_id}/characters",
            headers={**headers, "Idempotency-Key": str(uuid4())},
            json={
                "name": "Locked child",
                "attributes": [{"key": "Activity", "value": "walking", "locked": True}],
                "references": [
                    {"artifact_id": parent_character["revision"]["references"][0]["artifact_id"]}
                ],
            },
        )
        assert child_character_response.status_code == 201
        child_character = child_character_response.json()

        parent_response = client.post(
            f"/api/projects/{project_id}/scenes",
            headers={**headers, "Idempotency-Key": str(uuid4())},
            json={
                "character_id": parent_character["character"]["character_id"],
                "character_revision_id": parent_character["revision"]["revision_id"],
                "activity": "walking",
            },
        )
        assert parent_response.status_code == 201
        parent_scene = parent_response.json()["scene"]
        parent_revision = parent_response.json()["revision"]

        child_response = client.post(
            f"/api/projects/{project_id}/scenes",
            headers={**headers, "Idempotency-Key": str(uuid4())},
            json={
                "character_id": child_character["character"]["character_id"],
                "character_revision_id": child_character["revision"]["revision_id"],
                "parent_scene_id": parent_scene["scene_id"],
                "activity_state": "inherit",
            },
        )
        assert child_response.status_code == 201
        child_scene = child_response.json()["scene"]
        child_revision = child_response.json()["revision"]
        initial_snapshot = child_response.json()["effective_scene_snapshot"]
        assert initial_snapshot["activity"] == "walking"

        generation_key = str(uuid4())
        generated = client.post(
            f"/api/projects/{project_id}/scenes/{child_scene['scene_id']}/generations",
            headers={**headers, "Idempotency-Key": generation_key},
            json={
                "scene_revision_id": child_revision["revision_id"],
                "preview_digest": child_response.json()["preview_digest"],
            },
        )
        assert generated.status_code == 202
        _wait_for_generation_operation(client, project_id, generation_key)

        parent_edit = client.post(
            f"/api/projects/{project_id}/scenes/{parent_scene['scene_id']}/revisions",
            headers={**headers, "Idempotency-Key": str(uuid4())},
            json={
                "expected_current_revision_id": parent_revision["revision_id"],
                "character_id": parent_character["character"]["character_id"],
                "character_revision_id": parent_character["revision"]["revision_id"],
                "activity": "running",
                "activity_state": "replace",
            },
        )
        assert parent_edit.status_code == 201
        assert parent_edit.json()["revision"]["activity"] == "running"

        rejected_generation = client.post(
            f"/api/projects/{project_id}/scenes/{child_scene['scene_id']}/generations",
            headers={**headers, "Idempotency-Key": str(uuid4())},
            json={
                "scene_revision_id": child_revision["revision_id"],
                "preview_digest": child_response.json()["preview_digest"],
            },
        )
        assert rejected_generation.status_code == 409

        listed = client.get(f"/api/projects/{project_id}/scenes")
        assert listed.status_code == 200
        child_listing = next(
            item for item in listed.json() if item["scene"]["scene_id"] == child_scene["scene_id"]
        )
        assert "preview_error" in child_listing
        detail = client.get(
            f"/api/projects/{project_id}/scenes/{child_scene['scene_id']}"
        )
        assert detail.status_code == 200
        assert detail.json()["revision"]["revision_id"] == child_revision["revision_id"]
        assert "preview_error" in detail.json()

        invalid_mutation_key = str(uuid4())
        invalid_mutation = client.post(
            f"/api/projects/{project_id}/scenes/{child_scene['scene_id']}/revisions",
            headers={**headers, "Idempotency-Key": invalid_mutation_key},
            json={
                "expected_current_revision_id": child_revision["revision_id"],
                "character_id": child_character["character"]["character_id"],
                "character_revision_id": child_character["revision"]["revision_id"],
                "parent_scene_id": parent_scene["scene_id"],
                "activity_state": "inherit",
                "location": "near the bridge",
                "location_state": "replace",
            },
        )
        assert invalid_mutation.status_code == 201
        invalid_revision = invalid_mutation.json()["revision"]
        assert "preview_error" in invalid_mutation.json()
        operation_receipt = client.get(
            f"/api/projects/{project_id}/scene-operations/{invalid_mutation_key}"
        )
        assert operation_receipt.status_code == 200
        assert operation_receipt.json()["status"] == "committed"
        assert operation_receipt.json()["revision"]["revision_id"] == invalid_revision["revision_id"]

        correction = client.post(
            f"/api/projects/{project_id}/scenes/{child_scene['scene_id']}/revisions",
            headers={**headers, "Idempotency-Key": str(uuid4())},
            json={
                "expected_current_revision_id": invalid_revision["revision_id"],
                "character_id": child_character["character"]["character_id"],
                "character_revision_id": child_character["revision"]["revision_id"],
                "parent_scene_id": parent_scene["scene_id"],
                "activity": "walking",
                "activity_state": "replace",
                "location": "near the bridge",
                "location_state": "replace",
            },
        )
        assert correction.status_code == 201
        assert correction.json()["preview_digest"] == correction.json()["effective_scene_snapshot"]["snapshot_digest"]

        history = client.get(
            f"/api/projects/{project_id}/scenes/{child_scene['scene_id']}/generations"
        )
        assert history.status_code == 200
        assert len(history.json()) == 1
        assert history.json()[0]["effective_scene_snapshot"] == initial_snapshot
        assert history.json()[0]["preview_digest"] == initial_snapshot["snapshot_digest"]
        assert initial_snapshot["contributing_revisions"][1]["revision_id"] == parent_revision["revision_id"]
