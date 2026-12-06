from __future__ import annotations

import concurrent.futures
import threading
from uuid import uuid4

from test_web_api import ORIGIN, _client, _login, _png_bytes


def _project_and_character(client, csrf: str) -> tuple[dict, dict]:
    headers = {"Origin": ORIGIN, "X-CSRF-Token": csrf}
    project = client.post(
        "/api/projects", headers=headers, json={"name": "Scene project"}
    ).json()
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
    generated = client.post(
        f"/api/projects/{project_id}/scenes/{scene['scene_id']}/generations",
        headers={**headers, "Idempotency-Key": str(uuid4())},
        json={"scene_revision_id": created.json()["revision"]["revision_id"]},
    )
    assert generated.status_code == 200
    return project, scene, generated.json()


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


def test_scene_runtime_exposes_only_safe_adapter_identity(tmp_path) -> None:
    with _client(tmp_path) as client:
        project, _character = _project_and_character(client, _login(client))
        response = client.get(
            f"/api/projects/{project['project_id']}/scene-runtime"
        )
        assert response.status_code == 200
        assert response.json() == {
            "adapter_id": "deterministic-cpu-png-v1",
            "display_name": "Deterministic CPU test adapter",
            "backend_prompt_template": "none",
        }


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
                "prompt_override": override,
            },
        )
        assert generated.status_code == 200
        result = generated.json()
        assert result["scene_revision_id"] == saved_revision["revision_id"]
        assert result["compiled_prompt"] == "Character: species — fox\nActivity: walking"
        assert result["prompt_override"] == override
        assert result["effective_prompt"] == override

        receipt = client.get(
            f"/api/projects/{project_id}/generation-operations/{operation_key}"
        )
        assert receipt.status_code == 200
        assert receipt.json()["effective_prompt"] == override
        history = client.get(
            f"/api/projects/{project_id}/scenes/{scene['scene_id']}/generations"
        )
        assert len(history.json()) == 1
        assert history.json()[0]["scene_revision_id"] == saved_revision["revision_id"]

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
            assert first.status_code == 200
            duplicate = client.post(
                endpoint,
                headers={**headers, "Idempotency-Key": operation_key},
                json=original,
            )
            assert duplicate.status_code == 200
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

        generated = client.post(
            f"/api/projects/{project_id}/scenes/{scene['scene_id']}/generations",
            headers={**headers, "Idempotency-Key": str(uuid4())},
            json={"scene_revision_id": revision["revision_id"]},
        )
        assert generated.status_code == 200
        assert generated.json()["compiled_prompt"] == expected
        assert generated.json()["effective_prompt"] == expected
        assert generated.json()["prompt_override"] is None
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
            "compiled_prompt": "caller-controlled",
            "reference_ids": [],
        }

        response = client.post(
            f"/api/projects/{project['project_id']}/scenes/{created.json()['scene']['scene_id']}/generations",
            headers={**headers, "Idempotency-Key": str(uuid4())},
            json=body,
        )

    assert response.status_code == 422
