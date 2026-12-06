from __future__ import annotations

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
