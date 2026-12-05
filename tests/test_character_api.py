from io import BytesIO
from pathlib import Path
from uuid import uuid4

from PIL import Image

from test_web_api import ORIGIN, _client, _login


def _png_bytes() -> bytes:
    buffer = BytesIO()
    Image.new("RGB", (2, 2), color=(180, 40, 80)).save(buffer, format="PNG")
    return buffer.getvalue()


def test_character_api_versions_replays_and_scopes_projects(tmp_path) -> None:
    with _client(tmp_path) as client:
        csrf = _login(client)
        write_headers = {"Origin": ORIGIN, "X-CSRF-Token": csrf}
        project_a = client.post(
            "/api/projects", headers=write_headers, json={"name": "Project A"}
        ).json()["project_id"]
        project_b = client.post(
            "/api/projects", headers=write_headers, json={"name": "Project B"}
        ).json()["project_id"]
        project_c = client.post(
            "/api/projects", headers=write_headers, json={"name": "Project C"}
        ).json()["project_id"]
        imported = client.app.state.service.import_project_reference(
            project_a, str(uuid4()), BytesIO(_png_bytes())
        )
        create_body = {
            "name": "Mira",
            "attributes": [{"key": "species", "value": "fox", "locked": True}],
            "references": [
                {"artifact_id": imported.artifact.artifact_id, "label": "Mira portrait"}
            ],
        }

        created = client.post(
            f"/api/projects/{project_a}/characters",
            headers={**write_headers, "Idempotency-Key": "create-mira"},
            json=create_body,
        )
        assert created.status_code == 201
        character = created.json()["character"]
        first = created.json()["revision"]
        character_id = character["character_id"]

        global_characters = client.get("/api/characters").json()
        assert global_characters[0]["character_id"] == character_id
        assert "attributes" not in global_characters[0]
        assert client.get(f"/api/projects/{project_a}/characters").json()[0] == character

        linked = client.post(
            f"/api/projects/{project_b}/characters/{character_id}/association",
            headers=write_headers,
        )
        assert linked.status_code == 200
        assert client.get(
            f"/api/projects/{project_b}/characters/{character_id}"
        ).status_code == 200
        assert client.get(
            f"/api/projects/{project_c}/characters/{character_id}"
        ).status_code == 404

        revision_body = {
            "expected_current_revision_id": first["revision_id"],
            "attributes": [{"key": "species", "value": "red fox", "locked": True}],
            "references": [],
        }
        revised = client.post(
            f"/api/projects/{project_a}/characters/{character_id}/revisions",
            headers={**write_headers, "Idempotency-Key": "revise-mira"},
            json=revision_body,
        )
        assert revised.status_code == 201
        second = revised.json()["revision"]

        replay = client.post(
            f"/api/projects/{project_a}/characters/{character_id}/revisions",
            headers={**write_headers, "Idempotency-Key": "revise-mira"},
            json=revision_body,
        )
        assert replay.status_code == 200
        assert replay.json()["revision"]["revision_id"] == second["revision_id"]

        changed_body = {**revision_body, "attributes": []}
        changed_replay = client.post(
            f"/api/projects/{project_a}/characters/{character_id}/revisions",
            headers={**write_headers, "Idempotency-Key": "revise-mira"},
            json=changed_body,
        )
        assert changed_replay.status_code == 409

        stale_body = {
            **revision_body,
            "expected_current_revision_id": first["revision_id"],
        }
        stale = client.post(
            f"/api/projects/{project_a}/characters/{character_id}/revisions",
            headers={**write_headers, "Idempotency-Key": "stale-mira"},
            json=stale_body,
        )
        assert stale.status_code == 409

        history = client.get(
            f"/api/projects/{project_a}/characters/{character_id}/revisions"
        ).json()
        assert [revision["revision_id"] for revision in history] == [
            first["revision_id"],
            second["revision_id"],
        ]
        receipt = client.get(
            f"/api/projects/{project_a}/character-operations/revise-mira"
        )
        assert receipt.json() == {
            "status": "committed",
            "revision": second,
        }


def test_character_api_rejects_reference_free_creation_and_invalid_attributes(
    tmp_path,
) -> None:
    with _client(tmp_path) as client:
        csrf = _login(client)
        write_headers = {"Origin": ORIGIN, "X-CSRF-Token": csrf}
        project_id = client.post(
            "/api/projects", headers=write_headers, json={"name": "Project A"}
        ).json()["project_id"]
        imported = client.app.state.service.import_project_reference(
            project_id, str(uuid4()), BytesIO(_png_bytes())
        )
        reference = [{"artifact_id": imported.artifact.artifact_id}]

        reference_free = client.post(
            f"/api/projects/{project_id}/characters",
            headers={**write_headers, "Idempotency-Key": "empty-references"},
            json={"name": "Mira", "attributes": [], "references": []},
        )
        duplicate_names = client.post(
            f"/api/projects/{project_id}/characters",
            headers={**write_headers, "Idempotency-Key": "duplicate-names"},
            json={
                "name": "Mira",
                "attributes": [
                    {"key": "Eye Color", "value": "amber"},
                    {"key": "eye color", "value": "hazel"},
                ],
                "references": reference,
            },
        )
        empty_value = client.post(
            f"/api/projects/{project_id}/characters",
            headers={**write_headers, "Idempotency-Key": "empty-value"},
            json={
                "name": "Mira",
                "attributes": [{"key": "Eye Color", "value": " \t"}],
                "references": reference,
            },
        )

        assert reference_free.status_code == 422
        assert duplicate_names.status_code == 422
        assert empty_value.status_code == 422
        assert client.get(f"/api/projects/{project_id}/characters").json() == []

        valid = client.post(
            f"/api/projects/{project_id}/characters",
            headers={**write_headers, "Idempotency-Key": "preserved-display-name"},
            json={
                "name": "Mira",
                "attributes": [{"key": "Eye Color", "value": "amber"}],
                "references": reference,
            },
        )
        assert valid.status_code == 201
        assert valid.json()["revision"]["attributes"] == [
            {"key": "Eye Color", "value": "amber", "locked": True}
        ]


def test_character_reference_history_and_receipt_replay_survive_media_loss(tmp_path) -> None:
    with _client(tmp_path) as client:
        csrf = _login(client)
        write_headers = {"Origin": ORIGIN, "X-CSRF-Token": csrf}
        projects = [
            client.post(
                "/api/projects",
                headers=write_headers,
                json={"name": name},
            ).json()["project_id"]
            for name in ("Publisher", "Linked", "Unrelated")
        ]
        service = client.app.state.service
        for project_id in projects:
            service.import_project_reference(
                project_id, str(uuid4()), BytesIO(_png_bytes())
            )
        references = {
            project_id: service.project_reference_artifacts(project_id)[0]
            for project_id in projects
        }
        publisher_id, linked_id, unrelated_id = projects
        published_reference = references[publisher_id]
        create_body = {
            "name": "Mira",
            "attributes": [],
            "references": [
            {
                "artifact_id": published_reference.artifact_id,
                "label": "Mira source portrait",
                "role": "reference",
            }
            ],
        }

        created = client.post(
            f"/api/projects/{publisher_id}/characters",
            headers={**write_headers, "Idempotency-Key": "create-with-image"},
            json=create_body,
        )
        assert created.status_code == 201
        character = created.json()["character"]
        first = created.json()["revision"]
        character_id = character["character_id"]
        assert first["references"][0]["role"] == "reference"
        assert first["references"][0]["label"] == "Mira source portrait"

        changed_label_body = {
            **create_body,
            "references": [
                {
                    "artifact_id": published_reference.artifact_id,
                    "label": "Changed portrait description",
                    "role": "reference",
                }
            ],
        }
        request_conflict = client.post(
            f"/api/projects/{publisher_id}/characters",
            headers={**write_headers, "Idempotency-Key": "create-with-image"},
            json=changed_label_body,
        )
        assert request_conflict.status_code == 409

        invalid_role_response = client.post(
            f"/api/projects/{publisher_id}/characters",
            headers={**write_headers, "Idempotency-Key": "invalid-reference-role"},
            json={
                **create_body,
                "references": [
                    {
                        "artifact_id": published_reference.artifact_id,
                        "label": "portrait",
                        "role": "style",
                    }
                ],
            },
        )
        assert invalid_role_response.status_code == 422

        source_creation = client.post(
            f"/api/projects/{publisher_id}/characters",
            headers={
                **write_headers,
                "Idempotency-Key": "source-role-create",
            },
            json={
                "name": "Invalid source profile",
                "attributes": [],
                "references": [
                    {
                        "artifact_id": published_reference.artifact_id,
                        "role": "source",
                    },
                ],
            },
        )
        assert source_creation.status_code == 422

        assert client.post(
            f"/api/projects/{linked_id}/characters/{character_id}/association",
            headers=write_headers,
        ).status_code == 200
        image_url = (
            f"/api/projects/{linked_id}/characters/{character_id}/revisions/"
            f"{first['revision_id']}/references/{published_reference.artifact_id}/image"
        )
        image = client.get(image_url)
        assert image.status_code == 200
        assert image.content == _png_bytes()
        assert image.headers["content-type"].startswith("image/png")

        revision_body = {
            "expected_current_revision_id": first["revision_id"],
            "attributes": [],
            "references": [
            {
                "artifact_id": published_reference.artifact_id,
                "label": "Mira source portrait",
                "role": "reference",
            }
            ],
        }
        revised = client.post(
            f"/api/projects/{linked_id}/characters/{character_id}/revisions",
            headers={**write_headers, "Idempotency-Key": "revise-from-linked-project"},
            json=revision_body,
        )
        assert revised.status_code == 201
        assert revised.json()["revision"]["references"][0][
            "publication_project_id"
        ] == publisher_id
        assert revised.json()["revision"]["references"][0]["role"] == "reference"

        source_revision = client.post(
            f"/api/projects/{linked_id}/characters/{character_id}/revisions",
            headers={**write_headers, "Idempotency-Key": "source-role-revision"},
            json={
                "expected_current_revision_id": revised.json()["revision"]["revision_id"],
                "attributes": [],
                "references": [
                    {
                        "artifact_id": published_reference.artifact_id,
                        "role": "source",
                    }
                ],
            },
        )
        assert source_revision.status_code == 422

        unrelated_reference = references[unrelated_id]
        rejected = client.post(
            f"/api/projects/{linked_id}/characters/{character_id}/revisions",
            headers={**write_headers, "Idempotency-Key": "unrelated-reference"},
            json={
                "expected_current_revision_id": revised.json()["revision"]["revision_id"],
                "attributes": [],
                "references": [{"artifact_id": unrelated_reference.artifact_id}],
            },
        )
        assert rejected.status_code == 422

        Path(published_reference.path).unlink()
        replay = client.post(
            f"/api/projects/{publisher_id}/characters",
            headers={**write_headers, "Idempotency-Key": "create-with-image"},
            json=create_body,
        )
        assert replay.status_code == 200
        assert replay.json()["revision"]["revision_id"] == first["revision_id"]
        assert client.get(image_url).status_code == 503


def test_character_routes_require_session_and_csrf_for_mutations(tmp_path) -> None:
    with _client(tmp_path) as client:
        assert client.get("/api/characters").status_code == 401
        assert client.get("/api/projects/project-missing/characters").status_code == 401

        csrf = _login(client)
        write_headers = {"Origin": ORIGIN, "X-CSRF-Token": csrf}
        project_id = client.post(
            "/api/projects",
            headers=write_headers,
            json={"name": "Protected Project"},
        ).json()["project_id"]
        pending_operation = client.get(
            f"/api/projects/{project_id}/character-operations/not-committed"
        )
        rejected = client.post(
            f"/api/projects/{project_id}/characters",
            headers={"Origin": ORIGIN, "Idempotency-Key": "missing-csrf"},
            json={"name": "Blocked", "attributes": [], "references": []},
        )
        blank_name = client.post(
            f"/api/projects/{project_id}/characters",
            headers={**write_headers, "Idempotency-Key": "blank-name"},
            json={"name": "   ", "attributes": [], "references": []},
        )

        assert rejected.status_code == 403
        assert pending_operation.status_code == 200
        assert pending_operation.json() == {"status": "pending"}
        assert blank_name.status_code == 422
        assert client.get(
            f"/api/projects/{project_id}/characters/character-missing"
        ).status_code == 404
