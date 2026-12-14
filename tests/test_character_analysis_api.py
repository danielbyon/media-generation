from __future__ import annotations

from io import BytesIO
import os
from pathlib import Path
from threading import Event
import time
from uuid import uuid4

from fastapi.testclient import TestClient
from PIL import Image

import media_generation.web as web
from media_generation.adapters import DeterministicCpuAdapter
from media_generation.inference import CHARACTER_ANALYSIS_CONTRACT_ID
from media_generation.inference_service import _PreflightBlocked
from media_generation.service import GenerationService
from media_generation.web import WebSettings, create_app
from media_generation.web_auth import OwnerAuthenticator
from test_web_api import ORIGIN, PASSWORD, _login, _protected_qualification_paths
from media_generation.store import SQLiteStore


class _ControlledInferenceService:
    def __init__(self, database_path: Path, output_directory: Path) -> None:
        self.database_path = database_path
        self.output_directory = output_directory
        self.started: list[dict[str, object]] = []
        self.configuration_calls: list[tuple[Path, str]] = []
        self.result_context_calls: list[Path] = []
        self.canceled: list[str] = []
        self.context_error: Exception | None = None
        self.result_context_error: Exception | None = None
        self.admission_ready = True
        self.start_result: dict[str, object] | None = None
        self.work_results: list[dict[str, object]] = []
        self.session_jobs: list[dict[str, object]] = []
        self.session_suggestions: list[dict[str, object]] = []
        self.session_calls: list[dict[str, object]] = []

    def character_analysis_context(self, image_path: Path, digest: str):
        if self.context_error is not None:
            raise self.context_error
        self.configuration_calls.append((image_path, digest))
        return {
            "configuration_sha256": "c" * 64,
            "admission_ready": self.admission_ready,
        }

    def start_character_analysis(self, operation_key: str, **intent):
        self.started.append({"operation_key": operation_key, **intent})
        if self.start_result is not None:
            return self.start_result
        return {
            "status": "queued",
            "session_id": intent["session_id"],
            "job_ids": ["job-1"],
            "new_job_ids": ["job-1"],
            "reused_job_ids": [],
        }

    def character_analysis_intent(self, session_id: str, project_id: str, operation_key: str):
        started = next(
            (item for item in self.started if item["operation_key"] == operation_key),
            None,
        )
        if started is None:
            return None
        return {
            "session_id": session_id,
            "project_id": project_id,
            "character_id": started["character_id"],
            "expected_current_revision_id": started["expected_current_revision_id"],
            "references": [
                {
                    "artifact_id": item["artifact_id"],
                    "content_sha256": item["content_sha256"],
                }
                for item in started["references"]
            ],
        }

    def character_analysis_result_context(self, image_path: Path):
        self.result_context_calls.append(image_path)
        if self.result_context_error is not None:
            raise self.result_context_error
        return {"configuration_sha256": "c" * 64}

    def character_analysis_session(
        self,
        session_id: str,
        project_id: str,
        configuration_sha256: str | None = None,
        *,
        operation_key: str | None = None,
        current_references=None,
        target_is_current: bool = True,
    ):
        self.session_calls.append(
            {
                "configuration_sha256": configuration_sha256,
                "current_references": current_references,
                "target_is_current": target_is_current,
            }
        )
        return {
            "status": "complete",
            "session_id": session_id,
            "operation_key": operation_key,
            "configuration_sha256": configuration_sha256,
            "configuration_matches": configuration_sha256 == "c" * 64,
            "target_is_current": target_is_current,
            "accepted_jobs": self.session_jobs,
            "references": [],
            "suggestions": (
                self.session_suggestions
                if configuration_sha256 == "c" * 64 and target_is_current
                else []
            ),
        }

    def recover(self, *, expected_workload_kind=None):
        return {"status": "complete", "resource_state": "available"}

    def work(self, *, limit=1, claim_control=None):
        return self.work_results.pop(0) if self.work_results else {"status": "idle", "jobs": []}

    def cancel(self, job_id: str):
        self.canceled.append(job_id)
        return {"job_id": job_id, "status": "canceled"}

    def cancel_claim(self, claim):
        return {"job_id": claim.job_id, "outcome": "canceled"}


def _reference_image() -> bytes:
    stream = BytesIO()
    Image.new("RGB", (4, 3), color=(120, 80, 40)).save(stream, format="PNG")
    return stream.getvalue()


def _client(tmp_path: Path, inference_service: _ControlledInferenceService) -> TestClient:
    app_dir = tmp_path / "application"
    app_dir.mkdir(mode=0o700)
    os.chmod(app_dir, 0o700)
    database = app_dir / "studio.sqlite3"
    OwnerAuthenticator(SQLiteStore(database)).set_password(PASSWORD)
    os.chmod(database, 0o600)
    assets = tmp_path / "assets"
    assets.mkdir()
    (assets / "index.html").write_text("<!doctype html><title>Studio</title>")
    app = create_app(
        WebSettings(
            database_path=database,
            media_directory=tmp_path / "media",
            staging_directory=tmp_path / "staging",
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


def test_character_analysis_api_verifies_project_image_identity_before_queueing(
    tmp_path: Path, monkeypatch,
) -> None:
    database = tmp_path / "application" / "studio.sqlite3"
    output_directory = tmp_path / "staging"
    inference_service = _ControlledInferenceService(database, output_directory)
    with _client(tmp_path, inference_service) as client:
        csrf = _login(client)
        mutation_headers = {"Origin": ORIGIN, "X-CSRF-Token": csrf}
        project_id = client.post(
            "/api/projects",
            headers=mutation_headers,
            json={"name": "Analysis project"},
        ).json()["project_id"]
        imported = client.app.state.service.import_project_reference(
            project_id, str(uuid4()), BytesIO(_reference_image())
        )
        artifact = imported.artifact
        assert artifact is not None

        capability = client.get(
            f"/api/projects/{project_id}/character-analysis/capability"
        ).json()
        assert capability == {
            "enabled": True,
            "response_contract": CHARACTER_ANALYSIS_CONTRACT_ID,
        }
        inference_service.admission_ready = False
        admission_blocked = client.get(
            f"/api/projects/{project_id}/character-analysis/capability"
        ).json()
        assert admission_blocked == {
            "enabled": False,
            "response_contract": CHARACTER_ANALYSIS_CONTRACT_ID,
        }
        inference_service.admission_ready = True
        inference_service.context_error = _PreflightBlocked(
            "runtime_qualification_missing"
        )
        unavailable = client.get(
            f"/api/projects/{project_id}/character-analysis/capability"
        ).json()
        assert unavailable == {
            "enabled": False,
            "response_contract": CHARACTER_ANALYSIS_CONTRACT_ID,
        }
        inference_service.context_error = None
        body = {
            "session_id": "session-1",
            "character_id": None,
            "expected_current_revision_id": None,
            "references": [
                {"artifact_id": artifact.artifact_id, "sha256": artifact.sha256}
            ],
        }
        started = client.post(
            f"/api/projects/{project_id}/character-analysis",
            headers={**mutation_headers, "Idempotency-Key": "analysis-start-1"},
            json=body,
        )
        assert started.status_code == 202
        assert inference_service.started[0]["references"] == [
            {
                "artifact_id": artifact.artifact_id,
                "content_sha256": artifact.sha256,
                "image_path": artifact.path,
            }
        ]
        inference_service.start_result = {
            "status": "partial",
            "session_id": "session-1",
            "start_key_sha256": "e" * 64,
            "job_ids": ["job-1"],
            "new_job_ids": [],
            "reused_job_ids": [],
            "reason": "admission_blocked",
        }
        partial = client.post(
            f"/api/projects/{project_id}/character-analysis",
            headers={**mutation_headers, "Idempotency-Key": "analysis-start-partial"},
            json=body,
        )
        assert partial.status_code == 202
        assert partial.json()["status"] == "partial"
        assert partial.json()["job_ids"] == ["job-1"]
        inference_service.start_result = None
        changed_digest = dict(body)
        changed_digest["references"] = [
            {"artifact_id": artifact.artifact_id, "sha256": "0" * 64}
        ]
        rejected = client.post(
            f"/api/projects/{project_id}/character-analysis",
            headers={**mutation_headers, "Idempotency-Key": "analysis-start-2"},
            json=changed_digest,
        )
        assert rejected.status_code == 409
        assert rejected.json()["accepted"] is False
        assert len(inference_service.started) == 2
        full_context_calls = len(inference_service.configuration_calls)
        session = client.get(
            f"/api/projects/{project_id}/character-analysis/sessions/session-1",
            params={"operation_key": "analysis-start-1"},
        )
        assert session.status_code == 200
        assert session.json()["configuration_sha256"] == "c" * 64
        assert inference_service.configuration_calls[0][1] == artifact.sha256
        repeated_session = client.get(
            f"/api/projects/{project_id}/character-analysis/sessions/session-1",
            params={"operation_key": "analysis-start-1"},
        )
        assert repeated_session.status_code == 200
        assert repeated_session.json()["operation_key"] == "analysis-start-1"
        assert len(inference_service.result_context_calls) == 2
        assert len(inference_service.configuration_calls) == full_context_calls

        inference_service.session_jobs = [
            {
                "job_id": "accepted-analysis-job",
                "status": "running",
                "cancellation_settled": False,
            }
        ]
        inference_service.session_suggestions = [
            {
                "key": "Coat color",
                "conflict": False,
                "alternatives": [{"value": "white", "observations": []}],
            }
        ]
        get_reference_image = client.app.state.service.get_project_reference_image

        def fail_reference_verification(*_args, **_kwargs):
            raise OSError("controlled unavailable reference")

        monkeypatch.setattr(
            client.app.state.service,
            "get_project_reference_image",
            fail_reference_verification,
        )
        unavailable_reference = client.get(
            f"/api/projects/{project_id}/character-analysis/sessions/session-1",
            params={"operation_key": "analysis-start-1"},
        )
        assert unavailable_reference.status_code == 200
        assert unavailable_reference.json()["accepted_jobs"] == inference_service.session_jobs
        assert unavailable_reference.json()["suggestions"] == []
        assert inference_service.session_calls[-1]["configuration_sha256"] is None
        assert inference_service.session_calls[-1]["current_references"] == {}
        monkeypatch.setattr(
            client.app.state.service,
            "get_project_reference_image",
            get_reference_image,
        )
        project_reference_artifacts = client.app.state.service.project_reference_artifacts
        monkeypatch.setattr(
            client.app.state.service,
            "project_reference_artifacts",
            lambda _project_id: [],
        )
        missing_reference = client.get(
            f"/api/projects/{project_id}/character-analysis/sessions/session-1",
            params={"operation_key": "analysis-start-1"},
        )
        assert missing_reference.status_code == 200
        assert missing_reference.json()["accepted_jobs"] == inference_service.session_jobs
        assert missing_reference.json()["suggestions"] == []
        assert inference_service.session_calls[-1]["configuration_sha256"] is None
        assert inference_service.session_calls[-1]["current_references"] == {}
        monkeypatch.setattr(
            client.app.state.service,
            "project_reference_artifacts",
            project_reference_artifacts,
        )
        inference_service.result_context_error = _PreflightBlocked(
            "runtime_qualification_missing"
        )
        unavailable_context = client.get(
            f"/api/projects/{project_id}/character-analysis/sessions/session-1",
            params={"operation_key": "analysis-start-1"},
        )
        assert unavailable_context.status_code == 200
        assert unavailable_context.json()["accepted_jobs"] == inference_service.session_jobs
        assert unavailable_context.json()["suggestions"] == []
        assert inference_service.session_calls[-1]["configuration_sha256"] is None
        assert inference_service.session_calls[-1]["current_references"] == {}
        inference_service.result_context_error = None

        inference_service.started[0]["character_id"] = "missing-character"
        missing_target = client.get(
            f"/api/projects/{project_id}/character-analysis/sessions/session-1",
            params={"operation_key": "analysis-start-1"},
        )
        assert missing_target.status_code == 200
        assert missing_target.json()["accepted_jobs"] == inference_service.session_jobs
        assert missing_target.json()["suggestions"] == []
        assert missing_target.json()["target_is_current"] is False
        inference_service.started[0]["character_id"] = None

        monkeypatch.setattr(
            SQLiteStore,
            "get_character_analysis_request",
            lambda _store, _job_id: {"marker": {"project_id": project_id}},
        )
        canceled = client.post(
            f"/api/projects/{project_id}/character-analysis/jobs/job-1/cancel",
            headers=mutation_headers,
        )
        assert canceled.status_code == 200
        assert canceled.json() == {"job_id": "job-1", "status": "canceled"}
        assert inference_service.canceled == ["job-1"]

        cross_project_cancel = client.post(
            "/api/projects/another-project/character-analysis/jobs/job-1/cancel",
            headers=mutation_headers,
        )
        assert cross_project_cancel.status_code == 404
        assert inference_service.canceled == ["job-1"]

        other_project_id = client.post(
            "/api/projects",
            headers=mutation_headers,
            json={"name": "Other analysis project"},
        ).json()["project_id"]
        foreign_import = client.app.state.service.import_project_reference(
            other_project_id, str(uuid4()), BytesIO(_reference_image())
        )
        foreign_artifact = foreign_import.artifact
        assert foreign_artifact is not None
        foreign_reference = dict(body)
        foreign_reference["references"] = [
            {
                "artifact_id": foreign_artifact.artifact_id,
                "sha256": foreign_artifact.sha256,
            }
        ]
        foreign_response = client.post(
            f"/api/projects/{project_id}/character-analysis",
            headers={**mutation_headers, "Idempotency-Key": "foreign-reference"},
            json=foreign_reference,
        )
        assert foreign_response.status_code == 404
        assert foreign_response.json()["accepted"] is False
        assert len(inference_service.started) == 2

        character_response = client.post(
            f"/api/projects/{project_id}/characters",
            headers={**mutation_headers, "Idempotency-Key": "create-analysis-target"},
            json={
                "name": "Mira",
                "attributes": [{"key": "species", "value": "fox", "locked": True}],
                "references": [{"artifact_id": artifact.artifact_id}],
            },
        )
        assert character_response.status_code == 201
        character = character_response.json()["character"]
        stale_revision = dict(body)
        stale_revision["character_id"] = character["character_id"]
        stale_revision["expected_current_revision_id"] = "stale-revision"
        stale_response = client.post(
            f"/api/projects/{project_id}/character-analysis",
            headers={**mutation_headers, "Idempotency-Key": "stale-revision"},
            json=stale_revision,
        )
        assert stale_response.status_code == 409
        assert stale_response.json()["accepted"] is False
        assert len(inference_service.started) == 2


def test_character_analysis_api_marks_operation_conflict_as_not_accepted(
    tmp_path: Path,
) -> None:
    database = tmp_path / "application" / "studio.sqlite3"
    inference_service = _ControlledInferenceService(database, tmp_path / "staging")
    inference_service.start_result = {
        "status": "conflict",
        "reason": "operation_identity_conflict",
        "job_ids": [],
        "new_job_ids": [],
    }
    with _client(tmp_path, inference_service) as client:
        csrf = _login(client)
        mutation_headers = {"Origin": ORIGIN, "X-CSRF-Token": csrf}
        project_id = client.post(
            "/api/projects",
            headers=mutation_headers,
            json={"name": "Analysis project"},
        ).json()["project_id"]
        imported = client.app.state.service.import_project_reference(
            project_id, str(uuid4()), BytesIO(_reference_image())
        )
        artifact = imported.artifact
        assert artifact is not None

        response = client.post(
            f"/api/projects/{project_id}/character-analysis",
            headers={**mutation_headers, "Idempotency-Key": "already-bound-operation"},
            json={
                "session_id": "session-1",
                "character_id": None,
                "expected_current_revision_id": None,
                "references": [
                    {"artifact_id": artifact.artifact_id, "sha256": artifact.sha256}
                ],
            },
        )

    assert response.status_code == 409
    assert response.json()["status"] == "conflict"
    assert response.json()["accepted"] is False
    assert len(inference_service.started) == 1


def test_isolated_inference_failure_does_not_park_generation_dispatch(
    tmp_path: Path, monkeypatch
) -> None:
    monkeypatch.setattr(web, "WEB_WORKER_RESCAN_SECONDS", 0.01)
    inference_service = _ControlledInferenceService(
        tmp_path / "application" / "studio.sqlite3", tmp_path / "staging"
    )
    inference_service.work_results = [
        {"status": "idle", "jobs": []},
        {"status": "request_failed", "jobs": [{"job_id": "failed-analysis"}]},
    ]
    generation_calls = 0
    generation_completed = Event()

    def generation_work(self, *, workload_demand, claim_control):
        nonlocal generation_calls
        generation_calls += 1
        if generation_calls == 1:
            return {"status": "idle", "jobs": []}
        generation_completed.set()
        return {"status": "complete", "jobs": [{"job_id": "image-job"}]}

    monkeypatch.setattr(GenerationService, "work_web_queue", generation_work)
    with _client(tmp_path, inference_service) as client:
        deadline = time.monotonic() + 2
        while time.monotonic() < deadline and not generation_completed.is_set():
            time.sleep(0.005)

        assert generation_completed.is_set()
        assert generation_calls >= 2
        assert client.app.state.reconciliation["status"] != "attention_required"
