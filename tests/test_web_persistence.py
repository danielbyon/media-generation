"""Persistence contracts for Projects and web-owned session state."""

from pathlib import Path
import sqlite3

import pytest

from media_generation.domain import ImportedArtifact, Project
from media_generation.store import _CURRENT_SCHEMA_VERSION, SQLiteStore


def _reference_publication_record(
    database_root: Path, project_id: str, operation_id: str, publication_id: str
) -> dict[str, object]:
    return {
        "publication_id": publication_id,
        "artifact_id": f"art_{publication_id[-32:]}",
        "root": str(database_root),
        "root_dev": 1,
        "root_ino": 2,
        "root_token": "root-token",
        "stage_name": f".{publication_id}.stage",
        "stage_dev": None,
        "stage_ino": None,
        "final_name": None,
        "state": "allocated",
        "job_id": None,
        "attempt_id": None,
        "artifact_json": None,
        "sources_json": "[]",
        "created_at": "2026-12-03T12:00:00+00:00",
        "error": None,
        "project_id": project_id,
        "reference_import_id": operation_id,
        "request_sha256": "a" * 64,
    }


def _imported_artifact(artifact_id: str, sha256: str = "a" * 64) -> ImportedArtifact:
    return ImportedArtifact(
        artifact_id=artifact_id,
        path=f"references/{artifact_id}.png",
        media_type="image/png",
        image_format="PNG",
        width=1,
        height=1,
        file_size=68,
        sha256=sha256,
        created_at="2026-12-03T12:00:00+00:00",
        import_provenance={"source": "web-reference"},
    )


def test_project_round_trips_through_the_current_schema(tmp_path: Path) -> None:
    store = SQLiteStore(tmp_path / "studio.sqlite3")
    project = Project(
        project_id="proj_0123456789abcdef0123456789abcdef",
        name="Reference board",
        created_at="2026-12-03T12:00:00+00:00",
    )

    store.create_project(project)

    assert _CURRENT_SCHEMA_VERSION == 16
    assert store.get_project(project.project_id) == project
    assert store.list_projects() == [project]


def test_schema_14_preserves_web_tables_and_reference_operation_identity(
    tmp_path: Path,
) -> None:
    database = tmp_path / "studio.sqlite3"
    SQLiteStore(database)

    with sqlite3.connect(database) as connection:
        version = connection.execute("PRAGMA user_version").fetchone()[0]
        tables = {
            row[0]
            for row in connection.execute(
                "SELECT name FROM sqlite_master WHERE type = 'table'"
            )
        }
        publication_columns = {
            row[1]
            for row in connection.execute("PRAGMA table_info(artifact_publications)")
        }

    assert version == 16
    assert {"projects", "project_references", "web_owner_credentials", "web_sessions"} <= tables
    assert {"project_id", "reference_import_id", "request_sha256"} <= publication_columns


def test_credential_reset_revokes_sessions_and_rejects_stale_login(
    tmp_path: Path,
) -> None:
    store = SQLiteStore(tmp_path / "studio.sqlite3")
    first_version = store.set_owner_credential("argon2-hash-one", "2026-12-03T12:00:00+00:00")
    created = store.create_session_if_current_version(
        "a" * 64,
        "csrf-token",
        first_version,
        "2026-12-03T12:00:00+00:00",
        "2026-12-04T00:00:00+00:00",
    )

    second_version = store.set_owner_credential("argon2-hash-two", "2026-12-03T13:00:00+00:00")

    assert created is True
    assert second_version == first_version + 1
    assert store.get_web_session("a" * 64, "2026-12-03T13:00:00+00:00") is None
    assert store.create_session_if_current_version(
        "b" * 64,
        "csrf-token-two",
        first_version,
        "2026-12-03T13:00:00+00:00",
        "2026-12-04T01:00:00+00:00",
    ) is False
    assert store.owner_credential()["credential_version"] == second_version


def test_expired_session_cleanup_is_bounded(tmp_path: Path) -> None:
    store = SQLiteStore(tmp_path / "studio.sqlite3")
    version = store.set_owner_credential("argon2-hash", "2026-12-03T12:00:00+00:00")
    for index in range(130):
        assert store.create_session_if_current_version(
            f"{index:064x}",
            f"csrf-{index}",
            version,
            "2026-12-03T12:00:00+00:00",
            "2026-12-03T12:30:00+00:00",
        )

    removed = store.cleanup_expired_web_sessions("2026-12-03T13:00:00+00:00", limit=100)

    assert removed == 100
    with sqlite3.connect(store.database_path) as connection:
        remaining = connection.execute("SELECT count(*) FROM web_sessions").fetchone()[0]
    assert remaining == 30


def test_reference_import_commits_project_link_with_artifact_and_journal(
    tmp_path: Path,
) -> None:
    store = SQLiteStore(tmp_path / "studio.sqlite3")
    project = Project(
        "proj_0123456789abcdef0123456789abcdef",
        "Reference board",
        "2026-12-03T12:00:00+00:00",
    )
    store.create_project(project)
    record = _reference_publication_record(
        tmp_path / "media", project.project_id, "operation-1", "pub_0123456789abcdef0123456789abcdef"
    )
    store.create_publication(record)
    store.mark_publication_ready(
        str(record["publication_id"]),
        "art_0123456789abcdef0123456789abcdef.png",
        "{}",
    )
    artifact = _imported_artifact(str(record["artifact_id"]))

    store.complete_import(artifact, str(record["publication_id"]), (), project_id=project.project_id)

    assert store.project_reference_artifacts(project.project_id) == [artifact]
    assert store.project_reference_import(project.project_id, "operation-1")["state"] == "committed"


def test_reference_import_rejects_digest_mismatch_without_partial_commit(
    tmp_path: Path,
) -> None:
    store = SQLiteStore(tmp_path / "studio.sqlite3")
    project = Project(
        "proj_0123456789abcdef0123456789abcdef",
        "Reference board",
        "2026-12-03T12:00:00+00:00",
    )
    store.create_project(project)
    record = _reference_publication_record(
        tmp_path / "media", project.project_id, "operation-2", "pub_1123456789abcdef0123456789abcdef"
    )
    store.create_publication(record)
    store.mark_publication_ready(
        str(record["publication_id"]),
        "art_1123456789abcdef0123456789abcdef.png",
        "{}",
    )

    with pytest.raises(RuntimeError, match="do not match"):
        store.complete_import(
            _imported_artifact(str(record["artifact_id"]), "b" * 64),
            str(record["publication_id"]),
            (),
            project_id=project.project_id,
        )

    assert store.project_reference_import(project.project_id, "operation-2")["state"] == "ready"
    assert store.project_reference_artifacts(project.project_id) == []


def test_schema_12_is_rejected_without_modification(tmp_path: Path) -> None:
    database = tmp_path / "qualified-schema-12.sqlite3"
    with sqlite3.connect(database) as connection:
        connection.execute("CREATE TABLE qualification_marker (value TEXT)")
        connection.execute("INSERT INTO qualification_marker VALUES ('preserve')")
        connection.execute("PRAGMA user_version = 12")

    before = database.read_bytes()
    with pytest.raises(RuntimeError, match="schema version 12"):
        SQLiteStore(database)

    assert database.read_bytes() == before


def test_project_reference_and_media_survive_full_app_process_restart(
    tmp_path: Path,
) -> None:
    """Restart Uvicorn and read committed state through a fresh HTTP process."""
    from contextlib import contextmanager
    from hashlib import sha256
    from http.cookiejar import CookieJar
    from io import BytesIO
    import json
    import os
    import signal
    import subprocess
    import sys
    import time
    from urllib.error import URLError
    from urllib.request import HTTPCookieProcessor, Request, build_opener
    from uuid import uuid4

    import media_generation
    from PIL import Image

    from media_generation.web import ProtectedQualificationPaths, prepare_application_database
    from media_generation.web_auth import OwnerAuthenticator

    qualification = tmp_path / "qualification"
    qualification.mkdir()
    qualified_database = qualification / "schema-12.sqlite3"
    with sqlite3.connect(qualified_database) as connection:
        connection.execute("PRAGMA user_version = 12")
        connection.execute("CREATE TABLE marker (value TEXT)")
        connection.execute("INSERT INTO marker VALUES ('preserve')")
    qualified_media = qualification / "media"
    qualified_evidence = qualification / "evidence"
    qualified_media.mkdir()
    qualified_evidence.mkdir()
    (qualified_media / "qualified.bin").write_bytes(b"qualified media fixture")
    (qualified_evidence / "accepted.txt").write_bytes(b"qualification evidence fixture")
    protected_bytes = {
        path: path.read_bytes() for path in qualification.rglob("*") if path.is_file()
    }
    protected = ProtectedQualificationPaths(
        qualified_database, qualified_media, qualified_evidence
    )
    database = prepare_application_database(
        tmp_path / "application" / "studio.sqlite3",
        protected_qualification_paths=protected,
    )
    password = "disposable process restart owner password"
    OwnerAuthenticator(SQLiteStore(database)).set_password(password)
    assets = tmp_path / "assets"
    assets.mkdir()
    (assets / "index.html").write_text("<!doctype html><title>Restart fixture</title>")
    # Each invocation constructs the entire app and runs startup reconciliation.
    launcher = r'''
import os
from pathlib import Path
import socket
import uvicorn
from media_generation.adapters import DeterministicCpuAdapter
from media_generation.web import ProtectedQualificationPaths, WebSettings, create_app
root = Path(os.environ["RESTART_TEST_ROOT"])
sock = socket.socket()
sock.bind(("127.0.0.1", 0))
port = sock.getsockname()[1]
origin = f"http://127.0.0.1:{port}"
app = create_app(WebSettings(
    database_path=root / "application" / "studio.sqlite3",
    media_directory=root / "media",
    staging_directory=root / "staging",
    protected_qualification_paths=ProtectedQualificationPaths(
        root / "qualification" / "schema-12.sqlite3",
        root / "qualification" / "media",
        root / "qualification" / "evidence",
    ),
    public_origin=origin,
    assets_directory=root / "assets",
), adapter=DeterministicCpuAdapter())
(root / "process-origin.txt").write_text(origin)
uvicorn.Server(uvicorn.Config(app, log_level="warning", access_log=False)).run(sockets=[sock])
'''
    environment = {
        **os.environ,
        "RESTART_TEST_ROOT": str(tmp_path),
        "PYTHONPATH": str(Path(media_generation.__file__).resolve().parent.parent),
    }
    opener = build_opener(HTTPCookieProcessor(CookieJar()))

    @contextmanager
    def running_app():
        ready = tmp_path / "process-origin.txt"
        ready.unlink(missing_ok=True)
        with (tmp_path / "process.log").open("a") as log:
            process = subprocess.Popen(
                [sys.executable, "-c", launcher], cwd=tmp_path,
                env=environment, stdout=log, stderr=log,
            )
            try:
                deadline = time.monotonic() + 20
                while time.monotonic() < deadline:
                    assert process.poll() is None, (tmp_path / "process.log").read_text()
                    if ready.exists():
                        origin = ready.read_text()
                        try:
                            with opener.open(origin + "/api/auth/session", timeout=1) as response:
                                assert response.status == 200
                            break
                        except URLError:
                            pass
                    time.sleep(0.05)
                else:
                    pytest.fail("application process did not become ready")
                yield origin, process.pid
            finally:
                if process.poll() is None:
                    process.terminate()
                try:
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait(timeout=5)
                    pytest.fail("application process did not stop gracefully")
            assert process.returncode in {0, -signal.SIGTERM}

    def request(origin, path, *, method="GET", body=None, headers=None):
        with opener.open(Request(
            origin + path, data=body, method=method, headers=headers or {},
        ), timeout=10) as response:
            return response.status, response.read()

    def login(origin):
        status, _ = request(
            origin, "/api/auth/login", method="POST",
            body=json.dumps({"password": password}).encode(),
            headers={"Origin": origin, "Content-Type": "application/json"},
        )
        assert status == 200
        _, session = request(origin, "/api/auth/session")
        return {"Origin": origin, "X-CSRF-Token": json.loads(session)["csrf_token"]}

    image_stream = BytesIO()
    Image.new("RGB", (4, 3), (12, 34, 56)).save(image_stream, format="PNG")
    image = image_stream.getvalue()
    operation = str(uuid4())
    with running_app() as (origin, first_pid):
        headers = login(origin)
        status, created = request(
            origin, "/api/projects", method="POST",
            body=json.dumps({"name": "Persistent reference board"}).encode(),
            headers={**headers, "Content-Type": "application/json"},
        )
        assert status == 201
        project = json.loads(created)
        prefix = f"/api/projects/{project['project_id']}"
        boundary = "restart-fixture-boundary"
        multipart = (
            f'--{boundary}\r\nContent-Disposition: form-data; name="file"; filename="reference.png"\r\n'
            'Content-Type: image/png\r\n\r\n'
        ).encode() + image + f"\r\n--{boundary}--\r\n".encode()
        status, imported = request(
            origin, prefix + "/reference-imports", method="POST", body=multipart,
            headers={**headers, "X-Reference-Import-ID": operation,
                     "Content-Type": f"multipart/form-data; boundary={boundary}"},
        )
        assert status == 201
        result = json.loads(imported)
        assert result["state"] == "committed"
        artifact = result["artifact"]
        assert artifact["sha256"] == sha256(image).hexdigest()
        _, references = request(origin, prefix + "/references")
        assert json.loads(references) == [artifact]

    with running_app() as (origin, second_pid):
        assert first_pid != second_pid
        login(origin)
        _, persisted = request(origin, prefix)
        assert json.loads(persisted) == project
        _, persisted_references = request(origin, prefix + "/references")
        assert json.loads(persisted_references) == [artifact]
        _, persisted_operation = request(origin, prefix + "/reference-imports/" + operation)
        assert json.loads(persisted_operation) == result
        status, persisted_image = request(
            origin, prefix + f"/references/{artifact['artifact_id']}/image"
        )
        assert status == 200
        assert persisted_image == image
        assert sha256(persisted_image).hexdigest() == artifact["sha256"]

    assert {
        path: path.read_bytes() for path in qualification.rglob("*") if path.is_file()
    } == protected_bytes


@pytest.mark.parametrize(
    ("escape", "message"),
    [
        ("package", "application was not imported from the installed wheel target"),
        ("assets", "static assets escaped the installed wheel target"),
        ("asset-file", "packaged static asset escaped the installed wheel target"),
    ],
)
def test_browser_launcher_rejects_paths_outside_installed_target(
    tmp_path: Path, escape: str, message: str,
) -> None:
    import os
    import subprocess
    import sys

    import media_generation

    installed = tmp_path / "installed"
    installed.mkdir()
    package = installed / "media_generation"
    source_package = Path(media_generation.__file__).resolve().parent
    if escape == "package":
        package.symlink_to(source_package, target_is_directory=True)
    else:
        package.mkdir()
        (package / "__init__.py").write_text("")
        external = tmp_path / "external-assets"
        external.mkdir()
        (external / "index.html").write_text("<!doctype html><title>External fixture</title>")
        assets = package / "web_static"
        if escape == "assets":
            assets.symlink_to(external, target_is_directory=True)
        else:
            assets.mkdir()
            (assets / "index.html").symlink_to(external / "index.html")
    result = subprocess.run(
        [sys.executable, "-I", str(Path(__file__).resolve().parents[1] / "frontend" / "e2e_server.py")],
        cwd=tmp_path,
        env={**os.environ, "E2E_INSTALLED_ROOT": str(installed)},
        capture_output=True, text=True, timeout=10,
    )

    assert result.returncode != 0
    assert message in result.stderr
    assert not (tmp_path / "application").exists()
