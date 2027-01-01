"""HTTP boundaries for the same-origin Projects application."""

from io import BytesIO
import asyncio
import concurrent.futures
from contextvars import ContextVar
import os
from pathlib import Path
from queue import Queue
import sqlite3
import threading
import pytest
from uuid import uuid4

from fastapi.testclient import TestClient
from PIL import Image
from starlette.requests import ClientDisconnect

from media_generation.adapters import DeterministicCpuAdapter
import media_generation.web as web
from media_generation.store import SQLiteStore
from media_generation.web_auth import AuthenticationWorkOverloaded, OwnerAuthenticator
from media_generation.web import (
    MAX_MULTIPART_OVERHEAD,
    ProtectedQualificationPaths,
    WebSettings,
    _WebBoundaryMiddleware,
    create_app,
    prepare_application_database,
    prepare_web_storage_paths,
)
from media_generation.service import MAX_REFERENCE_IMAGE_BYTES


PASSWORD = "correct horse battery staple 2026"
ORIGIN = "http://127.0.0.1"


def _png_bytes(color: tuple[int, int, int] = (24, 48, 72)) -> bytes:
    output = BytesIO()
    Image.new("RGB", (3, 2), color).save(output, format="PNG")
    return output.getvalue()


def _multipart_chunks(boundary: str, file_size: int):
    prefix = (
        f"--{boundary}\r\n"
        'Content-Disposition: form-data; name="file"; filename="large.png"\r\n'
        "Content-Type: image/png\r\n\r\n"
    ).encode("ascii")
    suffix = f"\r\n--{boundary}--\r\n".encode("ascii")
    yield prefix
    remaining = file_size
    chunk = b"x" * (64 * 1024)
    while remaining:
        amount = min(remaining, len(chunk))
        yield chunk[:amount]
        remaining -= amount
    yield suffix


def _protected_qualification_paths(root: Path) -> ProtectedQualificationPaths:
    root.mkdir(mode=0o700, parents=True, exist_ok=True)
    media = root / "media"
    evidence = root / "evidence"
    media.mkdir(mode=0o700, exist_ok=True)
    evidence.mkdir(mode=0o700, exist_ok=True)
    database = root / "qualification.sqlite3"
    if not database.exists():
        database.write_bytes(b"protected qualification fixture")
    return ProtectedQualificationPaths(database, media, evidence)


def _client(
    tmp_path: Path,
    *,
    adapter=None,
    inference_service_factory=None,
) -> TestClient:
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
    inference_service = (
        None
        if inference_service_factory is None
        else inference_service_factory(database, tmp_path)
    )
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
        adapter=adapter or DeterministicCpuAdapter(),
        inference_service=inference_service,
    )
    return TestClient(app, base_url=ORIGIN)


def test_create_app_requires_an_explicit_generation_adapter(tmp_path: Path) -> None:
    application_directory = tmp_path / "application"
    application_directory.mkdir(mode=0o700)
    assets = tmp_path / "assets"
    assets.mkdir()
    (assets / "index.html").write_text("<!doctype html><title>Studio</title>")

    with pytest.raises(ValueError, match="adapter must be explicitly configured"):
        create_app(
            WebSettings(
                database_path=application_directory / "studio.sqlite3",
                media_directory=tmp_path / "media",
                staging_directory=tmp_path / "staging",
                protected_qualification_paths=_protected_qualification_paths(
                    tmp_path / "qualification"
                ),
                public_origin=ORIGIN,
                assets_directory=assets,
            )
        )

    assert not (application_directory / "studio.sqlite3").exists()


def _wait_for_startup_reconciliation(client: TestClient) -> None:
    async def wait_until_ready() -> None:
        state = client.app.state
        async with asyncio.timeout(2):
            while state.reconciliation["status"] == "recovering":
                assert not state.web_worker_task.done()
                await asyncio.sleep(0.005)
        assert state.reconciliation["worker_state"] == "ready", state.reconciliation
        assert state.reconciliation["imports_blocked"] is False

    assert client.portal is not None
    client.portal.call(wait_until_ready)


def _login(client: TestClient) -> str:
    response = client.post(
        "/api/auth/login",
        headers={"Origin": ORIGIN},
        json={"password": PASSWORD},
    )
    assert response.status_code == 200
    assert "httponly" in response.headers["set-cookie"].lower()
    assert "samesite=strict" in response.headers["set-cookie"].lower()
    session = client.get("/api/auth/session")
    assert session.json()["authenticated"] is True
    return session.json()["csrf_token"]


def test_login_requires_exact_origin_and_authenticated_writes_require_csrf(
    tmp_path: Path,
) -> None:
    with _client(tmp_path) as client:
        assert client.get("/").status_code == 200
        assert client.get("/api/projects").status_code == 401
        assert client.post(
            "/api/auth/login",
            headers={"Origin": "https://attacker.example"},
            json={"password": PASSWORD},
        ).status_code == 403

        csrf = _login(client)
        response = client.post(
            "/api/projects",
            headers={"Origin": ORIGIN},
            json={"name": "Reference board"},
        )
        assert response.status_code == 403
        response = client.post(
            "/api/projects",
            headers={"Origin": ORIGIN, "X-CSRF-Token": csrf},
            json={"name": "Reference board"},
        )
        assert response.status_code == 201
        assert response.json()["name"] == "Reference board"
        assert "cache-control" in response.headers
        assert "no-store" in response.headers["cache-control"]


def test_malformed_login_diagnostics_do_not_echo_credentials(tmp_path: Path) -> None:
    secret = "login-secret-sentinel-" + ("x" * 1100)
    with _client(tmp_path) as client:
        response = client.post(
            "/api/auth/login",
            headers={"Origin": ORIGIN},
            json={"password": secret},
        )

    assert response.status_code == 422
    assert response.json() == {"detail": "invalid login request"}
    assert secret not in response.text


def test_login_hash_capacity_returns_retryable_overload(tmp_path: Path) -> None:
    with _client(tmp_path) as client:
        async def overloaded(password: str, client_address: str):
            raise AuthenticationWorkOverloaded

        client.app.state.authenticator.login = overloaded
        response = client.post(
            "/api/auth/login",
            headers={"Origin": ORIGIN},
            json={"password": PASSWORD},
        )

    assert response.status_code == 503
    assert response.headers["retry-after"] == "1"
    assert response.json() == {"detail": "login temporarily unavailable"}


def test_reference_upload_status_and_media_read_share_the_authenticated_origin(
    tmp_path: Path,
) -> None:
    with _client(tmp_path) as client:
        csrf = _login(client)
        headers = {"Origin": ORIGIN, "X-CSRF-Token": csrf}
        project = client.post(
            "/api/projects",
            headers=headers,
            json={"name": "Reference board"},
        ).json()
        operation_id = str(uuid4())
        image = _png_bytes()
        upload = client.post(
            f"/api/projects/{project['project_id']}/reference-imports",
            headers={**headers, "X-Reference-Import-ID": operation_id},
            files={"file": ("reference.png", image, "image/png")},
        )

        assert upload.status_code == 201
        artifact = upload.json()["artifact"]
        assert "path" not in artifact
        assert client.get(
            f"/api/projects/{project['project_id']}/reference-imports/{operation_id}"
        ).json()["state"] == "committed"
        media = client.get(
            f"/api/projects/{project['project_id']}/references/{artifact['artifact_id']}/image"
        )
        assert media.status_code == 200
        assert media.content == image
        assert media.headers["content-type"] == "image/png"
        assert "no-store" in media.headers["cache-control"]
        assert client.get("/api/unknown").status_code == 404
        assert "text/html" not in client.get("/api/unknown").headers.get(
            "content-type", ""
        )


def test_live_unresolved_import_blocks_writes_but_keeps_status_and_reads(
    tmp_path: Path,
) -> None:
    with _client(tmp_path) as client:
        csrf = _login(client)
        headers = {"Origin": ORIGIN, "X-CSRF-Token": csrf}
        project = client.post(
            "/api/projects",
            headers=headers,
            json={"name": "Recovery board"},
        ).json()
        project_id = project["project_id"]

        _wait_for_startup_reconciliation(client)
        first_operation = str(uuid4())
        first_image = _png_bytes()
        first_upload = client.post(
            f"/api/projects/{project_id}/reference-imports",
            headers={**headers, "X-Reference-Import-ID": first_operation},
            files={"file": ("first.png", first_image, "image/png")},
        )
        assert first_upload.status_code == 201
        first_artifact = first_upload.json()["artifact"]

        def stop_after_ready(checkpoint: str) -> None:
            if checkpoint == "ready_committed":
                raise RuntimeError("simulated lost acknowledgement")

        client.app.state.service._publication.checkpoint = stop_after_ready
        unresolved_operation = str(uuid4())
        unresolved = client.post(
            f"/api/projects/{project_id}/reference-imports",
            headers={
                **headers,
                "X-Reference-Import-ID": unresolved_operation,
            },
            files={"file": ("second.png", _png_bytes(), "image/png")},
        )

        assert unresolved.status_code == 503
        assert unresolved.json()["state"] == "unresolved"
        operation_status = client.get(
            f"/api/projects/{project_id}/reference-imports/{unresolved_operation}"
        )
        assert operation_status.status_code == 200
        assert operation_status.json()["state"] == "unresolved"
        assert client.get("/api/status").json()["imports_blocked"] is True
        assert client.get("/api/projects").status_code == 200
        media = client.get(
            f"/api/projects/{project_id}/references/{first_artifact['artifact_id']}/image"
        )
        assert media.status_code == 200
        assert media.content == first_image

        # The service guard remains authoritative if an API status snapshot is stale.
        client.app.state.reconciliation["imports_blocked"] = False
        paused = client.post(
            f"/api/projects/{project_id}/reference-imports",
            headers={**headers, "X-Reference-Import-ID": str(uuid4())},
            files={"file": ("third.png", _png_bytes(), "image/png")},
        )
        assert paused.status_code == 503
        assert paused.json()["detail"] == "reference uploads are paused"


def test_unknown_host_is_rejected_and_proxy_mode_requires_https_trust(
    tmp_path: Path,
) -> None:
    with _client(tmp_path) as client:
        assert client.get("/", headers={"Host": "attacker.example"}).status_code == 400

    database = tmp_path / "proxy" / "studio.sqlite3"
    assets = tmp_path / "proxy-assets"
    assets.mkdir()
    (assets / "index.html").write_text("<!doctype html>")
    try:
        create_app(
            WebSettings(
                database_path=database,
                media_directory=tmp_path / "proxy-media",
                staging_directory=tmp_path / "proxy-staging",
                protected_qualification_paths=_protected_qualification_paths(
                    tmp_path / "proxy-qualification"
                ),
                public_origin="https://studio.example.test",
                assets_directory=assets,
            ),
            adapter=DeterministicCpuAdapter(),
        )
    except ValueError as error:
        assert "trusted proxy" in str(error)
    else:
        raise AssertionError("HTTPS proxy mode accepted without a trusted proxy")


def test_chunked_upload_limit_counts_raw_body_without_content_length() -> None:
    events: list[dict[str, object]] = []
    body = bytes(MAX_REFERENCE_IMAGE_BYTES + MAX_MULTIPART_OVERHEAD + 1)

    async def receive() -> dict[str, object]:
        return {"type": "http.request", "body": body, "more_body": False}

    async def send(event: dict[str, object]) -> None:
        events.append(event)

    async def downstream(scope: dict[str, object], inner_receive: object, inner_send: object) -> None:
        await inner_receive()

    middleware = _WebBoundaryMiddleware(
        downstream,
        expected_authority="127.0.0.1",
        expected_scheme="http",
    )
    scope = {
        "type": "http",
        "method": "POST",
        "path": "/api/projects/proj_1/reference-imports",
        "scheme": "http",
        "headers": [(b"host", b"127.0.0.1")],
    }

    asyncio.run(middleware(scope, receive, send))

    assert events[0]["status"] == 413


def test_declared_oversized_scene_planning_is_definitive_before_enqueue() -> None:
    events: list[dict[str, object]] = []
    downstream_calls = 0

    async def receive() -> dict[str, object]:
        return {"type": "http.request", "body": b"", "more_body": False}

    async def send(event: dict[str, object]) -> None:
        events.append(event)

    async def downstream(scope: dict[str, object], inner_receive: object, inner_send: object) -> None:
        nonlocal downstream_calls
        downstream_calls += 1

    middleware = _WebBoundaryMiddleware(
        downstream, expected_authority="127.0.0.1", expected_scheme="http"
    )
    scope = {
        "type": "http", "method": "POST",
        "path": "/api/projects/proj_1/characters/char_1/scene-planning",
        "scheme": "http",
        "headers": [(b"host", b"127.0.0.1"), (b"content-length", str(web.MAX_SMALL_REQUEST_BYTES + 1).encode())],
    }

    asyncio.run(middleware(scope, receive, send))

    assert events[0]["status"] == 413
    assert b'"accepted":false' in events[1]["body"]
    assert b"scene_planning_request_too_large" in events[1]["body"]
    assert downstream_calls == 0

    for path in ("/api/projects/proj_1/other", "/api/projects/proj_1/characters/char_1/scene-planning"):
        generic_events: list[dict[str, object]] = []
        generic_calls = 0

        async def generic_receive() -> dict[str, object]:
            return {"type": "http.request", "body": b"x" * (web.MAX_SMALL_REQUEST_BYTES + 1), "more_body": False}

        async def generic_send(event: dict[str, object]) -> None:
            generic_events.append(event)

        async def generic_downstream(scope: dict[str, object], inner_receive: object, inner_send: object) -> None:
            nonlocal generic_calls
            generic_calls += 1
            await inner_receive()

        generic_middleware = _WebBoundaryMiddleware(
            generic_downstream, expected_authority="127.0.0.1", expected_scheme="http"
        )
        generic_scope = {**scope, "path": path, "headers": [(b"host", b"127.0.0.1")]}
        asyncio.run(generic_middleware(generic_scope, generic_receive, generic_send))

        assert generic_events[0]["status"] == 413
        assert b"scene_planning_request_too_large" not in generic_events[1]["body"]
        assert generic_calls == 1


def test_authenticated_chunked_oversized_multipart_cleans_parser_files(
    tmp_path: Path,
    monkeypatch,
) -> None:
    import httpx2
    import tempfile

    boundary = "oversized-chunked-body-boundary"
    temporary_directories: list[Path] = []
    original_temporary_file = tempfile.TemporaryFile

    def track_temporary_file(*args, **kwargs):
        temporary_directories.append(Path(kwargs.get("dir") or tempfile.gettempdir()))
        return original_temporary_file(*args, **kwargs)

    monkeypatch.setattr(tempfile, "TemporaryFile", track_temporary_file)
    with _client(tmp_path) as client:
        csrf = _login(client)
        project = client.post(
            "/api/projects",
            headers={"Origin": ORIGIN, "X-CSRF-Token": csrf},
            json={"name": "Chunked board"},
        ).json()
        body_limit = MAX_REFERENCE_IMAGE_BYTES + MAX_MULTIPART_OVERHEAD
        prefix = (
            f"--{boundary}\r\n"
            'Content-Disposition: form-data; name="file"; filename="large.png"\r\n'
            "Content-Type: image/png\r\n\r\n"
        ).encode("ascii")
        suffix = f"\r\n--{boundary}--\r\n".encode("ascii")
        file_size = body_limit + 1 - len(prefix) - len(suffix)
        operation_id = str(uuid4())
        async def body_chunks():
            for chunk in _multipart_chunks(boundary, file_size):
                yield chunk

        async def send_chunked_request():
            async with httpx2.AsyncClient(
                transport=httpx2.ASGITransport(app=client.app),
                base_url=ORIGIN,
            ) as async_client:
                request = async_client.build_request(
                    "POST",
                    f"/api/projects/{project['project_id']}/reference-imports",
                    headers={
                        "Origin": ORIGIN,
                        "Cookie": (
                            "media_generation_session="
                            f"{client.cookies.get('media_generation_session')}"
                        ),
                        "X-CSRF-Token": csrf,
                        "X-Reference-Import-ID": operation_id,
                        "Content-Type": f"multipart/form-data; boundary={boundary}",
                    },
                    content=body_chunks(),
                )
                assert request.headers.get("transfer-encoding") == "chunked"
                assert "content-length" not in request.headers
                return await async_client.send(request)

        response = asyncio.run(send_chunked_request())

        assert response.status_code == 413
        assert temporary_directories == [tmp_path / "staging"]
        assert list((tmp_path / "staging").iterdir()) == []
        assert client.app.state.service._store.project_reference_import(
            project["project_id"], operation_id
        ) is None


def test_authenticated_interrupted_multipart_cleans_parser_files(
    tmp_path: Path,
    monkeypatch,
) -> None:
    import tempfile

    boundary = "interrupted-upload-body-boundary"
    temporary_directories: list[Path] = []
    original_temporary_file = tempfile.TemporaryFile

    def track_temporary_file(*args, **kwargs):
        temporary_directories.append(Path(kwargs.get("dir") or tempfile.gettempdir()))
        return original_temporary_file(*args, **kwargs)

    monkeypatch.setattr(tempfile, "TemporaryFile", track_temporary_file)
    with _client(tmp_path) as client:
        csrf = _login(client)
        project = client.post(
            "/api/projects",
            headers={"Origin": ORIGIN, "X-CSRF-Token": csrf},
            json={"name": "Interrupted board"},
        ).json()
        operation_id = str(uuid4())
        prefix = (
            f"--{boundary}\r\n"
            'Content-Disposition: form-data; name="file"; filename="partial.png"\r\n'
            "Content-Type: image/png\r\n\r\n"
        ).encode("ascii")
        messages = [
            {
                "type": "http.request",
                "body": prefix + b"x" * (2 * 1024 * 1024),
                "more_body": True,
            },
            {"type": "http.disconnect"},
        ]
        path = f"/api/projects/{project['project_id']}/reference-imports"
        cookie = client.cookies.get("media_generation_session")
        scope = {
            "type": "http",
            "asgi": {"version": "3.0", "spec_version": "2.3"},
            "http_version": "1.1",
            "method": "POST",
            "scheme": "http",
            "path": path,
            "raw_path": path.encode("ascii"),
            "query_string": b"",
            "root_path": "",
            "headers": [
                (b"host", b"127.0.0.1"),
                (b"origin", ORIGIN.encode("ascii")),
                (b"cookie", f"media_generation_session={cookie}".encode("ascii")),
                (b"x-csrf-token", csrf.encode("ascii")),
                (b"x-reference-import-id", operation_id.encode("ascii")),
                (
                    b"content-type",
                    f"multipart/form-data; boundary={boundary}".encode("ascii"),
                ),
            ],
            "client": ("testclient", 50000),
            "server": ("testserver", 80),
            "app": client.app,
        }
        sent: list[dict[str, object]] = []

        async def receive() -> dict[str, object]:
            message = messages.pop(0)
            if message["type"] == "http.disconnect":
                assert temporary_directories == [tmp_path / "staging"], (
                    "multipart parser did not create a staged upload before disconnect"
                )
            return message

        async def send(message: dict[str, object]) -> None:
            sent.append(message)

        with pytest.raises(ClientDisconnect):
            asyncio.run(client.app(scope, receive, send))

        assert list((tmp_path / "staging").iterdir()) == []
        assert client.app.state.service._store.project_reference_import(
            project["project_id"], operation_id
        ) is None


def test_overlapping_storage_paths_fail_before_creating_directories(
    tmp_path: Path,
) -> None:
    media = tmp_path / "shared-storage"

    try:
        prepare_web_storage_paths(
            media / "studio.sqlite3",
            media,
            media / "staging",
            protected_qualification_paths=_protected_qualification_paths(
                tmp_path / "qualification"
            ),
        )
    except ValueError as error:
        assert "must not overlap" in str(error)
    else:
        raise AssertionError("overlapping storage paths were accepted")

    assert not media.exists()


def test_storage_paths_do_not_alias_qualification_database_media_or_evidence(
    tmp_path: Path,
) -> None:
    protected = tmp_path / "qualification"
    protected_media = protected / "media"
    protected_evidence = protected / "evidence"
    protected_media.mkdir(mode=0o700, parents=True)
    protected_evidence.mkdir(mode=0o700)
    media_file = protected_media / "accepted-media.bin"
    media_file.write_bytes(b"protected qualification media")
    protected_database = protected / "qualification.sqlite3"
    protected_database.write_bytes(b"schema-12 qualification fixture")
    original = protected_database.read_bytes()
    evidence_file = protected_evidence / "accepted-evidence.json"
    evidence_file.write_bytes(b"protected qualification evidence")
    evidence_file.chmod(0o600)

    def entries(root: Path) -> tuple[str, ...]:
        return tuple(
            sorted(path.relative_to(root).as_posix() for path in root.rglob("*"))
        )

    media_entries = entries(protected_media)
    evidence_entries = entries(protected_evidence)

    unsafe_paths = [
        (
            protected_media / "application.sqlite3",
            tmp_path / "media-a",
            tmp_path / "staging-a",
            "protected qualification media",
        ),
        (
            tmp_path / "qualification-alias" / "application.sqlite3",
            tmp_path / "media-b",
            tmp_path / "staging-b",
            "protected qualification evidence",
        ),
    ]
    (tmp_path / "qualification-alias").symlink_to(
        protected_evidence, target_is_directory=True
    )
    for database, media, staging, protected_root in unsafe_paths:
        try:
            prepare_web_storage_paths(
                database,
                media,
                staging,
                protected_qualification_paths=_protected_qualification_paths(
                    protected
                ),
            )
        except ValueError as error:
            assert protected_root in str(error)
        else:
            raise AssertionError("application storage overlapped a protected root")
        assert not database.exists()
        assert not media.exists()
        assert not staging.exists()
        assert protected_database.read_bytes() == original
        assert media_file.read_bytes() == b"protected qualification media"
        assert evidence_file.read_bytes() == b"protected qualification evidence"
        assert entries(protected_media) == media_entries
        assert entries(protected_evidence) == evidence_entries

    hardlink = tmp_path / "database-hardlink.sqlite3"
    os.link(protected_database, hardlink)
    os.chmod(hardlink, 0o600)
    try:
        prepare_web_storage_paths(
            hardlink,
            tmp_path / "media-c",
            tmp_path / "staging-c",
            protected_qualification_paths=_protected_qualification_paths(
                protected
            ),
        )
    except ValueError as error:
        assert "protected qualification database" in str(error)
    else:
        raise AssertionError("application database hard link was accepted")
    assert not (tmp_path / "media-c").exists()
    assert not (tmp_path / "staging-c").exists()
    assert protected_database.read_bytes() == original

    evidence_hardlink = tmp_path / "evidence-hardlink.sqlite3"
    os.link(evidence_file, evidence_hardlink)
    try:
        prepare_web_storage_paths(
            evidence_hardlink,
            tmp_path / "media-d",
            tmp_path / "staging-d",
            protected_qualification_paths=_protected_qualification_paths(
                protected
            ),
        )
    except ValueError as error:
        assert "filesystem aliases" in str(error)
    else:
        raise AssertionError("application database aliased protected evidence")
    assert not (tmp_path / "media-d").exists()
    assert not (tmp_path / "staging-d").exists()
    assert evidence_file.read_bytes() == b"protected qualification evidence"


def test_password_setup_refuses_the_protected_qualification_database(
    tmp_path: Path,
) -> None:
    protected_paths = _protected_qualification_paths(tmp_path / "qualification")
    original = protected_paths.database.read_bytes()

    try:
        prepare_application_database(
            protected_paths.database,
            protected_qualification_paths=protected_paths,
        )
    except ValueError as error:
        assert "protected qualification database" in str(error)
    else:
        raise AssertionError("password setup accepted the qualification database")

    assert protected_paths.database.read_bytes() == original
    assert not (tmp_path / "application").exists()


@pytest.mark.parametrize("protected_name", ("media", "evidence"))
def test_storage_paths_reject_nested_directory_identity_aliases_before_creation(
    tmp_path: Path,
    monkeypatch,
    protected_name: str,
) -> None:
    protected = _protected_qualification_paths(tmp_path / "qualification")
    protected_root = getattr(protected, protected_name)
    nested = protected_root / "nested"
    nested.mkdir(mode=0o700)
    marker = nested / "marker.bin"
    marker.write_bytes(b"protected nested resource")

    def entries(root: Path) -> tuple[str, ...]:
        return tuple(
            sorted(path.relative_to(root).as_posix() for path in root.rglob("*"))
        )

    protected_entries = entries(protected_root)
    storage_alias = tmp_path / "storage-alias"
    storage_alias.mkdir(mode=0o700)
    storage_path = storage_alias / "new-media"
    nested_identity = os.stat(nested).st_dev, os.stat(nested).st_ino
    original_identity_lookup = web._nearest_existing_directory_identity

    def alias_identity(path: Path) -> tuple[int, int]:
        identity = original_identity_lookup(path)
        if path == storage_path:
            return nested_identity
        return identity

    monkeypatch.setattr(
        web, "_nearest_existing_directory_identity", alias_identity
    )
    database = tmp_path / "application" / "studio.sqlite3"
    staging = tmp_path / "staging"
    try:
        prepare_web_storage_paths(
            database,
            storage_path,
            staging,
            protected_qualification_paths=protected,
        )
    except ValueError as error:
        assert f"aliases protected qualification {protected_name}" in str(error)
    else:
        raise AssertionError("nested protected directory alias was accepted")

    assert not database.parent.exists()
    assert not staging.exists()
    assert not storage_path.exists()
    assert marker.read_bytes() == b"protected nested resource"
    assert entries(protected_root) == protected_entries


def test_storage_paths_reject_database_mount_alias_before_creation(
    tmp_path: Path,
    monkeypatch,
) -> None:
    protected = _protected_qualification_paths(tmp_path / "qualification")
    application = tmp_path / "application"
    application.mkdir(mode=0o700)
    database = application / "studio.sqlite3"
    database.write_bytes(b"application database fixture")
    database.chmod(0o600)
    original = database.read_bytes()
    original_mount_check = web._is_mount_point

    def mount_alias(path: Path) -> bool:
        return path == database or original_mount_check(path)

    monkeypatch.setattr(web, "_is_mount_point", mount_alias)
    media = tmp_path / "media"
    staging = tmp_path / "staging"
    try:
        prepare_web_storage_paths(
            database,
            media,
            staging,
            protected_qualification_paths=protected,
        )
    except ValueError as error:
        assert "application database must not be a mount point" in str(error)
    else:
        raise AssertionError("application database mount alias was accepted")

    assert database.read_bytes() == original
    assert not media.exists()
    assert not staging.exists()


def test_mountinfo_path_parser_decodes_escaped_mountpoint() -> None:
    protected_file = Path("/tmp/qualification evidence.sqlite3")
    mount_info = (
        "36 25 0:31 / /tmp/qualification\\040evidence.sqlite3 "
        "rw,relatime - ext4 /dev/example rw"
    )

    assert web._mountinfo_contains_path(protected_file, mount_info)
    assert not web._mountinfo_contains_path(Path("/tmp/other.sqlite3"), mount_info)


@pytest.mark.parametrize(
    "same_content",
    [True, False],
    ids=["identical-image-bytes", "different-image-bytes"],
)
def test_project_and_character_reference_routes_share_transfer_capacity(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    same_content: bool,
) -> None:
    with _client(tmp_path) as client:
        csrf = _login(client)
        headers = {"Origin": ORIGIN, "X-CSRF-Token": csrf}
        project = client.post(
            "/api/projects",
            headers=headers,
            json={"name": "Shared media"},
        ).json()
        project_id = project["project_id"]
        first_bytes = _png_bytes()
        second_bytes = first_bytes if same_content else _png_bytes((90, 60, 30))
        operation_ids = [str(uuid4()), str(uuid4())]
        artifacts = []
        for operation_id, content in zip(operation_ids, (first_bytes, second_bytes)):
            response = client.post(
                f"/api/projects/{project_id}/reference-imports",
                headers={
                    **headers,
                    "X-Reference-Import-ID": operation_id,
                },
                files={"file": ("reference.png", content, "image/png")},
            )
            assert response.status_code == 201, response.text
            artifacts.append(response.json()["artifact"])

        assert operation_ids[0] != operation_ids[1]
        assert artifacts[0]["artifact_id"] != artifacts[1]["artifact_id"]
        if same_content:
            assert artifacts[0]["sha256"] == artifacts[1]["sha256"]
        else:
            assert artifacts[0]["sha256"] != artifacts[1]["sha256"]

        created_character = client.post(
            f"/api/projects/{project_id}/characters",
            headers={**headers, "Idempotency-Key": "create-character"},
            json={
                "name": "Mira",
                "attributes": [],
                "references": [
                    {
                        "artifact_id": artifacts[0]["artifact_id"],
                        "label": "Source portrait",
                        "role": "reference",
                    }
                ],
            },
        )
        assert created_character.status_code == 201
        character = created_character.json()["character"]
        revision = created_character.json()["revision"]
        character_image_url = (
            f"/api/projects/{project_id}/characters/{character['character_id']}/"
            f"revisions/{revision['revision_id']}/references/"
            f"{artifacts[0]['artifact_id']}/image"
        )

        service = client.app.state.service
        original_read = service.get_project_reference_image
        both_transfers_active = threading.Event()
        slot_wait_requested = threading.Event()
        release_transfers = threading.Event()
        active_lock = threading.Lock()
        active_transfers = 0
        maximum_active_transfers = 0
        queued_acquisitions = 0

        def block_image_read(project_id: str, artifact_id: str):
            nonlocal active_transfers, maximum_active_transfers
            with active_lock:
                active_transfers += 1
                maximum_active_transfers = max(
                    maximum_active_transfers, active_transfers
                )
                if active_transfers == web.MAX_CONCURRENT_TRANSFERS:
                    both_transfers_active.set()
            try:
                if not release_transfers.wait(timeout=5):
                    raise TimeoutError("test did not release image reads")
                return original_read(project_id, artifact_id)
            finally:
                with active_lock:
                    active_transfers -= 1

        monkeypatch.setattr(service, "get_project_reference_image", block_image_read)
        boundary = client.app.middleware_stack
        while not isinstance(boundary, _WebBoundaryMiddleware):
            boundary = boundary.app
        slots = client.app.state.transfer_slots
        assert boundary._transfer_slots is slots
        original_acquire = slots.acquire

        async def observe_waiting_acquire() -> bool:
            nonlocal queued_acquisitions
            if slots.locked():
                queued_acquisitions += 1
                slot_wait_requested.set()
            return await original_acquire()

        monkeypatch.setattr(slots, "acquire", observe_waiting_acquire)
        try:
            with concurrent.futures.ThreadPoolExecutor(max_workers=3) as workers:
                first_request = workers.submit(
                    client.get,
                    f"/api/projects/{project_id}/references/"
                    f"{artifacts[0]['artifact_id']}/image",
                )
                second_request = workers.submit(
                    client.get,
                    f"/api/projects/{project_id}/references/"
                    f"{artifacts[1]['artifact_id']}/image",
                )
                both_active = both_transfers_active.wait(timeout=5)
                unauthenticated_response = client.get(
                    f"/api/projects/{project_id}/references/"
                    f"{artifacts[0]['artifact_id']}/image",
                    headers={"Cookie": ""},
                )
                unauthenticated_character_response = client.get(
                    character_image_url,
                    headers={"Cookie": ""},
                )
                unauthenticated_waits = queued_acquisitions
                third_request = workers.submit(
                    client.get,
                    character_image_url,
                )
                queued = slot_wait_requested.wait(timeout=2)
                release_transfers.set()
                responses = [
                    first_request.result(timeout=5),
                    second_request.result(timeout=5),
                    third_request.result(timeout=5),
                ]
        finally:
            release_transfers.set()

        assert both_active
        statuses = [response.status_code for response in responses]
        assert queued, f"third image request returned HTTP {statuses[2]}"
        assert statuses == [200, 200, 200]
        assert unauthenticated_response.status_code == 401
        assert unauthenticated_character_response.status_code == 401
        assert unauthenticated_waits == 0
        assert queued_acquisitions == 1
        assert slots._value == web.MAX_CONCURRENT_TRANSFERS
        assert [response.content for response in responses] == [
            first_bytes,
            second_bytes,
            first_bytes,
        ]
        assert maximum_active_transfers == web.MAX_CONCURRENT_TRANSFERS


@pytest.mark.parametrize(
    "second_owner",
    [None, "scene/earlier/image", "peer/fixture/image", "peer/fixture/upload"],
    ids=["one-earlier-image", "two-earlier-images", "peer-image", "peer-upload"],
)
def test_reference_upload_with_active_transfers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, second_owner: str | None
) -> None:
    client = _client(tmp_path)
    startup_ready = threading.Event()
    service = client.app.state.service
    work_web_queue = service.work_web_queue

    def signal_startup_ready(*, workload_demand, claim_control):
        startup_ready.set()
        return work_web_queue(
            workload_demand=workload_demand,
            claim_control=claim_control,
        )

    service.work_web_queue = signal_startup_ready
    with client:
        assert startup_ready.wait(timeout=5), client.app.state.reconciliation
        startup_state = dict(client.app.state.reconciliation)
        assert startup_state["worker_state"] == "ready", startup_state
        assert startup_state["imports_blocked"] is False, startup_state

        def project(name: str) -> str:
            response = client.post("/api/projects", headers=headers, json={"name": name})
            assert response.status_code == 201
            return response.json()["project_id"]

        def upload(project_id: str, operation_id: str):
            return client.build_request(
                "POST",
                f"/api/projects/{project_id}/reference-imports",
                headers={**headers, "X-Reference-Import-ID": operation_id},
                files={"file": ("reference.png", _png_bytes(), "image/png")},
            )

        def image(project_id: str):
            seed = client.send(upload(project_id, str(uuid4())))
            assert seed.status_code == 201, {
                "status": seed.status_code,
                "detail": seed.json().get("detail"),
                "retry_after": seed.headers.get("retry-after"),
                "reconciliation": {
                    key: client.app.state.reconciliation.get(key)
                    for key in ("status", "worker_state", "imports_blocked")
                },
            }
            artifact_id = seed.json()["artifact"]["artifact_id"]
            return client.build_request(
                "GET", f"/api/projects/{project_id}/references/{artifact_id}/image"
            )

        # Build each worker's requests in its own session on the same application.
        headers = {"Origin": ORIGIN, "X-CSRF-Token": _login(client)}
        earlier = project("Earlier")
        requests = [("scene", image(earlier))]
        if second_owner == "scene/earlier/image":
            requests.append(("scene", image(earlier)))
        scene = project("Scene")
        operation_id = str(uuid4())
        probe = upload(scene, operation_id)
        lookup = client.build_request(
            "GET", f"/api/projects/{scene}/reference-imports/{operation_id}"
        )
        projects = {earlier: "earlier"}
        if second_owner and second_owner.startswith("peer/"):
            client.cookies.clear()
            headers = {"Origin": ORIGIN, "X-CSRF-Token": _login(client)}
            fixture = project("Fixture")
            projects[fixture] = "fixture"
            peer = (
                image(fixture)
                if second_owner == "peer/fixture/image"
                else upload(fixture, str(uuid4()))
            )
            requests.append(("peer", peer))

        worker: ContextVar[str] = ContextVar("worker")
        owners: Queue[str] = Queue()
        release = threading.Event()
        def hold(method, kind: str):
            def observed(project_id, *args):
                # Both service calls run after admission. Record only fixture labels.
                if project_id in projects:
                    owners.put(f"{worker.get()}/{projects[project_id]}/{kind}")
                    if not release.wait(timeout=5):
                        raise TimeoutError("test did not release transfers")
                return method(project_id, *args)

            return observed

        def send(name, request):
            token = worker.set(name)
            try:
                return client.send(request)
            finally:
                worker.reset(token)

        for method, kind in (
            ("get_project_reference_image", "image"),
            ("import_project_reference", "upload"),
        ):
            monkeypatch.setattr(service, method, hold(getattr(service, method), kind))
        slots = client.app.state.transfer_slots
        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
            pending = [pool.submit(send, *request) for request in requests]
            try:
                active = sorted(owners.get(timeout=5) for _ in pending)
                expected = ["scene/earlier/image"] + ([second_owner] if second_owner else [])
                assert active == sorted(expected)
                assert slots.locked() == (second_owner is not None)
                response = client.send(probe)
                if second_owner:
                    assert response.status_code == 503, active
                    assert response.headers["retry-after"] == "1"
                    assert response.json() == {"detail": "request rejected"}
                else:
                    assert response.status_code == 201, active
            finally:
                release.set()
            for future, (_, request) in zip(pending, requests):
                expected_status = 200 if request.method == "GET" else 201
                assert future.result(timeout=5).status_code == expected_status
        assert slots._value == web.MAX_CONCURRENT_TRANSFERS == 2
        status = client.send(lookup)
        assert status.status_code == (404 if second_owner else 200)


def test_reference_upload_waits_for_startup_reconciliation(tmp_path: Path) -> None:
    client = _client(tmp_path)
    service = client.app.state.service
    reconciliation_entered = threading.Event()
    release_reconciliation = threading.Event()
    startup_ready = threading.Event()
    reconcile = service.reconcile
    work_web_queue = service.work_web_queue

    def hold_reconciliation():
        reconciliation_entered.set()
        if not release_reconciliation.wait(timeout=5):
            raise TimeoutError("test did not release startup reconciliation")
        return reconcile()

    def signal_startup_ready(*, workload_demand, claim_control):
        startup_ready.set()
        return work_web_queue(
            workload_demand=workload_demand,
            claim_control=claim_control,
        )

    service.reconcile = hold_reconciliation
    service.work_web_queue = signal_startup_ready
    try:
        with client:
            try:
                assert reconciliation_entered.wait(timeout=5), client.app.state.reconciliation
                blocked_state = dict(client.app.state.reconciliation)
                assert blocked_state["worker_state"] == "recovering", blocked_state
                assert blocked_state["imports_blocked"] is True, blocked_state

                headers = {"Origin": ORIGIN, "X-CSRF-Token": _login(client)}
                project = client.post(
                    "/api/projects", headers=headers, json={"name": "Earlier"}
                )
                assert project.status_code == 201
                project_id = project.json()["project_id"]
                operation_id = str(uuid4())
                upload_url = f"/api/projects/{project_id}/reference-imports"
                upload_headers = {
                    **headers,
                    "X-Reference-Import-ID": operation_id,
                }
                image = _png_bytes()

                blocked = client.post(
                    upload_url,
                    headers=upload_headers,
                    files={"file": ("reference.png", image, "image/png")},
                )
                assert blocked.status_code == 503, {
                    "status": blocked.status_code,
                    "detail": blocked.json().get("detail"),
                    "retry_after": blocked.headers.get("retry-after"),
                    "reconciliation": blocked_state,
                }
                assert blocked.json() == {"detail": "reference uploads are paused"}
                assert blocked.headers.get("retry-after") is None

                release_reconciliation.set()
                assert startup_ready.wait(timeout=5), client.app.state.reconciliation
                ready_state = dict(client.app.state.reconciliation)
                assert ready_state["worker_state"] == "ready", ready_state
                assert ready_state["imports_blocked"] is False, ready_state

                accepted = client.post(
                    upload_url,
                    headers=upload_headers,
                    files={"file": ("reference.png", image, "image/png")},
                )
                assert accepted.status_code == 201, {
                    "status": accepted.status_code,
                    "detail": accepted.json().get("detail"),
                    "retry_after": accepted.headers.get("retry-after"),
                    "reconciliation": ready_state,
                }
            finally:
                release_reconciliation.set()
    finally:
        release_reconciliation.set()


def test_exhausted_transfer_capacity_returns_retryable_overload() -> None:
    events: list[dict[str, object]] = []
    downstream_calls = 0

    async def receive() -> dict[str, object]:
        return {"type": "http.request", "body": b"", "more_body": False}

    async def send(event: dict[str, object]) -> None:
        events.append(event)

    async def downstream(scope: dict[str, object], inner_receive: object, inner_send: object) -> None:
        nonlocal downstream_calls
        downstream_calls += 1

    middleware = _WebBoundaryMiddleware(
        downstream,
        expected_authority="127.0.0.1",
        expected_scheme="http",
    )
    middleware._transfer_slots = asyncio.Semaphore(0)
    scope = {
        "type": "http",
        "method": "POST",
        "path": "/api/projects/proj_1/reference-imports",
        "scheme": "http",
        "headers": [(b"host", b"127.0.0.1")],
    }

    asyncio.run(asyncio.wait_for(middleware(scope, receive, send), timeout=0.1))

    assert events[0]["status"] == 503
    assert (b"retry-after", b"1") in events[0]["headers"]
    assert downstream_calls == 0


def test_schema_12_database_is_left_byte_for_byte_unchanged(
    tmp_path: Path,
) -> None:
    application_directory = tmp_path / "old-application"
    application_directory.mkdir(mode=0o700)
    os.chmod(application_directory, 0o700)
    database = application_directory / "qualified.sqlite3"
    with sqlite3.connect(database) as connection:
        connection.execute("CREATE TABLE evidence_marker (value TEXT)")
        connection.execute("INSERT INTO evidence_marker VALUES ('preserve')")
        connection.execute("PRAGMA user_version = 12")
    os.chmod(database, 0o600)
    original = database.read_bytes()
    assets = tmp_path / "old-assets"
    assets.mkdir()
    (assets / "index.html").write_text("<!doctype html>")

    try:
        create_app(
            WebSettings(
                database_path=database,
                media_directory=tmp_path / "new-media",
                staging_directory=tmp_path / "new-staging",
                protected_qualification_paths=_protected_qualification_paths(
                    tmp_path / "new-qualification"
                ),
                public_origin=ORIGIN,
                assets_directory=assets,
            ),
            adapter=DeterministicCpuAdapter(),
        )
    except RuntimeError as error:
        assert "schema version 12" in str(error)
    else:
        raise AssertionError("schema-12 database was accepted")

    assert database.read_bytes() == original
