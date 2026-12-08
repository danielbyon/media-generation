"""Start an isolated, password-protected app for browser acceptance checks."""

from __future__ import annotations

import os
import hashlib
import json
import shutil
import struct
import sys
import zlib
from pathlib import Path
from urllib.parse import urlsplit

# The runner uses isolated Python to exclude PYTHONPATH and the working
# directory. The installed wheel target supplies the application package.
installed_root = Path(os.environ["E2E_INSTALLED_ROOT"]).resolve(strict=True)
sys.path.insert(0, str(installed_root))

import media_generation

package_root = Path(media_generation.__file__).resolve(strict=True).parent
if not package_root.is_relative_to(installed_root):
    raise RuntimeError("application was not imported from the installed wheel target")
assets_root = package_root / "web_static"
if not assets_root.resolve(strict=True).is_relative_to(installed_root):
    raise RuntimeError("static assets escaped the installed wheel target")
assets = []
for asset in sorted(assets_root.rglob("*")):
    if not asset.resolve(strict=True).is_relative_to(installed_root):
        raise RuntimeError("packaged static asset escaped the installed wheel target")
    if asset.is_file():
        relative = asset.relative_to(assets_root).as_posix()
        assets.append({
            "url": "/" if relative == "index.html" else "/" + relative,
            "sha256": hashlib.sha256(asset.read_bytes()).hexdigest(),
        })
if not (assets_root / "index.html").is_file() or not any(
    asset["url"].endswith(".js") for asset in assets
) or not any(asset["url"].endswith(".css") for asset in assets):
    raise RuntimeError("installed wheel is missing compiled frontend assets")

from media_generation.store import SQLiteStore
from media_generation.adapters import DeterministicCpuAdapter
from media_generation.web import (
    ProtectedQualificationPaths,
    WebSettings,
    create_app,
    prepare_application_database,
)
from media_generation.web_auth import OwnerAuthenticator


def _fixture_png() -> bytes:
    """Build the small RGB image used by the reference-upload flow."""
    def chunk(kind: bytes, payload: bytes) -> bytes:
        body = kind + payload
        return (
            struct.pack(">I", len(payload))
            + body
            + struct.pack(">I", zlib.crc32(body) & 0xFFFFFFFF)
        )

    rows = (b"\x00" + bytes((24, 48, 72)) * 3) * 2
    header = struct.pack(">IIBBBBB", 3, 2, 8, 2, 0, 0, 0)
    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", header)
        + chunk(b"IDAT", zlib.compress(rows))
        + chunk(b"IEND", b"")
    )


def main() -> None:
    data_root = Path(os.environ["E2E_DATA_ROOT"])
    password = os.environ["E2E_OWNER_PASSWORD"]
    origin = os.environ["E2E_BASE_URL"]
    data_root.mkdir(mode=0o700, parents=True, exist_ok=True)
    if any(data_root.iterdir()):
        raise RuntimeError("Playwright data directory must start empty")
    try:
        fixture = data_root / "reference.png"
        fixture.write_bytes(_fixture_png())
        (data_root / "password.sha256").write_text(
            hashlib.sha256(password.encode("utf-8")).hexdigest(), encoding="ascii"
        )
        qualification = data_root / "qualification"
        qualification_media = qualification / "media"
        qualification_evidence = qualification / "evidence"
        qualification_media.mkdir(mode=0o700, parents=True)
        qualification_evidence.mkdir(mode=0o700)
        qualification_database = qualification / "qualified.sqlite3"
        qualification_database.write_bytes(b"e2e protected qualification fixture")
        protected_paths = ProtectedQualificationPaths(
            database=qualification_database,
            media=qualification_media,
            evidence=qualification_evidence,
        )
        database = prepare_application_database(
            data_root / "application" / "studio.sqlite3",
            protected_qualification_paths=protected_paths,
        )
        store = SQLiteStore(database)
        OwnerAuthenticator(store).set_password(password)
        from pwdlib import PasswordHash

        credential = store.owner_credential()
        if credential is None or not PasswordHash.recommended().verify(
            password, str(credential["password_hash"])
        ):
            raise RuntimeError("test owner password did not verify after setup")
        app = create_app(
            WebSettings(
                database_path=database,
                media_directory=data_root / "media",
                staging_directory=data_root / "staging",
                protected_qualification_paths=protected_paths,
                public_origin=origin,
            ),
            adapter=DeterministicCpuAdapter(),
        )
        (data_root / "installed-package.json").write_text(
            json.dumps({"package": str(package_root), "assets": assets}), encoding="utf-8"
        )
        import uvicorn

        uvicorn.run(
            app,
            host="127.0.0.1",
            port=urlsplit(origin).port,
            log_level="warning",
            access_log=False,
        )
    finally:
        shutil.rmtree(data_root, ignore_errors=True)


if __name__ == "__main__":
    main()
