"""Build a public-safe archive from installed-wheel browser test diagnostics.

The archive keeps Playwright event and network records, failure context, and the
backend log. It drops screenshots and binary page resources, and redacts
credentials and session values in the text records it retains.
"""

from __future__ import annotations

import argparse
from io import BytesIO
import json
import os
import re
import sys
import tempfile
import zipfile
from pathlib import Path
from typing import Any
from urllib.parse import unquote


REDACTED = "[REDACTED]"
SENSITIVE_FIELD = (
    r"(?:password|passwd|cookies?|set[-_]?cookie|csrf(?:[-_]?token)?|xsrf(?:[-_]?token)?|"
    r"authorization|proxy[-_]?authorization|(?:(?:access|refresh|id|auth|oauth)[-_]?)?token|"
    r"secret|api[-_]?key|client[-_]?secret|session(?:[-_]?(?:id|token))?)"
)
SENSITIVE_KEY = re.compile(rf"^{SENSITIVE_FIELD}$", re.IGNORECASE)
SENSITIVE_HEADER = re.compile(
    r"^(?:cookie|set-cookie|authorization|proxy-authorization|x-csrf-token|x-xsrf-token)$",
    re.IGNORECASE,
)
QUOTED_SECRET = re.compile(
    rf"(?i)([\"']?{SENSITIVE_FIELD}[\"']?\s*:\s*)([\"'])(.*?)\2"
)
UNQUOTED_SECRET = re.compile(
    rf"(?i)(\b{SENSITIVE_FIELD}\b\s*[:=]\s*)([^\s,;&}}]+)"
)
BEARER_SECRET = re.compile(r"(?i)\b(Bearer|Basic)\s+[A-Za-z0-9._~+/-]+=*")
DATA_URI = re.compile(r"(?is)data:[^,\s\"']+,[^\s\"'<>]+")
BASE64_FRAGMENT = re.compile(r"(?<![A-Za-z0-9+/=_-])[A-Za-z0-9+/=_-]{64,}(?![A-Za-z0-9+/=_-])")
PRIVATE_FIELDS = frozenset(
    {
        "attachments",
        "base64",
        "body",
        "buffer",
        "cookies",
        "datauri",
        "file",
        "files",
        "payload",
        "postdata",
        "requestbody",
        "responsebody",
    }
)
TRACE_MEMBER = re.compile(
    r"(?:test\.trace|trace\.(?:trace|network)|[0-9]+-trace\.(?:trace|network))\Z"
)
# Keep only hashed JSON response resources; HTML, CSS, and binary bodies can expose page data.
TEXT_RESOURCE = re.compile(r"resources/[a-f0-9]{40}\.json\Z", re.IGNORECASE)
PAGE_SNAPSHOT_HEADING = re.compile(r"(?im)^#{1,6}\s+page snapshot\s*#*\s*$")


class DiagnosticsError(Exception):
    """Report a diagnostics bundle that cannot be made safe to publish."""


def _is_sensitive_key(key: str) -> bool:
    """Match credential and opaque payload fields in common key spellings."""
    normalized = re.sub(r"[^a-z0-9]", "", key.casefold())
    return (
        bool(SENSITIVE_KEY.fullmatch(normalized))
        or normalized in PRIVATE_FIELDS
        or normalized.endswith(("token", "secret", "cookie", "cookies"))
    )


def _sanitize_text(value: str, owner_password: str) -> str:
    """Redact credentials in plain text, nested JSON, and encoded strings."""
    original = _sanitize_text_once(value, owner_password)
    current = original
    changed_encoded_text = False
    for _ in range(8):
        decoded = unquote(current)
        if decoded == current:
            return current if changed_encoded_text else original
        sanitized = _sanitize_text_once(decoded, owner_password)
        if sanitized != decoded:
            changed_encoded_text = True
        current = sanitized
    if unquote(current) != current:
        return REDACTED
    return current if changed_encoded_text else original


def _sanitize_text_once(value: str, owner_password: str) -> str:
    """Redact one text representation without decoding percent escapes."""
    if owner_password:
        value = value.replace(owner_password, REDACTED)

    try:
        parsed = json.loads(value)
    except (json.JSONDecodeError, TypeError):
        pass
    else:
        if isinstance(parsed, (dict, list)):
            return json.dumps(
                _sanitize_value(parsed, owner_password),
                ensure_ascii=False,
                separators=(",", ":"),
            )

    value = BEARER_SECRET.sub(lambda match: f"{match.group(1)} {REDACTED}", value)
    value = QUOTED_SECRET.sub(lambda match: f"{match.group(1)}{match.group(2)}{REDACTED}{match.group(2)}", value)
    value = UNQUOTED_SECRET.sub(lambda match: f"{match.group(1)}{REDACTED}", value)
    value = DATA_URI.sub(REDACTED, value)
    return BASE64_FRAGMENT.sub(REDACTED, value)


def _sanitize_value(value: Any, owner_password: str, parent_key: str = "") -> Any:
    """Redact credential fields, HTTP header values, and request payloads."""
    if isinstance(value, dict):
        return {
            key: REDACTED
            if _is_sensitive_key(str(key))
            or (key == "text" and parent_key.casefold() == "content")
            or (
                key == "value"
                and SENSITIVE_HEADER.fullmatch(str(value.get("name", "")))
            )
            else _sanitize_value(item, owner_password, str(key))
            for key, item in value.items()
        }
    if isinstance(value, list):
        if (
            len(value) == 2
            and isinstance(value[0], str)
            and SENSITIVE_HEADER.fullmatch(value[0])
        ):
            return [value[0], REDACTED]
        if parent_key.casefold() == "querystring":
            return [
                {
                    key: REDACTED
                    if key.casefold() == "value"
                    and _is_sensitive_key(str(entry.get("name", "")))
                    else _sanitize_value(item, owner_password, key)
                    for key, item in entry.items()
                }
                if isinstance(entry, dict)
                else [
                    entry[0],
                    REDACTED
                    if _is_sensitive_key(entry[0])
                    else _sanitize_value(entry[1], owner_password, entry[0]),
                ]
                if (
                    isinstance(entry, list)
                    and len(entry) == 2
                    and isinstance(entry[0], str)
                )
                else _sanitize_value(entry, owner_password, parent_key)
                for entry in value
            ]
        return [_sanitize_value(item, owner_password, parent_key) for item in value]
    if isinstance(value, str):
        if _is_sensitive_key(parent_key):
            return REDACTED
        return _sanitize_text(value, owner_password)
    return value


def _sanitize_trace(source: Path, owner_password: str) -> bytes:
    """Keep supported trace records and JSON resources while dropping media."""
    with zipfile.ZipFile(source) as archive:
        streams = [
            member
            for member in archive.infolist()
            if TRACE_MEMBER.fullmatch(member.filename) and not member.is_dir()
        ]
        json_resources = [
            member
            for member in archive.infolist()
            if TEXT_RESOURCE.fullmatch(member.filename) and not member.is_dir()
        ]
        if not streams:
            raise DiagnosticsError("trace contains no supported event or network streams")

        output = BytesIO()
        with zipfile.ZipFile(output, "w", compression=zipfile.ZIP_DEFLATED) as sanitized:
            for member in sorted(streams, key=lambda item: item.filename):
                try:
                    text = archive.read(member).decode("utf-8")
                except (UnicodeDecodeError, OSError) as error:
                    raise DiagnosticsError("trace stream is not valid UTF-8") from error
                records: list[str] = []
                for line_number, line in enumerate(text.splitlines(), start=1):
                    if not line:
                        continue
                    try:
                        record = json.loads(line)
                    except json.JSONDecodeError as error:
                        raise DiagnosticsError(
                            f"trace stream has invalid JSON at record {line_number}"
                        ) from error
                    clean_record = _sanitize_value(record, owner_password)
                    records.append(json.dumps(clean_record, ensure_ascii=False, separators=(",", ":")))
                sanitized.writestr(member.filename, "\n".join(records) + "\n")
            for member in sorted(json_resources, key=lambda item: item.filename):
                try:
                    resource = archive.read(member).decode("utf-8")
                    parsed = json.loads(resource)
                except (UnicodeDecodeError, OSError, json.JSONDecodeError):
                    continue
                resource = json.dumps(
                    _sanitize_value(parsed, owner_password),
                    ensure_ascii=False,
                    separators=(",", ":"),
                )
                sanitized.writestr(member.filename, resource)
        return output.getvalue()


def _safe_text(path: Path, owner_password: str, *, omit_page_snapshot: bool = False) -> bytes:
    """Read a diagnostics text file, redact secrets, and optionally omit page content."""
    if path.is_symlink() or not path.is_file():
        raise DiagnosticsError("diagnostics input is not a regular file")
    try:
        text = path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as error:
        raise DiagnosticsError("diagnostics text is not valid UTF-8") from error
    if omit_page_snapshot and (snapshot := PAGE_SNAPSHOT_HEADING.search(text)):
        text = text[: snapshot.start()].rstrip() + "\n\n# Page snapshot\n\n[omitted from public diagnostics]\n"
    return _sanitize_text(text, owner_password).encode("utf-8")


def _diagnostic_files(root: Path, filename: str) -> list[Path]:
    """Find regular diagnostic files without following symbolic links."""
    if root.is_symlink() or not root.is_dir():
        return []

    paths: list[Path] = []
    for current, directories, files in os.walk(root, followlinks=False):
        current_path = Path(current)
        directories[:] = [name for name in directories if not (current_path / name).is_symlink()]
        if filename in files:
            candidate = current_path / filename
            if not candidate.is_symlink() and candidate.is_file():
                paths.append(candidate)
    return sorted(paths, key=lambda path: path.as_posix())


def create_diagnostics_archive(
    test_results_dir: Path,
    backend_log: Path,
    output: Path,
    owner_password: str,
    browser_failed: bool,
) -> None:
    """Write only sanitized Playwright diagnostics and the backend log."""
    if output.exists() or output.is_symlink():
        raise DiagnosticsError("output archive already exists")
    if backend_log.is_symlink() or not backend_log.is_file():
        raise DiagnosticsError("backend log is missing or is not a regular file")

    trace_files = _diagnostic_files(test_results_dir, "trace.zip")
    context_files = _diagnostic_files(test_results_dir, "error-context.md")
    if browser_failed and not trace_files and not context_files:
        raise DiagnosticsError("failed browser run produced no Playwright failure diagnostics")

    entries: dict[str, bytes] = {"backend.log": _safe_text(backend_log, owner_password)}
    for index, source in enumerate(trace_files, start=1):
        entries[f"playwright/trace-{index:03d}.zip"] = _sanitize_trace(source, owner_password)
    for index, source in enumerate(context_files, start=1):
        entries[f"playwright/error-context-{index:03d}.md"] = _safe_text(
            source,
            owner_password,
            omit_page_snapshot=True,
        )

    output.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(prefix=".browser-diagnostics-", dir=output.parent)
    os.close(descriptor)
    temporary_path = Path(temporary_name)
    try:
        with zipfile.ZipFile(temporary_path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
            for name, content in sorted(entries.items()):
                archive.writestr(name, content)
        with zipfile.ZipFile(temporary_path) as archive:
            for name in archive.namelist():
                content = archive.read(name)
                if owner_password and owner_password.encode("utf-8") in content:
                    raise DiagnosticsError("owner password remains in sanitized diagnostics")
                if name.endswith(".zip"):
                    with zipfile.ZipFile(BytesIO(content)) as trace:
                        for trace_name in trace.namelist():
                            if not (
                                TRACE_MEMBER.fullmatch(trace_name)
                                or TEXT_RESOURCE.fullmatch(trace_name)
                            ):
                                raise DiagnosticsError("sanitized trace contains an unsupported file")
                            trace_text = trace.read(trace_name).decode("utf-8", errors="strict")
                            if TRACE_MEMBER.fullmatch(trace_name):
                                for line in trace_text.splitlines():
                                    if not line:
                                        continue
                                    record = json.loads(line)
                                    if _sanitize_value(record, owner_password) != record:
                                        raise DiagnosticsError("trace record needs additional redaction")
                            else:
                                record = json.loads(trace_text)
                                if _sanitize_value(record, owner_password) != record:
                                    raise DiagnosticsError("trace resource needs additional redaction")
                else:
                    text = content.decode("utf-8", errors="strict")
                    if _sanitize_text(text, owner_password) != text:
                        raise DiagnosticsError("text diagnostics need additional redaction")
        temporary_path.replace(output)
    finally:
        temporary_path.unlink(missing_ok=True)


def main() -> int:
    """Create the archive and report only whether sanitization succeeded."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--test-results-dir", required=True, type=Path)
    parser.add_argument("--backend-log", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--browser-failed", action="store_true")
    arguments = parser.parse_args()
    try:
        create_diagnostics_archive(
            arguments.test_results_dir,
            arguments.backend_log,
            arguments.output,
            os.environ.get("E2E_OWNER_PASSWORD", ""),
            arguments.browser_failed,
        )
    except (DiagnosticsError, OSError, zipfile.BadZipFile, UnicodeDecodeError) as error:
        print(f"Browser diagnostics were not published ({type(error).__name__}).", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
