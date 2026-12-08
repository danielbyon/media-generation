from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import unittest
import zipfile
from io import BytesIO
from pathlib import Path


REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
SANITIZER = REPOSITORY_ROOT / "frontend" / "sanitize_e2e_diagnostics.py"


class BrowserDiagnosticsTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary_directory = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary_directory.name)
        self.results = self.root / "test-results"
        self.case = self.results / "retention-case"
        self.case.mkdir(parents=True)
        self.backend_log = self.root / "backend.log"
        self.backend_log.write_text(
            "WARNING installed app failed; Authorization: Bearer backend-token-canary\n",
            encoding="utf-8",
        )
        self.output = self.root / "diagnostics.zip"
        self.owner_password = "owner-password-canary"

    def tearDown(self) -> None:
        self.temporary_directory.cleanup()

    def _run_sanitizer(self, *, browser_failed: bool) -> subprocess.CompletedProcess[str]:
        command = [
            sys.executable,
            "-I",
            str(SANITIZER),
            "--test-results-dir",
            str(self.results),
            "--backend-log",
            str(self.backend_log),
            "--output",
            str(self.output),
        ]
        if browser_failed:
            command.append("--browser-failed")
        environment = os.environ.copy()
        environment["E2E_OWNER_PASSWORD"] = self.owner_password
        return subprocess.run(command, capture_output=True, check=False, text=True, env=environment)

    def _write_trace(self) -> None:
        trace_path = self.case / "trace.zip"
        with zipfile.ZipFile(trace_path, "w", compression=zipfile.ZIP_DEFLATED) as trace:
            trace.writestr(
                "test.trace",
                json.dumps({"type": "test", "status": "failed", "error": "diagnostic-error-marker"}) + "\n",
            )
            trace.writestr(
                "trace.trace",
                json.dumps({"type": "action", "method": "click", "name": "primary-trace-canary"}) + "\n",
            )
            trace.writestr(
                "trace.network",
                json.dumps({"type": "resource-snapshot", "snapshot": {"response": {"status": 418}}})
                + "\n",
            )
            trace.writestr(
                "1-trace.trace",
                json.dumps(
                    {
                        "type": "action",
                        "method": "fill",
                        "selector": "Password",
                        "value": self.owner_password,
                    }
                )
                + "\n",
            )
            trace.writestr(
                "1-trace.network",
                json.dumps(
                    {
                        "type": "request",
                        "url": "http://127.0.0.1/api/scenes?csrf_token=csrf-query-canary&filter=safe-query-canary",
                        "request": {
                            "headers": [
                                {"name": "Cookie", "value": "cookie-canary"},
                                {"name": "X-CSRF-Token", "value": "csrf-header-canary"},
                                {"name": "Accept", "value": "application/json"},
                            ],
                            "cookies": [{"name": "unrecognized-session", "value": "session-cookie-canary"}],
                        "set_cookie": "set-cookie-key-canary",
                        "proxy_authorization": "proxy-authorization-key-canary",
                            "queryString": [
                                {"name": "limit", "value": "25"},
                                {"name": "session_id", "value": "query-session-canary"},
                            ],
                            "postData": {"mimeType": "image/png", "text": "private-postdata-canary"},
                            "body": "private-request-body-canary",
                            "opaque": "A" * 600,
                            "dataUri": "data:image/png;base64,cHJpdmF0ZS1pbWFnZS1jYW5hcnk=",
                            "referer": "https://example.test/?token%3Dpercent-encoded-token-canary",
                            "note": "%253Fsession_id%253Ddouble-encoded-session-canary",
                        },
                        "response": {
                            "status": 503,
                            "headers": [{"name": "Set-Cookie", "value": "set-cookie-canary"}],
                            "content": {
                                "mimeType": "application/json",
                                "text": "private-response-content-canary",
                                "size": 32,
                            },
                            "body": "private-response-body-canary",
                        },
                    }
                )
                + "\n",
            )
            trace.writestr("resources/private-page.json", '{"private":"resource-canary"}')
            trace.writestr(
                "resources/0123456789abcdef0123456789abcdef01234567.json",
                '{"password":"resource-password-canary","csrf_token":"resource-csrf-canary",'
                '"message":"resource-error-marker"}',
            )
            trace.writestr(
                "resources/page-state.json",
                '{"password":"named-resource-password-canary",'
                '"message":"named-resource-error-marker"}',
            )
            trace.writestr(
                "resources/1111111111111111111111111111111111111111.json",
                b"\x00\xffbinary-resource-canary",
            )
            trace.writestr(
                "resources/2222222222222222222222222222222222222222.html",
                "<main>private-html-canary</main>",
            )
            trace.writestr(
                "resources/3333333333333333333333333333333333333333.css",
                "/* private-css-canary */",
            )
            trace.writestr("resources/0123456789abcdef0123456789abcdef01234567.png", b"private-image-canary")
            trace.writestr("resources/0123456789abcdef0123456789abcdef01234567.dat", b"private-body-canary")
            trace.writestr("1-trace/screencast/000000.jpeg", b"screenshot-canary")

    def test_failure_bundle_keeps_diagnostics_and_drops_secrets_and_private_payloads(self) -> None:
        self._write_trace()
        (self.case / "error-context.md").write_text(
            "# Error details\n\ndiagnostic-error-marker\n\n"
            f'# Page snapshot\n\n- textbox "Password": "{self.owner_password}"\n'
            "- text: csrf_token: csrf-body-canary\n"
            "- text: private-page-data-canary\n",
            encoding="utf-8",
        )
        (self.results / "unrelated.txt").write_text("unrelated-canary", encoding="utf-8")

        result = self._run_sanitizer(browser_failed=True)

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertTrue(self.output.is_file())
        with zipfile.ZipFile(self.output) as bundle:
            self.assertEqual(
                set(bundle.namelist()),
                {
                    "backend.log",
                    "playwright/error-context-001.md",
                    "playwright/trace-001.zip",
                },
            )
            trace_bytes = bundle.read("playwright/trace-001.zip")
            error_context = bundle.read("playwright/error-context-001.md")
            backend_log = bundle.read("backend.log")

        with zipfile.ZipFile(BytesIO(trace_bytes)) as trace:
            names = set(trace.namelist())
            self.assertEqual(
                names,
                {
                    "test.trace",
                        "trace.trace",
                        "trace.network",
                    "1-trace.trace",
                    "1-trace.network",
                    "resources/0123456789abcdef0123456789abcdef01234567.json",
                },
            )
            for name in names:
                if name.endswith((".trace", ".network", ".json")):
                    for line in trace.read(name).decode("utf-8").splitlines():
                        if line:
                            json.loads(line)
            action = trace.read("1-trace.trace").decode("utf-8")
            network = trace.read("1-trace.network").decode("utf-8")
            test_event = trace.read("test.trace").decode("utf-8")
            primary_trace = trace.read("trace.trace").decode("utf-8")
            primary_network = trace.read("trace.network").decode("utf-8")
            resource = trace.read(
                "resources/0123456789abcdef0123456789abcdef01234567.json"
            ).decode("utf-8")

        retained = b"".join(
            (
                trace_bytes,
                error_context,
                backend_log,
                action.encode(),
                network.encode(),
                test_event.encode(),
                primary_trace.encode(),
                primary_network.encode(),
                resource.encode(),
            )
        )
        for secret in (
            self.owner_password,
            "cookie-canary",
            "set-cookie-canary",
            "csrf-header-canary",
            "csrf-query-canary",
            "csrf-body-canary",
            "private-page-data-canary",
            "backend-token-canary",
            "session-cookie-canary",
            "set-cookie-key-canary",
            "proxy-authorization-key-canary",
            "query-session-canary",
            "private-postdata-canary",
            "private-request-body-canary",
            "private-response-content-canary",
            "private-response-body-canary",
            "percent-encoded-token-canary",
            "double-encoded-session-canary",
            "data:image/png;base64,",
            "cHJpdmF0ZS1pbWFnZS1jYW5hcnk=",
            "resource-password-canary",
            "resource-csrf-canary",
            "named-resource-password-canary",
            "resource-canary",
            "binary-resource-canary",
            "private-html-canary",
            "private-css-canary",
            "private-image-canary",
            "private-body-canary",
            "screenshot-canary",
            "unrelated-canary",
        ):
            self.assertNotIn(secret.encode(), retained)
        self.assertNotIn(b"A" * 600, retained)
        self.assertIn(b"diagnostic-error-marker", retained)
        self.assertIn(b"primary-trace-canary", retained)
        self.assertIn(b"safe-query-canary", retained)
        self.assertIn(b'"limit","value":"25"', retained)
        self.assertIn(b"resource-error-marker", retained)
        self.assertIn(b'"status":503', network.encode())
        self.assertIn(b'"name":"Accept","value":"application/json"', network.encode())

    def test_symlinked_diagnostic_directory_is_not_traversed(self) -> None:
        self._write_trace()
        outside = self.root / "outside"
        outside.mkdir()
        with zipfile.ZipFile(outside / "trace.zip", "w", compression=zipfile.ZIP_DEFLATED) as trace:
            trace.writestr("test.trace", '{"type":"test","error":"outside-trace-canary"}\n')
        (outside / "error-context.md").write_text("outside-context-canary", encoding="utf-8")
        (self.results / "linked-diagnostics").symlink_to(outside, target_is_directory=True)

        result = self._run_sanitizer(browser_failed=True)

        self.assertEqual(result.returncode, 0, result.stderr)
        with zipfile.ZipFile(self.output) as archive:
            retained = b"".join(archive.read(name) for name in archive.namelist())
        self.assertNotIn(b"outside-trace-canary", retained)
        self.assertNotIn(b"outside-context-canary", retained)

    def test_failed_browser_run_without_playwright_diagnostics_is_rejected(self) -> None:
        result = self._run_sanitizer(browser_failed=True)

        self.assertNotEqual(result.returncode, 0)
        self.assertFalse(self.output.exists())

    def test_malformed_trace_does_not_produce_a_partial_bundle(self) -> None:
        with zipfile.ZipFile(self.case / "trace.zip", "w") as trace:
            trace.writestr("test.trace", "this is not a Playwright event\n")

        result = self._run_sanitizer(browser_failed=True)

        self.assertNotEqual(result.returncode, 0)
        self.assertFalse(self.output.exists())


if __name__ == "__main__":
    unittest.main()
