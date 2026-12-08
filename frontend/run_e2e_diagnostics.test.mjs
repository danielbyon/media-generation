import assert from "node:assert/strict";
import { spawnSync } from "node:child_process";
import {
  chmodSync,
  existsSync,
  mkdirSync,
  mkdtempSync,
  readdirSync,
  rmSync,
  writeFileSync,
} from "node:fs";
import { tmpdir } from "node:os";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";
import test from "node:test";

/* The stub waits for a Playwright request before writing large logs and marks its exit before sanitization. */
const frontendRoot = dirname(fileURLToPath(import.meta.url));
const runner = join(frontendRoot, "run_e2e.mjs");
const realPython = process.env.PYTHON ?? "python3";

test("runner retains complete backend output and its failing Playwright status", () => {
  const root = mkdtempSync(join(tmpdir(), "media-generation-runner-diagnostics-"));
  const runnerTemp = join(root, "runner-tmp");
  const shimPath = join(root, "python-shim.mjs");
  const outputPath = join(root, "diagnostics.zip");
  const backendExitMarker = join(root, "backend-exit.marker");
  const fixtureName = `runner-diagnostics-${process.pid}-${Date.now()}.spec.mjs`;
  const fixturePath = join(frontendRoot, "e2e", fixtureName);
  mkdirSync(runnerTemp);

  const shim = `#!/usr/bin/env node
import { createServer } from "node:http";
import { spawnSync } from "node:child_process";
import { existsSync, mkdirSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { writeSync } from "node:fs";

const args = process.argv.slice(2);
const option = (name) => args[args.indexOf(name) + 1];
const sanitizerIndex = args.findIndex((arg) => arg.endsWith("sanitize_e2e_diagnostics.py"));
if (sanitizerIndex >= 0) {
  if (!existsSync(process.env.E2E_TEST_BACKEND_EXIT_MARKER)) {
    console.error("sanitization started before the backend exited");
    process.exit(3);
  }
  const result = spawnSync(
    process.env.E2E_TEST_REAL_PYTHON,
    ["-I", args[sanitizerIndex], ...args.slice(sanitizerIndex + 1)],
    { env: process.env, stdio: "inherit" },
  );
  process.exit(result.status ?? 1);
}
if (args.includes("wheel")) {
  mkdirSync(option("--wheel-dir"), { recursive: true });
  writeFileSync(join(option("--wheel-dir"), "runner-fixture.whl"), "fixture");
  process.exit(0);
}
if (args.includes("install")) {
  mkdirSync(option("--target"), { recursive: true });
  process.exit(0);
}
if (!args.some((arg) => arg.endsWith("e2e_server.py"))) process.exit(2);

function writeAll(fd, content) {
  let offset = 0;
  while (offset < content.length) {
    offset += writeSync(fd, content, offset, content.length - offset);
  }
}

const stdoutLog = Buffer.from("STDOUT_BEGIN\\n" + "OUT\\n".repeat(65536) + "STDOUT_END\\n");
const stderrLog = Buffer.from("STDERR_BEGIN\\n" + "ERR\\n".repeat(65536) + "STDERR_END\\n");
const baseURL = new URL(process.env.E2E_BASE_URL);
const dataRoot = process.env.E2E_DATA_ROOT;
let requestCount = 0;
mkdirSync(dataRoot, { recursive: true });
const server = createServer((request, response) => {
  if (request.url !== "/api/auth/session") {
    response.writeHead(404).end();
    return;
  }
  requestCount += 1;
  if (requestCount === 2) {
    writeAll(1, stdoutLog);
    writeAll(2, stderrLog);
  }
  response.writeHead(200, { "Content-Type": "application/json" });
  response.end(JSON.stringify({ authenticated: false }));
});
server.listen(Number(baseURL.port), baseURL.hostname, () => {
  writeFileSync(join(dataRoot, "installed-package.json"), JSON.stringify({ assets: [] }));
});
process.on("SIGTERM", () => server.close(() => {
  writeAll(1, Buffer.from("BACKEND_EXIT_STDOUT\\n"));
  writeAll(2, Buffer.from("BACKEND_EXIT_STDERR\\n"));
  process.exit(0);
}));
process.on("exit", () => writeFileSync(process.env.E2E_TEST_BACKEND_EXIT_MARKER, "backend exited"));
`;
  const fixture = `import { spawnSync } from "node:child_process";
import { mkdirSync, writeFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { test } from "@playwright/test";

test("backend responds while the runner waits synchronously", async () => {
  const response = await fetch(new URL("/api/auth/session", process.env.E2E_BASE_URL), {
    signal: AbortSignal.timeout(4000),
  });
  if (!response.ok) throw new Error("stub backend returned an error");
  const results = join(dirname(process.env.E2E_DATA_ROOT), "test-results", "controlled");
  mkdirSync(results, { recursive: true });
  writeFileSync(
    join(results, "error-context.md"),
    "# Controlled runner failure\\n\\nThe backend response completed before this failure.\\n",
  );
  const traceSource = [
    "import json, sys, zipfile",
    "with zipfile.ZipFile(sys.argv[1], 'w') as archive:",
    "    archive.writestr('test.trace', json.dumps({'type':'test','status':'failed','error':'controlled'}) + '\\\\n')",
    "    archive.writestr('trace.trace', json.dumps({'type':'action','method':'click','name':'controlled-trace-marker'}) + '\\\\n')",
  ].join("\\n");
  const trace = spawnSync(
    process.env.E2E_TEST_REAL_PYTHON,
    ["-I", "-c", traceSource, join(results, "trace.zip")],
    { encoding: "utf8", timeout: 10000 },
  );
  if (trace.status !== 0) throw new Error(trace.stderr || "failed to write trace fixture");
  throw new Error("controlled failure for runner status qualification");
});
`;

  try {
    writeFileSync(shimPath, shim);
    chmodSync(shimPath, 0o755);
    writeFileSync(fixturePath, fixture);
    const environment = {
      ...process.env,
      E2E_DIAGNOSTICS_PATH: outputPath,
      E2E_TEST_BACKEND_EXIT_MARKER: backendExitMarker,
      E2E_TEST_REAL_PYTHON: realPython,
      PYTHON: shimPath,
      TMPDIR: runnerTemp,
    };
    delete environment.GITHUB_OUTPUT;
    const run = spawnSync(process.execPath, [runner, fixtureName], {
      cwd: frontendRoot,
      encoding: "utf8",
      env: environment,
      timeout: 60_000,
    });

    assert.equal(run.error, undefined, run.error?.message);
    assert.equal(run.status, 1, `${run.stdout}\n${run.stderr}`);
    assert.ok(existsSync(outputPath), run.stderr);

    const inspectArchive = [
      "import io, sys, zipfile",
      "archive = zipfile.ZipFile(sys.argv[1])",
      "context = archive.read('playwright/error-context-001.md').decode()",
      "assert 'The backend response completed before this failure.' in context, repr(context)",
      "trace_names = [name for name in archive.namelist() if name.startswith('playwright/trace-')]",
      "traces = [zipfile.ZipFile(io.BytesIO(archive.read(name))) for name in trace_names]",
      "assert any(b'controlled-trace-marker' in trace.read('trace.trace') for trace in traces)",
      "sys.stdout.buffer.write(archive.read('backend.log'))",
    ].join("\n");
    const inspected = spawnSync(realPython, ["-I", "-c", inspectArchive, outputPath], {
      timeout: 10_000,
    });
    assert.equal(inspected.status, 0, inspected.stderr?.toString());

    const stdoutLog = Buffer.from(`STDOUT_BEGIN\n${"OUT\n".repeat(65536)}STDOUT_END\n`);
    const stderrLog = Buffer.from(`STDERR_BEGIN\n${"ERR\n".repeat(65536)}STDERR_END\n`);
    const backendExitLog = Buffer.from("BACKEND_EXIT_STDOUT\nBACKEND_EXIT_STDERR\n");
    assert.deepEqual(inspected.stdout, Buffer.concat([stdoutLog, stderrLog, backendExitLog]));
    assert.ok(existsSync(backendExitMarker), "backend exit marker was not written before sanitization");
    const leftoverRunnerScratch = readdirSync(runnerTemp).filter((name) =>
      name.startsWith("media-generation-installed-e2e-"),
    );
    assert.deepEqual(leftoverRunnerScratch, [], "runner scratch directory was not removed");
  } finally {
    rmSync(fixturePath, { force: true });
    rmSync(root, { recursive: true, force: true });
  }
});
