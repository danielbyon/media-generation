import { createHash, randomBytes, randomUUID } from "node:crypto";
import { spawn, spawnSync } from "node:child_process";
import { existsSync, mkdtempSync, readFileSync, readdirSync, realpathSync, rmSync } from "node:fs";
import { createServer } from "node:net";
import { tmpdir } from "node:os";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";

const frontendRoot = dirname(fileURLToPath(import.meta.url));
const projectRoot = dirname(frontendRoot);
const scratch = mkdtempSync(join(tmpdir(), "media-generation-installed-e2e-"));
const dataRoot = join(scratch, "data");
const installedRoot = join(scratch, "installed");
const wheelRoot = join(scratch, "wheels");
const python = process.env.PYTHON ?? "python3";
const environment = { ...process.env };
delete environment.PYTHONPATH;
delete environment.PYTHONHOME;
let server;
let serverExit;

function command(executable, args, cwd = scratch) {
  const result = spawnSync(executable, args, { cwd, env: environment, stdio: "inherit" });
  if (result.error || result.status !== 0) {
    throw new Error(`${executable} ${args[0]} failed (exit ${result.status ?? "unavailable"})`);
  }
}

try {
  command(python, ["-I", "-m", "pip", "wheel", projectRoot, "--no-deps", "--wheel-dir", wheelRoot]);
  const wheels = readdirSync(wheelRoot).filter((name) => name.endsWith(".whl"));
  if (wheels.length !== 1) throw new Error("expected exactly one built wheel");
  command(python, ["-I", "-m", "pip", "install", "--no-deps", "--no-compile", "--target", installedRoot, join(wheelRoot, wheels[0])]);

  const reservation = createServer();
  await new Promise((resolve, reject) => {
    reservation.once("error", reject);
    reservation.listen(0, "127.0.0.1", resolve);
  });
  const port = reservation.address().port;
  await new Promise((resolve) => reservation.close(resolve));
  const baseURL = `http://127.0.0.1:${port}`;
  const testEnvironment = {
    ...environment,
    E2E_DATA_ROOT: dataRoot,
    E2E_INSTALLED_ROOT: realpathSync(installedRoot),
    E2E_BASE_URL: baseURL,
    E2E_OWNER_PASSWORD: randomBytes(32).toString("base64url") + randomUUID(),
  };
  server = spawn(python, ["-I", join(frontendRoot, "e2e_server.py")], {
    cwd: scratch, env: testEnvironment, stdio: "inherit",
  });
  serverExit = new Promise((resolve) => {
    server.once("exit", (code) => resolve(code));
    server.once("error", () => resolve(1));
  });
  const readyFile = join(dataRoot, "installed-package.json");
  const deadline = Date.now() + 60_000;
  let ready = false;
  while (Date.now() < deadline) {
    if (server.exitCode !== null || server.signalCode !== null) throw new Error("installed app exited before readiness");
    if (existsSync(readyFile)) {
      try {
        const response = await fetch(`${baseURL}/api/auth/session`, { signal: AbortSignal.timeout(1000) });
        if (response.ok && (await response.json()).authenticated === false) {
          ready = true;
          break;
        }
      } catch { /* The socket may not be listening yet. */ }
    }
    await new Promise((resolve) => setTimeout(resolve, 100));
  }
  if (!ready) throw new Error("installed-wheel API did not become ready");
  const provenance = JSON.parse(readFileSync(readyFile, "utf8"));
  for (const asset of provenance.assets) {
    const response = await fetch(new URL(asset.url, baseURL), { signal: AbortSignal.timeout(5000) });
    if (!response.ok) throw new Error("installed static asset request failed");
    const digest = createHash("sha256").update(Buffer.from(await response.arrayBuffer())).digest("hex");
    if (digest !== asset.sha256) throw new Error("served bytes differ from installed static asset");
  }
  console.log(`Installed-wheel API and ${provenance.assets.length} static assets verified; wheel SHA-256 ${createHash("sha256").update(readFileSync(join(wheelRoot, wheels[0]))).digest("hex")}`);
  const result = spawnSync(process.execPath, [
    join(frontendRoot, "node_modules", "@playwright", "test", "cli.js"),
    "test", "--config", "playwright.config.ts", ...process.argv.slice(2),
  ], { cwd: frontendRoot, env: testEnvironment, stdio: "inherit" });
  process.exitCode = result.status ?? 1;
} catch (error) {
  console.error(error.message);
  process.exitCode = 1;
} finally {
  if (server && server.exitCode === null && server.signalCode === null) {
    server.kill("SIGTERM");
    const stopped = await Promise.race([serverExit.then(() => true), new Promise((resolve) => setTimeout(() => resolve(false), 5000))]);
    if (!stopped) {
      server.kill("SIGKILL");
      await serverExit;
    }
  }
  rmSync(scratch, { recursive: true, force: true });
}
