import { readFileSync } from "node:fs";
import { join } from "node:path";
import { expect, test } from "@playwright/test";

test("recovers a committed import after response loss and reload, then starts a new upload", async ({ page }) => {
  await page.goto("/");
  await page.getByLabel("Owner password").fill(process.env.E2E_OWNER_PASSWORD!);
  await page.getByRole("button", { name: "Sign in", exact: true }).click();
  await page.getByLabel("Project name").fill("Reload recovery");
  await page.getByRole("button", { name: "Create Project" }).click();
  await expect(page.getByRole("heading", { name: "Reload recovery", exact: true })).toBeVisible();

  const posts: { projectId: string; operationId: string }[] = [];
  const queries: string[] = [];
  await page.route("**/reference-imports/*", async (route) => {
    queries.push(route.request().url());
    await route.continue();
  });
  await page.route("**/reference-imports", async (route) => {
    const request = route.request();
    posts.push({
      projectId: new URL(request.url()).pathname.split("/")[3],
      operationId: request.headers()["x-reference-import-id"],
    });
    const response = await route.fetch();
    expect(response.status()).toBe(201);
    expect((await response.json()).state).toBe("committed");
    if (posts.length === 1) await route.abort("failed");
    else await route.fulfill({ response });
  });
  const image = {
    name: "reference.png",
    mimeType: "image/png",
    buffer: readFileSync(join(process.env.E2E_DATA_ROOT!, "reference.png")),
  };
  await page.getByLabel("Choose image").setInputFiles(image);
  await page.getByRole("button", { name: "Upload reference", exact: true }).click();
  await expect(page.getByRole("alert")).toBeVisible();
  expect(posts).toHaveLength(1);
  expect(posts[0].operationId).toMatch(/^[0-9a-f-]{36}$/);
  const stored = await page.evaluate(() => Object.entries(localStorage));
  expect(stored).toHaveLength(1);
  expect(JSON.parse(stored[0][1])).toEqual({ operationId: posts[0].operationId });
  expect(JSON.stringify(stored)).toContain(posts[0].projectId);
  expect(JSON.stringify(stored)).toContain(posts[0].operationId);
  expect(JSON.stringify(stored)).not.toContain("sha256");
  expect(JSON.stringify(stored)).not.toContain(process.env.E2E_OWNER_PASSWORD!);
  const sessionState = await page.evaluate(() => Object.fromEntries(Object.entries(sessionStorage)));
  const analysisMarkerKey = `media-generation.character-analysis.active.${encodeURIComponent(posts[0].projectId)}`;
  expect(Object.keys(sessionState)).toContain(analysisMarkerKey);
  expect(Object.keys(sessionState)).toContain("media-generation.selected-project-id");
  expect(Object.keys(sessionState)).not.toContain("media-generation.character-analysis.active");
  expect(sessionState["media-generation.selected-project-id"]).toBe(posts[0].projectId);
  const analysisMarker = JSON.parse(sessionState[analysisMarkerKey]);
  expect(analysisMarker).toMatchObject({
    project_id: posts[0].projectId,
    character_id: null,
    expected_current_revision_id: null,
    last_start_operation_key: null,
    pending_start: null,
  });
  expect(analysisMarker.session_id).toMatch(/^[0-9a-f-]{36}$/);
  expect(JSON.stringify(sessionState)).not.toContain("sha256");
  expect(JSON.stringify(sessionState)).not.toContain(process.env.E2E_OWNER_PASSWORD!);

  await page.reload();
  await expect(page.getByRole("button", { name: "Check status", exact: true })).toHaveCount(0);
  await expect.poll(() => queries.some((url) => url.endsWith(`/${posts[0].operationId}`))).toBe(true);
  await expect(page.locator(".reference-card img")).toHaveCount(1);
  await expect.poll(() => page.evaluate(() => localStorage.length)).toBe(0);
  expect(posts).toHaveLength(1);

  await page.getByLabel("Choose image").setInputFiles(image);
  await page.getByRole("button", { name: "Upload reference", exact: true }).click();
  await expect(page.getByRole("status")).toContainText("Imported reference.png.");
  await expect(page.locator(".reference-card img")).toHaveCount(2);
  expect(posts).toHaveLength(2);
  expect(posts[1].projectId).toBe(posts[0].projectId);
  expect(posts[1].operationId).not.toBe(posts[0].operationId);
  expect(await page.evaluate(() => localStorage.length)).toBe(0);
});

for (const initialState of ["pending", "unresolved"] as const) {
  test(`retains ${initialState} across reload and resolves abandoned before another upload`, async ({ page }) => {
      let state: string = initialState;
      let queries = 0;
      const operationIds: string[] = [];
      const projectId = "recovery-project";
      await page.route("**/api/**", async (route) => {
        const path = new URL(route.request().url()).pathname;
        if (path === "/api/auth/session") {
          await route.fulfill({ json: { authenticated: true, csrf_token: "csrf-fixture" } });
        } else if (path === "/api/projects") {
          await route.fulfill({ json: [{ project_id: projectId, name: "Recovery", created_at: "2026-01-01T00:00:00Z" }] });
        } else if (path.endsWith("/references")) {
          await route.fulfill({ json: [] });
        } else if (path.endsWith("/image")) {
          await route.fulfill({ status: 204 });
        } else if (path.endsWith("/reference-imports")) {
          const operationId = route.request().headers()["x-reference-import-id"];
          operationIds.push(operationId);
          await route.fulfill({ status: initialState === "unresolved" ? 503 : 202, json: { operation_id: operationId, state: initialState, artifact: null } });
        } else if (path.includes("/reference-imports/")) {
          queries++;
          if (state === "transport-failure") await route.abort("failed");
          else await route.fulfill({ status: state === "pending" ? 202 : 200, json: { operation_id: path.split("/").at(-1), state, artifact: null } });
        } else await route.abort();
      });
      await page.goto("/");
      await expect(page.getByRole("heading", { name: "Recovery", exact: true })).toBeVisible();
      await page.getByLabel("Choose image").setInputFiles({ name: "first.png", mimeType: "image/png", buffer: Buffer.from("first upload bytes") });
      await page.getByRole("button", { name: "Upload reference", exact: true }).click();
      const check = page.getByRole("button", { name: "Check status", exact: true });
      await expect(check).toBeEnabled();
      await page.reload();
      await expect.poll(() => queries).toBeGreaterThan(0);
      await expect(check).toBeEnabled();
      await expect(page.getByRole("status").filter({ hasText: `status: ${initialState}` })).toBeVisible();
      const outstanding = await page.evaluate(() => Object.entries(localStorage));
      expect(outstanding).toHaveLength(1);
      expect(JSON.stringify(outstanding)).toContain(operationIds[0]);
      expect(JSON.stringify(outstanding)).not.toMatch(/sha256|csrf|first upload bytes|first\.png/);

      await page.getByLabel("Choose image").setInputFiles({ name: "different.png", mimeType: "image/png", buffer: Buffer.from("different bytes") });
      await expect(page.getByRole("button", { name: "Upload reference", exact: true })).toBeDisabled();
      state = "transport-failure";
      await check.click();
      await expect(page.getByRole("main").locator(":scope > p.notice.error[role='alert']")).toBeVisible();
      expect(await page.evaluate(() => Object.entries(localStorage))).toEqual(outstanding);
      state = "abandoned";
      await check.click();
      await expect(check).toHaveCount(0);
      await expect(page.getByRole("status")).toContainText("status: abandoned");
      await expect(page.locator(".reference-card img")).toHaveCount(0);
      expect(await page.evaluate(() => localStorage.length)).toBe(0);
      expect(operationIds).toHaveLength(1);
      await page.getByRole("button", { name: "Upload reference", exact: true }).click();
      await expect(check).toBeEnabled();
      expect(operationIds).toHaveLength(2);
      expect(operationIds[1]).not.toBe(operationIds[0]);
  });
}

test("keeps an absent operation for a same-ID retry before a later upload", async ({ page }) => {
  const projectId = "absent-recovery-project";
  const firstArtifact = {
    artifact_id: "recovered-reference", media_type: "image", format: "PNG",
    width: 3, height: 2, file_size: 70, sha256: "a".repeat(64),
    created_at: "2026-01-01T00:00:00Z",
  };
  const secondArtifact = { ...firstArtifact, artifact_id: "subsequent-reference", sha256: "b".repeat(64) };
  const operationIds: string[] = [];
  const artifacts = [firstArtifact, secondArtifact];
  let committedCount = 0;

  await page.route("**/api/**", async (route) => {
    const request = route.request();
    const path = new URL(request.url()).pathname;
    if (path === "/api/auth/session") {
      await route.fulfill({ json: { authenticated: true, csrf_token: "csrf-fixture" } });
    } else if (path === "/api/projects" && request.method() === "GET") {
      await route.fulfill({ json: [{ project_id: projectId, name: "Absent recovery", created_at: "2026-01-01T00:00:00Z" }] });
    } else if (path.endsWith("/references")) {
      await route.fulfill({ json: artifacts.slice(0, committedCount) });
    } else if (path.endsWith("/image")) {
      await route.fulfill({ status: 204 });
    } else if (path.endsWith("/reference-imports") && request.method() === "POST") {
      const operationId = request.headers()["x-reference-import-id"];
      operationIds.push(operationId);
      if (operationIds.length === 1) {
        await route.abort("failed");
      } else {
        committedCount++;
        await route.fulfill({
          status: 201,
          json: {
            operation_id: operationId,
            state: "committed",
            artifact: artifacts[committedCount - 1],
          },
        });
      }
    } else if (path.includes("/reference-imports/")) {
      await route.fulfill({ status: 404, json: { detail: "reference import not found" } });
    } else {
      await route.abort();
    }
  });

  await page.goto("/");
  await page.getByLabel("Choose image").setInputFiles({ name: "first.png", mimeType: "image/png", buffer: Buffer.from("first bytes") });
  await page.getByRole("button", { name: "Upload reference", exact: true }).click();
  await expect(page.getByRole("main").locator(":scope > p.notice.error[role='alert']")).toBeVisible();
  const stored = await page.evaluate(() => Object.entries(localStorage));
  expect(stored).toHaveLength(1);

  await page.reload();
  await expect(page.locator(".notice.success")).toContainText("No server record is visible yet.");
  expect(await page.evaluate(() => Object.entries(localStorage))).toEqual(stored);
  const retry = page.getByRole("button", { name: "Retry import", exact: true });
  await expect(retry).toBeEnabled();
  await page.getByLabel("Choose image").setInputFiles({ name: "first.png", mimeType: "image/png", buffer: Buffer.from("first bytes") });
  await retry.click();
  await expect(page.getByRole("status")).toContainText("Imported first.png.");
  await expect(page.getByRole("img", { name: "Reference image 3 by 2", exact: true })).toBeVisible();
  expect(operationIds).toHaveLength(2);
  expect(operationIds[1]).toBe(operationIds[0]);
  expect(await page.evaluate(() => localStorage.length)).toBe(0);

  await page.getByLabel("Choose image").setInputFiles({ name: "second.png", mimeType: "image/png", buffer: Buffer.from("second bytes") });
  await page.getByRole("button", { name: "Upload reference", exact: true }).click();
  await expect(page.getByRole("status")).toContainText("Imported second.png.");
  expect(operationIds).toHaveLength(3);
  expect(operationIds[2]).not.toBe(operationIds[0]);
  await expect(page.locator(".reference-card img")).toHaveCount(2);
});

test("accepts a structured abandoned POST response as a resolved operation", async ({ page }) => {
  await page.route("**/api/**", async (route) => {
    const path = new URL(route.request().url()).pathname;
    if (path === "/api/auth/session") await route.fulfill({ json: { authenticated: true, csrf_token: "csrf-fixture" } });
    else if (path === "/api/projects") await route.fulfill({ json: [{ project_id: "abandoned-project", name: "Abandoned", created_at: "2026-01-01T00:00:00Z" }] });
    else if (path.endsWith("/references")) await route.fulfill({ json: [] });
    else await route.fulfill({ status: 409, json: { operation_id: route.request().headers()["x-reference-import-id"], state: "abandoned", artifact: null } });
  });
  await page.goto("/");
  await page.getByLabel("Choose image").setInputFiles({ name: "rejected.png", mimeType: "image/png", buffer: Buffer.from("invalid image") });
  await page.getByRole("button", { name: "Upload reference", exact: true }).click();
  await expect(page.getByRole("status")).toContainText("status: abandoned");
  await expect(page.getByRole("button", { name: "Check status", exact: true })).toHaveCount(0);
  expect(await page.evaluate(() => localStorage.length)).toBe(0);
});

test("restores Project selection and preserves outstanding import recovery across reload", async ({ page }) => {
  let committed = false;
  const posts: string[] = [];
  const queries: string[] = [];
  const artifact = {
    artifact_id: "b-reference", media_type: "image", format: "PNG", width: 7, height: 2,
    file_size: 70, sha256: "b".repeat(64), created_at: "2026-01-01T00:00:00Z",
  };
  await page.route("**/api/**", async (route) => {
    const request = route.request();
    const path = new URL(request.url()).pathname;
    if (path === "/api/auth/session") await route.fulfill({ json: { authenticated: true, csrf_token: "csrf-fixture" } });
    else if (path === "/api/projects") await route.fulfill({ json: [
      { project_id: "project-a", name: "Project A", created_at: "2026-01-01T00:00:00Z" },
      { project_id: "project-b", name: "Project B", created_at: "2026-01-01T00:00:00Z" },
    ] });
    else if (path.endsWith("/references")) await route.fulfill({ json: committed && path.includes("/project-b/") ? [artifact] : [] });
    else if (path.endsWith("/reference-imports")) {
      posts.push(request.headers()["x-reference-import-id"]);
      await route.fulfill({ status: 202, json: { operation_id: posts[0], state: "pending", artifact: null } });
    } else if (path.includes("/reference-imports/")) {
      queries.push(path);
      await route.fulfill({
        status: committed ? 200 : 202,
        json: { operation_id: posts[0], state: committed ? "committed" : "pending", artifact: committed ? artifact : null },
      });
    } else await route.fulfill({ status: 204 });
  });
  await page.goto("/");
  await page.getByRole("button", { name: "Project B" }).click();
  await page.getByLabel("Choose image").setInputFiles({ name: "b.png", mimeType: "image/png", buffer: Buffer.from("Project B bytes") });
  await page.getByRole("button", { name: "Upload reference", exact: true }).click();
  await expect(page.getByRole("button", { name: "Check status", exact: true })).toBeEnabled();
  await page.reload();
  await expect(page.getByRole("heading", { name: "Project B", exact: true })).toBeVisible();
  await expect.poll(() => queries).toEqual([`/api/projects/project-b/reference-imports/${posts[0]}`]);
  await expect(page.getByRole("button", { name: "Check status", exact: true })).toBeEnabled();
  await expect(page.locator(".operation-status[role='status']")).toContainText(`Pending operation ${posts[0].slice(0, 8)}`);
  await expect.poll(() => page.evaluate(() => localStorage.length)).toBe(1);
  await expect(page.locator(".reference-card img")).toHaveCount(0);

  committed = true;
  await page.getByRole("button", { name: "Check status", exact: true }).click();
  await expect(page.locator(".notice.success[role='status']")).toContainText("Reference import status: committed.");
  await expect(page.getByRole("img", { name: "Reference image 7 by 2", exact: true })).toBeVisible();
  await expect(page.getByRole("button", { name: "Check status", exact: true })).toHaveCount(0);
  expect(await page.evaluate(() => localStorage.length)).toBe(0);
  expect(queries).toEqual([
    `/api/projects/project-b/reference-imports/${posts[0]}`,
    `/api/projects/project-b/reference-imports/${posts[0]}`,
  ]);
  expect(posts).toHaveLength(1);
});

test("recovers an outstanding import for an unselected Project after reload", async ({ page }) => {
  let committed = false;
  const posts: string[] = [];
  const queries: string[] = [];
  const artifact = {
    artifact_id: "b-reference", media_type: "image", format: "PNG", width: 7, height: 2,
    file_size: 70, sha256: "b".repeat(64), created_at: "2026-01-01T00:00:00Z",
  };
  await page.route("**/api/**", async (route) => {
    const request = route.request();
    const path = new URL(request.url()).pathname;
    if (path === "/api/auth/session") await route.fulfill({ json: { authenticated: true, csrf_token: "csrf-fixture" } });
    else if (path === "/api/projects") await route.fulfill({ json: [
      { project_id: "project-a", name: "Project A", created_at: "2026-01-01T00:00:00Z" },
      { project_id: "project-b", name: "Project B", created_at: "2026-01-02T00:00:00Z" },
    ] });
    else if (path.endsWith("/references")) await route.fulfill({ json: committed && path.includes("/project-b/") ? [artifact] : [] });
    else if (path.endsWith("/reference-imports")) {
      posts.push(request.headers()["x-reference-import-id"]);
      await route.fulfill({ status: 202, json: { operation_id: posts[0], state: "pending", artifact: null } });
    } else if (path.includes("/reference-imports/")) {
      queries.push(path);
      await route.fulfill({
        status: committed ? 200 : 202,
        json: { operation_id: posts[0], state: committed ? "committed" : "pending", artifact: committed ? artifact : null },
      });
    } else await route.fulfill({ status: 204 });
  });

  await page.goto("/");
  await page.getByRole("button", { name: "Project B" }).click();
  await page.getByLabel("Choose image").setInputFiles({ name: "b.png", mimeType: "image/png", buffer: Buffer.from("Project B bytes") });
  await page.getByRole("button", { name: "Upload reference", exact: true }).click();
  await expect(page.getByRole("button", { name: "Check status", exact: true })).toBeEnabled();
  await page.getByRole("button", { name: "Project A" }).click();
  await expect(page.getByRole("heading", { name: "Project A", exact: true })).toBeVisible();

  committed = true;
  await page.reload();
  await expect(page.getByRole("heading", { name: "Project A", exact: true })).toBeVisible();
  await expect.poll(() => queries).toEqual([`/api/projects/project-b/reference-imports/${posts[0]}`]);
  await expect.poll(() => page.evaluate(() => localStorage.length)).toBe(0);
  await expect(page.getByRole("button", { name: "Check status", exact: true })).toHaveCount(0);
  await expect(page.locator(".reference-card img")).toHaveCount(0);

  await page.getByRole("button", { name: "Project B" }).click();
  await expect(page.getByRole("heading", { name: "Project B", exact: true })).toBeVisible();
  await expect(page.getByRole("img", { name: "Reference image 7 by 2", exact: true })).toBeVisible();
  await expect(page.getByRole("button", { name: "Check status", exact: true })).toHaveCount(0);
  expect(posts).toHaveLength(1);
});
