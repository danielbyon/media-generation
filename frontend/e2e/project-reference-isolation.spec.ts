import { expect, test } from "@playwright/test";

test("ignores a Project list response that arrives after Project creation", async ({ page }) => {
  let releaseList!: () => void;
  const heldList = new Promise<void>((resolve) => { releaseList = resolve; });
  let notifyListStarted!: () => void;
  const listStarted = new Promise<void>((resolve) => { notifyListStarted = resolve; });
  const project = {
    project_id: "created-before-list-response",
    name: "New Project",
    created_at: "2026-01-01T00:00:00Z",
  };

  await page.route("**/api/**", async (route) => {
    const request = route.request();
    const path = new URL(request.url()).pathname;
    if (path === "/api/auth/session") {
      await route.fulfill({ json: { authenticated: true, csrf_token: "csrf-fixture" } });
    } else if (/^\/api\/projects\/[^/]+\/scene-runtime$/.test(path)) {
      await route.fulfill({ json: {
        adapter_id: "deterministic-cpu-png-v1",
        display_name: "Deterministic CPU test adapter",
        backend_prompt_template: "none",
        applicable_prompt_transformation: "identity",
        configuration_identity: {
          candidate_id: null,
          configuration_sha256: `sha256:${"c".repeat(64)}`,
        },
        workload_limits: {
          min_width: 1,
          min_height: 1,
          max_width: 256,
          max_height: 256,
          dimension_multiple: 1,
          supports_references: true,
          max_references: 4,
          supports_editing: false,
          max_source_images: 0,
          supported_operations: ["generate"],
        },
      } });
    } else if (path === "/api/projects" && request.method() === "GET") {
      notifyListStarted();
      await heldList;
      await route.fulfill({ json: [] });
    } else if (path === "/api/projects" && request.method() === "POST") {
      await route.fulfill({ status: 201, json: project });
    } else if (/^\/api\/projects\/[^/]+\/scenes$/.test(path) && request.method() === "GET") {
      await route.fulfill({ json: [] });
    } else if (/^\/api\/projects\/[^/]+\/characters$/.test(path) && request.method() === "GET") {
      await route.fulfill({ json: [] });
    } else if (path.endsWith("/references")) {
      await route.fulfill({ json: [] });
    } else {
      await route.abort();
    }
  });

  await page.goto("/");
  await listStarted;
  await page.getByLabel("Project name").fill(project.name);
  await page.getByRole("button", { name: "Create Project" }).click();
  await expect(page.getByRole("heading", { name: project.name, exact: true })).toBeVisible();
  releaseList();
  await expect(page.getByRole("button", { name: project.name })).toBeVisible();
  await expect(page.getByRole("heading", { name: project.name, exact: true })).toBeVisible();
});

for (const lateResponse of ["references", "committed", "pending", "transport-failure"] as const) {
  test(`ignores ${lateResponse} completion from a previously selected Project`, async ({ page }) => {
    let release!: () => void;
    const held = new Promise<void>((resolve) => { release = resolve; });
    let notify!: () => void;
    const started = new Promise<void>((resolve) => { notify = resolve; });
    const reference = (artifactId: string, width: number) => ({
      artifact_id: artifactId, media_type: "image", format: "PNG", width, height: 2,
      file_size: 70, sha256: "a".repeat(64), created_at: "2026-01-01T00:00:00Z",
    });
    await page.route("**/api/**", async (route) => {
      const request = route.request();
      const path = new URL(request.url()).pathname;
      if (path === "/api/auth/session") await route.fulfill({ json: { authenticated: true, csrf_token: "csrf-fixture" } });
      else if (/^\/api\/projects\/[^/]+\/scene-runtime$/.test(path)) await route.fulfill({ json: {
        adapter_id: "deterministic-cpu-png-v1",
        display_name: "Deterministic CPU test adapter",
        backend_prompt_template: "none",
        applicable_prompt_transformation: "identity",
        configuration_identity: {
          candidate_id: null,
          configuration_sha256: `sha256:${"c".repeat(64)}`,
        },
        workload_limits: {
          min_width: 1,
          min_height: 1,
          max_width: 256,
          max_height: 256,
          dimension_multiple: 1,
          supports_references: true,
          max_references: 4,
          supports_editing: false,
          max_source_images: 0,
          supported_operations: ["generate"],
        },
      } });
      else if (path === "/api/projects") await route.fulfill({ json: [
        { project_id: "project-a", name: "Project A", created_at: "2026-01-01T00:00:00Z" },
        { project_id: "project-b", name: "Project B", created_at: "2026-01-01T00:00:00Z" },
      ] });
      else if (/^\/api\/projects\/[^/]+\/scenes$/.test(path) && request.method() === "GET") await route.fulfill({ json: [] });
      else if (path.endsWith("/image")) await route.fulfill({ status: 204 });
      else if (/^\/api\/projects\/[^/]+\/characters$/.test(path) && request.method() === "GET") await route.fulfill({ json: [] });
      else if (path === "/api/projects/project-b/references") await route.fulfill({ json: [reference("b-reference", 7)] });
      else if (path === "/api/projects/project-a/references") {
        if (lateResponse === "references") { notify(); await held; }
        await route.fulfill({ json: [reference("a-reference", 3)] });
      } else if (path.endsWith("/reference-imports")) {
        notify();
        await held;
        if (lateResponse === "transport-failure") await route.abort("failed");
        else await route.fulfill({ status: lateResponse === "committed" ? 201 : 202, json: { operation_id: request.headers()["x-reference-import-id"], state: lateResponse, artifact: lateResponse === "committed" ? reference("a-reference", 3) : null } });
      } else await route.abort();
    });
    await page.goto("/");
    await expect(page.getByRole("heading", { name: "Project A", exact: true })).toBeVisible();
    if (lateResponse !== "references") {
      await page.getByLabel("Choose image").setInputFiles({ name: "a.png", mimeType: "image/png", buffer: Buffer.from("Project A bytes") });
      await page.getByRole("button", { name: "Upload reference", exact: true }).click();
    }
    await started;
    await page.getByRole("button", { name: "Project B" }).click();
    const preview = page.getByRole("img", { name: "Reference image 7 by 2", exact: true });
    await expect(preview).toBeVisible();
    const finished = lateResponse === "transport-failure"
      ? page.waitForEvent("requestfailed", { predicate: (request) => request.url().endsWith("/reference-imports") })
      : page.waitForResponse((response) => response.url().endsWith(lateResponse === "references" ? "/project-a/references" : "/reference-imports"));
    release();
    const result = await finished;
    if ("finished" in result) await result.finished();
    await page.evaluate(() => new Promise<void>((resolve) => requestAnimationFrame(() => requestAnimationFrame(() => resolve()))));
    await expect(page.getByRole("heading", { name: "Project B", exact: true })).toBeVisible();
    await expect(preview).toBeVisible();
    await expect(page.locator(".reference-card img")).toHaveCount(1);
    await expect(page.getByRole("status")).toHaveCount(0);
    await expect(page.getByRole("alert")).toHaveCount(0);
  });
}
