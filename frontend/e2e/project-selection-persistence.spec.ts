import { expect, test } from "@playwright/test";

const selectionKey = "media-generation.selected-project-id";
const projects = [
  { project_id: "project-a", name: "Project A", created_at: "2026-01-01T00:00:00Z" },
  { project_id: "project-b", name: "Project B", created_at: "2026-01-02T00:00:00Z" },
];

function reference(artifactId: string, width: number) {
  return {
    artifact_id: artifactId,
    media_type: "image",
    format: "PNG",
    width,
    height: 2,
    file_size: 70,
    sha256: "a".repeat(64),
    created_at: "2026-01-01T00:00:00Z",
  };
}

test("restores the selected non-first Project and its references after refresh", async ({ page }) => {
  const referenceRequests: string[] = [];
  await page.route("**/api/**", async (route) => {
    const request = route.request();
    const path = new URL(request.url()).pathname;
    if (path === "/api/auth/session") {
      await route.fulfill({ json: { authenticated: true, csrf_token: "csrf-fixture" } });
    } else if (path === "/api/projects" && request.method() === "GET") {
      await route.fulfill({ json: projects });
    } else if (path.endsWith("/references")) {
      referenceRequests.push(path);
      await route.fulfill({ json: path.includes("/project-b/") ? [reference("b-reference", 7)] : [reference("a-reference", 3)] });
    } else if (path.endsWith("/image")) {
      await route.fulfill({ status: 204 });
    } else {
      await route.abort();
    }
  });

  await page.goto("/");
  await expect(page.getByRole("heading", { name: "Project A", exact: true })).toBeVisible();
  await page.getByRole("button", { name: "Project B" }).click();
  await expect(page.getByRole("heading", { name: "Project B", exact: true })).toBeVisible();
  const projectBImage = page.locator(".reference-card img");
  await expect(projectBImage).toHaveAttribute("src", /project-b\/references\/b-reference\/image$/);

  await page.reload();
  await expect(page.getByRole("heading", { name: "Project B", exact: true })).toBeVisible();
  await expect(page.locator(".reference-card img")).toHaveAttribute("src", /project-b\/references\/b-reference\/image$/);
  expect(await page.evaluate((key) => sessionStorage.getItem(key), selectionKey)).toBe("project-b");
  expect(referenceRequests).toContain("/api/projects/project-b/references");
});

test("restores a newly created Project after refresh", async ({ page }) => {
  const createdProject = { project_id: "project-new", name: "New Project", created_at: "2026-01-03T00:00:00Z" };
  let created = false;
  await page.route("**/api/**", async (route) => {
    const request = route.request();
    const path = new URL(request.url()).pathname;
    if (path === "/api/auth/session") {
      await route.fulfill({ json: { authenticated: true, csrf_token: "csrf-fixture" } });
    } else if (path === "/api/projects" && request.method() === "GET") {
      await route.fulfill({ json: created ? [...projects, createdProject] : projects });
    } else if (path === "/api/projects" && request.method() === "POST") {
      created = true;
      await route.fulfill({ status: 201, json: createdProject });
    } else if (path.endsWith("/references")) {
      await route.fulfill({ json: [] });
    } else {
      await route.abort();
    }
  });

  await page.goto("/");
  await page.getByLabel("Project name").fill(createdProject.name);
  await page.getByRole("button", { name: "Create Project" }).click();
  await expect(page.getByRole("heading", { name: createdProject.name, exact: true })).toBeVisible();
  expect(await page.evaluate((key) => sessionStorage.getItem(key), selectionKey)).toBe(createdProject.project_id);

  await page.reload();
  await expect(page.getByRole("heading", { name: createdProject.name, exact: true })).toBeVisible();
});

test("falls back to the first Project when the stored Project ID is invalid", async ({ page }) => {
  await page.addInitScript(({ key }) => sessionStorage.setItem(key, "deleted-project"), { key: selectionKey });
  await page.route("**/api/**", async (route) => {
    const path = new URL(route.request().url()).pathname;
    if (path === "/api/auth/session") {
      await route.fulfill({ json: { authenticated: true, csrf_token: "csrf-fixture" } });
    } else if (path === "/api/projects") {
      await route.fulfill({ json: projects });
    } else if (path.endsWith("/references")) {
      await route.fulfill({ json: [] });
    } else {
      await route.abort();
    }
  });

  await page.goto("/");
  await expect(page.getByRole("heading", { name: "Project A", exact: true })).toBeVisible();
  expect(await page.evaluate((key) => sessionStorage.getItem(key), selectionKey)).toBe("project-a");
});

test("loads the first Project when session storage is unavailable", async ({ page }) => {
  await page.addInitScript(() => {
    Object.defineProperty(window, "sessionStorage", {
      configurable: true,
      get() { throw new DOMException("Storage is unavailable", "SecurityError"); },
    });
  });
  await page.route("**/api/**", async (route) => {
    const path = new URL(route.request().url()).pathname;
    if (path === "/api/auth/session") {
      await route.fulfill({ json: { authenticated: true, csrf_token: "csrf-fixture" } });
    } else if (path === "/api/projects") {
      await route.fulfill({ json: projects });
    } else if (path.endsWith("/references")) {
      await route.fulfill({ json: [] });
    } else {
      await route.abort();
    }
  });

  await page.goto("/");
  await expect(page.getByRole("heading", { name: "Project A", exact: true })).toBeVisible();
});
