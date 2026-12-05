import { expect, test } from "@playwright/test";

const projects = [
  { project_id: "project-a", name: "Project A", created_at: "2026-01-01T00:00:00Z" },
  { project_id: "project-b", name: "Project B", created_at: "2026-01-02T00:00:00Z" },
];

const characterA = {
  character_id: "character-a",
  name: "Alpha",
  created_at: "2026-01-01T00:00:00Z",
  current_revision_id: "revision-a",
};

const characterB = {
  character_id: "character-b",
  name: "Beta",
  created_at: "2026-01-02T00:00:00Z",
  current_revision_id: "revision-b",
};

test("ignores a character detail response after switching Projects", async ({ page }) => {
  let releaseCharacterA!: () => void;
  let notifyCharacterAStarted!: () => void;
  const heldCharacterA = new Promise<void>((resolve) => { releaseCharacterA = resolve; });
  const characterAStarted = new Promise<void>((resolve) => { notifyCharacterAStarted = resolve; });

  await page.route("**/api/**", async (route) => {
    const request = route.request();
    const path = new URL(request.url()).pathname;
    if (path === "/api/auth/session") {
      await route.fulfill({ json: { authenticated: true, csrf_token: "csrf-fixture" } });
    } else if (path === "/api/projects" && request.method() === "GET") {
      await route.fulfill({ json: projects });
    } else if (path.endsWith("/references")) {
      await route.fulfill({ json: [] });
    } else if (path === "/api/projects/project-a/characters" && request.method() === "GET") {
      await route.fulfill({ json: [characterA] });
    } else if (path === "/api/projects/project-b/characters" && request.method() === "GET") {
      await route.fulfill({ json: [characterB] });
    } else if (path === "/api/projects/project-a/characters/character-a") {
      notifyCharacterAStarted();
      await heldCharacterA;
      await route.fulfill({ json: characterA });
    } else if (path === "/api/projects/project-a/characters/character-a/revisions") {
      await route.fulfill({ json: [{
        revision_id: "revision-a",
        character_id: characterA.character_id,
        revision_number: 1,
        predecessor_revision_id: null,
        created_at: characterA.created_at,
      }] });
    } else if (path.endsWith("/image")) {
      await route.fulfill({ status: 204 });
    } else {
      await route.abort();
    }
  });

  await page.goto("/");
  await expect(page.getByRole("button", { name: /Alpha/ })).toBeVisible();
  await page.getByRole("button", { name: /Alpha/ }).click();
  await characterAStarted;
  await page.getByRole("button", { name: "Project B" }).click();
  await expect(page.getByRole("heading", { name: "Project B", exact: true })).toBeVisible();
  await expect(page.getByRole("button", { name: /Beta/ })).toBeVisible();

  const lateResponse = page.waitForResponse((response) => response.url().includes("/project-a/characters/character-a"));
  releaseCharacterA();
  await lateResponse;
  await expect(page.getByRole("heading", { name: "Alpha", exact: true })).toHaveCount(0);
  await expect(page.getByRole("button", { name: /Beta/ })).toBeVisible();
});

test("keeps receipt recovery scoped to the Project that started the save", async ({ page }) => {
  let releaseReceiptA!: () => void;
  let notifyReceiptAStarted!: () => void;
  const heldReceiptA = new Promise<void>((resolve) => { releaseReceiptA = resolve; });
  const receiptAStarted = new Promise<void>((resolve) => { notifyReceiptAStarted = resolve; });
  const markerA = {
    project_id: "project-a",
    operation_key: "operation-a",
    kind: "create",
    character_id: null,
    expected_current_revision_id: null,
    created_at: "2026-01-01T00:00:00Z",
  };
  const markerB = { ...markerA, project_id: "project-b", operation_key: "operation-b" };
  await page.addInitScript(({ markerA: storedA, markerB: storedB }) => {
    localStorage.setItem("media-generation.character-operation.project-a", JSON.stringify(storedA));
    localStorage.setItem("media-generation.character-operation.project-b", JSON.stringify(storedB));
  }, { markerA, markerB });

  await page.route("**/api/**", async (route) => {
    const request = route.request();
    const path = new URL(request.url()).pathname;
    if (path === "/api/auth/session") {
      await route.fulfill({ json: { authenticated: true, csrf_token: "csrf-fixture" } });
    } else if (path === "/api/projects" && request.method() === "GET") {
      await route.fulfill({ json: projects });
    } else if (path.endsWith("/references")) {
      await route.fulfill({ json: [] });
    } else if (path.endsWith("/characters")) {
      await route.fulfill({ json: [] });
    } else if (path.endsWith("/character-operations/operation-a")) {
      notifyReceiptAStarted();
      await heldReceiptA;
      await route.fulfill({ json: { character_id: "character-created-in-a", revision_id: "revision-a" } });
    } else if (path.endsWith("/character-operations/operation-b")) {
      await route.fulfill({ status: 404, json: { detail: "No operation receipt is visible" } });
    } else if (path.endsWith("/image")) {
      await route.fulfill({ status: 204 });
    } else {
      await route.abort();
    }
  });

  await page.goto("/");
  await receiptAStarted;
  await page.getByRole("button", { name: "Project B" }).click();
  await expect(page.locator(".character-operation-status")).toContainText("same key");
  const lateReceipt = page.waitForResponse((response) => response.url().endsWith("/character-operations/operation-a"));
  releaseReceiptA();
  await lateReceipt;

  await expect(page.getByRole("heading", { name: "Project B", exact: true })).toBeVisible();
  await expect(page.locator(".character-operation-status")).toContainText("same key");
  const markerAfterSwitch = await page.evaluate(() => JSON.parse(
    localStorage.getItem("media-generation.character-operation.project-b") ?? "null",
  ));
  expect(markerAfterSwitch).toEqual(markerB);
});
