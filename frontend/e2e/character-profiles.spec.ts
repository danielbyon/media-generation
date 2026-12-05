import { expect, test } from "@playwright/test";

const project = {
  project_id: "project-a",
  name: "Project A",
  created_at: "2026-01-01T00:00:00Z",
};

const activeReference = {
  artifact_id: "active-reference",
  media_type: "image",
  format: "PNG",
  width: 32,
  height: 24,
  file_size: 128,
  sha256: "a".repeat(64),
  created_at: "2026-01-01T00:00:00Z",
};

test("retries a character snapshot with the same key and head after an absent receipt", async ({ page }) => {
  const requests: { key: string; body: Record<string, unknown> }[] = [];
  let receiptChecks = 0;
  let created = false;
  const character = {
    character_id: "character-misty",
    name: "Misty",
    created_at: "2026-01-02T00:00:00Z",
    current_revision_id: "revision-misty-1",
  };
  const revision = {
    revision_id: "revision-misty-1",
    character_id: character.character_id,
    revision_number: 1,
    predecessor_revision_id: null,
    creation_project_id: project.project_id,
    created_at: "2026-01-02T00:00:00Z",
    attributes: [{ key: "Element", value: "Water", locked: true }],
    references: [{
      artifact_id: activeReference.artifact_id,
      label: "portrait",
    role: "source",
      preprocessing: {
        crop: { x: 0.1, y: 0, width: 0.7, height: 1 },
        rotation_degrees: 90,
        flip_horizontal: true,
      },
      publication_project_id: project.project_id,
      artifact_digest: activeReference.sha256,
    }],
    snapshot_digest: "b".repeat(64),
    operation_key: "operation-misty",
    operation_kind: "create",
    mutation_request_digest: "c".repeat(64),
  };

  await page.route("**/api/**", async (route) => {
    const request = route.request();
    const path = new URL(request.url()).pathname;
    if (path === "/api/auth/session") {
      await route.fulfill({ json: { authenticated: true, csrf_token: "csrf-fixture" } });
    } else if (path === "/api/projects" && request.method() === "GET") {
      await route.fulfill({ json: [project] });
    } else if (path === `/api/projects/${project.project_id}/references`) {
      await route.fulfill({ json: [activeReference] });
    } else if (path === `/api/projects/${project.project_id}/characters` && request.method() === "GET") {
      await route.fulfill({ json: created ? [character] : [] });
    } else if (path.includes("/character-operations/")) {
      receiptChecks++;
      await route.fulfill({ status: 404, json: { detail: "No character operation receipt is visible" } });
    } else if (path === `/api/projects/${project.project_id}/characters` && request.method() === "POST") {
      requests.push({
        key: request.headers()["idempotency-key"],
        body: request.postDataJSON() as Record<string, unknown>,
      });
      if (requests.length === 1) {
        await route.abort("failed");
      } else {
        created = true;
        await route.fulfill({ status: 201, json: { character, revision } });
      }
    } else if (path.endsWith("/image")) {
      await route.fulfill({ status: 204 });
    } else if (path === `/api/projects/${project.project_id}/characters/${character.character_id}`) {
      await route.fulfill({ json: character });
    } else if (path === `/api/projects/${project.project_id}/characters/${character.character_id}/revisions`) {
      await route.fulfill({ json: [revision] });
    } else if (path.endsWith(`/revisions/${revision.revision_id}`)) {
      await route.fulfill({ json: revision });
    } else {
      await route.abort();
    }
  });

  await page.goto("/");
  await expect(page.getByRole("heading", { name: "Character profiles" })).toBeVisible();
  await page.getByLabel("Character name").fill("Misty");
  await page.getByRole("button", { name: "Add attribute" }).click();
  await page.getByLabel("Attribute key 1").fill("Element");
  await page.getByLabel("Attribute value 1").fill("Water");
  await page.getByLabel("Use reference active-reference").check();
  await page.getByLabel("Label for active-reference").fill("portrait");
await page.getByLabel("Role for active-reference").selectOption("source");
  await page.getByLabel("Crop x for active-reference").fill("0.1");
  await page.getByLabel("Crop width for active-reference").fill("0.7");
  await page.getByLabel("Rotation for active-reference").selectOption("90");
  await page.getByLabel("Flip horizontally for active-reference").check();
  await page.getByRole("button", { name: "Create character" }).click();

  await expect(page.getByText(/receipt is not visible yet/i)).toBeVisible();
  expect(requests).toHaveLength(1);
  const firstKey = requests[0].key;
  expect(firstKey).toBeTruthy();
  expect(requests[0].body).toEqual({
    name: "Misty",
    attributes: [{ key: "Element", value: "Water", locked: true }],
    references: [{
      artifact_id: activeReference.artifact_id,
      label: "portrait",
    role: "source",
      preprocessing: {
        crop: { x: 0.1, y: 0, width: 0.7, height: 1 },
        rotation_degrees: 90,
        flip_horizontal: true,
      },
    }],
  });

  const markerBeforeReload = await page.evaluate(() => {
    const keys = Object.keys(localStorage).filter((key) => key.includes("character-operation"));
    return keys.length === 1 ? JSON.parse(localStorage.getItem(keys[0]) ?? "null") : null;
  });
  expect(markerBeforeReload).toMatchObject({
    project_id: project.project_id,
    operation_key: firstKey,
    kind: "create",
    character_id: null,
    expected_current_revision_id: null,
  });
  expect(markerBeforeReload.created_at).toEqual(expect.any(String));
  expect(JSON.stringify(markerBeforeReload)).not.toMatch(/Misty|Element|Water|active-reference|portrait/);

  await page.reload();
  await expect(page.getByText(/receipt is not visible yet/i)).toBeVisible();
  expect(receiptChecks).toBeLessThanOrEqual(6);
  await page.getByLabel("Character name").fill("Misty");
  await page.getByRole("button", { name: "Add attribute" }).click();
  await page.getByLabel("Attribute key 1").fill("Element");
  await page.getByLabel("Attribute value 1").fill("Water");
  await page.getByLabel("Use reference active-reference").check();
  await page.getByLabel("Label for active-reference").fill("portrait");
await page.getByLabel("Role for active-reference").selectOption("source");
  await page.getByLabel("Crop x for active-reference").fill("0.1");
  await page.getByLabel("Crop width for active-reference").fill("0.7");
  await page.getByLabel("Rotation for active-reference").selectOption("90");
  await page.getByLabel("Flip horizontally for active-reference").check();
  await page.getByRole("button", { name: "Retry character save" }).click();

  await expect(page.getByRole("heading", { name: "Misty" })).toBeVisible();
await expect(
  page.getByRole("region", { name: "Misty" }).getByLabel("Role for active-reference"),
).toHaveValue("source");
  expect(requests).toHaveLength(2);
  expect(requests[1].key).toBe(firstKey);
  expect(requests[1].body).toEqual(requests[0].body);
  expect(await page.evaluate(() => Object.keys(localStorage).filter((key) => key.includes("character-operation")))).toEqual([]);
});
