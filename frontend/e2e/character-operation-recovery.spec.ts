import { expect, test } from "@playwright/test";

const project = {
  project_id: "project-recovery",
  name: "Recovery Project",
  created_at: "2026-01-01T00:00:00Z",
};

const character = {
  character_id: "character-recovery",
  name: "Recovery profile",
  created_at: "2026-01-02T00:00:00Z",
  current_revision_id: "revision-original",
};

const revision = {
  revision_id: "revision-original",
  character_id: character.character_id,
  revision_number: 1,
  predecessor_revision_id: null,
  creation_project_id: project.project_id,
  created_at: "2026-01-02T00:00:00Z",
  attributes: [{ key: "Private note", value: "Do not persist this profile content", locked: false }],
  references: [],
  snapshot_digest: "a".repeat(64),
};

test("keeps a revision key and expected head after an absent receipt and reload", async ({ page }) => {
  const posts: { key: string; body: Record<string, unknown> }[] = [];
  let receiptChecks = 0;
  let currentCharacter = { ...character };
  let revisions: Record<string, unknown>[] = [revision];
  let currentRevision = revision;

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
      await route.fulfill({ json: [project] });
    } else if (path === `/api/projects/${project.project_id}/references`) {
      await route.fulfill({ json: [] });
    } else if (path === `/api/projects/${project.project_id}/scenes` && request.method() === "GET") {
      await route.fulfill({ json: [] });
    } else if (path === `/api/projects/${project.project_id}/characters` && request.method() === "GET") {
      await route.fulfill({ json: [currentCharacter] });
    } else if (path.includes("/character-operations/")) {
      receiptChecks++;
    await route.fulfill({ status: 200, json: { status: "pending" } });
    } else if (path === `/api/projects/${project.project_id}/characters/${character.character_id}/revisions` && request.method() === "POST") {
      posts.push({
        key: request.headers()["idempotency-key"],
        body: request.postDataJSON() as Record<string, unknown>,
      });
      if (posts.length === 1) {
        await route.abort("failed");
      } else {
        currentRevision = {
          ...revision,
          revision_id: "revision-2",
          revision_number: 2,
          predecessor_revision_id: revision.revision_id,
          created_at: "2026-01-03T00:00:00Z",
        };
        currentCharacter = { ...currentCharacter, current_revision_id: "revision-2" };
        revisions = [currentRevision, revision];
        await route.fulfill({ status: 201, json: { character: currentCharacter, revision: currentRevision } });
      }
    } else if (path === `/api/projects/${project.project_id}/characters/${character.character_id}`) {
      await route.fulfill({ json: currentCharacter });
    } else if (path === `/api/projects/${project.project_id}/characters/${character.character_id}/revisions`) {
      await route.fulfill({ json: revisions });
    } else if (path.includes(`/characters/${character.character_id}/revisions/`)) {
      const revisionId = path.split("/").at(-1);
      const detail = revisions.find((item) => item.revision_id === revisionId) ?? revision;
      await route.fulfill({ json: detail });
    } else if (path.endsWith("/image")) {
      await route.fulfill({ status: 204 });
    } else {
      await route.abort();
    }
  });

  await page.goto("/");
  await page.getByRole("button", { name: /Recovery profile/ }).click();
  await page.getByRole("button", { name: "Save new revision" }).click();
  await expect(page.locator(".character-operation-status")).toContainText("retry with the same key");
  expect(posts).toHaveLength(1);

  const readMarker = () => page.evaluate(() => {
    const key = Object.keys(localStorage).find((item) => item.includes("character-operation"));
    return key ? JSON.parse(localStorage.getItem(key) ?? "null") : null;
  });
  const marker = await readMarker();
  expect(marker).toMatchObject({
    project_id: project.project_id,
    operation_key: posts[0].key,
    kind: "revise",
    character_id: character.character_id,
    expected_current_revision_id: "revision-original",
  });
  expect(marker.created_at).toEqual(expect.any(String));
  expect(JSON.stringify(marker)).not.toMatch(/Private note|Do not persist|artifact_id|sha256/);

  await page.reload();
  await expect(page.locator(".character-operation-status")).toContainText("retry with the same key");
  await expect(page.getByRole("button", { name: /Recovery profile/ })).toBeVisible();
  expect(receiptChecks).toBeLessThanOrEqual(6);
  expect(await readMarker()).toEqual(marker);
  await page.getByRole("button", { name: "Retry character save" }).click();

  await expect(page.getByLabel("Revision history")).toHaveValue("revision-2");
  expect(posts).toHaveLength(2);
  expect(posts[1].key).toBe(posts[0].key);
  expect(posts[0].body.expected_current_revision_id).toBe("revision-original");
  expect(posts[1].body.expected_current_revision_id).toBe("revision-original");
  expect(posts[1].body).toEqual(posts[0].body);
  expect(await readMarker()).toBeNull();
});

test("does not confirm a save from a conflicting operation receipt", async ({ page }) => {
  let receiptReads = 0;
  const importedReference = {
    artifact_id: `art_${"c".repeat(32)}`,
    media_type: "image/png",
    format: "PNG",
    width: 1,
    height: 1,
    file_size: 68,
    sha256: "b".repeat(64),
    created_at: "2026-01-01T00:00:00Z",
  };
  const previousRevision = {
    ...revision,
    attributes: [{ key: "Private note", value: "Earlier committed value", locked: false }],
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
      await route.fulfill({ json: [project] });
    } else if (path === `/api/projects/${project.project_id}/references`) {
      await route.fulfill({ json: [importedReference] });
    } else if (path === `/api/projects/${project.project_id}/scenes` && request.method() === "GET") {
      await route.fulfill({ json: [] });
    } else if (path === `/api/projects/${project.project_id}/characters` && request.method() === "GET") {
      await route.fulfill({ json: [] });
    } else if (path === `/api/projects/${project.project_id}/characters` && request.method() === "POST") {
      await route.fulfill({
        status: 409,
        json: { detail: "Idempotency key was already used for a different Character command" },
      });
    } else if (path.includes("/character-operations/")) {
      receiptReads++;
      await route.fulfill({ status: 200, json: { status: "committed", revision: previousRevision } });
    } else {
      await route.abort();
    }
  });

  await page.goto("/");
  await page.getByLabel("Character name").fill("New draft");
  await page.getByLabel(`Use reference ${importedReference.artifact_id}`).check();
  await page.getByRole("button", { name: "Create character" }).click();

  await expect(page.getByRole("alert")).toContainText("current changes were not saved");
  await expect(page.getByLabel("Character name")).toHaveValue("New draft");
  expect(receiptReads).toBe(0);
});
