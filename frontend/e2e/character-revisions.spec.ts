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
  width: 40,
  height: 30,
  file_size: 140,
  sha256: "a".repeat(64),
  created_at: "2026-01-01T00:00:00Z",
};

const character = {
  character_id: "character-eevee",
  name: "Eevee",
  created_at: "2026-01-02T00:00:00Z",
  current_revision_id: "revision-2",
};

const preprocessing = {
  crop: { x: 0, y: 0, width: 1, height: 1 },
  rotation_degrees: 0,
  flip_horizontal: false,
};

const revision1 = {
  revision_id: "revision-1",
  character_id: character.character_id,
  revision_number: 1,
  predecessor_revision_id: null,
  creation_project_id: "project-origin",
  created_at: "2026-01-02T00:00:00Z",
  attributes: [{ key: "Type", value: "Normal", locked: true }],
  references: [{
    artifact_id: "old-reference",
    label: "original portrait",
    preprocessing,
    publication_project_id: "project-origin",
    artifact_digest: "b".repeat(64),
  }],
  snapshot_digest: "c".repeat(64),
};

const revision2 = {
  ...revision1,
  revision_id: "revision-2",
  revision_number: 2,
  predecessor_revision_id: "revision-1",
  created_at: "2026-01-03T00:00:00Z",
  attributes: [{ key: "Type", value: "Normal", locked: true }],
  references: [{
    artifact_id: "current-reference",
    label: "current pose",
    preprocessing,
    publication_project_id: project.project_id,
    artifact_digest: "d".repeat(64),
  }],
  snapshot_digest: "e".repeat(64),
};

test("links a discovered character, previews an old revision, and saves a new ordered snapshot", async ({ page }) => {
  let linked = false;
  let currentCharacter = { ...character };
  let revisions = [revision2, revision1];
  const details = new Map<string, Record<string, unknown>>([
    [revision1.revision_id, revision1],
    [revision2.revision_id, revision2],
  ]);
  let revisionDetailReads = 0;
  const revisionPosts: { key: string; body: Record<string, unknown> }[] = [];
  const sharedMetadata = { ...character };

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
    } else if (path === `/api/projects/${project.project_id}/scenes` && request.method() === "GET") {
      await route.fulfill({ json: [] });
    } else if (path === `/api/projects/${project.project_id}/references`) {
      await route.fulfill({ json: [activeReference] });
    } else if (path === "/api/characters" && request.method() === "GET") {
      await route.fulfill({ json: [sharedMetadata] });
    } else if (path === `/api/projects/${project.project_id}/characters` && request.method() === "GET") {
      await route.fulfill({ json: linked ? [currentCharacter] : [] });
    } else if (path.endsWith("/association") && request.method() === "POST") {
      linked = true;
      await route.fulfill({ status: 200, json: { character: currentCharacter } });
    } else if (path === `/api/projects/${project.project_id}/characters/${character.character_id}/revisions` && request.method() === "POST") {
      revisionPosts.push({
        key: request.headers()["idempotency-key"],
        body: request.postDataJSON() as Record<string, unknown>,
      });
      const submitted = {
        ...revision2,
        revision_id: "revision-3",
        revision_number: 3,
        predecessor_revision_id: "revision-2",
        attributes: (request.postDataJSON() as { attributes: typeof revision2.attributes }).attributes,
        references: (request.postDataJSON() as { references: typeof revision2.references }).references,
        created_at: "2026-01-04T00:00:00Z",
      };
      details.set(submitted.revision_id, submitted);
      currentCharacter = { ...currentCharacter, current_revision_id: submitted.revision_id };
      revisions = [submitted, ...revisions];
      await route.fulfill({ status: 201, json: { character: currentCharacter, revision: submitted } });
    } else if (path === `/api/projects/${project.project_id}/characters/${character.character_id}`) {
      await route.fulfill({ json: currentCharacter });
    } else if (path === `/api/projects/${project.project_id}/characters/${character.character_id}/revisions`) {
    await route.fulfill({ json: revisions });
  } else if (/\/revisions\/[^/]+$/.test(path)) {
    revisionDetailReads++;
      const revisionId = path.split("/").at(-1) ?? "";
      const detail = details.get(revisionId);
      if (detail) await route.fulfill({ json: detail });
      else await route.fulfill({ status: 404, json: { detail: "revision not found" } });
    } else if (path.endsWith("/image")) {
      await route.fulfill({ status: 204 });
    } else {
      await route.abort();
    }
  });

  await page.goto("/");
  await page.getByRole("button", { name: "Discover characters" }).click();
  await expect(page.getByRole("button", { name: "Link Eevee" })).toBeVisible();
  await page.getByRole("button", { name: "Link Eevee" }).click();
  await expect(page.getByRole("button", { name: /Eevee/ })).toBeVisible();

  await page.getByRole("button", { name: /Eevee/ }).click();
  const history = page.getByLabel("Revision history");
  await expect(history).toHaveValue("revision-2");
  await history.selectOption("revision-1");
  await expect(page.locator(".character-revision-preview")).toContainText("original portrait");
  await expect(page.locator(".character-revision-preview img")).toHaveAttribute(
    "src",
    /\/api\/projects\/project-a\/characters\/character-eevee\/revisions\/revision-1\/references\/old-reference\/image$/,
  );
  await expect(page.getByRole("button", { name: "Save new revision" })).toHaveCount(0);

  await history.selectOption("revision-2");
  await page.getByLabel("Attribute value 1").fill("Evolves by friendship");
  const characterPanel = page.getByRole("region", { name: "Eevee" });
  await expect(characterPanel.getByLabel("Use reference old-reference")).toBeVisible();
  await characterPanel.getByLabel("Use reference active-reference").check();
  await characterPanel.getByLabel("Label for active-reference").fill("alternate pose");
  await characterPanel.getByLabel("Crop x for active-reference").fill("0.25");
  await characterPanel.getByLabel("Crop width for active-reference").fill("0.75");
  await characterPanel.getByLabel("Rotation for active-reference").selectOption("180");
  await characterPanel.getByLabel("Flip horizontally for active-reference").check();
  await characterPanel.getByRole("button", { name: "Move active-reference up" }).click();
  await characterPanel.getByRole("button", { name: "Save new revision" }).click();

  await expect(history).toHaveValue("revision-3");
  expect(revisionPosts).toHaveLength(1);
  expect(revisionPosts[0].key).toBeTruthy();
  expect(revisionPosts[0].body).toEqual({
    expected_current_revision_id: "revision-2",
    attributes: [{ key: "Type", value: "Evolves by friendship", locked: true }],
    references: [
      {
        artifact_id: "active-reference",
        label: "alternate pose",
          role: "reference",
        preprocessing: {
      crop: { x: 0.25, y: 0, width: 0.75, height: 1 },
          rotation_degrees: 180,
          flip_horizontal: true,
        },
      },
      {
        artifact_id: "current-reference",
        label: "current pose",
          role: "reference",
        preprocessing,
      },
    ],
  });
  expect(revisionDetailReads).toBe(0);
});

test("reloads a stale head without merging the rejected draft", async ({ page }) => {
  const staleRevision = {
    ...revision2,
    revision_id: "revision-stale",
    revision_number: 2,
  };
  const latestRevision = {
    ...revision2,
    revision_id: "revision-latest",
    revision_number: 3,
    predecessor_revision_id: staleRevision.revision_id,
    attributes: [{ key: "Type", value: "Latest server value", locked: true }],
  };
  let currentCharacter = { ...character, current_revision_id: staleRevision.revision_id };
  let postCount = 0;
  const details = new Map<string, Record<string, unknown>>([
    [staleRevision.revision_id, staleRevision],
    [latestRevision.revision_id, latestRevision],
  ]);
  let currentRevisions = [staleRevision];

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
    } else if (path === `/api/projects/${project.project_id}/scenes` && request.method() === "GET") {
      await route.fulfill({ json: [] });
    } else if (path === `/api/projects/${project.project_id}/references`) {
      await route.fulfill({ json: [activeReference] });
    } else if (path === `/api/projects/${project.project_id}/characters` && request.method() === "GET") {
      await route.fulfill({ json: [currentCharacter] });
    } else if (path === `/api/projects/${project.project_id}/characters/${character.character_id}/revisions` && request.method() === "POST") {
      postCount++;
      currentCharacter = { ...currentCharacter, current_revision_id: latestRevision.revision_id };
      currentRevisions = [latestRevision, staleRevision];
      await route.fulfill({ status: 409, json: { detail: "The character revision is stale because the current head changed." } });
    } else if (path === `/api/projects/${project.project_id}/characters/${character.character_id}`) {
      await route.fulfill({ json: currentCharacter });
    } else if (path === `/api/projects/${project.project_id}/characters/${character.character_id}/revisions`) {
      await route.fulfill({ json: currentRevisions });
    } else if (path.includes(`/characters/${character.character_id}/revisions/`)) {
      const revisionId = path.split("/").at(-1) ?? "";
      const detail = details.get(revisionId);
      if (detail) await route.fulfill({ json: detail });
      else await route.fulfill({ status: 404, json: { detail: "revision not found" } });
    } else if (path.endsWith("/image")) {
      await route.fulfill({ status: 204 });
    } else {
      await route.abort();
    }
  });

  await page.goto("/");
  await page.getByRole("button", { name: /Eevee/ }).click();
  await page.getByLabel("Attribute value 1").fill("Rejected local draft");
  await page.getByRole("button", { name: "Save new revision" }).click();

  await expect(page.getByLabel("Revision history")).toHaveValue("revision-latest");
  await expect(page.getByLabel("Attribute value 1")).toHaveValue("Latest server value");
  await expect(page.getByRole("alert")).toContainText("latest revision is loaded for review");
  expect(postCount).toBe(1);
  expect(await page.evaluate(() => Object.keys(localStorage).filter((key) => key.includes("character-operation")))).toEqual([]);
});
