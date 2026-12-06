import { expect, test } from "@playwright/test";
import type { Page } from "@playwright/test";

const project = {
  project_id: "project-a",
  name: "Project A",
  created_at: "2026-01-01T00:00:00Z",
};

const character = {
  character_id: "character-eevee",
  name: "Eevee",
  created_at: "2026-01-02T00:00:00Z",
  current_revision_id: "character-rev-1",
};

const characterRevision = {
  revision_id: "character-rev-1",
  character_id: character.character_id,
  revision_number: 1,
  predecessor_revision_id: null,
  creation_project_id: project.project_id,
  created_at: "2026-01-02T00:00:00Z",
  attributes: [{ key: "species", value: "fox", locked: true }],
  references: [],
  snapshot_digest: "a".repeat(64),
};

type MockStudio = {
  requests: { key: string; body: string }[];
  operationLookups: number;
  sceneSaves: number;
  setDurableReceipt: (receipt: Record<string, unknown> | null) => void;
};

async function mockStudio(
  page: Page,
  options: {
    withScene?: boolean;
    withSecondScene?: boolean;
    admitOnFirstPost?: boolean;
    rejectSceneReadAfterSave?: boolean;
    rejectFirstGenerationStatus?: number;
  } = {},
): Promise<MockStudio> {
  let sceneEnvelopes: Record<string, any>[] = options.withScene
    ? [makeSceneEnvelope({ activity: "walking" })]
    : [];
  if (options.withSecondScene) {
    sceneEnvelopes = [
      ...sceneEnvelopes,
      makeSceneEnvelope({ activity: "sleeping" }, "scene-b", "scene-rev-b"),
    ];
  }
  const generationHistory = new Map<string, Record<string, unknown>[]>();
  let durableReceipt: Record<string, unknown> | null = null;
  let operationLookups = 0;
  let sceneSaves = 0;
  const requests: { key: string; body: string }[] = [];

  await page.route("**/api/**", async (route) => {
    const request = route.request();
    const path = new URL(request.url()).pathname;
    if (path === "/api/auth/session") {
      await route.fulfill({ json: { authenticated: true, csrf_token: "csrf-fixture" } });
    } else if (path === "/api/projects" && request.method() === "GET") {
      await route.fulfill({ json: [project] });
    } else if (path === `/api/projects/${project.project_id}`) {
      await route.fulfill({ json: project });
    } else if (path === `/api/projects/${project.project_id}/references`) {
      await route.fulfill({ json: [] });
    } else if (path === "/api/characters") {
      await route.fulfill({ json: [character] });
    } else if (path === `/api/projects/${project.project_id}/characters`) {
      await route.fulfill({ json: [character] });
    } else if (path === `/api/projects/${project.project_id}/characters/${character.character_id}`) {
      await route.fulfill({ json: { character, current_revision: characterRevision } });
    } else if (path === `/api/projects/${project.project_id}/characters/${character.character_id}/revisions`) {
      await route.fulfill({ json: [characterRevision] });
    } else if (path === `/api/projects/${project.project_id}/scenes` && request.method() === "GET") {
      await route.fulfill({ json: sceneEnvelopes });
    } else if (path === `/api/projects/${project.project_id}/scenes` && request.method() === "POST") {
      const body = request.postDataJSON() as Record<string, unknown>;
      const saved = makeSceneEnvelope(body);
      sceneEnvelopes = [...sceneEnvelopes, saved];
      sceneSaves++;
      await route.fulfill({ status: 201, json: saved });
    } else if (path.startsWith(`/api/projects/${project.project_id}/scenes/`)) {
      const sceneId = path.split("/")[5];
      const envelope = sceneEnvelopes.find((item) => item.scene.scene_id === sceneId);
      if (path.endsWith("/revisions")) {
        await route.fulfill({ json: envelope ? [envelope.revision] : [] });
      } else if (path.endsWith("/generations") && request.method() === "GET") {
        await route.fulfill({ json: generationHistory.get(sceneId) ?? [] });
      } else if (path.endsWith("/generations") && request.method() === "POST") {
        const body = request.postData() ?? "";
        requests.push({ key: request.headers()["idempotency-key"], body });
        const receipt = makeReceipt(JSON.parse(body) as Record<string, unknown>, sceneId);
        if (requests.length === 1 && options.rejectFirstGenerationStatus) {
          await route.fulfill({
            status: options.rejectFirstGenerationStatus,
            json: { detail: "The operation key conflicts with stored content" },
          });
        } else if (requests.length === 1 && !options.admitOnFirstPost) {
          await route.abort("failed");
        } else if (requests.length === 1) {
          durableReceipt = receipt;
          generationHistory.set(sceneId, [receipt]);
          await route.abort("failed");
        } else {
          durableReceipt = receipt;
          generationHistory.set(sceneId, [receipt]);
          await route.fulfill({ status: 200, json: receipt });
        }
      } else if (request.method() === "GET") {
        if (!envelope) {
          await route.fulfill({ status: 404, json: { detail: "Scene not found" } });
        } else if (options.rejectSceneReadAfterSave && sceneSaves > 0) {
          await route.fulfill({ status: 503, json: { detail: "Scene detail unavailable" } });
        } else {
          await route.fulfill({ json: envelope });
        }
      } else {
        await route.abort();
      }
    } else if (path.startsWith(`/api/projects/${project.project_id}/generation-operations/`)) {
      operationLookups++;
      const receiptVisible = durableReceipt &&
        (!options.admitOnFirstPost || operationLookups > 1);
      await route.fulfill({ json: receiptVisible ? durableReceipt : { status: "absent" } });
    } else if (path.endsWith("/image")) {
      await route.fulfill({ status: 204 });
    } else {
      await route.abort();
    }
  });

  return {
    requests,
    get operationLookups() { return operationLookups; },
    get sceneSaves() { return sceneSaves; },
    setDurableReceipt(receipt) { durableReceipt = receipt; },
  };
}

function makeSceneEnvelope(
  fields: Record<string, unknown>,
  sceneId = "scene-a",
  revisionId = "scene-rev-1",
) {
  const revision = {
    revision_id: revisionId,
    scene_id: sceneId,
    project_id: project.project_id,
    revision_number: 1,
    predecessor_revision_id: null,
    character_binding: {
      project_id: project.project_id,
      character_id: character.character_id,
      revision_id: characterRevision.revision_id,
      revision_digest: characterRevision.snapshot_digest,
    },
    created_at: "2026-01-03T00:00:00Z",
    activity: typeof fields.activity === "string" ? fields.activity : null,
    location: typeof fields.location === "string" ? fields.location : null,
    camera: typeof fields.camera === "string" ? fields.camera : null,
    lighting: typeof fields.lighting === "string" ? fields.lighting : null,
    mood: typeof fields.mood === "string" ? fields.mood : null,
    snapshot_digest: "b".repeat(64),
  };
  return {
    scene: {
      scene_id: sceneId,
      project_id: project.project_id,
      created_at: "2026-01-03T00:00:00Z",
      current_revision_id: revision.revision_id,
    },
    revision,
    compiled_prompt: revision.activity ? `Character: species — fox\nActivity: ${revision.activity}` : "Character: species — fox",
  };
}

function makeReceipt(payload: Record<string, unknown>, sceneId = "scene-a") {
  const promptOverride = typeof payload.prompt_override === "string" ? payload.prompt_override : null;
  const compiledPrompt = "Character: species — fox\nActivity: walking";
  return {
    durable_admission: true,
    project_id: project.project_id,
    scene_id: sceneId,
    scene_revision_id: payload.scene_revision_id,
    request_id: "request-a",
    job_id: "job-a",
    status: "succeeded",
    output_slot_id: "slot-a",
    artifact_id: "artifact-a",
    compiled_prompt: compiledPrompt,
    prompt_override: promptOverride,
    effective_prompt: promptOverride ?? compiledPrompt,
    seed: payload.seed,
    width: payload.width,
    height: payload.height,
  };
}

function seedOperation(
  page: Page,
  sceneId: string,
  revisionId: string,
  operationKey: string,
  promptOverride: string,
): Promise<void> {
  const marker = {
    project_id: project.project_id,
    scene_id: sceneId,
    scene_revision_id: revisionId,
    operation_key: operationKey,
    created_at: "2026-01-04T00:00:00Z",
  };
  const body = JSON.stringify({
    scene_revision_id: revisionId,
    prompt_override: promptOverride,
    seed: null,
    width: 64,
    height: 64,
  });
  return page.addInitScript(({ savedMarker, savedBody }) => {
    localStorage.setItem(
      `media-generation.scene-generation-operation.${savedMarker.project_id}.${savedMarker.operation_key}`,
      JSON.stringify(savedMarker),
    );
    sessionStorage.setItem(
      `media-generation.scene-generation-payload.${savedMarker.project_id}.${savedMarker.operation_key}`,
      JSON.stringify({ ...savedMarker, body: savedBody }),
    );
  }, { savedMarker: marker, savedBody: body });
}

test("recovers the operation belonging to each browser tab", async ({ page }) => {
  const secondPage = await page.context().newPage();
  const firstStudio = await mockStudio(page, { withScene: true });
  const secondStudio = await mockStudio(secondPage, { withScene: true });
  await seedOperation(page, "scene-a", "scene-rev-1", "tab-a-01", "first tab prompt");
  await seedOperation(secondPage, "scene-a", "scene-rev-1", "tab-b-02", "second tab prompt");

  await page.goto("/");
  await secondPage.goto("/");

  const firstScenes = page.getByRole("region", { name: "Scenes" });
  const secondScenes = secondPage.getByRole("region", { name: "Scenes" });
  await expect(firstScenes.getByText(/Operation tab-a-01/)).toBeVisible();
  await expect(secondScenes.getByText(/Operation tab-b-02/)).toBeVisible();
  await expect(firstScenes.getByRole("button", { name: "Replay exact request" })).toBeVisible();
  await expect(secondScenes.getByRole("button", { name: "Replay exact request" })).toBeVisible();
  expect(firstStudio.requests).toHaveLength(0);
  expect(secondStudio.requests).toHaveLength(0);
  expect(await page.evaluate(() => Object.keys(localStorage).filter((key) => key.includes("scene-generation-operation")))).toHaveLength(2);
});

test("uses the receipt Scene when recovery clears the operation marker", async ({ page }) => {
  const studio = await mockStudio(page, { withScene: true, withSecondScene: true });
  await seedOperation(page, "scene-b", "scene-rev-b", "scene-b-receipt", "saved scene prompt");
  studio.setDurableReceipt(makeReceipt({
    scene_revision_id: "scene-rev-b",
    prompt_override: "saved scene prompt",
    seed: null,
    width: 64,
    height: 64,
  }, "scene-b"));

  await page.goto("/");

  const scenes = page.getByRole("region", { name: "Scenes" });
  await expect(scenes.getByText(/durably recorded with status/i)).toBeVisible();
  await expect(
    page.getByRole("complementary", { name: "Saved Scenes" }).getByLabel("Saved Scenes"),
  ).toHaveValue("scene-b");
});

test("continues Save & Generate from the persisted revision and replays without saving again", async ({ page }) => {
  const studio = await mockStudio(page, { rejectSceneReadAfterSave: true });
  await page.goto("/");
  const scenes = page.getByRole("region", { name: "Scenes" });
  await scenes.getByLabel("Activity").fill("walking");
  await scenes.getByLabel(/Exact prompt override/).fill("retry the saved generation");
  await scenes.getByRole("button", { name: "Save & Generate" }).click();

  await expect(scenes.getByRole("button", { name: "Replay exact request" })).toBeVisible();
  expect(studio.sceneSaves).toBe(1);
  expect(studio.requests).toHaveLength(1);
  const original = studio.requests[0];
  await scenes.getByRole("button", { name: "Replay exact request" }).click();
  await expect(scenes.getByText("Generation history")).toBeVisible();
  expect(studio.sceneSaves).toBe(1);
  expect(studio.requests).toHaveLength(2);
  expect(studio.requests[1]).toEqual(original);
});

test("retains the original request after an operation conflict for explicit replay", async ({ page }) => {
  const studio = await mockStudio(page, { withScene: true, rejectFirstGenerationStatus: 409 });
  await page.goto("/");
  const scenes = page.getByRole("region", { name: "Scenes" });
  await scenes.getByLabel(/Exact prompt override/).fill("the original conflict payload");
  await scenes.getByRole("button", { name: "Generate", exact: true }).click();

  await expect(scenes.getByText(/operation key was rejected because it conflicts/i)).toBeVisible();
  await expect(scenes.getByRole("button", { name: "Replay exact request" })).toHaveCount(0);
  const original = studio.requests[0];
  expect(await page.evaluate(() => Object.keys(localStorage).filter((key) => key.includes("scene-generation-operation")))).toHaveLength(1);
  expect(await page.evaluate(() => Object.keys(sessionStorage).filter((key) => key.includes("scene-generation-payload")))).toHaveLength(1);

  await page.reload();
  const refreshedScenes = page.getByRole("region", { name: "Scenes" });
  await expect(refreshedScenes.getByRole("button", { name: "Replay exact request" })).toBeVisible();
  expect(studio.requests).toHaveLength(1);
  await refreshedScenes.getByRole("button", { name: "Replay exact request" }).click();
  expect(studio.requests).toHaveLength(2);
  expect(studio.requests[1]).toEqual(original);
});

test("replays the exact generation payload and operation key after refresh", async ({ page }) => {
  const studio = await mockStudio(page);
  await page.goto("/");
  const scenes = page.getByRole("region", { name: "Scenes" });
  const override = "  Café 雪\r\nexact second line  ";
  await scenes.getByLabel("Activity").fill("walking");
  const overrideEditor = scenes.getByLabel(/Exact prompt override/);
  await overrideEditor.fill(override);
  const submittedOverride = await overrideEditor.inputValue();
  await expect(scenes.getByRole("button", { name: "Generate", exact: true })).toBeDisabled();
  await scenes.getByRole("button", { name: "Save & Generate" }).click();

  await expect(scenes.getByRole("button", { name: "Replay exact request" })).toBeVisible();
  expect(studio.requests).toHaveLength(1);
  const original = studio.requests[0];
  const originalPayload = JSON.parse(original.body) as Record<string, unknown>;
  expect(originalPayload).toEqual({
    scene_revision_id: "scene-rev-1",
    prompt_override: submittedOverride,
    seed: null,
    width: 64,
    height: 64,
  });
  const storageBeforeRefresh = await page.evaluate(() => ({
    local: Object.entries(localStorage).filter(([key]) => key.includes("scene-generation-operation")),
    session: Object.entries(sessionStorage).filter(([key]) => key.includes("scene-generation-payload")),
  }));
  expect(storageBeforeRefresh.local).toHaveLength(1);
  expect(JSON.stringify(storageBeforeRefresh.local)).not.toContain(submittedOverride.trim());
  expect(storageBeforeRefresh.session).toHaveLength(1);
  expect(JSON.parse(storageBeforeRefresh.session[0][1]).body).toBe(original.body);

  await page.reload();
  const refreshedScenes = page.getByRole("region", { name: "Scenes" });
  await expect(refreshedScenes.getByRole("button", { name: "Replay exact request" })).toBeVisible();
  await expect.poll(() => studio.operationLookups).toBeGreaterThanOrEqual(2);
  await refreshedScenes.getByRole("button", { name: "Replay exact request" }).click();
  await expect(refreshedScenes.getByText("Generation history")).toBeVisible();
  await expect(refreshedScenes.getByText("succeeded", { exact: true })).toBeVisible();
  await expect(refreshedScenes.getByRole("img", { name: /Generated image/ })).toHaveAttribute(
    "src",
    /\/api\/projects\/project-a\/scenes\/scene-a\/artifacts\/artifact-a\/image$/,
  );
  expect(studio.requests).toHaveLength(2);
  expect(studio.requests[1].key).toBe(original.key);
  expect(studio.requests[1].body).toBe(original.body);
  expect(await page.evaluate(() => Object.keys(localStorage).filter((key) => key.includes("scene-generation-operation")))).toEqual([]);
  expect(await page.evaluate(() => Object.keys(sessionStorage).filter((key) => key.includes("scene-generation-payload")))).toEqual([]);
});

test("keeps a reconciliation marker when the temporary payload is lost", async ({ page }) => {
  const studio = await mockStudio(page, { withScene: true });
  await page.goto("/");
  const scenes = page.getByRole("region", { name: "Scenes" });
  await scenes.getByLabel(/Exact prompt override/).fill("private prompt that must not enter localStorage");
  await scenes.getByRole("button", { name: "Generate", exact: true }).click();
  await expect(scenes.getByRole("button", { name: "Replay exact request" })).toBeVisible();
  await page.evaluate(() => sessionStorage.clear());

  await page.reload();
  const refreshedScenes = page.getByRole("region", { name: "Scenes" });
  await expect(refreshedScenes.getByText(/temporary request payload is unavailable/i)).toBeVisible();
  await expect(refreshedScenes.getByRole("button", { name: "Replay exact request" })).toHaveCount(0);
  expect(studio.requests).toHaveLength(1);
  const storage = await page.evaluate(() => ({
    local: Object.entries(localStorage).filter(([key]) => key.includes("scene-generation-operation")),
    session: Object.entries(sessionStorage).filter(([key]) => key.includes("scene-generation-payload")),
  }));
  expect(storage.local).toHaveLength(1);
  expect(JSON.stringify(storage.local)).not.toContain("private prompt");
  expect(storage.session).toHaveLength(0);

  await refreshedScenes.getByRole("button", { name: "Mark reconciled and continue" }).click();
  await expect(refreshedScenes.getByRole("button", { name: "Generate", exact: true })).toBeEnabled();
  expect(studio.requests).toHaveLength(1);
  expect(await page.evaluate(() => Object.keys(localStorage).filter((key) => key.includes("scene-generation-operation")))).toEqual([]);
});

test("uses the durable receipt after refresh instead of submitting again", async ({ page }) => {
  const studio = await mockStudio(page, { withScene: true, admitOnFirstPost: true });
  await page.goto("/");
  const scenes = page.getByRole("region", { name: "Scenes" });
  await scenes.getByLabel(/Exact prompt override/).fill("receipt-first prompt");
  await scenes.getByRole("button", { name: "Generate", exact: true }).click();
  await expect(scenes.getByRole("button", { name: "Replay exact request" })).toBeVisible();
  expect(studio.requests).toHaveLength(1);

  await page.reload();
  const refreshedScenes = page.getByRole("region", { name: "Scenes" });
  await expect(refreshedScenes.getByText(/durably recorded with status/i)).toBeVisible();
  await expect(refreshedScenes.getByRole("button", { name: "Replay exact request" })).toHaveCount(0);
  expect(studio.requests).toHaveLength(1);
  expect(await page.evaluate(() => Object.keys(localStorage).filter((key) => key.includes("scene-generation-operation")))).toEqual([]);
  expect(await page.evaluate(() => Object.keys(sessionStorage).filter((key) => key.includes("scene-generation-payload")))).toEqual([]);
});
