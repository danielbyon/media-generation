import { randomUUID } from "node:crypto";
import { readFileSync } from "node:fs";
import { join } from "node:path";
import { expect, test, type Locator, type Request } from "@playwright/test";

type SceneSaveResponse = {
  scene: { scene_id: string };
  revision: { revision_id: string; parent_scene_id?: string | null };
  preview_digest: string | null;
  effective_scene_snapshot: {
    activity: string | null;
    field_sources: Record<string, string | null>;
    field_states: Record<string, string>;
    contributing_revisions: Array<{ revision_id: string }>;
  } | null;
};

async function saveSceneRevision(page: import("@playwright/test").Page, scenes: Locator): Promise<SceneSaveResponse> {
  const responsePromise = page.waitForResponse((response) => {
    const request = response.request();
    const path = new URL(response.url()).pathname;
    return request.method() === "POST" &&
      /\/api\/projects\/[^/]+\/scenes(?:\/[^/]+\/revisions)?$/.test(path);
  });
  await scenes.getByRole("button", { name: "Save Revision" }).click();
  const response = await responsePromise;
  expect(response.status()).toBe(201);
  return response.json() as Promise<SceneSaveResponse>;
}

async function expectImageDecoded(image: Locator): Promise<void> {
  await image.scrollIntoViewIfNeeded();
  await expect.poll(() => image.evaluate((element) => {
    const decoded = element as HTMLImageElement;
    return decoded.complete && decoded.naturalWidth > 0 && decoded.naturalHeight > 0;
  })).toBe(true);
}

test("installed wheel saves and reopens a Scene generation with its exact prompt", async ({
  page,
  baseURL,
}) => {
  const origin = new URL(baseURL!).origin;
  await page.route("**/*", async (route) => {
    if (new URL(route.request().url()).origin !== origin) {
      await route.abort("blockedbyclient");
      return;
    }
    await route.continue();
  });

  const projectName = `Scene generation ${randomUUID()}`;
  const characterName = `Mira ${randomUUID().slice(0, 8)}`;
  const generationRequests: Request[] = [];
  const imageStatuses: number[] = [];
  page.on("request", (request) => {
    const path = new URL(request.url()).pathname;
    if (request.method() === "POST" && /\/scenes\/[^/]+\/generations$/.test(path)) {
      generationRequests.push(request);
    }
  });
  page.on("response", (response) => {
    const path = new URL(response.url()).pathname;
    if (/\/scenes\/[^/]+\/artifacts\/[^/]+\/image$/.test(path)) {
      imageStatuses.push(response.status());
    }
  });

  await page.goto("/");
  await page.getByLabel("Owner password").fill(process.env.E2E_OWNER_PASSWORD!);
  await page.getByRole("button", { name: "Sign in" }).click();
  await expect(page.getByRole("heading", { name: "Your Projects" })).toBeVisible();

  await page.getByLabel("Project name").fill(projectName);
  await page.getByRole("button", { name: "Create Project" }).click();
  await expect(page.getByRole("heading", { name: projectName })).toBeVisible();

  await page.getByLabel("Character name").fill(characterName);
  await page.getByRole("button", { name: "Add attribute" }).click();
  await page.getByLabel("Attribute key 1").fill("Species");
  await page.getByLabel("Attribute value 1").fill("Fox");
  await page.getByLabel("Choose image").setInputFiles({
    name: "scene-reference.png",
    mimeType: "image/png",
    buffer: readFileSync(join(process.env.E2E_DATA_ROOT!, "reference.png")),
  });
  const upload = async (name: "Upload reference" | "Retry import") => {
    const response = page.waitForResponse((item) =>
      item.request().method() === "POST" &&
      /\/api\/projects\/[^/]+\/reference-imports$/.test(new URL(item.url()).pathname));
    await page.getByRole("button", { name, exact: true }).click();
    return response;
  };
  let imported = await upload("Upload reference");
  if (imported.status() === 503 && imported.headers()["retry-after"] === "1") {
    expect(await imported.json()).toEqual({ detail: "request rejected" });
    const operationId = imported.request().headers()["x-reference-import-id"];
    expect(operationId).toBeTruthy();
    await page.getByRole("button", { name: "Check status", exact: true }).click();
    await expect(page.getByRole("button", { name: "Retry import", exact: true })).toBeEnabled();
    imported = await upload("Retry import");
    expect(imported.request().headers()["x-reference-import-id"]).toBe(operationId);
  }
  expect(imported.status()).toBe(201);
  await expect(page.getByRole("status")).toContainText("Imported scene-reference.png.");
  const referenceChoice = page.locator('input[aria-label^="Use reference "]').first();
  await referenceChoice.check();
  await page.getByRole("button", { name: "Create character" }).click();

  const characterPanel = page.getByRole("region", { name: characterName });
  await expect(characterPanel.getByRole("button", { name: "Save new revision" })).toBeVisible();
  await characterPanel.getByLabel("Attribute value 1").fill("Silver fox");
  await characterPanel.getByLabel("Lock attribute 1").uncheck();
  await characterPanel.getByRole("button", { name: "Save new revision" }).click();
  await expect(characterPanel.getByLabel("Revision history").locator("option")).toHaveCount(2);

  const scenes = page.getByRole("region", { name: "Scenes" });
  const characterSelect = scenes.getByRole("combobox", { name: "Character", exact: true });
  await characterSelect.selectOption({ label: characterName });
  const characterRevisionSelect = scenes.getByLabel("Character revision");
  await expect(characterRevisionSelect.locator("option")).toHaveCount(2);
  await characterRevisionSelect.selectOption({ index: 1 });
  await expect(scenes.getByText("Pinned CharacterRevision 2 attributes")).toBeVisible();
  await expect(scenes.getByRole("list", { name: "Pinned CharacterRevision attributes" }))
    .toContainText("Species: Silver fox · Unlocked");
  await expect(scenes.getByText("Active adapter: Deterministic CPU test adapter")).toBeVisible();
  await expect(
    scenes.getByText("The adapter sends the effective prompt unchanged."),
  ).toBeVisible();

  const parentActivity = "walking beside a river";
  const childActivity = "running along the riverbank";
  await scenes.getByLabel("Activity", { exact: true }).fill(parentActivity);
  const parentEnvelope = await saveSceneRevision(page, scenes);
  const parentSceneId = parentEnvelope.scene.scene_id;
  const parentRevisionId = parentEnvelope.revision.revision_id;

  const savedSceneSelection = page.getByRole("complementary", { name: "Saved Scenes" })
    .getByLabel("Saved Scenes");
  await savedSceneSelection.selectOption("");
  await scenes.getByLabel("Parent Scene").selectOption(parentSceneId);
  let childEnvelope = await saveSceneRevision(page, scenes);
  const childSceneId = childEnvelope.scene.scene_id;
  const effectiveScene = scenes.getByTestId("scene-effective-snapshot");
  await expect(effectiveScene).toContainText(parentActivity);
  await expect(effectiveScene).toContainText(parentRevisionId);

  await scenes.getByLabel("Activity field state").selectOption("replace");
  await scenes.getByLabel("Activity", { exact: true }).fill(childActivity);
  childEnvelope = await saveSceneRevision(page, scenes);
  await expect(effectiveScene).toContainText(childActivity);
  expect(childEnvelope.effective_scene_snapshot?.field_states.activity).toBe("replace");
  expect(childEnvelope.effective_scene_snapshot?.field_sources.activity).toBe(childEnvelope.revision.revision_id);

  await scenes.getByLabel("Activity field state").selectOption("clear");
  childEnvelope = await saveSceneRevision(page, scenes);
  await expect(effectiveScene).toContainText("Cleared");
  expect(childEnvelope.effective_scene_snapshot?.activity).toBeNull();
  expect(childEnvelope.effective_scene_snapshot?.field_states.activity).toBe("clear");

  await scenes.getByLabel("Activity field state").selectOption("inherit");
  childEnvelope = await saveSceneRevision(page, scenes);
  await expect(effectiveScene).toContainText(parentActivity);
  expect(childEnvelope.effective_scene_snapshot?.field_sources.activity).toBe(parentRevisionId);
  expect(childEnvelope.effective_scene_snapshot?.contributing_revisions.map((item) => item.revision_id))
    .toContain(parentRevisionId);
  const generatedChildRevisionId = childEnvelope.revision.revision_id;

  const overrideEditor = scenes.getByLabel(/Exact prompt override/);
  await overrideEditor.fill("  Exact override: Café 雪\nsecond line  ");
  const exactOverride = await overrideEditor.inputValue();
  const generationRequest = page.waitForRequest((request) =>
    request.method() === "POST" &&
    /\/api\/projects\/[^/]+\/scenes\/[^/]+\/generations$/.test(new URL(request.url()).pathname),
  );
  const generatedImage = scenes.getByRole("img", { name: /Generated image from Scene revision/ });
  const generatedImageResponse = page.waitForResponse((response) =>
    /\/api\/projects\/[^/]+\/scenes\/[^/]+\/artifacts\/[^/]+\/image$/.test(
      new URL(response.url()).pathname,
    ),
  );
  await scenes.getByRole("button", { name: "Generate", exact: true }).click();

  const submittedGeneration = await generationRequest;
  expect(submittedGeneration.headers()["idempotency-key"]).toBeTruthy();
  expect(submittedGeneration.postDataJSON()).toEqual({
    scene_revision_id: childEnvelope.revision.revision_id,
    preview_digest: childEnvelope.preview_digest,
    prompt_override: exactOverride,
    seed: null,
    width: 64,
    height: 64,
  });
  await expect(scenes.getByText("1 requests")).toBeVisible();
  await generatedImage.scrollIntoViewIfNeeded();
  const imageResponse = await generatedImageResponse;
  expect(imageResponse.status()).toBe(200);
  await expectImageDecoded(generatedImage);
  expect(generationRequests).toHaveLength(1);
  expect(imageStatuses).toContain(200);

  await scenes.getByLabel("Parent Scene").selectOption("");
  const detachedChild = await saveSceneRevision(page, scenes);
  expect(detachedChild.revision.parent_scene_id).toBeNull();
  await expect(scenes.getByLabel("Parent Scene")).toHaveValue("");

  await page.reload();
  const reopenedScenes = page.getByRole("region", { name: "Scenes" });
  await page.getByRole("complementary", { name: "Saved Scenes" })
    .getByLabel("Saved Scenes").selectOption(childSceneId);
  await expect(reopenedScenes.getByLabel("Parent Scene")).toHaveValue("");
  await expect(reopenedScenes.getByText("1 requests")).toBeVisible();
  await expect(reopenedScenes.getByText("Pinned CharacterRevision 2 attributes")).toBeVisible();
  const generationHistory = reopenedScenes.locator(".scene-history");
  await generationHistory.getByText("Prompt details").click();
  const promptLines = generationHistory.locator("details pre");
  await expect(promptLines.nth(0)).toContainText("Silver fox");
  await expect(promptLines.nth(0)).toContainText("walking beside a river");
  await expect.poll(() => promptLines.nth(1).textContent()).toBe(exactOverride);
  await expect.poll(() => promptLines.nth(2).textContent()).toBe(exactOverride);
  const historicalSnapshot = generationHistory.getByTestId("generation-effective-scene-snapshot");
  await expect(historicalSnapshot).toContainText(parentActivity);
  await expect(historicalSnapshot).toContainText(parentRevisionId);
  await expect(historicalSnapshot).toContainText(generatedChildRevisionId);
  await expectImageDecoded(
    reopenedScenes.getByRole("img", { name: /Generated image from Scene revision/ }),
  );
  expect(generationRequests).toHaveLength(1);
});
