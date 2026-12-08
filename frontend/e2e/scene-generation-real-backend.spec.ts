import { randomUUID } from "node:crypto";
import { readFileSync } from "node:fs";
import { join } from "node:path";
import { expect, test, type Locator, type Request } from "@playwright/test";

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
  await page.getByRole("button", { name: "Upload reference" }).click();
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
  const characterSelect = scenes.locator(".scene-form-grid label").nth(0).locator("select");
  await expect(characterSelect.locator("option", { hasText: characterName })).toHaveCount(1);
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

  await scenes.getByLabel("Activity").fill("walking beside a river");
  const overrideEditor = scenes.getByLabel(/Exact prompt override/);
  await overrideEditor.fill("  Exact override: Café 雪\nsecond line  ");
  const exactOverride = await overrideEditor.inputValue();
  const savedSceneResponse = page.waitForResponse((response) => {
    const request = response.request();
    const path = new URL(response.url()).pathname;
    return request.method() === "POST" &&
      /\/api\/projects\/[^/]+\/scenes$/.test(path);
  });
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
  await scenes.getByRole("button", { name: "Save & Generate" }).click();

  const [saveResponse, submittedGeneration] = await Promise.all([
    savedSceneResponse,
    generationRequest,
  ]);
  expect(saveResponse.status()).toBe(201);
  const savedEnvelope = await saveResponse.json();
  expect(submittedGeneration.headers()["idempotency-key"]).toBeTruthy();
  expect(submittedGeneration.postDataJSON()).toEqual({
    scene_revision_id: savedEnvelope.revision.revision_id,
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

  await page.reload();
  const reopenedScenes = page.getByRole("region", { name: "Scenes" });
  await expect(page.getByRole("complementary", { name: "Saved Scenes" })
    .getByLabel("Saved Scenes").locator("option", { hasText: "walking beside a river" }))
    .toContainText("walking beside a river");
  await expect(reopenedScenes.getByText("1 requests")).toBeVisible();
  await expect(reopenedScenes.getByText("Pinned CharacterRevision 2 attributes")).toBeVisible();
  const generationHistory = reopenedScenes.locator(".scene-history");
  await generationHistory.getByText("Prompt details").click();
  const promptLines = generationHistory.locator("details pre");
  await expect(promptLines.nth(0)).toContainText("Silver fox");
  await expect(promptLines.nth(0)).toContainText("walking beside a river");
  await expect.poll(() => promptLines.nth(1).textContent()).toBe(exactOverride);
  await expect.poll(() => promptLines.nth(2).textContent()).toBe(exactOverride);
  await expectImageDecoded(
    reopenedScenes.getByRole("img", { name: /Generated image from Scene revision/ }),
  );
  expect(generationRequests).toHaveLength(1);

  if (process.env.E2E_DIAGNOSTICS_FORCE_FAILURE === "1") {
    await expect(reopenedScenes.getByText("controlled diagnostics failure")).toBeVisible();
  }
});
