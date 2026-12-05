import { randomUUID } from "node:crypto";
import { readFileSync } from "node:fs";
import { join } from "node:path";
import { expect, test, type Locator, type Request } from "@playwright/test";

async function expectImagesDecoded(images: Locator): Promise<void> {
  for (let index = 0; index < await images.count(); index += 1) {
    const image = images.nth(index);
    await image.scrollIntoViewIfNeeded();
    await expect.poll(() => image.evaluate((element) => {
      const decoded = element as HTMLImageElement;
      return decoded.complete && decoded.naturalWidth > 0 && decoded.naturalHeight > 0;
    })).toBe(true);
  }
}

test("imported media supports locked character revisions and historical snapshots", async ({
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
  const importOperationIds: string[] = [];
  const projectImageStatuses: number[] = [];
  const characterImageStatuses: number[] = [];
  // This tracks browser overlap; the backend test checks admitted image reads.
  const activeBrowserImageRequests = new Set<Request>();
  let maximumConcurrentBrowserImageRequests = 0;
  const projectImagePath = /^\/api\/projects\/[^/]+\/references\/[^/]+\/image$/;
  const characterImagePath = /^\/api\/projects\/[^/]+\/characters\/[^/]+\/revisions\/[^/]+\/references\/[^/]+\/image$/;
  page.on("request", (request) => {
    const url = new URL(request.url());
    if (request.method() === "POST" && /\/api\/projects\/[^/]+\/reference-imports$/.test(url.pathname)) {
      const operationId = request.headers()["x-reference-import-id"];
      if (operationId) importOperationIds.push(operationId);
    }
    if (projectImagePath.test(url.pathname) || characterImagePath.test(url.pathname)) {
      activeBrowserImageRequests.add(request);
      maximumConcurrentBrowserImageRequests = Math.max(
        maximumConcurrentBrowserImageRequests,
        activeBrowserImageRequests.size,
      );
    }
  });
  const finishImageRequest = (request: Request) => {
    activeBrowserImageRequests.delete(request);
  };
  page.on("requestfinished", finishImageRequest);
  page.on("requestfailed", finishImageRequest);
  page.on("response", (response) => {
    const path = new URL(response.url()).pathname;
    if (projectImagePath.test(path)) projectImageStatuses.push(response.status());
    if (characterImagePath.test(path)) characterImageStatuses.push(response.status());
  });

  const password = process.env.E2E_OWNER_PASSWORD!;
  const projectName = `Character profile ${randomUUID()}`;
  const characterName = `Mira ${randomUUID().slice(0, 8)}`;
  await page.goto("/");
  await page.getByLabel("Owner password").fill(password);
  await page.getByRole("button", { name: "Sign in" }).click();
  await expect(page.getByRole("heading", { name: "Your Projects" })).toBeVisible();

  await page.getByLabel("Project name").fill(projectName);
  await page.getByRole("button", { name: "Create Project" }).click();
  await expect(page.getByRole("heading", { name: projectName })).toBeVisible();
  await expect(page.getByRole("heading", { name: "Character profiles" })).toBeVisible();
  const projectUrl = page.url();
  const createButton = page.getByRole("button", { name: "Create character" });
  await page.getByLabel("Character name").fill(characterName);
  await page.getByRole("button", { name: "Add attribute" }).click();
  await page.getByLabel("Attribute key 1").fill("Species");
  await page.getByLabel("Attribute value 1").fill("Fox");
  await page.getByRole("button", { name: "Add attribute" }).click();
  await page.getByLabel("Attribute key 2").fill("Eye Color");
  await page.getByLabel("Attribute value 2").fill("Amber");
  await expect(page.getByText("This Project has no reference images.")).toBeVisible();
  await expect(page.getByLabel("Lock attribute 1")).toBeChecked();
  await expect(page.getByLabel("Lock attribute 2")).toBeChecked();
  await expect(createButton).toBeDisabled();

  const uploadReference = async (fileName: string) => {
    await page.getByLabel("Choose image").setInputFiles({
      name: fileName,
      mimeType: "image/png",
      buffer: readFileSync(join(process.env.E2E_DATA_ROOT!, "reference.png")),
    });
    await page.getByRole("button", { name: "Upload reference" }).click();
    await expect(page.getByRole("status")).toContainText(`Imported ${fileName}.`);
    await expect(page).toHaveURL(projectUrl);
  };

  await uploadReference("reference-front.png");
  const referenceChoices = page.locator('input[aria-label^="Use reference "]');
  await expect(referenceChoices).toHaveCount(1);
  await expect(page.getByLabel("Character name")).toHaveValue(characterName);
  await expect(page.getByLabel("Attribute value 1")).toHaveValue("Fox");
  await expect(page.getByLabel("Attribute value 2")).toHaveValue("Amber");
  await expect(page.getByLabel("Lock attribute 1")).toBeChecked();
  await expect(page.getByLabel("Lock attribute 2")).toBeChecked();
  await expect(createButton).toBeDisabled();

  const firstChoice = referenceChoices.first();
  const firstChoiceLabel = await firstChoice.getAttribute("aria-label");
  expect(firstChoiceLabel).toBeTruthy();
  const firstArtifactId = firstChoiceLabel!.replace("Use reference ", "");
  await firstChoice.check();
  await page.getByLabel(`Label for ${firstArtifactId}`).fill("Mira source portrait");
  await page.getByLabel(`Rotation for ${firstArtifactId}`).selectOption("90");
  await page.getByLabel(`Flip horizontally for ${firstArtifactId}`).check();

  await uploadReference("reference-side.png");
  await expect(referenceChoices).toHaveCount(2);
  await expect(firstChoice).toBeChecked();
  await expect(page.getByLabel(`Label for ${firstArtifactId}`)).toHaveValue("Mira source portrait");
  await expect(page.getByLabel(`Rotation for ${firstArtifactId}`)).toHaveValue("90");
  await expect(page.getByLabel(`Flip horizontally for ${firstArtifactId}`)).toBeChecked();

  const secondChoice = referenceChoices.nth(1);
  const secondChoiceLabel = await secondChoice.getAttribute("aria-label");
  expect(secondChoiceLabel).toBeTruthy();
  const secondArtifactId = secondChoiceLabel!.replace("Use reference ", "");
  expect(firstArtifactId).not.toBe(secondArtifactId);
  await expect.poll(() => importOperationIds.length).toBe(2);
  expect(new Set(importOperationIds).size).toBe(2);
  const projectCards = page.locator(".reference-card");
  await expect(projectCards).toHaveCount(2);
  const referenceDigests = await projectCards.locator("code").evaluateAll((nodes) =>
    nodes.map((node) => (node as HTMLElement).title),
  );
  expect(referenceDigests[0]).toBe(referenceDigests[1]);
  const projectThumbnails = page.locator(".reference-card img");
  await expect(projectThumbnails).toHaveCount(2);
  await projectThumbnails.evaluateAll((images) => {
    for (const image of images) (image as HTMLImageElement).loading = "eager";
  });
  const characterReferenceOptions = page.locator(".character-reference-options img");
  await expect(characterReferenceOptions).toHaveCount(2);
  await Promise.all([
    expectImagesDecoded(projectThumbnails),
    expectImagesDecoded(characterReferenceOptions),
  ]);
  expect(projectImageStatuses.length).toBeGreaterThan(0);
  expect(projectImageStatuses.every((status) => status === 200)).toBe(true);
  await secondChoice.check();
  await page.getByLabel(`Label for ${secondArtifactId}`).fill("Mira side profile");
  await expect(page.getByLabel(/^Role for /)).toHaveCount(0);
  const orderedReferences = page.getByRole("list", { name: "Selected references in save order" });
  await expect(orderedReferences.locator("li").nth(0)).toContainText(firstArtifactId);
  await expect(orderedReferences.locator("li").nth(1)).toContainText(secondArtifactId);
  const selectedPreviews = page.locator(".character-selected-references img");
  await expect(selectedPreviews).toHaveCount(2);
  await expectImagesDecoded(selectedPreviews);
  await expect(createButton).toBeEnabled();
  await createButton.click();

  const characterPanel = page.getByRole("region", { name: characterName });
  await expect(characterPanel.getByRole("button", { name: "Save new revision" })).toBeVisible();
  await expect(characterPanel.getByLabel("Lock attribute 1")).toBeChecked();
  await expect(characterPanel.getByLabel("Lock attribute 2")).toBeChecked();
  await characterPanel.getByLabel("Attribute value 1").fill("Red fox");
  await characterPanel.getByLabel("Lock attribute 1").uncheck();
  await expect(characterPanel.getByLabel("Lock attribute 2")).toBeChecked();
  await characterPanel.getByRole("button", { name: "Save new revision" }).click();

  const history = characterPanel.getByLabel("Revision history");
  await expect(history.locator("option")).toHaveCount(2);
  await expect(characterPanel.getByLabel("Attribute value 1")).toHaveValue("Red fox");
  await expect(characterPanel.getByLabel("Lock attribute 1")).not.toBeChecked();
  await expect(characterPanel.getByLabel("Lock attribute 2")).toBeChecked();

  await history.selectOption({ label: "Revision 1" });
  const historical = characterPanel.locator('[aria-label="Read-only revision 1"]');
  await expect(historical).toContainText("Species · locked");
  await expect(historical).toContainText("Fox");
  await expect(historical).toContainText("Eye Color · locked");
  await expect(historical).toContainText("Amber");
  await expect(historical).toContainText("Mira source portrait");
  await expect(historical).toContainText("Mira side profile");
  await expect(historical.getByText("Reference image")).toHaveCount(2);
  const historicalImages = historical.locator("img");
  await expect(historicalImages).toHaveCount(2);
  await expectImagesDecoded(historicalImages);
  await expect(characterPanel.getByRole("button", { name: "Save new revision" })).toHaveCount(0);

  const projectImageCountBeforeRefresh = projectImageStatuses.length;
  const characterImageCountBeforeRefresh = characterImageStatuses.length;
  await page.reload();
  await expect(page.getByRole("heading", { name: projectName })).toBeVisible();
  await expect(page.locator(".reference-card")).toHaveCount(2);
  const refreshedProjectThumbnails = page.locator(".reference-card img");
  await expect(refreshedProjectThumbnails).toHaveCount(2);
  await refreshedProjectThumbnails.evaluateAll((images) => {
    for (const image of images) (image as HTMLImageElement).loading = "eager";
  });
  await expectImagesDecoded(refreshedProjectThumbnails);
  const refreshedProjectStatuses = projectImageStatuses.slice(projectImageCountBeforeRefresh);
  expect(refreshedProjectStatuses.length).toBeGreaterThan(0);
  expect(refreshedProjectStatuses.every((status) => status === 200)).toBe(true);
  expect(maximumConcurrentBrowserImageRequests).toBeGreaterThan(1);
  const refreshedCharacterChoice = page.getByRole("button", {
    name: new RegExp(characterName),
  });
  await expect(refreshedCharacterChoice).toBeVisible();
  await refreshedCharacterChoice.click();
  const refreshedCharacterPanel = page.getByRole("region", { name: characterName });
  await expect(refreshedCharacterPanel.getByLabel("Revision history").locator("option")).toHaveCount(2);
  const refreshedCharacterImages = refreshedCharacterPanel.locator(".character-selected-references img");
  await expect(refreshedCharacterImages).toHaveCount(2);
  await expectImagesDecoded(refreshedCharacterImages);
  await refreshedCharacterPanel.getByLabel("Revision history").selectOption({ label: "Revision 1" });
  const refreshedHistoricalImages = refreshedCharacterPanel.locator(
    '[aria-label="Read-only revision 1"] img',
  );
  await expect(refreshedHistoricalImages).toHaveCount(2);
  await expectImagesDecoded(refreshedHistoricalImages);
  const refreshedCharacterStatuses = characterImageStatuses.slice(characterImageCountBeforeRefresh);
  expect(refreshedCharacterStatuses.length).toBeGreaterThan(0);
  expect(refreshedCharacterStatuses.every((status) => status === 200)).toBe(true);
});
