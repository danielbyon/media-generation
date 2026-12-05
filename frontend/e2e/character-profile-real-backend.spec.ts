import { randomUUID } from "node:crypto";
import { readFileSync } from "node:fs";
import { join } from "node:path";
import { expect, test } from "@playwright/test";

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
  await page.getByLabel("Choose image").setInputFiles({
    name: "reference.png",
    mimeType: "image/png",
    buffer: readFileSync(join(process.env.E2E_DATA_ROOT!, "reference.png")),
  });
  await page.getByRole("button", { name: "Upload reference" }).click();
  await expect(page.getByRole("status")).toContainText("Imported reference.png.");

  await page.reload();
  await expect(page.getByRole("heading", { name: projectName })).toBeVisible();
  await expect(page.getByRole("heading", { name: "Character profiles" })).toBeVisible();
  const createButton = page.getByRole("button", { name: "Create character" });
  await page.getByLabel("Character name").fill(characterName);
  await page.getByRole("button", { name: "Add attribute" }).click();
  await page.getByLabel("Attribute key 1").fill("Species");
  await page.getByLabel("Attribute value 1").fill("Fox");
  await page.getByRole("button", { name: "Add attribute" }).click();
  await page.getByLabel("Attribute key 2").fill("Eye Color");
  await page.getByLabel("Attribute value 2").fill("Amber");
  await expect(page.getByLabel("Lock attribute 1")).toBeChecked();
  await expect(page.getByLabel("Lock attribute 2")).toBeChecked();
  await expect(createButton).toBeDisabled();

  const referenceChoice = page.locator('input[aria-label^="Use reference "]').first();
  const referenceLabel = await referenceChoice.getAttribute("aria-label");
  expect(referenceLabel).toBeTruthy();
  const artifactId = referenceLabel!.replace("Use reference ", "");
  await referenceChoice.check();
  await page.getByLabel(`Label for ${artifactId}`).fill("Mira front portrait");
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
  await expect(historical).toContainText("Mira front portrait");
  await expect(historical).toContainText("Reference image");
  await expect(characterPanel.getByRole("button", { name: "Save new revision" })).toHaveCount(0);
});
