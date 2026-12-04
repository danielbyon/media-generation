import { createHash } from "node:crypto";
import { readFileSync } from "node:fs";
import { join } from "node:path";
import { expect, test } from "@playwright/test";

test("owner can create a Project and import a verified reference image", async ({
  page,
  baseURL,
}) => {
  const observations = new Map<
    object,
    {
      origin: string;
      method: string;
      resourceType: string;
      status: number | "blocked" | "failed" | "pending";
    }
  >();
  let referenceImportRequests = 0;
  const origin = new URL(baseURL!).origin;
  page.on("request", (request) => {
    observations.set(request, {
      origin: new URL(request.url()).origin,
      method: request.method(),
      resourceType: request.resourceType(),
      status: "pending",
    });
  });
  page.on("response", (response) => {
    const observation = observations.get(response.request());
    if (observation) observation.status = response.status();
  });
  page.on("requestfailed", (request) => {
    const observation = observations.get(request);
    if (observation) {
      observation.status = observation.origin === origin ? "failed" : "blocked";
    }
  });
  await page.route("**/*", async (route) => {
    const address = route.request().url();
    if (new URL(address).origin !== origin) {
      await route.abort("blockedbyclient");
      return;
    }
    if (
      route.request().method() === "POST" &&
      new URL(address).pathname.endsWith("/reference-imports")
    ) {
      referenceImportRequests += 1;
    }
    await route.continue();
  });

  const password = process.env.E2E_OWNER_PASSWORD!;
  const serverPasswordDigest = readFileSync(
    join(process.env.E2E_DATA_ROOT!, "password.sha256"),
    "utf8",
  );
  expect(createHash("sha256").update(password).digest("hex")).toBe(
    serverPasswordDigest,
  );

  await page.goto("/");
  await page.getByLabel("Owner password").fill(password);
  await page.getByRole("button", { name: "Sign in" }).click();
  await expect(page.getByRole("heading", { name: "Your Projects" })).toBeVisible();

  await page.getByLabel("Project name").fill("Night Garden");
  await page.getByRole("button", { name: "Create Project" }).click();
  await expect(page.getByRole("heading", { name: "Night Garden" })).toBeVisible();

  await page.getByLabel("Choose image").setInputFiles({
    name: "oversized.png",
    mimeType: "image/png",
    buffer: Buffer.alloc(32 * 1024 * 1024 + 1),
  });
  await page.getByRole("button", { name: "Upload reference" }).click();
  await expect(page.getByRole("alert")).toHaveText(
    "Choose an image no larger than 32 MB.",
  );
  expect(referenceImportRequests).toBe(0);

  const image = readFileSync(join(process.env.E2E_DATA_ROOT!, "reference.png"));
  await page.getByLabel("Choose image").setInputFiles({
    name: "reference.png",
    mimeType: "image/png",
    buffer: image,
  });
  await page.getByRole("button", { name: "Upload reference" }).click();
  await expect(page.getByRole("status")).toContainText("Imported reference.png.");
  const preview = page.locator(".reference-card img");
  await expect(preview).toHaveCount(1);
  await expect(preview).toHaveJSProperty("naturalWidth", 3);
  await expect(preview).toHaveJSProperty("naturalHeight", 2);
  await expect
    .poll(
      () => [...observations.values()].filter((item) => item.status === "pending").length,
    )
    .toBe(0);

  const grouped = new Map<
    string,
    { origin: string; method: string; resourceType: string; status: number | string; count: number }
  >();
  for (const observation of observations.values()) {
    const status = observation.status === "pending" ? "no_response" : observation.status;
    const key = JSON.stringify([
      observation.origin,
      observation.method,
      observation.resourceType,
      status,
    ]);
    const row = grouped.get(key);
    if (row) row.count += 1;
    else {
      grouped.set(key, {
        origin: observation.origin,
        method: observation.method,
        resourceType: observation.resourceType,
        status,
        count: 1,
      });
    }
  }
  const networkEvidence = [...grouped.values()].sort((first, second) =>
    JSON.stringify(first).localeCompare(JSON.stringify(second)),
  );
  const externalAttempts = networkEvidence.filter((item) => item.origin !== origin);
  console.log(
    `REDACTED_NETWORK_EVIDENCE ${JSON.stringify({
      observations: networkEvidence,
      externalAttempts,
    })}`,
  );
  expect(externalAttempts).toEqual([]);
});
