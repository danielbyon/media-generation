import { expect, test } from "@playwright/test";

const project = {
  project_id: "project-analysis",
  name: "Analysis project",
  created_at: "2026-12-12T00:00:00Z",
};

const otherProject = {
  project_id: "project-other",
  name: "Other project",
  created_at: "2026-12-13T00:00:00Z",
};

function analysisSessionStorageKey(projectId = project.project_id): string {
  return `media-generation.character-analysis.active.${encodeURIComponent(projectId)}`;
}

const referenceA = {
  artifact_id: "reference-a",
  media_type: "image/png",
  format: "PNG",
  width: 64,
  height: 48,
  file_size: 128,
  sha256: "a".repeat(64),
  created_at: "2026-12-12T00:00:00Z",
};

const referenceB = {
  ...referenceA,
  artifact_id: "reference-b",
  sha256: "b".repeat(64),
};

const completeResponse = {
  status: "complete",
  session_id: "session-from-request",
  operation_key: "",
  configuration_sha256: "c".repeat(64),
  configuration_matches: true,
  target_is_current: true,
  accepted_jobs: [],
  references: [
    {
      artifact_id: referenceA.artifact_id,
      content_sha256: referenceA.sha256,
      status: "succeeded",
      job_id: "analysis-job-a",
      traits: [
        {
          key: "Eye color",
          value: "amber",
          observation: "Warm amber pixels are visible near the pupil.",
          uncertainty_note: "Lighting may shift the apparent shade.",
        },
      ],
    },
    {
      artifact_id: referenceB.artifact_id,
      content_sha256: referenceB.sha256,
      status: "succeeded",
      job_id: "analysis-job-b",
      traits: [
        {
          key: "Eye color",
          value: "hazel",
          observation: "A hazel ring is visible around the pupil.",
          uncertainty_note: "Resolution limits the color detail.",
        },
        {
          key: "Pattern",
          value: "spotted",
          observation: "Small dark spots are visible on the shoulder.",
          uncertainty_note: "The low resolution obscures the full pattern.",
        },
      ],
    },
  ],
  suggestions: [
    {
      key: "Eye color",
      conflict: true,
      alternatives: [
        {
          value: "amber",
          observations: [
            {
              reference_id: referenceA.artifact_id,
              content_sha256: referenceA.sha256,
              observation: "Warm amber pixels are visible near the pupil.",
              uncertainty_note: "Lighting may shift the apparent shade.",
            },
          ],
        },
        {
          value: "hazel",
          observations: [
            {
              reference_id: referenceB.artifact_id,
              content_sha256: referenceB.sha256,
              observation: "A hazel ring is visible around the pupil.",
              uncertainty_note: "Resolution limits the color detail.",
            },
          ],
        },
      ],
    },
    {
      key: "Pattern",
      conflict: false,
      alternatives: [
        {
          value: "spotted",
          observations: [
            {
              reference_id: referenceB.artifact_id,
              content_sha256: referenceB.sha256,
              observation: "Small dark spots are visible on the shoulder.",
              uncertainty_note: "The low resolution obscures the full pattern.",
            },
          ],
        },
      ],
    },
  ],
};
let response = completeResponse;

test("shows uncertain conflicts, preserves locked traits, and saves explicit creator acceptance", async ({ page }) => {
  let analysisRequest: Record<string, unknown> | null = null;
  let savedCharacterRequest: Record<string, unknown> | null = null;
  const startKeys: string[] = [];
  let created = false;
  const character = {
    character_id: "character-analysis",
    name: "Mira",
    created_at: "2026-12-12T00:00:00Z",
    current_revision_id: "revision-analysis-1",
  };
  const revision = {
    revision_id: "revision-analysis-1",
    character_id: character.character_id,
    revision_number: 1,
    predecessor_revision_id: null,
    creation_project_id: project.project_id,
    created_at: "2026-12-12T00:00:00Z",
    attributes: [{ key: "Eye color", value: "golden", locked: true }],
    references: [
      {
        artifact_id: referenceA.artifact_id,
        label: "front view",
        role: "reference",
        preprocessing: {
          crop: { x: 0, y: 0, width: 1, height: 1 },
          rotation_degrees: 0,
          flip_horizontal: false,
        },
        publication_project_id: project.project_id,
        artifact_digest: referenceA.sha256,
      },
    ],
    snapshot_digest: "d".repeat(64),
  };

  await page.route("**/api/**", async (route) => {
    const request = route.request();
    const path = new URL(request.url()).pathname;
    if (path === "/api/auth/session") {
      await route.fulfill({ json: { authenticated: true, csrf_token: "csrf-fixture" } });
    } else if (path === "/api/projects" && request.method() === "GET") {
      await route.fulfill({ json: [project] });
    } else if (path === `/api/projects/${project.project_id}/references`) {
      await route.fulfill({ json: [referenceA, referenceB] });
    } else if (path === `/api/projects/${project.project_id}/character-analysis/capability`) {
      await route.fulfill({ json: { enabled: true, response_contract: "character-analysis/v1" } });
    } else if (path === `/api/projects/${project.project_id}/character-analysis` && request.method() === "POST") {
      analysisRequest = request.postDataJSON() as Record<string, unknown>;
      startKeys.push(request.headers()["idempotency-key"] ?? "");
      response = {
        ...completeResponse,
        session_id: String(analysisRequest.session_id),
        operation_key: startKeys.at(-1) ?? "",
        accepted_jobs: startKeys.length === 1
          ? [{ job_id: "analysis-job-a", status: "succeeded", cancellation_settled: true }]
          : [
            { job_id: "analysis-job-a", status: "succeeded", cancellation_settled: true },
            { job_id: "analysis-job-b", status: "succeeded", cancellation_settled: true },
          ],
        references: startKeys.length === 1
          ? completeResponse.references.slice(0, 1)
          : completeResponse.references,
        suggestions: startKeys.length === 1
          ? []
          : completeResponse.suggestions,
      };
      await route.fulfill(startKeys.length === 1
        ? {
          status: 202,
          json: { status: "partial", job_ids: ["analysis-job-a"], new_job_ids: ["analysis-job-a"], reason: "controlled partial submission" },
        }
        : {
          status: 202,
          json: { status: "queued", job_ids: ["analysis-job-a", "analysis-job-b"], new_job_ids: ["analysis-job-b"] },
        });
    } else if (path.includes("/character-analysis/sessions/")) {
      await route.fulfill({ json: response });
    } else if (path === "/api/projects/project-analysis/characters" && request.method() === "GET") {
      await route.fulfill({ json: created ? [character] : [] });
    } else if (path === "/api/projects/project-analysis/characters" && request.method() === "POST") {
      savedCharacterRequest = request.postDataJSON() as Record<string, unknown>;
      created = true;
      await route.fulfill({ status: 201, json: { character, revision } });
    } else if (path === "/api/characters") {
      await route.fulfill({ json: [] });
    } else if (path.endsWith("/image")) {
      await route.fulfill({ status: 204 });
    } else if (path === `/api/projects/${project.project_id}/characters/${character.character_id}`) {
      await route.fulfill({ json: { character, current_revision: revision } });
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
  const createForm = page.locator("form.character-snapshot-form").filter({
    has: page.getByLabel("Character name"),
  });
  await page.getByRole("button", { name: "Add attribute" }).click();
  await page.getByLabel("Attribute key 1").fill("Pattern");
  await page.getByLabel("Attribute value 1").fill("striped");
  await page.getByLabel("Lock attribute 1").check();
  await page.getByLabel("Analyze reference reference-a").check();
  await page.getByLabel("Analyze reference reference-b").check();
  await page.getByRole("button", { name: "Start analysis" }).click();

  await expect(page.getByText("Analysis status: complete")).toBeVisible();
  await expect(page.getByText(/Some references were submitted/)).toBeVisible();
  await expect(page.getByLabel("Suggested value: hazel")).toHaveCount(0);
  await page.getByRole("button", { name: "Retry analysis start" }).click();
  await expect(page.getByText("Analysis request accepted.", { exact: false })).toBeVisible();
  expect(startKeys).toHaveLength(2);
  expect(startKeys[1]).toBe(startKeys[0]);
  await expect(page.getByText(/References disagree/)).toBeVisible();
  await expect(page.getByText("Uncertainty: Lighting may shift the apparent shade.").first()).toBeVisible();
  await expect(page.getByText("Uncertainty: Resolution limits the color detail.").first()).toBeVisible();
  expect(analysisRequest).toMatchObject({
    character_id: null,
    expected_current_revision_id: null,
    references: [
      { artifact_id: referenceA.artifact_id, sha256: referenceA.sha256 },
      { artifact_id: referenceB.artifact_id, sha256: referenceB.sha256 },
    ],
  });
  expect(savedCharacterRequest).toBeNull();

  await page.getByRole("button", { name: "Apply selected suggestions to draft" }).click();
  await expect(createForm.getByLabel("Attribute value 1")).toHaveValue("striped");
  const appliedAttributeKeys = await createForm
    .locator('input[aria-label^="Attribute key"]')
    .evaluateAll((fields) => fields.map((field) => (field as HTMLInputElement).value));
  expect(appliedAttributeKeys).not.toContain("Eye color");

  await page.getByLabel("Suggested value: hazel").check();
  await page.getByLabel("Corrected value").nth(0).fill("golden");
  await page.getByRole("button", { name: "Apply selected suggestions to draft" }).click();
  await expect(createForm.getByLabel("Attribute value 1")).toHaveValue("striped");
  await expect(createForm.getByLabel("Attribute value 2")).toHaveValue("golden");
  await expect(page.getByText(/kept 1 locked attribute unchanged/)).toBeVisible();
  await page.getByLabel("Character name").fill("Mira");
  await page.getByLabel("Use reference reference-a").check();
  await page.getByLabel("Label for reference-a").fill("front view");
  await page.getByRole("button", { name: "Create character" }).click();

  await expect(page.getByRole("heading", { name: "Mira" })).toBeVisible();
  expect(savedCharacterRequest).toMatchObject({
    name: "Mira",
    attributes: [
      { key: "Pattern", value: "striped", locked: true },
      { key: "Eye color", value: "golden", locked: true },
    ],
    references: [{ artifact_id: referenceA.artifact_id, label: "front view" }],
  });
  expect((savedCharacterRequest?.references as Array<Record<string, unknown>>).map((item) => item.artifact_id)).toEqual([
    referenceA.artifact_id,
  ]);

  const storedAnalysisState = await page.evaluate(
    (key) => window.sessionStorage.getItem(key),
    analysisSessionStorageKey(),
  );
  expect(storedAnalysisState).not.toContain("Lighting may shift");
  expect(storedAnalysisState).not.toContain("golden");
});

test("an explicitly rejected start can be discarded without a durable job", async ({ page }) => {
  const sessionId = "session-rejected-start";
  let operationKey = "";
  let startSubmissions = 0;
  let sessionReads = 0;

  await page.route("**/api/**", async (route) => {
    const request = route.request();
    const path = new URL(request.url()).pathname;
    if (path === "/api/auth/session") {
      await route.fulfill({ json: { authenticated: true, csrf_token: "csrf-fixture" } });
    } else if (path === "/api/projects" && request.method() === "GET") {
      await route.fulfill({ json: [project] });
    } else if (path === `/api/projects/${project.project_id}/references`) {
      await route.fulfill({ json: [referenceA] });
    } else if (path === `/api/projects/${project.project_id}/character-analysis/capability`) {
      await route.fulfill({ json: { enabled: true, response_contract: "character-analysis/v1" } });
    } else if (path === `/api/projects/${project.project_id}/character-analysis` && request.method() === "POST") {
      startSubmissions += 1;
      operationKey = request.headers()["idempotency-key"] ?? "";
      await route.fulfill({
        status: 409,
        json: {
          accepted: false,
          detail: "project reference content changed; refresh before analysis",
        },
      });
    } else if (path.includes(`/api/projects/${project.project_id}/character-analysis/sessions/`)) {
      sessionReads += 1;
      expect(new URL(request.url()).searchParams.get("operation_key")).toBeNull();
      await route.fulfill({
        json: {
          status: "empty",
          session_id: sessionId,
          operation_key: null,
          configuration_sha256: null,
          configuration_matches: false,
          target_is_current: true,
          accepted_jobs: [],
          references: [],
          suggestions: [],
        },
      });
    } else if (path === `/api/projects/${project.project_id}/characters` && request.method() === "GET") {
      await route.fulfill({ json: [] });
    } else if (path === "/api/characters") {
      await route.fulfill({ json: [] });
    } else {
      await route.abort();
    }
  });

  await page.goto("/");
  await expect(page.getByRole("heading", { name: "Character profiles" })).toBeVisible();
  await page.getByLabel("Analyze reference reference-a").check();
  await page.getByRole("button", { name: "Start analysis" }).click();
  await expect(page.getByText("project reference content changed; refresh before analysis")).toBeVisible();
  await page.getByRole("button", { name: "Discard analysis" }).click();

  await expect(page.getByText("The analysis session was discarded after its accepted jobs settled.")).toBeVisible();
  expect(startSubmissions).toBe(1);
  expect(sessionReads).toBe(1);
  expect(operationKey).not.toBe("");
});

test("a rejected start preserves the previous accepted operation across reload", async ({ page }) => {
  const sessionId = "session-rejected-after-accepted";
  const priorOperationKey = "accepted-operation-before-rejection";
  let rejectedOperationKey = "";
  let startSubmissions = 0;
  const operationKeysAfterRejection: string[] = [];
  let sessionReadsAfterReload = 0;
  const operationKeysAfterReload: string[] = [];
  let captureRejectionRecoveryReads = false;
  let captureReloadReads = false;

  await page.addInitScript((key) => {
    window.sessionStorage.setItem(
      key,
      JSON.stringify({
        project_id: "project-analysis",
        session_id: "session-rejected-after-accepted",
        character_id: null,
        expected_current_revision_id: null,
        last_start_operation_key: "accepted-operation-before-rejection",
        pending_start: null,
        pending_discard: false,
      }),
    );
  }, analysisSessionStorageKey());

  await page.route("**/api/**", async (route) => {
    const request = route.request();
    const path = new URL(request.url()).pathname;
    if (path === "/api/auth/session") {
      await route.fulfill({ json: { authenticated: true, csrf_token: "csrf-fixture" } });
    } else if (path === "/api/projects" && request.method() === "GET") {
      await route.fulfill({ json: [project] });
    } else if (path === `/api/projects/${project.project_id}/references`) {
      await route.fulfill({ json: [referenceA] });
    } else if (path === `/api/projects/${project.project_id}/character-analysis/capability`) {
      await route.fulfill({ json: { enabled: true, response_contract: "character-analysis/v1" } });
    } else if (path === `/api/projects/${project.project_id}/character-analysis` && request.method() === "POST") {
      startSubmissions += 1;
      rejectedOperationKey = request.headers()["idempotency-key"] ?? "";
      await route.fulfill({
        status: 409,
        json: {
          accepted: false,
          detail: "project reference content changed; refresh before analysis",
        },
      });
    } else if (path.includes(`/api/projects/${project.project_id}/character-analysis/sessions/`)) {
      const operationKey = new URL(request.url()).searchParams.get("operation_key");
      if (captureRejectionRecoveryReads) operationKeysAfterRejection.push(operationKey ?? "");
      if (captureReloadReads) {
        sessionReadsAfterReload += 1;
        operationKeysAfterReload.push(operationKey ?? "");
      }
      await route.fulfill({
        json: {
          status: operationKey === priorOperationKey ? "complete" : "pending",
          session_id: sessionId,
          operation_key: operationKey,
          configuration_sha256: "c".repeat(64),
          configuration_matches: true,
          target_is_current: true,
          accepted_jobs: [],
          references: operationKey === priorOperationKey
            ? [{
                artifact_id: referenceA.artifact_id,
                content_sha256: referenceA.sha256,
                status: "succeeded",
                job_id: "previous-analysis-job",
                traits: [],
              }]
            : [],
          suggestions: [],
        },
      });
    } else if (path === `/api/projects/${project.project_id}/characters` && request.method() === "GET") {
      await route.fulfill({ json: [] });
    } else if (path === "/api/characters") {
      await route.fulfill({ json: [] });
    } else {
      await route.abort();
    }
  });

  await page.goto("/");
  await expect(page.getByRole("heading", { name: "Character profiles" })).toBeVisible();
  await expect(page.getByText("Analysis status: complete")).toBeVisible();
  await page.getByLabel("Analyze reference reference-a").check();
  captureRejectionRecoveryReads = true;
  await page.getByRole("button", { name: "Start analysis" }).click();
  await expect(page.getByText("project reference content changed; refresh before analysis")).toBeVisible();
  expect(rejectedOperationKey).not.toBe("");
  expect(rejectedOperationKey).not.toBe(priorOperationKey);

  const markerAfterRejection = await page.evaluate((key) => {
    const stored = window.sessionStorage.getItem(key);
    return stored === null ? null : JSON.parse(stored);
  }, analysisSessionStorageKey());
  expect(markerAfterRejection).toMatchObject({
    last_start_operation_key: priorOperationKey,
    pending_start: null,
  });

  await expect(page.getByText("Analysis status: complete")).toBeVisible();
  expect(operationKeysAfterRejection).toEqual([priorOperationKey]);
  await expect(page.getByText("project reference content changed; refresh before analysis")).toBeVisible();
  captureRejectionRecoveryReads = false;

  captureReloadReads = true;
  await page.reload();
  await expect(page.getByRole("heading", { name: "Character profiles" })).toBeVisible();
  await expect(page.getByText("Analysis status: complete")).toBeVisible();
  expect(startSubmissions).toBe(1);
  expect(sessionReadsAfterReload).toBeGreaterThan(0);
  expect(operationKeysAfterReload).toEqual([priorOperationKey]);
});

test("discard cancels every accepted job without submitting missing references", async ({ page }) => {
  const sessionId = "session-incremental";
  const operationKey = "pending-operation-key";
  let sessionReads = 0;
  let startSubmissions = 0;
  let cancellationRequests = 0;
  const canceledJobs: string[] = [];

  await page.addInitScript((key) => {
    window.sessionStorage.setItem(
      key,
      JSON.stringify({
        project_id: "project-analysis",
        session_id: "session-incremental",
        character_id: null,
        expected_current_revision_id: null,
        last_start_operation_key: "prior-operation-key",
        pending_start: {
          idempotency_key: "pending-operation-key",
          references: [{ artifact_id: "reference-b", sha256: "b".repeat(64) }],
          uncertain: true,
        },
        pending_discard: false,
      }),
    );
  }, analysisSessionStorageKey());

  await page.route("**/api/**", async (route) => {
    const request = route.request();
    const path = new URL(request.url()).pathname;
    if (path === "/api/auth/session") {
      await route.fulfill({ json: { authenticated: true, csrf_token: "csrf-fixture" } });
    } else if (path === "/api/projects" && request.method() === "GET") {
      await route.fulfill({ json: [project] });
    } else if (path === `/api/projects/${project.project_id}/references`) {
      await route.fulfill({ json: [referenceA, referenceB] });
    } else if (path === `/api/projects/${project.project_id}/character-analysis/capability`) {
      await route.fulfill({ json: { enabled: true, response_contract: "character-analysis/v1" } });
    } else if (path === `/api/projects/${project.project_id}/character-analysis` && request.method() === "POST") {
      startSubmissions += 1;
      await route.fulfill({ status: 202, json: { status: "queued", job_ids: [] } });
    } else if (path.includes(`/api/projects/${project.project_id}/character-analysis/sessions/`)) {
      sessionReads += 1;
      const settled = cancellationRequests >= 2;
      await route.fulfill({
        json: {
          status: settled ? "complete" : "running",
          session_id: sessionId,
          operation_key: operationKey,
          configuration_sha256: "c".repeat(64),
          configuration_matches: true,
          target_is_current: true,
          accepted_jobs: [
            { job_id: "analysis-job-a", status: "succeeded", cancellation_settled: true },
            { job_id: "analysis-job-b1", status: settled ? "canceled" : "queued", cancellation_settled: settled },
            { job_id: "analysis-job-b2", status: settled ? "canceled" : "queued", cancellation_settled: settled },
          ],
          references: [
            {
              artifact_id: referenceB.artifact_id,
              content_sha256: referenceB.sha256,
              status: settled ? "canceled" : "queued",
              job_id: "analysis-job-b1",
              traits: [],
            },
          ],
          suggestions: [],
        },
      });
    } else if (path === `/api/projects/${project.project_id}/character-analysis/jobs/analysis-job-b1/cancel` && request.method() === "POST") {
      expect(request.headers()["x-csrf-token"]).toBe("csrf-fixture");
      cancellationRequests += 1;
      canceledJobs.push("analysis-job-b1");
      await route.fulfill({ json: { status: "requested" } });
    } else if (path === `/api/projects/${project.project_id}/character-analysis/jobs/analysis-job-b2/cancel` && request.method() === "POST") {
      expect(request.headers()["x-csrf-token"]).toBe("csrf-fixture");
      cancellationRequests += 1;
      canceledJobs.push("analysis-job-b2");
      await route.fulfill({ json: { status: "requested" } });
    } else if (path === `/api/projects/${project.project_id}/characters` && request.method() === "GET") {
      await route.fulfill({ json: [] });
    } else if (path === "/api/characters") {
      await route.fulfill({ json: [] });
    } else {
      await route.abort();
    }
  });

  await page.goto("/");
  await expect(page.getByRole("heading", { name: "Character profiles" })).toBeVisible();
  await expect(page.getByText("Analysis status: running")).toBeVisible();
  await page.getByRole("button", { name: "Discard analysis" }).click();

  await expect(page.getByText("The analysis session was discarded after its accepted jobs settled.")).toBeVisible();
  expect(sessionReads).toBeGreaterThanOrEqual(3);
  expect(startSubmissions).toBe(0);
  expect(canceledJobs.sort()).toEqual(["analysis-job-b1", "analysis-job-b2"]);
});

for (const capabilityState of ["disabled", "unavailable"] as const) {
  test(`existing analysis recovery remains available when capability is ${capabilityState}`, async ({ page }) => {
    const sessionId = "session-existing-operation";
    const operationKey = "accepted-operation-key";

    await page.addInitScript(() => {
      window.sessionStorage.setItem(
        "media-generation.character-analysis.active",
        JSON.stringify({
          project_id: "project-analysis",
          session_id: "session-existing-operation",
          character_id: null,
          expected_current_revision_id: null,
          last_start_operation_key: "accepted-operation-key",
          pending_start: null,
          pending_discard: false,
        }),
      );
    });

    await page.route("**/api/**", async (route) => {
      const request = route.request();
      const path = new URL(request.url()).pathname;
      if (path === "/api/auth/session") {
        await route.fulfill({ json: { authenticated: true, csrf_token: "csrf-fixture" } });
      } else if (path === "/api/projects" && request.method() === "GET") {
        await route.fulfill({ json: [project, otherProject] });
      } else if (path === `/api/projects/${project.project_id}/references`) {
        await route.fulfill({ json: [referenceA] });
      } else if (path === `/api/projects/${otherProject.project_id}/references`) {
        await route.fulfill({ json: [referenceB] });
      } else if (path === `/api/projects/${project.project_id}/character-analysis/capability`) {
        if (capabilityState === "disabled") {
          await route.fulfill({ json: { enabled: false, response_contract: "character-analysis/v1" } });
        } else {
          await route.fulfill({ status: 503, json: { detail: "controlled capability outage" } });
        }
      } else if (path === `/api/projects/${otherProject.project_id}/character-analysis/capability`) {
        await route.fulfill({ json: { enabled: false, response_contract: "character-analysis/v1" } });
      } else if (path.includes(`/api/projects/${project.project_id}/character-analysis/sessions/`)) {
        await route.fulfill({
          json: {
            status: "running",
            session_id: sessionId,
            operation_key: operationKey,
            configuration_sha256: "c".repeat(64),
            configuration_matches: true,
            target_is_current: true,
            accepted_jobs: [
              { job_id: "analysis-job-existing", status: "running", cancellation_settled: false },
            ],
            references: [
              {
                artifact_id: referenceA.artifact_id,
                content_sha256: referenceA.sha256,
                status: "running",
                job_id: "analysis-job-existing",
                traits: [],
              },
            ],
            suggestions: [],
          },
        });
      } else if (path.includes(`/api/projects/${otherProject.project_id}/character-analysis/sessions/`)) {
        await route.fulfill({
          json: {
            status: "empty",
            session_id: "session-other-project",
            operation_key: null,
            configuration_sha256: null,
            configuration_matches: false,
            target_is_current: true,
            accepted_jobs: [],
            references: [],
            suggestions: [],
          },
        });
      } else if (path === `/api/projects/${project.project_id}/character-analysis/jobs/analysis-job-existing/cancel` && request.method() === "POST") {
        await route.fulfill({ json: { status: "preflight_blocked" } });
      } else if (path === `/api/projects/${project.project_id}/characters` && request.method() === "GET") {
        await route.fulfill({ json: [] });
      } else if (path === `/api/projects/${otherProject.project_id}/characters` && request.method() === "GET") {
        await route.fulfill({ json: [] });
      } else if (path === "/api/characters") {
        await route.fulfill({ json: [] });
      } else {
        await route.abort();
      }
    });

    await page.goto("/");
    await expect(page.getByRole("heading", { name: "Character profiles" })).toBeVisible();
    await expect(page.getByText("Analysis status: running")).toBeVisible();
    await expect(page.getByRole("button", { name: "Start analysis" })).toHaveCount(0);
    await page.getByRole("button", { name: /Other project/ }).click();
    await expect(page.getByRole("heading", { name: "Other project" })).toBeVisible();
    await page.getByRole("button", { name: /Analysis project/ }).click();
    await expect(page.getByText("Analysis status: running")).toBeVisible();
    const recoveredMarker = await page.evaluate((key) => {
      const raw = window.sessionStorage.getItem(key);
      return raw === null ? null : JSON.parse(raw);
    }, analysisSessionStorageKey());
    expect(recoveredMarker).toMatchObject({
      project_id: project.project_id,
      last_start_operation_key: operationKey,
    });
    await page.getByRole("button", { name: "Discard analysis" }).click();
    await expect(page.getByRole("alert").filter({
      hasText: /Cancellation failed for 1 job|Cancellation could not be confirmed/,
    })).toBeVisible();
    await expect(page.getByRole("button", { name: "Discard analysis" })).toBeVisible();
  });
}
