import { createHash, randomUUID } from "node:crypto";
import { readFileSync } from "node:fs";
import { join } from "node:path";
import { expect, test, type Page } from "@playwright/test";

async function openPlanningStudio(page: Page, enabled = () => true) {
  await page.route("/api/projects/*/scene-runtime", async (route) => {
    if (!enabled()) return route.continue();
    await route.fulfill({ json: {
      scene_planning_enabled: true,
      adapter_id: "deterministic-cpu-png-v1",
      display_name: "Deterministic CPU test adapter",
      backend_prompt_template: "none",
      applicable_prompt_transformation: "identity",
      configuration_identity: {
        candidate_id: null,
        configuration_sha256: `sha256:${"c".repeat(64)}`,
      },
      workload_limits: {
        min_width: 1, min_height: 1, max_width: 256, max_height: 256, dimension_multiple: 1,
        supports_references: true, max_references: 4, supports_editing: false,
        max_source_images: 0, supported_operations: ["generate"],
      },
    } });
  });
  await page.goto("/");
}

type PlanningRequest = {
  key: string;
  body: Record<string, unknown>;
};

type AcceptanceRequest = PlanningRequest;
type AcceptedEnvelope = {
  scene: {
    scene_id: string;
    project_id: string;
    created_at: string;
    current_revision_id: string;
  };
  revision: Record<string, unknown>;
  compiled_prompt: string;
  preview_digest: string | null;
  effective_scene_snapshot: unknown | null;
  preview_error: string | null;
};

test("installed wheel recovers planning turns and accepts a refined structured proposal", async ({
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

  const planningRequests: PlanningRequest[] = [];
  const generationRequests: string[] = [];
  let retryOperationKey: string | null = null;
  let retryAttempts = 0;
  let projectId = "";
  let lostRequestStarted!: () => void;
  let releaseLostRequest!: () => void;
  let lostOperationLookupStarted!: () => void;
  let releaseLostOperationLookup!: () => void;
  let lostOperationLookupFinished!: () => void;
  let lateRequestStarted!: () => void;
  let releaseLateRequest!: () => void;
  let firstSceneRefreshStarted!: () => void;
  let releaseFirstSceneRefresh!: () => void;
  let firstAcceptanceReceiptStarted!: (key: string) => void;
  let releaseFirstAcceptanceReceipt!: () => void;
  let firstAcceptanceResponseStarted!: () => void;
  let releaseFirstAcceptanceResponse!: () => void;
  let projectBAcceptanceStarted!: () => void;
  let releaseProjectBAcceptance!: () => void;
  let replacementProposalStarted!: () => void;
  let releaseReplacementProposal!: () => void;
  const lostRequestReady = new Promise<void>((resolve) => {
    lostRequestStarted = resolve;
  });
  const lateRequestReady = new Promise<void>((resolve) => {
    lateRequestStarted = resolve;
  });
  const lostRequestGate = new Promise<void>((resolve) => {
    releaseLostRequest = resolve;
  });
  const lostOperationLookupReady = new Promise<void>((resolve) => {
    lostOperationLookupStarted = resolve;
  });
  const lostOperationLookupGate = new Promise<void>((resolve) => {
    releaseLostOperationLookup = resolve;
  });
  const lostOperationLookupComplete = new Promise<void>((resolve) => {
    lostOperationLookupFinished = resolve;
  });
  const lateRequestGate = new Promise<void>((resolve) => {
    releaseLateRequest = resolve;
  });
  const firstSceneRefreshReady = new Promise<void>((resolve) => {
    firstSceneRefreshStarted = resolve;
  });
  const firstSceneRefreshGate = new Promise<void>((resolve) => {
    releaseFirstSceneRefresh = resolve;
  });
  const firstAcceptanceReceiptReady = new Promise<string>((resolve) => {
    firstAcceptanceReceiptStarted = resolve;
  });
  const firstAcceptanceReceiptGate = new Promise<void>((resolve) => {
    releaseFirstAcceptanceReceipt = resolve;
  });
  const firstAcceptanceResponseReady = new Promise<void>((resolve) => {
    firstAcceptanceResponseStarted = resolve;
  });
  const firstAcceptanceResponseGate = new Promise<void>((resolve) => {
    releaseFirstAcceptanceResponse = resolve;
  });
  const projectBAcceptanceReady = new Promise<void>((resolve) => {
    projectBAcceptanceStarted = resolve;
  });
  const projectBAcceptanceGate = new Promise<void>((resolve) => {
    releaseProjectBAcceptance = resolve;
  });
  const replacementProposalReady = new Promise<void>((resolve) => {
    replacementProposalStarted = resolve;
  });
  const replacementProposalGate = new Promise<void>((resolve) => {
    releaseReplacementProposal = resolve;
  });
  let holdFirstSceneRefresh = false;
  let holdFirstAcceptanceReceipt = false;
  let holdFirstAcceptanceResponse = false;
  const acceptedSceneIds = ["accepted-scene", "recovered-scene"];
  const acceptedEnvelopes = new Map<string, AcceptedEnvelope>();
  const acceptanceReceipts = new Map<string, { status: "committed" } & AcceptedEnvelope>();
  const acceptances: AcceptanceRequest[] = [];
  const acceptanceTrace: Array<{ method: "GET" | "POST"; key: string }> = [];
  const initialProposal = {
    title: "Dawn lookout",
    summary: "The character pauses above the trees at first light.",
    theme: "Patient anticipation",
    fields: {
      activity: "watching the sunrise",
      location: "a quiet ridge",
      camera: "wide view",
      lighting: "soft dawn light",
      mood: "calm anticipation",
    },
  };
  const secondProposal = {
    title: "Moonlit path",
    summary: "The character follows fireflies along a quiet trail.",
    theme: "Curious calm",
    fields: {
      activity: "following fireflies",
      location: "a quiet forest trail",
      camera: "medium side view",
      lighting: "soft moonlight",
      mood: "curious calm",
    },
  };
  const recoveredRefinement = {
    status: "refinement",
    message: "The proposal reflects the new direction.",
    changes: { camera: "planner framing", location: "a misty ridge" },
  };
  const lateRefinement = {
    status: "refinement",
    message: "The project-scoped result was recovered.",
    changes: { camera: "late planner framing", location: "a foggy ridge" },
  };
  const replacementProposalResponse = {
    status: "proposals",
    message: "New proposal set recovered.",
    proposals: [
      {
        title: "Canopy clearing",
        summary: "A quiet clearing under the trees.",
        theme: null,
        fields: {
          activity: "standing quietly",
          location: "a forest clearing",
          camera: "replacement camera zero",
          lighting: "soft daylight",
          mood: "calm",
        },
      },
      {
        title: "Fern path",
        summary: "A narrow path between ferns.",
        theme: null,
        fields: {
          activity: "walking slowly",
          location: "a fern path",
          camera: "replacement camera one",
          lighting: "dappled shade",
          mood: "reflective",
        },
      },
    ],
  };

  page.on("request", (request) => {
    const path = new URL(request.url()).pathname;
    if (request.method() === "POST" && /\/scenes\/[^/]+\/generations$/.test(path)) {
      generationRequests.push(path);
    }
  });

  await openPlanningStudio(page);
  await page.getByLabel("Owner password").fill(process.env.E2E_OWNER_PASSWORD!);
  await page.getByRole("button", { name: "Sign in" }).click();
  await expect(page.getByRole("heading", { name: "Your Projects" })).toBeVisible();

  const firstProjectName = `Planning ${randomUUID()}`;
  await page.getByLabel("Project name").fill(firstProjectName);
  await page.getByRole("button", { name: "Create Project" }).click();
  await expect(page.getByRole("heading", { name: firstProjectName })).toBeVisible();

  const characterName = `Planner ${randomUUID().slice(0, 8)}`;
  await page.getByLabel("Character name").fill(characterName);
  await page.getByRole("button", { name: "Add attribute" }).click();
  await page.getByLabel("Attribute key 1").fill("Species");
  await page.getByLabel("Attribute value 1").fill("Fox");
  await page.getByLabel("Choose image").setInputFiles({
    name: "planning-reference.png",
    mimeType: "image/png",
    buffer: readFileSync(join(process.env.E2E_DATA_ROOT!, "reference.png")),
  });
  let uploadResponse = page.waitForResponse((response) =>
    response.request().method() === "POST" &&
    /\/api\/projects\/[^/]+\/reference-imports$/.test(new URL(response.url()).pathname),
  );
  await page.getByRole("button", { name: "Upload reference" }).click();
  let response = await uploadResponse;
  if (response.status() === 503 && response.headers()["retry-after"] === "1") {
    const checkStatus = page.getByRole("button", { name: "Check status" });
    await expect(checkStatus).toBeEnabled();
    await checkStatus.click();
    const retryImport = page.getByRole("button", { name: "Retry import" });
    await expect(retryImport).toBeEnabled();
    uploadResponse = page.waitForResponse((item) =>
      item.request().method() === "POST" &&
      /\/api\/projects\/[^/]+\/reference-imports$/.test(new URL(item.url()).pathname),
    );
    await retryImport.click();
    response = await uploadResponse;
  }
  expect(response.status()).toBe(201);
  await expect(page.getByRole("status")).toContainText("Imported planning-reference.png.");
  await page.locator('input[aria-label^="Use reference "]').first().check();
  await page.getByRole("button", { name: "Create character" }).click();

  const secondProjectName = `Other project ${randomUUID()}`;
  await page.getByLabel("Project name").fill(secondProjectName);
  const secondProjectResponse = page.waitForResponse((response) => {
    const url = new URL(response.url());
    return response.request().method() === "POST" && url.pathname === "/api/projects";
  });
  await page.getByRole("button", { name: "Create Project" }).click();
  const secondProjectId = (await secondProjectResponse).json().then(
    (created: { project_id: string }) => created.project_id,
  );
  await expect(page.getByRole("heading", { name: secondProjectName })).toBeVisible();
  await page.locator(".project-choice").filter({ hasText: firstProjectName }).click();

  await page.getByRole("textbox", { name: "Activity" }).fill(
    "standing beside the trail",
  );
  await page.getByRole("button", { name: "Save Revision" }).click();
  await expect(page.getByRole("heading", { name: "Scene · revision 1" })).toBeVisible();
  await page.locator("#scene-prompt-override").fill(
    "Previous Scene exact prompt override.",
  );

  await page.route("**/api/projects/*/characters/*/scene-planning", async (route) => {
    const request = route.request();
    const path = new URL(request.url()).pathname;
    if (request.method() !== "POST" || path.endsWith("/accept")) {
      await route.continue();
      return;
    }
    projectId = path.split("/")[3];
    planningRequests.push({
      key: request.headers()["idempotency-key"] ?? "",
      body: request.postDataJSON() as Record<string, unknown>,
    });
    if (planningRequests.length === 1) {
      await route.fulfill({
        status: 202,
        json: {
          accepted: true,
          operation: {
            job_id: "planning-job-1",
            status: "succeeded",
            response: {
              status: "proposals",
              message: "Choose a direction.",
              proposals: [initialProposal, secondProposal],
            },
          },
        },
      });
    } else if (
      planningRequests.length === 2 &&
      planningRequests[1].key === planningRequests[0].key
    ) {
      await route.fulfill({
        status: 200,
        json: {
          operation: {
            job_id: "planning-job-1",
            status: "succeeded",
            response: {
              status: "proposals",
              message: "Choose a direction.",
              proposals: [initialProposal, secondProposal],
            },
          },
        },
      });
  } else if (planningRequests.length === 3) {
      lostRequestStarted();
      await lostRequestGate;
      await route.fulfill({ status: 503, json: { detail: "Enqueue response was lost." } });
  } else if (planningRequests.length === 4) {
      await route.fulfill({
        status: 200,
        json: { operation: { job_id: "planning-job-2", status: "succeeded", response: recoveredRefinement } },
      });
  } else if (planningRequests.length === 5) {
      lateRequestStarted();
      await lateRequestGate;
      await route.fulfill({
        status: 200,
        json: { operation: { job_id: "planning-job-3", status: "succeeded", response: lateRefinement } },
      });
  } else if (planningRequests.length === 6) {
      await route.fulfill({
        status: 200,
        json: { operation: { job_id: "planning-job-3", status: "succeeded", response: lateRefinement } },
      });
  } else if (planningRequests.length === 7) {
      await route.fulfill({
        status: 422,
        json: {
          accepted: false,
          reason: "scene_planning_context_exceeded",
          input_tokens: 4096,
          input_limit: 3584,
        },
      });
  } else if (planningRequests.length === 8) {
      await route.fulfill({
        status: 200,
        json: {
          operation: {
            job_id: "planning-job-4",
            status: "failed",
            retry_eligible: false,
            response: null,
          },
        },
      });
  } else if (planningRequests.length === 9) {
      await route.fulfill({
        status: 200,
        json: {
          operation: {
            job_id: "planning-job-5",
            status: "succeeded",
            response: {
              status: "refused",
              reason: "Please revise the request before planning.",
            },
          },
        },
      });
  } else if (planningRequests.length === 10) {
      replacementProposalStarted();
      await replacementProposalGate;
      await route.fulfill({
        status: 200,
        json: {
          operation: {
            job_id: "planning-job-6",
            status: "succeeded",
            response: replacementProposalResponse,
          },
        },
      });
        } else if (planningRequests.length === 11) {
          await route.fulfill({
            status: 503,
            json: { detail: "The enqueue response was lost." },
          });
  } else if (planningRequests.length === 12) {
    await route.fulfill({
      status: 200,
      json: {
        accepted: true,
        replayed: true,
        operation: {
          job_id: "planning-job-6",
          status: "succeeded",
          response: replacementProposalResponse,
        },
      },
    });
  } else if (planningRequests.length === 13) {
      await route.fulfill({
        status: 200,
        json: {
          operation: {
            job_id: "planning-job-7",
            status: "failed",
            retry_eligible: true,
            response: null,
          },
        },
      });
    } else {
      await route.fulfill({ status: 500, json: { detail: "Unexpected planning replay." } });
    }
  });

  await page.route("**/api/projects/*/characters/*/scene-planning/operations/**", async (route) => {
    const path = new URL(route.request().url()).pathname;
    const segments = path.split("/");
    if (
      route.request().method() === "GET" &&
      segments.at(-1) === planningRequests[2]?.key
    ) {
      lostOperationLookupStarted();
      await lostOperationLookupGate;
      await route.fulfill({
        json: {
          operation: {
            job_id: "planning-job-2",
            status: "succeeded",
            response: recoveredRefinement,
          },
        },
      });
      lostOperationLookupFinished();
    } else if (
      route.request().method() === "GET" &&
      segments.at(-1) === planningRequests[9]?.key
    ) {
      await route.fulfill({
        json: {
          operation: {
            job_id: "planning-job-6",
            status: "succeeded",
            response: replacementProposalResponse,
          },
        },
      });
    } else if (route.request().method() === "GET" && segments.at(-1) === retryOperationKey) {
      await route.fulfill({
        json: {
          operation: {
            job_id: "planning-job-7",
            status: "queued",
            retry_eligible: false,
            response: null,
          },
        },
      });
    } else if (route.request().method() === "GET") {
      await route.fulfill({ status: 404, json: { detail: "scene planning operation not found" } });
    } else if (route.request().method() === "POST" && path.endsWith("/retry")) {
      retryAttempts += 1;
      retryOperationKey = segments.at(-2) ?? null;
      await route.fulfill({ status: 503, json: { detail: "Retry response was lost." } });
    } else {
      await route.continue();
    }
  });
  await page.route("**/api/projects/*/scene-operations/*", async (route) => {
    const path = new URL(route.request().url()).pathname;
    const key = path.split("/").at(-1) ?? "";
    if (path.split("/")[3] === projectId) acceptanceTrace.push({ method: "GET", key });
    if (holdFirstAcceptanceReceipt && path.split("/")[3] === projectId) {
      holdFirstAcceptanceReceipt = false;
      firstAcceptanceReceiptStarted(key);
      await firstAcceptanceReceiptGate;
      await route.fulfill({ status: 503, json: { detail: "Acceptance receipt was unavailable." } });
      return;
    }
    await route.fulfill({ json: acceptanceReceipts.get(key) ?? { status: "absent" } });
  });
  await page.route("**/api/projects/*/scenes", async (route) => {
    if (route.request().method() !== "GET") {
      await route.continue();
      return;
    }
    const requestedProjectId = new URL(route.request().url()).pathname.split("/")[3] ?? "";
    const response = await route.fetch();
    const projectScenes = await response.json();
    if (!Array.isArray(projectScenes)) {
      await route.fulfill({ response });
      return;
    }
    const listedSceneIds = new Set(
      projectScenes
        .map((item) => item?.scene?.scene_id)
        .filter((sceneId): sceneId is string => typeof sceneId === "string"),
    );
    const committedScenes = [...acceptedEnvelopes.values()].filter(
      ({ scene }) =>
        scene.project_id === requestedProjectId && !listedSceneIds.has(scene.scene_id),
    );
    await route.fulfill({ response, json: [...projectScenes, ...committedScenes] });
  });
  for (const sceneId of acceptedSceneIds) {
    await page.route(`**/api/projects/*/scenes/${sceneId}`, async (route) => {
      const envelope = acceptedEnvelopes.get(sceneId);
      if (route.request().method() === "GET" && envelope) {
        if (sceneId === acceptedSceneIds[0] && holdFirstSceneRefresh) {
          firstSceneRefreshStarted();
          await firstSceneRefreshGate;
        }
        await route.fulfill({ json: envelope });
      } else {
        await route.continue();
      }
    });
    await page.route(`**/api/projects/*/scenes/${sceneId}/revisions`, async (route) => {
      const envelope = acceptedEnvelopes.get(sceneId);
      await route.fulfill({ json: envelope ? [envelope.revision] : [] });
    });
    await page.route(`**/api/projects/*/scenes/${sceneId}/generations`, async (route) => {
      await route.fulfill({ json: [] });
    });
  }
  await page.route("**/api/projects/*/scene-planning/accept", async (route) => {
    const request = route.request();
    if (request.method() === "POST") {
    const acceptanceProjectId = new URL(request.url()).pathname.split("/")[3];
    if (acceptanceProjectId !== projectId) {
      projectBAcceptanceStarted();
      await projectBAcceptanceGate;
      await route.fulfill({ status: 503, json: { detail: "Project B acceptance response was lost." } });
      return;
    }
    const acceptance: AcceptanceRequest = {
        key: request.headers()["idempotency-key"] ?? "",
        body: request.postDataJSON() as Record<string, unknown>,
      };
    acceptances.push(acceptance);
    acceptanceTrace.push({ method: "POST", key: acceptance.key });
    const acceptanceIndex = acceptances.length - 1;
    const sceneId = acceptedSceneIds[acceptanceIndex];
    if (!sceneId) throw new Error("unexpected extra scene acceptance");
    const revisionId = `accepted-revision-${acceptanceIndex + 1}`;
    const body = acceptance.body;
      const createdAt = "2026-12-15T12:00:00Z";
      const revision = {
      revision_id: revisionId,
      scene_id: sceneId,
        project_id: projectId,
        revision_number: 1,
        created_at: createdAt,
        snapshot_digest: "a".repeat(64),
        character_binding: {
          project_id: projectId,
          character_id: body.character_id,
          revision_id: body.character_revision_id,
          revision_digest: "b".repeat(64),
        },
        activity: body.activity,
        location: body.location,
        camera: body.camera,
        lighting: body.lighting,
        mood: body.mood,
      };
    const envelope: AcceptedEnvelope = {
        scene: {
        scene_id: sceneId,
          project_id: projectId,
          created_at: createdAt,
        current_revision_id: revisionId,
        },
        revision,
        compiled_prompt: "A quiet fox scene.",
        preview_digest: null,
        effective_scene_snapshot: null,
        preview_error: null,
      };
    acceptedEnvelopes.set(sceneId, envelope);
    acceptanceReceipts.set(acceptance.key, { status: "committed", ...envelope });
    if (acceptanceIndex === 0 && holdFirstAcceptanceResponse) {
      firstAcceptanceResponseStarted();
      await firstAcceptanceResponseGate;
    }
    if (acceptanceIndex === 1) {
      await route.abort("connectionreset");
    } else {
      await route.fulfill({ status: 201, json: { accepted: true, ...envelope } });
    }
    } else {
      await route.continue();
    }
  });

  const planner = page.getByRole("region", { name: "Plan a scene" });
  const characterSelect = planner.getByRole("combobox").nth(0);
  await expect(characterSelect.locator("option")).toHaveCount(2);
  await characterSelect.selectOption({ index: 1 });
  const revisions = planner.getByRole("combobox").nth(1);
  await expect(revisions.locator("option")).toHaveCount(2);
  await revisions.selectOption({ index: 1 });
  await planner.getByLabel("Planning mode").selectOption("director");
  await planner.getByLabel("Creative brief").fill("Plan a gentle first-light scene.");
  await planner.getByRole("button", { name: "Start planning" }).click();
  await expect(planner.getByLabel("Scenario proposal")).toHaveValue("0");
  await expect(planner.locator("p").filter({ hasText: "Planner:" }).first()).toHaveText(
    "Planner: Choose a direction.",
  );
  await expect(planner.locator("p").filter({ hasText: '"status":"proposals"' })).toHaveCount(0);
  expect(planningRequests[0].body).toMatchObject({
    mode: "director",
    original_brief: "Plan a gentle first-light scene.",
    turns: [],
    active_proposal: null,
  });

  await planner.getByLabel("Scenario proposal").selectOption("1");
  await planner.getByRole("textbox", { name: "Camera" }).fill("creator framing on the second proposal");
  await page.evaluate((planningProjectId) => {
    const key = `scene-planning:v1:${planningProjectId}`;
    const saved = sessionStorage.getItem(key);
    if (!saved) throw new Error("Planning state was not saved before recovery.");
    const state = JSON.parse(saved);
    state.submittedResolved = false;
    sessionStorage.setItem(key, JSON.stringify(state));
  }, projectId);
  await page.reload();
  const restoredProposalPlanner = page.getByRole("region", { name: "Plan a scene" });
  await expect(restoredProposalPlanner.getByLabel("Scenario proposal")).toHaveValue("1");
  await expect(restoredProposalPlanner.getByRole("textbox", { name: "Camera" })).toHaveValue(
    "creator framing on the second proposal",
  );
  await expect.poll(() => planningRequests.length).toBe(2);
  expect(planningRequests[1].key).toBe(planningRequests[0].key);
  expect(planningRequests[1].body).toEqual(planningRequests[0].body);

  await restoredProposalPlanner.getByRole("textbox", { name: "Camera" }).fill("creator framing before the next turn");
  await restoredProposalPlanner.getByLabel("Your next instruction or answer").fill("Make the light feel golden.");
  await restoredProposalPlanner.getByRole("button", { name: "Send creator turn" }).click();
  await lostRequestReady;
  const serializedPlanningHistory = planningRequests[2].body.turns as Array<{
    role: string;
    content: string;
  }>;
  expect(serializedPlanningHistory.some((turn) => {
    if (turn.role !== "assistant") return false;
    const response = JSON.parse(turn.content) as Record<string, unknown>;
    return response.status === "proposals" && response.message === "Choose a direction.";
  })).toBe(true);
  await restoredProposalPlanner.getByRole("textbox", { name: "Camera" }).fill("creator framing after submission");
  await expect.poll(() => page.evaluate((id) => {
    const saved = sessionStorage.getItem(`scene-planning:v1:${id}`);
    return saved ? JSON.parse(saved).edits.camera : null;
  }, projectId)).toBe("creator framing after submission");
  releaseLostRequest();
  await lostOperationLookupReady;
  await page.locator(".project-choice").filter({ hasText: secondProjectName }).click();
  const otherPlannerDuringLostLookup = page.getByRole("region", { name: "Plan a scene" });
  await expect(otherPlannerDuringLostLookup).toBeVisible();
  releaseLostOperationLookup();
  await lostOperationLookupComplete;
  await page.waitForLoadState("networkidle");
  expect(planningRequests).toHaveLength(3);

  await page.reload();
  await expect(page.getByRole("heading", { name: secondProjectName })).toBeVisible();
  await page.locator(".project-choice").filter({ hasText: firstProjectName }).click();
  const recoveredPlanner = page.getByRole("region", { name: "Plan a scene" });
  await expect(recoveredPlanner.getByText("The proposal reflects the new direction.", { exact: true })).toBeVisible();
  await expect(recoveredPlanner.getByRole("textbox", { name: "Camera" })).toHaveValue("creator framing after submission");
  await expect(recoveredPlanner.getByRole("textbox", { name: "Location" })).toHaveValue("a misty ridge");
  expect(planningRequests[3].key).toBe(planningRequests[2].key);
  expect(planningRequests[3].body).toEqual(planningRequests[2].body);
  expect(planningRequests[2].body).toMatchObject({
    active_proposal: {
      title: "Moonlit path",
      camera: "medium side view",
    },
    creator_edits: { camera: "creator framing before the next turn" },
  });

  await recoveredPlanner.getByLabel("Your next instruction or answer").fill("Add a softer background.");
  await recoveredPlanner.getByRole("button", { name: "Send creator turn" }).click();
  await lateRequestReady;
  expect(planningRequests[4].body).toMatchObject({
    active_proposal: { camera: "creator framing before the next turn" },
    creator_edits: { camera: "creator framing after submission" },
  });
  await page.locator(".project-choice").filter({ hasText: secondProjectName }).click();
  const otherPlanner = page.getByRole("region", { name: "Plan a scene" });
  await expect(otherPlanner).toBeVisible();
  releaseLateRequest();
  await expect(otherPlanner).not.toContainText("The project-scoped result was recovered.");

  await page.locator(".project-choice").filter({ hasText: firstProjectName }).click();
  const returnedPlanner = page.getByRole("region", { name: "Plan a scene" });
  await expect(returnedPlanner.getByText("The project-scoped result was recovered.", { exact: true })).toBeVisible();
  expect(planningRequests[5].key).toBe(planningRequests[4].key);
  expect(planningRequests[5].body).toEqual(planningRequests[4].body);
  await expect(returnedPlanner.getByRole("textbox", { name: "Camera" })).toHaveValue("creator framing after submission");
  await expect(returnedPlanner.getByRole("textbox", { name: "Location" })).toHaveValue("a foggy ridge");

  holdFirstSceneRefresh = true;
  holdFirstAcceptanceResponse = true;
  holdFirstAcceptanceReceipt = true;
  const firstAcceptanceButton = returnedPlanner.getByRole("button", {
    name: "Accept proposal",
  });
  await firstAcceptanceButton.evaluate((button) => {
    button.click();
    button.click();
  });
  const heldAcceptanceKey = await firstAcceptanceReceiptReady;
  const pendingAcceptance = await page.evaluate((id) => {
    const saved = sessionStorage.getItem(`scene-planning:v1:${id}`);
    if (!saved) throw new Error("Pending acceptance state was not saved.");
    return JSON.parse(saved).pendingAcceptance as AcceptanceRequest;
  }, projectId);
  expect(pendingAcceptance.key).toBe(heldAcceptanceKey);
  await page.locator(".project-choice").filter({ hasText: secondProjectName }).click();
  await expect(page.getByRole("heading", { name: secondProjectName })).toBeVisible();
  const offscreenReceipt = page.waitForResponse((response) =>
    new URL(response.url()).pathname.endsWith(`/scene-operations/${heldAcceptanceKey}`) &&
    response.status() === 503,
  );
  releaseFirstAcceptanceReceipt();
  await (await offscreenReceipt).finished();
  await page.waitForLoadState("networkidle");
  expect(acceptances).toHaveLength(0);

  await page.locator(".project-choice").filter({ hasText: firstProjectName }).click();
  await firstAcceptanceResponseReady;
  expect(acceptances[0]).toEqual(pendingAcceptance);
  expect(acceptanceTrace.filter(({ key }) => key === heldAcceptanceKey).map(({ method }) => method))
    .toEqual(["GET", "GET", "POST"]);
  const projectBId = await secondProjectId;
  await page.evaluate((otherProjectId) => {
    sessionStorage.setItem(`scene-planning:v1:${otherProjectId}`, JSON.stringify({
      mode: "assisted",
      characterId: "",
      revisionId: "",
      brief: "",
      draftTurn: "",
      turns: [],
      response: null,
      proposals: [],
      selectedProposalIndex: null,
      proposalSourceOperationKey: null,
      edits: {},
      refinementFields: ["activity", "location", "camera", "lighting", "mood"],
      submitted: null,
      submittedResolved: false,
      pendingAcceptance: {
        key: "project-b-pending-acceptance",
        body: {
          character_id: "project-b-character",
          character_revision_id: "project-b-revision",
          source_operation_key: "project-b-proposal",
          proposal_index: 0,
          activity: null,
          location: null,
          camera: null,
          lighting: null,
          mood: null,
        },
      },
      operation: null,
      proposalRevisionId: null,
      acceptedProposalKeys: [],
    }));
  }, projectBId);
  expect(acceptances).toHaveLength(1);
  expect(acceptedEnvelopes.size).toBe(1);
  releaseFirstAcceptanceResponse();
  holdFirstAcceptanceResponse = false;
  await firstSceneRefreshReady;
  await page.locator(".project-choice").filter({ hasText: secondProjectName }).click();
  const projectBAcceptancePlanner = page.getByRole("region", { name: "Plan a scene" });
  await expect(projectBAcceptancePlanner).toBeVisible();
  await projectBAcceptanceReady;
  releaseFirstSceneRefresh();
  holdFirstSceneRefresh = false;
  await expect.poll(() => page.evaluate((otherProjectId) => {
    const saved = sessionStorage.getItem(`scene-planning:v1:${otherProjectId}`);
    if (!saved) return null;
    const state = JSON.parse(saved);
    return {
      pendingKey: state.pendingAcceptance?.key ?? null,
      acceptedProposalKeys: state.acceptedProposalKeys,
    };
  }, projectBId)).toEqual({
    pendingKey: "project-b-pending-acceptance",
    acceptedProposalKeys: [],
  });
  releaseProjectBAcceptance();
  await expect(projectBAcceptancePlanner.getByRole("alert")).toContainText(
    "Project B acceptance response was lost.",
  );
  await page.locator(".project-choice").filter({ hasText: firstProjectName }).click();
  const acceptedPlanner = page.getByRole("region", { name: "Plan a scene" });
  await expect(acceptedPlanner.getByRole("button", { name: "Scene accepted" })).toBeVisible();
  await expect(returnedPlanner.getByRole("button", { name: "Scene accepted" })).toBeVisible();
  await expect(page.getByRole("complementary", { name: "Saved Scenes" }).getByLabel("Saved Scenes")).toHaveValue(acceptedSceneIds[0]);
  await expect(page.getByRole("heading", { name: "Scene · revision 1" })).toBeVisible();
  await expect(page.getByRole("region", { name: "Scenes" }).getByRole("textbox", { name: "Camera" }).last())
    .toHaveValue(String(acceptances[0].body.camera));
  await expect(page.locator("#scene-prompt-override")).toHaveValue("");
  await expect(page.getByTestId("scene-effective-prompt")).toContainText("A quiet fox scene.");
  expect(acceptances).toHaveLength(1);
  expect(acceptances[0].key).toBeTruthy();
  expect(acceptances[0].body).toMatchObject({
    source_operation_key: planningRequests[0].key,
    proposal_index: 1,
    camera: "creator framing after submission",
    location: "a foggy ridge",
    mood: "curious calm",
  });

  await returnedPlanner.getByLabel("Scenario proposal").selectOption("0");
  const acceptDistinctProposal = returnedPlanner.getByRole("button", { name: "Accept proposal" });
  await expect(acceptDistinctProposal).toBeEnabled();
  await acceptDistinctProposal.click();
  await expect.poll(() => acceptances.length).toBe(2);
  await expect(returnedPlanner.getByRole("button", { name: "Reconcile acceptance" })).toBeVisible();
  await expect(returnedPlanner.getByRole("button", { name: "Reconcile acceptance" })).toBeEnabled();
  expect(acceptances).toHaveLength(2);
  expect(acceptances[1].key).not.toBe(acceptances[0].key);
  expect(acceptances[1].body).toMatchObject({
    source_operation_key: planningRequests[0].key,
    proposal_index: 0,
  });

  const planningRequestsBeforeAcceptanceRecovery = planningRequests.length;
  await page.evaluate((id) => {
    const key = `scene-planning:v1:${id}`;
    const saved = sessionStorage.getItem(key);
    if (!saved) throw new Error("Pending acceptance state was not saved.");
    const state = JSON.parse(saved);
    state.submittedResolved = false;
    sessionStorage.setItem(key, JSON.stringify(state));
  }, projectId);
  await page.reload();
  const recoveredAcceptancePlanner = page.getByRole("region", { name: "Plan a scene" });
  await expect(recoveredAcceptancePlanner.getByRole("button", { name: "Scene accepted" })).toBeVisible();
  await expect(page.getByRole("complementary", { name: "Saved Scenes" }).getByLabel("Saved Scenes"))
    .toHaveValue(acceptedSceneIds[1]);
  await expect(page.getByRole("heading", { name: "Scene · revision 1" })).toBeVisible();
  await expect(page.getByRole("region", { name: "Scenes" }).getByRole("textbox", { name: "Camera" }).last())
    .toHaveValue(String(acceptances[1].body.camera));
  await expect(page.getByTestId("scene-effective-prompt")).toContainText("A quiet fox scene.");
  expect(acceptances).toHaveLength(2);
  expect(
    acceptanceTrace
      .filter(({ key }) => key === acceptances[1].key)
      .map(({ method }) => method),
  ).toEqual(["GET", "POST", "GET"]);
  await expect.poll(() => planningRequests.length).toBe(planningRequestsBeforeAcceptanceRecovery);
  await recoveredAcceptancePlanner.getByLabel("Scenario proposal").selectOption("1");
  await expect(recoveredAcceptancePlanner.getByRole("button", { name: "Scene accepted" })).toBeVisible();
  await recoveredAcceptancePlanner.getByLabel("Scenario proposal").selectOption("0");
  await expect(recoveredAcceptancePlanner.getByRole("button", { name: "Scene accepted" })).toBeVisible();
  expect(generationRequests).toEqual([]);

  const rejectedInstruction = "Add every detail from the full novel.";
  await returnedPlanner.getByLabel("Your next instruction or answer").fill(rejectedInstruction);
  await returnedPlanner.getByRole("button", { name: "Send creator turn" }).click();
  await expect(returnedPlanner.getByRole("alert")).toContainText("planning context limit");
  await expect(returnedPlanner.getByLabel("Your next instruction or answer")).toHaveValue(
    rejectedInstruction,
  );

  const correctedInstruction = "Keep the scene quiet and simple.";
  await returnedPlanner.getByLabel("Your next instruction or answer").fill(correctedInstruction);
  await returnedPlanner.getByRole("button", { name: "Send creator turn" }).click();
  await expect(returnedPlanner.getByRole("status")).toContainText("Planning failed.");
  await expect(returnedPlanner.getByLabel("Your next instruction or answer")).toHaveValue(
    correctedInstruction,
  );
  const correctedTurns = planningRequests[7].body.turns as Array<{ role: string; content: string }>;
  expect(correctedTurns.at(-1)).toEqual({ role: "creator", content: correctedInstruction });
  expect(correctedTurns).not.toContainEqual({ role: "creator", content: rejectedInstruction });

  await returnedPlanner.getByLabel("Your next instruction or answer").fill("Try a different direction.");
  await returnedPlanner.getByRole("button", { name: "Send creator turn" }).click();
  await expect(returnedPlanner.getByRole("alert")).toContainText(
    "Please revise the request before planning.",
  );
  const nextTurns = planningRequests[8].body.turns as Array<{ role: string; content: string }>;
  expect(nextTurns.at(-1)).toEqual({ role: "creator", content: "Try a different direction." });
  expect(nextTurns).not.toContainEqual({ role: "creator", content: correctedInstruction });
  expect(nextTurns.length % 2).toBe(0);

  await returnedPlanner.getByLabel("Scenario proposal").selectOption("1");
  await returnedPlanner.getByRole("textbox", { name: "Camera" }).fill(
    "Creator edit before replacement.",
  );
  await returnedPlanner.getByLabel("Your next instruction or answer").fill("Create one more proposal.");
  await returnedPlanner.getByRole("button", { name: "Send creator turn" }).click();
  await replacementProposalReady;
  expect(planningRequests[9].body).toMatchObject({
    proposal_index: 1,
    creator_edits: { camera: "Creator edit before replacement." },
  });
  await returnedPlanner.getByRole("textbox", { name: "Camera" }).fill(
    "Creator edit while response pending.",
  );
  releaseReplacementProposal();
  await expect(returnedPlanner.getByLabel("Scenario proposal")).toHaveValue("0");
  await expect(returnedPlanner.getByText(
    "Saved edits belong to a different proposal and are not applied to this one.",
  )).toBeVisible();
  await expect(returnedPlanner.getByRole("textbox", { name: "Camera" })).toHaveValue(
    "replacement camera zero",
  );
  await expect(returnedPlanner.getByRole("button", { name: "Accept proposal" })).toBeDisabled();
  await returnedPlanner.getByLabel("Scenario proposal").selectOption("1");
  await expect(returnedPlanner.getByRole("textbox", { name: "Camera" })).toHaveValue(
    "replacement camera one",
  );
  await page.evaluate((id) => {
    const key = `scene-planning:v1:${id}`;
    const saved = sessionStorage.getItem(key);
    if (!saved) throw new Error("Replacement proposal state was not saved before recovery.");
    const state = JSON.parse(saved);
    state.submittedResolved = false;
    sessionStorage.setItem(key, JSON.stringify(state));
  }, projectId);
  await page.reload();
  const replacementPlanner = page.getByRole("region", { name: "Plan a scene" });
  await expect.poll(() => planningRequests.length).toBe(12);
  await expect.poll(() => page.evaluate((id) => {
    const saved = sessionStorage.getItem(`scene-planning:v1:${id}`);
    if (!saved) return null;
    const state = JSON.parse(saved);
    return { key: state.submitted?.key, resolved: state.submittedResolved };
  }, projectId)).toEqual({ key: planningRequests[9].key, resolved: true });
  await expect(replacementPlanner.getByText("Planner: New proposal set recovered.")).toBeVisible();
  expect(planningRequests[10].key).toBe(planningRequests[9].key);
  expect(planningRequests[10].body).toEqual(planningRequests[9].body);
  expect(planningRequests[11].key).toBe(planningRequests[10].key);
  expect(planningRequests[11].body).toEqual(planningRequests[10].body);
  await expect(replacementPlanner.getByLabel("Scenario proposal")).toHaveValue("1");
  await expect(replacementPlanner.getByRole("textbox", { name: "Camera" })).toHaveValue(
    "replacement camera one",
  );
  await expect(replacementPlanner.getByText(
    "Saved edits belong to a different proposal and are not applied to this one.",
  )).toBeVisible();
  await expect(replacementPlanner.getByText("Camera: Creator edit while response pending.")).toBeVisible();
  await expect(replacementPlanner.getByRole("button", { name: "Accept proposal" })).toBeDisabled();
  await replacementPlanner.getByRole("button", { name: "Apply saved edits to selected proposal" }).click();
  await expect(replacementPlanner.getByRole("textbox", { name: "Camera" })).toHaveValue(
    "Creator edit while response pending.",
  );
  await expect(replacementPlanner.getByRole("button", { name: "Accept proposal" })).toBeEnabled();
  await replacementPlanner.getByLabel("Scenario proposal").selectOption("0");
  await returnedPlanner.getByLabel("Your next instruction or answer").fill("Try retry recovery.");
  await returnedPlanner.getByRole("button", { name: "Send creator turn" }).click();
  await expect(returnedPlanner.getByRole("status")).toContainText("Planning failed.");
  await returnedPlanner.getByRole("button", { name: "Retry planning" }).click();
  await expect(returnedPlanner.getByRole("button", { name: "Reconcile planning" })).toBeVisible();
  await expect(returnedPlanner.getByRole("button", { name: "Retry planning" })).toHaveCount(0);
  await expect(returnedPlanner.getByRole("button", { name: "Send creator turn" })).toBeDisabled();
  await expect(returnedPlanner.getByLabel("Your next instruction or answer")).toHaveValue(
    "Try retry recovery.",
  );
  await expect(returnedPlanner.getByLabel("Your next instruction or answer")).toBeDisabled();
  const retryState = await page.evaluate((id) => {
    const saved = sessionStorage.getItem(`scene-planning:v1:${id}`);
    return saved ? JSON.parse(saved) : null;
  }, projectId);
  expect(retryState.submitted.key).toBe(retryOperationKey);
  expect(retryState.submitted.body.turns.at(-1)).toEqual({
    role: "creator",
    content: "Try retry recovery.",
  });
  expect(retryState.draftTurn).toBe("Try retry recovery.");
  expect(retryAttempts).toBe(1);
  expect(retryOperationKey).toBe(planningRequests[12].key);
  expect(planningRequests).toHaveLength(13);

  expect(generationRequests).toEqual([]);

  await page.evaluate((id) => {
    sessionStorage.setItem(`scene-planning:v1:${id}`, JSON.stringify({
      mode: "director",
      characterId: "tampered-character",
      revisionId: "tampered-revision",
      brief: "stale state",
      turns: "not a turn list",
      proposals: [null],
      selectedProposalIndex: 0,
      submitted: { key: "incomplete" },
    }));
  }, projectId);
  await page.reload();
  const cleanPlanner = page.getByRole("region", { name: "Plan a scene" });
  await expect(cleanPlanner.getByLabel("Planning character")).toHaveValue("");
  await expect(cleanPlanner.getByLabel("Creative brief")).toHaveValue("");
});

async function createRecoveryCharacter(page: Page, enabled = () => true) {
  await openPlanningStudio(page, enabled);
  await page.getByLabel("Owner password").fill(process.env.E2E_OWNER_PASSWORD!);
  await page.getByRole("button", { name: "Sign in" }).click();
  await expect(page.getByRole("heading", { name: "Your Projects" })).toBeVisible();

  const projectName = `Planning recovery ${randomUUID()}`;
  await page.getByLabel("Project name").fill(projectName);
  await page.getByRole("button", { name: "Create Project" }).click();
  await expect(page.getByRole("heading", { name: projectName })).toBeVisible();

  const characterName = `Recovery fox ${randomUUID().slice(0, 8)}`;
  await page.getByLabel("Character name").fill(characterName);
  await page.getByRole("button", { name: "Add attribute" }).click();
  await page.getByLabel("Attribute key 1").fill("Species");
  await page.getByLabel("Attribute value 1").fill("Fox");
  await page.getByLabel("Choose image").setInputFiles({
    name: "planning-recovery-reference.png",
    mimeType: "image/png",
    buffer: readFileSync(join(process.env.E2E_DATA_ROOT!, "reference.png")),
  });
  let uploadResponse = page.waitForResponse((response) =>
    response.request().method() === "POST" &&
    /\/api\/projects\/[^/]+\/reference-imports$/.test(new URL(response.url()).pathname),
  );
  await page.getByRole("button", { name: "Upload reference" }).click();
  let response = await uploadResponse;
  if (response.status() === 503 && response.headers()["retry-after"] === "1") {
    const checkStatus = page.getByRole("button", { name: "Check status" });
    await expect(checkStatus).toBeEnabled();
    await checkStatus.click();
    const retryImport = page.getByRole("button", { name: "Retry import" });
    await expect(retryImport).toBeEnabled();
    uploadResponse = page.waitForResponse((item) =>
      item.request().method() === "POST" &&
      /\/api\/projects\/[^/]+\/reference-imports$/.test(new URL(item.url()).pathname),
    );
    await retryImport.click();
    response = await uploadResponse;
  }
  expect(response.status()).toBe(201);
  await expect(page.getByRole("status")).toContainText(
    "Imported planning-recovery-reference.png.",
  );
  await page.locator('input[aria-label^="Use reference "]').first().check();
  await page.getByRole("button", { name: "Create character" }).click();
}

for (const [outcome, draft, expected] of [
  ["succeeded", "Beside the lake instead.", "Beside the lake instead."],
  ["failed", "Beside the lake instead.", "Beside the lake instead."],
  ["succeeded", "In a clearing.", ""],
  ["failed", "", ""],
] as const) {
  test(`retry settles the original turn as ${outcome} with draft "${draft}"`, async ({
    page, baseURL,
  }) => {
    const origin = new URL(baseURL!).origin;
    await page.route("**/*", (route) => new URL(route.request().url()).origin === origin
      ? route.continue() : route.abort("blockedbyclient"));
    await createRecoveryCharacter(page);
    let projectId = "";
    const keys: string[] = [];
    const retries: string[] = [];
    const clarification = (question: string) => ({
      status: "clarification", message: "One detail needed.", question,
    });
    await page.route("**/scene-planning", async (route) => {
      projectId = new URL(route.request().url()).pathname.split("/")[3];
      keys.push(route.request().headers()["idempotency-key"]);
      const operation = keys.length === 1
        ? { status: "succeeded", response: clarification("Where is the fox?") }
        : { status: "failed", retry_eligible: true, response: null };
      await route.fulfill({ json: { accepted: true, operation } });
    });
    const receipt = {
      job_id: "retried-planning-job",
      status: outcome,
      max_attempts: 2,
      retry_eligible: false,
      request_digest: "d".repeat(64),
      marker: { mode: "assisted", intent_sha256: "e".repeat(64) },
      response: outcome === "succeeded" ? clarification("What time of day?") : null,
    };
    await page.route("**/scene-planning/operations/*/retry", async (route) => {
      retries.push(new URL(route.request().url()).pathname.split("/").at(-2)!);
      await route.fulfill({ json: { operation: receipt } });
    });

    const planner = page.getByRole("region", { name: "Plan a scene" });
    await planner.getByLabel("Planning character").selectOption({ index: 1 });
    await planner.getByRole("combobox").nth(1).selectOption({ index: 1 });
    await planner.getByLabel("Creative brief").fill("Plan a scene with a fox.");
    await planner.getByRole("button", { name: "Start planning" }).click();
    const instruction = planner.getByLabel("Your next instruction or answer");
    await instruction.fill("In a clearing.");
    await planner.getByRole("button", { name: "Send creator turn" }).click();
    await expect(instruction).toHaveValue("In a clearing.");
    const failedInstruction = planner.getByTestId("failed-planning-instruction");
    if (outcome === "succeeded") {
      await expect(failedInstruction).toHaveCount(1);
      await page.evaluate((id) => {
        const storageKey = `scene-planning:v1:${id}`;
        const saved = JSON.parse(sessionStorage.getItem(storageKey)!);
        saved.failedInstructions.push({
          operationKey: "unrelated-failed-operation",
          content: "Keep this unrelated failed instruction.",
        });
        sessionStorage.setItem(storageKey, JSON.stringify(saved));
      }, projectId);
      await page.reload();
      await expect(failedInstruction).toHaveCount(2);
    }
    await instruction.fill(draft);
    await planner.getByRole("button", { name: "Retry planning" }).click();
    await expect(planner.getByRole("status")).toContainText(
      outcome === "succeeded" ? "What time of day?" : "Revise the request",
    );
    await expect(instruction).toHaveValue(expected);
    if (outcome === "succeeded") {
      await expect(failedInstruction).toHaveCount(1);
      await expect(failedInstruction).toHaveText(
        "Earlier instruction with no response: Keep this unrelated failed instruction.",
      );
    }
    await expect.poll(() => page.evaluate((id) => {
      const saved = JSON.parse(sessionStorage.getItem(`scene-planning:v1:${id}`)!);
      return { key: saved.submitted.key, operation: saved.operation };
    }, projectId)).toEqual({ key: keys[1], operation: receipt });
    await page.reload();
    await expect(instruction).toHaveValue(expected);
    if (outcome === "succeeded") {
      await expect(failedInstruction).toHaveCount(1);
      await expect(failedInstruction).toHaveText(
        "Earlier instruction with no response: Keep this unrelated failed instruction.",
      );
    }
    expect(keys).toHaveLength(2);
    expect(retries).toEqual([keys[1]]);
  });
}

const woodlandResponse = {
  status: "proposals",
  message: "Choose a scene.",
  proposals: [{
    title: "Fox", summary: "A woodland scene.", theme: null,
    fields: { activity: "standing", location: "forest", camera: "wide", lighting: null, mood: "calm" },
  }],
};

test("accepted proposal marks later creator and planner changes as unsaved after reload", async ({
  page, baseURL,
}) => {
  const origin = new URL(baseURL!).origin;
  await page.route("**/*", (route) => new URL(route.request().url()).origin === origin
    ? route.continue() : route.abort("blockedbyclient"));
  await createRecoveryCharacter(page);

  const planningRequests: PlanningRequest[] = [];
  const acceptances: AcceptanceRequest[] = [];
  const sceneId = "saved-planning-scene";
  let projectId = "";
  let acceptedEnvelope: AcceptedEnvelope | null = null;
  const initialResponse = {
    status: "proposals",
    message: "Choose a scene.",
    proposals: [{
      title: "Fox", summary: "A woodland scene.", theme: null,
      fields: {
        activity: "standing", location: "forest", camera: "wide",
        lighting: "soft daylight", mood: "calm",
      },
    }],
  };
  await page.route("**/scene-planning", async (route) => {
    const request = route.request();
    projectId = new URL(request.url()).pathname.split("/")[3];
    planningRequests.push({
      key: request.headers()["idempotency-key"] ?? "",
      body: request.postDataJSON(),
    });
    const response = planningRequests.length === 1
      ? initialResponse
      : {
        status: "refinement",
        message: "The planner changed the activity.",
        changes: { activity: "walking among the trees" },
      };
    await route.fulfill({ json: { accepted: true, operation: { status: "succeeded", response } } });
  });
  await page.route("**/scene-operations/*", (route) =>
    route.fulfill({ json: { status: "absent" } }));
  await page.route("**/scene-planning/accept", async (route) => {
    const request = route.request();
    const body = request.postDataJSON() as Record<string, unknown>;
    acceptances.push({
      key: request.headers()["idempotency-key"] ?? "",
      body,
    });
    const createdAt = "2026-12-22T12:00:00Z";
    const revisionId = "saved-planning-revision";
    const scene = {
      scene_id: sceneId,
      project_id: projectId,
      created_at: createdAt,
      current_revision_id: revisionId,
    };
    const revision = {
      revision_id: revisionId,
      scene_id: sceneId,
      project_id: projectId,
      revision_number: 1,
      created_at: createdAt,
      snapshot_digest: "a".repeat(64),
      character_binding: {
        project_id: projectId,
        character_id: body.character_id,
        revision_id: body.character_revision_id,
        revision_digest: "b".repeat(64),
      },
      activity: body.activity,
      location: body.location,
      camera: body.camera,
      lighting: body.lighting,
      mood: body.mood,
    };
    acceptedEnvelope = {
      scene, revision, compiled_prompt: "A quiet woodland scene.",
      preview_digest: null, effective_scene_snapshot: null, preview_error: null,
    };
    await route.fulfill({ status: 201, json: { accepted: true, ...acceptedEnvelope } });
  });
  await page.route("**/api/projects/*/scenes", async (route) => {
    if (route.request().method() !== "GET") return route.continue();
    await route.fulfill({ json: acceptedEnvelope ? [acceptedEnvelope] : [] });
  });
  await page.route("**/api/projects/*/scenes/saved-planning-scene", async (route) => {
    if (acceptedEnvelope) await route.fulfill({ json: acceptedEnvelope });
    else await route.fulfill({ status: 404, json: { detail: "Scene not found." } });
  });
  await page.route("**/api/projects/*/scenes/saved-planning-scene/revisions", async (route) =>
    route.fulfill({ json: acceptedEnvelope ? [acceptedEnvelope.revision] : [] }));
  await page.route("**/api/projects/*/scenes/saved-planning-scene/generations", async (route) =>
    route.fulfill({ json: [] }));

  const planner = page.getByRole("region", { name: "Plan a scene" });
  await planner.getByLabel("Planning character").selectOption({ index: 1 });
  await planner.getByLabel("Character revision").selectOption({ index: 1 });
  await planner.getByLabel("Creative brief").fill("A quiet woodland scene.");
  await planner.getByRole("button", { name: "Start planning" }).click();
  await planner.getByRole("button", { name: "Accept proposal" }).click();
  await expect(planner.getByRole("button", { name: "Scene accepted" })).toBeVisible();
  expect(acceptances).toHaveLength(1);

  const camera = planner.getByRole("textbox", { name: "Camera" });
  await camera.fill("A closer view through the trees.");
  const unsaved = planner.getByText(
    "This Scene was saved with earlier values. Changes in this proposal are unsaved. Use Saved Scenes to select the saved Scene and save a revision.",
  );
  await expect(unsaved).toBeVisible();
  await expect(
    page.getByRole("complementary", { name: "Saved Scenes" }).getByLabel("Saved Scenes"),
  ).toHaveValue(sceneId);
  await page.reload();

  const recoveredPlanner = page.getByRole("region", { name: "Plan a scene" });
  await expect(recoveredPlanner.getByText(
    "This Scene was saved with earlier values. Changes in this proposal are unsaved. Use Saved Scenes to select the saved Scene and save a revision.",
  )).toBeVisible();
  await expect(recoveredPlanner.getByRole("textbox", { name: "Camera" }))
    .toHaveValue("A closer view through the trees.");
  await expect(recoveredPlanner.getByRole("button", { name: "Scene accepted" })).toBeDisabled();

  await recoveredPlanner.getByRole("textbox", { name: "Camera" }).fill("wide");
  await expect(recoveredPlanner.getByText(
    "This Scene was saved with earlier values. Changes in this proposal are unsaved. Use Saved Scenes to select the saved Scene and save a revision.",
  )).toHaveCount(0);
  await expect(recoveredPlanner.getByRole("textbox", { name: "Camera" })).toHaveValue("wide");
  await expect(recoveredPlanner.getByLabel("Your next instruction or answer")).toHaveValue("");

  await recoveredPlanner.getByLabel("Your next instruction or answer").fill("Add a little rain.");
  await recoveredPlanner.getByRole("button", { name: "Send creator turn" }).click();
  await expect(recoveredPlanner.getByText(
    "This Scene was saved with earlier values. Changes in this proposal are unsaved. Use Saved Scenes to select the saved Scene and save a revision.",
  )).toBeVisible();
  await expect(recoveredPlanner.getByRole("textbox", { name: "Activity" }))
    .toHaveValue("walking among the trees");
  expect(planningRequests).toHaveLength(2);
  expect(planningRequests[1]?.body).toMatchObject({
    proposal_source_operation_key: planningRequests[0]?.key,
    proposal_index: 0,
    creator_edits: { camera: "wide" },
  });
  expect(acceptances).toHaveLength(1);
  expect(acceptances[0]?.key).toBeTruthy();
  await expect(
    page.getByRole("complementary", { name: "Saved Scenes" }).getByLabel("Saved Scenes"),
  ).toHaveValue(sceneId);
});

test("planning excludes server-blank input from saved turns and preserves nonblank edits", async ({
  page, baseURL,
}) => {
  const origin = new URL(baseURL!).origin;
  await page.route("**/*", (route) => new URL(route.request().url()).origin === origin
    ? route.continue() : route.abort("blockedbyclient"));
  await createRecoveryCharacter(page);
  const bodies: Record<string, unknown>[] = [];
  await page.route("**/scene-planning", async (route) => {
    bodies.push(route.request().postDataJSON());
    await route.fulfill({ json: { accepted: true, operation: {
      status: "succeeded", response: woodlandResponse,
    } } });
  });
  const planner = page.getByRole("region", { name: "Plan a scene" });
  await planner.getByLabel("Planning character").selectOption({ index: 1 });
  await planner.getByLabel("Character revision").selectOption({ index: 1 });
  const brief = planner.getByLabel("Creative brief");
  await brief.fill("\u0085");
  await expect(planner.getByRole("button", { name: "Start planning" })).toBeDisabled();
  expect(bodies).toHaveLength(0);
  await brief.fill("\ufeff");
  await expect(planner.getByRole("button", { name: "Start planning" })).toBeEnabled();
  const original = " \u0085A woodland scene. ";
  await brief.fill(original);
  await planner.getByRole("button", { name: "Start planning" }).click();
  const camera = planner.getByRole("textbox", { name: "Camera" });
  await camera.fill("\u0085");
  await expect(camera).toHaveValue("");
  const mood = "  quiet\u0085 ";
  await planner.getByRole("textbox", { name: "Mood" }).fill(mood);
  const instruction = planner.getByLabel("Your next instruction or answer");
  await instruction.fill("\u001c\u001f");
  const send = planner.getByRole("button", { name: "Send creator turn" });
  await expect(send).toBeDisabled();
  expect(bodies).toHaveLength(1);
  await instruction.fill("  Move closer.  ");
  await send.click();
  await expect.poll(() => bodies.length).toBe(2);
  expect(bodies[1]).toMatchObject({
    original_brief: original,
    creator_edits: { camera: null, mood },
    turns: [expect.objectContaining({ role: "assistant" }), { role: "creator", content: "Move closer." }],
  });
});

for (const conflict of [
  {
    name: "locked Camera",
    detail: "effective scene field 'camera' conflicts with a locked character value",
    message: "Clear Camera or enter the locked value",
  },
  { name: "stale revision", detail: "CharacterRevision head has changed" },
  { name: "operation key", detail: "Idempotency key was already used for different scene intent" },
  { name: "unknown field", detail: "effective scene field 'other' conflicts with a locked character value" },
]) {
  test(`acceptance conflict preserves edits and explains ${conflict.name}`, async ({ page, baseURL }) => {
    const origin = new URL(baseURL!).origin;
    await page.route("**/*", (route) => new URL(route.request().url()).origin === origin
      ? route.continue() : route.abort("blockedbyclient"));
    await createRecoveryCharacter(page);
    let projectId = "";
    const posts: string[] = [];
    await page.route("**/scene-planning", (route) => {
      projectId = new URL(route.request().url()).pathname.split("/")[3];
      return route.fulfill({ json: {
        accepted: true, operation: { status: "succeeded", response: woodlandResponse },
      } });
    });
    await page.route("**/scene-operations/*", (route) =>
      route.fulfill({ json: { status: "absent" } }));
    await page.route("**/scene-planning/accept", (route) => {
      posts.push(route.request().postDataJSON().camera);
      return route.fulfill({ status: 409, json: { accepted: false, detail: conflict.detail } });
    });

    const planner = page.getByRole("region", { name: "Plan a scene" });
    await planner.getByLabel("Planning character").selectOption({ index: 1 });
    await planner.getByLabel("Character revision").selectOption({ index: 1 });
    await planner.getByLabel("Creative brief").fill("A woodland scene.");
    await planner.getByRole("button", { name: "Start planning" }).click();
    const camera = planner.getByRole("textbox", { name: "Camera" });
    const draft = planner.getByLabel("Your next instruction or answer");
    await camera.fill("Wide shot");
    await draft.fill("Keep the trees in view.");
    const accept = planner.getByRole("button", { name: "Accept proposal" });
    await accept.click();
    const alert = planner.getByRole("alert");
    const fallback = "pinned revision is stale or the request conflicts with a saved operation";
    await expect(alert).toContainText(conflict.message ?? fallback);
    if (conflict.message) await expect(alert).not.toContainText(fallback);
    await expect(alert).not.toContainText(conflict.detail);
    await expect(accept).toBeEnabled();
    await expect(camera).toHaveValue("Wide shot");
    await expect(draft).toHaveValue("Keep the trees in view.");
    const saved = await page.evaluate((id) =>
      JSON.parse(sessionStorage.getItem("scene-planning:v1:" + id)!), projectId);
    expect(saved.pendingAcceptance).toBeNull();
    expect(saved.edits.camera).toBe("Wide shot");
    expect(saved.draftTurn).toBe("Keep the trees in view.");
    expect(posts).toEqual(["Wide shot"]);
  });
}

test("unresolved acceptance blocks retry of a failed refinement and keeps both keys", async ({
  page, baseURL,
}) => {
  const origin = new URL(baseURL!).origin;
  await page.route("**/*", (route) => new URL(route.request().url()).origin === origin
    ? route.continue() : route.abort("blockedbyclient"));
  await createRecoveryCharacter(page);
  const keys: string[] = [];
  const accepts: string[] = [];
  let projectId = "";
  let retries = 0;
  await page.route("**/scene-planning", async (route) => {
    projectId = new URL(route.request().url()).pathname.split("/")[3];
    keys.push(route.request().headers()["idempotency-key"]);
    const operation = keys.length === 1 ? {
      status: "succeeded", response: woodlandResponse,
    } : { status: "failed", retry_eligible: true, response: null };
    await route.fulfill({ json: { accepted: true, operation } });
  });
  await page.route("**/scene-planning/operations/*/retry", async (route) => {
    retries++;
    await route.fulfill({ json: { operation: { status: "queued" } } });
  });
  await page.route("**/scene-planning/accept", async (route) => {
    accepts.push(route.request().headers()["idempotency-key"]);
    await route.abort();
  });
  const lookups: string[] = [];
  await page.route("**/scene-operations/*", (route) => {
    lookups.push(new URL(route.request().url()).pathname.split("/").at(-1)!);
    return lookups.length === 1
      ? route.fulfill({ json: { status: "absent" } })
      : route.fulfill({ status: 503 });
  });
  const planner = page.getByRole("region", { name: "Plan a scene" });
  await planner.getByLabel("Planning character").selectOption({ index: 1 });
  await planner.getByLabel("Character revision").selectOption({ index: 1 });
  await planner.getByLabel("Creative brief").fill("A woodland scene.");
  await planner.getByRole("button", { name: "Start planning" }).click();
  await planner.getByLabel("Your next instruction or answer").fill("Move closer.");
  await planner.getByRole("button", { name: "Send creator turn" }).click();
  const retry = planner.getByRole("button", { name: "Retry planning" });
  await expect(retry).toBeEnabled();
  await planner.getByRole("button", { name: "Accept proposal" }).click();
  const reconcile = planner.getByRole("button", { name: "Reconcile acceptance" });
  await expect(reconcile).toBeEnabled();
  await expect(retry).toBeDisabled();
  await reconcile.click();
  await expect(reconcile).toBeEnabled();
  await expect(retry).toBeDisabled();
  expect(keys).toHaveLength(2);
  expect(accepts).toHaveLength(1);
  expect(lookups).toEqual([accepts[0], accepts[0]]);
  expect(retries).toBe(0);
  const saved = await page.evaluate((id) =>
    JSON.parse(sessionStorage.getItem("scene-planning:v1:" + id)!), projectId);
  expect(saved.submitted.key).toBe(keys[1]);
  expect(saved.pendingAcceptance.key).toBe(accepts[0]);
  expect(saved.pendingAcceptance.body.source_operation_key).toBe(keys[0]);
});

test("initial retry keeps the original brief separate from an unsent replacement", async ({
  page, baseURL,
}) => {
  const origin = new URL(baseURL!).origin;
  await page.route("**/*", (route) => new URL(route.request().url()).origin === origin
    ? route.continue() : route.abort("blockedbyclient"));
  await createRecoveryCharacter(page);
  const starts: PlanningRequest[] = [];
  const retries: string[] = [];
  const original = "  Plan a quiet forest scene.  ";
  const replacement = "  A different scene at the harbor.  ";
  const question = { status: "clarification", message: "Forest scene.", question: "Which trees?" };
  await page.route("**/scene-planning", async (route) => {
    const request = route.request();
    starts.push({ key: request.headers()["idempotency-key"], body: request.postDataJSON() });
    const operation = starts.length === 1
      ? { status: "failed", retry_eligible: true, response: null }
      : { status: "succeeded", response: woodlandResponse };
    await route.fulfill({ json: { accepted: true, operation } });
  });
  await page.route("**/scene-planning/operations/*/retry", async (route) => {
    retries.push(new URL(route.request().url()).pathname.split("/").at(-2)!);
    await route.fulfill({ json: { operation: {
      status: "succeeded", retry_eligible: false, response: question,
    } } });
  });

  const planner = page.getByRole("region", { name: "Plan a scene" });
  await planner.getByLabel("Planning character").selectOption({ index: 1 });
  await planner.getByLabel("Character revision").selectOption({ index: 1 });
  const brief = planner.getByLabel("Creative brief");
  await brief.fill(original);
  await planner.getByRole("button", { name: "Start planning" }).click();
  const retry = planner.getByRole("button", { name: "Retry planning" });
  await expect(retry).toBeEnabled();
  await brief.fill(replacement);
  await retry.click();
  await expect(planner.getByRole("status")).toHaveText(question.question);
  await page.reload();
  const instruction = planner.getByLabel("Your next instruction or answer");
  await expect(instruction).toHaveValue("");
  await instruction.fill("Pines.");
  await planner.getByRole("button", { name: "Send creator turn" }).click();
  await expect(planner.getByLabel("Scenario proposal")).toHaveValue("0");
  expect(starts).toHaveLength(2);
  expect(retries).toEqual([starts[0].key]);
  expect(starts[0].body.original_brief).toBe(original);
  expect(starts[1].body).toMatchObject({
    original_brief: original,
    turns: [
      { role: "assistant", content: JSON.stringify(question), operation_key: starts[0].key },
      { role: "creator", content: "Pines." },
    ],
  });
  expect(JSON.stringify(starts)).not.toContain(replacement.trim());
  await expect(planner.getByLabel("Unsent replacement brief")).toHaveValue(replacement);
});

/** Build the client-visible marker; the web API removes `creator_edits` from receipts. */
function retryableFailureForRequest(input: {
  key: string;
  projectId: string;
  characterId: string;
  characterRevisionId: string;
  mode: "assisted" | "director";
  body: unknown;
}) {
  const digest = (value: string) => createHash("sha256").update(value, "utf8").digest("hex");
  const serializedBody = JSON.stringify(input.body) ?? "null";
  return {
    job_id: "retryable-planning-job",
    status: "failed",
    retry_eligible: true,
    request_digest: digest(`${input.key}:${serializedBody}`),
    marker: {
      version: 2,
      project_id: input.projectId,
      character_id: input.characterId,
      character_revision_id: input.characterRevisionId,
      character_revision_digest: digest(`revision:${input.projectId}:${input.characterId}:${input.characterRevisionId}`),
      mode: input.mode,
      operation_key_sha256: digest(input.key),
      intent_sha256: digest(serializedBody),
      proposal_source_operation_key_sha256: null,
      proposal_index: null,
      allowed_fields: [],
    },
    response: null,
  };
}

test("a definite retry rejection restores the matching retryable failure", async ({
  page, baseURL,
}) => {
  const origin = new URL(baseURL!).origin;
  await page.route("**/*", (route) => new URL(route.request().url()).origin === origin
    ? route.continue() : route.abort("blockedbyclient"));
  await createRecoveryCharacter(page);
  const starts: PlanningRequest[] = [];
  const retryKeys: string[] = [];
  const receiptKeys: string[] = [];
  let projectId = "";
  let originalFailure: ReturnType<typeof retryableFailureForRequest> | null = null;
  await page.route("**/scene-planning", async (route) => {
    const request = route.request();
    const pathParts = new URL(request.url()).pathname.split("/");
    projectId = pathParts[3];
    const characterId = pathParts[5];
    const key = request.headers()["idempotency-key"]!;
    const body = request.postDataJSON() as {
      character_revision_id: string;
      mode: "assisted" | "director";
    };
    starts.push({
      key,
      body: request.postDataJSON(),
    });
    originalFailure = retryableFailureForRequest({
      key,
      projectId,
      characterId,
      characterRevisionId: body.character_revision_id,
      mode: body.mode,
      body,
    });
    await route.fulfill({ json: { accepted: true, operation: originalFailure } });
  });
  await page.route("**/scene-planning/operations/*/retry", async (route) => {
    const key = new URL(route.request().url()).pathname.split("/").at(-2)!;
    retryKeys.push(key);
    if (retryKeys.length === 1) {
      await route.fulfill({
        status: 409,
        json: { detail: "scene planning operation is not retryable" },
      });
    } else {
      if (!originalFailure) throw new Error("Initial planning receipt was not recorded.");
      await route.fulfill({
        json: { operation: { ...originalFailure, status: "queued", retry_eligible: false } },
      });
    }
  });
  await page.route("**/scene-planning/operations/*", async (route) => {
    if (route.request().method() !== "GET") {
      await route.continue();
      return;
    }
    receiptKeys.push(new URL(route.request().url()).pathname.split("/").at(-1)!);
    if (receiptKeys.length === 1) {
      await route.fulfill({
        status: 503,
        json: { detail: "temporary receipt lookup failure" },
      });
      return;
    }
    if (!originalFailure) throw new Error("Initial planning receipt was not recorded.");
    await route.fulfill({ json: { operation: originalFailure } });
  });

  const planner = page.getByRole("region", { name: "Plan a scene" });
  await planner.getByLabel("Planning character").selectOption({ index: 1 });
  await planner.getByLabel("Character revision").selectOption({ index: 1 });
  await planner.getByLabel("Creative brief").fill("Plan a quiet forest scene.");
  await planner.getByRole("button", { name: "Start planning" }).click();
  const retry = planner.getByRole("button", { name: "Retry planning" });
  await expect(retry).toBeEnabled();
  const creativeBrief = planner.getByLabel("Creative brief");
  await creativeBrief.fill("Keep this replacement brief.");

  await retry.click();
  const reconcile = planner.getByRole("button", { name: "Reconcile planning" });
  await expect(reconcile).toBeEnabled();
  await expect(retry).toHaveCount(0);
  await expect(planner.getByRole("alert")).toContainText("Retry outcome is unknown.");
  expect(starts).toHaveLength(1);
  expect(retryKeys).toEqual([starts[0].key]);
  expect(receiptKeys).toEqual([starts[0].key]);
  const expectedFailure = originalFailure!;
  const pending = await page.evaluate((id) => {
    return JSON.parse(sessionStorage.getItem("scene-planning:v1:" + id)!);
  }, projectId);
  expect(pending.submittedResolved).toBe(false);
  expect(pending.retryPending).toBe(true);
  expect(pending.operation).toBeNull();
  expect(pending.brief).toBe("Keep this replacement brief.");
  expect(pending.retryRejection).toMatchObject({
    operationKey: starts[0].key,
    failure: expectedFailure,
  });

  await page.reload();
  await expect(retry).toBeEnabled();
  await expect(creativeBrief).toHaveValue("Keep this replacement brief.");
  await expect(planner.getByRole("status")).toContainText("Planning failed.");
  expect(retryKeys).toEqual([starts[0].key]);
  expect(receiptKeys).toEqual([starts[0].key, starts[0].key]);
  const restored = await page.evaluate((id) =>
    JSON.parse(sessionStorage.getItem(`scene-planning:v1:${id}`)!), projectId);
  expect(restored.submittedResolved).toBe(true);
  expect(restored.retryPending).toBe(false);
  expect(restored.operation).toMatchObject(expectedFailure);
  expect(restored.retryRejection).toBeNull();

  await retry.click();
  await expect(planner.getByRole("status")).toContainText("queued");
  await expect(retry).toHaveCount(0);
  await expect(planner.getByRole("button", { name: "Reconcile planning" })).toBeEnabled();
  expect(starts).toHaveLength(1);
  expect(retryKeys).toEqual([starts[0].key, starts[0].key]);
});

test("a rejected retry reconciles a matching advanced receipt after reload", async ({
  page, baseURL,
}) => {
  const origin = new URL(baseURL!).origin;
  await page.route("**/*", (route) => new URL(route.request().url()).origin === origin
    ? route.continue() : route.abort("blockedbyclient"));
  await createRecoveryCharacter(page);
  const starts: PlanningRequest[] = [];
  const retryKeys: string[] = [];
  const receiptKeys: string[] = [];
  let projectId = "";
  let originalFailure: ReturnType<typeof retryableFailureForRequest> | null = null;
  const recoveredProposalResponse = {
    status: "proposals",
    message: "The matching planning operation completed.",
    proposals: [{
      title: "Quiet clearing",
      summary: "A quiet clearing beneath tall trees.",
      theme: null,
      fields: {
        activity: "standing quietly",
        location: "a forest clearing",
        camera: "wide view",
        lighting: "soft morning light",
        mood: "calm",
      },
    }],
  };

  await page.route("**/scene-planning", async (route) => {
    const request = route.request();
    const pathParts = new URL(request.url()).pathname.split("/");
    projectId = pathParts[3];
    const characterId = pathParts[5];
    const key = request.headers()["idempotency-key"]!;
    const body = request.postDataJSON() as {
      character_revision_id: string;
      mode: "assisted" | "director";
    };
    starts.push({ key, body: request.postDataJSON() });
    originalFailure = retryableFailureForRequest({
      key,
      projectId,
      characterId,
      characterRevisionId: body.character_revision_id,
      mode: body.mode,
      body,
    });
    await route.fulfill({ json: { accepted: true, operation: originalFailure } });
  });
  await page.route("**/scene-planning/operations/*/retry", async (route) => {
    retryKeys.push(new URL(route.request().url()).pathname.split("/").at(-2)!);
    await route.fulfill({
      status: 409,
      json: { detail: "scene planning operation is not retryable" },
    });
  });
  await page.route("**/scene-planning/operations/*", async (route) => {
    if (route.request().method() !== "GET") {
      await route.continue();
      return;
    }
    receiptKeys.push(new URL(route.request().url()).pathname.split("/").at(-1)!);
    if (receiptKeys.length === 1) {
      await route.fulfill({
        status: 503,
        json: { detail: "temporary receipt lookup failure" },
      });
      return;
    }
    if (!originalFailure) throw new Error("Initial planning receipt was not recorded.");
    await route.fulfill({
      json: {
        operation: {
          ...originalFailure,
          status: "succeeded",
          retry_eligible: false,
          response: recoveredProposalResponse,
        },
      },
    });
  });

  const planner = page.getByRole("region", { name: "Plan a scene" });
  await planner.getByLabel("Planning character").selectOption({ index: 1 });
  await planner.getByLabel("Character revision").selectOption({ index: 1 });
  await planner.getByLabel("Creative brief").fill("Plan a quiet forest scene.");
  await planner.getByRole("button", { name: "Start planning" }).click();
  const retry = planner.getByRole("button", { name: "Retry planning" });
  await expect(retry).toBeEnabled();

  await retry.click();
  await expect(planner.getByRole("button", { name: "Reconcile planning" })).toBeEnabled();
  await expect(retry).toHaveCount(0);
  await expect(planner.getByRole("alert")).toContainText("Retry outcome is unknown.");
  expect(starts).toHaveLength(1);
  expect(retryKeys).toEqual([starts[0].key]);
  expect(receiptKeys).toEqual([starts[0].key]);

  await page.reload();
  await expect.poll(() => page.evaluate((id) => {
    const saved = JSON.parse(sessionStorage.getItem(`scene-planning:v1:${id}`)!);
    return {
      submittedResolved: saved.submittedResolved,
      retryPending: saved.retryPending,
      status: saved.operation?.status ?? null,
      retryRejection: saved.retryRejection,
    };
  }, projectId)).toEqual({
    submittedResolved: true,
    retryPending: false,
    status: "succeeded",
    retryRejection: null,
  });
  await expect(planner.getByRole("button", { name: "Retry planning" })).toHaveCount(0);
  expect(starts).toHaveLength(1);
  expect(retryKeys).toEqual([starts[0].key]);
  expect(receiptKeys).toEqual([starts[0].key, starts[0].key]);
});

test("a retry rejection with a marker-only receipt mismatch stays unresolved", async ({
  page, baseURL,
}) => {
  const origin = new URL(baseURL!).origin;
  await page.route("**/*", (route) => new URL(route.request().url()).origin === origin
    ? route.continue() : route.abort("blockedbyclient"));
  await createRecoveryCharacter(page);
  const starts: PlanningRequest[] = [];
  const retryKeys: string[] = [];
  const receiptKeys: string[] = [];
  let projectId = "";
  let originalFailure: ReturnType<typeof retryableFailureForRequest> | null = null;
  let mismatchedFailure: ReturnType<typeof retryableFailureForRequest> | null = null;
  let returnMatchingReceipt = false;
  let signalMatchingReceiptStarted = () => {};
  let releaseMatchingReceipt = () => {};
  const matchingReceiptStarted = new Promise<void>((resolve) => {
    signalMatchingReceiptStarted = resolve;
  });
  const matchingReceiptGate = new Promise<void>((resolve) => {
    releaseMatchingReceipt = resolve;
  });
  await page.route("**/scene-planning", async (route) => {
    const request = route.request();
    const pathParts = new URL(request.url()).pathname.split("/");
    projectId = pathParts[3];
    const characterId = pathParts[5];
    const key = request.headers()["idempotency-key"]!;
    const body = request.postDataJSON() as {
      character_revision_id: string;
      mode: "assisted" | "director";
    };
    starts.push({
      key,
      body: request.postDataJSON(),
    });
    originalFailure = retryableFailureForRequest({
      key,
      projectId,
      characterId,
      characterRevisionId: body.character_revision_id,
      mode: body.mode,
      body,
    });
    await route.fulfill({ json: { accepted: true, operation: originalFailure } });
  });
  await page.route("**/scene-planning/operations/*/retry", async (route) => {
    const key = new URL(route.request().url()).pathname.split("/").at(-2)!;
    retryKeys.push(key);
    await route.fulfill({
      status: 409,
      json: { detail: "scene planning operation is not retryable" },
    });
  });
  await page.route("**/scene-planning/operations/*", async (route) => {
    if (route.request().method() !== "GET") {
      await route.continue();
      return;
    }
    receiptKeys.push(new URL(route.request().url()).pathname.split("/").at(-1)!);
    if (!originalFailure) throw new Error("Initial planning receipt was not recorded.");
    if (returnMatchingReceipt) {
      signalMatchingReceiptStarted();
      await matchingReceiptGate;
      await route.fulfill({ json: { operation: originalFailure } });
      return;
    }
    mismatchedFailure = {
      ...originalFailure,
      marker: { ...originalFailure.marker, intent_sha256: "f".repeat(64) },
    };
    await route.fulfill({ json: { operation: mismatchedFailure } });
  });

  const planner = page.getByRole("region", { name: "Plan a scene" });
  await planner.getByLabel("Planning character").selectOption({ index: 1 });
  await planner.getByLabel("Character revision").selectOption({ index: 1 });
  await planner.getByLabel("Creative brief").fill("Plan a quiet forest scene.");
  await planner.getByRole("button", { name: "Start planning" }).click();
  const retry = planner.getByRole("button", { name: "Retry planning" });
  await expect(retry).toBeEnabled();

  await retry.click();
  const expectedFailure = originalFailure!;
  const reconcile = planner.getByRole("button", { name: "Reconcile planning" });
  await expect(reconcile).toBeEnabled();
  await expect(retry).toHaveCount(0);
  await expect(planner.getByRole("alert")).toContainText("Retry outcome is unknown.");
  const changedFailure = mismatchedFailure!;
  let saved = await page.evaluate((id) =>
    JSON.parse(sessionStorage.getItem(`scene-planning:v1:${id}`)!), projectId);
  expect(saved.submittedResolved).toBe(false);
  expect(saved.retryPending).toBe(true);
  expect(saved.operation).toBeNull();
  expect(saved.retryRejection).toMatchObject({
    operationKey: starts[0].key,
    failure: expectedFailure,
  });
  expect(changedFailure.job_id).toBe(expectedFailure.job_id);
  expect(changedFailure.request_digest).toBe(expectedFailure.request_digest);
  expect(changedFailure.marker).not.toEqual(expectedFailure.marker);

  await reconcile.click();
  await expect(reconcile).toBeEnabled();
  await expect(retry).toHaveCount(0);
  saved = await page.evaluate((id) =>
    JSON.parse(sessionStorage.getItem(`scene-planning:v1:${id}`)!), projectId);
  expect(saved.submittedResolved).toBe(false);
  expect(saved.retryPending).toBe(true);
  expect(starts).toHaveLength(1);
  expect(retryKeys).toEqual([starts[0].key]);
  expect(receiptKeys).toEqual([starts[0].key, starts[0].key]);

  returnMatchingReceipt = true;
  await page.evaluate((id) => {
    const key = "scene-planning:v1:" + id;
    const saved = JSON.parse(sessionStorage.getItem(key)!);
    saved.characterId = "stale-character";
    sessionStorage.setItem(key, JSON.stringify(saved));
  }, projectId);
  await page.reload();
  await matchingReceiptStarted;
  const reconcileAfterReload = planner.getByRole("button", { name: "Reconcile planning" });
  await expect(reconcileAfterReload).toBeDisabled();
  releaseMatchingReceipt();
  await expect(reconcileAfterReload).toBeEnabled();
  await expect(planner.getByRole("button", { name: "Retry planning" })).toHaveCount(0);
  expect(receiptKeys).toHaveLength(3);
  expect(retryKeys).toEqual([starts[0].key]);
  const staleCharacterState = await page.evaluate((id) => {
    return JSON.parse(sessionStorage.getItem("scene-planning:v1:" + id)!);
  }, projectId);
  expect(staleCharacterState.characterId).toBe("stale-character");
  expect(staleCharacterState.submittedResolved).toBe(false);
  expect(staleCharacterState.retryPending).toBe(true);
});

test("a stale failure cannot settle a lost retry during fallback, reload or reconciliation", async ({
  page, baseURL,
}) => {
  const origin = new URL(baseURL!).origin;
  await page.route("**/*", (route) => new URL(route.request().url()).origin === origin
    ? route.continue() : route.abort("blockedbyclient"));
  await createRecoveryCharacter(page);
  const starts: PlanningRequest[] = [];
  const retries: string[] = [];
  const reads: string[] = [];
  let projectId = "";
  let receipt: { status: string; retry_eligible?: boolean; response: null } = {
    status: "failed", retry_eligible: true, response: null,
  };
  await page.route("**/scene-planning", async (route) => {
    const request = route.request();
    projectId = new URL(request.url()).pathname.split("/")[3];
    starts.push({ key: request.headers()["idempotency-key"], body: request.postDataJSON() });
    await route.fulfill({ json: { accepted: true, operation: receipt } });
  });
  await page.route("**/scene-planning/operations/*/retry", async (route) => {
    retries.push(new URL(route.request().url()).pathname.split("/").at(-2)!);
    await route.abort();
  });
  await page.route("**/scene-planning/operations/*", async (route) => {
    reads.push(new URL(route.request().url()).pathname.split("/").at(-1)!);
    await route.fulfill({ json: { operation: receipt } });
  });

  const planner = page.getByRole("region", { name: "Plan a scene" });
  await planner.getByLabel("Planning character").selectOption({ index: 1 });
  await planner.getByLabel("Character revision").selectOption({ index: 1 });
  const brief = planner.getByLabel("Creative brief");
  const start = planner.getByRole("button", { name: "Start planning" });
  const retry = planner.getByRole("button", { name: "Retry planning" });
  const reconcile = planner.getByRole("button", { name: "Reconcile planning" });
  await brief.fill("Plan a forest scene.");
  await start.click();
  await expect(retry).toBeEnabled();
  await brief.fill("Keep this new draft.");
  await retry.click();

  async function expectPending(readCount: number) {
    await expect.poll(() => reads.length).toBe(readCount);
    await expect(reconcile).toBeEnabled();
    await expect(start).toBeDisabled();
    await expect(brief).toBeDisabled();
    await expect(retry).toHaveCount(0);
    const saved = await page.evaluate((id) =>
      JSON.parse(sessionStorage.getItem("scene-planning:v1:" + id)!), projectId);
    expect(saved.submittedResolved).toBe(false);
    expect(saved.submitted).toMatchObject(starts[0]);
    expect(saved.brief).toBe("Keep this new draft.");
  }

  await expectPending(1);
  await page.reload();
  await expectPending(2);
  await reconcile.click();
  await expectPending(3);
  receipt = { status: "failed", response: null };
  await reconcile.click();
  await expectPending(4);
  receipt = { status: "succeeded", retry_eligible: false, response: null };
  await reconcile.click();
  await expectPending(5);
  receipt = { status: "queued", retry_eligible: false, response: null };
  await reconcile.click();
  await expect(planner.getByRole("status")).toContainText("queued");
  await expectPending(6);
  receipt = { status: "failed", retry_eligible: false, response: null };
  await reconcile.click();
  await expect(planner.getByRole("status")).toContainText("Revise the request");
  await expect(start).toBeEnabled();
  await expect(brief).toHaveValue("Keep this new draft.");
  expect(starts).toHaveLength(1);
  expect(retries).toEqual([starts[0].key]);
  expect(reads).toEqual(Array(7).fill(starts[0].key));
});

test("retry saves the unresolved turn before dispatch and recovers it on reload", async ({
  page, baseURL,
}) => {
  const origin = new URL(baseURL!).origin;
  await page.route("**/*", (route) => new URL(route.request().url()).origin === origin
    ? route.continue() : route.abort("blockedbyclient"));
  await createRecoveryCharacter(page);
  const starts: PlanningRequest[] = [];
  const retries: string[] = [];
  const reads: string[] = [];
  let projectId = "";
  let releaseRetry!: () => void;
  const retryGate = new Promise<void>((resolve) => { releaseRetry = resolve; });
  await page.route("**/scene-planning", async (route) => {
    const request = route.request();
    projectId = new URL(request.url()).pathname.split("/")[3];
    starts.push({
      key: request.headers()["idempotency-key"],
      body: request.postDataJSON(),
    });
    const operation = starts.length === 2
      ? { status: "failed", retry_eligible: true, response: null }
      : { status: "succeeded", response: {
        status: "clarification", message: "One detail needed.",
        question: "Where is the fox?",
      } };
    await route.fulfill({ json: { accepted: true, replayed: false, operation } });
  });
  await page.route("**/scene-planning/operations/*", async (route) => {
    reads.push(new URL(route.request().url()).pathname.split("/").at(-1)!);
    await route.fulfill({ json: { operation: {
      status: "succeeded", retry_eligible: false,
      response: { status: "clarification", message: "One detail needed.", question: "What time of day?" },
    } } });
  });
  await page.route("**/scene-planning/operations/*/retry", async (route) => {
    retries.push(new URL(route.request().url()).pathname.split("/").at(-2)!);
    await retryGate;
    await route.abort();
  });

  const planner = page.getByRole("region", { name: "Plan a scene" });
  await planner.getByLabel("Planning character").selectOption({ index: 1 });
  await planner.getByRole("combobox").nth(1).selectOption({ index: 1 });
  await planner.getByLabel("Creative brief").fill("Plan a scene with a fox.");
  await planner.getByRole("button", { name: "Start planning" }).click();
  const instruction = planner.getByLabel("Your next instruction or answer");
  await instruction.fill("In a clearing.");
  await planner.getByRole("button", { name: "Send creator turn" }).click();
  await expect(planner.getByRole("status")).toContainText("Planning failed.");
  const draft = "Beside the lake instead.";
  await instruction.fill(draft);
  const retry = planner.getByRole("button", { name: "Retry planning" });
  await page.evaluate((id) => {
    const setItem = Storage.prototype.setItem;
    Storage.prototype.setItem = function (key, value) {
      if (key === `scene-planning:v1:${id}` && JSON.parse(value).submittedResolved === false) {
        Storage.prototype.setItem = setItem;
        throw new DOMException("Storage full", "QuotaExceededError");
      }
      setItem.call(this, key, value);
    };
  }, projectId);
  await retry.click();
  await expect(planner.getByText("The request could not be saved for recovery. No operation was sent.")).toBeVisible();
  await expect(retry).toBeEnabled();
  await expect(instruction).toHaveValue(draft);
  expect(retries).toHaveLength(0);

  try {
    await retry.click();
    await expect.poll(() => retries.length).toBe(1);
    const saved = await page.evaluate((id) =>
      JSON.parse(sessionStorage.getItem(`scene-planning:v1:${id}`)!), projectId);
    expect(saved.submittedResolved).toBe(false);
    expect(saved.operation).toBeNull();
    expect(saved.submitted).toMatchObject(starts[1]);
    expect(saved.draftTurn).toBe(draft);
    await page.reload();
  } finally {
    releaseRetry();
  }
  await expect(planner.getByRole("status")).toContainText("What time of day?");
  await expect(instruction).toHaveValue(draft);
  expect(starts).toHaveLength(2);
  expect(reads).toEqual([starts[1].key]);
  expect(retries).toEqual([starts[1].key]);
});

const registerPlanningRecoveryTest = (
  initialStatus: "queued" | "running",
  recovery: "reload" | "manual reconciliation" | "reload with planning disabled" = "reload",
) => test(`installed wheel recovers a ${initialStatus} planning operation by ${recovery}`, async ({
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

  const planningRequests: PlanningRequest[] = [];
  const generationRequests: string[] = [];
  let projectId = "";
  let recoveryStarted!: () => void;
  let releaseRecovery!: () => void;
  const recoveryReady = new Promise<void>((resolve) => {
    recoveryStarted = resolve;
  });
  const recoveryGate = new Promise<void>((resolve) => {
    releaseRecovery = resolve;
  });
  const proposal = {
    title: "Quiet lookout",
    summary: "The character pauses on a ridge at dawn.",
    theme: "Patient anticipation",
    fields: {
      activity: "watching the sunrise",
      location: "a quiet ridge",
      camera: "wide view",
      lighting: "soft gold dawn",
      mood: "calm anticipation",
    },
  };

  page.on("request", (request) => {
    const path = new URL(request.url()).pathname;
    if (request.method() === "POST" && /\/scenes\/[^/]+\/generations$/.test(path)) {
      generationRequests.push(path);
    }
  });

  let planningEnabled = recovery !== "reload with planning disabled";
  await createRecoveryCharacter(page, () => planningEnabled);

  await page.route("**/api/projects/*/characters/*/scene-planning", async (route) => {
    const request = route.request();
    const path = new URL(request.url()).pathname;
    if (request.method() !== "POST" || path.endsWith("/accept")) {
      await route.continue();
      return;
    }
    projectId = path.split("/")[3];
    planningRequests.push({
      key: request.headers()["idempotency-key"] ?? "",
      body: request.postDataJSON() as Record<string, unknown>,
    });
    if (planningRequests.length === 1) {
      await route.fulfill({
        status: 202,
        json: {
          accepted: true,
          operation: { job_id: "planning-recovery-job", status: initialStatus },
        },
      });
      return;
    }
    if (
      planningRequests.length === 2 &&
      planningRequests[1].key === planningRequests[0].key
    ) {
      recoveryStarted();
      await recoveryGate;
      await route.fulfill({
        status: 200,
        json: {
          operation: {
            job_id: "planning-recovery-job",
            status: "succeeded",
            response: {
              status: "proposals",
              message: "The pending operation was recovered.",
              proposals: [proposal],
            },
          },
        },
      });
      return;
    }
    throw new Error("unexpected planning enqueue");
  });

  const planner = page.getByRole("region", { name: "Plan a scene" });
  await planner.getByRole("combobox").nth(0).selectOption({ index: 1 });
  await planner.getByRole("combobox").nth(1).selectOption({ index: 1 });
  await planner.getByLabel("Planning mode").selectOption("director");
  await planner.getByLabel("Creative brief").fill("Plan a synthetic first-light scene.");
  if (!planningEnabled) {
    await expect(planner.getByText("Scene planning is unavailable.")).toBeVisible();
    await expect(planner.getByRole("button", { name: "Start planning" })).toBeDisabled();
    expect(planningRequests).toHaveLength(0);
    planningEnabled = true;
    await page.reload();
    await expect(planner.getByLabel("Creative brief")).toHaveValue("Plan a synthetic first-light scene.");
  }
  await planner.getByRole("button", { name: "Start planning" }).click();
  await expect.poll(() => planningRequests.length).toBe(1);
  await expect.poll(() => page.evaluate((id) => {
    const saved = sessionStorage.getItem(`scene-planning:v1:${id}`);
    if (!saved) return null;
    const state = JSON.parse(saved);
    return {
      key: state.submitted?.key ?? null,
      status: state.operation?.status ?? null,
      resolved: state.submittedResolved,
    };
  }, projectId)).toEqual({
    key: planningRequests[0].key,
    status: initialStatus,
    resolved: false,
  });

  if (recovery !== "manual reconciliation") {
    planningEnabled = recovery !== "reload with planning disabled";
    await page.reload();
  } else {
    await page.getByRole("button", { name: "Reconcile planning" }).click();
  }
  await expect.poll(() => planningRequests.length).toBe(2);
  await recoveryReady;
  expect(planningRequests[0].key).not.toBe("");
  expect(planningRequests[1].key).toBe(planningRequests[0].key);
  expect(planningRequests[1].body).toEqual(planningRequests[0].body);
  releaseRecovery();

  const recoveredPlanner = page.getByRole("region", { name: "Plan a scene" });
  await expect(recoveredPlanner.getByText(
    "Planner: The pending operation was recovered.",
    { exact: true },
  )).toBeVisible();
  await expect(recoveredPlanner.getByLabel("Scenario proposal")).toHaveValue("0");
  if (!planningEnabled) {
    await recoveredPlanner.getByLabel("Your next instruction or answer").fill("Change the light.");
    await expect(recoveredPlanner.getByRole("button", { name: "Send creator turn" })).toBeDisabled();
    await expect(recoveredPlanner.getByRole("button", { name: "Accept proposal" })).toBeDisabled();
  }
  expect(planningRequests).toHaveLength(2);
  expect(generationRequests).toEqual([]);
});
registerPlanningRecoveryTest("queued");
registerPlanningRecoveryTest("running");
registerPlanningRecoveryTest("queued", "manual reconciliation");
registerPlanningRecoveryTest("queued", "reload with planning disabled");

for (const rejection of [
  {
    title: "installed wheel restores the draft after a definite planning-history rejection",
    reason: "scene_planning_history_rejected",
    detail: "Planning history was rejected before enqueue.",
    alert: "Planning history was rejected before it was queued. Your draft and edits are ready for correction.",
  },
  {
    title: "installed wheel restores the draft after a definite stale-character-revision rejection",
    reason: "scene_planning_character_revision_stale",
    detail: "character revision changed; refresh before planning",
    alert: "The character revision changed before planning was queued. Refresh or select the current revision before sending again. Your draft and edits were kept.",
  },
  {
    title: "installed wheel restores the draft after a definite oversized planning request rejection",
    reason: "scene_planning_request_too_large",
    detail: "Planning request exceeded the accepted size limit.",
    alert: "Planning request exceeded the accepted size limit.",
    status: 413,
    structured: true,
  },
  {
    title: "installed wheel keeps a generic 413 ambiguous after same-key 404",
    reason: "",
    detail: "request rejected",
    alert: "Planning outcome could not be confirmed. Use Reconcile planning before continuing.",
    status: 413,
    structured: false,
  },
]) test(rejection.title, async ({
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

  const planningRequests: PlanningRequest[] = [];
  const generationRequests: string[] = [];
  const operationLookups: string[] = [];
  let projectId = "";
  const proposal = {
    title: "Quiet lookout",
    summary: "The character pauses on a ridge at dawn.",
    theme: "Patient anticipation",
    fields: {
      activity: "watching the sunrise",
      location: "a quiet ridge",
      camera: "wide view",
      lighting: "soft gold dawn",
      mood: "calm anticipation",
    },
  };

  page.on("request", (request) => {
    const path = new URL(request.url()).pathname;
    if (request.method() === "POST" && /\/scenes\/[^/]+\/generations$/.test(path)) {
      generationRequests.push(path);
    }
  });

  await page.route("**/api/projects/*/characters/*/scene-planning", async (route) => {
    const request = route.request();
    if (request.method() !== "POST") {
      await route.continue();
      return;
    }
    projectId = new URL(request.url()).pathname.split("/")[3];
    planningRequests.push({
      key: request.headers()["idempotency-key"] ?? "",
      body: request.postDataJSON() as Record<string, unknown>,
    });
    if (planningRequests.length === 1) {
      await route.fulfill({
        status: 202,
        json: {
          accepted: true,
          operation: {
            job_id: "history-recovery-job-1",
            status: "succeeded",
            response: {
              status: "proposals",
              message: "Choose a direction.",
              proposals: [proposal],
            },
          },
        },
      });
      return;
    }
    if (planningRequests.length === 2) {
      await route.fulfill({
        status: rejection.status ?? 409,
        json: {
          ...(rejection.structured === false ? {} : { accepted: false, reason: rejection.reason }),
          detail: rejection.detail,
        },
      });
      return;
    }
    if (planningRequests.length === 3) {
      await route.fulfill({
        status: 202,
        json: {
          accepted: true,
          operation: {
            job_id: "history-recovery-job-2",
            status: "succeeded",
            response: {
              status: "refinement",
              message: "The lighting is warmer.",
              changes: { lighting: "warm dawn fill" },
            },
          },
        },
      });
      return;
    }
    if (planningRequests.length === 4) {
      await route.fulfill({
        status: 409,
        json: {
          accepted: false,
          reason: rejection.reason,
          detail: rejection.detail,
        },
      });
      return;
    }
    if (planningRequests.length === 5) {
      await route.fulfill({
        status: 409,
        json: {
          accepted: false,
          detail: "planning operation key already bound to different input",
        },
      });
      return;
    }
    if (planningRequests.length === 6 && rejection.reason === "scene_planning_character_revision_stale") {
      await route.fulfill({
        status: 409,
        json: { accepted: false, reason: rejection.reason, detail: rejection.detail },
      });
      return;
    }
    if (planningRequests.length === 6 || planningRequests.length === 7 || planningRequests.length === 8) {
      await route.fulfill({
        status: 409,
        json: {
          accepted: false,
          detail: "planning operation key already bound to different input",
        },
      });
      return;
    }
    throw new Error("unexpected extra planning request");
  });

  await page.route(
    "**/api/projects/*/characters/*/scene-planning/operations/*",
    async (route) => {
      if (route.request().method() !== "GET") {
        await route.continue();
        return;
      }
      const operationKey = decodeURIComponent(
        new URL(route.request().url()).pathname.split("/").at(-1) ?? "",
      );
      operationLookups.push(operationKey);
      if (operationLookups.length === 1) {
        await route.fulfill({
          status: 404,
          json: { detail: "scene planning operation not found" },
        });
        return;
      }
      if (operationLookups.length === 2) {
        await route.fulfill({
          status: 200,
          json: {
            operation: {
              job_id: "history-recovery-job-3",
              status: "succeeded",
              response: {
                status: "refinement",
                message: "A different operation must not replace the submitted turn.",
                changes: { mood: "quietly hopeful" },
              },
            },
          },
        });
        return;
      }
      if (operationLookups.length === 3) {
        await route.fulfill({ status: 503, json: { detail: "Operation lookup unavailable." } });
        return;
      }
      if (operationLookups.length === 4) {
        await route.fulfill({
          status: 404,
          json: { detail: "scene planning operation not found" },
        });
        return;
      }
      if (operationLookups.length === 5) {
        await route.fulfill({
          status: 200,
          json: {
            operation: {
              job_id: "malformed-operation",
              status: "running",
              response: { status: "unknown" },
            },
          },
        });
        return;
      }
      throw new Error("unexpected planning operation lookup");
    },
  );

  await openPlanningStudio(page);
  await page.getByLabel("Owner password").fill(process.env.E2E_OWNER_PASSWORD!);
  await page.getByRole("button", { name: "Sign in" }).click();
  await expect(page.getByRole("heading", { name: "Your Projects" })).toBeVisible();

  const projectName = `Planning rejection ${randomUUID()}`;
  await page.getByLabel("Project name").fill(projectName);
  await page.getByRole("button", { name: "Create Project" }).click();
  await expect(page.getByRole("heading", { name: projectName })).toBeVisible();

  await page.getByLabel("Character name").fill(`Recovery fox ${randomUUID().slice(0, 8)}`);
  await page.getByRole("button", { name: "Add attribute" }).click();
  await page.getByLabel("Attribute key 1").fill("Species");
  await page.getByLabel("Attribute value 1").fill("Fox");
  await page.getByLabel("Choose image").setInputFiles({
    name: "planning-rejection-reference.png",
    mimeType: "image/png",
    buffer: readFileSync(join(process.env.E2E_DATA_ROOT!, "reference.png")),
  });
  let uploadResponse = page.waitForResponse((response) =>
    response.request().method() === "POST" &&
    /\/api\/projects\/[^/]+\/reference-imports$/.test(new URL(response.url()).pathname),
  );
  await page.getByRole("button", { name: "Upload reference" }).click();
  let response = await uploadResponse;
  if (response.status() === 503 && response.headers()["retry-after"] === "1") {
    const checkStatus = page.getByRole("button", { name: "Check status" });
    await expect(checkStatus).toBeEnabled();
    await checkStatus.click();
    const retryImport = page.getByRole("button", { name: "Retry import" });
    await expect(retryImport).toBeEnabled();
    uploadResponse = page.waitForResponse((item) =>
      item.request().method() === "POST" &&
      /\/api\/projects\/[^/]+\/reference-imports$/.test(new URL(item.url()).pathname),
    );
    await retryImport.click();
    response = await uploadResponse;
  }
  expect(response.status()).toBe(201);
  await expect(page.getByRole("status")).toContainText(
    "Imported planning-rejection-reference.png.",
  );
  await page.locator('input[aria-label^="Use reference "]').first().check();
  await page.getByRole("button", { name: "Create character" }).click();

  const planner = page.getByRole("region", { name: "Plan a scene" });
  await planner.getByRole("combobox").nth(0).selectOption({ index: 1 });
  await planner.getByRole("combobox").nth(1).selectOption({ index: 1 });
  await planner.getByLabel("Planning mode").selectOption("director");
  await planner.getByLabel("Creative brief").fill("Plan a synthetic first-light scene.");
  await planner.getByRole("button", { name: "Start planning" }).click();
  await expect(planner.getByLabel("Scenario proposal")).toHaveValue("0");

  const savedCamera = "Creator-saved framing.";
  await planner.getByRole("textbox", { name: "Camera" }).fill(savedCamera);
  await planner.getByLabel("Your next instruction or answer").fill("Change the lighting.");
  await planner.getByRole("button", { name: "Send creator turn" }).click();
  await expect(planner.getByRole("alert")).toContainText(rejection.alert);
  if (rejection.structured === false) {
    expect(operationLookups).toEqual([planningRequests[1].key]);
    expect(planningRequests).toHaveLength(2);
    const unresolvedDraft = await page.evaluate((id) => {
      const saved = sessionStorage.getItem(`scene-planning:v1:${id}`);
      if (!saved) return null;
      const state = JSON.parse(saved);
      return {
        submitted: state.submitted,
        draftTurn: state.draftTurn,
        resolved: state.submittedResolved,
      };
    }, projectId);
    expect(unresolvedDraft).toMatchObject({
      submitted: { key: planningRequests[1].key, body: planningRequests[1].body },
      resolved: false,
    });
    return;
  }
  await expect(planner.getByLabel("Your next instruction or answer")).toHaveValue(
    "Change the lighting.",
  );
  await expect(planner.getByRole("textbox", { name: "Camera" })).toHaveValue(savedCamera);

  const recoveredDraft = await page.evaluate((id) => {
    const saved = sessionStorage.getItem(`scene-planning:v1:${id}`);
    if (!saved) return null;
    const state = JSON.parse(saved);
    return {
      submitted: state.submitted,
      draftTurn: state.draftTurn,
      cameraEdit: state.edits.camera,
    };
  }, projectId);
  expect(recoveredDraft).toEqual({
    submitted: null,
    draftTurn: "Change the lighting.",
    cameraEdit: savedCamera,
  });
  expect(operationLookups).toEqual([planningRequests[1].key]);

  await planner.getByLabel("Your next instruction or answer").fill(
    "Use warm fill while keeping the composition calm.",
  );
  await planner.getByRole("button", { name: "Send creator turn" }).click();
  await expect(planner.getByText("The lighting is warmer.", { exact: true })).toBeVisible();
  expect(planningRequests).toHaveLength(3);
  expect(planningRequests[2].key).not.toBe(planningRequests[1].key);
  expect(planningRequests[2].body).toMatchObject({
    active_proposal: { camera: "wide view" },
    creator_edits: { camera: savedCamera },
  });

  await planner.getByLabel("Your next instruction or answer").fill(
    "Keep the same scene, with a hopeful mood.",
  );
  await planner.getByRole("button", { name: "Send creator turn" }).click();
  await expect(
    planner.getByText("A different operation must not replace the submitted turn.", { exact: true }),
  ).not.toBeVisible();
  await expect(planner.getByRole("alert")).toContainText(
    "Planning outcome could not be confirmed. Use Reconcile planning before continuing.",
  );
  expect(operationLookups[1]).toBe(planningRequests[3].key);
  expect(planningRequests[4].key).toBe(planningRequests[3].key);
  expect(planningRequests[4].body).toEqual(planningRequests[3].body);
  const foundOperationState = await page.evaluate((id) => {
    const saved = sessionStorage.getItem(`scene-planning:v1:${id}`);
    if (!saved) return null;
    const state = JSON.parse(saved);
    return {
      key: state.submitted?.key,
      body: state.submitted?.body,
      resolved: state.submittedResolved,
    };
  }, projectId);
  expect(foundOperationState).toEqual({
    key: planningRequests[3].key,
    body: planningRequests[3].body,
    resolved: false,
  });

  await planner.getByRole("button", { name: "Reconcile planning" }).click();
  await expect(planner.getByRole("alert")).toContainText(
    "Planning outcome could not be confirmed. Use Reconcile planning before continuing.",
  );
  await expect(planner.getByRole("button", { name: "Reconcile planning" })).toBeVisible();
  expect(planningRequests[5].key).toBe(planningRequests[3].key);
  expect(planningRequests[5].body).toEqual(planningRequests[3].body);
  expect(operationLookups[2]).toBe(planningRequests[5].key);
  const uncertainState = await page.evaluate((id) => {
    const saved = sessionStorage.getItem(`scene-planning:v1:${id}`);
    if (!saved) return null;
    const state = JSON.parse(saved);
    return {
      key: state.submitted?.key,
      body: state.submitted?.body,
      resolved: state.submittedResolved,
    };
  }, projectId);
  expect(uncertainState).toEqual({
    key: planningRequests[3].key,
    body: planningRequests[3].body,
    resolved: false,
  });

  await planner.getByRole("button", { name: "Reconcile planning" }).click();
  await expect(planner.getByRole("alert")).toContainText(
    "Planning outcome could not be confirmed. Use Reconcile planning before continuing.",
  );
  expect(planningRequests[6].key).toBe(planningRequests[3].key);
  expect(planningRequests[6].body).toEqual(planningRequests[3].body);
  expect(operationLookups[3]).toBe(planningRequests[6].key);
  const absentAfterAmbiguousState = await page.evaluate((id) => {
    const saved = sessionStorage.getItem(`scene-planning:v1:${id}`);
    if (!saved) return null;
    const state = JSON.parse(saved);
    return {
      key: state.submitted?.key,
      body: state.submitted?.body,
      resolved: state.submittedResolved,
    };
  }, projectId);
  expect(absentAfterAmbiguousState).toEqual({
    key: planningRequests[3].key,
    body: planningRequests[3].body,
    resolved: false,
  });

  await planner.getByRole("button", { name: "Reconcile planning" }).click();
  await expect(planner.getByRole("alert")).toContainText(
    "Planning outcome could not be confirmed. Use Reconcile planning before continuing.",
  );
  expect(planningRequests[7].key).toBe(planningRequests[3].key);
  expect(planningRequests[7].body).toEqual(planningRequests[3].body);
  expect(operationLookups[4]).toBe(planningRequests[7].key);
  const malformedState = await page.evaluate((id) => {
    const saved = sessionStorage.getItem(`scene-planning:v1:${id}`);
    if (!saved) return null;
    const state = JSON.parse(saved);
    return {
      key: state.submitted?.key,
      body: state.submitted?.body,
      resolved: state.submittedResolved,
    };
  }, projectId);
  expect(malformedState).toEqual({
    key: planningRequests[3].key,
    body: planningRequests[3].body,
    resolved: false,
  });
  expect(generationRequests).toEqual([]);
});

test("stale proposals keep creator edits and require an explicit replan", async ({ page, baseURL }) => {
  const origin = new URL(baseURL!).origin;
  await page.route("**/*", async (route) => {
    if (new URL(route.request().url()).origin !== origin) {
      await route.abort("blockedbyclient");
      return;
    }
    await route.continue();
  });

  await openPlanningStudio(page);
  await page.getByLabel("Owner password").fill(process.env.E2E_OWNER_PASSWORD!);
  await page.getByRole("button", { name: "Sign in" }).click();
  const projectName = `Stale proposal ${randomUUID()}`;
  await page.getByLabel("Project name").fill(projectName);
  await page.getByRole("button", { name: "Create Project" }).click();
  await expect(page.getByRole("heading", { name: projectName })).toBeVisible();

  const characterName = `Revision fox ${randomUUID().slice(0, 8)}`;
  await page.getByLabel("Character name").fill(characterName);
  await page.getByRole("button", { name: "Add attribute" }).click();
  await page.getByLabel("Attribute key 1").fill("Species");
  await page.getByLabel("Attribute value 1").fill("Fox");
  await page.getByLabel("Choose image").setInputFiles({
    name: "stale-proposal-reference.png",
    mimeType: "image/png",
    buffer: readFileSync(join(process.env.E2E_DATA_ROOT!, "reference.png")),
  });
  await page.getByRole("button", { name: "Upload reference" }).click();
  await expect(page.getByRole("status")).toContainText("Imported stale-proposal-reference.png.");
  await page.locator('input[aria-label^="Use reference "]').first().check();
  await page.getByRole("button", { name: "Create character" }).click();

  const characterPanel = page.getByRole("region", { name: characterName });
  await expect(characterPanel.getByRole("button", { name: "Save new revision" })).toBeVisible();
  const planningRequests: PlanningRequest[] = [];
  let planningProjectId = "";
  await page.route("**/api/projects/*/characters/*/scene-planning", async (route) => {
    if (route.request().method() !== "POST") {
      await route.continue();
      return;
    }
    planningProjectId = new URL(route.request().url()).pathname.split("/")[3];
    planningRequests.push({
      key: route.request().headers()["idempotency-key"] ?? "",
      body: route.request().postDataJSON() as Record<string, unknown>,
    });
    if (planningRequests.length === 4) {
      await route.fulfill({
        status: 202,
        json: {
          accepted: true,
          operation: {
            job_id: "stale-planning-cancel",
            status: "queued",
            response: null,
          },
        },
      });
      return;
    }
    if (planningRequests.length === 5) {
      await route.fulfill({
        status: 202,
        json: {
          accepted: true,
          operation: {
            job_id: "stale-planning-failed-without-response",
            status: "failed",
            response: null,
            reason: "runtime_failed",
          },
        },
      });
      return;
    }
    if (planningRequests.length === 2) {
      await route.fulfill({
        status: 202,
        json: {
          accepted: true,
          operation: {
            job_id: "stale-planning-clarification",
            status: "succeeded",
            response: {
              status: "clarification",
              message: "I need one detail before planning for the current revision.",
              question: "Should the fox stand beside the trail or on it?",
            },
          },
        },
      });
      return;
    }
    const proposal = {
      title: planningRequests.length === 1 ? "Pine clearing" : "New revision clearing",
      summary: "A quiet scene planned from the selected character revision.",
      theme: "Quiet focus",
      fields: {
        activity: "watching the trail",
        location: "a pine clearing",
        camera: "wide view",
        lighting: "soft afternoon light",
        mood: "calm",
      },
    };
    await route.fulfill({
      status: 202,
      json: {
        accepted: true,
        operation: {
          job_id: `stale-planning-${planningRequests.length}`,
          status: "succeeded",
          response: {
            status: "proposals",
            message: planningRequests.length === 1
              ? "The pinned proposal is ready."
              : "The updated character revision has a fresh proposal.",
            proposals: [proposal],
          },
        },
      },
    });
  });
  await page.route(
    "**/api/projects/*/characters/*/scene-planning/operations/*/cancel",
    async (route) => {
      expect(route.request().method()).toBe("POST");
      await route.fulfill({
        json: {
          operation: {
            job_id: `stale-planning-${planningRequests.length}`,
            status: "canceled",
            cancellation_state: "acknowledged",
            response: null,
          },
        },
      });
    },
  );

  const planner = page.getByRole("region", { name: "Plan a scene" });
  const characterSelector = planner.getByLabel("Planning character");
  await expect(characterSelector.locator("option")).toHaveCount(2);
  await characterSelector.selectOption({ index: 1 });
  const revisionSelector = planner.getByLabel("Character revision");
  await expect(revisionSelector.locator("option")).toHaveCount(2);
  await revisionSelector.selectOption({ index: 1 });
  await planner.getByLabel("Creative brief").fill("Plan a quiet scene near the trail.");
  await planner.getByRole("button", { name: "Start planning" }).click();
  await expect(planner.getByLabel("Scenario proposal")).toHaveValue("0");
  await planner.getByLabel("Scenario proposal").selectOption("0");
  await planner.getByRole("textbox", { name: "Camera" }).fill("creator framing to keep");

  await characterPanel.getByLabel("Attribute value 1").fill("Silver fox");
  await characterPanel.getByRole("button", { name: "Save new revision" }).click();
  await expect(revisionSelector.locator("option")).toHaveCount(3);
  await expect(planner.getByLabel("Scenario proposal")).toHaveValue("0");
  await expect(planner.getByRole("textbox", { name: "Camera" })).toHaveValue("creator framing to keep");
  await expect(planner.getByText(/Choose the current revision and send a new creator instruction/)).toBeVisible();
  await expect(planner.getByRole("button", { name: "Accept proposal" })).toBeDisabled();

  const staleState = await page.evaluate((id) => {
    const saved = sessionStorage.getItem(`scene-planning:v1:${id}`);
    if (!saved) throw new Error("Scene planning state was not persisted.");
    const state = JSON.parse(saved);
    return {
      brief: state.brief,
      turns: state.turns,
      proposalTitle: state.proposals[0]?.title,
      proposalRevisionId: state.proposalRevisionId,
      cameraEdit: state.edits.camera,
    };
  }, planningProjectId);
  expect(staleState).toMatchObject({
    brief: "Plan a quiet scene near the trail.",
    proposalTitle: "Pine clearing",
    proposalRevisionId: planningRequests[0].body.character_revision_id,
    cameraEdit: "creator framing to keep",
  });
  expect(staleState.turns).toHaveLength(1);
  await page.reload();
  await expect(planner.getByRole("textbox", { name: "Camera" })).toHaveValue("creator framing to keep");
  await expect(planner.getByText(/Choose the current revision and send a new creator instruction/)).toBeVisible();
  const staleStateAfterReload = await page.evaluate((id) => {
    const saved = sessionStorage.getItem(`scene-planning:v1:${id}`);
    if (!saved) throw new Error("Scene planning state was not restored.");
    const state = JSON.parse(saved);
    return {
      brief: state.brief,
      turns: state.turns,
      proposalTitle: state.proposals[0]?.title,
      proposalRevisionId: state.proposalRevisionId,
      cameraEdit: state.edits.camera,
    };
  }, planningProjectId);
  expect(staleStateAfterReload).toEqual(staleState);

  const currentRevisionId = await revisionSelector.locator("option")
    .filter({ hasText: "current" })
    .last()
    .getAttribute("value");
  expect(currentRevisionId).toBeTruthy();
  await revisionSelector.selectOption(currentRevisionId!);
  await planner.getByLabel("Your next instruction or answer").fill("Re-plan for the silver fox.");
  await planner.getByRole("button", { name: "Send creator turn" }).click();
  await expect(planner.getByText("I need one detail before planning for the current revision.")).toBeVisible();
  await expect(planner.getByLabel("Scenario proposal").locator("option").nth(0))
    .toHaveText("Pine clearing");
  await expect(planner.getByRole("button", { name: "Accept proposal" })).toBeDisabled();
  await planner.getByLabel("Your next instruction or answer").fill("Keep the fox beside the trail.");
  await planner.getByRole("button", { name: "Send creator turn" }).click();
  await expect(planner.getByLabel("Scenario proposal").locator("option").nth(0))
    .toHaveText("New revision clearing");
  expect(planningRequests).toHaveLength(3);
  expect(planningRequests[1].body).toMatchObject({
    original_brief: "Plan a quiet scene near the trail.",
    character_revision_id: currentRevisionId,
    active_proposal: null,
    proposal_source_operation_key: null,
    proposal_index: null,
    allowed_fields: [],
    creator_edits: { camera: "creator framing to keep" },
  });
  const firstReplanTurns = planningRequests[1].body.turns as Array<{ role: string; content: string }>;
  expect(firstReplanTurns[0].role).toBe("assistant");
  expect(firstReplanTurns.at(-1)).toEqual({
    role: "creator",
    content: "Re-plan for the silver fox.",
  });
  expect(planningRequests[2].body).toMatchObject({
    original_brief: "Plan a quiet scene near the trail.",
    character_revision_id: currentRevisionId,
    active_proposal: null,
    proposal_source_operation_key: null,
    proposal_index: null,
    allowed_fields: [],
    creator_edits: { camera: "creator framing to keep" },
  });
  await expect(planner.getByText(/Saved edits belong/)).toBeVisible();
  await expect(planner.getByText("Camera: creator framing to keep")).toBeVisible();
  await expect(planner.getByRole("textbox", { name: "Camera" })).toHaveValue("wide view");
  await expect(planner.getByRole("button", { name: "Accept proposal" })).toBeDisabled();
  await planner.getByRole("button", { name: /Apply saved edits/ }).click();
  await expect(planner.getByRole("textbox", { name: "Camera" })).toHaveValue("creator framing to keep");
  await expect(planner.getByRole("button", { name: "Accept proposal" })).toBeEnabled();

  const failedTurn = "Keep the fox alert beside the trail.";
  await planner.getByLabel("Your next instruction or answer").fill(failedTurn);
  await planner.getByRole("button", { name: "Send creator turn" }).click();
  await expect(planner.getByRole("button", { name: "Cancel planning" })).toBeEnabled();
  expect(planningRequests).toHaveLength(4);
  expect(planningRequests[3].body.turns).toContainEqual({
    role: "creator",
    content: failedTurn,
  });
  await planner.getByRole("button", { name: "Cancel planning" }).click();

  await expect(planner.getByLabel("Your next instruction or answer")).toHaveValue(failedTurn);
  await expect(planner.getByLabel("Scenario proposal").locator("option").nth(0))
    .toHaveText("New revision clearing");
  await expect(planner.getByRole("textbox", { name: "Camera" }))
    .toHaveValue("creator framing to keep");
  await expect(planner.getByRole("button", { name: "Cancel planning" })).toHaveCount(0);
  await expect(planner.getByRole("status")).toContainText("Planning was canceled.");

  const unansweredInstruction = "Keep the fox alert beside the old marker.";
  const unansweredInstructionNote = () =>
    planner.getByTestId("failed-planning-instruction").filter({
      hasText: unansweredInstruction,
    });
  await planner.getByLabel("Your next instruction or answer").fill(unansweredInstruction);
  await planner.getByRole("button", { name: "Send creator turn" }).click();
  await expect(planner.getByRole("status")).toContainText("Planning failed.");
  await expect(planner.getByLabel("Your next instruction or answer")).toHaveValue(
    unansweredInstruction,
  );
  await expect(unansweredInstructionNote()).toContainText(unansweredInstruction);
  await expect(planner.getByLabel("Scenario proposal").locator("option").nth(0))
    .toHaveText("New revision clearing");
  await expect(planner.getByRole("textbox", { name: "Camera" }))
    .toHaveValue("creator framing to keep");
  await page.reload();
  await expect(unansweredInstructionNote()).toContainText(unansweredInstruction);
  await expect(planner.getByLabel("Your next instruction or answer")).toHaveValue(
    unansweredInstruction,
  );
  await expect(planner.getByLabel("Scenario proposal").locator("option").nth(0))
    .toHaveText("New revision clearing");
  await expect(planner.getByRole("textbox", { name: "Camera" }))
    .toHaveValue("creator framing to keep");

  const nextInstruction = "Keep the scene quiet beside the marker.";
  await planner.getByLabel("Your next instruction or answer").fill(nextInstruction);
  await planner.getByRole("button", { name: "Send creator turn" }).click();
  await expect.poll(() => planningRequests.length).toBe(6);
  const nextTurnBody = planningRequests[5].body;
  const nextTurns = nextTurnBody.turns as Array<{ role: string; content: string }>;
  expect(nextTurns.at(-1)).toEqual({ role: "creator", content: nextInstruction });
  expect(nextTurns).not.toContainEqual({ role: "creator", content: unansweredInstruction });
  expect(nextTurnBody).toMatchObject({
    active_proposal: { title: "New revision clearing" },
    creator_edits: { camera: "creator framing to keep" },
  });
  await expect(unansweredInstructionNote()).toContainText(unansweredInstruction);
  await expect(planner.getByText(/Saved edits belong/)).toBeVisible();
  await expect(planner.getByText("Camera: creator framing to keep")).toBeVisible();
  await expect(planner.getByRole("button", { name: "Accept proposal" })).toBeDisabled();
  await planner.getByRole("button", { name: /Apply saved edits/ }).click();
  await expect(planner.getByRole("textbox", { name: "Camera" })).toHaveValue("creator framing to keep");
  await expect(planner.getByRole("button", { name: "Accept proposal" })).toBeEnabled();

  const acceptedSceneIds = [
    `replanned-scene-${randomUUID()}`,
    `revision-selection-scene-${randomUUID()}`,
    `pending-post-scene-${randomUUID()}`,
    `boundary-scene-${randomUUID()}`,
  ];
  const acceptedEnvelopes = new Map<string, AcceptedEnvelope>();
  const acceptedBodies: Array<Record<string, unknown>> = [];
  let acceptanceCount = 0;
  let acceptanceReceiptReads = 0;
  let holdThirdAcceptancePost = false;
  let releaseThirdAcceptancePost!: () => void;
  let thirdAcceptancePostStarted!: () => void;
  let releaseAcceptedSceneRefresh!: () => void;
  let acceptedSceneRefreshStarted!: () => void;
  const thirdAcceptancePostReady = new Promise<void>((resolve) => {
    thirdAcceptancePostStarted = resolve;
  });
  const thirdAcceptancePostGate = new Promise<void>((resolve) => {
    releaseThirdAcceptancePost = resolve;
  });
  const acceptedSceneRefreshReady = new Promise<void>((resolve) => {
    acceptedSceneRefreshStarted = resolve;
  });
  const acceptedSceneRefreshGate = new Promise<void>((resolve) => {
    releaseAcceptedSceneRefresh = resolve;
  });
  await page.route("**/api/projects/*/scene-operations/*", async (route) => {
    acceptanceReceiptReads += 1;
    await route.fulfill({ json: { status: "absent" } });
  });
  await page.route("**/api/projects/*/scenes", async (route) => {
    if (route.request().method() === "GET") {
      await route.fulfill({ json: [...acceptedEnvelopes.values()] });
    } else {
      await route.continue();
    }
  });
  await page.route("**/api/projects/*/scene-planning/accept", async (route) => {
    if (route.request().method() !== "POST") {
      await route.continue();
      return;
    }
    const body = route.request().postDataJSON() as Record<string, unknown>;
    acceptedBodies.push(body);
    const acceptanceIndex = acceptanceCount;
    const acceptedSceneId = acceptedSceneIds[acceptanceIndex];
    if (!acceptedSceneId) throw new Error("unexpected extra scene acceptance");
    acceptanceCount += 1;
    const acceptedRevisionId = `accepted-revision-${randomUUID()}`;
    const createdAt = "2026-12-15T12:00:00Z";
    const revision = {
      revision_id: acceptedRevisionId,
      scene_id: acceptedSceneId,
      project_id: planningProjectId,
      revision_number: 1,
      created_at: createdAt,
      snapshot_digest: "a".repeat(64),
      character_binding: {
        project_id: planningProjectId,
        character_id: body.character_id,
        revision_id: body.character_revision_id,
        revision_digest: "b".repeat(64),
      },
      activity: body.activity,
      location: body.location,
      camera: body.camera,
      lighting: body.lighting,
      mood: body.mood,
    };
    const acceptedEnvelope: AcceptedEnvelope = {
      scene: {
        scene_id: acceptedSceneId,
        project_id: planningProjectId,
        created_at: createdAt,
        current_revision_id: acceptedRevisionId,
      },
      revision,
      compiled_prompt: "A quiet fox scene.",
      preview_digest: null,
      effective_scene_snapshot: null,
      preview_error: null,
    };
    acceptedEnvelopes.set(acceptedSceneId, acceptedEnvelope);
    if (acceptanceIndex === 2 && holdThirdAcceptancePost) {
      holdThirdAcceptancePost = false;
      thirdAcceptancePostStarted();
      await thirdAcceptancePostGate;
    }
    await route.fulfill({ status: 201, json: { accepted: true, ...acceptedEnvelope } });
  });
  let holdFirstDetail = true;
  for (const acceptedSceneId of acceptedSceneIds) {
    await page.route(`**/api/projects/*/scenes/${acceptedSceneId}`, async (route) => {
      const acceptedEnvelope = acceptedEnvelopes.get(acceptedSceneId);
      if (route.request().method() === "GET" && acceptedEnvelope) {
        if (acceptedSceneId === acceptedSceneIds[0] && holdFirstDetail) {
          holdFirstDetail = false;
          acceptedSceneRefreshStarted();
          await acceptedSceneRefreshGate;
        }
        await route.fulfill({ json: acceptedEnvelope });
      } else {
        await route.continue();
      }
    });
    await page.route(`**/api/projects/*/scenes/${acceptedSceneId}/revisions`, async (route) => {
      const acceptedEnvelope = acceptedEnvelopes.get(acceptedSceneId);
      if (route.request().method() === "POST" && acceptedEnvelope) {
        const body = route.request().postDataJSON();
        expect(body.expected_current_revision_id).toBe(acceptedEnvelope.scene.current_revision_id);
        const revisionId = randomUUID();
        const updated = {
          ...acceptedEnvelope,
          scene: { ...acceptedEnvelope.scene, current_revision_id: revisionId },
          revision: {
            ...acceptedEnvelope.revision,
            revision_id: revisionId,
            predecessor_revision_id: acceptedEnvelope.scene.current_revision_id,
            revision_number: 2,
            activity: body.activity,
            snapshot_digest: "c".repeat(64),
          },
        };
        acceptedEnvelopes.set(acceptedSceneId, updated);
        await route.fulfill({ status: 201, json: updated });
        return;
      }
      await route.fulfill({ json: acceptedEnvelope ? [acceptedEnvelope.revision] : [] });
    });
    await page.route(`**/api/projects/*/scenes/${acceptedSceneId}/generations`, async (route) => {
      await route.fulfill({ json: [] });
    });
  }
  const savedScenes = page.getByRole("complementary", { name: "Saved Scenes" }).getByLabel("Saved Scenes");
  await planner.getByRole("button", { name: "Accept proposal" }).click();
  await acceptedSceneRefreshReady;
  await expect(savedScenes.locator(`option[value="${acceptedSceneIds[0]}"]`)).toHaveCount(1);
  const sceneWorkspace = page.getByRole("region", { name: "Scenes" });
  await savedScenes.selectOption(acceptedSceneIds[0]);
  await expect(page.getByRole("heading", { name: "Scene · revision 1" })).toBeVisible();
  await sceneWorkspace.getByRole("textbox", { name: "Activity" }).last().fill("A later walk");
  await page.getByRole("button", { name: "Save Revision", exact: true }).click();
  const savedOption = savedScenes.locator(`option[value="${acceptedSceneIds[0]}"]`);
  await expect(savedOption).toHaveText("Revision 2 · A later walk");
  await page.getByRole("button", { name: "New Scene" }).click();
  await sceneWorkspace.getByRole("textbox", { name: "Camera" }).last().fill(
    "Keep this draft while acceptance finishes.",
  );
  await page.locator("#scene-prompt-override").fill("Keep this exact prompt.");
  await sceneWorkspace.getByLabel("Seed").fill("42");
  releaseAcceptedSceneRefresh();
  await expect(planner.getByRole("button", { name: "Scene accepted" })).toBeVisible();
  await expect(savedOption).toHaveText("Revision 2 · A later walk");
  await expect(savedScenes).toHaveValue("");
  await expect(savedScenes.locator(`option[value="${acceptedSceneIds[0]}"]`)).toHaveCount(1);
  await expect(sceneWorkspace.getByRole("textbox", { name: "Camera" }).last()).toHaveValue(
    "Keep this draft while acceptance finishes.",
  );
  await expect(page.locator("#scene-prompt-override")).toHaveValue("Keep this exact prompt.");
  await expect(sceneWorkspace.getByLabel("Seed")).toHaveValue("42");
  await savedScenes.selectOption(acceptedSceneIds[0]);
  await expect(page.getByRole("heading", { name: "Scene · revision 2" })).toBeVisible();
  await expect(sceneWorkspace.getByRole("textbox", { name: "Camera" }).last())
    .toHaveValue(String(acceptedEnvelopes.get(acceptedSceneIds[0])?.revision.camera));
  await expect(page.getByTestId("scene-effective-prompt")).toContainText("A quiet fox scene.");

  await page.getByRole("button", { name: "New Scene" }).click();
  await expect(sceneWorkspace.getByRole("heading", { name: "New Scene draft" })).toBeVisible();
  const sceneRevisionSelector = sceneWorkspace.getByLabel("Character revision").last();
  const selectedWorkspaceRevision = await sceneRevisionSelector.inputValue();
  const historicalRevisionId = await sceneRevisionSelector.locator("option").evaluateAll(
    (options, currentRevision) => options
      .map((option) => (option as HTMLOptionElement).value)
      .find((revisionId) => revisionId !== currentRevision && revisionId !== "") ?? null,
    selectedWorkspaceRevision,
  );
  expect(historicalRevisionId).toBeTruthy();
  expect(historicalRevisionId).not.toBe(currentRevisionId);
  await sceneRevisionSelector.selectOption(historicalRevisionId!);
  await expect(sceneRevisionSelector).toHaveValue(historicalRevisionId!);
  await planner.getByLabel("Your next instruction or answer").fill("Plan one more scene.");
  await planner.getByRole("button", { name: "Send creator turn" }).click();
  await expect.poll(() => planningRequests.length).toBe(7);
  await planner.getByLabel("Scenario proposal").selectOption("0");
  await planner.getByRole("button", { name: /Apply saved edits/ }).click();
  await expect(planner.getByRole("button", { name: "Accept proposal" })).toBeEnabled();
  await planner.getByRole("button", { name: "Accept proposal" }).click();
  await expect(planner.getByRole("button", { name: "Scene accepted" })).toBeVisible();
  await expect(savedScenes).toHaveValue("");
  await expect(savedScenes.locator(`option[value="${acceptedSceneIds[1]}"]`)).toHaveCount(1);
  await expect(sceneRevisionSelector).toHaveValue(historicalRevisionId!);

  await page.getByRole("button", { name: "New Scene" }).click();
  await planner.getByLabel("Your next instruction or answer").fill("Plan one final scene.");
  await planner.getByRole("button", { name: "Send creator turn" }).click();
  await expect.poll(() => planningRequests.length).toBe(8);
  await planner.getByLabel("Scenario proposal").selectOption("0");
  await planner.getByRole("button", { name: /Apply saved edits/ }).click();
  await expect(planner.getByRole("button", { name: "Accept proposal" })).toBeEnabled();
  holdThirdAcceptancePost = true;
  await planner.getByRole("button", { name: "Accept proposal" }).click();
  await thirdAcceptancePostReady;
  await sceneWorkspace.getByRole("textbox", { name: "Camera" }).last().fill(
    "Keep this draft while the acceptance POST is held.",
  );
  await page.locator("#scene-prompt-override").fill("Keep this prompt after the POST.");
  await sceneWorkspace.getByLabel("Seed").fill("84");
  releaseThirdAcceptancePost();
  await expect(planner.getByRole("button", { name: "Scene accepted" })).toBeVisible();
  await expect(savedScenes).toHaveValue("");
  await expect(savedScenes.locator(`option[value="${acceptedSceneIds[2]}"]`)).toHaveCount(1);
  await expect(sceneWorkspace.getByRole("textbox", { name: "Camera" }).last()).toHaveValue(
    "Keep this draft while the acceptance POST is held.",
  );
  await expect(page.locator("#scene-prompt-override")).toHaveValue("Keep this prompt after the POST.");
  await expect(sceneWorkspace.getByLabel("Seed")).toHaveValue("84");

  await page.getByRole("button", { name: "New Scene" }).click();
  await planner.getByLabel("Your next instruction or answer").fill("Plan one scene at the field limit.");
  await planner.getByRole("button", { name: "Send creator turn" }).click();
  await expect.poll(() => planningRequests.length).toBe(9);
  await planner.getByRole("button", { name: /Apply saved edits/ }).click();
  await expect(planner.getByRole("button", { name: "Accept proposal" })).toBeEnabled();
  const activityProposal = planner.getByRole("textbox", { name: "Activity" });
  const overlengthActivity = "🦊".repeat(4001);
  await activityProposal.fill(overlengthActivity);
  const postsBeforeOverlength = acceptanceCount;
  const receiptReadsBeforeOverlength = acceptanceReceiptReads;
  await planner.getByRole("button", { name: "Accept proposal" }).click();
  await expect(planner.getByRole("alert")).toContainText("Activity must be 4,000 characters or fewer");
  expect(acceptanceCount).toBe(postsBeforeOverlength);
  expect(acceptanceReceiptReads).toBe(receiptReadsBeforeOverlength);
  expect((await activityProposal.inputValue()) === overlengthActivity).toBe(true);
  const pendingAcceptance = await page.evaluate((id) => {
    const saved = sessionStorage.getItem(`scene-planning:v1:${id}`);
    if (!saved) throw new Error("Scene planning state was not persisted.");
    return JSON.parse(saved).pendingAcceptance;
  }, planningProjectId);
  expect(pendingAcceptance).toBeNull();

  const boundaryActivity = "🦊".repeat(4000);
  await activityProposal.fill(boundaryActivity);
  for (const name of ["Location", "Camera", "Lighting"]) {
    await planner.getByRole("textbox", { name }).fill(boundaryActivity);
  }
  const mood = planner.getByRole("textbox", { name: "Mood" });
  const byteBudget = await page.evaluate((id) => {
    const state = JSON.parse(sessionStorage.getItem(`scene-planning:v1:${id}`)!);
    const body = {
      character_id: state.characterId,
      character_revision_id: state.revisionId,
      source_operation_key: state.proposalSourceOperationKey,
      proposal_index: state.selectedProposalIndex,
      ...state.edits,
      mood: "",
    };
    return 64 * 1024 - new TextEncoder().encode(JSON.stringify(body)).length;
  }, planningProjectId);
  expect(byteBudget).toBeGreaterThan(0);
  expect(byteBudget).toBeLessThan(4000);
  const fullMood = "a".repeat(byteBudget);
  await mood.fill(fullMood + "b");
  await planner.getByRole("button", { name: "Accept proposal" }).click();
  await expect(planner.getByRole("alert")).toContainText("64 KiB");
  expect(acceptanceCount).toBe(postsBeforeOverlength);
  expect(acceptanceReceiptReads).toBe(receiptReadsBeforeOverlength);
  await expect(mood).toHaveValue(fullMood + "b");
  await mood.fill(fullMood);
  await planner.getByRole("button", { name: "Accept proposal" }).click();
  await expect(planner.getByRole("button", { name: "Scene accepted" })).toBeVisible();
  expect(acceptanceCount).toBe(postsBeforeOverlength + 1);
  expect(acceptedBodies[3]?.activity === boundaryActivity).toBe(true);
  expect(Buffer.byteLength(JSON.stringify(acceptedBodies[3]))).toBe(64 * 1024);
});

test("reconciles planning cancellation without replaying a submitted turn", async ({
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

  const planningRequests: PlanningRequest[] = [];
  const canceledKeys: string[] = [];
  const operationReadKeys: string[] = [];
  const operationReadPaths: string[] = [];
  const generationRequests: string[] = [];
  let projectId = "";
  let operationReads = 0;
  let legacyReadMode: "acknowledged" | "requested" | "malformed" | "unavailable" | "stale" = "acknowledged";
  let releaseLegacyRead!: () => void;
  let markLegacyReadStarted!: () => void;
  let markLegacyReadFinished!: () => void;
  const legacyReadGate = new Promise<void>((resolve) => {
    releaseLegacyRead = resolve;
  });
  const legacyReadReady = new Promise<void>((resolve) => {
    markLegacyReadStarted = resolve;
  });
  const legacyReadFinished = new Promise<void>((resolve) => {
    markLegacyReadFinished = resolve;
  });
  let releaseHeldRead!: () => void;
  let finishHeldRead!: () => void;
  let heldReadStarted!: () => void;
  const heldReadGate = new Promise<void>((resolve) => {
    releaseHeldRead = resolve;
  });
  const heldReadReady = new Promise<void>((resolve) => {
    heldReadStarted = resolve;
  });
  const heldReadFinished = new Promise<void>((resolve) => {
    finishHeldRead = resolve;
  });

  page.on("request", (request) => {
    const path = new URL(request.url()).pathname;
    if (request.method() === "POST" && /\/scenes\/[^/]+\/generations$/.test(path)) {
      generationRequests.push(path);
    }
  });
  await openPlanningStudio(page);
  await page.getByLabel("Owner password").fill(process.env.E2E_OWNER_PASSWORD!);
  await page.getByRole("button", { name: "Sign in" }).click();

  const projectName = `Cancellation ${randomUUID()}`;
  await page.getByLabel("Project name").fill(projectName);
  await page.getByRole("button", { name: "Create Project" }).click();
  await expect(page.getByRole("heading", { name: projectName })).toBeVisible();

  const characterName = `Cancellation fox ${randomUUID().slice(0, 8)}`;
  await page.getByLabel("Character name").fill(characterName);
  await page.getByRole("button", { name: "Add attribute" }).click();
  await page.getByLabel("Attribute key 1").fill("Species");
  await page.getByLabel("Attribute value 1").fill("Fox");
  await page.getByLabel("Choose image").setInputFiles({
    name: "cancellation-reference.png",
    mimeType: "image/png",
    buffer: readFileSync(join(process.env.E2E_DATA_ROOT!, "reference.png")),
  });
  await page.getByRole("button", { name: "Upload reference" }).click();
  await expect(page.getByRole("status")).toContainText("Imported cancellation-reference.png.");
  await page.locator('input[aria-label^="Use reference "]').first().check();
  await page.getByRole("button", { name: "Create character" }).click();
  await expect(page.getByRole("region", { name: characterName })).toBeVisible();

  const otherProjectName = `Cancellation other ${randomUUID()}`;
  await page.getByLabel("Project name").fill(otherProjectName);
  const otherProjectResponse = page.waitForResponse((response) => {
    const url = new URL(response.url());
    return response.request().method() === "POST" && url.pathname === "/api/projects";
  });
  await page.getByRole("button", { name: "Create Project" }).click();
  await otherProjectResponse;
  await page.locator(".project-choice").filter({ hasText: projectName }).click();

  await page.route("**/api/projects/*/characters/*/scene-planning", async (route) => {
    if (route.request().method() !== "POST") {
      await route.continue();
      return;
    }
    projectId = new URL(route.request().url()).pathname.split("/")[3];
    planningRequests.push({
      key: route.request().headers()["idempotency-key"] ?? "",
      body: route.request().postDataJSON() as Record<string, unknown>,
    });
    const index = planningRequests.length;
    await route.fulfill({
      status: 202,
      json: {
        accepted: true,
        operation: {
          job_id: `cancellation-job-${index}`,
          status: index === 1 ? "queued" : "running",
          response: null,
        },
      },
    });
  });
  await page.route(
    "**/api/projects/*/characters/*/scene-planning/operations/**",
    async (route) => {
      const request = route.request();
      const path = new URL(request.url()).pathname;
      const segments = path.split("/");
      const operationKey = path.endsWith("/cancel")
        ? segments.at(-2) ?? ""
        : segments.at(-1) ?? "";
      if (request.method() === "POST" && path.endsWith("/cancel")) {
        canceledKeys.push(operationKey);
        const operationIndex = planningRequests.findIndex((item) => item.key === operationKey) + 1;
        const cancellationCount = canceledKeys.filter((key) => key === operationKey).length;
        await route.fulfill({
          json: {
            operation: {
              job_id: `cancellation-job-${operationIndex}`,
              status: "canceled",
              cancellation_state:
                operationIndex === 1 || cancellationCount > 1 ? "acknowledged" : "requested",
              response: null,
            },
          },
        });
        return;
      }
      if (request.method() === "GET") {
        operationReads += 1;
        operationReadKeys.push(operationKey);
        operationReadPaths.push(path);
        if (operationReads === 1) {
          await route.fulfill({
            json: {
              operation: {
                job_id: "cancellation-job-2",
                status: "canceled",
                cancellation_state: "unrecognized",
                response: null,
              },
            },
          });
          return;
        }
        if (operationReads === 2) {
          heldReadStarted();
          await heldReadGate;
          await route.fulfill({
            json: {
              operation: {
                job_id: "cancellation-job-2",
                status: "canceled",
                cancellation_state: "acknowledged",
                response: null,
              },
            },
          });
          finishHeldRead();
          return;
        }
        if (operationReads === 3) {
          await route.fulfill({
            json: {
              operation: {
                job_id: "cancellation-job-2",
                status: "queued",
                cancellation_state: "too_late",
                response: null,
              },
            },
          });
          return;
        }
        if (legacyReadMode === "unavailable") {
          await route.fulfill({ status: 503, json: { detail: "Operation unavailable." } });
          return;
        }
        if (legacyReadMode === "stale") {
          markLegacyReadStarted();
          await legacyReadGate;
          await route.fulfill({
            json: {
              operation: {
                job_id: "cancellation-job-2",
                status: "canceled",
                cancellation_state: "acknowledged",
                response: null,
              },
            },
          });
          markLegacyReadFinished();
          return;
        }
        const legacyOperation = legacyReadMode === "requested"
          ? { status: "running", cancellation_state: "requested" }
          : legacyReadMode === "malformed"
            ? { status: "canceled", cancellation_state: "unrecognized" }
            : { status: "canceled", cancellation_state: "acknowledged" };
        await route.fulfill({
          json: {
            operation: {
              job_id: "cancellation-job-2",
              ...legacyOperation,
              response: null,
            },
          },
        });
        return;
      }
      await route.continue();
    },
  );

  const planner = page.getByRole("region", { name: "Plan a scene" });
  const planningCharacter = planner.getByLabel("Planning character");
  await expect(planningCharacter.locator("option")).toHaveCount(2);
  await planningCharacter.selectOption({ label: characterName });
  const planningRevision = planner.getByLabel("Character revision");
  await expect(planningRevision.locator("option")).toHaveCount(2);
  await planningRevision.selectOption({ index: 1 });
  await planner.getByLabel("Planning mode").selectOption("director");
  await planner.getByLabel("Creative brief").fill("Plan a quiet synthetic forest scene.");
  await planner.getByRole("button", { name: "Start planning" }).click();
  await expect(planner.getByRole("button", { name: "Cancel planning" })).toBeEnabled();
  await planner.getByRole("button", { name: "Cancel planning" }).click();
  await expect(planner.getByRole("status")).toContainText("Planning was canceled.");
  await expect(planner.getByRole("button", { name: "Reconcile planning" })).toHaveCount(0);

  await planner.getByRole("button", { name: "Start planning" }).click();
  await expect(planner.getByRole("button", { name: "Cancel planning" })).toBeEnabled();
  await planner.getByRole("button", { name: "Cancel planning" }).click();
  await expect(planner.getByRole("status")).toContainText("Cancellation is still being processed.");
  await expect(planner.getByRole("button", { name: "Cancel planning" })).toHaveCount(0);
  await expect(planner.getByRole("button", { name: "Reconcile planning" })).toBeVisible();
  expect(planningRequests).toHaveLength(2);
  const canceledOperationKey = planningRequests[1].key;
  expect(canceledOperationKey).toBeTruthy();
  expect(canceledKeys).toEqual([
    planningRequests[0].key,
    canceledOperationKey,
  ]);

  await page.reload();
  const restoredPlanner = page.getByRole("region", { name: "Plan a scene" });
  await expect(restoredPlanner.getByRole("button", { name: "Reconcile planning" })).toBeVisible();
  await expect(restoredPlanner.getByRole("button", { name: "Cancel planning" })).toHaveCount(0);
  await expect(restoredPlanner.getByRole("alert")).toContainText(
    "Cancellation outcome could not be confirmed. Use Reconcile planning before continuing.",
  );
  expect(planningRequests).toHaveLength(2);
  expect(canceledKeys).toHaveLength(2);

  await restoredPlanner.getByRole("button", { name: "Reconcile planning" }).click();
  await heldReadReady;
  await page.locator(".project-choice").filter({ hasText: otherProjectName }).click();
  await expect(page.getByRole("heading", { name: otherProjectName })).toBeVisible();
  releaseHeldRead();
  await heldReadFinished;
  expect(planningRequests).toHaveLength(2);
  expect(canceledKeys).toHaveLength(2);

  await page.locator(".project-choice").filter({ hasText: projectName }).click();
  const returnedPlanner = page.getByRole("region", { name: "Plan a scene" });
  await expect(returnedPlanner.getByRole("status")).toContainText("Planning operation: queued");
  await expect(returnedPlanner.getByRole("button", { name: "Cancel planning" })).toBeEnabled();
  await returnedPlanner.getByRole("button", { name: "Cancel planning" }).click();
  await expect(returnedPlanner.getByRole("status")).toContainText("Planning was canceled.");
  await expect(returnedPlanner.getByRole("button", { name: "Reconcile planning" })).toHaveCount(0);
  expect(canceledKeys).toEqual([
    planningRequests[0].key,
    canceledOperationKey,
    canceledOperationKey,
  ]);
  expect(operationReadKeys).toEqual([
    canceledOperationKey,
    canceledOperationKey,
    canceledOperationKey,
  ]);
  expect(planningRequests.map((request) => request.key)).toEqual([
    planningRequests[0].key,
    canceledOperationKey,
  ]);
  expect(generationRequests).toEqual([]);
  const restoredState = await page.evaluate((selectedProjectId) => {
    const saved = sessionStorage.getItem(`scene-planning:v1:${selectedProjectId}`);
    if (!saved) return null;
    const state = JSON.parse(saved);
    return { key: state.submitted?.key, resolved: state.submittedResolved };
  }, projectId);
  expect(restoredState).toEqual({ key: canceledOperationKey, resolved: true });

  const seedLegacyCanceledSnapshot = () => page.evaluate((selectedProjectId) => {
    const storageKey = `scene-planning:v1:${selectedProjectId}`;
    const saved = sessionStorage.getItem(storageKey);
    if (!saved) throw new Error("Scene planning state was not persisted.");
    const state = JSON.parse(saved);
    if (!state.submitted?.key || !state.submitted.characterId || !state.operation) {
      throw new Error("The synthetic cancellation snapshot is incomplete.");
    }
    const operation = { ...state.operation };
    delete operation.cancellation_state;
    operation.status = "canceled";
    operation.response = null;
    state.operation = operation;
    state.response = null;
    state.submittedResolved = true;
    sessionStorage.setItem(storageKey, JSON.stringify(state));
    return { key: state.submitted.key, characterId: state.submitted.characterId };
  }, projectId);
  const readLegacyRecoveryState = () => page.evaluate((selectedProjectId) => {
    const saved = sessionStorage.getItem(`scene-planning:v1:${selectedProjectId}`);
    if (!saved) return null;
    const state = JSON.parse(saved);
    return {
      key: state.submitted?.key ?? null,
      resolved: state.submittedResolved,
      status: state.operation?.status ?? null,
      cancellationState: Object.hasOwn(state.operation ?? {}, "cancellation_state")
        ? state.operation.cancellation_state
        : null,
    };
  }, projectId);

  legacyReadMode = "acknowledged";
  const legacySnapshot = await seedLegacyCanceledSnapshot();
  expect(legacySnapshot.key).toBe(canceledOperationKey);
  await page.reload();
  await expect.poll(() => operationReads).toBe(4);
  await expect(page.getByRole("status")).toContainText("Planning was canceled.");
  expect(await readLegacyRecoveryState()).toMatchObject({
    key: canceledOperationKey,
    resolved: true,
    status: "canceled",
    cancellationState: "acknowledged",
  });

  legacyReadMode = "requested";
  await seedLegacyCanceledSnapshot();
  await page.reload();
  await expect.poll(() => operationReads).toBe(5);
  const legacyPlanner = page.getByRole("region", { name: "Plan a scene" });
  await expect(legacyPlanner.getByRole("status")).toContainText(
    "Cancellation is still being processed.",
  );
  await expect(legacyPlanner.getByRole("button", { name: "Reconcile planning" })).toBeVisible();
  await expect(legacyPlanner.getByRole("button", { name: "Cancel planning" })).toHaveCount(0);
  expect(await readLegacyRecoveryState()).toMatchObject({
    key: canceledOperationKey,
    resolved: false,
    status: "running",
    cancellationState: "requested",
  });

  legacyReadMode = "malformed";
  await seedLegacyCanceledSnapshot();
  await page.reload();
  await expect.poll(() => operationReads).toBe(6);
  await expect(page.getByRole("alert")).toContainText(
    "Cancellation outcome could not be confirmed. Use Reconcile planning before continuing.",
  );
  expect(await readLegacyRecoveryState()).toMatchObject({
    key: canceledOperationKey,
    resolved: false,
    status: "canceled",
    cancellationState: null,
  });

  legacyReadMode = "unavailable";
  await seedLegacyCanceledSnapshot();
  await page.reload();
  await expect.poll(() => operationReads).toBe(7);
  await expect(page.getByRole("alert")).toContainText(
    "Cancellation outcome could not be confirmed. Use Reconcile planning before continuing.",
  );
  expect(await readLegacyRecoveryState()).toMatchObject({
    key: canceledOperationKey,
    resolved: false,
    status: "canceled",
    cancellationState: null,
  });
  legacyReadMode = "stale";
  await seedLegacyCanceledSnapshot();
  await page.reload();
  await legacyReadReady;
  await expect.poll(async () => (await readLegacyRecoveryState())?.resolved).toBe(false);
  await page.locator(".project-choice").filter({ hasText: otherProjectName }).click();
  await expect(page.getByRole("heading", { name: otherProjectName })).toBeVisible();
  releaseLegacyRead();
  await legacyReadFinished;
  expect(await readLegacyRecoveryState()).toMatchObject({
    key: canceledOperationKey,
    resolved: false,
    status: "canceled",
    cancellationState: null,
  });
  expect(operationReadKeys.slice(3)).toEqual(Array(5).fill(canceledOperationKey));
  expect(operationReadPaths.slice(3)).toEqual(
    Array(5).fill(
      `/api/projects/${projectId}/characters/${legacySnapshot.characterId}` +
        `/scene-planning/operations/${canceledOperationKey}`,
    ),
  );
  expect(planningRequests).toHaveLength(2);
  expect(canceledKeys).toHaveLength(3);
  expect(generationRequests).toEqual([]);
});

test("reconciles persisted overlength acceptance snapshots before correction", async ({ page, baseURL }) => {
  const origin = new URL(baseURL!).origin;
  await page.route("**/*", async (route) => {
    if (new URL(route.request().url()).origin !== origin) {
      await route.abort("blockedbyclient");
      return;
    }
    await route.continue();
  });

  const recoveryKey = "persisted-overlength-acceptance";
  const oversizedKey = "persisted-oversized-acceptance";
  const recoveredSceneId = "receipt-recovered-scene";
  let projectId = "";
 let receiptMode: "http-error" | "timeout" | "malformed" | "mismatch" | "field-mismatch" | "committed" | "absent" = "http-error";
  let acceptedEnvelope: AcceptedEnvelope | null = null;
  let mismatchedEnvelope: AcceptedEnvelope | null = null;
 let fieldMismatchedEnvelope: AcceptedEnvelope | null = null;
  const receiptKeys: string[] = [];
  const acceptancePosts: AcceptanceRequest[] = [];
  const planningRequests: PlanningRequest[] = [];
  const generationRequests: string[] = [];
  const followUpProposalTitle = "Quiet ridge follow-up";

  page.on("request", (request) => {
    const path = new URL(request.url()).pathname;
    if (request.method() === "POST" && /\/scenes\/[^/]+\/generations$/.test(path)) {
      generationRequests.push(path);
    }
  });

  await page.route("**/api/projects/*/characters/*/scene-planning", async (route) => {
    if (route.request().method() !== "POST") {
      await route.continue();
      return;
    }
    projectId = new URL(route.request().url()).pathname.split("/")[3];
    planningRequests.push({
      key: route.request().headers()["idempotency-key"] ?? "",
      body: route.request().postDataJSON() as Record<string, unknown>,
    });
    const planningRequestNumber = planningRequests.length;
    const proposal = {
      title: planningRequestNumber === 2 ? followUpProposalTitle : "Quiet ridge",
      summary: "A careful observation in a calm place.",
      theme: "Patient attention",
      fields: {
        activity: "examining a silver fern",
        location: "beside a basalt ridge",
        camera: "medium three-quarter view",
        lighting: "amber rim light and cool fill",
        mood: "quiet wonder",
      },
    };
    await route.fulfill({
      status: 202,
      json: {
        accepted: true,
        operation: {
          job_id: `persisted-acceptance-planning-${planningRequestNumber}`,
          status: "succeeded",
          response: {
            status: "proposals",
            message: "A synthetic proposal is ready.",
            proposals: [proposal],
          },
        },
      },
    });
  });

  await page.route("**/api/projects/*/scene-operations/*", async (route) => {
    const key = decodeURIComponent(new URL(route.request().url()).pathname.split("/").at(-1)!);
    receiptKeys.push(key);
    if ((key !== recoveryKey && key !== oversizedKey) || receiptMode === "absent") {
      await route.fulfill({ json: { status: "absent" } });
      return;
    }
    if (receiptMode === "http-error") {
      await route.fulfill({
        status: 503,
        json: { detail: "The saved Scene receipt is unavailable." },
      });
      return;
    }
    if (receiptMode === "timeout") {
      await route.abort("timedout");
      return;
    }
  if (receiptMode === "malformed") {
    await route.fulfill({ json: { status: "unknown" } });
    return;
  }
  const receipt = receiptMode === "mismatch"
    ? mismatchedEnvelope
    : receiptMode === "field-mismatch"
      ? fieldMismatchedEnvelope
      : acceptedEnvelope;
    if (!receipt) throw new Error("The test receipt was not prepared.");
    await route.fulfill({ json: { status: "committed", ...receipt } });
  });

  await page.route("**/api/projects/*/scene-planning/accept", async (route) => {
    if (route.request().method() !== "POST") {
      await route.continue();
      return;
    }
    acceptancePosts.push({
      key: route.request().headers()["idempotency-key"] ?? "",
      body: route.request().postDataJSON() as Record<string, unknown>,
    });
    await route.fulfill({
      status: 422,
      json: { detail: "The acceptance request was rejected." },
    });
  });

  await page.route("**/api/projects/*/scenes", async (route) => {
    const path = new URL(route.request().url()).pathname;
    if (
      route.request().method() === "GET" &&
      path === "/api/projects/" + projectId + "/scenes"
    ) {
      await route.fulfill({ json: acceptedEnvelope ? [acceptedEnvelope] : [] });
      return;
    }
    await route.continue();
  });

  await openPlanningStudio(page);
  await page.getByLabel("Owner password").fill(process.env.E2E_OWNER_PASSWORD!);
  await page.getByRole("button", { name: "Sign in" }).click();
  await expect(page.getByRole("heading", { name: "Your Projects" })).toBeVisible();
  const projectName = "Persisted acceptance " + randomUUID();
  await page.getByLabel("Project name").fill(projectName);
  await page.getByRole("button", { name: "Create Project" }).click();
  await expect(page.getByRole("heading", { name: projectName })).toBeVisible();

  const characterName = "Receipt fox " + randomUUID().slice(0, 8);
  await page.getByLabel("Character name").fill(characterName);
  await page.getByRole("button", { name: "Add attribute" }).click();
  await page.getByLabel("Attribute key 1").fill("Species");
  await page.getByLabel("Attribute value 1").fill("Fox");
  await page.getByLabel("Choose image").setInputFiles({
    name: "persisted-acceptance-reference.png",
    mimeType: "image/png",
    buffer: readFileSync(join(process.env.E2E_DATA_ROOT!, "reference.png")),
  });
  await page.getByRole("button", { name: "Upload reference" }).click();
  await expect(page.getByRole("status")).toContainText(
    "Imported persisted-acceptance-reference.png.",
  );
  await page.locator('input[aria-label^="Use reference "]').first().check();
  await page.getByRole("button", { name: "Create character" }).click();

  const planner = page.getByRole("region", { name: "Plan a scene" });
  await planner.getByLabel("Planning character").selectOption({ index: 1 });
  await planner.getByLabel("Character revision").selectOption({ index: 1 });
  await planner.getByLabel("Creative brief").fill("Plan a synthetic scene at first light.");
  await planner.getByRole("button", { name: "Start planning" }).click();
  await expect(planner.getByLabel("Scenario proposal")).toHaveValue("0");
  const moodEdit = "Creator mood to preserve.";
  const unsentInstruction = "Keep the ridge visible in the next proposal.";
  await planner.getByRole("textbox", { name: "Mood" }).fill(moodEdit);
  await planner.getByLabel("Your next instruction or answer").fill(unsentInstruction);

  const pending = await page.evaluate(({ id, key }) => {
    const saved = sessionStorage.getItem("scene-planning:v1:" + id);
    if (!saved) throw new Error("Scene planning state was not persisted.");
    const state = JSON.parse(saved);
    const proposal = state.proposals[state.selectedProposalIndex ?? 0];
    if (!proposal || !state.proposalSourceOperationKey) {
      throw new Error("The synthetic proposal identity was not saved.");
    }
    const body = {
      character_id: state.characterId,
      character_revision_id: state.revisionId,
      source_operation_key: state.proposalSourceOperationKey,
      proposal_index: state.selectedProposalIndex,
      ...proposal.fields,
      ...state.edits,
      activity: "🦊".repeat(4001),
    };
    state.pendingAcceptance = { key, body };
    sessionStorage.setItem("scene-planning:v1:" + id, JSON.stringify(state));
    return {
      body,
      characterId: state.characterId,
      revisionId: state.revisionId,
      edit: state.edits.mood,
      draftTurn: state.draftTurn,
    };
  }, { id: projectId, key: recoveryKey });

  const makeEnvelope = (
    targetProjectId: string,
    sceneId: string,
    body: Record<string, unknown>,
  ): AcceptedEnvelope => {
    const revisionId = "receipt-revision-" + sceneId;
    const createdAt = "2026-12-18T12:00:00Z";
    return {
      scene: {
        scene_id: sceneId,
        project_id: targetProjectId,
        created_at: createdAt,
        current_revision_id: revisionId,
      },
      revision: {
        revision_id: revisionId,
        scene_id: sceneId,
        project_id: targetProjectId,
        revision_number: 1,
        created_at: createdAt,
        snapshot_digest: "a".repeat(64),
        character_binding: {
          project_id: targetProjectId,
          character_id: body.character_id,
          revision_id: body.character_revision_id,
          revision_digest: "b".repeat(64),
        },
        activity: body.activity,
        location: body.location,
        camera: body.camera,
        lighting: body.lighting,
        mood: body.mood,
      },
      compiled_prompt: null,
      preview_digest: null,
      effective_scene_snapshot: null,
      preview_error: null,
    };
  };
  acceptedEnvelope = makeEnvelope(projectId, recoveredSceneId, pending.body);
  mismatchedEnvelope = makeEnvelope("different-project", "mismatched-receipt-scene", pending.body);
  fieldMismatchedEnvelope = {
    ...acceptedEnvelope,
    revision: { ...acceptedEnvelope.revision, activity: "A different committed activity." },
  };
  const acceptedRevision = acceptedEnvelope.revision;
  await page.route("**/api/projects/*/scenes/" + recoveredSceneId, async (route) => {
    await route.fulfill({
      status: 503,
      json: { detail: "The optional Scene detail refresh failed." },
    });
  });
  await page.route("**/api/projects/*/scenes/" + recoveredSceneId + "/revisions", async (route) => {
    await route.fulfill({ json: [acceptedRevision] });
  });
  await page.route("**/api/projects/*/scenes/" + recoveredSceneId + "/generations", async (route) => {
    await route.fulfill({ json: [] });
  });

  const readPendingState = () => page.evaluate((id) => {
    const saved = sessionStorage.getItem("scene-planning:v1:" + id);
    if (!saved) throw new Error("Scene planning state was not restored.");
    const state = JSON.parse(saved);
    return {
      key: state.pendingAcceptance?.key ?? null,
      activityLength: state.pendingAcceptance
        ? Array.from(state.pendingAcceptance.body.activity ?? "").length
        : null,
      moodEdit: state.edits.mood,
      draftTurn: state.draftTurn,
      acceptedProposalKeys: state.acceptedProposalKeys,
    };
  }, projectId);

  const reconcileAcceptance = planner.getByRole("button", { name: "Reconcile acceptance" });
  const unavailable = "The saved Scene receipt is unavailable.";
  const mismatch = "The saved Scene receipt does not match this acceptance.";
  const uncertainReceipts = [
    ["http-error", unavailable],
    ["timeout", "Failed to fetch"],
    ["malformed", "The server returned an invalid Scene operation receipt."],
    ["mismatch", mismatch],
    ["field-mismatch", mismatch],
  ] as const;

  for (const [index, [mode, expectedError]] of uncertainReceipts.entries()) {
    receiptMode = mode;
    await page.reload();
    // Request arrival alone does not mean the panel has handled the receipt.
    await expect(planner.getByRole("alert")).toHaveText(expectedError);
    await expect(reconcileAcceptance).toBeVisible();
    await expect(reconcileAcceptance).toBeEnabled();
    await expect(planner.getByRole("button", { name: "Accept proposal" })).toHaveCount(0);
    expect(receiptKeys).toEqual(Array(index + 1).fill(recoveryKey));
    expect(acceptancePosts).toEqual([]);
    expect(await readPendingState()).toMatchObject({
      key: recoveryKey,
      activityLength: 4001,
      moodEdit,
      draftTurn: unsentInstruction,
    });
  }

  receiptMode = "committed";
  await page.reload();
  await expect(planner.getByRole("button", { name: "Scene accepted" })).toBeVisible();
  expect(receiptKeys).toEqual(Array(6).fill(recoveryKey));
  expect(acceptancePosts).toEqual([]);
  const settledState = await readPendingState();
  expect(settledState).toMatchObject({
    key: null,
    activityLength: null,
    moodEdit,
    draftTurn: unsentInstruction,
  });
  expect(settledState.acceptedProposalKeys).toContain(
    JSON.stringify([pending.body.source_operation_key, pending.body.proposal_index]),
  );
  const savedScenes = page.getByRole("complementary", { name: "Saved Scenes" })
    .getByLabel("Saved Scenes");
  await expect(savedScenes.locator('option[value="' + recoveredSceneId + '"]')).toHaveCount(1);
  await expect(savedScenes).toHaveValue("");
  await expect(page.getByRole("region", { name: "Scenes" })
    .getByRole("heading", { name: "New Scene draft" })).toBeVisible();

  await planner.getByRole("button", { name: "Send creator turn" }).click();
  await expect.poll(() => planningRequests.length).toBe(2);
  const followUpPlanningKey = planningRequests[1]?.key;
  if (!followUpPlanningKey) throw new Error("The second planning request has no operation key.");
  expect(followUpPlanningKey).not.toBe(planningRequests[0]?.key);
  await expect.poll(() => page.evaluate((id) => {
    const saved = sessionStorage.getItem("scene-planning:v1:" + id);
    if (!saved) return null;
    const state = JSON.parse(saved);
    return {
      submittedKey: state.submitted?.key ?? null,
      submittedResolved: state.submittedResolved,
      responseStatus: state.response?.status ?? null,
      operationJobId: state.operation?.job_id ?? null,
      operationStatus: state.operation?.status ?? null,
      proposalSourceOperationKey: state.proposalSourceOperationKey,
      proposalTitle: state.proposals[state.selectedProposalIndex ?? 0]?.title ?? null,
    };
  }, projectId)).toEqual({
    submittedKey: followUpPlanningKey,
    submittedResolved: true,
    responseStatus: "proposals",
    operationJobId: "persisted-acceptance-planning-2",
    operationStatus: "succeeded",
    proposalSourceOperationKey: followUpPlanningKey,
    proposalTitle: followUpProposalTitle,
  });
  const applySavedEdits = planner.getByRole("button", {
    name: "Apply saved edits to selected proposal",
  });
  await expect(applySavedEdits).toBeVisible();
  await expect(applySavedEdits).toBeEnabled();
  await applySavedEdits.click();
  await expect(planner.getByRole("textbox", { name: "Activity" })).toBeEnabled();
  const nextMoodEdit = "Follow-up mood to preserve.";
  const nextUnsentInstruction = "Leave the proposal open for another edit.";
  await planner.getByRole("textbox", { name: "Mood" }).fill(nextMoodEdit);
  await planner.getByLabel("Your next instruction or answer").fill(nextUnsentInstruction);
  const absentKey = "persisted-overlength-acceptance-absent";
  const absentPending = await page.evaluate(({ id, key }) => {
    const saved = sessionStorage.getItem("scene-planning:v1:" + id);
    if (!saved) throw new Error("The follow-up planning state was not persisted.");
    const state = JSON.parse(saved);
    const proposal = state.proposals[state.selectedProposalIndex ?? 0];
    if (!proposal || !state.proposalSourceOperationKey) {
      throw new Error("The follow-up proposal identity was not saved.");
    }
    const body = {
      character_id: state.characterId,
      character_revision_id: state.revisionId,
      source_operation_key: state.proposalSourceOperationKey,
      proposal_index: state.selectedProposalIndex,
      ...proposal.fields,
      ...state.edits,
      activity: "🦊".repeat(4001),
    };
    state.pendingAcceptance = { key, body };
    sessionStorage.setItem("scene-planning:v1:" + id, JSON.stringify(state));
    return { body };
  }, { id: projectId, key: absentKey });
  receiptMode = "absent";
  await page.reload();
  await expect.poll(() => receiptKeys.length).toBe(7);
  await expect(planner.getByRole("alert")).toContainText(
    "Activity must be 4,000 characters or fewer",
  );
  expect(acceptancePosts).toEqual([]);
  expect(await readPendingState()).toMatchObject({
    key: null,
    activityLength: null,
    moodEdit: nextMoodEdit,
    draftTurn: nextUnsentInstruction,
  });
  await page.evaluate(({ id, key, body }) => {
    const storageKey = "scene-planning:v1:" + id;
    const state = JSON.parse(sessionStorage.getItem(storageKey)!);
    const field = "🌿".repeat(4000);
    state.pendingAcceptance = {
      key,
      body: { ...body, activity: field, location: field, camera: field, lighting: field, mood: field },
    };
    sessionStorage.setItem(storageKey, JSON.stringify(state));
  }, { id: projectId, key: oversizedKey, body: absentPending.body });
  receiptMode = "http-error";
  await page.reload();
  await expect(planner.getByRole("alert")).toHaveText(unavailable);
  await expect(reconcileAcceptance).toBeEnabled();
  expect(receiptKeys.at(-1)).toBe(oversizedKey);
  expect((await readPendingState()).key).toBe(oversizedKey);
  expect(acceptancePosts).toEqual([]);
  receiptMode = "absent";
  await reconcileAcceptance.click();
  await expect(planner.getByRole("alert")).toContainText("64 KiB");
  expect(receiptKeys.slice(-2)).toEqual([oversizedKey, oversizedKey]);
  expect(acceptancePosts).toEqual([]);
  expect(await readPendingState()).toMatchObject({
    key: null, moodEdit: nextMoodEdit, draftTurn: nextUnsentInstruction,
  });

  const correctedActivity = "Corrected activity from the current proposal.";
  const freshAcceptanceResponsePromise = page.waitForResponse((response) => {
    const request = response.request();
    return request.method() === "POST" &&
      new URL(request.url()).pathname.endsWith("/scene-planning/accept");
  });
  await planner.getByRole("textbox", { name: "Activity" }).fill(correctedActivity);
  await planner.getByRole("button", { name: "Accept proposal" }).click();
  await expect.poll(() => acceptancePosts.length).toBe(1);
  const freshAcceptanceResponse = await freshAcceptanceResponsePromise;
  expect(freshAcceptanceResponse.status()).toBe(422);
  expect(await freshAcceptanceResponse.json()).toEqual({
    detail: "The acceptance request was rejected.",
  });
  await expect(planner.getByRole("alert")).toContainText("The acceptance request was rejected.");
  const reconcileAfterAmbiguousResponse = planner.getByRole("button", {
    name: "Reconcile acceptance",
  });
  await expect(reconcileAfterAmbiguousResponse).toBeVisible();
  await expect(reconcileAfterAmbiguousResponse).toBeEnabled();
  expect(acceptancePosts[0].key).not.toBe(absentKey);
  expect(acceptancePosts[0].key).not.toBe(oversizedKey);
  expect(acceptancePosts[0].body.activity).toBe(correctedActivity);
  expect(acceptancePosts[0].body.mood).toBe(nextMoodEdit);
  expect(acceptancePosts[0].key).not.toBe(recoveryKey);
  expect(await readPendingState()).toMatchObject({
    key: acceptancePosts[0].key,
    activityLength: correctedActivity.length,
    moodEdit: nextMoodEdit,
    draftTurn: nextUnsentInstruction,
  });
  expect(Array.from(absentPending.body.activity).length).toBe(4001);
  expect(generationRequests).toEqual([]);
});
