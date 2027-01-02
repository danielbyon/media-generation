import { readFileSync } from "node:fs";
import { join } from "node:path";
import { expect, test } from "@playwright/test";
import type { Page } from "@playwright/test";

const project = {
  project_id: "project-a",
  name: "Project A",
  created_at: "2026-01-01T00:00:00Z",
};
const otherProject = {
  project_id: "project-b",
  name: "Project B",
  created_at: "2026-01-05T00:00:00Z",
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
  controlRequests: { action: string; body: string }[];
  controlReceipts: Record<string, unknown>[];
  sceneRequests: { key: string; body: string }[];
  operationLookups: number;
  operationLookupKeys: string[];
  sceneOperationLookups: number;
  sceneSaves: number;
  previewDigestsReturned: string[];
  setDurableReceipt: (receipt: Record<string, unknown> | null, persistToHistory?: boolean) => void;
};

type SceneReceiptRevision = {
  activity_state: string;
  parent_scene_id: string | null;
};

async function mockStudio(
  page: Page,
  options: {
    withScene?: boolean;
    sceneParentId?: string;
    sceneFieldOverrides?: Record<string, unknown>;
    withSecondScene?: boolean;
    withHistoricalRevision?: boolean;
    withSecondProject?: boolean;
    admitOnFirstPost?: boolean;
    rejectSceneReadAfterSave?: boolean;
    loseFirstSceneSaveBeforeCommit?: boolean;
    commitFirstSceneSaveBeforeLostResponse?: boolean;
    alterFirstCommittedSceneRevision?: (revision: SceneReceiptRevision) => void;
    failFirstSceneReceiptLookup?: boolean;
    rejectFirstSceneSaveStatus?: number;
    rejectFirstSceneRevisionStatus?: number;
    rejectFirstGenerationStatus?: number;
    fulfillFirstGeneration?: boolean;
    generationStatus?: string;
    generationDispatchState?: string;
    generationDispatchReason?: string;
    previewDigestAfterFirstGeneration?: string;
    alterFirstGenerationReceipt?: (receipt: Record<string, unknown>) => void;
    alterCancellationReceipt?: (receipt: Record<string, unknown>) => void;
    rejectReplayAsStale?: boolean;
    beforeGenerationSubmit?: () => Promise<void>;
    beforeFirstGenerationResponse?: () => Promise<void>;
    beforeGenerationHistoryReply?: (sceneId: string, history: Record<string, unknown>[]) => Promise<void>;
    afterGenerationHistoryReply?: (sceneId: string, history: Record<string, unknown>[]) => Promise<void>;
    rejectGenerationHistoryRead?: (read: number) => boolean;
    beforeGenerationControlReply?: (action: string, receipt: Record<string, unknown>) => Promise<void>;
    beforeGenerationOperationLookup?: (lookup: number, operationKey: string) => Promise<void>;
    failGenerationOperationLookup?: (lookup: number) => boolean;
    snapshotGenerationOperationBeforeWait?: boolean;
    matchOperationLookupKey?: boolean;
    beforeSceneOperationLookup?: (lookup: number) => Promise<void>;
    beforeSceneRead?: (sceneId: string, envelope: Record<string, any>) => Promise<void>;
  } = {},
): Promise<MockStudio> {
  let sceneEnvelopes: Record<string, any>[] = options.withScene
    ? [makeSceneEnvelope({
      activity: "walking",
      parent_scene_id: options.sceneParentId ?? null,
      ...options.sceneFieldOverrides,
    })]
    : [];
  if (options.withSecondScene) {
    sceneEnvelopes = [
      ...sceneEnvelopes,
      makeSceneEnvelope({ activity: "sleeping" }, "scene-b", "scene-rev-b"),
    ];
  }
  const generationHistory = new Map<string, Record<string, unknown>[]>();
  const sceneRevisionHistory = new Map<string, Record<string, unknown>[]>();
  for (const envelope of sceneEnvelopes) {
    if (options.withHistoricalRevision && envelope.scene.scene_id === "scene-a") {
      const historicalRevision = {
        ...envelope.revision,
        revision_id: "scene-rev-a-historical",
        revision_number: 1,
        predecessor_revision_id: null,
        activity: "earlier activity",
      };
      envelope.revision.revision_number = 2;
      envelope.revision.predecessor_revision_id = historicalRevision.revision_id;
      sceneRevisionHistory.set(envelope.scene.scene_id, [envelope.revision, historicalRevision]);
    } else {
      sceneRevisionHistory.set(envelope.scene.scene_id, [envelope.revision]);
    }
  }
  const sceneOperations = new Map<string, Record<string, any>>();
  let durableReceipt: Record<string, unknown> | null = null;
  let operationLookups = 0;
  let generationHistoryReads = 0;
  const operationLookupKeys: string[] = [];
  let sceneOperationLookups = 0;
  let sceneSaves = 0;
  const requests: { key: string; body: string }[] = [];
  const controlRequests: { action: string; body: string }[] = [];
  const controlReceipts: Record<string, unknown>[] = [];
  const sceneRequests: { key: string; body: string }[] = [];
  const previewDigestsReturned: string[] = [];

  await page.route("**/api/**", async (route) => {
    const request = route.request();
    const path = new URL(request.url()).pathname;
    if (path === "/api/auth/session") {
      await route.fulfill({ json: { authenticated: true, csrf_token: "csrf-fixture" } });
    } else if (path === "/api/projects" && request.method() === "GET") {
      await route.fulfill({ json: options.withSecondProject ? [project, otherProject] : [project] });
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
  } else if (path === `/api/projects/${project.project_id}/scene-runtime`) {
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
    } else if (path === `/api/projects/${project.project_id}/scenes` && request.method() === "GET") {
      previewDigestsReturned.push(...sceneEnvelopes.map((item) => item.preview_digest));
      await route.fulfill({ json: sceneEnvelopes });
    } else if (path === `/api/projects/${project.project_id}/scenes` && request.method() === "POST") {
      const key = request.headers()["idempotency-key"] ?? "";
      const requestBody = request.postData() ?? "";
      sceneRequests.push({ key, body: requestBody });
      const existing = sceneOperations.get(key);
      if (existing) {
        await route.fulfill({ status: 200, json: existing });
      } else if (options.rejectFirstSceneSaveStatus && sceneRequests.length === 1) {
        await route.fulfill({
          status: options.rejectFirstSceneSaveStatus,
          json: { detail: "The saved Scene head has changed" },
        });
      } else if (options.loseFirstSceneSaveBeforeCommit && sceneRequests.length === 1) {
        await route.abort("failed");
      } else {
        const body = JSON.parse(requestBody) as Record<string, unknown>;
        const saved = makeSceneEnvelope(body);
        if (sceneRequests.length === 1) options.alterFirstCommittedSceneRevision?.(saved.revision);
        sceneEnvelopes = [...sceneEnvelopes, saved];
        sceneRevisionHistory.set(saved.scene.scene_id, [saved.revision]);
        sceneOperations.set(key, saved);
        sceneSaves++;
        if (options.commitFirstSceneSaveBeforeLostResponse && sceneRequests.length === 1) {
          await route.abort("failed");
        } else {
          await route.fulfill({ status: 201, json: saved });
        }
      }
    } else if (path.startsWith(`/api/projects/${project.project_id}/scene-operations/`)) {
      sceneOperationLookups++;
      await options.beforeSceneOperationLookup?.(sceneOperationLookups);
      if (options.failFirstSceneReceiptLookup && sceneOperationLookups === 1) {
        await route.fulfill({ status: 503, json: { detail: "Receipt store unavailable" } });
      } else {
        const key = path.split("/").at(-1) ?? "";
        const saved = sceneOperations.get(key);
        await route.fulfill({
          json: saved ? { status: "committed", ...saved } : { status: "absent" },
        });
      }
    } else if (/\/scenes\/[^/]+\/artifacts\/[^/]+\/image$/.test(path)) {
      await route.fulfill({
        status: 200,
        contentType: "image/png",
        body: readFileSync(join(process.env.E2E_DATA_ROOT!, "reference.png")),
      });
    } else if (path.startsWith(`/api/projects/${project.project_id}/scenes/`)) {
      const sceneId = path.split("/")[5];
      const envelope = sceneEnvelopes.find((item) => item.scene.scene_id === sceneId);
      if (path.endsWith("/revisions")) {
        if (request.method() === "GET") {
          await route.fulfill({ json: sceneRevisionHistory.get(sceneId) ?? [] });
        } else if (options.rejectFirstSceneRevisionStatus && sceneRequests.length === 0) {
          const key = request.headers()["idempotency-key"] ?? "";
          sceneRequests.push({ key, body: request.postData() ?? "" });
          await route.fulfill({
            status: options.rejectFirstSceneRevisionStatus,
            json: { detail: "The saved Scene head has changed" },
          });
        } else {
          const key = request.headers()["idempotency-key"] ?? "";
          const requestBody = request.postData() ?? "";
          sceneRequests.push({ key, body: requestBody });
          const existing = sceneOperations.get(key);
          if (existing) {
            await route.fulfill({ status: 200, json: existing });
          } else if (options.loseFirstSceneSaveBeforeCommit && sceneRequests.length === 1) {
            await route.abort("failed");
          } else if (!envelope) {
            await route.fulfill({ status: 404, json: { detail: "Scene not found" } });
          } else {
            const body = JSON.parse(requestBody) as Record<string, unknown>;
            const revisionNumber = envelope.revision.revision_number + 1;
            const saved = makeSceneEnvelope(
              body,
              sceneId,
              `scene-rev-${revisionNumber}`,
              revisionNumber,
              envelope.revision.revision_id,
            );
            if (sceneRequests.length === 1) options.alterFirstCommittedSceneRevision?.(saved.revision);
            sceneEnvelopes = sceneEnvelopes.map((item) =>
              item.scene.scene_id === sceneId ? saved : item,
            );
            sceneRevisionHistory.set(sceneId, [
              ...(sceneRevisionHistory.get(sceneId) ?? []),
              saved.revision,
            ]);
            sceneOperations.set(key, saved);
            sceneSaves++;
            if (options.commitFirstSceneSaveBeforeLostResponse && sceneRequests.length === 1) {
              await route.abort("failed");
            } else {
              await route.fulfill({ status: 201, json: saved });
            }
          }
        }
      } else if (path.endsWith("/generations") && request.method() === "GET") {
        const history = structuredClone(generationHistory.get(sceneId) ?? []);
        generationHistoryReads += 1;
        await options.beforeGenerationHistoryReply?.(sceneId, history);
        if (options.rejectGenerationHistoryRead?.(generationHistoryReads)) {
          await route.fulfill({ status: 503, json: { detail: "History temporarily unavailable" } });
        } else {
          await route.fulfill({ json: history });
          await options.afterGenerationHistoryReply?.(sceneId, history);
        }
      } else if (path.endsWith("/generations") && request.method() === "POST") {
        const body = request.postData() ?? "";
        requests.push({ key: request.headers()["idempotency-key"], body });
        if (requests.length === 1 && options.previewDigestAfterFirstGeneration) {
          const currentEnvelope = sceneEnvelopes.find((item) => item.scene.scene_id === sceneId);
          if (currentEnvelope) {
            currentEnvelope.preview_digest = options.previewDigestAfterFirstGeneration;
          }
        }
        const receipt = makeReceipt(
          JSON.parse(body) as Record<string, unknown>,
          sceneId,
          request.headers()["idempotency-key"] ?? "",
          options.generationStatus,
          options.generationDispatchState,
          options.generationDispatchReason,
        );
        if (requests.length === 1) {
          options.alterFirstGenerationReceipt?.(receipt as unknown as Record<string, unknown>);
        }
        if (requests.length === 2 && options.rejectReplayAsStale) {
          await route.fulfill({
            status: 409,
            json: {
              code: "scene_preview_stale",
              detail: "The Scene preview is stale. Review the current preview before submitting again.",
            },
          });
        } else if (requests.length === 1 && options.rejectFirstGenerationStatus) {
          await route.fulfill({
            status: options.rejectFirstGenerationStatus,
            json: { detail: "The operation key conflicts with stored content" },
          });
      } else if (requests.length === 1 && options.fulfillFirstGeneration) {
        await options.beforeGenerationSubmit?.();
        durableReceipt = receipt;
        generationHistory.set(sceneId, [receipt]);
        await options.beforeFirstGenerationResponse?.();
        await route.fulfill({ status: 200, json: receipt });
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
          await options.beforeSceneRead?.(sceneId, envelope);
          previewDigestsReturned.push(envelope.preview_digest);
          await route.fulfill({ json: envelope });
        }
      } else {
        await route.abort();
      }
    } else if (path.startsWith(`/api/projects/${project.project_id}/generation-operations/`)) {
      operationLookups++;
      const operationKey = decodeURIComponent(path.slice(path.lastIndexOf("/") + 1));
      operationLookupKeys.push(operationKey);
      const receiptAtRead = options.snapshotGenerationOperationBeforeWait
        ? durableReceipt !== null &&
          (!options.matchOperationLookupKey || durableReceipt.operation_key === operationKey) &&
          (!options.admitOnFirstPost || operationLookups > 1)
          ? structuredClone(durableReceipt)
          : { status: "absent" }
        : undefined;
      await options.beforeGenerationOperationLookup?.(operationLookups, operationKey);
      const receiptVisible = durableReceipt !== null &&
        (!options.matchOperationLookupKey || durableReceipt.operation_key === operationKey) &&
        (!options.admitOnFirstPost || operationLookups > 1);
      if (options.failGenerationOperationLookup?.(operationLookups)) {
        await route.fulfill({ status: 503, json: { detail: "Receipt temporarily unavailable" } });
      } else {
        await route.fulfill({
          json: receiptAtRead ?? (receiptVisible ? durableReceipt : { status: "absent" }),
        });
      }
      } else if (path.includes("/generation-jobs/") && request.method() === "POST") {
        const action = path.split("/").at(-1) ?? "";
        controlRequests.push({ action, body: request.postData() ?? "" });
        if (!durableReceipt) {
          await route.fulfill({ status: 404, json: { detail: "Generation job not found" } });
        } else if (action === "retry") {
          const provenance = durableReceipt.execution_provenance as Record<string, unknown>;
          const attempts = provenance.attempts as Record<string, unknown>[];
          const previousAttempt = attempts[0] ?? {};
          const retryReceipt = {
            ...durableReceipt,
            status: "queued",
            execution_status: "queued",
            attempt_id: "attempt-a",
            attempt_count: 1,
            settled: false,
            can_cancel: true,
            can_retry: false,
            artifact_id: null,
            execution_provenance: {
              ...provenance,
              attempts: [{ ...previousAttempt, attempt_id: "attempt-a", attempt_number: 1, status: "failed" }],
            },
          };
          durableReceipt = retryReceipt;
          await options.beforeGenerationControlReply?.(action, retryReceipt);
          controlReceipts.push(retryReceipt);
          generationHistory.set(String(retryReceipt.scene_id), [retryReceipt]);
          await route.fulfill({ json: retryReceipt });
        } else if (action === "priority") {
          const body = JSON.parse(request.postData() ?? "{}") as Record<string, unknown>;
          durableReceipt = { ...durableReceipt, priority: body.priority };
          await options.beforeGenerationControlReply?.(action, durableReceipt);
          controlReceipts.push(durableReceipt);
          generationHistory.set(String(durableReceipt.scene_id), [durableReceipt]);
          await route.fulfill({ json: durableReceipt });
        } else {
          durableReceipt = {
            ...durableReceipt,
            status: "canceled",
            execution_status: "canceled",
            cancellation_state: "requested",
            settled: false,
            resource_state: "claimed",
            can_cancel: false,
            operator_action_required: false,
            worker_operator_action_required: false,
            control_reason: "Cancellation requested; waiting for termination and resource settlement.",
          };
          options.alterCancellationReceipt?.(durableReceipt);
          const cancelReceipt = durableReceipt;
          await options.beforeGenerationControlReply?.(action, cancelReceipt);
          controlReceipts.push(cancelReceipt);
          if (durableReceipt === cancelReceipt) {
            generationHistory.set(String(cancelReceipt.scene_id), [cancelReceipt]);
          }
          await route.fulfill({ json: cancelReceipt });
        }
    } else if (options.withSecondProject && path.startsWith(`/api/projects/${otherProject.project_id}/`)) {
      if (path.endsWith("/scene-runtime")) {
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
      } else if (
        path.endsWith("/references") ||
        path.endsWith("/characters") ||
        path.endsWith("/scenes")
      ) {
        await route.fulfill({ json: [] });
      } else if (
        path.includes("/scene-operations/") ||
        path.includes("/generation-operations/")
      ) {
        await route.fulfill({ json: { status: "absent" } });
      } else {
        await route.abort();
      }
    } else {
      await route.abort();
    }
  });

  return {
    requests,
    controlRequests,
    controlReceipts,
    sceneRequests,
    get operationLookups() { return operationLookups; },
    operationLookupKeys,
    previewDigestsReturned,
    get sceneOperationLookups() { return sceneOperationLookups; },
    get sceneSaves() { return sceneSaves; },
    setDurableReceipt(receipt, persistToHistory = false) {
      durableReceipt = receipt;
      if (persistToHistory && receipt && typeof receipt.scene_id === "string") {
        generationHistory.set(receipt.scene_id, [receipt]);
      }
    },
  };
}

function makeSceneEnvelope(
  fields: Record<string, unknown>,
  sceneId = "scene-a",
  revisionId = "scene-rev-1",
  revisionNumber = 1,
  predecessorRevisionId: string | null = null,
  previewDigest = "a".repeat(64),
) {
  const revision = {
    revision_id: revisionId,
    scene_id: sceneId,
    project_id: project.project_id,
    revision_number: revisionNumber,
    predecessor_revision_id: predecessorRevisionId,
    parent_scene_id: typeof fields.parent_scene_id === "string" ? fields.parent_scene_id : null,
    character_binding: {
      project_id: project.project_id,
      character_id: character.character_id,
      revision_id: characterRevision.revision_id,
      revision_digest: characterRevision.snapshot_digest,
    },
    created_at: "2026-01-03T00:00:00Z",
    activity: typeof fields.activity === "string" ? fields.activity : null,
    activity_state: sceneFieldState(fields, "activity"),
    location: typeof fields.location === "string" ? fields.location : null,
    location_state: sceneFieldState(fields, "location"),
    camera: typeof fields.camera === "string" ? fields.camera : null,
    camera_state: sceneFieldState(fields, "camera"),
    lighting: typeof fields.lighting === "string" ? fields.lighting : null,
    lighting_state: sceneFieldState(fields, "lighting"),
    mood: typeof fields.mood === "string" ? fields.mood : null,
    mood_state: sceneFieldState(fields, "mood"),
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
    preview_digest: previewDigest,
  };
}

function sceneFieldState(fields: Record<string, unknown>, field: string): string {
  const state = fields[`${field}_state`];
  if (state === "inherit" || state === "replace" || state === "clear") return state;
  return typeof fields[field] === "string" ? "replace" : "inherit";
}

function makeReceipt(
  payload: Record<string, unknown>,
  sceneId = "scene-a",
  operationKey = "",
  executionStatus = "succeeded",
  dispatchState = "waiting",
  dispatchReason = "",
) {
  const promptOverride = typeof payload.prompt_override === "string" ? payload.prompt_override : null;
  const compiledPrompt = "Character: species — fox\nActivity: walking";
  const previewDigest = typeof payload.preview_digest === "string"
    ? payload.preview_digest
    : "a".repeat(64);
  const effectiveSceneSnapshot = {
    format_version: 1,
    project_id: project.project_id,
    scene_id: sceneId,
    scene_revision_id: payload.scene_revision_id,
    character_binding: {
      project_id: project.project_id,
      character_id: character.character_id,
      revision_id: characterRevision.revision_id,
      revision_digest: characterRevision.snapshot_digest,
    },
    activity: "walking",
    location: null,
    camera: null,
    lighting: null,
    mood: null,
    contributing_revisions: [{
      scene_id: sceneId,
      revision_id: payload.scene_revision_id,
      revision_number: 1,
      snapshot_digest: "b".repeat(64),
      parent_scene_id: null,
    }],
    field_sources: {
      activity: payload.scene_revision_id,
      location: null,
      camera: null,
      lighting: null,
      mood: null,
    },
    field_states: {
      activity: "replace",
      location: "inherit",
      camera: "inherit",
      lighting: "inherit",
      mood: "inherit",
    },
    snapshot_digest: previewDigest,
  };
  return {
    durable_admission: true,
    project_id: project.project_id,
    scene_id: sceneId,
    scene_revision_id: payload.scene_revision_id,
    operation_key: operationKey,
    request_id: "request-a",
    job_id: "job-a",
    request_digest: "d".repeat(64),
    preview_digest: previewDigest,
    effective_scene_snapshot: effectiveSceneSnapshot,
    status: executionStatus,
    execution_status: executionStatus,
    dispatch_state: dispatchState,
    admission_decision: "queued",
    dispatch_reason_code: dispatchReason ? "worker_attention_required" : "dispatch_ready",
    dispatch_reason: dispatchReason,
    worker_state: dispatchState === "attention_required" ? "attention_required" : "ready",
    output_slot_id: "slot-a",
    artifact_id: "artifact-a",
    compiled_prompt: compiledPrompt,
    prompt_override: promptOverride,
    effective_prompt: promptOverride ?? compiledPrompt,
    execution_provenance: {
      preview_digest: previewDigest,
      effective_scene_snapshot: effectiveSceneSnapshot,
      compiled_prompt: compiledPrompt,
      prompt_override: promptOverride,
      effective_pre_transform_prompt: promptOverride ?? compiledPrompt,
      output: {
        artifact_id: "artifact-a",
        sha256: "e".repeat(64),
        integrity_status: "ok",
        media_type: "image/png",
        width: payload.width,
        height: payload.height,
      },
      attempts: [{
        attempt_id: "attempt-a",
        attempt_number: 1,
        status: executionStatus,
        backend_kind: "stable-diffusion-cpp",
        candidate_id: `sha256:${"f".repeat(64)}`,
        backend_prompt_template: "adapter-managed",
        backend_prompt_transformation: "different_from_effective_prompt",
        model_facing_prompt: "model-facing prompt for attempt-a",
        ordered_inputs: [
          { artifact_id: "source-a", role: "source", sha256: "a".repeat(64) },
          { artifact_id: "reference-b", role: "reference", sha256: "b".repeat(64) },
        ],
      }],
    },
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
  promptOverride: string | null,
  createdAt = "2026-01-04T00:00:00Z",
  generationOptions: {
    seed?: number | null;
    width?: number;
    height?: number;
    includePayload?: boolean;
    requestId?: string;
    jobId?: string;
    requestDigest?: string;
    omitMarkerPreviewDigest?: boolean;
    omitAdmissionUncertain?: boolean;
  } = {},
): Promise<void> {
  const originalPreviewDigest = "a".repeat(64);
  const marker = {
    project_id: project.project_id,
    scene_id: sceneId,
    scene_revision_id: revisionId,
    operation_key: operationKey,
    created_at: createdAt,
    ...(!generationOptions.omitAdmissionUncertain && { admission_uncertain: false }),
    ...(!generationOptions.omitMarkerPreviewDigest && {
      preview_digest: originalPreviewDigest,
    }),
    ...(generationOptions.requestId && {
      durable_admission: true,
      request_id: generationOptions.requestId,
      job_id: generationOptions.jobId,
      request_digest: generationOptions.requestDigest,
    }),
  };
  const body = JSON.stringify({
    scene_revision_id: revisionId,
    preview_digest: originalPreviewDigest,
    prompt_override: promptOverride,
    seed: generationOptions.seed ?? null,
    width: generationOptions.width ?? 64,
    height: generationOptions.height ?? 64,
  });
  return page.addInitScript(({ savedMarker, savedBody, includePayload }) => {
    const tabIdKey = "media-generation.scene-tab-id";
    const ownerTabId = sessionStorage.getItem(tabIdKey) ?? crypto.randomUUID();
    sessionStorage.setItem(tabIdKey, ownerTabId);
    localStorage.setItem(`media-generation.scene-tab-activity.${ownerTabId}`, String(Date.now()));
    localStorage.setItem(
      `media-generation.scene-generation-operation.${savedMarker.project_id}.${savedMarker.operation_key}`,
      JSON.stringify({ ...savedMarker, owner_tab_id: ownerTabId }),
    );
    if (includePayload) {
      sessionStorage.setItem(
        `media-generation.scene-generation-payload.${savedMarker.project_id}.${savedMarker.operation_key}`,
        JSON.stringify({ ...savedMarker, body: savedBody }),
      );
    }
    sessionStorage.setItem(
      `media-generation.scene-generation-owner.${savedMarker.project_id}.${savedMarker.operation_key}`,
      "1",
    );
  }, { savedMarker: marker, savedBody: body, includePayload: generationOptions.includePayload !== false });
}

async function seedCurrentTabOperation(
  page: Page,
  sceneId: string,
  revisionId: string,
  operationKey: string,
  payload: {
    scene_revision_id: string;
    preview_digest?: string;
    prompt_override: string | null;
    seed: number | null;
    width: number;
    height: number;
  },
): Promise<void> {
  const previewDigest = payload.preview_digest ?? "a".repeat(64);
  const marker = {
    project_id: project.project_id,
    scene_id: sceneId,
    scene_revision_id: revisionId,
    operation_key: operationKey,
    created_at: new Date().toISOString(),
    admission_uncertain: false,
    preview_digest: previewDigest,
  };
  const savedPayload = { ...payload, preview_digest: previewDigest };
  await page.evaluate(({ savedMarker, savedPayload }) => {
    const ownerTabId = sessionStorage.getItem("media-generation.scene-tab-id");
    if (!ownerTabId) throw new Error("The current tab did not register its operation identity.");
    localStorage.setItem(`media-generation.scene-tab-activity.${ownerTabId}`, String(Date.now()));
    localStorage.setItem(
      `media-generation.scene-generation-operation.${savedMarker.project_id}.${savedMarker.operation_key}`,
      JSON.stringify({ ...savedMarker, owner_tab_id: ownerTabId }),
    );
    sessionStorage.setItem(
      `media-generation.scene-generation-payload.${savedMarker.project_id}.${savedMarker.operation_key}`,
      JSON.stringify({ ...savedMarker, body: JSON.stringify(savedPayload) }),
    );
    sessionStorage.setItem(
      `media-generation.scene-generation-owner.${savedMarker.project_id}.${savedMarker.operation_key}`,
      "1",
    );
  }, { savedMarker: marker, savedPayload });
}

function seedSceneSaveOperation(page: Page): Promise<void> {
  const marker = {
    project_id: project.project_id,
    scene_id: null,
    operation_kind: "create",
    operation_key: "scene-save-project-a",
    created_at: "2026-01-04T00:00:00Z",
    has_generation_continuation: false,
  };
  const body = JSON.stringify({
    character_id: character.character_id,
    character_revision_id: characterRevision.revision_id,
    activity: "project-a draft",
    location: null,
    camera: null,
    lighting: null,
    mood: null,
  });
  return page.addInitScript(({ savedMarker, savedBody }) => {
    const tabIdKey = "media-generation.scene-tab-id";
    const ownerTabId = sessionStorage.getItem(tabIdKey) ?? crypto.randomUUID();
    sessionStorage.setItem(tabIdKey, ownerTabId);
    localStorage.setItem(`media-generation.scene-tab-activity.${ownerTabId}`, String(Date.now()));
    localStorage.setItem(
      `media-generation.scene-mutation-operation.${savedMarker.project_id}.${savedMarker.operation_key}`,
      JSON.stringify({ ...savedMarker, owner_tab_id: ownerTabId }),
    );
    sessionStorage.setItem(
      `media-generation.scene-mutation-payload.${savedMarker.project_id}.${savedMarker.operation_key}`,
      JSON.stringify({ ...savedMarker, body: savedBody, continuation: null }),
    );
    sessionStorage.setItem(
      `media-generation.scene-mutation-owner.${savedMarker.project_id}.${savedMarker.operation_key}`,
      "1",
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

test("does not expose another tab's Scene operations for reconciliation", async ({ page }) => {
  const otherPage = await page.context().newPage();
  const ownerStudio = await mockStudio(page, { withScene: true });
  const otherStudio = await mockStudio(otherPage, { withScene: true });
  await seedOperation(page, "scene-a", "scene-rev-1", "owned-generation-01", "original prompt");
  await seedSceneSaveOperation(page);

  await page.goto("/");
  await otherPage.goto("/");

  const ownerScenes = page.getByRole("region", { name: "Scenes" });
  const otherScenes = otherPage.getByRole("region", { name: "Scenes" });
  await expect(ownerScenes.getByRole("button", { name: "Replay exact Scene save" })).toBeVisible();
  await expect(ownerScenes.getByRole("button", { name: "Replay exact request" })).toBeVisible();
  await expect(otherScenes.getByRole("button", { name: "Replay exact Scene save" })).toHaveCount(0);
  await expect(otherScenes.getByRole("button", { name: "Replay exact request" })).toHaveCount(0);
  expect(ownerStudio.sceneOperationLookups).toBeGreaterThan(0);
  expect(ownerStudio.operationLookups).toBeGreaterThan(0);
  expect(otherStudio.sceneOperationLookups).toBe(0);
  expect(otherStudio.operationLookups).toBe(0);
  expect(await otherPage.evaluate(() => Object.keys(localStorage).filter((key) =>
    key.includes("scene-generation-operation") || key.includes("scene-mutation-operation"),
  ))).toHaveLength(2);
});

test("keeps a pending Project receipt from clearing its marker after a Project switch", async ({ page }) => {
  let beginLookup!: () => void;
  let releaseLookup!: () => void;
  const lookupStarted = new Promise<void>((resolve) => { beginLookup = resolve; });
  const waitForRelease = new Promise<void>((resolve) => { releaseLookup = resolve; });
  const studio = await mockStudio(page, {
    withScene: true,
    withSecondProject: true,
    beforeGenerationOperationLookup: async () => {
      beginLookup();
      await waitForRelease;
    },
  });
  await seedOperation(page, "scene-a", "scene-rev-1", "switch-project-op", "switch prompt");
  studio.setDurableReceipt(makeReceipt({
    scene_revision_id: "scene-rev-1",
    prompt_override: "switch prompt",
    seed: null,
    width: 64,
    height: 64,
  }, "scene-a", "switch-project-op"));

  await page.goto("/");
  await lookupStarted;
  await page.getByRole("button", { name: "Project B" }).click();
  await expect(page.getByRole("heading", { name: "Project B", exact: true })).toBeVisible();
  releaseLookup();

  const markerKey = "media-generation.scene-generation-operation.project-a.switch-project-op";
  await expect.poll(() => page.evaluate((key) => localStorage.getItem(key), markerKey)).not.toBeNull();
});

test("does not apply a manual receipt to the newly selected Project", async ({ page }) => {
  let delayNextLookup = false;
  let beginLookup!: () => void;
  let releaseLookup!: () => void;
  const lookupStarted = new Promise<void>((resolve) => { beginLookup = resolve; });
  const waitForRelease = new Promise<void>((resolve) => { releaseLookup = resolve; });
  const studio = await mockStudio(page, {
    withScene: true,
    withSecondProject: true,
    beforeGenerationOperationLookup: async () => {
      if (!delayNextLookup) return;
      delayNextLookup = false;
      beginLookup();
      await waitForRelease;
    },
  });
  await seedOperation(page, "scene-a", "scene-rev-1", "manual-project-switch-op", "manual switch prompt");

  await page.goto("/");
  const projectAScenes = page.getByRole("region", { name: "Scenes" });
  await expect(projectAScenes.getByRole("button", { name: "Replay exact request" })).toBeVisible();
  studio.setDurableReceipt(makeReceipt({
    scene_revision_id: "scene-rev-1",
    prompt_override: "manual switch prompt",
    seed: null,
    width: 64,
    height: 64,
  }, "scene-a", "manual-project-switch-op"));
  delayNextLookup = true;
  await projectAScenes.getByRole("button", { name: "Check receipt" }).click();
  await lookupStarted;

  await page.getByRole("button", { name: "Project B" }).click();
  await expect(page.getByRole("heading", { name: "Project B", exact: true })).toBeVisible();
  const projectBScenes = page.getByRole("region", { name: "Scenes" });
  await expect(projectBScenes.getByText("Create or link a Character first")).toBeVisible();
  releaseLookup();

  await expect.poll(() => page.evaluate((key) => localStorage.getItem(key),
    "media-generation.scene-generation-operation.project-a.manual-project-switch-op",
  )).toBeNull();
  await expect(projectBScenes.getByText(/durably recorded with status/i)).toHaveCount(0);
  await expect(projectBScenes.getByText("Create or link a Character first")).toBeVisible();
});

test("keeps Save & Generate bound to its Project when a save receipt arrives late", async ({ page }) => {
  const generationPaths: string[] = [];
  page.on("request", (request) => {
    const path = new URL(request.url()).pathname;
    if (request.method() === "POST" && path.endsWith("/generations")) {
      generationPaths.push(path);
    }
  });
  let delayReceiptLookup = false;
  let beginLookup!: () => void;
  let releaseLookup!: () => void;
  const lookupStarted = new Promise<void>((resolve) => { beginLookup = resolve; });
  const waitForRelease = new Promise<void>((resolve) => { releaseLookup = resolve; });
  const studio = await mockStudio(page, {
    withScene: true,
    withSecondProject: true,
    commitFirstSceneSaveBeforeLostResponse: true,
    fulfillFirstGeneration: true,
    beforeSceneOperationLookup: async () => {
      if (!delayReceiptLookup) return;
      delayReceiptLookup = false;
      beginLookup();
      await waitForRelease;
    },
  });

  await page.goto("/");
  const projectAScenes = page.getByRole("region", { name: "Scenes" });
  await projectAScenes.getByLabel("Activity", { exact: true }).fill("sleeping");
  await projectAScenes.getByLabel(/Exact prompt override/).fill("Project A exact continuation");
  delayReceiptLookup = true;
  await projectAScenes.getByRole("button", { name: "Save & Generate" }).click();
  await lookupStarted;

  await page.getByRole("button", { name: "Project B" }).click();
  await expect(page.getByRole("heading", { name: "Project B", exact: true })).toBeVisible();
  const projectBScenes = page.getByRole("region", { name: "Scenes" });
  await expect(projectBScenes.getByText("Create or link a Character first")).toBeVisible();
  releaseLookup();

  await expect(projectBScenes.getByText("Create or link a Character first")).toBeVisible();
  await expect(page.getByLabel("Activity", { exact: true })).toHaveCount(0);
  expect(generationPaths).toEqual(["/api/projects/project-a/scenes/scene-a/generations"]);
  expect(studio.requests).toHaveLength(1);
  expect(studio.sceneSaves).toBe(1);

  await page.getByRole("button", { name: "Project A" }).click();
  await expect(page.getByRole("heading", { name: "Project A", exact: true })).toBeVisible();
  const returnedScenes = page.getByRole("region", { name: "Scenes" });
  await expect(returnedScenes.getByText("succeeded", { exact: true })).toBeVisible();
  expect(studio.sceneSaves).toBe(1);
  expect(studio.requests).toHaveLength(1);
  expect(JSON.parse(studio.requests[0].body)).toEqual({
    scene_revision_id: "scene-rev-2",
    preview_digest: "a".repeat(64),
    prompt_override: "Project A exact continuation",
    seed: null,
    width: 64,
    height: 64,
  });
});

test("ignores a late Scene A history response after switching to Scene B", async ({ page }) => {
  let holdA = false;
  let releaseA = () => {};
  let markAStarted = () => {};
  let markReleasedAfterSceneB = () => {};
  const gate = new Promise<void>((resolve) => { releaseA = resolve; });
  const started = new Promise<void>((resolve) => { markAStarted = resolve; });
  const releasedAfterSceneB = new Promise<void>((resolve) => { markReleasedAfterSceneB = resolve; });
  const historyPaths: string[] = [];
  const studio = await mockStudio(page, { withScene: true, withSecondScene: true,
    beforeGenerationHistoryReply: async (sceneId, receipts) => {
      if (sceneId === "scene-a" && holdA && receipts.some((receipt) => receipt.job_id === "job-a")) {
        holdA = false; markAStarted(); await gate;
      }
    },
  });
  const sceneAReceipt = makeReceipt({
    scene_revision_id: "scene-rev-1", prompt_override: "Scene A history sentinel",
    seed: null, width: 64, height: 64,
  }, "scene-a", "scene-a-history-operation", "succeeded", "complete");
  Object.assign(sceneAReceipt, { settled: true, attempt_id: "scene-a-attempt" });
  studio.setDurableReceipt(sceneAReceipt, true);
  try {
    await page.clock.install();
    page.on("request", (request) => {
      const url = new URL(request.url());
      if (request.method() === "GET" && url.pathname.endsWith("/generations")) {
        historyPaths.push(url.pathname);
      }
    });
    await page.goto("/");
    const picker = page.getByRole("complementary", { name: "Saved Scenes" }).getByLabel("Saved Scenes");
    await expect(picker).toHaveValue("scene-a");
    const history = page.getByRole("region", { name: "Generation history" });
    await expect(history).toContainText("Job job-a: succeeded");
    holdA = true;
    await page.clock.runFor(1_001);
    await started;
    const sceneAResponseFinished = page.waitForEvent("requestfinished", (request) =>
      new URL(request.url()).pathname === "/api/projects/project-a/scenes/scene-a/generations",
    );
    await page.exposeFunction("releaseSceneAAfterSceneBRendered", () => {
      releaseA();
      markReleasedAfterSceneB();
    });
    await page.evaluate(() => {
      const observer = new MutationObserver(() => {
        const sceneBIsSelected = Array.from(document.querySelectorAll("select"))
          .some((picker) => picker.value === "scene-b");
        const sceneBIsRendered = Array.from(document.querySelectorAll("input"))
          .some((input) => input.value === "sleeping");
        if (!sceneBIsSelected || !sceneBIsRendered) return;
        observer.disconnect();
        const bridge = window as Window & { releaseSceneAAfterSceneBRendered: () => Promise<void> };
        void bridge.releaseSceneAAfterSceneBRendered();
      });
      observer.observe(document.body, { childList: true, subtree: true, attributes: true });
    });
    await picker.selectOption("scene-b");
    await releasedAfterSceneB;
    await sceneAResponseFinished;
    await expect(picker).toHaveValue("scene-b");
    await expect(history).toContainText("No images have been generated from this Scene yet.");
    await expect(history.getByRole("img")).toHaveCount(0);
    expect(historyPaths).toContain("/api/projects/project-a/scenes/scene-b/generations");
    await page.evaluate(() => new Promise<void>((resolve) => requestAnimationFrame(() => resolve())));
    await expect(history).toContainText("No images have been generated from this Scene yet.");
    await expect(history.getByRole("img")).toHaveCount(0);
    await expect(history).not.toContainText("Job job-a: succeeded");
  } finally { releaseA(); }
});

test("ignores a late Scene read after switching Projects", async ({ page }) => {
  let delaySceneBRead = false;
  let beginRead!: () => void;
  let releaseRead!: () => void;
  const sceneReadStarted = new Promise<void>((resolve) => { beginRead = resolve; });
  const waitForRelease = new Promise<void>((resolve) => { releaseRead = resolve; });
  await mockStudio(page, {
    withScene: true,
    withSecondScene: true,
    withSecondProject: true,
    beforeSceneRead: async (sceneId) => {
      if (!delaySceneBRead || sceneId !== "scene-b") return;
      delaySceneBRead = false;
      beginRead();
      await waitForRelease;
    },
  });

  await page.goto("/");
  const scenePicker = page.getByRole("complementary", { name: "Saved Scenes" }).getByLabel("Saved Scenes");
  await expect(scenePicker).toHaveValue("scene-a");
  delaySceneBRead = true;
  await scenePicker.selectOption("scene-b");
  await sceneReadStarted;

  await page.getByRole("button", { name: "Project B" }).click();
  await expect(page.getByRole("heading", { name: "Project B", exact: true })).toBeVisible();
  await expect(page.getByText("Create or link a Character first")).toBeVisible();

  releaseRead();

  await expect(page.getByText("Create or link a Character first")).toBeVisible();
  await expect(page.getByLabel("Activity", { exact: true })).toHaveCount(0);
});

test("skips malformed metadata when another owned Scene operation is recoverable", async ({ page }) => {
  const studio = await mockStudio(page, { withScene: true });
  await page.addInitScript(() => {
    localStorage.setItem(
      "media-generation.scene-generation-operation.project-a.corrupt-generation",
      "{invalid-json",
    );
    sessionStorage.setItem(
      "media-generation.scene-generation-owner.project-a.corrupt-generation",
      "1",
    );
    localStorage.setItem(
      "media-generation.scene-mutation-operation.project-a.corrupt-mutation",
      "{invalid-json",
    );
    sessionStorage.setItem(
      "media-generation.scene-mutation-owner.project-a.corrupt-mutation",
      "1",
    );
  });
  await seedOperation(page, "scene-a", "scene-rev-1", "valid-generation", "valid prompt");
  await seedSceneSaveOperation(page);

  await page.goto("/");
  const scenes = page.getByRole("region", { name: "Scenes" });
  await expect(scenes.getByRole("button", { name: "Replay exact Scene save" })).toBeVisible();
  await expect(scenes.getByRole("button", { name: "Replay exact request" })).toBeVisible();
  expect(studio.sceneOperationLookups).toBeGreaterThan(0);
  expect(studio.operationLookups).toBeGreaterThan(0);
});

test("keeps Scene save recovery scoped to its Project while switching Projects", async ({ page }) => {
  const studio = await mockStudio(page, { withSecondProject: true });
  await seedSceneSaveOperation(page);

  await page.goto("/");
  const projectAScenes = page.getByRole("region", { name: "Scenes" });
  await expect(projectAScenes.getByRole("button", { name: "Replay exact Scene save" })).toBeVisible();
  expect(studio.sceneOperationLookups).toBeGreaterThan(0);

  await page.getByRole("button", { name: "Project B" }).click();
  await expect(page.getByRole("heading", { name: "Project B", exact: true })).toBeVisible();
  const projectBScenes = page.getByRole("region", { name: "Scenes" });
  await expect(projectBScenes.getByRole("region", { name: "Scene save recovery" })).toHaveCount(0);
  await expect(projectBScenes.getByText("Create or link a Character first")).toBeVisible();

  await page.getByRole("button", { name: "Project A" }).click();
  await expect(page.getByRole("heading", { name: "Project A", exact: true })).toBeVisible();
  const returnedScenes = page.getByRole("region", { name: "Scenes" });
  await expect(returnedScenes.getByRole("button", { name: "Replay exact Scene save" })).toBeVisible();
  expect(studio.sceneRequests).toHaveLength(0);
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
  }, "scene-b", "scene-b-receipt"));

  await page.goto("/");

  const scenes = page.getByRole("region", { name: "Scenes" });
  await expect(scenes.getByRole("region", { name: "Generation history" })).toContainText(
    "saved scene prompt",
  );
  expect(await page.evaluate(() => Object.keys(localStorage).filter((key) =>
    key.includes("scene-generation-operation"),
  ))).toHaveLength(0);
  await expect(
    page.getByRole("complementary", { name: "Saved Scenes" }).getByLabel("Saved Scenes"),
  ).toHaveValue("scene-b");
});

test("continues Save & Generate after a pre-admission rejection without saving again", async ({ page }) => {
  const studio = await mockStudio(page, { rejectFirstGenerationStatus: 409 });
  await page.goto("/");
  const scenes = page.getByRole("region", { name: "Scenes" });
  await scenes.getByLabel("Activity", { exact: true }).fill("walking");
  await scenes.getByLabel(/Exact prompt override/).fill("retry the saved generation");
  await scenes.getByRole("button", { name: "Save & Generate" }).click();

  await expect(scenes.getByRole("button", { name: "Replay exact request" })).toBeVisible();
  expect(studio.sceneSaves).toBe(1);
  expect(studio.requests).toHaveLength(1);
  const original = studio.requests[0];

  await page.reload();
  const refreshedScenes = page.getByRole("region", { name: "Scenes" });
  await expect(refreshedScenes.getByRole("button", { name: "Replay exact request" })).toBeVisible();
  await refreshedScenes.getByRole("button", { name: "Replay exact request" }).click();
  await expect(refreshedScenes.getByText("Generation history")).toBeVisible();
  expect(studio.sceneSaves).toBe(1);
  expect(studio.requests).toHaveLength(2);
  expect(studio.requests[1]).toEqual(original);
});

test("recovers Save & Generate after refresh and adopts its durable generation receipt", async ({ page }) => {
  const studio = await mockStudio(page, {
    loseFirstSceneSaveBeforeCommit: true,
    admitOnFirstPost: true,
  });
  await page.goto("/");
  const scenes = page.getByRole("region", { name: "Scenes" });
  const override = "  Recovery Café 🌙\nsecond line  ";
  await scenes.getByLabel("Activity", { exact: true }).fill("walking");
  const overrideEditor = scenes.getByLabel(/Exact prompt override/);
  await overrideEditor.fill(override);
  const exactOverride = await overrideEditor.inputValue();
  await scenes.getByRole("button", { name: "Save & Generate" }).click();

  await expect(scenes.getByRole("button", { name: "Replay exact Scene save" })).toBeVisible();
  expect(studio.sceneSaves).toBe(0);
  expect(studio.sceneRequests).toHaveLength(1);
  expect(studio.requests).toHaveLength(0);
  const originalSave = studio.sceneRequests[0];
  const continuation = await page.evaluate(() => {
    for (const value of Object.values(sessionStorage)) {
      try {
        const payload = JSON.parse(value);
        if (payload.continuation) return payload.continuation;
      } catch { /* Ignore unrelated temporary state. */ }
    }
    return null;
  });
  expect(continuation).not.toBeNull();

  await page.reload();
  const refreshedScenes = page.getByRole("region", { name: "Scenes" });
  await expect(refreshedScenes.getByRole("button", { name: "Replay exact Scene save" })).toBeVisible();
  expect(studio.sceneRequests).toHaveLength(1);
  await refreshedScenes.getByRole("button", { name: "Replay exact Scene save" }).click();
  await expect(refreshedScenes.getByText("Generation history")).toBeVisible();
  await expect(refreshedScenes.getByText("succeeded", { exact: true })).toBeVisible();
  expect(studio.sceneSaves).toBe(1);
  expect(studio.sceneRequests).toHaveLength(2);
  expect(studio.sceneRequests[1]).toEqual(originalSave);
  expect(studio.requests).toHaveLength(1);
  expect(studio.requests[0].key).toBe(continuation.operation_key);
  expect(studio.requests[0].body).toBe(JSON.stringify({
    scene_revision_id: "scene-rev-1",
    preview_digest: "a".repeat(64),
    prompt_override: exactOverride,
    seed: null,
    width: 64,
    height: 64,
  }));
});

test("recovers a committed Save & Generate save after refresh without saving twice", async ({ page }) => {
  const studio = await mockStudio(page, {
    commitFirstSceneSaveBeforeLostResponse: true,
    failFirstSceneReceiptLookup: true,
    admitOnFirstPost: true,
  });
  await page.goto("/");
  const scenes = page.getByRole("region", { name: "Scenes" });
  await scenes.getByLabel("Activity", { exact: true }).fill("walking");
  const overrideEditor = scenes.getByLabel(/Exact prompt override/);
  await overrideEditor.fill("durable scene continuation");
  const exactOverride = await overrideEditor.inputValue();
  await scenes.getByRole("button", { name: "Save & Generate" }).click();

  await expect(scenes.getByRole("button", { name: "Check Scene receipt" })).toBeVisible();
  await expect(scenes.getByRole("alert")).toContainText("outcome is unknown");
  await expect(scenes.getByRole("button", { name: "Replay exact Scene save" })).toHaveCount(0);
  expect(studio.sceneSaves).toBe(1);
  expect(studio.sceneRequests).toHaveLength(1);

  const continuation = await page.evaluate(() => {
    for (const value of Object.values(sessionStorage)) {
      try {
        const payload = JSON.parse(value);
        if (payload.continuation) return payload.continuation;
      } catch { /* Ignore unrelated temporary state. */ }
    }
    return null;
  });
  expect(continuation).not.toBeNull();

  await page.reload();
  const refreshedScenes = page.getByRole("region", { name: "Scenes" });
  await expect(refreshedScenes.getByRole("button", { name: "Replay exact request" })).toBeVisible();
  await expect(refreshedScenes.getByRole("button", { name: "Replay exact Scene save" })).toHaveCount(0);
  expect(studio.sceneOperationLookups).toBeGreaterThanOrEqual(2);
  expect(studio.sceneSaves).toBe(1);
  expect(studio.sceneRequests).toHaveLength(1);

  await refreshedScenes.getByRole("button", { name: "Replay exact request" }).click();
  await expect(refreshedScenes.getByText("1 requests")).toBeVisible();
  expect(studio.sceneSaves).toBe(1);
  expect(studio.sceneRequests).toHaveLength(1);
  expect(studio.requests).toHaveLength(1);
  expect(studio.requests[0].key).toBe(continuation.operation_key);
  expect(JSON.parse(studio.requests[0].body)).toEqual({
    scene_revision_id: "scene-rev-1",
    preview_digest: "a".repeat(64),
    prompt_override: exactOverride,
    seed: null,
    width: 64,
    height: 64,
  });
});

test("recovers a committed Scene revision save after refresh without another revision", async ({ page }) => {
  const studio = await mockStudio(page, {
    withScene: true,
    commitFirstSceneSaveBeforeLostResponse: true,
    failFirstSceneReceiptLookup: true,
  });
  await page.goto("/");
  const scenes = page.getByRole("region", { name: "Scenes" });
  await scenes.getByLabel("Activity", { exact: true }).fill("running");
  await scenes.getByRole("button", { name: "Save Revision" }).click();
  await expect(scenes.getByRole("button", { name: "Check Scene receipt" })).toBeVisible();
  await expect(scenes.getByRole("alert")).toContainText("outcome is unknown");
  expect(studio.sceneSaves).toBe(1);
  expect(studio.sceneRequests).toHaveLength(1);

  await page.reload();
  const refreshedScenes = page.getByRole("region", { name: "Scenes" });
  await expect(refreshedScenes.getByLabel("Saved revision").locator("option")).toHaveCount(2);
  await expect(refreshedScenes.getByLabel("Saved revision")).toHaveValue("scene-rev-2");
  await expect(refreshedScenes.getByLabel("Activity", { exact: true })).toHaveValue("running");
  expect(studio.sceneOperationLookups).toBeGreaterThanOrEqual(2);
  expect(studio.sceneSaves).toBe(1);
  expect(studio.sceneRequests).toHaveLength(1);
});

test("preserves the selected Scene parent when saving edits", async ({ page }) => {
  const parentSceneId = "scene-parent";
  const studio = await mockStudio(page, { withScene: true, sceneParentId: parentSceneId });
  await page.goto("/");
  const scenes = page.getByRole("region", { name: "Scenes" });
  await scenes.getByLabel("Activity", { exact: true }).fill("running");
  await scenes.getByRole("button", { name: "Save Revision" }).click();

  await expect(scenes.getByLabel("Saved revision")).toHaveValue("scene-rev-2");
  expect(studio.sceneRequests).toHaveLength(1);
  expect(JSON.parse(studio.sceneRequests[0].body).parent_scene_id).toBe(parentSceneId);
});

test("preserves a cleared inherited field when saving another Scene field", async ({ page }) => {
  const parentSceneId = "scene-parent";
  const studio = await mockStudio(page, {
    withScene: true,
    sceneParentId: parentSceneId,
    sceneFieldOverrides: { activity: null, activity_state: "clear" },
  });
  await page.goto("/");
  const scenes = page.getByRole("region", { name: "Scenes" });
  await scenes.getByLabel("Location", { exact: true }).fill("forest");
  await scenes.getByRole("button", { name: "Save Revision" }).click();

  await expect(scenes.getByLabel("Saved revision")).toHaveValue("scene-rev-2");
  const body = JSON.parse(studio.sceneRequests[0].body);
  expect(body.activity).toBeNull();
  expect(body.activity_state).toBe("clear");
  expect(body.parent_scene_id).toBe(parentSceneId);
});

test("allows clearing an inherited Scene field in the editor", async ({ page }) => {
  const studio = await mockStudio(page, { withScene: true, sceneParentId: "scene-parent" });
  await page.goto("/");
  const scenes = page.getByRole("region", { name: "Scenes" });
  await scenes.getByLabel("Activity field state").selectOption("clear");
  await scenes.getByRole("button", { name: "Save Revision" }).click();

  await expect(scenes.getByLabel("Saved revision")).toHaveValue("scene-rev-2");
  const body = JSON.parse(studio.sceneRequests[0].body);
  expect(body.activity).toBeNull();
  expect(body.activity_state).toBe("clear");
});

const committedSceneReceiptMismatches: {
  name: string;
  alter: (revision: SceneReceiptRevision) => void;
}[] = [
  {
    name: "field state",
    alter: (revision) => { revision.activity_state = "inherit"; },
  },
  {
    name: "parent Scene",
    alter: (revision) => { revision.parent_scene_id = "different-parent"; },
  },
];

for (const mismatch of committedSceneReceiptMismatches) {
  test(`rejects a committed Scene receipt with a mismatched ${mismatch.name}`, async ({ page }) => {
    const studio = await mockStudio(page, {
      withScene: true,
      sceneParentId: "scene-parent",
      commitFirstSceneSaveBeforeLostResponse: true,
      alterFirstCommittedSceneRevision: mismatch.alter,
    });
    await page.goto("/");
    const scenes = page.getByRole("region", { name: "Scenes" });
    await scenes.getByLabel("Activity field state").selectOption("clear");
    await scenes.getByRole("button", { name: "Save Revision" }).click();

    expect(studio.sceneSaves).toBe(1);
    expect(studio.sceneRequests).toHaveLength(1);
    expect(studio.requests).toHaveLength(0);
    await expect(scenes.getByRole("alert")).toContainText("does not match the submitted Scene save");
  });
}

test("returns an emptied replacement Scene field to inherit", async ({ page }) => {
  const studio = await mockStudio(page, { withScene: true, sceneParentId: "scene-parent" });
  await page.goto("/");
  const scenes = page.getByRole("region", { name: "Scenes" });
  await scenes.getByLabel("Activity", { exact: true }).fill("");

  await expect(scenes.getByLabel("Activity field state")).toHaveValue("inherit");
  await scenes.getByRole("button", { name: "Save Revision" }).click();

  await expect(scenes.getByLabel("Saved revision")).toHaveValue("scene-rev-2");
  const body = JSON.parse(studio.sceneRequests[0].body);
  expect(body.activity).toBeNull();
  expect(body.activity_state).toBe("inherit");
});

test("clears a stale-head Scene revision conflict without offering replay", async ({ page }) => {
  const studio = await mockStudio(page, {
    withScene: true,
    rejectFirstSceneRevisionStatus: 409,
  });
  await page.goto("/");
  const scenes = page.getByRole("region", { name: "Scenes" });
  await scenes.getByLabel("Activity", { exact: true }).fill("running");
  await scenes.getByRole("button", { name: "Save Revision" }).click();

  await expect(scenes.getByRole("alert")).toContainText("saved Scene head has changed");
  await expect(scenes.getByRole("button", { name: "Replay exact Scene save" })).toHaveCount(0);
  await expect(scenes.getByLabel("Saved revision").locator("option")).toHaveCount(1);
  expect(studio.sceneRequests).toHaveLength(1);
  expect(studio.sceneSaves).toBe(0);
});

test("shows generation history immediately after Save & Generate succeeds", async ({ page }) => {
  const studio = await mockStudio(page, { fulfillFirstGeneration: true });
  await page.goto("/");
  const scenes = page.getByRole("region", { name: "Scenes" });
  await scenes.getByLabel("Activity", { exact: true }).fill("walking");
  await scenes.getByLabel(/Exact prompt override/).fill("the exact immediate prompt");
  await scenes.getByRole("button", { name: "Save & Generate" }).click();

  await expect(scenes.getByText("Generation history")).toBeVisible();
  await expect(scenes.getByText("1 requests")).toBeVisible();
  await expect(scenes.getByTestId("scene-effective-prompt")).toHaveText("the exact immediate prompt");
  expect(studio.sceneSaves).toBe(1);
  expect(studio.requests).toHaveLength(1);
});

test("rejects whitespace-only prompt overrides before generation submission", async ({ page }) => {
  const studio = await mockStudio(page, { withScene: true });
  await page.goto("/");
  const scenes = page.getByRole("region", { name: "Scenes" });
  await scenes.getByLabel(/Exact prompt override/).fill("  \n\t ");

  await scenes.getByRole("button", { name: "Generate", exact: true }).click();

  await expect(scenes.getByRole("alert")).toContainText(
    "The exact prompt override must contain non-whitespace text.",
  );
  expect(studio.requests).toHaveLength(0);
});

test("does not present a saved compiled prompt as effective after structured edits", async ({ page }) => {
  await mockStudio(page, { withScene: true });
  await page.goto("/");
  const scenes = page.getByRole("region", { name: "Scenes" });
  const effectivePrompt = scenes.getByTestId("scene-effective-prompt");
  const savedCompiledPrompt = await effectivePrompt.textContent();
  expect(savedCompiledPrompt).toBeTruthy();

  await scenes.getByLabel("Activity", { exact: true }).fill("running");

  await expect(scenes.getByText("Unsaved changes", { exact: true })).toBeVisible();
  await expect(effectivePrompt).toContainText(/not been compiled/i);
  await expect(effectivePrompt).not.toHaveText(savedCompiledPrompt ?? "");
  await expect(scenes.locator(".scene-prompt-preview").filter({ hasText: "Compiled structured prompt for selected saved revision" })).toContainText(savedCompiledPrompt ?? "");

  const exactOverride = "  keep this override\n  exactly  ";
  await scenes.getByLabel(/Exact prompt override/).fill(exactOverride);
  expect(await effectivePrompt.textContent()).toBe(exactOverride);
});

test("checks the next owned generation marker after dismissing a conflict", async ({ page }) => {
  const studio = await mockStudio(page, {
    withScene: true,
    beforeGenerationOperationLookup: async (_lookup, operationKey) => {
      if (operationKey === "older-owned-generation") studio.setDurableReceipt(null);
    },
  });
  studio.setDurableReceipt(makeReceipt({
    scene_revision_id: "scene-rev-1",
    prompt_override: "different request",
    seed: null,
    width: 64,
    height: 64,
  }, "scene-a", "older-owned-generation"));
  await seedOperation(
    page,
    "scene-a",
    "scene-rev-1",
    "older-owned-generation",
    "older exact request",
    "2026-01-04T00:00:00Z",
  );
  await seedOperation(
    page,
    "scene-a",
    "scene-rev-1",
    "newer-conflicted-generation",
    "newer exact request",
    "2026-01-05T00:00:00Z",
  );
  await page.goto("/");
  const scenes = page.getByRole("region", { name: "Scenes" });
  await expect(scenes.getByRole("alert")).toContainText(/different request content/i);
  expect(studio.operationLookupKeys).toContain("newer-conflicted-generation");
  expect(studio.operationLookupKeys).not.toContain("older-owned-generation");

  await scenes.getByRole("button", { name: "Dismiss local conflict marker" }).click();

  await expect(scenes.getByRole("button", { name: "Replay exact request" })).toBeVisible();
  expect(studio.operationLookupKeys).toContain("older-owned-generation");
  expect(studio.requests).toHaveLength(0);
});

test("retains the original request after an operation conflict for explicit replay", async ({ page }) => {
  const studio = await mockStudio(page, { withScene: true, rejectFirstGenerationStatus: 409 });
  await page.goto("/");
  const scenes = page.getByRole("region", { name: "Scenes" });
  await scenes.getByLabel(/Exact prompt override/).fill("the original conflict payload");
  await scenes.getByRole("button", { name: "Generate", exact: true }).click();

  await expect(scenes.getByRole("button", { name: "Replay exact request" })).toBeVisible();
  expect(studio.requests).toHaveLength(1);
  const original = studio.requests[0];
  expect(await page.evaluate(() => Object.keys(localStorage).filter((key) => key.includes("scene-generation-operation")))).toHaveLength(1);
  expect(await page.evaluate(() => Object.keys(sessionStorage).filter((key) => key.includes("scene-generation-payload")))).toHaveLength(1);

  await page.reload();
  const refreshedScenes = page.getByRole("region", { name: "Scenes" });
  await expect(refreshedScenes.getByRole("button", { name: "Replay exact request" })).toBeVisible();
  expect(studio.requests).toHaveLength(1);
  await refreshedScenes.getByRole("button", { name: "Replay exact request" }).click();
  await expect(refreshedScenes.getByRole("region", { name: "Generation history" }))
    .toContainText("Job job-a: succeeded");
  expect(studio.requests).toHaveLength(2);
  expect(studio.requests[1]).toEqual(original);
});

test("rejects a matching generation receipt with different effective Scene ancestry", async ({ page }) => {
  const submittedDigest = "a".repeat(64);
  const acceptedDigest = "f".repeat(64);
  const studio = await mockStudio(page, {
    withScene: true,
    fulfillFirstGeneration: true,
    alterFirstGenerationReceipt: (receipt) => {
      const snapshot = receipt.effective_scene_snapshot as Record<string, unknown>;
      const contributors = snapshot.contributing_revisions as Record<string, unknown>[];
      const changedSnapshot = {
        ...snapshot,
        contributing_revisions: [
          { ...contributors[0], parent_scene_id: "scene-parent" },
          {
            scene_id: "scene-parent",
            revision_id: "scene-parent-rev-2",
            revision_number: 2,
            snapshot_digest: "c".repeat(64),
            parent_scene_id: null,
          },
        ],
        field_sources: {
          ...(snapshot.field_sources as Record<string, unknown>),
          activity: "scene-parent-rev-2",
        },
        snapshot_digest: acceptedDigest,
      };
      receipt.preview_digest = acceptedDigest;
      receipt.effective_scene_snapshot = changedSnapshot;
      const provenance = receipt.execution_provenance as Record<string, unknown>;
      provenance.preview_digest = acceptedDigest;
      provenance.effective_scene_snapshot = changedSnapshot;
    },
  });
  await page.goto("/");
  const scenes = page.getByRole("region", { name: "Scenes" });
  await scenes.getByRole("button", { name: "Generate", exact: true }).click();

  await expect(scenes.getByRole("button", { name: "Dismiss local conflict marker" })).toBeVisible();
  await expect(scenes.getByRole("alert")).toContainText(/different request content/i);
  expect(studio.requests).toHaveLength(1);
  const operationMarkers = await page.evaluate(() =>
    Object.entries(localStorage).filter(([key]) => key.includes("scene-generation-operation")),
  );
  const storedPayloads = await page.evaluate(() =>
    Object.entries(sessionStorage).filter(([key]) => key.includes("scene-generation-payload")),
  );
  expect(operationMarkers).toHaveLength(1);
  expect(JSON.parse(operationMarkers[0][1]).preview_digest).toBe(submittedDigest);
  expect(storedPayloads).toHaveLength(1);
  expect(JSON.parse(storedPayloads[0][1]).body).toContain(submittedDigest);
});

test("keeps a stale preview rejection actionable after exact same-key replay", async ({ page }) => {
  const originalPreviewDigest = "a".repeat(64);
  const refreshedPreviewDigest = "f".repeat(64);
  let failedLookupOrdinal = -1;
  const studio = await mockStudio(page, {
    previewDigestAfterFirstGeneration: refreshedPreviewDigest,
    rejectFirstGenerationStatus: 409,
    rejectReplayAsStale: true,
    failGenerationOperationLookup: (lookup) => lookup === failedLookupOrdinal,
  });
  await page.goto("/");
  const scenes = page.getByRole("region", { name: "Scenes" });
  const override = "  Café 雪\r\nexact second line  ";
  await scenes.getByLabel("Activity", { exact: true }).fill("walking");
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
    preview_digest: originalPreviewDigest,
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
  expect(studio.previewDigestsReturned).toContain(refreshedPreviewDigest);
  expect(studio.requests).toHaveLength(1);
  failedLookupOrdinal = studio.operationLookups + 1;
  const failedStaleLookup = page.waitForResponse((response) =>
    response.request().method() === "GET" &&
    new URL(response.url()).pathname.includes("/generation-operations/") &&
    response.status() === 503);
  await refreshedScenes.getByRole("button", { name: "Replay exact request" }).click();
  expect((await failedStaleLookup).status()).toBe(503);
  await expect(refreshedScenes.getByRole("alert")).toContainText(/current receipt could not be checked/i);
  await expect(refreshedScenes.getByRole("button", { name: "Check receipt" })).toBeVisible();
  await expect(refreshedScenes.getByRole("button", { name: "Replay exact request" })).toHaveCount(0);
  expect(studio.requests).toHaveLength(2);
  expect(studio.requests[1].key).toBe(original.key);
  expect(studio.requests[1].body).toBe(original.body);
  const rejectionMarkerKey = `media-generation.scene-generation-operation.${project.project_id}.${original.key}`;
  const rejectionMarker = await page.evaluate((key) => JSON.parse(localStorage.getItem(key) ?? "null"), rejectionMarkerKey);
  expect(rejectionMarker).toMatchObject({
    admission_uncertain: false,
    admission_rejection_code: "scene_preview_stale",
  });
  const preservedPayload = await page.evaluate(() =>
    Object.values(sessionStorage)
      .map((value) => {
        try { return JSON.parse(value); } catch { return null; }
      })
      .find((value) => value && typeof value === "object" && "body" in value),
  );
  expect(preservedPayload.body).toBe(original.body);
  expect(JSON.parse(original.body)).toMatchObject({
    preview_digest: originalPreviewDigest,
    prompt_override: submittedOverride,
  });
  expect(JSON.parse(original.body).preview_digest).not.toBe(refreshedPreviewDigest);

  const currentLookup = page.waitForResponse((response) =>
    response.request().method() === "GET" &&
    new URL(response.url()).pathname.includes("/generation-operations/") &&
    response.status() === 200);
  await page.reload();
  expect(await (await currentLookup).json()).toEqual({ status: "absent" });
  const recoveredScenes = page.getByRole("region", { name: "Scenes" });
  await expect(recoveredScenes.getByRole("alert")).toHaveText(
    "Scene preview is stale. Review the current preview before submitting again.",
  );
  await expect(recoveredScenes.getByRole("button", { name: "Dismiss local conflict marker" })).toBeVisible();
  await expect(recoveredScenes.getByRole("button", { name: "Replay exact request" })).toHaveCount(0);
  expect(studio.requests).toHaveLength(2);
});

for (const recoveryCase of [
  { name: "replay", promptOverride: "known absent prompt", includePayload: true },
  { name: "missing-payload", promptOverride: null, includePayload: false },
]) {
  test(`restores safe ${recoveryCase.name} after a stale conflict check and current absence`, async ({ page }) => {
    await page.clock.install();
    let releaseLookup = () => {};
    let markLookupHeld = () => {};
    const lookupGate = new Promise<void>((resolve) => { releaseLookup = resolve; });
    const lookupHeld = new Promise<void>((resolve) => { markLookupHeld = resolve; });
    const operationOrdinals = new WeakMap<object, number>();
    let operationReadCount = 0;
    page.on("request", (request) => {
      if (
        request.method() === "GET" &&
        new URL(request.url()).pathname.includes("/generation-operations/")
      ) operationOrdinals.set(request, ++operationReadCount);
    });
    const operationResponse = (ordinal: number) => page.waitForResponse((response) =>
      operationOrdinals.get(response.request()) === ordinal);
    const studio = await mockStudio(page, {
      withScene: true,
      rejectFirstGenerationStatus: 409,
      matchOperationLookupKey: true,
      snapshotGenerationOperationBeforeWait: true,
      beforeGenerationOperationLookup: async (lookup) => {
        if (lookup === 2) {
          markLookupHeld();
          await lookupGate;
        }
      },
    });
    const initialHistory = page.waitForResponse((response) =>
      response.request().method() === "GET" &&
      new URL(response.url()).pathname.endsWith("/generations"));
    try {
      await page.goto("/");
      expect(await initialHistory.then((response) => response.json())).toEqual([]);

      const scenes = page.getByRole("region", { name: "Scenes" });
      await scenes.getByLabel(/Exact prompt override/).fill(
        recoveryCase.promptOverride ?? "request payload removed before reconciliation",
      );
      await scenes.getByRole("button", { name: "Generate", exact: true }).click();
      await expect(scenes.getByRole("button", { name: "Replay exact request" })).toBeVisible();
      expect(studio.requests).toHaveLength(1);
      const operationKey = studio.requests[0].key;
      const markerKey = `media-generation.scene-generation-operation.${project.project_id}.${operationKey}`;
      const marker = await page.evaluate((key) => {
        const stored = localStorage.getItem(key);
        return stored ? JSON.parse(stored) as Record<string, unknown> : null;
      }, markerKey);
      expect(marker?.admission_uncertain).toBe(false);
      if (!recoveryCase.includePayload) {
        await page.evaluate((key) => sessionStorage.removeItem(key),
          `media-generation.scene-generation-payload.${project.project_id}.${operationKey}`);
      }

      await scenes.getByRole("button", { name: "Check receipt" }).click();
      await lookupHeld;
      const staleAbsence = operationResponse(2);
      const currentAbsence = operationResponse(3);

      const unrelatedReceipt = makeReceipt({
        scene_revision_id: "scene-rev-1",
        preview_digest: "a".repeat(64),
        prompt_override: "independent history update",
        seed: null,
        width: 64,
        height: 64,
      }, "scene-a", "unrelated-history-update", "succeeded", "complete");
      studio.setDurableReceipt(unrelatedReceipt, true);
      const refreshedHistory = page.waitForResponse(async (response) => {
        if (
          response.request().method() !== "GET" ||
          !new URL(response.url()).pathname.endsWith("/generations")
        ) return false;
        const receipts = await response.json() as Record<string, unknown>[];
        return receipts.some((receipt) => receipt.operation_key === "unrelated-history-update");
      });
      await page.clock.runFor(10_000);
      await refreshedHistory;
      await expect(scenes.getByRole("region", { name: "Generation history" }))
        .toContainText("independent history update");

      releaseLookup();
      expect(await staleAbsence.then((response) => response.json())).toEqual({ status: "absent" });
      expect(await currentAbsence.then((response) => response.json())).toEqual({ status: "absent" });

      const recoveryAction = recoveryCase.includePayload
        ? scenes.getByRole("button", { name: "Replay exact request" })
        : scenes.getByRole("button", { name: "Reconcile missing payload" });
      await expect(recoveryAction).toBeVisible();
      expect(studio.requests).toHaveLength(1);
      const retainedMarker = await page.evaluate((key) =>
        localStorage.getItem(`media-generation.scene-generation-operation.${key}`),
      `${project.project_id}.${operationKey}`);
      expect(retainedMarker).not.toBeNull();
      expect(studio.operationLookups).toBe(3);
    } finally {
      releaseLookup();
    }
  });

  test(`restores ${recoveryCase.name} after a stale lookup is followed by current absence`, async ({ page }) => {
    await page.clock.install();
    const operationKey = `known-absent-${recoveryCase.name}`;
    let releaseLookup = () => {};
    let markLookupHeld = () => {};
    const lookupGate = new Promise<void>((resolve) => { releaseLookup = resolve; });
    const lookupHeld = new Promise<void>((resolve) => { markLookupHeld = resolve; });
    const studio = await mockStudio(page, {
      withScene: true,
      matchOperationLookupKey: true,
      snapshotGenerationOperationBeforeWait: true,
      beforeGenerationOperationLookup: async (lookup) => {
        if (lookup === 2) {
          markLookupHeld();
          await lookupGate;
        }
      },
    });
    await seedOperation(page, "scene-a", "scene-rev-1", operationKey,
      recoveryCase.promptOverride, undefined, { includePayload: recoveryCase.includePayload });

    const operationOrdinals = new WeakMap<object, number>();
    let operationReadCount = 0;
    page.on("request", (request) => {
      if (
        request.method() === "GET" &&
        new URL(request.url()).pathname.includes("/generation-operations/")
      ) operationOrdinals.set(request, ++operationReadCount);
    });
    const operationResponse = (ordinal: number) => page.waitForResponse((response) =>
      operationOrdinals.get(response.request()) === ordinal);
    const initialLookup = operationResponse(1);
    const initialHistory = page.waitForResponse((response) =>
      response.request().method() === "GET" &&
      new URL(response.url()).pathname.endsWith("/generations"));
    try {
      await page.goto("/");
      expect(await initialLookup.then((response) => response.json())).toEqual({ status: "absent" });
      expect(await initialHistory.then((response) => response.json())).toEqual([]);

      const scenes = page.getByRole("region", { name: "Scenes" });
      const recoveryAction = recoveryCase.includePayload
        ? scenes.getByRole("button", { name: "Replay exact request" })
        : scenes.getByRole("button", { name: "Reconcile missing payload" });
      await expect(recoveryAction).toBeVisible();
      await scenes.getByRole("button", { name: "Check receipt" }).click();
      await lookupHeld;

      const unrelatedOperationKey = "unrelated-history-update";
      const unrelatedReceipt = makeReceipt({
        scene_revision_id: "scene-rev-1",
        preview_digest: "a".repeat(64),
        prompt_override: "independent history update",
        seed: null,
        width: 64,
        height: 64,
      }, "scene-a", unrelatedOperationKey, "succeeded", "complete");
      studio.setDurableReceipt(unrelatedReceipt, true);
      const refreshedHistory = page.waitForResponse(async (response) => {
        if (
          response.request().method() !== "GET" ||
          !new URL(response.url()).pathname.endsWith("/generations")
        ) return false;
        const receipts = await response.json() as Record<string, unknown>[];
        return receipts.some((receipt) => receipt.operation_key === unrelatedOperationKey);
      });
      await page.clock.runFor(10_000);
      await refreshedHistory;
      await expect(scenes.getByRole("region", { name: "Generation history" }))
        .toContainText("independent history update");

      const currentAbsence = operationResponse(3);
      releaseLookup();
      expect(await currentAbsence.then((response) => response.json())).toEqual({ status: "absent" });
      await expect(recoveryAction).toBeVisible();
      expect(studio.requests).toHaveLength(0);
      const retainedMarker = await page.evaluate((key) =>
        localStorage.getItem(`media-generation.scene-generation-operation.${key}`),
      `${project.project_id}.${operationKey}`);
      expect(retainedMarker).not.toBeNull();
      expect(studio.operationLookups).toBe(3);
    } finally {
      releaseLookup();
    }
  });
}

test("offers explicit replay for a legacy marker with an intact payload after absence", async ({ page }) => {
  const operationKey = "legacy-unknown-admission-marker";
  const studio = await mockStudio(page, { withScene: true, matchOperationLookupKey: true });
  await seedOperation(page, "scene-a", "scene-rev-1", operationKey, "saved legacy prompt",
    undefined, { omitAdmissionUncertain: true });

  const initialLookup = page.waitForResponse((response) =>
    response.request().method() === "GET" &&
    new URL(response.url()).pathname.endsWith(`/generation-operations/${operationKey}`));
  await page.goto("/");
  expect(await initialLookup.then((response) => response.json())).toEqual({ status: "absent" });

  const scenes = page.getByRole("region", { name: "Scenes" });
  await expect(scenes.getByText(
    "No receipt exists. The original request is available for exact replay.",
    { exact: true },
  )).toBeVisible();
  await expect(scenes.getByRole("button", { name: "Replay exact request" })).toBeVisible();
  expect(studio.requests).toHaveLength(0);
  const retainedMarker = await page.evaluate((key) =>
    localStorage.getItem(`media-generation.scene-generation-operation.${key}`),
  `${project.project_id}.${operationKey}`);
  expect(retainedMarker).not.toBeNull();
});

test("keeps a durably admitted operation blocked when startup and manual checks return absent", async ({ page }) => {
  const studio = await mockStudio(page, { withScene: true, matchOperationLookupKey: true });
  await seedOperation(
    page,
    "scene-a",
    "scene-rev-1",
    "durably-admitted-operation",
    "confirmed request",
    "2026-01-04T00:00:00Z",
    {
      requestId: "request-a",
      jobId: "job-a",
      requestDigest: "d".repeat(64),
    },
  );

  const initialLookup = page.waitForResponse((response) =>
    response.request().method() === "GET" &&
    new URL(response.url()).pathname.includes("/generation-operations/"));
  await page.goto("/");
  expect(await (await initialLookup).json()).toEqual({ status: "absent" });

  const scenes = page.getByRole("region", { name: "Scenes" });
  await expect(scenes.getByRole("region", { name: "Generation recovery" })).toBeVisible();
  await expect(scenes.getByRole("button", { name: "Replay exact request" })).toHaveCount(0);
  await expect(scenes.getByRole("button", { name: "Reconcile missing payload" })).toHaveCount(0);
  const secondLookup = page.waitForResponse((response) =>
    response.request().method() === "GET" &&
    new URL(response.url()).pathname.includes("/generation-operations/"));
  await scenes.getByRole("button", { name: "Check receipt" }).click();
  expect(await (await secondLookup).json()).toEqual({ status: "absent" });
  await expect(scenes.getByRole("button", { name: "Replay exact request" })).toHaveCount(0);
  await expect(scenes.getByRole("button", { name: "Reconcile missing payload" })).toHaveCount(0);
  expect(studio.requests).toHaveLength(0);
  const retainedMarker = await page.evaluate((key) => localStorage.getItem(key),
    `media-generation.scene-generation-operation.${project.project_id}.durably-admitted-operation`);
  expect(JSON.parse(retainedMarker ?? "null")).toMatchObject({
    durable_admission: true,
    admission_uncertain: false,
    request_id: "request-a",
    job_id: "job-a",
  });
});

test("offers an explicit same-key replay after stale and manual absent lookups", async ({ page }) => {
  await page.clock.install();
  let releaseLookup = () => {};
  let markLookupHeld = () => {};
  const lookupGate = new Promise<void>((resolve) => { releaseLookup = resolve; });
  const lookupHeld = new Promise<void>((resolve) => { markLookupHeld = resolve; });
  const studio = await mockStudio(page, {
    withScene: true,
    matchOperationLookupKey: true,
    snapshotGenerationOperationBeforeWait: true,
    beforeGenerationOperationLookup: async (lookup) => {
      if (lookup === 1) {
        markLookupHeld();
        await lookupGate;
      }
    },
  });

  const operationOrdinals = new WeakMap<object, number>();
  let operationReadCount = 0;
  page.on("request", (request) => {
    if (
      request.method() === "GET" &&
      new URL(request.url()).pathname.includes("/generation-operations/")
    ) operationOrdinals.set(request, ++operationReadCount);
  });
  const operationResponse = (ordinal: number) => page.waitForResponse((response) =>
    operationOrdinals.get(response.request()) === ordinal);
  const initialHistory = page.waitForResponse((response) =>
    response.request().method() === "GET" &&
    new URL(response.url()).pathname.endsWith("/generations"));
  await page.goto("/");
  expect(await initialHistory.then((response) => response.json())).toEqual([]);
  await page.getByRole("region", { name: "Scenes" })
    .getByRole("button", { name: "Generate", exact: true }).click();
  await lookupHeld;
  expect(studio.requests).toHaveLength(1);

  const operationKey = "unrelated-history-update";
  const unrelatedReceipt = makeReceipt({
    scene_revision_id: "scene-rev-1",
    preview_digest: "a".repeat(64),
    prompt_override: "independent history update",
    seed: null,
    width: 64,
    height: 64,
  }, "scene-a", operationKey, "succeeded", "complete");
  studio.setDurableReceipt(unrelatedReceipt, true);
  const refreshedHistory = page.waitForResponse(async (response) => {
    if (
      response.request().method() !== "GET" ||
      !new URL(response.url()).pathname.endsWith("/generations")
    ) return false;
    const receipts = await response.json() as Record<string, unknown>[];
    return receipts.some((receipt) => receipt.operation_key === operationKey);
  });
  await page.clock.runFor(10_000);
  await refreshedHistory;
  const scenes = page.getByRole("region", { name: "Scenes" });
  await expect(scenes.getByRole("region", { name: "Generation history" }))
    .toContainText("independent history update");

  const currentAbsence = operationResponse(2);
  releaseLookup();
  expect(await currentAbsence.then((response) => response.json())).toEqual({ status: "absent" });
  await expect(scenes.getByRole("region", { name: "Generation recovery" })).toBeVisible();
  await expect(scenes.getByRole("button", { name: "Replay exact request" })).toBeVisible();
  const manualCheck = operationResponse(3);
  await scenes.getByRole("button", { name: "Check receipt" }).click();
  expect(await manualCheck.then((response) => response.json())).toEqual({ status: "absent" });
  await expect(scenes.getByRole("button", { name: "Replay exact request" })).toBeVisible();
  await expect(scenes.getByRole("button", { name: "Reconcile missing payload" })).toHaveCount(0);
  expect(studio.requests).toHaveLength(1);
  const submitted = studio.requests[0];
  const retainedMarker = await page.evaluate((key) => localStorage.getItem(key),
    `media-generation.scene-generation-operation.${project.project_id}.${submitted.key}`);
  const retainedPayload = await page.evaluate((key) => sessionStorage.getItem(key),
    `media-generation.scene-generation-payload.${project.project_id}.${submitted.key}`);
  expect(retainedMarker).not.toBeNull();
  expect(JSON.parse(retainedMarker ?? "null").admission_uncertain).toBe(true);
  expect(JSON.parse(retainedPayload ?? "null").body).toBe(submitted.body);

  const ownerKey = `media-generation.scene-generation-owner.${project.project_id}.${submitted.key}`;
  const storageBeforeReplay = await page.evaluate(({ projectId, operationKey, ownerStorageKey }) => ({
    marker: localStorage.getItem(`media-generation.scene-generation-operation.${projectId}.${operationKey}`),
    payload: sessionStorage.getItem(`media-generation.scene-generation-payload.${projectId}.${operationKey}`),
    owner: sessionStorage.getItem(ownerStorageKey),
  }), { projectId: project.project_id, operationKey: submitted.key, ownerStorageKey: ownerKey });

  await page.evaluate(({ projectId, operationKey }) => {
    const markerKey = `media-generation.scene-generation-operation.${projectId}.${operationKey}`;
    const originalSetItem = Storage.prototype.setItem;
    let failMarkerWrite = true;
    Storage.prototype.setItem = function (this: Storage, key: string, value: string): void {
      if (this === window.localStorage && key === markerKey && failMarkerWrite) {
        failMarkerWrite = false;
        throw new Error("controlled operation marker write failure");
      }
      originalSetItem.call(this, key, value);
    };
    const windowWithRestore = window as Window & { __restoreOperationMarkerWrite?: () => void };
    windowWithRestore.__restoreOperationMarkerWrite = () => {
      Storage.prototype.setItem = originalSetItem;
      delete windowWithRestore.__restoreOperationMarkerWrite;
    };
  }, { projectId: project.project_id, operationKey: submitted.key });
  try {
    await scenes.getByRole("button", { name: "Replay exact request" }).click();
    expect(studio.requests).toHaveLength(1);
    const storageAfterFailedReplay = await page.evaluate(({ projectId, operationKey, ownerStorageKey }) => ({
      marker: localStorage.getItem(`media-generation.scene-generation-operation.${projectId}.${operationKey}`),
      payload: sessionStorage.getItem(`media-generation.scene-generation-payload.${projectId}.${operationKey}`),
      owner: sessionStorage.getItem(ownerStorageKey),
    }), { projectId: project.project_id, operationKey: submitted.key, ownerStorageKey: ownerKey });
    expect(storageAfterFailedReplay).toEqual(storageBeforeReplay);
  } finally {
    await page.evaluate(() => {
      const windowWithRestore = window as Window & { __restoreOperationMarkerWrite?: () => void };
      windowWithRestore.__restoreOperationMarkerWrite?.();
    });
  }

  await scenes.getByRole("button", { name: "Replay exact request" }).click();
  await expect(scenes.getByRole("region", { name: "Generation history" }))
    .toContainText("Job job-a: succeeded");
  expect(studio.requests).toHaveLength(2);
  expect(studio.requests[1]).toEqual(submitted);
});

test("accepts a matching durable receipt before recovery status polling", async ({ page }) => {
  await page.clock.install();
  let releaseInitialLookup = () => {};
  let markInitialLookupHeld = () => {};
  let markRecoveryPollLookup = () => {};
  let releaseHistory = () => {};
  let markHistoryReadHeld = () => {};
  let markAdmissionReceiptPrepared = () => {};
  let holdHistoryReads = false;
  let operationLookupKey: string | null = null;
  let firstReceipt: Record<string, unknown> | null = null;
  let studio: MockStudio;
  const initialLookupGate = new Promise<void>((resolve) => { releaseInitialLookup = resolve; });
  const initialLookupHeld = new Promise<void>((resolve) => { markInitialLookupHeld = resolve; });
  const recoveryPollLookup = new Promise<void>((resolve) => { markRecoveryPollLookup = resolve; });
  const historyGate = new Promise<void>((resolve) => { releaseHistory = resolve; });
  const historyReadHeld = new Promise<void>((resolve) => { markHistoryReadHeld = resolve; });
  const admissionReceiptPrepared = new Promise<void>((resolve) => { markAdmissionReceiptPrepared = resolve; });
  studio = await mockStudio(page, {
    withScene: true,
    admitOnFirstPost: true,
    generationStatus: "queued",
    matchOperationLookupKey: true,
    snapshotGenerationOperationBeforeWait: true,
    alterFirstGenerationReceipt: (receipt) => {
      firstReceipt = structuredClone(receipt);
      operationLookupKey = String(receipt.operation_key);
    },
    beforeGenerationHistoryReply: async (_sceneId, history) => {
      const currentOperationKey = operationLookupKey;
      if (currentOperationKey === null) return;
      if (!holdHistoryReads && history.some((receipt) =>
        receipt.operation_key === currentOperationKey && receipt.execution_status === "queued")) {
        holdHistoryReads = true;
        return;
      }
      if (!holdHistoryReads) return;
      markHistoryReadHeld();
      await historyGate;
    },
    beforeGenerationOperationLookup: async (lookup) => {
      if (lookup === 1) {
        markInitialLookupHeld();
        await initialLookupGate;
      } else if (lookup === 2) {
        markRecoveryPollLookup();
      } else if (lookup === 3) {
        if (firstReceipt === null) throw new Error("The accepted request receipt was not captured.");
        const settled = structuredClone(firstReceipt);
        settled.status = "succeeded";
        settled.execution_status = "succeeded";
        settled.settled = true;
        settled.attempt_id = "attempt-a";
        settled.attempt_count = 1;
        settled.max_attempts = 3;
        const provenance = settled.execution_provenance as Record<string, unknown>;
        provenance.attempts = (provenance.attempts as Record<string, unknown>[]).map((attempt) => ({
          ...attempt,
          status: "succeeded",
        }));
        studio.setDurableReceipt(settled, true);
        markAdmissionReceiptPrepared();
      }
    },
  });

  try {
    const initialHistory = page.waitForResponse((response) =>
      response.request().method() === "GET" &&
      new URL(response.url()).pathname.endsWith("/generations"));
    await page.goto("/");
    expect(await (await initialHistory).json()).toEqual([]);
    const initialLookup = page.waitForResponse((response) =>
      response.request().method() === "GET" &&
      new URL(response.url()).pathname.includes("/generation-operations/"));
    await page.getByRole("region", { name: "Scenes" })
      .getByRole("button", { name: "Generate", exact: true }).click();
    await initialLookupHeld;
    expect(studio.requests).toHaveLength(1);
    const operationKey = studio.requests[0].key;
    expect(operationLookupKey).toBe(operationKey);

    const refreshedHistory = page.waitForResponse(async (response) => {
      if (
        response.request().method() !== "GET" ||
        !new URL(response.url()).pathname.endsWith("/generations")
      ) return false;
      const receipts = await response.json() as Record<string, unknown>[];
      return receipts.some((item) =>
        item.operation_key === operationKey && item.execution_status === "queued");
    });
    await page.clock.runFor(10_000);
    await refreshedHistory;
    const scenes = page.getByRole("region", { name: "Scenes" });
    const history = scenes.getByRole("region", { name: "Generation history" });
    await expect(history).toContainText("Job job-a: queued");
    await page.clock.runFor(1_000);
    await historyReadHeld;

    releaseInitialLookup();
    expect(await (await initialLookup).json()).toEqual({ status: "absent" });
    await recoveryPollLookup;
    const markerKey = `media-generation.scene-generation-operation.${project.project_id}.${operationKey}`;
    await expect.poll(() => page.evaluate((key) => JSON.parse(localStorage.getItem(key) ?? "null"), markerKey))
      .toMatchObject({
        durable_admission: true,
        admission_uncertain: false,
        request_id: "request-a",
        job_id: "job-a",
        request_digest: "d".repeat(64),
      });
    await expect.poll(() => page.evaluate((key) => sessionStorage.getItem(key),
      `media-generation.scene-generation-payload.${project.project_id}.${operationKey}`)).toBeNull();
    expect(studio.requests).toHaveLength(1);
    expect(studio.requests[0].key).toBe(operationKey);

    const settledLookup = page.waitForResponse(async (response) => {
      if (
        response.request().method() !== "GET" ||
        !new URL(response.url()).pathname.includes("/generation-operations/")
      ) return false;
      const receipt = await response.json() as { operation_key?: string; execution_status?: string };
      return receipt.operation_key === operationKey && receipt.execution_status === "succeeded";
    });
    await page.clock.runFor(2_000);
    await admissionReceiptPrepared;
    await settledLookup;
    await expect(history).toContainText("Job job-a: succeeded");
    await expect.poll(() => page.evaluate((key) => localStorage.getItem(key), markerKey)).toBeNull();
    expect(await page.evaluate((key) => sessionStorage.getItem(key),
      `media-generation.scene-generation-payload.${project.project_id}.${operationKey}`)).toBeNull();
    expect(studio.requests).toHaveLength(1);
    await historyReadHeld;
    await expect(history).toContainText("Job job-a: succeeded");
  } finally {
    releaseInitialLookup();
    releaseHistory();
  }
});

test("rescans durable markers after the current tab operation clears", async ({ page }) => {
  const context = page.context();
  const closedTab = await context.newPage();
  const closedStudio = await mockStudio(closedTab, { withScene: true });
  await seedOperation(closedTab, "scene-a", "scene-rev-1", "closed-tab-generation", "closed tab prompt");
  await closedTab.goto("/");
  const closedScenes = closedTab.getByRole("region", { name: "Scenes" });
  await expect(closedScenes.getByRole("button", { name: "Replay exact request" })).toBeVisible();
  await expect.poll(() => closedStudio.operationLookups).toBeGreaterThan(0);
  const closedTabId = await closedTab.evaluate(() => sessionStorage.getItem("media-generation.scene-tab-id"));
  if (!closedTabId) throw new Error("The owning tab did not register its operation lease.");
  expect(closedStudio.requests).toHaveLength(0);
  await closedTab.close();

  const studio = await mockStudio(page, {
    withScene: true,
    fulfillFirstGeneration: true,
    beforeGenerationOperationLookup: async (_lookup, operationKey) => {
      if (operationKey === "closed-tab-generation") studio.setDurableReceipt(null);
    },
  });
  await seedOperation(page, "scene-a", "scene-rev-1", "owner-tab-generation", "owner tab prompt");
  await page.goto("/");
  const scenes = page.getByRole("region", { name: "Scenes" });
  await expect(scenes.getByRole("button", { name: "Replay exact request" })).toBeVisible();
  expect(studio.operationLookupKeys).toContain("owner-tab-generation");
  expect(studio.operationLookupKeys).not.toContain("closed-tab-generation");
  expect(await page.evaluate((tabId) => localStorage.getItem(`media-generation.scene-tab-activity.${tabId}`), closedTabId)).toBeNull();

  await scenes.getByRole("button", { name: "Replay exact request" }).click();
  await expect(scenes.getByRole("button", { name: "Reconcile missing payload" })).toBeVisible();
  expect(studio.operationLookupKeys).toContain("closed-tab-generation");
  expect(studio.requests).toHaveLength(1);
  expect(studio.requests[0].key).toBe("owner-tab-generation");
  expect(closedStudio.requests).toHaveLength(0);
  expect(await page.evaluate(() => Object.keys(localStorage).filter((key) =>
    key.includes("scene-generation-operation"),
  ))).toHaveLength(1);
  expect(await page.evaluate(() => Object.keys(sessionStorage).filter((key) =>
    key.includes("scene-generation-payload"),
  ))).toEqual([]);
});

test("does not mix a newly discovered other-Scene receipt into current history or inputs", async ({ page }) => {
  const sceneAPayload = {
    scene_revision_id: "scene-rev-1",
    prompt_override: "Scene A owner prompt",
    seed: 7,
    width: 128,
    height: 256,
  };
  const otherScenePayload = {
    scene_revision_id: "scene-rev-b",
    prompt_override: "other Scene B prompt",
    seed: 29,
    width: 512,
    height: 640,
  };
  const otherSceneReceipt = makeReceipt(
    otherScenePayload,
    "scene-b",
    "other-scene-b-operation",
  );
  otherSceneReceipt.job_id = "job-other-scene-b";
  const studio = await mockStudio(page, {
    withScene: true,
    withSecondScene: true,
    fulfillFirstGeneration: true,
    beforeGenerationSubmit: async () => {
      await seedCurrentTabOperation(
        page,
        "scene-b",
        "scene-rev-b",
        "other-scene-b-operation",
        otherScenePayload,
      );
    },
    beforeGenerationOperationLookup: async (_lookup, operationKey) => {
      if (operationKey === "other-scene-b-operation") {
        studio.setDurableReceipt(otherSceneReceipt, true);
      }
    },
  });

  await seedOperation(
    page,
    "scene-a",
    "scene-rev-1",
    "scene-a-owner-operation",
    sceneAPayload.prompt_override,
    "2026-01-03T00:00:00Z",
    sceneAPayload,
  );
  await page.goto("/");
  const scenes = page.getByRole("region", { name: "Scenes" });
await expect(
  scenes.getByRole("combobox", { name: "Saved Scenes", exact: true }),
).toHaveValue("scene-a");
  await scenes.getByRole("button", { name: "Replay exact request" }).click();

  await expect.poll(() => studio.operationLookupKeys).toContain("other-scene-b-operation");
  await expect(scenes.getByRole("button", { name: "Generate", exact: true })).toBeEnabled();
  expect(studio.requests).toHaveLength(1);
  await expect(scenes.getByLabel(/Exact prompt override/)).toHaveValue("Scene A owner prompt");
  await expect(scenes.getByLabel("Seed", { exact: true })).toHaveValue("7");
  await expect(scenes.getByLabel("Width", { exact: true })).toHaveValue("128");
  await expect(scenes.getByLabel("Height", { exact: true })).toHaveValue("256");
  const history = scenes.getByRole("region", { name: "Generation history" });
  await expect(history).toContainText("Scene A owner prompt");
  await expect(history).not.toContainText("other Scene B prompt");
});

test("does not restore a receipt over a new Scene draft after the user changes Scenes", async ({ page }) => {
  const studio = await mockStudio(page, {
    withScene: true,
    fulfillFirstGeneration: true,
    beforeGenerationSubmit: async () => {
      await page.evaluate(() => {
        const selector = document.querySelector<HTMLSelectElement>("#scene-selection");
        if (!selector) throw new Error("The Scene selector was not rendered.");
        selector.value = "";
        selector.dispatchEvent(new Event("change", { bubbles: true }));
      });
      await expect(page.getByRole("heading", { name: "New Scene draft" })).toBeVisible();
      await expect(page.getByRole("region", { name: "Scenes" }).getByLabel("Width", { exact: true })).toHaveValue("64");
      expect(JSON.parse(studio.requests[0].body)).toMatchObject({
        prompt_override: "Scene A request prompt",
        seed: 17,
        width: 128,
        height: 256,
      });
    },
  });

  await page.goto("/");
  const scenes = page.getByRole("region", { name: "Scenes" });
await expect(
  scenes.getByRole("combobox", { name: "Saved Scenes", exact: true }),
).toHaveValue("scene-a");
  await scenes.getByLabel(/Exact prompt override/).fill("Scene A request prompt");
  await scenes.getByLabel("Seed", { exact: true }).fill("17");
  await scenes.getByLabel("Width", { exact: true }).fill("128");
  await scenes.getByLabel("Height", { exact: true }).fill("256");

  await scenes.getByRole("button", { name: "Generate", exact: true }).click();

  await expect(scenes.getByRole("heading", { name: "New Scene draft" })).toBeVisible();
  await expect(scenes.getByRole("button", { name: "Save & Generate" })).toBeEnabled();
  expect(JSON.parse(studio.requests[0].body)).toMatchObject({
    prompt_override: "Scene A request prompt",
    seed: 17,
    width: 128,
    height: 256,
  });
  await expect(scenes.getByLabel(/Exact prompt override/)).toHaveValue("");
  await expect(scenes.getByLabel("Seed", { exact: true })).toHaveValue("");
  await expect(scenes.getByLabel("Width", { exact: true })).toHaveValue("64");
  await expect(scenes.getByLabel("Height", { exact: true })).toHaveValue("64");

  await scenes.locator("#scene-selection").selectOption("scene-a");
  const history = scenes.getByRole("region", { name: "Generation history" });
  await expect(history).toContainText("Scene A request prompt");
  await expect(scenes.getByLabel(/Exact prompt override/)).toHaveValue("");
  await expect(scenes.getByLabel("Seed", { exact: true })).toHaveValue("");
  await expect(scenes.getByLabel("Width", { exact: true })).toHaveValue("64");
  await expect(scenes.getByLabel("Height", { exact: true })).toHaveValue("64");
  expect(studio.requests).toHaveLength(1);
});

test("does not load generation inputs from a recovered historical revision", async ({ page }) => {
  const historicalPayload = {
    scene_revision_id: "scene-rev-a-historical",
    prompt_override: "historical Scene A prompt",
    seed: 17,
    width: 256,
    height: 384,
  };
  const historicalReceipt = makeReceipt(
    historicalPayload,
    "scene-a",
    "historical-scene-a-operation",
  );
  historicalReceipt.job_id = "job-historical-scene-a";
  const studio = await mockStudio(page, {
    withScene: true,
    withHistoricalRevision: true,
    beforeGenerationOperationLookup: async () => {
      studio.setDurableReceipt(historicalReceipt, true);
    },
  });
  await seedOperation(
    page,
    "scene-a",
    "scene-rev-a-historical",
    "historical-scene-a-operation",
    historicalPayload.prompt_override,
    "2026-01-04T00:00:00Z",
    historicalPayload,
  );

  await page.goto("/");
  const scenes = page.getByRole("region", { name: "Scenes" });
  await expect.poll(() => studio.operationLookupKeys.length).toBe(1);
  await expect(scenes.getByRole("button", { name: "Generate", exact: true })).toBeEnabled();

  await expect(scenes.getByLabel(/Exact prompt override/)).toHaveValue("");
  await expect(scenes.getByLabel("Seed", { exact: true })).toHaveValue("");
  await expect(scenes.getByLabel("Width", { exact: true })).toHaveValue("64");
  await expect(scenes.getByLabel("Height", { exact: true })).toHaveValue("64");
  await expect(scenes.getByRole("region", { name: "Generation history" })).toContainText("historical Scene A prompt");
});

test("checks closed-tab operations after a rejected Scene save clears its marker", async ({ page }) => {
  const context = page.context();
  const closedTab = await context.newPage();
  const closedStudio = await mockStudio(closedTab, { withScene: true });
  await seedOperation(closedTab, "scene-a", "scene-rev-1", "closed-after-rejection", "closed exact prompt");
  await closedTab.goto("/");
  await expect(closedTab.getByRole("region", { name: "Scenes" }).getByRole("button", {
    name: "Replay exact request",
  })).toBeVisible();

  const studio = await mockStudio(page, {
    withScene: true,
    rejectFirstSceneRevisionStatus: 409,
    beforeSceneOperationLookup: async () => {
      if (!closedTab.isClosed()) await closedTab.close();
    },
  });
  await page.goto("/");
  const scenes = page.getByRole("region", { name: "Scenes" });
  await scenes.getByLabel("Activity", { exact: true }).fill("save that will be rejected");
  await scenes.getByRole("button", { name: "Save Revision" }).click();

  await expect(scenes.getByRole("alert")).toBeVisible();
  await expect(scenes.getByRole("button", { name: "Reconcile missing payload" })).toBeVisible();
  expect(studio.sceneRequests).toHaveLength(1);
  expect(studio.operationLookupKeys).toContain("closed-after-rejection");
  expect(studio.requests).toHaveLength(0);
  expect(closedStudio.requests).toHaveLength(0);
});

test("retains metadata-only save and generation markers after the owning tab closes", async ({ page }) => {
  const context = page.context();
  await mockStudio(page, { withScene: true });
  await seedOperation(page, "scene-a", "scene-rev-1", "closed-tab-generation", "exact prompt");
  await seedSceneSaveOperation(page);
  await page.goto("/");

  const ownerScenes = page.getByRole("region", { name: "Scenes" });
  await expect(ownerScenes.getByRole("button", { name: "Replay exact request" })).toBeVisible();
  await expect(ownerScenes.getByRole("button", { name: "Replay exact Scene save" })).toBeVisible();
  await page.close();

  const reopened = await context.newPage();
  const studio = await mockStudio(reopened, { withScene: true });
  await reopened.goto("/");
  const scenes = reopened.getByRole("region", { name: "Scenes" });
  await expect(scenes.getByRole("button", { name: "Reconcile missing payload" })).toBeVisible();
  await expect(scenes.getByRole("button", { name: "Reconcile missing save" })).toBeVisible();
  expect(studio.requests).toHaveLength(0);
  expect(studio.sceneSaves).toBe(0);
  expect(studio.operationLookups).toBeGreaterThan(0);
  expect(studio.sceneOperationLookups).toBeGreaterThan(0);
  expect(await reopened.evaluate(() => Object.keys(localStorage).filter((key) =>
    key.includes("scene-generation-operation") || key.includes("scene-mutation-operation"),
  ))).toHaveLength(2);

  await scenes.getByRole("button", { name: "Reconcile missing payload" }).click();
  await scenes.getByRole("button", { name: "Reconcile missing save" }).click();
  await expect(scenes.getByRole("button", { name: "Generate", exact: true })).toBeEnabled();
  expect(await reopened.evaluate(() => Object.keys(localStorage).filter((key) =>
    key.includes("scene-generation-operation") || key.includes("scene-mutation-operation"),
  ))).toEqual([]);
});

test("keeps an ambiguous marker when the temporary payload is lost", async ({ page }) => {
  const studio = await mockStudio(page, { withScene: true });
  await page.goto("/");
  const scenes = page.getByRole("region", { name: "Scenes" });
  await scenes.getByLabel(/Exact prompt override/).fill("private prompt that must not enter localStorage");
  await scenes.getByRole("button", { name: "Generate", exact: true }).click();
  await expect(scenes.getByRole("button", { name: "Replay exact request" })).toBeVisible();
  expect(studio.requests).toHaveLength(1);
  await page.evaluate(() => {
    const markerKey = Object.keys(localStorage).find((key) =>
      key.startsWith("media-generation.scene-generation-operation.project-a."),
    );
    if (!markerKey) throw new Error("The operation metadata marker was not written.");
    const marker = JSON.parse(localStorage.getItem(markerKey) ?? "null") as {
      project_id: string;
      operation_key: string;
    };
    sessionStorage.removeItem(
      `media-generation.scene-generation-payload.${marker.project_id}.${marker.operation_key}`,
    );
  });

  await page.reload();
  const refreshedScenes = page.getByRole("region", { name: "Scenes" });
  await expect(refreshedScenes.getByText(/execution outcome is ambiguous/i)).toBeVisible();
  await expect(refreshedScenes.getByRole("button", { name: "Replay exact request" })).toHaveCount(0);
  await expect(refreshedScenes.getByRole("button", { name: "Reconcile missing payload" })).toHaveCount(0);
  expect(studio.requests).toHaveLength(1);
  const storage = await page.evaluate(() => ({
    local: Object.entries(localStorage).filter(([key]) => key.includes("scene-generation-operation")),
    session: Object.entries(sessionStorage).filter(([key]) => key.includes("scene-generation-payload")),
  }));
  expect(storage.local).toHaveLength(1);
  expect(JSON.stringify(storage.local)).not.toContain("private prompt");
  expect(storage.session).toHaveLength(0);
  expect(JSON.parse(storage.local[0][1]).admission_uncertain).toBe(true);
});

test("offers same-key exact replay after reload when the original payload remains available", async ({ page }) => {
  const studio = await mockStudio(page, { withScene: true });
  await page.goto("/");
  const scenes = page.getByRole("region", { name: "Scenes" });
  await scenes.getByLabel(/Exact prompt override/).fill("same operation after reload");
  await scenes.getByRole("button", { name: "Generate", exact: true }).click();
  await expect(scenes.getByRole("button", { name: "Replay exact request" })).toBeVisible();
  expect(studio.requests).toHaveLength(1);
  const original = studio.requests[0];

  await page.reload();
  const refreshedScenes = page.getByRole("region", { name: "Scenes" });
  await expect(refreshedScenes.getByRole("button", { name: "Replay exact request" })).toBeVisible();
  expect(studio.operationLookups).toBeGreaterThanOrEqual(2);
  expect(studio.requests).toHaveLength(1);
  const retainedMarker = await page.evaluate((key) => localStorage.getItem(key),
    `media-generation.scene-generation-operation.${project.project_id}.${original.key}`);
  const retainedPayload = await page.evaluate((key) => sessionStorage.getItem(key),
    `media-generation.scene-generation-payload.${project.project_id}.${original.key}`);
  expect(JSON.parse(retainedMarker ?? "null").admission_uncertain).toBe(true);
  expect(JSON.parse(retainedPayload ?? "null").body).toBe(original.body);

  await refreshedScenes.getByRole("button", { name: "Replay exact request" }).click();
  await expect(refreshedScenes.getByRole("region", { name: "Generation history" }))
    .toContainText("Job job-a: succeeded");
  expect(studio.requests).toHaveLength(2);
  expect(studio.requests[1]).toEqual(original);
  expect(await page.evaluate(() => Object.keys(localStorage).filter((key) =>
    key.includes("scene-generation-operation"),
  ))).toHaveLength(0);
});

test("keeps missing-payload reconciliation available after a stale absence lookup", async ({ page }) => {
  const operationKey = "missing-payload-stale-absence";
  const payload = {
    scene_revision_id: "scene-rev-1",
    preview_digest: "a".repeat(64),
    prompt_override: "unavailable original prompt",
    seed: null,
    width: 64,
    height: 64,
  };
  const beforeHistory = makeReceipt(payload, "scene-a", "history-before", "succeeded", "complete");
  Object.assign(beforeHistory, {
    job_id: "job-history-before", settled: true, resource_state: "available", can_retry: false,
  });
  let historyReplies = 0;
  let markInitialHistoryPoll = () => {};
  const initialHistoryPoll = new Promise<void>((resolve) => { markInitialHistoryPoll = resolve; });
  let markStaleLookupStarted = () => {};
  const staleLookupStarted = new Promise<void>((resolve) => { markStaleLookupStarted = resolve; });
  let releaseStaleLookup = () => {};
  const staleLookupGate = new Promise<void>((resolve) => { releaseStaleLookup = resolve; });
  const studio = await mockStudio(page, {
    withScene: true,
    snapshotGenerationOperationBeforeWait: true,
    matchOperationLookupKey: true,
    beforeGenerationOperationLookup: async (lookup, key) => {
      if (lookup === 2 && key === operationKey) {
        markStaleLookupStarted();
        await staleLookupGate;
      }
    },
    afterGenerationHistoryReply: async () => {
      historyReplies += 1;
      if (historyReplies >= 2) markInitialHistoryPoll();
    },
  });
  studio.setDurableReceipt(beforeHistory, true);
  await seedOperation(page, "scene-a", "scene-rev-1", operationKey, null, undefined, {
    includePayload: false,
  });

  try {
    await page.clock.install({ time: new Date("2026-02-01T00:00:00Z") });
    await page.goto("/");
    const scenes = page.getByRole("region", { name: "Scenes" });
    const reconcile = scenes.getByRole("button", { name: "Reconcile missing payload" });
    const history = scenes.getByRole("region", { name: "Generation history" });
    await expect(reconcile).toBeVisible();
    await expect(history).toContainText("Job job-history-before: succeeded");
    await initialHistoryPoll;
    expect(studio.operationLookups).toBe(1);

    await reconcile.click();
    await staleLookupStarted;
    await expect(reconcile).toBeDisabled();
    const afterHistory = makeReceipt(payload, "scene-a", "history-after", "succeeded", "complete");
    Object.assign(afterHistory, {
      job_id: "job-history-after", settled: true, resource_state: "available", can_retry: false,
    });
    studio.setDurableReceipt(afterHistory, true);
    await page.clock.runFor(10_001);
    await expect(history).toContainText("Job job-history-after: succeeded");

    releaseStaleLookup();
    await expect(reconcile).toBeEnabled();
    expect(studio.operationLookups).toBe(2);
    const storedMarkers = await page.evaluate(() => Object.entries(localStorage).filter(
      ([key]) => key.includes("scene-generation-operation"),
    ));
    expect(storedMarkers).toHaveLength(1);
    expect(JSON.stringify(storedMarkers)).toContain(operationKey);

    studio.setDurableReceipt(makeReceipt(payload, "scene-a", operationKey, "running", "waiting"));
    await reconcile.click();
    const confirmIdentity = scenes.getByRole("button", { name: "Confirm receipt identity" });
    await expect(confirmIdentity).toBeVisible();
    await confirmIdentity.click();
    await expect(confirmIdentity).toHaveCount(0);
    await expect(scenes).toContainText(
      "The request is durably recorded. This Scene checks its authenticated status until execution finishes.",
    );
    expect(studio.operationLookupKeys.slice(0, 4)).toEqual([
      operationKey, operationKey, operationKey, operationKey,
    ]);
  } finally {
    releaseStaleLookup();
  }
});

test("keeps generation recovery blocked when receipt lookup returns unexpected JSON", async ({ page }) => {
  const studio = await mockStudio(page, { withScene: true });
  studio.setDurableReceipt({ unexpected: "receipt response" });
  await seedOperation(page, "scene-a", "scene-rev-1", "unexpected-receipt-operation", null);

  await page.goto("/");
  const scenes = page.getByRole("region", { name: "Scenes" });
  await expect.poll(() => studio.operationLookups).toBe(1);
  await expect(scenes.getByRole("button", { name: "Replay exact request" })).toHaveCount(0);
  await expect(scenes.getByRole("button", { name: "Reconcile missing payload" })).toHaveCount(0);
  expect(studio.operationLookups).toBeGreaterThan(0);
  expect(await page.evaluate(() => Object.keys(localStorage).filter((key) =>
    key.includes("scene-generation-operation"),
  ))).toHaveLength(1);
  expect(await page.evaluate(() => Object.keys(sessionStorage).filter((key) =>
    key.includes("scene-generation-payload"),
  ))).toHaveLength(1);
});
test("does not reconcile a missing payload when receipt lookup returns unexpected JSON", async ({ page }) => {
  const studio = await mockStudio(page, {
    withScene: true,
    beforeGenerationOperationLookup: async (lookup) => {
      if (lookup === 2) studio.setDurableReceipt({ unexpected: "receipt response" });
    },
  });
  await seedOperation(
    page,
    "scene-a",
    "scene-rev-1",
    "unexpected-missing-payload-operation",
    null,
    "2026-01-04T00:00:00Z",
    { includePayload: false },
  );

  await page.goto("/");
  const scenes = page.getByRole("region", { name: "Scenes" });
  await expect(scenes.getByRole("button", { name: "Reconcile missing payload" })).toBeVisible();
  await scenes.getByRole("button", { name: "Reconcile missing payload" }).click();

  await expect.poll(() => studio.operationLookups).toBeGreaterThanOrEqual(2);
  await expect(scenes.getByRole("button", { name: "Replay exact request" })).toHaveCount(0);
  await expect(scenes.getByRole("button", { name: "Reconcile missing payload" })).toHaveCount(0);
  expect(await page.evaluate(() => Object.keys(localStorage).filter((key) =>
    key.includes("scene-generation-operation"),
  ))).toHaveLength(1);
  expect(await page.evaluate(() => Object.keys(sessionStorage).filter((key) =>
    key.includes("scene-generation-payload"),
  ))).toHaveLength(0);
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
  await expect(
    refreshedScenes.getByRole("region", { name: "Generation history" }),
  ).toContainText("receipt-first prompt");
  await expect(refreshedScenes.getByRole("button", { name: "Replay exact request" })).toHaveCount(0);
  expect(studio.requests).toHaveLength(1);
  expect(await page.evaluate(() => Object.keys(localStorage).filter((key) => key.includes("scene-generation-operation")))).toEqual([]);
  expect(await page.evaluate(() => Object.keys(sessionStorage).filter((key) => key.includes("scene-generation-payload")))).toEqual([]);
});

test("recovers a legacy marker from its saved request preview digest", async ({ page }) => {
  const operationKey = "legacy-marker-preview-digest";
  const studio = await mockStudio(page, { withScene: true });
  await seedOperation(page, "scene-a", "scene-rev-1", operationKey, "legacy saved prompt", "2026-01-04T00:00:00Z", {
    omitMarkerPreviewDigest: true,
  });
  studio.setDurableReceipt(makeReceipt({
    scene_revision_id: "scene-rev-1",
    preview_digest: "a".repeat(64),
    prompt_override: "legacy saved prompt",
    seed: null,
    width: 64,
    height: 64,
  }, "scene-a", operationKey));

  await page.goto("/");

  const scenes = page.getByRole("region", { name: "Scenes" });
  await expect(scenes.getByRole("region", { name: "Generation history" })).toContainText(
    "legacy saved prompt",
  );
  expect(studio.requests).toHaveLength(0);
  expect(await page.evaluate(() => Object.keys(localStorage).filter((key) =>
    key.includes("scene-generation-operation"),
  ))).toEqual([]);
});

test("shows runtime limits and attempt-bound output provenance", async ({ page }) => {
  await mockStudio(page, { withScene: true, fulfillFirstGeneration: true });
  await page.goto("/");
  const scenes = page.getByRole("region", { name: "Scenes" });
  await expect(scenes.getByTestId("scene-runtime-limits")).toContainText("256 × 256");
  await expect(scenes.getByTestId("scene-runtime-configuration")).toContainText(
    `sha256:${"c".repeat(64)}`,
  );

  await scenes.getByLabel(/Exact prompt override/).fill("submitted prompt");
  await scenes.getByRole("button", { name: "Generate", exact: true }).click();
  const history = scenes.getByRole("region", { name: "Generation history" });
  await history.getByText("Execution provenance").click();
  await expect(history).toContainText("model-facing prompt for attempt-a");
  await expect(history).toContainText("Transformed by adapter");
  await expect(history).toContainText("Source: source-a");
  await expect(history).toContainText("Reference: reference-b");
  await expect(history).toContainText("artifact-a");
  await expect(history).toContainText("Integrity: ok");
  await expect(history).toContainText("e".repeat(64));
});

test("reconciles a transient execution snapshot change to authoritative success", async ({ page }) => {
  const operationKey = "snapshot-change-reconcile";
  const prompt = "snapshot reconciliation prompt";
  let receipt: Record<string, unknown> | null = null;
  const studio = await mockStudio(page, {
    withScene: true,
    beforeGenerationOperationLookup: async (lookup) => {
      if (lookup === 2 && receipt) Object.assign(receipt, {
        dispatch_state: "attention_required",
        dispatch_reason_code: "execution_snapshot_changed",
        operator_action_required: false,
        worker_state: "ready",
        worker_operator_action_required: false,
      });
      if (lookup >= 3 && receipt) Object.assign(receipt, makeReceipt({
        scene_revision_id: "scene-rev-1", prompt_override: prompt, seed: null,
        width: 64, height: 64,
      }, "scene-a", operationKey, "succeeded", "complete"));
    },
  });
  await seedOperation(page, "scene-a", "scene-rev-1", operationKey, prompt);
  receipt = makeReceipt({ scene_revision_id: "scene-rev-1", prompt_override: prompt,
    seed: null, width: 64, height: 64 }, "scene-a", operationKey, "queued", "waiting");
  studio.setDurableReceipt(receipt);

  await page.goto("/");
  const scenes = page.getByRole("region", { name: "Scenes" });
  await expect.poll(() => studio.operationLookups).toBeGreaterThanOrEqual(3);
  await expect.poll(() => page.evaluate(() => Object.keys(localStorage).some((key) =>
    key.includes("scene-generation-operation")))).toBe(false);
  await expect(scenes.getByRole("button", { name: "Generate", exact: true })).toBeEnabled();
  expect(studio.requests).toHaveLength(0);
});

test("keeps a successful generation marker until execution settlement is confirmed", async ({ page }) => {
  const operationKey = "successful-settlement-pending-operation";
  const prompt = "settlement pending prompt";
  const studio = await mockStudio(page, { withScene: true });
  await seedOperation(page, "scene-a", "scene-rev-1", operationKey, prompt);
  const unsettled = {
    ...makeReceipt({
      scene_revision_id: "scene-rev-1", prompt_override: prompt, seed: null, width: 64, height: 64,
    }, "scene-a", operationKey, "succeeded", "attention_required", "Execution and resource settlement have not been confirmed."),
    settled: false,
    operator_action_required: true,
    worker_operator_action_required: false,
    actionable_reason: "Wait for reconciliation before treating this operation as complete.",
  };
  studio.setDurableReceipt(unsettled, true);

  await page.goto("/");
  const scenes = page.getByRole("region", { name: "Scenes" });
  const history = scenes.getByRole("region", { name: "Generation history" });
  await expect(scenes.getByRole("alert")).toContainText(
    "Wait for reconciliation before treating this operation as complete.",
  );
  const image = history.getByRole("img", { name: "Generated image from Scene revision scene-rev-1" });
  await image.scrollIntoViewIfNeeded();
  await expect(image).toBeVisible();
  await expect.poll(() => image.evaluate((element) =>
    (element as HTMLImageElement).complete && (element as HTMLImageElement).naturalWidth > 0,
  )).toBe(true);
  await expect.poll(() => page.evaluate(() => Object.keys(localStorage)
    .filter((key) => key.includes("scene-generation-operation.")))).toHaveLength(1);
  expect(studio.requests).toHaveLength(0);

  studio.setDurableReceipt({
    ...unsettled,
    settled: true,
    operator_action_required: false,
    actionable_reason: null,
    dispatch_state: "waiting",
  }, true);
  await scenes.getByRole("button", { name: "Check receipt", exact: true }).click();
  await expect.poll(() => page.evaluate(() => Object.keys(localStorage)
    .filter((key) => key.includes("scene-generation-operation.")))).toHaveLength(0);
  await expect(image).toBeVisible();
  expect(studio.requests).toHaveLength(0);
});

test("a delayed same-attempt receipt cannot regress settled history while later polls are held", async ({ page }) => {
  test.setTimeout(20_000);
  let releasePostResponse = () => {};
  let markPostResponseHeld = () => {};
  let releaseLaterHistory = () => {};
  let markLaterHistoryHeld = () => {};
  let releaseOperationLookup = () => {};
  let markOperationLookupHeld = () => {};
  const postResponseGate = new Promise<void>((resolve) => { releasePostResponse = resolve; });
  const postResponseHeld = new Promise<void>((resolve) => { markPostResponseHeld = resolve; });
  const laterHistoryGate = new Promise<void>((resolve) => { releaseLaterHistory = resolve; });
  const laterHistoryHeld = new Promise<void>((resolve) => { markLaterHistoryHeld = resolve; });
  const operationLookupGate = new Promise<void>((resolve) => { releaseOperationLookup = resolve; });
  const operationLookupHeld = new Promise<void>((resolve) => { markOperationLookupHeld = resolve; });
  let successfulHistoryReplies = 0;
  let postReleased = false;
  const prompt = "same attempt receipt ordering prompt";
  const studio = await mockStudio(page, {
    withScene: true,
    fulfillFirstGeneration: true,
    generationStatus: "running",
    alterFirstGenerationReceipt: (receipt) => {
      receipt.attempt_id = "attempt-a";
      receipt.settled = false;
      receipt.can_retry = false;
    },
    beforeFirstGenerationResponse: async () => {
      markPostResponseHeld();
      await postResponseGate;
    },
    beforeGenerationOperationLookup: async (lookup) => {
      if (!postReleased) return;
      markOperationLookupHeld();
      await operationLookupGate;
    },
    beforeGenerationHistoryReply: async (_sceneId, history) => {
      if (!history.some((receipt) => receipt.execution_status === "succeeded")) return;
      successfulHistoryReplies += 1;
      if (successfulHistoryReplies > 1) {
        markLaterHistoryHeld();
        await laterHistoryGate;
      }
    },
  });

  try {
    await page.goto("/");
    const scenes = page.getByRole("region", { name: "Scenes" });
    await scenes.getByLabel(/Exact prompt override/).fill(prompt);
    await scenes.getByRole("button", { name: "Generate", exact: true }).click();
    await postResponseHeld;

    const settled = makeReceipt(
      JSON.parse(studio.requests[0].body) as Record<string, unknown>,
      "scene-a", studio.requests[0].key, "succeeded", "complete",
    );
    Object.assign(settled, { attempt_id: "attempt-a", settled: true, can_retry: false });
    studio.setDurableReceipt(settled, true);

    const history = scenes.getByRole("region", { name: "Generation history" });
    await expect(history.locator(".count-pill")).toHaveText("succeeded");
    const image = history.getByRole("img");
    await expect(image).toBeVisible();
    await laterHistoryHeld;

    postReleased = true;
    releasePostResponse();
    await operationLookupHeld;
    await expect(scenes.getByText(
      "Generation was durably admitted: running.", { exact: true },
    )).toHaveCount(0);
    await expect(history.locator(".count-pill")).toHaveText("succeeded");
    await expect(image).toBeVisible();
    expect(studio.requests).toHaveLength(1);
  } finally {
    releasePostResponse();
    releaseLaterHistory();
    releaseOperationLookup();
  }
});

const staleGenerationReceiptCases: {
  name: string;
  prepare: (receipt: Record<string, unknown>) => void;
  staleNotice: string;
}[] = [
  {
    name: "terminal failure",
    prepare: (receipt) => Object.assign(receipt, {
      attempt_id: "attempt-a",
      attempt_count: 1,
      max_attempts: 2,
      status: "failed",
      execution_status: "failed",
      settled: true,
      retry_eligible: true,
      can_retry: true,
      failure_class: "retryable",
    }),
    staleNotice: "Generation finished with status “failed”.",
  },
  {
    name: "unsettled cancellation",
    prepare: (receipt) => Object.assign(receipt, {
      attempt_id: "attempt-a",
      attempt_count: 1,
      max_attempts: 2,
      status: "canceled",
      execution_status: "canceled",
      settled: false,
      cancellation_state: "requested",
      resource_state: "claimed",
      can_cancel: false,
      can_retry: false,
      operator_action_required: false,
      worker_operator_action_required: false,
    }),
    staleNotice: "Generation: Cancellation requested; waiting for termination and resource settlement; waiting for settlement.",
  },
  {
    name: "operator attention",
    prepare: (receipt) => Object.assign(receipt, {
      attempt_id: "attempt-a",
      attempt_count: 1,
      max_attempts: 2,
      status: "running",
      execution_status: "running",
      settled: false,
      operator_action_required: true,
      actionable_reason: "Stale attempt requires operator attention.",
    }),
    staleNotice: "Stale attempt requires operator attention.",
  },
];

for (const staleReceiptCase of staleGenerationReceiptCases) {
  test(`a stale ${staleReceiptCase.name} receipt cannot replace newer history`, async ({ page }) => {
    let releasePostResponse = () => {};
    let markPostResponseHeld = () => {};
    let releaseOperationLookup = () => {};
    let markOperationLookupHeld = () => {};
    let releaseLaterHistory = () => {};
    let markLaterHistoryHeld = () => {};
    const postResponseGate = new Promise<void>((resolve) => { releasePostResponse = resolve; });
    const postResponseHeld = new Promise<void>((resolve) => { markPostResponseHeld = resolve; });
    const operationLookupGate = new Promise<void>((resolve) => { releaseOperationLookup = resolve; });
    const operationLookupHeld = new Promise<void>((resolve) => { markOperationLookupHeld = resolve; });
    const laterHistoryGate = new Promise<void>((resolve) => { releaseLaterHistory = resolve; });
    const laterHistoryHeld = new Promise<void>((resolve) => { markLaterHistoryHeld = resolve; });
    let successfulHistoryReplies = 0;
    const prompt = `stale ${staleReceiptCase.name} must not replace active recovery`;
    const studio = await mockStudio(page, {
      withScene: true,
      fulfillFirstGeneration: true,
      generationStatus: "failed",
      alterFirstGenerationReceipt: staleReceiptCase.prepare,
      beforeFirstGenerationResponse: async () => {
        markPostResponseHeld();
        await postResponseGate;
      },
      beforeGenerationOperationLookup: async () => {
        markOperationLookupHeld();
        await operationLookupGate;
      },
      beforeGenerationHistoryReply: async (_sceneId, history) => {
        if (!history.some((receipt) => receipt.execution_status === "succeeded")) return;
        successfulHistoryReplies += 1;
        if (successfulHistoryReplies > 1) {
          markLaterHistoryHeld();
          await laterHistoryGate;
        }
      },
    });

    try {
      await page.goto("/");
      const scenes = page.getByRole("region", { name: "Scenes" });
      await scenes.getByLabel(/Exact prompt override/).fill(prompt);
      await scenes.getByRole("button", { name: "Generate", exact: true }).click();
      await postResponseHeld;

      const payload = JSON.parse(studio.requests[0].body) as Record<string, unknown>;
      const newerSuccess = makeReceipt(
        payload, "scene-a", studio.requests[0].key, "succeeded", "complete",
      );
      const provenance = newerSuccess.execution_provenance as Record<string, unknown>;
      const attempts = provenance.attempts as Record<string, unknown>[];
      const firstAttempt = attempts[0];
      newerSuccess.attempt_id = "attempt-b";
      newerSuccess.attempt_count = 2;
      newerSuccess.max_attempts = 2;
      newerSuccess.settled = true;
      newerSuccess.can_retry = false;
      newerSuccess.retry_eligible = false;
      newerSuccess.artifact_id = "artifact-b";
      provenance.attempts = [
        { ...firstAttempt, attempt_id: "attempt-a", attempt_number: 1, status: "failed" },
        { ...firstAttempt, attempt_id: "attempt-b", attempt_number: 2, status: "succeeded" },
      ];
      (provenance.output as Record<string, unknown>).artifact_id = "artifact-b";
      studio.setDurableReceipt(newerSuccess, true);

      const history = scenes.getByRole("region", { name: "Generation history" });
      await expect(history.locator(".count-pill")).toHaveText("succeeded");
      const image = history.getByRole("img");
      await expect(image).toBeVisible();
      await laterHistoryHeld;

      const delayedPost = page.waitForResponse((response) =>
        response.request().method() === "POST" &&
        new URL(response.url()).pathname.endsWith("/generations"),
      );
      releasePostResponse();
      expect((await delayedPost).status()).toBe(200);
      await operationLookupHeld;
      const recovery = scenes.getByRole("region", { name: "Generation recovery" });
      await expect(recovery).toContainText(
      "Checking the server receipt before offering replay…",
      );
      await expect(scenes.getByText(staleReceiptCase.staleNotice, { exact: true })).toHaveCount(0);
      await expect(history.locator(".count-pill")).toHaveText("succeeded");
      await expect(image).toBeVisible();

      releaseOperationLookup();
      await expect(recovery).toHaveCount(0);
      await expect(scenes.getByText(
        "Generation finished with status “succeeded”.", { exact: true },
      )).toBeVisible();
      await expect(history.locator(".count-pill")).toHaveText("succeeded");
      await expect(image).toBeVisible();
    } finally {
      releasePostResponse();
      releaseOperationLookup();
      releaseLaterHistory();
    }
  });
}

test("continues polling after history rejects a stale operator-action receipt", async ({ page }) => {
  let releaseFirstLookup = () => {};
  let markFirstLookupHeld = () => {};
  const firstLookupGate = new Promise<void>((resolve) => { releaseFirstLookup = resolve; });
  const firstLookupHeld = new Promise<void>((resolve) => { markFirstLookupHeld = resolve; });
  let authoritativeReceipt: Record<string, unknown> | null = null;
  let publishAuthoritativeReceipt = () => {};
  const prompt = "operator attention receipt must not stop the current recovery poll";
  const studio = await mockStudio(page, {
    withScene: true,
    fulfillFirstGeneration: true,
    generationStatus: "running",
    alterFirstGenerationReceipt: (receipt) => {
      receipt.attempt_id = "attempt-a";
      receipt.attempt_count = 1;
      receipt.settled = false;
      receipt.can_cancel = true;
    },
    beforeGenerationOperationLookup: async (lookup) => {
      if (lookup === 1) {
        markFirstLookupHeld();
        await firstLookupGate;
      } else if (lookup === 2) {
        publishAuthoritativeReceipt();
      }
    },
  });
  publishAuthoritativeReceipt = () => {
    if (authoritativeReceipt !== null) studio.setDurableReceipt(authoritativeReceipt);
  };

  try {
    await page.goto("/");
    const scenes = page.getByRole("region", { name: "Scenes" });
    await scenes.getByLabel(/Exact prompt override/).fill(prompt);
    await scenes.getByRole("button", { name: "Generate", exact: true }).click();
    await firstLookupHeld;

    const payload = JSON.parse(studio.requests[0].body) as Record<string, unknown>;
    const operationKey = studio.requests[0].key;
    const authoritativeSuccess = makeReceipt(
      payload, "scene-a", operationKey, "succeeded", "complete",
    );
    const provenance = authoritativeSuccess.execution_provenance as Record<string, unknown>;
    const attempts = provenance.attempts as Record<string, unknown>[];
    const firstAttempt = attempts[0];
    authoritativeSuccess.attempt_id = "attempt-b";
    authoritativeSuccess.attempt_count = 2;
    authoritativeSuccess.max_attempts = 2;
    authoritativeSuccess.settled = true;
    authoritativeSuccess.can_retry = false;
    authoritativeSuccess.retry_eligible = false;
    authoritativeSuccess.artifact_id = "artifact-b";
    provenance.attempts = [
      { ...firstAttempt, attempt_id: "attempt-a", attempt_number: 1, status: "failed" },
      { ...firstAttempt, attempt_id: "attempt-b", attempt_number: 2, status: "succeeded" },
    ];
    (provenance.output as Record<string, unknown>).artifact_id = "artifact-b";
    authoritativeReceipt = authoritativeSuccess;
    studio.setDurableReceipt(authoritativeSuccess, true);

    const history = scenes.getByRole("region", { name: "Generation history" });
    await expect(history.locator(".count-pill")).toHaveText("succeeded");
    const image = history.getByRole("img");
    await expect(image).toBeVisible();

    const staleOperatorReceipt = makeReceipt(
      payload, "scene-a", operationKey, "running", "attention_required",
      "Stale attempt requires operator attention.",
    );
    Object.assign(staleOperatorReceipt, {
      attempt_id: "attempt-a",
      attempt_count: 1,
      settled: false,
      operator_action_required: true,
      actionable_reason: "Stale attempt requires operator attention.",
    });
    studio.setDurableReceipt(staleOperatorReceipt);

    const operationLookup = (response: { request(): { method(): string }; url(): string }) =>
      response.request().method() === "GET" &&
      new URL(response.url()).pathname.includes("/generation-operations/");
    const staleResponsePromise = page.waitForResponse(operationLookup);
    const authoritativeResponsePromise = page.waitForResponse(async (response) =>
      operationLookup(response) && (await response.json()).attempt_id === "attempt-b");
    releaseFirstLookup();
    const staleResponse = await staleResponsePromise;
    expect((await staleResponse.json() as Record<string, unknown>).attempt_id).toBe("attempt-a");
    await expect(history.locator(".count-pill")).toHaveText("succeeded");
    await expect(image).toBeVisible();
    await expect(scenes.getByText(
      "Stale attempt requires operator attention.", { exact: true },
    )).toHaveCount(0);

    const authoritativeResponse = await authoritativeResponsePromise;
    expect((await authoritativeResponse.json() as Record<string, unknown>)).toMatchObject({
      attempt_id: "attempt-b",
      execution_status: "succeeded",
      artifact_id: "artifact-b",
    });
    await expect(scenes.getByRole("region", { name: "Generation recovery" })).toHaveCount(0);
    await expect(history.locator(".count-pill")).toHaveText("succeeded");
    await expect(image).toBeVisible();
    expect(studio.operationLookups).toBe(2);
    expect(studio.requests).toHaveLength(1);
  } finally {
    releaseFirstLookup();
  }
});

test("wakes Scene history polling when local generation becomes active", async ({ page }) => {
  await page.clock.install();
  let historyReads = 0;
  const inFlightHistoryReads = new Set<object>();
  const historyDrainWaiters: (() => void)[] = [];
  const isHistoryRead = (request: { method(): string; url(): string }) =>
    request.method() === "GET" && new URL(request.url()).pathname.endsWith("/generations");
  page.on("request", (request) => {
    if (!isHistoryRead(request)) return;
    historyReads += 1;
    inFlightHistoryReads.add(request);
  });
  const finishHistoryRead = (request: object) => {
    if (!inFlightHistoryReads.delete(request) || inFlightHistoryReads.size > 0) return;
    for (const wake of historyDrainWaiters.splice(0)) wake();
  };
  page.on("requestfinished", finishHistoryRead);
  page.on("requestfailed", finishHistoryRead);
  const drainHistoryReads = () => inFlightHistoryReads.size === 0
    ? Promise.resolve()
    : new Promise<void>((resolve) => historyDrainWaiters.push(resolve));
  const studio = await mockStudio(page, {
    withScene: true,
    fulfillFirstGeneration: true,
    generationStatus: "running",
    alterFirstGenerationReceipt: (receipt) => {
      receipt.attempt_id = "attempt-a";
      receipt.settled = false;
      receipt.can_cancel = true;
    },
  });
  const initialHistory = page.waitForResponse((response) => isHistoryRead(response.request()));
  await page.goto("/");
  await page.clock.runFor(1_001);
  const initialResponse = await initialHistory;
  await initialResponse.finished();
  expect(initialResponse.ok()).toBe(true);
  expect(historyReads).toBeGreaterThan(0);
  await page.clock.pauseAt(new Date((await page.evaluate(() => Date.now())) + 1_000));
  await drainHistoryReads();
  const scenes = page.getByRole("region", { name: "Scenes" });
  await expect(scenes.getByText("No images have been generated from this Scene yet.")).toBeVisible();
  let idleCadenceObserved = false;
  for (let interval = 0; interval < 4; interval += 1) {
    const readsBeforeInterval = historyReads;
    await page.clock.runFor(1_001);
    if (historyReads === readsBeforeInterval) {
      idleCadenceObserved = true;
      break;
    }
    await drainHistoryReads();
  }
  expect(idleCadenceObserved).toBe(true);
  const idleReadBaseline = historyReads;

  await scenes.getByRole("button", { name: "Generate", exact: true }).click();
  const history = scenes.getByRole("region", { name: "Generation history" });
  await expect(history.locator(".count-pill")).toHaveText("running");
  const activeHistory = page.waitForResponse((response) => isHistoryRead(response.request()));
  await page.clock.runFor(1_001);
  const activeResponse = await activeHistory;
  await activeResponse.finished();
  expect(activeResponse.ok()).toBe(true);
  expect(historyReads).toBe(idleReadBaseline + 1);
  await expect(history.locator(".count-pill")).toHaveText("running");
  expect(studio.requests).toHaveLength(1);
});

test("keeps active Scene history cadence after a transient read failure", async ({ page }) => {
  await page.clock.install();
  const nextHistory = () => page.waitForResponse((response) =>
    response.request().method() === "GET" && new URL(response.url()).pathname.endsWith("/generations"));
  let reads = 0;
  let baseline: number | undefined;
  const studio = await mockStudio(page, {
    withScene: true, fulfillFirstGeneration: true, generationStatus: "running",
    rejectGenerationHistoryRead: (read) => baseline !== undefined && read === baseline + 1,
    alterFirstGenerationReceipt: (receipt) => {
      receipt.attempt_id = "attempt-a"; receipt.settled = false; receipt.can_cancel = true;
    },
    beforeGenerationHistoryReply: async () => {
      reads += 1;
      // Pause before the initial history reply lets the Scene arm its mount timer.
      if (reads === 1) await page.clock.pauseAt(new Date((await page.evaluate(() => Date.now())) + 1_000));
    },
  });
  const initial = nextHistory();
  await page.goto("/");
  await (await initial).finished();
  const scenes = page.getByRole("region", { name: "Scenes" });
  const generate = scenes.getByRole("button", { name: "Generate", exact: true });
  await expect(generate).toBeEnabled();
  await expect(scenes.getByText("No images have been generated from this Scene yet.")).toBeVisible();
  const mountPoll = nextHistory();
  await page.clock.runFor(1_001);
  expect(await (await mountPoll).json()).toEqual([]);
  baseline = reads;

  await generate.click();
  const history = scenes.getByRole("region", { name: "Generation history" });
  await expect(history.locator(".count-pill")).toHaveText("running");
  const failed = nextHistory();
  await page.clock.runFor(1_001);
  const failure = await failed;
  await failure.finished();
  expect(failure.status()).toBe(503);
  expect(reads).toBe(baseline + 1);
  const retry = nextHistory();
  await page.clock.runFor(1_001);
  const recovered = await retry;
  await recovered.finished();
  expect(recovered.ok()).toBe(true);
  expect(reads).toBe(baseline + 2);
  expect(studio.requests).toHaveLength(1);
});

test("stale idle Scene history response cannot reset an active wake cadence", async ({ page }) => {
  await page.clock.install();
  const nextHistory = () => page.waitForResponse((response) =>
    response.request().method() === "GET" && new URL(response.url()).pathname.endsWith("/generations"));
  let reads = 0;
  let baseline: number | undefined;
  let releaseIdle = () => {};
  let markIdleHeld = () => {};
  let heldIdleReply: Record<string, unknown>[] | null = null;
  const idleGate = new Promise<void>((resolve) => { releaseIdle = resolve; });
  const idleHeld = new Promise<void>((resolve) => { markIdleHeld = resolve; });
  const studio = await mockStudio(page, {
    withScene: true, fulfillFirstGeneration: true, generationStatus: "running",
    alterFirstGenerationReceipt: (receipt) => {
      receipt.attempt_id = "attempt-a"; receipt.settled = false; receipt.can_cancel = true;
    },
    beforeGenerationHistoryReply: async (_sceneId, history) => {
      reads += 1;
      // Pause before the initial history reply lets the Scene arm its mount timer.
      if (reads === 1) await page.clock.pauseAt(new Date((await page.evaluate(() => Date.now())) + 1_000));
      if (baseline !== undefined && reads === baseline + 1) {
        heldIdleReply = structuredClone(history);
        markIdleHeld();
        await idleGate;
      }
    },
    rejectGenerationHistoryRead: (read) => baseline !== undefined && read === baseline + 2,
  });
  try {
    const initial = nextHistory();
    await page.goto("/");
    await (await initial).finished();
    const scenes = page.getByRole("region", { name: "Scenes" });
    const generate = scenes.getByRole("button", { name: "Generate", exact: true });
    await expect(generate).toBeEnabled();
    await expect(scenes.getByText("No images have been generated from this Scene yet.")).toBeVisible();
    const mountPoll = nextHistory();
    await page.clock.runFor(1_001);
    expect(await (await mountPoll).json()).toEqual([]);
    baseline = reads;
    const history = scenes.getByRole("region", { name: "Generation history" });
    const idle = nextHistory();
    await page.clock.runFor(10_001);
    await idleHeld;
    expect(heldIdleReply).toEqual([]);
    await generate.click();
    await expect(history.locator(".count-pill")).toHaveText("running");
    expect(reads).toBe(baseline + 1);
    releaseIdle();
    expect(await (await idle).json()).toEqual([]);
    const failed = nextHistory();
    await page.clock.runFor(1_001);
    const failure = await failed;
    await failure.finished();
    expect(failure.status()).toBe(503);
    expect(reads).toBe(baseline + 2);
    const retry = nextHistory();
    await page.clock.runFor(1_001);
    const recovered = await retry;
    await recovered.finished();
    expect(recovered.ok()).toBe(true);
    expect(reads).toBe(baseline + 3);
    await expect(history.locator(".count-pill")).toHaveText("running");
    expect(studio.requests).toHaveLength(1);
  } finally { releaseIdle(); }
});

test("refreshes Scene history after metadata changes during a retry", async ({ page }) => {
  test.setTimeout(20_000);
  let releaseRetryResponse = () => {};
  let markRetryResponseHeld = () => {};
  let markMetadataHistoryRead = () => {};
  const retryResponseGate = new Promise<void>((resolve) => { releaseRetryResponse = resolve; });
  const retryResponseHeld = new Promise<void>((resolve) => { markRetryResponseHeld = resolve; });
  const metadataHistoryRead = new Promise<void>((resolve) => { markMetadataHistoryRead = resolve; });
  const metadataReason = "Worker metadata changed while retry was pending.";
  let injectMetadataChange = false;
  let queuedHistoryReads = 0;
  const studio = await mockStudio(page, {
    withScene: true,
    fulfillFirstGeneration: true,
    generationStatus: "failed",
    alterFirstGenerationReceipt: (receipt) => {
      receipt.attempt_id = "attempt-a";
      receipt.attempt_count = 1;
      receipt.settled = true;
      receipt.retry_eligible = true;
      receipt.can_retry = true;
    },
    beforeGenerationControlReply: async (action) => {
      if (action === "retry") {
        markRetryResponseHeld();
        await retryResponseGate;
      }
    },
    beforeGenerationHistoryReply: async (_sceneId, receipts) => {
      if (receipts.some((receipt) => receipt.execution_status === "queued")) {
        queuedHistoryReads += 1;
      }
      if (!injectMetadataChange) return;
      const failed = receipts.find((receipt) => receipt.job_id === "job-a");
      if (!failed) return;
      failed.control_reason = metadataReason;
      injectMetadataChange = false;
      markMetadataHistoryRead();
    },
  });
  try {
    await page.clock.install({ time: new Date("2026-01-06T00:00:00Z") });
    await page.goto("/");
    const scenes = page.getByRole("region", { name: "Scenes" });
    await scenes.getByRole("button", { name: "Generate", exact: true }).click();
    const history = scenes.getByRole("region", { name: "Generation history" });
    await expect(history.locator(".count-pill")).toHaveText("failed");
    await history.getByTestId("job-retry-job-a").click();
    await retryResponseHeld;

    injectMetadataChange = true;
    await page.clock.runFor(1_001);
    await metadataHistoryRead;
    await expect(history.getByTestId("job-control-reason-job-a")).toContainText(metadataReason);

    const retryResponse = page.waitForResponse((response) =>
      response.request().method() === "POST" &&
      new URL(response.url()).pathname.endsWith("/generation-jobs/job-a/retry"),
    );
    releaseRetryResponse();
    const acceptedRetry = await retryResponse;
    expect(acceptedRetry.status()).toBe(200);
    expect(await acceptedRetry.json()).toMatchObject({
      attempt_id: "attempt-a", status: "queued", execution_status: "queued",
    });

    await page.clock.runFor(1_001);
    await expect(history.locator(".count-pill")).toHaveText("queued");
    expect(queuedHistoryReads).toBe(1);
    expect(studio.controlRequests).toHaveLength(1);
    expect(studio.controlRequests[0].action).toBe("retry");
  } finally {
    releaseRetryResponse();
  }
});

test("an accepted history poll protects newer receipts from a held same-Scene refresh", async ({ page }) => {
  let holdSameSceneRefresh = false;
  let sceneReadIsHeld = false;
  let staleHistoryCapturedOnce = false;
  let holdLaterHistoryReplies = false;
  let releaseSceneRead = () => {};
  let releaseLaterHistoryReply = () => {};
  let markSceneReadHeld = () => {};
  let markLaterHistoryReplyHeld = () => {};
  let markStaleHistoryCaptured = () => {};
  const sceneReadGate = new Promise<void>((resolve) => { releaseSceneRead = resolve; });
  // Keep a later poll from repairing a stale history overwrite before the assertion.
  const laterHistoryReplyGate = new Promise<void>((resolve) => { releaseLaterHistoryReply = resolve; });
  const laterHistoryReplyHeld = new Promise<void>((resolve) => { markLaterHistoryReplyHeld = resolve; });
  const sceneReadHeld = new Promise<void>((resolve) => { markSceneReadHeld = resolve; });
  const staleHistoryCaptured = new Promise<void>((resolve) => { markStaleHistoryCaptured = resolve; });
  const studio = await mockStudio(page, {
    withScene: true,
    beforeSceneRead: async (sceneId, envelope) => {
      if (holdSameSceneRefresh && !sceneReadIsHeld && sceneId === "scene-a") {
        sceneReadIsHeld = true;
        markSceneReadHeld();
        await sceneReadGate;
        envelope.revision.activity = "refreshed after accepted poll";
        envelope.compiled_prompt = "Character: species — fox\nActivity: refreshed after accepted poll";
      }
    },
    beforeGenerationHistoryReply: async (sceneId) => {
      if (holdLaterHistoryReplies && sceneId === "scene-a") {
        markLaterHistoryReplyHeld();
        await laterHistoryReplyGate;
      }
    },
    afterGenerationHistoryReply: async (sceneId, receipts) => {
      if (holdSameSceneRefresh && sceneReadIsHeld && !staleHistoryCapturedOnce &&
          sceneId === "scene-a" && receipts.some((receipt) => receipt.execution_status === "queued")) {
        staleHistoryCapturedOnce = true;
        markStaleHistoryCaptured();
      }
    },
  });
  const queuedReceipt = makeReceipt({
    scene_revision_id: "scene-rev-1",
    preview_digest: "a".repeat(64),
    seed: 19,
    width: 64,
    height: 64,
  }, "scene-a", "operation-a", "queued");
  Object.assign(queuedReceipt, {
    attempt_id: "attempt-a",
    attempt_count: 1,
    max_attempts: 2,
    settled: false,
    can_cancel: true,
    can_retry: false,
    artifact_id: null,
  });
  studio.setDurableReceipt(queuedReceipt, true);
  try {
    await page.clock.install({ time: new Date("2026-02-01T00:00:00Z") });
    await page.goto("/");
    const scenes = page.getByRole("region", { name: "Scenes" });
    const history = scenes.getByRole("region", { name: "Generation history" });
    const firstPoll = page.waitForResponse((response) =>
      response.request().method() === "GET" &&
      new URL(response.url()).pathname === `/api/projects/${project.project_id}/scenes/scene-a/generations`,
    );
    await page.clock.runFor(1_001);
    expect((await firstPoll).status()).toBe(200);
    await expect(history.locator(".count-pill").first()).toHaveText("queued");

    holdSameSceneRefresh = true;
    await scenes.getByRole("combobox", { name: "Saved Scenes" }).selectOption("scene-a");
    await sceneReadHeld;
    await staleHistoryCaptured;

    const succeededReceipt = makeReceipt({
      scene_revision_id: "scene-rev-1",
      preview_digest: "a".repeat(64),
      seed: 19,
      width: 64,
      height: 64,
    }, "scene-a", "operation-a", "succeeded");
    Object.assign(succeededReceipt, {
      attempt_id: "attempt-a",
      attempt_count: 1,
      max_attempts: 2,
      settled: true,
      can_cancel: false,
      can_retry: false,
      priority: "normal",
    });
    studio.setDurableReceipt(succeededReceipt, true);
    const successPoll = page.waitForResponse((response) =>
      response.request().method() === "GET" &&
      new URL(response.url()).pathname === `/api/projects/${project.project_id}/scenes/scene-a/generations`,
    );
    await page.clock.runFor(1_001);
    expect((await successPoll).status()).toBe(200);
    await expect(history.locator(".count-pill").first()).toHaveText("succeeded");
    const outputImage = history.getByRole("img");
    await expect(outputImage).toHaveCount(1);
    await outputImage.scrollIntoViewIfNeeded();
    await expect(outputImage).toBeVisible();
    await outputImage.evaluate((image: HTMLImageElement) => image.decode());
    expect(await outputImage.evaluate((image: HTMLImageElement) => image.naturalWidth)).toBeGreaterThan(0);

    holdLaterHistoryReplies = true;
    releaseSceneRead();
    await expect(scenes.getByLabel("Activity", { exact: true })).toHaveValue("refreshed after accepted poll");
    await page.clock.runFor(1_001);
    await laterHistoryReplyHeld;
    await expect(history.locator(".count-pill").first()).toHaveText("succeeded");
    await expect(outputImage).toBeVisible();
  } finally {
    releaseSceneRead();
    releaseLaterHistoryReply();
  }
});

test("keeps a successful Cancel receipt across a held same-Scene refresh", async ({ page }) => {
  let holdSelectionRefresh = false;
  let selectionSceneReadIsHeld = false;
  let selectionHistoryReadIsHeld = false;
  let drainingHistoryRead = false;
  let cancelStarted = false;
  let historyReadCount = 0;
  let staleQueuedHistory: Record<string, unknown>[] | null = null;
  let releaseSceneRead = () => {};
  let markSceneReadHeld = () => {};
  let releaseHistoryRead = () => {};
  let markHistoryReadHeld = () => {};
  let markDrainedHistoryDelivered = () => {};
  let markStaleHistoryDelivered = () => {};
  let releaseOperationLookup = () => {};
  const sceneReadGate = new Promise<void>((resolve) => { releaseSceneRead = resolve; });
  const sceneReadHeld = new Promise<void>((resolve) => { markSceneReadHeld = resolve; });
  const historyReadGate = new Promise<void>((resolve) => { releaseHistoryRead = resolve; });
  const historyReadHeld = new Promise<void>((resolve) => { markHistoryReadHeld = resolve; });
  const drainedHistoryDelivered = new Promise<void>((resolve) => { markDrainedHistoryDelivered = resolve; });
  const staleHistoryDelivered = new Promise<void>((resolve) => { markStaleHistoryDelivered = resolve; });
  const operationLookupGate = new Promise<void>((resolve) => { releaseOperationLookup = resolve; });
  const studio = await mockStudio(page, {
    withScene: true,
    beforeSceneRead: async (sceneId, envelope) => {
      if (holdSelectionRefresh && !selectionSceneReadIsHeld && sceneId === "scene-a") {
        selectionSceneReadIsHeld = true;
        envelope.revision.activity = "refreshed after Cancel";
        envelope.compiled_prompt = "Character: species — fox\nActivity: refreshed after Cancel";
        markSceneReadHeld();
        await sceneReadGate;
      }
    },
    beforeGenerationControlReply: async (action) => {
      if (action === "cancel") cancelStarted = true;
    },
    beforeGenerationOperationLookup: async () => {
      if (cancelStarted) await operationLookupGate;
    },
    beforeGenerationHistoryReply: async (sceneId, history) => {
      historyReadCount += 1;
      if (
        holdSelectionRefresh &&
        !selectionHistoryReadIsHeld &&
        sceneId === "scene-a" &&
        history.some((receipt) => receipt.job_id === "job-a" &&
          receipt.attempt_id === "attempt-a" && receipt.execution_status === "queued")
      ) {
        selectionHistoryReadIsHeld = true;
        staleQueuedHistory = history;
        markHistoryReadHeld();
        await historyReadGate;
      }
    },
    afterGenerationHistoryReply: async (sceneId, history) => {
      if (
        sceneId !== "scene-a" ||
        !history.some((receipt) => receipt.job_id === "job-a" &&
          receipt.attempt_id === "attempt-a" && receipt.execution_status === "queued")
      ) return;
      if (drainingHistoryRead) {
        drainingHistoryRead = false;
        markDrainedHistoryDelivered();
      } else if (selectionHistoryReadIsHeld && history === staleQueuedHistory) {
        markStaleHistoryDelivered();
      }
    },
  });
  try {
    await page.clock.install({ time: new Date("2026-02-01T00:00:00Z") });
    await page.goto("/");
    const scenes = page.getByRole("region", { name: "Scenes" });
    const history = scenes.getByRole("region", { name: "Generation history" });
    const receipt = makeReceipt({
      scene_revision_id: "scene-rev-1",
      preview_digest: "a".repeat(64),
      seed: 19,
      width: 64,
      height: 64,
    }, "scene-a", "operation-a", "queued");
    Object.assign(receipt, {
      attempt_id: "attempt-a",
      attempt_count: 1,
      settled: false,
      can_cancel: true,
      can_retry: false,
      artifact_id: null,
    });
    studio.setDurableReceipt(receipt, true);
    await page.clock.runFor(1_001);
    await expect(history.locator(".count-pill").first()).toHaveText("queued");

    drainingHistoryRead = true;
    await page.clock.pauseAt(new Date((await page.evaluate(() => Date.now())) + 1_000));
    await drainedHistoryDelivered;
    const initialHistoryReadCount = historyReadCount;

    holdSelectionRefresh = true;
    await scenes.getByRole("combobox", { name: "Saved Scenes" }).selectOption("scene-a");
    await sceneReadHeld;
    await historyReadHeld;
    expect(historyReadCount).toBe(initialHistoryReadCount + 1);
    holdSelectionRefresh = false;

    const cancel = history.getByTestId("job-cancel-job-a");
    await expect(cancel).toBeEnabled();
    await cancel.click();
    await expect(cancel).toBeDisabled();
    await expect(history.locator(".count-pill").first()).toContainText(
      "Cancellation requested; waiting for termination and resource settlement",
    );
    expect(studio.controlRequests).toHaveLength(1);
    expect(studio.controlRequests[0].action).toBe("cancel");
    expect(studio.controlReceipts).toHaveLength(1);

    releaseHistoryRead();
    await staleHistoryDelivered;
    expect(staleQueuedHistory).toEqual([
      expect.objectContaining({
        job_id: "job-a",
        attempt_id: "attempt-a",
        execution_status: "queued",
      }),
    ]);
    releaseSceneRead();
    await expect(scenes.getByLabel("Activity", { exact: true })).toHaveValue("refreshed after Cancel");
    await expect(history.locator(".count-pill").first()).toContainText(
      "Cancellation requested; waiting for termination and resource settlement",
    );
  } finally {
    releaseSceneRead();
    releaseHistoryRead();
    releaseOperationLookup();
  }
});

test("applies a held cancel response after an equivalent history refresh", async ({ page }) => {
  let releaseCancel = () => {};
  let markCancelHeld = () => {};
  let releaseRefresh = () => {};
  let markRefreshHeld = () => {};
  let cancelHeld = false;
  let equivalentRefreshSent = false;
  let refreshRendered = false;
  let laterReadsHeld = false;
  const cancelGate = new Promise<void>((resolve) => { releaseCancel = resolve; });
  const cancelReady = new Promise<void>((resolve) => { markCancelHeld = resolve; });
  const refreshGate = new Promise<void>((resolve) => { releaseRefresh = resolve; });
  const refreshReady = new Promise<void>((resolve) => { markRefreshHeld = resolve; });
  const studio = await mockStudio(page, {
    withScene: true,
    fulfillFirstGeneration: true,
    generationStatus: "running",
    alterFirstGenerationReceipt: (receipt) => {
      receipt.attempt_id = "attempt-a";
      receipt.settled = false;
      receipt.can_cancel = true;
    },
    beforeGenerationControlReply: async (action) => {
      if (action === "cancel") { cancelHeld = true; markCancelHeld(); await cancelGate; }
    },
    beforeGenerationHistoryReply: async (_sceneId, receipts) => {
      if (equivalentRefreshSent && !laterReadsHeld) {
        laterReadsHeld = true;
        markRefreshHeld();
        await refreshGate;
      }
      if (cancelHeld && !equivalentRefreshSent && receipts.length === 1) {
        const target = receipts[0];
        receipts.push({ ...target, job_id: "job-b", request_id: "request-b",
          operation_key: "operation-b", attempt_id: "attempt-b", artifact_id: "artifact-b",
          status: "succeeded", execution_status: "succeeded", settled: true,
          can_cancel: false, can_retry: false, can_prioritize: false });
        equivalentRefreshSent = true;
      }
    },
    afterGenerationHistoryReply: async (_sceneId, receipts) => {
      if (equivalentRefreshSent && receipts.length === 2) refreshRendered = true;
    },
    beforeGenerationOperationLookup: async () => {
      if (cancelHeld) await refreshGate;
    },
  });
  try {
    await page.goto("/");
    const scenes = page.getByRole("region", { name: "Scenes" });
    await scenes.getByRole("button", { name: "Generate", exact: true }).click();
    const history = scenes.getByRole("region", { name: "Generation history" });
    await expect(history.locator(".count-pill").first()).toHaveText("running");
    await history.getByTestId("job-cancel-job-a").click();
    await cancelReady;
    await expect(history.locator(".scene-generation-list > li")).toHaveCount(2);
    await refreshReady;
    releaseCancel();
    await expect(history.locator(".count-pill").first()).toHaveText(
      "Cancellation requested; waiting for termination and resource settlement",
    );
  } finally {
    releaseRefresh();
    releaseCancel();
  }
});

test("ignores a held cancel response after history advances to another attempt", async ({ page }) => {
  let releaseCancel = () => {};
  let markCancelHeld = () => {};
  let releaseHistory = () => {};
  let markHistoryHeld = () => {};
  let markAttemptBHistory = () => {};
  let releaseOperationLookups = () => {};
  let markOperationLookupHeld = () => {};
  const cancelGate = new Promise<void>((resolve) => { releaseCancel = resolve; });
  const cancelHeld = new Promise<void>((resolve) => { markCancelHeld = resolve; });
  const historyGate = new Promise<void>((resolve) => { releaseHistory = resolve; });
  const historyHeld = new Promise<void>((resolve) => { markHistoryHeld = resolve; });
  const attemptBHistory = new Promise<void>((resolve) => { markAttemptBHistory = resolve; });
  const operationGate = new Promise<void>((resolve) => { releaseOperationLookups = resolve; });
  const operationLookupHeld = new Promise<void>((resolve) => { markOperationLookupHeld = resolve; });
  let operationReadHeld = false;
  let holdLaterHistory = false;
  let attemptA: Record<string, unknown> | null = null;
  const studio = await mockStudio(page, {
    withScene: true, fulfillFirstGeneration: true, generationStatus: "running",
    alterFirstGenerationReceipt: (receipt) => {
      receipt.attempt_id = "attempt-a"; receipt.attempt_count = 1;
      receipt.settled = false; receipt.can_cancel = true;
      attemptA = structuredClone(receipt);
    },
    beforeGenerationControlReply: async (action) => {
      if (action === "cancel") { markCancelHeld(); await cancelGate; }
    },
    beforeGenerationHistoryReply: async (_sceneId, receipts) => {
      if (holdLaterHistory) { markHistoryHeld(); await historyGate; }
      if (receipts.some((receipt) => receipt.attempt_id === "attempt-b")) markAttemptBHistory();
    },
    beforeGenerationOperationLookup: async () => {
      if (!operationReadHeld) { operationReadHeld = true; markOperationLookupHeld(); }
      await operationGate;
    },
  });
  try {
    await page.clock.install();
    await page.goto("/");
    const scenes = page.getByRole("region", { name: "Scenes" });
    await scenes.getByRole("button", { name: "Generate", exact: true }).click();
    const history = scenes.getByRole("region", { name: "Generation history" });
    await expect(history.locator(".count-pill")).toHaveText("running");
    await operationLookupHeld;
    await history.getByTestId("job-cancel-job-a").click();
    await cancelHeld;
    if (!attemptA) throw new Error("Attempt A receipt was not captured");
    const prior = attemptA;
    const provenance = prior.execution_provenance as Record<string, unknown>;
    const attempts = provenance.attempts as Record<string, unknown>[];
    const attemptB = { ...prior, attempt_id: "attempt-b", attempt_count: 2,
      status: "running", execution_status: "running", can_cancel: true,
      execution_provenance: { ...provenance, attempts: [
        ...attempts, { attempt_id: "attempt-b", attempt_number: 2, status: "running" },
      ] } };
    studio.setDurableReceipt(attemptB, true);
    await page.clock.runFor(1_001);
    await attemptBHistory;
    await expect(history.locator(".count-pill")).toHaveText("running");
    await history.getByText("Execution provenance", { exact: true }).click();
    await expect(history.getByText("Attempt 2 · running", { exact: true })).toBeVisible();
    holdLaterHistory = true;
    await page.clock.runFor(1_001);
    await historyHeld;
    releaseCancel();
    await expect(history.getByTestId("job-cancel-job-a")).toBeEnabled();
    await expect(history.getByText("Attempt 2 · running", { exact: true })).toBeVisible();
    await expect(history.getByText("Cancellation requested; waiting for termination and resource settlement", { exact: true })).toHaveCount(0);
  } finally {
    releaseCancel();
    releaseHistory();
    releaseOperationLookups();
  }
});

test("clears a displayed control error after history advances to another attempt", async ({ page }) => {
  let markAttemptBHistory = () => {};
  let releaseOperationLookups = () => {};
  let markOperationLookupHeld = () => {};
  const attemptBHistory = new Promise<void>((resolve) => { markAttemptBHistory = resolve; });
  const operationGate = new Promise<void>((resolve) => { releaseOperationLookups = resolve; });
  const operationLookupHeld = new Promise<void>((resolve) => { markOperationLookupHeld = resolve; });
  let operationReadHeld = false;
  let attemptA: Record<string, unknown> | null = null;
  const studio = await mockStudio(page, {
    withScene: true, fulfillFirstGeneration: true, generationStatus: "running",
    alterFirstGenerationReceipt: (receipt) => {
      receipt.attempt_id = "attempt-a"; receipt.attempt_count = 1;
      receipt.settled = false; receipt.can_cancel = true;
      attemptA = structuredClone(receipt);
    },
    beforeGenerationHistoryReply: async (_sceneId, receipts) => {
      if (receipts.some((receipt) => receipt.attempt_id === "attempt-b")) markAttemptBHistory();
    },
    beforeGenerationOperationLookup: async () => {
      if (!operationReadHeld) { operationReadHeld = true; markOperationLookupHeld(); }
      await operationGate;
    },
  });
  await page.route("**/api/projects/project-a/generation-jobs/job-a/cancel", async (route) => {
    await route.fulfill({ status: 409, json: { detail: "Attempt A changed before cancellation." } });
  });
  try {
    await page.clock.install();
    await page.goto("/");
    const scenes = page.getByRole("region", { name: "Scenes" });
    await scenes.getByRole("button", { name: "Generate", exact: true }).click();
    const history = scenes.getByRole("region", { name: "Generation history" });
    await expect(history.locator(".count-pill")).toHaveText("running");
    await operationLookupHeld;
    await history.getByTestId("job-cancel-job-a").click();
    await expect(history.getByText("Attempt A changed before cancellation.", { exact: true })).toBeVisible();
    if (!attemptA) throw new Error("Attempt A receipt was not captured");
    const prior = attemptA;
    const attemptB = {
      ...prior,
      attempt_id: "attempt-b", attempt_count: 2,
      status: "running", execution_status: "running", settled: false,
      can_cancel: true,
      execution_provenance: {
        attempts: [
          { attempt_id: "attempt-a", attempt_number: 1, status: "failed" },
          { attempt_id: "attempt-b", attempt_number: 2, status: "running" },
        ],
      },
    };
    studio.setDurableReceipt(attemptB, true);
    await page.clock.runFor(1_001);
    await attemptBHistory;
    await history.getByText("Execution provenance", { exact: true }).click();
    await expect(history.getByText("Attempt 2 · running", { exact: true })).toBeVisible();
    await expect(history.getByText("Attempt A changed before cancellation.", { exact: true })).toHaveCount(0);
  } finally {
    releaseOperationLookups();
  }
});

test("does not show a stale control error after history advances to another attempt", async ({ page }) => {
  let releaseControl = () => {};
  let markControlStarted = () => {};
  const controlGate = new Promise<void>((resolve) => { releaseControl = resolve; });
  const controlStarted = new Promise<void>((resolve) => { markControlStarted = resolve; });
  let controlBody: Record<string, unknown> | null = null;
  let attemptA: Record<string, unknown> | null = null;
  const studio = await mockStudio(page, {
    withScene: true, fulfillFirstGeneration: true, generationStatus: "running",
    alterFirstGenerationReceipt: (receipt) => {
      receipt.attempt_id = "attempt-a"; receipt.attempt_count = 1;
      receipt.settled = false; receipt.can_cancel = true;
      attemptA = structuredClone(receipt);
    },
  });
  await page.route("**/api/projects/project-a/generation-jobs/job-a/cancel", async (route) => {
    controlBody = route.request().postDataJSON() as Record<string, unknown>;
    markControlStarted();
    await controlGate;
    await route.fulfill({ status: 409, json: { detail: "Attempt A changed before cancellation." } });
  });
  try {
    await page.goto("/");
    const scenes = page.getByRole("region", { name: "Scenes" });
    await scenes.getByRole("button", { name: "Generate", exact: true }).click();
    const history = scenes.getByRole("region", { name: "Generation history" });
    await expect(history.locator(".count-pill")).toHaveText("running");
    await history.getByTestId("job-cancel-job-a").click();
    await controlStarted;
    if (!attemptA) throw new Error("Attempt A receipt was not captured");
    const prior = attemptA;
    const attemptB = {
      ...prior,
      attempt_id: "attempt-b", attempt_count: 2,
      status: "running", execution_status: "running", settled: false,
      can_cancel: true,
      execution_provenance: {
        attempts: [
          { attempt_id: "attempt-a", attempt_number: 1, status: "failed" },
          { attempt_id: "attempt-b", attempt_number: 2, status: "running" },
        ],
      },
    };
    studio.setDurableReceipt(attemptB, true);
    await history.getByText("Execution provenance", { exact: true }).click();
    await expect(history.getByText("Attempt 2 · running", { exact: true })).toBeVisible();
    releaseControl();
    await expect(history.getByTestId("job-cancel-job-a")).toBeEnabled();
    await expect(history.getByText("Attempt 2 · running", { exact: true })).toBeVisible();
    await expect(history.getByText("Attempt A changed before cancellation.", { exact: true })).toHaveCount(0);
    expect(controlBody?.attempt_id).toBe("attempt-a");
  } finally { releaseControl(); }
});

test("an explicit retry with a new attempt replaces the prior terminal attempt", async ({ page }) => {
  let holdBackground = false;
  let releaseBackground = () => {};
  let markBackgroundHeld = () => {};
  const backgroundGate = new Promise<void>((resolve) => { releaseBackground = resolve; });
  const backgroundHeld = new Promise<void>((resolve) => { markBackgroundHeld = resolve; });
  const studio = await mockStudio(page, {
    withScene: true,
    fulfillFirstGeneration: true,
    generationStatus: "failed",
    alterFirstGenerationReceipt: (receipt) => {
      receipt.attempt_id = "attempt-a";
      receipt.settled = true;
      receipt.retry_eligible = true;
      receipt.can_retry = true;
    },
    beforeGenerationOperationLookup: async () => {
      if (holdBackground) { markBackgroundHeld(); await backgroundGate; }
    },
    beforeGenerationHistoryReply: async () => {
      if (holdBackground) { markBackgroundHeld(); await backgroundGate; }
    },
  });
  await page.goto("/");
  const scenes = page.getByRole("region", { name: "Scenes" });
  await scenes.getByRole("button", { name: "Generate", exact: true }).click();
  const history = scenes.getByRole("region", { name: "Generation history" });
  await expect(history.locator(".count-pill")).toHaveText("failed");
  try {
    holdBackground = true;
    await history.getByTestId("job-retry-job-a").click();
    await expect(history.locator(".count-pill")).toHaveText("queued");
    await backgroundHeld;
  expect(studio.controlRequests).toHaveLength(1);
  expect(studio.controlRequests[0].action).toBe("retry");
  expect(JSON.parse(studio.controlRequests[0].body).attempt_id).toBe("attempt-a");
  expect(studio.controlReceipts[0].attempt_id).toBe("attempt-a");
  expect(studio.controlReceipts[0].attempt_count).toBe(1);
    holdBackground = false;
    releaseBackground();
  const runningAttempt = {
    ...(studio.controlReceipts[0]), attempt_id: "attempt-b", attempt_count: 2,
    execution_status: "running", status: "running", settled: false,
    execution_provenance: {
      ...(studio.controlReceipts[0].execution_provenance as Record<string, unknown>),
      attempts: [{ attempt_id: "attempt-a", attempt_number: 1, status: "failed" },
        { attempt_id: "attempt-b", attempt_number: 2, status: "running" }],
    },
  };
  studio.setDurableReceipt(runningAttempt, true);
  await expect(history.locator(".count-pill")).toHaveText("running");
  await history.getByText("Execution provenance", { exact: true }).click();
  const attemptHistory = history.locator(".scene-generation-list > li section");
  await expect(attemptHistory).toHaveCount(2);
  await expect(history.getByText("Attempt 1 · failed", { exact: true })).toBeVisible();
  await expect(history.getByText("Attempt 2 · running", { exact: true })).toBeVisible();
  expect(studio.requests).toHaveLength(1);
  } finally {
    releaseBackground();
  }
});

test("a delayed admission response reconciles a newer priority receipt", async ({ page }) => {
  let releasePostResponse = () => {};
  let markPostResponseHeld = () => {};
  let releaseOperationLookup = () => {};
  let markPostReconciliationLookupHeld = () => {};
  let releaseHistoryReply = () => {};
  let markHistoryReplyHeld = () => {};
  let holdOperationLookups = false;
  let holdHistoryReplies = false;
  let postResponseObserved = false;
  const postResponseGate = new Promise<void>((resolve) => { releasePostResponse = resolve; });
  const postResponseHeld = new Promise<void>((resolve) => { markPostResponseHeld = resolve; });
  const operationLookupGate = new Promise<void>((resolve) => { releaseOperationLookup = resolve; });
  const postReconciliationLookupHeld = new Promise<void>((resolve) => {
    markPostReconciliationLookupHeld = resolve;
  });
  const historyReplyGate = new Promise<void>((resolve) => { releaseHistoryReply = resolve; });
  const historyReplyHeld = new Promise<void>((resolve) => { markHistoryReplyHeld = resolve; });
  let operationKey = "";
  const studio = await mockStudio(page, {
    withScene: true,
    fulfillFirstGeneration: true,
    generationStatus: "queued",
    snapshotGenerationOperationBeforeWait: true,
    alterFirstGenerationReceipt: (receipt) => {
      receipt.attempt_id = "attempt-a";
      receipt.attempt_count = 1;
      receipt.max_attempts = 2;
      receipt.status = "queued";
      receipt.execution_status = "queued";
      receipt.settled = false;
      receipt.can_cancel = true;
      receipt.can_prioritize = true;
      receipt.priority = "normal";
      receipt.artifact_id = null;
    },
    beforeFirstGenerationResponse: async () => {
      markPostResponseHeld();
      await postResponseGate;
    },
    beforeGenerationOperationLookup: async (_lookup, key) => {
      if (!holdOperationLookups || key !== operationKey) return;
      if (postResponseObserved) markPostReconciliationLookupHeld();
      await operationLookupGate;
    },
    beforeGenerationHistoryReply: async () => {
      if (!holdHistoryReplies) return;
      markHistoryReplyHeld();
      await historyReplyGate;
    },
  });
  try {
    await page.clock.install({ time: new Date("2026-02-02T00:00:00Z") });
    await page.goto("/");
    const scenes = page.getByRole("region", { name: "Scenes" });
    const history = scenes.getByRole("region", { name: "Generation history" });
    await scenes.getByRole("button", { name: "Generate", exact: true }).click();
    await postResponseHeld;
    operationKey = studio.requests[0].key;
    await page.clock.runFor(1_001);
    await expect(history.getByText("Priority: normal · Attempts: 1/2", { exact: true })).toBeVisible();

    holdOperationLookups = true;
    holdHistoryReplies = true;
    await history.getByTestId("job-priority-job-a").click();
    await expect(history.getByText("Priority: elevated · Attempts: 1/2", { exact: true })).toBeVisible();
    expect(studio.controlRequests).toHaveLength(1);
    expect(studio.controlRequests[0].action).toBe("priority");

    const postResponse = page.waitForResponse((response) =>
      response.request().method() === "POST" &&
      new URL(response.url()).pathname ===
        `/api/projects/${project.project_id}/scenes/scene-a/generations`,
    );
    const observedPostResponse = postResponse.then((response) => {
      postResponseObserved = true;
      return response;
    });
    releasePostResponse();
    expect((await observedPostResponse).status()).toBe(200);
    await postReconciliationLookupHeld;
    await expect(history.getByText("Priority: elevated · Attempts: 1/2", { exact: true })).toBeVisible();
    expect(studio.requests).toHaveLength(1);
  } finally {
    releasePostResponse();
    releaseOperationLookup();
    releaseHistoryReply();
  }
});

for (const rejection of [
  { status: 409, name: "conflict" },
  { status: 422, name: "validation" },
]) {
  test(`saves a first ${rejection.name} rejection before a receipt lookup failure`, async ({ page }) => {
    const studio = await mockStudio(page, {
      withScene: true,
      rejectFirstGenerationStatus: rejection.status,
      failGenerationOperationLookup: (lookup) => lookup === 1,
    });
    await page.goto("/");
    const scenes = page.getByRole("region", { name: "Scenes" });
    await scenes.getByLabel(/Exact prompt override/).fill("known rejected submission");
    const failedLookup = page.waitForResponse((response) =>
      response.request().method() === "GET" &&
      new URL(response.url()).pathname.includes("/generation-operations/") &&
      response.status() === 503);
    await scenes.getByRole("button", { name: "Generate", exact: true }).click();
    expect((await failedLookup).status()).toBe(503);
    await expect(scenes.getByRole("button", { name: "Check receipt" })).toBeVisible();
    expect(studio.requests).toHaveLength(1);
    const original = studio.requests[0];
    const markerKey = `media-generation.scene-generation-operation.${project.project_id}.${original.key}`;
    const marker = await page.evaluate((key) => JSON.parse(localStorage.getItem(key) ?? "null"), markerKey);
    expect(marker.admission_uncertain).toBe(false);
    if (rejection.status === 422) expect(marker.admission_rejection_status).toBe(422);
    else expect(marker.admission_rejection_status).toBeUndefined();
    expect(JSON.stringify(marker)).not.toContain("known rejected submission");
    expect(await page.evaluate((key) => JSON.parse(sessionStorage.getItem(key) ?? "null").body,
      `media-generation.scene-generation-payload.${project.project_id}.${original.key}`,
    )).toBe(original.body);

    const currentLookup = page.waitForResponse((response) =>
      response.request().method() === "GET" &&
      new URL(response.url()).pathname.includes("/generation-operations/") &&
      response.status() === 200);
    await page.reload();
    expect(await (await currentLookup).json()).toEqual({ status: "absent" });
    expect(studio.operationLookups).toBe(2);
    expect(studio.requests).toHaveLength(1);
    const restoredScenes = page.getByRole("region", { name: "Scenes" });
    if (rejection.status === 409) {
      await expect(restoredScenes.getByRole("button", { name: "Replay exact request" })).toBeVisible();
      expect(studio.requests).toHaveLength(1);
    } else {
      await expect(restoredScenes.getByRole("alert")).toHaveText(
        "The generation request was rejected before admission.",
      );
      await expect(restoredScenes.getByRole("button", { name: "Generate", exact: true })).toBeEnabled();
      await expect(restoredScenes.getByRole("button", { name: "Replay exact request" })).toHaveCount(0);
      expect(await page.evaluate(() => Object.keys(localStorage).filter((key) =>
        key.includes("scene-generation-operation"),
      ))).toHaveLength(0);
      expect(await page.evaluate(() => Object.keys(sessionStorage).filter((key) =>
        key.includes("scene-generation-payload"),
      ))).toHaveLength(0);
    }
  });
}

test("keeps prior unknown admission uncertain after an exact replay is rejected", async ({ page }) => {
  const operationKey = "unknown-replay-rejected";
  const studio = await mockStudio(page, {
    withScene: true,
    rejectFirstGenerationStatus: 409,
    failGenerationOperationLookup: (lookup) => lookup === 2,
  });
  await seedOperation(
    page,
    "scene-a",
    "scene-rev-1",
    operationKey,
    "unknown retry",
    "2026-01-06T00:00:00Z",
    { omitAdmissionUncertain: true },
  );
  await page.goto("/");
  const scenes = page.getByRole("region", { name: "Scenes" });
  await expect(scenes.getByRole("button", { name: "Replay exact request" })).toBeVisible();

  const failedLookup = page.waitForResponse((response) =>
    response.request().method() === "GET" &&
    new URL(response.url()).pathname.includes("/generation-operations/") &&
    response.status() === 503);
  await scenes.getByRole("button", { name: "Replay exact request" }).click();
  expect((await failedLookup).status()).toBe(503);
  expect(studio.requests).toHaveLength(1);
  const firstRequest = studio.requests[0];
  expect(firstRequest.key).toBe(operationKey);
  const markerKey = `media-generation.scene-generation-operation.${project.project_id}.${operationKey}`;
  const marker = await page.evaluate((key) => JSON.parse(localStorage.getItem(key) ?? "null"), markerKey);
  expect(marker.admission_uncertain).toBe(true);
  expect(marker.admission_rejection_status).toBeUndefined();
  expect(await page.evaluate((key) => JSON.parse(sessionStorage.getItem(key) ?? "null").body,
    `media-generation.scene-generation-payload.${project.project_id}.${operationKey}`,
  )).toBe(firstRequest.body);
  await expect(scenes.getByRole("button", { name: "Check receipt" })).toBeVisible();
  await expect(scenes.getByRole("button", { name: "Replay exact request" })).toHaveCount(0);

  const currentLookup = page.waitForResponse((response) =>
    response.request().method() === "GET" &&
    new URL(response.url()).pathname.includes("/generation-operations/") &&
    response.status() === 200);
  await scenes.getByRole("button", { name: "Check receipt" }).click();
  expect(await (await currentLookup).json()).toEqual({ status: "absent" });
  await expect(scenes.getByRole("button", { name: "Replay exact request" })).toBeVisible();
  expect(studio.requests).toHaveLength(1);
  const stillUnknown = await page.evaluate((key) => JSON.parse(localStorage.getItem(key) ?? "null"), markerKey);
  expect(stillUnknown.admission_uncertain).toBe(true);
  expect(stillUnknown.admission_rejection_status).toBeUndefined();

  await scenes.getByRole("button", { name: "Replay exact request" }).click();
  await expect(scenes.getByRole("region", { name: "Generation history" }))
    .toContainText("Job job-a: succeeded");
  expect(studio.requests).toHaveLength(2);
  expect(studio.requests[1]).toEqual(firstRequest);
});

test("accepts a durable receipt found after a fresh 422 response", async ({ page }) => {
  let markReceiptLookup = () => {};
  const receiptLookupStarted = new Promise<void>((resolve) => { markReceiptLookup = resolve; });
  let studio: MockStudio;
  studio = await mockStudio(page, {
    withScene: true,
    rejectFirstGenerationStatus: 422,
    matchOperationLookupKey: true,
    generationStatus: "running",
    beforeGenerationOperationLookup: async (lookup) => {
      if (lookup !== 1) return;
      const submitted = studio.requests[0];
      studio.setDurableReceipt(makeReceipt(
        JSON.parse(submitted.body) as Record<string, unknown>,
        "scene-a",
        submitted.key,
        "running",
      ));
      markReceiptLookup();
    },
  });
  await page.goto("/");
  const scenes = page.getByRole("region", { name: "Scenes" });
  const history = scenes.getByRole("region", { name: "Generation history" });
  await scenes.getByLabel(/Exact prompt override/).fill("durable winner after rejection");
  await scenes.getByRole("button", { name: "Generate", exact: true }).click();
  await receiptLookupStarted;
  await expect(history).toContainText("Job job-a: running");
  await expect(scenes.getByRole("button", { name: "Replay exact request" })).toHaveCount(0);
  expect(studio.requests).toHaveLength(1);
  const marker = await page.evaluate((key) => JSON.parse(localStorage.getItem(key) ?? "null"),
    `media-generation.scene-generation-operation.${project.project_id}.${studio.requests[0].key}`,
  );
  expect(marker).toMatchObject({ durable_admission: true, admission_uncertain: false });
  expect(marker.admission_rejection_status).toBeUndefined();
});

test("a stale accepted submission response keeps its durable marker when receipt lookup fails", async ({ page }) => {
  let releasePostResponse = () => {};
  let markPostResponseHeld = () => {};
  let markReceiptLookup = () => {};
  const postResponseGate = new Promise<void>((resolve) => { releasePostResponse = resolve; });
  const postResponseHeld = new Promise<void>((resolve) => { markPostResponseHeld = resolve; });
  const receiptLookupStarted = new Promise<void>((resolve) => { markReceiptLookup = resolve; });
  const studio = await mockStudio(page, {
    withScene: true,
    fulfillFirstGeneration: true,
    generationStatus: "running",
    beforeFirstGenerationResponse: async () => {
      markPostResponseHeld();
      await postResponseGate;
    },
    beforeGenerationOperationLookup: async (lookup) => {
      if (lookup === 1) markReceiptLookup();
    },
    failGenerationOperationLookup: (lookup) => lookup === 1,
  });
  try {
    await page.clock.install({ time: new Date("2026-02-04T00:00:00Z") });
    const initialHistory = page.waitForResponse((response) =>
      response.request().method() === "GET" &&
      new URL(response.url()).pathname.endsWith("/generations"));
    await page.goto("/");
    await initialHistory;
    const scenes = page.getByRole("region", { name: "Scenes" });
    const history = scenes.getByRole("region", { name: "Generation history" });
    await scenes.getByLabel(/Exact prompt override/).fill("durable admission despite stale response");
    await scenes.getByRole("button", { name: "Generate", exact: true }).click();
    await postResponseHeld;
    await page.clock.runFor(1_001);
    await expect(history).toContainText("Job job-a: running");

    releasePostResponse();
    await receiptLookupStarted;
    await expect(scenes.getByText(/admission response is stale/i)).toBeVisible();
    expect(studio.requests).toHaveLength(1);
    const marker = await page.evaluate((key) => JSON.parse(localStorage.getItem(key) ?? "null"),
      `media-generation.scene-generation-operation.${project.project_id}.${studio.requests[0].key}`,
    );
    expect(marker).toMatchObject({
      durable_admission: true,
      admission_uncertain: false,
      request_id: "request-a",
      job_id: "job-a",
    });
    expect(marker.admission_rejection_status).toBeUndefined();
    await expect(scenes.getByRole("button", { name: "Replay exact request" })).toHaveCount(0);
  } finally {
    releasePostResponse();
  }
});

test("a confirmed stale admission stays blocked when saving its marker fails", async ({ page }) => {
  let releasePostResponse = () => {};
  let markPostResponseHeld = () => {};
  let markReceiptLookup = () => {};
  const postResponseGate = new Promise<void>((resolve) => { releasePostResponse = resolve; });
  const postResponseHeld = new Promise<void>((resolve) => { markPostResponseHeld = resolve; });
  const receiptLookupStarted = new Promise<void>((resolve) => { markReceiptLookup = resolve; });
  let studio: MockStudio;
  studio = await mockStudio(page, {
    withScene: true,
    fulfillFirstGeneration: true,
    generationStatus: "running",
    beforeFirstGenerationResponse: async () => {
      markPostResponseHeld();
      await postResponseGate;
    },
    beforeGenerationOperationLookup: async (lookup) => {
      if (lookup === 1) markReceiptLookup();
      if (lookup >= 2) studio.setDurableReceipt(null);
    },
    failGenerationOperationLookup: (lookup) => lookup === 1,
  });
  try {
    await page.clock.install({ time: new Date("2026-02-05T00:00:00Z") });
    const initialHistory = page.waitForResponse((response) =>
      response.request().method() === "GET" &&
      new URL(response.url()).pathname.endsWith("/generations"));
    await page.goto("/");
    await initialHistory;
    const scenes = page.getByRole("region", { name: "Scenes" });
    const history = scenes.getByRole("region", { name: "Generation history" });
    await scenes.getByLabel(/Exact prompt override/).fill("accepted durable marker write failure");
    await scenes.getByRole("button", { name: "Generate", exact: true }).click();
    await postResponseHeld;
    await page.evaluate(() => {
      const originalSetItem = Storage.prototype.setItem;
      Storage.prototype.setItem = function (key, value) {
        if (key.startsWith("media-generation.scene-generation-operation.") &&
            JSON.parse(value).durable_admission === true) {
          throw new DOMException("controlled storage write failure", "QuotaExceededError");
        }
        originalSetItem.call(this, key, value);
      };
    });
    await page.clock.runFor(1_001);
    await expect(history).toContainText("Job job-a: running");

    releasePostResponse();
    await receiptLookupStarted;
    await expect(scenes.getByText(/admission response is stale/i)).toBeVisible();
    expect(studio.requests).toHaveLength(1);
    const markerKey = `media-generation.scene-generation-operation.${project.project_id}.${studio.requests[0].key}`;
    const storedMarker = await page.evaluate((key) => JSON.parse(localStorage.getItem(key) ?? "null"), markerKey);
    expect(storedMarker.durable_admission).not.toBe(true);
    expect(storedMarker.admission_uncertain).toBe(true);
    const payloadKey = `media-generation.scene-generation-payload.${project.project_id}.${studio.requests[0].key}`;
    expect(await page.evaluate((key) => sessionStorage.getItem(key), payloadKey)).toBeNull();

    const currentLookup = page.waitForResponse((response) =>
      response.request().method() === "GET" &&
      new URL(response.url()).pathname.includes("/generation-operations/") &&
      response.status() === 200);
    await scenes.getByRole("button", { name: "Check receipt" }).click();
    expect(await (await currentLookup).json()).toEqual({ status: "absent" });
    await expect(scenes.getByRole("alert")).toHaveText(
      "Admission was confirmed, but no current receipt is visible. Keep the marker and check again.",
    );
    await expect(scenes.getByRole("button", { name: "Replay exact request" })).toHaveCount(0);
    expect(studio.requests).toHaveLength(1);

    const lookupsBeforeReload = studio.operationLookups;
    const reloadLookup = page.waitForResponse((response) =>
      response.request().method() === "GET" &&
      new URL(response.url()).pathname.includes("/generation-operations/") &&
      response.status() === 200);
    await page.reload();
    expect(await (await reloadLookup).json()).toEqual({ status: "absent" });
    expect(studio.operationLookups).toBeGreaterThan(lookupsBeforeReload);
    const reloadedScenes = page.getByRole("region", { name: "Scenes" });
    await expect(reloadedScenes.getByRole("alert")).toHaveText(
      "The request may have reached the server, but no current receipt is visible. Keep the marker and check again.",
    );
    await expect(reloadedScenes.getByRole("button", { name: "Replay exact request" })).toHaveCount(0);
    expect(studio.requests).toHaveLength(1);
    expect(await page.evaluate((key) => sessionStorage.getItem(key), payloadKey)).toBeNull();
  } finally {
    releasePostResponse();
  }
});

for (const scenario of [
  { name: "marker-only payload fallback succeeds", failTombstoneWrite: false },
  { name: "browser storage rejects both payload cleanup writes", failTombstoneWrite: true },
] as const) {
test(`a confirmed admission stays blocked when ${scenario.name}`, async ({ page }) => {
  const studio = await mockStudio(page, {
    withScene: true,
    fulfillFirstGeneration: true,
    generationStatus: "running",
  });
  await page.goto("/");
  const scenes = page.getByRole("region", { name: "Scenes" });
  const payloadRemovalFailureInstalled = await page.evaluate(({ failTombstoneWrite }) => {
    type StorageProbeWindow = Window & {
      payloadRemovalAttempts?: number;
      payloadTombstoneWrites?: number;
    };
    const storageProbe = window as StorageProbeWindow;
    storageProbe.payloadRemovalAttempts = 0;
    storageProbe.payloadTombstoneWrites = 0;
    const originalSetItem = Storage.prototype.setItem;
    const originalRemoveItem = Storage.prototype.removeItem;
    Storage.prototype.setItem = function (key, value) {
      if (key.startsWith("media-generation.scene-generation-payload.")) {
        const stored = JSON.parse(value);
        if (typeof stored.body !== "string") {
          storageProbe.payloadTombstoneWrites! += 1;
          if (failTombstoneWrite) {
            throw new DOMException("controlled marker-only write failure", "QuotaExceededError");
          }
        }
      }
      if (key.startsWith("media-generation.scene-generation-operation.") &&
          JSON.parse(value).durable_admission === true) {
        throw new DOMException("controlled storage write failure", "QuotaExceededError");
      }
      originalSetItem.call(this, key, value);
    };
    Storage.prototype.removeItem = function (key) {
      if (key.startsWith("media-generation.scene-generation-payload.")) {
        storageProbe.payloadRemovalAttempts! += 1;
        throw new DOMException("controlled payload removal failure", "SecurityError");
      }
      originalRemoveItem.call(this, key);
    };
    const probeKey = "media-generation.scene-generation-payload.removal-probe";
    originalSetItem.call(window.sessionStorage, probeKey, "probe");
    let removalWasBlocked = false;
    try {
      window.sessionStorage.removeItem(probeKey);
    } catch {
      removalWasBlocked = true;
    }
    originalRemoveItem.call(window.sessionStorage, probeKey);
    storageProbe.payloadRemovalAttempts = 0;
    storageProbe.payloadTombstoneWrites = 0;
    return removalWasBlocked;
  }, { failTombstoneWrite: scenario.failTombstoneWrite });
  expect(payloadRemovalFailureInstalled).toBe(true);
  await scenes.getByLabel(/Exact prompt override/).fill("accepted admission marker write failure");
  await scenes.getByRole("button", { name: "Generate", exact: true }).click();

  expect(studio.requests).toHaveLength(1);
  await expect(scenes.getByRole("alert")).toHaveText(
    scenario.failTombstoneWrite
      ? "The server accepted this generation, but browser storage could not save or clear its recovery data. Check generation history before retrying."
      : "The receipt is valid, but its identity could not be saved in the recovery marker. Keep the operation marker and resolve browser storage before continuing.",
  );
  const operationKey = studio.requests[0].key;
  const markerKey = `media-generation.scene-generation-operation.${project.project_id}.${operationKey}`;
  const storedMarker = await page.evaluate((key) => JSON.parse(localStorage.getItem(key) ?? "null"), markerKey);
  if (scenario.failTombstoneWrite) {
    expect(storedMarker).toBeNull();
  } else {
    expect(storedMarker).toMatchObject({ admission_uncertain: true });
    expect(storedMarker.durable_admission).not.toBe(true);
  }
  const payloadKey = `media-generation.scene-generation-payload.${project.project_id}.${operationKey}`;
  const storedPayload = await page.evaluate((key) => {
    const raw = sessionStorage.getItem(key);
    return raw === null ? null : JSON.parse(raw);
  }, payloadKey);
  expect(storedPayload).toMatchObject({
    project_id: project.project_id,
    operation_key: operationKey,
  });
  expect(await page.evaluate(() => {
    const probe = window as Window & {
      payloadRemovalAttempts?: number;
      payloadTombstoneWrites?: number;
    };
    return [probe.payloadRemovalAttempts, probe.payloadTombstoneWrites];
  })).toEqual([1, 1]);
  if (scenario.failTombstoneWrite) {
    expect(storedPayload.body).toContain("accepted admission marker write failure");
    await page.evaluate(({ projectId, operationKey }) => {
      localStorage.setItem(
        `media-generation.scene-generation-operation.${projectId}.${operationKey}`,
        JSON.stringify({
          project_id: projectId,
          scene_id: "scene-a",
          scene_revision_id: "scene-rev-1",
          operation_key: operationKey,
          created_at: "2026-01-05T00:00:00Z",
          admission_uncertain: false,
          preview_digest: "a".repeat(64),
          owner_tab_id: "inactive-tab-after-admission-failure",
        }),
      );
    }, { projectId: project.project_id, operationKey: "another-eligible-operation" });
  } else {
    expect(storedPayload.body).toBeUndefined();
    expect(JSON.stringify(storedPayload)).not.toContain("accepted admission marker write failure");
  }

  studio.setDurableReceipt(null);
  const reloadLookup = scenario.failTombstoneWrite ? null : page.waitForResponse((response) =>
    response.request().method() === "GET" &&
    new URL(response.url()).pathname.includes("/generation-operations/") &&
    response.status() === 200);
  await page.reload();
  const reloadedScenes = page.getByRole("region", { name: "Scenes" });
  expect(studio.requests).toHaveLength(1);
  if (reloadLookup !== null) {
    expect(await (await reloadLookup).json()).toEqual({ status: "absent" });
    await expect(reloadedScenes.getByRole("alert")).toHaveText(
      "The request may have reached the server, but no current receipt is visible. Keep the marker and check again.",
    );
    await expect(reloadedScenes.getByRole("button", { name: "Replay exact request" })).toHaveCount(0);
    const payloadAfterReload = await page.evaluate((key) => {
      const raw = sessionStorage.getItem(key);
      return raw === null ? null : JSON.parse(raw);
    }, payloadKey);
    expect(payloadAfterReload?.body).toBeUndefined();
  } else {
    await expect(reloadedScenes.getByRole("region", { name: "Generation recovery" })).toBeVisible();
    await expect(reloadedScenes.getByRole("button", { name: "Reconcile missing payload" })).toBeVisible();
    await expect(reloadedScenes.getByRole("button", { name: "Replay exact request" })).toHaveCount(0);
    expect(studio.operationLookupKeys).toEqual(["another-eligible-operation"]);
  }
});
}

test("a definite rejection clears its marker after fresh absence", async ({ page }) => {
  let releaseFirstLookup = () => {};
  let markFirstLookupHeld = () => {};
  let markFreshLookupStarted = () => {};
  let markExternalHistoryReturned = () => {};
  const firstLookupGate = new Promise<void>((resolve) => { releaseFirstLookup = resolve; });
  const firstLookupHeld = new Promise<void>((resolve) => { markFirstLookupHeld = resolve; });
  const freshLookupStarted = new Promise<void>((resolve) => { markFreshLookupStarted = resolve; });
  const externalHistoryReturned = new Promise<void>((resolve) => { markExternalHistoryReturned = resolve; });
  const otherOperationKey = "another-tab-operation";
  let rejectedKey = "";
  const studio = await mockStudio(page, {
    withScene: true,
    rejectFirstGenerationStatus: 422,
    snapshotGenerationOperationBeforeWait: true,
    matchOperationLookupKey: true,
    beforeGenerationOperationLookup: async (lookup, key) => {
      if (lookup === 1) {
        rejectedKey = key;
        markFirstLookupHeld();
        await firstLookupGate;
      } else if (key === rejectedKey && lookup === 2) {
        markFreshLookupStarted();
      }
    },
    afterGenerationHistoryReply: async (_sceneId, entries) => {
      if (entries.some((entry) => entry.operation_key === otherOperationKey)) {
        markExternalHistoryReturned();
      }
    },
  });
  try {
    await page.clock.install({ time: new Date("2026-02-03T00:00:00Z") });
    await page.goto("/");
    const scenes = page.getByRole("region", { name: "Scenes" });
    const history = scenes.getByRole("region", { name: "Generation history" });
    await scenes.getByRole("button", { name: "Generate", exact: true }).click();
    await firstLookupHeld;
    expect(studio.requests[0].key).toBe(rejectedKey);
    const externalReceipt = makeReceipt(
      JSON.parse(studio.requests[0].body) as Record<string, unknown>,
      "scene-a",
      otherOperationKey,
      "running",
    );
    externalReceipt.job_id = "job-external";
    externalReceipt.control_reason = "External operation advanced history";
    studio.setDurableReceipt(externalReceipt, true);
    await page.clock.runFor(1_001);
    await externalHistoryReturned;
    await expect(history.getByText(/External operation advanced history/)).toBeVisible();

    releaseFirstLookup();
    await freshLookupStarted;
    await expect(scenes.getByRole("alert")).toHaveText("The generation request was rejected before admission.");
    await expect(scenes.getByRole("button", { name: "Generate", exact: true })).toBeEnabled();
    expect(studio.operationLookupKeys.filter((key) => key === rejectedKey)).toHaveLength(2);
    expect(studio.requests).toHaveLength(1);
  } finally {
    releaseFirstLookup();
  }
});

test("a held operation lookup cannot undo an accepted priority update", async ({ page }) => {
  let releaseOperationLookup = () => {};
  let markOperationLookupHeld = () => {};
  let releaseLaterOperationLookup = () => {};
  let markLaterOperationLookupHeld = () => {};
  let releaseHistoryReply = () => {};
  let markHistoryReplyHeld = () => {};
  let holdLaterOperationLookups = false;
  let holdHistoryReplies = false;
  const operationLookupGate = new Promise<void>((resolve) => { releaseOperationLookup = resolve; });
  const operationLookupHeld = new Promise<void>((resolve) => { markOperationLookupHeld = resolve; });
  const laterOperationLookupGate = new Promise<void>((resolve) => { releaseLaterOperationLookup = resolve; });
  const laterOperationLookupHeld = new Promise<void>((resolve) => { markLaterOperationLookupHeld = resolve; });
  const historyReplyGate = new Promise<void>((resolve) => { releaseHistoryReply = resolve; });
  const historyReplyHeld = new Promise<void>((resolve) => { markHistoryReplyHeld = resolve; });
  const operationKey = "priority-epoch-operation";
  const studio = await mockStudio(page, {
    withScene: true,
    snapshotGenerationOperationBeforeWait: true,
    beforeGenerationOperationLookup: async (lookup, key) => {
      if (lookup === 2 && key === operationKey) {
        markOperationLookupHeld();
        await operationLookupGate;
      } else if (lookup >= 3 && key === operationKey && holdLaterOperationLookups) {
        markLaterOperationLookupHeld();
        await laterOperationLookupGate;
      }
    },
    beforeGenerationHistoryReply: async () => {
      if (!holdHistoryReplies) return;
      markHistoryReplyHeld();
      await historyReplyGate;
    },
  });
  const queuedReceipt = makeReceipt({
    scene_revision_id: "scene-rev-1",
    preview_digest: "a".repeat(64),
    prompt_override: "priority freshness",
    seed: null,
    width: 64,
    height: 64,
  }, "scene-a", operationKey, "queued");
  Object.assign(queuedReceipt, {
    status: "queued",
    execution_status: "queued",
    attempt_id: "attempt-a",
    attempt_count: 1,
    max_attempts: 2,
    settled: false,
    can_cancel: false,
    can_retry: false,
    can_prioritize: true,
    priority: "normal",
    artifact_id: null,
    settled: false,
  });
  await seedOperation(page, "scene-a", "scene-rev-1", operationKey, "priority freshness");
  studio.setDurableReceipt(queuedReceipt, true);
  try {
    await page.clock.install({ time: new Date("2026-02-01T00:00:00Z") });
    await page.goto("/");
    await operationLookupHeld;
    const history = page.getByRole("region", { name: "Scenes" })
      .getByRole("region", { name: "Generation history" });
    const priority = history.getByText("Priority: normal · Attempts: 1/2", { exact: true });
    await expect(priority).toBeVisible();
    await history.getByTestId("job-priority-job-a").click();
    await expect(history.getByText("Priority: elevated · Attempts: 1/2", { exact: true })).toBeVisible();
    expect(studio.controlRequests).toHaveLength(1);
    expect(studio.controlRequests[0].action).toBe("priority");

    const staleLookupResponse = page.waitForResponse((response) =>
      response.request().method() === "GET" &&
      new URL(response.url()).pathname ===
        `/api/projects/${project.project_id}/generation-operations/${encodeURIComponent(operationKey)}`,
    );
    holdLaterOperationLookups = true;
    holdHistoryReplies = true;
    releaseOperationLookup();
    expect((await staleLookupResponse).status()).toBe(200);
    await page.clock.runFor(1_001);
    await laterOperationLookupHeld;
    await expect(history.getByText("Priority: elevated · Attempts: 1/2", { exact: true })).toBeVisible();
  } finally {
    releaseOperationLookup();
    releaseLaterOperationLookup();
    releaseHistoryReply();
  }
});

test("recovery accepts a queued same-attempt retry and ignores older attempt receipts", async ({ page }) => {
  let holdOperationLookup = false;
  let releaseOperationLookup = () => {};
  let markOperationLookupHeld = () => {};
  let releaseRetryResponse = () => {};
  let markRetryResponseHeld = () => {};
  let holdHistoryReply = false;
  let releaseHistoryReply = () => {};
  let markHistoryReplyHeld = () => {};
  const operationLookupGate = new Promise<void>((resolve) => { releaseOperationLookup = resolve; });
  const operationLookupHeld = new Promise<void>((resolve) => { markOperationLookupHeld = resolve; });
  const retryResponseGate = new Promise<void>((resolve) => { releaseRetryResponse = resolve; });
  const retryResponseHeld = new Promise<void>((resolve) => { markRetryResponseHeld = resolve; });
  const historyReplyGate = new Promise<void>((resolve) => { releaseHistoryReply = resolve; });
  const historyReplyHeld = new Promise<void>((resolve) => { markHistoryReplyHeld = resolve; });
  const prompt = "same-attempt retry receipt freshness";
  const studio = await mockStudio(page, {
    withScene: true,
    fulfillFirstGeneration: true,
    generationStatus: "running",
    alterFirstGenerationReceipt: (receipt) => {
      receipt.attempt_id = "attempt-a";
      receipt.attempt_count = 1;
      receipt.max_attempts = 2;
      receipt.settled = false;
      receipt.can_retry = false;
    },
    beforeGenerationOperationLookup: async () => {
      if (!holdOperationLookup) return;
      holdOperationLookup = false;
      markOperationLookupHeld();
      await operationLookupGate;
    },
    beforeGenerationControlReply: async (action) => {
      if (action !== "retry") return;
      markRetryResponseHeld();
      await retryResponseGate;
    },
    beforeGenerationHistoryReply: async () => {
      if (!holdHistoryReply) return;
      markHistoryReplyHeld();
      await historyReplyGate;
    },
  });
  await page.clock.install({ time: new Date("2026-01-06T00:00:00Z") });
  await page.goto("/");
  const scenes = page.getByRole("region", { name: "Scenes" });
  await scenes.getByRole("button", { name: "Generate", exact: true }).click();
  const history = scenes.getByRole("region", { name: "Generation history" });
  await expect(history.locator(".count-pill")).toHaveText("running");
  await expect.poll(() => studio.operationLookups).toBeGreaterThanOrEqual(2);
  await expect(scenes.getByText(
    "Generation: running; waiting for a terminal result.", { exact: true },
  )).toBeVisible();

  const failedReceipt = {
    ...makeReceipt(
      JSON.parse(studio.requests[0].body) as Record<string, unknown>,
      "scene-a", studio.requests[0].key, "failed", "waiting",
    ),
    attempt_id: "attempt-a",
    attempt_count: 1,
    max_attempts: 2,
    priority: "normal",
    settled: true,
    retry_eligible: true,
    can_retry: true,
    failure_class: "retryable",
    failure: "Attempt A failed before retry.",
    artifact_id: null,
  };
  studio.setDurableReceipt(failedReceipt, true);
  holdOperationLookup = true;
  try {
    await page.clock.runFor(1_000);
    await operationLookupHeld;
    await expect(history.locator(".count-pill")).toHaveText("failed");

    await history.getByTestId("job-retry-job-a").click();
    await retryResponseHeld;
    holdHistoryReply = true;
    releaseOperationLookup();
    await expect(history.locator(".count-pill")).toHaveText("queued");
    await page.clock.runFor(1_000);
    await historyReplyHeld;
    expect(studio.controlRequests).toHaveLength(1);
    expect(studio.controlRequests[0].action).toBe("retry");
    const retryResponse = page.waitForResponse((response) =>
      response.request().method() === "POST" &&
      new URL(response.url()).pathname.endsWith("/generation-jobs/job-a/retry"),
    );
    releaseRetryResponse();
    await retryResponse;
    expect(studio.controlReceipts[0].attempt_id).toBe("attempt-a");
    expect(studio.controlReceipts[0].attempt_count).toBe(1);
    await expect(scenes.getByText(
      "Generation: queued; waiting for a terminal result.", { exact: true },
    )).toBeVisible();
    const staleRunningReceipt = {
      ...failedReceipt,
      status: "running",
      execution_status: "running",
      settled: false,
      can_retry: false,
    };
    const staleInitialQueuedReceipt = {
      ...failedReceipt,
      attempt_id: null,
      attempt_count: 0,
      status: "queued",
      execution_status: "queued",
      settled: false,
      can_retry: false,
      execution_provenance: {
        ...(failedReceipt.execution_provenance as Record<string, unknown>),
        attempts: [],
      },
    };
    studio.setDurableReceipt(staleRunningReceipt, false);
    const staleRunningResponse = page.waitForResponse((response) =>
      response.request().method() === "GET" &&
      new URL(response.url()).pathname.includes("/generation-operations/"),
    );
    await page.clock.runFor(1_000);
    const staleRunningLookup = await staleRunningResponse;
    expect(await staleRunningLookup.json()).toMatchObject({
      attempt_id: "attempt-a", attempt_count: 1, execution_status: "running",
    });
    await expect(scenes.getByText(
      "Generation: queued; waiting for a terminal result.", { exact: true },
    )).toBeVisible();
    await expect(history.locator(".count-pill")).toHaveText("queued");

    const staleRecoveryResponse = page.waitForResponse((response) =>
      response.request().method() === "GET" &&
      new URL(response.url()).pathname.includes("/generation-operations/"),
    );
    await scenes.getByRole("button", { name: "Check receipt", exact: true }).click();
    const staleRecoveryLookup = await staleRecoveryResponse;
    expect(await staleRecoveryLookup.json()).toMatchObject({
      attempt_id: "attempt-a", attempt_count: 1, execution_status: "running",
    });
    await expect(scenes.getByText(
      "Generation: queued; waiting for a terminal result.", { exact: true },
    )).toBeVisible();

    studio.setDurableReceipt(staleInitialQueuedReceipt, false);
    const staleInitialResponse = page.waitForResponse((response) =>
      response.request().method() === "GET" &&
      new URL(response.url()).pathname.includes("/generation-operations/"),
    );
    await page.clock.runFor(1_000);
    const staleInitialLookup = await staleInitialResponse;
    expect(await staleInitialLookup.json()).toMatchObject({
      attempt_id: null, attempt_count: 0, execution_status: "queued",
    });
    await expect(scenes.getByText(
      "Generation: queued; waiting for a terminal result.", { exact: true },
    )).toBeVisible();
    await expect(history.locator(".count-pill")).toHaveText("queued");
    await expect(history.getByText("Priority: normal · Attempts: 1/2", { exact: true })).toBeVisible();
    expect(studio.requests).toHaveLength(1);
  } finally {
    releaseOperationLookup();
    releaseRetryResponse();
    releaseHistoryReply();
  }
});

test("accepts a same-attempt retry after a cached failure says retry is unavailable", async ({ page }) => {
  let holdNextOperationLookup = false;
  let releaseOperationLookup = () => {};
  let markOperationLookupHeld = () => {};
  let holdNextHistoryReply = false;
  let releaseHistoryReply = () => {};
  let markHistoryReplyHeld = () => {};
  let heldHistory: Record<string, unknown>[] | null = null;
  const operationLookupGate = new Promise<void>((resolve) => { releaseOperationLookup = resolve; });
  const operationLookupHeld = new Promise<void>((resolve) => { markOperationLookupHeld = resolve; });
  const historyReplyGate = new Promise<void>((resolve) => { releaseHistoryReply = resolve; });
  const historyReplyHeld = new Promise<void>((resolve) => { markHistoryReplyHeld = resolve; });
  const studio = await mockStudio(page, {
    withScene: true,
    fulfillFirstGeneration: true,
    generationStatus: "running",
    alterFirstGenerationReceipt: (receipt) => Object.assign(receipt, {
      attempt_id: "attempt-a",
      attempt_count: 1,
      max_attempts: 2,
      settled: false,
      can_retry: false,
    }),
    beforeGenerationOperationLookup: async () => {
      if (!holdNextOperationLookup) return;
      holdNextOperationLookup = false;
      markOperationLookupHeld();
      await operationLookupGate;
    },
    beforeGenerationHistoryReply: async (_sceneId, history) => {
      if (!holdNextHistoryReply) return;
      holdNextHistoryReply = false;
      heldHistory = structuredClone(history);
      markHistoryReplyHeld();
      await historyReplyGate;
    },
  });
  try {
    await page.clock.install({ time: new Date("2026-01-06T00:00:00Z") });
    await page.goto("/");
    const scenes = page.getByRole("region", { name: "Scenes" });
    await scenes.getByRole("button", { name: "Generate", exact: true }).click();
    const history = scenes.getByRole("region", { name: "Generation history" });
    await expect(history.locator(".count-pill")).toHaveText("running");
    await expect(scenes.getByText(
      "Generation: running; waiting for a terminal result.", { exact: true },
    )).toBeVisible();

    holdNextOperationLookup = true;
    await page.clock.runFor(1_000);
    await operationLookupHeld;

    const failedUnavailable = {
      ...makeReceipt(
        JSON.parse(studio.requests[0].body) as Record<string, unknown>,
        "scene-a", studio.requests[0].key, "failed", "waiting",
      ),
      attempt_id: "attempt-a",
      attempt_count: 1,
      max_attempts: 2,
      settled: true,
      retry_eligible: true,
      can_retry: false,
      resource_state: "claimed",
      control_reason: "The shared generation resource is claimed by another job.",
      failure_class: "retryable",
      failure: "Attempt A failed before the retry became available.",
      artifact_id: null,
    };
    const historyPath =
      "/api/projects/" + project.project_id + "/scenes/scene-a/generations";
    let failedHistoryPayload: unknown = null;
    const failedHistoryResponse = page.waitForResponse(async (response) => {
      if (response.request().method() !== "GET" ||
          new URL(response.url()).pathname !== historyPath) return false;
      const payload = await response.json();
      const matches = Array.isArray(payload) && payload.some((item) =>
        typeof item === "object" && item !== null &&
        (item as Record<string, unknown>).job_id === "job-a" &&
        (item as Record<string, unknown>).attempt_id === "attempt-a" &&
        (item as Record<string, unknown>).execution_status === "failed" &&
        (item as Record<string, unknown>).can_retry === false
      );
      if (matches) failedHistoryPayload = payload;
      return matches;
    });
    studio.setDurableReceipt(failedUnavailable, true);
    await page.clock.runFor(2_000);
    const unavailableHistory = await failedHistoryResponse;
    expect(unavailableHistory.status()).toBe(200);
    expect(failedHistoryPayload).toMatchObject([{
      job_id: "job-a",
      attempt_id: "attempt-a",
      attempt_count: 1,
      execution_status: "failed",
      settled: true,
      can_retry: false,
    }]);
    await expect(history.locator(".count-pill")).toHaveText("failed");
    await expect(history.getByTestId("job-control-reason-job-a")).toContainText(
      "The shared generation resource is claimed by another job.",
    );
    await expect(history.getByTestId("job-retry-job-a")).toBeDisabled();
    await expect(scenes.getByText(
      "Generation: running; waiting for a terminal result.", { exact: true },
    )).toBeVisible();

    const queuedRetry = {
      ...makeReceipt(
        JSON.parse(studio.requests[0].body) as Record<string, unknown>,
        "scene-a", studio.requests[0].key, "queued", "waiting",
      ),
      attempt_id: "attempt-a",
      attempt_count: 1,
      max_attempts: 2,
      settled: false,
      can_retry: false,
      control_reason: null,
      failure: null,
      artifact_id: null,
    };
    studio.setDurableReceipt(queuedRetry, false);
    holdNextHistoryReply = true;

    const operationPath =
      "/api/projects/" + project.project_id + "/generation-operations/";
    const staleOperationResponse = page.waitForResponse((response) =>
      response.request().method() === "GET" &&
      new URL(response.url()).pathname.startsWith(operationPath),
    );
    releaseOperationLookup();
    const staleLookup = await staleOperationResponse;
    expect(staleLookup.status()).toBe(200);
    expect(await staleLookup.json()).toMatchObject({
      attempt_id: "attempt-a",
      attempt_count: 1,
      execution_status: "queued",
      can_retry: false,
    });
    await expect(history.locator(".count-pill")).toHaveText("failed");
    await expect(history.getByTestId("job-retry-job-a")).toBeDisabled();

    const currentOperationResponse = page.waitForResponse((response) =>
      response.request().method() === "GET" &&
      new URL(response.url()).pathname.startsWith(operationPath),
    );
    await page.clock.runFor(1_000);
    const currentLookup = await currentOperationResponse;
    expect(currentLookup.status()).toBe(200);
    expect(await currentLookup.json()).toMatchObject({
      attempt_id: "attempt-a",
      attempt_count: 1,
      execution_status: "queued",
      can_retry: false,
    });
    await expect(history.locator(".count-pill")).toHaveText("queued");
    await expect(scenes.getByText(
      "Generation: queued; waiting for a terminal result.", { exact: true },
    )).toBeVisible();

    await page.clock.runFor(1_000);
    await historyReplyHeld;
    expect(heldHistory).toMatchObject([{
      job_id: "job-a",
      attempt_id: "attempt-a",
      attempt_count: 1,
      execution_status: "failed",
      settled: true,
      can_retry: false,
    }]);
    await expect(history.locator(".count-pill")).toHaveText("queued");
    expect(studio.operationLookupKeys).toContain(studio.requests[0].key);
    expect(studio.requests).toHaveLength(1);
    expect(studio.controlRequests).toHaveLength(0);
  } finally {
    releaseOperationLookup();
    releaseHistoryReply();
  }
});
test("stores accepted receipt identity and stops polling when worker attention is required", async ({ page }) => {
  const operationKey = "operator-attention-operation";
  const prompt = "private operator-attention prompt";
  let queuedReceipt: Record<string, unknown> | null = null;
  const studio = await mockStudio(page, {
    withScene: true,
    beforeGenerationOperationLookup: async (lookup) => {
      if (lookup !== 2 || queuedReceipt === null) return;
      Object.assign(queuedReceipt, {
        worker_state: "attention_required",
        worker_operator_action_required: true,
        worker_actionable_reason: "Worker recovery requires operator review before dispatch can resume.",
      });
    },
  });
  await seedOperation(page, "scene-a", "scene-rev-1", operationKey, prompt);
  queuedReceipt = {
    ...makeReceipt(
      {
      scene_revision_id: "scene-rev-1",
      prompt_override: prompt,
      seed: null,
      width: 64,
      height: 64,
      },
      "scene-a",
      operationKey,
      "queued",
      "waiting",
    ),
    worker_state: "ready",
    worker_operator_action_required: false,
    worker_actionable_reason: null,
  };
  studio.setDurableReceipt(queuedReceipt);

  await page.goto("/");
  const scenes = page.getByRole("region", { name: "Scenes" });
  await expect(scenes.getByText(/operator review before dispatch can resume/i)).toBeVisible();
  await expect.poll(() => studio.operationLookups).toBe(2);
  await page.waitForTimeout(1_100);

  expect(studio.operationLookups).toBe(2);
  const markers = await page.evaluate(() => Object.entries(localStorage).filter(([key]) =>
    key.includes("scene-generation-operation"),
  ));
  expect(markers).toHaveLength(1);
  expect(JSON.stringify(markers)).toContain("request-a");
  expect(JSON.stringify(markers)).toContain("job-a");
  expect(JSON.stringify(markers)).toContain("d".repeat(64));
  expect(JSON.stringify(markers)).not.toContain(prompt);
});

for (const staleStatus of ["running", "queued"]) {
  test(`preserves pending cancellation after a delayed ${staleStatus} receipt`, async ({ page }) => {
    let releaseFirst = () => {};
    let releaseSettlement = () => {};
    let releaseHistory = () => {};
    const first = new Promise<void>((resolve) => { releaseFirst = resolve; });
    const settlement = new Promise<void>((resolve) => { releaseSettlement = resolve; });
    const historyGate = new Promise<void>((resolve) => { releaseHistory = resolve; });
    let staleReceipt: Record<string, unknown>;
    const studio = await mockStudio(page, {
      withScene: true,
      fulfillFirstGeneration: true,
      generationStatus: "running",
      alterFirstGenerationReceipt: (receipt) => {
        Object.assign(receipt, {
          attempt_id: "attempt-a", attempt_count: 1, settled: false, artifact_id: null,
          can_cancel: true, can_retry: false, can_prioritize: false,
        });
        staleReceipt = { ...receipt, status: staleStatus, execution_status: staleStatus };
      },
      beforeGenerationOperationLookup: (lookup) => lookup === 1 ? first : settlement,
      beforeGenerationHistoryReply: async (_, receipts) => {
        if (receipts.length) await historyGate;
      },
    });
    try {
      await page.goto("/");
      const scenes = page.getByRole("region", { name: "Scenes" });
      const history = scenes.getByRole("region", { name: "Generation history" });
      const operation = "**/generation-operations/*";
      const firstLookup = page.waitForRequest(operation);
      await scenes.getByRole("button", { name: "Generate", exact: true }).click();
      await firstLookup;
      await history.getByTestId("job-cancel-job-a").click();
      const badge = history.locator(".count-pill");
      const pending = "Cancellation requested; waiting for termination and resource settlement";
      await expect(badge).toHaveText(pending);

      const nextLookup = page.waitForRequest(operation);
      studio.setDurableReceipt(staleReceipt!);
      releaseFirst();
      await nextLookup;
      await expect(badge).toHaveText(pending);
      await expect(history).toContainText("Cancellation: requested · Not settled");
      for (const action of ["cancel", "retry", "priority"]) {
        await expect(history.getByTestId(`job-${action}-job-a`)).toBeDisabled();
      }

      studio.setDurableReceipt({
        ...studio.controlReceipts[0], cancellation_state: "acknowledged",
        settled: true, resource_state: "available", control_reason: null,
      }, true);
      releaseSettlement();
      await expect(badge).toHaveText("canceled");
      await expect(history).toContainText("Cancellation: acknowledged · Settled");
      expect(studio.controlRequests).toHaveLength(1);
    } finally {
      releaseFirst();
      releaseSettlement();
      releaseHistory();
    }
  });
}

test("keeps a normal single-generation cancellation pending until termination settles", async ({ page }) => {
  test.setTimeout(15_000);
  const studio = await mockStudio(page, {
    withScene: true,
    fulfillFirstGeneration: true,
    generationStatus: "running",
    alterFirstGenerationReceipt: (receipt) => {
      receipt.attempt_id = "attempt-a";
      receipt.can_cancel = true;
      receipt.can_retry = false;
      receipt.can_prioritize = false;
      receipt.settled = false;
    },
  });
  await page.setViewportSize({ width: 320, height: 900 });
  await page.goto("/");
  const scenes = page.getByRole("region", { name: "Scenes" });
  await scenes.getByRole("button", { name: "Generate", exact: true }).click();
  const history = scenes.getByRole("region", { name: "Generation history" });
  const cancel = history.getByTestId("job-cancel-job-a");
  await expect(cancel).toBeEnabled();
  await expect.poll(() => studio.operationLookups).toBeGreaterThan(1);
  const lookupsBeforeCancel = studio.operationLookups;
  await cancel.click();
  await expect(history).toContainText("Cancellation requested; waiting for termination and resource settlement.");
  await expect(history).toContainText("Not settled");
  const settlementBadge = history.locator(".count-pill").filter({
    hasText: "Cancellation requested; waiting for termination and resource settlement",
  });
  const badgeStyle = await settlementBadge.evaluate((element) => ({
    flexShrink: getComputedStyle(element).flexShrink,
    whiteSpace: getComputedStyle(element).whiteSpace,
    overflowWrap: getComputedStyle(element).overflowWrap,
  }));
  expect(badgeStyle).toEqual({ flexShrink: "1", whiteSpace: "normal", overflowWrap: "anywhere" });
  const badgeBounds = await settlementBadge.boundingBox();
  const headingBounds = await settlementBadge.locator("xpath=..").boundingBox();
  expect(badgeBounds).not.toBeNull();
  expect(headingBounds).not.toBeNull();
  expect(badgeBounds!.x + badgeBounds!.width).toBeLessThanOrEqual(headingBounds!.x + headingBounds!.width + 1);
  await expect.poll(() => studio.operationLookups).toBeGreaterThan(lookupsBeforeCancel + 2);
  await expect(cancel).toBeDisabled();

  const settledReceipt = {
    ...makeReceipt(JSON.parse(studio.requests[0].body) as Record<string, unknown>, "scene-a", studio.requests[0].key, "canceled"),
    attempt_id: "attempt-a",
    cancellation_state: "acknowledged",
    settled: true,
    operator_action_required: false,
    worker_operator_action_required: false,
  };
  studio.setDurableReceipt(settledReceipt, true);
  await expect(history).toContainText("Settled");
  await expect.poll(() => page.evaluate(() => Object.keys(localStorage)
    .filter((key) => key.includes("scene-generation-operation.")))).toEqual([]);
});

test("stops polling an unsettled quarantined cancellation and keeps its recovery marker", async ({ page }) => {
  const studio = await mockStudio(page, {
    withScene: true,
    fulfillFirstGeneration: true,
    generationStatus: "running",
    alterFirstGenerationReceipt: (receipt) => {
      receipt.attempt_id = "attempt-a";
      receipt.can_cancel = true;
      receipt.settled = false;
    },
    alterCancellationReceipt: (receipt) => {
      receipt.resource_state = "quarantined";
      receipt.operator_action_required = true;
      receipt.worker_operator_action_required = true;
      receipt.worker_state = "attention_required";
      receipt.worker_actionable_reason = "Resolve the quarantined execution and reconcile its journal before restarting the worker.";
    },
  });
  await page.goto("/");
  const scenes = page.getByRole("region", { name: "Scenes" });
  await scenes.getByRole("button", { name: "Generate", exact: true }).click();
  const history = scenes.getByRole("region", { name: "Generation history" });
  const cancel = history.getByTestId("job-cancel-job-a");
  await expect(cancel).toBeEnabled();
  await cancel.click();
  await expect(scenes.getByText(/Resolve the quarantined execution/)).toBeVisible();
  await expect.poll(() => studio.operationLookups).toBeGreaterThanOrEqual(2);
  const lookupsAfterQuarantine = studio.operationLookups;
  await page.waitForTimeout(1_100);
  expect(studio.operationLookups).toBe(lookupsAfterQuarantine);
  const markers = await page.evaluate(() => Object.entries(localStorage).filter(([key]) =>
    key.includes("scene-generation-operation"),
  ));
  expect(markers).toHaveLength(1);
  expect(JSON.stringify(markers)).toContain("job-a");
});

test("stops polling when the dispatch receipt is ambiguous", async ({ page }) => {
  const operationKey = "ambiguous-dispatch-operation";
  const studio = await mockStudio(page, { withScene: true });
  await seedOperation(page, "scene-a", "scene-rev-1", operationKey, "saved prompt");
  studio.setDurableReceipt(makeReceipt(
    {
      scene_revision_id: "scene-rev-1",
      prompt_override: "saved prompt",
      seed: null,
      width: 64,
      height: 64,
    },
    "scene-a",
    operationKey,
    "running",
    "ambiguous",
    "Reconcile the ambiguous execution journal before dispatch can continue.",
  ));

  await page.goto("/");
  const scenes = page.getByRole("region", { name: "Scenes" });
  await expect(scenes.getByText(/ambiguous execution journal/i)).toBeVisible();
  await page.waitForTimeout(1_100);

  expect(studio.operationLookups).toBe(1);
});

test("rejects a later receipt that changes the accepted request identity", async ({ page }) => {
  const operationKey = "accepted-identity-operation";
  const expectedDigest = "a".repeat(64);
  const studio = await mockStudio(page, { withScene: true });
  await seedOperation(
    page,
    "scene-a",
    "scene-rev-1",
    operationKey,
    "expected request",
    "2026-01-04T00:00:00Z",
    {
      requestId: "request-expected",
      jobId: "job-expected",
      requestDigest: expectedDigest,
    },
  );
  const changedReceipt = makeReceipt(
    {
      scene_revision_id: "scene-rev-1",
      prompt_override: "expected request",
      seed: null,
      width: 64,
      height: 64,
    },
    "scene-a",
    operationKey,
  );
  changedReceipt.request_id = "request-other";
  studio.setDurableReceipt(changedReceipt);

  await page.goto("/");
  const scenes = page.getByRole("region", { name: "Scenes" });
  await expect(scenes.getByRole("alert")).toContainText(/different request content/i);
  const markers = await page.evaluate(() => Object.entries(localStorage).filter(([key]) =>
    key.includes("scene-generation-operation"),
  ));
  expect(markers).toHaveLength(1);
  expect(JSON.stringify(markers)).toContain("request-expected");
  expect(JSON.stringify(markers)).toContain("job-expected");
  expect(JSON.stringify(markers)).toContain(expectedDigest);
});

test("keeps the generation marker when a durable receipt omits prompt fields", async ({ page }) => {
  const studio = await mockStudio(page, { withScene: true });
  await seedOperation(page, "scene-a", "scene-rev-1", "incomplete-receipt-op", null);
  const malformedReceipt: Record<string, unknown> = makeReceipt({
    scene_revision_id: "scene-rev-1",
    prompt_override: null,
    seed: null,
    width: 64,
    height: 64,
  }, "scene-a", "incomplete-receipt-op");
  delete malformedReceipt.compiled_prompt;
  delete malformedReceipt.effective_prompt;
  studio.setDurableReceipt(malformedReceipt);

  await page.goto("/");
  const scenes = page.getByRole("region", { name: "Scenes" });
  await expect(scenes.getByRole("alert")).toContainText(/different request content/i);
  await expect(scenes.getByRole("button", { name: "Dismiss local conflict marker" })).toBeVisible();
  expect(await page.evaluate(() => Object.keys(localStorage).filter((key) => key.includes("scene-generation-operation")))).toHaveLength(1);
  expect(await page.evaluate(() => Object.keys(sessionStorage).filter((key) => key.includes("scene-generation-payload")))).toHaveLength(1);
});

test("keeps generation recovery when success receipt has no committed artifact", async ({ page }) => {
  const studio = await mockStudio(page, { withScene: true });
  await seedOperation(page, "scene-a", "scene-rev-1", "incomplete-success-op", "saved prompt");
  const incompleteReceipt: Record<string, unknown> = makeReceipt({
    scene_revision_id: "scene-rev-1",
    prompt_override: "saved prompt",
    seed: null,
    width: 64,
    height: 64,
  }, "scene-a", "incomplete-success-op");
  incompleteReceipt.artifact_id = null;
  studio.setDurableReceipt(incompleteReceipt);

  await page.goto("/");

  const scenes = page.getByRole("region", { name: "Scenes" });
  await expect(scenes.getByRole("alert")).toContainText(/without a consistent committed artifact/i);
  expect(studio.operationLookups).toBeGreaterThan(0);
  expect(await page.evaluate(() => Object.keys(localStorage).filter((key) =>
    key.includes("scene-generation-operation"),
  ))).toHaveLength(1);
  expect(await page.evaluate(() => Object.keys(sessionStorage).filter((key) =>
    key.includes("scene-generation-payload"),
  ))).toHaveLength(1);
});

test("keeps generation recovery when successful receipt omits output provenance", async ({ page }) => {
  const studio = await mockStudio(page, { withScene: true });
  await seedOperation(page, "scene-a", "scene-rev-1", "missing-output-op", "saved prompt");
  const incompleteReceipt: Record<string, unknown> = makeReceipt({
    scene_revision_id: "scene-rev-1",
    prompt_override: "saved prompt",
    seed: null,
    width: 64,
    height: 64,
  }, "scene-a", "missing-output-op");
  const provenance = incompleteReceipt.execution_provenance as Record<string, unknown>;
  delete provenance.output;
  studio.setDurableReceipt(incompleteReceipt);

  await page.goto("/");

  const scenes = page.getByRole("region", { name: "Scenes" });
  await expect(scenes.getByRole("alert")).toContainText(/without a consistent committed artifact/i);
  expect(studio.operationLookups).toBeGreaterThan(0);
  expect(await page.evaluate(() => Object.keys(localStorage).filter((key) =>
    key.includes("scene-generation-operation"),
  ))).toHaveLength(1);
  expect(await page.evaluate(() => Object.keys(sessionStorage).filter((key) =>
    key.includes("scene-generation-payload"),
  ))).toHaveLength(1);
});
