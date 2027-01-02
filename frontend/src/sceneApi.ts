import { characterList, revisionList } from "./characterApi";
import type { CharacterRevision, CharacterSummary } from "./characterApi";

export type SceneFields = {
  activity: string;
  location: string;
  camera: string;
  lighting: string;
  mood: string;
};

export type SceneFieldState = "inherit" | "replace" | "clear";

export type Scene = {
  scene_id: string;
  project_id: string;
  created_at: string;
  current_revision_id: string;
};

export type SceneRevision = {
  activity: string | null;
  location: string | null;
  camera: string | null;
  lighting: string | null;
  mood: string | null;
  activity_state: SceneFieldState;
  location_state: SceneFieldState;
  camera_state: SceneFieldState;
  lighting_state: SceneFieldState;
  mood_state: SceneFieldState;
  revision_id: string;
  scene_id: string;
  project_id: string;
  revision_number: number;
  predecessor_revision_id: string | null;
  parent_scene_id: string | null;
  character_binding: {
    project_id: string;
    character_id: string;
    revision_id: string;
    revision_digest: string;
  };
  created_at: string;
  snapshot_digest: string;
};

export type EffectiveSceneSnapshot = {
  format_version: 1;
  project_id: string;
  scene_id: string;
  scene_revision_id: string;
  character_binding: SceneRevision["character_binding"];
  activity: string | null;
  location: string | null;
  camera: string | null;
  lighting: string | null;
  mood: string | null;
  contributing_revisions: Array<{
    scene_id: string;
    revision_id: string;
    revision_number: number;
    snapshot_digest: string;
    parent_scene_id: string | null;
  }>;
  field_sources: Record<keyof SceneFields, string | null>;
  field_states: Record<keyof SceneFields, SceneFieldState>;
  snapshot_digest: string;
};

export type SceneEnvelope = {
  scene: Scene;
  revision: SceneRevision;
  compiled_prompt: string | null;
  preview_digest: string | null;
  effective_scene_snapshot: EffectiveSceneSnapshot | null;
  preview_error: string | null;
};

export type SceneRevisionEnvelope = {
  revision: SceneRevision;
  compiled_prompt: string | null;
  preview_digest: string | null;
  effective_scene_snapshot: EffectiveSceneSnapshot | null;
  preview_error: string | null;
};

export type SceneGenerationPayload = {
  scene_revision_id: string;
  preview_digest: string;
  prompt_override: string | null;
  seed: number | null;
  width: number;
  height: number;
};

export type GenerationControls = {
  priority?: "normal" | "elevated";
  attempt_count?: number;
  max_attempts?: number;
  attempt_id?: string | null;
  can_retry?: boolean;
  can_cancel?: boolean;
  can_prioritize?: boolean;
  control_reason?: string | null;
  cancellation_state?: string | null;
  settled?: boolean;
  failure?: string | null;
  receipt_unresolved?: boolean;
  failure_class?: "retryable" | "terminal" | "crash" | "canceled" | "ambiguous" | null;
};
export type SceneGenerationReceipt = GenerationControls & {
  durable_admission?: boolean;
  status: string;
  execution_status?: string;
  dispatch_state?: string;
  admission_decision?: string | null;
  dispatch_reason_code?: string | null;
  dispatch_reason?: string | null;
  actionable_reason?: string | null;
  operator_action_required?: boolean;
  resource_state?: string | null;
  worker_state?: string | null;
  worker_status?: string | null;
  worker_reason_code?: string | null;
  worker_actionable_reason?: string | null;
  worker_operator_action_required?: boolean;
  operation_key?: string;
  project_id?: string;
  scene_id?: string;
  scene_revision_id?: string;
  request_id?: string;
  request_digest?: string;
  preview_digest?: string;
  effective_scene_snapshot?: EffectiveSceneSnapshot;
  job_id?: string;
  artifact_id?: string | null;
  compiled_prompt?: string;
  prompt_override?: string | null;
  effective_prompt?: string;
  seed?: number | null;
  width?: number;
  height?: number;
  execution_provenance?: SceneGenerationProvenance;
};

export type SceneGenerationMarker = {
  project_id: string;
  scene_id: string;
  scene_revision_id: string;
  operation_key: string;
  created_at: string;
  durable_admission?: boolean;
  /** True while a submitted operation has no confirmed admission or rejection yet. */
  admission_uncertain?: boolean;
  /** A 422 rejection is kept until a current receipt lookup confirms absence. */
  admission_rejection_status?: 422;
  /** A stale preview rejection stays actionable after a current absent lookup. */
  admission_rejection_code?: "scene_prompt_review_stale" | "scene_preview_stale";
  request_id?: string;
  job_id?: string;
  request_digest?: string;
  preview_digest?: string;
};

export type StoredSceneGeneration = SceneGenerationMarker & {
  body: string;
};

export type SceneMutationMarker = {
  project_id: string;
  scene_id: string | null;
  operation_kind: "create" | "revise";
  operation_key: string;
  created_at: string;
  has_generation_continuation: boolean;
};

export type SceneSaveContinuation = {
  operation_key: string;
  prompt_override: string | null;
  seed: number | null;
  width: number;
  height: number;
};

export type StoredSceneMutation = SceneMutationMarker & {
  body: string;
  continuation: SceneSaveContinuation | null;
};

export type SceneOperationReceipt =
  | { status: "absent" }
  | {
      status: "committed";
      scene: Scene;
      revision: SceneRevision;
      compiled_prompt: string | null;
      preview_digest: string | null;
      effective_scene_snapshot: EffectiveSceneSnapshot | null;
      preview_error: string | null;
    };

export type SceneRuntimeInfo = {
  scene_planning_enabled: boolean;
  adapter_id: string;
  display_name: string;
  backend_prompt_template: "none" | "adapter-managed";
  applicable_prompt_transformation: "identity" | "adapter-managed";
  configuration_identity: {
    candidate_id: string | null;
    configuration_sha256: string;
  };
  workload_limits: {
    min_width: number;
    max_width: number;
    min_height: number;
    max_height: number;
    default_width?: number | null;
    default_height?: number | null;
    dimension_multiple: number;
    supports_references: boolean;
    max_references: number;
    supports_editing: boolean;
    max_source_images: number;
    supported_operations: string[];
    operation_reference_roles?: Record<string, string[]>;
  };
};

export type SceneGenerationProvenance = {
  preview_digest?: string;
  effective_scene_snapshot?: EffectiveSceneSnapshot;
  compiled_prompt?: string;
  prompt_override?: string | null;
  effective_pre_transform_prompt?: string;
  attempts?: Array<{
    attempt_id?: string;
    attempt_number?: number;
    status?: string;
    backend_prompt_transformation?: string | null;
    model_facing_prompt?: string | null;
    ordered_inputs?: Array<{
      artifact_id: string;
      role: string;
      sha256: string;
    }>;
    output?: SceneGenerationOutput | null;
  }>;
  output?: SceneGenerationOutput | null;
};

export type SceneGenerationOutput = {
  artifact_id: string;
  attempt_id?: string;
  output_slot_id?: string;
  sha256: string;
  media_type?: string;
  format?: string;
  width?: number;
  height?: number;
  integrity_status: string;
  integrity_checked_at?: string | null;
};

const OPERATION_PREFIX = "media-generation.scene-generation-operation.";
const PAYLOAD_PREFIX = "media-generation.scene-generation-payload.";
const OPERATION_OWNER_PREFIX = "media-generation.scene-generation-owner.";
const SCENE_MUTATION_PREFIX = "media-generation.scene-mutation-operation.";
const SCENE_MUTATION_PAYLOAD_PREFIX = "media-generation.scene-mutation-payload.";
const SCENE_MUTATION_OWNER_PREFIX = "media-generation.scene-mutation-owner.";
const SCENE_TAB_ID_KEY = "media-generation.scene-tab-id";
const SCENE_TAB_ACTIVITY_PREFIX = "media-generation.scene-tab-activity.";
const SCENE_TAB_HEARTBEAT_INTERVAL_MS = 15_000;
const SCENE_TAB_LEASE_MS = 60_000;

export class SceneApiError extends Error {
  constructor(message: string, readonly status: number, readonly code?: string) {
    super(message);
    this.name = "SceneApiError";
  }
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

function isPreviewDigest(value: unknown): value is string {
  return typeof value === "string" && /^[0-9a-f]{64}$/.test(value);
}

const EFFECTIVE_SCENE_FIELDS = ["activity", "location", "camera", "lighting", "mood"] as const;

function isNullableText(value: unknown): value is string | null {
  return value === null || typeof value === "string";
}

function isSceneFieldState(value: unknown): value is SceneFieldState {
  return value === "inherit" || value === "replace" || value === "clear";
}

function isEffectiveSceneSnapshot(value: unknown): value is EffectiveSceneSnapshot {
  if (!isRecord(value)) return false;
  const fieldSources = value.field_sources;
  const fieldStates = value.field_states;
  if (
    value.format_version !== 1 ||
    typeof value.project_id !== "string" ||
    typeof value.scene_id !== "string" ||
    typeof value.scene_revision_id !== "string" ||
    !isRecord(value.character_binding) ||
    typeof value.character_binding.project_id !== "string" ||
    typeof value.character_binding.character_id !== "string" ||
    typeof value.character_binding.revision_id !== "string" ||
    typeof value.character_binding.revision_digest !== "string" ||
    !isPreviewDigest(value.snapshot_digest) ||
    !Array.isArray(value.contributing_revisions) ||
    !isRecord(fieldSources) ||
    !isRecord(fieldStates)
  ) return false;

  return EFFECTIVE_SCENE_FIELDS.every((field) =>
    isNullableText(value[field]) &&
    isSceneFieldState(fieldStates[field]) &&
    (fieldSources[field] === null || typeof fieldSources[field] === "string"),
  ) && value.contributing_revisions.length > 0 && value.contributing_revisions.every((item) =>
    isRecord(item) &&
    typeof item.scene_id === "string" &&
    typeof item.revision_id === "string" &&
    Number.isSafeInteger(item.revision_number) &&
    isPreviewDigest(item.snapshot_digest) &&
    isNullableText(item.parent_scene_id),
  );
}

function parseEffectiveSceneSnapshot(value: unknown): EffectiveSceneSnapshot | null {
  if (value === undefined || value === null) return null;
  if (!isEffectiveSceneSnapshot(value)) {
    throw new Error("The server returned an invalid effective Scene snapshot.");
  }
  return value;
}

function scenePreviewFields(value: Record<string, unknown>): Pick<
  SceneEnvelope,
  "compiled_prompt" | "preview_digest" | "effective_scene_snapshot" | "preview_error"
> {
  const compiledPrompt = value.compiled_prompt;
  const previewDigest = value.preview_digest;
  const snapshot = parseEffectiveSceneSnapshot(value.effective_scene_snapshot);
  const previewError = value.preview_error;
  if (
    (compiledPrompt !== undefined && compiledPrompt !== null && typeof compiledPrompt !== "string") ||
    (previewDigest !== undefined && previewDigest !== null && !isPreviewDigest(previewDigest)) ||
    (previewError !== undefined && previewError !== null && typeof previewError !== "string") ||
    (snapshot !== null && previewDigest !== undefined && previewDigest !== null &&
      snapshot.snapshot_digest !== previewDigest)
  ) throw new Error("The server returned invalid Scene preview provenance.");
  return {
    compiled_prompt: typeof compiledPrompt === "string" ? compiledPrompt : null,
    preview_digest: isPreviewDigest(previewDigest) ? previewDigest : null,
    effective_scene_snapshot: snapshot,
    preview_error: typeof previewError === "string" ? previewError : null,
  };
}

async function requestJson(path: string, init: RequestInit = {}): Promise<unknown> {
  const response = await fetch(path, { credentials: "same-origin", ...init });
  if (!response.ok) {
    const body = (await response.json().catch(() => null)) as { detail?: unknown; code?: unknown } | null;
    const detail = isRecord(body?.detail) ? body.detail : null;
    throw new SceneApiError(
      typeof body?.detail === "string" ? body.detail
        : typeof detail?.message === "string" ? detail.message : `Request failed (${response.status})`,
      response.status, typeof detail?.code === "string" ? detail.code
        : typeof body?.code === "string" ? body.code : undefined,
    );
  }
  if (response.status === 204) return null;
  return response.json();
}

function jsonHeaders(csrfToken: string, operationKey?: string): HeadersInit {
  return {
    "Content-Type": "application/json",
    "X-CSRF-Token": csrfToken,
    ...(operationKey ? { "Idempotency-Key": operationKey } : {}),
  };
}

export async function listProjectCharacters(projectId: string): Promise<CharacterSummary[]> {
  const value = await requestJson(`/api/projects/${encodeURIComponent(projectId)}/characters`);
  return characterList(value);
}

export async function listCharacterRevisions(
  projectId: string,
  characterId: string,
): Promise<CharacterRevision[]> {
  const value = await requestJson(
    `/api/projects/${encodeURIComponent(projectId)}/characters/${encodeURIComponent(characterId)}/revisions`,
  );
  return revisionList(value);
}

export async function listScenes(projectId: string): Promise<SceneEnvelope[]> {
  const value = await requestJson(`/api/projects/${encodeURIComponent(projectId)}/scenes`);
  if (!Array.isArray(value)) throw new Error("The server returned an invalid Scene list.");
  return value.map((item) => unwrapSceneEnvelope(item));
}

export async function getScene(
  projectId: string,
  sceneId: string,
): Promise<SceneEnvelope> {
  const value = await requestJson(
    `/api/projects/${encodeURIComponent(projectId)}/scenes/${encodeURIComponent(sceneId)}`,
  );
  return unwrapSceneEnvelope(value);
}

export async function listSceneRevisions(
  projectId: string,
  sceneId: string,
): Promise<SceneRevision[]> {
  const value = await requestJson(
    `/api/projects/${encodeURIComponent(projectId)}/scenes/${encodeURIComponent(sceneId)}/revisions`,
  );
  if (!Array.isArray(value)) throw new Error("The server returned an invalid Scene revision list.");
  return value.map((item) => unwrapSceneRevision(item));
}

export async function getSceneRevision(
  projectId: string,
  sceneId: string,
  revisionId: string,
): Promise<SceneRevisionEnvelope> {
  const value = await requestJson(
    `/api/projects/${encodeURIComponent(projectId)}/scenes/${encodeURIComponent(sceneId)}/revisions/${encodeURIComponent(revisionId)}`,
  );
  if (!isRecord(value)) {
    throw new Error("The server returned an invalid Scene revision.");
  }
  return {
    revision: unwrapSceneRevision(value.revision),
    ...scenePreviewFields(value),
  };
}

export async function createScene(
  projectId: string,
  csrfToken: string,
  operationKey: string,
  body: Record<string, unknown>,
): Promise<SceneEnvelope> {
  const value = await requestJson(`/api/projects/${encodeURIComponent(projectId)}/scenes`, {
    method: "POST",
    headers: jsonHeaders(csrfToken, operationKey),
    body: JSON.stringify(body),
  });
  return unwrapSceneEnvelope(value);
}

export async function saveSceneRevision(
  projectId: string,
  sceneId: string,
  csrfToken: string,
  operationKey: string,
  body: Record<string, unknown>,
): Promise<SceneEnvelope> {
  const value = await requestJson(
    `/api/projects/${encodeURIComponent(projectId)}/scenes/${encodeURIComponent(sceneId)}/revisions`,
    {
      method: "POST",
      headers: jsonHeaders(csrfToken, operationKey),
      body: JSON.stringify(body),
    },
  );
  return unwrapSceneEnvelope(value);
}

export async function getSceneOperation(
  projectId: string,
  operationKey: string,
): Promise<SceneOperationReceipt> {
  const value = await requestJson(
    `/api/projects/${encodeURIComponent(projectId)}/scene-operations/${encodeURIComponent(operationKey)}`,
  );
  if (!isRecord(value)) throw new Error("The server returned an invalid Scene operation receipt.");
  if (value.status === "absent") return { status: "absent" };
  if (value.status !== "committed") throw new Error("The server returned an invalid Scene operation receipt.");
  return {
    status: "committed",
    scene: unwrapScene(value.scene),
    revision: unwrapSceneRevision(value.revision),
    ...scenePreviewFields(value),
  };
}

export async function getSceneRuntimeInfo(projectId: string): Promise<SceneRuntimeInfo> {
  const value = await requestJson(
    `/api/projects/${encodeURIComponent(projectId)}/scene-runtime`,
  );
  if (!isRecord(value)) {
    throw new Error("The server returned invalid Scene runtime information.");
  }
  const identity = value.configuration_identity;
  const limits = value.workload_limits;
  const integerLimits = [
    "min_width",
    "max_width",
    "min_height",
    "max_height",
    "dimension_multiple",
    "max_references",
    "max_source_images",
  ];
  if (
    typeof value.adapter_id !== "string" ||
    typeof value.display_name !== "string" ||
    (value.backend_prompt_template !== "none" &&
      value.backend_prompt_template !== "adapter-managed") ||
    (value.applicable_prompt_transformation !== "identity" &&
      value.applicable_prompt_transformation !== "adapter-managed") ||
    !isRecord(identity) ||
    (identity.candidate_id !== null &&
      (typeof identity.candidate_id !== "string" ||
        !/^sha256:[0-9a-f]{64}$/.test(identity.candidate_id))) ||
    typeof identity.configuration_sha256 !== "string" ||
    !/^sha256:[0-9a-f]{64}$/.test(identity.configuration_sha256) ||
    !isRecord(limits) ||
    integerLimits.some((key) => !Number.isSafeInteger(limits[key])) ||
    ["default_width", "default_height"].some((key) =>
      limits[key] !== undefined && limits[key] !== null && !Number.isSafeInteger(limits[key])) ||
    typeof limits.supports_references !== "boolean" ||
    typeof limits.supports_editing !== "boolean" ||
    !Array.isArray(limits.supported_operations) ||
    !limits.supported_operations.every((operation) => typeof operation === "string")
  ) throw new Error("The server returned invalid Scene runtime information.");
  if (
    limits.operation_reference_roles !== undefined &&
    (!isRecord(limits.operation_reference_roles) ||
      !Object.values(limits.operation_reference_roles).every(
        (roles) => Array.isArray(roles) && roles.every((role) => typeof role === "string"),
      ))
  ) throw new Error("The server returned invalid Scene runtime information.");
  return value as SceneRuntimeInfo;
}

export async function listSceneGenerations(
  projectId: string,
  sceneId: string,
): Promise<SceneGenerationReceipt[]> {
  const value = await requestJson(
    `/api/projects/${encodeURIComponent(projectId)}/scenes/${encodeURIComponent(sceneId)}/generations`,
  );
  if (!Array.isArray(value)) throw new Error("The server returned an invalid generation history.");
  return value.map(parseDurableGenerationReceipt);
}

function parseDurableGenerationReceipt(value: unknown): SceneGenerationReceipt {
  if (
    !isRecord(value) ||
    value.durable_admission !== true ||
    typeof value.status !== "string" ||
    typeof value.operation_key !== "string"
  ) throw new Error("The server returned an invalid generation receipt.");
  if (
    value.execution_status !== undefined &&
    typeof value.execution_status !== "string"
  ) throw new Error("The server returned an invalid generation receipt.");
  if (
    value.execution_provenance !== undefined &&
    !isRecord(value.execution_provenance)
  ) throw new Error("The server returned an invalid generation receipt.");
  const previewDigest = value.preview_digest;
  const snapshot = parseEffectiveSceneSnapshot(value.effective_scene_snapshot);
  if (
    (previewDigest !== undefined && !isPreviewDigest(previewDigest)) ||
    (snapshot !== null && previewDigest !== undefined && snapshot.snapshot_digest !== previewDigest) ||
    (snapshot !== null && value.scene_id !== undefined && snapshot.scene_id !== value.scene_id) ||
    (snapshot !== null && value.scene_revision_id !== undefined &&
      snapshot.scene_revision_id !== value.scene_revision_id)
  ) throw new Error("The server returned inconsistent effective Scene receipt provenance.");
  let provenance = value.execution_provenance as SceneGenerationProvenance | undefined;
  if (isRecord(value.execution_provenance)) {
    const provenanceDigest = value.execution_provenance.preview_digest;
    const provenanceSnapshot = parseEffectiveSceneSnapshot(
      value.execution_provenance.effective_scene_snapshot,
    );
    if (
      (provenanceDigest !== undefined && !isPreviewDigest(provenanceDigest)) ||
      (previewDigest !== undefined && provenanceDigest !== undefined && provenanceDigest !== previewDigest) ||
      (snapshot !== null && provenanceSnapshot !== null &&
        provenanceSnapshot.snapshot_digest !== snapshot.snapshot_digest)
    ) throw new Error("The server returned inconsistent execution provenance.");
    provenance = {
      ...value.execution_provenance,
      ...(provenanceSnapshot ? { effective_scene_snapshot: provenanceSnapshot } : {}),
    } as SceneGenerationProvenance;
  }
  return {
    ...value,
    ...(isPreviewDigest(previewDigest) ? { preview_digest: previewDigest } : {}),
    ...(snapshot ? { effective_scene_snapshot: snapshot } : {}),
    ...(provenance ? { execution_provenance: provenance } : {}),
    execution_status:
      typeof value.execution_status === "string"
        ? value.execution_status
        : value.status,
  } as SceneGenerationReceipt;
}

export async function getSceneGenerationOperation(
  projectId: string,
  operationKey: string,
  signal?: AbortSignal,
): Promise<SceneGenerationReceipt | { status: "absent" }> {
  const value = await requestJson(
    `/api/projects/${encodeURIComponent(projectId)}/generation-operations/${encodeURIComponent(operationKey)}`,
    { signal },
  );
  if (isRecord(value) && value.status === "absent") return { status: "absent" };
  return parseDurableGenerationReceipt(value);
}

export async function submitSceneGeneration(
  projectId: string,
  sceneId: string,
  csrfToken: string,
  operationKey: string,
  body: string,
): Promise<SceneGenerationReceipt> {
  const value = await requestJson(
    `/api/projects/${encodeURIComponent(projectId)}/scenes/${encodeURIComponent(sceneId)}/generations`,
    {
      method: "POST",
      headers: jsonHeaders(csrfToken, operationKey),
      body,
    },
  );
  return parseDurableGenerationReceipt(value);
}

function sceneOperationTabId(): string {
  const existing = window.sessionStorage.getItem(SCENE_TAB_ID_KEY);
  if (existing) return existing;
  const tabId = crypto.randomUUID();
  window.sessionStorage.setItem(SCENE_TAB_ID_KEY, tabId);
  return tabId;
}

function sceneTabActivityKey(tabId: string): string {
  return `${SCENE_TAB_ACTIVITY_PREFIX}${tabId}`;
}

function markSceneTabActive(tabId: string): void {
  try {
    const activityKey = sceneTabActivityKey(tabId);
    if (hasSceneOperationOwner()) {
      window.localStorage.setItem(activityKey, String(Date.now()));
    } else {
      window.localStorage.removeItem(activityKey);
    }
  } catch {
    // The operation marker remains authoritative if activity metadata cannot be written.
  }
}

function isSceneTabActive(tabId: unknown): boolean {
  if (typeof tabId !== "string" || !tabId) return false;
  try {
    const lastActive = Number(window.localStorage.getItem(sceneTabActivityKey(tabId)));
    return Number.isFinite(lastActive) && Date.now() - lastActive < SCENE_TAB_LEASE_MS;
  } catch {
    return false;
  }
}

/**
 * Marks this tab only while it owns pending session-scoped operation payloads.
 * pagehide clears the lease, pageshow restores it after a cached navigation, and the
 * one-minute expiry covers a browser process that exits without a lifecycle event.
 */
export function registerSceneOperationTab(): () => void {
  let tabId: string | null = null;
  let pageHidden = false;
  const markActive = () => {
    if (pageHidden || !hasSceneOperationOwner()) return;
    try {
      tabId ??= sceneOperationTabId();
      markSceneTabActive(tabId);
    } catch {
      // Operation recovery remains available if this browser cannot store tab metadata.
    }
  };
  let heartbeat: number | null = null;
  const markInactive = () => {
    pageHidden = true;
    if (heartbeat !== null) {
      window.clearInterval(heartbeat);
      heartbeat = null;
    }
    try {
      const inactiveTabId = tabId ?? window.sessionStorage.getItem(SCENE_TAB_ID_KEY);
      if (inactiveTabId) window.localStorage.removeItem(sceneTabActivityKey(inactiveTabId));
    } catch {
      // A stale lease expires without changing any operation payload.
    }
  };
  const startHeartbeat = () => {
    markActive();
    if (heartbeat === null) {
      heartbeat = window.setInterval(markActive, SCENE_TAB_HEARTBEAT_INTERVAL_MS);
    }
  };
  window.addEventListener("pagehide", markInactive);
  window.addEventListener("pageshow", startHeartbeat);
  document.addEventListener("visibilitychange", markActive);
  startHeartbeat();

  return () => {
    window.removeEventListener("pagehide", markInactive);
    window.removeEventListener("pageshow", startHeartbeat);
    document.removeEventListener("visibilitychange", markActive);
    markInactive();
  };
}

function operationKeysFromSession(ownerPrefix: string): Set<string> {
  const keys = new Set<string>();
  for (let index = 0; index < window.sessionStorage.length; index++) {
    const key = window.sessionStorage.key(index);
    if (key?.startsWith(ownerPrefix)) keys.add(key.slice(ownerPrefix.length));
  }
  return keys;
}

function hasSceneOperationOwner(): boolean {
  try {
    return operationKeysFromSession(OPERATION_OWNER_PREFIX).size > 0 ||
      operationKeysFromSession(SCENE_MUTATION_OWNER_PREFIX).size > 0;
  } catch {
    return false;
  }
}

function operationKeysFromLocalStorage(metadataPrefix: string): Set<string> {
  const keys = new Set<string>();
  for (let index = 0; index < window.localStorage.length; index++) {
    const key = window.localStorage.key(index);
    if (key?.startsWith(metadataPrefix)) keys.add(key.slice(metadataPrefix.length));
  }
  return keys;
}

export function readSceneGenerationMarker(projectId: string): SceneGenerationMarker | null {
  try {
    const ownedOperationKeys = operationKeysFromSession(operationOwnerStoragePrefix(projectId));
    // A removed local marker must not let its stale session owner hide other operations.
    for (const operationKey of ownedOperationKeys) {
      if (window.localStorage.getItem(operationStorageKey(projectId, operationKey)) === null) {
        ownedOperationKeys.delete(operationKey);
      }
    }
    const candidateKeys = ownedOperationKeys.size > 0
      ? ownedOperationKeys
      : operationKeysFromLocalStorage(operationStoragePrefix(projectId));
    const markers: SceneGenerationMarker[] = [];
    for (const operationKey of candidateKeys) {
      try {
        if (!operationKey) continue;
        const key = operationStorageKey(projectId, operationKey);
        const raw = window.localStorage.getItem(key);
        const value: unknown = raw === null ? null : JSON.parse(raw);
        if (
          !isRecord(value) ||
          value.project_id !== projectId ||
          typeof value.scene_id !== "string" ||
          !value.scene_id ||
          typeof value.scene_revision_id !== "string" ||
          !value.scene_revision_id ||
          typeof value.operation_key !== "string" ||
          value.operation_key !== operationKey ||
          key !== operationStorageKey(projectId, value.operation_key) ||
          typeof value.created_at !== "string" ||
          Number.isNaN(Date.parse(value.created_at))
        ) continue;
        const hasRequestIdentity =
          value.request_id !== undefined ||
          value.job_id !== undefined ||
          value.request_digest !== undefined;
        if (
          hasRequestIdentity &&
          (
            typeof value.request_id !== "string" ||
            !value.request_id ||
            typeof value.job_id !== "string" ||
            !value.job_id ||
            typeof value.request_digest !== "string" ||
            !/^[0-9a-f]{64}$/.test(value.request_digest)
          )
        ) continue;
        if (
          !ownedOperationKeys.has(operationKey) &&
          isSceneTabActive(value.owner_tab_id)
        ) continue;
        markers.push({
          project_id: value.project_id,
          scene_id: value.scene_id,
          scene_revision_id: value.scene_revision_id,
          operation_key: value.operation_key,
          created_at: value.created_at,
          durable_admission: value.durable_admission === true,
          ...(typeof value.admission_uncertain === "boolean"
            ? { admission_uncertain: value.admission_uncertain }
            : {}),
          ...(value.admission_rejection_status === 422
            ? { admission_rejection_status: 422 as const }
            : {}),
          ...(value.admission_rejection_code === "scene_prompt_review_stale" ||
              value.admission_rejection_code === "scene_preview_stale"
            ? { admission_rejection_code: value.admission_rejection_code }
            : {}),
          ...(typeof value.request_id === "string" ? { request_id: value.request_id } : {}),
          ...(typeof value.job_id === "string" ? { job_id: value.job_id } : {}),
          ...(typeof value.request_digest === "string" && /^[0-9a-f]{64}$/.test(value.request_digest)
            ? { request_digest: value.request_digest }
            : {}),
          ...(isPreviewDigest(value.preview_digest) ? { preview_digest: value.preview_digest } : {}),
        });
      } catch {
        continue;
      }
    }
    markers.sort((first, second) => Date.parse(second.created_at) - Date.parse(first.created_at));
    return markers[0] ?? null;
  } catch {
    return null;
  }
}

/** Save a recovery marker without discarding the prior same-key record on failure. */
export function writeSceneGenerationOperation(
  marker: SceneGenerationMarker,
  body: string,
): void {
  const stored: StoredSceneGeneration = { ...marker, body };
  const payloadKey = payloadStorageKey(marker);
  const ownerKey = operationOwnerStorageKey(marker.project_id, marker.operation_key);
  const markerKey = operationStorageKey(marker.project_id, marker.operation_key);
  let previous: {
    payload: string | null;
    owner: string | null;
    marker: string | null;
  };
  try {
    previous = {
      payload: window.sessionStorage.getItem(payloadKey),
      owner: window.sessionStorage.getItem(ownerKey),
      marker: window.localStorage.getItem(markerKey),
    };
  } catch (error) {
    throw new Error("The exact request could not be saved for recovery; nothing was submitted.", {
      cause: error,
    });
  }
  try {
    const ownerTabId = sceneOperationTabId();
    window.sessionStorage.setItem(payloadKey, JSON.stringify(stored));
    window.sessionStorage.setItem(ownerKey, "1");
    window.localStorage.setItem(markerKey, JSON.stringify({ ...marker, owner_tab_id: ownerTabId }));
    markSceneTabActive(ownerTabId);
  } catch (error) {
    let restoreError: unknown;
    for (const [storage, key, value] of [
      [window.sessionStorage, payloadKey, previous.payload],
      [window.sessionStorage, ownerKey, previous.owner],
      [window.localStorage, markerKey, previous.marker],
    ] as const) {
      try {
        if (value === null) storage.removeItem(key);
        else storage.setItem(key, value);
      } catch (cause) {
        restoreError ??= cause;
      }
    }
    throw new Error("The exact request could not be saved for recovery; nothing was submitted.", {
      cause: restoreError ?? error,
    });
  }
}

export function readSceneGenerationPayload(
  marker: SceneGenerationMarker,
): StoredSceneGeneration | null {
  try {
    const raw = window.sessionStorage.getItem(payloadStorageKey(marker));
    const value: unknown = raw === null ? null : JSON.parse(raw);
    if (
      !isRecord(value) ||
      value.project_id !== marker.project_id ||
      value.scene_id !== marker.scene_id ||
      value.scene_revision_id !== marker.scene_revision_id ||
      value.operation_key !== marker.operation_key ||
      typeof value.body !== "string"
    ) return null;
    const payload: unknown = JSON.parse(value.body);
    if (
      !isRecord(payload) ||
      payload.scene_revision_id !== marker.scene_revision_id ||
      !isPreviewDigest(payload.preview_digest) ||
      (marker.preview_digest !== undefined && marker.preview_digest !== payload.preview_digest)
    ) return null;
    return { ...marker, body: value.body };
  } catch {
    return null;
  }
}

export function markSceneGenerationAdmitted(
  marker: SceneGenerationMarker,
  receipt: SceneGenerationReceipt,
): SceneGenerationMarker {
  if (
    receipt.operation_key !== marker.operation_key ||
    receipt.project_id !== marker.project_id ||
    receipt.scene_id !== marker.scene_id ||
    receipt.scene_revision_id !== marker.scene_revision_id ||
    typeof receipt.request_id !== "string" ||
    !receipt.request_id ||
    typeof receipt.job_id !== "string" ||
    !receipt.job_id ||
    typeof receipt.request_digest !== "string" ||
    !/^[0-9a-f]{64}$/.test(receipt.request_digest) ||
    !isPreviewDigest(receipt.preview_digest) ||
    receipt.effective_scene_snapshot?.snapshot_digest !== receipt.preview_digest
  ) return marker;
  const admitted = {
    ...marker,
    durable_admission: true,
    admission_uncertain: false,
    admission_rejection_status: undefined,
    admission_rejection_code: undefined,
    request_id: receipt.request_id,
    job_id: receipt.job_id,
    request_digest: receipt.request_digest,
    preview_digest: marker.preview_digest ?? receipt.preview_digest,
  };
  try {
    const key = operationStorageKey(marker.project_id, marker.operation_key);
    const raw = window.localStorage.getItem(key);
    const stored: unknown = raw === null ? null : JSON.parse(raw);
    if (
      !isRecord(stored) ||
      stored.operation_key !== marker.operation_key ||
      stored.project_id !== marker.project_id ||
      stored.scene_id !== marker.scene_id ||
      stored.scene_revision_id !== marker.scene_revision_id ||
      (typeof stored.request_id === "string" && stored.request_id !== receipt.request_id) ||
      (typeof stored.job_id === "string" && stored.job_id !== receipt.job_id) ||
      (typeof stored.request_digest === "string" && stored.request_digest !== receipt.request_digest)
    ) return marker;
    window.localStorage.setItem(
      key,
      JSON.stringify({ ...stored, ...admitted, durable_admission: true }),
    );
    return admitted;
  } catch {
    return marker;
  }
}

/** Removes the saved request body or replaces it with a marker-only record. */
export function clearSceneGenerationPayload(marker: SceneGenerationMarker): boolean {
  const key = payloadStorageKey(marker);
  let cleared = false;
  try {
    window.sessionStorage.removeItem(key);
    cleared = true;
  } catch {
    try {
      window.sessionStorage.setItem(key, JSON.stringify(marker));
      cleared = true;
    } catch {
      // The caller can remove the matching operation record to prevent replay after reload.
    }
  }
  try {
    markSceneTabActive(sceneOperationTabId());
  } catch {
    // Session storage may be unavailable even when browser-local recovery data remains readable.
  }
  return cleared;
}

/** Removes a matching operation record when its saved payload cannot be cleared. */
export function clearSceneGenerationOperationMarker(marker: SceneGenerationMarker): boolean {
  try {
    const key = operationStorageKey(marker.project_id, marker.operation_key);
    const raw = window.localStorage.getItem(key);
    const stored: unknown = raw === null ? null : JSON.parse(raw);
    if (
      !isRecord(stored) ||
      stored.project_id !== marker.project_id ||
      stored.scene_id !== marker.scene_id ||
      stored.scene_revision_id !== marker.scene_revision_id ||
      stored.operation_key !== marker.operation_key ||
      stored.created_at !== marker.created_at ||
      (stored.request_id !== undefined && stored.request_id !== marker.request_id) ||
      (stored.job_id !== undefined && stored.job_id !== marker.job_id) ||
      (stored.request_digest !== undefined && stored.request_digest !== marker.request_digest)
    ) return false;
    window.localStorage.removeItem(key);
    return true;
  } catch {
    return false;
  }
}

export function clearSceneGenerationOperation(marker: SceneGenerationMarker): void {
  try {
    window.sessionStorage.removeItem(payloadStorageKey(marker));
    window.sessionStorage.removeItem(operationOwnerStorageKey(marker.project_id, marker.operation_key));
    const key = operationStorageKey(marker.project_id, marker.operation_key);
    const raw = window.localStorage.getItem(key);
    const stored: unknown = raw === null ? null : JSON.parse(raw);
    if (isRecord(stored) && stored.operation_key === marker.operation_key) {
      window.localStorage.removeItem(key);
    }
  } catch {
    // Keep the marker when browser storage cannot confirm that it was cleared.
  }
}

export function readSceneMutationMarker(projectId: string): SceneMutationMarker | null {
  try {
    const ownedOperationKeys = operationKeysFromSession(sceneMutationOwnerStoragePrefix(projectId));
    const candidateKeys = ownedOperationKeys.size > 0
      ? ownedOperationKeys
      : operationKeysFromLocalStorage(sceneMutationStoragePrefix(projectId));
    const markers: SceneMutationMarker[] = [];
    for (const operationKey of candidateKeys) {
      try {
        if (!operationKey) continue;
        const key = sceneMutationStorageKey(projectId, operationKey);
        const raw = window.localStorage.getItem(key);
        const value: unknown = raw === null ? null : JSON.parse(raw);
        if (
          !isRecord(value) ||
          value.project_id !== projectId ||
          (value.scene_id !== null && typeof value.scene_id !== "string") ||
          (value.operation_kind !== "create" && value.operation_kind !== "revise") ||
          typeof value.operation_key !== "string" ||
          value.operation_key !== operationKey ||
          key !== sceneMutationStorageKey(projectId, value.operation_key) ||
          typeof value.created_at !== "string" ||
          Number.isNaN(Date.parse(value.created_at)) ||
          typeof value.has_generation_continuation !== "boolean"
        ) continue;
        if (
          !ownedOperationKeys.has(operationKey) &&
          isSceneTabActive(value.owner_tab_id)
        ) continue;
        markers.push(value as SceneMutationMarker);
      } catch {
        continue;
      }
    }
    markers.sort((first, second) => Date.parse(second.created_at) - Date.parse(first.created_at));
    return markers[0] ?? null;
  } catch {
    return null;
  }
}

export function writeSceneMutationOperation(
  marker: SceneMutationMarker,
  body: string,
  continuation: SceneSaveContinuation | null,
): void {
  const stored: StoredSceneMutation = { ...marker, body, continuation };
  try {
    const ownerTabId = sceneOperationTabId();
    window.sessionStorage.setItem(sceneMutationPayloadStorageKey(marker), JSON.stringify(stored));
    window.sessionStorage.setItem(sceneMutationOwnerStorageKey(marker.project_id, marker.operation_key), "1");
    window.localStorage.setItem(
      sceneMutationStorageKey(marker.project_id, marker.operation_key),
      JSON.stringify({ ...marker, owner_tab_id: ownerTabId }),
    );
    markSceneTabActive(ownerTabId);
  } catch (error) {
    try {
      window.sessionStorage.removeItem(sceneMutationPayloadStorageKey(marker));
      window.sessionStorage.removeItem(sceneMutationOwnerStorageKey(marker.project_id, marker.operation_key));
      markSceneTabActive(sceneOperationTabId());
    } catch { /* Storage may be unavailable in restricted browser contexts. */ }
    throw new Error("The exact Scene save could not be saved for recovery; nothing was submitted.", {
      cause: error,
    });
  }
}

export function readSceneMutationPayload(
  marker: SceneMutationMarker,
): StoredSceneMutation | null {
  try {
    const raw = window.sessionStorage.getItem(sceneMutationPayloadStorageKey(marker));
    const value: unknown = raw === null ? null : JSON.parse(raw);
    if (
      !isRecord(value) ||
      value.project_id !== marker.project_id ||
      value.scene_id !== marker.scene_id ||
      value.operation_kind !== marker.operation_kind ||
      value.operation_key !== marker.operation_key ||
      typeof value.body !== "string" ||
      (value.continuation !== null && !isSceneSaveContinuation(value.continuation))
    ) return null;
    const body: unknown = JSON.parse(value.body);
    if (!isRecord(body)) return null;
    return {
      ...marker,
      body: value.body,
      continuation: value.continuation as SceneSaveContinuation | null,
    };
  } catch {
    return null;
  }
}

export function clearSceneMutationOperation(marker: SceneMutationMarker): void {
  try {
    window.sessionStorage.removeItem(sceneMutationPayloadStorageKey(marker));
    window.sessionStorage.removeItem(sceneMutationOwnerStorageKey(marker.project_id, marker.operation_key));
    const key = sceneMutationStorageKey(marker.project_id, marker.operation_key);
    const raw = window.localStorage.getItem(key);
    const stored: unknown = raw === null ? null : JSON.parse(raw);
    if (isRecord(stored) && stored.operation_key === marker.operation_key) {
      window.localStorage.removeItem(key);
    }
  } catch {
    // Keep the marker when storage cannot confirm that both records were cleared.
  }
}

function operationStoragePrefix(projectId: string): string {
  return `${OPERATION_PREFIX}${projectId}.`;
}

function operationOwnerStoragePrefix(projectId: string): string {
  return `${OPERATION_OWNER_PREFIX}${projectId}.`;
}

function operationOwnerStorageKey(projectId: string, operationKey: string): string {
  return `${operationOwnerStoragePrefix(projectId)}${operationKey}`;
}

function sceneMutationStoragePrefix(projectId: string): string {
  return `${SCENE_MUTATION_PREFIX}${projectId}.`;
}

function sceneMutationOwnerStoragePrefix(projectId: string): string {
  return `${SCENE_MUTATION_OWNER_PREFIX}${projectId}.`;
}

function sceneMutationOwnerStorageKey(projectId: string, operationKey: string): string {
  return `${sceneMutationOwnerStoragePrefix(projectId)}${operationKey}`;
}

function sceneMutationStorageKey(projectId: string, operationKey: string): string {
  return `${sceneMutationStoragePrefix(projectId)}${operationKey}`;
}

function sceneMutationPayloadStorageKey(marker: SceneMutationMarker): string {
  return `${SCENE_MUTATION_PAYLOAD_PREFIX}${marker.project_id}.${marker.operation_key}`;
}

function isSceneSaveContinuation(value: unknown): value is SceneSaveContinuation {
  if (!isRecord(value)) return false;
  return (
    typeof value.operation_key === "string" &&
    (value.prompt_override === null || typeof value.prompt_override === "string") &&
    (value.seed === null || typeof value.seed === "number") &&
    typeof value.width === "number" &&
    typeof value.height === "number"
  );
}

function operationStorageKey(projectId: string, operationKey: string): string {
  return `${operationStoragePrefix(projectId)}${operationKey}`;
}

function payloadStorageKey(marker: SceneGenerationMarker): string {
  return `${PAYLOAD_PREFIX}${marker.project_id}.${marker.operation_key}`;
}

function unwrapSceneEnvelope(value: unknown): SceneEnvelope {
  if (!isRecord(value)) {
    throw new Error("The server returned an invalid Scene.");
  }
  const scene = unwrapScene(value.scene);
  return {
    scene,
    revision: unwrapSceneRevision(value.revision),
    ...scenePreviewFields(value),
  };
}

function unwrapScene(value: unknown): Scene {
  if (
    !isRecord(value) ||
    typeof value.scene_id !== "string" ||
    typeof value.project_id !== "string" ||
    typeof value.created_at !== "string" ||
    typeof value.current_revision_id !== "string"
  ) throw new Error("The server returned an invalid Scene identity.");
  return value as Scene;
}

function unwrapSceneRevision(value: unknown): SceneRevision {
  if (
    !isRecord(value) ||
    typeof value.revision_id !== "string" ||
    typeof value.scene_id !== "string" ||
    typeof value.project_id !== "string" ||
    typeof value.revision_number !== "number" ||
    typeof value.created_at !== "string" ||
    typeof value.snapshot_digest !== "string" ||
    !isRecord(value.character_binding)
  ) throw new Error("The server returned an invalid SceneRevision.");
  const fields = ["activity", "location", "camera", "lighting", "mood"] as const;
  const normalizedFields = Object.fromEntries(
    fields.map((field) => [field, typeof value[field] === "string" ? value[field] : ""]),
  ) as SceneFields;
  return {
    ...(value as unknown as Omit<SceneRevision, keyof SceneFields>),
    ...normalizedFields,
    character_binding: value.character_binding as SceneRevision["character_binding"],
    predecessor_revision_id:
      typeof value.predecessor_revision_id === "string" ? value.predecessor_revision_id : null,
    parent_scene_id: typeof value.parent_scene_id === "string" ? value.parent_scene_id : null,
    activity_state: sceneFieldState(value.activity_state, value.activity),
    location_state: sceneFieldState(value.location_state, value.location),
    camera_state: sceneFieldState(value.camera_state, value.camera),
    lighting_state: sceneFieldState(value.lighting_state, value.lighting),
    mood_state: sceneFieldState(value.mood_state, value.mood),
  };
}

function sceneFieldState(value: unknown, fieldValue: unknown): SceneFieldState {
  if (value === "inherit" || value === "replace" || value === "clear") return value;
  return typeof fieldValue === "string" ? "replace" : "inherit";
}

export type GenerationBatchSlot = SceneGenerationReceipt & { slot_id: string; ordinal: number };
export type GenerationBatch = {
  batch_id: string;
  project_id: string;
  operation_key: string;
  slots: GenerationBatchSlot[];
};
export type GenerationBatchItem = SceneGenerationPayload & { scene_id: string };

function parseGenerationBatch(value: unknown): GenerationBatch {
  if (!isRecord(value) || typeof value.batch_id !== "string" ||
      typeof value.project_id !== "string" || typeof value.operation_key !== "string" ||
      !Array.isArray(value.slots)) throw new Error("Invalid batch receipt.");
  const slots = value.slots.map((slot: unknown) => {
    if (!isRecord(slot) || typeof slot.slot_id !== "string" ||
        !Number.isInteger(slot.ordinal)) throw new Error("Invalid batch slot receipt.");
    return { ...parseDurableGenerationReceipt(slot), slot_id: slot.slot_id,
      ordinal: slot.ordinal as number };
  });
  return { batch_id: value.batch_id, project_id: value.project_id,
    operation_key: value.operation_key, slots };
}

export async function listGenerationBatches(projectId: string): Promise<GenerationBatch[]> {
  const value = await requestJson(`/api/projects/${encodeURIComponent(projectId)}/generation-batches`);
  if (!isRecord(value) || !Array.isArray(value.batches)) throw new Error("Invalid batch history.");
  const batches = value.batches.map(parseGenerationBatch);
  if (batches.some((batch) => batch.project_id !== projectId)) throw new Error("Batch project mismatch.");
  return batches;
}

export async function getGenerationBatchOperation(projectId: string, key: string): Promise<GenerationBatch | null> {
  const value = await requestJson(`/api/projects/${encodeURIComponent(projectId)}/generation-batches/operations/${encodeURIComponent(key)}`);
  if (isRecord(value) && value.status === "absent") return null;
  const batch = parseGenerationBatch(value);
  if (batch.project_id !== projectId || batch.operation_key !== key) throw new Error("Batch operation identity mismatch.");
  return batch;
}

export async function submitGenerationBatch(projectId: string, csrfToken: string, key: string, body: string): Promise<GenerationBatch> {
  const batch = parseGenerationBatch(await requestJson(`/api/projects/${encodeURIComponent(projectId)}/generation-batches`, {
    method: "POST", headers: jsonHeaders(csrfToken, key), body,
  }));
  if (batch.project_id !== projectId || batch.operation_key !== key) throw new Error("Batch operation identity mismatch.");
  return batch;
}

export async function recoverGenerationBatchOperation(projectId: string, csrfToken: string, key: string): Promise<
  { status: "accepted"; batch: GenerationBatch } |
  { status: "discarded"; project_id: string; operation_key: string }
> {
  const value = await requestJson(
    `/api/projects/${encodeURIComponent(projectId)}/generation-batches/recover`,
    { method: "POST", headers: jsonHeaders(csrfToken, key) },
  );
  if (!isRecord(value)) throw new Error("Invalid batch recovery response.");
  if (value.status === "accepted") {
    const batch = parseGenerationBatch(value.batch);
    if (batch.project_id !== projectId || batch.operation_key !== key) {
      throw new Error("Batch recovery identity mismatch.");
    }
    if (!batch.batch_id.trim() || batch.slots.length === 0) {
      throw new Error("Invalid batch recovery response.");
    }
    return { status: "accepted", batch };
  }
  if (value.status === "discarded" && value.project_id === projectId && value.operation_key === key) {
    return { status: "discarded", project_id: projectId, operation_key: key };
  }
  throw new Error("Invalid batch recovery response.");
}

export async function controlGenerationJob(projectId: string, csrfToken: string,
  receipt: SceneGenerationReceipt, action: "cancel" | "retry" | "priority",
  priority?: "normal" | "elevated"): Promise<SceneGenerationReceipt> {
  if (!receipt.job_id) throw new Error("The job has not been admitted.");
  const updated = parseDurableGenerationReceipt(await requestJson(
    `/api/projects/${encodeURIComponent(projectId)}/generation-jobs/${encodeURIComponent(receipt.job_id)}/${action}`, {
      method: "POST", headers: jsonHeaders(csrfToken),
      body: JSON.stringify({ attempt_id: receipt.attempt_id ?? null,
        execution_status: receipt.execution_status ?? receipt.status, ...(priority ? { priority } : {}) }),
    }));
  if (updated.project_id !== projectId || updated.job_id !== receipt.job_id) throw new Error("Job identity mismatch.");
  return updated;
}

export function generationStatus(receipt: SceneGenerationReceipt): string {
  const status = receipt.execution_status ?? receipt.status;
  return status === "canceled" && receipt.settled !== true
    ? "Cancellation requested; waiting for termination and resource settlement" : status;
}
