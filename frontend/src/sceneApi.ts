import { characterList, revisionList } from "./characterApi";
import type { CharacterRevision, CharacterSummary } from "./characterApi";

export type SceneFields = {
  activity: string;
  location: string;
  camera: string;
  lighting: string;
  mood: string;
};

export type Scene = {
  scene_id: string;
  project_id: string;
  created_at: string;
  current_revision_id: string;
};

export type SceneRevision = SceneFields & {
  revision_id: string;
  scene_id: string;
  project_id: string;
  revision_number: number;
  predecessor_revision_id: string | null;
  character_binding: {
    project_id: string;
    character_id: string;
    revision_id: string;
    revision_digest: string;
  };
  created_at: string;
  snapshot_digest: string;
};

export type SceneEnvelope = {
  scene: Scene;
  revision: SceneRevision;
  compiled_prompt: string;
};

export type SceneRevisionEnvelope = {
  revision: SceneRevision;
  compiled_prompt: string;
};

export type SceneGenerationPayload = {
  scene_revision_id: string;
  prompt_override: string | null;
  seed: number | null;
  width: number;
  height: number;
};

export type SceneGenerationReceipt = {
  durable_admission?: boolean;
  status: string;
  project_id?: string;
  scene_id?: string;
  scene_revision_id?: string;
  request_id?: string;
  job_id?: string;
  artifact_id?: string | null;
  compiled_prompt?: string;
  prompt_override?: string | null;
  effective_prompt?: string;
  seed?: number | null;
  width?: number;
  height?: number;
};

export type SceneGenerationMarker = {
  project_id: string;
  scene_id: string;
  scene_revision_id: string;
  operation_key: string;
  created_at: string;
};

export type StoredSceneGeneration = SceneGenerationMarker & {
  body: string;
};

const OPERATION_PREFIX = "media-generation.scene-generation-operation.";
const PAYLOAD_PREFIX = "media-generation.scene-generation-payload.";

export class SceneApiError extends Error {
  constructor(message: string, readonly status: number) {
    super(message);
    this.name = "SceneApiError";
  }
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

async function requestJson(path: string, init: RequestInit = {}): Promise<unknown> {
  const response = await fetch(path, { credentials: "same-origin", ...init });
  if (!response.ok) {
    const body = (await response.json().catch(() => null)) as { detail?: string } | null;
    throw new SceneApiError(body?.detail ?? `Request failed (${response.status})`, response.status);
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
  if (!isRecord(value) || typeof value.compiled_prompt !== "string") {
    throw new Error("The server returned an invalid Scene revision.");
  }
  return {
    revision: unwrapSceneRevision(value.revision),
    compiled_prompt: value.compiled_prompt,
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

export async function listSceneGenerations(
  projectId: string,
  sceneId: string,
): Promise<SceneGenerationReceipt[]> {
  const value = await requestJson(
    `/api/projects/${encodeURIComponent(projectId)}/scenes/${encodeURIComponent(sceneId)}/generations`,
  );
  if (!Array.isArray(value)) throw new Error("The server returned an invalid generation history.");
  return value.map((item) => item as SceneGenerationReceipt);
}

export async function getSceneGenerationOperation(
  projectId: string,
  operationKey: string,
): Promise<SceneGenerationReceipt | { status: "absent" }> {
  const value = await requestJson(
    `/api/projects/${encodeURIComponent(projectId)}/generation-operations/${encodeURIComponent(operationKey)}`,
  );
  if (!isRecord(value)) throw new Error("The server returned an invalid generation receipt.");
  return value as SceneGenerationReceipt | { status: "absent" };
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
  if (!isRecord(value)) throw new Error("The server returned an invalid generation receipt.");
  return value as SceneGenerationReceipt;
}

export function readSceneGenerationMarker(projectId: string): SceneGenerationMarker | null {
  try {
    const prefix = operationStoragePrefix(projectId);
    const markers: SceneGenerationMarker[] = [];
    for (let index = 0; index < window.localStorage.length; index++) {
      const key = window.localStorage.key(index);
      if (!key?.startsWith(prefix)) continue;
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
        !value.operation_key ||
        key !== operationStorageKey(projectId, value.operation_key) ||
        typeof value.created_at !== "string" ||
        Number.isNaN(Date.parse(value.created_at))
      ) continue;
      markers.push({
        project_id: value.project_id,
        scene_id: value.scene_id,
        scene_revision_id: value.scene_revision_id,
        operation_key: value.operation_key,
        created_at: value.created_at,
      });
    }
    markers.sort((first, second) => Date.parse(second.created_at) - Date.parse(first.created_at));
    return markers.find((marker) => readSceneGenerationPayload(marker) !== null) ?? markers[0] ?? null;
  } catch {
    return null;
  }
}

export function writeSceneGenerationOperation(
  marker: SceneGenerationMarker,
  body: string,
): void {
  const stored: StoredSceneGeneration = { ...marker, body };
  try {
    window.sessionStorage.setItem(payloadStorageKey(marker), JSON.stringify(stored));
    window.localStorage.setItem(operationStorageKey(marker.project_id, marker.operation_key), JSON.stringify(marker));
  } catch (error) {
    try {
      window.sessionStorage.removeItem(payloadStorageKey(marker));
    } catch { /* Browser storage can be unavailable in restricted contexts. */ }
    throw new Error("The exact request could not be saved for recovery; nothing was submitted.", {
      cause: error,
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
    if (!isRecord(payload) || payload.scene_revision_id !== marker.scene_revision_id) return null;
    return { ...marker, body: value.body };
  } catch {
    return null;
  }
}

export function clearSceneGenerationOperation(marker: SceneGenerationMarker): void {
  try {
    window.sessionStorage.removeItem(payloadStorageKey(marker));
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

function operationStoragePrefix(projectId: string): string {
  return `${OPERATION_PREFIX}${projectId}.`;
}

function operationStorageKey(projectId: string, operationKey: string): string {
  return `${operationStoragePrefix(projectId)}${operationKey}`;
}

function payloadStorageKey(marker: SceneGenerationMarker): string {
  return `${PAYLOAD_PREFIX}${marker.project_id}.${marker.operation_key}`;
}

function unwrapSceneEnvelope(value: unknown): SceneEnvelope {
  if (!isRecord(value) || typeof value.compiled_prompt !== "string") {
    throw new Error("The server returned an invalid Scene.");
  }
  const scene = unwrapScene(value.scene);
  return {
    scene,
    revision: unwrapSceneRevision(value.revision),
    compiled_prompt: value.compiled_prompt,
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
  };
}
