export type CharacterSummary = {
  character_id: string;
  name: string;
  created_at: string;
  current_revision_id: string;
};

export type CharacterAttribute = {
  key: string;
  value: string;
  locked: boolean;
};

export type ImagePreprocessing = {
  crop: { x: number; y: number; width: number; height: number };
  rotation_degrees: 0 | 90 | 180 | 270;
  flip_horizontal: boolean;
};

export type ProjectReference = {
  artifact_id: string;
  media_type: string;
  format: string;
  width: number;
  height: number;
  file_size: number;
  sha256: string;
  created_at: string;
};

export type CharacterReference = {
  artifact_id: string;
  label: string;
  role: "reference";
  preprocessing: ImagePreprocessing;
  publication_project_id?: string;
  artifact_digest?: string;
};

export type CharacterRevisionReference = Omit<CharacterReference, "role"> & {
  role: "reference" | "source";
};

export type CharacterRevisionSummary = {
  revision_id: string;
  character_id: string;
  revision_number: number;
  predecessor_revision_id: string | null;
  created_at: string;
  snapshot_digest?: string;
};

export type CharacterRevision = CharacterRevisionSummary & {
  creation_project_id: string;
  attributes: CharacterAttribute[];
  references: CharacterRevisionReference[];
};

export type CharacterOperationKind = "create" | "revise";

export type CharacterAnalysisCapability = {
  enabled: boolean;
  response_contract: string;
};

export type CharacterAnalysisReferenceInput = {
  artifact_id: string;
  sha256: string;
};

export type CharacterAnalysisStartRequest = {
  session_id: string;
  character_id: string | null;
  expected_current_revision_id: string | null;
  references: CharacterAnalysisReferenceInput[];
};

export type CharacterAnalysisStartResult = {
  status: "queued" | "replayed" | "partial";
  job_ids: string[];
  reason?: string;
};

export type CharacterAnalysisTrait = {
  key: string;
  value: string;
  observation: string;
  uncertainty_note: string;
};

export type CharacterAnalysisReferenceResult = {
  artifact_id: string;
  content_sha256: string;
  status: string;
  job_id?: string;
  traits: CharacterAnalysisTrait[];
  error?: string;
};

export type CharacterAnalysisObservation = {
  reference_id: string;
  content_sha256: string;
  observation: string;
  uncertainty_note: string;
};

export type CharacterAnalysisAlternative = {
  value: string;
  observations: CharacterAnalysisObservation[];
};

export type CharacterAnalysisSuggestion = {
  key: string;
  alternatives: CharacterAnalysisAlternative[];
  conflict: boolean;
};

export type CharacterAnalysisSession = {
  status: string;
  operation_key: string | null;
  configuration_matches: boolean;
  target_is_current: boolean;
  accepted_jobs: CharacterAnalysisAcceptedJob[];
  references: CharacterAnalysisReferenceResult[];
  suggestions: CharacterAnalysisSuggestion[];
};

export type CharacterAnalysisAcceptedJob = {
  job_id: string;
  status: string;
  cancellation_settled: boolean;
};

export type CharacterAnalysisPendingStart = {
  idempotency_key: string;
  references: CharacterAnalysisReferenceInput[];
  uncertain: boolean;
};

/** Session storage keeps one recoverable analysis marker per Project, without model output. */
export type CharacterAnalysisSessionMarker = {
  project_id: string;
  session_id: string;
  character_id: string | null;
  expected_current_revision_id: string | null;
  last_start_operation_key: string | null;
  pending_start: CharacterAnalysisPendingStart | null;
  pending_discard: boolean;
};

/** The previous single-Project key is read and migrated when its Project opens. */
export const CHARACTER_ANALYSIS_SESSION_STORAGE_KEY = "media-generation.character-analysis.active";

function characterAnalysisSessionStorageKey(projectId: string): string {
  return `${CHARACTER_ANALYSIS_SESSION_STORAGE_KEY}.${encodeURIComponent(projectId)}`;
}

export function newCharacterAnalysisSessionMarker(
  projectId: string,
  characterId: string | null,
  expectedCurrentRevisionId: string | null,
): CharacterAnalysisSessionMarker {
  return {
    project_id: projectId,
    session_id: crypto.randomUUID(),
    character_id: characterId,
    expected_current_revision_id: expectedCurrentRevisionId,
    last_start_operation_key: null,
    pending_start: null,
    pending_discard: false,
  };
}

export function getOrCreateCharacterAnalysisSessionMarker(
  projectId: string,
  characterId: string | null,
  expectedCurrentRevisionId: string | null,
): CharacterAnalysisSessionMarker | null {
  try {
    const projectKey = characterAnalysisSessionStorageKey(projectId);
    const storedMarkers = [
      { key: projectKey, raw: window.sessionStorage.getItem(projectKey), legacy: false },
      {
        key: CHARACTER_ANALYSIS_SESSION_STORAGE_KEY,
        raw: window.sessionStorage.getItem(CHARACTER_ANALYSIS_SESSION_STORAGE_KEY),
        legacy: true,
      },
    ];
    for (const stored of storedMarkers) {
      if (stored.raw === null) continue;
      const marker = parseCharacterAnalysisSessionMarker(JSON.parse(stored.raw));
      if (marker?.project_id !== projectId) continue;
      const hasAcceptedOrUncertainWork = Boolean(
        marker.last_start_operation_key || marker.pending_start || marker.pending_discard,
      );
      if (
        hasAcceptedOrUncertainWork ||
        (marker.character_id === characterId &&
          marker.expected_current_revision_id === expectedCurrentRevisionId)
      ) {
        if (stored.legacy) {
          window.sessionStorage.setItem(projectKey, JSON.stringify(marker));
          window.sessionStorage.removeItem(CHARACTER_ANALYSIS_SESSION_STORAGE_KEY);
        }
        return marker;
      }
    }
    const marker = newCharacterAnalysisSessionMarker(projectId, characterId, expectedCurrentRevisionId);
    window.sessionStorage.setItem(projectKey, JSON.stringify(marker));
    return marker;
  } catch {
    return null;
  }
}

export function writeCharacterAnalysisSessionMarker(marker: CharacterAnalysisSessionMarker): boolean {
  try {
    window.sessionStorage.setItem(
      characterAnalysisSessionStorageKey(marker.project_id),
      JSON.stringify(marker),
    );
    const legacyRaw = window.sessionStorage.getItem(CHARACTER_ANALYSIS_SESSION_STORAGE_KEY);
    if (legacyRaw !== null) {
      const legacyMarker = parseCharacterAnalysisSessionMarker(JSON.parse(legacyRaw));
      if (legacyMarker?.project_id === marker.project_id) {
        window.sessionStorage.removeItem(CHARACTER_ANALYSIS_SESSION_STORAGE_KEY);
      }
    }
    return true;
  } catch {
    return false;
  }
}

export async function getCharacterAnalysisCapability(
  projectId: string,
): Promise<CharacterAnalysisCapability> {
  const value = await characterAnalysisJson(
    `/api/projects/${encodeURIComponent(projectId)}/character-analysis/capability`,
  );
  if (!isRecord(value) || typeof value.enabled !== "boolean" || typeof value.response_contract !== "string") {
    throw new Error("The server returned an invalid character-analysis capability.");
  }
  return { enabled: value.enabled, response_contract: value.response_contract };
}

export async function startCharacterAnalysis(
  projectId: string,
  request: CharacterAnalysisStartRequest,
  idempotencyKey: string,
  csrfToken: string,
): Promise<CharacterAnalysisStartResult> {
  const response = await fetch(
    `/api/projects/${encodeURIComponent(projectId)}/character-analysis`,
    {
      method: "POST",
      credentials: "same-origin",
      headers: {
        "Content-Type": "application/json",
        "X-CSRF-Token": csrfToken,
        "Idempotency-Key": idempotencyKey,
      },
      body: JSON.stringify(request),
    },
  );
  if (!response.ok) throw await characterAnalysisResponseError(response);
  const value: unknown = await response.json();
  if (
    !isRecord(value) ||
    !(value.status === "queued" || value.status === "replayed" || value.status === "partial") ||
    !Array.isArray(value.job_ids) ||
    !value.job_ids.every((jobId) => typeof jobId === "string")
  ) {
    throw new Error("The server returned an invalid character-analysis start result.");
  }
  return {
    status: value.status,
    job_ids: value.job_ids,
    ...(typeof value.reason === "string" ? { reason: value.reason } : {}),
  };
}

export async function cancelCharacterAnalysisJob(
  projectId: string,
  jobId: string,
  csrfToken: string,
): Promise<string> {
  const response = await fetch(
    `/api/projects/${encodeURIComponent(projectId)}/character-analysis/jobs/${encodeURIComponent(jobId)}/cancel`,
    {
      method: "POST",
      credentials: "same-origin",
      headers: { "X-CSRF-Token": csrfToken },
    },
  );
  if (!response.ok) throw await characterAnalysisResponseError(response);
  const value: unknown = await response.json();
  if (
    !isRecord(value) ||
    typeof value.status !== "string" ||
    !new Set([
      "acknowledged",
      "requested",
      "too_late",
      "claim_mismatch",
      "not_found",
      "preflight_blocked",
    ]).has(value.status)
  ) {
    throw new Error("The server returned an invalid cancellation result.");
  }
  return value.status;
}

export async function getCharacterAnalysisSession(
  projectId: string,
  sessionId: string,
  operationKey: string | null,
): Promise<CharacterAnalysisSession> {
  const query = operationKey === null
    ? ""
    : `?operation_key=${encodeURIComponent(operationKey)}`;
  const value = await characterAnalysisJson(
    `/api/projects/${encodeURIComponent(projectId)}/character-analysis/sessions/${encodeURIComponent(sessionId)}${query}`,
  );
  return parseCharacterAnalysisSession(value);
}

export class CharacterAnalysisApiError extends Error {
  constructor(
    message: string,
    readonly status: number,
    readonly accepted?: boolean,
  ) {
    super(message);
    this.name = "CharacterAnalysisApiError";
  }
}

async function characterAnalysisJson(path: string): Promise<unknown> {
  const response = await fetch(path, { credentials: "same-origin" });
  if (!response.ok) throw await characterAnalysisResponseError(response);
  return response.json();
}

async function characterAnalysisResponseError(response: Response): Promise<CharacterAnalysisApiError> {
  const body: unknown = await response.json().catch(() => null);
  const detail = isRecord(body) && typeof body.detail === "string" ? body.detail : undefined;
  const accepted = isRecord(body) && typeof body.accepted === "boolean" ? body.accepted : undefined;
  return new CharacterAnalysisApiError(
    detail ?? `Request failed (${response.status})`,
    response.status,
    accepted,
  );
}

function parseCharacterAnalysisSessionMarker(value: unknown): CharacterAnalysisSessionMarker | null {
  if (
    !isRecord(value) ||
    typeof value.project_id !== "string" ||
    typeof value.session_id !== "string" ||
    !value.session_id ||
    !(value.character_id === null || typeof value.character_id === "string") ||
    !(value.expected_current_revision_id === null || typeof value.expected_current_revision_id === "string") ||
    !(value.last_start_operation_key === null || typeof value.last_start_operation_key === "string") ||
    (value.pending_discard !== undefined && typeof value.pending_discard !== "boolean")
  ) {
    return null;
  }
  let pendingStart: CharacterAnalysisPendingStart | null = null;
  if (value.pending_start !== null) {
    if (
      !isRecord(value.pending_start) ||
      typeof value.pending_start.idempotency_key !== "string" ||
      !value.pending_start.idempotency_key ||
      !Array.isArray(value.pending_start.references) ||
      (value.pending_start.uncertain !== undefined && typeof value.pending_start.uncertain !== "boolean")
    ) {
      return null;
    }
    const references: CharacterAnalysisReferenceInput[] = [];
    for (const item of value.pending_start.references) {
      if (
        !isRecord(item) ||
        typeof item.artifact_id !== "string" ||
        typeof item.sha256 !== "string"
      ) {
        return null;
      }
      references.push({ artifact_id: item.artifact_id, sha256: item.sha256 });
    }
    pendingStart = {
      idempotency_key: value.pending_start.idempotency_key,
      references,
      uncertain: value.pending_start.uncertain !== false,
    };
  }
  return {
    project_id: value.project_id,
    session_id: value.session_id,
    character_id: value.character_id,
    expected_current_revision_id: value.expected_current_revision_id,
    last_start_operation_key: value.last_start_operation_key,
    pending_start: pendingStart,
    pending_discard: value.pending_discard === true,
  };
}

function parseCharacterAnalysisSession(value: unknown): CharacterAnalysisSession {
  if (
    !isRecord(value) ||
    typeof value.status !== "string" ||
    !(value.operation_key === null || typeof value.operation_key === "string") ||
    typeof value.configuration_matches !== "boolean" ||
    typeof value.target_is_current !== "boolean" ||
    !Array.isArray(value.accepted_jobs) ||
    !Array.isArray(value.references) ||
    !Array.isArray(value.suggestions)
  ) {
    throw new Error("The server returned an invalid character-analysis session.");
  }
  const references = value.references.map((item): CharacterAnalysisReferenceResult => {
    if (
      !isRecord(item) ||
      typeof item.artifact_id !== "string" ||
      typeof item.content_sha256 !== "string" ||
      typeof item.status !== "string"
    ) {
      throw new Error("The server returned an invalid character-analysis reference.");
    }
    const successful = isSuccessfulCharacterAnalysisStatus(item.status);
    const traits = successful && Array.isArray(item.traits)
      ? item.traits.map(parseCharacterAnalysisTrait)
      : [];
    return {
      artifact_id: item.artifact_id,
      content_sha256: item.content_sha256,
      status: item.status,
      job_id: typeof item.job_id === "string" ? item.job_id : undefined,
      traits,
      error: typeof item.error === "string" ? item.error : undefined,
    };
  });
  const acceptedJobs = value.accepted_jobs.map((item): CharacterAnalysisAcceptedJob => {
    if (
      !isRecord(item) ||
      typeof item.job_id !== "string" ||
      typeof item.status !== "string" ||
      typeof item.cancellation_settled !== "boolean"
    ) {
      throw new Error("The server returned an invalid accepted analysis job.");
    }
    return {
      job_id: item.job_id,
      status: item.status,
      cancellation_settled: item.cancellation_settled,
    };
  });
  const successfulBindings = new Set(
    references
      .filter((reference) => isSuccessfulCharacterAnalysisStatus(reference.status))
      .map((reference) => JSON.stringify([reference.artifact_id, reference.content_sha256])),
  );
  const suggestions = value.suggestions.map((item): CharacterAnalysisSuggestion => {
    if (
      !isRecord(item) ||
      typeof item.key !== "string" ||
      !Array.isArray(item.alternatives) ||
      typeof item.conflict !== "boolean"
    ) {
      throw new Error("The server returned an invalid character-analysis suggestion.");
    }
    const alternatives = item.alternatives.map((alternative): CharacterAnalysisAlternative => {
      if (!isRecord(alternative) || typeof alternative.value !== "string" || !Array.isArray(alternative.observations)) {
        throw new Error("The server returned an invalid character-analysis alternative.");
      }
      const observations = alternative.observations
        .map(parseCharacterAnalysisObservation)
        .filter((observation) => successfulBindings.has(JSON.stringify([observation.reference_id, observation.content_sha256])));
      return { value: alternative.value, observations };
    }).filter((alternative) => alternative.observations.length > 0);
    return { key: item.key, alternatives, conflict: item.conflict };
  }).filter((suggestion) => suggestion.alternatives.length > 0);
  return {
    status: value.status,
    operation_key: value.operation_key,
    configuration_matches: value.configuration_matches,
    target_is_current: value.target_is_current,
    accepted_jobs: acceptedJobs,
    references,
    suggestions,
  };
}

function parseCharacterAnalysisTrait(value: unknown): CharacterAnalysisTrait {
  if (
    !isRecord(value) ||
    typeof value.key !== "string" ||
    typeof value.value !== "string" ||
    typeof value.observation !== "string" ||
    typeof value.uncertainty_note !== "string"
  ) {
    throw new Error("The server returned an invalid character-analysis trait.");
  }
  return {
    key: value.key,
    value: value.value,
    observation: value.observation,
    uncertainty_note: value.uncertainty_note,
  };
}

function parseCharacterAnalysisObservation(value: unknown): CharacterAnalysisObservation {
  if (
    !isRecord(value) ||
    typeof value.reference_id !== "string" ||
    typeof value.content_sha256 !== "string" ||
    typeof value.observation !== "string" ||
    typeof value.uncertainty_note !== "string"
  ) {
    throw new Error("The server returned an invalid character-analysis observation.");
  }
  return {
    reference_id: value.reference_id,
    content_sha256: value.content_sha256,
    observation: value.observation,
    uncertainty_note: value.uncertainty_note,
  };
}

function isSuccessfulCharacterAnalysisStatus(status: string): boolean {
  return SUCCESSFUL_CHARACTER_ANALYSIS_STATUSES.has(status.toLowerCase());
}

const SUCCESSFUL_CHARACTER_ANALYSIS_STATUSES = new Set(["success", "succeeded", "complete", "completed"]);

/** Identifies a save so the browser can check its receipt after a reload. */
export type CharacterOperationMarker = {
  project_id: string;
  operation_key: string;
  kind: CharacterOperationKind;
  character_id: string | null;
  expected_current_revision_id: string | null;
  created_at: string;
};

export const CHARACTER_OPERATION_STORAGE_PREFIX = "media-generation.character-operation.";

export function characterOperationStorageKey(projectId: string): string {
  return `${CHARACTER_OPERATION_STORAGE_PREFIX}${projectId}`;
}

export function readCharacterOperation(projectId: string): CharacterOperationMarker | null {
  try {
    const raw = window.localStorage.getItem(characterOperationStorageKey(projectId));
    const value: unknown = raw === null ? null : JSON.parse(raw);
    if (!isRecord(value)) return null;
    if (
      value.project_id !== projectId ||
      typeof value.operation_key !== "string" ||
      !value.operation_key ||
      (value.kind !== "create" && value.kind !== "revise") ||
      !(value.character_id === null || typeof value.character_id === "string") ||
      !(value.expected_current_revision_id === null || typeof value.expected_current_revision_id === "string") ||
      typeof value.created_at !== "string" ||
      Number.isNaN(Date.parse(value.created_at))
    ) {
      return null;
    }
    if (value.kind === "create" && (value.character_id !== null || value.expected_current_revision_id !== null)) {
      return null;
    }
    if (value.kind === "revise" && (!value.character_id || !value.expected_current_revision_id)) {
      return null;
    }
    return {
      project_id: value.project_id,
      operation_key: value.operation_key,
      kind: value.kind,
      character_id: value.character_id,
      expected_current_revision_id: value.expected_current_revision_id,
      created_at: value.created_at,
    };
  } catch {
    return null;
  }
}

export function writeCharacterOperation(marker: CharacterOperationMarker): boolean {
  try {
    window.localStorage.setItem(characterOperationStorageKey(marker.project_id), JSON.stringify(marker));
    return true;
  } catch {
    return false;
  }
}

export function clearCharacterOperation(projectId: string, operationKey: string): void {
  try {
    if (readCharacterOperation(projectId)?.operation_key === operationKey) {
      window.localStorage.removeItem(characterOperationStorageKey(projectId));
    }
  } catch {
    // Storage may be unavailable in a restricted browser context.
  }
}

export function characterList(value: unknown): CharacterSummary[] {
  return listValue(value, "characters").map((item) => unwrapCharacter(item));
}

export function unwrapCharacter(value: unknown): CharacterSummary {
  const candidate = isRecord(value) && isRecord(value.character) ? value.character : value;
  if (
    !isRecord(candidate) ||
    typeof candidate.character_id !== "string" ||
    typeof candidate.name !== "string" ||
    typeof candidate.created_at !== "string" ||
    typeof candidate.current_revision_id !== "string"
  ) {
    throw new Error("The server returned an invalid character profile.");
  }
  return {
    character_id: candidate.character_id,
    name: candidate.name,
    created_at: candidate.created_at,
    current_revision_id: candidate.current_revision_id,
  };
}

export function revisionList(value: unknown): CharacterRevision[] {
  return listValue(value, "revisions").map((item) => unwrapRevision(item));
}

export function unwrapRevision(value: unknown): CharacterRevision {
  const candidate = isRecord(value) && isRecord(value.revision) ? value.revision : value;
  if (
    !isRecord(candidate) ||
    typeof candidate.revision_id !== "string" ||
    typeof candidate.character_id !== "string" ||
    typeof candidate.revision_number !== "number" ||
    typeof candidate.created_at !== "string" ||
    typeof candidate.creation_project_id !== "string" ||
    !Array.isArray(candidate.attributes) ||
    !Array.isArray(candidate.references)
  ) {
    throw new Error("The server returned an invalid character revision.");
  }
  return {
    revision_id: candidate.revision_id,
    character_id: candidate.character_id,
    revision_number: candidate.revision_number,
    predecessor_revision_id: typeof candidate.predecessor_revision_id === "string" ? candidate.predecessor_revision_id : null,
    created_at: candidate.created_at,
    creation_project_id: candidate.creation_project_id,
    snapshot_digest: typeof candidate.snapshot_digest === "string" ? candidate.snapshot_digest : undefined,
    attributes: candidate.attributes.map((item): CharacterAttribute => {
      if (!isRecord(item) || typeof item.key !== "string" || typeof item.value !== "string") {
        throw new Error("The server returned an invalid character attribute.");
      }
      return { key: item.key, value: item.value, locked: item.locked !== false };
    }),
    references: candidate.references.map((item): CharacterRevisionReference => {
      if (!isRecord(item) || typeof item.artifact_id !== "string") {
        throw new Error("The server returned an invalid character reference.");
      }
      if (item.role !== undefined && item.role !== "reference" && item.role !== "source") {
        throw new Error("The server returned an invalid character reference role.");
      }
      const preprocessing = isRecord(item.preprocessing) ? item.preprocessing : {};
      const crop = isRecord(preprocessing.crop) ? preprocessing.crop : {};
      const rotation = preprocessing.rotation_degrees;
      return {
        artifact_id: item.artifact_id,
        label: typeof item.label === "string" ? item.label : "reference",
        role: item.role === "source" ? "source" : "reference",
        preprocessing: {
          crop: {
            x: typeof crop.x === "number" ? crop.x : 0,
            y: typeof crop.y === "number" ? crop.y : 0,
            width: typeof crop.width === "number" ? crop.width : 1,
            height: typeof crop.height === "number" ? crop.height : 1,
          },
          rotation_degrees: rotation === 90 || rotation === 180 || rotation === 270 ? rotation : 0,
          flip_horizontal: preprocessing.flip_horizontal === true,
        },
        publication_project_id: typeof item.publication_project_id === "string" ? item.publication_project_id : undefined,
        artifact_digest: typeof item.artifact_digest === "string" ? item.artifact_digest : undefined,
      };
    }),
  };
}

function listValue(value: unknown, key: string): unknown[] {
  if (Array.isArray(value)) return value;
  if (isRecord(value) && Array.isArray(value[key])) return value[key];
  throw new Error("The server returned an invalid list response.");
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}
