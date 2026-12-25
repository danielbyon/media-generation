import { useEffect, useLayoutEffect, useRef, useState } from "react";
import type { CharacterRevision, CharacterSummary } from "./characterApi";
import { getSceneOperation } from "./sceneApi";
import type { SceneFields, SceneOperationReceipt } from "./sceneApi";

type Turn =
  | { role: "assistant"; content: string; operation_key?: string }
  | { role: "creator"; content: string };
type SceneValues = Record<keyof SceneFields, string | null>;
type Proposal = {
  title: string;
  summary: string;
  theme: string | null;
  fields: SceneValues;
};
type PlanningResponse =
  | { status: "clarification"; message: string; question: string }
  | { status: "proposals"; message: string; proposals: Proposal[] }
  | { status: "refinement"; message: string; changes: Partial<SceneValues> }
  | { status: "refused"; reason: string };
type ActiveProposal = {
  title: string;
  summary: string;
  theme: string | null;
} & SceneValues;
type CreatorEdits = Partial<Record<keyof SceneFields, string | null>>;
type PlanningStartBody = {
  character_revision_id: string;
  mode: "assisted" | "director";
  original_brief: string;
  turns: Turn[];
  active_proposal: ActiveProposal | null;
  proposal_source_operation_key: string | null;
  proposal_index: number | null;
  allowed_fields: (keyof SceneFields)[];
  creator_edits: CreatorEdits;
};
type SubmittedTurn = {
  key: string;
  characterId: string;
  proposalIndex: number | null;
  body: PlanningStartBody;
};
type AcceptanceBody = {
  character_id: string;
  character_revision_id: string;
  source_operation_key: string;
  proposal_index: number;
} & SceneValues;
type ClientScenePlanningMarker = {
  version: 2;
  project_id: string;
  character_id: string;
  character_revision_id: string;
  character_revision_digest: string;
  mode: "assisted" | "director";
  operation_key_sha256: string;
  intent_sha256: string;
  proposal_source_operation_key_sha256: string | null;
  proposal_index: number | null;
  allowed_fields: (keyof SceneFields)[];
};
type PendingAcceptance = { key: string; body: AcceptanceBody };
type FailedInstruction = { operationKey: string; content: string };
type PlanningOperation = {
  status?: string;
  response?: unknown;
  retry_eligible?: boolean;
  /** Stored cancellation state; a request remains pending until the store acknowledges it. */
  cancellation_state?: unknown;
  [key: string]: unknown;
};
type CancellationState = "requested" | "acknowledged" | "too_late";
type RetryRejection = {
  operationKey: string;
  failure: PlanningOperation;
};
type PlanningState = {
  mode: "assisted" | "director";
  characterId: string;
  revisionId: string;
  brief: string;
  unsentBrief: string | null;
  draftTurn: string;
  turns: Turn[];
  response: PlanningResponse | null;
  proposals: Proposal[];
  selectedProposalIndex: number | null;
  proposalSourceOperationKey: string | null;
  edits: CreatorEdits;
  // A replacement proposal needs an explicit transfer before it can use these edits.
  editProposalIdentity: string | null;
  refinementFields: (keyof SceneFields)[];
  submitted: SubmittedTurn | null;
  submittedResolved: boolean;
  retryPending: boolean;
  // Retain a definite retry rejection until a matching receipt can be read.
  retryRejection: RetryRejection | null;
  pendingAcceptance: PendingAcceptance | null;
  operation: PlanningOperation | null;
  proposalRevisionId: string | null;
  acceptedProposalKeys: string[];
  acceptedProposalFields: Record<string, SceneValues>;
  failedInstructions: FailedInstruction[];
};

const FIELD_KEYS: (keyof SceneFields)[] = [
  "activity",
  "location",
  "camera",
  "lighting",
  "mood",
];
// Public receipts omit creator_edits, which the server keeps in storage.
const CLIENT_PLANNING_MARKER_KEYS = [
  "version",
  "project_id",
  "character_id",
  "character_revision_id",
  "character_revision_digest",
  "mode",
  "operation_key_sha256",
  "intent_sha256",
  "proposal_source_operation_key_sha256",
  "proposal_index",
  "allowed_fields",
] as const;
const MAX_SCENE_FIELD_LENGTH = 4000;
const MAX_ACCEPTANCE_BYTES = 64 * 1024;

function acceptanceConflictMessage(payload: unknown): string {
  if (isRecord(payload) && payload.accepted === false) {
    const field = FIELD_KEYS.find((key) =>
      payload.detail === `effective scene field '${key}' conflicts with a locked character value`,
    );
    if (field) {
      const label = field[0].toUpperCase() + field.slice(1);
      return `${label} conflicts with a locked character value. Clear ${label} or enter the locked value, then accept the proposal again. Your proposal and edits are still available.`;
    }
  }
  return "This proposal could not be accepted because its pinned revision is stale or the request conflicts with a saved operation. The proposal and edits remain available. Select the current revision and send a creator instruction to request a fresh proposal.";
}

function acceptanceSizeError(body: AcceptanceBody): string | null {
  const field = FIELD_KEYS.find((key) => {
    const value = body[key];
    // Match the API's Python character count, which measures Unicode code points.
    return typeof value === "string" && Array.from(value).length > MAX_SCENE_FIELD_LENGTH;
  });
  if (field) {
    const label = `${field[0].toUpperCase()}${field.slice(1)}`;
    return `${label} must be 4,000 characters or fewer. The proposal and edits were kept.`;
  }
  if (new TextEncoder().encode(JSON.stringify(body)).byteLength > MAX_ACCEPTANCE_BYTES) {
    return "Shorten the scene fields to fit the 64 KiB request limit. The proposal and edits were kept.";
  }
  return null;
}

/** A committed receipt must match the project's pinned character and saved fields. */
function isMatchingCommittedAcceptance(
  receipt: SceneOperationReceipt,
  projectId: string,
  body: AcceptanceBody,
): receipt is Extract<SceneOperationReceipt, { status: "committed" }> {
  if (receipt.status !== "committed") return false;
  const { scene, revision } = receipt;
  return (
    scene.project_id === projectId &&
    revision.project_id === projectId &&
    revision.scene_id === scene.scene_id &&
    revision.character_binding.project_id === projectId &&
    revision.character_binding.character_id === body.character_id &&
    revision.character_binding.revision_id === body.character_revision_id &&
    FIELD_KEYS.every((key) => revision[key] === (body[key] ?? ""))
  );
}

const EMPTY: PlanningState = {
  mode: "assisted",
  characterId: "",
  revisionId: "",
  brief: "",
  unsentBrief: null,
  draftTurn: "",
  turns: [],
  response: null,
  proposals: [],
  selectedProposalIndex: null,
  proposalSourceOperationKey: null,
  edits: {},
  editProposalIdentity: null,
  refinementFields: [...FIELD_KEYS],
  submitted: null,
  submittedResolved: false,
  retryPending: false,
  retryRejection: null,
  pendingAcceptance: null,
  operation: null,
  proposalRevisionId: null,
  acceptedProposalKeys: [],
  acceptedProposalFields: {},
  failedInstructions: [],
};

const storageKey = (projectId: string) => `scene-planning:v1:${projectId}`;
const terminalStatuses = new Set([
  "succeeded",
  "failed",
  "canceled",
  "cancelled",
  "blocked",
]);
const cancellationStates = new Set<CancellationState>([
  "requested",
  "acknowledged",
  "too_late",
]);

function hasCancellationState(operation: PlanningOperation | null): boolean {
  return operation !== null && Object.hasOwn(operation, "cancellation_state");
}

/** An older canceled state stays pending until the server confirms it. */
function isLegacyCanceledOperation(operation: PlanningOperation | null): boolean {
  return operation !== null &&
    !hasCancellationState(operation) &&
    (operation.status === "canceled" || operation.status === "cancelled");
}

function needsReadOnlyCancellationReconciliation(operation: PlanningOperation | null): boolean {
  return hasCancellationState(operation) || isLegacyCanceledOperation(operation);
}

function canRequestPlanningCancellation(operation: PlanningOperation | null): boolean {
  if (!operation) return true;
  if (isLegacyCanceledOperation(operation)) return false;
  if (!hasCancellationState(operation)) return true;
  return operation.cancellation_state === "too_late";
}

function isCancellationState(value: unknown): value is CancellationState {
  return typeof value === "string" && cancellationStates.has(value as CancellationState);
}

/** A saved cancellation settles only after a terminal operation and durable cancellation state. */
function isPlanningOperationTerminal(operation: PlanningOperation | null): boolean {
  if (
    !operation ||
    typeof operation.status !== "string" ||
    !terminalStatuses.has(operation.status)
  ) return false;
  if (!hasCancellationState(operation)) return true;
  return isCancellationState(operation.cancellation_state) &&
    operation.cancellation_state !== "requested";
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

function readState(projectId: string): PlanningState {
  try {
    const saved = sessionStorage.getItem(storageKey(projectId));
    if (!saved) return { ...EMPTY };
    const value: unknown = JSON.parse(saved);
    if (!isRecord(value)) return { ...EMPTY };
    const submitted = isRecord(value.submitted) && isRecord(value.submitted.body)
      ? {
        ...value.submitted,
        body: {
          ...value.submitted.body,
          proposal_source_operation_key:
            Object.hasOwn(value.submitted.body, "proposal_source_operation_key")
              ? value.submitted.body.proposal_source_operation_key
              : typeof value.proposalSourceOperationKey === "string"
                ? value.proposalSourceOperationKey
                : null,
          proposal_index:
            Object.hasOwn(value.submitted.body, "proposal_index")
              ? value.submitted.body.proposal_index
              : value.submitted.proposalIndex ?? null,
          allowed_fields:
            value.submitted.body.allowed_fields ?? value.refinementFields ?? FIELD_KEYS,
        },
      }
      : value.submitted;
    const operation: PlanningOperation | null = value.operation === undefined
      ? null
      : isPlanningOperation(value.operation)
        ? value.operation
        : isRecord(value.operation) && Object.hasOwn(value.operation, "cancellation_state")
          ? { cancellation_state: value.operation.cancellation_state }
          : null;
    const hasCancellationRecord =
      isPlanningOperation(operation) && hasCancellationState(operation);
    const legacyCanceledOperation = isLegacyCanceledOperation(operation);
    const candidate = {
      ...EMPTY,
      ...value,
      draftTurn: typeof value.draftTurn === "string" ? value.draftTurn : "",
      editProposalIdentity: typeof value.editProposalIdentity === "string"
        ? value.editProposalIdentity
        : null,
      refinementFields: Array.isArray(value.refinementFields)
        ? value.refinementFields
        : [...FIELD_KEYS],
      submitted,
      operation,
      retryRejection: isRetryRejection(value.retryRejection)
        ? value.retryRejection
        : null,
      response: legacyCanceledOperation ||
        (hasCancellationRecord && !isPlanningOperationTerminal(operation))
        ? null
        : value.response,
      submittedResolved: hasCancellationRecord
        ? isPlanningOperationTerminal(operation)
        : legacyCanceledOperation
          ? false
        : typeof value.submittedResolved === "boolean"
          ? value.submittedResolved
          : Boolean(value.response) || isPlanningOperationTerminal(operation),
      proposalRevisionId: typeof value.proposalRevisionId === "string"
        ? value.proposalRevisionId
        : Array.isArray(value.proposals) && value.proposals.length > 0
          ? String(value.revisionId ?? "") || null
          : null,
      acceptedProposalKeys: Array.isArray(value.acceptedProposalKeys)
        ? value.acceptedProposalKeys
        : [],
      acceptedProposalFields: isAcceptedProposalFields(value.acceptedProposalFields)
        ? value.acceptedProposalFields
        : {},
    };
    return isPlanningState(candidate) ? candidate : { ...EMPTY };
  } catch {
    return { ...EMPTY };
  }
}

function parsePlanningResponse(value: unknown): PlanningResponse | null {
  if (!isRecord(value) || typeof value.status !== "string") return null;
  if (
    value.status === "clarification" &&
    typeof value.message === "string" &&
    typeof value.question === "string"
  ) {
    return value as PlanningResponse;
  }
  if (
    value.status === "proposals" &&
    typeof value.message === "string" &&
    Array.isArray(value.proposals) &&
    value.proposals.every(isProposal)
  ) {
    return value as PlanningResponse;
  }
  if (
    value.status === "refinement" &&
    typeof value.message === "string" &&
    isSceneEdits(value.changes)
  ) {
    return value as PlanningResponse;
  }
  if (value.status === "refused" && typeof value.reason === "string") {
    return value as PlanningResponse;
  }
  return null;
}

function transcriptContent(turn: Turn): string {
  if (turn.role === "creator") return turn.content;
  try {
    const response = parsePlanningResponse(JSON.parse(turn.content));
    if (response) {
      return response.status === "refused" ? response.reason : response.message;
    }
  } catch {
    return "Planner response recorded.";
  }
  return "Planner response recorded.";
}

function isSceneValue(value: unknown): value is string | null {
  return value === null || typeof value === "string";
}

function isSceneValues(value: unknown): value is SceneValues {
  return isRecord(value) &&
    Object.keys(value).length === FIELD_KEYS.length &&
    FIELD_KEYS.every((key) => Object.hasOwn(value, key) && isSceneValue(value[key]));
}

function isAcceptedProposalFields(value: unknown): value is Record<string, SceneValues> {
  return isRecord(value) && Object.entries(value).every(([key, fields]) =>
    key.length > 0 && isSceneValues(fields),
  );
}

function isSceneEdits(value: unknown): value is CreatorEdits {
  return isRecord(value) && Object.entries(value).every(([key, item]) =>
    FIELD_KEYS.includes(key as keyof SceneFields) && isSceneValue(item),
  );
}

function isProposal(value: unknown): value is Proposal {
  return isRecord(value) &&
    typeof value.title === "string" &&
    typeof value.summary === "string" &&
    (value.theme === null || typeof value.theme === "string") &&
    isSceneValues(value.fields);
}

function isPlanningTurn(value: unknown, index: number): value is Turn {
  if (!isRecord(value) || typeof value.content !== "string") return false;
  if (index % 2 === 0) {
    return value.role === "assistant" &&
      Object.keys(value).every((key) =>
        key === "role" || key === "content" || key === "operation_key",
      ) &&
      (value.operation_key === undefined ||
        (typeof value.operation_key === "string" && value.operation_key.length > 0));
  }
  return value.role === "creator" &&
    Object.keys(value).length === 2 &&
    Object.hasOwn(value, "role") &&
    Object.hasOwn(value, "content");
}

function isPlanningTurns(value: unknown): value is Turn[] {
  return Array.isArray(value) && value.every(isPlanningTurn);
}

function isActiveProposal(value: unknown): value is ActiveProposal {
  if (
    !isRecord(value) ||
    typeof value.title !== "string" ||
    typeof value.summary !== "string" ||
    !(value.theme === null || typeof value.theme === "string") ||
    !FIELD_KEYS.every((key) => Object.hasOwn(value, key))
  ) {
    return false;
  }
  const fields = Object.fromEntries(FIELD_KEYS.map((key) => [key, value[key]]));
  return isSceneValues(fields);
}

function isPlanningStartBody(value: unknown): value is PlanningStartBody {
  return isRecord(value) &&
    typeof value.character_revision_id === "string" &&
    (value.mode === "assisted" || value.mode === "director") &&
    typeof value.original_brief === "string" &&
    isPlanningTurns(value.turns) &&
    (value.active_proposal === null || isActiveProposal(value.active_proposal)) &&
    (value.proposal_source_operation_key === null ||
      typeof value.proposal_source_operation_key === "string") &&
    (value.proposal_index === null ||
      (Number.isInteger(value.proposal_index) && Number(value.proposal_index) >= 0)) &&
    Array.isArray(value.allowed_fields) &&
    value.allowed_fields.every((field) => FIELD_KEYS.includes(field as keyof SceneFields)) &&
    isSceneEdits(value.creator_edits);
}

function isSubmittedTurn(value: unknown): value is SubmittedTurn {
  return isRecord(value) &&
    typeof value.key === "string" &&
    typeof value.characterId === "string" &&
    (value.proposalIndex === null ||
      (Number.isInteger(value.proposalIndex) && Number(value.proposalIndex) >= 0)) &&
    isPlanningStartBody(value.body);
}

function isAcceptanceBody(value: unknown): value is AcceptanceBody {
  if (
    !isRecord(value) ||
    typeof value.character_id !== "string" ||
    typeof value.character_revision_id !== "string" ||
    typeof value.source_operation_key !== "string" ||
    !Number.isInteger(value.proposal_index) ||
    Number(value.proposal_index) < 0 ||
    !FIELD_KEYS.every((key) => Object.hasOwn(value, key))
  ) {
    return false;
  }
  const fields = Object.fromEntries(FIELD_KEYS.map((key) => [key, value[key]]));
  return isSceneValues(fields);
}

function isPendingAcceptance(value: unknown): value is PendingAcceptance {
  return isRecord(value) &&
    typeof value.key === "string" &&
    isAcceptanceBody(value.body);
}

function isPlanningOperation(value: unknown): value is PlanningOperation {
  return isRecord(value) &&
    (value.status === undefined || typeof value.status === "string") &&
    (value.retry_eligible === undefined || typeof value.retry_eligible === "boolean") &&
    (value.response === undefined ||
      value.response === null ||
      parsePlanningResponse(value.response) !== null);
}

/** Validate a saved session before the panel restores it. */
function isPlanningState(value: unknown): value is PlanningState {
  return isRecord(value) &&
    (value.mode === "assisted" || value.mode === "director") &&
    typeof value.characterId === "string" &&
    typeof value.revisionId === "string" &&
    typeof value.brief === "string" &&
    (value.unsentBrief === null || typeof value.unsentBrief === "string") &&
    typeof value.retryPending === "boolean" &&
    typeof value.draftTurn === "string" &&
    isPlanningTurns(value.turns) &&
    (value.response === null || parsePlanningResponse(value.response) !== null) &&
    Array.isArray(value.proposals) &&
    value.proposals.every(isProposal) &&
    (value.selectedProposalIndex === null ||
      (Number.isInteger(value.selectedProposalIndex) &&
        Number(value.selectedProposalIndex) >= 0 &&
        Number(value.selectedProposalIndex) < value.proposals.length)) &&
    (value.proposalSourceOperationKey === null ||
      typeof value.proposalSourceOperationKey === "string") &&
    isSceneEdits(value.edits) &&
    (value.editProposalIdentity === null ||
      typeof value.editProposalIdentity === "string") &&
    Array.isArray(value.refinementFields) &&
    value.refinementFields.every((field) => FIELD_KEYS.includes(field as keyof SceneFields)) &&
    (value.submitted === null || isSubmittedTurn(value.submitted)) &&
    typeof value.submittedResolved === "boolean" &&
    (value.retryRejection === null || isRetryRejection(value.retryRejection)) &&
    (value.pendingAcceptance === null || isPendingAcceptance(value.pendingAcceptance)) &&
    (value.operation === null || isPlanningOperation(value.operation)) &&
    (value.proposalRevisionId === null || typeof value.proposalRevisionId === "string") &&
    Array.isArray(value.acceptedProposalKeys) &&
    value.acceptedProposalKeys.every((key) => typeof key === "string") &&
    isAcceptedProposalFields(value.acceptedProposalFields) &&
    Array.isArray(value.failedInstructions) &&
    value.failedInstructions.every((item) =>
      isRecord(item) &&
      typeof item.operationKey === "string" &&
      typeof item.content === "string",
    );
}

function isRetryRejection(value: unknown): value is RetryRejection {
  return isRecord(value) &&
    typeof value.operationKey === "string" &&
    value.operationKey.length > 0 &&
    isPlanningOperation(value.failure) &&
    value.failure.status === "failed" &&
    value.failure.retry_eligible === true;
}

function proposalForPrompt(proposal: Proposal | undefined): ActiveProposal | null {
  return proposal ? { ...proposal.fields, title: proposal.title, summary: proposal.summary, theme: proposal.theme } : null;
}

// Python str.strip() includes four separators outside Unicode White_Space.
function isBlankPlanningText(value: string): boolean {
  return !/[^\p{White_Space}\u001c-\u001f]/u.test(value);
}

function normalizedEdits(edits: CreatorEdits): CreatorEdits {
  return Object.fromEntries(
    Object.entries(edits).map(([key, value]) => [
      key, value !== null && isBlankPlanningText(value) ? null : value,
    ]),
  ) as CreatorEdits;
}

function acceptedProposalIdentity(sourceOperationKey: string, proposalIndex: number): string {
  return JSON.stringify([sourceOperationKey, proposalIndex]);
}

function mergeRefinement(
  proposal: Proposal,
  changes: Partial<SceneValues>,
  creatorEdits: CreatorEdits,
): Proposal {
  const fields = { ...proposal.fields };
  for (const key of FIELD_KEYS) {
    if (Object.hasOwn(changes, key) && !Object.hasOwn(creatorEdits, key)) {
      fields[key] = changes[key] ?? null;
    }
    if (Object.hasOwn(creatorEdits, key)) {
      fields[key] = creatorEdits[key] ?? null;
    }
  }
  return { ...proposal, fields };
}

async function call(
  path: string,
  csrf: string,
  method = "GET",
  key?: string,
  body?: unknown,
): Promise<any> {
  const response = await fetch(path, {
    method,
    credentials: "same-origin",
    headers: {
      ...(method === "GET"
        ? {}
        : { "Content-Type": "application/json", "X-CSRF-Token": csrf }),
      ...(key ? { "Idempotency-Key": key } : {}),
    },
    ...(body === undefined ? {} : { body: JSON.stringify(body) }),
  });
  const data = response.status === 204 ? null : await response.json().catch(() => null);
  if (!response.ok) {
    throw new ApiError(
      data?.detail ?? `Request failed (${response.status})`,
      response.status,
      data,
    );
  }
  return data;
}

class ApiError extends Error {
  constructor(
    message: string,
    readonly status: number,
    readonly payload: unknown,
  ) {
    super(message);
    this.name = "ApiError";
  }
}

// These exact status and reason pairs identify failures returned before enqueue.
function isDefinitivePlanningPreAdmissionRejection(cause: unknown): cause is ApiError {
  if (
    !(cause instanceof ApiError) ||
    !isRecord(cause.payload) ||
    cause.payload.accepted !== false
  ) return false;
  return (
    (cause.status === 409 && (
      cause.payload.reason === "scene_planning_history_rejected" ||
      cause.payload.reason === "scene_planning_character_revision_stale"
    )) ||
    (cause.status === 422 && cause.payload.reason === "scene_planning_context_exceeded")
    || (cause.status === 413 && cause.payload.reason === "scene_planning_request_too_large")
  );
}

function isPlanningOperationNotFound(cause: unknown): cause is ApiError {
  return (
    cause instanceof ApiError &&
    cause.status === 404 &&
    isRecord(cause.payload) &&
    cause.payload.detail === "scene planning operation not found"
  );
}

function isDefinitivePlanningRetryRejection(cause: unknown): cause is ApiError {
  return (
    cause instanceof ApiError &&
    cause.status === 409 &&
    isRecord(cause.payload) &&
    cause.payload.detail === "scene planning operation is not retryable"
  );
}

function isPlanningMarkerDigest(value: unknown): value is string {
  return typeof value === "string" && /^[0-9a-f]{64}$/.test(value);
}

function clientScenePlanningMarkerFrom(value: unknown): ClientScenePlanningMarker | null {
  if (
    !isRecord(value) ||
    Object.keys(value).length !== CLIENT_PLANNING_MARKER_KEYS.length ||
    !CLIENT_PLANNING_MARKER_KEYS.every((key) => Object.hasOwn(value, key))
  ) return null;
  if (
    value.version !== 2 ||
    typeof value.project_id !== "string" ||
    !value.project_id ||
    typeof value.character_id !== "string" ||
    !value.character_id ||
    typeof value.character_revision_id !== "string" ||
    !value.character_revision_id ||
    !isPlanningMarkerDigest(value.character_revision_digest) ||
    (value.mode !== "assisted" && value.mode !== "director") ||
    !isPlanningMarkerDigest(value.operation_key_sha256) ||
    !isPlanningMarkerDigest(value.intent_sha256) ||
    (value.proposal_source_operation_key_sha256 !== null &&
      !isPlanningMarkerDigest(value.proposal_source_operation_key_sha256)) ||
    (value.proposal_index !== null &&
      (typeof value.proposal_index !== "number" ||
        !Number.isInteger(value.proposal_index) ||
        value.proposal_index < 0)) ||
    !Array.isArray(value.allowed_fields) ||
    !value.allowed_fields.every((field) =>
      typeof field === "string" && FIELD_KEYS.includes(field as keyof SceneFields),
    ) ||
    (value.proposal_source_operation_key_sha256 === null) !== (value.proposal_index === null) ||
    (value.proposal_source_operation_key_sha256 === null && value.allowed_fields.length > 0)
  ) return null;
  return value as unknown as ClientScenePlanningMarker;
}

/** Matches public marker fields directly, without serializing the receipt object. */
function isMatchingClientScenePlanningMarker(previous: unknown, receipt: unknown): boolean {
  const previousMarker = clientScenePlanningMarkerFrom(previous);
  const receiptMarker = clientScenePlanningMarkerFrom(receipt);
  if (!previousMarker || !receiptMarker) return false;
  return (
    previousMarker.version === receiptMarker.version &&
    previousMarker.project_id === receiptMarker.project_id &&
    previousMarker.character_id === receiptMarker.character_id &&
    previousMarker.character_revision_id === receiptMarker.character_revision_id &&
    previousMarker.character_revision_digest === receiptMarker.character_revision_digest &&
    previousMarker.mode === receiptMarker.mode &&
    previousMarker.operation_key_sha256 === receiptMarker.operation_key_sha256 &&
    previousMarker.intent_sha256 === receiptMarker.intent_sha256 &&
    previousMarker.proposal_source_operation_key_sha256 ===
      receiptMarker.proposal_source_operation_key_sha256 &&
    previousMarker.proposal_index === receiptMarker.proposal_index &&
    previousMarker.allowed_fields.length === receiptMarker.allowed_fields.length &&
    previousMarker.allowed_fields.every((field, index) => field === receiptMarker.allowed_fields[index])
  );
}

function isMatchingOperationIdentity(
  previous: PlanningOperation,
  receipt: PlanningOperation,
): boolean {
  const identityFields = ["job_id", "request_digest"] as const;
  return (
    identityFields.every((field) =>
      typeof previous[field] === "string" && previous[field] === receipt[field],
    ) &&
    isMatchingClientScenePlanningMarker(previous.marker, receipt.marker)
  );
}

function isMatchingRetryableFailure(
  previous: PlanningOperation,
  receipt: PlanningOperation,
): boolean {
  return (
    previous.status === "failed" &&
    previous.retry_eligible === true &&
    previous.response == null &&
    receipt.status === "failed" &&
    receipt.retry_eligible === true &&
    receipt.response == null &&
    isMatchingOperationIdentity(previous, receipt)
  );
}

function planningOperationFrom(value: unknown): PlanningOperation | null {
  if (!isRecord(value)) return null;
  const candidate = Object.hasOwn(value, "operation") ? value.operation : value;
  return isPlanningOperation(candidate) &&
    typeof candidate.status === "string" &&
    (!hasCancellationState(candidate) || isCancellationState(candidate.cancellation_state))
    ? candidate
    : null;
}

function planningOperationMessage(operation: PlanningOperation): string | null {
  if (isLegacyCanceledOperation(operation)) {
    return "Cancellation outcome could not be confirmed. Use Reconcile planning before continuing.";
  }
  if (hasCancellationState(operation)) {
    if (!isCancellationState(operation.cancellation_state)) {
      return "Cancellation status could not be confirmed. Use Reconcile planning before continuing.";
    }
    if (operation.cancellation_state === "requested") {
      return "Cancellation is still being processed.";
    }
  }
  const status = operation.status;
  if (typeof status !== "string") return null;
  if (!terminalStatuses.has(status)) return `Planning operation: ${status}`;
  if (status === "failed") {
    return operation.retry_eligible === true
      ? "Planning failed. You can retry this request."
      : "Planning failed. Revise the request or send another creator turn.";
  }
  if (status === "canceled" || status === "cancelled") return "Planning was canceled.";
  if (status === "blocked") return "Planning is blocked and needs attention.";
  return operation.response == null ? "Planning finished without a usable response." : null;
}

/** Shows structured proposals and keeps each submitted turn available for recovery. */
export function ScenePlanningPanel({
  planningEnabled,
  projectId,
  csrfToken,
  characters,
  revisions,
  onSceneAcceptanceStarted,
  onSceneAccepted,
}: {
  planningEnabled: boolean;
  projectId: string;
  csrfToken: string;
  characters: CharacterSummary[];
  revisions: Record<string, CharacterRevision[]>;
  onSceneAcceptanceStarted: () => number;
  onSceneAccepted: (sceneId: string, intentVersion: number) => Promise<void>;
}) {
  const [state, setState] = useState(() => readState(projectId));
  const [stateProjectId, setStateProjectId] = useState(projectId);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const activeProject = useRef<string | null>(null);
  const stateRef = useRef(state);
  const inFlight = useRef<symbol | null>(null);
  const lastPlanRecovery = useRef("");
  const lastAcceptanceRecovery = useRef("");
  const skipPersist = useRef(false);
  stateRef.current = state;

  useLayoutEffect(() => {
    activeProject.current = projectId;
    return () => {
      // Revoke pending recovery before a different project commits and can release an old response.
      activeProject.current = null;
    };
  }, [projectId]);

  useEffect(() => {
    if (stateProjectId === projectId) return;
    // Initial state already belongs to this project; only a project change needs reset.
    skipPersist.current = true;
    inFlight.current = null;
    setBusy(false);
    const restored = readState(projectId);
    setState(restored);
    setStateProjectId(projectId);
    setError("");
  }, [projectId, stateProjectId]);

  useEffect(() => {
    if (skipPersist.current) {
      skipPersist.current = false;
      return;
    }
    try {
      sessionStorage.setItem(storageKey(projectId), JSON.stringify(state));
    } catch {
      setError("Planning state could not be saved in this tab session.");
    }
  }, [projectId, state]);

  function replaceState(next: PlanningState) {
    stateRef.current = next;
    setState(next);
  }

  function update(patch: Partial<PlanningState>) {
    replaceState({ ...stateRef.current, ...patch });
  }

  function saveOperationSnapshot(
    next: PlanningState,
    failureMessage = "The request could not be saved for recovery. No operation was sent.",
  ): boolean {
    try {
      sessionStorage.setItem(storageKey(projectId), JSON.stringify(next));
      replaceState(next);
      return true;
    } catch {
      setError(failureMessage);
      return false;
    }
  }

  const selectedCharacter = characters.find(
    (item) => item.character_id === state.characterId,
  );
  const selectedRevision = (revisions[state.characterId] ?? []).find(
    (item) => item.revision_id === state.revisionId,
  );
  const selectedProposal = state.selectedProposalIndex === null
    ? undefined
    : state.proposals[state.selectedProposalIndex];
  const selectedProposalKey = state.proposalSourceOperationKey && state.selectedProposalIndex !== null
    ? acceptedProposalIdentity(state.proposalSourceOperationKey, state.selectedProposalIndex)
    : null;
  const editsMatchSelectedProposal = Boolean(
    selectedProposalKey && state.editProposalIdentity === selectedProposalKey,
  );
  const hasDetachedEdits = Object.keys(state.edits).length > 0 && !editsMatchSelectedProposal;
  const selectedProposalEdits = editsMatchSelectedProposal ? state.edits : {};
  const selectedProposalAccepted = Boolean(
    selectedProposalKey && state.acceptedProposalKeys.includes(selectedProposalKey),
  );
  const acceptedProposalFields = selectedProposalKey
    ? state.acceptedProposalFields[selectedProposalKey]
    : undefined;
  const selectedProposalValues = selectedProposal
    ? { ...selectedProposal.fields, ...selectedProposalEdits } as SceneValues
    : null;
  const acceptedProposalHasUnsavedChanges = Boolean(
    selectedProposalAccepted &&
    acceptedProposalFields &&
    selectedProposalValues &&
    FIELD_KEYS.some((key) => selectedProposalValues[key] !== acceptedProposalFields[key]),
  );
  const proposalNeedsReplan = Boolean(
    selectedProposal && selectedCharacter && (
      state.proposalRevisionId !== state.revisionId ||
      state.revisionId !== selectedCharacter.current_revision_id
    ),
  );
  const planningPending = Boolean(
    state.submitted &&
    !state.submittedResolved &&
    (
      isLegacyCanceledOperation(state.operation) ||
      (hasCancellationState(state.operation) &&
        !isPlanningOperationTerminal(state.operation)) ||
      (!state.response &&
        (!state.operation?.status || !terminalStatuses.has(state.operation.status)))
    ),
  );
  const acceptancePending = Boolean(state.pendingAcceptance);

  function submissionPath(exact: SubmittedTurn) {
    return `/api/projects/${encodeURIComponent(projectId)}/characters/${encodeURIComponent(exact.characterId)}/scene-planning`;
  }

  function operationPath(exact: SubmittedTurn) {
    return `/api/projects/${encodeURIComponent(projectId)}/characters/${encodeURIComponent(exact.characterId)}/scene-planning/operations/${encodeURIComponent(exact.key)}`;
  }

  function applyOperation(
    exact: SubmittedTurn,
    operation: PlanningOperation,
    confirmedRetryRejection = false,
  ) {
    if (activeProject.current !== projectId) return;
    const current = stateRef.current;
    // Mount recovery can deserialize the same saved submission more than once.
    if (
      current.submitted?.key !== exact.key ||
      current.submitted.characterId !== exact.characterId ||
      current.characterId !== exact.characterId
    ) return;
    // An unchanged failed receipt is inconclusive after an ambiguous retry response.
    if (current.retryPending && (
      (operation.status === "failed" && operation.retry_eligible !== false &&
        !confirmedRetryRejection) ||
      (operation.status === "succeeded") !== (operation.response != null) ||
      isLegacyCanceledOperation(operation)
    )) {
      setError("Retry outcome is unknown. Use Reconcile planning before continuing.");
      return;
    }
    const terminal = isPlanningOperationTerminal(operation);
    const cancellationPending = hasCancellationState(operation) && !terminal;
    const response = cancellationPending
      ? null
      : parsePlanningResponse(operation.response);
    const next: PlanningState = {
      ...current,
      operation,
      retryRejection: null,
      response: cancellationPending ? null : current.response,
      submittedResolved: response !== null || terminal,
      retryPending: current.retryPending && !terminal && !response,
    };
    const latestTurn = exact.body.turns.at(-1);
    // A retry settles the saved turn, even if the creator has since replaced
    // or cleared the instruction restored after its first failure.
    const draftWasEdited = latestTurn?.role === "creator" &&
      current.draftTurn !== latestTurn.content &&
      (current.draftTurn !== "" ||
        current.failedInstructions.some((item) => item.operationKey === exact.key));
    if (response) {
      next.response = response;
      next.failedInstructions = current.failedInstructions.filter(
        (item) => item.operationKey !== exact.key,
      );
      if (exact.body.turns.length === 0 && current.brief !== exact.body.original_brief) {
        next.unsentBrief = current.brief;
        next.brief = exact.body.original_brief;
      }
      if (!draftWasEdited) next.draftTurn = "";
      next.turns = [
        ...exact.body.turns,
        {
          role: "assistant",
          content: JSON.stringify(response),
          operation_key: exact.key,
        },
      ];
      if (response.status === "proposals") {
        if (current.proposalSourceOperationKey !== exact.key) {
          next.proposalRevisionId = exact.body.character_revision_id;
          next.proposals = response.proposals;
          next.selectedProposalIndex = response.proposals.length > 0 ? 0 : null;
          next.proposalSourceOperationKey = response.proposals.length > 0 ? exact.key : null;
        }
        // A replay reconciles the operation while preserving the creator's selected proposal and edits.
      } else if (response.status === "refinement") {
        const targetIndex = exact.proposalIndex;
        const target = targetIndex === null ? undefined : current.proposals[targetIndex];
        if (target && targetIndex !== null) {
        // Apply the submitted snapshot to the proposal; newer edits remain in local state.
        const submittedEdits = normalizedEdits(exact.body.creator_edits);
          next.proposals = current.proposals.map((proposal, index) =>
            index === targetIndex
            ? mergeRefinement(target, response.changes, submittedEdits)
              : proposal,
          );
          next.selectedProposalIndex = targetIndex;
        }
      }
      next.edits = current.edits;
    } else if (terminal) {
      const failedContent = latestTurn?.role === "creator"
        ? latestTurn.content
        : exact.body.turns.length === 0
          ? exact.body.original_brief
          : null;
      if (failedContent) {
        next.failedInstructions = [
          ...current.failedInstructions.filter((item) => item.operationKey !== exact.key),
          { operationKey: exact.key, content: failedContent },
        ];
      }
      if (latestTurn?.role === "creator") {
        next.turns = exact.body.turns.slice(0, -1);
        if (!draftWasEdited) next.draftTurn = latestTurn.content;
      } else {
        next.turns = exact.body.turns;
      }
    }
    replaceState(next);
  }

  function beginOperation(): symbol | null {
    if (inFlight.current !== null) return null;
    const operationToken = Symbol("scene-planning-operation");
    inFlight.current = operationToken;
    setBusy(true);
    setError("");
    return operationToken;
  }

  function finishOperation(operationToken: symbol) {
    // A late completion must not release a newer operation after a Project switch.
    if (inFlight.current !== operationToken) return;
    inFlight.current = null;
    setBusy(false);
  }

  async function submit(exact: SubmittedTurn | null = stateRef.current.submitted) {
    if (!exact) return;
    const operationToken = beginOperation();
    if (!operationToken) return;
    let rejectionConfirmedAbsent = false;
    try {
      let result: unknown;
      try {
        result = await call(
          submissionPath(exact),
          csrfToken,
          "POST",
          exact.key,
          exact.body,
        );
      } catch (postCause) {
        let lookupResult: unknown;
        try {
          lookupResult = await call(operationPath(exact), csrfToken);
        } catch (lookupCause) {
          const current = stateRef.current;
          const currentSubmission =
            activeProject.current === projectId &&
            current.submitted?.key === exact.key &&
            inFlight.current === operationToken;
          if (
            currentSubmission &&
            isDefinitivePlanningPreAdmissionRejection(postCause) &&
            isPlanningOperationNotFound(lookupCause)
          ) {
            rejectionConfirmedAbsent = true;
            throw postCause;
          }
          if (currentSubmission) {
            setError(
              "Planning outcome could not be confirmed. Use Reconcile planning before continuing.",
            );
          }
          return;
        }
        if (!planningOperationFrom(lookupResult)) {
          const current = stateRef.current;
          if (
            activeProject.current === projectId &&
            current.submitted?.key === exact.key &&
            inFlight.current === operationToken
          ) {
            setError(
              "Planning outcome could not be confirmed. Use Reconcile planning before continuing.",
            );
          }
          return;
        }
        const current = stateRef.current;
        if (
          activeProject.current !== projectId ||
          current.submitted?.key !== exact.key ||
          inFlight.current !== operationToken
        ) return;
        try {
          result = await call(
            submissionPath(exact),
            csrfToken,
            "POST",
            exact.key,
            exact.body,
          );
          if (!isRecord(result) || result.accepted !== true) {
            throw new Error("The planning replay was not accepted.");
          }
        } catch {
          const current = stateRef.current;
          if (
            activeProject.current === projectId &&
            current.submitted?.key === exact.key &&
            inFlight.current === operationToken
          ) {
            setError(
              "Planning outcome could not be confirmed. Use Reconcile planning before continuing.",
            );
          }
          return;
        }
      }
      const current = stateRef.current;
      if (
        activeProject.current !== projectId ||
        current.submitted?.key !== exact.key ||
        inFlight.current !== operationToken
      ) return;
      const operation = planningOperationFrom(result);
      if (!operation) {
        setError(
          "Planning outcome could not be confirmed. Use Reconcile planning before continuing.",
        );
        return;
      }
      applyOperation(exact, operation);
    } catch (cause) {
      if (activeProject.current === projectId) {
        const payload = cause instanceof ApiError ? cause.payload : null;
        const current = stateRef.current;
        if (
          rejectionConfirmedAbsent &&
          isDefinitivePlanningPreAdmissionRejection(cause) &&
          isRecord(payload) &&
          current.submitted?.key === exact.key &&
          inFlight.current === operationToken
        ) {
          const submittedTurns = exact.body.turns;
          const latestTurn = submittedTurns[submittedTurns.length - 1];
          const rejectedCreatorTurn = latestTurn?.role === "creator";
          const failedContent = rejectedCreatorTurn
            ? latestTurn.content
            : submittedTurns.length === 0
              ? exact.body.original_brief
              : null;
          const next = {
            ...current,
            turns: rejectedCreatorTurn ? submittedTurns.slice(0, -1) : submittedTurns,
            draftTurn: rejectedCreatorTurn ? latestTurn.content : current.draftTurn,
            failedInstructions: failedContent
              ? [
                ...current.failedInstructions.filter((item) => item.operationKey !== exact.key),
                { operationKey: exact.key, content: failedContent },
              ]
              : current.failedInstructions,
            submitted: null,
            submittedResolved: true,
            operation: null,
          };
          if (
            saveOperationSnapshot(
              next,
              "The rejection is confirmed, but the restored draft could not be saved. Reconcile before continuing.",
            )
          ) {
            setError(
              payload.reason === "scene_planning_context_exceeded"
                ? "This request exceeds the planning context limit. The instruction was restored so you can shorten it and try again."
                : payload.reason === "scene_planning_history_rejected"
                  ? "Planning history was rejected before it was queued. Your draft and edits are ready for correction."
                  : payload.reason === "scene_planning_character_revision_stale"
                    ? "The character revision changed before planning was queued. Refresh or select the current revision before sending again. Your draft and edits were kept."
                    : cause instanceof Error
                      ? cause.message
                      : "The planning request was rejected before it was queued.",
            );
          }
        } else if (
          current.submitted?.key === exact.key &&
          inFlight.current === operationToken
        ) {
          setError(cause instanceof Error ? cause.message : "Planning request failed.");
        }
      }
    } finally {
      finishOperation(operationToken);
    }
  }

  async function acceptSnapshot(snapshot: PendingAcceptance) {
    const operationToken = beginOperation();
    if (!operationToken) return;
    const workspaceIntentVersion = onSceneAcceptanceStarted();
    // Restoring a saved acceptance can recreate its object, but its operation key stays fixed.
    const ownsAcceptance = () =>
      activeProject.current === projectId &&
      stateRef.current.pendingAcceptance?.key === snapshot.key &&
      inFlight.current === operationToken;
    const endpoint = `/api/projects/${encodeURIComponent(projectId)}/scene-planning/accept`;
    try {
      let accepted: any = null;
      const receipt = await getSceneOperation(projectId, snapshot.key);
      if (!ownsAcceptance()) return;
      if (receipt.status === "committed") {
        if (!isMatchingCommittedAcceptance(receipt, projectId, snapshot.body)) {
          throw new Error("The saved Scene receipt does not match this acceptance.");
        }
        accepted = { scene: receipt.scene };
      } else {
        const sizeError = acceptanceSizeError(snapshot.body);
        if (sizeError) {
          update({ pendingAcceptance: null });
          setError(sizeError);
          return;
        }
        accepted = await call(endpoint, csrfToken, "POST", snapshot.key, snapshot.body);
      }
      const sceneId = accepted?.scene?.scene_id;
      if (typeof sceneId !== "string" || !sceneId) {
        throw new Error("The saved scene could not be identified for refresh.");
      }
      if (ownsAcceptance()) {
        await onSceneAccepted(sceneId, workspaceIntentVersion);
        if (!ownsAcceptance()) return;
        const identity = acceptedProposalIdentity(
          snapshot.body.source_operation_key,
          snapshot.body.proposal_index,
        );
        update({
          pendingAcceptance: null,
          submittedResolved: true,
          acceptedProposalKeys: stateRef.current.acceptedProposalKeys.includes(identity)
            ? stateRef.current.acceptedProposalKeys
            : [...stateRef.current.acceptedProposalKeys, identity],
          acceptedProposalFields: {
            ...stateRef.current.acceptedProposalFields,
            [identity]: Object.fromEntries(
              FIELD_KEYS.map((key) => [key, snapshot.body[key]]),
            ) as SceneValues,
          },
        });
      }
    } catch (cause) {
      if (ownsAcceptance()) {
        if (cause instanceof ApiError && cause.status === 409) {
          update({ pendingAcceptance: null });
          setError(acceptanceConflictMessage(cause.payload));
        } else {
          setError(
            cause instanceof Error
              ? cause.message
              : "Acceptance outcome is unknown. Retry to reconcile the saved operation.",
          );
        }
      }
    } finally {
      finishOperation(operationToken);
    }
  }

  function startTurn() {
    if (!planningEnabled) return;
    const current = stateRef.current;
    const content = current.turns.length === 0 ? current.brief : current.draftTurn;
    const sourceIsCurrent = current.proposalRevisionId === current.revisionId;
    const activeProposal = sourceIsCurrent ? proposalForPrompt(selectedProposal) : null;
    if (
      isBlankPlanningText(content) ||
      !selectedCharacter ||
      !selectedRevision ||
      selectedRevision.revision_id !== selectedCharacter.current_revision_id ||
      busy ||
      planningPending ||
      acceptancePending
    ) return;

    // Keep the existing trim behavior unless it would remove all server-visible text.
    const trimmed = content.trim();
    const turnContent = isBlankPlanningText(trimmed) ? content : trimmed;
    const nextTurns = current.turns.length === 0
      ? []
      : [...current.turns, { role: "creator" as const, content: turnContent }];
    const selectedIdentity = current.proposalSourceOperationKey &&
      current.selectedProposalIndex !== null
      ? acceptedProposalIdentity(
        current.proposalSourceOperationKey,
        current.selectedProposalIndex,
      )
      : null;
    const creatorEdits = selectedIdentity && current.editProposalIdentity === selectedIdentity
      ? normalizedEdits(current.edits)
      : {};
    const body: PlanningStartBody = {
      character_revision_id: current.revisionId,
      mode: current.mode,
      original_brief: current.brief || turnContent,
      turns: nextTurns,
      active_proposal: activeProposal,
      proposal_source_operation_key: activeProposal && selectedProposal
        ? current.proposalSourceOperationKey
        : null,
      proposal_index: activeProposal ? current.selectedProposalIndex : null,
      allowed_fields: activeProposal ? [...current.refinementFields] : [],
      creator_edits: creatorEdits,
    };
    const snapshot: SubmittedTurn = {
      key: crypto.randomUUID(),
      characterId: current.characterId,
      proposalIndex: activeProposal ? current.selectedProposalIndex : null,
      body,
    };
    const next: PlanningState = {
      ...current,
      brief: current.brief || turnContent,
      draftTurn: "",
      turns: nextTurns,
      response: null,
      submitted: snapshot,
      submittedResolved: false,
      retryRejection: null,
      operation: null,
    };
    if (!saveOperationSnapshot(next)) return;
    void submit(snapshot);
  }

  function accept() {
    const current = stateRef.current;
    if (current.pendingAcceptance) {
      void acceptSnapshot(current.pendingAcceptance);
      return;
    }
    if (!planningEnabled) return;
    const proposal = selectedProposal;
    const proposalSourceOperationKey = current.proposalSourceOperationKey;
    const proposalIndex = current.selectedProposalIndex;
    if (
      !proposal ||
      !proposalSourceOperationKey ||
      current.proposals.length === 0 ||
      proposalIndex === null ||
      current.proposalRevisionId !== current.revisionId ||
      current.revisionId !== selectedCharacter?.current_revision_id ||
      selectedProposalAccepted ||
      planningPending ||
      acceptancePending
    ) return;

    const edits = selectedProposalKey && current.editProposalIdentity === selectedProposalKey
      ? normalizedEdits(current.edits)
      : {};
    const fields = Object.fromEntries(
      FIELD_KEYS.map((key) => [
        key,
        Object.hasOwn(edits, key) ? edits[key] ?? null : proposal.fields[key],
      ]),
    ) as SceneValues;
    const body: AcceptanceBody = {
      character_id: current.characterId,
      character_revision_id: current.revisionId,
      source_operation_key: proposalSourceOperationKey,
      proposal_index: proposalIndex,
      ...fields,
    };
    const sizeError = acceptanceSizeError(body);
    if (sizeError) {
      setError(sizeError);
      return;
    }
    setError("");
    const snapshot: PendingAcceptance = {
      key: crypto.randomUUID(),
      body,
    };
    const next = { ...current, pendingAcceptance: snapshot };
    if (!saveOperationSnapshot(next)) return;
    void acceptSnapshot(snapshot);
  }

  function changeCharacter(characterId: string) {
    const current = stateRef.current;
    if (!confirmDiscardPlan(current)) return;
    update({
      ...EMPTY,
      mode: current.mode,
      characterId,
      brief: current.unsentBrief ?? current.brief,
    });
  }

  function changeRevision(revisionId: string) {
    update({ revisionId });
  }

  function confirmDiscardPlan(current: PlanningState): boolean {
    const hasPlan = Boolean(
      current.submitted ||
      current.turns.length ||
      current.proposals.length ||
      Object.keys(current.edits).length,
    );
    return !hasPlan || window.confirm(
      "Changing the planning character clears this conversation, proposals, and edits. Continue?",
    );
  }

  function editField(key: keyof SceneFields, value: string) {
    const current = stateRef.current;
    if (!current.proposalSourceOperationKey || current.selectedProposalIndex === null) return;
    update({
      edits: { ...current.edits, [key]: isBlankPlanningText(value) ? null : value },
      editProposalIdentity: acceptedProposalIdentity(
        current.proposalSourceOperationKey,
        current.selectedProposalIndex,
      ),
    });
  }

  async function retryPlanning() {
    const current = stateRef.current;
    const exact = current.submitted;
    if (
      !exact ||
      current.pendingAcceptance ||
      !current.submittedResolved ||
      current.operation?.retry_eligible !== true
    ) return;
    const retryFailureSnapshot = current.operation;
    const operationToken = beginOperation();
    if (!operationToken) return;
    try {
      if (!saveOperationSnapshot({
        ...current,
        submittedResolved: false,
        retryPending: true,
        retryRejection: null,
        operation: null,
        response: null,
      })) return;
      const result = await call(`${operationPath(exact)}/retry`, csrfToken, "POST");
      if (inFlight.current !== operationToken) return;
      const operation = planningOperationFrom(result);
      if (!operation) throw new Error("The server returned an invalid retry receipt.");
      applyOperation(exact, operation);
    } catch (cause) {
      if (activeProject.current === projectId && inFlight.current === operationToken) {
        const rejected = isDefinitivePlanningRetryRejection(cause);
        const latest = stateRef.current;
        const currentSubmission = latest.submitted;
        if (
          currentSubmission?.key === exact.key &&
          currentSubmission.characterId === exact.characterId &&
          latest.characterId === exact.characterId &&
          latest.retryPending
        ) {
          if (rejected) {
            saveOperationSnapshot({
              ...latest,
              retryRejection: {
                operationKey: exact.key,
                failure: retryFailureSnapshot,
              },
            });
          }
          await readOperation(
            exact,
            operationToken,
            rejected ? retryFailureSnapshot : null,
          );
        }
      }
    } finally {
      finishOperation(operationToken);
    }
  }

  async function cancelPlanning() {
    const exact = stateRef.current.submitted;
    if (!exact) return;
    const operationToken = beginOperation();
    if (!operationToken) return;
    try {
      const result = await call(`${operationPath(exact)}/cancel`, csrfToken, "POST");
      const operation = planningOperationFrom(result);
      if (!operation || !hasCancellationState(operation)) {
        const current = stateRef.current;
        if (activeProject.current === projectId) {
          if (
            current.submitted?.key === exact.key &&
            current.submitted.characterId === exact.characterId &&
            current.characterId === exact.characterId &&
            inFlight.current === operationToken
          ) {
            setError(
              "Cancellation outcome could not be confirmed. Use Reconcile planning before continuing.",
            );
          }
        }
        return;
      }
      applyOperation(exact, operation);
    } catch (cause) {
      const current = stateRef.current;
      if (
        activeProject.current === projectId &&
        current.submitted?.key === exact.key &&
        current.submitted.characterId === exact.characterId &&
        current.characterId === exact.characterId &&
        inFlight.current === operationToken
      ) {
        setError(cause instanceof Error ? cause.message : "Planning cancellation failed.");
      }
    } finally {
      finishOperation(operationToken);
    }
  }

  async function readOperation(
    exact: SubmittedTurn,
    operationToken: symbol,
    rejectedRetryFailure: PlanningOperation | null = null,
  ) {
    const savedRejection = stateRef.current.retryRejection;
    const knownRejectedRetryFailure = rejectedRetryFailure ??
      (stateRef.current.retryPending && savedRejection?.operationKey === exact.key
        ? savedRejection.failure
        : null);
    const cancellation = needsReadOnlyCancellationReconciliation(stateRef.current.operation);
    const unknown = cancellation
      ? "Cancellation outcome could not be confirmed. Use Reconcile planning before continuing."
      : "Retry outcome is unknown. Use Reconcile planning before continuing.";
    const isCurrent = () =>
      activeProject.current === projectId &&
      stateRef.current.submitted?.key === exact.key &&
      stateRef.current.submitted.characterId === exact.characterId &&
      stateRef.current.characterId === exact.characterId &&
      inFlight.current === operationToken;
    try {
      const result = await call(operationPath(exact), csrfToken);
      if (!isCurrent()) return;
      const operation = planningOperationFrom(result);
      if (!operation || (cancellation && !hasCancellationState(operation))) {
        setError(unknown);
        return;
      }
      if (knownRejectedRetryFailure) {
        if (!isMatchingOperationIdentity(knownRejectedRetryFailure, operation)) {
          setError(unknown);
          return;
        }
        applyOperation(
          exact,
          operation,
          isMatchingRetryableFailure(knownRejectedRetryFailure, operation),
        );
        return;
      }
      applyOperation(exact, operation);
    } catch {
      if (isCurrent()) setError(unknown);
    }
  }

  async function reconcileOperation(exact: SubmittedTurn | null = stateRef.current.submitted) {
    if (!exact) return;
    const operationToken = beginOperation();
    if (!operationToken) return;
    try {
      await readOperation(exact, operationToken);
    } finally {
      finishOperation(operationToken);
    }
  }

  const readOnlyRecovery = state.retryPending ||
    needsReadOnlyCancellationReconciliation(state.operation);

  useEffect(() => {
    if (
      stateProjectId !== projectId ||
      !state.submitted ||
      state.submittedResolved ||
      state.pendingAcceptance
    ) return;
    const recoveryKey = `${projectId}:plan:${state.submitted.key}`;
    if (lastPlanRecovery.current === recoveryKey) return;
    lastPlanRecovery.current = recoveryKey;
    if (readOnlyRecovery) {
      void reconcileOperation(state.submitted);
    } else {
      void submit(state.submitted);
    }
    // Read retry and cancellation receipts without replaying a mutation.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [projectId, stateProjectId, state.submitted?.key]);

  useEffect(() => {
    if (
      stateProjectId !== projectId ||
      !state.pendingAcceptance
    ) return;
    const recoveryKey = `${projectId}:accept:${state.pendingAcceptance.key}`;
    if (lastAcceptanceRecovery.current === recoveryKey) return;
    lastAcceptanceRecovery.current = recoveryKey;
    void acceptSnapshot(state.pendingAcceptance);
    // Acceptance recovery reuses the saved mutation key and immutable payload.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [projectId, stateProjectId, state.pendingAcceptance?.key]);

  return (
    <section className="scene-planning" aria-labelledby="scene-planning-title">
      <h3 id="scene-planning-title">Plan a scene</h3>
      <p className="muted">
        Planning creates proposals. Accept one to save a Scene; image generation remains a separate action.
      </p>
      <label>
        Planning character
        <select
          value={state.characterId}
          disabled={busy || planningPending || acceptancePending}
          onChange={(event) => changeCharacter(event.target.value)}
        >
          <option value="">Choose a character</option>
          {characters.map((item) => (
            <option key={item.character_id} value={item.character_id}>{item.name}</option>
          ))}
        </select>
      </label>
      {selectedCharacter && (
        <label>
          Character revision
          <select
            value={state.revisionId}
            disabled={busy || planningPending || acceptancePending}
            onChange={(event) => changeRevision(event.target.value)}
          >
            <option value="">Choose a revision</option>
            {(revisions[state.characterId] ?? []).map((item) => (
              <option key={item.revision_id} value={item.revision_id}>
                Revision {item.revision_number}
                {item.revision_id === selectedCharacter.current_revision_id ? " · current" : " · historical"}
              </option>
            ))}
          </select>
        </label>
      )}
      <label>
        Planning mode
        <select
          value={state.mode}
          disabled={busy || planningPending || acceptancePending}
          onChange={(event) => update({ mode: event.target.value as PlanningState["mode"] })}
        >
          <option value="assisted">Assisted · focused field suggestions</option>
          <option value="director">Director · develop a creative direction</option>
        </select>
      </label>
      {!state.turns.length && (
        <label>
          Creative brief
          <textarea
            value={state.brief}
            disabled={busy || planningPending || acceptancePending}
            onChange={(event) => update({ brief: event.target.value })}
          />
        </label>
      )}
      {state.unsentBrief !== null && (
        <label>
          Unsent replacement brief
          <textarea value={state.unsentBrief} readOnly />
        </label>
      )}
      {state.turns.map((item, index) => (
        <p key={`${item.role}-${index}`}>
          <strong>{item.role === "creator" ? "You" : "Planner"}:</strong> {transcriptContent(item)}
        </p>
      ))}
      {state.failedInstructions.map((item) => (
        <p key={item.operationKey} className="muted" data-testid="failed-planning-instruction">
          <strong>Earlier instruction with no response:</strong> {item.content}
        </p>
      ))}
      {state.response?.status === "clarification" && (
        <p role="status">{state.response.question}</p>
      )}
      {state.response?.status === "refinement" && (
        <p role="status">{state.response.message}</p>
      )}
      {state.response?.status === "refused" && (
        <p role="alert">The planner declined this request: {state.response.reason}</p>
      )}
      {state.proposals.length > 0 && (
        <>
          <label>
            Scenario proposal
            <select
              aria-label="Scenario proposal"
              value={state.selectedProposalIndex ?? 0}
              disabled={busy || planningPending || acceptancePending}
              onChange={(event) => update(hasDetachedEdits
                ? { selectedProposalIndex: Number(event.target.value) }
                : {
                  selectedProposalIndex: Number(event.target.value),
                  edits: {},
                  editProposalIdentity: null,
                })}
            >
              {state.proposals.map((proposal, index) => (
                <option key={`${proposal.title}-${index}`} value={index}>
                  {proposal.title}
                </option>
              ))}
            </select>
          </label>
          {hasDetachedEdits && (
            <div role="status">
              <p>Saved edits belong to a different proposal and are not applied to this one.</p>
              <ul>
                {FIELD_KEYS.filter((key) => Object.hasOwn(state.edits, key)).map((key) => (
                  <li key={key}>
                    {key[0].toUpperCase() + key.slice(1)}: {state.edits[key] === null
                      ? "clear this field"
                      : state.edits[key]}
                  </li>
                ))}
              </ul>
              <button
                type="button"
                onClick={() => {
                  if (selectedProposalKey) {
                    update({ editProposalIdentity: selectedProposalKey });
                  }
                }}
                disabled={!selectedProposalKey || acceptancePending}
              >
                Apply saved edits to selected proposal
              </button>
              <button
                type="button"
                onClick={() => update({ edits: {}, editProposalIdentity: null })}
                disabled={acceptancePending}
              >
                Discard saved edits
              </button>
            </div>
          )}
          {selectedProposal && (
            <>
              <p>{selectedProposal.summary}</p>
              {selectedProposal.theme && <p><strong>Theme:</strong> {selectedProposal.theme}</p>}
              <fieldset>
                <legend>Structured proposal and creator edits</legend>
                {FIELD_KEYS.map((key) => (
                  <label key={key}>
                    {key[0].toUpperCase() + key.slice(1)}
                    <textarea
                      value={Object.hasOwn(selectedProposalEdits, key)
                        ? selectedProposalEdits[key] ?? ""
                        : selectedProposal.fields[key] ?? ""}
                      disabled={acceptancePending || hasDetachedEdits}
                      onChange={(event) => editField(key, event.target.value)}
                    />
                  </label>
                ))}
              </fieldset>
            </>
          )}
        </>
      )}
      {state.turns.length > 0 && (
        <label>
          Your next instruction or answer
          <textarea
            value={state.draftTurn}
            disabled={busy || planningPending || acceptancePending}
            onChange={(event) => update({ draftTurn: event.target.value })}
          />
        </label>
      )}
      {state.turns.length > 0 && selectedProposal && (
        <fieldset>
          <legend>Fields the planner may change</legend>
          {FIELD_KEYS.map((key) => (
            <label key={key}>
              <input
                type="checkbox"
                checked={state.refinementFields.includes(key)}
                disabled={busy || planningPending || acceptancePending}
                onChange={(event) => update({
                  refinementFields: event.target.checked
                    ? [...new Set([...stateRef.current.refinementFields, key])]
                    : stateRef.current.refinementFields.filter((field) => field !== key),
                })}
              />
              {key[0].toUpperCase() + key.slice(1)}
            </label>
          ))}
        </fieldset>
      )}
      {selectedRevision && selectedCharacter &&
        selectedRevision.revision_id !== selectedCharacter.current_revision_id && (
          <p role="status">Planning requires the current character revision. Select the current revision to start a new plan.</p>
        )}
      {proposalNeedsReplan && (
        <p role="status">
          This proposal is tied to Revision {state.proposalRevisionId ?? "unknown"}. Choose the current revision and send a new creator instruction to re-plan before accepting it.
        </p>
      )}
      {state.operation && planningOperationMessage(state.operation) && (
        <p role="status">{planningOperationMessage(state.operation)}</p>
      )}
      {!planningEnabled && (
        <p className="muted">Scene planning is unavailable.</p>
      )}
      <button
        type="button"
        onClick={startTurn}
        disabled={
          !planningEnabled || busy || planningPending || acceptancePending ||
          Boolean(state.submitted && !state.submittedResolved && !state.response) ||
          !selectedRevision ||
          selectedRevision.revision_id !== selectedCharacter?.current_revision_id ||
          isBlankPlanningText(state.turns.length ? state.draftTurn : state.brief)
        }
      >
        {busy ? "Working…" : state.turns.length ? "Send creator turn" : "Start planning"}
      </button>
      {state.submitted && !state.submittedResolved &&
        (!state.response || needsReadOnlyCancellationReconciliation(state.operation)) && (
        <button
          type="button"
          className="secondary-button"
          onClick={() => void (readOnlyRecovery
            ? reconcileOperation()
            : submit())}
          disabled={busy}
        >
          Reconcile planning
        </button>
      )}
      {state.submitted && state.submittedResolved && state.operation?.retry_eligible === true && (
        <button
          type="button"
          className="secondary-button"
          onClick={() => void retryPlanning()}
          disabled={busy || acceptancePending}
        >
          Retry planning
        </button>
      )}
      {state.submitted && planningPending && canRequestPlanningCancellation(state.operation) && (
        <button
          type="button"
          className="secondary-button"
          onClick={() => void cancelPlanning()}
          disabled={busy}
        >
          Cancel planning
        </button>
      )}
      {selectedProposal && state.proposals.length > 0 && (
        <button
          type="button"
          onClick={accept}
        disabled={busy || planningPending || (!acceptancePending && (
          !planningEnabled || selectedProposalAccepted || proposalNeedsReplan || hasDetachedEdits
        ))}
        >
          {selectedProposalAccepted ? "Scene accepted" : acceptancePending ? "Reconcile acceptance" : "Accept proposal"}
        </button>
      )}
      {acceptedProposalHasUnsavedChanges && (
        <p role="status">
          This Scene was saved with earlier values. Changes in this proposal are unsaved. Use Saved Scenes to select the saved Scene and save a revision.
        </p>
      )}
      {error && <p role="alert" className="notice error">{error}</p>}
    </section>
  );
}
