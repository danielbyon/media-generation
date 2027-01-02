import { useEffect, useRef, useState } from "react";
import type { ChangeEvent } from "react";
import type { CharacterRevision, CharacterSummary } from "./characterApi";
import { SceneBatchPanel } from "./SceneBatchPanel";
import { GenerationJobControls } from "./GenerationJobControls";
import {
  canApplySceneHistoryResponse,
  sceneGenerationHistoryVersion,
} from "./sceneHistoryAcceptance";
import { generationStatus } from "./sceneApi";
import { ScenePlanningPanel } from "./ScenePlanningPanel";
import {
  getSceneRuntimeInfo,
  getScene,
  getSceneRevision,
  listCharacterRevisions,
  listProjectCharacters,
  listSceneGenerations,
  listSceneRevisions,
  listScenes,
  registerSceneOperationTab,
} from "./sceneApi";
import { useSceneRecovery } from "./useSceneRecovery";
import type {
  SceneEnvelope,
  EffectiveSceneSnapshot,
  SceneFieldState,
  SceneFields,
  SceneGenerationPayload,
  SceneGenerationReceipt,
  SceneRuntimeInfo,
  SceneSaveContinuation,
  SceneRevision,
} from "./sceneApi";

type Props = {
  projectId: string;
  csrfToken: string;
  characterRevisionRefreshVersion: number;
};

type CharacterRevisionMap = Record<string, CharacterRevision[]>;
type SceneFieldStates = Record<keyof SceneFields, SceneFieldState>;

const EMPTY_FIELDS: SceneFields = {
  activity: "",
  location: "",
  camera: "",
  lighting: "",
  mood: "",
};

const EMPTY_FIELD_STATES: SceneFieldStates = {
  activity: "inherit",
  location: "inherit",
  camera: "inherit",
  lighting: "inherit",
  mood: "inherit",
};

const FIELD_LABELS: { key: keyof SceneFields; label: string }[] = [
  { key: "activity", label: "Activity" },
  { key: "location", label: "Location" },
  { key: "camera", label: "Camera" },
  { key: "lighting", label: "Lighting" },
  { key: "mood", label: "Mood" },
];

function fieldsFromRevision(revision: SceneRevision): SceneFields {
  return Object.fromEntries(
    FIELD_LABELS.map(({ key }) => [key, revision[key] ?? ""]),
  ) as SceneFields;
}

function fieldStatesFromRevision(revision: SceneRevision): SceneFieldStates {
  return {
    activity: revision.activity_state,
    location: revision.location_state,
    camera: revision.camera_state,
    lighting: revision.lighting_state,
    mood: revision.mood_state,
  };
}

function sameFields(first: SceneFields, second: SceneFields): boolean {
  return FIELD_LABELS.every(({ key }) => first[key] === second[key]);
}

function sameFieldStates(first: SceneFieldStates, second: SceneFieldStates): boolean {
  return FIELD_LABELS.every(({ key }) => first[key] === second[key]);
}

function sceneFieldPayload(fields: SceneFields, states: SceneFieldStates): Record<string, unknown> {
  const payload: Record<string, unknown> = {};
  for (const { key, label } of FIELD_LABELS) {
    const state = states[key];
    if (state === "replace" && fields[key].trim() === "") {
      throw new Error(`${label} needs a value when its field state is Set value.`);
    }
    payload[key] = state === "replace" ? fields[key] : null;
    payload[`${key}_state`] = state;
  }
  return payload;
}

function upsertScene(current: SceneEnvelope[], incoming: SceneEnvelope): SceneEnvelope[] {
  const id = incoming.scene.scene_id;
  const existing = current.find((item) => item.scene.scene_id === id);
  if (existing && existing.revision.revision_number > incoming.revision.revision_number) {
    return current;
  }
  return [...current.filter((item) => item.scene.scene_id !== id), incoming];
}

const ACTIVE_HISTORY_POLL_MS = 1_000;
const IDLE_HISTORY_POLL_MS = 10_000;

function hasSameAttemptIdentity(
  current: SceneGenerationReceipt,
  incoming: SceneGenerationReceipt,
): boolean {
  return Boolean(
    current.job_id && current.job_id === incoming.job_id &&
    current.attempt_id && current.attempt_id === incoming.attempt_id &&
    current.attempt_count !== undefined && current.attempt_count === incoming.attempt_count &&
    current.project_id === incoming.project_id && current.scene_id === incoming.scene_id &&
    current.request_id && current.request_id === incoming.request_id &&
    current.request_digest && current.request_digest === incoming.request_digest &&
    current.operation_key && current.operation_key === incoming.operation_key
  );
}

// A queued retry keeps the failed attempt ID until the worker claims its replacement.
// The old failure's can_retry flag may be stale after another tab submits that retry.
function isAuthorizedRetryReceipt(
  current: SceneGenerationReceipt,
  incoming: SceneGenerationReceipt,
): boolean {
  return hasSameAttemptIdentity(current, incoming) &&
    current.settled === true &&
    (current.execution_status ?? current.status) === "failed" &&
    incoming.settled !== true &&
    (incoming.execution_status ?? incoming.status) === "queued" &&
    incoming.can_retry === false;
}

function upsertGeneration(
  current: SceneGenerationReceipt[],
  receipt: SceneGenerationReceipt,
): SceneGenerationReceipt[] {
  const identity = receipt.job_id ?? receipt.request_id;
  const existing = current.find((item) => (item.job_id ?? item.request_id) === identity);
  // Initial receipts can lack an attempt ID, so attempt count also rejects older snapshots.
  if (
    existing?.attempt_count !== undefined &&
    receipt.attempt_count !== undefined &&
    receipt.attempt_count < existing.attempt_count
  ) return current;
  if (existing && existing.attempt_id === receipt.attempt_id) {
    const currentStatus = existing.execution_status ?? existing.status;
    const incomingStatus = receipt.execution_status ?? receipt.status;
    if (
      existing.settled && receipt.settled !== true &&
      !isAuthorizedRetryReceipt(existing, receipt)
    ) return current;
    if (
      currentStatus === "canceled" && (incomingStatus === "queued" || incomingStatus === "running")
    ) return current;
    if (
      currentStatus === "queued" && incomingStatus !== "queued" && incomingStatus !== "canceled"
    ) return current;
  }
  return [
    receipt,
    ...current.filter((item) => (item.job_id ?? item.request_id) !== identity),
  ];
}

function formatScene(envelope: SceneEnvelope): string {
  const description = envelope.revision.activity || envelope.revision.location;
  return description
    ? `Revision ${envelope.revision.revision_number} · ${description}`
    : `Scene ${envelope.revision.revision_number}`;
}

/** Show the immutable resolved values and revision evidence used by a Scene preview or generation. */
function SceneSnapshotDetails({
  snapshot,
  summary,
  testId,
}: {
  snapshot: EffectiveSceneSnapshot;
  summary: string;
  testId?: string;
}) {
  return (
    <details className="scene-prompt-preview" data-testid={testId}>
      <summary>{summary}</summary>
      <dl>
        {FIELD_LABELS.map(({ key, label }) => {
          const value = snapshot[key];
          const state = snapshot.field_states[key];
          return (
            <div key={key}>
              <dt>{label}</dt>
              <dd>{state === "clear" ? "Cleared" : value ?? "No value"} · {state}</dd>
              <dd>Source revision: {snapshot.field_sources[key] ?? "none"}</dd>
            </div>
          );
        })}
      </dl>
      <p><strong>Contributing revisions</strong></p>
      <ol>
        {snapshot.contributing_revisions.map((revision) => (
          <li key={revision.revision_id}>
            Scene {revision.scene_id} · revision {revision.revision_number} · {revision.revision_id}
            {revision.parent_scene_id ? ` · parent Scene ${revision.parent_scene_id}` : ""}
          </li>
        ))}
      </ol>
      <p>Snapshot SHA-256: {snapshot.snapshot_digest}</p>
    </details>
  );
}

export function SceneWorkspace({ projectId, csrfToken, characterRevisionRefreshVersion }: Props) {
  const [loading, setLoading] = useState(true);
  const [busy, setBusy] = useState(false);
  const [scenes, setScenes] = useState<SceneEnvelope[]>([]);
  const [characters, setCharacters] = useState<CharacterSummary[]>([]);
  const [characterRevisions, setCharacterRevisions] = useState<CharacterRevisionMap>({});
  const [sceneEnvelope, setSceneEnvelope] = useState<SceneEnvelope | null>(null);
  const [sceneRevisions, setSceneRevisions] = useState<SceneRevision[]>([]);
  const [selectedRevision, setSelectedRevision] = useState<SceneRevision | null>(null);
  const [compiledPrompt, setCompiledPrompt] = useState("");
  const [previewDigest, setPreviewDigest] = useState<string | null>(null);
  const [effectiveSceneSnapshot, setEffectiveSceneSnapshot] = useState<EffectiveSceneSnapshot | null>(null);
  const [previewError, setPreviewError] = useState<string | null>(null);
  const [draft, setDraft] = useState<SceneFields>(EMPTY_FIELDS);
  const [fieldStates, setFieldStates] = useState<SceneFieldStates>({ ...EMPTY_FIELD_STATES });
  const [parentSceneId, setParentSceneId] = useState<string | null>(null);
  const [characterId, setCharacterId] = useState("");
  const [characterRevisionId, setCharacterRevisionId] = useState("");
  const [promptOverride, setPromptOverride] = useState("");
  const [seed, setSeed] = useState("");
  const [width, setWidth] = useState(64);
  const [height, setHeight] = useState(64);
  const [history, setHistory] = useState<SceneGenerationReceipt[]>([]);
  // Async receipt callbacks use this ref to report whether the current history accepted a receipt.
  const generationHistoryRef = useRef<SceneGenerationReceipt[]>([]);
  const [runtimeInfo, setRuntimeInfo] = useState<SceneRuntimeInfo | null>(null);
  const [error, setError] = useState("");
  const [message, setMessage] = useState("");
  const observedCharacterRevisionVersion = useRef(characterRevisionRefreshVersion);
  const currentProjectIdRef = useRef(projectId);
  const workspaceIntentVersionRef = useRef(0);
  // Keep a blank draft when its Character binding has been deliberately changed.
  const newSceneBindingSelectionTouchedRef = useRef(false);
  const sceneSelectionInitializedRef = useRef(false);
  const displayedSceneIdRef = useRef<string | null>(null);
  const selectedRevisionIdRef = useRef<string | null>(null);
  const pendingGenerationReceiptsRef = useRef<Array<{
    receipt: SceneGenerationReceipt;
    restoreInputs: boolean;
  }>>([]);
  const generationHistoryEpochRef = useRef(0);
  const wakeHistoryPollRef = useRef<(() => void) | null>(null);
  currentProjectIdRef.current = projectId;

  // History polling also follows explicit retries after the admission marker has been cleared.
  useEffect(() => {
    const sceneId = sceneEnvelope?.scene.scene_id;
    if (!sceneId) return;
    let active = true;
    let inFlight = false;
    let wakeRequested = false;
    let timer: ReturnType<typeof setTimeout> | undefined;
    let nextPollMs = IDLE_HISTORY_POLL_MS;
    const schedule = (delay: number) => {
      if (!active) return;
      if (timer !== undefined) clearTimeout(timer);
      timer = setTimeout(() => { timer = undefined; void pollHistory(); }, delay);
    };
    async function pollHistory() {
      if (!active || inFlight) return;
      inFlight = true;
      const observedEpoch = generationHistoryEpochRef.current;
      try {
        const receipts = await listSceneGenerations(projectId, sceneId!);
        // Selection updates this ref before the old polling effect is cleaned up.
        if (canApplySceneHistoryResponse({
          active,
          requestedSceneId: sceneId!,
          selectedSceneId: displayedSceneIdRef.current,
          requestEpoch: observedEpoch,
          currentEpoch: generationHistoryEpochRef.current,
        })) {
          nextPollMs = receipts.some((receipt) => receipt.settled !== true)
            ? ACTIVE_HISTORY_POLL_MS : IDLE_HISTORY_POLL_MS;
          const historyChanged = sceneGenerationHistoryVersion(generationHistoryRef.current) !==
            sceneGenerationHistoryVersion(receipts);
          generationHistoryRef.current = receipts;
          if (historyChanged) {
            // Only changed receipt snapshots invalidate other reads.
            generationHistoryEpochRef.current += 1;
          }
          setHistory(receipts);
        }
      } catch {
        // Keep the last receipt visible; recovery and action errors report failed requests.
      } finally {
        inFlight = false;
        if (active) {
          const delay = wakeRequested ? ACTIVE_HISTORY_POLL_MS : nextPollMs;
          wakeRequested = false;
          schedule(delay);
        }
      }
    }
    wakeHistoryPollRef.current = () => {
      nextPollMs = ACTIVE_HISTORY_POLL_MS;
      if (inFlight) wakeRequested = true;
      else schedule(ACTIVE_HISTORY_POLL_MS);
    };
    schedule(ACTIVE_HISTORY_POLL_MS);
    return () => {
      active = false;
      if (timer !== undefined) clearTimeout(timer);
      if (wakeHistoryPollRef.current) wakeHistoryPollRef.current = null;
    };
  }, [projectId, sceneEnvelope?.scene.scene_id]);

  useEffect(() => {
    if (history.some((receipt) => receipt.settled !== true)) wakeHistoryPollRef.current?.();
  }, [history.some((receipt) => receipt.settled !== true)]);

  function applyGenerationInputs(receipt: SceneGenerationReceipt): void {
    setPromptOverride(receipt.prompt_override ?? "");
    setSeed(receipt.seed === null || receipt.seed === undefined ? "" : String(receipt.seed));
    if (receipt.width) setWidth(receipt.width);
    if (receipt.height) setHeight(receipt.height);
  }

  function handleGenerationReceipt(receipt: SceneGenerationReceipt, restoreInputs: boolean): boolean {
    if (receipt.project_id !== projectId) return false;
    const selectedSceneId = displayedSceneIdRef.current;
    if (selectedSceneId === null || receipt.scene_id !== selectedSceneId) {
      pendingGenerationReceiptsRef.current.push({
        receipt,
        restoreInputs: restoreInputs && selectedSceneId === null && !sceneSelectionInitializedRef.current,
      });
      return true;
    }
    const current = generationHistoryRef.current;
    const updated = upsertGeneration(current, receipt);
    if (updated === current) return false;
    generationHistoryRef.current = updated;
    setHistory(updated);
    generationHistoryEpochRef.current += 1;
    if (restoreInputs && receipt.scene_revision_id === selectedRevisionIdRef.current) {
      applyGenerationInputs(receipt);
    }
    return true;
  }

  function markWorkspaceIntent(): void {
    // Async acceptance refreshes must not replace Scene work changed by the creator.
    workspaceIntentVersionRef.current += 1;
  }

  const recovery = useSceneRecovery({
    projectId,
    activeSceneId: sceneEnvelope?.scene.scene_id ?? null,
    csrfToken,
    setError,
    setMessage,
    onSceneSaved: applySavedScene,
    onGenerationAccepted: (receipt) => handleGenerationReceipt(receipt, true),
    onGenerationReconciled: (receipt) => handleGenerationReceipt(receipt, false),
    getGenerationHistoryEpoch: () => generationHistoryEpochRef.current,
    buildGenerationPayload,
  });
  const {
    operationMarker,
    recoveryState,
    sceneMutationMarker,
    sceneMutationRecoveryState,
  } = recovery;

  const isNewScene = sceneEnvelope === null;
  const dirty = isNewScene || selectedRevision === null ||
    !sameFields(draft, fieldsFromRevision(selectedRevision)) ||
    !sameFieldStates(fieldStates, fieldStatesFromRevision(selectedRevision)) ||
    parentSceneId !== selectedRevision.parent_scene_id ||
    characterId !== selectedRevision.character_binding.character_id ||
    characterRevisionId !== selectedRevision.character_binding.revision_id;
  const generationRecoveryIsCurrent = operationMarker !== null &&
    operationMarker.project_id === projectId &&
    operationMarker.scene_id === sceneEnvelope?.scene.scene_id;
  const recoveryBlocksEditing =
    (generationRecoveryIsCurrent && recoveryState !== null) ||
    (sceneMutationMarker !== null && sceneMutationRecoveryState !== null);
  const currentCharacterRevisions = characterRevisions[characterId] ?? [];
  const selectedCharacterRevision = currentCharacterRevisions.find(
    (revision) => revision.revision_id === characterRevisionId,
  );

  useEffect(() => registerSceneOperationTab(), []);

  function applySceneData(
    envelope: SceneEnvelope,
    revisions: SceneRevision[],
    generations: SceneGenerationReceipt[],
    refreshRead?: { historyEpoch: number; targetWasDisplayed: boolean },
  ): void {
    // A job control can update history while the parallel Scene reads are pending.
    const keepNewerHistory =
      refreshRead?.targetWasDisplayed === true &&
      displayedSceneIdRef.current === envelope.scene.scene_id &&
      generationHistoryEpochRef.current !== refreshRead.historyEpoch;
    sceneSelectionInitializedRef.current = true;
    displayedSceneIdRef.current = envelope.scene.scene_id;
    selectedRevisionIdRef.current = envelope.revision.revision_id;
    newSceneBindingSelectionTouchedRef.current = false;
    const recoveredReceipts = pendingGenerationReceiptsRef.current.filter(
      ({ receipt }) => receipt.project_id === projectId && receipt.scene_id === envelope.scene.scene_id,
    );
    pendingGenerationReceiptsRef.current = pendingGenerationReceiptsRef.current.filter(
      ({ receipt }) => receipt.project_id !== projectId || receipt.scene_id !== envelope.scene.scene_id,
    );
    setSceneEnvelope(envelope);
    setSceneRevisions(revisions);
    setSelectedRevision(envelope.revision);
    setCompiledPrompt(envelope.compiled_prompt ?? "");
    setPreviewDigest(envelope.preview_digest);
    setEffectiveSceneSnapshot(envelope.effective_scene_snapshot);
    setPreviewError(envelope.preview_error);
    setDraft(fieldsFromRevision(envelope.revision));
    setFieldStates(fieldStatesFromRevision(envelope.revision));
    setParentSceneId(envelope.revision.parent_scene_id);
    setCharacterId(envelope.revision.character_binding.character_id);
    setCharacterRevisionId(envelope.revision.character_binding.revision_id);
    const recoveredHistory = recoveredReceipts.reduce(
      (current, { receipt }) => upsertGeneration(current, receipt),
      keepNewerHistory ? generationHistoryRef.current : generations,
    );
    generationHistoryRef.current = recoveredHistory;
    setHistory(recoveredHistory);
    generationHistoryEpochRef.current += 1;
    if (keepNewerHistory) wakeHistoryPollRef.current?.();
    for (const { receipt, restoreInputs } of recoveredReceipts) {
      if (restoreInputs && receipt.scene_revision_id === envelope.revision.revision_id) {
        applyGenerationInputs(receipt);
      }
    }
  }

  async function refreshScene(
    sceneId: string,
    options: { shouldApplyToWorkspace?: () => boolean } = {},
  ): Promise<boolean> {
    const requestedProjectId = projectId;
    const refreshRead = {
      historyEpoch: generationHistoryEpochRef.current,
      targetWasDisplayed: displayedSceneIdRef.current === sceneId,
    };
    const [envelope, revisions, generations] = await Promise.all([
      getScene(projectId, sceneId),
      listSceneRevisions(projectId, sceneId),
      listSceneGenerations(projectId, sceneId),
    ]);
    if (currentProjectIdRef.current !== requestedProjectId) return false;
    const applyToWorkspace = options.shouldApplyToWorkspace?.() ?? true;
    if (applyToWorkspace) applySceneData(envelope, revisions, generations, refreshRead);
    setScenes((current) => upsertScene(current, envelope));
    return applyToWorkspace;
  }

  function captureAcceptedSceneIntentVersion(): number {
    return workspaceIntentVersionRef.current;
  }

  async function refreshAcceptedScene(
    sceneId: string,
    intentVersion: number,
  ): Promise<void> {
    const previousSceneId = displayedSceneIdRef.current;
    const requestedProjectId = projectId;
    const emptyNewDraft = sceneEnvelope === null && selectedRevision === null &&
      Object.values(draft).every((value) => value === "") &&
      Object.values(fieldStates).every((state) => state === "inherit") &&
      parentSceneId === null && promptOverride === "" && seed === "" &&
      !newSceneBindingSelectionTouchedRef.current;
    const workspaceCanSelectAcceptedScene =
      !busy && !recoveryBlocksEditing &&
      ((!dirty && promptOverride === "" && seed === "") || emptyNewDraft);
    const savedScenes = await listScenes(requestedProjectId);
    if (currentProjectIdRef.current !== requestedProjectId) return;
    const acceptedScene = savedScenes.find((item) => item.scene.scene_id === sceneId);
    if (!acceptedScene) {
      throw new Error("The accepted Scene was not present in the refreshed Project list.");
    }
    setScenes((current) => upsertScene(current, acceptedScene));
    if (
      !workspaceCanSelectAcceptedScene ||
      workspaceIntentVersionRef.current !== intentVersion
    ) return;
    let applied: boolean;
    try {
      applied = await refreshScene(sceneId, {
        shouldApplyToWorkspace: () =>
          workspaceCanSelectAcceptedScene &&
          workspaceIntentVersionRef.current === intentVersion,
      });
    } catch {
      // The saved list confirms the commit. A failed editor refresh cannot make it uncertain.
      return;
    }
    if (
      !applied ||
      currentProjectIdRef.current !== requestedProjectId ||
      displayedSceneIdRef.current !== sceneId ||
      previousSceneId === sceneId
    ) {
      return;
    }
    setPromptOverride("");
    setSeed("");
    setMessage("");
  }

  function beginNewScene(): void {
    markWorkspaceIntent();
    newSceneBindingSelectionTouchedRef.current = false;
    const firstCharacter = characters[0];
    const firstRevision = firstCharacter
      ? characterRevisions[firstCharacter.character_id]?.find(
          (item) => item.revision_id === firstCharacter.current_revision_id,
        ) ?? characterRevisions[firstCharacter.character_id]?.[0]
      : undefined;
    sceneSelectionInitializedRef.current = true;
    displayedSceneIdRef.current = null;
    selectedRevisionIdRef.current = null;
    setSceneEnvelope(null);
    setSceneRevisions([]);
    setSelectedRevision(null);
    setCompiledPrompt("");
    setPreviewDigest(null);
    setEffectiveSceneSnapshot(null);
    setPreviewError(null);
    setDraft({ ...EMPTY_FIELDS });
    setFieldStates({ ...EMPTY_FIELD_STATES });
    setParentSceneId(null);
    setCharacterId(firstCharacter?.character_id ?? "");
    setCharacterRevisionId(firstRevision?.revision_id ?? "");
    setPromptOverride("");
    setSeed("");
    setWidth(64);
    setHeight(64);
    generationHistoryRef.current = [];
    setHistory([]);
    setError("");
    setMessage("");
  }

  useEffect(() => {
    let active = true;
    const isCurrent = () => active && currentProjectIdRef.current === projectId;
    async function initialize(): Promise<void> {
      setLoading(true);
      setRuntimeInfo(null);
      setBusy(false);
      const recovered = await recovery.restoreOperations(isCurrent);
      if (!isCurrent()) return;
      const { recoverySceneId, recoveredEnvelope } = recovered;

      try {
        const [nextScenes, nextCharacters, nextRuntime] = await Promise.all([
          listScenes(projectId),
          listProjectCharacters(projectId),
          getSceneRuntimeInfo(projectId),
        ]);
        const revisionEntries = await Promise.all(
          nextCharacters.map(async (character) => [
            character.character_id,
            await listCharacterRevisions(projectId, character.character_id),
          ] as const),
        );
        if (!isCurrent()) return;
        const revisionMap = Object.fromEntries(revisionEntries);
        setScenes(nextScenes);
        setCharacters(nextCharacters);
        setCharacterRevisions(revisionMap);
        setRuntimeInfo(nextRuntime);
        const desiredSceneId = recoverySceneId ?? nextScenes[0]?.scene.scene_id;
        const initialScene = nextScenes.find(
          (item) => item.scene.scene_id === desiredSceneId,
        );
        if (initialScene) {
          const [envelope, revisions, generations] = await Promise.all([
            recoveredEnvelope?.scene.scene_id === initialScene.scene.scene_id
              ? Promise.resolve(recoveredEnvelope)
              : getScene(projectId, initialScene.scene.scene_id),
            listSceneRevisions(projectId, initialScene.scene.scene_id),
            listSceneGenerations(projectId, initialScene.scene.scene_id),
          ]);
          if (!isCurrent()) return;
          applySceneData(envelope, revisions, generations);
        } else {
          const firstCharacter = nextCharacters[0];
          const firstRevision = firstCharacter
            ? revisionMap[firstCharacter.character_id]?.find(
                (item: CharacterRevision) => item.revision_id === firstCharacter.current_revision_id,
              ) ?? revisionMap[firstCharacter.character_id]?.[0]
            : undefined;
          sceneSelectionInitializedRef.current = true;
          displayedSceneIdRef.current = null;
          selectedRevisionIdRef.current = null;
          newSceneBindingSelectionTouchedRef.current = false;
          setSceneEnvelope(null);
          setCharacterId(firstCharacter?.character_id ?? "");
          setCharacterRevisionId(firstRevision?.revision_id ?? "");
        }
      } catch (cause) {
        if (!isCurrent()) return;
        setError(cause instanceof Error ? cause.message : "Could not load scenes.");
      } finally {
        if (isCurrent()) setLoading(false);
      }
    }
    void initialize();
    return () => { active = false; };
  }, [projectId, recovery.restoreOperations]);

  useEffect(() => {
    if (observedCharacterRevisionVersion.current === characterRevisionRefreshVersion) return;
    observedCharacterRevisionVersion.current = characterRevisionRefreshVersion;
    let active = true;
    async function refreshCharacters(): Promise<void> {
      try {
        const nextCharacters = await listProjectCharacters(projectId);
        const revisionEntries = await Promise.all(
          nextCharacters.map(async (character) => [
            character.character_id,
            await listCharacterRevisions(projectId, character.character_id),
          ] as const),
        );
        if (!active) return;
        setCharacters(nextCharacters);
        setCharacterRevisions(Object.fromEntries(revisionEntries));
      } catch (cause) {
        if (active) setError(cause instanceof Error ? cause.message : "Could not refresh Character revisions.");
      }
    }
    void refreshCharacters();
    return () => { active = false; };
  }, [characterRevisionRefreshVersion, projectId]);

  async function chooseScene(sceneId: string): Promise<void> {
    if (!sceneId) {
      beginNewScene();
      return;
    }
    markWorkspaceIntent();
    const requestedProjectId = projectId;
    setBusy(true);
    setError("");
    try {
      await refreshScene(sceneId);
      if (currentProjectIdRef.current !== requestedProjectId) return;
      setPromptOverride("");
      setSeed("");
      setMessage("");
    } catch (cause) {
      if (currentProjectIdRef.current !== requestedProjectId) return;
      setError(cause instanceof Error ? cause.message : "Could not load this Scene.");
    } finally {
      if (currentProjectIdRef.current === requestedProjectId) setBusy(false);
    }
  }

  async function chooseRevision(revisionId: string): Promise<void> {
    if (!sceneEnvelope || !revisionId) return;
    markWorkspaceIntent();
    const requestedProjectId = projectId;
    setBusy(true);
    setError("");
    try {
      const detail = await getSceneRevision(
        projectId,
        sceneEnvelope.scene.scene_id,
        revisionId,
      );
      if (currentProjectIdRef.current !== requestedProjectId) return;
      selectedRevisionIdRef.current = detail.revision.revision_id;
      setSelectedRevision(detail.revision);
      setCompiledPrompt(detail.compiled_prompt ?? "");
      setPreviewDigest(detail.preview_digest);
      setEffectiveSceneSnapshot(detail.effective_scene_snapshot);
      setPreviewError(detail.preview_error);
      setDraft(fieldsFromRevision(detail.revision));
      setFieldStates(fieldStatesFromRevision(detail.revision));
      setParentSceneId(detail.revision.parent_scene_id);
      setCharacterId(detail.revision.character_binding.character_id);
      setCharacterRevisionId(detail.revision.character_binding.revision_id);
      setPromptOverride("");
      setSeed("");
      setMessage("");
    } catch (cause) {
      if (currentProjectIdRef.current !== requestedProjectId) return;
      setError(cause instanceof Error ? cause.message : "Could not load this saved revision.");
    } finally {
      if (currentProjectIdRef.current === requestedProjectId) setBusy(false);
    }
  }

  function changeField(key: keyof SceneFields, value: string): void {
    markWorkspaceIntent();
    setDraft((current) => ({ ...current, [key]: value }));
    setFieldStates((current) => {
      if (value.trim() === "" && current[key] === "clear") return current;
      return { ...current, [key]: value.trim() === "" ? "inherit" : "replace" };
    });
  }

  function changeFieldState(key: keyof SceneFields, state: SceneFieldState): void {
    markWorkspaceIntent();
    setFieldStates((current) => ({ ...current, [key]: state }));
    if (state !== "replace") {
      setDraft((current) => ({ ...current, [key]: "" }));
    }
  }

  function applySavedScene(envelope: SceneEnvelope): void {
    markWorkspaceIntent();
    const sameScene = sceneEnvelope?.scene.scene_id === envelope.scene.scene_id;
    const revisions = sameScene
      ? [envelope.revision, ...sceneRevisions.filter((item) => item.revision_id !== envelope.revision.revision_id)]
      : [envelope.revision];
    applySceneData(envelope, revisions, sameScene ? generationHistoryRef.current : []);
    setScenes((current) => upsertScene(current, envelope));
  }

  function buildSceneSavePayload(): Record<string, unknown> {
    if (!characterId || !characterRevisionId) {
      throw new Error("Choose a Character and its saved revision before saving.");
    }
    const body: Record<string, unknown> = {
      character_id: characterId,
      character_revision_id: characterRevisionId,
      parent_scene_id: parentSceneId,
      ...sceneFieldPayload(draft, fieldStates),
    };
    if (sceneEnvelope) body.expected_current_revision_id = sceneEnvelope.scene.current_revision_id;
    return body;
  }

  async function saveDraft(
    continuation: SceneSaveContinuation | null = null,
  ): Promise<SceneEnvelope> {
    return recovery.saveRevision(
      sceneEnvelope?.scene.scene_id ?? null,
      buildSceneSavePayload(),
      continuation,
    );
  }

  function buildGenerationPayload(
    revision: SceneRevision,
    continuation: SceneSaveContinuation | null = null,
    savedPreviewDigest?: string,
  ): SceneGenerationPayload {
    const requestPreviewDigest = savedPreviewDigest ?? previewDigest;
    if (!requestPreviewDigest || !/^[0-9a-f]{64}$/.test(requestPreviewDigest)) {
      throw new Error("The current Scene preview is unavailable. Refresh the selected revision before generating.");
    }
    const parsedSeed = continuation
      ? continuation.seed
      : seed.trim() === "" ? null : Number(seed);
    if (parsedSeed !== null && (!Number.isInteger(parsedSeed) || parsedSeed < 0 || parsedSeed > 4_294_967_295)) {
      throw new Error("Seed must be a whole number from 0 to 4294967295.");
    }
    return {
      scene_revision_id: revision.revision_id,
      preview_digest: requestPreviewDigest,
      prompt_override: continuation
        ? continuation.prompt_override
        : promptOverride === "" ? null : promptOverride,
      seed: parsedSeed,
      width: continuation?.width ?? width,
      height: continuation?.height ?? height,
    };
  }

  function startGeneration(
    revision: SceneRevision,
    continuation: SceneSaveContinuation | null = null,
  ): Promise<void> {
    return recovery.startGeneration(
      revision,
      buildGenerationPayload(revision, continuation),
      continuation?.operation_key,
    );
  }

  function validatePromptOverride(): void {
    if (promptOverride !== "" && !promptOverride.trim()) {
      throw new Error("The exact prompt override must contain non-whitespace text.");
    }
  }

  async function saveOnly(): Promise<void> {
    if (recoveryBlocksEditing) return;
    markWorkspaceIntent();
    setBusy(true);
    setError("");
    try {
      await saveDraft();
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : "Could not save this Scene revision.");
    } finally {
      setBusy(false);
    }
  }

  async function generateSelected(): Promise<void> {
    if (recoveryBlocksEditing) return;
    if (dirty || !selectedRevision) {
      setError("Save or discard structured changes before generating.");
      return;
    }
    markWorkspaceIntent();
    setBusy(true);
    setError("");
    try {
      validatePromptOverride();
      await startGeneration(selectedRevision);
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : "Could not prepare this generation request.");
    } finally {
      setBusy(false);
    }
  }

  async function saveAndGenerate(): Promise<void> {
    if (recoveryBlocksEditing) return;
    markWorkspaceIntent();
    setBusy(true);
    setError("");
    try {
      validatePromptOverride();
      const parsedSeed = seed.trim() === "" ? null : Number(seed);
      if (parsedSeed !== null && (!Number.isInteger(parsedSeed) || parsedSeed < 0 || parsedSeed > 4_294_967_295)) {
        throw new Error("Seed must be a whole number from 0 to 4294967295.");
      }
      const continuation: SceneSaveContinuation = {
        operation_key: crypto.randomUUID(),
        prompt_override: promptOverride === "" ? null : promptOverride,
        seed: parsedSeed,
        width,
        height,
      };
      if (isNewScene || dirty) {
        await recovery.saveAndGenerate(
          sceneEnvelope?.scene.scene_id ?? null,
          buildSceneSavePayload(),
          continuation,
        );
      } else {
        if (!selectedRevision) throw new Error("Choose a saved SceneRevision before generating.");
        await startGeneration(selectedRevision);
      }
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : "Could not save and generate this Scene.");
    } finally {
      setBusy(false);
    }
  }

  async function runRecoveryAction(action: () => Promise<void>): Promise<void> {
    setBusy(true);
    try {
      await action();
    } finally {
      setBusy(false);
    }
  }

  function replayOriginal(): Promise<void> {
    return runRecoveryAction(() => recovery.replayOriginal());
  }

  function checkReceipt(): Promise<void> {
    return runRecoveryAction(() => recovery.checkReceipt());
  }

  function reconcileMissingPayload(): Promise<void> {
    return runRecoveryAction(() => recovery.reconcileMissingPayload());
  }

  function reconcileUnverifiedGeneration(): Promise<void> {
    return runRecoveryAction(() => recovery.reconcileUnverifiedGeneration());
  }

  function dismissGenerationConflict(): void {
    recovery.dismissGenerationConflict();
  }

  function replaySceneMutation(): Promise<void> {
    return runRecoveryAction(() => recovery.replaySceneMutation());
  }

  function checkSceneMutationReceipt(): Promise<void> {
    return runRecoveryAction(() => recovery.checkSceneMutationReceipt());
  }

  function reconcileUnverifiedSceneMutation(): Promise<void> {
    return runRecoveryAction(() => recovery.reconcileUnverifiedSceneMutation());
  }

  function reconcileMissingSceneMutation(): Promise<void> {
    return runRecoveryAction(() => recovery.reconcileMissingSceneMutation());
  }

  function dismissSceneMutationConflict(): void {
    recovery.dismissSceneMutationConflict();
  }

  function discardDraft(): void {
    if (!selectedRevision) {
      beginNewScene();
      return;
    }
    markWorkspaceIntent();
    setDraft(fieldsFromRevision(selectedRevision));
    setFieldStates(fieldStatesFromRevision(selectedRevision));
    setParentSceneId(selectedRevision.parent_scene_id);
    setCharacterId(selectedRevision.character_binding.character_id);
    setCharacterRevisionId(selectedRevision.character_binding.revision_id);
    setMessage("Unsaved structured changes were discarded.");
    setError("");
  }

  function updateDimension(
    setter: (value: number) => void,
    event: ChangeEvent<HTMLInputElement>,
  ): void {
    const parsed = Number(event.target.value);
    if (Number.isInteger(parsed) && parsed >= 1 && parsed <= 8192) {
      markWorkspaceIntent();
      setter(parsed);
    }
  }

  if (loading) {
    return <section className="scene-workspace" aria-label="Scenes">Loading saved Scenes…</section>;
  }

  return (
    <section className="scene-workspace" aria-labelledby="scene-workspace-title">
      <header className="scene-workspace-heading">
        <div>
          <p className="eyebrow">SCENE REVISIONS</p>
          <h2 id="scene-workspace-title">Scenes</h2>
          <p className="muted">Save structured intent as a revision, then generate from the saved version you select.</p>
        </div>
        <button className="secondary-button" type="button" onClick={beginNewScene} disabled={busy || recoveryBlocksEditing}>
          New Scene
        </button>
      </header>

      {runtimeInfo && (
        <aside className="notice" aria-label="Active generation adapter">
          <strong>Active adapter: {runtimeInfo.display_name}</strong>
          <p className="muted">Adapter ID: {runtimeInfo.adapter_id}</p>
          <p className="muted">
            {runtimeInfo.applicable_prompt_transformation === "identity"
              ? "The adapter sends the effective prompt unchanged."
              : "The adapter manages how the effective prompt is transformed."}
          </p>
          <p className="muted" data-testid="scene-runtime-configuration">
            Configuration: {runtimeInfo.configuration_identity.candidate_id ?? runtimeInfo.configuration_identity.configuration_sha256}
          </p>
          <p className="muted" data-testid="scene-runtime-limits">
            Maximum {runtimeInfo.workload_limits.max_width} × {runtimeInfo.workload_limits.max_height};
            {" "}width {runtimeInfo.workload_limits.min_width}–{runtimeInfo.workload_limits.max_width} and height {runtimeInfo.workload_limits.min_height}–{runtimeInfo.workload_limits.max_height};
            {" "}dimension multiple {runtimeInfo.workload_limits.dimension_multiple};
            {" "}references {runtimeInfo.workload_limits.supports_references ? "up to " + runtimeInfo.workload_limits.max_references : "unsupported"};
            {" "}editing {runtimeInfo.workload_limits.supports_editing ? "up to " + runtimeInfo.workload_limits.max_source_images + " source images" : "unsupported"};
            {" "}operations {runtimeInfo.workload_limits.supported_operations.join(", ")}.
          </p>
        </aside>
      )}

      {error && <p className="notice error" role="alert">{error}</p>}
      {message && <p className="notice success" role="status">{message}</p>}

      <SceneBatchPanel
        key={projectId}
        projectId={projectId}
        csrfToken={csrfToken}
        scenes={scenes}
        defaultDimensions={{
          width: runtimeInfo?.workload_limits.default_width ?? null,
          height: runtimeInfo?.workload_limits.default_height ?? null,
        }}
      />

      <ScenePlanningPanel
        planningEnabled={runtimeInfo?.scene_planning_enabled === true}
        projectId={projectId}
        csrfToken={csrfToken}
        characters={characters}
        revisions={characterRevisions}
        onSceneAcceptanceStarted={captureAcceptedSceneIntentVersion}
        onSceneAccepted={refreshAcceptedScene}
      />

      {sceneMutationMarker && sceneMutationRecoveryState && (
        <section className="scene-recovery" aria-label="Scene save recovery">
          <div>
            <strong>Scene save needs confirmation</strong>
            <p className="muted">
              {sceneMutationRecoveryState === "checking" && "Checking the server receipt before offering a replay…"}
              {sceneMutationRecoveryState === "replay" && "No receipt exists. The original Scene save is available for exact replay."}
              {sceneMutationRecoveryState === "missing" && "No receipt is visible and the temporary Scene save payload is unavailable. Reconcile the operation before continuing."}
              {sceneMutationRecoveryState === "unverified" && "The server confirms this operation identity, but the original Scene save contents cannot be verified."}
              {sceneMutationRecoveryState === "conflict" && "The server receipt differs from the local Scene save. Do not replay it."}
              {sceneMutationRecoveryState === "check_failed" && "The Scene save receipt could not be checked. Replay is disabled until the receipt can be confirmed absent."}
            </p>
          </div>
          <div className="scene-actions">
            {sceneMutationRecoveryState === "replay" && (
              <button className="primary-button" type="button" onClick={replaySceneMutation} disabled={busy}>
                Replay exact Scene save
              </button>
            )}
            {sceneMutationRecoveryState === "missing" && (
              <button className="primary-button" type="button" onClick={reconcileMissingSceneMutation} disabled={busy}>
                Reconcile missing save
              </button>
            )}
            {sceneMutationRecoveryState === "unverified" && (
              <button className="primary-button" type="button" onClick={reconcileUnverifiedSceneMutation} disabled={busy}>
                Confirm saved Scene revision
              </button>
            )}
            {sceneMutationRecoveryState === "conflict" && (
              <button className="secondary-button" type="button" onClick={dismissSceneMutationConflict} disabled={busy}>
                Dismiss local conflict marker
              </button>
            )}
            <button className="secondary-button" type="button" onClick={checkSceneMutationReceipt} disabled={busy}>
              Check Scene receipt
            </button>
          </div>
          <small>
            {sceneMutationMarker.operation_kind} · operation {sceneMutationMarker.operation_key.slice(0, 8)}
            {sceneMutationMarker.scene_id ? ` · Scene ${sceneMutationMarker.scene_id}` : " · new Scene"}
          </small>
        </section>
      )}

      {generationRecoveryIsCurrent && operationMarker && recoveryState && (
        <section className="scene-recovery" aria-label="Generation recovery">
          <div>
            <strong>
              {recoveryState === "polling" || recoveryState === "auth_expired"
                ? "Generation status"
                : "Generation operation needs confirmation"}
            </strong>
            <p className="muted">
              {recoveryState === "polling" && "The request is durably recorded. This Scene checks its authenticated status until execution finishes."}
              {recoveryState === "auth_expired" && "Status checks paused because the session expired. Sign in again to resume tracking this operation."}
              {recoveryState === "checking" && "Checking the server receipt before offering replay…"}
              {recoveryState === "replay" && "No receipt exists. The original request is available for exact replay."}
              {recoveryState === "missing" && "No receipt is visible and the temporary request payload is unavailable. Keep this marker for reconciliation."}
              {recoveryState === "unverified" && "The server confirms this operation identity, but its original request contents are unavailable."}
              {recoveryState === "conflict" && "The receipt does not match this operation marker. Do not replay it."}
              {recoveryState === "check_failed" && "The server receipt could not be checked. Replay is disabled until the receipt can be confirmed absent."}
              {recoveryState === "blocked" && "This request is incompatible with the selected runtime. The durable marker is retained; update the runtime selection before continuing."}
              {recoveryState === "ambiguous" && "The execution outcome is ambiguous. Reconcile its journal before continuing; automatic status polling is paused."}
              {recoveryState === "attention_required" && "The worker needs operator attention. The durable marker is retained and automatic polling is paused."}
            </p>
          </div>
          <div className="scene-actions">
            {recoveryState === "replay" && (
              <button className="primary-button" type="button" onClick={replayOriginal} disabled={busy}>
                Replay exact request
              </button>
            )}
            {recoveryState === "missing" && (
              <button className="primary-button" type="button" onClick={reconcileMissingPayload} disabled={busy}>
                Reconcile missing payload
              </button>
            )}
            {recoveryState === "unverified" && (
              <button className="primary-button" type="button" onClick={reconcileUnverifiedGeneration} disabled={busy}>
                Confirm receipt identity
              </button>
            )}
            {recoveryState === "conflict" && (
              <button className="secondary-button" type="button" onClick={dismissGenerationConflict} disabled={busy}>
                Dismiss local conflict marker
              </button>
            )}
            <button className="secondary-button" type="button" onClick={checkReceipt} disabled={busy}>
              Check receipt
            </button>
          </div>
          <small>Operation {operationMarker.operation_key.slice(0, 8)} · revision {operationMarker.scene_revision_id}</small>
        </section>
      )}

      {characters.length === 0 ? (
        <div className="empty-state">
          <h3>Create or link a Character first</h3>
          <p className="muted">A SceneRevision pins one saved CharacterRevision.</p>
        </div>
      ) : (
        <div className="scene-layout">
          <aside className="scene-list-panel" aria-label="Saved Scenes">
            <label htmlFor="scene-selection">Saved Scenes</label>
            <select
              id="scene-selection"
              value={sceneEnvelope?.scene.scene_id ?? ""}
              onChange={(event) => { void chooseScene(event.target.value); }}
              disabled={busy || recoveryBlocksEditing}
            >
              <option value="">New Scene</option>
              {scenes.map((item) => (
                <option key={item.scene.scene_id} value={item.scene.scene_id}>
                  {formatScene(item)}
                </option>
              ))}
            </select>
            {sceneEnvelope && sceneRevisions.length > 0 && (
              <>
                <label htmlFor="scene-revision-selection">Saved revision</label>
                <select
                  id="scene-revision-selection"
                  value={selectedRevision?.revision_id ?? ""}
                  onChange={(event) => { void chooseRevision(event.target.value); }}
                  disabled={busy || recoveryBlocksEditing}
                >
                  {sceneRevisions.map((revision) => (
                    <option key={revision.revision_id} value={revision.revision_id}>
                      Revision {revision.revision_number} · {new Date(revision.created_at).toLocaleString()}
                    </option>
                  ))}
                </select>
                <p className="muted">Current head: revision {sceneRevisions.find((item) => item.revision_id === sceneEnvelope.scene.current_revision_id)?.revision_number ?? "unknown"}</p>
              </>
            )}
          </aside>

          <div className="scene-editor">
            <div className="scene-editor-heading">
              <div>
                <h3>{isNewScene ? "New Scene draft" : `Scene · revision ${selectedRevision?.revision_number ?? ""}`}</h3>
                <p className="muted">Saving creates a new immutable revision. It does not accept generated output.</p>
              </div>
              {dirty && <span className="count-pill">Unsaved changes</span>}
            </div>

            <div className="scene-form-grid">
              <label htmlFor="scene-parent-selection">
                Parent Scene
                <select
                  id="scene-parent-selection"
                  value={parentSceneId ?? ""}
                  onChange={(event) => {
                    markWorkspaceIntent();
                    setParentSceneId(event.target.value || null);
                  }}
                  disabled={busy || recoveryBlocksEditing}
                >
                  <option value="">No parent</option>
                  {scenes
                    .filter((item) => item.scene.scene_id !== sceneEnvelope?.scene.scene_id)
                    .map((item) => (
                      <option key={item.scene.scene_id} value={item.scene.scene_id}>
                        {formatScene(item)}
                      </option>
                    ))}
                </select>
              </label>
              <label>
                Character
                <select
                  value={characterId}
                  onChange={(event) => {
                    markWorkspaceIntent();
                    if (sceneEnvelope === null) {
                      newSceneBindingSelectionTouchedRef.current = true;
                    }
                    const nextId = event.target.value;
                    setCharacterId(nextId);
                    const profile = characters.find((item) => item.character_id === nextId);
                    const revisions = characterRevisions[nextId] ?? [];
                    setCharacterRevisionId(
                      revisions.find((item) => item.revision_id === profile?.current_revision_id)?.revision_id ??
                      revisions[0]?.revision_id ?? "",
                    );
                  }}
                  disabled={busy || recoveryBlocksEditing}
                >
                  {characters.map((character) => (
                    <option key={character.character_id} value={character.character_id}>{character.name}</option>
                  ))}
                </select>
              </label>
              <label>
                Character revision
                <select
                  value={characterRevisionId}
                  onChange={(event) => {
                    markWorkspaceIntent();
                    if (sceneEnvelope === null) {
                      newSceneBindingSelectionTouchedRef.current = true;
                    }
                    setCharacterRevisionId(event.target.value);
                  }}
                  disabled={busy || recoveryBlocksEditing}
                >
                  {currentCharacterRevisions.map((revision) => (
                    <option key={revision.revision_id} value={revision.revision_id}>
                      Revision {revision.revision_number} · {new Date(revision.created_at).toLocaleString()}
                    </option>
                  ))}
                </select>
              </label>
            {selectedCharacterRevision && (
              <details className="scene-prompt-preview" open>
                <summary>
                  Pinned CharacterRevision {selectedCharacterRevision.revision_number} attributes
                </summary>
                {selectedCharacterRevision.attributes.length === 0 ? (
                  <p className="muted">This revision has no attributes.</p>
                ) : (
                  <ul aria-label="Pinned CharacterRevision attributes">
                    {selectedCharacterRevision.attributes.map((attribute) => (
                      <li key={attribute.key}>
                        <strong>{attribute.key}:</strong> {attribute.value} · {attribute.locked ? "Locked" : "Unlocked"}
                      </li>
                    ))}
                  </ul>
                )}
              </details>
            )}
              {FIELD_LABELS.map(({ key, label }) => (
                <label key={key}>
                  {label}
                  <select
                    aria-label={`${label} field state`}
                    value={fieldStates[key]}
                    onChange={(event) => changeFieldState(key, event.target.value as SceneFieldState)}
                    disabled={busy || recoveryBlocksEditing}
                  >
                    <option value="inherit">Inherit from parent</option>
                    <option value="replace">Set value</option>
                    <option value="clear">Clear inherited value</option>
                  </select>
                  <input
                    aria-label={label}
                    value={draft[key]}
                    onChange={(event) => changeField(key, event.target.value)}
                    maxLength={4000}
                    disabled={busy || recoveryBlocksEditing}
                  />
                </label>
              ))}
            </div>

            {!isNewScene && (
              <details className="scene-prompt-preview">
                <summary>Compiled structured prompt for selected saved revision</summary>
                <pre>{compiledPrompt || "No structured prompt text. Add a descriptor or use an exact prompt override."}</pre>
              </details>
            )}

            {previewError && (
              <p className="notice" role="status" data-testid="scene-preview-error">
                Generation preview unavailable: {previewError}
              </p>
            )}
            {effectiveSceneSnapshot && (
              <SceneSnapshotDetails
                snapshot={effectiveSceneSnapshot}
                summary="Resolved effective Scene and field provenance"
                testId="scene-effective-snapshot"
              />
            )}

            <label className="scene-override-label" htmlFor="scene-prompt-override">
              Exact prompt override <span className="muted">(optional, saved with this generation request only)</span>
            </label>
            <textarea
              id="scene-prompt-override"
              value={promptOverride}
              onChange={(event) => {
                markWorkspaceIntent();
                setPromptOverride(event.target.value);
              }}
              rows={5}
              maxLength={48_000}
              disabled={busy || recoveryBlocksEditing}
              placeholder="Leave blank to use the compiled prompt. Whitespace and line breaks are preserved."
            />

            <details className="scene-prompt-preview" open>
              <summary>Effective prompt for the next request</summary>
              <pre data-testid="scene-effective-prompt">
                {promptOverride !== ""
                  ? promptOverride
                  : dirty
                    ? "The structured draft has not been compiled yet."
                    : compiledPrompt || "No structured prompt text. Add a descriptor or use an exact prompt override."}
              </pre>
              <p className="muted">
                {promptOverride !== ""
                  ? dirty
                    ? "The exact override will be submitted after Save & Generate saves this draft."
                    : "The exact override will be submitted; the saved structured intent is unchanged."
                  : dirty
                    ? isNewScene
                      ? "This new Scene draft is not compiled yet. Save Revision to inspect its prompt before Generate, or use Save & Generate."
                      : "The saved preview above is for the selected revision, not these unsaved edits. Save Revision to compile and inspect them before Generate, or use Save & Generate."
                    : "The compiled structured prompt will be submitted."}
              </p>
            </details>

            <div className="scene-generation-options">
              <label>
                Seed
                <input
                  type="number"
                  min="0"
                  max="4294967295"
                  step="1"
                  value={seed}
                  onChange={(event) => {
                    markWorkspaceIntent();
                    setSeed(event.target.value);
                  }}
                  disabled={busy || recoveryBlocksEditing}
                />
              </label>
              <label>
                Width
                <input type="number" min="1" max="8192" step="1" value={width} onChange={(event) => updateDimension(setWidth, event)} disabled={busy || recoveryBlocksEditing} />
              </label>
              <label>
                Height
                <input type="number" min="1" max="8192" step="1" value={height} onChange={(event) => updateDimension(setHeight, event)} disabled={busy || recoveryBlocksEditing} />
              </label>
            </div>

            <div className="scene-actions">
              <button className="secondary-button" type="button" onClick={saveOnly} disabled={busy || recoveryBlocksEditing || !characterRevisionId}>
                Save Revision
              </button>
              <button className="secondary-button" type="button" onClick={discardDraft} disabled={busy || recoveryBlocksEditing || !dirty}>
                Discard draft
              </button>
              <button className="primary-button" type="button" onClick={generateSelected} disabled={busy || recoveryBlocksEditing || dirty || !selectedRevision}>
                Generate
              </button>
              <button className="primary-button" type="button" onClick={saveAndGenerate} disabled={busy || recoveryBlocksEditing || !characterRevisionId}>
                Save &amp; Generate
              </button>
            </div>
          </div>
        </div>
      )}

      {sceneEnvelope && (
        <section className="scene-history" aria-labelledby="scene-history-title">
          <div className="reference-list-heading">
            <h3 id="scene-history-title">Generation history</h3>
            <span className="muted">{history.length} requests</span>
          </div>
          <p className="generation-live-status" role="status" aria-live="polite" aria-atomic="true">
            {history.map((item) => `Job ${item.job_id}: ${generationStatus(item)}`).join(". ")}
          </p>
          {history.length === 0 ? (
            <p className="muted">No images have been generated from this Scene yet.</p>
          ) : (
            <ul className="scene-generation-list">
              {history.map((item) => (
                <li key={item.job_id ?? item.request_id}>
                  <div className="scene-generation-heading">
                    <strong>Revision {sceneRevisions.find((revision) => revision.revision_id === item.scene_revision_id)?.revision_number ?? "unknown"}</strong>
                    <span className="count-pill">{generationStatus(item)}</span>
                  </div>
                  <GenerationJobControls projectId={projectId} csrfToken={csrfToken} receipt={item}
                    showStatus={false}
                    onRefresh={() => wakeHistoryPollRef.current?.()}
                  onUpdated={(receipt) => {
                    generationHistoryEpochRef.current += 1;
                    const updated = generationHistoryRef.current.map((entry) =>
                      entry.job_id === receipt.job_id ? receipt : entry);
                    generationHistoryRef.current = updated;
                    setHistory(updated);
                  }} />
                  {(item.dispatch_state || item.worker_state) && (
                    <p className="muted">
                      Dispatch {item.dispatch_state ?? "unknown"}
                      {item.admission_decision ? " · admission " + item.admission_decision : ""}
                      {item.worker_state ? " · worker " + item.worker_state : ""}
                    </p>
                  )}
                  {(item.actionable_reason || item.worker_actionable_reason) && (
                    <p className="notice">
                      {item.actionable_reason ?? item.worker_actionable_reason}
                    </p>
                  )}
                  <details>
                    <summary>Prompt details</summary>
                    <p><strong>Compiled prompt</strong></p>
                    <pre>{item.compiled_prompt ?? "Prompt unavailable"}</pre>
                    <p><strong>Prompt override</strong></p>
                    <pre>{item.prompt_override ?? "None; the compiled prompt was used."}</pre>
                    <p><strong>Effective prompt</strong></p>
                    <pre>{item.effective_prompt ?? "Prompt unavailable"}</pre>
                  </details>
                  {item.effective_scene_snapshot && (
                    <SceneSnapshotDetails
                      snapshot={item.effective_scene_snapshot}
                      summary="Effective Scene snapshot"
                      testId="generation-effective-scene-snapshot"
                    />
                  )}
                  {item.execution_provenance && (
                    <details>
                      <summary>Execution provenance</summary>
                      {item.execution_provenance.attempts?.map((attempt, index) => (
                        <section key={attempt.attempt_id ?? index}>
                          <p><strong>Attempt {attempt.attempt_number ?? "unknown"}</strong>{attempt.status ? " · " + attempt.status : ""}</p>
                          <p>
                            Prompt transformation: {
                              attempt.backend_prompt_transformation === "identity"
                                ? "Used unchanged"
                                : attempt.backend_prompt_transformation === "different_from_effective_prompt"
                                  ? "Transformed by adapter"
                                  : "Unavailable"
                            }
                          </p>
                          <p><strong>Model-facing prompt</strong></p>
                          <pre>{attempt.model_facing_prompt ?? "Unavailable"}</pre>
                          {attempt.ordered_inputs && attempt.ordered_inputs.length > 0 && (
                            <ol>
                              {attempt.ordered_inputs.map((input, inputIndex) => (
                                <li key={input.artifact_id + "-" + inputIndex}>
                                  {input.role.length > 0
                                    ? input.role[0].toUpperCase() + input.role.slice(1)
                                    : "Input"}: {input.artifact_id} · SHA-256 {input.sha256}
                                </li>
                              ))}
                            </ol>
                          )}
                        </section>
                      ))}
                      {item.execution_provenance.output && (
                        <p>
                          Output {item.execution_provenance.output.artifact_id} · SHA-256 {item.execution_provenance.output.sha256}
                          {" "}· Integrity: {item.execution_provenance.output.integrity_status}
                        </p>
                      )}
                    </details>
                  )}
                  {item.artifact_id && (
                    <img
                      src={`/api/projects/${encodeURIComponent(projectId)}/scenes/${encodeURIComponent(sceneEnvelope.scene.scene_id)}/artifacts/${encodeURIComponent(item.artifact_id)}/image`}
                      alt={`Generated image from Scene revision ${item.scene_revision_id}`}
                      loading="lazy"
                    />
                  )}
                  <small>{item.job_id ? `Job ${item.job_id}` : "Admission pending"}</small>
                </li>
              ))}
            </ul>
          )}
        </section>
      )}
    </section>
  );
}
