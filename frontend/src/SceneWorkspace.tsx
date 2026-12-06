import { useEffect, useState } from "react";
import type { ChangeEvent } from "react";
import type { CharacterRevision, CharacterSummary } from "./characterApi";
import {
  SceneApiError,
  clearSceneGenerationOperation,
  createScene,
  getScene,
  getSceneGenerationOperation,
  getSceneRevision,
  listCharacterRevisions,
  listProjectCharacters,
  listSceneGenerations,
  listSceneRevisions,
  listScenes,
  readSceneGenerationMarker,
  readSceneGenerationPayload,
  saveSceneRevision,
  submitSceneGeneration,
  writeSceneGenerationOperation,
} from "./sceneApi";
import type {
  SceneEnvelope,
  SceneFields,
  SceneGenerationMarker,
  SceneGenerationPayload,
  SceneGenerationReceipt,
  SceneRevision,
  StoredSceneGeneration,
} from "./sceneApi";

type Props = {
  projectId: string;
  csrfToken: string;
};

type RecoveryState = "checking" | "replay" | "missing" | "conflict" | "check_failed" | null;
type CharacterRevisionMap = Record<string, CharacterRevision[]>;

const EMPTY_FIELDS: SceneFields = {
  activity: "",
  location: "",
  camera: "",
  lighting: "",
  mood: "",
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

function sameFields(first: SceneFields, second: SceneFields): boolean {
  return FIELD_LABELS.every(({ key }) => first[key] === second[key]);
}

function optionalFields(fields: SceneFields): Record<string, string | null> {
  return Object.fromEntries(
    FIELD_LABELS.map(({ key }) => [key, fields[key] === "" ? null : fields[key]]),
  );
}

function isDurableReceipt(
  value: SceneGenerationReceipt | { status: "absent" },
): value is SceneGenerationReceipt {
  return "durable_admission" in value && value.durable_admission === true;
}

function receiptMatches(
  marker: SceneGenerationMarker,
  receipt: SceneGenerationReceipt,
  stored: StoredSceneGeneration | null,
): boolean {
  if (
    receipt.project_id !== marker.project_id ||
    receipt.scene_id !== marker.scene_id ||
    receipt.scene_revision_id !== marker.scene_revision_id
  ) return false;
  if (stored === null) return true;
  try {
    const payload = JSON.parse(stored.body) as SceneGenerationPayload;
    return (
      payload.scene_revision_id === receipt.scene_revision_id &&
      payload.prompt_override === (receipt.prompt_override ?? null) &&
      payload.seed === (receipt.seed ?? null) &&
      payload.width === receipt.width &&
      payload.height === receipt.height
    );
  } catch {
    return false;
  }
}

function formatScene(envelope: SceneEnvelope): string {
  const description = envelope.revision.activity || envelope.revision.location;
  return description
    ? `Revision ${envelope.revision.revision_number} · ${description}`
    : `Scene ${envelope.revision.revision_number}`;
}

export function SceneWorkspace({ projectId, csrfToken }: Props) {
  const [loading, setLoading] = useState(true);
  const [busy, setBusy] = useState(false);
  const [scenes, setScenes] = useState<SceneEnvelope[]>([]);
  const [characters, setCharacters] = useState<CharacterSummary[]>([]);
  const [characterRevisions, setCharacterRevisions] = useState<CharacterRevisionMap>({});
  const [sceneEnvelope, setSceneEnvelope] = useState<SceneEnvelope | null>(null);
  const [sceneRevisions, setSceneRevisions] = useState<SceneRevision[]>([]);
  const [selectedRevision, setSelectedRevision] = useState<SceneRevision | null>(null);
  const [compiledPrompt, setCompiledPrompt] = useState("");
  const [draft, setDraft] = useState<SceneFields>(EMPTY_FIELDS);
  const [characterId, setCharacterId] = useState("");
  const [characterRevisionId, setCharacterRevisionId] = useState("");
  const [promptOverride, setPromptOverride] = useState("");
  const [seed, setSeed] = useState("");
  const [width, setWidth] = useState(64);
  const [height, setHeight] = useState(64);
  const [history, setHistory] = useState<SceneGenerationReceipt[]>([]);
  const [operationMarker, setOperationMarker] = useState<SceneGenerationMarker | null>(null);
  const [recoveryState, setRecoveryState] = useState<RecoveryState>(null);
  const [error, setError] = useState("");
  const [message, setMessage] = useState("");

  const isNewScene = sceneEnvelope === null;
  const dirty = isNewScene || selectedRevision === null ||
    !sameFields(draft, fieldsFromRevision(selectedRevision)) ||
    characterId !== selectedRevision.character_binding.character_id ||
    characterRevisionId !== selectedRevision.character_binding.revision_id;
  const recoveryBlocksEditing = operationMarker !== null && recoveryState !== null;
  const currentCharacterRevisions = characterRevisions[characterId] ?? [];

  function applySceneData(
    envelope: SceneEnvelope,
    revisions: SceneRevision[],
    generations: SceneGenerationReceipt[],
  ): void {
    setSceneEnvelope(envelope);
    setSceneRevisions(revisions);
    setSelectedRevision(envelope.revision);
    setCompiledPrompt(envelope.compiled_prompt);
    setDraft(fieldsFromRevision(envelope.revision));
    setCharacterId(envelope.revision.character_binding.character_id);
    setCharacterRevisionId(envelope.revision.character_binding.revision_id);
    setHistory(generations);
  }

  async function refreshScene(sceneId: string): Promise<void> {
    const [envelope, revisions, generations] = await Promise.all([
      getScene(projectId, sceneId),
      listSceneRevisions(projectId, sceneId),
      listSceneGenerations(projectId, sceneId),
    ]);
    applySceneData(envelope, revisions, generations);
    setScenes((current) => {
      const next = current.filter((item) => item.scene.scene_id !== sceneId);
      return [...next, envelope];
    });
  }

  function beginNewScene(): void {
    const firstCharacter = characters[0];
    const firstRevision = firstCharacter
      ? characterRevisions[firstCharacter.character_id]?.find(
          (item) => item.revision_id === firstCharacter.current_revision_id,
        ) ?? characterRevisions[firstCharacter.character_id]?.[0]
      : undefined;
    setSceneEnvelope(null);
    setSceneRevisions([]);
    setSelectedRevision(null);
    setCompiledPrompt("");
    setDraft({ ...EMPTY_FIELDS });
    setCharacterId(firstCharacter?.character_id ?? "");
    setCharacterRevisionId(firstRevision?.revision_id ?? "");
    setPromptOverride("");
    setSeed("");
    setWidth(64);
    setHeight(64);
    setHistory([]);
    setError("");
    setMessage("");
  }

  async function inspectOperation(marker: SceneGenerationMarker): Promise<void> {
    setRecoveryState("checking");
    setError("");
    const receipt = await getSceneGenerationOperation(
      marker.project_id,
      marker.operation_key,
    );
    if (isDurableReceipt(receipt)) {
      const stored = readSceneGenerationPayload(marker);
      if (!receiptMatches(marker, receipt, stored)) {
        setRecoveryState("conflict");
        setError("The saved operation key has a receipt for different request content. Reconcile it before continuing.");
        return;
      }
      clearSceneGenerationOperation(marker);
      setOperationMarker(null);
      setRecoveryState(null);
      setPromptOverride(receipt.prompt_override ?? "");
      setSeed(receipt.seed === null || receipt.seed === undefined ? "" : String(receipt.seed));
      if (receipt.width) setWidth(receipt.width);
      if (receipt.height) setHeight(receipt.height);
      setMessage(`The request is durably recorded with status “${receipt.status}”.`);
      if (marker.scene_id === sceneEnvelope?.scene.scene_id) {
        setHistory(await listSceneGenerations(projectId, marker.scene_id));
      }
      return;
    }
    setRecoveryState(readSceneGenerationPayload(marker) ? "replay" : "missing");
  }

  useEffect(() => {
    let active = true;
    async function initialize(): Promise<void> {
      setLoading(true);
      let marker = readSceneGenerationMarker(projectId);
      const recoverySceneId = marker?.scene_id;
      setOperationMarker(marker);
      if (marker) {
        setRecoveryState("checking");
        try {
          const receipt = await getSceneGenerationOperation(
            projectId,
            marker.operation_key,
          );
          if (!active) return;
          if (isDurableReceipt(receipt)) {
            const stored = readSceneGenerationPayload(marker);
            if (!receiptMatches(marker, receipt, stored)) {
              setRecoveryState("conflict");
              setError("The saved operation key has a receipt for different request content. Reconcile it before continuing.");
            } else {
              clearSceneGenerationOperation(marker);
              setOperationMarker(null);
              setRecoveryState(null);
              setPromptOverride(receipt.prompt_override ?? "");
              setSeed(receipt.seed === null || receipt.seed === undefined ? "" : String(receipt.seed));
              if (receipt.width) setWidth(receipt.width);
              if (receipt.height) setHeight(receipt.height);
              setMessage(`The request is durably recorded with status “${receipt.status}”.`);
              marker = null;
            }
          } else {
            setRecoveryState(readSceneGenerationPayload(marker) ? "replay" : "missing");
          }
        } catch (cause) {
          if (!active) return;
          setRecoveryState("check_failed");
          setError(cause instanceof Error ? cause.message : "Could not check the generation receipt.");
        }
      }

      try {
        const [nextScenes, nextCharacters] = await Promise.all([
          listScenes(projectId),
          listProjectCharacters(projectId),
        ]);
        const revisionEntries = await Promise.all(
          nextCharacters.map(async (character) => [
            character.character_id,
            await listCharacterRevisions(projectId, character.character_id),
          ] as const),
        );
        if (!active) return;
        const revisionMap = Object.fromEntries(revisionEntries);
        setScenes(nextScenes);
        setCharacters(nextCharacters);
        setCharacterRevisions(revisionMap);
        const desiredSceneId = marker?.scene_id ?? recoverySceneId ?? nextScenes[0]?.scene.scene_id;
        const initialScene = nextScenes.find(
          (item) => item.scene.scene_id === desiredSceneId,
        );
        if (initialScene) {
          const [envelope, revisions, generations] = await Promise.all([
            getScene(projectId, initialScene.scene.scene_id),
            listSceneRevisions(projectId, initialScene.scene.scene_id),
            listSceneGenerations(projectId, initialScene.scene.scene_id),
          ]);
          if (!active) return;
          applySceneData(envelope, revisions, generations);
        } else {
          const firstCharacter = nextCharacters[0];
          const firstRevision = firstCharacter
            ? revisionMap[firstCharacter.character_id]?.find(
                (item: CharacterRevision) => item.revision_id === firstCharacter.current_revision_id,
              ) ?? revisionMap[firstCharacter.character_id]?.[0]
            : undefined;
          setSceneEnvelope(null);
          setCharacterId(firstCharacter?.character_id ?? "");
          setCharacterRevisionId(firstRevision?.revision_id ?? "");
        }
      } catch (cause) {
        if (!active) return;
        setError(cause instanceof Error ? cause.message : "Could not load scenes.");
      } finally {
        if (active) setLoading(false);
      }
    }
    void initialize();
    return () => { active = false; };
  }, [projectId]);

  async function chooseScene(sceneId: string): Promise<void> {
    if (!sceneId) {
      beginNewScene();
      return;
    }
    setBusy(true);
    setError("");
    try {
      await refreshScene(sceneId);
      setPromptOverride("");
      setSeed("");
      setMessage("");
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : "Could not load this Scene.");
    } finally {
      setBusy(false);
    }
  }

  async function chooseRevision(revisionId: string): Promise<void> {
    if (!sceneEnvelope || !revisionId) return;
    setBusy(true);
    setError("");
    try {
      const detail = await getSceneRevision(
        projectId,
        sceneEnvelope.scene.scene_id,
        revisionId,
      );
      setSelectedRevision(detail.revision);
      setCompiledPrompt(detail.compiled_prompt);
      setDraft(fieldsFromRevision(detail.revision));
      setCharacterId(detail.revision.character_binding.character_id);
      setCharacterRevisionId(detail.revision.character_binding.revision_id);
      setPromptOverride("");
      setSeed("");
      setMessage("");
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : "Could not load this saved revision.");
    } finally {
      setBusy(false);
    }
  }

  function changeField(key: keyof SceneFields, value: string): void {
    setDraft((current) => ({ ...current, [key]: value }));
  }

  async function saveDraft(): Promise<SceneEnvelope> {
    if (!characterId || !characterRevisionId) {
      throw new Error("Choose a Character and its saved revision before saving.");
    }
    const operationKey = crypto.randomUUID();
    const body: Record<string, unknown> = {
      character_id: characterId,
      character_revision_id: characterRevisionId,
      ...optionalFields(draft),
    };
    const saved = sceneEnvelope
      ? await saveSceneRevision(
          projectId,
          sceneEnvelope.scene.scene_id,
          csrfToken,
          operationKey,
          {
            ...body,
            expected_current_revision_id: sceneEnvelope.scene.current_revision_id,
          },
        )
      : await createScene(projectId, csrfToken, operationKey, body);
    const savedSceneId = saved.scene.scene_id;
    const currentScene = sceneEnvelope?.scene.scene_id === savedSceneId;
    const revisions = currentScene
      ? [saved.revision, ...sceneRevisions.filter((item) => item.revision_id !== saved.revision.revision_id)]
      : [saved.revision];
    applySceneData(saved, revisions, currentScene ? history : []);
    setScenes((current) => [
      ...current.filter((item) => item.scene.scene_id !== savedSceneId),
      saved,
    ]);
    setMessage(`Saved Scene revision ${saved.revision.revision_number}. Saving records intent; it does not accept an image.`);
    return saved;
  }

  function buildGenerationPayload(revision: SceneRevision): SceneGenerationPayload {
    const parsedSeed = seed.trim() === "" ? null : Number(seed);
    if (parsedSeed !== null && (!Number.isInteger(parsedSeed) || parsedSeed < 0 || parsedSeed > 4_294_967_295)) {
      throw new Error("Seed must be a whole number from 0 to 4294967295.");
    }
    return {
      scene_revision_id: revision.revision_id,
      prompt_override: promptOverride === "" ? null : promptOverride,
      seed: parsedSeed,
      width,
      height,
    };
  }

  async function acceptReceipt(
    marker: SceneGenerationMarker,
    receipt: SceneGenerationReceipt,
    stored: StoredSceneGeneration | null,
  ): Promise<boolean> {
    if (!receiptMatches(marker, receipt, stored)) {
      setOperationMarker(marker);
      setRecoveryState("conflict");
      setError("The saved operation key has a receipt for different request content. Reconcile it before continuing.");
      return false;
    }
    clearSceneGenerationOperation(marker);
    setOperationMarker(null);
    setRecoveryState(null);
    setPromptOverride(receipt.prompt_override ?? "");
    setSeed(receipt.seed === null || receipt.seed === undefined ? "" : String(receipt.seed));
    if (receipt.width) setWidth(receipt.width);
    if (receipt.height) setHeight(receipt.height);
    setMessage(`The request is durably recorded with status “${receipt.status}”.`);
    if (marker.scene_id === sceneEnvelope?.scene.scene_id) {
      setHistory(await listSceneGenerations(projectId, marker.scene_id));
    }
    return true;
  }

  async function submitStored(
    marker: SceneGenerationMarker,
    body: string,
  ): Promise<void> {
    setOperationMarker(marker);
    setRecoveryState("checking");
    setError("");
    setMessage("");
    try {
      const receipt = await submitSceneGeneration(
        projectId,
        marker.scene_id,
        csrfToken,
        marker.operation_key,
        body,
      );
      if (!receipt.durable_admission) {
        throw new Error("The server did not confirm durable admission.");
      }
      await acceptReceipt(marker, receipt, readSceneGenerationPayload(marker));
      return;
    } catch (cause) {
      let receipt: SceneGenerationReceipt | { status: "absent" };
      try {
        receipt = await getSceneGenerationOperation(
          marker.project_id,
          marker.operation_key,
        );
      } catch {
        setRecoveryState("check_failed");
        setError("Submission outcome is unknown. Check the server receipt before replaying.");
        return;
      }
      if (isDurableReceipt(receipt)) {
        await acceptReceipt(marker, receipt, readSceneGenerationPayload(marker));
        return;
      }
      if (cause instanceof SceneApiError && cause.status === 409) {
        setRecoveryState("conflict");
        setError("The operation key was rejected because it conflicts with stored content. Reconcile before creating a new request.");
        return;
      }
      if (cause instanceof SceneApiError && cause.status === 422) {
        clearSceneGenerationOperation(marker);
        setOperationMarker(null);
        setRecoveryState(null);
        setError("The generation request was rejected before admission.");
        return;
      }
      setRecoveryState(readSceneGenerationPayload(marker) ? "replay" : "missing");
      setError("No server receipt is visible. Replay is available only with the original saved payload.");
    }
  }

  async function startGeneration(revision: SceneRevision): Promise<void> {
    const payload = buildGenerationPayload(revision);
    const marker: SceneGenerationMarker = {
      project_id: projectId,
      scene_id: revision.scene_id,
      scene_revision_id: revision.revision_id,
      operation_key: crypto.randomUUID(),
      created_at: new Date().toISOString(),
    };
    const body = JSON.stringify(payload);
    writeSceneGenerationOperation(marker, body);
    setOperationMarker(marker);
    setRecoveryState("checking");
    await submitStored(marker, body);
  }

  async function saveOnly(): Promise<void> {
    if (recoveryBlocksEditing) return;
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
    setBusy(true);
    setError("");
    try {
      await startGeneration(selectedRevision);
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : "Could not prepare this generation request.");
    } finally {
      setBusy(false);
    }
  }

  async function saveAndGenerate(): Promise<void> {
    if (recoveryBlocksEditing) return;
    setBusy(true);
    setError("");
    try {
      const revision = isNewScene || dirty
        ? (await saveDraft()).revision
        : selectedRevision;
      if (!revision) throw new Error("Choose a saved SceneRevision before generating.");
      await startGeneration(revision);
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : "Could not save and generate this Scene.");
    } finally {
      setBusy(false);
    }
  }

  async function replayOriginal(): Promise<void> {
    if (!operationMarker || recoveryState !== "replay") return;
    const stored = readSceneGenerationPayload(operationMarker);
    if (!stored) {
      setRecoveryState("missing");
      setError("The exact session payload is no longer available. Reconcile the operation before continuing.");
      return;
    }
    setBusy(true);
    try {
      await submitStored(operationMarker, stored.body);
    } finally {
      setBusy(false);
    }
  }

  async function checkReceipt(): Promise<void> {
    if (!operationMarker) return;
    setBusy(true);
    try {
      await inspectOperation(operationMarker);
    } catch (cause) {
      setRecoveryState("check_failed");
      setError(cause instanceof Error ? cause.message : "Could not check the server receipt.");
    } finally {
      setBusy(false);
    }
  }

  async function reconcileMissingPayload(): Promise<void> {
    if (!operationMarker || recoveryState !== "missing") return;
    setBusy(true);
    setError("");
    try {
      const receipt = await getSceneGenerationOperation(
        operationMarker.project_id,
        operationMarker.operation_key,
      );
      if (isDurableReceipt(receipt)) {
        await acceptReceipt(operationMarker, receipt, null);
        return;
      }
      clearSceneGenerationOperation(operationMarker);
      setOperationMarker(null);
      setRecoveryState(null);
      setMessage("The server confirms no receipt exists. The unavailable payload was not replayed; reconciliation is complete.");
    } catch (cause) {
      setRecoveryState("check_failed");
      setError(cause instanceof Error ? cause.message : "Could not reconcile the missing request payload.");
    } finally {
      setBusy(false);
    }
  }

  function discardDraft(): void {
    if (!selectedRevision) {
      beginNewScene();
      return;
    }
    setDraft(fieldsFromRevision(selectedRevision));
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
    if (Number.isInteger(parsed) && parsed >= 1 && parsed <= 8192) setter(parsed);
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

      {error && <p className="notice error" role="alert">{error}</p>}
      {message && <p className="notice success" role="status">{message}</p>}

      {operationMarker && recoveryState && (
        <section className="scene-recovery" aria-label="Generation recovery">
          <div>
            <strong>Generation operation needs confirmation</strong>
            <p className="muted">
              {recoveryState === "checking" && "Checking the server receipt before offering replay…"}
              {recoveryState === "replay" && "No receipt exists. The original request is available for exact replay."}
              {recoveryState === "missing" && "No receipt is visible and the temporary request payload is unavailable. Keep this marker for reconciliation."}
              {recoveryState === "conflict" && "The receipt does not match this operation marker. Do not replay it."}
              {recoveryState === "check_failed" && "The server receipt could not be checked. Replay is disabled until the receipt can be confirmed absent."}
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
                Mark reconciled and continue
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
              <label>
                Character
                <select
                  value={characterId}
                  onChange={(event) => {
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
                  onChange={(event) => setCharacterRevisionId(event.target.value)}
                  disabled={busy || recoveryBlocksEditing}
                >
                  {currentCharacterRevisions.map((revision) => (
                    <option key={revision.revision_id} value={revision.revision_id}>
                      Revision {revision.revision_number} · {new Date(revision.created_at).toLocaleString()}
                    </option>
                  ))}
                </select>
              </label>
              {FIELD_LABELS.map(({ key, label }) => (
                <label key={key}>
                  {label}
                  <input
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
                <summary>Compiled prompt for selected saved revision</summary>
                <pre>{compiledPrompt || "No structured prompt text. Add a descriptor or use an exact prompt override."}</pre>
              </details>
            )}

            <label className="scene-override-label" htmlFor="scene-prompt-override">
              Exact prompt override <span className="muted">(optional, saved with this generation request only)</span>
            </label>
            <textarea
              id="scene-prompt-override"
              value={promptOverride}
              onChange={(event) => setPromptOverride(event.target.value)}
              rows={5}
              maxLength={48_000}
              disabled={busy || recoveryBlocksEditing}
              placeholder="Leave blank to use the compiled prompt. Whitespace and line breaks are preserved."
            />

            <div className="scene-generation-options">
              <label>
                Seed
                <input
                  type="number"
                  min="0"
                  max="4294967295"
                  step="1"
                  value={seed}
                  onChange={(event) => setSeed(event.target.value)}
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
          {history.length === 0 ? (
            <p className="muted">No images have been generated from this Scene yet.</p>
          ) : (
            <ul className="scene-generation-list">
              {history.map((item) => (
                <li key={item.job_id ?? item.request_id}>
                  <div className="scene-generation-heading">
                    <strong>Revision {sceneRevisions.find((revision) => revision.revision_id === item.scene_revision_id)?.revision_number ?? "unknown"}</strong>
                    <span className="count-pill">{item.status}</span>
                  </div>
                  <details>
                    <summary>Prompt used</summary>
                    <pre>{item.effective_prompt ?? item.compiled_prompt ?? "Prompt unavailable"}</pre>
                  </details>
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
