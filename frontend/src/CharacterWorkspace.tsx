import { useEffect, useMemo, useRef, useState } from "react";
import type { FormEvent } from "react";
import {
  characterList,
  cancelCharacterAnalysisJob,
  clearCharacterOperation,
  getCharacterAnalysisCapability,
  getCharacterAnalysisSession,
  getOrCreateCharacterAnalysisSessionMarker,
  newCharacterAnalysisSessionMarker,
  readCharacterOperation,
  revisionList,
  startCharacterAnalysis,
  unwrapCharacter,
  writeCharacterAnalysisSessionMarker,
  writeCharacterOperation,
} from "./characterApi";
import type {
  CharacterAnalysisCapability,
  CharacterAnalysisSession,
  CharacterAnalysisSessionMarker,
  CharacterAnalysisSuggestion,
  CharacterAttribute,
  CharacterOperationKind,
  CharacterOperationMarker,
  CharacterReference,
  CharacterRevisionReference,
  CharacterRevision,
  CharacterRevisionSummary,
  CharacterSummary,
  ImagePreprocessing,
  ProjectReference,
} from "./characterApi";

const IN_PROGRESS_CHARACTER_ANALYSIS_STATUSES = new Set([
  "queued",
  "pending",
  "running",
  "processing",
  "in_progress",
]);

type Props = {
  projectId: string;
  csrfToken: string;
  references: ProjectReference[];
  onCharacterRevisionsChanged: () => void;
};

type ReferenceChoice = {
  reference: CharacterRevisionReference;
  source: "project" | "history";
  revisionId?: string;
  revisionNumber?: number;
};

type ApiError = Error & { status?: number; detail?: string };

type SnapshotEditorProps = {
  name?: string;
  onNameChange?: (value: string) => void;
  attributes: CharacterAttribute[];
  onAttributesChange: (value: CharacterAttribute[]) => void;
  references: CharacterReference[];
  onReferencesChange: (value: CharacterReference[]) => void;
  choices: ReferenceChoice[];
  projectId: string;
  characterId?: string;
  submitLabel: string;
  disabled: boolean;
  onSubmit: (event: FormEvent<HTMLFormElement>) => void;
};

const POLL_DELAYS_MS = [150, 300];

function defaultPreprocessing(): ImagePreprocessing {
  return {
    crop: { x: 0, y: 0, width: 1, height: 1 },
    rotation_degrees: 0,
    flip_horizontal: false,
  };
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

async function requestJson(path: string, init: RequestInit = {}): Promise<unknown> {
  const response = await fetch(path, { credentials: "same-origin", ...init });
  if (!response.ok) {
    const body = (await response.json().catch(() => null)) as { detail?: string; code?: string } | null;
    const error = new Error(body?.detail ?? `Request failed (${response.status})`) as ApiError;
    error.status = response.status;
    error.detail = body?.code ? `${body.code}: ${body.detail ?? ""}` : body?.detail;
    throw error;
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

function operationCharacterId(value: unknown): string | null {
  if (!isRecord(value)) return null;
  if (typeof value.character_id === "string") return value.character_id;
  for (const key of ["character", "revision", "result"]) {
    const nested = value[key];
    if (isRecord(nested) && typeof nested.character_id === "string") return nested.character_id;
    if (isRecord(nested) && isRecord(nested.character) && typeof nested.character.character_id === "string") {
      return nested.character.character_id;
    }
  }
  return null;
}

function operationIsPending(value: unknown): boolean {
  return isRecord(value) && (
    value.status === "pending" ||
    value.state === "pending" ||
    value.state === "unresolved"
  );
}

function imageUrl(
  projectId: string,
  characterId: string,
  revisionId: string,
  artifactId: string,
): string {
  return `/api/projects/${encodeURIComponent(projectId)}/characters/${encodeURIComponent(characterId)}/revisions/${encodeURIComponent(revisionId)}/references/${encodeURIComponent(artifactId)}/image`;
}

function projectImageUrl(projectId: string, artifactId: string): string {
  return `/api/projects/${encodeURIComponent(projectId)}/references/${encodeURIComponent(artifactId)}/image`;
}

function snapshotReferences(value: readonly CharacterRevisionReference[]): CharacterReference[] {
  return value.map((reference) => ({
    artifact_id: reference.artifact_id,
    label: reference.label,
    role: "reference",
    preprocessing: {
      crop: { ...reference.preprocessing.crop },
      rotation_degrees: reference.preprocessing.rotation_degrees,
      flip_horizontal: reference.preprocessing.flip_horizontal,
    },
  }));
}

function snapshotAttributes(value: CharacterAttribute[]): CharacterAttribute[] {
  return value.map(({ key, value: attributeValue, locked }) => ({ key, value: attributeValue, locked }));
}

export function CharacterWorkspace({ projectId, csrfToken, references: projectReferences, onCharacterRevisionsChanged }: Props) {
  const initialMarker = useRef(readCharacterOperation(projectId));
  const markerRef = useRef<CharacterOperationMarker | null>(initialMarker.current);
  const activeProjectRef = useRef(projectId);
  const mountedRef = useRef(false);
  const projectRequest = useRef(0);
  const characterRequest = useRef(0);
  const operationRequest = useRef(0);

  const [linkedCharacters, setLinkedCharacters] = useState<CharacterSummary[]>([]);
  const [selectedCharacterId, setSelectedCharacterId] = useState("");
  const [selectedCharacter, setSelectedCharacter] = useState<CharacterSummary | null>(null);
  const [revisions, setRevisions] = useState<CharacterRevisionSummary[]>([]);
  const [revisionDetails, setRevisionDetails] = useState<Record<string, CharacterRevision>>({});
  const [selectedRevisionId, setSelectedRevisionId] = useState("");
  const [revisionAttributes, setRevisionAttributes] = useState<CharacterAttribute[]>([]);
  const [revisionReferences, setRevisionReferences] = useState<CharacterReference[]>([]);
  const [createName, setCreateName] = useState("");
  const [createAttributes, setCreateAttributes] = useState<CharacterAttribute[]>([]);
  const [createReferences, setCreateReferences] = useState<CharacterReference[]>([]);
  const [analysisTargetMode, setAnalysisTargetMode] = useState<"create" | "revision">("create");
  const [discoveryOpen, setDiscoveryOpen] = useState(false);
  const [discoveredCharacters, setDiscoveredCharacters] = useState<CharacterSummary[]>([]);
  const [discoveryQuery, setDiscoveryQuery] = useState("");
  const [linkingCharacterId, setLinkingCharacterId] = useState("");
  const [busy, setBusy] = useState(false);
  const [operationMarker, setOperationMarker] = useState<CharacterOperationMarker | null>(initialMarker.current);
  const [operationState, setOperationState] = useState<"checking" | "pending" | "absent" | null>(
    initialMarker.current ? "checking" : null,
  );
  const [message, setMessage] = useState("");
  const [error, setError] = useState("");

  activeProjectRef.current = projectId;

  function isCurrentProject(): boolean {
    return mountedRef.current && activeProjectRef.current === projectId;
  }

  function updateMarker(marker: CharacterOperationMarker | null): void {
    markerRef.current = marker;
    setOperationMarker(marker);
  }

  async function refreshProjectData(): Promise<CharacterSummary[]> {
    const request = ++projectRequest.current;
    const projectPath = `/api/projects/${encodeURIComponent(projectId)}`;
    const rawCharacters = await requestJson(`${projectPath}/characters`);
    if (!isCurrentProject() || request !== projectRequest.current) return [];
    const nextCharacters = characterList(rawCharacters);
    setLinkedCharacters(nextCharacters);
    return nextCharacters;
  }

  async function loadCharacter(characterId: string): Promise<void> {
    const request = ++characterRequest.current;
    setAnalysisTargetMode("create");
    setSelectedCharacterId(characterId);
    setSelectedCharacter(null);
    setRevisions([]);
    setRevisionDetails({});
    setSelectedRevisionId("");
    setRevisionAttributes([]);
    setRevisionReferences([]);
    setError("");
    const characterPath = `/api/projects/${encodeURIComponent(projectId)}/characters/${encodeURIComponent(characterId)}`;
    try {
      const [rawCharacter, rawRevisions] = await Promise.all([
        requestJson(characterPath),
        requestJson(`${characterPath}/revisions`),
      ]);
      if (!isCurrentProject() || request !== characterRequest.current) return;
      const character = unwrapCharacter(rawCharacter);
      const details = revisionList(rawRevisions).sort((left, right) => right.revision_number - left.revision_number);
      const summaries = details.map((revision) => ({
        revision_id: revision.revision_id,
        character_id: revision.character_id,
        revision_number: revision.revision_number,
        predecessor_revision_id: revision.predecessor_revision_id,
        created_at: revision.created_at,
        snapshot_digest: revision.snapshot_digest,
      }));
      const detailMap: Record<string, CharacterRevision> = {};
      for (const revision of details) detailMap[revision.revision_id] = revision;
      setSelectedCharacter(character);
      setRevisions(summaries);
      setRevisionDetails(detailMap);
      const headId = character.current_revision_id;
      setSelectedRevisionId(headId);
      const head = detailMap[headId];
      if (head) {
        setRevisionAttributes(snapshotAttributes(head.attributes));
        setRevisionReferences(snapshotReferences(head.references));
      }
    } catch (cause) {
      if (isCurrentProject() && request === characterRequest.current) {
        setError(cause instanceof Error ? cause.message : "Could not load this character.");
      }
    }
  }

  async function finishOperation(marker: CharacterOperationMarker, result: unknown): Promise<void> {
    clearCharacterOperation(projectId, marker.operation_key);
    if (markerRef.current?.operation_key === marker.operation_key) updateMarker(null);
    setOperationState(null);
    setMessage("Character save confirmed.");
  onCharacterRevisionsChanged();
    const characterId = operationCharacterId(result) ?? marker.character_id;
    try {
      const nextCharacters = await refreshProjectData();
      const selectedId = characterId ?? nextCharacters[0]?.character_id;
      if (selectedId && nextCharacters.some((item) => item.character_id === selectedId)) {
        await loadCharacter(selectedId);
      }
    } catch (cause) {
      if (isCurrentProject()) setError(cause instanceof Error ? cause.message : "The save completed, but the list could not be refreshed.");
    }
  }

  async function recoverOperation(marker: CharacterOperationMarker): Promise<void> {
    const request = ++operationRequest.current;
    const isCurrentRequest = () =>
      isCurrentProject() &&
      operationRequest.current === request &&
      markerRef.current?.operation_key === marker.operation_key;
    setOperationState("checking");
    for (let attempt = 0; attempt < 3; attempt++) {
      if (!isCurrentRequest()) return;
      try {
        const response = await fetch(
          `/api/projects/${encodeURIComponent(projectId)}/character-operations/${encodeURIComponent(marker.operation_key)}`,
          { credentials: "same-origin" },
        );
        if (!isCurrentRequest()) return;
        if (response.status === 404) {
          if (attempt < POLL_DELAYS_MS.length) {
            await new Promise((resolve) => window.setTimeout(resolve, POLL_DELAYS_MS[attempt]));
            continue;
          }
          // A missing receipt can still belong to a live request, so keep its marker for a same-key retry.
          setOperationState("absent");
          return;
        }
        if (response.status === 202) {
          if (attempt < POLL_DELAYS_MS.length) {
            setOperationState("pending");
            await new Promise((resolve) => window.setTimeout(resolve, POLL_DELAYS_MS[attempt]));
            continue;
          }
          setOperationState("pending");
          return;
        }
        if (!response.ok) throw await responseError(response);
        const result: unknown = await response.json();
        if (!isCurrentRequest()) return;
        if (operationIsPending(result)) {
          if (attempt < POLL_DELAYS_MS.length) {
            setOperationState("pending");
            await new Promise((resolve) => window.setTimeout(resolve, POLL_DELAYS_MS[attempt]));
            continue;
          }
        setOperationState("absent");
          return;
        }
        await finishOperation(marker, result);
        return;
      } catch (cause) {
        if (!isCurrentRequest()) return;
        setOperationState("pending");
        setError(cause instanceof Error ? cause.message : "Could not check the character save status.");
        return;
      }
    }
  }

  useEffect(() => {
    mountedRef.current = true;
    const marker = initialMarker.current;
    void refreshProjectData()
      .then((characters) => {
        if (marker?.kind === "revise" && marker.character_id && characters.some((item) => item.character_id === marker.character_id)) {
          void loadCharacter(marker.character_id);
        }
      })
      .catch((cause: unknown) => {
        if (isCurrentProject()) setError(cause instanceof Error ? cause.message : "Could not load character profiles.");
      });
    if (marker) void recoverOperation(marker);
    return () => {
      mountedRef.current = false;
      projectRequest.current++;
      characterRequest.current++;
      operationRequest.current++;
    };
    // The workspace is keyed by Project ID so its local state cannot cross Projects.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [projectId]);

  const historyChoices = useMemo(() => {
    const seen = new Set(projectReferences.map((reference) => reference.artifact_id));
    const choices: ReferenceChoice[] = [];
    for (const revision of revisions) {
      const detail = revisionDetails[revision.revision_id];
      if (!detail) continue;
      for (const reference of detail.references) {
        if (seen.has(reference.artifact_id)) continue;
        seen.add(reference.artifact_id);
        choices.push({
          reference,
          source: "history",
          revisionId: revision.revision_id,
          revisionNumber: revision.revision_number,
        });
      }
    }
    return choices;
  }, [projectReferences, revisions, revisionDetails]);

  const projectChoices = useMemo<ReferenceChoice[]>(() => projectReferences.map((reference) => ({
    source: "project",
    reference: {
      artifact_id: reference.artifact_id,
      label: "reference",
      role: "reference",
      preprocessing: defaultPreprocessing(),
      publication_project_id: projectId,
      artifact_digest: reference.sha256,
    },
  })), [projectReferences, projectId]);

  async function discoverCharacters(): Promise<void> {
    setDiscoveryOpen(true);
    setError("");
    try {
      const result = await requestJson("/api/characters");
      if (isCurrentProject()) setDiscoveredCharacters(characterList(result));
    } catch (cause) {
      if (isCurrentProject()) setError(cause instanceof Error ? cause.message : "Could not discover characters.");
    }
  }

  async function linkCharacter(characterId: string): Promise<void> {
    setLinkingCharacterId(characterId);
    setError("");
    try {
      await requestJson(
        `/api/projects/${encodeURIComponent(projectId)}/characters/${encodeURIComponent(characterId)}/association`,
        { method: "POST", headers: { "X-CSRF-Token": csrfToken } },
      );
      const characters = await refreshProjectData();
      if (characters.some((character) => character.character_id === characterId)) await loadCharacter(characterId);
      setMessage("Character linked to this Project.");
    } catch (cause) {
      if (isCurrentProject()) setError(cause instanceof Error ? cause.message : "Could not link this character.");
    } finally {
      if (isCurrentProject()) setLinkingCharacterId("");
    }
  }

  function makeMarker(kind: CharacterOperationKind, characterId: string | null, expectedRevisionId: string | null): CharacterOperationMarker {
    return {
      project_id: projectId,
      operation_key: crypto.randomUUID(),
      kind,
      character_id: characterId,
      expected_current_revision_id: expectedRevisionId,
      created_at: new Date().toISOString(),
    };
  }

  function markerFor(kind: CharacterOperationKind, characterId: string | null, expectedRevisionId: string | null): CharacterOperationMarker {
    const existing = markerRef.current;
    if (existing) {
      if (existing.kind !== kind || existing.character_id !== characterId) {
        throw new Error("Resolve the outstanding character save before starting another one.");
      }
      return existing;
    }
    const next = makeMarker(kind, characterId, expectedRevisionId);
    if (!writeCharacterOperation(next)) {
      throw new Error("Browser storage is unavailable, so the save cannot be recovered after a refresh.");
    }
    updateMarker(next);
    return next;
  }

  async function postSnapshot(
    marker: CharacterOperationMarker,
    path: string,
    body: Record<string, unknown>,
  ): Promise<void> {
    setBusy(true);
    setError("");
    setMessage("");
    setOperationState("pending");
    try {
      const response = await fetch(path, {
        method: "POST",
        credentials: "same-origin",
        headers: jsonHeaders(csrfToken, marker.operation_key),
        body: JSON.stringify(body),
      });
      if (response.status === 202) {
        await recoverOperation(marker);
        return;
      }
      if (!response.ok) throw await responseError(response);
      const result: unknown = response.status === 204 ? null : await response.json();
      if (operationIsPending(result)) {
        await recoverOperation(marker);
      } else {
        await finishOperation(marker, result);
      }
    } catch (cause) {
      const apiError = cause as ApiError;
      if (apiError.status === 409) {
        if (marker.kind === "revise" && isStaleRevisionError(apiError.detail ?? apiError.message)) {
          clearCharacterOperation(projectId, marker.operation_key);
          if (markerRef.current?.operation_key === marker.operation_key) updateMarker(null);
          setOperationState(null);
          await refreshProjectData();
          if (marker.character_id) await loadCharacter(marker.character_id);
          setError("This character changed while you were editing. The latest revision is loaded for review.");
        } else {
          clearCharacterOperation(projectId, marker.operation_key);
          if (markerRef.current?.operation_key === marker.operation_key) updateMarker(null);
          setOperationState(null);
          setError("This save key belongs to a different character change. Your current changes were not saved; submit again to start a new save.");
        }
      } else if (apiError.status && apiError.status < 500) {
        setOperationState("absent");
        setError(apiError.message);
      } else {
        await recoverOperation(marker);
        if (isCurrentProject() && !error) setError("The save response was interrupted. Check its receipt or retry with the same key.");
      }
    } finally {
      if (isCurrentProject()) setBusy(false);
    }
  }

  async function submitCreate(event: FormEvent<HTMLFormElement>): Promise<void> {
    event.preventDefault();
    if (!createName.trim()) {
      setError("Enter a character name.");
      return;
    }
    if (createReferences.length === 0) {
      setError("Select at least one reference image.");
      return;
    }
    try {
      const marker = markerFor("create", null, null);
      await postSnapshot(marker, `/api/projects/${encodeURIComponent(projectId)}/characters`, {
        name: createName.trim(),
        attributes: snapshotAttributes(createAttributes),
        references: snapshotReferences(createReferences),
      });
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : "Could not save the character.");
    }
  }

  async function submitRevision(event: FormEvent<HTMLFormElement>): Promise<void> {
    event.preventDefault();
    if (!selectedCharacter) return;
    try {
      const marker = markerFor("revise", selectedCharacter.character_id, selectedCharacter.current_revision_id);
      await postSnapshot(
        marker,
        `/api/projects/${encodeURIComponent(projectId)}/characters/${encodeURIComponent(selectedCharacter.character_id)}/revisions`,
        {
          expected_current_revision_id: marker.expected_current_revision_id,
          attributes: snapshotAttributes(revisionAttributes),
          references: snapshotReferences(revisionReferences),
        },
      );
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : "Could not save the character revision.");
    }
  }

  function chooseRevision(revisionId: string): void {
    setSelectedRevisionId(revisionId);
    if (revisionId !== selectedCharacter?.current_revision_id) setAnalysisTargetMode("create");
    if (selectedCharacter?.current_revision_id === revisionId) {
      const head = revisionDetails[revisionId];
      if (head) {
        setRevisionAttributes(snapshotAttributes(head.attributes));
        setRevisionReferences(snapshotReferences(head.references));
      }
    }
  }

  function retryLabel(kind: CharacterOperationKind, characterId: string | null, normalLabel: string): string {
    const marker = operationMarker;
    return marker?.kind === kind && marker.character_id === characterId && operationState === "absent"
      ? "Retry character save"
      : normalLabel;
  }

  function canSubmit(kind: CharacterOperationKind, characterId: string | null): boolean {
    if (busy) return false;
    if (!operationMarker) return true;
    return operationMarker.kind === kind && operationMarker.character_id === characterId && operationState === "absent";
  }

  const linkedIds = useMemo(() => new Set(linkedCharacters.map((character) => character.character_id)), [linkedCharacters]);
  const filteredCharacters = discoveredCharacters
    .filter((character) => !linkedIds.has(character.character_id))
    .filter((character) => character.name.toLowerCase().includes(discoveryQuery.toLowerCase()));
  const selectedDetail = revisionDetails[selectedRevisionId];
  const isCurrentRevision = Boolean(selectedCharacter && selectedRevisionId === selectedCharacter.current_revision_id);
  const analysisCharacter = analysisTargetMode === "revision" && isCurrentRevision ? selectedCharacter : null;
  const analysisRevisionId = analysisCharacter?.current_revision_id ?? null;
  const analysisTargetKey = JSON.stringify([projectId, analysisCharacter?.character_id ?? null, analysisRevisionId]);
  const analysisAttributes = analysisCharacter ? revisionAttributes : createAttributes;
  const setAnalysisAttributes = analysisCharacter ? setRevisionAttributes : setCreateAttributes;

  return (
    <section className="character-workspace" aria-labelledby="character-profiles-title">
      <div className="character-workspace-heading">
        <div>
          <p className="eyebrow">SHARED PROFILES</p>
          <h2 id="character-profiles-title">Character profiles</h2>
          <p className="muted">Link profiles to this Project and save each change as a new revision.</p>
        </div>
        <button className="text-button" type="button" onClick={() => void discoverCharacters()}>
          Discover characters
        </button>
      </div>

      {error && <p className="notice error" role="alert">{error}</p>}
      {message && <p className="notice success" role="status">{message}</p>}
      {operationMarker && (
        <div className="character-operation-status" role="status">
          <span>
            {operationState === "absent"
              ? "The receipt is not visible yet. Re-enter the snapshot and retry with the same key."
              : operationState === "pending"
                ? "The character save is still being processed."
                : "Checking the character save receipt…"}
          </span>
          <button
            className="text-button"
            type="button"
            onClick={() => void recoverOperation(operationMarker)}
            disabled={busy || operationState === "checking"}
          >
            Check save status
          </button>
        </div>
      )}

      <div className="character-layout">
        <aside className="character-list-panel" aria-label="Linked characters">
          <div className="panel-heading">
            <h3>Linked characters</h3>
            <span className="count-pill">{linkedCharacters.length}</span>
          </div>
          {linkedCharacters.length === 0 ? (
            <p className="empty-copy">No character profiles are linked to this Project yet.</p>
          ) : (
            <ul className="character-list">
              {linkedCharacters.map((character) => (
                <li key={character.character_id}>
                  <button
                    type="button"
                    className={`character-choice${selectedCharacterId === character.character_id ? " selected" : ""}`}
                    aria-current={selectedCharacterId === character.character_id ? "true" : undefined}
                    onClick={() => void loadCharacter(character.character_id)}
                  >
                    <strong>{character.name}</strong>
                    <small>Current revision {character.current_revision_id.slice(0, 8)}</small>
                  </button>
                </li>
              ))}
            </ul>
          )}
        </aside>

        <div className="character-main-panel">
          {discoveryOpen && (
            <section className="character-discovery" aria-labelledby="character-discovery-title">
              <div className="panel-heading">
                <h3 id="character-discovery-title">Discover profiles</h3>
                <button className="text-button" type="button" onClick={() => setDiscoveryOpen(false)}>Close</button>
              </div>
              <label htmlFor="character-search">Search character profiles</label>
              <input
                id="character-search"
                value={discoveryQuery}
                onChange={(event) => setDiscoveryQuery(event.target.value)}
              />
              {filteredCharacters.length === 0 ? (
                <p className="empty-copy">No unlinked profiles match this search.</p>
              ) : (
                <ul className="character-discovery-list">
                  {filteredCharacters.map((character) => (
                    <li key={character.character_id}>
                      <span>{character.name}</span>
                      <button
                        className="secondary-button"
                        type="button"
                        onClick={() => void linkCharacter(character.character_id)}
                        disabled={linkingCharacterId === character.character_id}
                      >
                        {linkingCharacterId === character.character_id ? "Linking…" : `Link ${character.name}`}
                      </button>
                    </li>
                  ))}
                </ul>
              )}
            </section>
          )}

          <section className="character-create-panel" aria-labelledby="create-character-title">
            <h3 id="create-character-title">Create a character</h3>
            <p className="muted">Select at least one reference image to create a character.</p>
            <SnapshotEditor
              name={createName}
              onNameChange={setCreateName}
              attributes={createAttributes}
              onAttributesChange={setCreateAttributes}
              references={createReferences}
              onReferencesChange={setCreateReferences}
              choices={projectChoices}
              projectId={projectId}
              submitLabel={retryLabel("create", null, "Create character")}
              disabled={!canSubmit("create", null) || createReferences.length === 0}
              onSubmit={(event) => void submitCreate(event)}
            />
          </section>

          <section className="character-create-panel" aria-labelledby="character-analysis-title">
            <div className="panel-heading">
              <div>
                <h3 id="character-analysis-title">Analyze reference images</h3>
                <p className="muted">Analysis references stay separate from the references saved with a character.</p>
              </div>
              {selectedCharacter && isCurrentRevision && (
                <label>
                  Apply suggestions to
                  <select
                    aria-label="Apply suggestions to"
                    value={analysisCharacter ? "revision" : "create"}
                    onChange={(event) => setAnalysisTargetMode(event.target.value === "revision" ? "revision" : "create")}
                  >
                    <option value="create">New character draft</option>
                    <option value="revision">{selectedCharacter.name} current revision</option>
                  </select>
                </label>
              )}
            </div>
            <CharacterAnalysisPanel
              key={analysisTargetKey}
              projectId={projectId}
              csrfToken={csrfToken}
              references={projectReferences}
              characterId={analysisCharacter?.character_id ?? null}
              expectedCurrentRevisionId={analysisRevisionId}
              attributes={analysisAttributes}
              onAttributesChange={setAnalysisAttributes}
            />
          </section>

          {selectedCharacter && (
            <section className="character-detail-panel" aria-labelledby="selected-character-title">
              <div className="panel-heading detail-heading">
                <div>
                  <p className="eyebrow">CHARACTER</p>
                  <h3 id="selected-character-title">{selectedCharacter.name}</h3>
                </div>
                <label>
                  Revision history
                  <select
                    aria-label="Revision history"
                    value={selectedRevisionId}
                    onChange={(event) => chooseRevision(event.target.value)}
                  >
                    {revisions.map((revision) => (
                      <option key={revision.revision_id} value={revision.revision_id}>
                        Revision {revision.revision_number}{revision.revision_id === selectedCharacter.current_revision_id ? " (current)" : ""}
                      </option>
                    ))}
                  </select>
                </label>
              </div>
              {selectedDetail && isCurrentRevision ? (
                <div className="character-editor">
                  <p className="muted">Saving creates a new immutable revision.</p>
                  <SnapshotEditor
                    attributes={revisionAttributes}
                    onAttributesChange={setRevisionAttributes}
                    references={revisionReferences}
                    onReferencesChange={setRevisionReferences}
                    choices={[...projectChoices, ...historyChoices]}
                    projectId={projectId}
                    characterId={selectedCharacter.character_id}
                    submitLabel={retryLabel("revise", selectedCharacter.character_id, "Save new revision")}
                    disabled={!canSubmit("revise", selectedCharacter.character_id)}
                    onSubmit={(event) => void submitRevision(event)}
                  />
                </div>
              ) : selectedDetail ? (
                <RevisionPreview
                  projectId={projectId}
                  character={selectedCharacter}
                  revision={selectedDetail}
                />
              ) : (
                <p className="muted">Loading revision…</p>
              )}
            </section>
          )}
        </div>
      </div>
    </section>
  );
}

type CharacterAnalysisSuggestionEdit = {
  alternativeValue: string;
  key: string;
  value: string;
  included: boolean;
};

type CharacterAnalysisPanelProps = {
  projectId: string;
  csrfToken: string;
  references: ProjectReference[];
  characterId: string | null;
  expectedCurrentRevisionId: string | null;
  attributes: CharacterAttribute[];
  onAttributesChange: (attributes: CharacterAttribute[]) => void;
};

function CharacterAnalysisPanel({
  projectId,
  csrfToken,
  references,
  characterId,
  expectedCurrentRevisionId,
  attributes,
  onAttributesChange,
}: CharacterAnalysisPanelProps) {
  const [marker, setMarker] = useState<CharacterAnalysisSessionMarker | null>(() =>
    getOrCreateCharacterAnalysisSessionMarker(projectId, characterId, expectedCurrentRevisionId),
  );
  const markerRef = useRef(marker);
  markerRef.current = marker;
  const [capability, setCapability] = useState<CharacterAnalysisCapability | null>(null);
  const [capabilityError, setCapabilityError] = useState("");
  const [session, setSession] = useState<CharacterAnalysisSession | null>(null);
  const sessionRef = useRef(session);
  sessionRef.current = session;
  const [selectedReferenceIds, setSelectedReferenceIds] = useState<string[]>([]);
  const [suggestionEdits, setSuggestionEdits] = useState<Record<string, CharacterAnalysisSuggestionEdit>>({});
  const [analysisError, setAnalysisError] = useState("");
  const [analysisMessage, setAnalysisMessage] = useState("");
  const [starting, setStarting] = useState(false);
  const [discarding, setDiscarding] = useState(false);
  const [pollEnabled, setPollEnabled] = useState(Boolean(marker?.last_start_operation_key || marker?.pending_start));
  const [pollVersion, setPollVersion] = useState(0);
  const selectionInitialized = useRef(false);
  const cancellationRequests = useRef(new Set<string>());
  const rejectedStartErrorMessage = useRef<string | null>(null);

  useEffect(() => {
    let active = true;
    void getCharacterAnalysisCapability(projectId)
      .then((value) => {
        if (active) setCapability(value);
      })
      .catch((cause: unknown) => {
        if (active) setCapabilityError(cause instanceof Error ? cause.message : "Could not check character-analysis support.");
      });
    return () => { active = false; };
  }, [projectId]);

  useEffect(() => {
    if (!marker || !pollEnabled) return;
    let active = true;
    let timeout: number | undefined;

    const poll = async () => {
      try {
        const operationKey = marker.pending_start?.idempotency_key ?? marker.last_start_operation_key;
        const result = await getCharacterAnalysisSession(projectId, marker.session_id, operationKey);
        const currentMarker = markerRef.current;
        const currentOperationKey = currentMarker?.pending_start?.idempotency_key ?? currentMarker?.last_start_operation_key;
        if (
          !active ||
          currentMarker?.session_id !== marker.session_id ||
          currentOperationKey !== operationKey
        ) return;
        if (result.operation_key !== operationKey) {
          setSession(null);
          setSuggestionEdits({});
          setAnalysisError("The server returned results for a different analysis operation.");
          timeout = window.setTimeout(() => void poll(), 2000);
          return;
        }
        setSession(result);
        setAnalysisError(rejectedStartErrorMessage.current ?? "");
        if (!selectionInitialized.current) {
          setSelectedReferenceIds(result.references.map((reference) => reference.artifact_id));
          selectionInitialized.current = true;
        }
        if (currentMarker.pending_discard) {
          const pendingStart = currentMarker.pending_start;
          const startResolved = !pendingStart?.uncertain || (
            result.operation_key === pendingStart.idempotency_key &&
            result.references.length === pendingStart.references.length &&
            result.references.every((reference) => Boolean(reference.job_id))
          );
          for (const job of result.accepted_jobs) {
            if (
              job.cancellation_settled ||
              !["queued", "running", "canceled"].includes(job.status) ||
              cancellationRequests.current.has(job.job_id)
            ) continue;
            cancellationRequests.current.add(job.job_id);
            try {
              const outcome = await cancelCharacterAnalysisJob(projectId, job.job_id, csrfToken);
              if (!["acknowledged", "requested", "too_late"].includes(outcome)) {
                throw new Error(`Cancellation could not be confirmed for job ${job.job_id}.`);
              }
            } catch (cause) {
              cancellationRequests.current.delete(job.job_id);
              setAnalysisError(
                cause instanceof Error
                  ? cause.message
                  : "A pending analysis job could not be canceled.",
              );
            }
          }
          if (startResolved && result.accepted_jobs.every((job) => job.cancellation_settled)) {
            const next = newCharacterAnalysisSessionMarker(
              projectId,
              characterId,
              expectedCurrentRevisionId,
            );
            if (!updateMarker(next)) return;
            setSession(null);
            setSelectedReferenceIds([]);
            setSuggestionEdits({});
            selectionInitialized.current = false;
            cancellationRequests.current.clear();
            setPollEnabled(false);
            setAnalysisMessage("The analysis session was discarded after its accepted jobs settled.");
            return;
          }
          if (!startResolved && !analysisError) {
            setAnalysisError(
              "The start response remains uncertain. Known jobs are being canceled; discard will stay open until the durable start is visible.",
            );
          }
        }
        if (
          characterAnalysisNeedsPolling(result) ||
          currentMarker.pending_discard ||
          (currentMarker.pending_start && result.references.length === 0)
        ) {
          timeout = window.setTimeout(() => void poll(), 1000);
        }
      } catch (cause) {
        if (!active) return;
        setSession(null);
        setSuggestionEdits({});
        const pending = Boolean(markerRef.current?.pending_start || markerRef.current?.pending_discard);
        const isMissing = cause instanceof Error && "status" in cause && cause.status === 404;
        if (pending && isMissing) {
          timeout = window.setTimeout(() => void poll(), 1000);
        } else {
          setAnalysisError(cause instanceof Error ? cause.message : "Could not load this analysis session.");
          if (pending || sessionRef.current) timeout = window.setTimeout(() => void poll(), 2000);
        }
      }
    };

    void poll();
    return () => {
      active = false;
      if (timeout !== undefined) window.clearTimeout(timeout);
    };
  }, [projectId, marker?.session_id, pollEnabled, pollVersion]);

  const pendingStart = marker?.pending_start ?? null;
  const selectedReferences = selectedReferenceIds.flatMap((artifactId) => {
    const reference = references.find((candidate) => candidate.artifact_id === artifactId);
    return reference ? [{ artifact_id: reference.artifact_id, sha256: reference.sha256 }] : [];
  });
  const analysisTargetMatches = Boolean(
    marker &&
      marker.character_id === characterId &&
      marker.expected_current_revision_id === expectedCurrentRevisionId,
  );
  const activeAnalysisOperationKey =
    marker?.pending_start?.idempotency_key ?? marker?.last_start_operation_key ?? null;
  const suggestionsMatchCurrentReferences = Boolean(
    session?.suggestions.every((suggestion) =>
      suggestion.alternatives.every((alternative) =>
        alternative.observations.every((observation) =>
          references.some(
            (reference) =>
              reference.artifact_id === observation.reference_id &&
              reference.sha256 === observation.content_sha256,
          ),
        ),
      ),
    ),
  );
  const canAnalyze =
    capability?.enabled === true &&
    Boolean(marker) &&
    analysisTargetMatches &&
    !marker?.pending_discard;
  const canApplySuggestions = Boolean(
    session &&
      analysisTargetMatches &&
      !marker?.pending_discard &&
      session.operation_key === activeAnalysisOperationKey &&
      session.configuration_matches &&
      session.target_is_current &&
      suggestionsMatchCurrentReferences,
  );

  function updateMarker(next: CharacterAnalysisSessionMarker): boolean {
    if (!writeCharacterAnalysisSessionMarker(next)) {
      setAnalysisError("Browser session storage is unavailable. Character analysis cannot be recovered after a refresh.");
      return false;
    }
    setMarker(next);
    return true;
  }

  function toggleAnalysisReference(artifactId: string, checked: boolean): void {
    setSelectedReferenceIds((current) => {
      if (checked) return current.includes(artifactId) ? current : [...current, artifactId];
      return current.filter((item) => item !== artifactId);
    });
  }

  async function submitAnalysis(retry = false): Promise<void> {
    if (!marker || !capability?.enabled || !analysisTargetMatches || starting || discarding || marker.pending_discard) return;
    const referencesToSubmit = retry && marker.pending_start
      ? marker.pending_start.references
      : selectedReferences;
    if (referencesToSubmit.length === 0) {
      setAnalysisError("Select at least one Project reference image to analyze.");
      return;
    }
    rejectedStartErrorMessage.current = null;
    const operationKey = retry && marker.pending_start
      ? marker.pending_start.idempotency_key
      : crypto.randomUUID();
    const requestMarker: CharacterAnalysisSessionMarker = {
      ...marker,
      pending_start: { idempotency_key: operationKey, references: referencesToSubmit, uncertain: true },
    };
    if (!updateMarker(requestMarker)) return;

    setStarting(true);
    setSession(null);
    setSuggestionEdits({});
    setAnalysisMessage("");
    setAnalysisError("");
    try {
      const result = await startCharacterAnalysis(
        projectId,
        {
          session_id: marker.session_id,
          character_id: characterId,
          expected_current_revision_id: expectedCurrentRevisionId,
          references: referencesToSubmit,
        },
        operationKey,
        csrfToken,
      );
      if (result.status === "partial") {
        updateMarker({
          ...requestMarker,
          pending_start: requestMarker.pending_start
            ? { ...requestMarker.pending_start, uncertain: false }
            : null,
        });
        setPollEnabled(true);
        setPollVersion((current) => current + 1);
        setAnalysisMessage(
          "Some references were submitted. Retry this start with the same operation key after checking the available results.",
        );
        return;
      }
      const acceptedMarker: CharacterAnalysisSessionMarker = {
        ...requestMarker,
        last_start_operation_key: operationKey,
        pending_start: null,
        pending_discard: false,
      };
      updateMarker(acceptedMarker);
      setPollEnabled(true);
      setPollVersion((current) => current + 1);
      setAnalysisMessage("Analysis request accepted. Results will appear here as each reference finishes.");
    } catch (cause) {
      const status = cause instanceof Error && "status" in cause && typeof cause.status === "number"
        ? cause.status
        : undefined;
      const explicitlyRejected = cause instanceof Error && "accepted" in cause && cause.accepted === false;
      if (status !== undefined && status < 500 && explicitlyRejected) {
        const resolvedMarker = { ...requestMarker, pending_start: null };
        const rejectionMessage = cause instanceof Error ? cause.message : "The analysis request was rejected.";
        rejectedStartErrorMessage.current = rejectionMessage;
        updateMarker(resolvedMarker);
        setSession(null);
        setSuggestionEdits({});
        setAnalysisError(rejectionMessage);
        setPollEnabled(Boolean(resolvedMarker.last_start_operation_key));
        setPollVersion((current) => current + 1);
      } else {
        setPollEnabled(true);
        setPollVersion((current) => current + 1);
        setAnalysisError("The start response was interrupted. Check this session or retry with the same operation key.");
      }
    } finally {
      setStarting(false);
    }
  }

  async function discardAnalysis(): Promise<void> {
    if (!marker || starting || discarding) return;
    rejectedStartErrorMessage.current = null;
    setDiscarding(true);
    setAnalysisError("");
    setAnalysisMessage("");
    setSession(null);
    setSuggestionEdits({});
    cancellationRequests.current.clear();
    const discardMarker = { ...marker, pending_discard: true };
    if (!updateMarker(discardMarker)) {
      setDiscarding(false);
      return;
    }
    try {
      const operationKey = discardMarker.pending_start?.idempotency_key ?? discardMarker.last_start_operation_key;
      const currentSession = await getCharacterAnalysisSession(
        projectId,
        discardMarker.session_id,
        operationKey,
      );
      if (currentSession.operation_key !== operationKey) {
        throw new Error("The durable analysis session did not match the pending discard.");
      }
      const unsettledJobs = currentSession.accepted_jobs.filter(
        (job) => !job.cancellation_settled,
      );
      const cancelableJobs = unsettledJobs.filter((job) =>
        ["queued", "running", "canceled"].includes(job.status),
      );
      const cancellations = await Promise.allSettled(
        cancelableJobs.map(async (job) => {
          cancellationRequests.current.add(job.job_id);
          try {
            const outcome = await cancelCharacterAnalysisJob(projectId, job.job_id, csrfToken);
            if (!["acknowledged", "requested", "too_late"].includes(outcome)) {
              throw new Error(`Cancellation could not be confirmed for job ${job.job_id}.`);
            }
            return outcome;
          } catch (cause) {
            cancellationRequests.current.delete(job.job_id);
            throw cause;
          }
        }),
      );
      const failedCancellations = cancellations.filter((result) => result.status === "rejected");
      const pendingStart = discardMarker.pending_start;
      const startResolved = !pendingStart?.uncertain || (
        currentSession.operation_key === pendingStart.idempotency_key &&
        currentSession.references.length === pendingStart.references.length &&
        currentSession.references.every((reference) => Boolean(reference.job_id))
      );
      const allSettled = currentSession.accepted_jobs.every(
        (job) => job.cancellation_settled,
      );
      setSession(currentSession);
      setPollEnabled(true);
      setPollVersion((current) => current + 1);
      if (failedCancellations.length > 0) {
        setAnalysisError(
          `Cancellation failed for ${failedCancellations.length} job${failedCancellations.length === 1 ? "" : "s"}. The session remains available; retry discard after reviewing job status.`,
        );
        return;
      }
      if (!startResolved || !allSettled) {
        setAnalysisMessage(
          "Discard is waiting for the accepted start and cancellation results to settle. No missing reference jobs were submitted.",
        );
        if (!startResolved) {
          setAnalysisError(
            "The start response remains uncertain. Known jobs are being canceled; the session stays open until all accepted work is visible.",
          );
        }
        return;
      }

      const next = newCharacterAnalysisSessionMarker(projectId, characterId, expectedCurrentRevisionId);
      if (!updateMarker(next)) return;
      setSession(null);
      setSelectedReferenceIds([]);
      setAnalysisError("");
      setAnalysisMessage("The analysis session was discarded after its accepted jobs settled.");
      selectionInitialized.current = false;
      cancellationRequests.current.clear();
      setPollEnabled(false);
      setPollVersion((current) => current + 1);
    } catch (cause) {
      setAnalysisError(cause instanceof Error ? cause.message : "Could not discard this analysis session.");
      setPollEnabled(true);
      setPollVersion((current) => current + 1);
    } finally {
      setDiscarding(false);
    }
  }

  function editFor(suggestion: CharacterAnalysisSuggestion): CharacterAnalysisSuggestionEdit {
    const id = suggestion.key.trim().toLocaleLowerCase();
    const current = suggestionEdits[id];
    if (
      current &&
      (current.alternativeValue === "" && suggestion.conflict ||
        suggestion.alternatives.some((alternative) => alternative.value === current.alternativeValue))
    ) return current;
    if (suggestion.conflict) {
      return { alternativeValue: "", key: suggestion.key, value: "", included: false };
    }
    const firstValue = suggestion.alternatives[0]?.value ?? "";
    return { alternativeValue: firstValue, key: suggestion.key, value: firstValue, included: true };
  }

  function updateSuggestionEdit(
    suggestion: CharacterAnalysisSuggestion,
    changes: Partial<CharacterAnalysisSuggestionEdit>,
  ): void {
    const id = suggestion.key.trim().toLocaleLowerCase();
    setSuggestionEdits((current) => ({ ...current, [id]: { ...editFor(suggestion), ...changes } }));
  }

  function applySuggestions(): void {
    if (
      !session ||
      !analysisTargetMatches ||
      marker?.pending_discard ||
      session.operation_key !== activeAnalysisOperationKey ||
      !session.configuration_matches ||
      !session.target_is_current ||
      !suggestionsMatchCurrentReferences
    ) return;
    const next = [...attributes];
    const handled = new Set<string>();
    let applied = 0;
    let skippedLocked = 0;
    for (const suggestion of session.suggestions) {
      const edit = editFor(suggestion);
      const key = edit.key.trim();
      const value = edit.value.trim();
      const normalized = key.toLocaleLowerCase();
      if (!edit.included || !key || !value || handled.has(normalized)) continue;
      handled.add(normalized);
      const existingIndex = next.findIndex((attribute) => attribute.key.trim().toLocaleLowerCase() === normalized);
      if (existingIndex >= 0 && next[existingIndex].locked) {
        skippedLocked++;
        continue;
      }
      if (existingIndex >= 0) {
        next[existingIndex] = { ...next[existingIndex], key, value };
      } else {
        next.push({ key, value, locked: true });
      }
      applied++;
    }
    onAttributesChange(next);
    setAnalysisMessage(
      skippedLocked > 0
        ? `Applied ${applied} suggestion${applied === 1 ? "" : "s"}; kept ${skippedLocked} locked attribute${skippedLocked === 1 ? "" : "s"} unchanged. Save the draft using the existing character form.`
        : `Applied ${applied} suggestion${applied === 1 ? "" : "s"} to this draft. Save it using the existing character form.`,
    );
  }

  const discardAvailable = Boolean(
    session || selectedReferenceIds.length || marker?.last_start_operation_key || marker?.pending_start,
  );

  return (
    <div className="character-analysis-content">
      {capabilityError && (
        <p className="muted">Character analysis is unavailable. Manual character authoring remains available.</p>
      )}
      {!capability && !capabilityError && <p className="muted">Checking character-analysis support…</p>}
      {capability?.enabled === false && (
        <p className="muted">Character analysis is unavailable. You can still edit and save this draft manually.</p>
      )}
      {capability?.enabled && (
        <p className="muted">Response contract: {capability.response_contract}. Analysis does not change the saved reference list.</p>
      )}
      {capability?.enabled && !marker && <p className="notice error" role="alert">Browser session storage is unavailable. Manual editing and saving remain available.</p>}
      {(capability?.enabled || discardAvailable || session || pendingStart) && (
        <>
          <fieldset className="character-fieldset">
            <legend>Choose Project references for analysis</legend>
            {references.length === 0 ? (
              <p className="empty-copy">This Project has no reference images. You can still create or save a character manually.</p>
            ) : (
              <div className="character-reference-options">
                {references.map((reference) => {
                  const result = session?.references.find((item) => item.artifact_id === reference.artifact_id);
                  return (
                    <label key={reference.artifact_id}>
                      <input
                        type="checkbox"
                        aria-label={`Analyze reference ${reference.artifact_id}`}
                        checked={selectedReferenceIds.includes(reference.artifact_id)}
                        disabled={!canAnalyze || starting || Boolean(pendingStart)}
                        onChange={(event) => toggleAnalysisReference(reference.artifact_id, event.target.checked)}
                      />
                      {reference.artifact_id} · {reference.width}×{reference.height}
                      {result && <span className="muted"> — {result.status}</span>}
                    </label>
                  );
                })}
              </div>
            )}
          </fieldset>
          {analysisError && <p className="notice error" role="alert">{analysisError}</p>}
          {analysisMessage && <p className="notice success" role="status">{analysisMessage}</p>}
          <div className="character-analysis-actions">
            {capability?.enabled && (
              <button
                className="secondary-button"
                type="button"
                onClick={() => void submitAnalysis(Boolean(pendingStart))}
                disabled={!canAnalyze || starting || discarding || (!pendingStart && selectedReferences.length === 0)}
              >
                {starting ? "Starting analysis…" : pendingStart ? "Retry analysis start" : "Start analysis"}
              </button>
            )}
            {discardAvailable && (
              <button className="text-button" type="button" onClick={() => void discardAnalysis()} disabled={starting || discarding}>
                {discarding ? "Discarding analysis…" : "Discard analysis"}
              </button>
            )}
          </div>
          {pendingStart && (
            <p className="muted">A start request is unresolved. Retry uses the same operation key and reference list.</p>
          )}
          {session && (
            <section className="character-analysis-results" aria-label="Character analysis results">
              <p role="status">Analysis status: {session.status}</p>
              {!canApplySuggestions && (
                <p className="notice" role="status">
                  These results no longer match the current analysis operation, configuration, character revision, or reference contents. Review them as historical evidence; they cannot be applied to this draft.
                </p>
              )}
              <h4>Reference results</h4>
              {session.references.length === 0 ? (
                <p className="empty-copy">No reference results are available yet.</p>
              ) : (
                <ul className="character-discovery-list">
                  {session.references.map((result) => (
                    <li key={`${result.artifact_id}-${result.content_sha256}`}>
                      <div>
                        <strong>{result.artifact_id}</strong>
                        <p className="muted">SHA-256 <code>{result.content_sha256}</code></p>
                        <p>Status: {result.status}{result.job_id ? ` · Job ${result.job_id}` : ""}</p>
                        {result.error && <p className="notice error">{result.error}</p>}
                        {result.traits.map((trait, index) => (
                          <div key={`${trait.key}-${index}`}>
                            <p><strong>{trait.key}:</strong> {trait.value}</p>
                            <p>Observation: {trait.observation}</p>
                            <p>Uncertainty: {trait.uncertainty_note}</p>
                          </div>
                        ))}
                        {(["failed", "canceled", "cancelled"].includes(result.status.toLocaleLowerCase()) && result.traits.length === 0) && (
                          <p className="muted">This reference contributes no validated observations. It remains separate from saved character references.</p>
                        )}
                      </div>
                    </li>
                  ))}
                </ul>
              )}
              <h4>Suggestions</h4>
              {session.suggestions.length === 0 ? (
                <p className="empty-copy">No supported suggestions are available yet. You can keep editing the draft or discard this analysis.</p>
              ) : (
                <div className="character-analysis-suggestions">
                  {session.suggestions.map((suggestion) => {
                    const edit = editFor(suggestion);
                    const selectedAlternative = suggestion.alternatives.find((alternative) => alternative.value === edit.alternativeValue);
                    const suggestionId = suggestion.key.trim().toLocaleLowerCase();
                    return (
                      <fieldset className="character-fieldset" key={suggestionId}>
                        <legend>
                          {suggestion.key}{suggestion.conflict ? " — conflicting references" : ""}
                        </legend>
                        {suggestion.conflict && <p className="notice">References disagree. Choose the value that best matches the character.</p>}
                        <label>
                          <input
                            type="checkbox"
                            checked={edit.included}
                            onChange={(event) => updateSuggestionEdit(suggestion, { included: event.target.checked })}
                          />
                          Apply this attribute
                        </label>
                        <label>
                          Corrected attribute key
                          <input
                            value={edit.key}
                            onChange={(event) => updateSuggestionEdit(suggestion, { key: event.target.value })}
                          />
                        </label>
                        {suggestion.alternatives.map((alternative, index) => (
                          <div className="character-analysis-alternative" key={`${alternative.value}-${index}`}>
                            <label>
                              <input
                                type="radio"
                                name={`analysis-${marker?.session_id}-${suggestionId}`}
                                checked={alternative.value === edit.alternativeValue}
                                onChange={() => updateSuggestionEdit(suggestion, {
                                  alternativeValue: alternative.value,
                                  value: alternative.value,
                                  included: true,
                                })}
                              />
                              Suggested value: {alternative.value}
                            </label>
                            <ul>
                              {alternative.observations.map((observation, observationIndex) => (
                                <li key={`${observation.reference_id}-${observation.content_sha256}-${observationIndex}`}>
                                  <p><strong>Reference:</strong> {observation.reference_id}</p>
                                  <p><strong>Content SHA-256:</strong> <code>{observation.content_sha256}</code></p>
                                  <p><strong>Observation:</strong> {observation.observation}</p>
                                  <p><strong>Uncertainty:</strong> {observation.uncertainty_note}</p>
                                </li>
                              ))}
                            </ul>
                          </div>
                        ))}
                        <label>
                          Corrected value
                          <input
                            value={edit.value}
                            onChange={(event) => updateSuggestionEdit(suggestion, {
                              value: event.target.value,
                              ...(suggestion.conflict ? { included: event.target.value.trim().length > 0 } : {}),
                            })}
                          />
                        </label>
                        {selectedAlternative && selectedAlternative.observations.length === 0 && (
                          <p className="muted">No validated reference observations support this value.</p>
                        )}
                      </fieldset>
                    );
                  })}
                </div>
              )}
              {session.suggestions.length > 0 && (
                <button className="secondary-button" type="button" onClick={applySuggestions} disabled={!canApplySuggestions}>
                  Apply selected suggestions to draft
                </button>
              )}
              <p className="muted">Applying suggestions edits only the current draft. Use its existing create or revision form to save and explicitly accept a new immutable revision. Manual saving remains available if analysis fails.</p>
            </section>
          )}
        </>
      )}
    </div>
  );
}

function characterAnalysisNeedsPolling(session: CharacterAnalysisSession): boolean {
  return isCharacterAnalysisInProgress(session.status) || session.references.some((reference) =>
    isCharacterAnalysisInProgress(reference.status),
  );
}

function isCharacterAnalysisInProgress(status: string): boolean {
  return IN_PROGRESS_CHARACTER_ANALYSIS_STATUSES.has(status.toLocaleLowerCase());
}

function SnapshotEditor({
  name,
  onNameChange,
  attributes,
  onAttributesChange,
  references,
  onReferencesChange,
  choices,
  projectId,
  characterId,
  submitLabel,
  disabled,
  onSubmit,
}: SnapshotEditorProps) {
  function updateAttribute(index: number, changes: Partial<CharacterAttribute>): void {
    onAttributesChange(attributes.map((attribute, current) => current === index ? { ...attribute, ...changes } : attribute));
  }

  function toggleReference(choice: ReferenceChoice, selected: boolean): void {
    if (selected) {
      if (references.some((reference) => reference.artifact_id === choice.reference.artifact_id)) return;
      onReferencesChange([...references, {
        ...choice.reference,
        role: "reference",
        preprocessing: {
          crop: { ...choice.reference.preprocessing.crop },
          rotation_degrees: choice.reference.preprocessing.rotation_degrees,
          flip_horizontal: choice.reference.preprocessing.flip_horizontal,
        },
      }]);
    } else {
      onReferencesChange(references.filter((reference) => reference.artifact_id !== choice.reference.artifact_id));
    }
  }

  function updateReference(index: number, changes: Partial<CharacterReference>): void {
    onReferencesChange(references.map((reference, current) => current === index ? { ...reference, ...changes } : reference));
  }

  function updateCrop(index: number, key: "x" | "y" | "width" | "height", value: number): void {
    const reference = references[index];
    updateReference(index, { preprocessing: { ...reference.preprocessing, crop: { ...reference.preprocessing.crop, [key]: value } } });
  }

  function moveReference(index: number, offset: -1 | 1): void {
    const next = [...references];
    const target = index + offset;
    if (target < 0 || target >= next.length) return;
    [next[index], next[target]] = [next[target], next[index]];
    onReferencesChange(next);
  }

  const projectChoices = choices.filter((choice) => choice.source === "project");
  const historyChoices = choices.filter((choice) => choice.source === "history");

  return (
    <form className="character-snapshot-form" onSubmit={onSubmit}>
      {onNameChange && (
        <label>
          Character name
          <input value={name ?? ""} onChange={(event) => onNameChange(event.target.value)} required maxLength={120} />
        </label>
      )}

      <fieldset className="character-fieldset">
        <legend>Attributes</legend>
        {attributes.map((attribute, index) => (
          <div className="character-attribute-row" key={`attribute-${index}`}>
            <label>
              Key
              <input
                aria-label={`Attribute key ${index + 1}`}
                value={attribute.key}
                onChange={(event) => updateAttribute(index, { key: event.target.value })}
                required
              />
            </label>
            <label>
              Value
              <input
                aria-label={`Attribute value ${index + 1}`}
                value={attribute.value}
                onChange={(event) => updateAttribute(index, { value: event.target.value })}
              />
            </label>
            <label className="character-lock-field">
              <input
                type="checkbox"
                aria-label={`Lock attribute ${index + 1}`}
                checked={attribute.locked}
                onChange={(event) => updateAttribute(index, { locked: event.target.checked })}
              />
              Locked
            </label>
            <button
              className="text-button"
              type="button"
              aria-label={`Remove attribute ${index + 1}`}
              onClick={() => onAttributesChange(attributes.filter((_, current) => current !== index))}
            >
              Remove
            </button>
          </div>
        ))}
        <button
          className="secondary-button"
          type="button"
          onClick={() => onAttributesChange([...attributes, { key: "", value: "", locked: true }])}
        >
          Add attribute
        </button>
      </fieldset>

      <fieldset className="character-fieldset">
        <legend>References</legend>
        <p className="muted">Select references in the order you want them saved. You can reorder them below.</p>
        <div className="character-reference-options">
          <h4>Available in this Project</h4>
          {projectChoices.length === 0 ? <p className="empty-copy">This Project has no reference images.</p> : projectChoices.map((choice) => (
            <ReferenceOption
              key={`project-${choice.reference.artifact_id}`}
              choice={choice}
              projectId={projectId}
              characterId={characterId}
              selected={references.some((reference) => reference.artifact_id === choice.reference.artifact_id)}
              onChange={toggleReference}
            />
          ))}
          {historyChoices.length > 0 && (
            <>
              <h4>Used in this character&apos;s history</h4>
              {historyChoices.map((choice) => (
                <ReferenceOption
                  key={`history-${choice.reference.artifact_id}`}
                  choice={choice}
                  projectId={projectId}
                  characterId={characterId}
                  selected={references.some((reference) => reference.artifact_id === choice.reference.artifact_id)}
                  onChange={toggleReference}
                />
              ))}
            </>
          )}
        </div>
        {references.length > 0 && (
          <ol className="character-selected-references" aria-label="Selected references in save order">
            {references.map((reference, index) => {
              const choice = choices.find((item) => item.reference.artifact_id === reference.artifact_id);
              const src = choice ? choiceImageUrl(projectId, characterId, choice) : "";
              return (
                <li key={reference.artifact_id}>
                  {src && <img src={src} alt={`Reference ${reference.artifact_id}`} loading="lazy" />}
                  <div className="character-reference-fields">
                    <strong>{index + 1}. {reference.artifact_id}</strong>
                    <label>
                      Label
                      <input
                        aria-label={`Label for ${reference.artifact_id}`}
                        value={reference.label}
                        onChange={(event) => updateReference(index, { label: event.target.value })}
                        required
                      />
                    </label>
                    <span className="muted">Role: Reference image</span>
                    <div className="character-crop-fields">
                      {(["x", "y", "width", "height"] as const).map((key) => (
                        <label key={key}>
                          Crop {key}
                          <input
                            aria-label={`Crop ${key} for ${reference.artifact_id}`}
                            type="number"
                            min={key === "width" || key === "height" ? 0.01 : 0}
                            max={1}
                            step="0.01"
                            value={reference.preprocessing.crop[key]}
                            onChange={(event) => updateCrop(index, key, Number(event.target.value))}
                            required
                          />
                        </label>
                      ))}
                    </div>
                    <label>
                      Rotation
                      <select
                        aria-label={`Rotation for ${reference.artifact_id}`}
                        value={reference.preprocessing.rotation_degrees}
                        onChange={(event) => updateReference(index, {
                          preprocessing: { ...reference.preprocessing, rotation_degrees: Number(event.target.value) as ImagePreprocessing["rotation_degrees"] },
                        })}
                      >
                        <option value="0">0°</option>
                        <option value="90">90° clockwise</option>
                        <option value="180">180°</option>
                        <option value="270">270° clockwise</option>
                      </select>
                    </label>
                    <label className="character-lock-field">
                      <input
                        type="checkbox"
                        aria-label={`Flip horizontally for ${reference.artifact_id}`}
                        checked={reference.preprocessing.flip_horizontal}
                        onChange={(event) => updateReference(index, {
                          preprocessing: { ...reference.preprocessing, flip_horizontal: event.target.checked },
                        })}
                      />
                      Flip horizontally
                    </label>
                    <div className="character-order-buttons">
                      <button type="button" className="text-button" onClick={() => moveReference(index, -1)} disabled={index === 0} aria-label={`Move ${reference.artifact_id} up`}>Move up</button>
                      <button type="button" className="text-button" onClick={() => moveReference(index, 1)} disabled={index === references.length - 1} aria-label={`Move ${reference.artifact_id} down`}>Move down</button>
                    </div>
                  </div>
                </li>
              );
            })}
          </ol>
        )}
      </fieldset>

      <button className="primary-button" type="submit" disabled={disabled}>{submitLabel}</button>
    </form>
  );
}

function ReferenceOption({
  choice,
  projectId,
  characterId,
  selected,
  onChange,
}: {
  choice: ReferenceChoice;
  projectId: string;
  characterId?: string;
  selected: boolean;
  onChange: (choice: ReferenceChoice, selected: boolean) => void;
}) {
  const image = choiceImageUrl(projectId, characterId, choice);
  return (
    <label className="character-reference-option">
      <input
        type="checkbox"
        aria-label={`Use reference ${choice.reference.artifact_id}`}
        checked={selected}
        onChange={(event) => onChange(choice, event.target.checked)}
      />
      <img src={image} alt="" loading="lazy" />
      <span>
        <strong>{choice.reference.artifact_id}</strong>
        {choice.source === "history" && <small>Used in revision {choice.revisionNumber}</small>}
      </span>
    </label>
  );
}

function choiceImageUrl(projectId: string, characterId: string | undefined, choice: ReferenceChoice): string {
  if (choice.source === "history" && characterId && choice.revisionId) {
    return imageUrl(projectId, characterId, choice.revisionId, choice.reference.artifact_id);
  }
  return projectImageUrl(projectId, choice.reference.artifact_id);
}

function RevisionPreview({
  projectId,
  character,
  revision,
}: {
  projectId: string;
  character: CharacterSummary;
  revision: CharacterRevision;
}) {
  return (
    <div className="character-revision-preview" aria-label={`Read-only revision ${revision.revision_number}`}>
      <p className="muted">Revision {revision.revision_number} · {new Date(revision.created_at).toLocaleString()} · Read only</p>
      <section aria-label="Saved attributes">
        <h4>Attributes</h4>
        {revision.attributes.length === 0 ? <p className="muted">No attributes in this revision.</p> : (
          <dl className="character-attribute-preview">
            {revision.attributes.map((attribute, index) => (
              <div key={`${attribute.key}-${index}`}>
                <dt>{attribute.key}{attribute.locked ? " · locked" : ""}</dt>
                <dd>{attribute.value}</dd>
              </div>
            ))}
          </dl>
        )}
      </section>
      <section aria-label="Saved references">
        <h4>References</h4>
        {revision.references.length === 0 ? <p className="muted">No references in this revision.</p> : (
          <ul className="character-preview-reference-list">
            {revision.references.map((reference) => (
              <li key={reference.artifact_id}>
                <img
                  src={imageUrl(projectId, character.character_id, revision.revision_id, reference.artifact_id)}
                  alt={`Reference ${reference.label}`}
                  loading="lazy"
                />
                <span>
                  <strong>{reference.label}</strong>
                  <small>{reference.role === "source" ? "Source image" : "Reference image"}</small>
                  <small>{reference.artifact_id}</small>
                </span>
              </li>
            ))}
          </ul>
        )}
      </section>
    </div>
  );
}

function responseError(response: Response): Promise<Error> {
  return response.json().catch(() => null).then((body: unknown) => {
    const detail = isRecord(body) && typeof body.detail === "string" ? body.detail : `Request failed (${response.status})`;
    const code = isRecord(body) && typeof body.code === "string" ? body.code : "";
    const error = new Error(code ? `${code}: ${detail}` : detail) as ApiError;
    error.status = response.status;
    error.detail = code ? `${code}: ${detail}` : detail;
    return error;
  });
}

function isStaleRevisionError(detail: string): boolean {
  const message = detail.toLowerCase();
  return message.includes("stale") || message.includes("head changed") || /revision.{0,30}(changed|current)/.test(message);
}
