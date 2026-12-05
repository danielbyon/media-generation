import { useEffect, useMemo, useRef, useState } from "react";
import type { FormEvent } from "react";
import {
  characterList,
  clearCharacterOperation,
  readCharacterOperation,
  revisionList,
  unwrapCharacter,
  writeCharacterOperation,
} from "./characterApi";
import type {
  CharacterAttribute,
  CharacterOperationKind,
  CharacterOperationMarker,
  CharacterReference,
  CharacterRevision,
  CharacterRevisionSummary,
  CharacterSummary,
  ImagePreprocessing,
} from "./characterApi";

type Props = {
  projectId: string;
  csrfToken: string;
};

type ProjectReference = {
  artifact_id: string;
  media_type: string;
  format: string;
  width: number;
  height: number;
  file_size: number;
  sha256: string;
  created_at: string;
};

type ReferenceChoice = {
  reference: CharacterReference;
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

function listPayload(value: unknown, key: string): unknown[] {
  if (Array.isArray(value)) return value;
  if (isRecord(value) && Array.isArray(value[key])) return value[key];
  throw new Error("The server returned an invalid list response.");
}

function parseProjectReferences(value: unknown): ProjectReference[] {
  return listPayload(value, "references").map((item) => {
    if (
      !isRecord(item) ||
      typeof item.artifact_id !== "string" ||
      typeof item.format !== "string" ||
      typeof item.sha256 !== "string"
    ) {
      throw new Error("The server returned an invalid Project reference.");
    }
    return {
      artifact_id: item.artifact_id,
      media_type: typeof item.media_type === "string" ? item.media_type : "image",
      format: item.format,
      width: typeof item.width === "number" ? item.width : 0,
      height: typeof item.height === "number" ? item.height : 0,
      file_size: typeof item.file_size === "number" ? item.file_size : 0,
      sha256: item.sha256,
      created_at: typeof item.created_at === "string" ? item.created_at : "",
    };
  });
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

function snapshotReferences(value: CharacterReference[]): CharacterReference[] {
  return value.map((reference) => ({
    artifact_id: reference.artifact_id,
    label: reference.label,
    role: reference.role,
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

export function CharacterWorkspace({ projectId, csrfToken }: Props) {
  const initialMarker = useRef(readCharacterOperation(projectId));
  const markerRef = useRef<CharacterOperationMarker | null>(initialMarker.current);
  const activeProjectRef = useRef(projectId);
  const mountedRef = useRef(false);
  const projectRequest = useRef(0);
  const characterRequest = useRef(0);
  const operationRequest = useRef(0);

  const [activeReferences, setActiveReferences] = useState<ProjectReference[]>([]);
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
    const [rawReferences, rawCharacters] = await Promise.all([
      requestJson(`${projectPath}/references`),
      requestJson(`${projectPath}/characters`),
    ]);
    if (!isCurrentProject() || request !== projectRequest.current) return [];
    const nextReferences = parseProjectReferences(rawReferences);
    const nextCharacters = characterList(rawCharacters);
    setActiveReferences(nextReferences);
    setLinkedCharacters(nextCharacters);
    return nextCharacters;
  }

  async function loadCharacter(characterId: string): Promise<void> {
    const request = ++characterRequest.current;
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
    const seen = new Set(activeReferences.map((reference) => reference.artifact_id));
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
  }, [activeReferences, revisions, revisionDetails]);

  const projectChoices = useMemo<ReferenceChoice[]>(() => activeReferences.map((reference) => ({
    source: "project",
    reference: {
      artifact_id: reference.artifact_id,
      label: "reference",
      role: "reference",
      preprocessing: defaultPreprocessing(),
      publication_project_id: projectId,
      artifact_digest: reference.sha256,
    },
  })), [activeReferences, projectId]);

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
                    <label>
                      Role
                      <select
                        aria-label={`Role for ${reference.artifact_id}`}
                        value={reference.role}
                        onChange={(event) => updateReference(index, {
                          role: event.target.value as CharacterReference["role"],
                        })}
                      >
                        <option value="reference">Reference image</option>
                        <option
                          value="source"
                          disabled={references.some(
                            (candidate, current) => current !== index && candidate.role === "source",
                          )}
                        >
                          Source image
                        </option>
                      </select>
                    </label>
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
