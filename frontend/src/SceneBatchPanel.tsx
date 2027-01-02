import { useEffect, useRef, useState } from "react";
import { GenerationJobControls } from "./GenerationJobControls";
import { SceneApiError, generationStatus, getGenerationBatchOperation, getSceneRevision,
  listGenerationBatches, listSceneRevisions, recoverGenerationBatchOperation,
  submitGenerationBatch } from "./sceneApi";
import type { GenerationBatch, GenerationBatchItem, SceneEnvelope,
  SceneGenerationReceipt, SceneRevisionEnvelope } from "./sceneApi";

type Card = SceneRevisionEnvelope;
type Inputs = { override: string; seed: string; width: string; height: string };
type Marker = { project_id: string; operation_key: string };
type Pending = Marker & { body?: string };
type MarkerProblem = { raw: string | null; discardable: boolean; message: string };
type Props = {
  projectId: string;
  csrfToken: string;
  scenes: SceneEnvelope[];
  defaultDimensions: { width: number | null; height: number | null };
};
const markerPrefix = "media-generation.batch-operation.";
const ACTIVE_BATCH_HISTORY_POLL_MS = 1_000;
const IDLE_BATCH_HISTORY_POLL_MS = 10_000;
const errorText = (cause: unknown) => cause instanceof Error ? cause.message : "Could not check the batch.";

/** A marker can be recovered only when its operation key belongs to this project. */
function decodeMarker(raw: string, projectId: string): { marker: Marker | null; hasIdentity: boolean } {
  try {
    const value: unknown = JSON.parse(raw);
    if (typeof value !== "object" || value === null) return { marker: null, hasIdentity: false };
    const candidate = value as Partial<Marker>;
    if (typeof candidate.operation_key !== "string" || !candidate.operation_key.trim()) {
      return { marker: null, hasIdentity: false };
    }
    if (candidate.project_id !== projectId) return { marker: null, hasIdentity: true };
    return { marker: { project_id: projectId, operation_key: candidate.operation_key }, hasIdentity: true };
  } catch {
    return { marker: null, hasIdentity: false };
  }
}

/** Only operation identity survives reload; authored input stays in memory. */
export function SceneBatchPanel({ projectId, csrfToken, scenes, defaultDimensions }: Props) {
  const defaults: Inputs = {
    override: "",
    seed: "",
    width: defaultDimensions.width?.toString() ?? "",
    height: defaultDimensions.height?.toString() ?? "",
  };
  const [cards, setCards] = useState<Card[]>([]);
  const [selected, setSelected] = useState<string[]>([]);
  const [inputs, setInputs] = useState<Record<string, Inputs>>({});
  const [batches, setBatches] = useState<GenerationBatch[]>([]);
  const [pending, setPending] = useState<Pending | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | { operationKey: string; message: string }>("");
  const errorMessage = typeof error === "string" ? error : error.message;
  const [historyError, setHistoryError] = useState("");
  // Card reloads keep their error separate from operation status.
  const [cardLoadError, setCardLoadError] = useState("");
  const [notice, setNotice] = useState("");
  const [absent, setAbsent] = useState(false);
  const [markerProblem, setMarkerProblem] = useState<MarkerProblem | null>(null);
  const [previewRefreshRequired, setPreviewRefreshRequired] = useState<string[]>([]);
  const [loading, setLoading] = useState(true);
  const [cardLoadRetry, setCardLoadRetry] = useState(0);
  const pendingRef = useRef<Pending | null>(null);
  const batchesRef = useRef<GenerationBatch[]>([]);
  // The list owns card membership; newer per-card preview results own their preview fields.
  const previewUpdatesDuringCardLoadRef = useRef(new Map<string, SceneRevisionEnvelope | null>());
  const lock = useRef(false);
  const epoch = useRef(0);
  const active = useRef(true);
  const sceneVersion = JSON.stringify(scenes.map((scene) => [scene.scene.scene_id, scene.scene.current_revision_id]));
  const storageKey = markerPrefix + projectId;

  // This lock keeps marker checks and writes atomic across same-origin tabs.
  async function withMarkerLock<T>(action: () => T | Promise<T>): Promise<T> {
    if (!navigator.locks) {
      throw new Error("This browser cannot safely update the batch marker. Use a browser with Web Locks support.");
    }
    return navigator.locks.request(storageKey, { mode: "exclusive" }, action);
  }

  async function clearMarkerIfMatching(operationKey: string): Promise<{ cleared: boolean; raw: string | null }> {
    return withMarkerLock(() => {
      const raw = localStorage.getItem(storageKey);
      if (raw === null) return { cleared: true, raw: null };
      const { marker } = decodeMarker(raw, projectId);
      if (marker?.operation_key !== operationKey) return { cleared: false, raw };
      localStorage.removeItem(storageKey);
      return { cleared: true, raw: null };
    });
  }

  function applyStoredMarker(raw: string | null) {
    if (raw === null) {
      pendingRef.current = null;
      setPending(null);
      setMarkerProblem(null);
      setAbsent(false);
      return;
    }
    const decoded = decodeMarker(raw, projectId);
    if (decoded.marker) {
      pendingRef.current = decoded.marker;
      setPending(decoded.marker);
      setMarkerProblem(null);
      setAbsent(false);
      return;
    }
    pendingRef.current = null;
    setPending(null);
    setMarkerProblem({
      raw,
      discardable: !decoded.hasIdentity,
      message: decoded.hasIdentity
        ? "The saved batch marker has an operation identity that cannot be verified for this project. Keep it and reopen the matching project to reconcile it."
        : "The saved batch marker has no readable operation identity. You can explicitly clear this browser marker; that does not cancel or verify a server operation.",
    });
    setError(decoded.hasIdentity
      ? "The saved batch marker cannot be reconciled in this project."
      : "The saved batch marker is unreadable and must be explicitly cleared before submitting.");
  }

  // Keep receipt failures tied to the marker that produced them.
  function setOperationError(operationKey: string, message: string) {
    if (pendingRef.current?.operation_key === operationKey) {
      setError({ operationKey, message });
    }
  }

  // Clearing one receipt error must leave unrelated validation and storage errors visible.
  function clearOperationError(operationKey: string) {
    setError((current) =>
      typeof current !== "string" && current.operationKey === operationKey ? "" : current,
    );
  }

  useEffect(() => {
    active.current = true;
    try {
      const raw = localStorage.getItem(storageKey);
      if (raw !== null) {
        const decoded = decodeMarker(raw, projectId);
        if (!decoded.marker) {
          setMarkerProblem({
            raw,
            discardable: !decoded.hasIdentity,
            message: decoded.hasIdentity
              ? "The saved batch marker has an operation identity that cannot be verified for this project. Keep it and reopen the matching project to reconcile it."
              : "The saved batch marker has no readable operation identity. You can explicitly clear this browser marker; that does not cancel or verify a server operation.",
          });
          setError(decoded.hasIdentity
            ? "The saved batch marker cannot be reconciled in this project."
            : "The saved batch marker is unreadable and must be explicitly cleared before submitting.");
        } else {
          pendingRef.current = decoded.marker;
          setPending(decoded.marker);
        }
      }
    } catch (cause) {
      setMarkerProblem({
        raw: null,
        discardable: false,
        message: "The saved batch marker could not be read. Resolve browser storage access before submitting.",
      });
      setError(errorText(cause));
      lock.current = true;
    }
    return () => { active.current = false; };
  }, [projectId, storageKey]);

  useEffect(() => {
    let current = true;
    previewUpdatesDuringCardLoadRef.current.clear();
    setLoading(true);
    async function load() {
      try {
        const groups: Card[][] = [];
        for (const [sceneId] of JSON.parse(sceneVersion) as string[][]) {
          const revisions = await listSceneRevisions(projectId, sceneId);
          const group: Card[] = [];
          for (const revision of revisions) {
            group.push(await getSceneRevision(projectId, sceneId, revision.revision_id));
          }
          groups.push(group);
        }
        if (current) {
          const loadedCards = groups.flat();
          const previewUpdates = new Map(previewUpdatesDuringCardLoadRef.current);
          previewUpdatesDuringCardLoadRef.current.clear();
          const cardsToDisplay = loadedCards.map((card) => {
            const key = `${projectId}\u0000${card.revision.scene_id}\u0000${card.revision.revision_id}`;
            if (!previewUpdates.has(key)) return card;
            return previewUpdates.get(key) ?? {
              ...card,
              preview_digest: null,
              effective_scene_snapshot: null,
              compiled_prompt: null,
              preview_error: "The current preview could not be loaded. Refresh it before submitting.",
            };
          });
          setCards(cardsToDisplay);
          const loadedRevisionIds = new Set(cardsToDisplay.map((card) => card.revision.revision_id));
          const usablePreviewIds = new Set(cardsToDisplay
            .filter((card) => !!card.preview_digest && !card.preview_error)
            .map((card) => card.revision.revision_id));
          const unavailablePreviewIds = cardsToDisplay
            .filter((card) => !card.preview_digest || !!card.preview_error)
            .map((card) => card.revision.revision_id);
          setPreviewRefreshRequired((currentIds) => [...new Set([
            ...currentIds.filter((id) => loadedRevisionIds.has(id) && !usablePreviewIds.has(id)),
            ...unavailablePreviewIds,
          ])]);
          setCardLoadError("");
        }
      } catch (cause) { if (current) setCardLoadError(errorText(cause)); }
      finally { if (current) setLoading(false); }
    }
    void load();
    return () => { current = false; };
  }, [cardLoadRetry, projectId, sceneVersion]);

  function record(batch: GenerationBatch) {
    const next = [batch, ...batchesRef.current.filter((item) => item.batch_id !== batch.batch_id)];
    batchesRef.current = next;
    setBatches(next);
  }

  async function accepted(batch: GenerationBatch, observedEpoch?: number, acceptedNotice?: string) {
    // A receipt read cannot replace history or control updates that arrived after it started.
    const current = observedEpoch !== undefined && observedEpoch !== epoch.current
      ? batchesRef.current.find((item) => item.batch_id === batch.batch_id) : undefined;
    epoch.current += 1;
    const acceptedBatch = current ? { ...batch, slots: batch.slots.map((slot) => {
      const cached = current.slots.find((item) => item.job_id === slot.job_id);
      if (!cached) return slot;
      if (cached.execution_status === "succeeded") return slot.execution_status === "succeeded" ? slot : cached;
      if (slot.execution_status === "succeeded") return slot;
      return cached;
    }) } : batch;
    record(acceptedBatch);
    const marker = await clearMarkerIfMatching(batch.operation_key);
    const matchingPending = pendingRef.current?.operation_key === batch.operation_key;
    if (!marker.cleared && matchingPending) {
      applyStoredMarker(marker.raw);
      setError("The saved batch marker changed in another tab. Reconcile the current marker before submitting.");
      return;
    }
    if (marker.cleared && matchingPending) {
      clearOperationError(batch.operation_key);
      pendingRef.current = null;
      setPending(null);
      setAbsent(false);
      setSelected([]);
    }
    setNotice(acceptedNotice ?? "Batch accepted. Each selected revision now has an independent outcome.");
  }

  async function acceptObservedOperation(
    marker: Marker,
    batch: GenerationBatch | null,
    observedEpoch: number,
    acceptedNotice?: string,
  ): Promise<"accepted" | "absent" | "stale"> {
    // A lookup that raced with newer state must be read again before it changes the marker.
    if (!active.current || pendingRef.current?.operation_key !== marker.operation_key) return "stale";
    let receipt = batch;
    let receiptEpoch = observedEpoch;
    if (receiptEpoch !== epoch.current) {
      receiptEpoch = epoch.current;
      receipt = await getGenerationBatchOperation(projectId, marker.operation_key);
      if (!active.current || pendingRef.current?.operation_key !== marker.operation_key ||
          receiptEpoch !== epoch.current) return "stale";
    }
    if (receipt) {
      await accepted(receipt, receiptEpoch, acceptedNotice);
      return "accepted";
    }
    setAbsent(true);
    return "absent";
  }

  function applyRefreshedPreviews(
    refreshed: SceneRevisionEnvelope[],
    unavailable: Pick<GenerationBatchItem, "scene_id" | "scene_revision_id">[] = [],
  ): boolean {
    const refreshedByIdentity = new Map<string, SceneRevisionEnvelope>(refreshed.map((card) =>
      [`${card.revision.scene_id}\u0000${card.revision.revision_id}`, card] as const));
    const unavailableIds = [...new Set([
      ...unavailable.map((item) => item.scene_revision_id),
      ...refreshed.filter((card) => !card.preview_digest || !!card.preview_error)
        .map((card) => card.revision.revision_id),
    ])];
    const unavailableSet = new Set(unavailableIds);
    for (const card of refreshed) {
      previewUpdatesDuringCardLoadRef.current.set(
        `${projectId}\u0000${card.revision.scene_id}\u0000${card.revision.revision_id}`, card,
      );
    }
    for (const item of unavailable) {
      previewUpdatesDuringCardLoadRef.current.set(
        `${projectId}\u0000${item.scene_id}\u0000${item.scene_revision_id}`, null,
      );
    }
    setCards((current) => current.map((card) => {
      const identity = `${card.revision.scene_id}\u0000${card.revision.revision_id}`;
      const replacement = refreshedByIdentity.get(identity);
      if (replacement) return replacement;
      return unavailableSet.has(card.revision.revision_id)
        ? { ...card, preview_digest: null, effective_scene_snapshot: null, compiled_prompt: null,
          preview_error: "The current preview could not be loaded. Refresh it before submitting." }
        : card;
    }));
    const refreshedIds = new Set(refreshed
      .filter((card) => !!card.preview_digest && !card.preview_error)
      .map((card) => card.revision.revision_id));
    // Keep pending refreshes for cards this response did not cover.
    setPreviewRefreshRequired((current) => [...new Set([
      ...current.filter((revisionId) => !refreshedIds.has(revisionId)),
      ...unavailableIds,
    ])]);
    return unavailableIds.length === 0;
  }

  function markPreviewsUnavailable(items: Pick<GenerationBatchItem, "scene_id" | "scene_revision_id">[]) {
    const revisionIds = [...new Set(items.map((item) => item.scene_revision_id))];
    const affected = new Set(revisionIds);
    for (const item of items) {
      previewUpdatesDuringCardLoadRef.current.set(
        `${projectId}\u0000${item.scene_id}\u0000${item.scene_revision_id}`, null,
      );
    }
    setPreviewRefreshRequired(revisionIds);
    setCards((current) => current.map((card) => affected.has(card.revision.revision_id)
      ? { ...card, preview_digest: null, effective_scene_snapshot: null, compiled_prompt: null,
        preview_error: "The current preview could not be loaded. Refresh it before submitting." }
      : card));
  }

  async function retryPreviewRefresh() {
    if (lock.current || !previewRefreshRequired.length) return;
    const targets = cards.filter((card) => previewRefreshRequired.includes(card.revision.revision_id));
    if (!targets.length) return;
    lock.current = true;
    setBusy(true);
    setError("");
    try {
      const results = await Promise.all(targets.map(async (card) => {
        try { return await getSceneRevision(projectId, card.revision.scene_id, card.revision.revision_id); }
        catch { return null; }
      }));
      if (!active.current) return;
      const refreshed = results.filter((card): card is SceneRevisionEnvelope => card !== null);
      const unavailable = targets.flatMap((card, index) => results[index] === null
        ? [{ scene_id: card.revision.scene_id, scene_revision_id: card.revision.revision_id }] : []);
      if (applyRefreshedPreviews(refreshed, unavailable)) {
        setNotice("The current previews are loaded. Review them before submitting again.");
      } else {
        setError("Some selected revisions still have no usable preview. Retry refreshing before submitting.");
      }
    } catch {
      if (active.current) setError("The current preview could not be loaded. Retry refreshing before submitting; your edits are preserved.");
    } finally {
      lock.current = false;
      if (active.current) setBusy(false);
    }
  }

  const hasActiveWork = pending !== null || batches.some((batch) =>
    batch.slots.some((slot) => slot.settled !== true));
  const wakeBatchPollRef = useRef<(() => void) | null>(null);

  useEffect(() => {
    let current = true;
    let inFlight = false;
    let wakeRequested = false;
    let timer: ReturnType<typeof setTimeout> | undefined;
    let nextPollMs = IDLE_BATCH_HISTORY_POLL_MS;
    const schedule = (delay: number) => {
      if (!current) return;
      if (timer !== undefined) clearTimeout(timer);
      timer = setTimeout(() => { timer = undefined; void poll(); }, delay);
    };
    async function poll() {
      if (!current || inFlight) return;
      inFlight = true;
      const observedEpoch = epoch.current;
      try {
        const history = await listGenerationBatches(projectId);
        if (!current) return;
        if (observedEpoch === epoch.current) {
          nextPollMs = history.some((batch) => batch.slots.some((slot) => slot.settled !== true)) ||
            pendingRef.current !== null ? ACTIVE_BATCH_HISTORY_POLL_MS : IDLE_BATCH_HISTORY_POLL_MS;
          epoch.current += 1;
          batchesRef.current = history;
          setBatches(history);
        }
        setHistoryError("");
        const marker = pendingRef.current;
        if (marker && !lock.current) {
          const operationEpoch = epoch.current;
          const batch = await getGenerationBatchOperation(projectId, marker.operation_key);
          if (!current) return;
          await acceptObservedOperation(marker, batch, operationEpoch);
        }
      } catch (cause) { if (current) setHistoryError(errorText(cause)); }
      finally {
        inFlight = false;
        if (current) {
          const delay = wakeRequested ? ACTIVE_BATCH_HISTORY_POLL_MS : nextPollMs;
          wakeRequested = false;
          schedule(delay);
        }
      }
    }
    wakeBatchPollRef.current = () => {
      nextPollMs = ACTIVE_BATCH_HISTORY_POLL_MS;
      if (inFlight) wakeRequested = true;
      else schedule(ACTIVE_BATCH_HISTORY_POLL_MS);
    };
    void poll();
    return () => {
      current = false;
      if (timer !== undefined) clearTimeout(timer);
      wakeBatchPollRef.current = null;
    };
  }, [projectId]);

  useEffect(() => {
    if (hasActiveWork) wakeBatchPollRef.current?.();
  }, [hasActiveWork]);

  function edit(id: string, field: keyof Inputs, value: string) {
    setInputs((current) => ({ ...current, [id]: { ...(current[id] ?? defaults), [field]: value } }));
  }

  async function send(operation: Pending & { body: string }) {
    lock.current = true;
    setBusy(true);
    setError("");
    setAbsent(false);
    epoch.current += 1;
    const submittedEpoch = epoch.current;
    try {
      const batch = await submitGenerationBatch(projectId, csrfToken, operation.operation_key, operation.body);
      if (active.current) await accepted(batch, submittedEpoch);
    } catch (cause) {
      if (!active.current) return;
      const stalePreview = cause instanceof SceneApiError &&
        cause.status === 409 && cause.code === "scene_preview_stale";
      let message = cause instanceof SceneApiError && cause.status === 413
        ? "Selection exceeds 64 KiB. Reduce prompt text or submit a smaller selection. Your selections and edits are preserved."
        : errorText(cause);
      try {
        const receiptEpoch = epoch.current;
        const receipt = await getGenerationBatchOperation(projectId, operation.operation_key);
        if (!active.current) return;
        const observation = await acceptObservedOperation(operation, receipt, receiptEpoch);
        if (observation === "accepted") return;
        if (observation === "stale") {
          if (pendingRef.current?.operation_key === operation.operation_key) {
            setError({ operationKey: operation.operation_key, message });
          }
          return;
        }
        // Validation rejection admits no prefix. Unknown outcomes retain their identity for reconciliation.
        const definitiveNonAdmission = cause instanceof SceneApiError && (
          ((cause.status === 413 || cause.status === 422) && cause.code === "generation_request_rejected") ||
          (cause.status === 409 && (cause.code === "scene_preview_stale" ||
            cause.code === "generation_operation_discarded"))
        );
        if (definitiveNonAdmission) {
          if (stalePreview) {
            try {
              const submittedItems = (JSON.parse(operation.body) as { items: GenerationBatchItem[] }).items;
              const results = await Promise.all(submittedItems.map(async (item) => {
                try { return await getSceneRevision(projectId, item.scene_id, item.scene_revision_id); }
                catch { return null; }
              }));
              if (!active.current) return;
              const refreshed = results.filter((card): card is SceneRevisionEnvelope => card !== null);
              const unavailable = submittedItems.flatMap((item, index) => results[index] === null
                ? [{ scene_id: item.scene_id, scene_revision_id: item.scene_revision_id }] : []);
              if (applyRefreshedPreviews(refreshed, unavailable)) {
                setNotice("The selected Scene preview changed. Review the refreshed preview before submitting again.");
                message = "The selected Scene preview changed. Review the refreshed preview, then submit again.";
              } else {
                message = "The selected Scene preview changed. Some current previews are unavailable; deselect those revisions or refresh them before submitting.";
              }
            } catch {
              const submittedItems = (JSON.parse(operation.body) as { items: GenerationBatchItem[] }).items;
              markPreviewsUnavailable(submittedItems);
              message = "The selected Scene preview changed, but its current preview could not be loaded. Your selections and edits are preserved.";
            }
          }
          const marker = await clearMarkerIfMatching(operation.operation_key);
          if (marker.cleared && pendingRef.current?.operation_key === operation.operation_key) {
            pendingRef.current = null;
            setPending(null);
            setAbsent(false);
            if (cause instanceof SceneApiError && cause.code === "generation_operation_discarded") {
              setNotice("Pending submission discarded; you can submit again");
            }
          } else if (!marker.cleared && pendingRef.current?.operation_key === operation.operation_key) {
            applyStoredMarker(marker.raw);
            message = "The saved batch marker changed in another tab. Reconcile the current marker before submitting.";
          }
        }
      } catch (reconciliationError) {
        setHistoryError(errorText(reconciliationError));
      }
      setError(pendingRef.current?.operation_key === operation.operation_key
        ? { operationKey: operation.operation_key, message } : message);
    } finally {
      lock.current = false;
      if (active.current) setBusy(false);
    }
  }

  async function submit() {
    if (lock.current || pendingRef.current || markerProblem || !selected.length) return;
    setError("");
    try {
      const items: GenerationBatchItem[] = selected.map((id) => {
        const card = cards.find((item) => item.revision.revision_id === id);
        if (!card?.preview_digest || card.preview_error) throw new Error("A selected revision has no valid preview. Refresh its preview before submitting.");
        const input = inputs[id] ?? defaults;
        const width = Number(input.width), height = Number(input.height);
        const seed = input.seed === "" ? null : Number(input.seed);
        if (!Number.isInteger(width) || width < 1 || width > 8192 ||
            !Number.isInteger(height) || height < 1 || height > 8192 ||
            (seed !== null && (!Number.isSafeInteger(seed) || seed < 0 || seed > 4294967295))) {
          throw new Error("Use whole-number dimensions from 1 to 8192 and a seed from 0 to 4294967295, or leave seed blank.");
        }
        return { scene_id: card.revision.scene_id, scene_revision_id: id, preview_digest: card.preview_digest,
          prompt_override: input.override === "" ? null : input.override, seed, width, height };
      });
      const body = JSON.stringify({ items });
      if (new TextEncoder().encode(body).byteLength > 64 * 1024) {
        throw new Error("Selection exceeds 64 KiB including encoded text. Reduce prompt text or submit a smaller selection. Your selections and edits are preserved.");
      }
      const marker: Marker = { project_id: projectId, operation_key: crypto.randomUUID() };
      lock.current = true;
      setBusy(true);
      const reserved = await withMarkerLock(() => {
        if (localStorage.getItem(storageKey) !== null) return false;
        localStorage.setItem(storageKey, JSON.stringify(marker));
        return true;
      });
      if (!reserved) throw new Error("Another batch operation needs reconciliation. Reload to check its receipt before submitting.");
      const operation = { ...marker, body };
      pendingRef.current = operation;
      setPending(operation);
      await send(operation);
    } catch (cause) { if (active.current) setError(errorText(cause)); }
    finally {
      lock.current = false;
      if (active.current) setBusy(false);
    }
  }

  async function reconcile() {
    const marker = pendingRef.current;
    if (!marker || lock.current) return;
    clearOperationError(marker.operation_key);
    setBusy(true);
    lock.current = true;
    try {
      const receiptEpoch = epoch.current;
      const batch = await getGenerationBatchOperation(projectId, marker.operation_key);
      if (!active.current) return;
      const observation = await acceptObservedOperation(marker, batch, receiptEpoch);
      if (observation === "absent") {
        setNotice("No accepted receipt is visible. Keep this operation identity until its outcome is resolved.");
      } else if (observation === "stale" && active.current) {
        setOperationError(marker.operation_key, "The batch receipt changed while it was being checked. Check it again.");
      }
    } catch (cause) { if (active.current) setOperationError(marker.operation_key, errorText(cause)); }
    finally { lock.current = false; if (active.current) setBusy(false); }
  }

  async function recoverPendingSubmission() {
    const marker = pendingRef.current;
    if (!marker || lock.current) return;
    lock.current = true;
    setBusy(true);
    clearOperationError(marker.operation_key);
    const receiptEpoch = epoch.current;
    try {
      const outcome = await recoverGenerationBatchOperation(projectId, csrfToken, marker.operation_key);
      if (!active.current || pendingRef.current?.operation_key !== marker.operation_key) return;
      if (outcome.status === "accepted") {
        const observation = await acceptObservedOperation(marker, outcome.batch, receiptEpoch, "Batch recovered");
        if (observation === "stale" && active.current) {
          setOperationError(marker.operation_key, "The batch receipt changed while it was being checked. Check it again.");
        }
        return;
      }
      const currentMarker = await clearMarkerIfMatching(marker.operation_key);
      if (!currentMarker.cleared) {
        applyStoredMarker(currentMarker.raw);
        setError("The saved batch marker changed in another tab. Reconcile the current marker before submitting.");
        return;
      }
      if (pendingRef.current?.operation_key === marker.operation_key) {
        pendingRef.current = null;
        setPending(null);
        setAbsent(false);
        setNotice("Pending submission discarded; you can submit again");
      }
    } catch (cause) {
      if (active.current) setOperationError(marker.operation_key, errorText(cause));
    } finally {
      lock.current = false;
      if (active.current) setBusy(false);
    }
  }

  async function discardUnreadableMarker() {
    const problem = markerProblem;
    if (!problem?.discardable || problem.raw === null || lock.current) return;
    lock.current = true;
    setBusy(true);
    setError("");
    try {
      const result = await withMarkerLock(() => {
        const raw = localStorage.getItem(storageKey);
        if (raw === null) return { cleared: true, raw: null };
        if (raw !== problem.raw) return { cleared: false, raw };
        localStorage.removeItem(storageKey);
        return { cleared: true, raw: null };
      });
      if (!active.current) return;
      if (!result.cleared) {
        applyStoredMarker(result.raw);
        if (result.raw !== null && decodeMarker(result.raw, projectId).marker) setError("");
        return;
      }
      applyStoredMarker(null);
      setNotice("Unreadable local batch marker cleared. This did not cancel or verify a server operation.");
    } catch (cause) {
      if (active.current) setError(errorText(cause));
    } finally {
      lock.current = false;
      if (active.current) setBusy(false);
    }
  }

  function updated(receipt: SceneGenerationReceipt) {
    epoch.current += 1;
    const next = batchesRef.current.map((batch) => ({ ...batch,
      slots: batch.slots.map((slot) => slot.job_id === receipt.job_id ? { ...slot, ...receipt } : slot) }));
    batchesRef.current = next;
    setBatches(next);
  }

  const progress = batches.map((batch) => `${batch.batch_id}: ${batch.slots.map((slot) =>
    `slot ${slot.ordinal + 1} ${generationStatus(slot)}`).join(", ")}`).join(". ");
  const selectedPreviewsReady = selected.every((id) => {
    const card = cards.find((item) => item.revision.revision_id === id);
    return !!card?.preview_digest && !card.preview_error && !previewRefreshRequired.includes(id);
  });
  const previewRefreshLabel = previewRefreshRequired.some((id) => selected.includes(id))
    ? "Refresh selected previews"
    : "Refresh unavailable previews";

  return <section className="scene-batch-panel" aria-labelledby="batch-title">
    <h3 id="batch-title">Batch generation</h3>
    <p>Select saved revisions in the order you want to submit them. Nothing is selected by default. Admission accepts the whole selection or rejects it; accepted jobs finish independently.</p>
    {loading && <p aria-live="polite">Loading saved revision cards…</p>}
    {cardLoadError && <div role="alert" className="notice error" data-testid="batch-card-load-error">
      <p>{cardLoadError}</p>
      <button type="button" className="secondary-button" disabled={busy || loading || !!pending}
        onClick={() => { setLoading(true); setCardLoadRetry((current) => current + 1); }}>
        Retry loading saved revisions
      </button>
    </div>}
    {errorMessage && <p role="alert" className="notice error" data-testid="batch-submission-error">{errorMessage}</p>}
    {markerProblem && <section aria-label="Batch marker recovery">
      <p>{markerProblem.message}</p>
      {markerProblem.discardable && <button type="button" className="secondary-button" disabled={busy}
        onClick={() => { void discardUnreadableMarker(); }}>Discard unreadable local marker</button>}
    </section>}
    <div className="batch-cards">
      {cards.map((card) => {
        const revision = card.revision;
        const id = revision.revision_id;
        const input = inputs[id] ?? defaults;
        const label = `Scene ${revision.scene_id} revision ${revision.revision_number}`;
        return <article key={id} className="batch-card" data-testid={`batch-card-${id}`}>
          <label><input type="checkbox" data-testid={`batch-select-${id}`} aria-label={`Select ${label}`}
            checked={selected.includes(id)} disabled={busy || !!pending ||
              (!selected.includes(id) && (!card.preview_digest || !!card.preview_error))}
            onChange={(event) => setSelected((current) => event.target.checked ? [...current, id] : current.filter((item) => item !== id))} />
            {label}</label>
          {selected.includes(id) && <p>Submission position {selected.indexOf(id) + 1}</p>}
          {card.preview_error && <p className="notice">{card.preview_error}</p>}
          <details><summary>Saved prompt</summary><pre>{card.compiled_prompt ?? "Preview unavailable"}</pre></details>
          <label>Batch prompt override for {label}
            <textarea data-testid={`batch-override-${id}`} value={input.override} maxLength={48000}
              disabled={busy || !!pending} rows={3} onChange={(event) => edit(id, "override", event.target.value)} />
          </label>
          <div className="scene-generation-options">
            {(["seed", "width", "height"] as const).map((field) => <label key={field}>
              Batch {field} for {label}
              <input type="number" data-testid={`batch-${field}-${id}`} value={input[field]} step="1"
                min={field === "seed" ? 0 : 1} max={field === "seed" ? 4294967295 : 8192}
                disabled={busy || !!pending} onChange={(event) => edit(id, field, event.target.value)} />
            </label>)}
          </div>
        </article>;
      })}
    </div>
    {!loading && !cards.length && <p>Save a Scene revision to select it here.</p>}
    <p>{selected.length} selected. Overrides and dimensions apply only to these requests; saved revisions stay unchanged.</p>
    {previewRefreshRequired.length > 0 && <button type="button" className="secondary-button"
      disabled={busy || !!pending} onClick={() => { void retryPreviewRefresh(); }}>{previewRefreshLabel}</button>}
    <button type="button" className="primary-button" data-testid="batch-submit"
      disabled={busy || loading || !!pending || !!markerProblem || selected.length === 0 || !selectedPreviewsReady}
      onClick={() => { void submit(); }}>Generate selected revisions</button>
    {pending && <section aria-label="Batch submission recovery">
      <p>Operation {pending.operation_key} needs reconciliation. No new batch will be submitted automatically.</p>
      <button type="button" disabled={busy} onClick={() => { void reconcile(); }}>Check batch receipt</button>
      <button type="button" disabled={busy} onClick={() => { void recoverPendingSubmission(); }}>Recover pending submission</button>
      {absent && pending.body && <button type="button" disabled={busy}
        onClick={() => { if (pending.body) void send({ ...pending, body: pending.body }); }}>Replay exact batch request</button>}
      {absent && !pending.body && <p>The original inputs are unavailable after reload. Retain this identity and reconcile the server outcome before submitting again.</p>}
    </section>}
    <section data-testid="batch-history" aria-label="Batch history">
      <h4>Batch history</h4>
      <p aria-live="polite" aria-atomic="true" data-testid="batch-live-status">{notice} {progress}</p>
      {historyError && <p aria-live="polite">Batch tracking unavailable: {historyError}</p>}
      {batches.map((batch) => <section key={batch.batch_id} aria-label={`Batch ${batch.batch_id}`}>
        <h4>Batch {batch.batch_id}</h4>
        <ol className="scene-generation-list">
          {[...batch.slots].sort((a, b) => a.ordinal - b.ordinal).map((slot) => {
            const hasSceneIdentity = typeof slot.scene_id === "string" && typeof slot.scene_revision_id === "string";
            const prompt = slot.effective_prompt ?? slot.prompt_override ?? slot.compiled_prompt;
            return <li key={slot.slot_id} data-testid={`batch-slot-${slot.slot_id}`}>
            <strong>{hasSceneIdentity
              ? `Scene ${slot.scene_id} · revision ${slot.scene_revision_id} · position ${slot.ordinal + 1}`
              : `Position ${slot.ordinal + 1}`}</strong>
            <p data-testid={`batch-slot-status-${slot.slot_id}`}>{generationStatus(slot)}</p>
            {slot.receipt_unresolved && <p className="notice" role="status">This slot needs reconciliation. No control or output is available.</p>}
            {!slot.receipt_unresolved && <GenerationJobControls projectId={projectId} csrfToken={csrfToken} receipt={slot}
              onUpdated={updated} onRefresh={() => wakeBatchPollRef.current?.()} />}
            {!slot.receipt_unresolved && (slot.actionable_reason || slot.worker_actionable_reason) && <p className="notice">{slot.actionable_reason ?? slot.worker_actionable_reason}</p>}
            {!slot.receipt_unresolved && prompt !== undefined && <details><summary>Submitted prompt</summary><pre>{prompt}</pre></details>}
            {!slot.receipt_unresolved && slot.seed !== undefined && <p>Seed {slot.seed ?? "automatic"}</p>}
            {!slot.receipt_unresolved && typeof slot.width === "number" && typeof slot.height === "number" &&
              <p>Dimensions {slot.width} × {slot.height}</p>}
            {slot.artifact_id && slot.scene_id && <img loading="lazy"
              src={`/api/projects/${encodeURIComponent(projectId)}/scenes/${encodeURIComponent(slot.scene_id)}/artifacts/${encodeURIComponent(slot.artifact_id)}/image`}
              alt={`Generated output for Scene ${slot.scene_id} revision ${slot.scene_revision_id}`} />}
          </li>;})}
        </ol>
      </section>)}
    </section>
  </section>;
}
