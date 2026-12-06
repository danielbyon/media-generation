import { useRef, useState } from "react";
import type { Dispatch, SetStateAction } from "react";
import {
  SceneApiError,
  clearSceneGenerationOperation,
  getSceneGenerationOperation,
  readSceneGenerationMarker,
  readSceneGenerationPayload,
  submitSceneGeneration,
  writeSceneGenerationOperation,
} from "./sceneApi";
import type {
  SceneGenerationMarker,
  SceneGenerationPayload,
  SceneGenerationReceipt,
  SceneRevision,
  SceneSaveContinuation,
  StoredSceneGeneration,
} from "./sceneApi";

export type GenerationRecoveryState = "checking" | "replay" | "missing" | "unverified" | "conflict" | "check_failed" | null;

type Callbacks = {
  projectId: string;
  csrfToken: string;
  setError: Dispatch<SetStateAction<string>>;
  setMessage: Dispatch<SetStateAction<string>>;
  onGenerationAccepted: (receipt: SceneGenerationReceipt) => void;
  onGenerationReconciled: (receipt: SceneGenerationReceipt) => void;
};

type RecoverySnapshot = { recoverySceneId?: string };

export function useSceneGenerationRecovery(callbacks: Callbacks) {
  const callbacksRef = useRef(callbacks);
  callbacksRef.current = callbacks;
  const [operationMarker, setOperationMarker] = useState<SceneGenerationMarker | null>(null);
  const [recoveryState, setRecoveryState] = useState<GenerationRecoveryState>(null);

  function generationReceiptIdentityMatches(
    marker: SceneGenerationMarker,
    receipt: SceneGenerationReceipt,
  ): boolean {
    // Recovery needs an explicit value for every request field before clearing its marker.
    return receipt.project_id === marker.project_id &&
      receipt.scene_id === marker.scene_id &&
      receipt.scene_revision_id === marker.scene_revision_id &&
      typeof receipt.request_id === "string" &&
      typeof receipt.job_id === "string" &&
      typeof receipt.request_digest === "string" &&
      /^[0-9a-f]{64}$/.test(receipt.request_digest) &&
      typeof receipt.compiled_prompt === "string" &&
      typeof receipt.effective_prompt === "string" &&
      (receipt.prompt_override === null || typeof receipt.prompt_override === "string") &&
      (receipt.seed === null || (typeof receipt.seed === "number" && Number.isSafeInteger(receipt.seed))) &&
      typeof receipt.width === "number" && Number.isInteger(receipt.width) && receipt.width > 0 &&
      typeof receipt.height === "number" && Number.isInteger(receipt.height) && receipt.height > 0;
  }

  function receiptMatches(
    marker: SceneGenerationMarker,
    receipt: SceneGenerationReceipt,
    stored: StoredSceneGeneration | null,
  ): boolean {
    if (!generationReceiptIdentityMatches(marker, receipt) || stored === null) return false;
    try {
      const payload = JSON.parse(stored.body) as SceneGenerationPayload;
      if (
        typeof payload.scene_revision_id !== "string" ||
        (payload.prompt_override !== null && typeof payload.prompt_override !== "string") ||
        (payload.seed !== null && !(typeof payload.seed === "number" && Number.isSafeInteger(payload.seed))) ||
        typeof payload.width !== "number" || !Number.isInteger(payload.width) || payload.width <= 0 ||
        typeof payload.height !== "number" || !Number.isInteger(payload.height) || payload.height <= 0
      ) return false;
      return (
        payload.scene_revision_id === receipt.scene_revision_id &&
        payload.prompt_override === receipt.prompt_override &&
        payload.seed === receipt.seed &&
        payload.width === receipt.width &&
        payload.height === receipt.height &&
        receipt.effective_prompt === (payload.prompt_override ?? receipt.compiled_prompt)
      );
    } catch {
      return false;
    }
  }

  function isDurableReceipt(
    value: SceneGenerationReceipt | { status: "absent" },
  ): value is SceneGenerationReceipt {
    return "durable_admission" in value && value.durable_admission === true;
  }

  async function acceptReceipt(
    marker: SceneGenerationMarker,
    receipt: SceneGenerationReceipt,
    stored: StoredSceneGeneration | null,
  ): Promise<boolean> {
    const callbacks = callbacksRef.current;
    const isCurrentProject = callbacks.projectId === marker.project_id;
    if (stored === null && generationReceiptIdentityMatches(marker, receipt)) {
      if (isCurrentProject) {
        setOperationMarker(marker);
        setRecoveryState("unverified");
        callbacks.setError("The server confirms this generation operation, but its exact submitted contents are unavailable. Reconcile it before continuing.");
      }
      return false;
    }
    if (!receiptMatches(marker, receipt, stored)) {
      if (isCurrentProject) {
        setOperationMarker(marker);
        setRecoveryState("conflict");
        callbacks.setError("The saved operation key has a receipt for different request content. Reconcile it before continuing.");
      }
      return false;
    }
    clearSceneGenerationOperation(marker);
    if (!isCurrentProject) return true;
    setOperationMarker(null);
    setRecoveryState(null);
    callbacks.onGenerationAccepted(receipt);
    callbacks.setMessage(`The request is durably recorded with status “${receipt.status}”.`);
    return true;
  }

  async function submitStored(
    marker: SceneGenerationMarker,
    body: string,
  ): Promise<void> {
    const { projectId, csrfToken, setError, setMessage } = callbacksRef.current;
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
        receipt = await getSceneGenerationOperation(marker.project_id, marker.operation_key);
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

  function prepareGeneration(
    revision: SceneRevision,
    continuation: SceneSaveContinuation,
    createdAt: string,
  ): void {
    const marker: SceneGenerationMarker = {
      project_id: callbacksRef.current.projectId,
      scene_id: revision.scene_id,
      scene_revision_id: revision.revision_id,
      operation_key: continuation.operation_key,
      created_at: createdAt,
    };
    const body = JSON.stringify({
      scene_revision_id: revision.revision_id,
      prompt_override: continuation.prompt_override,
      seed: continuation.seed,
      width: continuation.width,
      height: continuation.height,
    });
    writeSceneGenerationOperation(marker, body);
    setOperationMarker(marker);
    setRecoveryState("replay");
  }

  function startGeneration(
    revision: SceneRevision,
    payload: SceneGenerationPayload,
    operationKey?: string,
  ): Promise<void> {
    const marker: SceneGenerationMarker = {
      project_id: callbacksRef.current.projectId,
      scene_id: revision.scene_id,
      scene_revision_id: revision.revision_id,
      operation_key: operationKey ?? crypto.randomUUID(),
      created_at: new Date().toISOString(),
    };
    const body = JSON.stringify(payload);
    writeSceneGenerationOperation(marker, body);
    setOperationMarker(marker);
    setRecoveryState("checking");
    return submitStored(marker, body);
  }

  async function inspectOperation(marker: SceneGenerationMarker): Promise<void> {
    const { setError } = callbacksRef.current;
    setRecoveryState("checking");
    setError("");
    const receipt = await getSceneGenerationOperation(marker.project_id, marker.operation_key);
    if (isDurableReceipt(receipt)) {
      await acceptReceipt(marker, receipt, readSceneGenerationPayload(marker));
      return;
    }
    setRecoveryState(readSceneGenerationPayload(marker) ? "replay" : "missing");
  }

  async function restoreOperations(isActive: () => boolean): Promise<RecoverySnapshot> {
    const { projectId, setError } = callbacksRef.current;
    const marker = readSceneGenerationMarker(projectId);
    setOperationMarker(marker);
    setRecoveryState(marker ? "checking" : null);
    if (marker) {
      try {
        const receipt = await getSceneGenerationOperation(projectId, marker.operation_key);
        if (!isActive()) return { recoverySceneId: marker.scene_id };
        if (isDurableReceipt(receipt)) {
          await acceptReceipt(marker, receipt, readSceneGenerationPayload(marker));
        } else {
          setRecoveryState(readSceneGenerationPayload(marker) ? "replay" : "missing");
        }
      } catch (cause) {
        if (!isActive()) return { recoverySceneId: marker.scene_id };
        setRecoveryState("check_failed");
        setError(cause instanceof Error ? cause.message : "Could not check the generation receipt.");
      }
    }
    return { recoverySceneId: marker?.scene_id };
  }

  async function replayOriginal(): Promise<void> {
    if (!operationMarker || recoveryState !== "replay") return;
    const stored = readSceneGenerationPayload(operationMarker);
    if (!stored) {
      setRecoveryState("missing");
      callbacksRef.current.setError("The exact session payload is no longer available. Reconcile the operation before continuing.");
      return;
    }
    await submitStored(operationMarker, stored.body);
  }

  async function checkReceipt(): Promise<void> {
    if (!operationMarker) return;
    try {
      await inspectOperation(operationMarker);
    } catch (cause) {
      setRecoveryState("check_failed");
      callbacksRef.current.setError(cause instanceof Error ? cause.message : "Could not check the server receipt.");
    }
  }

  async function reconcileMissingPayload(): Promise<void> {
    if (!operationMarker || recoveryState !== "missing") return;
    const { setError, setMessage } = callbacksRef.current;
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
    }
  }

  async function reconcileUnverifiedGeneration(): Promise<void> {
    if (!operationMarker || recoveryState !== "unverified") return;
    const { setError, setMessage, onGenerationReconciled } = callbacksRef.current;
    setError("");
    try {
      const receipt = await getSceneGenerationOperation(
        operationMarker.project_id,
        operationMarker.operation_key,
      );
      if (!isDurableReceipt(receipt) || !generationReceiptIdentityMatches(operationMarker, receipt)) {
        setRecoveryState("conflict");
        setError("The operation receipt no longer matches this marker. Keep it for manual reconciliation.");
        return;
      }
      clearSceneGenerationOperation(operationMarker);
      setOperationMarker(null);
      setRecoveryState(null);
      onGenerationReconciled(receipt);
      setMessage("The server receipt identity was confirmed. Its original request contents could not be verified, so the receipt was reconciled explicitly.");
    } catch (cause) {
      setRecoveryState("check_failed");
      setError(cause instanceof Error ? cause.message : "Could not reconcile the generation receipt.");
    }
  }

  function dismissConflict(): void {
    if (!operationMarker || recoveryState !== "conflict") return;
    clearSceneGenerationOperation(operationMarker);
    setOperationMarker(null);
    setRecoveryState(null);
    callbacksRef.current.setMessage("The local request marker was cleared after explicit conflict review. No mismatching server receipt was accepted or replayed.");
  }

  return {
    operationMarker,
    recoveryState,
    prepareGeneration,
    startGeneration,
    restoreOperations,
    replayOriginal,
    checkReceipt,
    reconcileMissingPayload,
    reconcileUnverifiedGeneration,
    dismissConflict,
  };
}
