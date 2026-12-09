import { useRef, useState } from "react";
import type { Dispatch, SetStateAction } from "react";
import {
  clearSceneMutationOperation,
  SceneApiError,
  createScene,
  getSceneOperation,
  readSceneMutationMarker,
  readSceneMutationPayload,
  saveSceneRevision,
  writeSceneMutationOperation,
} from "./sceneApi";
import type {
  SceneEnvelope,
  SceneFields,
  SceneMutationMarker,
  SceneOperationReceipt,
  SceneRevision,
  SceneSaveContinuation,
  StoredSceneMutation,
} from "./sceneApi";

export type SceneMutationRecoveryState = "checking" | "replay" | "missing" | "unverified" | "conflict" | "check_failed" | null;

type Callbacks = {
  projectId: string;
  csrfToken: string;
  setError: Dispatch<SetStateAction<string>>;
  setMessage: Dispatch<SetStateAction<string>>;
  onSceneSaved: (envelope: SceneEnvelope) => void;
  onContinuationPrepared: (
    revision: SceneRevision,
    continuation: SceneSaveContinuation,
    createdAt: string,
    previewDigest: string,
  ) => void;
  onContinuationSubmitted: (
    revision: SceneRevision,
    continuation: SceneSaveContinuation,
    previewDigest: string,
  ) => Promise<void>;
};

export type SceneMutationRecoverySnapshot = {
  recoverySceneId?: string;
  recoveredEnvelope: SceneEnvelope | null;
};

const SCENE_FIELDS: (keyof SceneFields)[] = [
  "activity",
  "location",
  "camera",
  "lighting",
  "mood",
];

function hasEligiblePreview(envelope: SceneEnvelope): envelope is SceneEnvelope & { preview_digest: string } {
  return typeof envelope.preview_digest === "string" && /^[0-9a-f]{64}$/.test(envelope.preview_digest);
}

export function useSceneMutationRecovery(callbacks: Callbacks) {
  const callbacksRef = useRef(callbacks);
  callbacksRef.current = callbacks;
  const [sceneMutationMarker, setSceneMutationMarker] = useState<SceneMutationMarker | null>(null);
  const [sceneMutationRecoveryState, setSceneMutationRecoveryState] =
    useState<SceneMutationRecoveryState>(null);

  function receiptIdentityMatches(
    marker: SceneMutationMarker,
    receipt: SceneOperationReceipt,
  ): receipt is Extract<SceneOperationReceipt, { status: "committed" }> {
    if (receipt.status !== "committed") return false;
    return (
      receipt.scene.project_id === marker.project_id &&
      receipt.revision.project_id === marker.project_id &&
      receipt.scene.scene_id === receipt.revision.scene_id &&
      (marker.operation_kind !== "revise" || receipt.scene.scene_id === marker.scene_id) &&
      (marker.operation_kind !== "create" ||
        (receipt.revision.revision_number === 1 &&
          receipt.revision.predecessor_revision_id === null))
    );
  }

  function receiptMatches(
    marker: SceneMutationMarker,
    receipt: SceneOperationReceipt,
    stored: StoredSceneMutation | null,
  ): boolean {
    if (!receiptIdentityMatches(marker, receipt) || stored === null) return false;
    const { revision } = receipt;
    try {
      const body = JSON.parse(stored.body) as Record<string, unknown>;
      return (
        stored.has_generation_continuation === (stored.continuation !== null) &&
        body.character_id === revision.character_binding.character_id &&
        body.character_revision_id === revision.character_binding.revision_id &&
        (body.parent_scene_id ?? null) === revision.parent_scene_id &&
        SCENE_FIELDS.every((key) => {
          const submitted = typeof body[key] === "string" && body[key].trim() === ""
            ? null
            : body[key] ?? null;
          const saved = typeof revision[key] === "string" && revision[key].trim() === ""
            ? null
            : revision[key] ?? null;
          return submitted === saved && body[`${key}_state`] === revision[`${key}_state`];
        }) &&
        (marker.operation_kind === "create" ||
          body.expected_current_revision_id === revision.predecessor_revision_id)
      );
    } catch {
      return false;
    }
  }

  function sceneEnvelopeFromReceipt(
    receipt: Extract<SceneOperationReceipt, { status: "committed" }>,
  ): SceneEnvelope {
    return {
      scene: receipt.scene,
      revision: receipt.revision,
      compiled_prompt: receipt.compiled_prompt,
      preview_digest: receipt.preview_digest,
      effective_scene_snapshot: receipt.effective_scene_snapshot,
      preview_error: receipt.preview_error,
    };
  }

  async function acceptSceneMutation(
    marker: SceneMutationMarker,
    stored: StoredSceneMutation,
    envelope: SceneEnvelope,
  ): Promise<SceneEnvelope> {
    const callbacks = callbacksRef.current;
    const isCurrentProject = callbacks.projectId === marker.project_id;
    const receipt: SceneOperationReceipt = {
      status: "committed",
      scene: envelope.scene,
      revision: envelope.revision,
      compiled_prompt: envelope.compiled_prompt,
      preview_digest: envelope.preview_digest,
      effective_scene_snapshot: envelope.effective_scene_snapshot,
      preview_error: envelope.preview_error,
    };
    if (!receiptMatches(marker, receipt, stored)) {
      if (isCurrentProject) {
        setSceneMutationMarker(marker);
        setSceneMutationRecoveryState("conflict");
      }
      if (!isCurrentProject) return envelope;
      throw new Error("The saved Scene receipt does not match the submitted revision.");
    }

    if (!isCurrentProject) return envelope;
    callbacks.onSceneSaved(envelope);
    if (stored.continuation) {
      if (hasEligiblePreview(envelope)) {
        callbacks.onContinuationPrepared(
          envelope.revision,
          stored.continuation,
          marker.created_at,
          envelope.preview_digest,
        );
      }
    }
    const savedMessage = `Saved Scene revision ${envelope.revision.revision_number}. Saving records intent; it does not accept an image.`;
    callbacks.setMessage(stored.continuation && !hasEligiblePreview(envelope)
      ? `${savedMessage} Generation was not started because this revision has no eligible preview.`
      : savedMessage);
    clearSceneMutationOperation(marker);
    setSceneMutationMarker(null);
    setSceneMutationRecoveryState(null);
    return envelope;
  }

  async function submitSceneMutation(
    marker: SceneMutationMarker,
    stored: StoredSceneMutation,
  ): Promise<SceneEnvelope> {
    const { projectId, csrfToken } = callbacksRef.current;
    const body = JSON.parse(stored.body) as Record<string, unknown>;
    let envelope: SceneEnvelope;
    try {
      envelope = marker.operation_kind === "create"
        ? await createScene(projectId, csrfToken, marker.operation_key, body)
        : await saveSceneRevision(
            projectId,
            marker.scene_id ?? "",
            csrfToken,
            marker.operation_key,
            body,
          );
    } catch (cause) {
      let receipt: SceneOperationReceipt;
      try {
        receipt = await getSceneOperation(projectId, marker.operation_key);
      } catch {
        setSceneMutationRecoveryState("check_failed");
        throw new Error("The Scene save outcome is unknown. Check its server receipt before replaying.", {
          cause,
        });
      }
      if (receipt.status === "committed") {
        if (!receiptMatches(marker, receipt, stored)) {
          setSceneMutationRecoveryState("conflict");
          throw new Error("The server receipt does not match the submitted Scene save.");
        }
        return acceptSceneMutation(
          marker,
          stored,
          sceneEnvelopeFromReceipt(receipt),
        );
      }
      if (cause instanceof SceneApiError && (cause.status === 409 || cause.status === 422)) {
        clearSceneMutationOperation(marker);
        setSceneMutationMarker(null);
        setSceneMutationRecoveryState(null);
        throw cause;
      }
      setSceneMutationRecoveryState(
        readSceneMutationPayload(marker) ? "replay" : "missing",
      );
      throw cause;
    }
    return acceptSceneMutation(marker, stored, envelope);
  }

  async function saveRevision(
    sceneId: string | null,
    body: Record<string, unknown>,
    continuation: SceneSaveContinuation | null = null,
  ): Promise<SceneEnvelope> {
    const { projectId, setError } = callbacksRef.current;
    const marker: SceneMutationMarker = {
      project_id: projectId,
      scene_id: sceneId,
      operation_kind: sceneId ? "revise" : "create",
      operation_key: crypto.randomUUID(),
      created_at: new Date().toISOString(),
      has_generation_continuation: continuation !== null,
    };
    const requestBody = JSON.stringify(body);
    writeSceneMutationOperation(marker, requestBody, continuation);
    const stored = readSceneMutationPayload(marker);
    if (!stored || stored.body !== requestBody) {
      throw new Error("The exact Scene save could not be verified in temporary storage; nothing was submitted.");
    }
    setError("");
    setSceneMutationMarker(marker);
    setSceneMutationRecoveryState("checking");
    return submitSceneMutation(marker, stored);
  }

  async function restoreOperations(
    isActive: () => boolean,
  ): Promise<SceneMutationRecoverySnapshot> {
    const { projectId, setError, setMessage } = callbacksRef.current;
    let recoverySceneId: string | undefined;
    let recoveredEnvelope: SceneEnvelope | null = null;
    const marker = readSceneMutationMarker(projectId);
    setSceneMutationMarker(marker);
    setSceneMutationRecoveryState(marker ? "checking" : null);
    if (!marker) return { recoveredEnvelope, recoverySceneId };

    try {
      const receipt = await getSceneOperation(projectId, marker.operation_key);
      if (!isActive()) return { recoveredEnvelope, recoverySceneId };
      if (receipt.status === "committed") {
        const stored = readSceneMutationPayload(marker);
        if (stored === null) {
          setSceneMutationRecoveryState("unverified");
          setError("The server confirms this Scene operation, but its exact submitted contents are unavailable. Reconcile it before continuing.");
        } else if (!receiptMatches(marker, receipt, stored)) {
          setSceneMutationRecoveryState("conflict");
          setError("The Scene operation receipt differs from the saved request. Do not replay it; reconcile the conflict.");
        } else {
          recoverySceneId = receipt.scene.scene_id;
          recoveredEnvelope = sceneEnvelopeFromReceipt(receipt);
          if (stored.continuation && hasEligiblePreview(recoveredEnvelope)) {
            callbacksRef.current.onContinuationPrepared(
              receipt.revision,
              stored.continuation,
              marker.created_at,
              recoveredEnvelope.preview_digest,
            );
          }
          clearSceneMutationOperation(marker);
          setSceneMutationMarker(null);
          setSceneMutationRecoveryState(null);
          setMessage(stored.continuation && !hasEligiblePreview(recoveredEnvelope)
            ? "Recovered the committed Scene revision. Generation was not started because the revision has no eligible preview."
            : "Recovered the saved Scene revision from its server receipt.");
        }
      } else {
        setSceneMutationRecoveryState(
          readSceneMutationPayload(marker) ? "replay" : "missing",
        );
      }
    } catch (cause) {
      if (!isActive()) return { recoveredEnvelope, recoverySceneId };
      setSceneMutationRecoveryState("check_failed");
      setError(cause instanceof Error ? cause.message : "Could not check the Scene save receipt.");
    }
    return { recoveredEnvelope, recoverySceneId };
  }

  async function replaySceneMutation(): Promise<void> {
    if (!sceneMutationMarker || sceneMutationRecoveryState !== "replay") return;
    const stored = readSceneMutationPayload(sceneMutationMarker);
    if (!stored) {
      setSceneMutationRecoveryState("missing");
      callbacksRef.current.setError("The exact Scene save payload is unavailable. Reconcile the operation before continuing.");
      return;
    }
    try {
      const saved = await submitSceneMutation(sceneMutationMarker, stored);
      if (stored.continuation && hasEligiblePreview(saved)) {
        await callbacksRef.current.onContinuationSubmitted(
          saved.revision,
          stored.continuation,
          saved.preview_digest,
        );
      }
    } catch (cause) {
      callbacksRef.current.setError(cause instanceof Error ? cause.message : "Could not replay the exact Scene save.");
    }
  }

  async function checkReceipt(): Promise<void> {
    if (!sceneMutationMarker) return;
    const { setError } = callbacksRef.current;
    setSceneMutationRecoveryState("checking");
    setError("");
    try {
      const receipt = await getSceneOperation(
        sceneMutationMarker.project_id,
        sceneMutationMarker.operation_key,
      );
      if (receipt.status === "absent") {
        setSceneMutationRecoveryState(
          readSceneMutationPayload(sceneMutationMarker) ? "replay" : "missing",
        );
        return;
      }
      const stored = readSceneMutationPayload(sceneMutationMarker);
      if (stored === null && receiptIdentityMatches(sceneMutationMarker, receipt)) {
        setSceneMutationRecoveryState("unverified");
        setError("The server confirms this Scene operation, but its exact submitted contents are unavailable. Reconcile it before continuing.");
        return;
      }
      if (!stored || !receiptMatches(sceneMutationMarker, receipt, stored)) {
        setSceneMutationRecoveryState("conflict");
        setError("The Scene operation receipt differs from the saved request. Do not replay it; reconcile the conflict.");
        return;
      }
      await acceptSceneMutation(
        sceneMutationMarker,
        stored,
        sceneEnvelopeFromReceipt(receipt),
      );
    } catch (cause) {
      setSceneMutationRecoveryState("check_failed");
      setError(cause instanceof Error ? cause.message : "Could not check the Scene save receipt.");
    }
  }

  async function reconcileUnverified(): Promise<void> {
    if (!sceneMutationMarker || sceneMutationRecoveryState !== "unverified") return;
    const { setError, setMessage, onSceneSaved } = callbacksRef.current;
    setError("");
    try {
      const receipt = await getSceneOperation(
        sceneMutationMarker.project_id,
        sceneMutationMarker.operation_key,
      );
      if (!receiptIdentityMatches(sceneMutationMarker, receipt)) {
        setSceneMutationRecoveryState("conflict");
        setError("The server receipt no longer matches this Scene operation marker.");
        return;
      }
      const envelope = sceneEnvelopeFromReceipt(receipt);
      clearSceneMutationOperation(sceneMutationMarker);
      setSceneMutationMarker(null);
      setSceneMutationRecoveryState(null);
      onSceneSaved(envelope);
      setMessage(
        sceneMutationMarker.has_generation_continuation
          ? "The saved Scene revision was explicitly reconciled. Its generation continuation was unavailable and was not submitted."
          : "The saved Scene revision was explicitly reconciled; its original request contents remain unverified.",
      );
    } catch (cause) {
      setSceneMutationRecoveryState("check_failed");
      setError(cause instanceof Error ? cause.message : "Could not reconcile the Scene operation.");
    }
  }

  async function reconcileMissingPayload(): Promise<void> {
    if (!sceneMutationMarker || sceneMutationRecoveryState !== "missing") return;
    const { setError, setMessage } = callbacksRef.current;
    setError("");
    try {
      const receipt = await getSceneOperation(
        sceneMutationMarker.project_id,
        sceneMutationMarker.operation_key,
      );
      if (receipt.status === "committed") {
        setSceneMutationRecoveryState(
          receiptIdentityMatches(sceneMutationMarker, receipt) ? "unverified" : "conflict",
        );
        setError("A server receipt exists, but the exact Scene save payload is unavailable. Reconcile the receipt explicitly.");
        return;
      }
      clearSceneMutationOperation(sceneMutationMarker);
      setSceneMutationMarker(null);
      setSceneMutationRecoveryState(null);
      setMessage("The server confirms no Scene save receipt exists. The unavailable payload was not replayed.");
    } catch (cause) {
      setSceneMutationRecoveryState("check_failed");
      setError(cause instanceof Error ? cause.message : "Could not reconcile the missing Scene payload.");
    }
  }

  function dismissConflict(): void {
    if (!sceneMutationMarker || sceneMutationRecoveryState !== "conflict") return;
    clearSceneMutationOperation(sceneMutationMarker);
    setSceneMutationMarker(null);
    setSceneMutationRecoveryState(null);
    callbacksRef.current.setMessage("The conflicting local Scene operation marker was cleared after explicit review. No mismatching receipt was accepted or replayed.");
  }

  return {
    sceneMutationMarker,
    sceneMutationRecoveryState,
    saveRevision,
    restoreOperations,
    replaySceneMutation,
    checkReceipt,
    reconcileUnverified,
    reconcileMissingPayload,
    dismissConflict,
  };
}
