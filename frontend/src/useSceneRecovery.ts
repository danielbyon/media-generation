import { useCallback, useRef } from "react";
import type { Dispatch, SetStateAction } from "react";
import type {
  SceneEnvelope,
  SceneGenerationPayload,
  SceneGenerationReceipt,
  SceneRevision,
  SceneSaveContinuation,
} from "./sceneApi";
import {
  SceneApiError,
  readSceneGenerationMarker,
  readSceneMutationMarker,
} from "./sceneApi";
import { useSceneGenerationRecovery } from "./useSceneGenerationRecovery";
import { useSceneMutationRecovery } from "./useSceneMutationRecovery";
import type { SceneMutationRecoverySnapshot } from "./useSceneMutationRecovery";

type Callbacks = {
  projectId: string;
  activeSceneId: string | null;
  csrfToken: string;
  setError: Dispatch<SetStateAction<string>>;
  setMessage: Dispatch<SetStateAction<string>>;
  onSceneSaved: (envelope: SceneEnvelope) => void;
  /** Returns true when history accepted the receipt or queued it for its Scene selection. */
  onGenerationAccepted: (receipt: SceneGenerationReceipt) => boolean;
  onGenerationReconciled: (receipt: SceneGenerationReceipt) => boolean;
  getGenerationHistoryEpoch: () => number;
  buildGenerationPayload: (
    revision: SceneRevision,
    continuation?: SceneSaveContinuation | null,
    previewDigest?: string,
  ) => SceneGenerationPayload;
};

export function useSceneRecovery(callbacks: Callbacks) {
  const callbacksRef = useRef(callbacks);
  callbacksRef.current = callbacks;

  const generation = useSceneGenerationRecovery({
    projectId: callbacks.projectId,
    activeSceneId: callbacks.activeSceneId,
    csrfToken: callbacks.csrfToken,
    setError: callbacks.setError,
    setMessage: callbacks.setMessage,
    onGenerationAccepted: callbacks.onGenerationAccepted,
    onGenerationReconciled: callbacks.onGenerationReconciled,
    getGenerationHistoryEpoch: callbacks.getGenerationHistoryEpoch,
  });
  const generationRef = useRef(generation);
  generationRef.current = generation;

  const mutation = useSceneMutationRecovery({
    projectId: callbacks.projectId,
    csrfToken: callbacks.csrfToken,
    setError: callbacks.setError,
    setMessage: callbacks.setMessage,
    onSceneSaved: callbacks.onSceneSaved,
    onContinuationPrepared(revision, continuation, createdAt, previewDigest) {
      generationRef.current.prepareGeneration(
        revision,
        continuation,
        callbacksRef.current.buildGenerationPayload(revision, continuation, previewDigest),
        createdAt,
      );
    },
    onContinuationSubmitted(revision, continuation, previewDigest) {
      return generationRef.current.startGeneration(
        revision,
        callbacksRef.current.buildGenerationPayload(revision, continuation, previewDigest),
        continuation.operation_key,
      );
    },
  });
  const mutationRef = useRef(mutation);
  mutationRef.current = mutation;

  function pendingOperationSignature(projectId: string): string {
    const mutation = readSceneMutationMarker(projectId);
    const generation = readSceneGenerationMarker(projectId);
    return [
      mutation ? `scene:${mutation.operation_key}` : "",
      generation ? `generation:${generation.operation_key}` : "",
    ].filter(Boolean).join("|");
  }

  // Clearing one tab-owned marker can reveal another durable operation marker.
  // Re-scan until the visible marker set stops changing so recovery checks each one.
  const restoreOperations = useCallback(async (isActive: () => boolean) => {
    const projectId = callbacksRef.current.projectId;
    const isCurrent = () => isActive() && callbacksRef.current.projectId === projectId;
    let mutationRecoverySceneId: string | undefined;
    let recoveredEnvelope: SceneEnvelope | null = null;
    let generationRecoverySceneId: string | undefined;
    let previousSignature = "";

    while (isCurrent()) {
      const signature = pendingOperationSignature(projectId);
      if (!signature || signature === previousSignature) break;
      previousSignature = signature;

      const mutationSnapshot = await mutationRef.current.restoreOperations(isCurrent);
      if (!isCurrent()) {
        return mergeRecoverySnapshots(
          { recoverySceneId: mutationRecoverySceneId, recoveredEnvelope },
          { recoverySceneId: generationRecoverySceneId },
        );
      }
      mutationRecoverySceneId = mutationSnapshot.recoverySceneId ?? mutationRecoverySceneId;
      recoveredEnvelope = mutationSnapshot.recoveredEnvelope ?? recoveredEnvelope;

      const generationSnapshot = await generationRef.current.restoreOperations(isCurrent);
      if (!isCurrent()) {
        return mergeRecoverySnapshots(
          { recoverySceneId: mutationRecoverySceneId, recoveredEnvelope },
          { recoverySceneId: generationRecoverySceneId },
        );
      }
      generationRecoverySceneId = generationSnapshot.recoverySceneId ?? generationRecoverySceneId;
      if (pendingOperationSignature(projectId) === signature) break;
    }

    return mergeRecoverySnapshots(
      { recoverySceneId: mutationRecoverySceneId, recoveredEnvelope },
      { recoverySceneId: generationRecoverySceneId },
    );
  }, []);

  async function afterRecoveryAction<T>(action: () => Promise<T>): Promise<T> {
    const projectId = callbacksRef.current.projectId;
    const beforeSignature = pendingOperationSignature(projectId);
    const before = new Set(beforeSignature.split("|").filter(Boolean));
    try {
      const result = await action();
      const after = new Set(pendingOperationSignature(projectId).split("|").filter(Boolean));
      if (
        callbacksRef.current.projectId === projectId &&
        [...before].some((marker) => !after.has(marker))
      ) {
        await restoreOperations(() => callbacksRef.current.projectId === projectId);
      }
      return result;
    } catch (cause) {
      const after = new Set(pendingOperationSignature(projectId).split("|").filter(Boolean));
      const clearedVisibleMarker = [...before].some((marker) => !after.has(marker));
      const definitiveSceneRejection = cause instanceof SceneApiError &&
        (cause.status === 409 || cause.status === 422);
      if (
        callbacksRef.current.projectId === projectId &&
        (clearedVisibleMarker || definitiveSceneRejection)
      ) {
        await restoreOperations(() => callbacksRef.current.projectId === projectId);
      }
      throw cause;
    }
  }

  async function saveAndGenerate(
    sceneId: string | null,
    body: Record<string, unknown>,
    continuation: SceneSaveContinuation,
  ): Promise<void> {
    return afterRecoveryAction(async () => {
      const projectId = callbacksRef.current.projectId;
      const saved = await mutationRef.current.saveRevision(sceneId, body, continuation);
      if (callbacksRef.current.projectId !== projectId) return;
      if (!saved.preview_digest || !/^[0-9a-f]{64}$/.test(saved.preview_digest)) return;
      const payload = callbacksRef.current.buildGenerationPayload(
        saved.revision,
        continuation,
        saved.preview_digest,
      );
      await generationRef.current.startGeneration(
        saved.revision,
        payload,
        continuation.operation_key,
      );
    });
  }

  function saveRevision(
    sceneId: string | null,
    body: Record<string, unknown>,
    continuation: SceneSaveContinuation | null = null,
  ): Promise<SceneEnvelope> {
    return afterRecoveryAction(() =>
      mutationRef.current.saveRevision(sceneId, body, continuation),
    );
  }

  function startGeneration(
    revision: SceneRevision,
    payload: SceneGenerationPayload,
    operationKey?: string,
  ): Promise<void> {
    return afterRecoveryAction(() =>
      generationRef.current.startGeneration(revision, payload, operationKey),
    );
  }

  function replayOriginal(): Promise<void> {
    return afterRecoveryAction(() => generationRef.current.replayOriginal());
  }

  function checkReceipt(): Promise<void> {
    return afterRecoveryAction(() => generationRef.current.checkReceipt());
  }

  function reconcileMissingPayload(): Promise<void> {
    return afterRecoveryAction(() => generationRef.current.reconcileMissingPayload());
  }

  function reconcileUnverifiedGeneration(): Promise<void> {
    return afterRecoveryAction(() => generationRef.current.reconcileUnverifiedGeneration());
  }

  function replaySceneMutation(): Promise<void> {
    return afterRecoveryAction(() => mutationRef.current.replaySceneMutation());
  }

  function checkSceneMutationReceipt(): Promise<void> {
    return afterRecoveryAction(() => mutationRef.current.checkReceipt());
  }

  function reconcileUnverifiedSceneMutation(): Promise<void> {
    return afterRecoveryAction(() => mutationRef.current.reconcileUnverified());
  }

  function reconcileMissingSceneMutation(): Promise<void> {
    return afterRecoveryAction(() => mutationRef.current.reconcileMissingPayload());
  }

  function dismissGenerationConflict(): Promise<void> {
    return afterRecoveryAction(async () => generationRef.current.dismissConflict());
  }

  function dismissSceneMutationConflict(): Promise<void> {
    return afterRecoveryAction(async () => mutationRef.current.dismissConflict());
  }

  return {
    operationMarker: generation.operationMarker,
    recoveryState: generation.recoveryState,
    sceneMutationMarker: mutation.sceneMutationMarker,
    sceneMutationRecoveryState: mutation.sceneMutationRecoveryState,
    restoreOperations,
    saveRevision,
    saveAndGenerate,
    startGeneration,
    replayOriginal,
    checkReceipt,
    reconcileMissingPayload,
    reconcileUnverifiedGeneration,
    dismissGenerationConflict,
    replaySceneMutation,
    checkSceneMutationReceipt,
    reconcileUnverifiedSceneMutation,
    reconcileMissingSceneMutation,
    dismissSceneMutationConflict,
  };
}

function mergeRecoverySnapshots(
  mutation: SceneMutationRecoverySnapshot,
  generation: { recoverySceneId?: string },
): SceneMutationRecoverySnapshot {
  return {
    recoverySceneId: generation.recoverySceneId ?? mutation.recoverySceneId,
    recoveredEnvelope: mutation.recoveredEnvelope,
  };
}
