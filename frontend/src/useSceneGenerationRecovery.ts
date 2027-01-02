import { useEffect, useRef, useState } from "react";
import type { Dispatch, SetStateAction } from "react";
import {
  SceneApiError,
  generationStatus,
  clearSceneGenerationOperationMarker,
  clearSceneGenerationPayload,
  clearSceneGenerationOperation,
  getSceneGenerationOperation,
  markSceneGenerationAdmitted,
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

export type GenerationRecoveryState =
  | "checking"
  | "polling"
  | "auth_expired"
  | "replay"
  | "missing"
  | "unverified"
  | "conflict"
  | "check_failed"
  | "blocked"
  | "ambiguous"
  | "attention_required"
  | null;

type Callbacks = {
  projectId: string;
  activeSceneId: string | null;
  csrfToken: string;
  setError: Dispatch<SetStateAction<string>>;
  setMessage: Dispatch<SetStateAction<string>>;
  onGenerationAccepted: (receipt: SceneGenerationReceipt) => boolean;
  onGenerationReconciled: (receipt: SceneGenerationReceipt) => boolean;
  getGenerationHistoryEpoch: () => number;
};

type RecoverySnapshot = { recoverySceneId?: string };
const GENERATION_POLL_INTERVAL_MS = 1_000;

export function useSceneGenerationRecovery(callbacks: Callbacks) {
  const callbacksRef = useRef(callbacks);
  callbacksRef.current = callbacks;
  const [operationMarker, setOperationMarker] = useState<SceneGenerationMarker | null>(null);
  const [recoveryState, setRecoveryState] = useState<GenerationRecoveryState>(null);
  // Offer recovery after a stale read only when the operation is checked again at the current history epoch.
  const staleAbsentRecoveryRef = useRef<{
    projectId: string;
    sceneId: string;
    sceneRevisionId: string;
    operationKey: string;
    state: "replay" | "missing";
  } | null>(null);
  const expiredCsrfTokenRef = useRef<string | null>(null);
  const activeSceneContextRef = useRef({
    projectId: callbacks.projectId,
    sceneId: callbacks.activeSceneId,
  });

  function isCurrentScene(marker: SceneGenerationMarker): boolean {
    const current = callbacksRef.current;
    return current.projectId === marker.project_id &&
      current.activeSceneId === marker.scene_id;
  }

  function isCurrentHistoryEpoch(epoch: number): boolean {
    return callbacksRef.current.getGenerationHistoryEpoch() === epoch;
  }

  function resumeAfterStaleRead(
    marker: SceneGenerationMarker,
    absentState?: "replay" | "missing",
  ): void {
    staleAbsentRecoveryRef.current = null;
    if (!isCurrentScene(marker)) return;
    const hasSavedPayload = readSceneGenerationPayload(marker) !== null;
    const safeAbsentState = marker.durable_admission === true ||
      (hasUnresolvedSubmission(marker) && !hasSavedPayload)
      ? undefined
      : absentState ?? (hasSavedPayload ? "replay" : "missing");
    if (safeAbsentState) {
      staleAbsentRecoveryRef.current = {
        projectId: marker.project_id,
        sceneId: marker.scene_id,
        sceneRevisionId: marker.scene_revision_id,
        operationKey: marker.operation_key,
        state: safeAbsentState,
      };
    }
    setRecoveryState("polling");
  }

  function receiptExecutionStatus(receipt: SceneGenerationReceipt): string {
    return receipt.execution_status ?? receipt.status;
  }

  function receiptIsTerminal(receipt: SceneGenerationReceipt): boolean {
    if (receiptExecutionStatus(receipt) === "canceled") return receipt.settled === true;
    return receipt.settled !== false &&
      ["succeeded", "failed"].includes(receiptExecutionStatus(receipt));
  }

  function receiptAwaitsCancellationSettlement(receipt: SceneGenerationReceipt): boolean {
    return receiptExecutionStatus(receipt) === "canceled" &&
      receipt.settled !== true &&
      receipt.cancellation_state === "requested" &&
      receipt.resource_state === "claimed" &&
      !receiptNeedsOperatorAction(receipt);
  }

  function pauseForAuthentication(cause: unknown): boolean {
    if (!(cause instanceof SceneApiError) || cause.status !== 401) return false;
    expiredCsrfTokenRef.current = callbacksRef.current.csrfToken;
    setRecoveryState("auth_expired");
    callbacksRef.current.setError(
      "Your session expired. Sign in again to resume generation tracking.",
    );
    return true;
  }

  function generationReceiptIdentityMatches(
    marker: SceneGenerationMarker,
    receipt: SceneGenerationReceipt,
    originalPreviewDigest: string | undefined = marker.preview_digest,
  ): boolean {
    // Recovery needs an explicit value for every request field before clearing its marker.
    return receipt.operation_key === marker.operation_key &&
      receipt.project_id === marker.project_id &&
      receipt.scene_id === marker.scene_id &&
      receipt.scene_revision_id === marker.scene_revision_id &&
      typeof receipt.request_id === "string" &&
      typeof receipt.job_id === "string" &&
      typeof receipt.request_digest === "string" &&
      /^[0-9a-f]{64}$/.test(receipt.request_digest) &&
      (marker.request_id === undefined || marker.request_id === receipt.request_id) &&
      (marker.job_id === undefined || marker.job_id === receipt.job_id) &&
      (marker.request_digest === undefined || marker.request_digest === receipt.request_digest) &&
      typeof originalPreviewDigest === "string" &&
      /^[0-9a-f]{64}$/.test(originalPreviewDigest) &&
      receipt.preview_digest === originalPreviewDigest &&
      receipt.effective_scene_snapshot?.snapshot_digest === originalPreviewDigest &&
      receipt.effective_scene_snapshot.scene_id === marker.scene_id &&
      receipt.effective_scene_snapshot.scene_revision_id === marker.scene_revision_id &&
      typeof receipt.compiled_prompt === "string" &&
      typeof receipt.effective_prompt === "string" &&
      (receipt.prompt_override === null || typeof receipt.prompt_override === "string") &&
      (receipt.seed === null || (typeof receipt.seed === "number" && Number.isSafeInteger(receipt.seed))) &&
      typeof receipt.width === "number" && Number.isInteger(receipt.width) && receipt.width > 0 &&
      typeof receipt.height === "number" && Number.isInteger(receipt.height) && receipt.height > 0;
  }

  function receiptNeedsOperatorAction(receipt: SceneGenerationReceipt): boolean {
    const status = receiptExecutionStatus(receipt);
    const transientSnapshotChange =
      ["queued", "running"].includes(status) &&
      receipt.dispatch_state === "attention_required" &&
      receipt.dispatch_reason_code === "execution_snapshot_changed" &&
      receipt.operator_action_required === false;
    return ["ambiguous", "blocked", "attention_required"].includes(status) ||
      receipt.operator_action_required === true ||
      receipt.worker_operator_action_required === true ||
      receipt.worker_state === "attention_required" ||
      (!transientSnapshotChange &&
        ["ambiguous", "blocked", "attention_required"].includes(receipt.dispatch_state ?? ""));
  }

  function receiptHasCommittedArtifact(receipt: SceneGenerationReceipt): boolean {
    const artifactId = receipt.artifact_id;
    if (typeof artifactId !== "string" || artifactId.length === 0) return false;
    const outputArtifactId = receipt.execution_provenance?.output?.artifact_id;
    return typeof outputArtifactId === "string" &&
      outputArtifactId.length > 0 &&
      outputArtifactId === artifactId;
  }

  function receiptMatches(
    marker: SceneGenerationMarker,
    receipt: SceneGenerationReceipt,
    stored: StoredSceneGeneration | null,
  ): boolean {
    if (stored === null) return false;
    try {
      const payload = JSON.parse(stored.body) as SceneGenerationPayload;
      if (
        typeof payload.scene_revision_id !== "string" ||
        typeof payload.preview_digest !== "string" ||
        !/^[0-9a-f]{64}$/.test(payload.preview_digest) ||
        (marker.preview_digest !== undefined && marker.preview_digest !== payload.preview_digest) ||
        (payload.prompt_override !== null && typeof payload.prompt_override !== "string") ||
        (payload.seed !== null && !(typeof payload.seed === "number" && Number.isSafeInteger(payload.seed))) ||
        typeof payload.width !== "number" || !Number.isInteger(payload.width) || payload.width <= 0 ||
        typeof payload.height !== "number" || !Number.isInteger(payload.height) || payload.height <= 0
      ) return false;
      if (!generationReceiptIdentityMatches(marker, receipt, payload.preview_digest)) return false;
      return (
        payload.scene_revision_id === receipt.scene_revision_id &&
        payload.preview_digest === receipt.preview_digest &&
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

  function hasUnresolvedSubmission(marker: SceneGenerationMarker): boolean {
    return marker.durable_admission === true || marker.admission_uncertain !== false;
  }

  function blockAfterAbsentReceipt(
    marker: SceneGenerationMarker,
    setError: Dispatch<SetStateAction<string>>,
  ): void {
    setRecoveryState("ambiguous");
    setError(marker.durable_admission === true
      ? "Admission was confirmed, but no current receipt is visible. Keep the marker and check again."
      : "The request may have reached the server, but no current receipt is visible. Keep the marker and check again.");
  }

  function applyConfirmedAbsence(
    marker: SceneGenerationMarker,
    setError: Dispatch<SetStateAction<string>>,
  ): void {
    if (marker.durable_admission === true) {
      blockAfterAbsentReceipt(marker, setError);
      return;
    }
    if (marker.admission_rejection_status === 422) {
      clearSceneGenerationOperation(marker);
      setOperationMarker(null);
      setRecoveryState(null);
      setError("The generation request was rejected before admission.");
      return;
    }
    if (marker.admission_rejection_code === "scene_prompt_review_stale" ||
        marker.admission_rejection_code === "scene_preview_stale") {
      setRecoveryState("conflict");
      setError(marker.admission_rejection_code === "scene_prompt_review_stale"
        ? "Scene prompt review is stale. Review the current prompt before submitting again."
        : "Scene preview is stale. Review the current preview before submitting again.");
      return;
    }
    if (readSceneGenerationPayload(marker) !== null) {
      setError("");
      setRecoveryState("replay");
      return;
    }
    if (hasUnresolvedSubmission(marker)) {
      blockAfterAbsentReceipt(marker, setError);
      return;
    }
    setError("");
    setRecoveryState("missing");
  }

  async function acceptReceipt(
    marker: SceneGenerationMarker,
    receipt: SceneGenerationReceipt,
    stored: StoredSceneGeneration | null,
    options: {
      explicitlyReconciled?: boolean;
      restoreInputsOnTerminal?: boolean;
      observedHistoryEpoch?: number;
    } = {},
  ): Promise<boolean> {
    // True means the existing poll should continue checking this operation.
    staleAbsentRecoveryRef.current = null;
    const callbacks = callbacksRef.current;
    if (
      options.observedHistoryEpoch !== undefined &&
      !isCurrentHistoryEpoch(options.observedHistoryEpoch)
    ) return true;
    const isCurrent = isCurrentScene(marker);
    if (
      stored === null &&
      !marker.durable_admission &&
      !options.explicitlyReconciled &&
      generationReceiptIdentityMatches(marker, receipt)
    ) {
      setOperationMarker(marker);
      setRecoveryState("unverified");
      if (callbacks.projectId === marker.project_id) {
        callbacks.setError("The server confirms this generation operation, but its exact submitted contents are unavailable. Reconcile it before continuing.");
      }
      return false;
    }
    const matchesOriginalRequest = stored === null
      ? generationReceiptIdentityMatches(marker, receipt)
      : receiptMatches(marker, receipt, stored);
    if (!matchesOriginalRequest) {
      setOperationMarker(marker);
      setRecoveryState("conflict");
      if (callbacks.projectId === marker.project_id) {
        callbacks.setError("The saved operation key has a receipt for different request content. Reconcile it before continuing.");
      }
      return false;
    }
    const admittedMarker = markSceneGenerationAdmitted(marker, receipt);
    if (
      admittedMarker.durable_admission !== true ||
      admittedMarker.request_id !== receipt.request_id ||
      admittedMarker.job_id !== receipt.job_id ||
      admittedMarker.request_digest !== receipt.request_digest
    ) {
      // A matching durable receipt proves admission, so its exact payload must not remain replayable.
      const confirmedMarker: SceneGenerationMarker = {
        ...marker,
        durable_admission: true,
        admission_uncertain: false,
        request_id: receipt.request_id,
        job_id: receipt.job_id,
        request_digest: receipt.request_digest,
        preview_digest: marker.preview_digest ?? receipt.preview_digest,
      };
      const payloadCleared = clearSceneGenerationPayload(marker);
      if (!payloadCleared) clearSceneGenerationOperationMarker(confirmedMarker);
      setOperationMarker(confirmedMarker);
      setRecoveryState("attention_required");
      if (callbacks.projectId === marker.project_id) {
        callbacks.setError(payloadCleared
          ? "The receipt is valid, but its identity could not be saved in the recovery marker. Keep the operation marker and resolve browser storage before continuing."
          : "The server accepted this generation, but browser storage could not save or clear its recovery data. Check generation history before retrying.");
      }
      return false;
    }
    if (
      receiptExecutionStatus(receipt) === "succeeded" &&
      !receiptHasCommittedArtifact(receipt)
    ) {
      setOperationMarker(admittedMarker);
      setRecoveryState("attention_required");
      if (callbacks.projectId === marker.project_id) {
        callbacks.setError(
          "The server reported success without a consistent committed artifact. Keep the recovery marker and check the receipt again.",
        );
      }
      return false;
    }
    clearSceneGenerationPayload(admittedMarker);
    if (receiptIsTerminal(receipt)) {
      const historyAccepted = callbacks.projectId === marker.project_id &&
        (options.restoreInputsOnTerminal
          ? callbacks.onGenerationAccepted(receipt)
          : callbacks.onGenerationReconciled(receipt));
      if (!historyAccepted) {
        if (callbacks.projectId !== marker.project_id) return false;
        setOperationMarker(admittedMarker);
        setRecoveryState("polling");
        return true;
      }
      clearSceneGenerationOperation(admittedMarker);
      setOperationMarker(null);
      setRecoveryState(null);
      if (isCurrent) {
        callbacks.setMessage(
          `Generation finished with status “${receiptExecutionStatus(receipt)}”.`,
        );
      }
      return false;
    }
    setOperationMarker(admittedMarker);
    if (receiptAwaitsCancellationSettlement(receipt)) {
      setRecoveryState("polling");
      if (
        callbacks.projectId === marker.project_id &&
        callbacks.onGenerationAccepted(receipt)
      ) {
        callbacks.setMessage(
          `Generation: ${generationStatus(receipt)}; waiting for settlement.`,
        );
      }
      return true;
    }
    if (receiptNeedsOperatorAction(receipt)) {
      const status = receiptExecutionStatus(receipt);
      const nextState = status === "ambiguous"
        ? "ambiguous"
        : receipt.dispatch_state === "blocked"
          ? "blocked"
          : "attention_required";
      if (callbacks.projectId === marker.project_id) {
        if (!callbacks.onGenerationAccepted(receipt)) {
          setRecoveryState("polling");
          return true;
        }
        callbacks.setError(
          receipt.actionable_reason ??
            receipt.dispatch_reason ??
            "Operator attention is required before this generation can continue.",
        );
        setRecoveryState(nextState);
        return false;
      }
      setRecoveryState(nextState);
      return true;
    }
    setRecoveryState("polling");
    if (!isCurrent) return true;
    if (callbacks.onGenerationAccepted(receipt)) {
      callbacks.setMessage(
        `Generation was durably admitted: ${generationStatus(receipt)}.`,
      );
    }
    return true;
  }

  async function submitStored(
    marker: SceneGenerationMarker,
    body: string,
  ): Promise<void> {
    staleAbsentRecoveryRef.current = null;
    const { projectId, csrfToken, setError, setMessage } = callbacksRef.current;
    const wasKnownPreAdmission = marker.durable_admission !== true &&
      marker.admission_uncertain === false;
    marker = { ...marker, admission_uncertain: true };
    writeSceneGenerationOperation(marker, body);
    const submissionHistoryEpoch = callbacksRef.current.getGenerationHistoryEpoch();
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
      if (!isCurrentHistoryEpoch(submissionHistoryEpoch)) {
        const submittedPayload: StoredSceneGeneration = { ...marker, body };
        if (receiptMatches(marker, receipt, submittedPayload)) {
          const admittedMarker = markSceneGenerationAdmitted(marker, receipt);
          const admissionWasPersisted =
            admittedMarker.durable_admission === true &&
            admittedMarker.request_id === receipt.request_id &&
            admittedMarker.job_id === receipt.job_id &&
            admittedMarker.request_digest === receipt.request_digest;
          const confirmedMarker = admissionWasPersisted ? admittedMarker : {
            ...marker,
            durable_admission: true,
            admission_uncertain: false,
            admission_rejection_status: undefined,
            admission_rejection_code: undefined,
            request_id: receipt.request_id,
            job_id: receipt.job_id,
            request_digest: receipt.request_digest,
            preview_digest: marker.preview_digest ?? receipt.preview_digest,
          };
          if (!admissionWasPersisted && !clearSceneGenerationPayload(confirmedMarker)) {
            clearSceneGenerationOperationMarker(confirmedMarker);
          }
          marker = confirmedMarker;
          setOperationMarker((current) =>
            current?.project_id === confirmedMarker.project_id &&
            current.operation_key === confirmedMarker.operation_key
              ? confirmedMarker
              : current,
          );
        }
        const reconciliationEpoch = callbacksRef.current.getGenerationHistoryEpoch();
        let currentReceipt: SceneGenerationReceipt | { status: "absent" };
        try {
          currentReceipt = await getSceneGenerationOperation(
            marker.project_id,
            marker.operation_key,
          );
        } catch (cause) {
          if (!isCurrentHistoryEpoch(reconciliationEpoch)) {
            resumeAfterStaleRead(marker);
            return;
          }
          if (pauseForAuthentication(cause)) return;
          setRecoveryState("check_failed");
          setError("The admission response is stale and its current receipt could not be checked.");
          return;
        }
        if (!isCurrentHistoryEpoch(reconciliationEpoch)) {
          resumeAfterStaleRead(marker);
          return;
        }
        if (!isDurableReceipt(currentReceipt)) {
          setRecoveryState("check_failed");
          setError("Admission was confirmed, but the current receipt is absent. Check the operation before continuing.");
          return;
        }
        await acceptReceipt(marker, currentReceipt, readSceneGenerationPayload(marker), {
          restoreInputsOnTerminal: true,
          observedHistoryEpoch: reconciliationEpoch,
        });
        return;
      }
      await acceptReceipt(marker, receipt, readSceneGenerationPayload(marker), {
        restoreInputsOnTerminal: true,
        observedHistoryEpoch: submissionHistoryEpoch,
      });
      return;
    } catch (cause) {
      const definitiveRejection = cause instanceof SceneApiError &&
        (cause.status === 409 || cause.status === 422);
      let rejectionSaved = true;
      if (definitiveRejection && wasKnownPreAdmission) {
        const rejectedMarker: SceneGenerationMarker = {
          ...marker,
          admission_uncertain: false,
        };
        if (cause.status === 422) {
          rejectedMarker.admission_rejection_status = 422;
          delete rejectedMarker.admission_rejection_code;
        } else {
          delete rejectedMarker.admission_rejection_status;
          const stalePreviewCode = cause instanceof SceneApiError &&
            (cause.code === "scene_prompt_review_stale" || cause.code === "scene_preview_stale")
            ? cause.code
            : undefined;
          if (stalePreviewCode) rejectedMarker.admission_rejection_code = stalePreviewCode;
          else delete rejectedMarker.admission_rejection_code;
        }
        try {
          writeSceneGenerationOperation(rejectedMarker, body);
          marker = rejectedMarker;
          setOperationMarker(rejectedMarker);
        } catch {
          rejectionSaved = false;
          setRecoveryState("attention_required");
          setError("The request was rejected, but its status could not be saved. Keep the marker and resolve browser storage before continuing.");
        }
      }
      let observedHistoryEpoch = callbacksRef.current.getGenerationHistoryEpoch();
      let receipt: SceneGenerationReceipt | { status: "absent" };
      try {
        receipt = await getSceneGenerationOperation(marker.project_id, marker.operation_key);
      } catch (cause) {
        if (!isCurrentHistoryEpoch(observedHistoryEpoch)) {
          resumeAfterStaleRead(marker);
          return;
        }
        if (pauseForAuthentication(cause)) return;
        if (!rejectionSaved) return;
        setRecoveryState("check_failed");
        setError(definitiveRejection
          ? "The request was rejected, but its current receipt could not be checked."
          : "Submission outcome is unknown. Check the server receipt before replaying.");
        return;
      }
      if (!isCurrentHistoryEpoch(observedHistoryEpoch)) {
        if (!definitiveRejection) {
          resumeAfterStaleRead(marker);
          return;
        }
        observedHistoryEpoch = callbacksRef.current.getGenerationHistoryEpoch();
        try {
          receipt = await getSceneGenerationOperation(marker.project_id, marker.operation_key);
        } catch (cause) {
          if (!isCurrentHistoryEpoch(observedHistoryEpoch)) {
            setRecoveryState("check_failed");
            setError("The rejected submission changed while its receipt was being checked. Check it before continuing.");
            return;
          }
          if (pauseForAuthentication(cause)) return;
          if (!rejectionSaved) return;
          setRecoveryState("check_failed");
          setError("The request was rejected, but its current receipt could not be checked.");
          return;
        }
        if (!isCurrentHistoryEpoch(observedHistoryEpoch)) {
          setRecoveryState("check_failed");
          setError("The rejected submission changed while its receipt was being checked. Check it before continuing.");
          return;
        }
      }
      if (isDurableReceipt(receipt)) {
        await acceptReceipt(marker, receipt, readSceneGenerationPayload(marker), {
          restoreInputsOnTerminal: true,
          observedHistoryEpoch,
        });
        return;
      }
      if (cause instanceof SceneApiError && cause.status === 409) {
        if (!wasKnownPreAdmission) {
          applyConfirmedAbsence(marker, setError);
          return;
        }
        if (!rejectionSaved) return;
        applyConfirmedAbsence(marker, setError);
        return;
      }
      if (cause instanceof SceneApiError && cause.status === 422 && wasKnownPreAdmission) {
        if (!rejectionSaved) return;
        clearSceneGenerationOperation(marker);
        setOperationMarker(null);
        setRecoveryState(null);
        setError("The generation request was rejected before admission.");
        return;
      }
      applyConfirmedAbsence(marker, setError);
    }
  }

  function prepareGeneration(
    revision: SceneRevision,
    continuation: SceneSaveContinuation,
    payload: SceneGenerationPayload,
    createdAt: string,
  ): void {
    const marker: SceneGenerationMarker = {
      project_id: callbacksRef.current.projectId,
      scene_id: revision.scene_id,
      scene_revision_id: revision.revision_id,
      operation_key: continuation.operation_key,
      created_at: createdAt,
      admission_uncertain: false,
      preview_digest: payload.preview_digest,
    };
    const body = JSON.stringify(payload);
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
      admission_uncertain: false,
      preview_digest: payload.preview_digest,
    };
    const body = JSON.stringify(payload);
    writeSceneGenerationOperation(marker, body);
    setOperationMarker(marker);
    setRecoveryState("checking");
    return submitStored(marker, body);
  }

  async function inspectOperation(
    marker: SceneGenerationMarker,
    absentState?: "replay" | "missing",
  ): Promise<void> {
    staleAbsentRecoveryRef.current = null;
    const { setError } = callbacksRef.current;
    setRecoveryState("checking");
    setError("");
    const observedHistoryEpoch = callbacksRef.current.getGenerationHistoryEpoch();
    let receipt: SceneGenerationReceipt | { status: "absent" };
    try {
      receipt = await getSceneGenerationOperation(marker.project_id, marker.operation_key);
    } catch (cause) {
      if (!isCurrentHistoryEpoch(observedHistoryEpoch)) {
        resumeAfterStaleRead(marker, absentState);
        return;
      }
      throw cause;
    }
    if (!isCurrentHistoryEpoch(observedHistoryEpoch)) {
      resumeAfterStaleRead(marker, absentState);
      return;
    }
    if (isDurableReceipt(receipt)) {
      await acceptReceipt(marker, receipt, readSceneGenerationPayload(marker), {
        observedHistoryEpoch,
      });
      return;
    }
    applyConfirmedAbsence(marker, setError);
  }

  async function restoreOperations(isActive: () => boolean): Promise<RecoverySnapshot> {
    const { projectId, setError } = callbacksRef.current;
    const marker = readSceneGenerationMarker(projectId);
    setOperationMarker(marker);
    setRecoveryState(marker ? "checking" : null);
    if (marker) {
      const observedHistoryEpoch = callbacksRef.current.getGenerationHistoryEpoch();
      try {
        const receipt = await getSceneGenerationOperation(projectId, marker.operation_key);
        if (!isActive()) return { recoverySceneId: marker.scene_id };
        if (!isCurrentHistoryEpoch(observedHistoryEpoch)) {
          resumeAfterStaleRead(marker);
          return { recoverySceneId: marker.scene_id };
        }
        if (isDurableReceipt(receipt)) {
          await acceptReceipt(marker, receipt, readSceneGenerationPayload(marker), {
            observedHistoryEpoch,
          });
        } else {
          applyConfirmedAbsence(marker, setError);
        }
      } catch (cause) {
        if (!isActive()) return { recoverySceneId: marker.scene_id };
        if (!isCurrentHistoryEpoch(observedHistoryEpoch)) {
          resumeAfterStaleRead(marker);
          return { recoverySceneId: marker.scene_id };
        }
        if (pauseForAuthentication(cause)) {
          return { recoverySceneId: marker.scene_id };
        }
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
    const absentState = recoveryState === "replay" || recoveryState === "missing"
      ? recoveryState
      : undefined;
    try {
      await inspectOperation(operationMarker, absentState);
    } catch (cause) {
      if (pauseForAuthentication(cause)) return;
      setRecoveryState("check_failed");
      callbacksRef.current.setError(cause instanceof Error ? cause.message : "Could not check the server receipt.");
    }
  }

  async function reconcileMissingPayload(): Promise<void> {
    if (!operationMarker || recoveryState !== "missing") return;
    const { setError, setMessage } = callbacksRef.current;
    setError("");
    const observedHistoryEpoch = callbacksRef.current.getGenerationHistoryEpoch();
    try {
      const receipt = await getSceneGenerationOperation(
        operationMarker.project_id,
        operationMarker.operation_key,
      );
      if (!isCurrentHistoryEpoch(observedHistoryEpoch)) {
        return;
      }
      if (isDurableReceipt(receipt)) {
        await acceptReceipt(operationMarker, receipt, null, { observedHistoryEpoch });
        return;
      }
      if (operationMarker.admission_rejection_status === 422) {
        applyConfirmedAbsence(operationMarker, setError);
        return;
      }
      if (hasUnresolvedSubmission(operationMarker)) {
        blockAfterAbsentReceipt(operationMarker, setError);
        return;
      }
      clearSceneGenerationOperation(operationMarker);
      setOperationMarker(null);
      setRecoveryState(null);
      setMessage("The server confirms no receipt exists. The unavailable payload was not replayed; reconciliation is complete.");
    } catch (cause) {
      if (!isCurrentHistoryEpoch(observedHistoryEpoch)) {
        return;
      }
      if (pauseForAuthentication(cause)) return;
      setRecoveryState("check_failed");
      setError(cause instanceof Error ? cause.message : "Could not reconcile the missing request payload.");
    }
  }

  async function reconcileUnverifiedGeneration(): Promise<void> {
    if (!operationMarker || recoveryState !== "unverified") return;
    const { setError, setMessage } = callbacksRef.current;
    setError("");
    const observedHistoryEpoch = callbacksRef.current.getGenerationHistoryEpoch();
    try {
      const receipt = await getSceneGenerationOperation(
        operationMarker.project_id,
        operationMarker.operation_key,
      );
      if (!isCurrentHistoryEpoch(observedHistoryEpoch)) {
        resumeAfterStaleRead(operationMarker);
        return;
      }
      if (!isDurableReceipt(receipt) || !generationReceiptIdentityMatches(operationMarker, receipt)) {
        setRecoveryState("conflict");
        setError("The operation receipt no longer matches this marker. Keep it for manual reconciliation.");
        return;
      }
      await acceptReceipt(operationMarker, receipt, null, {
        explicitlyReconciled: true,
        observedHistoryEpoch,
      });
      setMessage(
        "The receipt identity is confirmed. Its original request contents remain unverified; generation status tracking has resumed.",
      );
    } catch (cause) {
      if (!isCurrentHistoryEpoch(observedHistoryEpoch)) {
        resumeAfterStaleRead(operationMarker);
        return;
      }
      if (pauseForAuthentication(cause)) return;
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

  useEffect(() => {
    if (
      recoveryState === "auth_expired" &&
      expiredCsrfTokenRef.current !== null &&
      callbacks.csrfToken &&
      callbacks.csrfToken !== expiredCsrfTokenRef.current
    ) {
      expiredCsrfTokenRef.current = null;
      setRecoveryState("polling");
    }
  }, [callbacks.csrfToken, recoveryState]);

  useEffect(() => {
    const marker = operationMarker;
    const previousContext = activeSceneContextRef.current;
    const contextChanged =
      previousContext.projectId !== callbacks.projectId ||
      previousContext.sceneId !== callbacks.activeSceneId;
    activeSceneContextRef.current = {
      projectId: callbacks.projectId,
      sceneId: callbacks.activeSceneId,
    };
    if (
      marker === null ||
      !contextChanged ||
      recoveryState !== "checking" ||
      callbacks.projectId !== marker.project_id ||
      callbacks.activeSceneId !== marker.scene_id
    ) return;
    const currentMarker: SceneGenerationMarker = marker;

    let active = true;
    async function checkCurrentOperation(): Promise<void> {
      const observedHistoryEpoch = callbacksRef.current.getGenerationHistoryEpoch();
      try {
        const receipt = await getSceneGenerationOperation(
          currentMarker.project_id,
          currentMarker.operation_key,
        );
        if (!active || !isCurrentScene(currentMarker)) return;
        if (!isCurrentHistoryEpoch(observedHistoryEpoch)) {
          resumeAfterStaleRead(currentMarker);
          return;
        }
        if (isDurableReceipt(receipt)) {
          await acceptReceipt(currentMarker, receipt, readSceneGenerationPayload(currentMarker), {
            observedHistoryEpoch,
          });
        } else {
          applyConfirmedAbsence(currentMarker, callbacksRef.current.setError);
        }
      } catch (cause) {
        if (!active || !isCurrentScene(currentMarker)) return;
        if (!isCurrentHistoryEpoch(observedHistoryEpoch)) {
          resumeAfterStaleRead(currentMarker);
          return;
        }
        if (pauseForAuthentication(cause)) return;
        setRecoveryState("check_failed");
        callbacksRef.current.setError(
          cause instanceof Error ? cause.message : "Could not check the generation receipt.",
        );
      }
    }

    void checkCurrentOperation();
    return () => {
      active = false;
    };
  }, [
    callbacks.activeSceneId,
    callbacks.projectId,
    operationMarker?.operation_key,
    operationMarker?.project_id,
    operationMarker?.scene_id,
    recoveryState,
  ]);

  // Restart polling when admission changes the marker's receipt recovery path.
  useEffect(() => {
    const marker = operationMarker;
    if (marker === null) return;
    const currentMarker: SceneGenerationMarker = marker;
    if (
      recoveryState !== "polling" ||
      callbacks.projectId !== currentMarker.project_id ||
      callbacks.activeSceneId !== currentMarker.scene_id
    ) return;

    let active = true;
    let timer: ReturnType<typeof setTimeout> | undefined;
    const controller = new AbortController();
    let lastObservedStatus = "";
    let admissionAccepted = currentMarker.durable_admission === true;
    const isCurrent = () =>
      active &&
      callbacksRef.current.projectId === currentMarker.project_id &&
      callbacksRef.current.activeSceneId === currentMarker.scene_id;

    async function poll(): Promise<void> {
      while (isCurrent()) {
        const observedHistoryEpoch = callbacksRef.current.getGenerationHistoryEpoch();
        try {
          const receipt = await getSceneGenerationOperation(
            currentMarker.project_id,
            currentMarker.operation_key,
            controller.signal,
          );
          if (!isCurrent()) return;
          const responseIsCurrent = isCurrentHistoryEpoch(observedHistoryEpoch);
          if (responseIsCurrent && isDurableReceipt(receipt)) {
            staleAbsentRecoveryRef.current = null;
            const executionStatus = receiptExecutionStatus(receipt);
            const stored = readSceneGenerationPayload(currentMarker);
            if (
              !generationReceiptIdentityMatches(currentMarker, receipt) ||
              (stored !== null && !receiptMatches(currentMarker, receipt, stored))
            ) {
              await acceptReceipt(currentMarker, receipt, stored, { observedHistoryEpoch });
              return;
            }
            if (!admissionAccepted) {
              const keepPolling = await acceptReceipt(currentMarker, receipt, stored, {
                observedHistoryEpoch,
              });
              if (!keepPolling) return;
              admissionAccepted = true;
              lastObservedStatus = executionStatus;
            }
            if (!receiptAwaitsCancellationSettlement(receipt) && receiptNeedsOperatorAction(receipt)) {
              const keepPolling = await acceptReceipt(currentMarker, receipt, stored, {
                observedHistoryEpoch,
              });
              if (!keepPolling) return;
            }
            if (receiptIsTerminal(receipt)) {
              const keepPolling = await acceptReceipt(currentMarker, receipt, stored, {
                observedHistoryEpoch,
              });
              if (!keepPolling) return;
            }
            if (executionStatus !== lastObservedStatus) {
              if (callbacksRef.current.onGenerationAccepted(receipt)) {
                lastObservedStatus = executionStatus;
                callbacksRef.current.setMessage(
                  `Generation: ${generationStatus(receipt)}; waiting for a terminal result.`,
                );
              }
            }
          } else if (
            responseIsCurrent &&
            receipt.status === "absent" &&
            !("durable_admission" in receipt)
          ) {
            const absentRecovery = staleAbsentRecoveryRef.current;
            if (absentRecovery !== null) {
              staleAbsentRecoveryRef.current = null;
              if (
                absentRecovery.projectId === currentMarker.project_id &&
                absentRecovery.sceneId === currentMarker.scene_id &&
                absentRecovery.sceneRevisionId === currentMarker.scene_revision_id &&
                absentRecovery.operationKey === currentMarker.operation_key
              ) {
                applyConfirmedAbsence(currentMarker, callbacksRef.current.setError);
                return;
              }
            }
          }
        } catch (cause) {
          if (!isCurrent() || controller.signal.aborted) return;
          if (isCurrentHistoryEpoch(observedHistoryEpoch) && pauseForAuthentication(cause)) return;
        }

        await new Promise<void>((resolve) => {
          timer = setTimeout(resolve, GENERATION_POLL_INTERVAL_MS);
        });
        timer = undefined;
      }
    }

    void poll();
    return () => {
      active = false;
      controller.abort();
      if (timer !== undefined) clearTimeout(timer);
    };
  }, [
    callbacks.activeSceneId,
    callbacks.projectId,
    operationMarker?.durable_admission,
    operationMarker?.operation_key,
    operationMarker?.project_id,
    operationMarker?.scene_id,
    recoveryState,
  ]);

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
