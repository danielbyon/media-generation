import { useEffect, useId, useRef, useState } from "react";
import { controlGenerationJob, generationStatus } from "./sceneApi";
import type { SceneGenerationReceipt } from "./sceneApi";

type Props = {
  projectId: string;
  csrfToken: string;
  receipt: SceneGenerationReceipt;
  onUpdated: (receipt: SceneGenerationReceipt) => void;
  onRefresh: () => void;
  showStatus?: boolean;
};

type ReceiptControlError = { identity: string; message: string };

/** Tie a control error to the job attempt and execution state that produced it. */
function receiptControlIdentity(projectId: string, receipt: SceneGenerationReceipt): string {
  return JSON.stringify([
    projectId,
    receipt.job_id ?? null,
    receipt.attempt_id ?? null,
    receipt.execution_status ?? receipt.status,
  ]);
}

/** Accept control results only for the same project, job, attempt, and status; reread history when metadata alone changed. */
export function GenerationJobControls({ projectId, csrfToken, receipt, onUpdated, onRefresh, showStatus = true }: Props) {
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<ReceiptControlError | null>(null);
  const inFlight = useRef(false);
  const mounted = useRef(false);
  const latestProjectId = useRef(projectId);
  latestProjectId.current = projectId;
  const latestReceipt = useRef(receipt);
  latestReceipt.current = receipt;
  useEffect(() => {
    mounted.current = true;
    return () => { mounted.current = false; };
  }, []);
  const currentControlIdentity = receiptControlIdentity(projectId, receipt);
  const receiptState = (value: SceneGenerationReceipt) => JSON.stringify(value);
  const job = receipt.job_id ?? "pending";
  const reasonId = useId();
  const priority = receipt.priority === "elevated" ? "normal" : "elevated";
  const allowed = { cancel: receipt.can_cancel, retry: receipt.can_retry,
    priority: receipt.can_prioritize };

  async function act(action: "cancel" | "retry" | "priority") {
    if (inFlight.current || !allowed[action] || !receipt.job_id) return;
    inFlight.current = true;
    const actionReceipt = receipt;
    const actionProjectId = projectId;
    const actionIdentity = receiptControlIdentity(projectId, actionReceipt);
    setBusy(true);
    setError(null);
    try {
      const updated = await controlGenerationJob(projectId, csrfToken, actionReceipt, action,
        action === "priority" ? priority : undefined);
      if (!mounted.current || latestProjectId.current !== actionProjectId) return;
      const latest = latestReceipt.current;
      if (receiptState(latest) === receiptState(actionReceipt)) onUpdated(updated);
      else if (receiptControlIdentity(actionProjectId, latest) === actionIdentity) onRefresh();
    } catch (cause) {
      const latest = latestReceipt.current;
      if (receiptControlIdentity(projectId, latest) === actionIdentity) {
        setError({
          identity: actionIdentity,
          message: cause instanceof Error ? cause.message : "Could not update the job. Check its current state before trying again.",
        });
      }
    } finally {
      inFlight.current = false;
      setBusy(false);
    }
  }

  return <div className="generation-job-controls">
    {showStatus && <p data-testid={`job-status-${job}`}>{generationStatus(receipt)}</p>}
    {!receipt.receipt_unresolved && receipt.priority !== undefined &&
      receipt.attempt_count !== undefined && receipt.max_attempts !== undefined &&
      <p>Priority: {receipt.priority} · Attempts: {receipt.attempt_count}/{receipt.max_attempts}</p>}
    {receipt.cancellation_state && <p>Cancellation: {receipt.cancellation_state} · {receipt.settled === true ? "Settled" : "Not settled"}</p>}
    {receipt.failure && <p className="notice error">{receipt.failure}</p>}
    {receipt.failure_class && <p>Failure category: {receipt.failure_class}</p>}
    <div className="scene-actions">
      <button type="button" data-testid={`job-cancel-${job}`} aria-label={`Cancel job ${job}`}
        aria-describedby={reasonId} aria-disabled={busy || !allowed.cancel}
        onClick={() => { void act("cancel"); }}>Cancel</button>
      <button type="button" data-testid={`job-retry-${job}`} aria-label={`Retry job ${job}`}
        aria-describedby={reasonId} aria-disabled={busy || !allowed.retry}
        onClick={() => { void act("retry"); }}>Retry</button>
      <button type="button" data-testid={`job-priority-${job}`} aria-label={`Set ${priority} priority for job ${job}`}
        aria-describedby={reasonId} aria-disabled={busy || !allowed.priority}
        onClick={() => { void act("priority"); }}>Set {priority} priority</button>
    </div>
    <p id={reasonId} data-testid={`job-control-reason-${job}`} className="muted">
      {receipt.control_reason}
      {!allowed.cancel && " Cancellation is unavailable for this job in its current state or adapter."}
      {!allowed.retry && !receipt.control_reason && " Retry requires a safely settled eligible failure and a remaining attempt."}
      {!allowed.priority && " Priority can change only while eligible work is queued."}
      {allowed.priority && " Elevated jobs run before normal eligible generations, without interrupting active work or changing inference scheduling."}
    </p>
    {error?.identity === currentControlIdentity &&
      <p role="alert" className="notice error">{error.message}</p>}
  </div>;
}
