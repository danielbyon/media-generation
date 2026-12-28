type ListenerTarget = Pick<EventTarget, "addEventListener" | "removeEventListener">;

/** Start one session check for each effect setup and invalidate it on cleanup. */
export function startSessionLifecycle(
  refreshSession: () => void,
  invalidateSessionCheck: () => void,
  rearmExpiryTimer: () => void,
  clearExpiryTimer: () => void,
  windowTarget: ListenerTarget,
  documentTarget: ListenerTarget,
  isVisible: () => boolean,
): () => void {
  rearmExpiryTimer();
  refreshSession();
  const recheck = () => {
    if (isVisible()) refreshSession();
  };
  windowTarget.addEventListener("pageshow", recheck);
  documentTarget.addEventListener("visibilitychange", recheck);
  return () => {
    invalidateSessionCheck();
    clearExpiryTimer();
    windowTarget.removeEventListener("pageshow", recheck);
    documentTarget.removeEventListener("visibilitychange", recheck);
  };
}
