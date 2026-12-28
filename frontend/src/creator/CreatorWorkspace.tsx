import { useCallback, useEffect, useRef, useState } from "react";
import type { FormEvent } from "react";
import { apiFetch, responseError } from "../webApi";
import type { Project, SessionResponse } from "../webApi";
import { startSessionLifecycle } from "./sessionLifecycle";
import "./creator.css";

type ViewState = "loading" | "signed-out" | "projects" | "error";
type ColorMode = "dark" | "light";

const selectionKey = "media-generation.selected-project-id";
const colorModeKey = "media-generation.creator.color-mode";

function readSelection(): string {
  try {
    return window.sessionStorage.getItem(selectionKey) ?? "";
  } catch {
    return "";
  }
}

function initialColorMode(): ColorMode {
  try {
    return window.localStorage.getItem(colorModeKey) === "light" ? "light" : "dark";
  } catch {
    return "dark";
  }
}

function parseExpiry(value: string | undefined): number | null {
  if (!value) return null;
  const deadline = Date.parse(value);
  return Number.isFinite(deadline) ? deadline : null;
}

/** Shows the signed-in owner's Projects without mounting Studio's editor. */
function CreatorWorkspace() {
  const [view, setView] = useState<ViewState>("loading");
  const [isAuthenticated, setIsAuthenticated] = useState(false);
  const [logoutPending, setLogoutPending] = useState(false);
  const [logoutOutcomeUnknown, setLogoutOutcomeUnknown] = useState(false);
  const [logoutRecoveryBusy, setLogoutRecoveryBusy] = useState(false);
  const [projects, setProjects] = useState<Project[]>([]);
  const [activeProjectId, setActiveProjectId] = useState("");
  const [csrfToken, setCsrfToken] = useState("");
  const [password, setPassword] = useState("");
  const [error, setError] = useState("");
  const [busy, setBusy] = useState(false);
  const [mode, setMode] = useState<ColorMode>(initialColorMode);
  const [storageNotice, setStorageNotice] = useState(false);
  const requestGeneration = useRef(0);
  const activeProjectIdRef = useRef("");
  const expiryTimer = useRef<number | undefined>(undefined);
  const sessionCheckTimer = useRef<number | undefined>(undefined);
  const sessionCheckController = useRef<AbortController | null>(null);
  const knownExpiry = useRef<number | null>(null);
  const csrfTokenRef = useRef("");
  const logoutCsrfToken = useRef("");
  const logoutPendingRef = useRef(false);
  const logoutRecoveryRef = useRef(false);

  const clearPrivateState = useCallback(() => {
    requestGeneration.current += 1;
    window.clearTimeout(expiryTimer.current);
    knownExpiry.current = null;
    csrfTokenRef.current = "";
    setProjects([]);
    setActiveProjectId("");
    activeProjectIdRef.current = "";
    setCsrfToken("");
    setIsAuthenticated(false);
  }, []);

  const hideProjectList = useCallback(() => {
    requestGeneration.current += 1;
    setProjects([]);
    setActiveProjectId("");
    activeProjectIdRef.current = "";
  }, []);

  const scheduleExpiry = useCallback((deadline: number) => {
    window.clearTimeout(expiryTimer.current);
    knownExpiry.current = deadline;
    expiryTimer.current = window.setTimeout(() => {
      clearPrivateState();
      if (logoutPendingRef.current) {
        setError("Your session expired while sign out was still pending. Check its status before continuing.");
        setView("error");
      } else {
        setError("Your session expired. Sign in to view Projects again.");
        setView("signed-out");
      }
    }, Math.max(0, deadline - Date.now()));
  }, [clearPrivateState]);

  const refreshSession = useCallback(async (allowPendingLogout = false) => {
    if (logoutPendingRef.current && !allowPendingLogout) return;
    sessionCheckController.current?.abort();
    window.clearTimeout(sessionCheckTimer.current);
    const retainedDeadline = knownExpiry.current;
    if (retainedDeadline !== null) {
      if (retainedDeadline <= Date.now()) {
        clearPrivateState();
        setError("Your session expired. Sign in to view Projects again.");
        setView("signed-out");
        return;
      }
    }
    const controller = new AbortController();
    sessionCheckController.current = controller;
    const checkTimeout = window.setTimeout(() => controller.abort(), 10_000);
    sessionCheckTimer.current = checkTimeout;
    hideProjectList();
    const generation = ++requestGeneration.current;
    setError("");
    setView("loading");
    try {
      const response = await apiFetch("/api/auth/session", { signal: controller.signal });
      if (generation !== requestGeneration.current) return;
      if (!response.ok) throw await responseError(response);
      const session = (await response.json()) as SessionResponse;
      if (generation !== requestGeneration.current) return;
      if (!session.authenticated) {
        clearPrivateState();
        setView("signed-out");
        return;
      }

      const receivedDeadline = parseExpiry(session.expires_at);
      if (session.expires_at !== undefined && receivedDeadline === null) {
        const retainedDeadline = knownExpiry.current;
        const canRetainSession = retainedDeadline !== null && retainedDeadline > Date.now() && Boolean(csrfTokenRef.current);
        if (canRetainSession) {
          setIsAuthenticated(true);
          setError("The session expiry could not be checked. Retry before viewing Projects.");
          setView("error");
        } else {
          clearPrivateState();
          setError("The session expiry could not be checked. Retry to sign in again.");
          setView("error");
        }
        return;
      }
      if (receivedDeadline !== null && receivedDeadline <= Date.now()) {
        clearPrivateState();
        setView("signed-out");
        setError("Your session expired. Sign in to view Projects again.");
        return;
      }
      const retainedDeadline = knownExpiry.current;
      const deadline = receivedDeadline ?? (
        retainedDeadline !== null && retainedDeadline > Date.now() ? retainedDeadline : null
      );
      const token = session.csrf_token ?? csrfTokenRef.current;
      if (deadline === null || !token) {
        if (retainedDeadline === null || retainedDeadline <= Date.now() || !csrfTokenRef.current) {
          clearPrivateState();
        }
        setError("The session expiry could not be checked. Retry to sign in again.");
        setView("error");
        return;
      }
      setIsAuthenticated(true);
      csrfTokenRef.current = token;
      setCsrfToken(token);
      if (receivedDeadline !== null) scheduleExpiry(deadline);

      const listResponse = await apiFetch("/api/projects", { signal: controller.signal });
      if (generation !== requestGeneration.current) return;
      if (listResponse.status === 401) {
        clearPrivateState();
        setView("signed-out");
        setError("Your session expired. Sign in to view Projects again.");
        return;
      }
      if (!listResponse.ok) throw await responseError(listResponse);
      const nextProjects = (await listResponse.json()) as Project[];
      if (generation !== requestGeneration.current) return;
      const stored = readSelection();
      const currentActive = activeProjectIdRef.current;
      const nextActive = nextProjects.some((project) => project.project_id === currentActive)
        ? currentActive
        : nextProjects.some((project) => project.project_id === stored)
          ? stored
          : (nextProjects[0]?.project_id ?? "");
      setProjects(nextProjects);
      setActiveProjectId(nextActive);
      activeProjectIdRef.current = nextActive;
      setView("projects");
    } catch (cause) {
      if (generation === requestGeneration.current) {
        const deadline = knownExpiry.current;
        if (deadline !== null && deadline > Date.now() && csrfTokenRef.current) {
          hideProjectList();
          setIsAuthenticated(true);
        } else {
          clearPrivateState();
        }
        setError(controller.signal.aborted
          ? "The session check timed out. Retry to continue."
          : cause instanceof Error ? cause.message : "Could not load Projects");
        setView("error");
      }
    } finally {
      window.clearTimeout(checkTimeout);
      if (sessionCheckController.current === controller) {
        sessionCheckController.current = null;
        sessionCheckTimer.current = undefined;
      }
    }
  }, [clearPrivateState, hideProjectList, scheduleExpiry]);

  useEffect(() => {
    return startSessionLifecycle(
      () => { void refreshSession(); },
      () => {
        requestGeneration.current += 1;
        sessionCheckController.current?.abort();
        window.clearTimeout(sessionCheckTimer.current);
      },
      () => {
        const deadline = knownExpiry.current;
        if (deadline !== null && deadline > Date.now()) scheduleExpiry(deadline);
      },
      () => window.clearTimeout(expiryTimer.current),
      window,
      document,
      () => document.visibilityState === "visible",
    );
  }, [refreshSession, scheduleExpiry]);

  function changeColorMode() {
    const next: ColorMode = mode === "dark" ? "light" : "dark";
    setMode(next);
    try {
      window.localStorage.setItem(colorModeKey, next);
      setStorageNotice(false);
    } catch {
      setStorageNotice(true);
    }
  }

  async function signIn(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    if (logoutPendingRef.current) return;
    setBusy(true);
    setError("");
    try {
      const response = await apiFetch("/api/auth/login", {
        method: "POST",
        credentials: "same-origin",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ password }),
      });
      if (!response.ok) throw await responseError(response);
      setPassword("");
      await refreshSession();
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : "Sign in failed");
    } finally {
      setBusy(false);
    }
  }

  async function signOut() {
    if (logoutRecoveryRef.current) return;
    if (logoutPendingRef.current && !logoutOutcomeUnknown) return;
    logoutRecoveryRef.current = true;
    setLogoutRecoveryBusy(true);
    logoutPendingRef.current = true;
    setLogoutPending(true);
    setLogoutOutcomeUnknown(false);
    sessionCheckController.current?.abort();
    const token = logoutCsrfToken.current || csrfTokenRef.current || csrfToken;
    logoutCsrfToken.current = token;
    hideProjectList();
    setView("loading");
    setError("");
    const controller = new AbortController();
    const timeout = window.setTimeout(() => controller.abort(), 10_000);
    try {
      const response = await apiFetch("/api/auth/logout", {
        method: "POST",
        headers: { "X-CSRF-Token": token },
        signal: controller.signal,
      });
      if (response.ok || response.status === 401) {
        requestGeneration.current += 1;
        clearPrivateState();
        try {
          window.sessionStorage.removeItem(selectionKey);
        } catch {
          // Session data may be unavailable in restricted browser contexts.
        }
        logoutPendingRef.current = false;
        setLogoutPending(false);
        setLogoutOutcomeUnknown(false);
        logoutCsrfToken.current = "";
        setView("signed-out");
        return;
      }
      hideProjectList();
      setLogoutOutcomeUnknown(true);
      setError("Sign out could not be confirmed. Check its status or retry sign out.");
      setView("error");
    } catch {
      // Aborting the browser request cannot prove whether the server completed logout.
      hideProjectList();
      setLogoutOutcomeUnknown(true);
      setError("Sign out could not be confirmed. Check its status or retry sign out.");
      setView("error");
    } finally {
      window.clearTimeout(timeout);
      logoutRecoveryRef.current = false;
      setLogoutRecoveryBusy(false);
    }
  }

  async function checkLogoutStatus() {
    if (logoutRecoveryRef.current || !logoutPendingRef.current || !logoutOutcomeUnknown) return;
    logoutRecoveryRef.current = true;
    setLogoutRecoveryBusy(true);
    const controller = new AbortController();
    const timeout = window.setTimeout(() => controller.abort(), 10_000);
    try {
      const response = await apiFetch("/api/auth/session", { signal: controller.signal });
      if (!response.ok) throw await responseError(response);
      const session = (await response.json()) as SessionResponse;
      if (session.authenticated) {
        logoutCsrfToken.current = session.csrf_token ?? logoutCsrfToken.current;
        setError("The session is still active. Retry sign out to finish before viewing Projects.");
        return;
      }
      clearPrivateState();
      try {
        window.sessionStorage.removeItem(selectionKey);
      } catch {
        // Session data may be unavailable in restricted browser contexts.
      }
      logoutPendingRef.current = false;
      setLogoutPending(false);
      setLogoutOutcomeUnknown(false);
      logoutCsrfToken.current = "";
      setError("");
      setView("signed-out");
    } catch {
      setError("Sign-out status could not be checked. Retry the status check or retry sign out.");
    } finally {
      window.clearTimeout(timeout);
      logoutRecoveryRef.current = false;
      setLogoutRecoveryBusy(false);
    }
  }

  return (
    <main className="creator-workspace" data-mode={mode}>
      <header className="creator-header">
        <span className="creator-wordmark">MG <span>Creator</span></span>
        <div className="creator-actions">
          <button type="button" className="creator-button" onClick={changeColorMode}>
            Color mode: {mode}
          </button>
          {(isAuthenticated || logoutPending) && (
            <button type="button" className="creator-button" onClick={() => void signOut()} disabled={logoutPending}>
              {logoutPending ? "Signing out…" : "Sign out"}
            </button>
          )}
          {logoutPending ? (
            <span className="creator-button creator-link" aria-disabled="true">Back to Studio</span>
          ) : (
            <a className="creator-button creator-link" href="/">Back to Studio</a>
          )}
        </div>
      </header>

      <section className="creator-content" aria-labelledby="creator-title">
        <p className="creator-eyebrow">YOUR LIBRARY</p>
        <h1 id="creator-title">Projects</h1>
        {view === "loading" && <p role="status">Checking your session and Projects…</p>}
        {view === "error" && (
          <div className="creator-message" role="alert">
            <p>{error}</p>
            {logoutPending ? (
              logoutOutcomeUnknown && <>
                <button type="button" className="creator-button creator-primary" onClick={() => void checkLogoutStatus()} disabled={logoutRecoveryBusy}>
                  Check sign-out status
                </button>
                <button type="button" className="creator-button" onClick={() => void signOut()} disabled={logoutRecoveryBusy}>
                  Retry sign out
                </button>
              </>
            ) : (
              <button type="button" className="creator-button creator-primary" onClick={() => void refreshSession()}>
                Retry
              </button>
            )}
          </div>
        )}
        {view === "projects" && error && <p className="creator-message" role="alert">{error}</p>}
        {view === "signed-out" && (
          <form className="creator-login" onSubmit={signIn}>
            <p>Sign in with the owner password to view your Projects.</p>
            <label htmlFor="creator-password">Owner password</label>
            <input
              id="creator-password"
              type="password"
              autoComplete="current-password"
              value={password}
              onChange={(event) => setPassword(event.target.value)}
              required
            />
            <button type="submit" className="creator-button creator-primary" disabled={busy}>
              {busy ? "Signing in…" : "Sign in"}
            </button>
            {error && <p role="alert">{error}</p>}
          </form>
        )}
        {view === "projects" && projects.length === 0 && (
          <div className="creator-empty">
            <p>Your library is empty.</p>
            <p>Return to Studio to create a Project.</p>
          </div>
        )}
        {view === "projects" && projects.length > 0 && (
          <>
            <p className="creator-count">{projects.length} {projects.length === 1 ? "Project" : "Projects"}</p>
            <ul className="creator-project-list" aria-label="Your Projects">
              {projects.map((project) => {
                const active = project.project_id === activeProjectId;
                return (
                  <li className="creator-project" key={project.project_id} aria-current={active ? "true" : undefined}>
                    <div className="creator-project-copy">
                      <h2>{project.name}</h2>
                      <p>Created {new Date(project.created_at).toLocaleDateString()}</p>
                    </div>
                    {active && <span className="creator-active">Active <span className="creator-sr-only">Project</span></span>}
                  </li>
                );
              })}
            </ul>
          </>
        )}
        {storageNotice && <p className="creator-storage-note" role="status">This color choice will reset when you leave because browser storage is unavailable.</p>}
      </section>
    </main>
  );
}

export default CreatorWorkspace;
