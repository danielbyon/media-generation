import { useCallback, useEffect, useRef, useState } from "react";
import type { FormEvent } from "react";
import { CharacterWorkspace } from "./CharacterWorkspace";
import { SceneWorkspace } from "./SceneWorkspace";
import type { ProjectReference } from "./characterApi";

// Reject oversized files before sending them to the server.
const MAX_REFERENCE_IMAGE_BYTES = 32 * 1024 * 1024;

type Project = {
  project_id: string;
  name: string;
  created_at: string;
};

type SessionResponse = {
  authenticated: boolean;
  csrf_token?: string;
};

type StoredOperation = {
  operationId: string;
};

type ImportState = "committed" | "abandoned" | "pending" | "unresolved" | "absent";

const SELECTED_PROJECT_STORAGE_KEY = "media-generation.selected-project-id";

async function responseError(response: Response): Promise<Error> {
  const body = (await response.json().catch(() => null)) as
    | { detail?: string }
    | null;
  return new Error(body?.detail ?? `Request failed (${response.status})`);
}

async function referenceImportState(response: Response, allowAbsent = false): Promise<ImportState> {
  if (allowAbsent && response.status === 404) return "absent";
  const body = (await response.json().catch(() => null)) as
    | { state?: string; detail?: string }
    | null;
  switch (body?.state) {
    case "committed":
    case "abandoned":
    case "pending":
    case "unresolved":
      return body.state;
    default:
      throw new Error(body?.detail ?? `Could not determine import status (${response.status})`);
  }
}

function operationKey(projectId: string): string {
  return `media-generation.reference-operation.${projectId}`;
}

function readSelectedProjectId(): string {
  try {
    return window.sessionStorage.getItem(SELECTED_PROJECT_STORAGE_KEY) ?? "";
  } catch {
    return "";
  }
}

function writeSelectedProjectId(projectId: string): void {
  try {
    if (projectId) window.sessionStorage.setItem(SELECTED_PROJECT_STORAGE_KEY, projectId);
    else window.sessionStorage.removeItem(SELECTED_PROJECT_STORAGE_KEY);
  } catch {
    // Project selection remains usable when browser storage is restricted.
  }
}

function readOperation(projectId: string): StoredOperation | null {
  try {
    const value = localStorage.getItem(operationKey(projectId));
    const parsed: unknown = value === null ? null : JSON.parse(value);
    if (
      typeof parsed === "object" && parsed !== null && "operationId" in parsed &&
      typeof parsed.operationId === "string" &&
      /^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$/i.test(parsed.operationId)
    ) {
      return { operationId: parsed.operationId };
    }
    return null;
  } catch {
    return null;
  }
}

function formatBytes(size: number): string {
  if (size < 1024) return `${size} B`;
  if (size < 1024 * 1024) return `${(size / 1024).toFixed(1)} KB`;
  return `${(size / (1024 * 1024)).toFixed(1)} MB`;
}

function App() {
  const [loading, setLoading] = useState(true);
  const [authenticated, setAuthenticated] = useState(false);
  const [csrfToken, setCsrfToken] = useState("");
  const [password, setPassword] = useState("");
  const [projects, setProjects] = useState<Project[]>([]);
  const [selectedProjectId, setSelectedProjectId] = useState("");
  const [references, setReferences] = useState<ProjectReference[]>([]);
  const [characterRevisionRefreshVersion, setCharacterRevisionRefreshVersion] = useState(0);
  const [projectName, setProjectName] = useState("");
  const [operation, setOperation] = useState<StoredOperation | null>(null);
  const [operationState, setOperationState] = useState<ImportState | null>(null);
  const [message, setMessage] = useState("");
  const [error, setError] = useState("");
  const [busy, setBusy] = useState(false);
  const fileInput = useRef<HTMLInputElement>(null);
  const selectedProjectIdRef = useRef("");
  const referenceRequest = useRef(0);
  const projectListRequest = useRef(0);
  const projectMutation = useRef(0);

  const selectProject = useCallback((projectId: string) => {
    // Invalidate requests immediately, before the selection effect runs.
    selectedProjectIdRef.current = projectId;
    writeSelectedProjectId(projectId);
    referenceRequest.current++;
    setSelectedProjectId(projectId);
    setReferences([]);
    const outstanding = readOperation(projectId);
    setOperation(outstanding);
    setOperationState(outstanding ? "pending" : null);
    setMessage("");
    setError("");
    if (fileInput.current) fileInput.current.value = "";
  }, []);

  const loadSession = useCallback(async () => {
    const response = await fetch("/api/auth/session", {
      credentials: "same-origin",
    });
    if (!response.ok) throw await responseError(response);
    const session = (await response.json()) as SessionResponse;
    setAuthenticated(session.authenticated);
    setCsrfToken(session.csrf_token ?? "");
  }, []);

  const loadProjects = useCallback(async () => {
    const request = ++projectListRequest.current;
    const mutation = projectMutation.current;
    const isCurrent = () =>
      request === projectListRequest.current && mutation === projectMutation.current;
    try {
      const response = await fetch("/api/projects", { credentials: "same-origin" });
      if (!isCurrent()) return;
      if (!response.ok) throw await responseError(response);
      const nextProjects = (await response.json()) as Project[];
      if (!isCurrent()) return;
      setProjects(nextProjects);
      const current = selectedProjectIdRef.current;
      const stored = readSelectedProjectId();
      selectProject(
        nextProjects.some((project) => project.project_id === current)
          ? current
          : nextProjects.some((project) => project.project_id === stored)
            ? stored
            : (nextProjects[0]?.project_id ?? ""),
      );
    } catch (cause) {
      if (isCurrent()) throw cause;
    }
  }, [selectProject]);

  const loadReferences = useCallback(async (projectId: string) => {
    if (!projectId || selectedProjectIdRef.current !== projectId) return;
    const request = ++referenceRequest.current;
    const response = await fetch(
      `/api/projects/${encodeURIComponent(projectId)}/references`,
      { credentials: "same-origin" },
    );
    if (!response.ok) throw await responseError(response);
    const nextReferences = (await response.json()) as ProjectReference[];
    if (selectedProjectIdRef.current === projectId && referenceRequest.current === request) {
      setReferences(nextReferences);
    }
  }, []);

  const applyImportState = useCallback(async (
    projectId: string,
    outstanding: StoredOperation,
    state: ImportState,
    committedMessage = "Reference import status: committed.",
  ) => {
    if (readOperation(projectId)?.operationId !== outstanding.operationId) return;
    const resolved = state === "committed" || state === "abandoned";
    if (resolved) localStorage.removeItem(operationKey(projectId));
    // An import belongs to its original Project even if the user switches away.
    if (selectedProjectIdRef.current !== projectId) return;
    setOperation(resolved ? null : outstanding);
    setOperationState(resolved ? null : state);
    setMessage(
      state === "committed"
        ? committedMessage
        : state === "absent"
          ? "No server record is visible yet. Retry the image with the same operation ID."
          : `Reference import status: ${state}.`,
    );
    if (resolved) await loadReferences(projectId);
  }, [loadReferences]);

  const recoverOperation = useCallback(async (projectId: string, outstanding: StoredOperation) => {
    const response = await fetch(
      `/api/projects/${encodeURIComponent(projectId)}/reference-imports/${encodeURIComponent(outstanding.operationId)}`,
      { credentials: "same-origin" },
    );
    await applyImportState(projectId, outstanding, await referenceImportState(response, true));
  }, [applyImportState]);

  useEffect(() => {
    let active = true;
    void loadSession()
      .catch((cause: unknown) => {
        if (active) setError(cause instanceof Error ? cause.message : "Could not load session");
      })
      .finally(() => {
        if (active) setLoading(false);
      });
    return () => {
      active = false;
    };
  }, [loadSession]);

  useEffect(() => {
    if (!authenticated) return;
    void loadProjects().catch((cause: unknown) => {
      setError(cause instanceof Error ? cause.message : "Could not load Projects");
    });
  }, [authenticated, loadProjects]);

  useEffect(() => {
    if (!authenticated || !selectedProjectId) return;
    let active = true;
    const reportError = (cause: unknown) => {
      if (active && selectedProjectIdRef.current === selectedProjectId) {
        setError(cause instanceof Error ? cause.message : "Could not load references or import status");
      }
    };
    void loadReferences(selectedProjectId).catch(reportError);
    const outstanding = readOperation(selectedProjectId);
    setOperation(outstanding);
    setOperationState(outstanding ? "pending" : null);
    return () => { active = false; };
  }, [authenticated, selectedProjectId, loadReferences]);

  useEffect(() => {
    if (!authenticated) return;
    let active = true;
    // Reload recovery also checks imports belonging to Projects that are not selected.
    for (const project of projects) {
      const outstanding = readOperation(project.project_id);
      if (!outstanding) continue;
      void recoverOperation(project.project_id, outstanding).catch((cause: unknown) => {
        if (active && selectedProjectIdRef.current === project.project_id) {
          setError(cause instanceof Error ? cause.message : "Could not check import status");
        }
      });
    }
    return () => { active = false; };
  }, [authenticated, projects, recoverOperation]);

  async function submitLogin(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    setBusy(true);
    setError("");
    try {
      const response = await fetch("/api/auth/login", {
        method: "POST",
        credentials: "same-origin",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ password }),
      });
      if (!response.ok) throw await responseError(response);
      setPassword("");
      await loadSession();
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : "Sign in failed");
    } finally {
      setBusy(false);
    }
  }

  async function createProject(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    setBusy(true);
    setError("");
    try {
      const response = await fetch("/api/projects", {
        method: "POST",
        credentials: "same-origin",
        headers: {
          "Content-Type": "application/json",
          "X-CSRF-Token": csrfToken,
        },
        body: JSON.stringify({ name: projectName }),
      });
      if (!response.ok) throw await responseError(response);
      const project = (await response.json()) as Project;
      projectMutation.current++;
      setProjectName("");
      setProjects((current) => [...current, project]);
      selectProject(project.project_id);
      setMessage(`Created ${project.name}.`);
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : "Could not create Project");
    } finally {
      setBusy(false);
    }
  }

  async function uploadReference(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    const file = fileInput.current?.files?.[0];
    if (!file || !selectedProjectId) {
      setError("Choose a Project and an image file first.");
      return;
    }
    if (file.size > MAX_REFERENCE_IMAGE_BYTES) {
      setError("Choose an image no larger than 32 MB.");
      return;
    }
    const projectId = selectedProjectId;
    const outstanding = readOperation(projectId);
    let nextOperation: StoredOperation;
    if (outstanding) {
      if (
        operationState !== "absent" ||
        operation?.operationId !== outstanding.operationId
      ) {
        setError("Check the outstanding import status before uploading another image.");
        return;
      }
      nextOperation = outstanding;
    } else {
      nextOperation = { operationId: crypto.randomUUID() };
    }
    setBusy(true);
    setError("");
    setMessage("");
    try {
      // The Project ID is in the key; only its outstanding UUID is stored as data.
      localStorage.setItem(operationKey(projectId), JSON.stringify(nextOperation));
      setOperation(nextOperation);
      setOperationState("pending");
      const form = new FormData();
      form.append("file", file);
      const response = await fetch(
        `/api/projects/${encodeURIComponent(projectId)}/reference-imports`,
        {
          method: "POST",
          credentials: "same-origin",
          headers: {
            "X-CSRF-Token": csrfToken,
            "X-Reference-Import-ID": nextOperation.operationId,
          },
          body: form,
        },
      );
      await applyImportState(projectId, nextOperation, await referenceImportState(response), `Imported ${file.name}.`);
    } catch (cause) {
      if (selectedProjectIdRef.current === projectId) {
        setError(cause instanceof Error ? cause.message : "Image upload failed");
      }
    } finally {
      setBusy(false);
    }
  }

  async function checkOperation() {
    if (!operation || !selectedProjectId) return;
    const projectId = selectedProjectId;
    setBusy(true);
    setError("");
    try {
      await recoverOperation(projectId, operation);
    } catch (cause) {
      if (selectedProjectIdRef.current === projectId) {
        setError(cause instanceof Error ? cause.message : "Could not check import status");
      }
    } finally {
      setBusy(false);
    }
  }

  async function logout() {
    setBusy(true);
    setError("");
    try {
      const response = await fetch("/api/auth/logout", {
        method: "POST",
        credentials: "same-origin",
        headers: { "X-CSRF-Token": csrfToken },
      });
      if (!response.ok) throw await responseError(response);
      setAuthenticated(false);
      setCsrfToken("");
      projectMutation.current++;
      projectListRequest.current++;
      setProjects([]);
      setReferences([]);
      selectProject("");
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : "Sign out failed");
    } finally {
      setBusy(false);
    }
  }

  if (loading) {
    return <main className="loading-screen">Loading local studio…</main>;
  }

  if (!authenticated) {
    return (
      <main className="login-shell">
        <section className="login-card" aria-labelledby="login-title">
          <div className="brand-mark" aria-hidden="true">MG</div>
          <p className="eyebrow">PRIVATE WORKSPACE</p>
          <h1 id="login-title">Media Generation Studio</h1>
          <p className="muted">Sign in to manage Projects and reference images.</p>
          <form onSubmit={submitLogin} className="stack">
            <label htmlFor="owner-password">Owner password</label>
            <input
              id="owner-password"
              type="password"
              autoComplete="current-password"
              value={password}
              onChange={(event) => setPassword(event.target.value)}
              required
            />
            <button className="primary-button" type="submit" disabled={busy}>
              {busy ? "Signing in…" : "Sign in"}
            </button>
          </form>
          {error && <p className="notice error" role="alert">{error}</p>}
        </section>
      </main>
    );
  }

  const selectedProject = projects.find(
    (project) => project.project_id === selectedProjectId,
  );

  return (
    <div className="app-shell">
      <header className="topbar">
        <a className="brand" href="/" aria-label="Media Generation Studio home">
          <span className="brand-mark small" aria-hidden="true">MG</span>
          <span>Studio</span>
        </a>
        <div className="topbar-actions">
          <span className="local-indicator"><span /> Protected workspace</span>
          <button className="text-button" onClick={logout} disabled={busy}>Sign out</button>
        </div>
      </header>

      <main className="workspace">
        <section className="page-heading">
          <div>
            <p className="eyebrow">REFERENCE LIBRARY</p>
            <h1>Your Projects</h1>
            <p className="muted">Group source images by Project.</p>
          </div>
          <form className="create-project" onSubmit={createProject}>
            <label className="sr-only" htmlFor="new-project-name">Project name</label>
            <input
              id="new-project-name"
              value={projectName}
              onChange={(event) => setProjectName(event.target.value)}
              placeholder="New Project name"
              maxLength={120}
              required
            />
            <button className="primary-button" type="submit" disabled={busy}>
              Create Project
            </button>
          </form>
        </section>

        {error && <p className="notice error" role="alert">{error}</p>}
        {message && <p className="notice success" role="status">{message}</p>}

        <div className="workspace-grid">
          <aside className="project-panel" aria-label="Projects">
            <div className="panel-heading">
              <h2>Projects</h2>
              <span className="count-pill">{projects.length}</span>
            </div>
            {projects.length === 0 ? (
              <p className="empty-copy">Create a Project to start collecting references.</p>
            ) : (
              <ul className="project-list">
                {projects.map((project) => (
                  <li key={project.project_id}>
                    <button
                      className={`project-choice${project.project_id === selectedProjectId ? " selected" : ""}`}
                      onClick={() => selectProject(project.project_id)}
                      aria-current={project.project_id === selectedProjectId ? "page" : undefined}
                    >
                      <span className="project-icon" aria-hidden="true">P</span>
                      <span className="project-choice-text">
                        <strong>{project.name}</strong>
                        <small>{new Date(project.created_at).toLocaleDateString()}</small>
                      </span>
                    </button>
                  </li>
                ))}
              </ul>
            )}
          </aside>

          <section className="reference-panel" aria-labelledby="project-title">
            {selectedProject ? (
              <>
                <div className="panel-heading detail-heading">
                  <div>
                    <p className="eyebrow">PROJECT</p>
                    <h2 id="project-title">{selectedProject.name}</h2>
                  </div>
                  <span className="count-pill">{references.length} references</span>
                </div>

                <form className="upload-card" onSubmit={uploadReference}>
                  <div className="upload-copy">
                    <span className="upload-icon" aria-hidden="true">↑</span>
                    <div>
                      <h3>Add a reference image</h3>
                      <p className="muted">PNG or JPEG, up to 32 MB.</p>
                    </div>
                  </div>
                  <div className="upload-controls">
                    <label className="file-picker" htmlFor="reference-file">
                      Choose image
                      <input
                        ref={fileInput}
                        id="reference-file"
                        type="file"
                        accept="image/png,image/jpeg,.png,.jpg,.jpeg"
                        required
                      />
                    </label>
                    <button
                      className="primary-button"
                      type="submit"
                      disabled={busy || (operation !== null && operationState !== "absent")}
                    >
                      {busy ? "Working…" : operationState === "absent" ? "Retry import" : "Upload reference"}
                    </button>
                  </div>
                  {operation && (
                    <div className="operation-status" role="status">
                      <span>
                        {operationState === "absent"
                          ? "No server record is visible. Retry using this operation ID."
                          : `Pending operation ${operation.operationId.slice(0, 8)}`}
                      </span>
                      <button className="text-button" type="button" onClick={checkOperation} disabled={busy}>
                        Check status
                      </button>
                    </div>
                  )}
                </form>

                <div className="reference-list-heading">
                  <h3>Reference images</h3>
                  <span className="muted">{references.length} saved</span>
                </div>
                {references.length === 0 ? (
                  <div className="empty-state">
                    <div className="empty-art" aria-hidden="true">▧</div>
                    <h3>No reference images yet</h3>
                    <p className="muted">Upload an image to see its verified preview and file details here.</p>
                  </div>
                ) : (
                  <ul className="reference-grid">
                    {references.map((reference) => (
                      <li className="reference-card" key={reference.artifact_id}>
                        <img
                          src={`/api/projects/${encodeURIComponent(selectedProjectId)}/references/${encodeURIComponent(reference.artifact_id)}/image`}
                          alt={`Reference image ${reference.width} by ${reference.height}`}
                          loading="lazy"
                        />
                        <div className="reference-meta">
                          <strong>{reference.format} image</strong>
                          <span>{reference.width} × {reference.height} · {formatBytes(reference.file_size)}</span>
                          <code title={reference.sha256}>{reference.sha256.slice(0, 12)}…</code>
                        </div>
                      </li>
                    ))}
                  </ul>
                )}
              </>
            ) : (
              <div className="empty-state project-empty">
                <div className="empty-art" aria-hidden="true">＋</div>
                <h2>Create your first Project</h2>
                <p className="muted">Keep reference images organized in your local library.</p>
              </div>
            )}
          </section>
        </div>
        {selectedProject && (
          <CharacterWorkspace
            key={selectedProjectId}
            projectId={selectedProjectId}
            csrfToken={csrfToken}
            references={references}
            onCharacterRevisionsChanged={() =>
              setCharacterRevisionRefreshVersion((version) => version + 1)
            }
          />
        )}
        {selectedProject && (
          <SceneWorkspace
            key={`scenes-${selectedProjectId}`}
            projectId={selectedProjectId}
            csrfToken={csrfToken}
            characterRevisionRefreshVersion={characterRevisionRefreshVersion}
          />
        )}
      </main>
    </div>
  );
}

export default App;
