import React, { Component, Suspense, lazy } from "react";
import { createRoot } from "react-dom/client";

const CreatorWorkspace = lazy(() => import("./creator/CreatorWorkspace"));
const Studio = lazy(() => import("./App"));
const root = createRoot(document.getElementById("root")!);

class EntryLoadBoundary extends Component<React.PropsWithChildren, { failed: boolean }> {
  state = { failed: false };

  static getDerivedStateFromError() {
    return { failed: true };
  }

  render() {
    if (this.state.failed) {
      return <main role="alert">Workspace failed to load. <a href="/">Back to Studio</a></main>;
    }
    return this.props.children;
  }
}

function isCreatorEntry(): boolean {
  const entries = new URLSearchParams(window.location.search).getAll("workspace");
  return entries.length === 1 && entries[0] === "creator";
}

root.render(
  <React.StrictMode>
    <EntryLoadBoundary>
      <Suspense fallback={<main>Loading workspace…</main>}>
        {isCreatorEntry() ? <CreatorWorkspace /> : <Studio />}
      </Suspense>
    </EntryLoadBoundary>
  </React.StrictMode>,
);
