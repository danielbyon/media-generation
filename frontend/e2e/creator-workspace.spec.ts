import { createHash } from "node:crypto";
import { readFileSync, readdirSync } from "node:fs";
import { join } from "node:path";
import { expect, test } from "@playwright/test";

const selectionKey = "media-generation.selected-project-id";
const projects = [
  { project_id: "project-a", name: "Amber Orchard", created_at: "2026-01-01T00:00:00Z" },
  { project_id: "project-b", name: "Quiet Harbor", created_at: "2026-01-02T00:00:00Z" },
];

function activeSession() {
  return {
    authenticated: true,
    csrf_token: "csrf-fixture",
    expires_at: new Date(Date.now() + 60 * 60 * 1000).toISOString(),
  };
}

async function signInWithOwner(page: import("@playwright/test").Page) {
  await page.getByLabel("Owner password").fill(process.env.E2E_OWNER_PASSWORD!);
  await page.getByRole("button", { name: "Sign in" }).click();
  await expect(page.getByRole("heading", { name: "Your Projects" })).toBeVisible();
}

async function createProject(page: import("@playwright/test").Page, name: string) {
  await page.getByLabel("Project name").fill(name);
  await page.getByRole("button", { name: "Create Project" }).click();
  await expect(page.getByRole("heading", { name, exact: true })).toBeVisible();
}

function staticManifest(root: string): Map<string, string> {
  const files = new Map<string, string>();
  const visit = (directory: string, relative = "") => {
    for (const entry of readdirSync(directory, { withFileTypes: true })) {
      const nextRelative = relative ? `${relative}/${entry.name}` : entry.name;
      const path = join(directory, entry.name);
      if (entry.isDirectory()) visit(path, nextRelative);
      else if (entry.isFile()) {
        files.set(nextRelative, createHash("sha256").update(readFileSync(path)).digest("hex"));
      }
    }
  };
  visit(root);
  return files;
}

test("creator entry shows the active Project and makes read-only requests", async ({ page }) => {
  const packagedStatic = join(process.env.E2E_INSTALLED_ROOT!, "media_generation", "web_static");
  const sourceStatic = new URL("../../src/media_generation/web_static", import.meta.url).pathname;
  expect(staticManifest(packagedStatic)).toEqual(staticManifest(sourceStatic));
  const apiRequests: string[] = [];
  await page.addInitScript(() => sessionStorage.setItem("media-generation.selected-project-id", "project-b"));
  await page.route("**/api/**", async (route) => {
    const request = route.request();
    const path = new URL(request.url()).pathname;
    apiRequests.push(`${request.method()} ${path}`);
    if (path === "/api/auth/session") await route.fulfill({ json: activeSession() });
    else if (path === "/api/projects" && request.method() === "GET") await route.fulfill({ json: projects });
    else await route.abort();
  });

  await page.goto("/?workspace=creator");
  await expect(page.getByRole("heading", { name: "Projects", exact: true })).toBeVisible();
  await expect(page.getByRole("heading", { name: "Amber Orchard" })).toBeVisible();
  await expect(page.getByRole("heading", { name: "Quiet Harbor" })).toBeVisible();
  await expect(page.locator(".creator-project[aria-current=true]")).toContainText("Quiet Harbor");
  expect(await page.evaluate((key) => sessionStorage.getItem(key), selectionKey)).toBe("project-b");
  expect(apiRequests.length).toBeGreaterThanOrEqual(2);
  expect(new Set(apiRequests)).toEqual(new Set(["GET /api/auth/session", "GET /api/projects"]));
  await expect(page.getByRole("link", { name: "Back to Studio" })).toHaveCount(1);
  await expect(page.getByRole("link", { name: "Back to Studio" })).toHaveAttribute("href", "/");
  expect(await page.evaluate(async () => (await document.fonts.load("16px Manrope")).length)).toBeGreaterThan(0);
});

test("real Studio selection and session survive creator navigation and browser history", async ({ page, baseURL }) => {
  const origin = new URL(baseURL!).origin;
  const creatorRequests: string[] = [];
  const creatorExternalAttempts: string[] = [];
  const stylesheetResponses: Array<{ path: string; body: Promise<Buffer> }> = [];
  const creatorUrl = new URL("/?workspace=creator", origin).href;
  let generationRequests = 0;
  page.on("request", (request) => {
    const url = new URL(request.url());
    const recordingCreatorRequests = page.url() === creatorUrl;
    if (recordingCreatorRequests && url.origin !== origin) {
      creatorExternalAttempts.push(`${request.resourceType()} ${url.origin}`);
      return;
    }
    if (url.origin !== origin) return;
    if (request.method() === "POST" && /\/generations(?:$|\?)/.test(url.pathname)) generationRequests += 1;
    if (recordingCreatorRequests && url.pathname.startsWith("/api/")) {
      creatorRequests.push(`${request.method()} ${url.pathname}`);
    }
  });
  page.on("response", (response) => {
    const path = new URL(response.url()).pathname;
    if (response.status() >= 200 && response.status() < 300 &&
        new URL(response.url()).origin === origin && /^\/assets\/App-[^/]+\.css$/.test(path)) {
      stylesheetResponses.push({ path, body: response.body() });
    }
  });

  await page.goto("/");
  await signInWithOwner(page);
  const firstName = `Handoff first ${Date.now()}`;
  const secondName = `Handoff active ${Date.now()}`;
  await createProject(page, firstName);
  await createProject(page, secondName);
  const selectedId = await page.evaluate((key) => sessionStorage.getItem(key), selectionKey);
  expect(selectedId).toBeTruthy();

  await page.goto(creatorUrl);
  await expect(page.getByRole("heading", { name: secondName, exact: true })).toBeVisible();
  await expect(page.locator(".creator-project[aria-current=true]")).toContainText(secondName);
  await expect(page.locator(".app-shell")).toHaveCount(0);
  expect(await page.evaluate((key) => sessionStorage.getItem(key), selectionKey)).toBe(selectedId);
  expect(creatorRequests.length).toBeGreaterThanOrEqual(2);
  expect(new Set(creatorRequests)).toEqual(new Set(["GET /api/auth/session", "GET /api/projects"]));
  expect(creatorExternalAttempts).toEqual([]);

  await page.getByRole("link", { name: "Back to Studio" }).click();
  await expect(page.getByRole("heading", { name: secondName, exact: true })).toBeVisible();
  await page.goBack();
  await expect(page.getByRole("heading", { name: secondName, exact: true })).toBeVisible();
  await expect(page.locator(".creator-project[aria-current=true]")).toContainText(secondName);
  await page.goForward();
  await expect(page.getByRole("heading", { name: secondName, exact: true })).toBeVisible();
  expect(await page.evaluate((key) => sessionStorage.getItem(key), selectionKey)).toBe(selectedId);

  expect(stylesheetResponses.length).toBeGreaterThan(0);
  const studioCssPath = stylesheetResponses[0].path;
  const sourceStylesheet = readFileSync(new URL(`../../src/media_generation/web_static${studioCssPath}`, import.meta.url));
  for (const response of stylesheetResponses) {
    expect(response.path).toBe(studioCssPath);
    expect((await response.body).equals(sourceStylesheet)).toBe(true);
  }
  await expect(page.locator('link[rel="stylesheet"]')).toHaveAttribute(
    "href", new RegExp(`${new URL(studioCssPath, origin).href}$`),
  );
  expect(generationRequests).toBe(0);
});

test("real logout in Creator clears selection and is respected by Studio", async ({ page }) => {
  let generationRequests = 0;
  page.on("request", (request) => {
    if (request.method() === "POST" && /\/generations(?:$|\?)/.test(new URL(request.url()).pathname)) {
      generationRequests += 1;
    }
  });
  await page.goto("/");
  await signInWithOwner(page);
  await createProject(page, `Cross-entry logout ${Date.now()}`);
  expect(await page.evaluate((key) => sessionStorage.getItem(key), selectionKey)).toBeTruthy();

  await page.goto("/?workspace=creator");
  await expect(page.getByText(/Cross-entry logout/)).toBeVisible();
  await page.getByRole("button", { name: "Sign out" }).click();
  await expect(page.getByLabel("Owner password")).toBeVisible();
  expect(await page.evaluate((key) => sessionStorage.getItem(key), selectionKey)).toBeNull();

  await page.goto("/");
  await expect(page.getByLabel("Owner password")).toBeVisible();
  expect(generationRequests).toBe(0);
});

test("signed-out creator entry can sign in and an empty library stays distinct", async ({ page }) => {
  let signedIn = false;
  await page.route("**/api/**", async (route) => {
    const request = route.request();
    const path = new URL(request.url()).pathname;
    if (path === "/api/auth/session") {
      await route.fulfill({ json: signedIn ? activeSession() : { authenticated: false } });
    } else if (path === "/api/auth/login" && request.method() === "POST") {
      signedIn = true;
      await route.fulfill({ status: 204 });
    } else if (path === "/api/projects") {
      await route.fulfill({ json: [] });
    } else {
      await route.abort();
    }
  });

  await page.goto("/?workspace=creator");
  await page.getByLabel("Owner password").fill("fixture-password");
  await page.getByRole("button", { name: "Sign in" }).click();
  await expect(page.getByText("Your library is empty.")).toBeVisible();
  await expect(page.getByText("Return to Studio to create a Project.")).toBeVisible();
});

test("failed list can be retried and late list data is hidden after sign out", async ({ page }) => {
  let listFails = true;
  let delayList = false;
  let delayLogout = false;
  let releaseList: (() => void) | undefined;
  let releaseLogout: (() => void) | undefined;
  let settleListRoute: (() => void) | undefined;
  let sessionReads = 0;
  const responseOrder: string[] = [];
  const listRouteSettled = new Promise<void>((resolve) => { settleListRoute = resolve; });
  await page.addInitScript(() => sessionStorage.setItem("media-generation.selected-project-id", "project-b"));
  await page.route("**/api/**", async (route) => {
    const request = route.request();
    const path = new URL(request.url()).pathname;
    if (path === "/api/auth/session") {
      sessionReads += 1;
      await route.fulfill({ json: activeSession() });
    }
    else if (path === "/api/projects" && request.method() === "GET") {
      if (delayList) {
        responseOrder.push("list-held");
        await new Promise<void>((resolve) => { releaseList = resolve; });
        if (request.failure()) {
          responseOrder.push("list-cancelled");
        } else {
          await route.fulfill({ json: projects });
        }
        settleListRoute?.();
      } else if (listFails) {
        listFails = false;
        await route.fulfill({ status: 503, json: { detail: "Temporary list failure" } });
      } else await route.fulfill({ json: projects });
    } else if (path === "/api/auth/logout" && request.method() === "POST") {
      if (delayLogout) await new Promise<void>((resolve) => { releaseLogout = resolve; });
      responseOrder.push("logout-complete");
      await route.fulfill({ status: 204 });
    } else await route.abort();
  });

  await page.goto("/?workspace=creator");
  await expect(page.getByRole("alert")).toContainText("Temporary list failure");
  await page.getByRole("button", { name: "Retry" }).click();
  await expect(page.getByRole("heading", { name: "Amber Orchard" })).toBeVisible();

  delayList = true;
  await page.evaluate(() => window.dispatchEvent(new PageTransitionEvent("pageshow")));
  await expect.poll(() => Boolean(releaseList)).toBe(true);
  delayLogout = true;
  const lateListCancelled = page.waitForEvent("requestfailed", (request) =>
    new URL(request.url()).pathname === "/api/projects" && request.method() === "GET",
  );
  await page.getByRole("button", { name: "Sign out" }).click();
  await lateListCancelled;
  await expect(page.getByRole("button", { name: "Signing out…" })).toBeDisabled();
  await expect.poll(() => Boolean(releaseLogout)).toBe(true);
  const readsBeforeForeground = sessionReads;
  await page.evaluate(() => window.dispatchEvent(new PageTransitionEvent("pageshow")));
  expect(sessionReads).toBe(readsBeforeForeground);
  releaseLogout?.();
  await expect(page.getByLabel("Owner password")).toBeVisible();
  releaseList?.();
  await listRouteSettled;
  await expect(page.getByText("Amber Orchard")).toHaveCount(0);
  await expect(page.getByText("Quiet Harbor")).toHaveCount(0);
  expect(responseOrder).toContain("list-cancelled");
  expect(await page.evaluate((key) => sessionStorage.getItem(key), selectionKey)).toBeNull();
});

test("ambiguous logout response keeps Projects hidden until logout is confirmed", async ({ page }) => {
  let logoutFails = true;
  let sessionReads = 0;
  await page.addInitScript(() => sessionStorage.setItem("media-generation.selected-project-id", "project-b"));
  await page.route("**/api/**", async (route) => {
    const request = route.request();
    const path = new URL(request.url()).pathname;
    if (path === "/api/auth/session") {
      sessionReads += 1;
      await route.fulfill({ json: activeSession() });
    } else if (path === "/api/projects" && request.method() === "GET") await route.fulfill({ json: projects });
    else if (path === "/api/auth/logout" && request.method() === "POST" && logoutFails) {
      logoutFails = false;
      await route.fulfill({ status: 503, json: { detail: "Logout was not accepted" } });
    } else if (path === "/api/auth/logout" && request.method() === "POST") {
      await route.fulfill({ status: 204 });
    } else await route.abort();
  });

  await page.goto("/?workspace=creator");
  await expect(page.getByText("Quiet Harbor")).toBeVisible();
  await page.getByRole("button", { name: "Sign out" }).click();
  await expect(page.getByRole("alert")).toContainText("Sign out could not be confirmed");
  await expect(page.getByText("Quiet Harbor")).toHaveCount(0);
  await expect(page.getByLabel("Owner password")).toHaveCount(0);
  expect(sessionReads).toBe(2);
  expect(await page.evaluate((key) => sessionStorage.getItem(key), selectionKey)).toBe("project-b");

  await page.getByRole("button", { name: "Check sign-out status" }).click();
  await expect(page.getByRole("alert")).toContainText("session is still active");
  await expect(page.getByText("Quiet Harbor")).toHaveCount(0);
  await page.getByRole("button", { name: "Retry sign out" }).click();
  await expect(page.getByLabel("Owner password")).toBeVisible();
  expect(await page.evaluate((key) => sessionStorage.getItem(key), selectionKey)).toBeNull();
});

test("replacement session requires an explicit, revalidated sign-out choice", async ({ page }) => {
  let sessionReads = 0;
  const logoutTokens: string[] = [];
  await page.route("**/api/**", async (route) => {
    const request = route.request();
    const path = new URL(request.url()).pathname;
    if (path === "/api/auth/session") {
      sessionReads += 1;
      const token = sessionReads <= 2 ? "csrf-original" : "csrf-replacement";
      await route.fulfill({ json: { ...activeSession(), csrf_token: token } });
    } else if (path === "/api/projects" && request.method() === "GET") {
      await route.fulfill({ json: projects });
    } else if (path === "/api/auth/logout" && request.method() === "POST") {
      logoutTokens.push(request.headers()["x-csrf-token"] ?? "");
      await route.fulfill(logoutTokens.length === 1
        ? { status: 503, json: { detail: "Logout outcome is unknown" } }
        : { status: 204 });
    } else await route.abort();
  });

  await page.goto("/?workspace=creator");
  await expect(page.getByText("Quiet Harbor")).toBeVisible();
  await page.getByRole("button", { name: "Sign out" }).click();
  await expect(page.getByRole("alert")).toContainText("could not be confirmed");
  expect(logoutTokens).toEqual(["csrf-original"]);
  expect(sessionReads).toBe(2);

  await page.getByRole("button", { name: "Check sign-out status" }).click();
  await expect(page.getByRole("alert")).toContainText("A different session is active");
  await expect(page.getByText("Quiet Harbor")).toHaveCount(0);
  await expect(page.getByRole("button", { name: "Retry sign out" })).toHaveCount(0);
  await expect(page.getByRole("button", { name: "Continue with current session" })).toBeVisible();
  await expect(page.getByRole("button", { name: "Sign out current session" })).toBeVisible();
  expect(logoutTokens).toEqual(["csrf-original"]);

  await page.getByRole("button", { name: "Sign out current session" }).click();
  await expect(page.getByLabel("Owner password")).toBeVisible();
  expect(sessionReads).toBe(4);
  expect(logoutTokens).toEqual(["csrf-original", "csrf-replacement"]);
});

test("ordinary refresh discards a held Project list after the session is revoked", async ({ page }) => {
  let sessionReads = 0;
  let releaseProjects: (() => void) | undefined;
  await page.route("**/api/**", async (route) => {
    const request = route.request();
    const path = new URL(request.url()).pathname;
    if (path === "/api/auth/session") {
      sessionReads += 1;
      await route.fulfill({ json: sessionReads <= 1 ? activeSession() : { authenticated: false } });
    } else if (path === "/api/projects" && request.method() === "GET") {
      await new Promise<void>((resolve) => { releaseProjects = resolve; });
      await route.fulfill({ json: projects });
    } else await route.abort();
  });

  await page.goto("/?workspace=creator");
  await expect.poll(() => Boolean(releaseProjects)).toBe(true);
  releaseProjects?.();
  await expect(page.getByLabel("Owner password")).toBeVisible();
  await expect(page.getByText("Quiet Harbor")).toHaveCount(0);
  await expect(page.getByText("Amber Orchard")).toHaveCount(0);
  expect(sessionReads).toBe(2);
});

test("a timed-out logout of replacement session B remains bound to B", async ({ page }) => {
  let releaseLogout: (() => void) | undefined;
  let logoutRequests = 0;
  let sessionReads = 0;
  let projectReads = 0;
  const logoutTokens: string[] = [];
  await page.clock.install();
  await page.route("**/api/**", async (route) => {
    const request = route.request();
    const path = new URL(request.url()).pathname;
    if (path === "/api/auth/session") {
      sessionReads += 1;
      const token = sessionReads <= 2 ? "csrf-a" : "csrf-b";
      await route.fulfill({ json: { ...activeSession(), csrf_token: token } });
    } else if (path === "/api/projects" && request.method() === "GET") {
      projectReads += 1;
      await route.fulfill({ json: projects });
    } else if (path === "/api/auth/logout" && request.method() === "POST") {
      logoutRequests += 1;
      logoutTokens.push(request.headers()["x-csrf-token"] ?? "");
      if (logoutRequests === 1) {
        await route.fulfill({ status: 503, json: { detail: "Original logout outcome is unknown" } });
      } else if (logoutRequests === 2) {
        await new Promise<void>((resolve) => { releaseLogout = resolve; });
        try {
          await route.fulfill({ status: 204 });
        } catch {
          // The client timeout may abort this held response before it is released.
        }
      } else {
        await route.fulfill({ status: 204 });
      }
    } else await route.abort();
  });

  await page.goto("/?workspace=creator");
  await expect(page.getByText("Quiet Harbor")).toBeVisible();
  await page.getByRole("button", { name: "Sign out" }).click();
  await expect(page.getByRole("alert")).toContainText("could not be confirmed");
  await page.getByRole("button", { name: "Check sign-out status" }).click();
  await expect(page.getByRole("button", { name: "Sign out current session" })).toBeVisible();
  await page.getByRole("button", { name: "Sign out current session" }).click();
  await expect.poll(() => Boolean(releaseLogout)).toBe(true);
  const logoutFailed = page.waitForEvent("requestfailed", (request) =>
    new URL(request.url()).pathname === "/api/auth/logout" && request.method() === "POST" &&
    request.headers()["x-csrf-token"] === "csrf-b",
  );
  await page.clock.runFor(10_001);
  await logoutFailed;
  await expect(page.getByRole("alert")).toContainText("could not be confirmed");
  await expect(page.getByText("Quiet Harbor")).toHaveCount(0);
  await page.getByRole("button", { name: "Check sign-out status" }).click();
  await expect(page.getByRole("alert")).toContainText("selected session is still active");
  await expect(page.getByRole("button", { name: "Retry sign out" })).toBeEnabled();
  await expect(page.getByRole("button", { name: "Continue with current session" })).toHaveCount(0);
  expect(sessionReads).toBe(5);
  expect(projectReads).toBe(1);
  expect(logoutTokens).toEqual(["csrf-a", "csrf-b"]);

  await page.getByRole("button", { name: "Retry sign out" }).click();
  await expect(page.getByLabel("Owner password")).toBeVisible();
  expect(logoutTokens).toEqual(["csrf-a", "csrf-b", "csrf-b"]);
  releaseLogout?.();
});

test("continue revalidation refuses a session replaced again before Projects load", async ({ page }) => {
  let sessionReads = 0;
  let projectReads = 0;
  const logoutTokens: string[] = [];
  await page.route("**/api/**", async (route) => {
    const request = route.request();
    const path = new URL(request.url()).pathname;
    if (path === "/api/auth/session") {
      sessionReads += 1;
      const token = sessionReads <= 2 ? "csrf-original" : sessionReads === 3 ? "csrf-replacement-b" : "csrf-replacement-c";
      await route.fulfill({ json: { ...activeSession(), csrf_token: token } });
    } else if (path === "/api/projects" && request.method() === "GET") {
      projectReads += 1;
      await route.fulfill({ json: projects });
    } else if (path === "/api/auth/logout" && request.method() === "POST") {
      logoutTokens.push(request.headers()["x-csrf-token"] ?? "");
      await route.fulfill({ status: 503, json: { detail: "Logout outcome is unknown" } });
    } else await route.abort();
  });

  await page.goto("/?workspace=creator");
  await expect(page.getByText("Quiet Harbor")).toBeVisible();
  await page.getByRole("button", { name: "Sign out" }).click();
  await expect(page.getByRole("alert")).toContainText("could not be confirmed");
  await page.getByRole("button", { name: "Check sign-out status" }).click();
  await expect(page.getByRole("button", { name: "Continue with current session" })).toBeVisible();

  await page.getByRole("button", { name: "Continue with current session" }).click();
  await expect(page.getByRole("alert")).toContainText("changed during confirmation");
  await expect(page.getByText("Quiet Harbor")).toHaveCount(0);
  await expect(page.getByRole("button", { name: "Sign out current session" })).toHaveCount(0);
  expect(sessionReads).toBe(4);
  expect(projectReads).toBe(1);
  expect(logoutTokens).toEqual(["csrf-original"]);

  await page.getByRole("button", { name: "Check sign-out status" }).click();
  await expect(page.getByRole("button", { name: "Sign out current session" })).toBeVisible();
  expect(sessionReads).toBe(5);
  expect(logoutTokens).toEqual(["csrf-original"]);
});

test("Projects are discarded when the session changes during the list read", async ({ page }) => {
  let sessionReads = 0;
  let projectReads = 0;
  const logoutTokens: string[] = [];
  await page.route("**/api/**", async (route) => {
    const request = route.request();
    const path = new URL(request.url()).pathname;
    if (path === "/api/auth/session") {
      sessionReads += 1;
      const token = sessionReads <= 2 ? "csrf-original" : sessionReads <= 4 ? "csrf-replacement-b" : "csrf-replacement-c";
      await route.fulfill({ json: { ...activeSession(), csrf_token: token } });
    } else if (path === "/api/projects" && request.method() === "GET") {
      projectReads += 1;
      await route.fulfill({ json: projects });
    } else if (path === "/api/auth/logout" && request.method() === "POST") {
      logoutTokens.push(request.headers()["x-csrf-token"] ?? "");
      await route.fulfill({ status: 503, json: { detail: "Logout outcome is unknown" } });
    } else await route.abort();
  });

  await page.goto("/?workspace=creator");
  await expect(page.getByText("Quiet Harbor")).toBeVisible();
  await page.getByRole("button", { name: "Sign out" }).click();
  await expect(page.getByRole("alert")).toContainText("could not be confirmed");
  await page.getByRole("button", { name: "Check sign-out status" }).click();
  await expect(page.getByRole("button", { name: "Continue with current session" })).toBeVisible();

  await page.getByRole("button", { name: "Continue with current session" }).click();
  await expect(page.getByRole("alert")).toContainText("changed while Projects were loading");
  await expect(page.getByText("Quiet Harbor")).toHaveCount(0);
  await expect(page.getByText("Amber Orchard")).toHaveCount(0);
  expect(sessionReads).toBe(5);
  expect(projectReads).toBe(2);
  expect(logoutTokens).toEqual(["csrf-original"]);

  await page.getByRole("button", { name: "Check sign-out status" }).click();
  await expect(page.getByRole("button", { name: "Sign out current session" })).toBeVisible();
  expect(sessionReads).toBe(6);
  expect(logoutTokens).toEqual(["csrf-original"]);
});

test("Continue checks replacement session after its retained expiry deadline", async ({ page }) => {
  let sessionReads = 0;
  let projectReads = 0;
  const logoutTokens: string[] = [];
  await page.addInitScript(() => {
    const nativeNow = Date.now.bind(Date);
    let offset = 0;
    Date.now = () => nativeNow() + offset;
    Object.assign(window, { advanceCreatorNowBy: (milliseconds: number) => { offset += milliseconds; } });
  });
  await page.route("**/api/**", async (route) => {
    const request = route.request();
    const path = new URL(request.url()).pathname;
    if (path === "/api/auth/session") {
      sessionReads += 1;
      const token = sessionReads <= 2 ? "csrf-original" : "csrf-replacement";
      const expiresAt = sessionReads <= 2
        ? new Date(Date.now() + 30_000).toISOString()
        : activeSession().expires_at;
      await route.fulfill({ json: { ...activeSession(), csrf_token: token, expires_at: expiresAt } });
    } else if (path === "/api/projects" && request.method() === "GET") {
      projectReads += 1;
      await route.fulfill({ json: projects });
    } else if (path === "/api/auth/logout" && request.method() === "POST") {
      logoutTokens.push(request.headers()["x-csrf-token"] ?? "");
      await route.fulfill({ status: 503, json: { detail: "Logout outcome is unknown" } });
    } else await route.abort();
  });

  await page.goto("/?workspace=creator");
  await expect(page.getByText("Quiet Harbor")).toBeVisible();
  await page.getByRole("button", { name: "Sign out" }).click();
  await expect(page.getByRole("alert")).toContainText("could not be confirmed");
  await page.getByRole("button", { name: "Check sign-out status" }).click();
  await expect(page.getByRole("button", { name: "Continue with current session" })).toBeVisible();
  await page.evaluate(() => {
    (window as Window & { advanceCreatorNowBy: (milliseconds: number) => void }).advanceCreatorNowBy(60_000);
  });

  await page.getByRole("button", { name: "Continue with current session" }).click();
  await expect(page.getByText("Quiet Harbor")).toBeVisible();
  expect(sessionReads).toBe(5);
  expect(projectReads).toBe(2);
  expect(logoutTokens).toEqual(["csrf-original"]);
});

test("confirmed logout clears the expiry message from a held request", async ({ page }) => {
  let releaseLogoutRoute: (() => void) | undefined;
  await page.clock.install();
  await page.route("**/api/**", async (route) => {
    const request = route.request();
    const path = new URL(request.url()).pathname;
    if (path === "/api/auth/session") {
      await route.fulfill({ json: { ...activeSession(), expires_at: new Date(Date.now() + 1500).toISOString() } });
    } else if (path === "/api/projects" && request.method() === "GET") {
      await route.fulfill({ json: projects });
    } else if (path === "/api/auth/logout" && request.method() === "POST") {
      await new Promise<void>((resolve) => { releaseLogoutRoute = resolve; });
      await route.fulfill({ status: 204 });
    } else await route.abort();
  });

  await page.goto("/?workspace=creator");
  await expect(page.getByText("Quiet Harbor")).toBeVisible();
  await page.getByRole("button", { name: "Sign out" }).click();
  await expect.poll(() => Boolean(releaseLogoutRoute)).toBe(true);
  await page.clock.runFor(1501);
  await expect(page.getByRole("alert")).toContainText("expired while sign out was still pending");
  releaseLogoutRoute?.();
  await expect(page.getByLabel("Owner password")).toBeVisible();
  await expect(page.getByRole("alert")).toHaveCount(0);
});

test("logout timeout and expiry stay fail-closed until explicit recovery", async ({ page }) => {
  let releaseLogoutRoute: (() => void) | undefined;
  let releaseStatusRoute: (() => void) | undefined;
  let logoutRequests = 0;
  let sessionReads = 0;
  let projectReads = 0;
  await page.clock.install();
  await page.route("**/api/**", async (route) => {
    const request = route.request();
    const path = new URL(request.url()).pathname;
    if (path === "/api/auth/session") {
      sessionReads += 1;
      if (sessionReads > 2) {
        await new Promise<void>((resolve) => { releaseStatusRoute = resolve; });
      }
      await route.fulfill({ json: { ...activeSession(), expires_at: new Date(Date.now() + 2000).toISOString() } });
    } else if (path === "/api/projects" && request.method() === "GET") {
      projectReads += 1;
      await route.fulfill({ json: projects });
    } else if (path === "/api/auth/logout" && request.method() === "POST") {
      logoutRequests += 1;
      if (logoutRequests > 1) {
        await route.fulfill({ status: 204 });
        return;
      }
      await new Promise<void>((resolve) => { releaseLogoutRoute = resolve; });
      try {
        await route.fulfill({ status: 204 });
      } catch {
        // The bounded client request is expected to abort before this route settles.
      }
    } else await route.abort();
  });

  await page.goto("/?workspace=creator");
  await expect(page.getByText("Quiet Harbor")).toBeVisible();
  const logoutFailed = page.waitForEvent("requestfailed", (request) =>
    new URL(request.url()).pathname === "/api/auth/logout" && request.method() === "POST",
  );
  await page.getByRole("button", { name: "Sign out" }).click();
  await expect.poll(() => Boolean(releaseLogoutRoute)).toBe(true);
  await page.clock.runFor(2001);
  await expect(page.getByRole("alert")).toContainText("expired while sign out was still pending");
  await expect(page.getByLabel("Owner password")).toHaveCount(0);
  await expect(page.getByText("Quiet Harbor")).toHaveCount(0);
  await expect(page.getByRole("link", { name: "Back to Studio" })).toHaveCount(0);
  await expect(page.getByRole("button", { name: "Check sign-out status" })).toHaveCount(0);
  await expect(page.getByRole("button", { name: "Retry sign out" })).toHaveCount(0);
  await page.clock.runFor(8000);
  await logoutFailed;
  await expect(page.getByRole("alert")).toContainText("Sign out could not be confirmed");
  await expect(page.getByText("Quiet Harbor")).toHaveCount(0);
  await expect(page.getByText("Amber Orchard")).toHaveCount(0);
  await expect(page.getByLabel("Owner password")).toHaveCount(0);
  expect(sessionReads).toBe(2);
  expect(projectReads).toBe(1);
  await page.getByRole("button", { name: "Check sign-out status" }).click();
  await expect.poll(() => Boolean(releaseStatusRoute)).toBe(true);
  await expect(page.getByRole("button", { name: "Check sign-out status" })).toBeDisabled();
  await expect(page.getByRole("button", { name: "Retry sign out" })).toHaveCount(0);
  releaseStatusRoute?.();
  await expect(page.getByRole("alert")).toContainText("selected session is still active");
  expect(sessionReads).toBe(3);
  await expect(page.getByText("Quiet Harbor")).toHaveCount(0);
  await expect(page.getByRole("button", { name: "Retry sign out" })).toBeEnabled();
  await page.getByRole("button", { name: "Retry sign out" }).click();
  await expect(page.getByLabel("Owner password")).toBeVisible();
  await expect(page.getByRole("alert")).toHaveCount(0);
  expect(logoutRequests).toBe(2);
  expect(await page.evaluate((key) => sessionStorage.getItem(key), selectionKey)).toBeNull();
  releaseLogoutRoute?.();
});

test("foreground check observes revocation from another tab and allows sign-in recovery", async ({ page }) => {
  let authenticated = true;
  await page.route("**/api/**", async (route) => {
    const request = route.request();
    const path = new URL(request.url()).pathname;
    if (path === "/api/auth/session") {
      await route.fulfill({ json: authenticated ? activeSession() : { authenticated: false } });
    } else if (path === "/api/projects" && request.method() === "GET") {
      await route.fulfill({ json: projects });
    } else if (path === "/api/auth/login" && request.method() === "POST") {
      authenticated = true;
      await route.fulfill({ status: 204 });
    } else await route.abort();
  });

  await page.goto("/?workspace=creator");
  await expect(page.getByText("Quiet Harbor")).toBeVisible();
  authenticated = false;
  await page.evaluate(() => window.dispatchEvent(new PageTransitionEvent("pageshow")));
  await expect(page.getByLabel("Owner password")).toBeVisible();
  await expect(page.getByText("Quiet Harbor")).toHaveCount(0);

  await page.getByLabel("Owner password").fill("fixture-password");
  await page.getByRole("button", { name: "Sign in" }).click();
  await expect(page.getByText("Quiet Harbor")).toBeVisible();
});

test("a delivered Project response from before logout cannot restore private names", async ({ page }) => {
  await page.addInitScript((lateProjects) => {
    const nativeFetch = window.fetch.bind(window);
    const testWindow = window as Window & {
      creatorLateProjectsDelivered?: boolean;
      creatorLateProjectsHandled?: boolean;
      creatorLateProjectJsonConsumed?: boolean;
      deliverLateProjectList?: () => void;
    };
    testWindow.creatorLateProjectsDelivered = false;
    testWindow.creatorLateProjectsHandled = false;
    testWindow.creatorLateProjectJsonConsumed = false;
    let deliver: (() => void) | undefined;
    testWindow.deliverLateProjectList = () => deliver?.();
    window.fetch = (input: RequestInfo | URL, init?: RequestInit) => {
      const url = new URL(input instanceof Request ? input.url : String(input), location.href);
      if (url.pathname === "/api/projects" && (init?.method ?? "GET") === "GET") {
        return new Promise<Response>((resolve) => {
          deliver = () => {
            testWindow.creatorLateProjectsDelivered = true;
            resolve({
              ok: true,
              status: 200,
              json: async () => {
                testWindow.creatorLateProjectJsonConsumed = true;
                return lateProjects;
              },
            } as unknown as Response);
            // The fetch continuation is queued first and handles the stale generation before this marker.
            queueMicrotask(() => { testWindow.creatorLateProjectsHandled = true; });
          };
        });
      }
      return nativeFetch(input, init);
    };
  }, projects);
  await page.route("**/api/auth/session", (route) => route.fulfill({ json: activeSession() }));
  await page.route("**/api/auth/logout", (route) => route.fulfill({ status: 204 }));

  await page.goto("/?workspace=creator");
  await expect(page.getByRole("button", { name: "Sign out" })).toBeVisible();
  await page.getByRole("button", { name: "Sign out" }).click();
  await expect(page.getByLabel("Owner password")).toBeVisible();
  await page.evaluate(() => {
    (window as Window & { deliverLateProjectList?: () => void }).deliverLateProjectList?.();
  });
  await page.waitForFunction(() => {
    const state = window as Window & {
      creatorLateProjectsDelivered?: boolean;
      creatorLateProjectsHandled?: boolean;
      creatorLateProjectJsonConsumed?: boolean;
    };
    return state.creatorLateProjectsDelivered === true &&
      state.creatorLateProjectsHandled === true &&
      state.creatorLateProjectJsonConsumed === false &&
      document.querySelector("#creator-password") !== null &&
      document.querySelectorAll(".creator-project").length === 0;
  });
  await expect(page.getByText("Amber Orchard")).toHaveCount(0);
  await expect(page.getByText("Quiet Harbor")).toHaveCount(0);
});

test("creator keyboard controls and both themes fit at supported widths", async ({ page }) => {
  await page.route("**/api/**", async (route) => {
    const path = new URL(route.request().url()).pathname;
    if (path === "/api/auth/session") await route.fulfill({ json: activeSession() });
    else if (path === "/api/projects") await route.fulfill({ json: projects });
    else await route.abort();
  });
  await page.goto("/?workspace=creator");

  for (const width of [390, 820, 1440]) {
    await page.setViewportSize({ width, height: 900 });
    const dimensions = await page.locator(".creator-workspace").evaluate((element) => ({
      scrollWidth: element.scrollWidth,
      clientWidth: element.clientWidth,
    }));
    expect(dimensions.scrollWidth).toBeLessThanOrEqual(dimensions.clientWidth);
    const modeButton = page.getByRole("button", { name: /Color mode/ });
    const signOutButton = page.getByRole("button", { name: "Sign out" });
    const studioLink = page.getByRole("link", { name: "Back to Studio" });
    for (const control of [modeButton, signOutButton, studioLink]) {
      const target = await control.boundingBox();
      expect(target?.width).toBeGreaterThanOrEqual(44);
      expect(target?.height).toBeGreaterThanOrEqual(44);
    }

    await modeButton.focus();
    await page.keyboard.press("Enter");
    await expect(page.locator(".creator-workspace")).toHaveAttribute("data-mode", "light");
    const lightDimensions = await page.locator(".creator-workspace").evaluate((element) => ({
      scrollWidth: element.scrollWidth,
      clientWidth: element.clientWidth,
    }));
    expect(lightDimensions.scrollWidth).toBeLessThanOrEqual(lightDimensions.clientWidth);
    await page.keyboard.press("Enter");
    await expect(page.locator(".creator-workspace")).toHaveAttribute("data-mode", "dark");
    const darkDimensions = await page.locator(".creator-workspace").evaluate((element) => ({
      scrollWidth: element.scrollWidth,
      clientWidth: element.clientWidth,
    }));
    expect(darkDimensions.scrollWidth).toBeLessThanOrEqual(darkDimensions.clientWidth);
    await page.keyboard.press("Tab");
    await expect(signOutButton).toBeFocused();
    await page.keyboard.press("Tab");
    await expect(studioLink).toBeFocused();
  }
});

test("an expired session clears Project names before asking the owner to sign in", async ({ page }) => {
  await page.route("**/api/**", async (route) => {
    const path = new URL(route.request().url()).pathname;
    if (path === "/api/auth/session") {
      await route.fulfill({ json: { ...activeSession(), expires_at: new Date(Date.now() + 1500).toISOString() } });
    } else if (path === "/api/projects") await route.fulfill({ json: projects });
    else await route.abort();
  });
  await page.goto("/?workspace=creator");
  await expect(page.getByText("Amber Orchard")).toBeVisible();
  await expect(page.getByLabel("Owner password")).toBeVisible({ timeout: 3000 });
  await expect(page.getByText("Amber Orchard")).toHaveCount(0);
  await expect(page.getByText("Quiet Harbor")).toHaveCount(0);
});

test("foreground recheck failures hide cached Projects and require a bounded manual retry", async ({ page }) => {
  let sessionReads = 0;
  await page.route("**/api/**", async (route) => {
    const path = new URL(route.request().url()).pathname;
    if (path === "/api/auth/session") {
      sessionReads += 1;
      if (sessionReads === 3) await route.fulfill({ status: 503, json: { detail: "Session read unavailable" } });
      else await route.fulfill({ json: activeSession() });
    } else if (path === "/api/projects") await route.fulfill({ json: projects });
    else await route.abort();
  });

  await page.goto("/?workspace=creator");
  await expect(page.getByText("Amber Orchard")).toBeVisible();
  await page.evaluate(() => window.dispatchEvent(new PageTransitionEvent("pageshow")));
  await expect(page.getByRole("alert")).toContainText("Session read unavailable");
  await expect(page.getByText("Amber Orchard")).toHaveCount(0);
  await expect(page.getByRole("button", { name: "Sign out" })).toBeVisible();
  expect(sessionReads).toBe(3);

  await page.getByRole("button", { name: "Retry" }).click();
  await expect(page.getByText("Amber Orchard")).toBeVisible();
  expect(sessionReads).toBe(5);
});

test("known session expiry still clears data while a foreground check is held", async ({ page }) => {
  let sessionReads = 0;
  let releaseRecheck: (() => void) | undefined;
  let settleRecheck: (() => void) | undefined;
  const recheckSettled = new Promise<void>((resolve) => { settleRecheck = resolve; });
  await page.route("**/api/**", async (route) => {
    const path = new URL(route.request().url()).pathname;
    if (path === "/api/auth/session") {
      sessionReads += 1;
      if (sessionReads > 2) {
        await new Promise<void>((resolve) => { releaseRecheck = resolve; });
        try {
          await route.fulfill({ json: activeSession() });
        } catch {
          // The retained expiry can cancel this foreground check first.
        } finally {
          settleRecheck?.();
        }
      } else {
        await route.fulfill({ json: { ...activeSession(), expires_at: new Date(Date.now() + 1800).toISOString() } });
      }
    } else if (path === "/api/projects") await route.fulfill({ json: projects });
    else await route.abort();
  });

  await page.goto("/?workspace=creator");
  await expect(page.getByText("Amber Orchard")).toBeVisible();
  await page.evaluate(() => window.dispatchEvent(new PageTransitionEvent("pageshow")));
  await expect.poll(() => Boolean(releaseRecheck)).toBe(true);
  await expect(page.getByLabel("Owner password")).toBeVisible({ timeout: 4000 });
  await expect(page.getByText("Amber Orchard")).toHaveCount(0);
  releaseRecheck?.();
  await recheckSettled;
  await expect(page.getByText("Amber Orchard")).toHaveCount(0);
});

test("a held initial session check reaches a retryable timeout", async ({ page }) => {
  let releaseSession: (() => void) | undefined;
  let settleSession: (() => void) | undefined;
  const sessionRouteSettled = new Promise<void>((resolve) => { settleSession = resolve; });
  let projectReads = 0;
  await page.clock.install();
  await page.route("**/api/**", async (route) => {
    const path = new URL(route.request().url()).pathname;
    if (path === "/api/auth/session") {
      await new Promise<void>((resolve) => { releaseSession = resolve; });
      try {
        await route.fulfill({ json: activeSession() });
      } catch {
        // The timeout should abort the pending request before this route is released.
      } finally {
        settleSession?.();
      }
    } else if (path === "/api/projects") {
      projectReads += 1;
      await route.fulfill({ json: projects });
    } else await route.abort();
  });

  await page.goto("/?workspace=creator");
  await expect.poll(() => Boolean(releaseSession)).toBe(true);
  await page.clock.runFor(10_001);
  await expect(page.getByRole("alert")).toContainText("session check timed out");
  await expect(page.getByRole("button", { name: "Retry" })).toBeVisible();
  expect(projectReads).toBe(0);
  releaseSession?.();
  await sessionRouteSettled;
});

test("malformed foreground expiry retains the safety deadline and withholds Projects", async ({ page }) => {
  let sessionReads = 0;
  let projectReads = 0;
  let releaseRecheck: (() => void) | undefined;
  await page.route("**/api/**", async (route) => {
    const path = new URL(route.request().url()).pathname;
    if (path === "/api/auth/session") {
      sessionReads += 1;
      if (sessionReads <= 2) {
        await route.fulfill({ json: { ...activeSession(), expires_at: new Date(Date.now() + 30_000).toISOString() } });
      } else {
        await new Promise<void>((resolve) => { releaseRecheck = resolve; });
        await route.fulfill({ json: { ...activeSession(), expires_at: "not-an-expiry" } });
      }
    } else if (path === "/api/projects") {
      projectReads += 1;
      await route.fulfill({ json: projects });
    } else await route.abort();
  });

  await page.goto("/?workspace=creator");
  await expect(page.getByText("Amber Orchard")).toBeVisible();
  await page.evaluate(() => window.dispatchEvent(new PageTransitionEvent("pageshow")));
  await expect.poll(() => Boolean(releaseRecheck)).toBe(true);
  releaseRecheck?.();
  await expect(page.getByRole("alert")).toContainText("expiry could not be checked");
  await expect(page.getByText("Amber Orchard")).toHaveCount(0);
  await expect(page.getByText("Quiet Harbor")).toHaveCount(0);
  expect(projectReads).toBe(1);
  await expect(page.getByRole("button", { name: "Sign out" })).toBeVisible();
});

test("blocked color storage keeps the theme toggle usable and explains the reset", async ({ page }) => {
  await page.addInitScript(() => {
    const original = Storage.prototype.setItem;
    Storage.prototype.setItem = function (key: string, value: string) {
      if (key === "media-generation.creator.color-mode") throw new DOMException("Blocked", "SecurityError");
      return original.call(this, key, value);
    };
  });
  await page.route("**/api/**", async (route) => {
    const path = new URL(route.request().url()).pathname;
    if (path === "/api/auth/session") await route.fulfill({ json: activeSession() });
    else if (path === "/api/projects") await route.fulfill({ json: projects });
    else await route.abort();
  });
  await page.goto("/?workspace=creator");
  await page.getByRole("button", { name: /Color mode/ }).click();
  await expect(page.locator(".creator-workspace")).toHaveAttribute("data-mode", "light");
  await expect(page.getByRole("status")).toContainText("will reset when you leave");
});

test("missing, repeated, and unknown opt-ins keep the Studio entry", async ({ page }) => {
  await page.route("**/api/**", async (route) => {
    const path = new URL(route.request().url()).pathname;
    if (path === "/api/auth/session") await route.fulfill({ json: { authenticated: false } });
    else await route.abort();
  });
  for (const path of ["/", "/?workspace=creator&workspace=creator", "/?workspace=other"]) {
    await page.goto(path);
    await expect(page.getByRole("heading", { name: "Media Generation Studio" })).toBeVisible();
    await expect(page.locator(".creator-workspace")).toHaveCount(0);
  }
});
