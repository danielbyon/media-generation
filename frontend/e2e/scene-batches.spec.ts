import { randomUUID } from "node:crypto";
import { readFileSync } from "node:fs";
import { join } from "node:path";
import { expect, test, type Page, type Route } from "@playwright/test";
import type { SceneEnvelope, SceneGenerationReceipt } from "../src/sceneApi";

type Slot = SceneGenerationReceipt & {
  slot_id: string;
  ordinal: number;
  job_id: string;
  attempt_id: string | null;
};
test.beforeEach(async ({ page, baseURL }) => {
  const origin = new URL(baseURL!).origin;
  await page.route("**/*", async (route) => {
    if (new URL(route.request().url()).origin !== origin) return route.abort("blockedbyclient");
    await route.continue();
  });
});

type Batch = {
  batch_id: string;
  project_id: string;
  operation_key: string;
  slots: Slot[];
};

async function manualScenes(page: Page) {
  await page.goto("/");
  await page.getByLabel("Owner password").fill(process.env.E2E_OWNER_PASSWORD!);
  await page.getByRole("button", { name: "Sign in" }).click();
  const name = `Manual batch ${randomUUID()}`;
  await page.getByLabel("Project name").fill(name);
  const created = page.waitForResponse((response) =>
    response.request().method() === "POST" && new URL(response.url()).pathname === "/api/projects");
  await page.getByRole("button", { name: "Create Project" }).click();
  const project = await (await created).json() as { project_id: string };
  await expect(page.getByRole("heading", { name })).toBeVisible();

  const characterName = `Mew ${randomUUID()}`;
  await page.getByLabel("Character name").fill(characterName);
  await page.getByRole("button", { name: "Add attribute" }).click();
  await page.getByLabel("Attribute key 1").fill("Species");
  await page.getByLabel("Attribute value 1").fill("Fox");
  await page.getByLabel("Choose image").setInputFiles({
    name: "batch-reference.png", mimeType: "image/png",
    buffer: readFileSync(join(process.env.E2E_DATA_ROOT!, "reference.png")),
  });
  let uploadResponse = page.waitForResponse((response) =>
    response.request().method() === "POST" &&
    new URL(response.url()).pathname === `/api/projects/${project.project_id}/reference-imports`,
  );
  await page.getByRole("button", { name: "Upload reference" }).click();
  let response = await uploadResponse;
  if (response.status() === 503 && response.headers()["retry-after"] === "1") {
    const checkStatus = page.getByRole("button", { name: "Check status" });
    await expect(checkStatus).toBeEnabled();
    await checkStatus.click();
    await expect(page.getByRole("button", { name: "Retry import" })).toBeEnabled();
    uploadResponse = page.waitForResponse((item) =>
      item.request().method() === "POST" &&
      new URL(item.url()).pathname === `/api/projects/${project.project_id}/reference-imports`,
    );
    await page.getByRole("button", { name: "Retry import" }).click();
    response = await uploadResponse;
  }
  expect(response.status()).toBe(201);
  await expect(page.getByRole("status").filter({ hasText: "Imported batch-reference.png." })).toBeVisible();
  await page.locator('input[aria-label^="Use reference "]').first().check();
  await page.locator('input[aria-label^="Use reference "]').first().check();
  await page.getByRole("button", { name: "Create character" }).click();
  await expect(page.getByRole("region", { name: characterName })
    .getByRole("button", { name: "Save new revision" })).toBeVisible();

  const scenes = page.getByRole("region", { name: "Scenes" });
  await scenes.getByRole("combobox", { name: "Character", exact: true })
    .selectOption({ label: characterName });
  const envelopes: SceneEnvelope[] = [];
  for (const activity of ["walking beside a river", "resting under a tree"]) {
    if (envelopes.length) {
      await page.getByRole("complementary", { name: "Saved Scenes" })
        .getByLabel("Saved Scenes").selectOption("");
    }
    await scenes.getByLabel("Activity", { exact: true }).fill(activity);
    const saved = page.waitForResponse((response) =>
      response.request().method() === "POST" &&
      /\/api\/projects\/[^/]+\/scenes$/.test(new URL(response.url()).pathname));
    await scenes.getByRole("button", { name: "Save Revision" }).click();
    const response = await saved;
    expect(response.status()).toBe(201);
    envelopes.push(await response.json() as SceneEnvelope);
  }
  return { projectId: project.project_id, envelopes, projectName: name };
}

async function selectCards(page: Page, envelopes: SceneEnvelope[]) {
  for (const { revision } of envelopes) {
    const checkbox = page.getByTestId(`batch-select-${revision.revision_id}`);
    await expect(checkbox).toHaveAccessibleName(`Select Scene ${revision.scene_id} revision ${revision.revision_number}`);
    await expect(checkbox).not.toBeChecked();
    await checkbox.focus();
    await page.keyboard.press("Space");
    await expect(checkbox).toBeChecked();
    await expect(checkbox).toBeFocused();
  }
}

function batchPath(projectId: string) {
  return `/api/projects/${projectId}/generation-batches`;
}

function queuedReceipt(batch: Batch): Batch {
  const stale = structuredClone(batch);
  for (const slot of stale.slots) {
    Object.assign(slot, {
      status: "queued", execution_status: "queued", dispatch_state: "waiting",
      artifact_id: null, settled: false, failure: null, failure_class: null,
    });
  }
  return stale;
}

async function admittedBatch(page: Page, projectId: string) {
  const response = page.waitForResponse((item) =>
    item.request().method() === "POST" &&
    new URL(item.url()).pathname === batchPath(projectId));
  await page.getByTestId("batch-submit").click();
  const accepted = await response;
  expect(accepted.ok()).toBe(true);
  expect(accepted.request().headers()["idempotency-key"]).toBeTruthy();
  return { batch: await accepted.json() as Batch, request: accepted.request() };
}

test("batch history polls actively after local admission and idles after settlement", async ({ page }) => {
  let listReads = 0;
  let readsInFlight = 0;
  const readOrdinals = new WeakMap<object, number>();
  const pendingReads = new WeakSet<object>();
  const isBatchHistoryRead = (request: { method(): string; url(): string }) =>
    request.method() === "GET" && new URL(request.url()).pathname.endsWith("/generation-batches");
  page.on("request", (request) => {
    if (!isBatchHistoryRead(request)) return;
    readOrdinals.set(request, listReads++);
    pendingReads.add(request);
    readsInFlight += 1;
  });
  const finishRead = (request: object) => {
    if (pendingReads.delete(request)) readsInFlight -= 1;
  };
  page.on("requestfinished", finishRead);
  page.on("requestfailed", finishRead);

  await page.clock.install();
  const { projectId, envelopes } = await manualScenes(page);
  let initialAdmission: Batch | null = null;
  let keepHistoryQueued = true;
  await page.route(`**${batchPath(projectId)}`, async (route) => {
    if (route.request().method() === "GET" && initialAdmission !== null && keepHistoryQueued) {
      const response = await route.fetch();
      const body = await response.json() as { batches: Batch[] };
      return route.fulfill({ response, json: {
        ...body,
        batches: body.batches.map((batch) => batch.batch_id === initialAdmission!.batch_id
          ? queuedReceipt(initialAdmission!)
          : batch),
      } });
    }
    if (route.request().method() !== "POST") return route.continue();
    const response = await route.fetch();
    const batch = await response.json() as Batch;
    initialAdmission = queuedReceipt(batch);
    return route.fulfill({ response, json: initialAdmission });
  });
  await page.clock.pauseAt(new Date(Date.now() + 1_000));
  await expect.poll(() => readsInFlight).toBe(0);
  await page.evaluate((path) => {
    type PollTimer = { readSerial: number | null; delay: number; fired: boolean; cleared: boolean };
    type Audit = { readSerial: number; pendingRead: number | null; events: PollTimer[] };
    const target = window as Window & { __batchPollAudit?: Audit };
    const audit: Audit = { readSerial: 0, pendingRead: null, events: [] };
    target.__batchPollAudit = audit;

    const nativeFetch = window.fetch.bind(window);
    window.fetch = (async (input: RequestInfo | URL, init?: RequestInit) => {
      const request = input instanceof Request ? input : null;
      const url = new URL(request?.url ?? String(input), window.location.href);
      const method = (init?.method ?? request?.method ?? "GET").toUpperCase();
      const response = await nativeFetch(input, init);
      if (method === "GET" && url.pathname === path) {
        const readSerial = ++audit.readSerial;
        const originalJson = response.json.bind(response);
        response.json = async () => {
          const body = await originalJson();
          audit.pendingRead = readSerial;
          return body;
        };
      }
      return response;
    }) as typeof window.fetch;

    const nativeSetTimeout = window.setTimeout.bind(window);
    const nativeClearTimeout = window.clearTimeout.bind(window);
    const timerEvents = new Map<number, PollTimer>();
    window.setTimeout = ((handler: TimerHandler, timeout?: number, ...args: unknown[]) => {
      const delay = Number(timeout ?? 0);
      const event = delay === 1_000 || delay === 10_000
        ? { readSerial: audit.pendingRead, delay, fired: false, cleared: false }
        : null;
      let wrapped = handler;
      let handle = 0;
      if (event && typeof handler === "function") {
        wrapped = ((...callbackArgs: unknown[]) => {
          event.fired = true;
          timerEvents.delete(handle);
          return (handler as (...values: unknown[]) => void)(...callbackArgs);
        }) as TimerHandler;
      }
      handle = nativeSetTimeout(wrapped, timeout, ...args) as number;
      if (event) {
        audit.events.push(event);
        timerEvents.set(handle, event);
        if (event.readSerial !== null) audit.pendingRead = null;
      }
      return handle;
    }) as typeof window.setTimeout;
    window.clearTimeout = ((handle?: number) => {
      if (handle === undefined) return;
      const event = timerEvents.get(handle);
      if (event) event.cleared = true;
      timerEvents.delete(handle);
      nativeClearTimeout(handle);
    }) as typeof window.clearTimeout;
  }, batchPath(projectId));

  const timerForRead = async (readSerial: number) => {
    await page.waitForFunction((serial) => {
      const audit = (window as Window & { __batchPollAudit?: {
        events: Array<{ readSerial: number | null }>;
      } }).__batchPollAudit;
      return audit?.events.some((event) => event.readSerial === serial) ?? false;
    }, readSerial);
    return page.evaluate((serial) => {
      const audit = (window as Window & { __batchPollAudit?: {
        events: Array<{ readSerial: number | null; delay: number; fired: boolean; cleared: boolean }>;
      } }).__batchPollAudit;
      const index = audit?.events.findIndex((event) => event.readSerial === serial) ?? -1;
      return index < 0 ? null : { index, ...audit!.events[index] };
    }, readSerial);
  };

  await selectCards(page, envelopes);
  let expectedReadSerial = await page.evaluate(() =>
    (window as Window & { __batchPollAudit?: { readSerial: number } }).__batchPollAudit?.readSerial ?? 0);
  const timerBaseline = await page.evaluate(() =>
    (window as Window & { __batchPollAudit?: { events: unknown[] } }).__batchPollAudit?.events.length ?? 0);
  const submitted = page.waitForResponse((response) =>
    response.request().method() === "POST" &&
    new URL(response.url()).pathname === batchPath(projectId));
  await page.getByTestId("batch-submit").click();
  const postResponse = await submitted;
  expect(postResponse.ok()).toBe(true);
  expect(postResponse.request().headers()["idempotency-key"]).toBeTruthy();
  const accepted = await postResponse.json() as Batch;
  const history = page.getByTestId("batch-history");
  for (const slot of accepted.slots) {
    const card = history.getByTestId("batch-slot-" + slot.slot_id);
    await expect(card).toBeVisible();
    await expect(history.getByTestId(`batch-slot-status-${slot.slot_id}`)).toHaveText(/^(queued|running)$/);
  }

  await page.waitForFunction((baseline) => {
    const audit = (window as Window & { __batchPollAudit?: {
      events: Array<{ readSerial: number | null; delay: number; cleared: boolean }>;
    } }).__batchPollAudit;
    return audit?.events.some((event, index) =>
      index >= baseline && event.readSerial === null && event.delay === 1_000 && !event.cleared) ?? false;
  }, timerBaseline);
  const activeWake = await page.evaluate((baseline) => {
    const audit = (window as Window & { __batchPollAudit?: {
      events: Array<{ readSerial: number | null; delay: number; fired: boolean; cleared: boolean }>;
    } }).__batchPollAudit;
    const index = audit?.events.findIndex((event, eventIndex) =>
      eventIndex >= baseline && event.readSerial === null && event.delay === 1_000 && !event.cleared) ?? -1;
    return index < 0 ? null : { index, ...audit!.events[index] };
  }, timerBaseline);
  expect(activeWake).not.toBeNull();
  const firstReadOrdinal = listReads;
  const firstRead = page.waitForResponse((response) =>
    isBatchHistoryRead(response.request()) && readOrdinals.get(response.request()) === firstReadOrdinal);
  expect(activeWake?.fired).toBe(false);
  await page.clock.runFor(1_000);
  const firstResponse = await firstRead;
  keepHistoryQueued = false;
  expect(listReads).toBe(firstReadOrdinal + 1);
  expect(await page.evaluate((index) =>
    (window as Window & { __batchPollAudit?: { events: Array<{ fired: boolean }> } })
      .__batchPollAudit?.events[index]?.fired, activeWake!.index)).toBe(true);

  let response = firstResponse;
  let nextOrdinal = firstReadOrdinal + 1;
  let settledTimer: { index: number; readSerial: number | null; delay: number; fired: boolean; cleared: boolean } | null = null;
  for (let attempt = 0; attempt < 6; attempt += 1) {
    expectedReadSerial += 1;
    const body = await response.json() as { batches: Batch[] };
    const current = body.batches.find((batch) => batch.batch_id === accepted.batch_id);
    expect(current).toBeDefined();
    const batch = current!;
    for (const slot of batch.slots) {
      const card = history.getByTestId("batch-slot-" + slot.slot_id);
      await expect(card).toBeVisible();
      if (slot.settled) await expect(card).toContainText(/succeeded/i);
      else await expect(card).toContainText(/queued|running/i);
    }
    const readSerial = expectedReadSerial;
    await page.waitForFunction((serial) => {
      const audit = (window as Window & { __batchPollAudit?: { readSerial: number } }).__batchPollAudit;
      return (audit?.readSerial ?? 0) >= serial;
    }, readSerial);
    const timer = await timerForRead(readSerial);
    expect(timer?.readSerial).toBe(readSerial);
    if (batch.slots.every((slot) => slot.settled === true)) {
      expect(batch.slots.every((slot) => slot.execution_status === "succeeded")).toBe(true);
      expect(timer?.delay).toBe(10_000);
      settledTimer = timer;
      break;
    }
    expect(timer?.delay).toBe(1_000);
    expect(timer?.fired).toBe(false);
    const request = page.waitForResponse((next) =>
      isBatchHistoryRead(next.request()) && readOrdinals.get(next.request()) === nextOrdinal);
    await page.clock.runFor(1_000);
    response = await request;
    expect(listReads).toBe(nextOrdinal + 1);
    expect(await page.evaluate((index) =>
      (window as Window & { __batchPollAudit?: { events: Array<{ fired: boolean }> } })
        .__batchPollAudit?.events[index]?.fired, timer!.index)).toBe(true);
    nextOrdinal += 1;
  }
  expect(settledTimer).not.toBeNull();
  const idleReadOrdinal = listReads;
  const idleRead = page.waitForResponse((response) =>
    isBatchHistoryRead(response.request()) && readOrdinals.get(response.request()) === idleReadOrdinal);
  await page.clock.runFor(9_999);
  expect(await page.evaluate((index) =>
    (window as Window & { __batchPollAudit?: { events: Array<{ fired: boolean }> } })
      .__batchPollAudit?.events[index]?.fired, settledTimer!.index)).toBe(false);
  await page.clock.runFor(1);
  const idleResponse = await idleRead;
  expect(listReads).toBe(idleReadOrdinal + 1);
  expect(await page.evaluate((index) =>
    (window as Window & { __batchPollAudit?: { events: Array<{ fired: boolean }> } })
      .__batchPollAudit?.events[index]?.fired, settledTimer!.index)).toBe(true);
  const finalBody = await idleResponse.json() as { batches: Batch[] };
  const finalBatch = finalBody.batches.find((batch) => batch.batch_id === accepted.batch_id);
  expect(finalBatch?.slots.every((slot) => slot.settled === true)).toBe(true);
  for (const slot of finalBatch?.slots ?? []) {
    await expect(history.getByTestId("batch-slot-" + slot.slot_id)).toContainText(/succeeded/i);
  }
});

test("keeps batch history active cadence after a transient read failure", async ({ page }) => {
  const { projectId, envelopes } = await manualScenes(page);
  await page.clock.install();
  let postAccepted = false;
  let failedActiveRead = false;
  let listReads = 0;
  await page.route(`**${batchPath(projectId)}`, async (route) => {
    const request = route.request();
    if (request.method() === "GET") {
      listReads += 1;
      if (postAccepted && !failedActiveRead) {
        failedActiveRead = true;
        await route.fulfill({ status: 503, json: { detail: "History temporarily unavailable" } });
        return;
      }
    }
    await route.continue();
  });
  await selectCards(page, envelopes);
  const submitted = page.waitForResponse((response) =>
    response.request().method() === "POST" && new URL(response.url()).pathname === batchPath(projectId));
  await page.getByTestId("batch-submit").click();
  const accepted = await submitted;
  expect(accepted.ok()).toBe(true);
  const { slots } = await accepted.json() as Batch;
  postAccepted = true;
  const history = page.getByTestId("batch-history");
  for (const slot of slots) {
    await expect(history.getByTestId(`batch-slot-${slot.slot_id}`)).toBeVisible();
  }
  const countBeforeFailure = listReads;
  await page.clock.runFor(1_001);
  await expect.poll(() => failedActiveRead).toBe(true);
  const countAfterFailure = listReads;
  expect(countAfterFailure).toBe(countBeforeFailure + 1);
  await page.clock.runFor(1_001);
  await expect.poll(() => listReads).toBe(countAfterFailure + 1);
  await expect(history.getByTestId(`batch-slot-${slots[0].slot_id}`)).toContainText(/succeeded/i);
});

test("stale idle batch response cannot reset an active wake cadence", async ({ page }) => {
  let requestedProjectId: string | null = null;
  let releaseIdle = () => {};
  let markIdleHeld = () => {};
  let releaseFailure = () => {};
  let markFailureHeld = () => {};
  const idleGate = new Promise<void>((resolve) => { releaseIdle = resolve; });
  const idleHeld = new Promise<void>((resolve) => { markIdleHeld = resolve; });
  const failureGate = new Promise<void>((resolve) => { releaseFailure = resolve; });
  const failureHeld = new Promise<void>((resolve) => { markFailureHeld = resolve; });
  let reads = 0;
  await page.clock.install();
  await page.route("**/api/projects", async (route) => {
    if (route.request().method() !== "POST") return route.continue();
    const response = await route.fetch();
    requestedProjectId = ((await response.json()) as { project_id: string }).project_id;
    return route.fulfill({ response });
  });
  await page.route("**/api/projects/*/generation-batches", async (route) => {
    if (route.request().method() !== "GET") return route.continue();
    const match = /^\/api\/projects\/([^/]+)\/generation-batches$/.exec(
      new URL(route.request().url()).pathname,
    );
    if (!match) return route.continue();
    if (match[1] !== requestedProjectId) return route.continue();
    reads += 1;
    if (reads === 1) {
      const response = await route.fetch();
      expect(response.ok()).toBe(true);
      expect(await response.json()).toEqual({ batches: [] });
      markIdleHeld();
      await idleGate;
      return route.fulfill({ response });
    }
    if (reads === 2) { markFailureHeld(); await failureGate; }
    if (reads === 2) return route.fulfill({ status: 503, json: { detail: "History temporarily unavailable" } });
    return route.continue();
  });
  const { projectId, envelopes } = await manualScenes(page);
  expect(requestedProjectId).toBe(projectId);
  await idleHeld;
  await selectCards(page, envelopes);
  const response = page.waitForResponse((item) => item.request().method() === "POST" &&
    new URL(item.url()).pathname === batchPath(projectId));
  await page.getByTestId("batch-submit").click();
  const accepted = await response;
  expect(accepted.ok()).toBe(true);
  const batch = await accepted.json() as Batch;
  await expect(page.getByTestId(`batch-slot-${batch.slots[0].slot_id}`)).toBeVisible();
  await page.clock.runFor(1_001);
  expect(reads).toBe(1);
  const staleIdleResponse = page.waitForResponse((item) =>
    item.request().method() === "GET" && new URL(item.url()).pathname === batchPath(projectId));
  releaseIdle();
  expect(await (await staleIdleResponse).json()).toEqual({ batches: [] });
  const activeFailureResponse = page.waitForResponse((item) =>
    item.request().method() === "GET" && new URL(item.url()).pathname === batchPath(projectId) &&
    item.status() === 503);
  const failureAdvance = page.clock.runFor(1_001);
  await failureHeld;
  releaseFailure();
  expect((await activeFailureResponse).status()).toBe(503);
  await failureAdvance;
  const activeRetryResponse = page.waitForResponse((item) =>
    item.request().method() === "GET" && new URL(item.url()).pathname === batchPath(projectId) &&
    item.status() !== 503);
  await page.clock.runFor(1_001);
  expect((await activeRetryResponse).ok()).toBe(true);
  expect(reads).toBe(3);
  await expect(page.getByTestId(`batch-slot-${batch.slots[0].slot_id}`)).toContainText(/succeeded/i);
});

test("manual selection publishes independent outputs and reloads durable batch history", async ({ page }) => {
  const { projectId, envelopes } = await manualScenes(page);
  let submissions = 0;
  let sceneMutations = 0;
  page.on("request", (request) => {
    if (request.method() !== "POST") return;
    const path = new URL(request.url()).pathname;
    if (path === batchPath(projectId)) submissions += 1;
    if (/\/scenes(?:\/[^/]+\/revisions)?$/.test(path)) sceneMutations += 1;
  });
  await selectCards(page, envelopes);
  const exactPrompt = 'Manual batch: Café 雪\n"river" \\ path';
  await page.getByTestId(`batch-override-${envelopes[0].revision.revision_id}`).fill(exactPrompt);
  const { batch, request } = await admittedBatch(page, projectId);
  expect(request.postDataJSON().items).toEqual(envelopes.map((envelope, ordinal) => ({
    scene_id: envelope.scene.scene_id,
    scene_revision_id: envelope.revision.revision_id,
    preview_digest: envelope.preview_digest,
    prompt_override: ordinal === 0 ? exactPrompt : null,
    seed: null, width: 64, height: 64,
  })));
  expect(batch.slots).toHaveLength(2);
  expect(batch.slots.map((slot) => slot.ordinal)).toEqual(
    [...batch.slots.map((slot) => slot.ordinal)].sort((a, b) => a - b),
  );
  const history = page.getByTestId("batch-history");
  await expect(history).toBeVisible();
  const liveStatus = history.getByTestId("batch-live-status");
  await expect(liveStatus).toHaveAttribute("aria-live", "polite");
  await expect(liveStatus).toHaveAttribute("aria-atomic", "true");
  for (const slot of batch.slots) {
    const card = page.getByTestId(`batch-slot-${slot.slot_id}`);
    await expect(card).toContainText(/succeeded/i);
    const image = card.getByRole("img");
    await expect(image).toBeVisible();
    await expect.poll(() => image.evaluate((element) =>
      (element as HTMLImageElement).complete && (element as HTMLImageElement).naturalWidth > 0,
    )).toBe(true);
    await expect(card.getByTestId(`job-cancel-${slot.job_id}`)).toBeDisabled();
  }
  const beforeReload = await page.request.get(`${batchPath(projectId)}/${batch.batch_id}`);
  expect(beforeReload.ok()).toBe(true);
  const published = await beforeReload.json() as Batch;
  expect(published.slots.every((slot) => slot.artifact_id && slot.settled)).toBe(true);
  await page.reload();
  for (const slot of published.slots) {
    await expect(page.getByTestId(`batch-slot-${slot.slot_id}`)).toContainText(/succeeded/i);
  }
  expect(submissions).toBe(1);
  expect(sceneMutations).toBe(0);
  const session = await (await page.request.get("/api/auth/session")).json();
  // Publication wins the cancellation race; a direct call must preserve its output.
  for (const slot of published.slots) {
    const response = await page.request.post(
      `/api/projects/${projectId}/generation-jobs/${slot.job_id}/cancel`, {
        headers: { Origin: new URL(page.url()).origin, "X-CSRF-Token": session.csrf_token },
        data: { attempt_id: slot.attempt_id, execution_status: slot.execution_status },
      });
    expect(response.status()).toBe(200);
    const cancellation = await response.json() as SceneGenerationReceipt;
    expect(cancellation.execution_status).toBe("succeeded");
    expect(cancellation.cancellation_state).toBe("too_late");
    expect(cancellation.artifact_id).toBe(slot.artifact_id);
  }
  const afterCancel = await (await page.request.get(
    `${batchPath(projectId)}/${batch.batch_id}`,
  )).json() as Batch;
  expect(afterCancel.slots.map((slot) => [slot.job_id, slot.artifact_id, slot.execution_status]))
    .toEqual(published.slots.map((slot) => [slot.job_id, slot.artifact_id, slot.execution_status]));
  for (const envelope of envelopes) {
    const current = await (await page.request.get(
      `/api/projects/${projectId}/scenes/${envelope.scene.scene_id}`,
    )).json() as SceneEnvelope;
    expect(current.revision).toEqual(envelope.revision);
  }
});

test("late queued admission response keeps the newer published receipt", async ({ page }) => {
  const { projectId, envelopes } = await manualScenes(page);
  await selectCards(page, envelopes);
  let releaseResponse = () => {};
  let markResponseReady = () => {};
  const held = new Promise<void>((resolve) => { releaseResponse = resolve; });
  const responseReady = new Promise<void>((resolve) => { markResponseReady = resolve; });
  let staleReceipt: Batch | null = null;
  let newerHistorySeen = false;
  let releaseLaterHistory = () => {};
  const laterHistoryHeld = new Promise<void>((resolve) => { releaseLaterHistory = resolve; });
  await page.route(`**${batchPath(projectId)}`, async (route) => {
    if (route.request().method() !== "POST") {
      const response = await route.fetch();
      if (!staleReceipt) return route.fulfill({ response });
      if (newerHistorySeen) {
        await laterHistoryHeld;
        return route.fulfill({ response });
      }
      const history = await response.json() as { batches: Batch[] };
      const current = history.batches.find((item) => item.batch_id === staleReceipt?.batch_id);
      if (!current || current.slots[0]?.execution_status !== "succeeded" || !current.slots[1]) {
        return route.fulfill({ response });
      }
      const visible = current.slots[1];
      current.slots[1] = {
        slot_id: visible.slot_id, ordinal: visible.ordinal, job_id: visible.job_id,
        attempt_id: null, status: "unresolved", execution_status: "unresolved",
        durable_admission: true, project_id: projectId, operation_key: visible.operation_key,
        receipt_unresolved: true, can_cancel: false, can_retry: false, can_prioritize: false,
        control_reason: "This slot receipt needs reconciliation.",
        actionable_reason: "Refresh this batch receipt after reconciliation.",
      };
      newerHistorySeen = true;
      return route.fulfill({ response, json: history });
    }
    const response = await route.fetch();
    staleReceipt = await response.json() as Batch;
    markResponseReady();
    await held;
    const stale = JSON.parse(JSON.stringify(staleReceipt)) as Batch;
    for (const slot of stale.slots) {
      Object.assign(slot, {
        status: "queued", execution_status: "queued", dispatch_state: "waiting",
        artifact_id: null, settled: false, failure: null, failure_class: null,
      });
    }
    const reverseSlot = stale.slots[0];
    Object.assign(reverseSlot, {
      status: "unresolved", execution_status: "unresolved", receipt_unresolved: true,
      can_cancel: false, can_retry: false, can_prioritize: false,
      control_reason: "This slot receipt needs reconciliation.",
      actionable_reason: "Refresh this batch receipt after reconciliation.",
    });
    await route.fulfill({ response, body: JSON.stringify(stale) });
  });

  const posted = page.waitForResponse((response) =>
    response.request().method() === "POST" &&
    new URL(response.url()).pathname === batchPath(projectId));
  await page.getByTestId("batch-submit").click();
  await responseReady;
  const submitted = staleReceipt;
  expect(submitted?.slots).toHaveLength(2);
  const healthy = submitted!.slots[0];
  const unresolved = submitted!.slots[1];
  const unresolvedRow = page.getByTestId(`batch-slot-${unresolved.slot_id}`);
  await expect(page.getByTestId(`batch-slot-status-${healthy.slot_id}`))
    .toContainText(/succeeded/i, { timeout: 20_000 });
  await expect(page.getByTestId(`batch-slot-status-${unresolved.slot_id}`))
    .toContainText(/unresolved/i, { timeout: 20_000 });
  await expect(unresolvedRow.locator("strong").first())
    .toHaveText(`Position ${unresolved.ordinal + 1}`);
  await expect(page.getByTestId(`batch-slot-${healthy.slot_id}`).getByRole("img")).toBeVisible();
  await expect(unresolvedRow).toContainText("needs reconciliation");
  await expect(unresolvedRow).not.toContainText("Seed automatic");
  await expect(unresolvedRow).not.toContainText("Priority: normal");
  await expect(unresolvedRow).not.toContainText("Attempts: 0/2");
  await expect(unresolvedRow.getByTestId(`job-cancel-${unresolved.job_id}`)).toHaveCount(0);
  releaseResponse();
  const latePost = await posted;
  expect(latePost.status()).toBe(202);
  await expect.poll(() => page.evaluate((key) => localStorage.getItem(key),
    `media-generation.batch-operation.${projectId}`)).toBeNull();
  const healthyRow = page.getByTestId(`batch-slot-${healthy.slot_id}`);
  try {
    await expect(page.getByTestId(`batch-slot-status-${healthy.slot_id}`)).toContainText(/succeeded/i);
    await expect(page.getByTestId(`batch-slot-status-${unresolved.slot_id}`)).toContainText(/unresolved/i);
    await expect(healthyRow.getByRole("img")).toBeVisible();
    await expect(healthyRow).not.toContainText("needs reconciliation");
    await expect(unresolvedRow.locator("strong").first())
      .toHaveText(`Position ${unresolved.ordinal + 1}`);
    await expect(unresolvedRow).toContainText("needs reconciliation");
    await expect(unresolvedRow).not.toContainText("Priority: normal");
    await expect(unresolvedRow).not.toContainText("Attempts: 0/2");
    await expect(unresolvedRow).not.toContainText("Seed automatic");
    await expect(unresolvedRow).not.toContainText("Dimensions");
    await expect(unresolvedRow.getByTestId(`job-cancel-${unresolved.job_id}`)).toHaveCount(0);
    await expect(unresolvedRow.locator("details")).toHaveCount(0);
    await expect(unresolvedRow).not.toContainText("undefined");
  } finally { releaseLaterHistory(); }
});


test("late post-error receipt lookup keeps the newer polled success", async ({ page }) => {
  const { projectId, envelopes } = await manualScenes(page);
  await selectCards(page, envelopes);
  let showHistory = false;
  let holdHistory = false;
  let acceptedBatch: Batch | null = null;
  let staleReceiptReturned = false;
  let releaseReceipt = () => {};
  let releaseHistory = () => {};
  let markReceiptReady = () => {};
  const held = new Promise<void>((resolve) => { releaseReceipt = resolve; });
  const historyHeld = new Promise<void>((resolve) => { releaseHistory = resolve; });
  const receiptReady = new Promise<void>((resolve) => { markReceiptReady = resolve; });
  await page.route(`**${batchPath(projectId)}`, async (route) => {
    if (route.request().method() === "POST") {
      const response = await route.fetch();
      expect(response.status()).toBe(202);
      acceptedBatch = await response.json() as Batch;
      return route.fulfill({ status: 503, json: { detail: "admission receipt delayed" } });
    }
    if (!showHistory) return route.fulfill({ json: { batches: [] } });
    if (holdHistory) await historyHeld;
    return route.continue();
  });
  await page.route(`**${batchPath(projectId)}/operations/**`, async (route) => {
    const response = await route.fetch();
    if (staleReceiptReturned) return route.fulfill({ response });
    const stale = queuedReceipt(await response.json() as Batch);
    staleReceiptReturned = true;
    showHistory = true;
    markReceiptReady();
    await held;
    return route.fulfill({ response, json: stale });
  });

  try {
  await page.getByTestId("batch-submit").click();
  await receiptReady;
  const slot = acceptedBatch!.slots[0];
  await expect.poll(async () => {
    const current = await page.request.get(`${batchPath(projectId)}/${acceptedBatch!.batch_id}`);
    return ((await current.json()) as Batch).slots[0].execution_status;
  }, { timeout: 15_000 }).toBe("succeeded");
  await expect(page.getByTestId(`batch-slot-status-${slot.slot_id}`)).toContainText(/succeeded/i);
  holdHistory = true;
  releaseReceipt();
  await expect.poll(() => page.evaluate((key) => localStorage.getItem(key),
    `media-generation.batch-operation.${projectId}`)).toBeNull();
  await expect(page.getByTestId(`batch-slot-status-${slot.slot_id}`)).toContainText(/succeeded/i);
  await expect(page.getByTestId(`batch-slot-${slot.slot_id}`).getByRole("img")).toBeVisible();
  } finally {
    releaseReceipt();
    releaseHistory();
  }
});

for (const cardLoadFails of [false, true]) {
  const outcome = cardLoadFails ? "keeps card-load and submission errors separate" : "clears its submission error";
  test(`polling accepts a lost batch reply and ${outcome}`, async ({ page }) => {
    const { projectId, envelopes } = await manualScenes(page);
    const [selected] = envelopes;
    await selectCards(page, [selected]);
    const markerKey = `media-generation.batch-operation.${projectId}`;
    let releaseReceipt!: () => void;
    const held = new Promise<void>((resolve) => { releaseReceipt = resolve; });
    const submitted: string[] = [];
    let firstLookup = true;
    await page.route(`**${batchPath(projectId)}`, async (route) => {
      if (route.request().method() !== "POST") return route.continue();
      submitted.push(route.request().headers()["idempotency-key"]);
      const response = await route.fetch();
      expect(response.status()).toBe(202);
      return route.fulfill({ status: 503, json: { detail: "Admission reply unavailable" } });
    });
    await page.route(`**${batchPath(projectId)}/operations/**`, async (route) => {
      expect(new URL(route.request().url()).pathname).toBe(`${batchPath(projectId)}/operations/${submitted[0]}`);
      if (firstLookup) {
        firstLookup = false;
        return route.fulfill({ status: 503, json: { detail: "Receipt temporarily unavailable" } });
      }
      await held;
      return route.continue();
    });
    try {
      await page.getByTestId("batch-submit").click();
      const error = page.getByTestId("batch-submission-error");
      await expect(error).toHaveText("Admission reply unavailable");
      expect(await page.evaluate((key) => JSON.parse(localStorage.getItem(key)!), markerKey))
        .toEqual({ project_id: projectId, operation_key: submitted[0] });
      if (cardLoadFails) {
        const cardPath = `/api/projects/${projectId}/scenes/${selected.scene.scene_id}/revisions/${selected.revision.revision_id}`;
        let cardReads = 0;
        await page.route(`**${cardPath}`, async (route) => {
          cardReads += 1;
          if (cardReads === 1) {
            return route.fulfill({ status: 503, json: { detail: "Card preview unavailable" } });
          }
          return route.continue();
        });
        const scenes = page.getByRole("region", { name: "Scenes" });
        await scenes.getByLabel("Activity", { exact: true }).fill("walking through the orchard");
        await scenes.getByRole("button", { name: "Save Revision" }).click();
        const cardLoadError = page.getByTestId("batch-card-load-error");
        await expect(cardLoadError.locator("p")).toHaveText("Card preview unavailable");
        await expect(cardLoadError.getByRole("button", { name: "Retry loading saved revisions" })).toBeDisabled();
        await expect(error).toHaveText("Admission reply unavailable");

        const refreshedCard = page.waitForResponse((response) =>
          response.request().method() === "GET" &&
          new URL(response.url()).pathname === cardPath &&
          response.status() === 200,
        );
        await scenes.getByLabel("Activity", { exact: true }).fill("walking through the garden");
        await scenes.getByRole("button", { name: "Save Revision" }).click();
        await refreshedCard;
        await expect(cardLoadError).toHaveCount(0);
        await expect(error).toHaveText("Admission reply unavailable");
      }
      releaseReceipt();
      await expect(page.getByTestId("batch-live-status")).toContainText("Batch accepted.");
      expect(await page.evaluate((key) => localStorage.getItem(key), markerKey)).toBeNull();
      if (cardLoadFails) {
        await expect(page.getByTestId("batch-card-load-error")).toHaveCount(0);
        await expect(error).toHaveCount(0);
      }
      else await expect(error).toHaveCount(0);
      expect(submitted).toHaveLength(1);
    } finally {
      releaseReceipt();
    }
  });
}

for (const manualAction of ["Check batch receipt", "Recover pending submission"] as const) {
  test(`${manualAction} errors clear when polling accepts the batch`, async ({ page }) => {
    await page.clock.install();
    const { projectId, envelopes } = await manualScenes(page);
    await selectCards(page, [envelopes[0]]);
    const { batch } = await admittedBatch(page, projectId);
    const markerKey = `media-generation.batch-operation.${projectId}`;
    await page.evaluate(({ key, value }) => localStorage.setItem(key, JSON.stringify(value)), {
      key: markerKey, value: { project_id: projectId, operation_key: batch.operation_key },
    });
    const operationPath = `${batchPath(projectId)}/operations/${encodeURIComponent(batch.operation_key)}`;
    const cardPath = `/api/projects/${projectId}/scenes/${envelopes[0].scene.scene_id}/revisions/${envelopes[0].revision.revision_id}`;
    let operationReads = 0;
    let signalCheckLookupStarted!: () => void;
    const checkLookupStarted = new Promise<void>((resolve) => {
      signalCheckLookupStarted = resolve;
    });
    let releaseFailedCheck!: () => void;
    const failedCheckGate = new Promise<void>((resolve) => {
      releaseFailedCheck = resolve;
    });
    let signalRecoveryStarted!: () => void;
    const recoveryStarted = new Promise<void>((resolve) => {
      signalRecoveryStarted = resolve;
    });
    let releaseFailedRecovery!: () => void;
    const failedRecoveryGate = new Promise<void>((resolve) => {
      releaseFailedRecovery = resolve;
    });
    let signalAcceptedPollReady!: () => void;
    const acceptedPollReady = new Promise<void>((resolve) => {
      signalAcceptedPollReady = resolve;
    });
    let releaseAcceptedPollResponse = () => {};
    const acceptedPollGate = new Promise<void>((resolve) => {
      releaseAcceptedPollResponse = resolve;
    });
    await page.route(`**${operationPath}`, async (route) => {
      operationReads += 1;
      if (operationReads === 1) {
        return route.fulfill({ status: 404, json: { status: "absent" } });
      }
      if (manualAction === "Check batch receipt" && operationReads === 2) {
        signalCheckLookupStarted();
        await failedCheckGate;
        return route.fulfill({ status: 503, json: { detail: "Receipt temporarily unavailable" } });
      }
      if (manualAction === "Recover pending submission" && operationReads === 2) {
        const response = await route.fetch();
        expect(response.status()).toBe(200);
        signalAcceptedPollReady();
        await acceptedPollGate;
        return route.fulfill({ response });
      }
      return route.continue();
    });
    await page.route(`**${cardPath}`, (route) =>
      route.fulfill({ status: 503, json: { detail: "Card preview unavailable" } }));
    if (manualAction === "Recover pending submission") {
      await page.route(`**${batchPath(projectId)}/recover`, async (route) => {
        signalRecoveryStarted();
        await failedRecoveryGate;
        return route.fulfill({ status: 503, json: { detail: "Receipt temporarily unavailable" } });
      });
    }

    const initialLookup = page.waitForResponse((response) =>
      response.request().method() === "GET" &&
      new URL(response.url()).pathname === operationPath && response.status() === 404,
    );
    await page.reload();
    await initialLookup;
    await expect(page.getByTestId("batch-card-load-error").locator("p"))
      .toHaveText("Card preview unavailable");
    const operationError = page.getByTestId("batch-submission-error");
    let acceptedPollResponse: Promise<Response> | null = null;
    if (manualAction === "Check batch receipt") {
      const checkReceipt = page.getByRole("button", { name: manualAction });
      const failedCheck = page.waitForResponse((response) =>
        response.request().method() === "GET" &&
        new URL(response.url()).pathname === operationPath && response.status() === 503,
      );
      try {
        await checkReceipt.click();
        await checkLookupStarted;
        await expect(checkReceipt).toBeDisabled();
      } finally {
        releaseFailedCheck();
      }
      await failedCheck;
      await expect(operationError).toHaveText("Receipt temporarily unavailable");
      await expect(checkReceipt).toBeEnabled();
    } else {
      const recoverSubmission = page.getByRole("button", { name: manualAction });
      const failedRecovery = page.waitForResponse((response) =>
        response.request().method() === "POST" &&
        new URL(response.url()).pathname === `${batchPath(projectId)}/recover` && response.status() === 503,
      );
      try {
        await recoverSubmission.click();
        await recoveryStarted;
        await expect(recoverSubmission).toBeDisabled();
        releaseFailedRecovery();
        await failedRecovery;
        await expect(operationError).toHaveText("Receipt temporarily unavailable");
        await expect(recoverSubmission).toBeEnabled();
        await acceptedPollReady;
        acceptedPollResponse = page.waitForResponse((response) =>
          response.request().method() === "GET" &&
          new URL(response.url()).pathname === operationPath && response.status() === 200,
        );
      } finally {
        releaseFailedRecovery();
        releaseAcceptedPollResponse();
      }
    }

    const acceptedPoll = acceptedPollResponse ?? page.waitForResponse((response) =>
      response.request().method() === "GET" &&
      new URL(response.url()).pathname === operationPath && response.status() === 200,
    );
    await page.clock.runFor(1_000);
    const receipt = await acceptedPoll;
    expect((await receipt.json() as Batch).operation_key).toBe(batch.operation_key);
    await expect(page.getByTestId("batch-live-status")).toContainText("Batch accepted.");
    await expect(operationError).toHaveCount(0);
    await expect(page.getByTestId("batch-card-load-error").locator("p"))
      .toHaveText("Card preview unavailable");
    expect(await page.evaluate((key) => localStorage.getItem(key), markerKey)).toBeNull();
  });
}

test("late manual reconciliation keeps the newer polled success", async ({ page }) => {
  const { projectId, envelopes } = await manualScenes(page);
  await selectCards(page, envelopes);
  const { batch } = await admittedBatch(page, projectId);
  await expect.poll(async () => {
    const response = await page.request.get(`${batchPath(projectId)}/${batch.batch_id}`);
    return ((await response.json()) as Batch).slots[0].execution_status;
  }, { timeout: 15_000 }).toBe("succeeded");
  const markerKey = `media-generation.batch-operation.${projectId}`;
  await page.evaluate(({ key, value }) => localStorage.setItem(key, JSON.stringify(value)), {
    key: markerKey, value: { project_id: projectId, operation_key: batch.operation_key },
  });

  let showHistory = false;
  let holdHistory = false;
  let operationReads = 0;
  let releaseReceipt = () => {};
  let releaseHistory = () => {};
  let markReceiptReady = () => {};
  const held = new Promise<void>((resolve) => { releaseReceipt = resolve; });
  const historyHeld = new Promise<void>((resolve) => { releaseHistory = resolve; });
  const receiptReady = new Promise<void>((resolve) => { markReceiptReady = resolve; });
  await page.route(`**${batchPath(projectId)}`, async (route) => {
    if (route.request().method() !== "GET") return route.continue();
    if (!showHistory) return route.fulfill({ json: { batches: [] } });
    if (holdHistory) await historyHeld;
    return route.continue();
  });
  await page.route(`**${batchPath(projectId)}/operations/**`, async (route) => {
    operationReads += 1;
    if (operationReads === 1) return route.fulfill({ json: { status: "absent" } });
    const response = await route.fetch();
    if (operationReads > 2) return route.fulfill({ response });
    const stale = queuedReceipt(await response.json() as Batch);
    showHistory = true;
    markReceiptReady();
    await held;
    return route.fulfill({ response, json: stale });
  });

  try {
  await page.reload();
  await expect(page.getByText("The original inputs are unavailable after reload. Retain this identity and reconcile the server outcome before submitting again.", { exact: true })).toBeVisible();
  expect(await page.evaluate((key) => {
    const marker = localStorage.getItem(key);
    return marker ? Object.keys(JSON.parse(marker)).sort() : [];
  }, markerKey)).toEqual(["operation_key", "project_id"]);
  await expect(page.getByRole("button", { name: "Replay exact batch request" })).toHaveCount(0);
  await expect(page.getByRole("button", { name: "Check batch receipt" })).toBeEnabled();
  await page.getByRole("button", { name: "Check batch receipt" }).click();
  await receiptReady;
  const slot = batch.slots[0];
  await expect(page.getByTestId(`batch-slot-status-${slot.slot_id}`)).toContainText(/succeeded/i);
  holdHistory = true;
  releaseReceipt();
  await expect.poll(() => page.evaluate((key) => localStorage.getItem(key),
    `media-generation.batch-operation.${projectId}`)).toBeNull();
  await expect(page.getByTestId(`batch-slot-status-${slot.slot_id}`)).toContainText(/succeeded/i);
  await expect(page.getByTestId(`batch-slot-${slot.slot_id}`).getByRole("img")).toBeVisible();
  } finally {
    releaseReceipt();
    releaseHistory();
  }
});

test("retries a failed revision-card reload without losing batch edits", async ({ page }) => {
  const { projectId, envelopes } = await manualScenes(page);
  for (const envelope of envelopes) {
    await expect(page.getByTestId(`batch-card-${envelope.revision.revision_id}`)).toBeVisible();
  }
  await expect(page.getByText("Loading saved revision cards…", { exact: true })).toHaveCount(0);
  const selected = envelopes[0];
  const staleCard = envelopes[1];
  const selectedId = selected.revision.revision_id;
  const prompt = "Keep this batch edit while revision cards reload.";
  await selectCards(page, [selected]);
  await page.getByTestId(`batch-override-${selectedId}`).fill(prompt);

  let staleCardReads = 0;
  await page.route(
    `**/api/projects/${projectId}/scenes/${staleCard.scene.scene_id}/revisions/${staleCard.revision.revision_id}`,
    async (route) => {
      staleCardReads += 1;
      if (staleCardReads === 1) {
        return route.fulfill({ status: 503, json: { detail: "Saved revision temporarily unavailable." } });
      }
      await route.continue();
    },
  );

  const scenes = page.getByRole("region", { name: "Scenes" });
  await scenes.getByLabel("Activity", { exact: true }).fill("a new revision starts a card reload");
  const saved = page.waitForResponse((response) =>
    response.request().method() === "POST" &&
    /\/api\/projects\/[^/]+\/scenes\/[^/]+\/revisions$/.test(new URL(response.url()).pathname));
  await scenes.getByRole("button", { name: "Save Revision" }).click();
  const savedRevision = await saved;
  expect(savedRevision.status()).toBe(201);
  const newRevision = await savedRevision.json() as SceneEnvelope;

  const loadError = page.getByTestId("batch-card-load-error");
  await expect(loadError).toBeVisible();
  await expect(page.getByTestId(`batch-select-${selectedId}`)).toBeChecked();
  await expect(page.getByTestId(`batch-override-${selectedId}`)).toHaveValue(prompt);
  expect(staleCardReads).toBe(1);

  await page.getByRole("button", { name: "Retry loading saved revisions", exact: true }).click();
  await expect(loadError).toHaveCount(0);
  await expect(page.getByTestId(`batch-card-${newRevision.revision.revision_id}`)).toBeVisible();
  await expect(page.getByTestId(`batch-select-${selectedId}`)).toBeChecked();
  await expect(page.getByTestId(`batch-override-${selectedId}`)).toHaveValue(prompt);
  expect(staleCardReads).toBe(2);
});

test("refreshes an initially unavailable preview without losing other batch edits", async ({ page }) => {
  const { projectId, envelopes } = await manualScenes(page);
  for (const envelope of envelopes) {
    await expect(page.getByTestId(`batch-card-${envelope.revision.revision_id}`)).toBeVisible();
  }
  await expect(page.getByText("Loading saved revision cards…", { exact: true })).toHaveCount(0);
  const selected = envelopes[0];
  const unavailable = envelopes[1];
  const selectedId = selected.revision.revision_id;
  const unavailableId = unavailable.revision.revision_id;
  const prompt = "Keep this batch edit while an unavailable preview is refreshed.";
  await selectCards(page, [selected]);
  await page.getByTestId(`batch-override-${selectedId}`).fill(prompt);

  let unavailableReads = 0;
  await page.route(
    `**/api/projects/${projectId}/scenes/${unavailable.scene.scene_id}/revisions/${unavailableId}`,
    async (route) => {
      unavailableReads += 1;
      if (unavailableReads !== 1) return route.continue();
      return route.fulfill({ json: {
        ...unavailable,
        preview_digest: null,
        effective_scene_snapshot: null,
        compiled_prompt: null,
        preview_error: "The preview is temporarily unavailable.",
      } });
    },
  );

  const scenes = page.getByRole("region", { name: "Scenes" });
  await scenes.getByLabel("Activity", { exact: true }).fill("a new revision refreshes saved cards");
  const saved = page.waitForResponse((response) =>
    response.request().method() === "POST" &&
    /\/api\/projects\/[^/]+\/scenes\/[^/]+\/revisions$/.test(new URL(response.url()).pathname));
  await scenes.getByRole("button", { name: "Save Revision" }).click();
  expect((await saved).status()).toBe(201);

  const unavailableCard = page.getByTestId(`batch-card-${unavailableId}`);
  await expect(unavailableCard).toContainText("The preview is temporarily unavailable.");
  const refresh = page.getByRole("button", { name: "Refresh unavailable previews", exact: true });
  await expect(refresh).toBeVisible();
  await expect(page.getByText("Loading saved revision cards…", { exact: true })).toHaveCount(0);
  await expect(page.getByTestId(`batch-select-${unavailableId}`)).toBeDisabled();
  await expect(page.getByTestId(`batch-select-${selectedId}`)).toBeChecked();
  await expect(page.getByTestId(`batch-override-${selectedId}`)).toHaveValue(prompt);
  expect(unavailableReads).toBe(1);

  await refresh.click();
  await expect(page.getByTestId(`batch-select-${unavailableId}`)).toBeEnabled();
  await expect(page.getByRole("button", { name: "Refresh unavailable previews", exact: true })).toHaveCount(0);
  await expect(page.getByTestId(`batch-select-${selectedId}`)).toBeChecked();
  await expect(page.getByTestId(`batch-override-${selectedId}`)).toHaveValue(prompt);
  expect(unavailableReads).toBe(2);
});

test("refreshes selected previews after typed stale nonadmission and requires explicit resubmission", async ({ page }) => {
  const { projectId, envelopes } = await manualScenes(page);
  const selected = envelopes[0];
  const revisionId = selected.revision.revision_id;
  const originalDigest = selected.preview_digest;
  const freshDigest = "f".repeat(64);
  const prompt = "Preserve this edited prompt through preview refresh.";
  await selectCards(page, [selected]);
  await page.getByTestId(`batch-override-${revisionId}`).fill(prompt);

  let previewRefreshes = 0;
  await page.route(
    `**/api/projects/${projectId}/scenes/${selected.scene.scene_id}/revisions/${revisionId}`,
    async (route) => {
      previewRefreshes += 1;
      if (previewRefreshes === 1) {
        return route.fulfill({ status: 503, json: { detail: "Preview refresh unavailable." } });
      }
      const response = await route.fetch();
      const revision = await response.json() as Record<string, any>;
      await route.fulfill({ response, json: {
        ...revision,
        preview_digest: freshDigest,
        compiled_prompt: "Refreshed preview for review.",
        effective_scene_snapshot: revision.effective_scene_snapshot
          ? { ...revision.effective_scene_snapshot, snapshot_digest: freshDigest }
          : revision.effective_scene_snapshot,
      } });
    },
  );

  let submissions = 0;
  const operationKeys: string[] = [];
  await page.route(`**${batchPath(projectId)}`, async (route) => {
    if (route.request().method() !== "POST") return route.continue();
    submissions += 1;
    const operationKey = route.request().headers()["idempotency-key"];
    expect(operationKey).toBeTruthy();
    operationKeys.push(operationKey!);
    const body = route.request().postDataJSON() as { items: { preview_digest: string; prompt_override: string | null }[] };
    expect(body.items).toHaveLength(1);
    expect(body.items[0].prompt_override).toBe(prompt);
    if (submissions === 1) {
      expect(body.items[0].preview_digest).toBe(originalDigest);
      return route.fulfill({ status: 409, json: {
        detail: { code: "scene_preview_stale", message: "The selected Scene preview is stale." },
      } });
    }
    expect(body.items[0].preview_digest).toBe(freshDigest);
    return route.fulfill({ status: 202, json: {
      batch_id: "batch-after-preview-refresh",
      project_id: projectId,
      operation_key: operationKey,
      slots: [],
    } });
  });
  await page.route(`**${batchPath(projectId)}/operations/**`, async (route) =>
    route.fulfill({ json: { status: "absent" } }));

  await page.getByTestId("batch-submit").click();
  await expect.poll(() => submissions).toBe(1);
  await expect.poll(() => previewRefreshes).toBe(1);
  await expect(page.getByRole("alert")).toContainText("Some current previews are unavailable");
  await expect(page.getByTestId(`batch-select-${revisionId}`)).toBeChecked();
  await expect(page.getByTestId(`batch-override-${revisionId}`)).toHaveValue(prompt);
  await expect.poll(() => page.evaluate((key) => localStorage.getItem(key),
    `media-generation.batch-operation.${projectId}`)).toBeNull();
  await expect(page.getByTestId("batch-submit")).toBeDisabled();
  expect(submissions).toBe(1);
  await page.getByRole("button", { name: "Refresh selected previews", exact: true }).click();
  await expect.poll(() => previewRefreshes).toBe(2);
  await expect(page.getByTestId("batch-submit")).toBeEnabled();
  const card = page.getByTestId(`batch-card-${revisionId}`);
  await card.getByText("Saved prompt").click();
  await expect(card).toContainText("Refreshed preview for review.");
  expect(submissions).toBe(1);

  await page.getByTestId("batch-submit").click();
  await expect.poll(() => submissions).toBe(2);
  expect(operationKeys[1]).not.toBe(operationKeys[0]);
  await expect(page.getByTestId(`batch-select-${revisionId}`)).not.toBeChecked();
});

test("keeps an unrelated failed preview refresh available after another selection refreshes", async ({ page }) => {
  const { projectId, envelopes } = await manualScenes(page);
  const unavailable = envelopes[0];
  const healthy = envelopes[1];
  const unavailableId = unavailable.revision.revision_id;
  const healthyId = healthy.revision.revision_id;
  const freshDigest = "a".repeat(64);
  await selectCards(page, envelopes);

  let unavailableReads = 0;
  let healthyReads = 0;
  await page.route(`**/api/projects/${projectId}/scenes/${unavailable.scene.scene_id}/revisions/${unavailableId}`,
    async (route) => {
      unavailableReads += 1;
      if (unavailableReads === 1) {
        return route.fulfill({ status: 503, json: { detail: "Preview refresh unavailable." } });
      }
      return route.fulfill({ json: {
        ...unavailable,
        preview_digest: freshDigest,
        effective_scene_snapshot: unavailable.effective_scene_snapshot
          ? { ...unavailable.effective_scene_snapshot, snapshot_digest: freshDigest }
          : unavailable.effective_scene_snapshot,
      } });
    });
  await page.route(`**/api/projects/${projectId}/scenes/${healthy.scene.scene_id}/revisions/${healthyId}`,
    async (route) => {
      healthyReads += 1;
      return route.fulfill({ json: {
        ...healthy,
        preview_digest: freshDigest,
        effective_scene_snapshot: healthy.effective_scene_snapshot
          ? { ...healthy.effective_scene_snapshot, snapshot_digest: freshDigest }
          : healthy.effective_scene_snapshot,
      } });
    });

  let submissions = 0;
  await page.route(`**${batchPath(projectId)}`, async (route) => {
    if (route.request().method() !== "POST") return route.continue();
    submissions += 1;
    const body = route.request().postDataJSON() as { items: { scene_id: string }[] };
    if (submissions === 1) expect(body.items.map((item) => item.scene_id)).toEqual(
      envelopes.map((item) => item.scene.scene_id));
    else expect(body.items.map((item) => item.scene_id)).toEqual([healthy.scene.scene_id]);
    return route.fulfill({ status: 409, json: {
      detail: { code: "scene_preview_stale", message: "The selected Scene preview is stale." },
    } });
  });
  await page.route(`**${batchPath(projectId)}/operations/**`, async (route) =>
    route.fulfill({ json: { status: "absent" } }));

  await page.getByTestId("batch-submit").click();
  await expect.poll(() => submissions).toBe(1);
  await expect.poll(() => unavailableReads).toBe(1);
  await expect.poll(() => healthyReads).toBe(1);
  await expect(page.getByRole("button", { name: "Refresh selected previews", exact: true })).toBeVisible();
  await page.getByTestId(`batch-select-${unavailableId}`).uncheck();

  await page.getByTestId("batch-submit").click();
  await expect.poll(() => submissions).toBe(2);
  await expect.poll(() => healthyReads).toBe(2);
  await expect(page.getByRole("button", { name: "Refresh unavailable previews", exact: true })).toBeVisible();
  expect(unavailableReads).toBe(1);

  await page.getByRole("button", { name: "Refresh unavailable previews", exact: true }).click();
  await expect.poll(() => unavailableReads).toBe(2);
  await expect(page.getByRole("button", { name: "Refresh selected previews", exact: true })).toHaveCount(0);
  expect(submissions).toBe(2);
});

test("preserves a refreshed preview when an older card load finishes later", async ({ page }) => {
  const { projectId, envelopes } = await manualScenes(page);
  const unavailable = envelopes[0];
  const healthy = envelopes[1];
  const unavailableId = unavailable.revision.revision_id;
  const healthyId = healthy.revision.revision_id;
  const freshDigest = "b".repeat(64);
  const freshPrompt = "Preview refreshed while the card list was loading.";
  await page.getByTestId(`batch-select-${unavailableId}`).check();
  await expect(page.getByTestId("batch-submit")).toBeEnabled();

  let unavailableReads = 0;
  await page.route(
    `**/api/projects/${projectId}/scenes/${unavailable.scene.scene_id}/revisions/${unavailableId}`,
    async (route) => {
      unavailableReads += 1;
      if (unavailableReads === 1) {
        return route.fulfill({ status: 503, json: { detail: "Preview refresh unavailable." } });
      }
      const response = await route.fetch();
      const revision = await response.json() as Record<string, any>;
      if (unavailableReads === 2) {
        return route.fulfill({ response, json: {
          ...revision,
          compiled_prompt: null,
          preview_digest: null,
          effective_scene_snapshot: null,
          preview_error: "The older card load has no preview.",
        } });
      }
      return route.fulfill({ response, json: {
        ...revision,
        compiled_prompt: freshPrompt,
        preview_digest: freshDigest,
        effective_scene_snapshot: revision.effective_scene_snapshot
          ? { ...revision.effective_scene_snapshot, snapshot_digest: freshDigest }
          : revision.effective_scene_snapshot,
        preview_error: null,
      } });
    },
  );

  let releaseOlderLoad!: () => void;
  const olderLoadGate = new Promise<void>((resolve) => { releaseOlderLoad = resolve; });
  let olderLoadStarted!: () => void;
  const olderLoad = new Promise<void>((resolve) => { olderLoadStarted = resolve; });
  await page.route(
    `**/api/projects/${projectId}/scenes/${healthy.scene.scene_id}/revisions/${healthyId}`,
    async (route) => {
      olderLoadStarted();
      await olderLoadGate;
      await route.continue();
    },
  );

  let submissions = 0;
  await page.route(`**${batchPath(projectId)}`, async (route) => {
    if (route.request().method() !== "POST") return route.continue();
    submissions += 1;
    expect((route.request().postDataJSON() as { items: { scene_revision_id: string }[] }).items)
      .toEqual([{ scene_revision_id: unavailableId, scene_id: unavailable.scene.scene_id,
        preview_digest: unavailable.preview_digest, prompt_override: null, seed: null, width: 64, height: 64 }]);
    return route.fulfill({ status: 409, json: {
      detail: { code: "scene_preview_stale", message: "The selected Scene preview is stale." },
    } });
  });
  await page.route(`**${batchPath(projectId)}/operations/**`, async (route) =>
    route.fulfill({ json: { status: "absent" } }));

  try {
    const staleSubmission = page.waitForResponse((response) =>
      response.request().method() === "POST" && new URL(response.url()).pathname === batchPath(projectId));
    await page.getByTestId("batch-submit").click();
    expect((await staleSubmission).status()).toBe(409);
    const refresh = page.getByRole("button", { name: "Refresh selected previews", exact: true });
    await expect(refresh).toBeVisible();

    const scenes = page.getByRole("region", { name: "Scenes" });
    await scenes.getByLabel("Activity", { exact: true }).fill("walking after the preview repair");
    const savedRevision = page.waitForResponse((response) =>
      response.request().method() === "POST" &&
      new URL(response.url()).pathname === `/api/projects/${projectId}/scenes/${healthy.scene.scene_id}/revisions`);
    await scenes.getByRole("button", { name: "Save Revision" }).click();
    expect((await savedRevision).status()).toBe(201);

    await olderLoad;
    expect(unavailableReads).toBe(2);
    const card = page.getByTestId(`batch-card-${unavailableId}`);
    await refresh.click();
    await card.getByText("Saved prompt", { exact: true }).click();
    await expect(card.locator("pre")).toHaveText(freshPrompt);
    expect(unavailableReads).toBe(3);
    await expect(refresh).toHaveCount(0);

    releaseOlderLoad();
    await expect(page.getByTestId("batch-submit")).toBeEnabled();
    await expect(card.locator("pre")).toHaveText(freshPrompt);
    await expect(card).not.toContainText("The older card load has no preview.");
    expect(submissions).toBe(1);
  } finally {
    releaseOlderLoad();
  }
});

test("allows a healthy subset after an unavailable selected preview is deselected", async ({ page }) => {
  const { projectId, envelopes } = await manualScenes(page);
  const unavailable = envelopes[0];
  const healthy = envelopes[1];
  const unavailableId = unavailable.revision.revision_id;
  const healthyId = healthy.revision.revision_id;
  const prompt = "Keep this healthy selection edit.";
  await selectCards(page, envelopes);
  await page.getByTestId(`batch-override-${healthyId}`).fill(prompt);

  let unavailablePreviewReads = 0;
  await page.route(
    `**/api/projects/${projectId}/scenes/${unavailable.scene.scene_id}/revisions/${unavailableId}`,
    async (route) => {
      unavailablePreviewReads += 1;
      return route.fulfill({ status: 503, json: { detail: "Preview refresh unavailable." } });
    },
  );
  let submissions = 0;
  const keys: string[] = [];
  await page.route(`**${batchPath(projectId)}`, async (route) => {
    if (route.request().method() !== "POST") return route.continue();
    submissions += 1;
    const key = route.request().headers()["idempotency-key"];
    expect(key).toBeTruthy();
    keys.push(key!);
    const body = route.request().postDataJSON() as {
      items: { scene_revision_id: string; preview_digest: string; prompt_override: string | null }[];
    };
    if (submissions === 1) {
      expect(body.items.map((item) => item.scene_revision_id)).toEqual([unavailableId, healthyId]);
      return route.fulfill({ status: 409, json: {
        detail: { code: "scene_preview_stale", message: "The selected Scene preview is stale." },
      } });
    }
    expect(body.items).toEqual([{
      scene_id: healthy.scene.scene_id,
      scene_revision_id: healthyId,
      preview_digest: healthy.preview_digest,
      prompt_override: prompt,
      seed: null,
      width: 64,
      height: 64,
    }]);
    return route.fulfill({ status: 202, json: {
      batch_id: "healthy-subset-after-refresh",
      project_id: projectId,
      operation_key: key,
      slots: [],
    } });
  });
  await page.route(`**${batchPath(projectId)}/operations/**`, async (route) =>
    route.fulfill({ json: { status: "absent" } }));

  await page.getByTestId("batch-submit").click();
  await expect.poll(() => submissions).toBe(1);
  await expect.poll(() => unavailablePreviewReads).toBe(1);
  await expect(page.getByTestId(`batch-select-${unavailableId}`)).toBeChecked();
  await expect(page.getByTestId(`batch-select-${unavailableId}`)).toBeEnabled();
  await expect(page.getByTestId(`batch-select-${healthyId}`)).toBeChecked();
  await expect(page.getByTestId(`batch-override-${healthyId}`)).toHaveValue(prompt);
  await page.getByTestId(`batch-select-${unavailableId}`).uncheck();
  await expect(page.getByTestId(`batch-submit`)).toBeEnabled();
  expect(submissions).toBe(1);

  await page.getByTestId("batch-submit").click();
  await expect.poll(() => submissions).toBe(2);
  expect(keys[1]).not.toBe(keys[0]);
  await expect(page.getByTestId(`batch-select-${unavailableId}`)).not.toBeChecked();
});

for (const outcome of [
  { label: "generic conflict", code: undefined, releases: false },
]) {
  test(`batch ${outcome.label} keeps or releases its marker only after an absent receipt`, async ({ page }) => {
    const { projectId, envelopes } = await manualScenes(page);
    const selected = envelopes[0];
    await selectCards(page, [selected]);
    const revisionId = selected.revision.revision_id;
    const prompt = `Retain this edit for ${outcome.label}.`;
    await page.getByTestId(`batch-override-${revisionId}`).fill(prompt);
    let submissions = 0;
    await page.route(`**${batchPath(projectId)}`, async (route) => {
      if (route.request().method() !== "POST") return route.continue();
      submissions += 1;
      expect(route.request().headers()["idempotency-key"]).toBeTruthy();
      await route.fulfill({ status: 409, json: outcome.code
        ? { detail: { code: outcome.code, message: "The selected Scene preview is stale." } }
        : { detail: "A conflict occurred while admitting this request." } });
    });
    let absentLookups = 0;
    await page.route(`**${batchPath(projectId)}/operations/**`, async (route) => {
      absentLookups += 1;
      await route.fulfill({ json: { status: "absent" } });
    });

    await page.getByTestId("batch-submit").click();
    await expect.poll(() => absentLookups).toBeGreaterThan(0);
    await expect(page.getByRole("alert")).toContainText(outcome.label === "typed stale preview"
      ? "The selected Scene preview is stale."
      : "A conflict occurred while admitting this request.");
    expect(submissions).toBe(1);
    const markerKey = `media-generation.batch-operation.${projectId}`;
    if (outcome.releases) {
      await expect.poll(() => page.evaluate((key) => localStorage.getItem(key), markerKey)).toBeNull();
      await expect(page.getByTestId("batch-submit")).toBeEnabled();
    } else {
      await expect.poll(() => page.evaluate((key) => localStorage.getItem(key), markerKey)).not.toBeNull();
      await expect(page.getByTestId("batch-submit")).toBeDisabled();
      await expect(page.getByRole("button", { name: "Replay exact batch request" })).toBeVisible();
    }
    await expect(page.getByTestId(`batch-select-${revisionId}`)).toBeChecked();
    await expect(page.getByTestId(`batch-override-${revisionId}`)).toHaveValue(prompt);
  });
}

test("late successful receipt replaces cached queued slot before later history", async ({ page }) => {
  const { projectId, envelopes } = await manualScenes(page);
  await selectCards(page, envelopes);
  let acceptedBatch: Batch | null = null;
  let successfulBatch: Batch | null = null;
  let releasePost = () => {};
  let releaseHistory = () => {};
  let markAccepted = () => {};
  const postHeld = new Promise<void>((resolve) => { releasePost = resolve; });
  const historyHeld = new Promise<void>((resolve) => { releaseHistory = resolve; });
  const acceptedReady = new Promise<void>((resolve) => { markAccepted = resolve; });
  const markerKey = `media-generation.batch-operation.${projectId}`;
  await page.route(`**${batchPath(projectId)}`, async (route) => {
    if (route.request().method() === "POST") {
      const response = await route.fetch();
      acceptedBatch = await response.json() as Batch;
      markAccepted();
      await postHeld;
      return route.fulfill({ response, json: successfulBatch ?? acceptedBatch });
    }
    const response = await route.fetch();
    if (acceptedBatch) {
      const value = await response.json() as { batches: Batch[] };
      const batch = value.batches.find((item) => item.batch_id === acceptedBatch?.batch_id);
      if (successfulBatch) await historyHeld;
      if (!successfulBatch && batch?.slots[0]) return route.fulfill({ response, json: { batches: [queuedReceipt(batch)] } });
      return route.fulfill({ response, json: value });
    }
    return route.fulfill({ response });
  });
  await page.route(`**${batchPath(projectId)}/operations/**`, async (route) => {
    const response = await route.fetch();
    return route.fulfill({ response });
  });
  try {
    await page.getByTestId("batch-submit").click();
    await acceptedReady;
    const batch = acceptedBatch!;
    const slot = batch.slots[0];
    await expect(page.getByTestId(`batch-slot-status-${slot.slot_id}`)).toContainText(/queued/i);
    await expect.poll(async () => {
      const response = await page.request.get(`${batchPath(projectId)}/${batch.batch_id}`);
      successfulBatch = await response.json() as Batch;
      return successfulBatch.slots[0].execution_status;
    }, { timeout: 15_000 }).toBe("succeeded");
    releasePost();
    await expect.poll(() => page.evaluate((key) => localStorage.getItem(key), markerKey)).toBeNull();
    await expect(page.getByTestId(`batch-slot-status-${slot.slot_id}`)).toContainText(/succeeded/i);
    await expect(page.getByTestId(`batch-slot-${slot.slot_id}`).getByRole("img")).toBeVisible();
  } finally {
    releasePost();
    releaseHistory();
  }
});

test("uses adapter-supported batch defaults and preserves edited dimensions", async ({ page }) => {
  const { projectId, envelopes } = await manualScenes(page);
  await selectCards(page, envelopes);
  const first = envelopes[0].revision.revision_id;
  const second = envelopes[1].revision.revision_id;
  const firstWidth = page.getByTestId(`batch-width-${first}`);
  const firstHeight = page.getByTestId(`batch-height-${first}`);
  const secondWidth = page.getByTestId(`batch-width-${second}`);
  const secondHeight = page.getByTestId(`batch-height-${second}`);
  await expect(firstWidth).toHaveValue("64");
  await expect(firstHeight).toHaveValue("64");
  await expect(secondWidth).toHaveValue("64");
  await expect(secondHeight).toHaveValue("64");

  await firstWidth.fill("128");
  await firstHeight.fill("192");
  await secondWidth.fill("96");
  await expect(firstWidth).toHaveValue("128");
  await expect(firstHeight).toHaveValue("192");
  await expect(secondWidth).toHaveValue("96");
  await expect(secondHeight).toHaveValue("64");

  const submitted = page.waitForResponse((response) =>
    response.request().method() === "POST" &&
    new URL(response.url()).pathname === batchPath(projectId));
  await page.getByTestId("batch-submit").click();
  const request = await submitted;
  expect(request.status()).toBe(202);
  expect(request.request().postDataJSON().items).toEqual(envelopes.map((envelope, ordinal) => ({
    scene_id: envelope.scene.scene_id,
    scene_revision_id: envelope.revision.revision_id,
    preview_digest: envelope.preview_digest,
    prompt_override: null,
    seed: null,
    width: ordinal === 0 ? 128 : 96,
    height: ordinal === 0 ? 192 : 64,
  })));
});

test("out-of-range dimensions are rejected before a batch marker is created", async ({ page }) => {
  const { projectId, envelopes } = await manualScenes(page);
  const selected = envelopes[0];
  await selectCards(page, [selected]);
  await page.getByTestId(`batch-width-${selected.revision.revision_id}`).fill("8193");
  let submissions = 0;
  page.on("request", (request) => {
    if (request.method() === "POST" && new URL(request.url()).pathname === batchPath(projectId)) {
      submissions += 1;
    }
  });
  await page.getByTestId("batch-submit").click();
  await expect(page.getByRole("alert")).toContainText("1 to 8192");
  await expect(page.getByTestId(`batch-select-${selected.revision.revision_id}`)).toBeChecked();
  expect(await page.evaluate((key) => localStorage.getItem(key),
    `media-generation.batch-operation.${projectId}`)).toBeNull();
  expect(submissions).toBe(0);
});

test("unresolved slots omit unavailable details and keep healthy sibling output", async ({ page }) => {
  const { projectId, envelopes } = await manualScenes(page);
  await selectCards(page, envelopes);
  const { batch } = await admittedBatch(page, projectId);
  await expect.poll(async () => {
    const response = await page.request.get(`${batchPath(projectId)}/${batch.batch_id}`);
    return ((await response.json()) as Batch).slots.every((slot) => slot.execution_status === "succeeded");
  }, { timeout: 15_000 }).toBe(true);
  const healthy = batch.slots[0];
  const unresolved = batch.slots[1];
  const degraded: Slot = {
    slot_id: unresolved.slot_id, ordinal: unresolved.ordinal, job_id: unresolved.job_id,
    attempt_id: null, status: "unresolved", execution_status: "unresolved",
    durable_admission: true, project_id: projectId, operation_key: unresolved.operation_key,
    receipt_unresolved: true, can_cancel: false, can_retry: false, can_prioritize: false,
    control_reason: "This slot receipt needs reconciliation.",
    actionable_reason: "Refresh this batch receipt after reconciliation.",
  };
  await page.route(`**${batchPath(projectId)}`, async (route) => {
    if (route.request().method() !== "GET") return route.continue();
    const response = await route.fetch();
    const value = await response.json() as { batches: Batch[] };
    const current = value.batches.find((candidate) => candidate.batch_id === batch.batch_id)!;
    current.slots[1] = degraded;
    return route.fulfill({ response, json: value });
  });
  await page.reload();
  const healthyRow = page.getByTestId(`batch-slot-${healthy.slot_id}`);
  await expect(healthyRow).toContainText(/succeeded/i);
  const healthyImage = healthyRow.getByRole("img");
  await healthyImage.scrollIntoViewIfNeeded();
  await expect(healthyImage).toBeVisible();
  await expect.poll(() => healthyImage.evaluate((image) => (image as HTMLImageElement).naturalWidth))
    .toBeGreaterThan(0);
  const unresolvedRow = page.getByTestId(`batch-slot-${unresolved.slot_id}`);
  await expect(unresolvedRow).toContainText("Position 2");
  await expect(unresolvedRow).toContainText("needs reconciliation");
  await expect(unresolvedRow).not.toContainText("undefined");
  await expect(unresolvedRow).not.toContainText("Seed automatic");
  await expect(unresolvedRow).not.toContainText("Dimensions");
  await expect(unresolvedRow.locator("details")).toHaveCount(0);
});

test("untyped rejection keeps the operation marker locked for reconciliation", async ({ page }) => {
  const { projectId, envelopes } = await manualScenes(page);
  await selectCards(page, envelopes);
  await page.route(`**${batchPath(projectId)}`, async (route) => {
    if (route.request().method() === "POST") {
      return route.fulfill({ status: 422, json: { detail: "generic validation response" } });
    }
    return route.continue();
  });
  await page.route(`**/generation-batches/operations/**`, async (route) =>
    route.fulfill({ status: 404, json: { status: "absent" } }));

  await page.getByTestId("batch-submit").click();
  await expect(page.getByRole("alert")).toContainText("generic validation response");
  const markerKey = `media-generation.batch-operation.${projectId}`;
  expect(await page.evaluate((key) => localStorage.getItem(key), markerKey)).not.toBeNull();
  await page.reload();
  expect(await page.evaluate((key) => localStorage.getItem(key), markerKey)).not.toBeNull();
  await expect(page.getByTestId("batch-submit")).toBeDisabled();
  await expect(page.getByRole("button", { name: "Discard unreadable local marker" })).toHaveCount(0);
});

test("explicitly clears an unreadable local marker without sending a batch", async ({ page }) => {
  const { projectId, envelopes } = await manualScenes(page);
  const markerKey = `media-generation.batch-operation.${projectId}`;
  const unreadable = "{not valid JSON";
  let submissions = 0;
  page.on("request", (request) => {
    if (request.method() === "POST" && new URL(request.url()).pathname === batchPath(projectId)) {
      submissions += 1;
    }
  });
  await page.evaluate(({ key, value }) => localStorage.setItem(key, value), {
    key: markerKey, value: unreadable,
  });
  await page.reload();

  const recovery = page.getByRole("region", { name: "Batch marker recovery" });
  await expect(recovery).toContainText("no readable operation identity");
  await expect(page.getByTestId("batch-submit")).toBeDisabled();
  await expect(page.getByRole("button", { name: "Discard unreadable local marker" })).toBeVisible();
  expect(await page.evaluate((key) => localStorage.getItem(key), markerKey)).toBe(unreadable);

  await page.getByRole("button", { name: "Discard unreadable local marker" }).click();
  await expect(page.getByText(
    "Unreadable local batch marker cleared. This did not cancel or verify a server operation.",
    { exact: true },
  )).toBeVisible();
  expect(await page.evaluate((key) => localStorage.getItem(key), markerKey)).toBeNull();
  await selectCards(page, [envelopes[0]]);
  await expect(page.getByTestId("batch-submit")).toBeEnabled();
  expect(submissions).toBe(0);
});

test("serializes batch marker reservations across same-project tabs", async ({ page }) => {
  const { projectId, envelopes, projectName } = await manualScenes(page);
  const secondPage = await page.context().newPage();
  const origin = new URL(page.url()).origin;
  await secondPage.route("**/*", async (route) => {
    if (new URL(route.request().url()).origin !== origin) return route.abort("blockedbyclient");
    return route.continue();
  });
  await secondPage.goto("/");
  const projectChoice = secondPage.getByRole("button", { name: new RegExp(projectName) });
  await expect(projectChoice).toBeVisible();
  await projectChoice.click();
  await expect(secondPage.getByTestId(`batch-select-${envelopes[0].revision.revision_id}`)).toBeEnabled();
  await selectCards(page, [envelopes[0]]);
  await selectCards(secondPage, [envelopes[0]]);

  const storageKey = `media-generation.batch-operation.${projectId}`;
  let releaseAdmission = () => {};
  let releaseMarkerLock = () => {};
  let markAdmissionReady = () => {};
  const admissionHeld = new Promise<void>((resolve) => { releaseAdmission = resolve; });
  const markerLockHeld = new Promise<void>((resolve) => { releaseMarkerLock = resolve; });
  const admissionReady = new Promise<void>((resolve) => { markAdmissionReady = resolve; });
  let submissions = 0;
  const operationKeys: string[] = [];
  const interceptAdmission = async (route: Route) => {
    if (route.request().method() !== "POST") return route.continue();
    submissions += 1;
    operationKeys.push(route.request().headers()["idempotency-key"] ?? "");
    const response = await route.fetch();
    markAdmissionReady();
    await admissionHeld;
    return route.fulfill({ response });
  };
  await page.route(`**${batchPath(projectId)}`, interceptAdmission);
  await secondPage.route(`**${batchPath(projectId)}`, interceptAdmission);

  try {
    await page.evaluate(async (name) => {
      let signalEntered = () => {};
      let release = () => {};
      const entered = new Promise<void>((resolve) => { signalEntered = resolve; });
      const held = new Promise<void>((resolve) => { release = resolve; });
      const target = window as Window & { __releaseBatchMarkerLock?: () => void };
      target.__releaseBatchMarkerLock = release;
      void navigator.locks.request(name, { mode: "exclusive" }, async () => {
        signalEntered();
        await held;
      });
      await entered;
    }, storageKey);

    await Promise.all([
      page.getByTestId("batch-submit").click(),
      secondPage.getByTestId("batch-submit").click(),
    ]);
    await expect.poll(async () => page.evaluate(async (name) =>
      (await navigator.locks.query()).pending.filter((request) => request.name === name).length,
    storageKey)).toBe(2);

    await page.evaluate(() => {
      const target = window as Window & { __releaseBatchMarkerLock?: () => void };
      target.__releaseBatchMarkerLock?.();
    });
    await admissionReady;
    await expect.poll(async () => {
      const alerts = await Promise.all([page, secondPage].map((candidate) =>
        candidate.locator('[data-testid="batch-submission-error"]').evaluateAll((nodes) =>
          nodes.map((node) => node.textContent ?? ""))));
      return alerts.flat().some((message) => message.includes("Another batch operation needs reconciliation."));
    }).toBe(true);
    expect(submissions).toBe(1);
    expect(operationKeys).toHaveLength(1);
    expect(operationKeys[0]).toBeTruthy();
    expect(await page.evaluate((key) => localStorage.getItem(key), storageKey)).not.toBeNull();

    releaseAdmission();
    await expect.poll(() => page.evaluate((key) => localStorage.getItem(key), storageKey)).toBeNull();
    expect(submissions).toBe(1);
  } finally {
    releaseMarkerLock();
    releaseAdmission();
    await secondPage.close();
  }
});

test("pending submission recovery returns an admitted batch without another POST", async ({ page }) => {
  const { projectId, envelopes } = await manualScenes(page);
  await selectCards(page, [envelopes[0]]);
  const { batch } = await admittedBatch(page, projectId);
  await expect.poll(async () => {
    const response = await page.request.get(`${batchPath(projectId)}/${batch.batch_id}`);
    return ((await response.json()) as Batch).slots[0].execution_status;
  }, { timeout: 15_000 }).toBe("succeeded");
  const markerKey = `media-generation.batch-operation.${projectId}`;
  await page.evaluate(({ key, value }) => localStorage.setItem(key, JSON.stringify(value)), {
    key: markerKey, value: { project_id: projectId, operation_key: batch.operation_key },
  });
  let allowAuthoritativeLookup = false;
  await page.route("**/generation-batches/operations/**", (route) =>
    allowAuthoritativeLookup ? route.continue() :
      route.fulfill({ status: 404, json: { status: "absent" } }));
  let recoveryPending = false;
  let releaseRecovery = () => {};
  let releaseHistory = () => {};
  let markRecoveryHeld = () => {};
  let markNewerHistorySeen = () => {};
  const recoveryHeld = new Promise<void>((resolve) => { releaseRecovery = resolve; });
  const historyHeld = new Promise<void>((resolve) => { releaseHistory = resolve; });
  const recoveryStarted = new Promise<void>((resolve) => { markRecoveryHeld = resolve; });
  const newerHistorySeen = new Promise<void>((resolve) => { markNewerHistorySeen = resolve; });
  let newerHistoryServed = false;
  await page.route(`**${batchPath(projectId)}`, async (route) => {
    if (route.request().method() === "GET") {
      if (recoveryPending) {
        if (newerHistoryServed) {
          await historyHeld;
          return route.continue();
        }
        const response = await route.fetch();
        const history = await response.json() as { batches: Batch[] };
        const current = history.batches.find((item) => item.batch_id === batch.batch_id);
        if (current?.slots[0]) {
          current.slots[0].actionable_reason = "Fresh history observed during recovery";
          newerHistoryServed = true;
          markNewerHistorySeen();
          return route.fulfill({ response, json: history });
        }
        return route.fulfill({ response, json: history });
      }
      return route.continue();
    }
    return route.continue();
  });
  await page.route("**/generation-batches/recover", async (route) => {
    const response = await route.fetch();
    const accepted = await response.json() as { status: string; batch: Batch };
    recoveryPending = true;
    markRecoveryHeld();
    await recoveryHeld;
    return route.fulfill({ response, json: { ...accepted, batch: queuedReceipt(accepted.batch) } });
  });
  let submissions = 0;
  page.on("request", (request) => {
    if (request.method() === "POST" && new URL(request.url()).pathname === batchPath(projectId)) {
      submissions += 1;
    }
  });

  try {
    await page.reload();
    await page.getByRole("button", { name: "Recover pending submission" }).click();
    await recoveryStarted;
    await newerHistorySeen;
    const row = page.getByTestId(`batch-slot-${batch.slots[0].slot_id}`);
    await expect(row).toContainText("Fresh history observed during recovery");
    await expect(page.getByTestId(`batch-slot-status-${batch.slots[0].slot_id}`)).toContainText(/succeeded/i);
    const image = row.getByRole("img");
    await expect(image).toBeVisible();
    await expect.poll(() => image.evaluate((node) => (node as HTMLImageElement).naturalWidth))
      .toBeGreaterThan(0);

    allowAuthoritativeLookup = true;
    releaseRecovery();
    await expect(page.getByTestId("batch-live-status")).toContainText("Batch recovered");
    await expect.poll(() => page.evaluate((key) => localStorage.getItem(key), markerKey)).toBeNull();
    await expect(page.getByTestId(`batch-slot-status-${batch.slots[0].slot_id}`)).toContainText(/succeeded/i);
    await expect(image).toBeVisible();
    expect(submissions).toBe(0);
  } finally {
    releaseRecovery();
    releaseHistory();
  }
});

test("malformed accepted recovery keeps the operation marker locked", async ({ page }) => {
  const { projectId } = await manualScenes(page);
  const operationKey = randomUUID();
  const markerKey = `media-generation.batch-operation.${projectId}`;
  await page.evaluate(({ key, value }) => localStorage.setItem(key, JSON.stringify(value)), {
    key: markerKey, value: { project_id: projectId, operation_key: operationKey },
  });
  await page.route("**/generation-batches/operations/**", (route) =>
    route.fulfill({ status: 404, json: { status: "absent" } }));
  await page.route("**/generation-batches/recover", (route) => route.fulfill({
    status: 200,
    json: { status: "accepted", batch: { batch_id: "", project_id: projectId,
      operation_key: operationKey, slots: [] } },
  }));

  await page.reload();
  await page.getByRole("button", { name: "Recover pending submission" }).click();
  await expect(page.getByRole("alert")).toContainText("Invalid batch recovery response");
  expect(await page.evaluate((key) => localStorage.getItem(key), markerKey)).not.toBeNull();
  await expect(page.getByTestId("batch-submit")).toBeDisabled();
});

test("pending submission discard clears its marker and permits a new explicit batch", async ({ page }) => {
  const { projectId, envelopes } = await manualScenes(page);
  const operationKey = randomUUID();
  const markerKey = `media-generation.batch-operation.${projectId}`;
  await page.evaluate(({ key, value }) => localStorage.setItem(key, JSON.stringify(value)), {
    key: markerKey, value: { project_id: projectId, operation_key: operationKey },
  });
  await page.route("**/generation-batches/operations/**", (route) =>
    route.fulfill({ status: 404, json: { status: "absent" } }));

  await page.reload();
  await page.getByRole("button", { name: "Recover pending submission" }).click();
  await expect(page.getByTestId("batch-live-status")).toContainText("Pending submission discarded; you can submit again");
  await expect.poll(() => page.evaluate((key) => localStorage.getItem(key), markerKey)).toBeNull();

  await selectCards(page, [envelopes[0]]);
  const { batch, request } = await admittedBatch(page, projectId);
  expect(request.headers()["idempotency-key"]).not.toBe(operationKey);
  expect(batch.slots).toHaveLength(1);
});

test("uncertain pending submission recovery retains its marker and blocks another batch", async ({ page }) => {
  const { projectId } = await manualScenes(page);
  const markerKey = `media-generation.batch-operation.${projectId}`;
  await page.evaluate(({ key, value }) => localStorage.setItem(key, JSON.stringify(value)), {
    key: markerKey, value: { project_id: projectId, operation_key: randomUUID() },
  });
  await page.route("**/generation-batches/operations/**", (route) =>
    route.fulfill({ status: 404, json: { status: "absent" } }));
  await page.route("**/generation-batches/recover", (route) =>
    route.fulfill({ status: 503, json: { detail: "recovery outcome is unavailable" } }));

  await page.reload();
  await page.getByRole("button", { name: "Recover pending submission" }).click();
  await expect(page.getByRole("alert")).toContainText("recovery outcome is unavailable");
  expect(await page.evaluate((key) => localStorage.getItem(key), markerKey)).not.toBeNull();
  await expect(page.getByTestId("batch-submit")).toBeDisabled();
});

test("confirmed discard clears pending state when another tab already removed its marker", async ({ page }) => {
  const { projectId } = await manualScenes(page);
  const markerKey = `media-generation.batch-operation.${projectId}`;
  await page.evaluate(({ key, value }) => localStorage.setItem(key, JSON.stringify(value)), {
    key: markerKey, value: { project_id: projectId, operation_key: randomUUID() },
  });
  await page.route("**/generation-batches/operations/**", (route) =>
    route.fulfill({ status: 404, json: { status: "absent" } }));
  await page.reload();
  await expect(page.getByRole("button", { name: "Recover pending submission" })).toBeVisible();
  await page.evaluate((key) => localStorage.removeItem(key), markerKey);

  await page.getByRole("button", { name: "Recover pending submission" }).click();
  await expect(page.getByRole("region", { name: "Batch submission recovery" })).toHaveCount(0);
  await expect(page.getByTestId("batch-live-status"))
    .toContainText("Pending submission discarded; you can submit again");
  expect(await page.evaluate((key) => localStorage.getItem(key), markerKey)).toBeNull();
});

test("confirmed discard preserves a replacement marker written by another tab", async ({ page }) => {
  const { projectId } = await manualScenes(page);
  const markerKey = `media-generation.batch-operation.${projectId}`;
  const discardedKey = randomUUID();
  const replacementMarker = { project_id: projectId, operation_key: randomUUID() };
  let releaseRecovery = () => {};
  let markRecoveryStarted = () => {};
  const recoveryKeys: string[] = [];
  let recoveryCalls = 0;
  const recoveryHeld = new Promise<void>((resolve) => { releaseRecovery = resolve; });
  const recoveryStarted = new Promise<void>((resolve) => { markRecoveryStarted = resolve; });
  await page.evaluate(({ key, value }) => localStorage.setItem(key, JSON.stringify(value)), {
    key: markerKey, value: { project_id: projectId, operation_key: discardedKey },
  });
  await page.route("**/generation-batches/recover", async (route) => {
    const operationKey = route.request().headers()["idempotency-key"] ?? "";
    recoveryKeys.push(operationKey);
    recoveryCalls += 1;
    if (recoveryCalls === 1) {
      markRecoveryStarted();
      await recoveryHeld;
    }
    return route.fulfill({ status: 200, json: {
      status: "discarded", project_id: projectId, operation_key: operationKey,
    } });
  });
  await page.reload();

  try {
    await page.getByRole("button", { name: "Recover pending submission" }).click();
    await recoveryStarted;
    await page.evaluate(({ key, value }) => localStorage.setItem(key, JSON.stringify(value)), {
      key: markerKey, value: replacementMarker,
    });
    releaseRecovery();
    await expect(page.getByRole("region", { name: "Batch submission recovery" })).toBeVisible();
    await expect(page.getByRole("button", { name: "Recover pending submission" })).toBeEnabled();
    expect(await page.evaluate((key) => localStorage.getItem(key), markerKey))
      .toBe(JSON.stringify(replacementMarker));
    await page.getByRole("button", { name: "Recover pending submission" }).click();
    await expect(page.getByRole("region", { name: "Batch submission recovery" })).toHaveCount(0);
    expect(recoveryKeys).toEqual([discardedKey, replacementMarker.operation_key]);
  } finally {
    releaseRecovery();
  }
});

test("encoded aggregate overflow admits nothing and preserves edits for a smaller submission", async ({ page }) => {
  const { projectId, envelopes } = await manualScenes(page);
  await selectCards(page, envelopes);
  // Each prompt is valid alone. UTF-8 and JSON escaping push their combined body over 64 KiB.
  const override = '雪"\\\n'.repeat(3_800);
  const bodies = envelopes.map((envelope) => ({
    scene_id: envelope.scene.scene_id, scene_revision_id: envelope.revision.revision_id,
    preview_digest: envelope.preview_digest, prompt_override: override,
    seed: null, width: 64, height: 64,
  }));
  expect(Buffer.byteLength(JSON.stringify({ items: bodies }))).toBeGreaterThan(65_536);
  expect(Buffer.byteLength(JSON.stringify({ items: bodies.slice(0, 1) }))).toBeLessThan(65_536);
  expect(JSON.stringify({ items: bodies }).length).toBeLessThan(65_536);
  for (const envelope of envelopes) {
    const field = page.getByTestId(`batch-override-${envelope.revision.revision_id}`);
    await field.evaluate((element, value) => {
      const textarea = element as HTMLTextAreaElement;
      const setValue = Object.getOwnPropertyDescriptor(HTMLTextAreaElement.prototype, "value")?.set;
      setValue?.call(textarea, value);
      textarea.dispatchEvent(new Event("input", { bubbles: true }));
    }, override);
    await expect(field).toHaveValue(override);
  }
  await page.getByTestId("batch-submit").click();
  await expect(page.getByRole("alert").filter({ hasText: /smaller|reduce/i })).toBeVisible();
  for (const envelope of envelopes) {
    await expect(page.getByTestId(`batch-select-${envelope.revision.revision_id}`)).toBeChecked();
    await expect(page.getByTestId(`batch-override-${envelope.revision.revision_id}`)).toHaveValue(override);
  }
  const session = await (await page.request.get("/api/auth/session")).json();
  const rejected = await page.request.post(batchPath(projectId), {
    headers: { "X-CSRF-Token": session.csrf_token, "Idempotency-Key": randomUUID() },
    data: { items: bodies },
  });
  expect(rejected.status()).toBe(413);
  const list = await (await page.request.get(batchPath(projectId))).json();
  expect(list.batches).toEqual([]);
  for (const envelope of envelopes) {
    const receipts = await (await page.request.get(
      `/api/projects/${projectId}/scenes/${envelope.scene.scene_id}/generations`,
    )).json();
    expect(receipts).toEqual([]);
  }
  await page.getByTestId(`batch-select-${envelopes[1].revision.revision_id}`).uncheck();
  const { batch } = await admittedBatch(page, projectId);
  expect(batch.slots).toHaveLength(1);
  expect(batch.slots[0].scene_revision_id).toBe(envelopes[0].revision.revision_id);
  await expect.poll(async () => {
    const receipt = await page.request.get(`${batchPath(projectId)}/${batch.batch_id}`);
    expect(receipt.ok()).toBe(true);
    const current = await receipt.json() as Batch;
    return current.slots[0].execution_status;
  }, { timeout: 15_000 }).toBe("succeeded");
  await expect(page.getByTestId(`batch-slot-${batch.slots[0].slot_id}`)).toContainText(/succeeded/i);
});

async function controlledBatch(page: Page) {
  const { projectId, envelopes } = await manualScenes(page);
  const batch: Batch = {
    batch_id: randomUUID(), project_id: projectId, operation_key: randomUUID(),
    slots: envelopes.map((envelope, ordinal) => ({
      effective_scene_snapshot: envelope.effective_scene_snapshot ?? undefined,
      slot_id: `slot-${ordinal}`, ordinal,
      status: "queued", execution_status: "queued", dispatch_state: "waiting",
      durable_admission: true, project_id: projectId,
      scene_id: envelope.scene.scene_id, scene_revision_id: envelope.revision.revision_id,
      operation_key: `fixture-operation-${ordinal}`,
      job_id: `fixture-job-${ordinal}`, request_id: `fixture-request-${ordinal}`,
      request_digest: "d".repeat(64), preview_digest: envelope.preview_digest!,
      compiled_prompt: envelope.compiled_prompt!, effective_prompt: envelope.compiled_prompt!,
      prompt_override: null, seed: null, width: 64, height: 64,
      artifact_id: null, priority: "normal", attempt_id: null, attempt_count: 0,
      max_attempts: 2, can_retry: false, can_cancel: true, can_prioritize: true,
      control_reason: null, cancellation_state: null, settled: false, failure: null,
    })),
  };
  const mutations: Array<{ job: string; action: string; body: unknown }> = [];
  await page.route(`**${batchPath(projectId)}**`, async (route) => {
    if (route.request().method() !== "GET") throw new Error("Unexpected batch admission in control fixture");
    const path = new URL(route.request().url()).pathname;
    await route.fulfill({ json: path === batchPath(projectId) ? { batches: [batch] } : batch });
  });
  await page.route(`**/api/projects/${projectId}/generation-jobs/*/*`, async (route) => {
    const request = route.request();
    const segments = new URL(request.url()).pathname.split("/");
    const job = segments.at(-2)!;
    const action = segments.at(-1)!;
    const slot = batch.slots.find((item) => item.job_id === job)!;
    const body = request.postDataJSON();
    mutations.push({ job, action, body });
    expect(request.method()).toBe("POST");
    expect(request.headers()["x-csrf-token"]).toBeTruthy();
    expect(body.attempt_id).toBe(slot.attempt_id);
    expect(body.execution_status).toBe(slot.execution_status);
    if (action === "priority") {
      expect(slot.can_prioritize).toBe(true);
      slot.priority = body.priority;
    } else if (action === "retry") {
      expect(slot.can_retry).toBe(true);
      Object.assign(slot, { status: "queued", execution_status: "queued", can_retry: false,
        settled: false, can_cancel: true, can_prioritize: true, failure: null });
    } else if (action === "cancel") {
      expect(slot.can_cancel).toBe(true);
      const queued = slot.execution_status === "queued";
      Object.assign(slot, { status: "canceled", execution_status: "canceled",
        can_cancel: false, can_prioritize: false, settled: queued,
        cancellation_state: queued ? "acknowledged" : "requested",
        control_reason: queued ? null : "Cancellation requested; waiting for resource settlement." });
    } else throw new Error(`Unexpected action ${action}`);
    await route.fulfill({ json: slot });
  });
  return { batch, mutations };
}

test("priority and explicit retry send attempt-fenced actions and retain keyboard focus", async ({ page }) => {
  const { batch, mutations } = await controlledBatch(page);
  const queued = batch.slots[0];
  const failed = batch.slots[1];
  Object.assign(failed, { status: "failed", execution_status: "failed", attempt_id: "failed-attempt",
    attempt_count: 1, can_retry: true, can_cancel: false, can_prioritize: false,
    settled: true, failure: "Generation failed.", failure_class: "retryable" });
  await page.reload();
  await expect(page.getByTestId(`batch-slot-${failed.slot_id}`))
    .toContainText("Failure category: retryable");
  const priority = page.getByTestId(`job-priority-${queued.job_id}`);
  await expect(priority).toHaveAccessibleName(`Set elevated priority for job ${queued.job_id}`);
  await priority.focus();
  await page.keyboard.press("Enter");
  await expect.poll(() => queued.priority).toBe("elevated");
  await expect(priority).toBeFocused();
  const retry = page.getByTestId(`job-retry-${failed.job_id}`);
  await expect(retry).toHaveAccessibleName(`Retry job ${failed.job_id}`);
  await retry.click();
  await expect.poll(() => mutations.length).toBe(2);
  expect(mutations.map((item) => item.action)).toEqual(["priority", "retry"]);
  await expect(page.getByTestId(`batch-slot-${failed.slot_id}`)).toContainText(/queued/i);
  await expect(retry).toBeDisabled();
  expect(failed.request_id).toBe("fixture-request-1");
  expect(failed.attempt_count).toBe(1);
  expect(queued.execution_status).toBe("queued");
});

test("shows a specific retry blocker without redundant eligibility guidance", async ({ page }) => {
  const { batch } = await controlledBatch(page);
  const claimed = batch.slots[0];
  const otherwiseEligible = batch.slots[1];
  for (const slot of [claimed, otherwiseEligible]) {
    Object.assign(slot, { status: "failed", execution_status: "failed", attempt_id: `attempt-${slot.slot_id}`,
      attempt_count: 1, max_attempts: 2, can_retry: false, can_cancel: false, can_prioritize: false,
      settled: true, failure: "Generation failed.", failure_class: "retryable" });
  }
  claimed.control_reason = "The shared generation resource is claimed by another job; retry when it is released.";
  otherwiseEligible.control_reason = null;

  await page.reload();

  const claimedReason = page.getByTestId(`job-control-reason-${claimed.job_id}`);
  await expect(claimedReason).toContainText(claimed.control_reason!);
  await expect(claimedReason).not.toContainText("Retry requires a safely settled eligible failure and a remaining attempt.");
  await expect(page.getByTestId(`job-control-reason-${otherwiseEligible.job_id}`))
    .toContainText("Retry requires a safely settled eligible failure and a remaining attempt.");
});

test("a delayed failure receipt re-reads both accepted retry states before clearing the marker", async ({ page }) => {
  const { batch } = await controlledBatch(page);
  const [sameAttemptRetry, newAttemptRetry] = batch.slots;
  for (const [index, slot] of batch.slots.entries()) {
    Object.assign(slot, {
      status: "failed", execution_status: "failed", dispatch_state: "failed",
      attempt_id: `failed-attempt-${index}`, attempt_count: 1, max_attempts: 2,
      can_retry: true, can_cancel: false, can_prioritize: false, settled: true,
      failure: "Generation failed.", failure_class: "retryable",
    });
  }
  const delayedFailure = structuredClone(batch);
  const markerKey = `media-generation.batch-operation.${batch.project_id}`;
  await page.evaluate(({ key, value }) => localStorage.setItem(key, JSON.stringify(value)), {
    key: markerKey, value: { project_id: batch.project_id, operation_key: batch.operation_key },
  });

  let releaseFailure = () => {};
  let releaseCurrent = () => {};
  let markFailureHeld = () => {};
  let markCurrentHeld = () => {};
  const failureGate = new Promise<void>((resolve) => { releaseFailure = resolve; });
  const currentGate = new Promise<void>((resolve) => { releaseCurrent = resolve; });
  const failureHeld = new Promise<void>((resolve) => { markFailureHeld = resolve; });
  const currentHeld = new Promise<void>((resolve) => { markCurrentHeld = resolve; });
  let operationReads = 0;
  await page.route(`**${batchPath(batch.project_id)}/operations/${batch.operation_key}`, async (route) => {
    operationReads += 1;
    if (operationReads === 1) {
      markFailureHeld();
      await failureGate;
      return route.fulfill({ json: delayedFailure });
    }
    if (operationReads === 2) {
      markCurrentHeld();
      await currentGate;
    }
    await route.fulfill({ json: structuredClone(batch) });
  });
  await page.route(`**/api/projects/${batch.project_id}/generation-jobs/${newAttemptRetry.job_id}/retry`,
    async (route) => {
      const body = route.request().postDataJSON();
      expect(body.attempt_id).toBe("failed-attempt-1");
      expect(body.execution_status).toBe("failed");
      Object.assign(newAttemptRetry, {
        status: "running", execution_status: "running", dispatch_state: "active",
        attempt_id: "retry-attempt-b", attempt_count: 2, settled: false,
        can_retry: false, can_cancel: true, can_prioritize: false,
        failure: null, failure_class: null,
      });
      await route.fulfill({ json: newAttemptRetry });
    });

  try {
    await page.reload();
    await failureHeld;
    const sameAttemptRow = page.getByTestId(`batch-slot-${sameAttemptRetry.slot_id}`);
    const newAttemptRow = page.getByTestId(`batch-slot-${newAttemptRetry.slot_id}`);
    await expect(sameAttemptRow).toContainText(/failed/i);
    await expect(newAttemptRow).toContainText("Attempts: 1/2");

    const queuedResponse = page.waitForResponse((response) =>
      response.request().method() === "POST" &&
      new URL(response.url()).pathname.endsWith(`/${sameAttemptRetry.job_id}/retry`));
    await page.getByTestId(`job-retry-${sameAttemptRetry.job_id}`).click();
    expect((await queuedResponse).ok()).toBe(true);
    await expect(page.getByTestId(`batch-slot-status-${sameAttemptRetry.slot_id}`)).toContainText(/queued/i);
    await expect(sameAttemptRow).toContainText("Attempts: 1/2");
    expect(sameAttemptRetry.attempt_id).toBe("failed-attempt-0");

    const runningResponse = page.waitForResponse((response) =>
      response.request().method() === "POST" &&
      new URL(response.url()).pathname.endsWith(`/${newAttemptRetry.job_id}/retry`));
    await page.getByTestId(`job-retry-${newAttemptRetry.job_id}`).click();
    expect((await runningResponse).ok()).toBe(true);
    await expect(page.getByTestId(`batch-slot-status-${newAttemptRetry.slot_id}`)).toContainText(/running/i);
    await expect(newAttemptRow).toContainText("Attempts: 2/2");
    expect(newAttemptRetry.attempt_id).toBe("retry-attempt-b");

    const freshLookup = page.waitForRequest((request) =>
      request.method() === "GET" &&
      new URL(request.url()).pathname === `${batchPath(batch.project_id)}/operations/${batch.operation_key}`,
      { timeout: 5_000 });
    releaseFailure();
    await freshLookup;
    await currentHeld;
    expect(operationReads).toBe(2);
    expect(await page.evaluate((key) => localStorage.getItem(key), markerKey)).not.toBeNull();
    await expect(page.getByRole("region", { name: "Batch submission recovery" })).toBeVisible();
    await expect(page.getByTestId(`batch-slot-status-${sameAttemptRetry.slot_id}`)).toContainText(/queued/i);
    await expect(page.getByTestId(`batch-slot-status-${newAttemptRetry.slot_id}`)).toContainText(/running/i);
    await expect(newAttemptRow).toContainText("Attempts: 2/2");

    releaseCurrent();
    await expect.poll(() => page.evaluate((key) => localStorage.getItem(key), markerKey)).toBeNull();
    await expect(page.getByRole("region", { name: "Batch submission recovery" })).toHaveCount(0);
    await expect(page.getByTestId(`batch-slot-status-${sameAttemptRetry.slot_id}`)).toContainText(/queued/i);
    await expect(page.getByTestId(`batch-slot-status-${newAttemptRetry.slot_id}`)).toContainText(/running/i);
    await expect(newAttemptRow).toContainText("Attempts: 2/2");
    expect(operationReads).toBe(2);
  } finally {
    releaseFailure();
    releaseCurrent();
  }
});

test("queued cancellation settles while active cancellation keeps polling through reload", async ({ page }) => {
  const { batch, mutations } = await controlledBatch(page);
  const queued = batch.slots[0];
  const active = batch.slots[1];
  Object.assign(active, { status: "running", execution_status: "running",
    attempt_id: "active-attempt", attempt_count: 1, can_prioritize: false });
  await page.reload();
  await page.getByTestId(`job-cancel-${queued.job_id}`).click();
  await expect(page.getByTestId(`batch-slot-${queued.slot_id}`)).toContainText(/canceled/i);
  expect(queued.settled).toBe(true);
  const cancel = page.getByTestId(`job-cancel-${active.job_id}`);
  await expect(cancel).toHaveAccessibleName(`Cancel job ${active.job_id}`);
  await cancel.click();
  const activeCard = page.getByTestId(`batch-slot-${active.slot_id}`);
  await expect(activeCard).toContainText(/waiting|requested|pending/i);
  expect(active.settled).toBe(false);
  await page.reload();
  await expect(activeCard).toContainText(/waiting|requested|pending/i);
  Object.assign(active, { settled: true, cancellation_state: "acknowledged",
    resource_state: "released", control_reason: null });
  await expect(activeCard.getByTestId(`batch-slot-status-${active.slot_id}`)).toHaveText("canceled");
  await expect(page.getByTestId("batch-live-status")).not.toContainText(/waiting|requested|pending/i);
  await expect(activeCard).toContainText("Settled");
  await expect(activeCard).toContainText(/canceled/i);
  expect(mutations.map((item) => item.action)).toEqual(["cancel", "cancel"]);
});

test("unsupported cancellation explains its unavailability without sending a mutation", async ({ page }) => {
  const { batch, mutations } = await controlledBatch(page);
  const unsupported = batch.slots[0];
  Object.assign(unsupported, { status: "running", execution_status: "running",
    attempt_id: "unsupported-attempt", attempt_count: 1, can_cancel: false,
    can_prioritize: false, control_reason: "This adapter does not support safe targeted cancellation." });
  const siblingBefore = JSON.stringify(batch.slots[1]);
  await page.reload();
  const cancel = page.getByTestId(`job-cancel-${unsupported.job_id}`);
  await expect(cancel).toBeDisabled();
  await expect(cancel).toHaveAccessibleName(`Cancel job ${unsupported.job_id}`);
  await expect(cancel).toHaveAccessibleDescription(/does not support safe targeted cancellation/);
  await cancel.dispatchEvent("click");
  await expect(page.getByTestId(`batch-slot-${unsupported.slot_id}`))
    .toContainText("This adapter does not support safe targeted cancellation.");
  await page.getByTestId(`job-priority-${batch.slots[1].job_id}`).focus();
  await page.keyboard.press("Tab");
  await page.keyboard.press("Shift+Tab");
  expect(mutations).toEqual([]);
  expect(JSON.stringify(batch.slots[1])).toBe(siblingBefore);
});
