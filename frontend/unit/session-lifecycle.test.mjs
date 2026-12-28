import assert from "node:assert/strict";
import test from "node:test";
import { startSessionLifecycle } from "../src/creator/sessionLifecycle.ts";

test("each effect setup starts a session check after the previous cleanup invalidates it", () => {
  const windowTarget = new EventTarget();
  const documentTarget = new EventTarget();
  let visible = true;
  let generation = 0;
  let checks = 0;
  let invalidations = 0;
  let expiryTimerActive = false;
  let expiryArms = 0;
  let expiryClears = 0;
  const events = [];
  const refresh = () => {
    checks += 1;
    generation += 1;
    events.push("refresh");
  };
  const rearmExpiryTimer = () => {
    expiryTimerActive = true;
    expiryArms += 1;
    events.push("rearm");
  };
  const invalidate = () => {
    invalidations += 1;
    generation += 1;
    events.push("invalidate");
  };
  const clearExpiryTimer = () => {
    expiryTimerActive = false;
    expiryClears += 1;
    events.push("clear-expiry");
  };
  const isVisible = () => visible;

  const cleanupFirstSetup = startSessionLifecycle(
    refresh, invalidate, rearmExpiryTimer, clearExpiryTimer, windowTarget, documentTarget, isVisible,
  );
  const firstGeneration = generation;
  assert.equal(expiryTimerActive, true);
  assert.deepEqual(events.slice(0, 2), ["rearm", "refresh"]);
  cleanupFirstSetup();
  assert.ok(generation > firstGeneration);
  assert.equal(expiryTimerActive, false);
  assert.equal(expiryClears, 1);
  assert.deepEqual(events.slice(2), ["invalidate", "clear-expiry"]);

  const cleanupSecondSetup = startSessionLifecycle(
    refresh, invalidate, rearmExpiryTimer, clearExpiryTimer, windowTarget, documentTarget, isVisible,
  );
  assert.equal(checks, 2);
  assert.equal(invalidations, 1);
  assert.equal(expiryTimerActive, true);
  assert.equal(expiryArms, 2);
  assert.deepEqual(events.slice(4), ["rearm", "refresh"]);
  const secondGeneration = generation;

  visible = false;
  windowTarget.dispatchEvent(new Event("pageshow"));
  documentTarget.dispatchEvent(new Event("visibilitychange"));
  assert.equal(checks, 2);

  visible = true;
  windowTarget.dispatchEvent(new Event("pageshow"));
  assert.equal(checks, 3);
  assert.ok(generation > secondGeneration);
  cleanupSecondSetup();
  assert.equal(invalidations, 2);
  assert.equal(expiryTimerActive, false);
  assert.equal(expiryClears, 2);
});
