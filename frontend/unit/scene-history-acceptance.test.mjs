import assert from "node:assert/strict";
import test from "node:test";
import { canApplySceneHistoryResponse } from "../src/sceneHistoryAcceptance.ts";

test("history requires an active request, the selected Scene, and the current generation view", () => {
  const currentRequest = {
    active: true,
    requestedSceneId: "scene-a",
    selectedSceneId: "scene-a",
    requestEpoch: 3,
    currentEpoch: 3,
  };

  assert.equal(canApplySceneHistoryResponse(currentRequest), true);
  assert.equal(canApplySceneHistoryResponse({ ...currentRequest, selectedSceneId: "scene-b" }), false);
  assert.equal(canApplySceneHistoryResponse({ ...currentRequest, active: false }), false);
  assert.equal(canApplySceneHistoryResponse({ ...currentRequest, currentEpoch: 4 }), false);
});
