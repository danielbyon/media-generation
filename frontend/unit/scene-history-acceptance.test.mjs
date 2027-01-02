import assert from "node:assert/strict";
import test from "node:test";
import {
  canApplySceneHistoryResponse,
  sceneGenerationHistoryVersion,
} from "../src/sceneHistoryAcceptance.ts";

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

test("history versions ignore only integrity observation timestamps", () => {
  const receipt = {
    job_id: "job-a",
    request_digest: "a".repeat(64),
    priority: "normal",
    execution_status: "succeeded",
    execution_provenance: {
      output: {
        artifact_id: "artifact-a",
        sha256: "b".repeat(64),
        integrity_status: "ok",
        integrity_checked_at: "2026-01-01T00:00:00Z",
      },
      attempts: [{
        attempt_id: "attempt-a",
        status: "succeeded",
        output: {
          artifact_id: "artifact-a",
          sha256: "b".repeat(64),
          integrity_status: "ok",
          integrity_checked_at: "2026-01-01T00:00:00Z",
        },
      }],
    },
  };
  const refreshed = structuredClone(receipt);
  refreshed.execution_provenance.output.integrity_checked_at = "2026-01-02T00:00:00Z";
  refreshed.execution_provenance.attempts[0].output.integrity_checked_at = "2026-01-02T00:00:00Z";

  assert.equal(sceneGenerationHistoryVersion([receipt]), sceneGenerationHistoryVersion([refreshed]));
  assert.equal(receipt.execution_provenance.output.integrity_checked_at, "2026-01-01T00:00:00Z");

  const changedFields = [
    { ...receipt, job_id: "job-b" },
    { ...receipt, request_digest: "c".repeat(64) },
    { ...receipt, priority: "elevated" },
    { ...receipt, execution_status: "failed" },
    {
      ...receipt,
      execution_provenance: {
        ...receipt.execution_provenance,
        output: { ...receipt.execution_provenance.output, integrity_status: "missing" },
      },
    },
    {
      ...receipt,
      execution_provenance: {
        ...receipt.execution_provenance,
        attempts: [{
          ...receipt.execution_provenance.attempts[0],
          output: { ...receipt.execution_provenance.attempts[0].output, sha256: "d".repeat(64) },
        }],
      },
    },
  ];
  for (const changed of changedFields) {
    assert.notEqual(sceneGenerationHistoryVersion([receipt]), sceneGenerationHistoryVersion([changed]));
  }
});
