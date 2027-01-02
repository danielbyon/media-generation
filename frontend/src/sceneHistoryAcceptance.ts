import type { SceneGenerationOutput, SceneGenerationReceipt } from "./sceneApi";

/** A history response is usable only while its Scene and view still match the request. */
export function canApplySceneHistoryResponse(input: {
  active: boolean;
  requestedSceneId: string;
  selectedSceneId: string | null;
  requestEpoch: number;
  currentEpoch: number;
}): boolean {
  return input.active &&
    input.requestedSceneId === input.selectedSceneId &&
    input.requestEpoch === input.currentEpoch;
}

function outputHistoryVersion(
  output: SceneGenerationOutput | null | undefined,
): SceneGenerationOutput | null | undefined {
  if (output == null) return output;
  const version = { ...output };
  delete version.integrity_checked_at;
  return version;
}

/** Keep history epochs stable when an integrity check only refreshes its observation time. */
export function sceneGenerationHistoryVersion(
  receipts: readonly SceneGenerationReceipt[],
): string {
  return JSON.stringify(receipts.map((receipt) => {
    const provenance = receipt.execution_provenance;
    if (!provenance) return receipt;
    return {
      ...receipt,
      execution_provenance: {
        ...provenance,
        ...(provenance.output === undefined
          ? {}
          : { output: outputHistoryVersion(provenance.output) }),
        ...(provenance.attempts === undefined
          ? {}
          : {
              attempts: provenance.attempts.map((attempt) => ({
                ...attempt,
                ...(attempt.output === undefined
                  ? {}
                  : { output: outputHistoryVersion(attempt.output) }),
              })),
            }),
      },
    };
  }));
}
