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
