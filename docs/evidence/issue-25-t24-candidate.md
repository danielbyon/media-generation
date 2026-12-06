# Issue #25 T24 candidate evidence

## 1. Bootstrap record

- Repository: `danielbyon/media-generation`
- Worktree: `/Users/daniel/.codex/worktrees/t24-scene-prompt-revisions/media-generation`
- Branch: `codex/t24-scene-prompt-revisions`
- Origin: `git@github.com:danielbyon/media-generation.git`
- Starting commit: `4889b187d0d10c5edf35085a56353cb7969762a4`
- Issue: #25, `[V1 T24] Structured scenes and exact prompt revisions`
- GitHub identity: `danielbyon`
- Governing process: [`a536fa90a473c346ac5df8b12125a6d2e877ee78`](https://github.com/danielbyon/development-process/blob/a536fa90a473c346ac5df8b12125a6d2e877ee78/docs/PROCESS.md)
- Task-root enrollment: `never-enrolled`; use the pinned manual execution contract. The approved-root registry lists the primary checkout for this repository, but not the T24 worktree. Worktree-bound Delegation v3 registration and administration were not verified, so no delegated run was created.
- Tool setup: CodeGraph and TokenSave are available on this worktree and report `codex/t24-scene-prompt-revisions` as the active candidate branch. Serena is initialized on the same path; no language server was available.
- Follow-up review started at PR #70 head `ce8ea6fa179266d4ce30de55809469b9df5c97f4`, tree `343cad6466fe513a396a2b374ed676c10a711c42`, with baseline `4889b187d0d10c5edf35085a56353cb7969762a4`.

The primary checkout was clean on `main` at the starting commit. A filesystem scan found only that checkout and the preserved T11 checkout sharing its Git directory. The proposed T24 branch and worktree path were unused. T11 and its evidence remain untouched.

## 2. Baseline validation

The baseline is commit `4889b187d0d10c5edf35085a56353cb7969762a4`.

| Check | Result |
| --- | --- |
| `make check PYTHON=./.venv/bin/python` | Passed: 2,593 tests, 5 skipped, 348.21 seconds. |
| `make frontend-check PYTHON=./.venv/bin/python` | 24 passed, 1 failed on two runs. The existing `character-profile-real-backend.spec.ts` test received `login temporarily unavailable` after sign-in and never reached the Projects view. |

The first backend collection attempt used the primary checkout's virtualenv and stopped because `jsonschema` was missing. A worktree-local environment installed from `pyproject.toml` completed the full check. The browser failure reproduces on the unchanged baseline and remains unexplained; compare it with the candidate without treating it as a T24 regression.

## 3. Candidate validation

The validation below covers the corrected source and generated assets, including the separate Scene-save and generation recovery hooks, per-tab marker ownership, recovery rescan after an operation clears and the installed-wheel flow. Backend source has not changed since the full `make check` run.

Scene revisions persist structured intent with a pinned CharacterRevision. Generation requests bind to an explicitly selected saved revision; draft edits must be saved or discarded first. The workspace offers Save Revision, Generate, and Save & Generate. Save & Generate writes the revision before submitting its generation request. A failed submission can be retried from the saved revision without creating another revision.

An exact prompt override is kept on the immutable GenerationRequest and does not change scene structure. Before submission, the browser writes the exact payload and operation key to `sessionStorage`; `localStorage` keeps recovery metadata only. On refresh, the workspace checks the server receipt first and offers replay only with the original payload and key when that payload is still available. If it is gone, the marker remains for reconciliation.

Each operation has a separate recovery marker, so concurrent tabs retain separate pending requests. Save & Generate uses the revision returned by the save response, so submission does not depend on a follow-up Scene read. If the payload is missing, the creator can recheck the receipt and reconcile only after the server confirms that no request was admitted. Uncertain network outcomes keep the original payload and marker. A committed receipt with mismatched content enters conflict recovery and preserves the marker. A generation 409 also keeps the marker and payload for reconciliation. A definitive 422 with an absent receipt clears the rejected operation; a corrected request uses a new operation key.

The store requires schema version 15. It rejects a version-14 database without migrating or resetting it. Use a separate version-15 database; any reset requires explicit authorization.

| Check | Result |
| --- | --- |
| `make check PYTHON=./.venv/bin/python` | Passed: 2,638 tests, 5 skipped, 300.05 seconds. Three skips require native Linux/APEX qualification. |
| `make frontend-check PYTHON=./.venv/bin/python` | Passed: 57 Playwright tests (15.5 seconds) against the installed wheel. The check typechecked and built the frontend, built and installed the wheel, and verified 31 installed-wheel static asset URLs. Wheel SHA-256: `d5249a58303d7631956065a72cb54cc8eb714e9517d53028a03a5fb488d7b2d8`. |
| Focused Scene and generation browser tests | Passed: 32 installed-wheel tests, including exact replay, receipt reconciliation, whitespace-only override rejection, conflict dismissal followed by recovery of the next owned marker, rejected Scene-save recovery revealing a closed-tab operation, stale-head handling, pinned CharacterRevision display, cross-tab isolation, late responses after Project switches, F10–F12 regressions, and the real-backend save/generate/reopen flow. Included in the 57-test run. |
| Focused Python acceptance tests | Passed: 166 tests across Scene, generation binding, prompt override, adapter and Metal modules. |
| Branch-aware coverage for changed backend modules | 77% combined statement and branch coverage across `domain.py` (83%), `scene_service.py` (97%), `scenes.py` (84%) and `web.py` (72%). This measures whole-module coverage for the focused test set, not only changed lines. Frontend coverage was not measured. |
| `git diff --check` | Passed after the final evidence update. |
| Hosted GitHub Actions | The [`Python tests` workflow, run #140](https://github.com/danielbyon/media-generation/actions/runs/47630659730) passed `web`, `test (ubuntu-24.04)` and `test (macos-latest)` on application correction commit `25549473023978d29fd5e459290f83d7f8e2f589`. That run includes the F10–F12 source, browser regressions and generated bundle. |

No physical Metal or model qualification was performed. Saving a SceneRevision records creative intent; it does not accept the generated image.

## 4. Independent-review corrections

The independent ChatGPT review examined PR #70 at `45464069847dc277612c94ee67443b616223fc69` and reported nine findings. Their requested corrections and dispositions are summarized below.

| Finding | Disposition | Evidence |
| --- | --- | --- |
| F01 — Generation idempotency conflicts | PASS | `test_generation_idempotency_conflicts_do_not_return_or_create_a_receipt` checks same-key replay and changed request content across SceneRevision, override, seed and dimensions. Conflicts do not produce an admission receipt or an extra job. |
| F02 — Scene save and Save & Generate recovery | PASS | Scene browser tests cover lost responses, committed and absent receipts, refresh, Project switching, stale heads, exact replay, retry without a second SceneRevision and isolation from another tab's operations. Recovery payloads and per-tab ownership markers stay in `sessionStorage`; persistent browser storage keeps operation metadata only. |
| F03 — Authoritative compiled prompt | PASS | `test_compiled_prompt_preview_matches_the_normalized_admitted_prompt` compares the preview with the admitted normalized prompt. Exact override tests preserve Unicode, line endings and surrounding whitespace. |
| F04 — Runtime adapter and prompt views | PASS | The workspace identifies the active deterministic adapter, distinguishes compiled, override and effective prompts, and says when no backend template applies. `test_scene_runtime_exposes_only_safe_adapter_identity` checks the runtime response omits private configuration. |
| F05 — Pinned CharacterRevision attributes | PASS | The real installed-wheel browser flow creates a second CharacterRevision, refreshes the Scene choices, selects it and checks its attribute value and lock state. |
| F06 — Optional scene fields | PASS | `test_whitespace_only_scene_descriptors_are_saved_as_absent` verifies normalization. Prompt override tests continue to reject whitespace-only overrides. |
| F07 — Explicit conflict reconciliation | PASS | Browser recovery tests keep mismatched receipts blocked, distinguish missing payload from verified content and require explicit reconciliation before clearing an unresolved marker. |
| F08 — Immediate generation history | PASS | `shows generation history immediately after Save & Generate succeeds` checks the initial receipt updates history without a follow-up Scene read. |
| F09 — Installed-wheel end-to-end flow | PASS | `scene-generation-real-backend.spec.ts` uses the installed wheel and deterministic backend to create a Character, save a Scene, submit an exact override, fetch and decode the artifact, then reopen history after refresh. |
| F10 — Scene-scoped receipt presentation | PASS | `does not mix a newly discovered other-Scene receipt into current history or inputs` discovers Scene B's receipt after Scene A's marker clears and verifies Scene A's history and inputs remain scoped to Scene A. `does not restore a receipt over a new Scene draft after the user changes Scenes` covers a late receipt after an explicit New Scene selection. `does not load generation inputs from a recovered historical revision` verifies that an older revision's receipt does not replace inputs for the selected head. |
| F11 — Truthful effective prompt preview | PASS | `does not present a saved compiled prompt as effective after structured edits` checks that a structured draft is labeled uncompiled, the older saved preview remains identified as such, and an exact override stays inspectable. |
| F12 — Affirmative receipt absence | PASS | `keeps generation recovery blocked when receipt lookup returns unexpected JSON` and `does not reconcile a missing payload when receipt lookup returns unexpected JSON` verify malformed responses preserve markers and do not enable replay or missing-payload reconciliation. Only an explicit `status: "absent"` enables those paths. |

The remaining acceptance gaps named in the handoff also have focused tests: `test_queued_scene_generation_stays_pinned_after_head_advance_and_restart` checks the original queued bindings after a head change and restart; Scene-store tests inject create and revision write failures and verify rollback; SD-C++ tests verify exact override bytes in invocation and provenance; and Metal tests exercise unsupported values through the real input-envelope validation path. Scene API tests cover authentication, Origin/CSRF checks, wrong-scope access, publication integrity and bounded artifact transfers.

## 5. PAC/TAC dispositions

`PASS` records evidence for the approved behavior. `PARTIAL` records an item with a remaining boundary or an external check that has not run.

### 5.1. Product acceptance

| ID | Disposition | Evidence and boundary |
| --- | --- | --- |
| PAC-1 | PASS | `test_scene_web_api.py` and the installed-wheel Scene browser tests cover Scene creation, reopening, editing and saving. |
| PAC-2 | PASS | `test_scene_store.py` and `test_scene_service.py` cover stable identity, immutable revisions and revision history. |
| PAC-3 | PASS | `test_scene_generation.py`, `test_generation_binding.py` and browser tests cover explicit saved SceneRevision and CharacterRevision bindings. |
| PAC-4 | PASS | The active deterministic adapter reports no applicable backend template. The workspace distinguishes the saved compiled preview, an uncompiled structured draft and an exact override; browser coverage checks the draft state. Real Mac adapter integration and model-specific formatting/template inspection belong to Issue #69 under the approved T24 scope. |
| PAC-5 | PASS | `test_generation_prompt_override.py` checks exact Unicode, CRLF and trailing-space dispatch; browser recovery tests verify exact replay without changing structured fields. |
| PAC-6 | PASS | Save Revision and Save & Generate persist an explicit new SceneRevision. Saving records intent and does not mark an image accepted. |
| PAC-7 | PASS | Scene requests pin an immutable CharacterRevision, scene APIs reject fields outside the scene contract, and mismatched revision pins are rejected. Covered by `test_scene_generation.py`, `test_character_schema.py` and `test_scene_web_api.py`. Free-text semantic contradictions and generated pixels are not classified. |
| PAC-8 | PASS | `test_queued_scene_generation_stays_pinned_after_head_advance_and_restart` verifies the admitted request retains its Scene, Character, prompt and reference bindings after the Scene head advances and the service restarts. |

### 5.2. Technical acceptance

| ID | Disposition | Evidence and boundary |
| --- | --- | --- |
| TAC-1 | PASS | `test_scenes.py` covers validated engine-neutral Scene and revision contracts. |
| TAC-2 | PASS | Scene-store tests cover revision append, head compare-and-swap, replay and immutable history. `test_failed_initial_scene_revision_insert_rolls_back_scene_and_operation` and `test_failed_scene_revision_insert_rolls_back_head_and_operation` inject write failures and verify transaction rollback. |
| TAC-3 | PASS | `test_scene_generation.py` and `test_scene_web_api.py` cover Project, CharacterRevision and SceneRevision association checks. |
| TAC-4 | PASS | `test_generation_binding.py`, `test_scene_store.py` and `test_scene_web_api.py` cover durable prompt and scene snapshots. |
| TAC-5 | PASS | ComfyUI and SD-C++ tests verify exact prompt dispatch; `test_exact_prompt_override_reaches_sd_cpp_invocation_and_provenance` checks invocation arguments and resolved provenance. `test_metal_input_envelope_rejects_unsupported_values` exercises unsupported inputs through the actual Metal envelope validator. No physical inference was run. |
| TAC-6 | PASS | Backend idempotency, stale-head and conflicting-operation tests pass; browser coverage verifies exact replay, 409 marker retention, and that invalid receipt responses do not enable replay or missing-payload reconciliation. |
| TAC-7 | PASS | The full backend suite covers execution, recovery, publication and artifact access invariants. Physical Metal/model qualification remains outside T24. |
| TAC-8 | PASS | `test_scene_web_api.py` and `test_web_persistence.py` cover authenticated Project APIs and protected artifact access. |
| TAC-9 | PASS | `test_store_schema.py` verifies schema 15 initialization and unchanged refusal of incompatible schema-14 databases. |
| TAC-10 | PASS | The unchanged backend candidate passed `make check` (2,638 passed, 5 skipped); this frontend-only delta reused that evidence. The final frontend candidate passed `make frontend-check` with 57 installed-wheel browser tests. Focused branch-aware coverage is 77% across the four changed backend modules; this is not a numerical gate. |
| TAC-11 | PASS | Independent ChatGPT inspection covered F01–F09 through reviewed head `ce8ea6fa179266d4ce30de55809469b9df5c97f4`; final local Cubic review covered F10–F12 and returned no findings. An earlier Cubic suggestion about Project-switch queueing was assessed and remains disputed as described below. No hosted PR review was requested. |

Coverage is 77% across the four changed backend modules when statements and branches are counted. The focused run does not represent whole-repository or frontend coverage. The plan's 90% coverage aim is not a merge gate. The F10–F12 changes do not touch backend source or backend tests, so the previously recorded full backend check remains applicable.

## 6. Review and remaining limits

Local Cubic review findings were handled as follows:

| Finding | Disposition |
| --- | --- |
| Recovery component owned separate generation and Scene mutation state machines. | Split protocol state into `useSceneGenerationRecovery` and `useSceneMutationRecovery`. |
| The combined recovery hook became too large. | Kept the two protocols in separate hooks and added the small `useSceneRecovery` coordinator for shared Save & Generate sequencing. |
| Generation receipt acceptance logic was duplicated. | Routed receipt acceptance through one shared transition. |
| A second tab could see and clear a marker whose exact payload belonged to another tab. | Added per-tab ownership metadata in `sessionStorage`; added a cross-tab regression test. |
| Save & Generate crossed two recovery controllers. | Made `useSceneRecovery` own the staged save-and-submit continuation. |
| A late receipt could update the workspace after switching Projects. | `App` keys `SceneWorkspace` by selected Project, so callbacks from an older instance remain attached to its original Project. Additional guards discard results if the Project prop changes within an instance. |
| A late Scene read could apply stale data after switching Projects. | The Project-specific key isolates workspace state. `refreshScene`, `chooseScene`, and `chooseRevision` also discard late results if the Project prop changes within an instance; a browser test releases a pending read after switching Projects. |
| A durable receipt could omit compiled and effective prompts and still match a request with no override. | Require explicit receipt and stored-payload values before comparing nullable fields; the regression confirms that the conflict marker remains available. |
| Manual generation receipt checks could apply a response to a newly selected Project. | Disputed: the Project-specific key keeps the check in the original workspace instance. The delayed-check regression confirms Project B stays empty while Project A's operation completes. |
| Scene-save callbacks and Save & Generate could submit or display data in another Project. | Disputed: the coordinator and save callbacks remain inside the Project-keyed `SceneWorkspace`. The delayed Save & Generate regression verifies the request targets Project A with its persisted revision and leaves Project B empty. |
| P2 — Scene-save and generation recovery duplicate the storage lifecycle. | Disputed: each operation type has a distinct marker, payload and receipt contract. A shared abstraction would widen the design without addressing a demonstrated failure. |
| P2 — Startup receipt checks run serially. | Disputed: Scene-save recovery may create the generation continuation marker that the next check must inspect. The current order preserves that Save & Generate recovery chain. |
| One malformed marker could stop scanning later operations. | Catch parse failures per marker and continue; added a regression test. |
| Persistent operation markers were undiscoverable after the owning tab closed. | Scan persistent metadata when the new tab has no session-owned marker. A short activity lease hides operations still owned by another open tab; `pagehide` removes it and stops its heartbeat, while `pageshow` restores it after cached navigation. A 60-second expiry covers abrupt browser termination. The installed-wheel regression closes a tab with both generation and Scene-save markers, verifies receipt lookups without automatic POSTs, and requires explicit reconciliation. |
| P2 — Whitespace-only exact overrides bypassed validation in direct Generate. | Fixed with a shared prompt-override validator used by Generate and Save & Generate. The browser regression confirms the error is shown before a generation request is sent. |
| Cubic P2 — recovery checks only the newest owned marker per operation type. | Disputed: the supported workspace flow blocks edits and submissions while an operation is pending. Markers remain stored; clearing the visible marker changes the coordinator signature and starts receipt recovery for the next marker. Conflict dismissal now follows the same rescan path. This serial flow avoids a multi-operation recovery interface without losing older markers. |
| Cubic P2 — dismissing a conflict did not rescan pending operations. | Fixed: both generation and Scene-save conflict dismissal use the coordinator's clear-and-rescan path. The browser regression dismisses a newer conflicting generation and verifies that recovery checks the next owned marker. |
| Cubic P2 — a rejected Scene save could clear its marker without checking a newly visible operation. | Fixed: definitive 409/422 rejection paths rescan after the save marker clears. The regression closes a tab during the rejected save's receipt check and verifies that the remaining operation is found without an automatic POST. |
| Candidate evidence contained a machine-local attachment path. | Removed the unresolvable filesystem path; the evidence summarizes the review findings and correction dispositions directly. |
| Earlier Cubic P1 — a 409/422 rejection followed by an absent receipt could lose a committed Scene save if receipt visibility were delayed. | Disputed for this backend's atomic SQLite and read-after-write receipt contract, detailed below. |
| Exact prompt overrides could be treated as receipt conflicts after backend normalization. | Disputed: the backend normalizes compiled `prompt` but preserves `prompt_override`; `effective_prompt` returns the exact override. `test_generation_uses_saved_revision_exact_override_and_verified_artifact_route` asserts matching Unicode, CRLF and trailing-space values in both the admission response and GET receipt. |
| Recovery skipped another inactive-tab marker while this tab owned a generation marker. | Fixed: after an action clears a previously visible marker, the coordinator rescans and checks the newly visible marker. The browser regression verifies receipt-first recovery and retains a closed tab's metadata marker when its exact payload is unavailable. |
| F10 — A recovered receipt for another Scene could enter the visible history and replace editor inputs. | Fixed: accepted and reconciled receipts are queued by Project and Scene. The editor restores inputs only when the receipt's revision is selected. Browser regressions cover a newly discovered Scene B operation after Scene A's marker clears and recovery for a historical revision. |
| Cubic P2 — An accepted receipt could restore inputs after the user selected New Scene. | Fixed: queued receipts restore inputs only during initial workspace loading. After a deliberate New Scene selection, queued receipts update the matching Scene's history without restoring prompt, seed or dimensions. `does not restore a receipt over a new Scene draft after the user changes Scenes` reproduces the late response and checks the inputs after switching back. |
| F11 — The effective prompt panel could show the saved compiled prompt while Save & Generate used a dirty draft. | Fixed: the panel labels a dirty structured draft as not yet compiled, identifies the saved preview as belonging to the selected revision, and keeps an exact override visible. Save Revision → inspect → Generate and Save & Generate remain available. |
| F12 — Unexpected receipt responses could be treated as proof of absence. | Fixed: only an explicit `status: "absent"` enables replay or missing-payload reconciliation. Unexpected JSON keeps the marker; the missing-payload regression verifies that reconciliation stays unavailable. |
| Cubic P2 — A queued receipt could be restored after a Project switch. | Disputed: receipt callbacks reject a Project mismatch, queued receipts carry their `project_id`, and `applySceneData` drains only matching Project and Scene IDs. `App` keys `SceneWorkspace` by the selected Project, so switching Projects remounts the workspace. If the same Project and Scene are later selected, retaining that receipt is valid history. |

The earlier local Cubic review of the F01–F09 recovery fixes found no issues. The first F10–F12 review raised a P2 claiming queued receipts could cross Project switches. I disputed it after checking the Project and Scene guards and the Project-keyed workspace lifecycle. The next pass raised a separate P2: an accepted receipt could overwrite a New Scene draft after the user reopened its original Scene. The new browser regression reproduced that case, and the initial-loading guard fixed it. The final post-fix Cubic review returned no findings and exited successfully. The follow-up reviews used `cubic review --json --print-logs` from the worktree without a task-specific review prompt. Cubic reported that repository-side context was unavailable, but it read the local worktree files. Earlier reviews reported a P1 about absent receipt handling and P2 findings about whitespace validation, serial marker recovery, conflict dismissal and rejected-save recovery. The P1 and serial-recovery concern remain disputed under the backend transaction contract and supported UI flow; the other findings have browser regressions. No hosted review was requested.

An earlier addressed Cubic P1 said the browser stopped finding persistent markers after the owner tab closed. The activity lease is renewed only while the tab owns a pending Scene operation, so unrelated workspace sessions do not add storage entries. The new installed-wheel regression checks that the closed tab's generation and Scene-save markers remain visible for reconciliation.

An earlier Cubic P1 concerned Scene mutation recovery: after the server rejects an operation and the receipt lookup reports absent, the client clears the marker. Cubic says delayed receipt visibility could hide a committed save; the concern is disputed under this backend's transaction contract.

That scenario does not match this backend's transaction contract. `SQLiteStore.append_scene_revision` checks an existing operation key inside `BEGIN IMMEDIATE`, returns the persisted revision for a matching replay, and writes the revision and Scene head in the same transaction. The transaction context commits before the POST returns or rolls back on exception. The operation-receipt endpoint reads the same SQLite database. A stale-head conflict is raised before insert; invalid request data is rejected before the revision write. Therefore an accepted save is visible to the subsequent receipt lookup, while a definitive stale-head or validation rejection has no committed receipt.

Generation admission follows the same rule. `_admit` validates before calling `create_queued_execution`, which atomically stores the request, job and Scene binding. When submission raises a validation or admission error, the generation route checks the same database for a matching durable receipt before returning 422; the GET operation endpoint reads that database and returns the durable receipt when present. Idempotency conflicts return 409 and the browser keeps those markers for reconciliation. Thus a 422 with no receipt means no durable admission under this local SQLite contract. The existing store tests cover head compare-and-swap, rollback and idempotent replay after the head moves; browser tests cover stale-head handling, validation rejection and receipt reconciliation.

Cubic's exact-override P1 is also disputed by the API contract. `GenerationRequest` normalizes its compiled `prompt` but stores `prompt_override` unchanged, and `effective_prompt` returns that raw override. `_scene_generation_response` serializes both values from the durable request. `test_generation_uses_saved_revision_exact_override_and_verified_artifact_route` sends a Unicode override with CRLF and trailing spaces, then checks the exact value in both the admission response and operation receipt. The frontend compares the submitted override with the receipt override and effective prompt. No change was needed; this finding conflates compiled-prompt normalization with the separate override field.

Independent ChatGPT inspection covered F01–F09 through reviewed head `ce8ea6fa179266d4ce30de55809469b9df5c97f4`. Those designs remain closed. Local Cubic reviewed the F10–F12 correction delta; one Project-queue finding remains disputed as described above. PR #70 remains a draft; no hosted review was requested.

- `sessionStorage` survives refresh but not tab closure or browser termination. If the payload is lost, the metadata marker remains for explicit reconciliation. An abrupt exit that skips `pagehide` can delay discovery in another tab until the 60-second activity lease expires.
- Existing schema-14 databases are rejected without modification. Provision schema 15 separately; do not reset the database without owner authorization.
- The deterministic adapter has no applicable backend template to inspect. The approved T24 scope accepts that boundary; Issue #69 owns real Mac adapter integration and model-specific formatting/template inspection. The 77% backend coverage measurement is not a numerical gate.
- Physical Metal inference, model installation and pixel-level acceptance were not performed. Those checks remain outside T24; do not treat them as completed evidence.

## 7. F01–F09 correction path inventory

The correction delta from the reviewed PR head `45464069847dc277612c94ee67443b616223fc69` contains 26 paths: 20 modified files, one deleted asset and five new files.

| Status | Path |
| --- | --- |
| M | `docs/evidence/issue-25-t24-candidate.md` |
| M | `frontend/e2e/character-operation-recovery.spec.ts` |
| M | `frontend/e2e/character-revisions.spec.ts` |
| M | `frontend/e2e/project-reference-isolation.spec.ts` |
| M | `frontend/e2e/scene-revisions.spec.ts` |
| A | `frontend/e2e/scene-generation-real-backend.spec.ts` |
| M | `frontend/playwright.config.ts` |
| M | `frontend/src/App.tsx` |
| M | `frontend/src/CharacterWorkspace.tsx` |
| M | `frontend/src/SceneWorkspace.tsx` |
| M | `frontend/src/sceneApi.ts` |
| A | `frontend/src/useSceneGenerationRecovery.ts` |
| A | `frontend/src/useSceneMutationRecovery.ts` |
| A | `frontend/src/useSceneRecovery.ts` |
| M | `src/media_generation/domain.py` |
| M | `src/media_generation/scene_service.py` |
| M | `src/media_generation/scenes.py` |
| M | `src/media_generation/web.py` |
| D | `src/media_generation/web_static/assets/index-DJB_rFiK.js` |
| A | `src/media_generation/web_static/assets/index-Biy6pr3p.js` |
| M | `src/media_generation/web_static/index.html` |
| M | `tests/test_engine_adapter.py` |
| M | `tests/test_metal_engine.py` |
| M | `tests/test_scene_generation.py` |
| M | `tests/test_scene_store.py` |
| M | `tests/test_scene_web_api.py` |

## 8. F10–F12 correction-delta inventory

This delta starts from reviewed PR head `ce8ea6fa179266d4ce30de55809469b9df5c97f4` (tree `343cad6466fe513a396a2b374ed676c10a711c42`). It contains seven paths: five modified files, one deleted bundle and one new bundle.

| Status | Path |
| --- | --- |
| M | `docs/evidence/issue-25-t24-candidate.md` |
| M | `frontend/e2e/scene-revisions.spec.ts` |
| M | `frontend/src/SceneWorkspace.tsx` |
| M | `frontend/src/sceneApi.ts` |
| D | `src/media_generation/web_static/assets/index-Biy6pr3p.js` |
| M | `src/media_generation/web_static/index.html` |
| A | `src/media_generation/web_static/assets/index-Cu8jPTRY.js` |
