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

The primary checkout was clean on `main` at the starting commit. A filesystem scan found only that checkout and the preserved T11 checkout sharing its Git directory. The proposed T24 branch and worktree path were unused. T11 and its evidence remain untouched.

## 2. Baseline validation

The baseline is commit `4889b187d0d10c5edf35085a56353cb7969762a4`.

| Check | Result |
| --- | --- |
| `make check PYTHON=./.venv/bin/python` | Passed: 2,593 tests, 5 skipped, 348.21 seconds. |
| `make frontend-check PYTHON=./.venv/bin/python` | 24 passed, 1 failed on two runs. The existing `character-profile-real-backend.spec.ts` test received `login temporarily unavailable` after sign-in and never reached the Projects view. |

The first backend collection attempt used the primary checkout's virtualenv and stopped because `jsonschema` was missing. A worktree-local environment installed from `pyproject.toml` completed the full check. The browser failure reproduces on the unchanged baseline and remains unexplained; compare it with the candidate without treating it as a T24 regression.

## 3. Candidate validation

Backend and frontend validation ran after the last source and asset changes. No source or asset files changed afterward; this evidence record was updated to correct the coverage dispositions and results.

Scene revisions persist structured intent with a pinned CharacterRevision. Generation requests bind to an explicitly selected saved revision; draft edits must be saved or discarded first. The workspace offers Save Revision, Generate, and Save & Generate. Save & Generate writes the revision before submitting its generation request. A failed submission can be retried from the saved revision without creating another revision.

An exact prompt override is kept on the immutable GenerationRequest and does not change scene structure. Before submission, the browser writes the exact payload and operation key to `sessionStorage`; `localStorage` keeps recovery metadata only. On refresh, the workspace checks the server receipt first and offers replay only with the original payload and key when that payload is still available. If it is gone, the marker remains for reconciliation.

Each operation has a separate recovery marker, so concurrent tabs retain separate pending requests. Save & Generate uses the revision returned by the save response, so submission does not depend on a follow-up Scene read. If the payload is missing, the creator can recheck the receipt and explicitly complete reconciliation after the server confirms that no request was admitted. A 409 conflict keeps the original payload and marker. After refresh, replay is offered only if a receipt lookup finds no admission.

The store requires schema version 15. It rejects a version-14 database without migrating or resetting it. Use a separate version-15 database; any reset requires explicit authorization.

| Check | Result |
| --- | --- |
| `make check PYTHON=./.venv/bin/python` | Passed: 2,626 tests, 5 skipped, 378.26 seconds. |
| `make frontend-check PYTHON=./.venv/bin/python` | Passed: 32 browser tests. |
| Focused Scene recovery browser tests | Passed: 7 tests covering cross-tab markers, receipt selection, exact replay, Save & Generate recovery, conflicts, and missing-payload reconciliation. |
| Focused scene, store, service, and API tests | Passed: 22 tests. |
| Exact ComfyUI prompt override dispatch test | Passed: 1 test covering Unicode, CRLF, and trailing spaces in the dispatched payload. |
| Focused character and reference recovery browser tests | Passed: 9 tests. |
| `npm run typecheck` | Passed. |
| `npm run build` | Passed. |
| `git diff --check` | Passed. |

No physical Metal or model qualification was performed. Saving a SceneRevision records creative intent; it does not accept the generated image.

## 4. PAC/TAC dispositions

`PASS` records evidence for the approved behavior. `PARTIAL` records an item with a remaining boundary or an external check that has not run.

### 4.1. Product acceptance

| ID | Disposition | Evidence and boundary |
| --- | --- | --- |
| PAC-1 | PASS | `test_scene_web_api.py` and the installed-wheel Scene browser tests cover Scene creation, reopening, editing and saving. |
| PAC-2 | PASS | `test_scene_store.py` and `test_scene_service.py` cover stable identity, immutable revisions and revision history. |
| PAC-3 | PASS | `test_scene_generation.py`, `test_generation_binding.py` and browser tests cover explicit saved SceneRevision and CharacterRevision bindings. |
| PAC-4 | PARTIAL | The workspace previews the compiled prompt, and the API/history expose compiled, override and effective prompts. No creator-facing inspection of applicable backend templates is present. Covered by `test_scene_web_api.py` and the Scene workspace tests. |
| PAC-5 | PASS | `test_generation_prompt_override.py` checks exact Unicode, CRLF and trailing-space dispatch; browser recovery tests verify exact replay without changing structured fields. |
| PAC-6 | PASS | Save Revision and Save & Generate persist an explicit new SceneRevision. Saving records intent and does not mark an image accepted. |
| PAC-7 | PASS | Scene requests pin an immutable CharacterRevision, scene APIs reject fields outside the scene contract, and mismatched revision pins are rejected. Covered by `test_scene_generation.py`, `test_character_schema.py` and `test_scene_web_api.py`. Free-text semantic contradictions and generated pixels are not classified. |
| PAC-8 | PARTIAL | An older saved revision remains selectable after the Scene head advances, and generation history records the selected revision. Covered by `test_scene_web_api.py`, `test_scene_generation.py` and browser history tests. No focused test advances the Scene head after a request is admitted and then rechecks that queued request. |

### 4.2. Technical acceptance

| ID | Disposition | Evidence and boundary |
| --- | --- | --- |
| TAC-1 | PASS | `test_scenes.py` covers validated engine-neutral Scene and revision contracts. |
| TAC-2 | PARTIAL | `test_scene_store.py` and `test_scene_service.py` cover revision append, head compare-and-swap, replay and immutable history. The write path uses a transaction, but no focused test injects a failed Scene write and asserts rollback of every row. |
| TAC-3 | PASS | `test_scene_generation.py` and `test_scene_web_api.py` cover Project, CharacterRevision and SceneRevision association checks. |
| TAC-4 | PASS | `test_generation_binding.py`, `test_scene_store.py` and `test_scene_web_api.py` cover durable prompt and scene snapshots. |
| TAC-5 | PARTIAL | `test_exact_prompt_override_reaches_dispatched_comfyui_bytes` verifies exact ComfyUI dispatch, while `test_generation_prompt_override.py` checks persistence and Metal admission. SD-C++ has a normal-prompt invocation test, but no byte-for-byte exact-override dispatch test. No physical inference was run. |
| TAC-6 | PASS | Backend idempotency, stale-head and conflicting-operation tests pass; browser coverage verifies exact replay and 409 recovery. |
| TAC-7 | PASS | The full backend suite covers execution, recovery, publication and artifact access invariants. Physical Metal/model qualification remains outside T24. |
| TAC-8 | PASS | `test_scene_web_api.py` and `test_web_persistence.py` cover authenticated Project APIs and protected artifact access. |
| TAC-9 | PASS | `test_store_schema.py` verifies schema 15 initialization and unchanged refusal of incompatible schema-14 databases. |
| TAC-10 | PASS | `make check` passed 2,626 tests with 5 skipped; `make frontend-check` passed 32 installed-wheel browser tests. Seven focused Scene recovery tests also passed. |
| TAC-11 | PARTIAL | Local Cubic review found no issues. The `Python tests` PR workflow is configured for Linux, macOS and Linux browser acceptance; its pull-request run is pending publication. Independent ChatGPT review is also pending. |

The backend suite passed 2,626 tests with 5 skipped; installed-wheel Playwright passed 32 browser tests. Focused runs passed 7 Scene recovery tests, 22 Scene/domain/store/service/API tests, one exact ComfyUI dispatch test and 9 character/reference recovery tests. These are execution counts, not line-coverage measurements; the plan's 90% coverage aim remains unquantified.

## 5. Review and remaining limits

Local Cubic reviewed the complete staged implementation, added files, generated assets, tests and candidate evidence after the source corrections. Its results varied. One pass returned no issues; another recommended centralizing receipt recovery across initialization, `inspectOperation` and `acceptReceipt`. That is a maintainability suggestion, but a hook or component split would change UI architecture, which repository instructions say to discuss first, so I left it for independent ChatGPT review.

The latest pass raised project-scoped operation replay and submission from a selected historical revision, then explicitly said “No confirmed finding here” for both. The store scopes operation lookup by Project and rejects conflicting reuse; the Scene workspace submits the selected saved revision. Existing API and browser tests cover these paths. Earlier concerns about empty prompts and receipt selection are also covered by the approved behavior, source and tests: an empty compiled prompt requires an override, and `recoverySceneId` preserves the Scene after its marker is cleared. Cubic could not load the remote `danielbyon/media-generation` context, but completed its local review. No hosted review was requested.

- `sessionStorage` survives refresh but not tab closure or browser termination. If its payload is lost, the metadata marker remains and the creator must reconcile it explicitly.
- Existing schema-14 databases are rejected without modification. Provision schema 15 separately unless an owner explicitly authorizes a reset.
- PAC-4 remains partial because the workspace does not expose applicable backend templates. PAC-8 lacks a focused post-admission Scene-head-advance test. TAC-2 lacks an injected failed-write rollback assertion, and TAC-5 lacks an exact SD-C++ override dispatch test. The recovery-component recommendation remains open for independent review; the other reported concerns were not confirmed after checking the approved behavior, source and tests.
- Physical Metal inference, model installation and pixel-level acceptance were not performed. Metal/model qualification remains assigned to Issue #69.
- At evidence closeout, pull-request CI had not run. Independent ChatGPT review is pending the draft PR.
