# Issue #26 T25 candidate evidence

## 1. Bootstrap record

- Repository: `danielbyon/media-generation`
- Worktree: `/Users/daniel/.codex/worktrees/t25-inherited-scenes/media-generation`
- Branch: `codex/t25-inherited-scenes`
- Origin: `git@github.com:danielbyon/media-generation.git`
- Starting commit: `7563315dc50f326ed7a8432d9980d50cc8831a1a`
- Issue: [#26 — Inherited scenes and immutable effective intent](https://github.com/danielbyon/media-generation/issues/26)
- GitHub identity for repository actions: `danielbyon`
- Governing process: [`cf0537b14343b64f4080ff0c5c5b809ca64fd776`](https://github.com/danielbyon/development-process/blob/cf0537b14343b64f4080ff0c5c5b809ca64fd776/docs/PROCESS.md)
- Approved assurance contract: [Issue #26 comment 7536186283](https://github.com/danielbyon/media-generation/issues/26#issuecomment-7536186283)
- Approved D01: [Issue #26 comment 7537366478](https://github.com/danielbyon/media-generation/issues/26#issuecomment-7537366478)
- Inheritance decision: [Issue #1 comment 6310561448](https://github.com/danielbyon/media-generation/issues/1#issuecomment-6310561448)
- Task-root enrollment: `never-enrolled`. Execution followed the approved handoff; no MCP enrollment was attempted and no delegated run was created. This records the workflow used and makes no claim about unverified registry contents.
- Tool initialization: CodeGraph and TokenSave are initialized for this worktree and branch. Serena was activated for this path. The worktree is attached to this Codex chat.

## 2. Approved scope

The implementation follows the approved T25 plan and the existing assurance contract. It adds scene inheritance and immutable effective-scene snapshots, uses stable Scene identities for current-hierarchy cycle checks, validates the selected revision ancestry during preview and admission, and preserves previously accepted snapshots after later hierarchy changes. The persistence schema is version 16 and stores the selected Scene revision binding and effective snapshot with the accepted generation.

Generation admission retains the existing request validation, capability and privacy checks, workload and containment checks, reference validation, canonical digest and seed derivation, and adapter-specific preflight outside the SQLite write transaction where possible. Operation-key replay retains the existing idempotency comparisons and uses the accepted stored snapshot without resolving current ancestry. Stale-preview reconciliation checks for an already accepted matching operation for HTTP and direct service callers. Frontend recovery retains the submitted preview digest and authored inputs.

Under approved D01, application-level structured conflict validation uses case-insensitive exact key matching, allows optional fields to be cleared, validates inherited effective values, and requires a new CharacterRevision to relax a lock. Exact prompt overrides remain unchanged. Validation happens before queueing. The inference backend receives no structured lock-enforcement contract, and generated pixels may still differ from locked attributes.

Q01–Q10 remain required. Q11–Q13 remain excluded: Metal inference, physical APEX/GPD qualification, and comparative or perceptual evaluation. No additional subsystem or threat-model expansion is included.

## 3. Baseline observations

The verified clean starting commit was `7563315dc50f326ed7a8432d9980d50cc8831a1a`.

- Baseline `make check` reported 2,718 passed, 5 skipped, and 2 failures in `tests/test_comfyui_adapter.py`: `test_lost_post_response_reconciles_from_positive_server_observation[mode1-/queue]` expected `succeeded` but observed `ambiguous`; `test_deeply_nested_reconciliation_json_is_ambiguous_without_retry[queue-observation_mode1]` expected `ambiguous` but observed `failed`. These are pre-existing ComfyUI adapter failures from the verified clean baseline; their cause was not established.
- Baseline log: `.superpowers/sdd/issue-26-t25-candidate/make-check-baseline.log`.
- An earlier corrected-candidate run reported 2,747 passed, 5 skipped, and no failures. Neither baseline failure recurred. The T25 changes do not touch the ComfyUI adapter, inference, or reference-import mechanisms, so no unrelated changes were made.
- `make smoke PYTHON=./.venv/bin/python` passed separately.

## 4. Candidate local qualification

- The correction qualification ran from base candidate `b8a9ecbc9303572e790b8d101a099d6f1e0de774`. Its exact tested source tree (application, tests, and deployment guide; excluding this evidence record) is `78813da28d1cf07591ed76a57cdd36685175d2da`.
- `make check PYTHON=./.venv/bin/python` exited 0 with no failures on that source tree. The two baseline ComfyUI adapter failures did not recur. The separate CLI smoke command passed in the earlier candidate qualification.
- `make frontend-check PYTHON=./.venv/bin/python` exited 0 on that source tree: typecheck and build passed, all 71 installed-wheel Playwright tests passed, and the installed API plus 13 packaged static assets were verified. This run's log is `/tmp/t25-frontend-check.log`; it contains no HTTP 503. Wheel SHA-256: `47ec9b309eae616d58a0c9c1af3411adcc33c4458a684be8cc8fba8f4b4ae482`.
- The focused `tests/test_scene_generation.py` and `tests/test_scene_service.py` run passed all 28 tests, including the three added qualification cases.
- The installed-wheel browser acceptance creates parent and child Scenes through the application, exercises inheritance, override, clear, restoration, and parent removal, generates from the inherited child, reloads, and inspects the historical generation's persisted snapshot.
- Generation receipts and provenance expose the accepted preview digest and effective snapshot. Recovery rejects a receipt whose request identity fields match but whose effective ancestry and digest differ, and retains the original recovery state. The regression passed in the full Playwright suite.
- A legacy marker without its own preview digest recovers through the retained exact request body, whose digest is compared with the receipt before adoption. If both marker and saved body lack the original digest, receipt adoption remains prohibited by R01.
- Legacy generation receipts without persisted effective snapshots remain readable through both operation and history endpoints. Their snapshot is returned as unavailable, with no preview digest or reconstructed current ancestry.
- The editor and preview API expose resolved field values, clear states, contributing revisions, and field sources. Historical generation inspection reads the stored snapshot.
- Web generation rejects missing, null, and malformed preview digests before admission. Direct `GenerationService` behavior and accepted-operation replay remain covered by the full Python suite.
- `test_three_level_scene_snapshot_and_request_identity_survive_ancestor_revision_and_restart` covers grandparent-to-child inheritance through a parent, an intermediate override, exact field-source and ancestry revision provenance, generation admission, an ancestor revision, restart, and preservation of the accepted snapshot and request identity.
- `test_revision_rejects_parent_outside_project_without_committing` rejects both a nonexistent parent identity and a Scene identity from another Project. Both cases leave the child head and revision history unchanged and create no mutation receipt.
- The invalid-effective-intent regression changes a parent so a child conflicts with a locked field, verifies scene listing, editor reads, and the committed mutation receipt remain available, corrects the child, and confirms the earlier generation snapshot is unchanged.
- `test_stale_scene_preview_race_reconciles_matching_operation` passed for HTTP and direct `GenerationService` callers. Submission A pauses during resolution; B accepts the same authored operation; a parent revision changes ancestry without changing the compiled prompt; A recovers B's receipt and accepted snapshot.
- `test_store_rejects_effective_snapshot_with_wrong_project_id` passed. It changes the snapshot project ID, recomputes the digest, and verifies rejection at the SQLite admission boundary.
- The earlier focused coverage run passed 94 tests and measured 347 of 379 added executable Python lines since the verified base (91.6%). The updated focused suite, including the legacy receipt regression, passed all 95 tests; the earlier line-coverage ratio is not presented as coverage for this final candidate.
- An earlier installed-wheel run recorded HTTP 503 where the reference-import recovery test expected HTTP 201; the unchanged focused test passed on the prior rerun, and the subsequent full 71-test run passed. The available records do not establish the cause. The separate T23 HTTP 503 diagnosis concerns an image GET after both transfer slots were occupied, so it does not explain the reference-import response. No reference-import or inference code changed, and this task does not add speculative retries.

Earlier independent reviews covered candidate `82d33f9858be214131b5b0a6d9f56c48081f2c27`. They led to shared receipt reconciliation, canonical effective-snapshot construction, complete snapshot validation at admission, and parent persistence in the editor. The prior hierarchy-conflict and duplicate ancestry-validation findings were disputed against the HTTP 409 mapping and transaction-boundary validation; the suggestion to avoid a second bound-CharacterRevision read during preview was not supported by evidence. The final cumulative review covers the T25 diff from the verified baseline, including R01–R04 and legacy receipt-read compatibility. It reported one disputed P1 asking the frontend to duplicate field-resolution checks. The frontend validates the receipt transport shape and requires an exact match to the submitted preview digest; admission validates and persists the canonical snapshot. Duplicating the resolver’s field-state rules in the browser would create a second source of domain behavior outside the approved trust boundary. No other findings remained. The exact reviewed commit and disposition are recorded in the updated draft PR.

The correction review covered candidate `8d9cc83494acbfacc16e126ae9a946a85828bc3f` (tree `cc0e9a2e5d9c447d30ce56ee13401a622d29e39a`) against `b8a9ecbc9303572e790b8d101a099d6f1e0de774`. The first local Cubic pass found that the test results were not bound to an exact source tree. The evidence now records source tree `78813da28d1cf07591ed76a57cdd36685175d2da`; the follow-up review reported no issues. Fresh standards/spec review subagents could not start because the session thread limit was reached. No GitHub review was requested. Together, the prior cumulative review and this correction review cover the T25 work from the verified base through the correction candidate.

The hosted CI run `48306704315` on candidate `8d9cc83494acbfacc16e126ae9a946a85828bc3f` passed the required `web`, `test (ubuntu-24.04)`, and `test (macos-latest)` jobs. The updated draft PR records its current head and latest required-check run. The approved assurance contract still excludes physical inference qualification and unrelated stabilization. No merge is authorized.

## 5. Qualification map

| Obligation | Candidate evidence |
| --- | --- |
| Q01–Q06: authored intent, inheritance, provenance, cycles, snapshots, replay, and structured locks | Scene and generation unit/integration coverage in `tests/test_scenes.py`, `tests/test_scene_generation.py`, and `tests/test_generation_binding.py`; the three-level provenance regression verifies intermediate inheritance and override. `test_stale_scene_preview_race_reconciles_matching_operation` covers the controlled HTTP and direct-caller race. |
| Q07: persistence, restart, and schema behavior | Persistence and schema coverage in `tests/test_web_persistence.py`, `tests/test_character_schema.py`, and related store tests; the three-level regression revises an ancestor and verifies persisted snapshot and request identity after restart. |
| Q08: GenerationService integration and admission invariants | Generation service, binding, adapter, and admission regression coverage in the full `make check` run. |
| Q09: installed-wheel hierarchy authoring, inspection, and generation | Frontend installed-wheel suite and the real-backend Playwright scenario listed above. |
| Q10: adapter payload compatibility and existing regressions | Existing adapter and batch tests included in the full `make check` run. |
| Q11–Q13 | Excluded by the approved assurance contract. |
