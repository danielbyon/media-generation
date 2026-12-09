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

D01 structured lock behavior is enforced at the application conflict-validation layer and in inference. The approved optional-field clearing, case-insensitive exact key matching, inherited-value validation, versioned lock relaxation, and exact prompt override preservation remain in scope.

Q01–Q10 remain required. Q11–Q13 remain excluded: Metal inference, physical APEX/GPD qualification, and comparative or perceptual evaluation. No additional subsystem or threat-model expansion is included.

## 3. Baseline observations

The verified starting commit was `7563315dc50f326ed7a8432d9980d50cc8831a1a`.

- Baseline `make check` reported 2,718 passed, 5 skipped, and 2 failures. The failures were `test_lost_post_response_reconciles_from_positive_server_observation[mode1-/queue]` (expected `succeeded`, observed `ambiguous`) and `test_deeply_nested_reconciliation_json_is_ambiguous_without_retry[queue-observation_mode1]` (expected `ambiguous`, observed `failed`). Their cause was not established.
- The baseline log is `.superpowers/sdd/issue-26-t25-candidate/make-check-baseline.log`.
- Baseline CLI smoke output was not observed. `npm ci` exited successfully.

The final candidate `make check PYTHON=./.venv/bin/python` run passed: 2,745 passed and 5 expected native Linux/APEX skips in 308.64 seconds. The `check` target also ran the CLI smoke target. This later pass does not establish the cause of the two baseline failures.

## 4. Candidate local qualification

- `make check PYTHON=./.venv/bin/python`: 2,745 passed, with 5 expected native Linux/APEX skips. The CLI smoke target ran.
- `make frontend-check PYTHON=./.venv/bin/python`: frontend typecheck and build passed; 69 installed-wheel Playwright tests passed. The installed API and 9 packaged static assets were verified. Wheel SHA-256: `61541ab95646eeee61a908893232fc9669ea77858b84df22083b6ccafcab6def`.
- The real-backend scenario `e2e/scene-generation-real-backend.spec.ts` passed in the installed-wheel suite.
- The inherited-parent save regression failed before the fix because the POST omitted `parent_scene_id`; it passed after the selected revision's parent was included.
- Field-state browser tests verify that `clear` survives unrelated edits, users can explicitly select `clear`, and emptying a replacement changes its state to `inherit`. The empty-field regression failed before the state transition fix and passed afterward.
- Receipt recovery tests reject committed receipts with a different field state or parent while preserving the existing committed-save recovery cases. Six focused browser cases passed.
- `GenerationRequest.from_dict` maps non-finite snapshot JSON to the existing `InputValidationError` path. Its regression failed first with an uncaught `ValueError`; the focused scene-generation and prompt-override suites then passed (27 tests), followed by the full Python suite.
- Controlled race regression `test_stale_scene_preview_race_reconciles_matching_operation`: 2 passed for HTTP and direct `GenerationService` callers. Submission A pauses during resolution; B accepts the same authored operation; the parent receives a new revision with the same compiled prompt; the preview digest changes; A recovers B's accepted receipt and snapshot.
- Snapshot project-identity regression `test_store_rejects_effective_snapshot_with_wrong_project_id` passed. It changes the snapshot project ID, recomputes the digest, and verifies rejection at the SQLite admission boundary.
- Focused coverage: 358 tests passed. Changed executable Python lines covered: 330/359 (91.9%). This percentage covers added executable lines in `src/media_generation`, not whole-module coverage.
- `git diff --check` passed after code and test changes; it will be rerun after this evidence update.

Earlier Cubic reviews led to shared receipt reconciliation, the canonical effective-snapshot builder, full snapshot validation in SQLite, and preserving the selected parent in the editor payload. Findings that hierarchy conflicts could escape as HTTP 500 or that snapshot ancestry was resolved redundantly were disputed: `SceneConflictError` maps to HTTP 409, and admission compares the canonical snapshot inside the transaction. The unmeasured suggestion to avoid a second bound `CharacterRevision` read during preview was also disputed.

The latest preview-digest P1 claim was not a defect. The canonical digest includes the selected revision and each contributing revision's identity, number, snapshot digest, and parent identity. `GenerationService._resolve_scene_request` compares the submitted digest with the freshly resolved snapshot, while SQLite admission revalidates the full snapshot against current ancestry. The race test now keeps effective prompt text unchanged across a parent revision and verifies that the preview digest changes.

A later P1 finding was valid: frontend receipt matching compared field values but omitted field states and `parent_scene_id`. It now compares both, while retaining the existing identity, character binding, field value, continuation, and predecessor checks. Two regressions demonstrated the mismatch before the fix; six focused cases passed after it. The latest P2 about emptying a replacement field was also fixed while preserving explicit `clear`.

Commit, push, draft PR, and hosted CI checks remain pending. No merge is authorized. The pushed candidate must pass macOS, Linux, and web CI before hosted qualification is complete.

## 5. Qualification map

| Obligation | Candidate evidence |
| --- | --- |
| Q01–Q06: authored intent, inheritance, provenance, cycles, snapshots, replay, and structured locks | Scene and generation unit/integration coverage in `tests/test_scenes.py`, `tests/test_scene_generation.py`, and `tests/test_generation_binding.py`; `test_stale_scene_preview_race_reconciles_matching_operation` covers the controlled HTTP and direct-caller race. |
| Q07: persistence, restart, and schema behavior | Persistence and schema coverage in `tests/test_web_persistence.py`, `tests/test_character_schema.py`, and related store tests. |
| Q08: GenerationService integration and admission invariants | Generation service, binding, adapter, and admission regression coverage in the full `make check` run. |
| Q09: installed-wheel hierarchy authoring, inspection, and generation | Frontend installed-wheel suite and the real-backend Playwright scenario listed above. |
| Q10: adapter payload compatibility and existing regressions | Existing adapter and batch tests included in the full `make check` run. |
| Q11–Q13 | Excluded by the approved assurance contract. |
