# Issue #24 T23 candidate evidence

This record accompanies the T23 candidate for independent review and CI. It does not approve a merge or close Issue #24.

## 1. Candidate identity

- Repository: `danielbyon/media-generation`
- Worktree: `/Users/daniel/Projects/media-generation-t23-character-revisions`
- Branch: `codex/t23-character-revisions`
- Origin: `git@github.com:danielbyon/media-generation.git`
- Precommit HEAD and expected baseline: `4592208716bcfce94213f5eb7f5b63b0b57dce6c`
- Correction base from PR #68: `7b6c35bfdeb3edb2f2a07080f7ea22abcb336e0c`
- Issue: #24, `[V1 T23] Reusable character profiles and immutable revisions`
- Governing process revision: [`a536fa90a473c346ac5df8b12125a6d2e877ee78`](https://github.com/danielbyon/development-process/blob/a536fa90a473c346ac5df8b12125a6d2e877ee78/docs/PROCESS.md)
- Canonical task-root enrollment: `never-enrolled`; work proceeded manually, with codegraph, tokensave, and Serena initialized for the worktree.

The primary checkout at `/Users/daniel/Projects/media-generation` remained clean on `main` at the same baseline. The suspended T11 checkout at `/Users/daniel/Projects/media-generation-t11-issue12` remained intact on `codex/t11-repeated-performance-measurements` at `1dfca5418f7f36c08a8a0a00679b817a831de165`. Existing diagnostic registrations were left untouched.

## 2. Validation results

The first three rows below record checks on the earlier candidate at `7b6c35bf`. The correction results are recorded in section 2.2.

| Check | Result |
| --- | --- |
| Focused backend and persistence tests | **128 passed**, 1 warning, 7.43s |
| Schema compatibility subset | **5 passed**, 0.44s; run separately from the focused backend set |
| Frontend browser suite | **24 passed**, 3.8s; captured external network attempts: `[]` |
| Frontend dependency install | Passed; 30 packages added, audit reported 0 vulnerabilities. npm did not approve the `fsevents` install script. |
| Full `make check PYTHON=./.venv/bin/python` | **2,548 passed, 5 skipped, 33 failed**, 1 warning, 442.27s. The full check failed. |

No coverage percentage was emitted by these commands, so this run provides no numeric coverage result. Linux qualification and physical protected-LAN qualification remain **UNVERIFIED**.

The full `make check` result above is from before the post-review reference-insert guard and task-independent fixture rename. The full suite was not run again; the focused backend and schema compatibility checks below were run after those corrections.

### 2.1 Full-check failures

All 33 failed nodes were in the existing ComfyUI supervisor and adapter tests. The final run log is retained at `/Users/daniel/.codex/evidence/media-generation/issue-24/t23-4592208-01a242bc/make-check-final.log`.

The clean-baseline reproduction at `4592208716bcfce94213f5eb7f5b63b0b57dce6c` individually reproduced these six exact nodes; its log is `/Users/daniel/.codex/evidence/media-generation/issue-24/t23-4592208-01a242bc/comfyui-baseline-reproduction.log`:

1. `tests/test_comfyui_adapter.py::test_qwen_profile_v2_operations_complete_through_generation_service[generate-reference]`
2. `tests/test_comfyui_adapter.py::test_qwen_profile_v2_operations_complete_through_generation_service[edit-source]`
3. `tests/test_backend_evidence_v3.py::test_comfyui_release_policy_fails_closed_for_untrusted_configuration[missing]`
4. `tests/test_backend_evidence_v3.py::test_comfyui_release_policy_fails_closed_for_untrusted_configuration[malformed]`
5. `tests/test_backend_evidence_v3.py::test_comfyui_release_policy_fails_closed_for_untrusted_configuration[unsupported]`
6. `tests/test_backend_evidence_v3.py::test_comfyui_release_policy_fails_closed_for_untrusted_configuration[direct-child]`

The other 27 final-run nodes below were **not** individually rerun on the baseline. Their association with the same pre-existing failure is an inference from their shared ComfyUI process-supervision path and the final-run diagnostics, not a claim of baseline reproduction.

The supervisor evidence reports `failure=execution_failed`, `state=observed`, `launch_recorded=True`, child `exit_code=0`, `signal=None`, `stderr_bytes=0`, and a present pre-bind record with the listener bound. The execution is nevertheless quarantined because process-tree termination cannot be proven (`termination_proven=False`; baseline diagnostic reason: `attempt lacks required process-tree termination evidence`). This is consistent with the failed adapter assertions that expect success or an ambiguous post-acceptance result but receive `failed`/`execution_failed`. The four policy-configuration cases also fail on this execution gate. The final log contains representative traces in its failure details; do not interpret the 27 inferred nodes as individually reproduced.

Remaining failed nodes from `tests/test_comfyui_adapter.py`:

1. `test_exact_dispatched_prompt_bytes_match_immutable_v3_payload`
2. `test_unknown_post_acceptance_is_not_resubmitted_and_quarantines`
3. `test_post_prompt_control_loss_is_ambiguous_and_quarantines[after-send]`
4. `test_post_prompt_control_loss_is_ambiguous_and_quarantines[after-acceptance]`
5. `test_lost_post_response_reconciles_from_positive_server_observation[mode0-/api/jobs]`
6. `test_lost_post_response_reconciles_from_positive_server_observation[mode1-/queue]`
7. `test_node_replacements_fail_closed_before_prompt_dispatch`
8. `test_single_source_edit_completes_through_generation_service`
9. `test_worker_cli_reports_quarantine_after_successful_comfyui_publication`
10. `test_submit_cli_reports_quarantine_after_successful_publication`
11. `test_synchronous_submit_refuses_another_job_quarantine_without_attempt`
12. `test_detached_descendant_keeps_t06_capacity_quarantined`
13. `test_effective_configuration_keeps_unused_declared_component_consistent`
14. `test_post_acceptance_identity_or_history_uncertainty_is_ambiguous[mode0]`
15. `test_post_acceptance_identity_or_history_uncertainty_is_ambiguous[mode1]`
16. `test_post_acceptance_identity_or_history_uncertainty_is_ambiguous[mode2]`
17. `test_post_acceptance_identity_or_history_uncertainty_is_ambiguous[mode3]`
18. `test_malformed_post_response_reconciles_only_the_known_prompt_id`
19. `test_authority_loss_after_prompt_response_parse_is_ambiguous_without_resubmit`
20. `test_deeply_nested_reconciliation_json_is_ambiguous_without_retry[jobs-observation_mode0]`
21. `test_deeply_nested_reconciliation_json_is_ambiguous_without_retry[queue-observation_mode1]`
22. `test_deeply_nested_reconciliation_json_is_ambiguous_without_retry[history-observation_mode2]`
23. `test_readiness_accepts_upstream_system_stats_without_web_root`
24. `test_dot_output_paths_are_rejected_before_view_request[filename-.]`
25. `test_dot_output_paths_are_rejected_before_view_request[filename-..]`
26. `test_dot_output_paths_are_rejected_before_view_request[subfolder-.]`
27. `test_dot_output_paths_are_rejected_before_view_request[subfolder-..]`

No ComfyUI supervisor changes were made for T23, and the full suite was not repeatedly rerun.

### 2.2 Focused correction validation

The corrected candidate's final focused backend run covered the Character domain, service, API, store, schema, and generation-binding suites: **93 passed** in 1.96s, with 1 FastAPI telemetry deprecation warning. A standalone run of the Character and store schema suites passed **38 tests** in 0.60s; these are included in the 93-test count. An earlier broader storage/schema run on this correction branch passed 43 tests. Schema version remains 14. No database reset or migration was performed.

The binding tests cover invalid source roles on bound requests, revision-link and resolved-digest tampering after retry and restart, and successful deterministic execution using the pinned revision after the Character head advances. The latter runs through the worker and publication path. Attribute tests cover empty and whitespace-only values, case-insensitive duplicates at domain/service/API boundaries, and preservation of display spelling. Reference-free creation is rejected in the domain, service, API, and browser.

The corrected candidate's final installed-wheel browser run passed **25 tests** in 13.3s with one worker. The runner verified the installed wheel and all 12 served static assets; wheel SHA-256: `7906907c3d853c0c88341138849e3e89fe2967478d23a4bcf7c2d42c84e6d28c`. Captured external network attempts: `[]`. The real-backend profile test imports media, reloads the workspace so it loads that Project's saved reference, checks default locks, unlocks one attribute, saves a revision, and inspects the historical snapshot.

Earlier browser attempts are retained in the run history: the first parallel run had 22 passes and 3 failures while serving the old compiled bundle; after rebuilding, the new browser flow exposed that the workspace loads reference choices on mount, so the test now reloads after import. A serial run then found an older mocked recovery test creating without a reference; its fixture now selects one. The final serial suite passed, and the two parallel-only strict alert selector failures did not recur.

`npm run build`, `npm run typecheck`, and `git diff --check` passed. No numeric coverage report was produced. Ruff was unavailable in the environment (`./.venv/bin/ruff` is not installed). Linux and physical protected-LAN qualification remain **UNVERIFIED**. The full local check was not rerun because its recorded ComfyUI supervision limitation remains unresolved.

## 3. Independent review record

Earlier standards and specification reviews led to these candidate corrections:

1. Pending-operation recovery now recognizes the API's `status: "pending"` shape and retries with the same idempotency key.
2. A non-stale `409` no longer reads or reports a receipt belonging to a different command.
3. Revision history avoids one detail fetch per row.
4. Shared serializers are reused; duplicate imports and indentation were cleaned up.
5. Create and revise service methods gained human-readable docstrings.
6. Whitespace-only character names return `422`; browser fixtures and assertions were updated.

Two read-only ChatGPT reviewers then inspected the candidate at the stated baseline. They agreed on the create-replay Project checks and the oversized workspace concern, but differed on whether late reference insertion was blocked. A focused regression test reproduced the gap through a writer connection: the insert succeeded before the guard was added. The candidate now rejects reference inserts after the revision row exists. The write path inserts initial references first and defers their foreign-key check until the revision and references commit together. The updated regression test and focused backend set pass.

One reviewer also found T23-specific fixture values in `tests/test_generation_binding.py`. They were renamed to scenario-based values: `worker_after_restart`, `attempt_before_restart`, `attempt_after_restart`, and `attempt_with_changed_binding`. Task IDs remain only in the branch and task records, where the process allows them.

### Reconciliation of the create-replay Project-association finding

The initial local Cubic review raised a P1 about create replay if a Project association had been removed after a lost response. Both ChatGPT reviewers checked this path. The create digest includes the Project ID; character, first revision, operation receipt, and Project association are written in one transaction; and replay checks the Project association before returning the Character. The public API adds associations but has no unlink route. Reusing the operation key from another Project conflicts because the Project ID differs. Under supported application transitions, the original association remains available to a retry. An out-of-band database removal fails closed. The P1 therefore does not describe a reachable replay authorization defect. A direct test combining an unlinked Project with a create replay remains a coverage suggestion, not evidence of a reachable defect. The correction delta does not change this path, so that reconciliation still applies.

The final independent ChatGPT review retained one P2 recommendation at `frontend/src/CharacterWorkspace.tsx:177`: split the component into focused modules because it exceeds 1,000 lines and combines project loading, save recovery, snapshot editing, reference selection, and revision presentation. This refactor is deferred: it changes architecture beyond the approved T23 scope, and the repository instructions call for discussing architecture changes before implementation. No unrelated component refactor was made.

The latest local Cubic run reported one P1 recommendation: split `CharacterWorkspace.tsx`. It also warned that it could not load repository-specific Cubic context, though it reviewed the uncommitted diff. The independent ChatGPT reviewers rate the same maintainability recommendation P2; Cubic's severity differs. Earlier Cubic passes suggested moving character persistence out of `store.py` and splitting routes from `web.py`, but the latest pass did not retain those findings. The workspace refactor remains deferred under the approved T23 scope and the explicit request. The latest Cubic review is not clean; its result and earlier deltas are preserved for owner review.

The reviewers also noted two non-blocking coverage/API questions: the UI lock test does not toggle a lock and verify the saved revision, and a concurrent same-key save can return `201` even though a sequential replay returns `200`. These remain review notes; no approved acceptance rule requires identical status codes for concurrent requests. History and Project-association reload coverage after restart is also partial.

Task-independent naming was inspected. The implementation uses domain names such as `CharacterWorkspace`, `characterApi`, `character_service`, and `characters`; task numbers appear in the ADR/evidence record and branch metadata, not in production symbols or implementation paths. The task-specific worker and attempt fixture IDs identified in review were removed.

A final independent ChatGPT review inspected the corrected candidate. It confirmed the new insert trigger, its schema-validation registration, and reference-first writes with deferred foreign keys. It found no remaining P0, P1, or P2 behavior defect. The review also confirmed that schema version 14 follows the ADR's strict policy: older database versions are rejected without automatic migration. The retained P2 workspace recommendation, P3 concurrent response-status race, and partial lock/restart/replay regression coverage remain visible for owner review. This final review was read-only and did not run tests or access GitHub.

### Correction-delta independent review

**Standards.** The standards-axis reviewer found that the new attribute and bound-request rules needed clearer code-level documentation. The helper and request docstrings now state the value, name, and role constraints. The reviewer also noted the empty-reference check in both the create-button state and submit handler; those checks protect separate UI and submission paths, so both remain. No task-specific names were found.

An earlier correction-delta Cubic run reported a P2 at `src/media_generation/characters.py` because `.casefold()` assumes a string key. That finding remains disputed: normal `CharacterAttribute` construction calls `_require_text`, which rejects non-string or blank keys, the frozen value object cannot be changed through supported paths, and the API validates the key as a string. It requires a forged invalid instance and does not identify a reachable API or service input, so no defensive code was added for that unsupported state. A later Cubic review of the complete staged diff found no issues; the earlier P2 was not reproduced.

The final standards-axis pass confirmed the documentation updates and found a duplicate success assertion in the deterministic worker test. The redundant assertion was removed; the remaining success assertion includes attempt diagnostics, and the test also checks the execution outcome and pinned revision. No other actionable standards finding remained.

**Specification.** The spec-axis reviewer found the no-reference browser assertion was placed before the name and attributes were valid. It has been moved after those fields are filled, so missing references are the remaining disabled-button condition. The reviewer also noted that the first captured diff omitted untracked files; the complete diff was regenerated after staging and includes the new spec and generated asset. The final pass confirmed both findings were resolved. It found the requested validation, bound-role rules, claim-time binding check, deterministic execution after a head advance, and task-independent naming in place, with no unrelated refactor or schema/supervision scope expansion.

The existing P2 recommendation to split `CharacterWorkspace.tsx` remains deferred. This correction does not refactor that component: the review asks for a maintainability change outside the approved scope, and the repository instructions require an architecture discussion before such a change.

## 4. Retained raw logs

The local evidence directory is `/Users/daniel/.codex/evidence/media-generation/issue-24/t23-4592208-01a242bc/` and contains:

1. `make-check-final.log`
2. `comfyui-baseline-reproduction.log`
3. `frontend-check.log`
4. `frontend-install.log`
5. `cubic-review-initial.log`
6. `cubic-review-final.log`
7. `backend-focused-review-correction.log`
8. `schema-compatibility-final.log`
9. `cubic-review-final-after-corrections.log`

The correction-delta evidence directory is `/Users/daniel/.codex/evidence/media-generation/issue-24/t23-7b6c35b-corrections/` and contains:

1. `correction-delta.diff` — complete staged correction diff, including new files and the generated frontend bundle.
2. `backend-correction-suites-final.log` — final 93-test backend run.
3. `schema-correction-suites-final.log` — final schema-only run.
4. `installed-wheel-e2e-final.log` — final installed-wheel browser run.
5. `cubic-review-correction-delta.log`
6. `cubic-review-correction-delta-final.log` — complete-diff review; no issues found.

The final reference workflow evidence directory is `/Users/daniel/.codex/evidence/media-generation/issue-24/t23-final-reference-workflow-20261204/` and contains:

1. `backend-schema-final.log`
2. `frontend-build.log`
3. `frontend-typecheck.log`
4. `installed-wheel-e2e-final.log`
5. `git-diff-check.log`
6. `cubic-review-final.log`

## 5. Complete candidate path inventory

The correction delta contains 17 status records relative to `7b6c35bfdeb3edb2f2a07080f7ea22abcb336e0c`. The cumulative candidate inventory below is relative to the expected baseline `4592208716bcfce94213f5eb7f5b63b0b57dce6c` and includes all staged files.

| Status | Path |
| --- | --- |
| M | `GLOSSARY.md` |
| A | `docs/adr/0009-character-profiles-and-revisions.md` |
| M | `docs/architecture/artifact-publication.md` |
| A | `docs/evidence/issue-24-t23-candidate.md` |
| A | `frontend/e2e/character-operation-recovery.spec.ts` |
| A | `frontend/e2e/character-profile-real-backend.spec.ts` |
| A | `frontend/e2e/character-profiles.spec.ts` |
| A | `frontend/e2e/character-project-switch.spec.ts` |
| A | `frontend/e2e/character-revisions.spec.ts` |
| M | `frontend/e2e/project-reference-isolation.spec.ts` |
| M | `frontend/src/App.tsx` |
| A | `frontend/src/CharacterWorkspace.tsx` |
| A | `frontend/src/characterApi.ts` |
| M | `frontend/src/styles.css` |
| M | `src/media_generation/batch_execution.py` |
| A | `src/media_generation/character_service.py` |
| A | `src/media_generation/characters.py` |
| M | `src/media_generation/cli.py` |
| M | `src/media_generation/domain.py` |
| M | `src/media_generation/service.py` |
| M | `src/media_generation/store.py` |
| M | `src/media_generation/web.py` |
| A | `src/media_generation/web_static/assets/index-BmUQoQVL.js` |
| D | `src/media_generation/web_static/assets/index-CHDDDwar.js` |
| R054 | `src/media_generation/web_static/assets/index-DiAuHaEj.css` → `src/media_generation/web_static/assets/index-SM0JEEu0.css` |
| M | `src/media_generation/web_static/index.html` |
| M | `tests/test_backend_evidence_v3.py` |
| A | `tests/test_character_api.py` |
| A | `tests/test_character_profiles.py` |
| A | `tests/test_character_schema.py` |
| A | `tests/test_character_service.py` |
| A | `tests/test_character_store.py` |
| A | `tests/test_generation_binding.py` |
| M | `tests/test_metal_recovery.py` |
| M | `tests/test_store_schema.py` |
| M | `tests/test_web_persistence.py` |

## 6. Final reference workflow correction

This correction was prepared from the verified PR #68 candidate `db3b0f80a6451208f0791ff44430405654edafa3`.

The App remains the owner of the selected Project's reference list. After a resolved import, it refreshes that list and passes it to `CharacterWorkspace`. The workspace no longer fetches or stores a second copy. Project selection still clears the parent's list and keys the workspace by Project ID; import recovery remains in the App. The installed-wheel browser suite continues to cover project-switch isolation and import recovery.

The real-backend browser test now begins with an unsaved Character draft, imports two images into that Project, and selects each image as soon as it appears. It checks that the import does not change the URL or discard the draft, that the first selection's order, label, rotation, and flip survive the second import, and that the saved revision can be read from history. The test also checks default locks, independently unlocks one attribute, and confirms that all selected references use the fixed reference role.

New Character commands now accept only the `reference` role in the domain and API. The editor has no role selector and emits `reference` for each selected artifact. Labels remain descriptive text, including labels that contain the word “source”. Existing schema-14 revisions with a stored `source` role remain readable with their original digest; selecting one for a new edit emits `reference` in the new draft. Unbound source-image editing retains its prior behavior. Schema version remains 14; no migration or database reset was added.

The final local validation ran against the correction working tree:

| Check | Result |
| --- | --- |
| Character, service, API, store, generation-binding, and schema suites | **91 passed**, 1 FastAPI telemetry deprecation warning, 2.05s |
| Frontend production build | Passed; emitted the current Vite bundle |
| Frontend typecheck | Passed |
| Installed-wheel browser suite | **25 passed**, 15.0s; installed wheel SHA-256 `ec95d66792cf4cce9acf6806d0f1ac4360f1ef47466b7ff8a91dfb7d3d6e0560`; 13 static assets verified; external network attempts: `[]` |
| `git diff --check` | Passed |
| Numeric coverage | Not emitted |

The first browser attempt used the previously built static bundle, so it could not see the new workspace prop. After rebuilding the frontend, the real-backend flow passed; that run exposed an older mocked test that still selected the removed source-role option. The fixture now expects `reference`, and the final 25-test run passed. The full local `make check` was not rerun. Its earlier 2,548 passed, 5 skipped, and 33 failed results remain as recorded in section 2.1; six exact nodes were reproduced on the clean baseline and 27 remain inferred common-cause failures. Linux and physical protected-LAN qualification remain **UNVERIFIED**.

The final correction delta relative to `db3b0f80a6451208f0791ff44430405654edafa3` contains these 15 status records:

| Status | Path |
| --- | --- |
| M | `docs/adr/0009-character-profiles-and-revisions.md` |
| M | `docs/evidence/issue-24-t23-candidate.md` |
| M | `frontend/e2e/character-profile-real-backend.spec.ts` |
| M | `frontend/e2e/character-profiles.spec.ts` |
| M | `frontend/src/App.tsx` |
| M | `frontend/src/CharacterWorkspace.tsx` |
| M | `frontend/src/characterApi.ts` |
| M | `src/media_generation/characters.py` |
| M | `src/media_generation/web.py` |
| D | `src/media_generation/web_static/assets/index-BmUQoQVL.js` |
| M | `src/media_generation/web_static/index.html` |
| A | `src/media_generation/web_static/assets/index-CpA4-C4j.js` |
| M | `tests/test_character_api.py` |
| M | `tests/test_character_profiles.py` |
| M | `tests/test_generation_binding.py` |

Two independent read-only reviews of the correction found no actionable issues. They covered reference synchronization and recovery, role validation and historical reads, tests, ADR wording, generated assets, and task-independent naming. The final local Cubic review also found no issues; Cubic reported that repository-specific review context was unavailable. The previously retained P2 recommendation to split `CharacterWorkspace.tsx` remains deferred because it is a separate architecture change outside T23. No component refactor was made.

## 7. Physical thumbnail failure and correction

The owner reported that physical Safari checks 1–7 and 9 passed and check 8 failed. One thumbnail did not load after importing the same image again. The owner observations are preserved in `/Users/daniel/.codex/evidence/media-generation/issue-24/t23-physical-protected-lan-20261204/physical-owner-results.md`; the original qualification report and database were left unchanged.

The preserved schema-14 database contains four committed Project references arranged as two identical-byte pairs. Each import has its own operation ID and artifact ID. Publication records, stored digests, and verified on-disk image hashes agree. The physical request's HTTP status and artifact ID were not present in the saved logs, so the original Safari response cannot be identified retrospectively.

A controlled real-endpoint test reproduces the reported symptom. It filled both transfer slots and issued a third Project image GET. Before the correction, that request returned HTTP 503 with both identical and different image bytes. The same middleware also returned 503 to an unauthenticated image request before the route could return 401. The saved physical logs do not establish that the original Safari request received 503.

The boundary middleware and both authenticated image routes now share the existing two-slot semaphore. Uploads retain immediate overload rejection and their request-size limit. Project and historical Character image GETs reserve a slot after owner authentication and hold it until the response has been sent. Project membership checks, publication verification, and historical media authorization remain in place. Imports continue to create distinct artifact identities for distinct operation IDs, including equal bytes. No schema, migration, retry, or storage-integrity behavior changed.

The final focused backend run passed **33 tests** across `tests/test_web_api.py` and `tests/test_web_imports.py`, with one FastAPI telemetry deprecation warning. The final installed-wheel browser suite passed **25 tests in 14.9 seconds** using one worker; the wheel SHA-256 was `7998ca84558ec4b697d4ba8f611978ee3dcce8dda7216c34bc20a19b9d0e655e`, and all 13 static assets verified. The real-backend browser flow checked two equal-content imports with distinct operation IDs and artifacts, concurrent image requests, positive natural dimensions before and after refresh, and current and historical Character media. Frontend typecheck passed. An invocation using system Python stopped before server readiness because Pillow was unavailable. The first virtualenv-backed full run reported 23 passed and two test failures: an exact Character button name in the new test and an existing alert locator that matched two messages. After correcting the new test selector, the next full run passed 25 tests; the existing recovery test passed without a source change.

The owner's original PASS observations for checks 1–7 and 9 remain on record. Since the correction changes Project image GET admission, retest check 3, which covers imported thumbnails and the unsaved draft, and check 8, which covers refresh and saved state. No new physical acceptance is claimed. Targeted physical Safari retest remains **UNVERIFIED**. The earlier full local check and its 33 ComfyUI failures remain as recorded in section 2.1; the full check was not rerun.

### Correction delta: shared thumbnail capacity

The independent correction review found that historical Character image GETs still bypassed the shared transfer limit. A mixed-route backend regression reproduced this: while two Project image reads occupied both slots, a historical Character image returned immediately instead of waiting. The regression covers identical and different imported bytes and confirms unauthenticated requests return 401 without waiting.

Project and historical Character image GETs now use the same two-slot semaphore as uploads. Both routes acquire capacity after owner authentication and hold it through response delivery. Upload overload rejection, image upload limits, publication integrity checks, media authorization, and distinct artifact IDs remain unchanged. The browser acceptance observes overlapping Project and Character image requests, requires positive decoded dimensions for current and historical previews, and verifies the images again after refresh. Its counter measures browser overlap only. The backend regression blocks two actual image reads and confirms a third waits, both routes complete with HTTP 200, and both permits are restored.

Validation on this correction delta: **33 backend tests passed** across `tests/test_web_api.py` and `tests/test_web_imports.py`; frontend typecheck passed; the installed-wheel suite passed **25/25** with one worker, verified 13 static assets, and reported wheel SHA-256 `9e727f97f1db531e096f6c2a3c5461da74f7abc3376c54c18b74a81ae80d771e`. Network observations recorded three image GET responses with status 200 and no external attempts. A separate default nine-worker run passed 24 tests but hit the existing temporary login-work overload before the real-backend scenario could sign in. The one-worker run avoids that harness contention; no login or application limit was changed. Logs are preserved in `/Users/daniel/.codex/evidence/media-generation/issue-24/t23-thumbnail-correction-20261205/` with `revision-2` filenames.

The final one-worker installed-wheel rerun on the current files also passed **25/25** in 14.7 seconds. It verified 13 static assets, recorded three image GETs with HTTP 200 and no external attempts, and produced wheel SHA-256 `052841ade83c09899e9c64484d2deddce86f15b26935b257ffd85de96a6bcd90`. The final backend and typecheck outputs are preserved as `backend-tests-final.log`, `frontend-typecheck-final.log`, and `installed-wheel-e2e-final.log` in the same evidence directory.

The browser test was then tightened to assert nonempty image counts and post-refresh response statuses separately from its earlier requests. Typecheck passed again; the final installed-wheel run passed **25/25** in 14.9 seconds, verified 13 static assets, recorded three HTTP 200 image GETs with no external attempts, and produced wheel SHA-256 `ea5c7ab0d924def93e55b71a2a2010a921a4ce7b66cdd0af60b835e939e97c9b`. Those outputs are preserved as `frontend-typecheck-final2.log` and `installed-wheel-e2e-final2.log`.

After the fixture-name cleanup, both affected backend suites passed again: **33 passed**, with one FastAPI telemetry deprecation warning. This output is preserved as `backend-tests-final2.log`.

The image slot dependency now uses FastAPI's request-scoped `yield` cleanup to release capacity after response delivery. The middleware no longer depends on a route mutating ASGI scope state. The backend test verifies that both permits are restored after all requests complete. This behavior is covered by the installed FastAPI version and its documented request-scope cleanup order ([FastAPI dependencies with yield](https://fastapi.tiangolo.com/tutorial/dependencies/dependencies-with-yield/)).

After that change, both backend suites passed again: **33 passed**, with one FastAPI telemetry deprecation warning. Frontend typecheck passed, and the installed-wheel suite passed **25/25** in 27.3 seconds with one worker. It verified 13 static assets, observed three HTTP 200 image GETs, and recorded no external attempts. Wheel SHA-256: `fb1cb6b377bec4da81e14b87afc18649a6902d31ea4fec543a9752ef96a557c3`. Final logs are `backend-tests-final4.log`, `frontend-typecheck-final3.log`, and `installed-wheel-e2e-final3.log`.

The independent correction review identified a P2: empty post-refresh image locators could make the decode helper pass, and earlier responses could satisfy later status assertions. The test now requires two images in each Project, current Character, and historical Character view. It records status counts before refresh and checks that each post-refresh response slice is nonempty and all 200. The reviewer confirmed those checks and the final assertion that both semaphore permits are restored. The review also flagged task-specific test values. Those values and the related idempotency key were changed to generic Project and Character fixtures. The final naming check found no task-specific identifiers.

An earlier local Cubic run raised a P2 about passing a release marker through private ASGI scope state. The request-scoped dependency now releases the semaphore after response delivery, so the marker is gone. Another run raised a possible cross-event-loop semaphore reuse concern; that remains disputed because the supported CLI creates one app and runs Uvicorn with one worker on one event loop. A later review found no issues. The final local Cubic review raised one P2 about the concurrency regression's size and placement in `tests/test_web_api.py`. That recommendation is disputed: the test exercises authenticated HTTP routes and their shared transfer capacity, and moving it would require extracting or duplicating the web test setup. The final review log is `cubic-review-final4.log`; Cubic again reported that repository-specific review context was unavailable.

No physical result has changed. Checks 3 and 8 remain the targeted retest because this correction changes image request admission and reload rendering. The prior PASS observations for checks 1–7 and 9 remain preserved; the correction does not invalidate their observations. Physical retest remains **UNVERIFIED** pending owner observation on the corrected isolated runtime.

### Final verification after recovery-test selector correction

The installed-wheel run `installed-wheel-e2e-final4.log` completed with 23 passed and two failures. Both failures came from an existing recovery test's broad `getByRole("alert")` selector matching the Project-level import error and the separate Character workspace fetch error. The two assertions now target the first alert in the main application region. This changes only test selection; it does not alter application behavior or the recovery assertions.

The corrected one-worker installed-wheel run passed **25/25** in 21.9 seconds. It verified 13 installed static assets, recorded three image GETs with HTTP 200 and no external network attempts, and produced wheel SHA-256 `f8a1558c17b5a010ba4fe276dcc100c98c5b6a26104e950114ee3def2e8b66b6`. The focused web API and import suites passed **33 tests** with one FastAPI telemetry deprecation warning. Frontend typecheck passed. The current run logs are `installed-wheel-e2e-final7.log`, `backend-tests-final7.log`, and `frontend-typecheck-final5.log` in `/Users/daniel/.codex/evidence/media-generation/issue-24/t23-thumbnail-correction-20261205/`.

The latest local Cubic review (`cubic-review-final7.log`) raised one P2 recommending that the threaded concurrency regression move to a separate test module. This remains disputed: it exercises the authenticated HTTP routes and shared middleware capacity directly, and moving the harness would add file and fixture churn without reducing its scheduling complexity. An earlier Cubic pass (`cubic-review-final6.log`) raised a possible cross-event-loop semaphore reuse concern. That remains disputed because the supported CLI serves one app with one Uvicorn worker and one event loop, and the pre-existing middleware transfer semaphore was also app-scoped. Cubic reported that repository-specific review context was unavailable.

The independent read-only follow-up reviewed the final direct-child alert selectors against `App.tsx`, both recovery flows, fixture naming, and the semaphore/auth/cleanup changes. It returned **CLEAR**. This confirms the previous independent review's no-finding disposition and task-independent naming check.

No owner retest has occurred. Keep the original observations as recorded: checks 1–7 and 9 passed; check 8 failed. Requalify checks 3 and 8, which exercise the imported thumbnails and refresh path, and check 7's historical media access because the correction makes historical Character image GETs participate in the shared capacity. Those three checks remain **UNVERIFIED** on the corrected runtime until the owner observes them in Safari.

The final installed-wheel run after the direct-child selector change passed **25/25** in 14.7 seconds. The wheel SHA-256 was `a6f2f53df5a0ce38372bef37110ae44be43c55fd2fba546c2fa3f741f9fd8f49`; the run verified 13 installed assets, three image GETs with HTTP 200, and no external network attempts. Its output is `installed-wheel-e2e-final8.log` in the evidence directory above. `git diff --check` passed on this final delta.
