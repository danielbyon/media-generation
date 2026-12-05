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
