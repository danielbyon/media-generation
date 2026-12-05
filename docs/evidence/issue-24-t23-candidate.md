# Issue #24 T23 candidate evidence

This record accompanies the T23 candidate for independent review and CI. It does not approve a merge or close Issue #24.

## 1. Candidate identity

- Repository: `danielbyon/media-generation`
- Worktree: `/Users/daniel/Projects/media-generation-t23-character-revisions`
- Branch: `codex/t23-character-revisions`
- Origin: `git@github.com:danielbyon/media-generation.git`
- Precommit HEAD and expected baseline: `4592208716bcfce94213f5eb7f5b63b0b57dce6c`
- Issue: #24, `[V1 T23] Reusable character profiles and immutable revisions`
- Governing process revision: [`a536fa90a473c346ac5df8b12125a6d2e877ee78`](https://github.com/danielbyon/development-process/blob/a536fa90a473c346ac5df8b12125a6d2e877ee78/docs/PROCESS.md)
- Canonical task-root enrollment: `never-enrolled`; work proceeded manually, with codegraph, tokensave, and Serena initialized for the worktree.

The primary checkout at `/Users/daniel/Projects/media-generation` remained clean on `main` at the same baseline. The suspended T11 checkout at `/Users/daniel/Projects/media-generation-t11-issue12` remained intact on `codex/t11-repeated-performance-measurements` at `1dfca5418f7f36c08a8a0a00679b817a831de165`. Existing diagnostic registrations were left untouched.

## 2. Validation results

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

The initial local Cubic review raised a P1 about create replay if a Project association had been removed after a lost response. Both ChatGPT reviewers checked this path. The create digest includes the Project ID; character, first revision, operation receipt, and Project association are written in one transaction; and replay checks the Project association before returning the Character. The public API adds associations but has no unlink route. Reusing the operation key from another Project conflicts because the Project ID differs. Under supported application transitions, the original association remains available to a retry. An out-of-band database removal fails closed. The P1 therefore does not describe a reachable replay authorization defect. A direct test combining an unlinked Project with a create replay remains a coverage suggestion, not evidence of a reachable defect.

The final independent ChatGPT review retained one P2 recommendation at `frontend/src/CharacterWorkspace.tsx:177`: split the component into focused modules because it exceeds 1,000 lines and combines project loading, save recovery, snapshot editing, reference selection, and revision presentation. This refactor is deferred: it changes architecture beyond the approved T23 scope, and the repository instructions call for discussing architecture changes before implementation. No unrelated component refactor was made.

The latest local Cubic run reported one P1 recommendation: split `CharacterWorkspace.tsx`. It also warned that it could not load repository-specific Cubic context, though it reviewed the uncommitted diff. The independent ChatGPT reviewers rate the same maintainability recommendation P2; Cubic's severity differs. Earlier Cubic passes suggested moving character persistence out of `store.py` and splitting routes from `web.py`, but the latest pass did not retain those findings. The workspace refactor remains deferred under the approved T23 scope and the explicit request. The latest Cubic review is not clean; its result and earlier deltas are preserved for owner review.

The reviewers also noted two non-blocking coverage/API questions: the UI lock test does not toggle a lock and verify the saved revision, and a concurrent same-key save can return `201` even though a sequential replay returns `200`. These remain review notes; no approved acceptance rule requires identical status codes for concurrent requests. History and Project-association reload coverage after restart is also partial.

Task-independent naming was inspected. The implementation uses domain names such as `CharacterWorkspace`, `characterApi`, `character_service`, and `characters`; task numbers appear in the ADR/evidence record and branch metadata, not in production symbols or implementation paths. The task-specific worker and attempt fixture IDs identified in review were removed.

A final independent ChatGPT review inspected the corrected candidate. It confirmed the new insert trigger, its schema-validation registration, and reference-first writes with deferred foreign keys. It found no remaining P0, P1, or P2 behavior defect. The review also confirmed that schema version 14 follows the ADR's strict policy: older database versions are rejected without automatic migration. The retained P2 workspace recommendation, P3 concurrent response-status race, and partial lock/restart/replay regression coverage remain visible for owner review. This final review was read-only and did not run tests or access GitHub.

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

## 5. Complete candidate path inventory

Tracked files modified or removed:

1. `GLOSSARY.md`
2. `docs/architecture/artifact-publication.md`
3. `frontend/e2e/project-reference-isolation.spec.ts`
4. `frontend/src/App.tsx`
5. `frontend/src/styles.css`
6. `src/media_generation/batch_execution.py`
7. `src/media_generation/cli.py`
8. `src/media_generation/domain.py`
9. `src/media_generation/service.py`
10. `src/media_generation/store.py`
11. `src/media_generation/web.py`
12. `src/media_generation/web_static/assets/index-CHDDDwar.js` (removed)
13. `src/media_generation/web_static/assets/index-DiAuHaEj.css` (removed)
14. `src/media_generation/web_static/index.html`
15. `tests/test_backend_evidence_v3.py`
16. `tests/test_metal_recovery.py`
17. `tests/test_store_schema.py`
18. `tests/test_web_persistence.py`

New files:

1. `docs/adr/0009-character-profiles-and-revisions.md`
2. `docs/evidence/issue-24-t23-candidate.md`
3. `frontend/e2e/character-operation-recovery.spec.ts`
4. `frontend/e2e/character-profiles.spec.ts`
5. `frontend/e2e/character-project-switch.spec.ts`
6. `frontend/e2e/character-revisions.spec.ts`
7. `frontend/src/CharacterWorkspace.tsx`
8. `frontend/src/characterApi.ts`
9. `src/media_generation/character_service.py`
10. `src/media_generation/characters.py`
11. `src/media_generation/web_static/assets/index-SM0JEEu0.css`
12. `src/media_generation/web_static/assets/index-nv6aw5ut.js`
13. `tests/test_character_api.py`
14. `tests/test_character_profiles.py`
15. `tests/test_character_schema.py`
16. `tests/test_character_service.py`
17. `tests/test_character_store.py`
18. `tests/test_generation_binding.py`
