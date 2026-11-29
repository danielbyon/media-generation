# T18 execution durability qualification

## 1. Scope

This qualification exercises the existing generation service, SQLite store,
publication protocol, recovery path, and resource ownership with deterministic
local adapters and disposable test data. The native SQLite capacity case
qualifies local database recovery only. Real inference and overall V1
acceptance remain outside scope.

## 2. Native SQLite full case

`tests/test_artifact_publication.py::test_sqlite_full_publication_rolls_back_and_recovers_once`
uses the existing `before_commit` publication checkpoint and a test-local
SQLite connection factory.

1. The disposable database is initialized with 512-byte pages.
2. The factory compacts the database and sets `PRAGMA max_page_count` to the
   current page count immediately before the completion transaction begins.
   It records page size, page count, and free pages on that write connection.
3. SQLite must reject the `generation_artifacts` insert with native
   `SQLITE_FULL` code and name. An independent connection then verifies that
   the publication is still ready, the job and attempt remain running, no
   artifact or lineage is authoritative, and the resource remains claimed by
   that attempt.
4. Once the capped connection closes, fresh recovery connections receive a
   higher page limit. Three reconciliation passes must commit the original
   artifact and publication once, preserve the attempt and output-slot
   identities, keep the adapter call count at one, and release the resource.

The test compares artifact bytes and inode identity across repeated recovery.
Its files and database live under `tmp_path`. It does not exhaust filesystem
capacity or machine-wide resources.

## 3. TAC coverage

| Criterion | Existing evidence and T18 result | Boundary |
| --- | --- | --- |
| TAC-1 | `test_t03_io_partial_write_failure_abandons_only_owned_stage`, `test_t03_recovery_revalidates_owned_bytes_before_exposing_success`, `test_t03_atomicity_sqlite_commit_exception_is_resolved_from_durable_state`, and the new native SQLite case | ENOSPC is simulated through an injected write error. The truncated image case checks staged bytes; backend transport truncation is not exercised. |
| TAC-2 | `test_crashed_contained_execution_uses_same_job_and_persisted_budget`, `test_every_publication_crash_checkpoint_converges_safely` | Process crashes use controlled test subprocesses and checkpoints. |
| TAC-3 | `test_lost_submission_ack_and_duplicate_batch_submission_reuse_one_job` | Exercises durable request and output-slot reuse. |
| TAC-4 | `test_stale_identity_cannot_fail_or_complete_successor_attempt`, `test_stale_epoch_cannot_finalize_or_reconcile` | Uses deterministic stale-owner and epoch fencing. |
| TAC-5 | `test_partial_success_restart_retries_only_failed_slot_and_preserves_lineage` | Successful slots and lineage are retained across selective retry. |
| TAC-6 | `test_cancel_at_publication_checkpoint_prevents_logical_artifact`, `test_cancel_after_publication_commit_is_too_late`, `test_live_ready_cancellation_finalizes_before_recovery` | Covers cancellation on both sides of publication commit. |
| TAC-7 | `test_t03_integrity_damage_is_reported_without_rewriting_provenance_or_success`, `test_success_with_corrupt_artifact_reports_attention_without_mutation`, `test_success_with_missing_artifact_reports_attention_without_mutation`, `test_t03_ownership_unknown_files_and_stage_lookalikes_are_reported_and_preserved` | Missing, corrupt, and unowned files remain visible to inspection and recovery. |
| TAC-8 | `test_crashed_external_execution_remains_quarantined_after_lock_release`, `test_retryable_failure_requeues_admission_then_success_releases_it`, and the new SQLite case | The SQLite case preserves the claimed resource on rollback and releases it after publication recovery. |
| TAC-9 | Fault tests use temporary databases, directories, deterministic adapters, checkpoints, or test-local write errors | No real filesystem exhaustion, live engine, or unrelated workload is used. |
| TAC-10 | The new SQLite case asserts the faulting SQL statement, native error code and name, persisted pre-recovery state, recovered identities, and repeated-recovery invariants | Pytest assertions and output are the evidence; no separate evidence database is added. |
| TAC-11 | Focused and full repository validation passed; local Cubic review reported no issues after reading the worktree diff directly | Cubic repository context was unavailable. Local synthetic evidence does not qualify real-engine behavior or V1 acceptance. |

The native `SQLITE_FULL` case is distinct from the simulated filesystem `ENOSPC`
and SQLite commit-exception cases. Fault injection stays in the test connection
factory; it adds no production hook, framework, or persistence authority.

## 4. Reproduction and local results

Run the focused durability suites before the repository-wide gate:

```sh
PYTHONPATH=src:tests ./.venv/bin/python -m pytest -q \
  tests/test_artifact_publication.py \
  tests/test_execution_recovery.py \
  tests/test_batch_execution.py \
  tests/test_resource_admission.py \
  tests/test_durable_execution.py
```

Then run the repository checks:

```sh
make check PYTHON=./.venv/bin/python
make clean-dry-run PYTHON=./.venv/bin/python
git diff --check
```

Local qualification used Python 3.14.4 and SQLite 3.50.4 on macOS 27.2.1,
arm64. The focused suites passed 383 tests. `make check` passed 2,354 tests and
the CLI smoke check; five Linux/APEX-only tests were skipped on this host. The
cleanup dry-run reported `Status: ok` and removed nothing. The diff check passed.

The repository CI workflow remains Python 3.14 on Ubuntu and macOS. This task
does not change the CI matrix or report a remote CI run.

## 5. Limits

The SQLite result qualifies the current store and recovery behavior on the
local SQLite runtime. It does not exercise a real backend transfer, ComfyUI,
APEX, model installation, or engine termination. Existing synthetic tests
remain the evidence for those application-level contracts; real-engine
qualification and product acceptance remain outside this task.

## 6. MCP disposition

The task worktree was never enrolled in GPT Repo MCP, and no enrollment or
work-session registration was attempted. The approved repository registry
lists the primary checkout at `/Users/daniel/Projects/media-generation`, not
this task worktree. Work proceeded through local Git and repository commands;
MCP configuration was not changed.
