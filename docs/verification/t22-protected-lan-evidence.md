# T22 protected LAN evidence

## 1. Candidate identity

| Item | Value |
| --- | --- |
| Canonical worktree | `/Users/daniel/Projects/media-generation-t22-issue23` |
| Branch | `codex/t22-protected-lan-onboarding` |
| Initial reviewed HEAD | `56791179899152087783b63cbd6ede1e4d704ca9` |
| Merge base with `main` | `56791179899152087783b63cbd6ede1e4d704ca9` |
| Published baseline commit | `3b8b5615d0dee5722a287bb589cc32f7a3ce5251` |
| Correction source commit | `3288170ab7c3c7e09ed9521d62f527be2bb47695` |
| Development-process release | `2026.11.27` |
| Development-process revision | `a536fa90a473c346ac5df8b12125a6d2e877ee78` |

At the initial 43-path review, the candidate was the uncommitted diff from its
merge base. The pinned `docs/PROCESS.md` and `docs/DECISIONS.md` were read from
the exact development-process revision. That candidate was later committed as
the published baseline above and opened as draft PR #66. No merge or issue
closure was made.

The initial reviewed diff had 43 changed paths: 15 modified and 28 untracked.

```text
.github/workflows/python-tests.yml
.gitignore
Makefile
docs/architecture/artifact-publication.md
docs/deployment/local-inference.md
docs/deployment/local-web.md
docs/verification/t22-protected-lan-evidence.md
frontend/.gitignore
frontend/.nvmrc
frontend/e2e/project-reference-isolation.spec.ts
frontend/e2e/reference-import-recovery.spec.ts
frontend/e2e/studio.spec.ts
frontend/e2e_server.py
frontend/index.html
frontend/package-lock.json
frontend/package.json
frontend/playwright.config.ts
frontend/run_e2e.mjs
frontend/src/App.tsx
frontend/src/main.tsx
frontend/src/styles.css
frontend/tsconfig.json
frontend/vite.config.ts
pyproject.toml
src/media_generation/cli.py
src/media_generation/domain.py
src/media_generation/errors.py
src/media_generation/publication.py
src/media_generation/service.py
src/media_generation/store.py
src/media_generation/web.py
src/media_generation/web_auth.py
src/media_generation/web_static/assets/index-DohLaO61.js
src/media_generation/web_static/assets/index-DiAuHaEj.css
src/media_generation/web_static/index.html
tests/test_backend_evidence_v3.py
tests/test_metal_recovery.py
tests/test_store_schema.py
tests/test_web_api.py
tests/test_web_auth.py
tests/test_web_cli.py
tests/test_web_imports.py
tests/test_web_persistence.py
```

The T11 worktree at `/Users/daniel/Projects/media-generation-t11-issue12`
remains clean at HEAD
`1dfca5418f7f36c08a8a0a00679b817a831de165`. The schema-12 qualification
database, artifacts, and evidence were not used as application, media, or
staging paths. No command in this review modified those resources. The
schema-12 tests use temporary fixtures.

## 2. GPT Repo MCP enrollment

The prior registry check found only the primary checkout:
`repo_id=media-generation`, 34 roots, and no T22 entry. That earlier result
remains part of the history. The current connected GPT Repo MCP instance now
reports:

| Registry field | Current value |
| --- | --- |
| Enrollment disposition | `registered-or-potentially-outstanding` |
| `repo_id` | `media-generation-t22-issue23` |
| Canonical root | `/Users/daniel/Projects/media-generation-t22-issue23` |
| Active root count | 35 |

ChatGPT directly verified that this registry identity resolves to the exact
T22 worktree and that source inspection is available. The earlier missing-root
result came from a registry view that predated this registration. The available
history does not establish whether another unidentified MCP instance held an
earlier temporary registration, so the preserved disposition is
`registered-or-potentially-outstanding`.

No owner enrollment is needed for the connected instance used for this review.
If a separate ChatGPT session still has a stale root list, the owner action is
to refresh or reconnect the GPT Repo connector, then verify the root with
`repo_list_roots` and fetch a T22 source file with `repo_fetch_file`. No MCP
configuration was changed, and no server lifecycle operation was performed.

## 3. Primary-checkout test file

The file at
`/Users/daniel/Projects/media-generation/frontend/e2e/studio.spec.ts` has the
observed SHA-256
`0626cb4e49e393eadc28cac63143011ea8718bbfb14987597569b0d50c3d63c0`.
Its filesystem birth and modification times are both
`2026-12-03 12:34:49 PST`; its size is 1,691 bytes. Git reports it as
untracked under the primary checkout's `frontend/` directory.

The T22 counterpart was born at `12:38:15 PST`, last modified at
`15:59:38 PST`, and is 4,490 bytes. Its SHA-256 is
`6cbdcc7c5459ce7788166fa2344febdcab5e85f46ec410d05633232809e98bc3`.
It contains the installed-app browser flow, password digest check, upload
request monitoring, the client-side oversized-file boundary, and redacted
network evidence.

The primary file was created after the approved-plan attachment and before
the task-worktree counterpart. This timing and the earlier, shorter contents
strongly indicate that it was an accidental T22 write into the primary
checkout during execution. Its exact creating command or process cannot be
proven. The execution ledger says the primary checkout was clean at bootstrap;
that entry has no timestamp and does not establish when this file appeared.
The primary file still has SHA-256
`0626cb4e49e393eadc28cac63143011ea8718bbfb14987597569b0d50c3d63c0` and remains
untracked. It has not been deleted, moved, overwritten, or incorporated.

## 4. Validation

### Targeted recovery and concurrency regressions

Command:

```sh
PYTHONPATH=src:tests /private/tmp/media-generation-t22-venv/bin/python -m pytest tests/test_web_imports.py::test_concurrent_reference_imports_with_same_operation_publish_once tests/test_web_imports.py::test_distinct_import_waits_for_unresolved_publication_reconciliation tests/test_web_imports.py::test_ready_reference_publication_reconciles_with_project_identity tests/test_web_imports.py::test_reference_import_process_interruption_recovers_publication_state -q --tb=short
```

Exit code `0`; 5 tests passed in 4.40 seconds. The distinct-operation test
holds the first publication at the ready journal while the second reaches the
admission lock. It confirms the second operation has no journal before
releasing the first. Recovery then commits the first operation, after which
the second import succeeds. The child-process cases exit before validation and
immediately after `ready_committed`.

### Focused web regressions

Command:

```sh
PYTHONPATH=src:tests /private/tmp/media-generation-t22-venv/bin/python -m pytest tests/test_web_api.py tests/test_web_auth.py tests/test_web_cli.py tests/test_web_imports.py tests/test_web_persistence.py -q --tb=short
```

Exit code `0`; 65 tests passed in 3.35 seconds. These cover protected storage
refusal, concurrent authentication limits, same-operation import deduplication,
distinct-operation blocking while a ready publication awaits reconciliation,
`recover()` clearing the block, process death before validation and after the
ready journal commit, CSRF and authorization failures, interrupted multipart
cleanup, unsafe and unassociated media, and a complete Uvicorn process restart.

Storage setup checks canonical containment, symlink aliases, existing file
identities and link counts, nested directory identities under the protected
media and evidence roots, and database mount points before creating application
storage or opening SQLite. The directory-alias tests use synthetic identities,
including a missing storage leaf; the database mount tests exercise refusal
and escaped Linux mount-table parsing without creating a real mount. The
directory scan reads directory metadata only, but its startup cost for very
large trees was not measured. Validation assumes mount layout remains stable
between preflight and storage creation.

### Aggregate Python check

Command:

```sh
make check PYTHON=/private/tmp/media-generation-t22-venv/bin/python
```

The final macOS run exited `0` with Python 3.14.4 and pytest 9.2.0. It reported
2,534 passed and 5 skipped; the CLI help smoke check also completed. The five
skips are Linux-only `O_TMPFILE` and APEX staging/crash cases unavailable on
this macOS host.

An earlier full run had a timing-sensitive failure in
`tests/test_candidate_preparation.py::test_absolute_deadline_interrupts_periodic_socket_response_and_releases_resources[content_length]`:

```text
assert 0 < remote_timeouts[0] <= 0.1
observed: 0.10000000000582077
```

That run ended with 2,492 passed, 5 skipped, 1 failed and exit code `2`. The
test file is unchanged from the baseline. A baseline full `make check` passed,
and an isolated rerun passed (`1 passed` in 4.34 seconds). Those results point
to a timing-sensitive boundary already present in unchanged test code, though
no baseline failure was reproduced. No retry or unrelated test-stabilization
change was made; the final aggregate run passed.

### Frontend and installed-wheel check

Command:

```sh
make frontend-check PYTHON=/private/tmp/media-generation-t22-venv/bin/python
```

The final run exited `0`. TypeScript type checking and the Vite production
build passed. The launcher built and installed a wheel into a temporary target,
started the installed app with Python isolated mode, and verified API routing
and four packaged static assets. The final wheel was 566,947 bytes with
SHA-256 `9949ae7e61f092d2c76c3151b262a7bd001ccb88d276bfa85f193bc5c6a18010`.
Playwright ran 12 tests with 3 workers; all 12 passed. The studio flow created
a Project, rejected a file one byte above 32 MiB before sending an import,
uploaded a PNG, and displayed its verified 3-by-2 preview.

The final browser record contains normalized origins and aggregate request
metadata only. For `http://127.0.0.1:<ephemeral-port>`, it recorded:

| Method | Resource type | Status | Count |
| --- | --- | ---: | ---: |
| GET | document | 200 | 1 |
| GET | fetch | 200 | 5 |
| GET | image | 200 | 1 |
| GET | script | 200 | 1 |
| GET | stylesheet | 200 | 1 |
| POST | fetch | 200 | 1 |
| POST | fetch | 201 | 2 |

`externalAttempts` was empty. The test records out-of-origin attempts as
normalized origins and aborts them. It does not retain full URLs, query
strings, or Project content.

Two bounded intermediate browser runs exited `2` while the network monitor
waited for `networkidle` and then for Playwright's `requestfinished` event. The
trace showed successful response statuses for the observed app requests, while
the global idle or request-finished condition did not complete. The final
check waits until every observed request has a response or failure status;
that condition passed with the full 12-test suite. No retry loop or unrelated
browser stabilization was added.

### Process restart and coverage scope

`tests/test_web_persistence.py::test_project_reference_and_media_survive_full_app_process_restart`
starts Uvicorn in two distinct child processes. The second process reads the
Project, reference metadata, operation state, and exact image bytes created by
the first, then verifies the image SHA-256. This test passed in both the
focused and aggregate Python checks. It runs the source checkout; the installed
wheel was tested separately, without an installed-wheel restart test. Its
schema-12 database, media, and evidence are synthetic temporary fixtures and
remained byte-for-byte intact.

`pip check` passed earlier with no broken requirements; dependency metadata did
not change afterward. Coverage was not measurable because
`/private/tmp/media-generation-t22-venv/bin/python -m coverage --version`
exited `1` with `No module named coverage`. No coverage percentage is claimed.
At the time of this initial evidence record, no Linux host run or hosted CI
result had been obtained. The later hosted run and its results are recorded in
section 8.

### Earlier successful validation retained

Before the final targeted regressions were added, `make check
PYTHON=/tmp/media-generation-t22-venv/bin/python` also exited `0` on macOS with
2,495 passed and 5 skipped from 2,500 collected tests. The earlier
`make frontend-check PYTHON=/tmp/media-generation-t22-venv/bin/python` passed
its then-current browser flow.

The separate earlier wheel smoke built
`media_generation-0.1.0-py3-none-any.whl` (491,409 bytes, SHA-256
`f2d6d121f9ae5514e319b1a678f487ad59996a78f1c8c5505e47f739c13a2c23`) with:

```sh
PYTHONPATH=src:tests /tmp/media-generation-t22-venv/bin/python -m pip wheel . --no-deps --wheel-dir /tmp/media-generation-t22-wheels-final3
```

It was installed into
`/tmp/media-generation-t22-installed-wheel-final3` with `pip install --no-deps
--upgrade --target`. Imports resolved from that target, and the packaged HTML,
JavaScript, and CSS were present. The earlier `pip check` reported no broken
requirements. The current installed-wheel Playwright run supersedes this
smoke for final-candidate browser coverage.

## 5. PAC dispositions

| Criterion | Status | Evidence and limit |
| --- | --- | --- |
| PAC-1 Owner authentication in a local or protected-LAN browser | OWNER-REPORTED PASS | Automated login tests pass. The owner reports Caddy HTTPS without certificate warnings and successful owner authentication from Safari on a physical iPhone (section 9). Automated network evidence remains loopback-only. |
| PAC-2 Create a Project | VERIFIED | The Playwright flow creates “Night Garden”; `test_project_round_trips_through_the_current_schema` covers SQLite persistence. |
| PAC-3 Upload a supported reference image into a Project | VERIFIED | Playwright uploads a valid PNG. `test_reference_import_uses_durable_publisher_and_project_association` checks the persisted association. |
| PAC-4 Retrieve and view the imported image and durable metadata | VERIFIED | Playwright shows the verified preview. `test_media_snapshot_requires_project_membership_and_returns_verified_bytes` covers authorized retrieval. |
| PAC-5 Project and reference survive an app restart | VERIFIED | `test_project_reference_and_media_survive_full_app_process_restart` starts two distinct source-mode Uvicorn processes and verifies the Project, reference metadata, operation state, media bytes, and SHA-256 after restart. It uses temporary fixtures and HTTP checks rather than a physical browser reload; installed-wheel restart was not tested. |
| PAC-6 Invalid input and unauthorized requests return understandable errors | VERIFIED | API tests cover authentication, Origin and CSRF failures, invalid image bytes, and Host rejection. Playwright checks the oversized-file message before any import POST. |
| PAC-7 Browser loads without external assets or content | VERIFIED | The installed-wheel Playwright flow recorded normalized origin, method, resource type, status, and count. No external attempt occurred in the exercised flow; the monitor aborts and records any out-of-origin attempt. |

## 6. TAC dispositions

| Criterion | Status | Evidence and limit |
| --- | --- | --- |
| TAC-1 Authoritative Project persistence and referential integrity | VERIFIED | Project records use `SQLiteStore`; schema constraints link Projects, references, and artifacts. Covered by Project round-trip and import-commit tests. |
| TAC-2 Reuse image ingestion and crash-safe publication | VERIFIED | `test_reference_import_uses_durable_publisher_and_project_association`, the same-operation deduplication test, and the distinct-operation concurrency test exercise the durable publisher, Project link, single-Artifact outcome, and admission block before a second journal allocation. |
| TAC-3 Partial-failure and restart recovery | VERIFIED | Child processes terminate before validation and immediately after the ready journal commit. Reconciliation abandons the first operation and commits the second with its Artifact ID, SHA-256, and Project association intact. Retrying the ready operation returns the same Artifact without creating another row. The lost-acknowledgement test also verifies blocked imports and `recover()` clearing the block. |
| TAC-4 Authentication on protected routes | VERIFIED | `test_login_requires_exact_origin_and_authenticated_writes_require_csrf` and the auth/API tests exercise protected requests. |
| TAC-5 Session lifecycle and credential handling | VERIFIED | Tests cover Argon2id, stored token digests, password reset revocation, login throttling, expiry cleanup, and stale credential versions. |
| TAC-6 Origin, CSRF, and Host validation | VERIFIED | API tests check Origin, CSRF, unknown Host, and HTTPS proxy trust. |
| TAC-7 Protected-LAN deployment and private inference backends | PARTIAL | Loopback binding and explicit HTTPS proxy settings are covered by CLI tests and deployment docs. The owner reports a successful Caddy HTTPS/iPhone check and rejection of direct LAN access to port 8000 (section 9). Private inference-backend network behavior was not part of that report. |
| TAC-8 Upload bounds and strict image validation | VERIFIED | Authenticated ASGI multipart tests exercise an oversized chunked request without `Content-Length` and a disconnected upload. Both verify Starlette spool-file cleanup and no partial publication; image validation and the browser-side 32 MiB limit are also tested. |
| TAC-9 Safe artifact retrieval without arbitrary filesystem access | VERIFIED | Tests require Project membership and reject missing, corrupt, regular-file replacement, symlinked, and unassociated media before returning bytes. |
| TAC-10 Local-only browser assets and network behavior | VERIFIED | The installed wheel served the production HTML, JavaScript, CSS, and API from the app process. Playwright retained redacted request evidence and observed no external attempts in its covered flow. |
| TAC-11 Current-schema-only persistence | VERIFIED | Fresh schema 13 tests pass. Schema-12 fixtures are rejected without modification, and a byte-preservation test checks an unchanged schema-12 fixture. No migration or legacy compatibility path was added. |
| TAC-12 Preserve generation, admission, cancellation, privacy, and artifact invariants | VERIFIED | The full Python suite passed, including the existing generation, admission, recovery, privacy, and publication tests. Five platform-specific skips are listed above. |
| TAC-13 Applicable macOS and Linux automated validation | VERIFIED | All three required jobs passed for the Project-selection correction. Job results, skipped probes, and the non-failing Linux warning are recorded in section 9. |

The owner-reported physical HTTPS/LAN results are recorded in section 9. The
automated browser run uses loopback and did not exercise Caddy, TLS, the iPhone,
or LAN reachability. TAC-7 remains partial for private inference-backend
network behavior. Hosted CI passed for this correction; its platform skips and
non-failing Linux warning are listed in section 9.

## 7. Review record

The implementation review history is cumulative. The original full-diff and
earlier correction-delta reviews remain applicable to their recorded scopes.
Later independent reviews cover the final source, tests, and evidence, including
the storage-protection and frontend corrections.

| Review | Scope and result |
| --- | --- |
| Full-diff review, agent `01a23dab-1e34-7ff1-9450-02b8476dfd4a` (Bulbasaur) | Reviewed the original implementation diff. Reported two P2 findings: reject oversized files before hashing, and raise FastAPI/Starlette dependency floors for the reviewed advisories. |
| Correction-delta review, agent `01a23dbf-33ea-7341-a73f-ce3757aa97f2` (Squirtle) | Reviewed the size-before-hash and dependency-floor corrections. No findings. |
| Standards and naming review, agent `01a23e09-7b60-76c3-8df2-5a4338db1e80` | Found a P2 gap: the new Project and web tables lacked stale-writer epoch guards. Naming passed for the checked candidate paths. The review stopped before a line-by-line audit of minified bundles and the full lockfile. |
| Specification review, agent `01a23e09-7bef-7570-b9fa-72a57952bc4a` (Pikachu) | Incomplete. It identified missing full-process restart, coverage, and Linux/CI evidence. It did not complete PAC/TAC inspection and asserted no code defect. |
| Correction-delta review, agent `01a23e19-9eb8-72b0-87d0-81a70beaacee` (Psyduck) | Reviewed the stale-writer fix. No findings. It verified all six guarded table/operation pairs and the runtime stale-Project rejection case. |
| Final-candidate full-diff review, agent `01a23e5f-6df3-7600-88e4-5f73d3290786` (Bulbasaur) | Reviewed the 43-path candidate, including maintained source, frontend, tests, docs, bundles, and lockfile. Found two P2s: a recovery `404` cleared an unresolved operation ID, and a stale Project-list response could hide a newly created Project. Both were fixed. The MCP enrollment wording was also corrected. The task-independent naming audit passed across the reviewed paths. |
| Frontend correction-delta review, agent `01a23e5f-6df3-7600-88e4-5f73d3290786` (Bulbasaur) | No actionable findings. Confirmed `404` remains unresolved, retries reuse the same ID, resolved imports permit a new ID, stale list responses are discarded, and the current enrollment statement matches the registry disposition. |
| Final PAC/TAC specification review, agent `01a23e60-74aa-7161-901e-f0ccecd1c614` (Jigglypuff) | Reviewed every PAC-1–7 and TAC-1–13 disposition against the candidate. It found no additional implementation defect and confirmed the then-current partials: PAC-1, TAC-3, TAC-7, and TAC-13. The later ready-state process-interruption regression resolves TAC-3. It noted that restart evidence is source-mode, Linux/hosted CI and coverage are absent, server egress is not measured, and physical HTTPS/LAN checks remain open. |
| Protected-storage correction-delta review, agent `01a23e7d-6ba8-70f2-9342-071d42c7342a` (Snorlax) | Iterative review found a weak containment assertion, nested-directory mount aliases, a missing-leaf evidence gap, and a single-file Linux mount alias. The test assertions were tightened; directory identities are scanned under the protected media/evidence roots; Linux database mountpoints are rejected before storage creation. The final code review found no defect in the mountpoint guard. Tests and Linux path parsing were not run by the reviewer; this evidence record contains the agent-run test results. |
| F02-A admission and recovery correction-delta review, agent `01a23eb8-517f-7d13-9fd6-008820bd6edb` (Porygon; platform nickname Darwin) | The first pass found recovery paths that bypassed the service block update, a probe that could release before the second lock attempt, and a per-instance state limitation. Both recovery paths now use `GenerationService.reconcile()`, and the probe confirms a nonblocking acquisition fails while the first import holds the lock. The re-review found no findings and scoped multiple service instances sharing one root outside the approved one-service, one-worker web topology. |
| HTTPX2 test-client correction-delta review, agent `01a23fdd-8a8f-7800-acb8-5926f5fee21e` (Vulpix) | Reviewed the six-line test-only diff against the published baseline. No findings. Confirmed the test still checks chunked encoding, absent `Content-Length`, HTTP 413, temporary-file cleanup, and absence of a partial publication record. The reviewer did not rerun tests; fresh-environment validation is recorded in section 8. |

Before the fix, the writer-epoch regression failed because a stale connection
could insert a Project without raising `IntegrityError`. The fix adds guards
for Project and reference inserts, credential insert/update, and session
insert/delete. The focused command
`PYTHONPATH=src:tests /tmp/media-generation-t22-venv/bin/python -m pytest -q tests/test_store_schema.py::test_writer_epoch_guards_cover_project_and_web_state_writes tests/test_store_schema.py::test_incompatible_writer_epoch_guard_blocks_project_creation tests/test_store_schema.py::test_incompatible_writer_epoch_guard_blocks_mutation`
then passed all 3 tests in 4.54 seconds with exit code `0`.

The task-independent naming audit found no task-derived identifiers in source,
frontend, tests, or maintained technical documentation. Task identity appears
in this evidence record, where the pinned policy allows task records to retain
it. The first review's dependency correction set FastAPI to
`>=0.165.1,<1` and Starlette to `>=1.10.0,<2`.

The original full-diff review and the later correction-delta reviews together
cover the final candidate, including task-independent naming. The correction
review confirmed the approved web topology: `create_app()` creates one service
instance and Uvicorn runs one worker. Multiple service instances sharing a
storage root are outside this task's deployment scope. The directory identity
scan reads metadata without file contents; its cost for very large trees has
not been measured. No real mount was created, and path or mount changes during
storage preflight are not covered. Physical deployment remains unverified and
coverage remains unmeasured. Hosted CI results and remaining Linux test limits
are recorded in section 8.

The exact T22 root is registered and available in the connected GPT Repo MCP
instance described in section 2; no owner enrollment action is needed for this
session. Owner-reported physical results and their limits are recorded in
section 9.

The Project-selection persistence correction was independently reviewed by
agent `01a240d1-eb06-7bb1-8781-faadd80054f5`. The first pass found that updating
the selected-Project recovery test had removed coverage for an import belonging
to an unselected Project. A separate regression now keeps Project A selected
across reload while Project B's import is reconciled, then verifies Project B's
reference after switching back. The reviewer confirmed that this closes the
gap and reported no remaining source or test findings. The reviewer did not run
tests.

## 8. Hosted CI dependency correction

### Original hosted run

Workflow [run 47271977458](https://github.com/danielbyon/media-generation/actions/runs/47271977458)
tested the published baseline commit `3b8b5615d0dee5722a287bb589cc32f7a3ce5251`.
All three required jobs ran:

| Job | Result | Evidence |
| --- | --- | --- |
| `test (ubuntu-24.04)` | Failed: 1 failed, 2,534 passed, 4 skipped, and 1 warning. The aggregate validation step exited `2`; the later cleanup dry-run step was skipped. | [Linux job](https://github.com/danielbyon/media-generation/actions/runs/47271977458/job/144836491436) |
| `test (macos-latest)` | Failed: 1 failed, 2,533 passed, 5 skipped. The aggregate validation step exited `2`; the later cleanup dry-run step was skipped. | [macOS job](https://github.com/danielbyon/media-generation/actions/runs/47271977458/job/144836491411) |
| `web (ubuntu-24.04)` | Passed. The installed wheel served the API and 3 static assets; Playwright passed 12/12 with no external network attempts. Wheel SHA-256: `170a8c3230ece829578e76569e34243c12de7808e77cf97148c28714969018fc`. | [Installed-wheel browser job](https://github.com/danielbyon/media-generation/actions/runs/47271977458/job/144836490970) |

Both aggregate jobs failed in
`tests/test_web_api.py::test_authenticated_chunked_oversized_multipart_cleans_parser_files`
at `import httpx` with `ModuleNotFoundError: No module named 'httpx'`. The
project test extra already declares `httpx2>=2`; the hosted install log shows
`httpx2` and `httpcore2` were installed. No workflow job was skipped. The
Linux run skipped four cleanup probes because Python 3.11 and 3.13 were
unavailable and reported a non-failing socket-listener thread warning
(`OSError: [Errno 9] Bad file descriptor`) during shutdown. The macOS run
skipped five Linux-only O_TMPFILE/APEX checks.

### Correction and fresh-environment validation

The test now uses the declared `httpx2.AsyncClient` and
`httpx2.ASGITransport`. Its chunked request encoding, missing `Content-Length`,
413 assertion, multipart temporary-file cleanup, and assertion that no partial
publication record was created are unchanged. No production code or dependency
metadata changed.

A fresh virtual environment at
`/private/tmp/media-generation-t22-httpx2-20261203-a` used Python 3.14.4 with
system site packages disabled. The only project install was
`/private/tmp/media-generation-t22-httpx2-20261203-a/bin/python3 -m pip install -e '.[test]'`.
It provided `httpx2` 2.17.1 with both required APIs. The legacy `httpx` module
and distribution were absent.

Before the edit, the affected test exited `1` with the same missing-module
error. After the edit, these checks passed:

| Command | Result |
| --- | --- |
| `PYTHONPATH=src:tests /private/tmp/media-generation-t22-httpx2-20261203-a/bin/python3 -m pytest -q tests/test_web_api.py::test_authenticated_chunked_oversized_multipart_cleans_parser_files` | Exit `0`; 1 passed in 4.50 seconds. |
| `PYTHONPATH=src:tests /private/tmp/media-generation-t22-httpx2-20261203-a/bin/python3 -m pytest -q tests/test_web_*.py` | Exit `0`; 65 passed in 3.08 seconds. |
| `/private/tmp/media-generation-t22-httpx2-20261203-a/bin/python3 -m pip check` | Exit `0`; no broken requirements. |
| `git diff --check` | Exit `0`. |

### Corrected hosted run

Workflow [run 47287381518](https://github.com/danielbyon/media-generation/actions/runs/47287381518)
completed successfully for PR head
`3288170ab7c3c7e09ed9521d62f527be2bb47695`, based on
`56791179899152087783b63cbd6ede1e4d704ca9`. All three jobs checked out the
GitHub pull-request integration commit
`80290efe55060dea7ed96a1ef9b75169e1c37f21`; the checkout logs identify it as
the merge of the correction head into `main`.

| Job | Result | Evidence |
| --- | --- | --- |
| `test (ubuntu-24.04)` | Passed: 2,535 passed, 4 skipped, 1 warning in 250.35 seconds. `make check` and the cleanup dry-run step both succeeded. | [Linux job](https://github.com/danielbyon/media-generation/actions/runs/47287381518/job/144887234933) |
| `test (macos-latest)` | Passed: 2,534 passed, 5 skipped in 564.33 seconds. `make check` and the cleanup dry-run step both succeeded. | [macOS job](https://github.com/danielbyon/media-generation/actions/runs/47287381518/job/144887234393) |
| `web (ubuntu-24.04)` | Passed. The installed wheel served the API and 3 static assets; Playwright passed 12/12 with no external network attempts. Wheel SHA-256: `289e6179a3ef82195efd2eddde638a0e2b9609337b615c00f6989aadf5a24c10`. | [Installed-wheel browser job](https://github.com/danielbyon/media-generation/actions/runs/47287381518/job/144887234894) |

The aggregate step ran `make check`; its `check` target includes both the test
suite and the CLI `--help` smoke. The separate cleanup dry-run planned 6
removals, reported 0 removed and 0 errors, and estimated 9,875,456 bytes on
both macOS and Linux. No workflow job or required step was skipped.

Linux skipped four cleanup probes because Python 3.11 and 3.13 were unavailable.
Its one warning came from `tests/test_comfyui_adapter.py` while a socket-listener
thread shut down (`OSError: [Errno 9] Bad file descriptor`). The test suite
still passed; this unrelated ComfyUI test was not changed. macOS skipped five
native Linux O_TMPFILE/APEX checks.

## 9. Project-selection persistence and physical qualification

### Selection persistence regression

Before the application change, the new browser regressions exited `1` with
three failures and one pass. Selecting Project B and refreshing left Project A
visible. Creating a Project did not store its ID, and an invalid stored ID was
not replaced with the first available Project. The unavailable-storage case
passed on the original app.

The final local check was:

```sh
make frontend-check PYTHON=/Users/daniel/Projects/media-generation-t22-issue23/.venv/bin/python
```

It exited `0`. TypeScript checking and the Vite production build passed. The
launcher built and installed a wheel into its temporary target, verified the
API and five static assets, and ran 17 Playwright tests; all 17 passed. The
wheel SHA-256 was
`a74505d0ab5feaa23322b6ad4c892a370c7fab6f7985feb5fa3bb892aa31a8ad`.

The browser stores only the selected Project ID in `sessionStorage`. After
authentication, the app validates that ID against the server's Project list;
it selects the first Project when the stored ID is missing or invalid. Browser
storage failures do not prevent Project selection. The regression suite covers
refreshing a non-first Project, restoring a newly created Project, invalid-ID
fallback, unavailable storage, reference isolation, and selected and
unselected Project import recovery.

### Hosted CI for this correction

Workflow [run 47327975319](https://github.com/danielbyon/media-generation/actions/runs/47327975319)
ran for PR head `05da8e8d217a2f884ab4b3e2190dd00cfab787f3`. All three jobs
checked out integration commit
`97bfb0edd93a45e130a69df2beb718f8d97d92c2`, the merge of that head into
`main` at `56791179899152087783b63cbd6ede1e4d704ca9`.

| Job | Result | Evidence |
| --- | --- | --- |
| `test (macos-latest)` | Passed: 2,534 passed and 5 skipped in 451.94 seconds. | [macOS job](https://github.com/danielbyon/media-generation/actions/runs/47327975319/job/145023969572) |
| `test (ubuntu-24.04)` | Passed: 2,535 passed, 4 skipped, and 1 warning in 294.19 seconds. | [Linux job](https://github.com/danielbyon/media-generation/actions/runs/47327975319/job/145023970247) |
| `web` | Passed: installed-wheel API and 3 static assets verified; Playwright passed 17 tests in 8.9 seconds. Wheel SHA-256: `463bb74f40f9b698dfa2507ae7729cfc60b3a7ab800086670e61cab808930b4f`. | [Browser job](https://github.com/danielbyon/media-generation/actions/runs/47327975319/job/145023970099) |

Both aggregate jobs completed `make check`, including the CLI help smoke, and
the cleanup dry-run. All three required jobs ran and passed. macOS skipped five
Linux-only O_TMPFILE/APEX checks. Linux skipped four cleanup probes because
Python 3.11 and 3.13 were unavailable. Its warning came from the existing
socket-listener thread in `tests/test_comfyui_adapter.py`, which ended with
`OSError: [Errno 9] Bad file descriptor`; the aggregate job still passed.

### Owner-reported physical HTTPS/LAN results

The owner report was received 2026-12-04. The owner reports testing the
application on an M5 Max MacBook Pro through Caddy HTTPS from Safari on a
physical iPhone.

| Check | Owner-reported result |
| --- | --- |
| HTTPS without certificate warnings | PASS |
| Owner authentication | PASS |
| Existing Project and reference retrieval | PASS |
| New Project creation | PASS |
| Supported reference image upload and preview | PASS |
| Data persistence after browser refresh | PASS |
| Direct LAN access to application port 8000 | Rejected as expected |

These results are owner-reported and were not independently captured by the
automated browser run. Playwright exercised the temporary loopback origin only;
it did not test Caddy, TLS, the physical iPhone, or LAN reachability. The
frontend check used a temporary data root and did not target the existing application storage at `~/Library/Application Support/Local AI Creative Studio`. Its database, media, and Caddy configuration were left untouched.

Native HEIC import is deferred to Issue #67 with owner approval. T22 adds no
HEIC support.
