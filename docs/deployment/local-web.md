# Run the protected local web app

The web app provides a browser interface for Projects and reference images. It
uses the existing Python services and `SQLiteStore`. FastAPI serves the API and
compiled React assets from one origin. Node.js is needed to build and test the
frontend; it is not a production server.

Sections 1–3 describe a manually configured app that uses owner-controlled
storage and qualification inputs. For Creator code changes, use the isolated
synthetic validation workflow in section 4.

## 1. Use a new application database

Choose three owner-only paths that do not overlap: one for the application
database, one for published media, and one for upload staging. Use a fresh
schema-16 application database. Also identify the existing qualification
database, media directory, and evidence directory. Supply all three protected
paths to both web commands below. Each protected path must be absolute and
already exist. The application resolves aliases and rejects path overlap or
an existing-file identity collision before opening or creating app storage.
Do not point the web app at the schema-12 qualification database or its media
and evidence paths. The web app does not migrate or rewrite those files.

Web mode requires the exact Issue #61 Metal profile. It checks the candidate
identity, stable-diffusion.cpp build and executable digest, recipe, unified
memory profile, 112 GiB workload demand, and 8 GiB system reserve before the
server starts. Candidate readiness is rechecked at startup. A missing or
mismatched input stops startup; the web command does not fall back to another
engine or candidate. Keep the T07 candidate declaration, trusted evidence,
T02 inventory report, admission policy, and T04 workload demand in
owner-controlled files. Pass all five explicitly:

```text
--engine-backend stable-diffusion-cpp
--engine-candidate /Users/daniel/.local/share/media-generation/candidates/qwen-image-edit-2511-bf16-metal/evidence/candidate.json
--engine-trusted-evidence /absolute/path/to/host-owned-candidate-evidence.json
--inventory-report /absolute/path/to/current-mac-inventory.json
--admission-policy /absolute/path/to/issue-61-admission-policy.json
--workload-demand /absolute/path/to/issue-61-workload-demand.json
```

The historical Issue #61 closeout records candidate
`sha256:0a920a21d0faa744916ee0b49f8e1b2aff969c076c326c12e8efd2a4d6f578d6`,
runtime `master-1171-f93d45b`, build
`macos-arm64-relwithdebinfo-metal-embedded`, executable SHA-256
`694e844f296c00bd867c97d540b7f7fd49009f094d27e232ec9e3e226c267c58`, and
recipe `qwen-image-edit-2511-recipe`. The original qualification archive and
checksum manifest are unavailable, so these remain historical identities
recorded in the accessible closeout report.

The current static T07 candidate is
`sha256:8664546f4644fe339d11a1eb212a8d97cd027002749735fa88ef9f7cd6e9e6fd`.
It retains the runtime, build, executable, and recipe identities listed above.
Its static T07 readiness does not establish image execution qualification or
transfer the historical Issue #61 qualification to this candidate.

For a disposable source checkout, build the frontend before starting its app.
Do not run this build in a checkout whose installed app serves that checkout's
`src/media_generation/web_static` directory; Vite replaces the directory during
build. Keep the checkout, database, media, and staging paths isolated from any
active Studio service.

```sh
cd frontend
npm ci
npm run build
```

The existing Studio opens at `/`. The opt-in Projects view opens at
`/?workspace=creator` in the same tab and returns to Studio through **Back to
Studio**. It reads the current session and Project list without changing the
active Project. Removing the query returns to Studio; opening the URL does not
create or select a Project. Opening the Creator view performs a full-page
navigation, so unsaved Studio edits may be discarded.

The build writes static files into the Python package. A wheel built from the
repository includes those files. The server exits at startup if the compiled
frontend is missing.

Install the Python package in the environment that will run the CLI:

```sh
python3 -m pip install .
```

Set the owner password in a terminal. The command prompts twice and does not
accept a password argument:

```sh
media-generation web-password \
  --db /var/lib/media-generation/studio/application.sqlite3 \
  --protected-qualification-db /absolute/path/to/qualified.sqlite3 \
  --protected-qualification-media-dir /absolute/path/to/qualified/media \
  --protected-qualification-evidence-dir /absolute/path/to/qualification/evidence
```

Replace each protected-path example with the corresponding existing path from
the approved qualification records. Use 14 to 1,024 characters and do not
include a NUL character. The app stores an Argon2id password hash. Running the
command again changes the password and revokes existing browser sessions.

Start the app on loopback:

```sh
media-generation web \
  --db /var/lib/media-generation/studio/application.sqlite3 \
  --media-dir /var/lib/media-generation/studio/media \
  --staging-dir /var/lib/media-generation/studio/staging \
  --protected-qualification-db /absolute/path/to/qualified.sqlite3 \
  --protected-qualification-media-dir /absolute/path/to/qualified/media \
  --protected-qualification-evidence-dir /absolute/path/to/qualification/evidence \
  --engine-backend stable-diffusion-cpp \
  --engine-candidate /Users/daniel/.local/share/media-generation/candidates/qwen-image-edit-2511-bf16-metal/evidence/candidate.json \
  --engine-trusted-evidence /absolute/path/to/host-owned-candidate-evidence.json \
  --inventory-report /absolute/path/to/current-mac-inventory.json \
  --admission-policy /absolute/path/to/issue-61-admission-policy.json \
  --workload-demand /absolute/path/to/issue-61-workload-demand.json \
  --host 127.0.0.1 \
  --port 8000
```

The app checks that all three paths are separate and private. At startup it
recovers interrupted work and reconciles pending publications before the worker
can dispatch another generation. A busy resource causes recovery to be retried.
An attention-required recovery or quarantined execution suspends the worker until
the app restarts; changing local state does not resume dispatch by itself. If an import becomes
unresolved while the server is running, its operation status reports
`unresolved`, the request returns a retryable error, and new reference imports
pause. Project and media reads and operation-status lookups remain available.
Restart the same app with the same paths to run existing publication
reconciliation, then check `/api/status` and the operation-status endpoint.

The `/api/status` response includes the worker's derived dispatch state. It
does not add a second persisted job status. The lifespan-owned worker drains
eligible durable work, wakes on admission, and rescans at five-second intervals
when no compatible job is available. Shutdown stops new claims and requests
cancellation of the exact active attempt. Its 30-second window bounds how long
shutdown waits for settlement; it does not prove a native process has stopped.
If settlement remains unresolved, the app reports that state and later
dispatch requires successful recovery.

Before a web claim, the worker checks the saved adapter identity and
configuration, privacy evidence, containment contract, output directory,
admission profile and workload demand, request digest, and resolved inputs. A
valid request for a different web selection stays queued and is skipped. Missing
or contradictory evidence requires reconciliation and stops the queue. Read-only
dispatch inspection uses the same checks. Headless claims keep their exact
selection filters and defaults.

Character analysis is optional. Enable it by adding all five options below to
the `web` command; omit all five to leave it disabled:

```text
--character-analysis-runtime-config /etc/media-generation/character-analysis-runtime.json
--character-analysis-runtime-qualification /etc/media-generation/character-analysis-qualification.json
--character-analysis-candidate /etc/media-generation/character-analysis-candidate.json
--character-analysis-trusted-evidence /etc/media-generation/character-analysis-trusted-evidence.json
--character-analysis-workload-demands /etc/media-generation/character-analysis-workload-demands.json
```

The runtime and workload demand must select VISION. The response-stream record
in the qualification file must identify `character-analysis/v1` and its
matching schema digest. The candidate and trusted-evidence files use the
existing inference checks. Keep these inputs owner-controlled and preserve the
existing model configuration and memory demand.

Scene planning has its own optional TEXT bindings. Add all five options below
to enable the authenticated planning endpoint; omit all five to leave planning
disabled:

```text
--scene-planning-runtime-config /etc/media-generation/scene-planning-runtime.json
--scene-planning-runtime-qualification /etc/media-generation/scene-planning-qualification.json
--scene-planning-candidate /etc/media-generation/scene-planning-candidate.json
--scene-planning-trusted-evidence /etc/media-generation/scene-planning-trusted-evidence.json
--scene-planning-workload-demands /etc/media-generation/scene-planning-workload-demands.json
```

The runtime and workload demand must select TEXT. The SQLite database passed
to `--db` must contain the completed calibration record for this exact
`scene-planning/v1` binding. The runtime and evidence files alone do not qualify
a fresh application database. Before admission, the inference service restores
the matching record and checks its contract identity. A default TEXT receipt
or a VISION receipt does not qualify. When character analysis is enabled too,
the web process uses the TEXT and VISION bindings in one inference service.

Planning starts only after an authenticated creator request. Accepting a
proposal saves a SceneRevision; it does not start image generation.

## 2. Put an HTTPS proxy in front for LAN access

The app listens on loopback. Run the owner-managed reverse proxy on the same
host so it can terminate HTTPS and forward requests to the app. Configure the
proxy to preserve the public `Host` header and send `X-Forwarded-Proto: https`
and `X-Forwarded-For`. Give the app the exact public origin and the IP address
or restricted CIDR from which the proxy connects:

```sh
media-generation web \
  --db /var/lib/media-generation/studio/application.sqlite3 \
  --media-dir /var/lib/media-generation/studio/media \
  --staging-dir /var/lib/media-generation/studio/staging \
  --protected-qualification-db /absolute/path/to/qualified.sqlite3 \
  --protected-qualification-media-dir /absolute/path/to/qualified/media \
  --protected-qualification-evidence-dir /absolute/path/to/qualification/evidence \
  --engine-backend stable-diffusion-cpp \
  --engine-candidate /Users/daniel/.local/share/media-generation/candidates/qwen-image-edit-2511-bf16-metal/evidence/candidate.json \
  --engine-trusted-evidence /absolute/path/to/host-owned-candidate-evidence.json \
  --inventory-report /absolute/path/to/current-mac-inventory.json \
  --admission-policy /absolute/path/to/issue-61-admission-policy.json \
  --workload-demand /absolute/path/to/issue-61-workload-demand.json \
  --host 127.0.0.1 \
  --port 8000 \
  --public-origin https://studio.example.net \
  --trusted-proxy-ip 127.0.0.1
```

Replace the example origin and proxy address with the values for the owner’s
proxy. Repeat `--trusted-proxy-ip` for additional proxy addresses. The app
rejects wildcard binds, wildcard proxy trust, untrusted forwarded headers,
unexpected hosts, and requests whose scheme does not match the configured
origin. Forwarded headers from other addresses are not trusted. The proxy must
be the only LAN path to the loopback app.

Local HTTP mode is limited to a loopback origin for use on the same machine. A
VPN can add network protection, but it does not provide HTTPS. Do not expose the
HTTP listener to a LAN client. For LAN use, configure and verify HTTPS at the
owner-managed proxy.

## 3. Browser security and API behavior

The browser login uses a revocable 12-hour session cookie. The cookie is
HttpOnly, SameSite Strict, and marked Secure when the external origin uses
HTTPS. SQLite stores a digest of the session token. Mutating requests require a
session-bound CSRF token and the exact configured origin. The app also checks
the `Host` header on every request. Forwarded headers are trusted only from the
configured proxy addresses.

The API is under `/api`. The authenticated OpenAPI document is available at
`/api/openapi.json`; the app does not serve an external documentation UI. Media
responses contain bytes read and verified from one pinned file descriptor.
Project references do not expose filesystem paths. Unknown API and media paths
return errors instead of the frontend page.

### Scene revisions and generation previews

`POST /api/projects/{project_id}/scenes` and
`POST /api/projects/{project_id}/scenes/{scene_id}/revisions` accept
`parent_scene_id` and the structured fields `activity`, `location`, `camera`,
`lighting`, and `mood`. Each field has a matching `*_state` value of `inherit`,
`replace`, or `clear`. `inherit` resolves the nearest ancestor value,
`replace` uses the value saved on the revision, and `clear` stops inheritance
with no value. If a state is omitted, a null field defaults to `inherit` and a
field with a value defaults to `replace`. Parent Scene IDs belong to the same
Project. Setting `parent_scene_id` to null makes the revision a root. The
mutation validates the proposed current hierarchy before commit, with cycle
detection based on stable Scene IDs.

Scene list and detail responses, individual revision reads, and scene save
receipts include `compiled_prompt` and `preview_digest`. The digest is
calculated from the selected revision's resolved fields and ancestry
provenance, including the current heads of ancestor Scenes. A parent or
ancestor revision change can make a prior preview stale. Preview and new
generation admission validate the selected revision's actual ancestry,
including historical revisions submitted after the hierarchy changes.

Every new web generation request must include the preview's `preview_digest`.
The server rejects a missing or malformed digest before admission and rejects a
digest that no longer matches the resolved ancestry. The server stores the
resolved fields, selected SceneRevision and CharacterRevision binding, ancestry
revision identities and digests, and each field's source in the accepted
request's immutable effective snapshot. Generation receipts and provenance
expose that accepted preview digest and effective snapshot. Replays use the
stored snapshot without resolving current ancestry.

An ancestor edit can make a child's resolved fields invalid under the D01 lock
rules, or a selected historical revision can have invalid ancestry. In either
case, preview and new generation admission fail for that intent. A successful
scene mutation receipt still records the committed revision, and saved scene
revisions remain available through the list, detail, and revision APIs. The
editor can save a correcting revision and preview it for a later generation.

An optional `prompt_override` is preserved exactly and replaces the compiled
prompt for that request. Structured lock checks apply to effective Scene
fields; arbitrary prompt text is not parsed. See
[`ADR 0009`](../adr/0009-character-profiles-and-revisions.md) for the D01 lock
contract.

Scene generation POSTs return HTTP 202 once the request and its exact prompt,
revision, and ordered reference bindings are durably admitted. That receipt
does not mean inference succeeded. The browser polls the authenticated
`/api/projects/${project_id}/generation-operations/${operation_key}` endpoint
while the request remains dispatchable. It stops polling for blocked, ambiguous,
or attention-required outcomes and retains the operation key, request ID, job
ID, and request digest in its local recovery marker. A separate session-scoped
record preserves the original submission body, including its preview digest
and authored inputs. After an ambiguous response, the browser checks the
operation receipt or replays that exact submission with the same operation key;
it does not refresh the preview and submit changed intent. The owner can check
the receipt again after correcting the runtime or reconciling the execution.
Polling also pauses when the session
expires or a different Project or Scene is selected; it resumes after sign-in
or return to the matching Scene. Only a verified terminal artifact is available
from the authenticated image endpoint, which uses private no-store caching.

The Scene view shows the selected adapter's configuration hash, supported
workload limits, and applicable prompt handling. Authenticated operation
receipts expose an allowlisted execution provenance projection: the compiled
and effective prompts, per-attempt model-facing prompt and transformation,
resolved generation settings, ordered input identities and digests, output
identity and integrity status, and safe Metal diagnostic summaries. Raw process
streams, launch arguments, environment values, and local paths are not included.
Prompt text is available only in the authenticated project operation response.

Reference images are limited to 32 MiB. The browser rejects larger files before
calculating their upload digest, and the server enforces the same byte limit.
The server returns a retryable overload response when both transfer slots are
occupied. It relies on Starlette's multipart parser to close temporary files
after rejected or interrupted uploads.

## 4. Creator development and synthetic browser validation

Use a disposable checkout that is separate from any checkout serving Studio.
`make frontend-check` builds the frontend first, replacing that checkout's
`src/media_generation/web_static` directory, then runs the existing installed-
wheel Playwright workflow. The runner puts the wheel, installed package,
database, media, staging, and protected qualification fixtures under a
temporary test directory. It starts the synthetic server on an ephemeral
loopback port and removes the temporary directory after the run.

The test server uses `DeterministicCpuAdapter` and synthetic fixture data. It
does not use a configured model or live Studio database, media, or qualification
paths. The examples in sections 1–3 configure a manually operated app and do
not belong in this validation workflow.

From the disposable checkout, use Node 26 and the project Python environment:

```sh
make setup PYTHON=python3
make install PYTHON=./.venv/bin/python
make frontend-install
(cd frontend && npx playwright install chromium)
make frontend-check PYTHON=./.venv/bin/python
```

The runner verifies that the application and static assets resolve from the
temporary installed wheel. Playwright exercises the app with synthetic data.
These checks cover the local code path; they do not validate a deployment,
reverse proxy, certificate, or LAN device.
