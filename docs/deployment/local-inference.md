# Deploy local inference

Install a reviewed application release and its pinned dependencies in a
versioned environment. Run the worker under an account that can read the
selected runtime and model files and access the intended GPU. Keep its SQLite
database and private staging directory on local, access-controlled storage.
The T05 privacy check verifies the application's effective runtime settings;
the worker account still has the operating system permissions granted to it.

Schema 13 has no migration from earlier releases. Keep each database,
artifact directory, and unresolved attempt record with the release that wrote
it. Restore those pieces together during rollback. Do not start an older worker
against a database written by a newer release. The older worker may reject a
queued request's private planning marker and leave that request unsettled.
Preserve queued work and restore the matching release and its state together;
do not strip marker fields or discard queue records during rollback. The owner
must separately authorize retiring an earlier installation or archiving its
state.

## Image generation

Use the reviewed SD-C++ candidate and its trusted evidence for image
generation. Preserve the configured ROCm library paths and GNU OpenMP
resolution when the installed runtime requires them.

Stop admission and dispatch before switching releases. Check for surviving
inference processes before allowing the new database to accept work. A
quarantined resource requires operator attention. Recovery can use durable
launch and termination evidence; a stale PID or expired lease does not prove
that a process group has ended.

T13 completed all three real-engine acceptance scenarios on the reviewed
release. A verified generation and resource release. B verified cancellation
after engine start, release after confirmed termination, and no publication. C
intentionally stopped the owner-identified worker after engine start; because
termination proof was not durable, recovery abandoned publication, required
attention, quarantined the resource, and blocked the next dispatch. An earlier
SIGABRT attempt remains unexplained and did not count as C. Keep the quarantine
until the owner separately authorizes its disposition. See the
[T13 completion record](https://github.com/danielbyon/media-generation/issues/14).

For a release that changes image generation, pause unrelated inference during
acceptance. Verify the installed release and candidate, then complete one real
generation and check its artifact and resource release. Cancel a different job
after engine start and confirm that cancellation settles without publication.
In a third run, stop only the owner-identified worker after engine start and
use `recover`. Confirm that stale publication is fenced and uncertain process
termination keeps the resource quarantined. Record job and attempt IDs,
publication outcomes, and resource states.

## Text and vision inference

The selected Mac text profile uses the F16
`SmolVLM2-2.2B-Instruct-f16.gguf` checkpoint and the F16
`mmproj-SmolVLM2-2.2B-Instruct-f16.gguf` projector from ggml-org repository
revision [`1bc3c9f74ceafd4c8d4411cc9cf188bba3798f91`](https://huggingface.co/ggml-org/SmolVLM2-2.2B-Instruct-GGUF/tree/1bc3c9f74ceafd4c8d4411cc9cf188bba3798f91).
The checkpoint is 3,627,118,624 bytes with SHA-256
`130fa481047c0e680e6e6d6a13a67210b747f16b722084fdac8f23f5e9fe6122`. The
projector is 872,303,680 bytes with SHA-256
`db9a3a1648cab1ebc3af4a2b0c8145dd8faebf6f7dd7b16e7dc1842229f14ac4`. The
conversion history for the published GGUF files is not established here. Use
these files as published and do not convert them during setup.

The selected Mac vision profile uses the F16 `Qwen2.5-VL-7B-Instruct-f16.gguf`
checkpoint and `mmproj-Qwen2.5-VL-7B-Instruct-f16.gguf` projector from ggml-org
repository revision
[`508edd0afaa66bb9e9f40587acc2184f02daf1f6`](https://huggingface.co/ggml-org/Qwen2.5-VL-7B-Instruct-GGUF/tree/508edd0afaa66bb9e9f40587acc2184f02daf1f6).
The checkpoint is 15,237,851,680 bytes with SHA-256
`7b32d3b89735797b7e0e79a241b77da918cdedec6135f7c3d4ec6383a044211b`; the
projector is 1,354,162,912 bytes with SHA-256
`c24a7f5fcfc68286f0a217023b6738e73bea4f11787a43e8238d4bb1b8604cde`.

Keep the selected Mac profiles separate. Text uses SmolVLM2 at 4,096 context
tokens, 512 output tokens, and a 16 GiB demand. Qwen vision uses 8,192 context
tokens, 512 output tokens, image-token bounds of 1,024–4,096, the existing
8,388,608-pixel input limit, and a 64 GiB demand. Both use the 8 GiB shared
unified-memory reserve and a maximum 300-second request deadline. These
qualifications apply to Mac hardware. Linux keeps its existing non-Qwen
configuration and remains unqualified for physical execution.

V1 keeps the existing patched `llama-mtmd-cli` adapter on Mac and Linux. The
adapter uses the pinned llama.cpp source revision
[`1a03cf47f67be591699d1f0f7ca28e1ed6eb8c7e`](https://github.com/ggml-org/llama.cpp/tree/1a03cf47f67be591699d1f0f7ca28e1ed6eb8c7e)
with the existing single-turn patch, SHA-256
`4be84c1914029055c9a029b8c31dc6e6b3d769339e3ce6d813647413f5aedb77`. The
upstream project labels this CLI as a testing and development tool. V1 accepts
that maintenance constraint and keeps the same executable contract on both
platforms. Qualify the exact built binary against the deployed response and
privacy contracts before physical dispatch.

Scene planning uses a separate TEXT-only runner built from the same pinned
upstream commit. Its source version is
`1a03cf47f67be591699d1f0f7ca28e1ed6eb8c7e+scene-planning-native-runner-v4`.
The build applies no patch to llama.cpp; the patch field is the SHA-256 of an
empty patch, `e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855`.
The prospective Mac binary is pinned to
`109a2b2eb430fc86f414741c5897eb025efd952ac835d06694353151285bd866`.

The first-party runner uses llama.cpp's single-turn chat-template and tokenizer
APIs. It disables the upstream warmup decode before model initialization, then
checks that the exact scene-planning grammar sampler initializes before prompt
evaluation. It decodes the rendered prompt in batches no larger than the
context's batch limit and requests logits only for the last prompt token. The
runner sets the MTMD profile's `0.2` sampling temperature. It writes generated
response bytes to stdout without rewriting them and sends diagnostics to
stderr. A vocabulary-only CTest checks that the runner preserves a non-EOG
control token's spelling, matching llama.cpp's text output. The application
checks that the response is complete and valid under
the schema, including rules the upstream grammar converter does not enforce,
and controls the existing bounded repair.
Only `TEXT` requests using `scene-planning/v1` use this executable. Their argv
includes `--single-turn` and `--no-escape` and omits projector arguments.
Ordinary TEXT and VISION keep the existing patched MTMD executable, pins, and
argument vectors. The registered adapter version in `engine.version` also
stays unchanged. Calibration and dispatch require a receipt that matches this
planning runner identity; receipts for the earlier runner do not match.

The earlier planning profile named patch SHA-256
`9d6361f57398cad1dbe6473d083f6aca1d7b0a775e380bcf1ea1c598e7b0c54a` and binary
SHA-256 `b0c8292461cf4d39d2cd610a45ce10ca80a99f63c74f4238d76f6a5a1ac7fcd6`.
That patch is not in the tracked patch directory, and this build does not claim
to reproduce it. Keep its failed qualification records as history. The new
identity is separate and requires its own build and qualification evidence.

The runner CTests use the repository's synthetic vocabulary-only GGUF. They
check the startup profile, successful and rejected grammar initialization,
rendered prompt and token parity, prompt-batch boundaries, and bounded
output-stream behavior
without loading model weights or generating a response. These checks do not
qualify model execution or the authenticated planning workflow. Keep planning
disabled until the new identity has a candidate-bound calibration and the
separately authorized ordinary and physical workflow evidence.

The adapter configuration keeps the version registered for privacy checks
in `engine.version`, which ends in `+single-turn-v1` for all three workloads.
For the qualified runner version, read `qualification_receipt.source_version`
in the attempt's validation record. Its suffix is
`+scene-planning-native-runner-v4` for scene planning and `+single-turn-v1` for
ordinary TEXT and VISION.

The legacy patch remains at `patches/llama.cpp/mtmd-single-turn.patch`. The
planning runner source and build recipe live in
`native/llama-scene-planning-runner/`. Before enabling planning, verify the
runner, vocabulary helper, model and projector against their recorded digests
and retain trusted build records. Leave planning disabled if an artifact or
its provenance is missing or mismatched.

Standard `llama-cli` is not part of this adapter. Its console output has not
been shown to meet the one-document stdout contract. Selecting it would require
a parser tied to upstream transcript formatting. If calibration shows that the
pinned MTMD build cannot meet the current contract, stop and report the specific
incompatibility for an owner decision.

The Mac invocation adds `--n-gpu-layers all`, the configured Metal device, and
`--mmproj-offload`. The device name comes from `llama-mtmd-cli --list-devices`;
the prepared host reports `MTL0`. The worker passes `--offline` and the
configured `--ctx-size`, capped at 4,096 tokens for non-Qwen runtimes and
8,192 for Qwen vision. Output is capped at 512 tokens; lower limits are
available to generic runtime profiles. Scene planning requires exactly 4,096
context tokens and 512 output tokens. Qwen vision image-token bounds range from
1,024 to 4,096. Planning prompt trimming runs before `enqueue` with its own
300-second bound. `enqueue` then sets the durable absolute deadline, of at
most 300 seconds, before token counting and admission preparation. It stores
that same timestamp with the request. Enqueue preparation and queued execution
share the same deadline. Token counting and admission checks reduce the time
left for the worker, so a job may enter the queue with less than 300 seconds
remaining. Prompt trimming happens before the durable deadline starts and does
not extend it.
Vision accepts images up to 8,388,608 pixels. Image generation keeps
its 16,777,216-pixel limit. Captured stdout is capped at 1 MiB and stderr at
64 KiB. The response contract remains one JSON document on stdout, with
diagnostics on stderr.

The text profile invokes `--ctx-size 4096`. Qwen vision invokes
`--ctx-size 8192 --image-min-tokens 1024 --image-max-tokens 4096`. Both
profiles retain the 512-token output cap; Qwen image-token arguments apply to
vision requests.

### Character analysis response contract

Character analysis uses the VISION execution path with its own versioned
response contract, `character-analysis/v1`. The contract returns structured
trait suggestions, visible observations tied to their references, and explicit
uncertainty. It is separate from the default VISION response contract. Existing
TEXT and VISION requests retain their schemas and qualification identities.
The application preserves each reference's provenance and leaves conflicting
values for the creator to resolve before saving a new CharacterRevision.

The current character-analysis prompt template is
`character-analysis-prompt/v2`. Qualification binds the full
`character-analysis/v1` response-contract identity, including its schema digest,
template version, validator, and validator package version. Restoration requires
an exact identity match. A qualification with no contract identity continues
to apply only to the existing TEXT or default VISION contract.

### Scene planning response contract

Scene planning uses the TEXT execution path with its own versioned response
contract, `scene-planning/v1`. Its identity is qualified and restored through the
existing inference lifecycle. The default TEXT, default VISION, and
`character-analysis/v1` contract identities remain unchanged.

Calibration authorization, durable enqueue, request validation, execution,
captured-response validation, qualification evidence, receipt restoration,
admission, and dispatch use the existing services. A planning response cannot
dispatch image generation. Accepted proposals are stored as ordinary
`Scene` and `SceneRevision` records. Theme labels remain proposal display
metadata; the existing scene fields and prompt compiler determine generation
intent. The compiled prompt and exact generation-level prompt override continue
to use the existing scene workflow.

Refinements carry the source operation key and selected proposal index. The
server checks that identity and the allowed scene-field set before enqueue.
Fields omitted from a refinement keep their current values. A `null` value
clears a field. When both the creator and planner changed the same field, the
creator's edit is kept.

### Scene-planning context counter

The runtime configuration names the native counter with
`token_counter_executable_path`. Relative paths resolve from the runtime
configuration file, and the resolved file must be executable. The
scene-planning configuration identity records the counter path and SHA-256, the
pinned llama.cpp source commit, the model SHA-256, and the
`nul-delimited-rendered-prompts/v1` input protocol. The counter identity is
scoped to scene-planning requests, so the default TEXT configuration identity
stays unchanged.

The runtime configuration pins the counter's SHA-256 when it is created. Each
count checks that the executable still matches the pinned digest before launch.
Before replacing the helper, stop admitting new planning requests and let
the worker finish queued requests and pending repairs. A digest mismatch
can permanently fail an accepted request. After replacing the helper, create
a new configuration and qualify its digest.

Build the counter from a clean llama.cpp checkout at
[`1a03cf47f67be591699d1f0f7ca28e1ed6eb8c7e`](https://github.com/ggml-org/llama.cpp/tree/1a03cf47f67be591699d1f0f7ca28e1ed6eb8c7e).
It reads rendered prompt bytes from stdin and receives the model path as its
only argument. It loads vocabulary data without model weights or generation.
The counter and `llama-mtmd-cli --no-escape` use the same model-selected chat
template, `common_chat_format_single` formatter, special-token parsing, and BOS
and EOS rules. Prompt content stays out of process arguments and counter
diagnostics; the helper does not call an external tokenizer service.

The native CTest exercises the fixture's chat formatting, special-token parsing,
and BOS and EOS counting with a vocabulary-only GGUF. It generates no model
response. Physical qualification binds the counter to the selected
production runtime and verifies the authenticated planning workflow.

The prospective Mac helper was rebuilt statically with `GGML_METAL=OFF` and
`GGML_NATIVE=ON`. Its SHA-256 is
`40ac91722c2a1cba281477d91f5e1608c8b70965585af64f0b484ae8142b1998`. Runtime
configuration records the helper path and digest separately from the
registered adapter version. The helper CTests pass with the same synthetic
vocabulary fixture; they do not load model weights or establish a planning
qualification.

Each request budgets the complete rendered invocation against the 4,096-token
context and 512-token output allowance. That includes runtime wrappers, JSON
escaping, pinned character context, conversation turns, the active proposal,
creator edits, repair instructions, prior malformed responses, and output
allowance. Trimming removes the oldest complete turn pairs first and keeps the
pinned revision, original brief, active proposal, edits, and latest turn. The
UTF-8 byte limit is checked before rendering each candidate. If protected
content cannot fit, the API returns recoverable overflow.

Scene-planning requests require exactly 4,096 context tokens and 512 output
tokens. The Qwen vision profile's 8,192-token context is not accepted for
planning. The native counter must return a positive integer for every rendered
prompt. A missing, malformed, or zero count blocks initial enqueue or fails
the durable request before dispatch.

Initial overflow prevents enqueue. A repair request receives its own budget
check; repair overflow ends the durable job with a truthful failure so the
existing resource reconciliation can run. The browser keeps conversation and
proposal state in project-scoped `sessionStorage`; the server persists
inference operations and accepted scenes through existing durable records.
Closing a tab does not preserve the conversation.

When a planning operation ends without a response, its creator instruction
remains visible for reference. The server checks the turn sequence for every
new request. When you refine a proposal, it also checks assistant responses
from the selected proposal onward against their saved operations. A new plan
without an active proposal skips that lookup.

If the character head advances, the proposal stays pinned to its original
CharacterRevision and the creator's edits remain available. Select the
current revision and request a new plan before accepting it.

A physical planning qualification must restore evidence for this exact response
contract and counter identity before ordinary planning dispatch. Record latency
and resource observations; the campaign has no performance pass threshold.

Mac admission uses one physical unified-memory pool. T02 records installed
memory as `system_ram` and marks Metal's `unified_memory` pool as a shared
alias. The profile applies one 8 GiB configurable reserve, and each workload
records its demand once under `system_ram`. Keep the 8 GiB reserve, with an
approved 16 GiB demand for text and 64 GiB for Qwen vision. The text demand
covers its checkpoint and projector, context and output buffers, and runtime
working memory. The Qwen vision demand covers its larger checkpoint and
projector, 8,192-token context, and image-processing working memory at the
image limit. These are the approved admission demands; record measured peaks
separately. Record unified-memory demand once under `system_ram`. Keep the 8 GiB
reserve and do not lower either demand from a sampled peak alone.

Before launch, `hw.memsize` must match the selected unified-memory pool total.
Metal preflight reads three pressure samples, five seconds apart, and measures
normal idle paging before launch. During an attempt, the existing five-second
sampler reads the Darwin pressure level, free swap bytes, and cumulative swap-in
and swap-out page counts. It stops on critical pressure, paging while swap is
exhausted, two warning samples with paging above the idle baseline, two missing
samples, or a sample that has gone stale. It does not promise a continuous
memory reservation or enforce an exact available-memory threshold.

Calibration also reads the child's lifetime maximum physical footprint through
`proc_pid_rusage` with `RUSAGE_INFO_V4`. The supervisor samples the live child
and takes a final sample after `waitid(..., WNOWAIT)` observes exit and before
`Popen.poll()` reaps it. The final high-water value covers short requests that
finish between five-second pressure samples. If the exit sample fails, the
measurement is unavailable. Metal buffer diagnostics provide a second runtime
observation; because it overlaps process footprint, use the larger value
instead of adding the two. Process footprint does not bound memory owned by the
driver or the rest of the system. Keep the demand floors and reserve during
qualification. [Apple documents the `rusage_info_v4` footprint fields](https://developer.apple.com/documentation/kernel/rusage_info_v4).

Do not dispatch a real request until the binary, model and projector hashes,
Metal device, hardware compatibility, resource demand, and response stream
have passed the qualification campaign. The software build and device listing
do not establish physical inference compatibility.

The worker checks the candidate against independently trusted T07 evidence.
Its T05 profile must match the effective llama.cpp settings. Admission requires
a ready `local_host` capacity profile and a separate T06 demand for each
request kind. The Mac profile tracks APEX qualification separately as
`unverified`. The demand must declare a known context matching the runtime
configuration. Context is capped at 4,096 tokens for non-Qwen runtimes and
8,192 for Qwen vision; Qwen image-token bounds must remain within 1,024–4,096.
Resource qualification must bind that context, the configured output limit,
and the request kind's image limit. The runtime hardware fingerprint and measured
memory demand must match those records. These checks record evidence; they do
not impose operating-system network isolation.

Write each request to a JSON file so prompt text does not appear in the
command line. Vision requests also name a local image path; a relative image
path is resolved from the request file's directory. Enqueue requests before
starting the qualified worker. `--runtime-config` selects the text runtime;
`--vision-runtime-config` selects the Qwen vision runtime. Text calibration
uses `--candidate` and `--trusted-evidence`; Qwen vision calibration uses
`--vision-candidate` and `--vision-trusted-evidence`. Use the same per-kind
files when enqueue or worker must restore calibration evidence. Each runtime
configuration names its executable, model and projector components, token
limit, and hardware fingerprint. Paths in it are relative to that file. The
effective invocation record includes context and image bounds. Qualification
and workload-demand files each contain separate text and vision entries.

Each qualification record points to private JSON receipts. The CLI hashes the
receipt bytes, checks their schemas, and matches the runtime, model, projector,
hardware, workload kind, output stream, and execution bounds before it treats
that workload as qualified. The native-run receipt also points to the retained
response file, whose bytes are checked against the recorded digest. Missing,
synthetic, or mismatched receipts leave the workload unqualified.

Pass the same absolute `--output-dir` to `enqueue` and `worker`. The queued
request is bound to that directory, which the worker uses for private execution
staging. The enqueue directory must be absolute because the worker may start
from a different current directory.

When receipt restoration is needed, pass the matching candidate and trusted
evidence pair used for calibration. Text uses `--candidate` and
`--trusted-evidence`; Qwen vision uses `--vision-candidate` and
`--vision-trusted-evidence` together with `--vision-runtime-config`. A fully
qualified runtime record can be enqueued without candidate inputs. Incomplete
or mismatched pairs leave the request blocked.

```sh
media-generation inference enqueue \
  --db /var/lib/media-generation/jobs.sqlite3 \
  --output-dir /var/lib/media-generation/private-stage \
  --idempotency-key request-001 \
  --request-file /var/lib/media-generation/requests/request-001.json \
  --runtime-config /etc/media-generation/smolvlm2-runtime.json \
  --vision-runtime-config /etc/media-generation/qwen-vision-runtime.json \
  --runtime-qualification /etc/media-generation/llama-qualification.json \
  --candidate /etc/media-generation/smolvlm2-candidate.json \
  --trusted-evidence /etc/media-generation/trusted-evidence.json \
  --vision-candidate /etc/media-generation/qwen-vision-candidate.json \
  --vision-trusted-evidence /etc/media-generation/trusted-evidence.json \
  --inventory-report /var/lib/media-generation/host-inventory.json \
  --admission-policy /etc/media-generation/admission-policy.json \
  --workload-demands /etc/media-generation/inference-demands.json

media-generation inference worker \
  --db /var/lib/media-generation/jobs.sqlite3 \
  --output-dir /var/lib/media-generation/private-stage \
  --runtime-config /etc/media-generation/smolvlm2-runtime.json \
  --vision-runtime-config /etc/media-generation/qwen-vision-runtime.json \
  --runtime-qualification /etc/media-generation/llama-qualification.json \
  --candidate /etc/media-generation/smolvlm2-candidate.json \
  --trusted-evidence /etc/media-generation/trusted-evidence.json \
  --vision-candidate /etc/media-generation/qwen-vision-candidate.json \
  --vision-trusted-evidence /etc/media-generation/trusted-evidence.json \
  --inventory-report /var/lib/media-generation/host-inventory.json \
  --admission-policy /etc/media-generation/admission-policy.json \
  --workload-demands /etc/media-generation/inference-demands.json
```

The qualification and workload-demand files have separate `text` and `vision`
entries. Queue records retain the original deadline across a repair attempt.
Only an invalid response eligible under the response contract can use the
single repair attempt. If that response is still invalid, the attempt is
recorded as `repair_exhausted`; no third invocation is launched. A process
crash does not grant another invocation. A failed planning turn cannot be
requeued manually. Reconcile an uncertain outcome before submitting a new
creator turn.

Before disabling the last inference binding, check for interrupted attempts
that still own the shared resource. Reconcile them while inference recovery
is available. Otherwise the web worker blocks image dispatch until an
operator reconciles the resource and restarts the worker.

Use `inference cancel` to fence a request and `inference recover` to reconcile
an interrupted worker. Inspect `inference provenance` for redacted request,
attempt, qualification, and termination evidence. Raw prompts, image paths,
and response text do not belong in public provenance.

### Mac calibration

Calibration runs real model inference. The owner must authorize the physical
qualification campaign before using the confirmation command. Prepare one
text request file and one vision request file with the approved workloads.
The challenge validates the request and prints a confirmation phrase with
hashes for the candidate, effective configuration and workload. The phrase
also binds the submission's idempotency key. The challenge does not queue a job
or start the runtime, and its output omits prompt text and local image paths.

Run the challenge for text with the same runtime and admission files used by
the worker:

```sh
media-generation inference calibrate \
  --db /var/lib/media-generation/jobs.sqlite3 \
  --output-dir /var/lib/media-generation/private-stage \
  --idempotency-key text-calibration-v1 \
  --request-file /var/lib/media-generation/requests/text-calibration.json \
  --runtime-config /etc/media-generation/smolvlm2-runtime.json \
  --vision-runtime-config /etc/media-generation/qwen-vision-runtime.json \
  --runtime-qualification /etc/media-generation/llama-qualification.json \
  --candidate /etc/media-generation/smolvlm2-candidate.json \
  --trusted-evidence /etc/media-generation/trusted-evidence.json \
  --vision-candidate /etc/media-generation/qwen-vision-candidate.json \
  --vision-trusted-evidence /etc/media-generation/trusted-evidence.json \
  --inventory-report /var/lib/media-generation/host-inventory.json \
  --admission-policy /etc/media-generation/admission-policy.json \
  --workload-demands /etc/media-generation/inference-demands.json
```

Review the returned hashes and copy `confirmation` into the same command as
`--confirm '<confirmation value>'`. That command queues and runs one calibration
attempt. The example request is text; a Qwen vision calibration uses a vision
request file, which selects `--vision-runtime-config` and the vision candidate
pair. Replaying the same submission with its original idempotency key reuses
its record; a different request under that key is rejected. A separate
calibration needs a new key and its own challenge. A canceled, failed or refused
calibration remains in the database and does not block a later confirmed
request. The ordinary worker skips calibration jobs.

The newest calibration request matching the runtime qualification identity
controls restoration. A newer pending, canceled, failed, refused or corrupt
request prevents fallback to an older successful receipt. A later successful
calibration can restore qualification, and previous requests and outcomes stay
available as history. Calibration stdout is discarded, no result is published,
and only sanitized qualification evidence is stored. Prelaunch pressure
refusals retain their reason code, `resource_pressure` or
`pressure_unavailable`. An unsuccessful calibration does not qualify ordinary
requests.

For vision, the calibration image must contain exactly 8,388,608 pixels (for
example, 4096 by 2048). Calibration evidence records the measured pixel count,
so a smaller image cannot qualify the configured vision limit.

After a successful calibration, the worker restores matching dynamic response,
hardware and resource evidence from the existing request and attempt records.
The evidence must still match the current candidate, runtime configuration,
workload demand and admission profile. The physical qualification record must
include binary and patch hashes, model and projector hashes, host and selected
Metal device, admission inputs, calibration evidence, ordinary success evidence,
and stop or recovery outcomes.
