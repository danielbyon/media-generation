# Resource admission and capacity profiles

## 1. Purpose and authority

Resource admission prevents image, text, vision, scoring, and model-loading
workloads from being dispatched when their declared memory needs cannot fit a
conservative description of the host. Admission is persisted in the same SQLite
database as durable execution.

The singleton `execution_resource` row remains the only heavyweight execution
authority. An admission row explains why a job may claim that resource, but it
does not create a second scheduler.

The capacity decision is captured when a job is queued. A worker reads the
pinned decision from SQLite, so restarting a worker cannot silently substitute
new host inventory or different workload demand.

There are two current admission modes:

1. Heavyweight work must supply complete capacity evidence and receive a
   `queued` decision.
2. The exact bundled `DeterministicCpuAdapter` may receive `not_required` when
   no capacity documents are supplied. This exemption is selected by the
   service after an exact concrete-type check; callers cannot request it.

An adapter subclass, an arbitrary adapter configured to behave like the CPU
adapter, and a command-line flag cannot inherit the exemption. Omitting
capacity documents for any other adapter records a blocked decision that is not
claimable.

## 2. Operator inputs

Capacity admission uses three strict version-1 JSON documents:

1. A T02 inventory report, normally the `inventory.json` written by
   `media-generation inventory`.
2. An admission policy containing explicit byte headroom for every observed
   allocatable pool.
3. A workload demand describing the memory, context, offload, and residency
   requirements of the queued work.

The policy shape is:

```json
{
  "schema": "media-generation.admission-policy",
  "schema_version": 1,
  "pool_headroom_bytes": {
    "system_ram": 8589934592,
    "nvidia:0:vram": 4294967296
  }
}
```

Headroom is reserved from the observed total of each named pool. The policy
must name every usable pool. A missing pool, an extra pool name, a missing
headroom value, an unsupported topology, or malformed inventory evidence
produces a blocked profile rather than an inferred limit.

An image workload example is:

```json
{
  "schema": "media-generation.workload-demand",
  "schema_version": 1,
  "kind": "image",
  "memory": {
    "status": "known",
    "system_ram_bytes": 21474836480,
    "accelerator_memory_bytes": 21474836480,
    "accelerator_pool_id": "nvidia:0:vram"
  },
  "context": {"status": "known", "tokens": 4096},
  "offload": {"status": "known", "mode": "none"},
  "residency": {"status": "known", "mode": "transient"}
}
```

`kind` may be `image`, `text`, `vision`, `scoring`, or `model_loading`.

Each demand dimension may explicitly report `unknown` and a reason. Unknown
memory, context, offload, or residency prevents dispatch. `not_applicable` is
accepted only where the dimension genuinely does not exist; it is not a
substitute for missing evidence.

For `unified_shared` inventory, omit `accelerator_pool_id`: accelerator demand
is charged to `system_ram`. A named accelerator pool is rejected because a
shared aperture does not establish a second allocatable pool.

The Apple Metal image lane accepts one 512 × 512 conditioning image and
512 × 512 output through either reference generation or source editing.
Its pinned recipe and application checks bound conditioning and fix the
precision, placement, and transient residency. Supply the total unified
memory demand in `system_ram_bytes`, zero in `accelerator_memory_bytes`,
and an image context bound of 2,048 tokens. The engine and recipe declare
`conditioning_token_bound=2048` so independent compatibility evidence can
bind the claim. Verify it for the chosen build and template before signing
off on the candidate. The engine CLI exposes no context size for this path.

Start with an 8 GiB adjustable policy reserve and a provisional 112 GiB
demand. Reassess demand using the exact build's loader behavior and completed
workload observations. Process footprint and Metal allocations can cover the
same pages. Keep those measurements separate. The resource lock protects
one database, so schedule physical qualification while every other inference
worker on the workstation is idle.

Before launch, warning pressure prompts a bounded paging check. Critical
pressure, unavailable readings, or harmful paging prevent launch. During
inference, the supervisor reads the sampler's latest stop decision without
waiting on a system command. Existing swap occupancy alone does not block
execution.

## 3. Conservative memory accounting

A profile consumes the validated T02 report's
`host.memory.topology.allocatable_pools` and `sharing_relationships`. The
topology's `reported_total_bytes` is descriptive evidence and is never treated
as a separate allocatable pool. The report's stability fingerprint is recomputed
from host, runtime, and Python content before a profile is derived.

1. In unified-memory topology, system and accelerator demand are added once
   against `system_ram`. Shared apertures and visible-VRAM aliases do not add
   independent capacity.
2. In discrete topology, system demand is charged to `system_ram`, and
   accelerator demand is charged to one explicitly named dedicated VRAM pool.
3. Repeated sharing relationships are observations, not extra pools. Duplicate
   aliases therefore cannot increase capacity.
4. A known demand that exceeds any required pool receives `over_budget` and a
   concrete pool name. Insufficient evidence receives `blocked`. Neither state
   is claimable by a worker.

The profile origin and environment fingerprint are persisted with the decision.
A report collected from synthetic replay remains marked `synthetic_replay`; it
does not establish APEX hardware qualification.

## 4. CLI workflow

Pass all three admission documents together when enqueuing or submitting
heavyweight work:

```sh
media-generation enqueue \
  --db ./studio.sqlite3 \
  --output-dir ./artifacts \
  --idempotency-key portrait-003 \
  --request-json - < request.json \
  --inventory-report ./inventory/inventory.json \
  --admission-policy ./admission-policy.json \
  --workload-demand ./image-demand.json

media-generation worker --db ./studio.sqlite3 --output-dir ./artifacts --limit 1
media-generation admission --db ./studio.sqlite3 --job-id <job-id>
```

All three options may be omitted only for the exact bundled deterministic CPU
adapter. That path stores `not_required` with reason
`lightweight_deterministic_cpu`. For every other adapter, omission stores
`blocked` with reason `resource_admission_required`; the job is durable and
inspectable but cannot be claimed. Supplying only part of the option group is a
validation error. Malformed documents return a structured
`admission_validation_error` before a job is written.

The `admission` command reports the pinned profile and demand, required bytes,
unknown reasons, timestamps, and current decision. If the job owns the singleton
heavyweight resource, the response also includes the reservation state, owner,
attempt, lease, and reserved bytes. It never includes prompts, credentials, or
media bytes.

The service exposes this evidence through one typed inspection. The store reads
the decision and owned reservation in one deferred SQLite read transaction, so
an operator sees a consistent snapshot without taking the database write lock.

## 5. Decisions and reservation lifecycle

1. `queued` means capacity fits and the job is waiting for the singleton
   resource. A `resource_busy` reason means another claim owns that resource;
   it is not a new capacity denial.
2. `not_required` is reserved for the exact lightweight deterministic CPU
   adapter when no capacity evidence was supplied.
3. `blocked` means required profile or demand evidence is unknown or omitted
   for heavyweight work.
4. `denied` means known demand exceeds a required pool.
5. `reserved` means the claim transaction created an attempt, acquired the
   singleton resource, and copied the admitted bytes into the reservation.
6. `released` means confirmed termination and publication reconciliation permit
   reuse.
7. `quarantined` means execution termination or publication reconciliation is
   not proven. Lease expiry or missing heartbeat alone cannot release it.
8. `canceled` means the job was canceled before heavyweight dispatch.

There is no current `legacy` or `unrecorded` decision. A current
`execution_jobs` row without an admission row is structurally invalid. Opening
such a database fails without mutation; the service never fabricates a profile,
demand, fingerprint, reservation, or historical decision. A `queued` decision
must contain both a complete pinned profile and workload demand. Creation,
schema reopening, and claim all reject an empty or malformed queued evidence
pair before an attempt can be created.

Automatic retry moves a reconciled heavyweight admission back to `queued`. A
lightweight CPU retry returns to `not_required` while no capacity documents
exist. Final success or confirmed failure without retry moves the admission to
`released`. Reusing an idempotency key preserves the capacity evidence pinned
when the job was first queued; a later profile or demand document cannot
replace it.

For current work, the explicit-admission requirement applies at the `queued`
boundary. Creation, schema reopening, and claim require a complete,
dispatchable profile and demand for a capacity-backed queued job. The exact
lightweight deterministic CPU adapter is the only adapter that may use
`not_required` without capacity documents. Once an admission has advanced
beyond `queued`, schema reopening does not perform a general revalidation of
its profile, demand, fingerprint, byte counts, or unknown reasons. It does
preserve the CPU exemption lineage: an evidence-free admission in `reserved`,
`released`, or `quarantined` must still belong to the exact lightweight CPU
adapter. A capacity-backed heavyweight reservation remains valid with its
persisted profile and demand evidence.

An admission transition can make a row claimable only when the execution row is
already queued in the same SQLite transaction. This ordering preserves retries
without exposing a capacity reservation before execution is permitted. A worker
may claim `queued` rows or, only when its adapter has the exact bundled
`DeterministicCpuAdapter` concrete type, `not_required` rows. Matching adapter
identity or configuration alone cannot claim the lightweight exemption, and
every claim still requires current privacy and adapter-configuration evidence.

## 6. Evidence boundaries

Synthetic replay and unit tests demonstrate software behavior only. They do not
prove that a particular APEX machine reports the topology described above, that
an inference engine uses only admitted memory, or that a production workload
fits.

The inventory's APEX verification and capability fields remain **UNVERIFIED**
until their own gates are satisfied. Workload-specific runtime qualification is
recorded separately for local text and vision inference.

## 7. Local text and vision inference

The local llama.cpp queue uses the same capacity profile, workload demand, and
`execution_resource` row. Both `inference enqueue` and `inference worker`
require a `--runtime-qualification` file with a record for each queued kind.

At enqueue, the service accepts only a `local_host` profile whose environment
fingerprint matches the runtime configuration. The requested kind's
qualification must match the llama.cpp source version and executable hash, the
checkpoint and projector hashes, hardware fingerprint, response schema, token,
context and image limits, and measured memory. The declared demand must cover
the measured peak and fit the conservative capacity profile.

The declared context must match the runtime configuration and stay within its
ceiling: 4,096 tokens for non-Qwen runtimes or 8,192 for Qwen vision. Qwen
vision image-token bounds must stay between 1,024 and 4,096 tokens.

The qualified Mac profile uses one `unified_shared` pool: charge the 16 GiB
text demand and 64 GiB Qwen vision demand once to `system_ram`, with an 8 GiB
reserve. Metal's unified-memory entry aliases `system_ram`, so record demand
once. This `local_host` profile tracks APEX qualification separately as
`unverified`. Linux physical inference remains unqualified by these Mac
records.

When the qualification file defers execution evidence to a calibration
receipt, pass the matching `--candidate` and `--trusted-evidence` pair to
`inference enqueue` for text. For Qwen vision, supply `--vision-runtime-config`
and the matching `--vision-candidate` and `--vision-trusted-evidence` pair.
Use the same per-kind files for calibration and restoration. For a given
identity, the newest calibration request controls restoration. Older receipts
remain historical and cannot qualify work while a newer request is pending or
unqualified. Fully qualified runtime records can be enqueued without candidate
inputs.

The profile's `apex_qualification` stays `unverified`; runtime evidence does
not rewrite inventory status. The service rejects `synthetic_replay` profiles.
A text record cannot qualify vision, and a vision record cannot qualify text.
Before spawning the runtime, the worker repeats the binding checks against the
prepared invocation and verifies the candidate using its trusted evidence.

This path reserves and releases `execution_resource`, the single heavyweight
execution authority.

For example:

```sh
media-generation inference enqueue \
  --db ./state/jobs.sqlite3 \
  --output-dir /var/lib/media-generation/private-stage \
  --idempotency-key request-001 \
  --request-file ./request.json \
  --runtime-config ./runtime.json \
  --runtime-qualification ./runtime-qualification.json \
  --candidate ./candidate.json \
  --trusted-evidence ./trusted-evidence.json \
  --inventory-report ./inventory.json \
  --admission-policy ./admission-policy.json \
  --workload-demands ./workload-demands.json
```
