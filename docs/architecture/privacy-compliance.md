# Local inference privacy configuration and compliance

## Scope

The privacy gate evaluates an inference adapter's effective JSON configuration
against an application-owned profile. A passing result means that the observed
settings matched the declared requirements for one exact adapter, tool version,
and configuration version.

A passing result does not prove network isolation, process confinement, or APEX
hardware qualification. It is configuration evidence only. Network controls,
process containment, publication integrity, and capacity admission are separate
contracts.

The bundled `deterministic-cpu-png-v1` adapter remains usable for deterministic
local generation and tests. Its application-owned profile declares that it
cannot establish real inference-tool privacy, so its result is `unverified`.

## Profile model

`src/media_generation/privacy.py` defines the current profile and result
schemas. A `PrivacyProfile` binds:

1. the privacy profile schema, identifier, and version;
2. the exact adapter identifier;
3. the tool identifier and tool version;
4. the exact scalar `configuration_version` required by the adapter; and
5. one rule for every supported privacy control.

A `PrivacySettingRule` names a JSON path, its expected value, and values known
to violate the local-only requirement. Policy construction rejects duplicate,
missing, unsupported, overlapping, credential-bearing, and self-attesting
rules.

A compliance-capable profile defines one rule for each supported control:

1. external API use;
2. hosted or cloud inference;
3. telemetry;
4. prompt, reference, artifact, or log upload;
5. automatic network fetch or update during inference;
6. remote endpoints or proxies; and
7. cloud or remote fallback.

The profile model is backend neutral. A downstream adapter must expose real,
version-specific setting paths for its tool. It must not invent flags or claim
support for an unverified integration.

## Evaluation

The policy selects only the profile whose adapter identifier and required
configuration version match the adapter's effective configuration. It then:

1. verifies that every declared setting is present;
2. passes an observed value only when it equals the expected value;
3. records a declared prohibited value as a failure;
4. treats missing, unrecognized, or wrongly typed values as unverified; and
5. combines results with `fail` taking precedence over `unverified`, and
   `unverified` taking precedence over `pass`.

An unknown adapter or unknown configuration version is `unverified`. An enabled
prohibited value is `fail`. A complete match is `pass`.

Adapter-provided compliance claims are untrusted. They are ignored and cause
the result to be `unverified`. Credential-like keys and nested model-acquisition
configuration cause `fail`. The service owns the expectation; an adapter
cannot choose its profile or submit a pass status.

The application owns the profile registry for supervised backends. The SD-C++
profile requires adapter ID `stable-diffusion-cpp-local-v1`, engine ID
`stable-diffusion.cpp`, and the supported configuration, CLI, and invocation
contracts. The original engine version stays in SD-C++ privacy records as a
profile label. ComfyUI also requires its manifest-pinned runtime version.

The result contains its schema and status, exact adapter/profile/tool/version
identifiers, stable fingerprints, per-control redacted evidence, stable reason
codes, and fixed limitations. Fingerprints use canonical compact JSON with
sorted keys. Raw configuration and credentials are never copied into the
evidence.

An unprofiled adapter, or a configuration whose version does not match an
application-owned profile, keeps the observed scalar `configuration_version`
in the redacted result. This preserves attribution without trusting an adapter
claim.

## Database contract

The current persistent schema is version 10. Opening an empty database creates
that schema atomically. Opening an existing database uses a read-only connection
and validates the exact version, tables, indexes, triggers, singleton resource
row, execution/admission relationships, and current privacy records.

Only the exact current schema is accepted. Older databases, newer databases,
malformed current schemas, and non-empty databases without a version are
rejected without migration, normalization, deletion, or other mutation. There
is no compatibility reader for an older privacy column layout. An operator who
wants to remove an incompatible development database must make that decision
explicitly outside the application.

`execution_jobs.privacy_compliance_json` is `TEXT NOT NULL`. Every current
queued execution therefore has redacted privacy evidence from admission. The
service does not store `NULL`, does not infer evidence from an adapter at read
time, and does not migrate older rows into the current schema.

Stored evidence must be a complete record with the expected field types and
shape, one complete profile identity, valid controls and reasons, fixed
limitations, and a matching content fingerprint. A recomputed digest alone
does not make malformed evidence valid. An absent, null, malformed, or
wrong-adapter stored record fails closed.

## Service admission and worker claims

`GenerationService` evaluates current adapter configuration before admission
and again before every worker claim. In a batch, each job is checked
immediately before its claim so a configuration change after an earlier job
cannot authorize a later stale record.

The service always rejects `fail`. A matching compliance-capable profile that
requires `pass` also rejects `unverified`. Strict mode, selected with
`require_privacy_pass=True`, permits only `pass` when creating or reusing work.
In default mode, valid, exact `unverified` evidence is permitted only when no
matching compliance-capable profile requires `pass`. This keeps the
deterministic CPU adapter and unfinished development adapters usable when no
applicable pass requirement is configured.

The redacted evidence is stored with the queued execution and is exposed through
`provenance` as `privacy_compliance`. Idempotent reuse compares the exact
privacy evidence in addition to request intent, adapter identity, adapter
configuration, resolved output destination, and containment contract.

A worker claim must supply all of the following:

1. the current non-null privacy-compliance evidence;
2. the exact persisted adapter-configuration JSON;
3. the matching adapter identifier and output directory; and
4. process-containment evidence consistent with the persisted job.

Omitting the evidence argument, passing `None`, or passing malformed,
unverified-as-unsupported, stale, or wrong-adapter caller evidence fails closed.
The store also validates the stored record before comparing it with the caller
evidence. A mismatch creates no attempt, fence transition, resource
reservation, or publication authority.

A changed setting, profile version, configuration version, or policy cannot
reuse an older pass. The claim path compares canonical stored and caller
evidence exactly; there is no unrecorded fallback for a historical row.

Capacity admission is separate from privacy. Every new queued execution must
carry explicit current capacity evidence and a valid workload demand. Only the
exact bundled deterministic CPU adapter receives `not_required`. A subclass
does not inherit that exemption.

Process-termination proof also remains independent. A containment contract, or
a validated supervisor observation of a reaped direct child, states whether the
backend process is known to have terminated; neither says anything about
privacy. Publication, fencing, retry, cancellation, recovery, quarantine, and
artifact lineage continue to use their own authorities.

## Integration responsibilities

The following work belongs to later real-tool integrations:

1. Determine and test each tool's actual privacy settings.
2. Add exact profiles after those settings are documented and implemented in
   the application. A supervised backend-execution adapter does not supply its
   own control values; the application derives them from the resolved argument
   vector and the environment it passes to the child process.
3. Exercise representative local execution and fallback paths for each exact
   tool and version.
4. Qualify exact APEX runtime configurations separately; the privacy contract
   supplies no hardware result.
5. Retain the separate browser, LAN, authentication, and network-security
   responsibilities owned by those integrations.

An integration is ready for review only when the adapter publishes effective
privacy settings, the application-owned profile covers every control, strict
admission is enabled where local-only behavior is required, and the
configuration and policy versions are stable. Each profile applies to the tool and configuration contract it names.

For the real stable-diffusion.cpp engine the application owns the settings
record. It scans the resolved argument vector for URL schemes and for remote,
host, listen, server, API, proxy, download, update, telemetry, and fallback
tokens, and it records whether proxy variables or other network-enabling keys
appear in the child environment. A prohibited token produces `fail`; an
unrecognized flag or environment name stays `unverified` and blocks execution.
An explicit caller-supplied policy cannot replace the application-owned profile
that the service selects for the supported SD-C++ contract. The profile
evaluates the resolved argv and child environment.

The Metal lane adds fixed local compute and parameter placement, disabled
auto-fit, and bounded verbose diagnostics. The static and resolved policy
checks accept the same exact options. The child environment excludes
acquisition credentials, proxy settings, and dynamic loader overrides.

The service repeats the derivation at dispatch instead of trusting the stored
map. It recomputes the settings from the argv and child environment it is about
to spawn, requires an exact match with the resolved record, and requires
`pass` before it inserts evidence or starts a process. The resolved record's
argv and environment must also match that prepared invocation.

The gate binds the recorded engine ID, candidate and declaration digests,
recipe, component identities, adapters, and invocation contracts to the claim.
For SD-C++, resolution verifies the selected executable against the reviewed
candidate digest. The service binds the resolved executable identity to the
admitted candidate and checks that `argv[0]` matches the selected executable’s
full path. The trusted adapter derives model
paths from the candidate. The service validates the component identity rows
and exact prepared argv. It does not independently match each model-path
argument to the corresponding component pin.

A candidate or executable binding mismatch fails as
`resolved_execution_mismatch` before the resolved record is inserted or a
process starts. An engine ID other than `stable-diffusion.cpp` fails the SD-C++
privacy gate with `resolved_engine_mismatch`.
ComfyUI checks its root-owned runtime manifest and executable binding.

The launch record captures the argv and environment the supervisor passed.
The process opens its own files after launch.

## ComfyUI policy

ComfyUI has a separate application-owned policy for adapter
`comfyui-local-v1`, with configuration version `comfyui-local/v3`. It does not
reuse the stable-diffusion.cpp CLI allowlist. The production registration is
derived from the root-owned runtime manifest and bound to the application-owned
`comfyui` tool identity and exact tool version. Without a valid manifest,
`_require_independent_runtime_pin_binding()` fails closed. The synthetic
`synthetic-unqualified-comfyui/v1` identity appears only in test support; this
repository contains no production host manifest or APEX evidence.

Runtime approval uses canonical JSON at the fixed host path
`/private/etc/media-generation/comfyui-runtime-pins.json` on macOS or
`/etc/media-generation/comfyui-runtime-pins.json` elsewhere. The manifest and
parent directories must be root-owned and not group- or world-writable, and
symlink components fail verification. No environment variable selects the
manifest path. The manifest declares schema
`media-generation.comfyui-runtime-pin-approval/v2` and authority
`root-owned-runtime-manifest`. The root account controls approval; the
application does not authenticate a separate cryptographic signer.

The manifest payload binds tool and configuration versions, candidate identity,
entrypoint, workflow, components, trusted evidence, and six runtime roots. It
also pins the interpreter, Python base prefix, and standard-library trees. The
interpreter pin carries its path, size, and SHA-256; launch uses that path as
`argv[0]` and the manifest-pinned entrypoint as `argv[1]`. The child environment
starts empty and copies only present values for recipe-listed safe names. The
application replaces `PATH` with `/usr/bin`, `/bin`, `/usr/sbin`, and `/sbin`,
and `LD_LIBRARY_PATH` with the approved native-dependency root. The hermetic
bootstrap strips inherited Python environment paths and initializes `sys.path`
from the approved roots; it does not set `PYTHONPATH`. Other host environment
variables are not inherited.

The policy admits `PYTHONHASHSEED` only as `random` or an ASCII decimal integer
from 0 through 4294967295. Python uses 0 to disable hash randomization;
malformed or out-of-range values block execution.

The manifest is limited to 2 MiB and JSON depth to 48 levels. Each runtime root
is limited to 100,000 entries, 64 levels, and 8 GiB, with 16 GiB total across
roots. Explicitly pinned files are limited to 32 GiB each and 64 GiB total and
are hashed in 1 MiB chunks. The frontend scan is limited to 4,096 entries, 64
levels, and 128 MiB. That bound admits the complete upstream ComfyUI 1.55.17
frontend, including JavaScript source maps. ComfyUI JSON responses are capped
at 1 MiB and each reference upload at 32 MiB. Any exceeded bound fails closed.

Privacy registration reads the root-owned manifest and validates its structure
without hashing runtime files or trees. Adapter configuration inspection uses
the approved in-memory configuration and does not trigger runtime hashing.
During resolution the adapter checks pinned files and Python standard-library
trees and hashes the selected frontend root. It skips full-tree hashing for the
other runtime roots because resolution only binds their paths. Construction,
prelaunch, and pre-prompt verification hash all approved runtime roots. The
prelaunch check hashes the complete runtime closure. The last check runs after
readiness and uploads, before `POST /prompt`, and rebinds the manifest,
candidate, interpreter, child environment, and model paths.

The resolved ComfyUI record uses schema version 6 and marks prelaunch
verification as `required`. It records a prepared invocation, not a successful
prelaunch check or child start. The supervisor writes a separate launch record
when the child starts. Historical schema versions 3 and 4 remain readable with
their original verification fields. Schema-4 privacy evidence can retain
`comfyui-local/v2`; validation recomputes its profile and evidence fingerprints
under v2 and checks the version against the persisted adapter configuration.
New schema-6 executions require v3. Database reads preserve historical
resolved records and adapter configuration bytes. Previously persisted adapter
configurations that contain the signed approval schema and public-key
fingerprint remain unchanged and keep their original provenance.

At admission, the policy derives observations from the validated durable launch
template, environment allowlist, both operation graphs, loopback endpoint
contract, local frontend tree, API routes, and trusted node pins.

The persisted adapter configuration labels these observations as
`validated-durable-template`; placeholder port and directory values are not
claimed as the effective invocation. It also records the fields that must be
checked before dispatch.

Immediately before dispatch, the service validates the concrete argument
vector and environment, run-scoped input, output and temporary directories, the
local frontend root and hash, API routes, permitted node classes, the node
bundle pin, and the exact graph request body.

ComfyUI must use `--disable-all-custom-nodes`, `--disable-auto-launch`,
`--offline`, a hashed local `--front-end-root`, and `enable_telemetry=false`.
Recognized remote, proxy, upload, download, update, telemetry, or fallback
settings produce `fail` with `prohibited_setting_enabled`. An unknown
network-capable input on a pinned node remains `unverified` with
`setting_value_unrecognized`. Ordinary prompt text and local file paths are not
treated as network settings. Both `fail` and `unverified` block dispatch; only
`pass` can reach the server.

Local reference images go only to the service-owned loopback process through a
route separate from external upload. `--offline` and the absence of remote URL
settings are configuration observations. They do not prove operating-system
network isolation, and a real ComfyUI build could use behavior that the
settings do not represent. The policy makes no egress-containment claim. It
rejects nondefault frontend version options because they can trigger downloads
or fall back to an installed frontend.

The root-owned manifest binds the frontend path and tree digest. The adapter
passes that path through `--front-end-root` and hashes the local tree during
resolution, before startup, and before prompt submission. Upstream
`system_stats` may omit `system.web_root`; readiness accepts the omission and
relies on the manifest path, launch argument, and local hash. If `web_root` is
present, it must match the manifest path exactly. This check does not prove
that the operating system later loads those frontend bytes.

Production remains blocked: the runtime verifier rejects synthetic tool
versions, and no production host manifest, T07 candidate, or APEX inference
evidence is available. Synthetic test overrides do not authorize production
inference.

The service selects the ComfyUI policy only for a validated resolved record
with schema version 3, 4, or 6, `backend_kind=comfyui-local-http`,
`invocation_contract=comfyui-http/v1`, and `cli_contract=comfyui-api/v1`. The
presence of `effective_execution` alone does not select the policy. An
inconsistent record or an unrecognized backend contract fails closed.

Version 4 adds a redacted `privacy_evidence` object to the resolved record. It
binds the status and sorted reason codes to the exact adapter and engine
versions, adapter configuration version, application-owned profile ID, profile
version and fingerprint, and effective configuration SHA-256. It also carries
its own evidence schema and source. Store insertion, restart decoding, and
pre-dispatch checks validate these fields and recompute the policy result. A
record with stale or altered evidence fails closed.

Version 6 carries the same privacy evidence and marks prelaunch verification as
required because the resolved row is persisted before the full runtime check
and child launch. Version 3 remains readable without the privacy evidence
object and still passes through the same recomputation gate. V2
stable-diffusion.cpp records continue to use their existing policy and
serialized contract.
