# Inventory collection

The inventory command collects a bounded snapshot of a local machine and the
runtimes and model components that an operator has explicitly declared. It is
designed to run without a GPU, without model inference, and without network
access. Collection is read-only unless the manifest explicitly enables version
or device probes; those probes execute external tools that may write their own
state. The command itself writes only its requested output files.

The report is evidence about what was observed in a particular run. It does not
prove that a model works, that an engine supports an operation, that a host has
been validated for production, or that the run happened on a particular
physical machine. Those are separate qualification stages.

## 1. Command and outputs

Run the command from a checkout without installing the package:

```sh
PYTHONPATH=src python3 -m media_generation inventory \
  --output /path/outside-the-repository/inventory-run
```

The package's `__main__` module forwards to the same `media_generation.cli`
entry point as the installed `media-generation` console script.

The command writes two files in the output directory:

- `inventory.json` is the versioned machine-readable report.
- `transcript.txt` is a bounded, human-readable probe and finding log.

The writer creates each file through an exclusive temporary file in the same
output directory and replaces the destination atomically. A pre-existing
symbolic link named `inventory.json` or `transcript.txt` is replaced rather
than followed, so output cannot be redirected outside the selected directory.
Temporary files are removed when a write fails.

Both paths are also returned in the command summary on standard output. Use an
output directory outside the repository. Generated inventories, transcripts,
host fingerprints, and evidence bundles must not be committed. The repository
ignore list reserves `/inventory-runs/` as a safety net for local runs inside a
checkout.

Optional arguments:

- `--manifest PATH` supplies a strict declaration of model roots, runtime
  paths, bundles, recipes, capabilities, and probe policy.
- `--hash-components` enables full SHA-256 hashing of declared model
  components.
- `--hash-limit-bytes BYTES` sets the per-component hash cap. The default is
  16 GiB and the value must be positive.
- `--replay PATH` reads deterministic synthetic observations for tests. A
  replay file must declare `synthetic: true`.

### Exit status

| Exit | Meaning |
| ---: | --- |
| `0` | The host inventory is `ok`; the report was written. |
| `4` | The host inventory is `partial`; the report was written. |
| `5` | The host inventory is `blocked`; the report was written when possible. |
| `2` | A manifest, replay file, or command option failed validation. No inventory is written. |
| `3` | The requested output could not be written. |
| `1` | An unexpected failure escaped structured handling. |

Exit codes `0`, `4`, and `5` all mean that a valid summary was produced. They
do not all mean that collection succeeded. Automation must inspect
`host_inventory_status` or the process exit code rather than treating a written
file as a passing evidence gate.

## 2. Status and evidence gates

The command summary and `evidence_gate.host_inventory_status` use one of these
values:

- `ok`: required host probes completed and no configured runtime or bundle was
  known to be incomplete.
- `partial`: the report is usable, but at least one required or configured
  observation was unavailable, skipped, timed out, malformed, or in error.
- `blocked`: a required host identity or memory observation could not be made.
  Other sections may still contain useful observations.

Individual probes use `ok`, `unavailable`, `skipped`, `timeout`, `error`, or
`malformed` with a reason and bounded detail. A missing executable, an empty
manifest, a permission failure, and an unknown memory relationship are different
outcomes and must not be collapsed into `absent`.

A component in a deliberately unsupported serialization format records
`not_inspected`. That safety decision is reported explicitly and does not by
itself downgrade the run. A malformed, truncated, or inaccessible header for a
recognized format does downgrade the bundle and therefore the overall status.

`evidence_gate` separates the report from later evidence stages:

```json
{
  "report_written": true,
  "host_inventory_status": "partial",
  "configuration_inspection": "configured",
  "evidence_origin": "local_host",
  "apex_verification": "unverified",
  "apex_verification_reason": "live_apex_inventory_not_performed",
  "capability_qualification": "unverified",
  "capability_qualification_reason": "no_execution_or_qualification"
}
```

`report_written` means only that the requested JSON and transcript were written.
It is not a hardware, engine, model, or product qualification result. A report
generated on another machine is not APEX evidence. Replay output sets
`evidence_origin` to `synthetic_replay` and must never be treated as host
evidence.

Collection always returns `report_written: false`. Before staging, publication
snapshots each destination without following a final link. Missing paths,
regular files up to 32 MiB, and symlink entries are supported. An unreadable,
non-regular, oversized, or changing destination aborts publication before
either output file is replaced. Publication then stages both files in the
output directory, replaces the transcript first and the inventory second, and
only then marks the returned result as written. If the second replacement
fails, the collector attempts to restore the previous missing path, regular
file bytes, or symlink target and leaves `report_written` false. Rollback is
best effort: concurrent writers or a failed restore can leave a mixed pair.
The replacements are not crash-atomic; both files carry the same `run_id` so a
mixed pair is detectable. The transcript is capped at 1 MiB of UTF-8, including
its truncation marker.

## 3. Collection scope and read-only behavior

The collector performs these operations:

- Reads standard platform, kernel, CPU, memory, Python, and Linux DRM/sysfs
  metadata. A DRM card device link is accepted only when it resolves beneath
  /sys/devices; unrelated links are rejected.
- Reports every DRM candidate discovered before the accelerator card limit as
  `candidate_count`, every successfully processed card as `inspected_count`
  (including cards later filtered out as non-display devices), and failed card
  inspections separately. Directory truncation and the card limit remain
  explicit incomplete-enumeration signals.
- Reads bounded, fixed-location runtime markers, version files, and Git HEAD and
  ref files.
- Resolves cataloged executable names through `PATH` and a short list of known
  installation locations.
- Reads active Python environment distribution metadata without importing the
  distributions.
- Inspects explicitly declared model components and small approved sidecars.

It does not:

- Install, update, download, or remove software.
- Load model weights or run inference.
- Scan arbitrary directories recursively.
- Follow symlinks below a declared model root, including intermediate links.
  A declared root itself may be a symlink and is treated as trusted.
- Fetch a manifest URL.
- Read credentials, arbitrary environment values, or arbitrary file contents.
  It reads only `PATH` to resolve cataloged executables and to build the fixed
  environment for opt-in probes.
- Change firewall, network, service, or device state.

Model-root containment is enforced when each file is opened, not only when
paths are validated. On POSIX hosts where `os.open` supports directory
descriptors, the collector walks from the trusted root through
`O_NOFOLLOW | O_DIRECTORY` descriptors and opens the final entry without
following links, so an intermediate directory swapped for a link after
validation is refused. Platforms without descriptor-relative opens allow only
a direct child of the declared root and report
`descriptor_containment_unavailable` for nested paths instead of reading them.

The only writes are the inventory and transcript files in the requested output
directory. An operator may choose to run the collector through an existing remote
session, but the collector does not create one, copy source trees, or orchestrate
remote hosts.

## 4. Empty and configured manifests

Without `--manifest`, the report says `configuration_inspection:
not_configured` and records `model_inventory.reason: manifest_not_supplied`.
This means that no model roots, bundles, recipes, or declared capabilities were
inspected. It does not mean that models are absent from the machine.

A supplied manifest with no model roots or bundles records
`model_inventory.inspection: not_configured` and `reason:
no_bundles_declared`. The manifest itself is still `configured`; only the model
declarations are empty. A model root is a containment boundary for declared
components. The collector does not enumerate the root looking for models.

## 5. Manifest format

Manifests are strict JSON, no larger than 1 MiB. The limit is applied while
reading as well as by the initial size check, so a file that grows after
validation is rejected without reading past the limit. Unknown fields and
duplicate keys are rejected so a typo cannot silently change the evidence.
Relative paths are resolved against the manifest file, not the current
directory.

```json
{
  "schema": "media-generation.inventory-manifest",
  "schema_version": 1,
  "description": "Operator-declared inventory scope",
  "model_roots": [
    {"id": "models", "path": "/data/models"}
  ],
  "runtimes": [
    {
      "id": "comfyui",
      "path": "/opt/ComfyUI",
      "probe_version": false,
      "declared_capabilities": [
        {
          "task": "text_to_image",
          "support": "advertised",
          "source": {"kind": "url", "value": "https://example.invalid/docs"},
          "notes": "Vendor or project documentation claim"
        }
      ]
    }
  ],
  "bundles": [
    {
      "id": "candidate-a",
      "engine": "comfyui",
      "recipe": {
        "id": "recipe-a",
        "source": {"kind": "operator", "value": "local workflow"},
        "parameters": {"steps": 20, "sampler": "euler"}
      },
      "components": [
        {
          "id": "diffusion-model",
          "role": "diffusion_model",
          "path": "/data/models/example.safetensors"
        }
      ],
      "declared_capabilities": []
    }
  ],
  "probe_policy": {
    "device_queries": false,
    "timeout_seconds": 5
  }
}
```

Runtime IDs and bundle engines must come from the fixed catalog: `stable-diffusion.cpp`,
`comfyui`, `invokeai`, `ollama`, `llama.cpp`, `diffusers`, `torch`,
`transformers`, or `rocm`. A manifest can select catalog entries and declare
paths and component roles. It cannot inject executable names, argv vectors,
shell snippets, or search roots.

Component roles are `checkpoint`, `diffusion_model`, `text_encoder`,
`vision_encoder`, `tokenizer`, `vae`, `adapter`, `upscaler`, `controlnet`,
`projector`, or `other`. A component must be inside a declared model root.

Capability support is limited to `advertised` and `declared`. Every capability
item remains `local_execution: not_performed` and `qualification: unqualified`.
An engine name, model filename, or manifest claim is not test evidence.

Recipe sources with `kind: url` are attribution strings. They are never
retrieved. On-disk recipes are read only through an explicitly declared bounded
path, with a 256 KiB limit.

## 6. Passive runtime discovery

Runtime discovery is bounded to:

- Explicit runtime paths from the manifest.
- Cataloged executable names resolved through `PATH`.
- A short catalog of conventional installation locations.
- ComfyUI-style directories with a `main.py` marker.
- Active Python environment distribution metadata for `diffusers`, `torch`,
  `transformers`, and `rocm`.
- Bounded version files and Git HEAD/ref metadata for directory runtimes.

Python distributions are identified through distribution metadata; modules
are not imported. The metadata read is an observation on the collection
source, so replay uses recorded distribution records and never consults
packages installed on the machine running the test. This catches packages
that are installed in a virtual environment but whose console scripts are
not on `PATH`.

For a binary runtime, the report records its resolved path, file kind, size,
mtime, executable bit, and a SHA-256 digest when the file is within the 512 MiB
runtime digest cap. If the digest cannot be computed, the digest object records
`skipped` or `unavailable` with a reason. A directory runtime records its path,
marker set, version file, and bounded Git source revision. A Python distribution
records its package name, observed version, and distribution location.

The environment fingerprint includes the observed runtime path, size, digest
state and value, version state and value, source revision, and version-file
value. This keeps the executable identity in the fingerprint even when the
version probe is disabled.

## 7. Runtime execution policy

Passive discovery does not execute a runtime. A manifest entry with
`"probe_version": true` opts in to one fixed version or help command from the
catalog. The command has a timeout from `probe_policy.timeout_seconds` (1 to 30
seconds) and a 32 KiB output cap shared by stdout and stderr. The stdout excerpt
is retained in the bounded transcript; the JSON report records the command,
status, exit code, output size, truncation flag, reason, and parsed version when
available.

A negative output cap is rejected before process creation with
`invalid_output_limit`. A zero cap is valid and retains no command output.

Pipe readers use selector-backed readiness on POSIX and `PeekNamedPipe`
availability checks on Windows. Reader setup or wait failures are reported as
`output_capture_failed`. Windows behavior is covered with mocked unit tests;
repository CI runs Linux and macOS only, so it is not continuously validated on
Windows.

Device-inventory commands are also opt-in. With
`probe_policy.device_queries: false`, the collector records a single skipped
`gpu:device-queries` probe and does not resolve or run `lspci`, `rocm-smi`,
`nvidia-smi`, or `hipconfig`. Setting the policy to `true` enables the fixed
catalog commands with the same timeout and output bounds. These commands are
treated as potentially stateful device queries and are never enabled by default.

The fixed `/opt/rocm/.info/version` file read is a passive toolchain identity
read, not a device query.

## 8. Memory semantics

On Apple silicon, the host probe records the built-in Metal device and
`hw.memsize`. When both observations agree, the report records the
`unified_system_memory` relationship and one allocatable `system_ram`
pool. If either probe cannot establish its result, the report leaves
unified topology unready. Exact Metal allocator behavior is a runtime
qualification result.

The report keeps these values distinct. PCI class `0x0300` identifies a display
device; it does not prove that a memory pool is dedicated or shared.
Dedicated VRAM is marked when a device query reports it explicitly, such as
`nvidia-smi`. An amdgpu APU carveout is marked as `shared_carveout` only when
the UMA evidence described below passes every consistency check. A card without
reliable memory-kind evidence remains `unknown`: its pools are reported but are
not allocatable and are not added to a total.

- `host.memory.system.total_bytes` is system RAM.
- Each accelerator's `pools` contains the reported GPU pools, including
  dedicated VRAM, shared carve-out, GTT, and visible-VRAM aliases as observed.
- `host.memory.topology.allocatable_pools` lists only pools that can be treated
  as independently allocatable. System RAM and each dedicated VRAM pool appear
  as separate entries.
- `host.memory.topology.sharing_relationships` records whether a pool is inside
  system RAM, a shared system aperture, a duplicate alias, or an unknown
  relationship.

`reported_total_bytes` is only a convenience aggregate. It is never one pool:
`reported_total_is_allocatable_pool` is always `false`. For a discrete topology
the aggregate may include system RAM and dedicated VRAM. GTT, carve-outs, and
visible-VRAM aliases are not added to that aggregate because they are views or
aliases of memory already represented.

A dedicated VRAM total larger than system RAM is valid. A shared pool larger
than system RAM is treated as a conflict and leaves the topology ambiguous. If
the sharing relationship cannot be established, the topology remains `unknown`
or `ambiguous`; no total is invented. Unified memory is never counted by adding
system RAM and a shared GPU aperture. A GTT aperture on a device with
dedicated VRAM does not by itself make the topology ambiguous.

### UMA carveout evidence

The collector reads `device/uma/carveout` and `device/uma/carveout_options`
when an amdgpu device exposes the UMA group. Kernel 7.0.0-38 creates that group
only for AMD APUs that support UMA allocation size selection and provide the
VBIOS carveout table. Its absence leaves the carveout evidence unknown; the
collector does not infer one from the PCI class or vendor.

`carveout` is an unsigned index into `carveout_options`, not a byte count. The
option table comes from firmware and uses lines such as `0: Minimum (512 MB)`
or `1: (1 GB)`. Labels are descriptive; the size in parentheses is authoritative
for this check. The kernel formats MB and GB as binary units, so the parser
converts them to 1024**2 and 1024**3 bytes. A firmware entry that names zero GB
is reported as 512 MB, and every other entry is a whole number of GB, so 512 MB
is the smallest size the table can contain. The selected index and option size
describe the boot-time firmware allocation, not live GPU memory use.

The collector marks the sysfs `vram` pool as `shared_carveout` only when all of
these facts agree:

- the accelerator driver is `amdgpu`;
- both UMA files were read through the trusted sysfs reader;
- `carveout` is an unsigned index present in the parsed option table;
- the selected option has a positive size;
- `mem_info_vram_total` is positive and equals that size;
- `mem_info_vis_vram_total` is absent or equals the VRAM total;
- system RAM is known and the VRAM total does not exceed it.

If any check fails, or a UMA file is missing, malformed, unreadable, or changed
through a symlink, the pool stays `unknown_vram`. Such a pool is reported for
inspection but is not allocatable, so a partial probe cannot widen admission.
When the checks pass, the accelerator record carries a small `uma_carveout`
object with the index, resolved size in bytes, and option-table source. GTT and
visible-VRAM remain sharing evidence only; neither is promoted to an
allocatable pool.

## 9. Model component inspection

Every declared component is inspected with a non-following `lstat`. Paths are
rechecked at inspection time against the declared model roots. The root may
be a symlink, but every entry below it must be a real directory and the
final entry must not be a symlink. The same rule applies to sidecars and
recipe files. Each open walks below the declared root using directory
descriptors and `O_NOFOLLOW`, including the final entry, so a path component
replaced by a link after validation is refused. The initial `lstat` checks
identify unsafe declarations; the descriptor-relative open revalidates
containment at the OS layer.

Directories receive a bounded one-level listing. The collector stops after a
bounded scan window, sorts only the retained entries for stable output, and
sets `truncated` when more entries exist. Enumeration opens the directory
relative to the trusted root with `O_NOFOLLOW | O_DIRECTORY`, so an
intermediate or final link replacement is refused before entries are read.
Regular files are identified by suffix and receive a bounded header read:

- Safetensors: at most a 1 MiB header, at most 100,000 tensor entries, dtype
  counts, and a small descriptive metadata allowlist.
- GGUF: at most a 1 MiB header, at most 100,000 tensor entries, strings of at
  most 1 MiB, arrays of at most 4,096 items, and nesting depth of at most 3.
  ``general.file_type`` is translated with the current llama.cpp
  ``llama_ftype`` enum. Unknown or sentinel values stay unclassified while the
  raw integer is retained in ``quantization_enum``; quantization is never
  inferred from a filename.
- Approved sidecars: `config.json` and `model_index.json`, each at most 256 KiB,
  with only `_class_name`, `architectures`, `model_type`, `torch_dtype`, and
  `quantization_config` retained.

Tensor data is not loaded. Legacy pickle-like formats such as `.ckpt`, `.pt`,
`.pth`, and `.bin` are refused rather than parsed. A malformed, truncated, or
inaccessible header produces an explicit status and reason; it does not produce
guessed architecture or quantization values.

Full component hashing is off by default. With `--hash-components`, each
declared component is streamed to SHA-256 up to the configured per-component
limit. Read-time byte accounting, opened-file size checks, and descriptor
identity checks stop a hash when the file grows beyond the limit or is replaced
before or during reading; no partial digest is published. Only regular files
are hashed; FIFOs, sockets, devices, and directories are rejected with
`not_regular_file` without being opened for reading. A component beyond the
limit remains present with an explicit `skipped` digest state. A bundle
identity becomes `complete` only when its recipe and all component digests
were actually computed.

Root-provided hashes open beneath the declared root before reading size or
identity metadata. The final identity recheck also uses a contained descriptor,
so lexical escapes, `..` components, and links below the root cannot expose an
outside file's metadata or contents.

## 10. Environment fingerprint

`environment-fingerprint/v1` is a SHA-256 digest over a canonical JSON document.
Its inputs are:

- OS ID and version ID.
- Kernel release and machine architecture.
- CPU model, architecture, and logical core count.
- Accelerator IDs, vendor and device IDs, PCI class and address, driver and
  driver version, name, and reported pool identity and size.
- Accelerator enumeration status, reason, candidate and inspected counts,
  inspection failure count, directory listing truncation, and accelerator card
  limit state. A bounded or failed scan therefore changes the digest even when
  no accelerator record was produced.
- System memory total, topology class, and reported aggregate.
- Runtime ID, presence, path, size, digest state and value, version state and
  value, source revision, and version-file value.
- Python implementation and version.

The fingerprint excludes run IDs, timestamps, probe durations and order, hostname,
output and manifest paths, environment variables, locale, and free or available
memory. Missing stable attributes remain explicit unknown entries, so enabling a
previously unavailable probe changes the digest instead of silently disappearing
from the input document.

## 11. Replay mode

Replay exists for deterministic tests. A replay document must use schema
`media-generation.inventory-replay`, schema version 1, and `synthetic: true`. The
report is marked `collection_mode: replay`, `evidence_origin: synthetic_replay`,
and the transcript begins with a synthetic-evidence banner. Replay does not
fabricate model bytes, header contents, or content hashes. Replay documents
are capped at 4 MiB and must be valid UTF-8 JSON; oversized or malformed input
produces a structured validation error before the full document is parsed.
Every replay string must also be UTF-8 encodable, so escaped lone surrogates are
rejected during ingestion instead of failing later transcript rendering.

Replay is not a live APEX inventory, a substitute for a host run, or permission
to treat fixture values as hardware observations.

Metal-backed web admission and worker execution require
`evidence_origin: local_host`. The CLI rejects replay profiles before web
admission, and the worker checks the origin before resolving an adapter or
reserving Metal. A replay report remains usable for deterministic tests but
cannot authorize local hardware execution.

## 12. APEX operator workflow

The collector does not connect to APEX, copy source, install packages, or delete
remote files. A person with explicit access to the target host performs these
steps locally on that host or through a session they are authorized to use.

1. Confirm the target host identity and the checkout commit. Do not use a report
   from a development machine as APEX evidence.
2. Use the existing source checkout and Python 3.11 or later. Do not install a
   new package unless the host owner has approved that change.
3. Create one output directory outside the repository. Do not create a second
   copy elsewhere.
4. Write a manifest outside the repository containing only the model roots,
   runtime paths, bundles, and capabilities the operator wants inspected.
5. Run the collector with no version or device probes first:

```sh
cd /path/to/media-generation
output=/path/outside-the-repository/apex-inventory-$(date -u +%Y%m%dT%H%M%SZ)
mkdir -p "$output"
PYTHONPATH=src python3 -m media_generation inventory \
  --manifest /path/outside-the-repository/apex-manifest.json \
  --output "$output" > "$output/summary.json"
status=$?
printf 'inventory exit status: %s\n' "$status"
```

6. Inspect `inventory.json`, `transcript.txt`, and `summary.json`. Confirm the
   host identity, the `host_inventory_status`, the environment fingerprint, and
   the explicit unavailable or unknown observations.
7. Only after reviewing the passive result should the operator consider adding
   `"probe_version": true` for a fixed runtime probe or
   `"probe_policy": {"device_queries": true}` for device tooling. Both are
   opt-in and may load drivers or query device state.

Do not stage or commit the output directory, manifest, host fingerprint,
transcript, or any evidence bundle. Those artifacts belong in the single chosen
external output directory.

## 13. Evidence boundary

A successful local inventory can establish that the collector ran and what it
observed within its bounded scope. It cannot establish that APEX hardware,
drivers, runtimes, model execution, image quality, or a particular capability
were validated. Those require a separately authorized run on the target host
and later qualification tests. Until that happens, APEX verification and
capability qualification remain `unverified`.
