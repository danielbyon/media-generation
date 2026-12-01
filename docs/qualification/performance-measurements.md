# Performance measurement runs

## 1. Scope

The `measure` command runs a frozen, sequential generation schedule through the existing durable batch and generation services. It is opt-in. Other generation commands do not receive a deadline unless a caller explicitly supplies one.

The run records performance and output-size evidence for fixed prompt, reference, and seed inputs at multiple image sizes. The contact sheets help compare the resulting images. They do not provide a scored image-quality assessment.

The proposed 30-minute attempt limit, 25-minute pilot continuation limit, and 36-hour run limit are software ceilings. Physical execution remains subject to approval of the pilot measurements and the run plan.

## 2. Plan format

A plan is a UTF-8 JSON object with schema `media-generation.measurement-plan`, version `1`. It contains:

1. A unique `run_id`, a non-negative `schedule_seed`, and a positive `repetitions` count.
2. `attempt_budget_seconds`, no greater than 1,800 seconds; `pilot_sample_limit_seconds`, no greater than the attempt budget; and `run_budget_seconds`, no greater than 129,600 seconds.
3. `artifact_limit_bytes`, no greater than 1 GiB.
4. Exactly four named `profiles`, each with an integer `width` and `height`.
5. At least two named `workloads`. Each workload contains one fixed generation request and a `demands` object with one admission demand per profile ID.
6. A `smoke_workload_id` naming one of the declared workloads.

The sample order is frozen in the run manifest. The scheduler includes one smoke sample for each profile, then randomizes each complete workload-by-profile block from the supplied seed. The proposed schedule uses four profiles (512×512, 1024×1024, 768×512, and 512×768), two workloads, and ten repetitions per workload/profile pair, yielding four pilot samples and 80 measured samples.

The profile dimensions replace the request dimensions while prompt, seed, and reference IDs stay fixed within a workload. The output slot is assigned from the frozen sample ID so each result has a separate artifact record.

The workload requests and admission demands belong in the plan supplied for a specific candidate. They are not hard-coded in the application.

## 3. Deadlines and recovery

The attempt deadline starts after the pre-sample inventory snapshot and before the batch coordinator admits the sample. The run deadline starts when the run manifest is first written. Both use the monotonic clock; a resume on the same operating-system boot uses the original persisted run deadline. A boot identity change blocks resume because the old monotonic deadline cannot be reconstructed.

For a native image adapter, the generation service passes the earlier deadline through its existing `stop_requested` predicate. The existing supervisor handles SIGTERM, escalation, child reaping, and process-group termination checks. Cancellation and publication fencing keep their existing order. Deadline handling creates no timer thread or second watchdog.

A stop deadline asks generation to stop; GPU execution and cleanup may continue afterward. The report lists each triggered deadline with its reason, detection delay, and whether termination was proven. `termination_overrun_seconds` measures the time from the deadline to the supervisor returning. It does not imply that termination is instantaneous.

Before submitting the pilot, the runner evaluates admission for every planned workload/profile cell and records each decision with its reason. If any cell is blocked, denied, or unsupported, it submits no work. The existing per-job admission and resource-claim checks still apply when a job is queued.

The first `measure run` invocation processes the four profile smoke samples and stops before authorizing a measured repetition. It compares each pilot’s `end_to_end` duration with the configured limit; before/after inventory collection is excluded. Every designated smoke must have a successful generation status, successful service execution status, successful coordinator state, and a valid duration. Failed, canceled, timed-out, ambiguous, incomplete, or unsupported smoke evidence blocks continuation, even when the measured duration is below the limit. The owner reviews the completed pilot report and explicitly releases the remaining schedule with `measure resume --continue-after-pilot`. If any successful pilot reaches the limit, the run ends as `pilot_threshold_exceeded`.

Two consecutive `engine_launch_failed` results or completed backend failures with the same existing `retryable` or `crash` classification stop further scheduling. Generic terminal failures do not identify a backend launch or termination failure and do not count toward the streak. The observer rebuilds the streak from durable sample sidecars during resume. Uncertain termination or ownership stops immediately and keeps the existing resource quarantine in force.

Each batch slot has one allowed attempt. Timed-out work is not retried automatically. If termination cannot be proven, the sample is marked `deadline_termination_uncertain`, scheduling stops, and the batch retains its existing resource quarantine. A proven deadline stop is recorded as `timed_out` and remains a failed sample for analysis.

## 4. Timing fields

Timing events use monotonic nanoseconds. Reported durations use seconds:

1. `queue_wait`: measurement slot start to batch attempt claim.
2. `service_preparation`: batch attempt claim to direct child launch.
3. `supervised_backend_invocation`: the duration reported by the process supervisor. It is not a GPU kernel duration.
4. `output_validation_and_copy`: supervisor return to validated backend output completion.
5. `publisher_overhead`: time before the writer plus time after the writer, using the publication and writer entry/exit events.
6. `end_to_end`: slot start to durable terminal state. This includes the measured phases and must not be calculated by adding them together.

Missing event pairs produce a missing metric for that sample. Successful generation durations and failed-attempt durations are summarized separately.

Each supervised backend invocation starts a new child process. These measurements do not represent persistent-model warm inference, filesystem-cache state, or model-switch latency. The adapter does not expose those subdivisions, so the report makes no warm-inference claim.

## 5. Environment snapshots

The runner calls the existing read-only inventory collector before and after every sample. Each snapshot stores host fields, system load averages, the environment fingerprint, probe sources and outcomes, collection timestamps, and collection duration. Load averages cover one, five, and fifteen minutes. Memory quantities and units are recorded with each reading; inventory and probe durations use milliseconds. The snapshot collector’s full duration is recorded as overhead outside the generation timing intervals.

Accelerator telemetry is opt-in. Pass `--inventory-manifest` to `measure run`; device queries run only when that manifest enables `device_queries`. Each opt-in snapshot runs one bounded vendor telemetry query in addition to inventory's identity and capacity probes. The query time and full snapshot duration are recorded as overhead. The collector looks for `nvidia-smi`, `rocm-smi`, then `amd-smi` on the operator's `PATH`. For AMD SMI it runs `amd-smi metric --json`. It records each GPU by the ordinal reported by the tool. Readings identify the original fields for edge temperature, socket power, graphics activity, and VRAM used, total, and free. Socket power describes the socket, which can include CPU power on an APU. AMD SMI labels its binary VRAM quantities `MB`. The report uses `MiB` and retains the original label. GTT is outside these VRAM readings. Every value carries its unit, source, observation time, and query duration. Unsupported, disabled, malformed, and unavailable readings retain explicit reasons. No sysfs fallback or continuous monitor is used. These bounded before/after samples do not establish average power, peak temperature, or energy consumption.

The four dimension profiles preserve each workload's prompt, seed, references, conditioning roles, and engine settings. Contact sheets show output differences associated with the tested dimensions; the run does not vary independent recipe-quality settings or score visual quality. The final profile retains the original conditioning relationships.

## 6. Statistics and comparisons

Measured samples are grouped by workload and profile. The report gives each timing metric’s valid observation count, minimum, maximum, median, inclusive Q1 and Q3, and IQR. Missing metric reasons and planned cells with no completed observations remain visible. The report computes a distribution-free central interval for the population median only when at least six observations are available. At ten observations the selected interval uses ranks 2–9 with 97.8516% coverage; at six observations it uses the minimum and maximum with 96.875% coverage. The interval assumes independent, identically distributed continuous observations from one common population. The report does not calculate p95.

Successful samples are paired by randomized block for both square preview/final and landscape/portrait profiles. Each metric reports its own paired count, block list, difference and ratio summaries, and median uncertainty interval when the sample count supports one. Raw sample sidecars remain authoritative; reports link to each sidecar instead of copying its observations.

The report creates one contact sheet per workload for designated block 1. Each planned profile has a tile, with labeled placeholders for unavailable outputs. The report links to the original sample sidecars, generated artifacts, and contact sheets. Serial correlation, thermal drift, and interrupted execution can weaken interval assumptions. Image quality remains unscored; review the contact sheets and artifacts directly.

Contact sheets are written under the run’s `reports/contact-sheets` directory with the project’s Pillow dependency. If a designated artifact is missing, outside the output root, or cannot be decoded, the sheet shows a placeholder and the report records the sample and reason.

## 7. Commands

Preflight the candidate and collect a read-only inventory for the measurement host:

```sh
./.venv/bin/python -m media_generation candidate verify \
  --declaration /absolute/path/candidate.json \
  --trusted-evidence /absolute/path/trusted-evidence.json \
  --engine-backend stable-diffusion-cpp

./.venv/bin/python -m media_generation inventory \
  --output /absolute/path/preflight/inventory \
  --manifest /absolute/path/inventory-manifest.json \
  --hash-components
```

Start a new run. The command executes the pilot only after every planned cell passes admission, then pauses before measured repetitions. Add `--inventory-manifest` only when its policy explicitly enables device queries:

```sh
./.venv/bin/python -m media_generation measure run \
  --plan /absolute/path/measurement-plan.json \
  --run-data-dir /absolute/path/measurement-run-data \
  --db /absolute/path/generation.sqlite \
  --output-dir /absolute/path/measurement-artifacts \
  --inventory-report /absolute/path/preflight/inventory/inventory.json \
  --admission-policy /absolute/path/admission-policy.json \
  --engine-backend stable-diffusion-cpp \
  --engine-candidate /absolute/path/candidate.json \
  --engine-trusted-evidence /absolute/path/trusted-evidence.json
```

After reviewing the pilot report and approving continuation, resume on the same boot with the same database, output directory, candidate, and admission evidence:

If the run used `--inventory-manifest`, pass the same path to `measure resume`. The run manifest records the path and resume rejects a different one.

```sh
./.venv/bin/python -m media_generation measure resume \
  --run-id RUN_ID \
  --run-data-dir /absolute/path/measurement-run-data \
  --db /absolute/path/generation.sqlite \
  --output-dir /absolute/path/measurement-artifacts \
  --inventory-report /absolute/path/preflight/inventory/inventory.json \
  --admission-policy /absolute/path/admission-policy.json \
  --engine-backend stable-diffusion-cpp \
  --engine-candidate /absolute/path/candidate.json \
  --engine-trusted-evidence /absolute/path/trusted-evidence.json \
  --continue-after-pilot
```

Build the report and contact sheets from a saved run:

```sh
./.venv/bin/python -m media_generation measure report \
  --run-id RUN_ID \
  --run-data-dir /absolute/path/measurement-run-data \
  --db /absolute/path/generation.sqlite \
  --output-dir /absolute/path/measurement-artifacts
```

These commands document the opt-in interface. They do not authorize or start physical accelerator execution. Before each sample, the runner compares recorded artifact bytes plus an allowance for the next image with the 1 GiB limit. If the actual artifact exceeds the estimate, the report records the overrun and the runner stops before authorizing another sample. Existing artifacts are never deleted to fit the budget.
