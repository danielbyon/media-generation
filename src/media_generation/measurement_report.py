"""Build local summaries and contact sheets from durable sample records."""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from collections.abc import Mapping
from dataclasses import asdict
from pathlib import Path
from statistics import median

from .batch_execution import GenerationBatchService
from .measurement_runs import MeasurementError, MeasurementRunStore
from .performance_statistics import summarize_metrics

_TIMING_METRICS = (
    "queue_wait",
    "service_preparation",
    "supervised_backend_invocation",
    "output_validation_and_copy",
    "publisher_overhead",
    "end_to_end",
)
_FAILED_SAMPLE_STATUSES = {
    "failed",
    "timed_out",
    "deadline_termination_uncertain",
    "attention_required",
    "canceled",
}
_ATTENTION_STATUSES = {
    "record_missing",
    "record_invalid",
    "measurement_unavailable",
    "deadline_termination_uncertain",
    "attention_required",
}


def build_measurement_report(
    *,
    store: MeasurementRunStore,
    run_id: str,
    database_path: Path | None,
    output_directory: Path,
    create_contact_sheets: bool = True,
) -> dict[str, object]:
    """Combine persisted sample results without changing generation records."""
    manifest = store.load(run_id)
    plan = manifest.get("plan")
    if not isinstance(plan, dict):
        raise MeasurementError("frozen measurement plan is missing")
    plan_samples = plan.get("samples")
    if not isinstance(plan_samples, list):
        raise MeasurementError("frozen sample schedule is missing")
    records = store.list_samples(run_id)
    sample_metadata = {
        str(sample["sample_id"]): sample
        for sample in plan_samples
        if isinstance(sample, dict) and isinstance(sample.get("sample_id"), str)
    }
    status_counts = Counter(
        str(record.get("status", "unknown")) for record in records
    )
    record_issues = [
        {
            "sample_id": record.get("sample_id"),
            "status": record.get("status"),
            "record_error": record.get("record_error"),
        }
        for record in records
        if record.get("status") in {"record_missing", "record_invalid"}
    ]
    grouped: dict[str, dict[str, dict[str, list[float]]]] = defaultdict(
        lambda: {
            "successful_generation": {metric: [] for metric in _TIMING_METRICS},
            "failed_attempts": {metric: [] for metric in _TIMING_METRICS},
        }
    )
    sample_counts: Counter[tuple[str, str]] = Counter()
    planned_by_cell: dict[str, list[Mapping[str, object]]] = defaultdict(list)
    for metadata in sample_metadata.values():
        if metadata.get("sample_type") == "measurement":
            key = (
                f"{metadata.get('workload_id', 'unknown')}/"
                f"{metadata.get('profile_id', 'unknown')}"
            )
            planned_by_cell[key].append(metadata)
            grouped[key]
    unavailable_reasons: dict[
        tuple[str, str, str], Counter[str]
    ] = defaultdict(Counter)
    for record in records:
        sample_id = record.get("sample_id")
        metadata = sample_metadata.get(str(sample_id))
        if not isinstance(metadata, dict) or metadata.get("sample_type") != "measurement":
            continue
        workload_id = str(metadata.get("workload_id", "unknown"))
        profile_id = str(metadata.get("profile_id", "unknown"))
        category = (
            "successful_generation"
            if record.get("status") == "succeeded"
            else "failed_attempts"
            if record.get("status") in _FAILED_SAMPLE_STATUSES
            else None
        )
        if category is None:
            continue
        sample_counts[(f"{workload_id}/{profile_id}", category)] += 1
        target = grouped[f"{workload_id}/{profile_id}"][category]
        timings = record.get("timings_seconds")
        reasons = record.get("metric_unavailable_reasons")
        for metric in _TIMING_METRICS:
            value = timings.get(metric) if isinstance(timings, Mapping) else None
            if (
                isinstance(value, (int, float))
                and not isinstance(value, bool)
                and math.isfinite(float(value))
                and value >= 0
            ):
                target[metric].append(float(value))
            else:
                reason = (
                    reasons.get(metric)
                    if isinstance(reasons, Mapping)
                    and isinstance(reasons.get(metric), str)
                    else "metric_not_recorded"
                )
                unavailable_reasons[(f"{workload_id}/{profile_id}", category, metric)][
                    str(reason)
                ] += 1

    statistics: dict[str, dict[str, object]] = {}
    planned_cells_without_observations: list[str] = []
    for key, outcome_groups in sorted(grouped.items()):
        successful_count = sample_counts[(key, "successful_generation")]
        failed_count = sample_counts[(key, "failed_attempts")]
        completed_count = successful_count + failed_count
        if completed_count == 0:
            planned_cells_without_observations.append(key)
        statistics[key] = {}
        for outcome, metrics in outcome_groups.items():
            summarized: dict[str, object] = {}
            for name, summary in summarize_metrics(metrics).items():
                metric_summary = asdict(summary)
                reasons = unavailable_reasons[(key, outcome, name)]
                if (
                    outcome == "successful_generation"
                    and successful_count == 0
                ):
                    reason = (
                        "no_completed_observations"
                        if completed_count == 0
                        else "no_successful_generation_observations"
                    )
                    reasons[reason] = (
                        len(planned_by_cell[key])
                        if completed_count == 0
                        else failed_count
                    )
                metric_summary["unavailable_reasons"] = dict(sorted(reasons.items()))
                summarized[name] = metric_summary
            statistics[key][outcome] = {
                "sample_count": sample_counts[(key, outcome)],
                "metrics": summarized,
            }

    batch_id = manifest.get("batch_id")
    batch_report: dict[str, object] | None = None
    batch_report_error: str | None = None
    if database_path is not None and isinstance(batch_id, str) and batch_id:
        try:
            batch_report = GenerationBatchService.report_database(database_path, batch_id)
        except Exception as error:
            batch_report_error = f"{type(error).__name__}: {error}"[:500]

    artifacts = []
    sample_references = []
    deadline_events = []
    for record in records:
        sample_id = record.get("sample_id")
        artifact_value = record.get("artifact")
        artifact_path = (
            artifact_value.get("path")
            if isinstance(artifact_value, Mapping)
            and isinstance(artifact_value.get("path"), str)
            else None
        )
        sample_references.append(
            {
                "sample_id": sample_id,
                "sidecar_path": str(store.sample_path(run_id, str(sample_id))),
                "artifact_path": artifact_path,
            }
        )
        if record.get("deadline_triggered") is True:
            deadline_events.append(
                {
                    "sample_id": record.get("sample_id"),
                    "status": record.get("status"),
                    "deadline_reason": record.get("deadline_reason"),
                    "deadline_detection_delay_seconds": record.get(
                        "deadline_detection_delay_seconds"
                    ),
                    "termination_overrun_seconds": record.get(
                        "termination_overrun_seconds"
                    ),
                    "termination_proven": record.get("termination_proven"),
                    "process_group_terminated": record.get(
                        "process_group_terminated"
                    ),
                }
            )
        artifact = record.get("artifact")
        if not isinstance(artifact, dict):
            continue
        metadata = sample_metadata.get(str(record.get("sample_id")), {})
        artifacts.append(
            {
                "sample_id": record.get("sample_id"),
                "sample_type": metadata.get("sample_type"),
                "workload_id": metadata.get("workload_id"),
                "profile_id": metadata.get("profile_id"),
                "status": record.get("status"),
                **artifact,
            }
        )

    contact_sheets: dict[str, object] = {"status": "not_requested", "sheets": []}
    if create_contact_sheets:
        try:
            contact_sheets = _create_contact_sheets(
                store=store,
                run_id=run_id,
                records=records,
                sample_metadata=sample_metadata,
                plan=plan,
                output_directory=output_directory,
            )
        except OSError as error:
            contact_sheets = {
                "status": "unavailable",
                "reason": f"contact_sheet_write_failed: {error}"[:500],
                "sheets": [],
            }

    attention_required = bool(record_issues) or any(
        status in _ATTENTION_STATUSES for status in status_counts
    ) or batch_report_error is not None or manifest.get("run_status") in {
        "attention_required",
        "measurement_unavailable",
        "pilot_review_required",
        "pilot_threshold_exceeded",
        "artifact_allowance_exceeded",
        "artifact_size_unavailable",
    }
    if isinstance(batch_report, dict) and batch_report.get("requires_attention") is True:
        attention_required = True
    return {
        "schema": "media-generation.measurement-report",
        "schema_version": 1,
        "run_id": run_id,
        "run_status": manifest.get("run_status", "unknown"),
        "created_at": manifest.get("created_at"),
        "run_started_monotonic_ns": manifest.get("run_started_monotonic_ns"),
        "run_deadline_monotonic_ns": manifest.get("run_deadline_monotonic_ns"),
        "boot_id": manifest.get("boot_id"),
        "attempt_budget_seconds": plan.get("attempt_budget_seconds"),
        "pilot_sample_limit_seconds": plan.get("pilot_sample_limit_seconds"),
        "run_budget_seconds": plan.get("run_budget_seconds"),
        "artifact_limit_bytes": plan.get("artifact_limit_bytes"),
        "artifact_bytes": manifest.get("artifact_bytes", 0),
        "artifact_limit_overrun_bytes": manifest.get("artifact_limit_overrun_bytes", 0),
        "storage_budget_check": manifest.get("storage_budget_check"),
        "admission_preflight": manifest.get("admission_preflight"),
        "status_counts": dict(sorted(status_counts.items())),
        "record_issues": record_issues,
        "deadline_events": deadline_events,
        "pilot_gate": manifest.get("pilot_gate"),
        "statistics": statistics,
        "planned_cells_without_observations": planned_cells_without_observations,
        "sample_references": sample_references,
        "paired_block_comparisons": _paired_block_comparisons(
            plan=plan,
            records=records,
            sample_metadata=sample_metadata,
        ),
        "preview_final_comparisons": _preview_final_comparisons(
            plan=plan,
            records=records,
            sample_metadata=sample_metadata,
        ),
        "statistical_method": {
            "quartiles": "inclusive linear interpolation",
            "median_interval": "narrowest central order-statistic interval with at least 95% exact coverage",
            "interval_assumptions": "independent and identically distributed continuous observations from one common population",
            "minimum_interval_sample_count": 6,
            "successful_and_failed_attempts": "summarized separately",
            "paired_comparisons": "within-block differences and ratios; exact median intervals where supported",
        },
        "resource_snapshot_limits": {
            "source": "read-only inventory, system load, and opt-in bounded vendor queries",
            "duration_unit": "milliseconds",
            "memory_unit": "each observation records its unit",
            "system_load": "1, 5, and 15 minute averages when supported",
            "temperature": "per-device observation or explicit unavailable reason",
            "power": "per-device observation or explicit unavailable reason",
            "energy": "not sampled",
            "gpu_utilization": "per-device observation or explicit unavailable reason",
            "device_query_policy": "enabled only by the supplied inventory manifest",
            "fallback": "no sysfs fallback",
        },
        "artifacts": artifacts,
        "contact_sheets": contact_sheets,
        "batch_report": batch_report,
        "batch_report_error": batch_report_error,
        "attention_required": attention_required,
    }


def _paired_block_comparisons(
    *,
    plan: Mapping[str, object],
    records: list[dict[str, object]],
    sample_metadata: Mapping[str, Mapping[str, object]],
) -> list[dict[str, object]]:
    """Summarize metric-specific differences within paired randomized blocks."""
    raw_profiles = plan.get("profiles")
    raw_samples = plan.get("samples")
    if not isinstance(raw_profiles, list) or not isinstance(raw_samples, list):
        return []
    profiles = [profile for profile in raw_profiles if isinstance(profile, Mapping)]
    dimensions = {
        str(profile.get("profile_id")): (profile.get("width"), profile.get("height"))
        for profile in profiles
    }
    square_preview = next(
        (profile_id for profile_id, size in dimensions.items() if size == (512, 512)),
        None,
    )
    square_final = next(
        (profile_id for profile_id, size in dimensions.items() if size == (1024, 1024)),
        None,
    )
    landscape = next(
        (
            profile_id
            for profile_id, (width, height) in dimensions.items()
            if isinstance(width, int) and isinstance(height, int) and width > height
        ),
        None,
    )
    portrait = next(
        (
            profile_id
            for profile_id, (width, height) in dimensions.items()
            if isinstance(width, int) and isinstance(height, int) and height > width
        ),
        None,
    )
    pairs = [
        ("square_preview_final", square_preview, square_final),
        ("landscape_portrait", landscape, portrait),
    ]
    pairs = [item for item in pairs if item[1] is not None and item[2] is not None]

    records_by_cell: dict[tuple[str, str, int], dict[str, object]] = {}
    workloads: set[str] = set()
    for sample_id, metadata in sample_metadata.items():
        if (
            metadata.get("sample_type") != "measurement"
            or type(metadata.get("block_number")) is not int
        ):
            continue
        workload = str(metadata.get("workload_id", "unknown"))
        workloads.add(workload)
    for record in records:
        metadata = sample_metadata.get(str(record.get("sample_id")))
        if (
            not isinstance(metadata, Mapping)
            or metadata.get("sample_type") != "measurement"
            or type(metadata.get("block_number")) is not int
        ):
            continue
        key = (
            str(metadata.get("workload_id", "unknown")),
            str(metadata.get("profile_id", "unknown")),
            int(metadata["block_number"]),
        )
        records_by_cell[key] = record

    comparisons: list[dict[str, object]] = []
    metric_names = (*_TIMING_METRICS, "artifact_bytes")
    units = {metric: "seconds" for metric in _TIMING_METRICS}
    units["artifact_bytes"] = "bytes"
    for workload_id in sorted(workloads):
        for comparison_id, before_id, after_id in pairs:
            metrics: dict[str, object] = {}
            for metric in metric_names:
                differences: list[float] = []
                ratios: list[float] = []
                paired_blocks: list[int] = []
                block_numbers = sorted(
                    block
                    for workload, profile_id, block in records_by_cell
                    if workload == workload_id and profile_id == before_id
                )
                for block in block_numbers:
                    before = records_by_cell.get((workload_id, str(before_id), block))
                    after = records_by_cell.get((workload_id, str(after_id), block))
                    if (
                        before is None
                        or after is None
                        or before.get("status") != "succeeded"
                        or after.get("status") != "succeeded"
                    ):
                        continue
                    before_value = _metric_value(before, metric)
                    after_value = _metric_value(after, metric)
                    if before_value is None or after_value is None:
                        continue
                    differences.append(after_value - before_value)
                    if before_value > 0:
                        ratios.append(after_value / before_value)
                    paired_blocks.append(block)
                difference_summary = asdict(
                    summarize_metrics({"difference": differences})["difference"]
                )
                ratio_summary = asdict(summarize_metrics({"ratio": ratios})["ratio"])
                metrics[metric] = {
                    "unit": units[metric],
                    "paired_count": len(differences),
                    "paired_blocks": paired_blocks,
                    "difference_summary": difference_summary,
                    "ratio_count": len(ratios),
                    "ratio_summary": ratio_summary,
                }
            comparisons.append(
                {
                    "comparison_id": comparison_id,
                    "workload_id": workload_id,
                    "before_profile_id": before_id,
                    "before_dimensions": {
                        "width": dimensions[str(before_id)][0],
                        "height": dimensions[str(before_id)][1],
                    },
                    "after_profile_id": after_id,
                    "after_dimensions": {
                        "width": dimensions[str(after_id)][0],
                        "height": dimensions[str(after_id)][1],
                    },
                    "metrics": metrics,
                }
            )
    return comparisons


def _metric_value(record: Mapping[str, object], metric: str) -> float | None:
    """Return one finite non-negative raw observation from a sample sidecar."""
    if metric == "artifact_bytes":
        value = record.get(metric)
    else:
        timings = record.get("timings_seconds")
        value = timings.get(metric) if isinstance(timings, Mapping) else None
    if (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(float(value))
        and value >= 0
    ):
        return float(value)
    return None


def _preview_final_comparisons(
    *,
    plan: Mapping[str, object],
    records: list[dict[str, object]],
    sample_metadata: Mapping[str, Mapping[str, object]],
) -> list[dict[str, object]]:
    """Compare paired 512-square preview and 1024-square final samples."""
    raw_profiles = plan.get("profiles")
    if not isinstance(raw_profiles, list):
        return []
    profile_by_size = {
        (profile.get("width"), profile.get("height")): str(profile.get("profile_id"))
        for profile in raw_profiles
        if isinstance(profile, Mapping)
    }
    preview_id = profile_by_size.get((512, 512))
    final_id = profile_by_size.get((1024, 1024))
    if preview_id is None or final_id is None:
        return []

    samples_by_cell: dict[tuple[str, str, int], dict[str, object]] = {}
    workload_ids: set[str] = set()
    for record in records:
        metadata = sample_metadata.get(str(record.get("sample_id")))
        if (
            not isinstance(metadata, Mapping)
            or metadata.get("sample_type") != "measurement"
            or type(metadata.get("block_number")) is not int
        ):
            continue
        workload_id = str(metadata.get("workload_id", "unknown"))
        profile_id = str(metadata.get("profile_id", "unknown"))
        workload_ids.add(workload_id)
        samples_by_cell[(workload_id, profile_id, int(metadata["block_number"]))] = record

    comparisons: list[dict[str, object]] = []
    for workload_id in sorted(workload_ids):
        duration_ratios: list[float] = []
        duration_deltas: list[float] = []
        artifact_ratios: list[float] = []
        artifact_deltas: list[float] = []
        paired_blocks: list[int] = []
        for block_number in sorted(
            number
            for workload, profile, number in samples_by_cell
            if workload == workload_id and profile == preview_id
        ):
            preview = samples_by_cell.get((workload_id, preview_id, block_number))
            final = samples_by_cell.get((workload_id, final_id, block_number))
            if (
                preview is None
                or final is None
                or preview.get("status") != "succeeded"
                or final.get("status") != "succeeded"
            ):
                continue
            preview_timings = preview.get("timings_seconds")
            final_timings = final.get("timings_seconds")
            preview_duration = (
                preview_timings.get("end_to_end")
                if isinstance(preview_timings, Mapping)
                else None
            )
            final_duration = (
                final_timings.get("end_to_end")
                if isinstance(final_timings, Mapping)
                else None
            )
            if (
                isinstance(preview_duration, (int, float))
                and not isinstance(preview_duration, bool)
                and preview_duration > 0
                and isinstance(final_duration, (int, float))
                and not isinstance(final_duration, bool)
                and final_duration >= 0
            ):
                duration_ratios.append(float(final_duration / preview_duration))
                duration_deltas.append(float(final_duration - preview_duration))
            preview_bytes = preview.get("artifact_bytes")
            final_bytes = final.get("artifact_bytes")
            if (
                type(preview_bytes) is int
                and preview_bytes > 0
                and type(final_bytes) is int
                and final_bytes >= 0
            ):
                artifact_ratios.append(final_bytes / preview_bytes)
                artifact_deltas.append(float(final_bytes - preview_bytes))
            paired_blocks.append(block_number)
        comparisons.append(
            {
                "workload_id": workload_id,
                "preview_profile_id": preview_id,
                "preview_dimensions": {"width": 512, "height": 512},
                "final_profile_id": final_id,
                "final_dimensions": {"width": 1024, "height": 1024},
                "paired_success_count": len(paired_blocks),
                "paired_blocks": paired_blocks,
                "median_final_to_preview_end_to_end_ratio": (
                    median(duration_ratios) if duration_ratios else None
                ),
                "median_end_to_end_delta_seconds": (
                    median(duration_deltas) if duration_deltas else None
                ),
                "median_final_to_preview_artifact_size_ratio": (
                    median(artifact_ratios) if artifact_ratios else None
                ),
                "median_artifact_size_delta_bytes": (
                    median(artifact_deltas) if artifact_deltas else None
                ),
                "quality_assessment": "not_measured; contact sheets support visual inspection",
            }
        )
    return comparisons


def _create_contact_sheets(
    *,
    store: MeasurementRunStore,
    run_id: str,
    records: list[dict[str, object]],
    sample_metadata: Mapping[str, Mapping[str, object]],
    plan: Mapping[str, object],
    output_directory: Path,
) -> dict[str, object]:
    """Render one designated-block sheet per workload with missing-output tiles."""
    try:
        from PIL import Image, ImageDraw
    except ImportError:
        return {"status": "unavailable", "reason": "pillow_not_installed", "sheets": []}

    output_root = Path(output_directory).expanduser().resolve()
    report_directory = store.run_directory(run_id) / "reports" / "contact-sheets"
    report_directory.mkdir(parents=True, exist_ok=True)
    record_by_id = {
        str(record.get("sample_id")): record
        for record in records
        if isinstance(record.get("sample_id"), str)
    }
    profiles = [
        profile
        for profile in plan.get("profiles", [])
        if isinstance(profile, Mapping)
    ]
    workloads = [
        str(workload.get("workload_id"))
        for workload in plan.get("workloads", [])
        if isinstance(workload, Mapping)
        and isinstance(workload.get("workload_id"), str)
    ]
    designated: dict[tuple[str, str], Mapping[str, object]] = {}
    for metadata in sample_metadata.values():
        if (
            metadata.get("sample_type") == "measurement"
            and metadata.get("block_number") == 1
        ):
            designated[(
                str(metadata.get("workload_id", "unknown")),
                str(metadata.get("profile_id", "unknown")),
            )] = metadata
    skipped: list[dict[str, object]] = []
    sheets: list[dict[str, object]] = []
    tile_width = 256
    image_height = 256
    label_height = 64
    padding = 12
    columns = 4
    designated_block_number = 1
    for workload_id in sorted(workloads):
        cards: list[object] = []
        tiles: list[dict[str, object]] = []
        for profile in profiles:
            profile_id = str(profile.get("profile_id", "unknown"))
            metadata = designated.get((workload_id, profile_id))
            sample_id = metadata.get("sample_id") if metadata is not None else None
            record = record_by_id.get(str(sample_id)) if sample_id is not None else None
            artifact = record.get("artifact") if record is not None else None
            raw_path = (
                artifact.get("path")
                if isinstance(artifact, Mapping)
                and isinstance(artifact.get("path"), str)
                else None
            )
            path: Path | None = None
            reason: str | None = None
            if record is None or record.get("status") != "succeeded":
                reason = "sample_not_completed"
            elif not isinstance(raw_path, str) or not raw_path:
                reason = "artifact_path_unavailable"
            else:
                try:
                    candidate_path = Path(raw_path).expanduser()
                    if not candidate_path.is_absolute():
                        candidate_path = output_root / candidate_path
                    path = candidate_path.resolve(strict=True)
                    path.relative_to(output_root)
                    if not path.is_file():
                        raise OSError("artifact path is not a file")
                except (OSError, RuntimeError, ValueError):
                    path = None
                    reason = "artifact_path_unavailable"
            card = Image.new(
                "RGB", (tile_width, image_height + label_height), "white"
            )
            draw = ImageDraw.Draw(card)
            if path is not None:
                try:
                    with Image.open(path) as image:
                        preview = image.convert("RGB")
                        preview.thumbnail(
                            (tile_width, image_height), Image.Resampling.LANCZOS
                        )
                        x = (tile_width - preview.width) // 2
                        y = (image_height - preview.height) // 2
                        card.paste(preview, (x, y))
                except Exception:
                    path = None
                    reason = "artifact_decode_failed"
            if path is None:
                draw.rectangle(
                    (0, 0, tile_width - 1, image_height - 1), fill="#eeeeee"
                )
                draw.text((8, 16), "OUTPUT UNAVAILABLE", fill="black")
                draw.text((8, 42), (reason or "artifact_unavailable")[:36], fill="black")
                skipped.append(
                    {"sample_id": sample_id, "reason": reason or "artifact_unavailable"}
                )
            label = (
                f"{profile_id} · block {designated_block_number}\n"
                f"{record.get('status', 'missing') if record else 'missing'} · "
                f"{str(sample_id or '')[:32]}"
            )
            draw.text((5, image_height + 5), label[:96], fill="black")
            cards.append(card)
            tiles.append(
                {
                    "sample_id": sample_id,
                    "profile_id": profile_id,
                    "block_number": designated_block_number,
                    "status": record.get("status", "record_missing") if record else "record_missing",
                    "artifact_path": raw_path,
                    "placeholder_reason": reason,
                }
            )
        if not profiles:
            continue
        rows = (len(cards) + columns - 1) // columns
        sheet = Image.new(
            "RGB",
            (
                padding + columns * (tile_width + padding),
                padding + rows * (image_height + label_height + padding),
            ),
            "#dedede",
        )
        for index, card in enumerate(cards):
            x = padding + (index % columns) * (tile_width + padding)
            y = padding + (index // columns) * (image_height + label_height + padding)
            sheet.paste(card, (x, y))
        path = report_directory / f"{workload_id}.png"
        sheet.save(path, format="PNG", optimize=True)
        sheets.append(
            {
                "workload_id": workload_id,
                "path": str(path.resolve()),
                "designated_block_number": designated_block_number,
                "sample_count": sum(tile["placeholder_reason"] is None for tile in tiles),
                "tile_count": len(tiles),
                "placeholder_count": sum(tile["placeholder_reason"] is not None for tile in tiles),
                "tiles": tiles,
            }
        )
    return {
        "status": "generated" if sheets else "no_planned_cells",
        "sheets": sheets,
        "skipped_artifacts": skipped,
    }
