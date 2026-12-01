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
        if not isinstance(timings, dict):
            continue
        for metric in _TIMING_METRICS:
            value = timings.get(metric)
            if (
                isinstance(value, (int, float))
                and not isinstance(value, bool)
                and math.isfinite(float(value))
                and value >= 0
            ):
                target[metric].append(float(value))

    statistics: dict[str, object] = {}
    for key, outcome_groups in sorted(grouped.items()):
        statistics[key] = {
            outcome: {
                "sample_count": sample_counts[(key, outcome)],
                "metrics": {
                    name: asdict(summary)
                    for name, summary in summarize_metrics(metrics).items()
                },
            }
            for outcome, metrics in outcome_groups.items()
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
    deadline_events = []
    for record in records:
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
        "status_counts": dict(sorted(status_counts.items())),
        "record_issues": record_issues,
        "deadline_events": deadline_events,
        "pilot_gate": manifest.get("pilot_gate"),
        "statistics": statistics,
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
        },
        "resource_snapshot_limits": {
            "source": "read-only media-generation inventory collector",
            "duration_unit": "milliseconds",
            "memory_unit": "bytes",
            "temperature": "not provided by the current collector",
            "power_and_energy": "not provided by the current collector",
            "gpu_utilization": "not provided by the current collector",
        },
        "artifacts": artifacts,
        "contact_sheets": contact_sheets,
        "batch_report": batch_report,
        "batch_report_error": batch_report_error,
        "attention_required": attention_required,
    }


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
    output_directory: Path,
) -> dict[str, object]:
    """Render bounded previews for generated artifacts when Pillow is present."""
    try:
        from PIL import Image, ImageDraw
    except ImportError:
        return {"status": "unavailable", "reason": "pillow_not_installed", "sheets": []}

    output_root = Path(output_directory).expanduser().resolve()
    report_directory = store.run_directory(run_id) / "reports" / "contact-sheets"
    report_directory.mkdir(parents=True, exist_ok=True)
    grouped: dict[str, list[tuple[dict[str, object], Mapping[str, object], Path]]] = defaultdict(list)
    skipped: list[dict[str, object]] = []
    for record in records:
        artifact = record.get("artifact")
        sample_id = record.get("sample_id")
        metadata = sample_metadata.get(str(sample_id))
        if not isinstance(artifact, dict) or not isinstance(metadata, Mapping):
            continue
        raw_path = artifact.get("path")
        if not isinstance(raw_path, str) or not raw_path:
            skipped.append({"sample_id": sample_id, "reason": "artifact_path_unavailable"})
            continue
        try:
            candidate_path = Path(raw_path).expanduser()
            if not candidate_path.is_absolute():
                candidate_path = output_root / candidate_path
            path = candidate_path.resolve(strict=True)
            path.relative_to(output_root)
            if not path.is_file():
                raise OSError("artifact path is not a file")
        except (OSError, RuntimeError, ValueError):
            skipped.append({"sample_id": sample_id, "reason": "artifact_path_unavailable"})
            continue
        workload_id = str(metadata.get("workload_id", "unknown"))
        grouped[workload_id].append((record, metadata, path))

    sheets: list[dict[str, object]] = []
    tile_width = 256
    image_height = 256
    label_height = 52
    padding = 12
    columns = 4
    for workload_id, items in sorted(grouped.items()):
        cards: list[tuple[object, str]] = []
        for record, metadata, path in items:
            try:
                with Image.open(path) as image:
                    preview = image.convert("RGB")
                    preview.thumbnail((tile_width, image_height), Image.Resampling.LANCZOS)
                    card = Image.new("RGB", (tile_width, image_height + label_height), "white")
                    x = (tile_width - preview.width) // 2
                    y = (image_height - preview.height) // 2
                    card.paste(preview, (x, y))
                    label = (
                        f"{metadata.get('profile_id', 'unknown')} · "
                        f"{metadata.get('block_number') or metadata.get('sample_type')}\n"
                        f"{record.get('status', 'unknown')} · {record.get('sample_id', '')}"
                    )
                    ImageDraw.Draw(card).text((5, image_height + 5), label[:96], fill="black")
                    cards.append((card, str(record.get("sample_id", ""))))
            except Exception:
                skipped.append(
                    {"sample_id": record.get("sample_id"), "reason": "artifact_decode_failed"}
                )
        if not cards:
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
        for index, (card, _) in enumerate(cards):
            x = padding + (index % columns) * (tile_width + padding)
            y = padding + (index // columns) * (image_height + label_height + padding)
            sheet.paste(card, (x, y))
        path = report_directory / f"{workload_id}.png"
        sheet.save(path, format="PNG", optimize=True)
        sheets.append(
            {
                "workload_id": workload_id,
                "path": str(path.resolve()),
                "sample_count": len(cards),
            }
        )
    return {
        "status": "generated" if sheets else "no_artifacts",
        "sheets": sheets,
        "skipped_artifacts": skipped,
    }
