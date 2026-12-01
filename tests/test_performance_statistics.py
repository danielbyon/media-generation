from media_generation.performance_statistics import summarize_metrics


def test_summary_uses_inclusive_quartiles_and_reports_count() -> None:
    summaries = summarize_metrics({"latency_seconds": [1, 2, 3, 4]})

    summary = summaries["latency_seconds"]
    assert summary.count == 4
    assert summary.median == 2.5
    assert summary.q1 == 1.75
    assert summary.q3 == 3.25
    assert summary.iqr == 1.5
    assert summary.median_confidence_interval is None


def test_summary_reports_minimum_maximum_and_empty_metric_bounds() -> None:
    summaries = summarize_metrics(
        {
            "latency_seconds": [4, 1, 3, 2],
            "missing_metric": [],
        }
    )

    assert summaries["latency_seconds"].minimum == 1
    assert summaries["latency_seconds"].maximum == 4
    assert summaries["latency_seconds"].count == 4
    assert summaries["missing_metric"].count == 0
    assert summaries["missing_metric"].minimum is None
    assert summaries["missing_metric"].maximum is None


def test_summary_uses_narrowest_exact_central_median_intervals() -> None:
    samples = list(range(1, 11))
    summaries = summarize_metrics(
        {
            "successful_duration_seconds": samples,
            "failure_attempt_duration_seconds": samples[:6],
        }
    )

    successful = summaries["successful_duration_seconds"]
    assert successful.count == 10
    assert successful.median_confidence_interval is not None
    assert successful.median_confidence_interval.lower == 2
    assert successful.median_confidence_interval.upper == 9
    assert successful.median_confidence_interval.lower_rank == 2
    assert successful.median_confidence_interval.upper_rank == 9
    assert successful.median_confidence_interval.coverage_percent == 97.8515625

    failure_attempts = summaries["failure_attempt_duration_seconds"]
    assert failure_attempts.count == 6
    assert failure_attempts.median_confidence_interval is not None
    assert failure_attempts.median_confidence_interval.lower == 1
    assert failure_attempts.median_confidence_interval.upper == 6
    assert failure_attempts.median_confidence_interval.lower_rank == 1
    assert failure_attempts.median_confidence_interval.upper_rank == 6
    assert failure_attempts.median_confidence_interval.coverage_percent == 96.875


def test_summary_omits_median_interval_when_95_percent_is_unattainable() -> None:
    summary = summarize_metrics({"latency_seconds": [1, 2, 3, 4, 5]})[
        "latency_seconds"
    ]

    assert summary.count == 5
    assert summary.median_confidence_interval is None
