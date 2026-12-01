"""Summarize performance samples without combining different outcomes.

Successful-run durations measure completed work. Failure-attempt durations
measure time spent on attempts that ended in failure. Give each a separate
metric name and sample sequence.
"""

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from math import comb


@dataclass(frozen=True, slots=True)
class MedianConfidenceInterval:
    """Exact central order-statistic interval for a population median.

    Ranks are one-based positions in the sorted sample. Coverage is reported
    as a percentage.
    """

    lower: float
    upper: float
    lower_rank: int
    upper_rank: int
    coverage_percent: float


@dataclass(frozen=True, slots=True)
class MetricSummary:
    """Summary statistics and sample count for one metric."""

    count: int
    minimum: float | None
    maximum: float | None
    median: float | None
    q1: float | None
    q3: float | None
    iqr: float | None
    median_confidence_interval: MedianConfidenceInterval | None


def _inclusive_quantile(values: tuple[float, ...], probability: float) -> float:
    """Interpolate at the inclusive quantile position ``(n - 1) * p``."""

    position = (len(values) - 1) * probability
    lower_index = int(position)
    upper_index = min(lower_index + 1, len(values) - 1)
    fraction = position - lower_index
    lower_value = values[lower_index]
    upper_value = values[upper_index]
    return lower_value + fraction * (upper_value - lower_value)


def _median_confidence_interval(
    values: tuple[float, ...],
) -> MedianConfidenceInterval | None:
    """Find the narrowest central interval with at least 95% exact coverage."""

    count = len(values)
    for lower_rank in range((count + 1) // 2, 0, -1):
        upper_rank = count - lower_rank + 1
        covered_outcomes = sum(
            comb(count, below_median)
            for below_median in range(lower_rank, upper_rank)
        )
        total_outcomes = 1 << count
        if covered_outcomes * 100 < 95 * total_outcomes:
            continue
        return MedianConfidenceInterval(
            lower=values[lower_rank - 1],
            upper=values[upper_rank - 1],
            lower_rank=lower_rank,
            upper_rank=upper_rank,
            coverage_percent=100 * covered_outcomes / total_outcomes,
        )
    return None


def summarize_metrics(
    metrics: Mapping[str, Iterable[float]],
) -> dict[str, MetricSummary]:
    """Summarize each metric independently.

    Quartiles use inclusive linear interpolation. The median interval is the
    narrowest central order-statistic interval with at least 95% exact,
    distribution-free coverage. Interpret it only for independent and
    identically distributed (iid), continuous observations from one common
    population. Its reported ranks are one-based, and coverage is a percentage.
    Metrics with fewer than six observations have no interval.
    """

    summaries: dict[str, MetricSummary] = {}
    for name, samples in metrics.items():
        values = tuple(sorted(float(sample) for sample in samples))
        if not values:
            summaries[name] = MetricSummary(
                0, None, None, None, None, None, None, None
            )
            continue

        q1 = _inclusive_quantile(values, 0.25)
        median = _inclusive_quantile(values, 0.5)
        q3 = _inclusive_quantile(values, 0.75)
        summaries[name] = MetricSummary(
            count=len(values),
            minimum=values[0],
            maximum=values[-1],
            median=median,
            q1=q1,
            q3=q3,
            iqr=q3 - q1,
            median_confidence_interval=_median_confidence_interval(values),
        )
    return summaries
