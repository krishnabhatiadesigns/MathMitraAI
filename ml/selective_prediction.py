from __future__ import annotations

import math
from dataclasses import dataclass
from statistics import NormalDist


@dataclass(frozen=True)
class ConfidenceThreshold:
    threshold: float | None
    calibration_groups: int
    accepted_groups: int
    correct_groups: int
    accepted_rows: int
    lower_precision_bound: float | None
    observed_group_precision: float | None
    candidate_thresholds: int


def _wilson_lower_bound(
    successes: int,
    trials: int,
    confidence_level: float,
) -> float:
    alpha = 1.0 - confidence_level
    z = NormalDist().inv_cdf(1.0 - alpha)
    proportion = successes / trials
    z_squared = z * z
    denominator = 1.0 + z_squared / trials
    center = proportion + z_squared / (2.0 * trials)
    margin = z * math.sqrt(
        proportion * (1.0 - proportion) / trials
        + z_squared / (4.0 * trials * trials)
    )
    return (center - margin) / denominator


def calibrate_confidence_threshold(
    scores: list[float],
    expected_correct: list[bool],
    group_ids: list[int],
    *,
    target_precision: float = 0.90,
    confidence_level: float = 0.95,
    minimum_accepted_groups: int = 30,
) -> ConfidenceThreshold:
    if (
        not scores
        or len(scores) != len(expected_correct)
        or len(scores) != len(group_ids)
    ):
        raise ValueError(
            "Scores, correctness labels, and group IDs must have equal non-zero lengths."
        )
    if not 0.0 < target_precision < 1.0:
        raise ValueError("target_precision must be between zero and one.")
    if not 0.0 < confidence_level < 1.0:
        raise ValueError("confidence_level must be between zero and one.")
    if minimum_accepted_groups < 1:
        raise ValueError("minimum_accepted_groups must be positive.")
    if any(not math.isfinite(score) or not 0.0 <= score <= 1.0 for score in scores):
        raise ValueError("All confidence scores must be finite values between zero and one.")
    if any(not isinstance(correct, bool) for correct in expected_correct):
        raise ValueError("Correctness labels must be booleans.")
    if any(
        not isinstance(group_id, int)
        or isinstance(group_id, bool)
        or group_id < 0
        for group_id in group_ids
    ):
        raise ValueError("Group IDs must be non-negative.")

    grouped: dict[int, tuple[float, bool, int]] = {}
    for score, correct, group_id in zip(
        scores,
        expected_correct,
        group_ids,
        strict=True,
    ):
        prior = grouped.get(group_id)
        if prior is None:
            grouped[group_id] = (score, correct, 1)
        else:
            grouped[group_id] = (
                min(prior[0], score),
                prior[1] and correct,
                prior[2] + 1,
            )

    thresholds = sorted({score for score, _, _ in grouped.values()})
    adjusted_confidence = 1.0 - (1.0 - confidence_level) / len(thresholds)
    for threshold in thresholds:
        accepted = [
            (all_scores, all_correct, row_count)
            for all_scores, all_correct, row_count in grouped.values()
            if all_scores >= threshold
        ]
        if len(accepted) < minimum_accepted_groups:
            continue
        correct_groups = sum(all_correct for _, all_correct, _ in accepted)
        lower_bound = _wilson_lower_bound(
            correct_groups,
            len(accepted),
            adjusted_confidence,
        )
        if lower_bound >= target_precision:
            accepted_rows = sum(row_count for _, _, row_count in accepted)
            return ConfidenceThreshold(
                threshold=threshold,
                calibration_groups=len(grouped),
                accepted_groups=len(accepted),
                correct_groups=correct_groups,
                accepted_rows=accepted_rows,
                lower_precision_bound=lower_bound,
                observed_group_precision=correct_groups / len(accepted),
                candidate_thresholds=len(thresholds),
            )

    return ConfidenceThreshold(
        threshold=None,
        calibration_groups=len(grouped),
        accepted_groups=0,
        correct_groups=0,
        accepted_rows=0,
        lower_precision_bound=None,
        observed_group_precision=None,
        candidate_thresholds=len(thresholds),
    )
