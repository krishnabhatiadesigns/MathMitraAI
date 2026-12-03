import pytest

from ml.selective_prediction import calibrate_confidence_threshold


def test_calibration_selects_threshold_using_independent_groups() -> None:
    scores = [0.92] * 100 + [0.70] * 20 + [0.75] * 20
    expected_correct = [True] * 100 + [False] * 40
    group_ids = list(range(140))

    result = calibrate_confidence_threshold(
        scores,
        expected_correct,
        group_ids,
        target_precision=0.90,
        minimum_accepted_groups=30,
    )

    assert result.threshold == pytest.approx(0.92)
    assert result.accepted_groups == 100
    assert result.lower_precision_bound is not None
    assert result.lower_precision_bound >= 0.90


def test_calibration_abstains_when_precision_floor_is_not_supported() -> None:
    result = calibrate_confidence_threshold(
        [0.9] * 40,
        [index < 30 for index in range(40)],
        list(range(40)),
        target_precision=0.90,
        minimum_accepted_groups=30,
    )

    assert result.threshold is None


def test_calibration_counts_correlated_rows_as_one_conservative_group() -> None:
    result = calibrate_confidence_threshold(
        [0.95] * 40,
        [True] * 40,
        [0] * 40,
        minimum_accepted_groups=2,
    )

    assert result.calibration_groups == 1
    assert result.threshold is None


def test_calibration_rejects_mismatched_inputs() -> None:
    with pytest.raises(ValueError, match="equal non-zero lengths"):
        calibrate_confidence_threshold([0.8], [], [0])
