from __future__ import annotations

import math
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np


def load_setfit_model_metadata(model_path: str) -> dict[str, Any]:
    path = Path(model_path)
    metadata_path = path / "mathmitra_model_metadata.json"
    if not path.is_dir() or not metadata_path.is_file():
        raise FileNotFoundError("The SetFit misconception model is unavailable.")

    import json

    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    if not isinstance(metadata, dict) or metadata.get("model") != "SetFit":
        raise ValueError("The SetFit model metadata failed its provenance check.")

    if (
        metadata.get("status") == "experimental_synthetic_demo"
        and metadata.get("training_source") == "synthetic-rule-generated only"
        and metadata.get("confidence_calibrated") is False
    ):
        return metadata

    if (
        metadata.get("status") != "teacher_reviewed_selective"
        or metadata.get("training_source") != "teacher-reviewed"
        or metadata.get("confidence_calibrated") is not False
        or metadata.get("calibration_method")
        != "independent_group_bonferroni_wilson_precision_floor"
    ):
        raise ValueError("The SetFit model metadata failed its provenance check.")

    policy = metadata.get("abstention_policy")
    if not isinstance(policy, dict):
        raise ValueError("The teacher-reviewed model is missing its abstention policy.")
    threshold = policy.get("minimum_top_score")
    target_precision = policy.get("target_precision")
    confidence_level = policy.get("confidence_level")
    lower_bound = policy.get("lower_precision_bound")
    accepted_groups = policy.get("accepted_groups")
    calibration_groups = policy.get("calibration_groups")
    candidate_thresholds = policy.get("candidate_thresholds")
    minimum_accepted_groups = policy.get("minimum_accepted_groups")
    if (
        not isinstance(threshold, (int, float))
        or isinstance(threshold, bool)
        or not math.isfinite(threshold)
        or not 0.0 <= threshold <= 1.0
        or not isinstance(target_precision, (int, float))
        or isinstance(target_precision, bool)
        or not math.isfinite(target_precision)
        or not 0.90 <= target_precision < 1.0
        or not isinstance(confidence_level, (int, float))
        or isinstance(confidence_level, bool)
        or not math.isfinite(confidence_level)
        or not 0.95 <= confidence_level < 1.0
        or not isinstance(lower_bound, (int, float))
        or isinstance(lower_bound, bool)
        or not math.isfinite(lower_bound)
        or not target_precision <= lower_bound <= 1.0
        or not isinstance(accepted_groups, int)
        or isinstance(accepted_groups, bool)
        or not isinstance(calibration_groups, int)
        or isinstance(calibration_groups, bool)
        or not isinstance(candidate_thresholds, int)
        or isinstance(candidate_thresholds, bool)
        or not isinstance(minimum_accepted_groups, int)
        or isinstance(minimum_accepted_groups, bool)
        or accepted_groups < minimum_accepted_groups
        or accepted_groups > calibration_groups
        or candidate_thresholds < 1
        or minimum_accepted_groups < 30
    ):
        raise ValueError("The teacher-reviewed model has an invalid abstention policy.")
    return metadata


@lru_cache(maxsize=1)
def load_setfit_model(model_path: str) -> Any:
    path = Path(model_path)
    from setfit import SetFitModel

    load_setfit_model_metadata(model_path)
    return SetFitModel.from_pretrained(str(path), local_files_only=True)


def predict_setfit_misconception(
    model_path: str,
    text: str,
) -> tuple[str, float, float]:
    model = load_setfit_model(model_path)
    labels = model.labels
    if not labels:
        raise ValueError("The SetFit model has no class labels.")

    probabilities = np.asarray(model.predict_proba([text]), dtype=float)
    if probabilities.ndim != 2 or probabilities.shape != (1, len(labels)):
        raise ValueError("The SetFit model returned an invalid probability matrix.")
    if not np.isfinite(probabilities).all():
        raise ValueError("The SetFit model returned non-finite class scores.")

    class_index = int(probabilities[0].argmax())
    top_score = float(probabilities[0, class_index])
    if len(labels) == 1:
        score_margin = top_score
    else:
        second_score = float(np.partition(probabilities[0], -2)[-2])
        score_margin = top_score - second_score
    return str(labels[class_index]), top_score, score_margin
