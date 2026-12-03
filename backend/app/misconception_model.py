from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np


@lru_cache(maxsize=1)
def load_setfit_model(model_path: str) -> Any:
    path = Path(model_path)
    metadata_path = path / "mathmitra_model_metadata.json"
    if not path.is_dir() or not metadata_path.is_file():
        raise FileNotFoundError("The SetFit misconception model is unavailable.")

    import json
    from setfit import SetFitModel

    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    if (
        metadata.get("model") != "SetFit"
        or metadata.get("status") != "experimental_synthetic_demo"
        or metadata.get("training_source") != "synthetic-rule-generated only"
        or metadata.get("confidence_calibrated") is not False
    ):
        raise ValueError("The SetFit model metadata failed its provenance check.")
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
