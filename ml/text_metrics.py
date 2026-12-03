import re
from collections import Counter

import numpy as np


def normalize_answer(text: str) -> str:
    return " ".join(text.casefold().split())


def token_f1(prediction: str, reference: str) -> float:
    prediction_tokens = re.findall(r"\w+|[^\w\s]", prediction.casefold())
    reference_tokens = re.findall(r"\w+|[^\w\s]", reference.casefold())
    if not prediction_tokens or not reference_tokens:
        return float(not prediction_tokens and not reference_tokens)
    overlap = sum(
        (Counter(prediction_tokens) & Counter(reference_tokens)).values()
    )
    precision = overlap / len(prediction_tokens)
    recall = overlap / len(reference_tokens)
    return 2 * precision * recall / (precision + recall) if overlap else 0.0


def answer_metrics(
    predictions: list[str],
    references: list[str],
) -> dict[str, float]:
    if not references or len(predictions) != len(references):
        raise ValueError("Predictions and references must be non-empty and aligned.")
    return {
        "exact_match": float(
            np.mean(
                [
                    normalize_answer(prediction) == normalize_answer(reference)
                    for prediction, reference in zip(predictions, references)
                ]
            )
        ),
        "mean_token_f1": float(
            np.mean(
                [
                    token_f1(prediction, reference)
                    for prediction, reference in zip(predictions, references)
                ]
            )
        ),
    }
