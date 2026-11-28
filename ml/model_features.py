import re

import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin


def _number(value):
    text = str(value).strip()
    if "/" in text:
        match = re.search(r"(-?\d+)\s*/\s*(-?\d+)", text)
        if match:
            return float(match.group(1)), float(match.group(2))
    match = re.search(r"-?\d+(?:\.\d+)?", text)
    if match:
        number = float(match.group())
        return number, 0.0
    return 0.0, 0.0


class MisconceptionFeatureEngineer(BaseEstimator, TransformerMixin):
    """Derive transparent features while retaining backend-compatible base columns."""

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        frame = pd.DataFrame(X).copy()

        for column in (
            "educational_level",
            "curriculum_profile",
            "topic",
            "question_id",
            "expected_answer",
            "student_response",
            "ocr_hypothesis",
            "operation_pattern",
            "question_template",
            "step_index",
        ):
            if column not in frame:
                frame[column] = "" if column not in ("step_index",) else 1

        topic = frame["topic"].fillna("").astype(str).str.lower()
        template = frame["question_template"].fillna("").astype(str)
        pattern = frame["operation_pattern"].fillna("").astype(str)
        operation = pattern.copy()
        operation = operation.mask(
            operation.eq("") & topic.str.contains("adding|unlike"),
            "add_fractions",
        )
        operation = operation.mask(
            operation.eq("") & topic.str.contains("equivalent"),
            "equivalent_fraction",
        )
        operation = operation.mask(
            operation.eq("") & topic.str.contains("linear|equation"),
            "solve_equation",
        )
        frame["operation_pattern"] = operation
        frame["question_template"] = template.mask(
            template.eq(""),
            topic,
        )

        expected_nums = [_number(value) for value in frame["expected_answer"]]
        response_nums = [_number(value) for value in frame["student_response"]]
        frame["expected_numerator"] = [pair[0] for pair in expected_nums]
        frame["expected_denominator"] = [pair[1] for pair in expected_nums]
        frame["response_numerator"] = [pair[0] for pair in response_nums]
        frame["response_denominator"] = [pair[1] for pair in response_nums]
        frame["numerator_delta"] = (
            frame["response_numerator"] - frame["expected_numerator"]
        )
        frame["denominator_delta"] = (
            frame["response_denominator"] - frame["expected_denominator"]
        )
        frame["same_denominator"] = (
            frame["response_denominator"] == frame["expected_denominator"]
        ).astype(int)
        frame["fraction_cross_product_delta"] = (
            frame["response_numerator"] * frame["expected_denominator"]
            - frame["expected_numerator"] * frame["response_denominator"]
        )
        frame["sign_flip"] = (
            frame["response_numerator"] * frame["expected_numerator"] < 0
        ).astype(int)

        frame["sign"] = (
            frame["response_numerator"] - frame["expected_numerator"]
        ).apply(lambda value: "-" if value < 0 else "+" if value > 0 else "0")
        frame["off_by_one"] = (
            (frame["response_numerator"] - frame["expected_numerator"]).abs() == 1
        ).astype(int)
        frame["response_length"] = (
            frame["student_response"].fillna("").astype(str).str.len()
        )
        frame["step_index"] = pd.to_numeric(
            frame["step_index"].replace("", 1),
            errors="coerce",
        ).fillna(1)
        frame["ocr_hypothesis"] = frame["ocr_hypothesis"].fillna("").astype(str)
        return frame
