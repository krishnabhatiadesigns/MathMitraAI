import csv
import sys
from pathlib import Path

import numpy as np
import pytest

from backend.app import misconception_model
from ml.misconception_text import build_setfit_text
from ml.training.train_setfit_misconception_model import (
    DATA_PATH,
    grouped_holdout,
    load_synthetic_rows,
)


def test_setfit_text_contains_math_context_without_question_id() -> None:
    text = build_setfit_text(
        {
            "question_id": "frac-004",
            "educational_level": "middle",
            "curriculum_profile": "in-ncert-cbse",
            "topic": "adding-unlike-fractions",
            "operation_pattern": "add fractions",
            "question_prompt": "Add one half and one quarter.",
            "expected_answer": "3/4",
            "expected_reasoning": "Convert to fourths, then add numerators.",
            "student_response": "1/6",
            "student_work": "1+1 / 2+4 = 2/6",
            "ocr_hypothesis": "possible_wrong_operation_or_arithmetic_slip",
        }
    )

    assert "Math topic: adding-unlike-fractions." in text
    assert "Question: Add one half and one quarter." in text
    assert "Expected answer: 3/4." in text
    assert "Expected reasoning: Convert to fourths, then add numerators." in text
    assert "Student response: 1/6." in text
    assert "Student work: 1+1 / 2+4 = 2/6." in text
    assert "Transcription evidence:" in text
    assert "frac-004" not in text


def test_synthetic_dataset_has_reproducible_grouped_holdout() -> None:
    rows = load_synthetic_rows(DATA_PATH)

    train_indices, test_indices = grouped_holdout(rows)
    train_groups = {rows[index]["question_id"] for index in train_indices}
    test_groups = {rows[index]["question_id"] for index in test_indices}
    train_counts = {
        label: sum(rows[index]["error_category"] == label for index in train_indices)
        for label in {row["error_category"] for row in rows}
    }

    assert not train_groups & test_groups
    assert min(train_counts.values()) >= 2
    assert test_indices


def test_setfit_model_loading_checks_synthetic_provenance(
    tmp_path: Path,
    monkeypatch,
) -> None:
    metadata_path = tmp_path / "mathmitra_model_metadata.json"
    metadata_path.write_text(
        '{"model":"SetFit","status":"experimental_synthetic_demo",'
        '"training_source":"synthetic-rule-generated only",'
        '"confidence_calibrated":false}',
        encoding="utf-8",
    )

    class FakeSetFitModel:
        @classmethod
        def from_pretrained(cls, _path: str, *, local_files_only: bool) -> object:
            assert local_files_only is True
            return object()

    class FakeSetFitModule:
        SetFitModel = FakeSetFitModel

    monkeypatch.setitem(sys.modules, "setfit", FakeSetFitModule())
    misconception_model.load_setfit_model.cache_clear()
    try:
        assert misconception_model.load_setfit_model(str(tmp_path)) is not None
    finally:
        misconception_model.load_setfit_model.cache_clear()


def test_teacher_reviewed_model_requires_calibrated_abstention_metadata(
    tmp_path: Path,
) -> None:
    metadata_path = tmp_path / "mathmitra_model_metadata.json"
    metadata_path.write_text(
        '{"model":"SetFit","status":"teacher_reviewed_selective",'
        '"training_source":"teacher-reviewed","confidence_calibrated":false,'
        '"calibration_method":"independent_group_bonferroni_wilson_precision_floor",'
        '"abstention_policy":{"minimum_top_score":0.72,"target_precision":0.9,'
        '"confidence_level":0.95,'
        '"lower_precision_bound":0.91,"accepted_groups":40,'
        '"calibration_groups":40,"candidate_thresholds":1,'
        '"minimum_accepted_groups":30}}',
        encoding="utf-8",
    )

    metadata = misconception_model.load_setfit_model_metadata(str(tmp_path))

    assert metadata["status"] == "teacher_reviewed_selective"
    assert metadata["abstention_policy"]["minimum_top_score"] == 0.72


def test_teacher_reviewed_model_rejects_unmet_precision_bound(
    tmp_path: Path,
) -> None:
    metadata_path = tmp_path / "mathmitra_model_metadata.json"
    metadata_path.write_text(
        '{"model":"SetFit","status":"teacher_reviewed_selective",'
        '"training_source":"teacher-reviewed","confidence_calibrated":false,'
        '"calibration_method":"independent_group_bonferroni_wilson_precision_floor",'
        '"abstention_policy":{"minimum_top_score":0.72,"target_precision":0.9,'
        '"confidence_level":0.95,'
        '"lower_precision_bound":0.84,"accepted_groups":40,'
        '"calibration_groups":40,"candidate_thresholds":1,'
        '"minimum_accepted_groups":30}}',
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="invalid abstention policy"):
        misconception_model.load_setfit_model_metadata(str(tmp_path))


def test_predict_setfit_misconception_uses_top_class_score(monkeypatch) -> None:
    class FakeModel:
        labels = ["calculation error", "conceptual misunderstanding"]

        def predict_proba(self, texts: list[str]) -> np.ndarray:
            assert texts == ["student math context"]
            return np.array([[0.2, 0.8]])

    monkeypatch.setattr(
        misconception_model,
        "load_setfit_model",
        lambda _path: FakeModel(),
    )

    prediction = misconception_model.predict_setfit_misconception(
        "local-model",
        "student math context",
    )
    assert prediction[0] == "conceptual misunderstanding"
    assert prediction[1] == pytest.approx(0.8)
    assert prediction[2] == pytest.approx(0.6)


def test_training_rejects_non_synthetic_rows(tmp_path: Path) -> None:
    with DATA_PATH.open(newline="", encoding="utf-8") as source:
        reader = csv.DictReader(source)
        columns = list(reader.fieldnames or [])
        row = next(reader)
    row["source"] = "student"
    path = tmp_path / "not-synthetic.csv"
    with path.open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=columns)
        writer.writeheader()
        writer.writerow(row)

    with pytest.raises(ValueError, match="synthetic-rule-generated"):
        load_synthetic_rows(path)
