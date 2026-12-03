from __future__ import annotations

import sys
from pathlib import Path
from types import ModuleType

import numpy as np

from backend.app.misconception_model import load_setfit_model_metadata
from ml.teacher_labeled_misconceptions import ERROR_CATEGORIES
from ml.training.train_teacher_reviewed_setfit_model import (
    train_teacher_reviewed_model,
)


def _review_rows(prefix: str, count: int) -> list[dict[str, str]]:
    labels = sorted(ERROR_CATEGORIES)[:3]
    return [
        {
            "sample_id": f"{prefix}-sample-{index}",
            "learner_group_id": f"{prefix}-learner-{index}",
            "educational_level": "middle",
            "curriculum_profile": "in-ncert-cbse",
            "topic": "fractions",
            "question_id": f"{prefix}-question-{index}",
            "question_prompt": "Solve the fraction problem.",
            "expected_answer": f"answer={labels[index % len(labels)]}",
            "expected_reasoning": "Use a common denominator.",
            "student_response": f"response-{index}",
            "student_work": "Show each calculation step.",
            "error_category": labels[index % len(labels)],
            "evidence_quality": "high",
            "source": "teacher-reviewed",
            "teacher_reviewed": "yes",
            "permission_confirmed": "yes",
            "deidentified": "yes",
            "reviewer_id": "reviewer-pseudonym",
            "reviewed_at": "2026-12-01",
        }
        for index in range(count)
    ]


def test_training_writes_only_a_group_calibrated_teacher_model(
    tmp_path: Path,
    monkeypatch,
) -> None:
    class FakeDataset:
        @classmethod
        def from_dict(cls, data: dict[str, object]) -> dict[str, object]:
            return data

    class FakeSetFitModel:
        def __init__(self, labels: list[str]) -> None:
            self.labels = labels

        @classmethod
        def from_pretrained(cls, _name: str, *, labels: list[str]):
            return cls(labels)

        def predict_proba(self, texts: list[str]) -> np.ndarray:
            probabilities = np.empty((len(texts), len(self.labels)))
            for row_index, text in enumerate(texts):
                expected_answer = text.split("Expected answer: answer=", 1)[1].split(
                    ".",
                    1,
                )[0]
                predicted_label = expected_answer.removeprefix("answer=")
                probabilities[row_index] = [
                    0.99 if label == predicted_label else 0.005
                    for label in self.labels
                ]
            return probabilities

        def save_pretrained(self, output_path: str) -> None:
            path = Path(output_path)
            path.mkdir()
            path.joinpath("model.bin").write_bytes(b"test model only")

    class FakeTrainingArguments:
        def __init__(self, **_kwargs: object) -> None:
            pass

    class FakeTrainer:
        def __init__(self, **_kwargs: object) -> None:
            pass

        def train(self) -> None:
            pass

    datasets_module = ModuleType("datasets")
    datasets_module.Dataset = FakeDataset
    setfit_module = ModuleType("setfit")
    setfit_module.SetFitModel = FakeSetFitModel
    setfit_module.Trainer = FakeTrainer
    setfit_module.TrainingArguments = FakeTrainingArguments
    monkeypatch.setitem(sys.modules, "datasets", datasets_module)
    monkeypatch.setitem(sys.modules, "setfit", setfit_module)

    metadata = train_teacher_reviewed_model(
        _review_rows("training", 18),
        _review_rows("calibration", 40),
        backbone_name="minilm",
        settings_name="standard",
        output_dir=tmp_path / "teacher-reviewed-model",
    )

    saved_metadata = load_setfit_model_metadata(
        str(tmp_path / "teacher-reviewed-model")
    )
    assert metadata["status"] == "teacher_reviewed_selective"
    assert saved_metadata["training_source"] == "teacher-reviewed"
    assert saved_metadata["abstention_policy"]["accepted_groups"] == 40
