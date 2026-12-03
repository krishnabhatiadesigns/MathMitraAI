import csv
from pathlib import Path

import pytest

from ml.teacher_labeled_misconceptions import (
    REQUIRED_FIELDS,
    grouped_cross_validation_splits,
    leakage_safe_group_ids,
    load_teacher_reviewed_rows,
    require_disjoint_review_groups,
)
from ml.training.validate_teacher_reviewed_misconceptions import (
    summarize_teacher_reviewed_data,
)
from ml.training.train_teacher_reviewed_setfit_model import (
    train_teacher_reviewed_model,
)


def _reviewed_rows() -> list[dict[str, str]]:
    rows = []
    labels = (
        "calculation error",
        "conceptual misunderstanding",
        "misreading the question",
    )
    for label_index, label in enumerate(labels):
        for sample_index in range(3):
            rows.append(
                {
                    "sample_id": f"sample-{label_index}-{sample_index}",
                    "learner_group_id": f"learner-{label_index}-{sample_index}",
                    "educational_level": "middle",
                    "curriculum_profile": "in-ncert-cbse",
                    "topic": "fractions",
                    "question_id": f"question-{label_index}-{sample_index}",
                    "question_prompt": "Add one half and one quarter.",
                    "expected_answer": "3/4",
                    "expected_reasoning": "Use denominator 4, then add 2/4 and 1/4.",
                    "student_response": f"{sample_index + 1}/6",
                    "student_work": "I added the numerators and denominators.",
                    "error_category": label,
                    "evidence_quality": "high",
                    "source": "teacher-reviewed",
                    "teacher_reviewed": "yes",
                    "permission_confirmed": "yes",
                    "deidentified": "yes",
                    "reviewer_id": "reviewer-01",
                    "reviewed_at": "2026-12-01",
                }
            )
    return rows


def _write_rows(path: Path, rows: list[dict[str, str]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=sorted(REQUIRED_FIELDS))
        writer.writeheader()
        writer.writerows(rows)


def test_loader_accepts_only_complete_teacher_reviewed_rows(tmp_path: Path) -> None:
    path = tmp_path / "teacher-reviewed.csv"
    rows = _reviewed_rows()
    _write_rows(path, rows)

    loaded = load_teacher_reviewed_rows(path)

    assert len(loaded) == len(rows)
    assert loaded[0]["teacher_reviewed"] == "yes"


def test_training_and_calibration_templates_share_the_required_schema() -> None:
    dataset_dir = Path(__file__).parent / "datasets"
    with (dataset_dir / "teacher_labeled_misconceptions.csv").open(
        encoding="utf-8"
    ) as training_file:
        training_header = next(csv.reader(training_file))
    with (dataset_dir / "teacher_labeled_misconceptions_calibration.csv").open(
        encoding="utf-8"
    ) as calibration_file:
        calibration_header = next(csv.reader(calibration_file))

    assert training_header == calibration_header
    assert REQUIRED_FIELDS <= set(training_header)


def test_summary_reports_label_and_group_support() -> None:
    summary = summarize_teacher_reviewed_data(_reviewed_rows())

    assert summary["rows"] == 9
    assert summary["independent_learner_question_groups"] == 9
    assert summary["benchmark_ready"] is True
    assert summary["independent_groups_per_label"] == {
        "calculation error": 3,
        "conceptual misunderstanding": 3,
        "misreading the question": 3,
    }


def test_loader_rejects_synthetic_examples(tmp_path: Path) -> None:
    path = tmp_path / "synthetic.csv"
    rows = _reviewed_rows()
    rows[0]["source"] = "synthetic-rule-generated"
    _write_rows(path, rows)

    with pytest.raises(ValueError, match="source='teacher-reviewed'"):
        load_teacher_reviewed_rows(path)


@pytest.mark.parametrize("field", ["permission_confirmed", "deidentified"])
def test_loader_rejects_unconfirmed_privacy_requirements(
    tmp_path: Path,
    field: str,
) -> None:
    path = tmp_path / "not-cleared.csv"
    rows = _reviewed_rows()
    rows[0][field] = "no"
    _write_rows(path, rows)

    with pytest.raises(ValueError, match=field):
        load_teacher_reviewed_rows(path)


def test_loader_rejects_conflicting_labels_for_same_response(tmp_path: Path) -> None:
    path = tmp_path / "conflicting.csv"
    rows = _reviewed_rows()
    rows[1].update(
        {
            "learner_group_id": rows[0]["learner_group_id"],
            "question_id": rows[0]["question_id"],
            "student_response": rows[0]["student_response"],
            "student_work": rows[0]["student_work"],
            "error_category": "conceptual misunderstanding",
        }
    )
    _write_rows(path, rows)

    with pytest.raises(ValueError, match="conflicting labels"):
        load_teacher_reviewed_rows(path)


def test_grouped_cv_prevents_question_and_learner_leakage() -> None:
    linked_rows = _reviewed_rows()
    linked_rows[1]["learner_group_id"] = linked_rows[0]["learner_group_id"]
    groups = leakage_safe_group_ids(linked_rows)
    assert groups[0] == groups[1]

    rows = _reviewed_rows()
    folds = grouped_cross_validation_splits(rows)
    for train_indices, test_indices in folds:
        train_questions = {rows[index]["question_id"] for index in train_indices}
        test_questions = {rows[index]["question_id"] for index in test_indices}
        train_learners = {rows[index]["learner_group_id"] for index in train_indices}
        test_learners = {rows[index]["learner_group_id"] for index in test_indices}
        assert not train_questions & test_questions
        assert not train_learners & test_learners


def test_grouped_cv_rejects_categories_without_enough_independent_groups() -> None:
    rows = _reviewed_rows()
    reduced_rows = [
        row
        for row in rows
        if row["sample_id"] not in {"sample-0-2", "sample-1-2", "sample-2-2"}
    ]

    with pytest.raises(ValueError, match="at least 3 independent"):
        grouped_cross_validation_splits(reduced_rows)


@pytest.mark.parametrize(
    ("field", "message"),
    [
        ("learner_group_id", "independent learners"),
        ("question_id", "independent learners and questions"),
    ],
)
def test_training_and_calibration_groups_must_be_disjoint(
    field: str,
    message: str,
) -> None:
    training_rows = _reviewed_rows()
    calibration_rows = _reviewed_rows()
    for index, row in enumerate(calibration_rows):
        row["sample_id"] = f"calibration-{index}"
        row["learner_group_id"] = f"calibration-learner-{index}"
        row["question_id"] = f"calibration-question-{index}"
    calibration_rows[0][field] = training_rows[0][field]

    with pytest.raises(ValueError, match=message):
        require_disjoint_review_groups(training_rows, calibration_rows)


def test_teacher_trainer_cannot_lower_the_precision_floor(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="target_precision must be at least 0.90"):
        train_teacher_reviewed_model(
            [],
            [],
            backbone_name="minilm",
            settings_name="standard",
            output_dir=tmp_path / "model",
            target_precision=0.89,
        )
