from copy import deepcopy

import pytest

from ml.training.create_backend_misconception_review_queue import (
    QUEUE_FIELDS,
    build_review_queue,
)
from ml.training.validate_backend_misconception_reviews import (
    validated_dataset_rows,
)


def _source_row() -> dict[str, str]:
    return {
        "educational_level": "middle",
        "curriculum_profile": "in-ncert-cbse",
        "topic": "adding-unlike-fractions",
        "question_id": "frac-004",
        "expected_answer": "3/4",
        "student_response": "1/6",
        "error_category": "procedural misunderstanding",
        "misconception_label": "does_not_rewrite_to_common_denominator",
        "evidence_quality": "medium",
        "source": "synthetic-rule-generated",
        "ocr_hypothesis": "",
        "step_index": "1",
        "question_template": "add-unlike-fractions",
        "operation_pattern": "add_fractions",
    }


def test_review_queue_hides_generated_targets_and_marks_synthetic_origin() -> None:
    queue, omitted = build_review_queue(
        [_source_row()],
        {
            "frac-004": {
                "prompt": "Find the sum.",
                "visual": None,
            }
        },
    )

    assert omitted == 0
    assert tuple(queue[0]) == QUEUE_FIELDS
    assert queue[0]["sample_origin"] == "synthetic_starter"
    assert queue[0]["question_prompt"] == "Find the sum."
    assert queue[0]["reviewed_error_category"] == ""
    assert queue[0]["reviewed_misconception_label"] == ""
    assert queue[0]["teacher_reviewed"] == ""
    assert "procedural misunderstanding" not in queue[0].values()
    assert "does_not_rewrite_to_common_denominator" not in queue[0].values()


def test_review_export_requires_teacher_confirmation_and_valid_label() -> None:
    review = build_review_queue(
        [_source_row()],
        {"frac-004": {"prompt": "Find the sum.", "visual": None}},
    )[0][0]
    with pytest.raises(ValueError, match="No teacher-reviewed labeled rows"):
        validated_dataset_rows([review])

    review.update(
        {
            "reviewed_error_category": "procedural misunderstanding",
            "reviewed_misconception_label": "steps_out_of_order",
            "evidence_quality": "medium",
            "review_decision": "labeled",
            "teacher_reviewed": "yes",
            "reviewer_id": "teacher-1",
            "reviewed_at": "2026-12-01",
        }
    )
    rows, summary = validated_dataset_rows([review])

    assert len(rows) == 1
    assert rows[0]["error_category"] == "procedural misunderstanding"
    assert rows[0]["source"] == "teacher-reviewed-synthetic-starter"
    assert rows[0]["teacher_reviewed"] == "yes"
    assert summary == {"labeled": 1}


def test_review_export_rejects_non_backend_categories_and_wrong_source() -> None:
    review = build_review_queue(
        [_source_row()],
        {"frac-004": {"prompt": "Find the sum.", "visual": None}},
    )[0][0]
    review.update(
        {
            "reviewed_error_category": "EXP-01",
            "evidence_quality": "high",
            "review_decision": "labeled",
            "teacher_reviewed": "yes",
            "reviewer_id": "teacher-1",
            "reviewed_at": "2026-12-01",
        }
    )
    with pytest.raises(ValueError, match="seven backend labels"):
        validated_dataset_rows([review])

    altered = deepcopy(_source_row())
    altered["source"] = "CoLearn"
    with pytest.raises(ValueError, match="Only the explicitly selected synthetic"):
        build_review_queue([altered], {})


def test_review_queue_omits_rows_without_a_known_question_prompt() -> None:
    queue, omitted = build_review_queue([_source_row()], {})

    assert queue == []
    assert omitted == 1
