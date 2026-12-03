import pytest

from ml.text_metrics import answer_metrics, token_f1
from ml.training.train_drawedumath_evidence_retriever import (
    build_query,
    split_by_problem,
)


def test_query_uses_teacher_description_and_question_not_answer() -> None:
    row = {
        "teacher_description": "The student drew four equal groups.",
        "teacher_question": "What strategy did the student use?",
        "teacher_answer": "They used equal groups.",
    }

    query = build_query(row)

    assert "four equal groups" in query
    assert "What strategy" in query
    assert "They used equal groups" not in query


def test_grouped_split_keeps_problem_and_image_evidence_together() -> None:
    rows = [
        {
            "problem_id": f"problem-{group}",
            "image_sha256": f"image-{group}-{sample}",
        }
        for group in range(8)
        for sample in range(2)
    ]

    train_indices, test_indices = split_by_problem(rows)

    train_problems = {rows[index]["problem_id"] for index in train_indices}
    test_problems = {rows[index]["problem_id"] for index in test_indices}
    train_images = {rows[index]["image_sha256"] for index in train_indices}
    test_images = {rows[index]["image_sha256"] for index in test_indices}
    assert train_problems.isdisjoint(test_problems)
    assert train_images.isdisjoint(test_images)


def test_token_f1_and_answer_metrics_are_reference_similarity_only() -> None:
    assert token_f1("Add 1 and 2", "add 1") == pytest.approx(2 / 3)
    metrics = answer_metrics(["Student drew four groups."], ["student drew groups"])
    assert metrics["exact_match"] == 0
    assert metrics["mean_token_f1"] > 0
