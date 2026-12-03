import pytest

from ml.text_metrics import answer_metrics, token_f1
from ml.training.train_colearn_solution_retriever import (
    build_query,
    split_by_question,
    usable_rows,
)


def test_query_uses_question_metadata_without_solution_target() -> None:
    row = {
        "grade": "8",
        "difficulty": "D2",
        "question_type": "Algebra",
        "question_text_english": "Find x.",
        "solution_text_english": "Subtract two from both sides.",
    }

    query = build_query(row)

    assert "grade 8" in query
    assert "question Find x." in query
    assert "Subtract two" not in query


def test_usable_rows_excludes_missing_questions_and_solutions() -> None:
    rows = [
        {"question_text_english": "Find x.", "solution_text_english": "x=2"},
        {"question_text_english": "", "solution_text_english": "not usable"},
        {"question_text_english": "Find y.", "solution_text_english": ""},
    ]

    usable, summary = usable_rows(rows)

    assert len(usable) == 1
    assert summary["skipped_missing_question"] == 1
    assert summary["skipped_missing_solution"] == 1


def test_question_group_split_prevents_duplicate_prompt_leakage() -> None:
    rows = [
        {"question_text_english": f"Question {group}."}
        for group in range(8)
        for _ in range(2)
    ]

    train_indices, test_indices = split_by_question(rows)

    train_questions = {rows[index]["question_text_english"] for index in train_indices}
    test_questions = {rows[index]["question_text_english"] for index in test_indices}
    assert train_questions.isdisjoint(test_questions)


def test_token_metrics_compare_text_not_correctness() -> None:
    assert token_f1("Subtract 2 from both sides", "subtract 2") == pytest.approx(
        4 / 7
    )
    metrics = answer_metrics(["x equals two"], ["x = 2"])
    assert metrics["exact_match"] == 0
    assert metrics["mean_token_f1"] > 0
