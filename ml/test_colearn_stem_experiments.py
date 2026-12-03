from ml.training.train_colearn_stem_experiments import (
    bloom_code,
    build_query,
    split_by_question,
    usable_solution_rows,
)


def test_stem_query_uses_subject_and_text_not_target_or_bloom_label() -> None:
    row = {
        "subject": "Physics",
        "grade": "9",
        "difficulty": "D2",
        "question_type": "Mechanics",
        "question_text_english": "Find the speed.",
        "solution_text_english": "Divide distance by time.",
        "blooms_taxonomy": "C3 Aplikasi",
    }

    query = build_query(row)

    assert "subject Physics" in query
    assert "question Find the speed." in query
    assert "Divide distance" not in query
    assert "C3 Aplikasi" not in query


def test_solution_rows_exclude_incomplete_examples() -> None:
    rows = [
        {"question_text_english": "Find x.", "solution_text_english": "x=2"},
        {"question_text_english": "", "solution_text_english": "missing question"},
        {"question_text_english": "Find y.", "solution_text_english": ""},
    ]

    usable, summary = usable_solution_rows(rows)

    assert len(usable) == 1
    assert summary["skipped_missing_question"] == 1
    assert summary["skipped_missing_solution"] == 1


def test_question_split_keeps_duplicate_prompts_in_one_partition() -> None:
    rows = [
        {"question_text_english": f"Prompt {group}."}
        for group in range(8)
        for _ in range(2)
    ]

    train_indices, test_indices = split_by_question(rows)

    train_questions = {rows[index]["question_text_english"] for index in train_indices}
    test_questions = {rows[index]["question_text_english"] for index in test_indices}
    assert train_questions.isdisjoint(test_questions)


def test_bloom_code_extracts_dataset_level_identifier() -> None:
    assert bloom_code("C4 Analisis") == "C4"
