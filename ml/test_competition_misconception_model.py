from ml.training.train_competition_misconception_model import build_model_text


def test_model_text_excludes_target_and_annotation_rationales() -> None:
    text = build_model_text(
        {
            "grade": "8",
            "topic_name": "Exponents",
            "question_text": "Find the value of the expression.",
            "transcription_steps": "The student wrote 5x + 3.",
            "root_code": "EXP-01",
            "misconceptions": "The answer confuses the exponent and product.",
        }
    )

    assert "grade 8" in text
    assert "Exponents" in text
    assert "The student wrote 5x + 3." in text
    assert "EXP-01" not in text
    assert "confuses the exponent" not in text
