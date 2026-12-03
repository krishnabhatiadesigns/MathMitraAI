from __future__ import annotations

from collections.abc import Mapping


def build_setfit_text(row: Mapping[str, object]) -> str:
    def value(name: str) -> str:
        return str(row.get(name) or "").strip()

    educational_level = value("educational_level")
    curriculum_profile = value("curriculum_profile")
    topic = value("topic")
    operation_pattern = value("operation_pattern")
    question_prompt = value("question_prompt")
    question_template = value("question_template")
    expected_answer = value("expected_answer")
    expected_reasoning = value("expected_reasoning")
    student_response = value("student_response")
    student_work = value("student_work")
    ocr_hypothesis = value("ocr_hypothesis")

    fields = [
        f"Learner level: {educational_level}.",
        f"Curriculum: {curriculum_profile}.",
        f"Math topic: {topic}.",
        f"Operation: {operation_pattern}.",
    ]
    if question_prompt:
        fields.append(f"Question: {question_prompt}.")
    elif question_template:
        fields.append(f"Question template: {question_template}.")
    fields.append(f"Expected answer: {expected_answer}.")
    if expected_reasoning:
        fields.append(f"Expected reasoning: {expected_reasoning}.")
    fields.append(f"Student response: {student_response}.")
    if student_work:
        fields.append(f"Student work: {student_work}.")
    if ocr_hypothesis:
        fields.append(f"Transcription evidence: {ocr_hypothesis}.")
    return " ".join(fields)
