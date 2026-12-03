from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SOURCE_PATH = ROOT / "ml" / "datasets" / "synthetic_misconceptions.csv"
QUESTIONS_PATH = ROOT / "curriculum" / "concepts" / "questions.json"
OUTPUT_PATH = ROOT / "ml" / "artifacts" / "backend_misconception_review_queue.csv"

QUESTION_CONTEXT_FIELDS = ("question_prompt", "question_visual")
MODEL_INPUT_FIELDS = (
    "educational_level",
    "curriculum_profile",
    "topic",
    "question_id",
    "expected_answer",
    "student_response",
    "ocr_hypothesis",
    "step_index",
    "question_template",
    "operation_pattern",
)
REVIEW_FIELDS = (
    "reviewed_error_category",
    "reviewed_misconception_label",
    "evidence_quality",
    "review_decision",
    "teacher_reviewed",
    "reviewer_id",
    "reviewed_at",
    "review_note",
)
QUEUE_FIELDS = (
    "review_id",
    "sample_origin",
    *QUESTION_CONTEXT_FIELDS,
    *MODEL_INPUT_FIELDS,
    *REVIEW_FIELDS,
)


def build_review_queue(
    source_rows: list[dict[str, str]],
    questions_by_id: dict[str, dict],
) -> tuple[list[dict[str, str]], int]:
    if not source_rows:
        raise ValueError("The synthetic starter dataset is empty.")

    review_rows = []
    omitted_unmapped_question = 0
    for index, source_row in enumerate(source_rows, start=1):
        if source_row.get("source") != "synthetic-rule-generated":
            raise ValueError(
                "Only the explicitly selected synthetic starter dataset is supported."
            )
        question = questions_by_id.get(source_row.get("question_id", ""))
        if question is None:
            omitted_unmapped_question += 1
            continue
        identity = "\x1f".join(
            [str(index), *(source_row.get(field, "") for field in MODEL_INPUT_FIELDS)]
        )
        review_id = hashlib.sha256(identity.encode("utf-8")).hexdigest()[:12].upper()
        review_rows.append(
            {
                "review_id": f"BACKEND-{review_id}",
                "sample_origin": "synthetic_starter",
                "question_prompt": str(question.get("prompt", "")),
                "question_visual": str(question.get("visual") or ""),
                **{field: source_row.get(field, "") for field in MODEL_INPUT_FIELDS},
                **{field: "" for field in REVIEW_FIELDS},
            }
        )
    return review_rows, omitted_unmapped_question


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Create a blind review queue for the backend's misconception labels."
    )
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    with SOURCE_PATH.open(encoding="utf-8-sig", newline="") as source:
        source_rows = list(csv.DictReader(source))
    questions_data = json.loads(QUESTIONS_PATH.read_text(encoding="utf-8"))
    questions_by_id = {
        question["id"]: question for question in questions_data.get("questions", [])
    }
    review_rows, omitted = build_review_queue(source_rows, questions_by_id)
    if not review_rows:
        raise RuntimeError("No synthetic starter rows map to a backend question.")
    if OUTPUT_PATH.exists() and not args.overwrite:
        raise FileExistsError(
            f"Refusing to overwrite {OUTPUT_PATH}; back up reviewed work and pass --overwrite."
        )

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with OUTPUT_PATH.open("w", encoding="utf-8-sig", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=QUEUE_FIELDS)
        writer.writeheader()
        writer.writerows(review_rows)

    print(
        f"Created {len(review_rows)} synthetic starter rows at {OUTPUT_PATH}; "
        f"omitted {omitted} rows without a matching backend question prompt. "
        "Original generated labels were excluded; no row is marked teacher-reviewed."
    )


if __name__ == "__main__":
    main()
