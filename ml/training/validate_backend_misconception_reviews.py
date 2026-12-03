from __future__ import annotations

import argparse
import csv
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from ml.training.create_backend_misconception_review_queue import (
    MODEL_INPUT_FIELDS,
    QUESTION_CONTEXT_FIELDS,
    OUTPUT_PATH as DEFAULT_QUEUE_PATH,
)

DEFAULT_OUTPUT_PATH = ROOT / "ml" / "datasets" / "teacher_reviewed_synthetic_starter.csv"
ERROR_CATEGORIES = {
    "calculation error",
    "conceptual misunderstanding",
    "incorrect formula application",
    "incorrect mathematical operation",
    "misreading the question",
    "prerequisite knowledge gap",
    "procedural misunderstanding",
}
REVIEW_DECISIONS = {
    "labeled",
    "insufficient_evidence",
    "ambiguous",
    "not_a_misconception",
}
EVIDENCE_QUALITIES = {"high", "medium", "low"}
OUTPUT_FIELDS = (
    *MODEL_INPUT_FIELDS[:6],
    "error_category",
    "misconception_label",
    "evidence_quality",
    "source",
    "teacher_reviewed",
    *MODEL_INPUT_FIELDS[6:],
)


def _is_yes(value: str) -> bool:
    return value.strip().lower() in {"yes", "true", "reviewed"}


def _validate_review_timestamp(value: str, review_id: str) -> None:
    try:
        datetime.fromisoformat(value.strip().replace("Z", "+00:00"))
    except ValueError as exc:
        raise ValueError(f"{review_id}: reviewed_at must be an ISO date/time.") from exc


def validated_dataset_rows(
    review_rows: list[dict[str, str]],
) -> tuple[list[dict[str, str]], dict[str, int]]:
    if not review_rows:
        raise ValueError("The review queue is empty.")

    accepted = []
    decisions: Counter[str] = Counter()
    seen_review_ids: set[str] = set()
    required_queue_fields = {
        "review_id",
        "sample_origin",
        *QUESTION_CONTEXT_FIELDS,
        *MODEL_INPUT_FIELDS,
        "reviewed_error_category",
        "reviewed_misconception_label",
        "evidence_quality",
        "review_decision",
        "teacher_reviewed",
        "reviewer_id",
        "reviewed_at",
        "review_note",
    }

    for row in review_rows:
        review_id = row.get("review_id", "").strip()
        missing_fields = required_queue_fields - set(row)
        if missing_fields:
            raise ValueError(
                "Review queue is missing required columns: "
                + ", ".join(sorted(missing_fields))
            )
        if not review_id:
            raise ValueError("Every review row must have a review_id.")
        if review_id in seen_review_ids:
            raise ValueError(f"{review_id}: duplicate review_id.")
        seen_review_ids.add(review_id)
        if row.get("sample_origin", "").strip() != "synthetic_starter":
            raise ValueError(
                f"{review_id}: this workflow only accepts synthetic starter rows."
            )

        teacher_reviewed = _is_yes(row.get("teacher_reviewed", ""))
        decision = row.get("review_decision", "").strip().lower()
        reviewed_category = row.get("reviewed_error_category", "").strip()
        review_fields = (
            decision,
            reviewed_category,
            row.get("reviewed_misconception_label", "").strip(),
            row.get("evidence_quality", "").strip(),
            row.get("reviewer_id", "").strip(),
            row.get("reviewed_at", "").strip(),
            row.get("review_note", "").strip(),
        )

        if not teacher_reviewed:
            if any(review_fields):
                raise ValueError(
                    f"{review_id}: review details are present but teacher_reviewed is not confirmed."
                )
            decisions["pending"] += 1
            continue

        reviewer_id = row.get("reviewer_id", "").strip()
        reviewed_at = row.get("reviewed_at", "").strip()
        if not reviewer_id or not reviewed_at:
            raise ValueError(
                f"{review_id}: a reviewer_id and reviewed_at are required for reviewed rows."
            )
        _validate_review_timestamp(reviewed_at, review_id)
        if decision not in REVIEW_DECISIONS:
            raise ValueError(f"{review_id}: unsupported review_decision {decision!r}.")

        evidence_quality = row.get("evidence_quality", "").strip().lower()
        if decision == "labeled":
            if reviewed_category not in ERROR_CATEGORIES:
                raise ValueError(
                    f"{review_id}: reviewed_error_category must match one of the seven backend labels."
                )
            if evidence_quality not in EVIDENCE_QUALITIES:
                raise ValueError(
                    f"{review_id}: evidence_quality must be high, medium, or low."
                )
            accepted.append(
                {
                    **{field: row.get(field, "") for field in MODEL_INPUT_FIELDS},
                    "error_category": reviewed_category,
                    "misconception_label": row.get(
                        "reviewed_misconception_label", ""
                    ).strip(),
                    "evidence_quality": evidence_quality,
                    "source": "teacher-reviewed-synthetic-starter",
                    "teacher_reviewed": "yes",
                }
            )
            decisions["labeled"] += 1
        else:
            if reviewed_category:
                raise ValueError(
                    f"{review_id}: non-labeled decisions must not include a training category."
                )
            decisions[decision] += 1

    if not accepted:
        raise ValueError(
            "No teacher-reviewed labeled rows are ready to export; the queue remains a review template."
        )
    return accepted, dict(decisions)


def export_reviewed_dataset(
    queue_path: Path,
    output_path: Path,
    overwrite: bool = False,
) -> dict[str, int]:
    with queue_path.open(encoding="utf-8-sig", newline="") as queue_file:
        reader = csv.DictReader(queue_file)
        review_rows = list(reader)
    accepted, summary = validated_dataset_rows(review_rows)

    if output_path.exists() and not overwrite:
        raise FileExistsError(
            f"Refusing to overwrite {output_path}; pass --overwrite after backing up reviewed data."
        )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8-sig", newline="") as output_file:
        writer = csv.DictWriter(output_file, fieldnames=OUTPUT_FIELDS)
        writer.writeheader()
        writer.writerows(accepted)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Validate teacher annotations and export the separate synthetic starter dataset."
    )
    parser.add_argument("--queue", type=Path, default=DEFAULT_QUEUE_PATH)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_PATH)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    summary = export_reviewed_dataset(args.queue, args.output, args.overwrite)
    print(f"Exported {summary.get('labeled', 0)} reviewed rows to {args.output}.")
    print(f"Review decisions: {summary}")
    print(
        "This synthetic starter is not real learner evidence and is not included "
        "in the live backend model automatically."
    )


if __name__ == "__main__":
    main()
