from __future__ import annotations

import csv
from datetime import datetime
from pathlib import Path

from sklearn.model_selection import StratifiedGroupKFold


ERROR_CATEGORIES = {
    "calculation error",
    "conceptual misunderstanding",
    "incorrect formula application",
    "incorrect mathematical operation",
    "misreading the question",
    "prerequisite knowledge gap",
    "procedural misunderstanding",
}
REQUIRED_FIELDS = {
    "sample_id",
    "learner_group_id",
    "educational_level",
    "curriculum_profile",
    "topic",
    "question_id",
    "question_prompt",
    "expected_answer",
    "expected_reasoning",
    "student_response",
    "student_work",
    "error_category",
    "evidence_quality",
    "source",
    "teacher_reviewed",
    "permission_confirmed",
    "deidentified",
    "reviewer_id",
    "reviewed_at",
}


def load_teacher_reviewed_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8-sig") as source:
        reader = csv.DictReader(source)
        missing_fields = REQUIRED_FIELDS - set(reader.fieldnames or [])
        if missing_fields:
            raise ValueError(
                "Teacher-reviewed dataset is missing columns: "
                + ", ".join(sorted(missing_fields))
            )
        rows = [
            {
                field: value or ""
                for field, value in row.items()
                if field is not None
            }
            for row in reader
        ]

    if not rows:
        raise ValueError(
            "No teacher-reviewed learner examples are available; refusing to "
            "benchmark on synthetic data."
        )

    seen_sample_ids: set[str] = set()
    seen_responses: dict[tuple[str, str, str, str], str] = {}
    for row_number, row in enumerate(rows, start=2):
        sample_id = row["sample_id"].strip()
        if not sample_id:
            raise ValueError(f"Row {row_number}: sample_id is required.")
        if sample_id in seen_sample_ids:
            raise ValueError(f"{sample_id}: duplicate sample_id.")
        seen_sample_ids.add(sample_id)

        if row["source"].strip() != "teacher-reviewed":
            raise ValueError(
                f"{sample_id}: only source='teacher-reviewed' rows are accepted."
            )
        if row["teacher_reviewed"].strip().lower() not in {
            "yes",
            "true",
            "reviewed",
        }:
            raise ValueError(f"{sample_id}: teacher_reviewed must be confirmed.")
        if row["permission_confirmed"].strip().lower() not in {"yes", "true"}:
            raise ValueError(
                f"{sample_id}: permission_confirmed must be confirmed before use."
            )
        if row["deidentified"].strip().lower() not in {"yes", "true"}:
            raise ValueError(
                f"{sample_id}: deidentified must be confirmed before use."
            )

        empty_fields = [
            field
            for field in REQUIRED_FIELDS
            if field not in {
                "sample_id",
                "source",
                "teacher_reviewed",
                "reviewer_id",
                "reviewed_at",
            }
            and not row[field].strip()
        ]
        if empty_fields:
            raise ValueError(
                f"{sample_id}: required evidence is empty: "
                + ", ".join(sorted(empty_fields))
            )
        if row["error_category"].strip() not in ERROR_CATEGORIES:
            raise ValueError(f"{sample_id}: unsupported error_category.")
        if row["evidence_quality"].strip().lower() not in {"high", "medium"}:
            raise ValueError(
                f"{sample_id}: training requires high or medium evidence_quality."
            )
        if not row["reviewer_id"].strip():
            raise ValueError(f"{sample_id}: pseudonymous reviewer_id is required.")
        try:
            datetime.fromisoformat(row["reviewed_at"].strip().replace("Z", "+00:00"))
        except ValueError as exc:
            raise ValueError(
                f"{sample_id}: reviewed_at must be an ISO date/time."
            ) from exc

        response_key = (
            row["learner_group_id"].strip(),
            row["question_id"].strip(),
            row["student_response"].strip(),
            row["student_work"].strip(),
        )
        label = row["error_category"].strip()
        prior_label = seen_responses.get(response_key)
        if prior_label is not None:
            if prior_label != label:
                raise ValueError(
                    f"{sample_id}: the same learner response has conflicting labels."
                )
            raise ValueError(
                f"{sample_id}: duplicate learner/question response; deduplicate before training."
            )
        seen_responses[response_key] = label

    return rows


def require_disjoint_review_groups(
    training_rows: list[dict[str, str]],
    calibration_rows: list[dict[str, str]],
) -> None:
    for field in ("learner_group_id", "question_id", "sample_id"):
        training_ids = {row[field].strip() for row in training_rows}
        calibration_ids = {row[field].strip() for row in calibration_rows}
        overlap = training_ids & calibration_ids
        if overlap:
            raise ValueError(
                f"Training and calibration data share {field} values; "
                "use independent learners and questions."
            )


def leakage_safe_group_ids(rows: list[dict[str, str]]) -> list[int]:
    if not rows:
        raise ValueError("Cannot group an empty teacher-reviewed dataset.")

    parents = list(range(len(rows)))

    def find(index: int) -> int:
        while parents[index] != index:
            parents[index] = parents[parents[index]]
            index = parents[index]
        return index

    def union(first: int, second: int) -> None:
        first_root = find(first)
        second_root = find(second)
        if first_root != second_root:
            parents[second_root] = first_root

    first_by_identity: dict[tuple[str, str], int] = {}
    for index, row in enumerate(rows):
        for field in ("question_id", "learner_group_id"):
            identity = row[field].strip()
            if not identity:
                raise ValueError(f"{field} is required for leakage-safe evaluation.")
            key = (field, identity)
            if key in first_by_identity:
                union(index, first_by_identity[key])
            else:
                first_by_identity[key] = index

    group_ids: dict[int, int] = {}
    return [
        group_ids.setdefault(root, len(group_ids))
        for root in (find(index) for index in range(len(rows)))
    ]


def grouped_cross_validation_splits(
    rows: list[dict[str, str]],
    n_splits: int = 3,
) -> list[tuple[list[int], list[int]]]:
    if n_splits < 3:
        raise ValueError("Use at least three grouped folds for model comparison.")
    if not rows:
        raise ValueError("Cannot cross-validate an empty dataset.")

    labels = [row["error_category"].strip() for row in rows]
    unique_labels = set(labels)
    if len(unique_labels) < 2:
        raise ValueError("At least two misconception categories are required.")

    groups = leakage_safe_group_ids(rows)
    component_support = {
        label: len({groups[index] for index, value in enumerate(labels) if value == label})
        for label in unique_labels
    }
    insufficient = {
        label: count
        for label, count in component_support.items()
        if count < n_splits
    }
    if insufficient:
        raise ValueError(
            f"Each category needs at least {n_splits} independent learner/question "
            f"groups for cross-validation; insufficient support: {insufficient}"
        )

    last_issue = "No valid grouped folds could be created."
    for seed in range(42, 142):
        splitter = StratifiedGroupKFold(
            n_splits=n_splits,
            shuffle=True,
            random_state=seed,
        )
        splits = []
        invalid_split = False
        for fold_number, (train_indices, test_indices) in enumerate(
            splitter.split(
                [row["student_response"] for row in rows],
                labels,
                groups,
            ),
            start=1,
        ):
            train = train_indices.tolist()
            test = test_indices.tolist()
            train_labels = [labels[index] for index in train]
            missing_labels = unique_labels - set(train_labels)
            low_support = {
                label: count
                for label, count in (
                    (value, train_labels.count(value)) for value in unique_labels
                )
                if count < 2
            }
            if missing_labels or low_support:
                last_issue = (
                    f"Fold {fold_number} lacks SetFit training support: "
                    f"missing={sorted(missing_labels)}, fewer_than_two={low_support}."
                )
                invalid_split = True
                break

            train_questions = {rows[index]["question_id"] for index in train}
            test_questions = {rows[index]["question_id"] for index in test}
            train_learners = {rows[index]["learner_group_id"] for index in train}
            test_learners = {rows[index]["learner_group_id"] for index in test}
            if train_questions & test_questions or train_learners & test_learners:
                last_issue = (
                    f"Fold {fold_number} contains question or learner leakage."
                )
                invalid_split = True
                break
            splits.append((train, test))

        if not invalid_split:
            return splits

    raise ValueError(
        "Could not form leakage-safe grouped folds with at least two training "
        f"examples per category after 100 deterministic seeds. Last issue: {last_issue}"
    )
