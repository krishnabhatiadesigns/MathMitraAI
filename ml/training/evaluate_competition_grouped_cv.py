from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import GroupKFold

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from ml.training.train_competition_misconception_model import (
    ARCHIVE_PATH,
    ARTIFACT_DIR,
    GROUP,
    TARGET,
    build_model,
    read_training_rows,
)
from ml.competition_features import build_model_text

N_SPLITS = 5
REPORT_PATH = ARTIFACT_DIR / "competition_misconception_grouped_cv.json"


def grouped_cv_splits(
    groups: np.ndarray,
    n_splits: int = N_SPLITS,
) -> list[tuple[np.ndarray, np.ndarray]]:
    if len(set(groups)) < n_splits:
        raise ValueError(f"At least {n_splits} unique question groups are required.")

    splits = list(GroupKFold(n_splits=n_splits).split(np.zeros(len(groups)), groups=groups))
    test_indices = np.concatenate([test for _, test in splits])
    if len(test_indices) != len(groups) or len(set(test_indices.tolist())) != len(groups):
        raise RuntimeError("Grouped CV must evaluate every row exactly once.")
    for train_indices, fold_test_indices in splits:
        if set(groups[train_indices]) & set(groups[fold_test_indices]):
            raise RuntimeError("A question_id appears in both sides of a CV fold.")
    return splits


def summarize(labels: np.ndarray, predictions: np.ndarray, all_labels: list[str]) -> dict:
    return {
        "accuracy": float(accuracy_score(labels, predictions)),
        "macro_f1_all_labels": float(
            f1_score(
                labels,
                predictions,
                labels=all_labels,
                average="macro",
                zero_division=0,
            )
        ),
        "weighted_f1": float(
            f1_score(labels, predictions, average="weighted", zero_division=0)
        ),
    }


def evaluate_grouped_cv(rows: list[dict[str, str]]) -> dict:
    if not rows:
        raise ValueError("At least one labeled row is required.")
    texts = np.asarray([build_model_text(row) for row in rows], dtype=object)
    labels = np.asarray([row[TARGET] for row in rows], dtype=str)
    groups = np.asarray([row[GROUP] for row in rows], dtype=str)
    all_labels = sorted(set(labels.tolist()))

    predictions = np.empty(len(rows), dtype=object)
    baseline_predictions = np.empty(len(rows), dtype=object)
    fold_reports = []
    unseen_label_rows = 0
    splits = grouped_cv_splits(groups)

    for fold_number, (train_indices, test_indices) in enumerate(splits, start=1):
        model = build_model()
        model.fit(texts[train_indices].tolist(), labels[train_indices])
        fold_predictions = model.predict(texts[test_indices].tolist())
        predictions[test_indices] = fold_predictions

        majority_label = Counter(labels[train_indices].tolist()).most_common(1)[0][0]
        baseline_predictions[test_indices] = majority_label
        unseen_label_rows += int(
            sum(label not in model.classes_ for label in labels[test_indices])
        )
        fold_reports.append(
            {
                "fold": fold_number,
                "train_rows": int(len(train_indices)),
                "test_rows": int(len(test_indices)),
                "train_question_groups": int(len(set(groups[train_indices]))),
                "test_question_groups": int(len(set(groups[test_indices]))),
                "classifier": summarize(
                    labels[test_indices],
                    fold_predictions,
                    all_labels,
                ),
                "majority_baseline": summarize(
                    labels[test_indices],
                    np.full(len(test_indices), majority_label, dtype=object),
                    all_labels,
                ),
            }
        )

    return {
        "dataset": ARCHIVE_PATH.name,
        "target": TARGET,
        "model": "unweighted word/character TF-IDF LinearSVC",
        "evaluation": {
            "method": f"{N_SPLITS}-fold GroupKFold by question_id",
            "rows": int(len(rows)),
            "question_groups": int(len(set(groups.tolist()))),
            "classes": len(all_labels),
            "out_of_fold_predictions": int(len(predictions)),
            "unseen_label_rows": unseen_label_rows,
            "group_overlap": 0,
            "classifier": summarize(labels, predictions, all_labels),
            "majority_baseline": summarize(
                labels,
                baseline_predictions,
                all_labels,
            ),
            "folds": fold_reports,
        },
        "label_review_status": (
            "Source labels have not been independently reviewed; these metrics "
            "measure agreement with the archive labels, not verified misconception detection."
        ),
        "limitations": [
            "The archive's separate test.csv is unlabeled and cannot support an external accuracy estimate.",
            "Each question_id is held out from the fold model, and every labeled row is evaluated once.",
            "Rare classes and labels absent from a fold's training data remain difficult to evaluate.",
        ],
    }


def main() -> None:
    rows = read_training_rows(ARCHIVE_PATH)
    report = evaluate_grouped_cv(rows)
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
