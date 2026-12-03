from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from ml.teacher_labeled_misconceptions import (
    grouped_cross_validation_splits,
    leakage_safe_group_ids,
    load_teacher_reviewed_rows,
)


DATA_PATH = ROOT / "ml" / "datasets" / "teacher_labeled_misconceptions.csv"


def summarize_teacher_reviewed_data(
    rows: list[dict[str, str]],
    folds: int = 3,
) -> dict[str, object]:
    labels = [row["error_category"].strip() for row in rows]
    groups = leakage_safe_group_ids(rows)
    rows_per_label = Counter(labels)
    groups_per_label = {
        label: len(
            {
                groups[index]
                for index, row_label in enumerate(labels)
                if row_label == label
            }
        )
        for label in sorted(rows_per_label)
    }
    try:
        grouped_cross_validation_splits(rows, n_splits=folds)
        benchmark_ready = True
        benchmark_blocker = None
    except ValueError as exc:
        benchmark_ready = False
        benchmark_blocker = str(exc)
    return {
        "status": "teacher_reviewed_data_validated",
        "data_source": "teacher-reviewed",
        "rows": len(rows),
        "independent_learner_question_groups": len(set(groups)),
        "rows_per_label": dict(sorted(rows_per_label.items())),
        "independent_groups_per_label": groups_per_label,
        "benchmark_ready": benchmark_ready,
        "benchmark_blocker": benchmark_blocker,
        "folds": folds,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Validate consent-confirmed, de-identified teacher-reviewed rows."
    )
    parser.add_argument("--dataset", type=Path, default=DATA_PATH)
    parser.add_argument("--folds", type=int, default=3)
    args = parser.parse_args()
    rows = load_teacher_reviewed_rows(args.dataset)
    print(json.dumps(summarize_teacher_reviewed_data(rows, args.folds), indent=2))


if __name__ == "__main__":
    main()
