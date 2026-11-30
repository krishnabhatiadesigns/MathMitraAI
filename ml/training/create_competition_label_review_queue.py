import csv
import sys
import zipfile
from pathlib import Path

import numpy as np
from sklearn.model_selection import StratifiedGroupKFold

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from ml.training.train_competition_misconception_model import (
    ARCHIVE_PATH,
    GROUP,
    TARGET,
    build_model,
    build_model_text,
    read_training_rows,
)

OUTPUT_PATH = ROOT / "ml" / "artifacts" / "competition_label_review_queue.csv"
QUEUE_SIZE = 100


def main() -> None:
    rows = read_training_rows(ARCHIVE_PATH)
    texts = np.asarray([build_model_text(row) for row in rows], dtype=object)
    labels = np.asarray([row[TARGET] for row in rows], dtype=str)
    groups = np.asarray([row[GROUP] for row in rows], dtype=str)
    margins = np.full(len(rows), np.inf)

    splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    for train_indices, validation_indices in splitter.split(texts, labels, groups):
        model = build_model()
        model.fit(texts[train_indices].tolist(), labels[train_indices])
        scores = model.decision_function(texts[validation_indices].tolist())
        if scores.ndim == 1:
            row_margins = np.abs(scores)
        else:
            top_two = np.partition(scores, kth=-2, axis=1)[:, -2:]
            row_margins = top_two.max(axis=1) - top_two.min(axis=1)
        margins[validation_indices] = row_margins

    ranked_indices = sorted(
        range(len(rows)),
        key=lambda index: (margins[index], rows[index]["trace_id"]),
    )
    selected_indices = []
    selected_groups = set()
    for index in ranked_indices:
        group = groups[index]
        if group in selected_groups:
            continue
        selected_indices.append(index)
        selected_groups.add(group)
        if len(selected_indices) == QUEUE_SIZE:
            break

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "review_priority",
        "trace_id",
        "question_id",
        "grade",
        "topic_name",
        "question_text",
        "transcription_steps",
        "image_file",
        "reviewed_root_code",
    ]
    with zipfile.ZipFile(ARCHIVE_PATH) as archive, OUTPUT_PATH.open(
        "w", encoding="utf-8-sig", newline=""
    ) as output:
        archive_members = set(archive.namelist())
        writer = csv.DictWriter(output, fieldnames=fieldnames)
        writer.writeheader()
        for priority, index in enumerate(selected_indices, start=1):
            row = rows[index]
            image_name = row.get("image_file", "").strip()
            image_member = f"images/train/{image_name}"
            if image_name and image_member not in archive_members:
                raise RuntimeError(f"Training image is missing from archive: {image_member}")
            writer.writerow(
                {
                    "review_priority": priority,
                    "trace_id": row.get("trace_id", ""),
                    "question_id": row[GROUP],
                    "grade": row.get("grade", ""),
                    "topic_name": row.get("topic_name", ""),
                    "question_text": row.get("question_text", ""),
                    "transcription_steps": row.get("transcription_steps", ""),
                    "image_file": image_member,
                    "reviewed_root_code": "",
                }
            )

    print(
        f"Created {len(selected_indices)} blind review rows at {OUTPUT_PATH}. "
        "No original labels or model predictions are included."
    )


if __name__ == "__main__":
    main()
