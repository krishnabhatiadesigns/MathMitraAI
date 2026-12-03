from __future__ import annotations

import argparse
import csv
import json
import sys
import tempfile
from collections import Counter
from pathlib import Path

from sklearn.model_selection import GroupShuffleSplit

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from ml.misconception_text import build_setfit_text


DATA_PATH = ROOT / "ml" / "datasets" / "synthetic_misconceptions.csv"
OUTPUT_DIR = ROOT / "ml" / "artifacts" / "setfit_misconception_classifier"
REPORT_PATH = ROOT / "ml" / "artifacts" / "setfit_misconception_evaluation.json"
BASE_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
BASE_MODEL_LICENSE = "apache-2.0"
REQUIRED_COLUMNS = {
    "question_id",
    "error_category",
    "source",
    "educational_level",
    "curriculum_profile",
    "topic",
    "expected_answer",
    "student_response",
}


def load_synthetic_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as source:
        reader = csv.DictReader(source)
        missing = REQUIRED_COLUMNS - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"Dataset is missing columns: {sorted(missing)}")
        rows = list(reader)

    if not rows:
        raise ValueError("The synthetic misconception dataset is empty.")
    if any(
        not row["source"].strip().lower().startswith(("synthetic", "rule"))
        for row in rows
    ):
        raise ValueError("The demo trainer accepts synthetic-rule-generated rows only.")

    groups: dict[tuple[str, str], set[str]] = {}
    for row in rows:
        key = (row["question_id"].strip(), row["student_response"].strip())
        groups.setdefault(key, set()).add(row["error_category"].strip())
    conflicts = [key for key, labels in groups.items() if len(labels) > 1]
    if conflicts:
        raise ValueError(
            f"Conflicting synthetic labels found for {len(conflicts)} question/response groups."
        )

    unique_rows: dict[tuple[str, str, str], dict[str, str]] = {}
    for row in rows:
        key = (
            row["question_id"].strip(),
            row["student_response"].strip(),
            row["error_category"].strip(),
        )
        unique_rows.setdefault(key, row)
    rows = list(unique_rows.values())
    class_counts = Counter(row["error_category"].strip() for row in rows)
    insufficient = {label: count for label, count in class_counts.items() if count < 2}
    if insufficient:
        raise ValueError(
            f"SetFit needs at least two rows per class; insufficient classes: {insufficient}"
        )
    return rows


def grouped_holdout(rows: list[dict[str, str]]) -> tuple[list[int], list[int]]:
    labels = {row["error_category"].strip() for row in rows}
    groups = [row["question_id"].strip() for row in rows]
    for seed in range(1000):
        train_indices, test_indices = next(
            GroupShuffleSplit(
                n_splits=1,
                test_size=0.22,
                random_state=seed,
            ).split(rows, groups=groups)
        )
        train_counts = Counter(
            rows[index]["error_category"].strip() for index in train_indices
        )
        test_labels = {
            rows[index]["error_category"].strip() for index in test_indices
        }
        if (
            labels <= set(train_counts)
            and all(count >= 2 for count in train_counts.values())
            and test_labels <= set(train_counts)
        ):
            return train_indices.tolist(), test_indices.tolist()
    raise ValueError(
        "Could not form a question-grouped holdout with two training rows per class."
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train the explicitly experimental synthetic SetFit demo."
    )
    parser.add_argument(
        "--synthetic-demo",
        action="store_true",
        help="Required acknowledgement that all training labels are synthetic.",
    )
    args = parser.parse_args()
    if not args.synthetic_demo:
        parser.error("Pass --synthetic-demo to acknowledge synthetic-only training.")

    rows = load_synthetic_rows(DATA_PATH)
    train_indices, test_indices = grouped_holdout(rows)
    labels = sorted({row["error_category"].strip() for row in rows})
    label_ids = {label: index for index, label in enumerate(labels)}

    from datasets import Dataset
    from setfit import SetFitModel, Trainer, TrainingArguments

    model = SetFitModel.from_pretrained(BASE_MODEL, labels=labels)
    training_arguments = TrainingArguments(
        output_dir=str(OUTPUT_DIR.parent / "setfit_training_checkpoints"),
        batch_size=8,
        num_epochs=1,
        num_iterations=5,
        body_learning_rate=2e-5,
        seed=42,
        use_amp=False,
        report_to="none",
        show_progress_bar=True,
    )

    def make_dataset(indices: list[int]) -> Dataset:
        selected = [rows[index] for index in indices]
        return Dataset.from_dict(
            {
                "text": [build_setfit_text(row) for row in selected],
                "label": [
                    label_ids[row["error_category"].strip()] for row in selected
                ],
            }
        )

    train_dataset = make_dataset(train_indices)
    test_dataset = make_dataset(test_indices)
    with tempfile.TemporaryDirectory(prefix="mathmitra-setfit-") as temp_dir:
        training_arguments.output_dir = temp_dir
        trainer = Trainer(
            model=model,
            args=training_arguments,
            train_dataset=train_dataset,
        )
        trainer.train()
        predictions = [str(value) for value in model.predict(test_dataset["text"])]

        from sklearn.metrics import accuracy_score, classification_report, f1_score

        expected = [labels[index] for index in test_dataset["label"]]
        evaluation = {
            "status": "experimental_synthetic_grouped_holdout",
            "training_source": "synthetic-rule-generated only",
            "base_model": BASE_MODEL,
            "base_model_license": BASE_MODEL_LICENSE,
            "training_rows": len(train_indices),
            "test_rows": len(test_indices),
            "group_column": "question_id",
            "group_overlap": sorted(
                {rows[index]["question_id"] for index in train_indices}
                & {rows[index]["question_id"] for index in test_indices}
            ),
            "labels": labels,
            "accuracy": float(accuracy_score(expected, predictions)),
            "macro_f1": float(
                f1_score(expected, predictions, labels=labels, average="macro", zero_division=0)
            ),
            "classification_report": classification_report(
                expected,
                predictions,
                labels=labels,
                output_dict=True,
                zero_division=0,
            ),
            "limitations": (
                "Tiny synthetic-only holdout; not evidence of accuracy on real "
                "learners and not an educator-validated misconception model."
            ),
        }

        full_dataset = make_dataset(list(range(len(rows))))
        full_trainer = Trainer(
            model=model,
            args=training_arguments,
            train_dataset=full_dataset,
        )
        full_trainer.train()

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(OUTPUT_DIR))
    OUTPUT_DIR.joinpath("mathmitra_model_metadata.json").write_text(
        json.dumps(
            {
                "model": "SetFit",
                "status": "experimental_synthetic_demo",
                "training_source": "synthetic-rule-generated only",
                "training_rows": len(rows),
                "labels": labels,
                "base_model": BASE_MODEL,
                "base_model_license": BASE_MODEL_LICENSE,
                "confidence_calibrated": False,
                "real_teacher_reviewed_rows": 0,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    REPORT_PATH.write_text(json.dumps(evaluation, indent=2), encoding="utf-8")
    print(json.dumps(evaluation, indent=2))


if __name__ == "__main__":
    main()
