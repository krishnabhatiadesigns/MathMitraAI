import csv
import io
import json
import sys
import zipfile
from pathlib import Path

import joblib
import numpy as np
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import classification_report
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.svm import LinearSVC

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

ARCHIVE_PATH = Path.home() / "Downloads" / "competition_data_v2.zip"
ARTIFACT_DIR = ROOT / "ml" / "artifacts"
TARGET = "root_code"
GROUP = "question_id"


def build_model_text(row: dict[str, str]) -> str:
    return (
        f"grade {row.get('grade', '')} "
        f"topic {row.get('topic_name', '')} "
        f"question {row.get('question_text', '')} "
        f"student work {row.get('transcription_steps', '')}"
    )


def build_model() -> Pipeline:
    features = FeatureUnion(
        [
            (
                "word",
                TfidfVectorizer(
                    ngram_range=(1, 2),
                    min_df=2,
                    sublinear_tf=True,
                    max_features=40000,
                ),
            ),
            (
                "character",
                TfidfVectorizer(
                    analyzer="char",
                    ngram_range=(2, 5),
                    min_df=2,
                    sublinear_tf=True,
                    max_features=60000,
                ),
            ),
        ]
    )
    return Pipeline(
        [
            ("features", features),
            (
                "classifier",
                LinearSVC(
                    class_weight=None,
                    C=1.0,
                    max_iter=5000,
                    random_state=42,
                ),
            ),
        ]
    )


def read_training_rows(archive_path: Path) -> list[dict[str, str]]:
    with zipfile.ZipFile(archive_path) as archive:
        try:
            source = archive.open("train.csv")
        except KeyError as exc:
            raise RuntimeError("The archive does not contain train.csv.") from exc
        with source:
            reader = csv.DictReader(
                io.TextIOWrapper(source, encoding="utf-8-sig", newline="")
            )
            required = {
                GROUP,
                TARGET,
                "grade",
                "topic_name",
                "question_text",
                "transcription_steps",
            }
            missing = required - set(reader.fieldnames or [])
            if missing:
                raise RuntimeError(
                    "train.csv is missing required columns: "
                    + ", ".join(sorted(missing))
                )
            rows = [
                row
                for row in reader
                if row.get(GROUP, "").strip()
                and row.get(TARGET, "").strip()
            ]
    if not rows:
        raise RuntimeError("No labeled training rows were found in train.csv.")
    return rows


def classification_metrics(labels: np.ndarray, predictions: np.ndarray) -> dict:
    report = classification_report(
        labels,
        predictions,
        output_dict=True,
        zero_division=0,
    )
    return {
        "accuracy": report["accuracy"],
        "macro_precision": report["macro avg"]["precision"],
        "macro_recall": report["macro avg"]["recall"],
        "macro_f1": report["macro avg"]["f1-score"],
        "weighted_f1": report["weighted avg"]["f1-score"],
        "per_class": {
            label: {
                key: report[label][key]
                for key in ("precision", "recall", "f1-score", "support")
            }
            for label in sorted(set(labels))
        },
    }


def main() -> None:
    if not ARCHIVE_PATH.is_file():
        raise FileNotFoundError(f"Competition data archive not found: {ARCHIVE_PATH}")

    rows = read_training_rows(ARCHIVE_PATH)
    texts = [build_model_text(row) for row in rows]
    labels = np.asarray([row[TARGET] for row in rows], dtype=str)
    groups = np.asarray([row[GROUP] for row in rows], dtype=str)

    splitter = GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=42)
    train_indices, test_indices = next(
        splitter.split(texts, labels, groups=groups)
    )
    train_texts = [texts[index] for index in train_indices]
    train_labels = labels[train_indices]
    test_texts = [texts[index] for index in test_indices]
    test_labels = labels[test_indices]

    known_mask = np.isin(test_labels, np.unique(train_labels))
    if not known_mask.any():
        raise RuntimeError("The grouped holdout has no labels represented in training.")
    known_test_texts = [
        text for text, is_known in zip(test_texts, known_mask) if is_known
    ]
    known_test_labels = test_labels[known_mask]

    evaluation_model = build_model()
    evaluation_model.fit(train_texts, train_labels)
    known_predictions = evaluation_model.predict(known_test_texts)
    evaluation = classification_metrics(known_test_labels, known_predictions)
    strict_accuracy = float(
        np.mean(evaluation_model.predict(test_texts) == test_labels)
    )

    baseline = DummyClassifier(strategy="most_frequent")
    baseline.fit(np.zeros((len(train_labels), 1)), train_labels)
    baseline_predictions = baseline.predict(
        np.zeros((len(known_test_labels), 1))
    )
    baseline_metrics = classification_metrics(
        known_test_labels,
        baseline_predictions,
    )

    final_model = build_model()
    final_model.fit(texts, labels)
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    model_path = ARTIFACT_DIR / "competition_misconception_classifier.joblib"
    joblib.dump(
        {
            "pipeline": final_model,
            "model_name": "unweighted word/character TF-IDF LinearSVC",
            "training_dataset": ARCHIVE_PATH.name,
            "target": TARGET,
            "training_rows": len(rows),
            "input": (
                "grade, topic_name, question_text, and transcription_steps "
                "combined by build_model_text"
            ),
        },
        model_path,
        compress=3,
    )

    report = {
        "dataset": ARCHIVE_PATH.name,
        "target": TARGET,
        "model": "unweighted word/character TF-IDF LinearSVC",
        "split": {
            "method": "25 percent grouped holdout by question_id",
            "random_seed": 42,
            "train_rows": int(len(train_indices)),
            "test_rows": int(len(test_indices)),
            "train_question_groups": int(len(set(groups[train_indices]))),
            "test_question_groups": int(len(set(groups[test_indices]))),
            "train_classes": int(len(set(train_labels))),
            "test_rows_with_label_seen_in_train": int(known_mask.sum()),
            "test_rows_with_unseen_label": int((~known_mask).sum()),
            "test_classes_with_label_seen_in_train": int(
                len(set(known_test_labels))
            ),
        },
        "evaluation_on_seen_test_labels": evaluation,
        "strict_accuracy_all_test_rows": strict_accuracy,
        "majority_baseline_on_seen_test_labels": baseline_metrics,
        "artifact": str(model_path),
        "limitations": [
            "The metrics are from one internal grouped holdout, not the unlabeled test.csv.",
            "The two holdout rows with labels absent from training are excluded from class metrics and counted as incorrect in strict accuracy.",
            "This is an experimental text model, not the existing seven-category backend classifier.",
            "No generated or unreviewed labels were added.",
        ],
    }
    report_path = ARTIFACT_DIR / "competition_misconception_evaluation.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
