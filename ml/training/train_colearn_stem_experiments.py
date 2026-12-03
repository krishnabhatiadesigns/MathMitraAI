from __future__ import annotations

import hashlib
import json
import re
import sys
from collections import Counter
from pathlib import Path

import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import classification_report
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.svm import LinearSVC
from sklearn.neighbors import NearestNeighbors

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from ml.text_metrics import answer_metrics, normalize_answer


DATA_DIR = ROOT / "ml" / "datasets" / "ingested"
DATA_PATH = DATA_DIR / "colearn_stem.jsonl"
ARCHIVE_PATH = Path.home() / "Downloads" / "Archive.zip"
MODEL_PATH = DATA_DIR / "colearn_stem_experiments.joblib"
REPORT_PATH = DATA_DIR / "colearn_stem_experiments_report.json"
RANDOM_SEED = 42
TEST_SIZE = 0.25
STEM_SUBJECTS = {"Math", "Physics", "Chemistry"}


def load_rows(path: Path = DATA_PATH) -> list[dict[str, str]]:
    rows = [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if not rows:
        raise RuntimeError(f"No CoLearn STEM rows found at {path}.")
    for row in rows:
        if row.get("source") != "CoLearn AI Tutor dataset":
            raise RuntimeError("Only the indexed CoLearn AI Tutor dataset is supported.")
        if row.get("subject") not in STEM_SUBJECTS:
            raise RuntimeError(f"Unexpected CoLearn STEM subject: {row.get('subject')}")
        if row.get("misconception_label") is not None:
            raise RuntimeError(
                "CoLearn STEM examples do not provide reviewed misconception labels."
            )
        if row.get("review_status") != "dataset_example_unreviewed":
            raise RuntimeError("CoLearn STEM rows must retain their unreviewed status.")
        if not row.get("blooms_taxonomy", "").strip():
            raise RuntimeError("CoLearn STEM row is missing its Bloom taxonomy field.")
    return rows


def build_query(row: dict[str, str]) -> str:
    fields = (
        ("subject", row.get("subject", "").strip()),
        ("grade", row.get("grade", "").strip()),
        ("difficulty", row.get("difficulty", "").strip()),
        ("type", row.get("question_type", "").strip()),
        ("question", row.get("question_text_english", "").strip()),
    )
    return " ".join(f"{name} {value}" for name, value in fields if value)


def usable_solution_rows(
    rows: list[dict[str, str]],
) -> tuple[list[dict[str, str]], dict[str, int]]:
    usable = []
    missing_question = 0
    missing_solution = 0
    for row in rows:
        question = row.get("question_text_english", "").strip()
        solution = row.get("solution_text_english", "").strip()
        if not question:
            missing_question += 1
        if not solution:
            missing_solution += 1
        if question and solution:
            usable.append(row)
    if not usable:
        raise RuntimeError("No CoLearn STEM rows have both question and solution text.")
    return usable, {
        "source_rows": len(rows),
        "usable_rows": len(usable),
        "skipped_missing_question": missing_question,
        "skipped_missing_solution": missing_solution,
    }


def split_by_question(
    rows: list[dict[str, str]],
) -> tuple[np.ndarray, np.ndarray]:
    groups = np.asarray(
        [normalize_answer(row["question_text_english"]) for row in rows],
        dtype=str,
    )
    if len(set(groups)) < 2:
        raise RuntimeError("At least two unique question groups are needed.")
    splitter = GroupShuffleSplit(
        n_splits=1,
        test_size=TEST_SIZE,
        random_state=RANDOM_SEED,
    )
    train_indices, test_indices = next(
        splitter.split(np.zeros(len(rows)), groups=groups)
    )
    if set(groups[train_indices]) & set(groups[test_indices]):
        raise RuntimeError("Duplicate questions leaked across the evaluation split.")
    return train_indices, test_indices


def bloom_code(label: str) -> str:
    match = re.match(r"^(C[1-6])(?:\s|$)", label.strip())
    if not match:
        raise ValueError(f"Unexpected Bloom taxonomy label: {label!r}")
    return match.group(1)


def build_bloom_classifier() -> Pipeline:
    features = FeatureUnion(
        [
            (
                "word",
                TfidfVectorizer(
                    ngram_range=(1, 2),
                    min_df=2,
                    sublinear_tf=True,
                    max_features=20_000,
                ),
            ),
            (
                "character",
                TfidfVectorizer(
                    analyzer="char",
                    ngram_range=(2, 5),
                    min_df=2,
                    sublinear_tf=True,
                    max_features=30_000,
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
                    class_weight="balanced",
                    max_iter=5000,
                    random_state=RANDOM_SEED,
                ),
            ),
        ]
    )


def taxonomy_metrics(
    references: list[str],
    predictions: list[str],
    labels: list[str],
) -> dict:
    result = classification_report(
        references,
        predictions,
        labels=labels,
        output_dict=True,
        zero_division=0,
    )
    return {
        "accuracy": float(result["accuracy"]),
        "macro_f1": float(result["macro avg"]["f1-score"]),
        "weighted_f1": float(result["weighted avg"]["f1-score"]),
        "per_class": {
            label: {
                key: float(result[label][key])
                for key in ("precision", "recall", "f1-score", "support")
            }
            for label in labels
        },
    }


def archive_sha256(path: Path) -> str | None:
    if not path.is_file():
        return None
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    source_rows = load_rows()
    retrieval_rows, retrieval_data_summary = usable_solution_rows(source_rows)
    retrieval_train_indices, retrieval_test_indices = split_by_question(
        retrieval_rows
    )
    retrieval_queries = [build_query(row) for row in retrieval_rows]
    retrieval_answers = [
        row["solution_text_english"].strip() for row in retrieval_rows
    ]
    retrievers: dict[str, dict] = {}
    retrieval_predictions: list[str] = []
    retrieval_references: list[str] = []
    retrieval_baseline_predictions: list[str] = []
    retrieval_by_subject: dict[str, dict] = {}

    for subject in sorted(STEM_SUBJECTS):
        train_indices = [
            index
            for index in retrieval_train_indices
            if retrieval_rows[index]["subject"] == subject
        ]
        test_indices = [
            index
            for index in retrieval_test_indices
            if retrieval_rows[index]["subject"] == subject
        ]
        if not train_indices or not test_indices:
            raise RuntimeError(
                f"The grouped split must contain train and test rows for {subject}."
            )
        train_queries = [retrieval_queries[index] for index in train_indices]
        train_answers = [retrieval_answers[index] for index in train_indices]
        test_queries = [retrieval_queries[index] for index in test_indices]
        test_answers = [retrieval_answers[index] for index in test_indices]
        vectorizer = TfidfVectorizer(
            ngram_range=(1, 2),
            min_df=1,
            max_features=40_000,
            sublinear_tf=True,
        )
        train_features = vectorizer.fit_transform(train_queries)
        test_features = vectorizer.transform(test_queries)
        retriever = NearestNeighbors(
            n_neighbors=1,
            metric="cosine",
            algorithm="brute",
        )
        retriever.fit(train_features)
        distances, neighbors = retriever.kneighbors(test_features)
        predictions = [train_answers[index] for index in neighbors[:, 0]]
        majority_answer = Counter(train_answers).most_common(1)[0][0]
        baseline_predictions = [majority_answer] * len(test_answers)
        retrieval_predictions.extend(predictions)
        retrieval_references.extend(test_answers)
        retrieval_baseline_predictions.extend(baseline_predictions)
        retrieval_by_subject[subject] = {
            "train_rows": len(train_indices),
            "test_rows": len(test_indices),
            "retriever": answer_metrics(predictions, test_answers),
            "majority_solution_baseline": answer_metrics(
                baseline_predictions,
                test_answers,
            ),
            "mean_top1_cosine_similarity": float(np.mean(1 - distances[:, 0])),
        }
        retrievers[subject] = {
            "vectorizer": vectorizer,
            "retriever": retriever,
            "solutions": train_answers,
        }

    bloom_rows = [
        row
        for row in source_rows
        if row.get("question_text_english", "").strip()
        and row.get("blooms_taxonomy", "").strip()
    ]
    bloom_train_indices, bloom_test_indices = split_by_question(bloom_rows)
    bloom_queries = [build_query(row) for row in bloom_rows]
    bloom_labels = [bloom_code(row["blooms_taxonomy"]) for row in bloom_rows]
    train_queries = [bloom_queries[index] for index in bloom_train_indices]
    test_queries = [bloom_queries[index] for index in bloom_test_indices]
    train_labels = [bloom_labels[index] for index in bloom_train_indices]
    test_labels = [bloom_labels[index] for index in bloom_test_indices]
    classes = sorted(set(bloom_labels))
    bloom_classifier = build_bloom_classifier()
    bloom_classifier.fit(train_queries, train_labels)
    bloom_predictions = bloom_classifier.predict(test_queries).tolist()
    majority_label = Counter(train_labels).most_common(1)[0][0]
    bloom_baseline_predictions = [majority_label] * len(test_labels)
    bloom_train_groups = {
        normalize_answer(bloom_rows[index]["question_text_english"])
        for index in bloom_train_indices
    }
    bloom_test_groups = {
        normalize_answer(bloom_rows[index]["question_text_english"])
        for index in bloom_test_indices
    }
    bloom_test_by_subject = Counter(
        bloom_rows[index]["subject"] for index in bloom_test_indices
    )
    bloom_reference_by_subject: dict[str, list[str]] = {}
    bloom_prediction_by_subject: dict[str, list[str]] = {}
    for index, prediction in zip(bloom_test_indices, bloom_predictions):
        subject = bloom_rows[index]["subject"]
        bloom_reference_by_subject.setdefault(subject, []).append(
            bloom_labels[index]
        )
        bloom_prediction_by_subject.setdefault(subject, []).append(prediction)

    source_digest = archive_sha256(ARCHIVE_PATH)
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "retrievers_by_subject": retrievers,
            "bloom_classifier": bloom_classifier,
            "bloom_classes": classes,
            "model_name": (
                "subject-specific TF-IDF solution retrieval and "
                "TF-IDF/LinearSVC Bloom taxonomy classifier"
            ),
            "source_archive_sha256": source_digest,
            "license_status": "not provided in local archive; do not redistribute",
        },
        MODEL_PATH,
        compress=3,
    )

    report = {
        "dataset": "local CoLearn STEM archive",
        "source_archive_sha256": source_digest,
        "subjects": dict(
            Counter(row["subject"] for row in source_rows)
        ),
        "solution_retrieval": {
            "task": (
                "Retrieve a dataset-provided solution from subject, grade, "
                "difficulty, question type, and English question text."
            ),
            "data": retrieval_data_summary,
            "split": {
                "method": "75/25 GroupShuffleSplit by normalized question text",
                "random_seed": RANDOM_SEED,
                "train_rows": int(len(retrieval_train_indices)),
                "test_rows": int(len(retrieval_test_indices)),
                "question_group_overlap": 0,
            },
            "overall_retriever": answer_metrics(
                retrieval_predictions,
                retrieval_references,
            ),
            "overall_majority_solution_baseline": answer_metrics(
                retrieval_baseline_predictions,
                retrieval_references,
            ),
            "by_subject": retrieval_by_subject,
        },
        "bloom_taxonomy_experiment": {
            "task": (
                "Predict the dataset-provided Bloom cognitive-level code from "
                "question metadata and English question text; this does not "
                "measure mathematical reasoning correctness."
            ),
            "rows": len(bloom_rows),
            "label_counts": dict(Counter(bloom_labels)),
            "split": {
                "method": "75/25 GroupShuffleSplit by normalized question text",
                "random_seed": RANDOM_SEED,
                "train_rows": int(len(bloom_train_indices)),
                "test_rows": int(len(bloom_test_indices)),
                "train_question_groups": len(bloom_train_groups),
                "test_question_groups": len(bloom_test_groups),
                "question_group_overlap": len(
                    bloom_train_groups & bloom_test_groups
                ),
                "test_rows_by_subject": dict(bloom_test_by_subject),
            },
            "classifier": taxonomy_metrics(
                test_labels,
                bloom_predictions,
                classes,
            ),
            "majority_label_baseline": taxonomy_metrics(
                test_labels,
                bloom_baseline_predictions,
                classes,
            ),
            "classifier_by_subject": {
                subject: taxonomy_metrics(
                    bloom_reference_by_subject[subject],
                    bloom_prediction_by_subject[subject],
                    classes,
                )
                for subject in sorted(bloom_reference_by_subject)
            },
        },
        "artifact": str(MODEL_PATH),
        "license_status": (
            "The supplied local archive has no license or terms file. Keep the "
            "dataset and model local pending rights verification."
        ),
        "limitations": [
            "Solutions are dataset-provided and not independently verified as correct.",
            "All examples have dataset_example_unreviewed status; no misconception labels are available or inferred.",
            "Retrieval metrics compare text to one solution string and do not establish mathematical correctness.",
            "Bloom classification predicts source metadata, not reasoning quality or a learner's understanding.",
            "Question/solution images, audio, and video fields are not used in these text-only experiments.",
            "Results use one grouped holdout on a small archive and require external educator review.",
        ],
    }
    REPORT_PATH.write_text(
        json.dumps(report, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
