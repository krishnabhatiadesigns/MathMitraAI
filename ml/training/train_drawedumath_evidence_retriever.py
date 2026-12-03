from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import GroupShuffleSplit
from sklearn.neighbors import NearestNeighbors

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from ml.text_metrics import answer_metrics, normalize_answer


DATA_DIR = ROOT / "ml" / "datasets" / "ingested"
DATA_PATH = DATA_DIR / "drawedumath_teacher_qa.jsonl"
INGESTION_REPORT_PATH = DATA_DIR / "ingestion_report.json"
MODEL_PATH = DATA_DIR / "drawedumath_teacher_evidence_retriever.joblib"
REPORT_PATH = DATA_DIR / "drawedumath_teacher_evidence_retriever_report.json"
RANDOM_SEED = 42
TEST_SIZE = 0.25


def load_evidence_rows(path: Path = DATA_PATH) -> list[dict[str, str]]:
    rows = [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    required_fields = {
        "source",
        "problem_id",
        "image_sha256",
        "teacher_description",
        "teacher_question",
        "teacher_answer",
        "annotation_provenance",
        "label_status",
    }
    if not rows:
        raise RuntimeError(f"No DrawEduMath evidence rows found at {path}.")
    for row in rows:
        missing_fields = required_fields - row.keys()
        if missing_fields:
            raise RuntimeError(
                "DrawEduMath evidence row is missing required fields: "
                + ", ".join(sorted(missing_fields))
            )
        if (
            row["source"] != "DrawEduMath"
            or row["annotation_provenance"] != "teacher-written"
            or row["label_status"]
            != "teacher_evidence_only_not_misconception_label"
        ):
            raise RuntimeError(
                "Only provenance-checked teacher evidence may be used."
            )
        if not row["problem_id"] or not row["image_sha256"]:
            raise RuntimeError(
                "DrawEduMath evidence rows must have problem and image IDs."
            )
        if (
            not row["teacher_description"]
            or not row["teacher_question"]
            or not row["teacher_answer"]
        ):
            raise RuntimeError("DrawEduMath evidence rows must contain text.")
    return rows


def build_query(row: dict[str, str]) -> str:
    return (
        f"Teacher observation: {row['teacher_description']}\n"
        f"Teacher question: {row['teacher_question']}"
    )


def split_by_problem(
    rows: list[dict[str, str]],
) -> tuple[np.ndarray, np.ndarray]:
    groups = np.asarray([row["problem_id"] for row in rows], dtype=str)
    if len(set(groups)) < 2:
        raise RuntimeError("At least two problem groups are needed for evaluation.")
    splitter = GroupShuffleSplit(
        n_splits=1,
        test_size=TEST_SIZE,
        random_state=RANDOM_SEED,
    )
    train_indices, test_indices = next(
        splitter.split(np.zeros(len(rows)), groups=groups)
    )
    train_problems = set(groups[train_indices])
    test_problems = set(groups[test_indices])
    if train_problems & test_problems:
        raise RuntimeError("Problem groups leaked across the evaluation split.")
    train_images = {rows[index]["image_sha256"] for index in train_indices}
    test_images = {rows[index]["image_sha256"] for index in test_indices}
    if train_images & test_images:
        raise RuntimeError("Image groups leaked across the evaluation split.")
    return train_indices, test_indices


def source_sha256() -> str | None:
    if not INGESTION_REPORT_PATH.is_file():
        return None
    data = json.loads(INGESTION_REPORT_PATH.read_text(encoding="utf-8"))
    drawedumath_entry = next(
        (
            entry
            for entry in data.get("report", [])
            if entry.get("source") == "DrawEduMath"
        ),
        None,
    )
    return drawedumath_entry.get("source_sha256") if drawedumath_entry else None


def main() -> None:
    rows = load_evidence_rows()
    train_indices, test_indices = split_by_problem(rows)
    queries = [build_query(row) for row in rows]
    answers = [row["teacher_answer"] for row in rows]
    groups = [row["problem_id"] for row in rows]
    train_queries = [queries[index] for index in train_indices]
    train_answers = [answers[index] for index in train_indices]
    test_queries = [queries[index] for index in test_indices]
    test_answers = [answers[index] for index in test_indices]

    vectorizer = TfidfVectorizer(
        ngram_range=(1, 2),
        min_df=2,
        max_features=100_000,
        sublinear_tf=True,
    )
    train_features = vectorizer.fit_transform(train_queries)
    test_features = vectorizer.transform(test_queries)
    retriever = NearestNeighbors(n_neighbors=1, metric="cosine", algorithm="brute")
    retriever.fit(train_features)
    distances, neighbors = retriever.kneighbors(test_features)
    predictions = [train_answers[index] for index in neighbors[:, 0]]
    majority_answer = Counter(train_answers).most_common(1)[0][0]
    baseline_predictions = [majority_answer] * len(test_answers)

    train_problem_ids = {groups[index] for index in train_indices}
    test_problem_ids = {groups[index] for index in test_indices}
    train_image_ids = {rows[index]["image_sha256"] for index in train_indices}
    test_image_ids = {rows[index]["image_sha256"] for index in test_indices}
    train_queries_normalized = {
        normalize_answer(query) for query in train_queries
    }
    exact_query_overlap = sum(
        normalize_answer(query) in train_queries_normalized for query in test_queries
    )

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "vectorizer": vectorizer,
            "retriever": retriever,
            "answers": train_answers,
            "model_name": "word unigram/bigram TF-IDF cosine nearest-neighbor retrieval",
            "input": "teacher description and teacher question",
            "target": "teacher-written answer",
            "training_problem_ids": sorted(train_problem_ids),
            "source_license": "CC-BY-NC-4.0",
        },
        MODEL_PATH,
        compress=3,
    )

    report = {
        "dataset": "DrawEduMath teacher-written QA and image descriptions",
        "source_sha256": source_sha256(),
        "task": (
            "Retrieve a similar teacher-written answer from a held-out teacher "
            "description and question; this is not misconception classification."
        ),
        "model": "word unigram/bigram TF-IDF cosine nearest-neighbor retrieval",
        "split": {
            "method": "75/25 GroupShuffleSplit by problem_id",
            "random_seed": RANDOM_SEED,
            "train_rows": int(len(train_indices)),
            "test_rows": int(len(test_indices)),
            "train_problem_groups": len(train_problem_ids),
            "test_problem_groups": len(test_problem_ids),
            "train_images": len(train_image_ids),
            "test_images": len(test_image_ids),
            "image_overlap": len(train_image_ids & test_image_ids),
            "exact_query_overlap": exact_query_overlap,
        },
        "retrieval_test_metrics": {
            **answer_metrics(predictions, test_answers),
            "mean_top1_cosine_similarity": float(np.mean(1 - distances[:, 0])),
        },
        "majority_answer_baseline_metrics": answer_metrics(
            baseline_predictions,
            test_answers,
        ),
        "artifact": str(MODEL_PATH),
        "limitations": [
            "Teacher answers are image-specific open-ended references, not misconception labels or independently verified correctness labels.",
            "The input includes the teacher-written description for the held-out image; this does not evaluate inference from a raw student image.",
            "Exact match and token F1 measure lexical similarity to one reference, not pedagogical quality or mathematical correctness.",
            "The held-out split is grouped by problem_id; this is one internal split, not external validation.",
            "DrawEduMath is US K-12 data and is not representative of NCERT/CBSE learners.",
            "The data and trained retrieval index are licensed for non-commercial use only.",
        ],
    }
    REPORT_PATH.write_text(
        json.dumps(report, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
