from __future__ import annotations

import hashlib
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
DATA_PATH = DATA_DIR / "colearn_ai_tutor_math.jsonl"
ARCHIVE_PATH = Path.home() / "Downloads" / "Archive.zip"
MODEL_PATH = DATA_DIR / "colearn_solution_retriever.joblib"
REPORT_PATH = DATA_DIR / "colearn_solution_retrieval_report.json"
RANDOM_SEED = 42
TEST_SIZE = 0.25


def load_rows(path: Path = DATA_PATH) -> list[dict[str, str]]:
    rows = [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if not rows:
        raise RuntimeError(f"No CoLearn rows found at {path}.")
    for row in rows:
        if row.get("source") != "CoLearn AI Tutor dataset":
            raise RuntimeError("Only the indexed CoLearn AI Tutor dataset is supported.")
        if row.get("subject") != "Math":
            raise RuntimeError("The CoLearn experiment expects Math rows only.")
        if row.get("misconception_label") is not None:
            raise RuntimeError(
                "CoLearn examples do not provide reviewed misconception labels."
            )
        if row.get("solution_text_is_line_level_ocr_ground_truth") is not False:
            raise RuntimeError(
                "CoLearn solutions must not be treated as OCR ground truth."
            )
    return rows


def build_query(row: dict[str, str]) -> str:
    fields = (
        ("grade", row.get("grade", "").strip()),
        ("difficulty", row.get("difficulty", "").strip()),
        ("type", row.get("question_type", "").strip()),
        ("question", row.get("question_text_english", "").strip()),
    )
    return " ".join(f"{name} {value}" for name, value in fields if value)


def usable_rows(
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
        raise RuntimeError("No CoLearn rows have both question and solution text.")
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
    rows, data_summary = usable_rows(source_rows)
    train_indices, test_indices = split_by_question(rows)
    queries = [build_query(row) for row in rows]
    answers = [row["solution_text_english"].strip() for row in rows]
    train_queries = [queries[index] for index in train_indices]
    train_answers = [answers[index] for index in train_indices]
    test_queries = [queries[index] for index in test_indices]
    test_answers = [answers[index] for index in test_indices]

    vectorizer = TfidfVectorizer(
        ngram_range=(1, 2),
        min_df=1,
        max_features=40_000,
        sublinear_tf=True,
    )
    train_features = vectorizer.fit_transform(train_queries)
    test_features = vectorizer.transform(test_queries)
    retriever = NearestNeighbors(n_neighbors=1, metric="cosine", algorithm="brute")
    retriever.fit(train_features)
    distances, neighbors = retriever.kneighbors(test_features)
    predictions = [train_answers[index] for index in neighbors[:, 0]]
    majority_solution = Counter(train_answers).most_common(1)[0][0]
    baseline_predictions = [majority_solution] * len(test_answers)

    train_question_groups = {
        normalize_answer(rows[index]["question_text_english"])
        for index in train_indices
    }
    test_question_groups = {
        normalize_answer(rows[index]["question_text_english"])
        for index in test_indices
    }
    train_images = {
        rows[index]["question_image_member"]
        for index in train_indices
        if rows[index]["question_image_member"]
    }
    test_images = {
        rows[index]["question_image_member"]
        for index in test_indices
        if rows[index]["question_image_member"]
    }
    image_overlap = len(train_images & test_images)

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    source_digest = archive_sha256(ARCHIVE_PATH)
    joblib.dump(
        {
            "vectorizer": vectorizer,
            "retriever": retriever,
            "solutions": train_answers,
            "model_name": "word unigram/bigram TF-IDF cosine nearest-neighbor retrieval",
            "input": "grade, difficulty, question type, and English question text",
            "target": "dataset-provided English solution text",
            "training_question_groups": sorted(train_question_groups),
            "source_archive_sha256": source_digest,
            "license_status": "not provided in local archive; do not redistribute",
        },
        MODEL_PATH,
        compress=3,
    )

    report = {
        "dataset": "local CoLearn AI Tutor Math archive",
        "source_archive_sha256": source_digest,
        "task": (
            "Retrieve a similar dataset-provided solution from question metadata "
            "and English question text; not misconception classification."
        ),
        "model": "word unigram/bigram TF-IDF cosine nearest-neighbor retrieval",
        "data": data_summary,
        "split": {
            "method": "75/25 GroupShuffleSplit by normalized question text",
            "random_seed": RANDOM_SEED,
            "train_rows": int(len(train_indices)),
            "test_rows": int(len(test_indices)),
            "train_question_groups": len(train_question_groups),
            "test_question_groups": len(test_question_groups),
            "question_group_overlap": len(
                train_question_groups & test_question_groups
            ),
            "question_image_overlap": image_overlap,
        },
        "retrieval_test_metrics": {
            **answer_metrics(predictions, test_answers),
            "mean_top1_cosine_similarity": float(np.mean(1 - distances[:, 0])),
        },
        "majority_solution_baseline_metrics": answer_metrics(
            baseline_predictions,
            test_answers,
        ),
        "artifact": str(MODEL_PATH),
        "license_status": (
            "No license or terms file was present in the supplied local archive. "
            "Keep data and model local; verify rights before redistribution or use."
        ),
        "limitations": [
            "Solutions are dataset-provided text, not independently teacher-verified ground truth.",
            "The retrieval task uses text only; paired question and solution images are not evaluated.",
            "Exact match and token F1 measure lexical similarity to one solution string, not mathematical correctness.",
            "One grouped holdout on a small dataset is exploratory, not external validation.",
            "No misconception labels are available or inferred.",
        ],
    }
    REPORT_PATH.write_text(
        json.dumps(report, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
