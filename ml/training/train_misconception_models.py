import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.tree import DecisionTreeClassifier


ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = ROOT / "ml" / "datasets" / "synthetic_misconceptions.csv"
ARTIFACT_DIR = ROOT / "ml" / "artifacts"

CATEGORICAL_FEATURES = [
    "educational_level",
    "curriculum_profile",
    "topic",
    "question_id",
    "expected_answer",
    "student_response",
]
TARGET = "error_category"


def main() -> None:
    frame = pd.read_csv(DATA_PATH)
    if frame.empty:
        raise RuntimeError("Synthetic misconception dataset is empty.")

    if frame[TARGET].value_counts().min() < 2:
        raise RuntimeError("The synthetic dataset needs at least 2 records per class.")

    train_frame, test_frame = train_test_split(
        frame,
        test_size=0.25,
        random_state=42,
        stratify=frame[TARGET],
    )

    preprocessor = ColumnTransformer(
        [
            (
                "categorical",
                OneHotEncoder(handle_unknown="ignore"),
                CATEGORICAL_FEATURES,
            )
        ]
    )
    candidates = {
        "decision_tree": DecisionTreeClassifier(
            random_state=42,
            max_depth=8,
            class_weight="balanced",
        ),
        "random_forest": RandomForestClassifier(
            n_estimators=120,
            random_state=42,
            class_weight="balanced",
            max_depth=10,
        ),
    }

    evaluations = {}
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    for name, classifier in candidates.items():
        pipeline = Pipeline(
            [
                ("preprocessor", preprocessor),
                ("classifier", classifier),
            ]
        )
        pipeline.fit(train_frame[CATEGORICAL_FEATURES], train_frame[TARGET])
        predictions = pipeline.predict(test_frame[CATEGORICAL_FEATURES])

        report = classification_report(
            test_frame[TARGET],
            predictions,
            output_dict=True,
            zero_division=0,
        )
        evaluations[name] = {
            "accuracy": report["accuracy"],
            "macro_precision": report["macro avg"]["precision"],
            "macro_recall": report["macro avg"]["recall"],
            "macro_f1": report["macro avg"]["f1-score"],
            "confusion_matrix": confusion_matrix(
                test_frame[TARGET],
                predictions,
                labels=sorted(frame[TARGET].unique()),
            ).tolist(),
            "labels": sorted(frame[TARGET].unique()),
        }

    best_name = max(
        evaluations,
        key=lambda name: evaluations[name]["macro_f1"],
    )
    best_classifier = candidates[best_name]
    best_pipeline = Pipeline(
        [
            ("preprocessor", preprocessor),
            ("classifier", best_classifier),
        ]
    )
    best_pipeline.fit(frame[CATEGORICAL_FEATURES], frame[TARGET])
    joblib.dump(
        {
            "pipeline": best_pipeline,
            "model_name": best_name,
            "training_dataset": "synthetic_misconceptions.csv",
            "training_type": "synthetic",
        },
        ARTIFACT_DIR / "misconception_classifier.joblib",
    )

    report = {
        "data_source": "synthetic",
        "data_limitations": (
            "Small synthetic dataset for prototype demonstration; no real student "
            "behaviour, generalisation claim, or educational validity claim."
        ),
        "split": "25 percent held-out random stratified split",
        "evaluations": evaluations,
        "selected_model": best_name,
    }
    (ARTIFACT_DIR / "misconception_evaluation.json").write_text(
        json.dumps(report, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
