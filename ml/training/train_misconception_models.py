import json
import sys
from pathlib import Path

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from ml.model_features import MisconceptionFeatureEngineer


DATA_PATH = ROOT / "ml" / "datasets" / "synthetic_misconceptions.csv"
REAL_DATA_PATH = ROOT / "ml" / "datasets" / "teacher_labeled_misconceptions.csv"
ARTIFACT_DIR = ROOT / "ml" / "artifacts"

CATEGORICAL_FEATURES = [
    "educational_level",
    "curriculum_profile",
    "topic",
    "operation_pattern",
    "question_template",
    "sign",
    "ocr_hypothesis",
]
NUMERIC_FEATURES = [
    "expected_numerator",
    "expected_denominator",
    "response_numerator",
    "response_denominator",
    "numerator_delta",
    "denominator_delta",
    "same_denominator",
    "fraction_cross_product_delta",
    "sign_flip",
    "off_by_one",
    "step_index",
    "response_length",
]
TARGET = "error_category"


def main() -> None:
    raw_frame = pd.read_csv(DATA_PATH)
    if raw_frame.empty:
        raise RuntimeError("Misconception dataset is empty.")

    if "source" not in raw_frame:
        raise RuntimeError("The dataset must retain a source column.")

    label_columns = [TARGET, "misconception_label"]
    core_columns = ["question_id", "student_response"]
    conflict_mask = raw_frame.groupby(core_columns, dropna=False)[
        label_columns
    ].transform(lambda series: series.nunique()).gt(1).any(axis=1)
    conflicts = raw_frame.loc[conflict_mask]
    conflicting_counts = int(conflicts[core_columns].drop_duplicates().shape[0])
    frame = raw_frame.loc[~conflict_mask].copy()

    exact_key = core_columns + label_columns
    duplicate_count = int(frame.duplicated(exact_key).sum())
    if "evidence_quality" in frame:
        quality_rank = {"high": 3, "medium": 2, "low": 1}
        frame["_quality_rank"] = (
            frame["evidence_quality"].map(quality_rank).fillna(0)
        )
        frame = frame.sort_values("_quality_rank", ascending=False)
    frame = frame.drop_duplicates(exact_key, keep="first")
    if "_quality_rank" in frame:
        frame = frame.drop(columns="_quality_rank")

    frame = frame.reset_index(drop=True)
    synthetic_mask = frame["source"].fillna("").str.lower().str.startswith(
        ("synthetic", "rule")
    )
    synthetic_count = int(synthetic_mask.sum())
    if synthetic_count != len(frame):
        raise RuntimeError(
            "Mixed-source training is not permitted; this script requires the "
            "prototype dataset to be synthetic unless explicitly extended."
        )

    if frame[TARGET].value_counts().min() < 2:
        raise RuntimeError(
            "The cleaned synthetic dataset needs at least 2 records per class."
        )

    if frame["question_id"].nunique() < 2:
        raise RuntimeError("Grouped splitting needs at least 2 question/template groups.")

    train_indices = test_indices = None
    split_seed = None
    for seed in range(100):
        splitter = GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=seed)
        candidate_train, candidate_test = next(
            splitter.split(frame, groups=frame["question_id"])
        )
        train_classes = set(frame.iloc[candidate_train][TARGET].unique())
        test_classes = set(frame.iloc[candidate_test][TARGET].unique())
        if test_classes <= train_classes:
            train_indices, test_indices, split_seed = (
                candidate_train,
                candidate_test,
                seed,
            )
            break
    if train_indices is None:
        raise RuntimeError(
            "Could not create a grouped holdout where every test label occurs in training."
        )
    train_frame = frame.iloc[train_indices].copy()
    test_frame = frame.iloc[test_indices].copy()
    train_classes = set(train_frame[TARGET].unique())
    test_classes = set(test_frame[TARGET].unique())
    missing_train = sorted(test_classes - train_classes)
    if missing_train:
        raise RuntimeError(
            "Grouped split omitted labels from training: " + ", ".join(missing_train)
        )

    preprocessor = ColumnTransformer(
        [
            (
                "categorical",
                OneHotEncoder(handle_unknown="ignore"),
                CATEGORICAL_FEATURES,
            ),
            (
                "numeric",
                StandardScaler(),
                NUMERIC_FEATURES,
            ),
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
                ("feature_engineer", MisconceptionFeatureEngineer()),
                ("preprocessor", preprocessor),
                ("classifier", classifier),
            ]
        )
        pipeline.fit(train_frame, train_frame[TARGET])
        predictions = pipeline.predict(test_frame)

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
            ("feature_engineer", MisconceptionFeatureEngineer()),
            ("preprocessor", preprocessor),
            ("classifier", best_classifier),
        ]
    )
    best_pipeline.fit(frame, frame[TARGET])
    joblib.dump(
        {
            "pipeline": best_pipeline,
            "model_name": best_name,
            "training_dataset": "synthetic_misconceptions.csv",
            "training_type": "synthetic",
        },
        ARTIFACT_DIR / "misconception_classifier.joblib",
    )

    label_values = sorted(frame[TARGET].unique())
    per_class_metrics = {}
    for name, classifier in candidates.items():
        pipeline = Pipeline(
            [
                ("feature_engineer", MisconceptionFeatureEngineer()),
                ("preprocessor", preprocessor),
                ("classifier", classifier),
            ]
        )
        pipeline.fit(train_frame, train_frame[TARGET])
        predictions = pipeline.predict(test_frame)
        report_for_model = classification_report(
            test_frame[TARGET],
            predictions,
            labels=label_values,
            output_dict=True,
            zero_division=0,
        )
        per_class_metrics[name] = {
            label: {
                key: report_for_model[label][key]
                for key in ("precision", "recall", "f1-score", "support")
            }
            for label in label_values
        }

    real_teacher_metrics = {
        "status": "not_available",
        "genuine_reviewed_teacher_labeled_rows": 0,
        "metrics": None,
        "reason": "No genuine teacher-labeled, reviewed rows exist in the separate evaluation file.",
    }
    if REAL_DATA_PATH.exists():
        real_frame = pd.read_csv(REAL_DATA_PATH)
        required_real_columns = set(frame.columns) | {"teacher_reviewed"}
        missing_real_columns = required_real_columns - set(real_frame.columns)
        if missing_real_columns:
            raise RuntimeError(
                "Teacher evaluation file is missing required columns: "
                + ", ".join(sorted(missing_real_columns))
            )
        reviewed = real_frame["teacher_reviewed"].fillna("").astype(str).str.lower().isin(
            ("true", "yes", "reviewed")
        )
        teacher_source = real_frame["source"].fillna("").str.lower().str.contains(
            "teacher", regex=False
        )
        real_frame = real_frame.loc[reviewed & teacher_source].copy()
        if not real_frame.empty:
            real_conflicts = real_frame.groupby(core_columns, dropna=False)[
                label_columns
            ].transform(lambda series: series.nunique()).gt(1).any(axis=1)
            real_frame = real_frame.loc[~real_conflicts].drop_duplicates(
                core_columns + label_columns
            )
            real_predictions = best_pipeline.predict(real_frame)
            real_labels = sorted(
                set(frame[TARGET].unique()) | set(real_frame[TARGET].unique())
            )
            real_report = classification_report(
                real_frame[TARGET],
                real_predictions,
                labels=real_labels,
                output_dict=True,
                zero_division=0,
            )
            real_teacher_metrics = {
                "status": "measured_on_teacher_labeled_rows_only",
                "genuine_reviewed_teacher_labeled_rows": int(len(real_frame)),
                "metrics": {
                    "accuracy": real_report["accuracy"],
                    "macro_precision": real_report["macro avg"]["precision"],
                    "macro_recall": real_report["macro avg"]["recall"],
                    "macro_f1": real_report["macro avg"]["f1-score"],
                    "per_class": {
                        label: {
                            key: real_report[label][key]
                            for key in ("precision", "recall", "f1-score", "support")
                        }
                        for label in real_labels
                    },
                },
                "reason": "The rows were excluded from training and used only for evaluation.",
            }

    report = {
        "data_source": "synthetic only",
        "data_qa": {
            "raw_rows": int(len(raw_frame)),
            "conflicting_question_response_groups_dropped": conflicting_counts,
            "duplicate_rows_dropped": duplicate_count,
            "cleaned_rows": int(len(frame)),
            "synthetic_rows": synthetic_count,
            "source_values": sorted(frame["source"].unique().tolist()),
        },
        "data_limitations": (
            "Small synthetic-rule-generated dataset for prototype demonstration; "
            "no real student behavior, generalisation claim, educational validity "
            "claim, or fabricated teacher-label claim."
        ),
        "split": {
            "method": "25 percent grouped holdout",
            "group_column": "question_id",
            "random_seed": split_seed,
            "train_rows": int(len(train_frame)),
            "test_rows": int(len(test_frame)),
            "train_groups": sorted(train_frame["question_id"].unique().tolist()),
            "test_groups": sorted(test_frame["question_id"].unique().tolist()),
        },
        "synthetic_metrics": "Measured on the held-out synthetic rows only",
        "evaluations": evaluations,
        "per_class_metrics": per_class_metrics,
        "real_teacher_metrics": real_teacher_metrics,
        "selected_model": best_name,
    }
    (ARTIFACT_DIR / "misconception_evaluation.json").write_text(
        json.dumps(report, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
