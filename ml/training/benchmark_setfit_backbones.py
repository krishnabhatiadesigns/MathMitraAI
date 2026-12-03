from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path
from typing import TypedDict

from sklearn.metrics import accuracy_score, classification_report, f1_score

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from ml.misconception_text import build_setfit_text
from ml.teacher_labeled_misconceptions import (
    grouped_cross_validation_splits,
    leakage_safe_group_ids,
    load_teacher_reviewed_rows,
)


class CommonTrainingSettings(TypedDict):
    batch_size: int
    body_learning_rate: float
    seed: int
    use_amp: bool


class TrainingPreset(TypedDict):
    num_epochs: int
    num_iterations: int


class ResolvedTrainingSettings(CommonTrainingSettings, TrainingPreset):
    pass


DATA_PATH = ROOT / "ml" / "datasets" / "teacher_labeled_misconceptions.csv"
REPORT_PATH = ROOT / "ml" / "artifacts" / "setfit_backbone_comparison.json"
BACKBONES = {
    "minilm": {
        "model": "sentence-transformers/all-MiniLM-L6-v2",
        "license": "apache-2.0",
    },
    "mpnet": {
        "model": "sentence-transformers/all-mpnet-base-v2",
        "license": "apache-2.0",
    },
}
TRAINING_SETTINGS: CommonTrainingSettings = {
    "batch_size": 8,
    "body_learning_rate": 2e-5,
    "seed": 42,
    "use_amp": False,
}
TRAINING_PRESETS: dict[str, TrainingPreset] = {
    "standard": {"num_epochs": 1, "num_iterations": 5},
    "more_pairs": {"num_epochs": 1, "num_iterations": 10},
}


def resolve_training_settings(preset_name: str) -> ResolvedTrainingSettings:
    if preset_name not in TRAINING_PRESETS:
        raise ValueError(f"Unsupported training preset: {preset_name}")
    preset = TRAINING_PRESETS[preset_name]
    return {
        "batch_size": TRAINING_SETTINGS["batch_size"],
        "body_learning_rate": TRAINING_SETTINGS["body_learning_rate"],
        "seed": TRAINING_SETTINGS["seed"],
        "use_amp": TRAINING_SETTINGS["use_amp"],
        "num_epochs": preset["num_epochs"],
        "num_iterations": preset["num_iterations"],
    }


def benchmark_backbones(
    rows: list[dict[str, str]],
    model_names: list[str],
    settings_names: list[str] | None = None,
    n_splits: int = 3,
) -> dict[str, object]:
    unknown_models = sorted(set(model_names) - set(BACKBONES))
    if unknown_models:
        raise ValueError(f"Unsupported backbone names: {unknown_models}")
    if not model_names:
        raise ValueError("Select at least one free SetFit backbone.")
    if settings_names is None:
        settings_names = sorted(TRAINING_PRESETS)
    unknown_settings = sorted(set(settings_names) - set(TRAINING_PRESETS))
    if unknown_settings:
        raise ValueError(f"Unsupported training presets: {unknown_settings}")
    if not settings_names:
        raise ValueError("Select at least one training preset.")

    splits = grouped_cross_validation_splits(rows, n_splits)
    from datasets import Dataset
    from setfit import SetFitModel, Trainer, TrainingArguments

    labels = sorted({row["error_category"].strip() for row in rows})
    label_ids = {label: index for index, label in enumerate(labels)}
    all_texts = [build_setfit_text(row) for row in rows]
    results: dict[str, object] = {}

    for backbone_name in model_names:
        backbone = BACKBONES[backbone_name]
        for settings_name in settings_names:
            training_settings = resolve_training_settings(settings_name)
            out_of_fold_predictions: list[str | None] = [None] * len(rows)
            fold_reports = []
            for fold_number, (train_indices, test_indices) in enumerate(splits, start=1):
                train_dataset = Dataset.from_dict(
                    {
                        "text": [all_texts[index] for index in train_indices],
                        "label": [
                            label_ids[rows[index]["error_category"].strip()]
                            for index in train_indices
                        ],
                    }
                )
                test_texts = [all_texts[index] for index in test_indices]
                expected = [
                    rows[index]["error_category"].strip() for index in test_indices
                ]
                with tempfile.TemporaryDirectory(
                    prefix="mathmitra-setfit-cv-"
                ) as temp_dir:
                    training_arguments = TrainingArguments(
                        output_dir=temp_dir,
                        batch_size=training_settings["batch_size"],
                        num_epochs=training_settings["num_epochs"],
                        num_iterations=training_settings["num_iterations"],
                        body_learning_rate=training_settings["body_learning_rate"],
                        seed=training_settings["seed"],
                        use_amp=training_settings["use_amp"],
                        report_to="none",
                        show_progress_bar=True,
                    )
                    model = SetFitModel.from_pretrained(
                        backbone["model"],
                        labels=labels,
                    )
                    trainer = Trainer(
                        model=model,
                        args=training_arguments,
                        train_dataset=train_dataset,
                    )
                    trainer.train()
                    predictions = [str(value) for value in model.predict(test_texts)]

                for index, prediction in zip(test_indices, predictions, strict=True):
                    out_of_fold_predictions[index] = prediction
                fold_reports.append(
                    {
                        "fold": fold_number,
                        "test_rows": len(test_indices),
                        "accuracy": float(accuracy_score(expected, predictions)),
                        "macro_f1": float(
                            f1_score(
                                expected,
                                predictions,
                                labels=labels,
                                average="macro",
                                zero_division=0,
                            )
                        ),
                    }
                )

            if any(value is None for value in out_of_fold_predictions):
                raise RuntimeError(
                    "Cross-validation did not produce every held-out prediction."
                )
            predictions = [str(value) for value in out_of_fold_predictions]
            expected = [row["error_category"].strip() for row in rows]
            results[f"{backbone_name}:{settings_name}"] = {
                "model": backbone["model"],
                "license": backbone["license"],
                "training_preset": settings_name,
                "training_settings": training_settings,
                "accuracy": float(accuracy_score(expected, predictions)),
                "macro_f1": float(
                    f1_score(
                        expected,
                        predictions,
                        labels=labels,
                        average="macro",
                        zero_division=0,
                    )
                ),
                "classification_report": classification_report(
                    expected,
                    predictions,
                    labels=labels,
                    output_dict=True,
                    zero_division=0,
                ),
                "folds": fold_reports,
            }

    return {
        "status": "teacher_reviewed_grouped_cross_validation",
        "data_source": "teacher-reviewed only",
        "rows": len(rows),
        "labels": labels,
        "independent_groups": len(set(leakage_safe_group_ids(rows))),
        "group_columns": ["question_id", "learner_group_id"],
        "fold_count": n_splits,
        "common_training_settings": TRAINING_SETTINGS,
        "training_presets": TRAINING_PRESETS,
        "models": results,
        "limitations": (
            "Cross-validation agreement with teacher labels is not proof of "
            "classroom accuracy. Review label quality, class support, and "
            "confidence calibration before deployment."
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compare free SetFit backbones using teacher-reviewed grouped CV."
    )
    parser.add_argument("--dataset", type=Path, default=DATA_PATH)
    parser.add_argument("--output", type=Path, default=REPORT_PATH)
    parser.add_argument(
        "--models",
        nargs="+",
        choices=sorted(BACKBONES),
        default=sorted(BACKBONES),
    )
    parser.add_argument(
        "--settings",
        nargs="+",
        choices=sorted(TRAINING_PRESETS),
        default=sorted(TRAINING_PRESETS),
    )
    parser.add_argument("--folds", type=int, default=3)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    if args.output.exists() and not args.overwrite:
        raise FileExistsError(
            f"Refusing to overwrite {args.output}; pass --overwrite to replace it."
        )
    rows = load_teacher_reviewed_rows(args.dataset)
    report = benchmark_backbones(rows, args.models, args.settings, args.folds)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
