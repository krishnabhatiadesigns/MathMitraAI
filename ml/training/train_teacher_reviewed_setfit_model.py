from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from ml.misconception_text import build_setfit_text
from ml.selective_prediction import calibrate_confidence_threshold
from ml.teacher_labeled_misconceptions import (
    grouped_cross_validation_splits,
    leakage_safe_group_ids,
    load_teacher_reviewed_rows,
    require_disjoint_review_groups,
)
from ml.training.benchmark_setfit_backbones import (
    BACKBONES,
    TRAINING_PRESETS,
    resolve_training_settings,
)


TRAINING_DATA_PATH = ROOT / "ml" / "datasets" / "teacher_labeled_misconceptions.csv"
OUTPUT_DIR = ROOT / "ml" / "artifacts" / "setfit_teacher_reviewed_classifier"
MINIMUM_TARGET_PRECISION = 0.90
MINIMUM_CONFIDENCE_LEVEL = 0.95
MINIMUM_ACCEPTED_GROUPS = 30


def build_training_dataset(rows: list[dict[str, str]], labels: list[str]):
    from datasets import Dataset

    label_ids = {label: index for index, label in enumerate(labels)}
    return Dataset.from_dict(
        {
            "text": [build_setfit_text(row) for row in rows],
            "label": [label_ids[row["error_category"].strip()] for row in rows],
        }
    )


def train_teacher_reviewed_model(
    training_rows: list[dict[str, str]],
    calibration_rows: list[dict[str, str]],
    *,
    backbone_name: str,
    settings_name: str,
    output_dir: Path,
    target_precision: float = 0.90,
    confidence_level: float = 0.95,
    minimum_accepted_groups: int = 30,
) -> dict[str, object]:
    if target_precision < MINIMUM_TARGET_PRECISION:
        raise ValueError(
            f"target_precision must be at least {MINIMUM_TARGET_PRECISION:.2f}."
        )
    if confidence_level < MINIMUM_CONFIDENCE_LEVEL:
        raise ValueError(
            f"confidence_level must be at least {MINIMUM_CONFIDENCE_LEVEL:.2f}."
        )
    if minimum_accepted_groups < MINIMUM_ACCEPTED_GROUPS:
        raise ValueError(
            f"minimum_accepted_groups must be at least {MINIMUM_ACCEPTED_GROUPS}."
        )
    if output_dir.exists():
        raise FileExistsError(
            f"Refusing to overwrite {output_dir}; choose a new output directory."
        )
    if backbone_name not in BACKBONES:
        raise ValueError(f"Unsupported backbone name: {backbone_name}")
    if settings_name not in TRAINING_PRESETS:
        raise ValueError(f"Unsupported training preset: {settings_name}")

    require_disjoint_review_groups(training_rows, calibration_rows)
    grouped_cross_validation_splits(training_rows)
    grouped_cross_validation_splits(calibration_rows)
    calibration_group_ids = leakage_safe_group_ids(calibration_rows)
    if len(set(calibration_group_ids)) != len(calibration_rows):
        raise ValueError(
            "The calibration dataset must contain one reviewed response per "
            "independent learner/question group."
        )

    labels = sorted({row["error_category"].strip() for row in training_rows})
    calibration_labels = {row["error_category"].strip() for row in calibration_rows}
    if calibration_labels != set(labels):
        raise ValueError(
            "Calibration data must contain every training category and no new categories."
        )

    from setfit import SetFitModel, Trainer, TrainingArguments

    output_dir.parent.mkdir(parents=True, exist_ok=True)
    settings = resolve_training_settings(settings_name)
    training_data = build_training_dataset(training_rows, labels)
    calibration_texts = [build_setfit_text(row) for row in calibration_rows]
    calibration_expected = [
        row["error_category"].strip() for row in calibration_rows
    ]
    backbone = BACKBONES[backbone_name]

    with tempfile.TemporaryDirectory(
        prefix="mathmitra-teacher-setfit-",
        dir=output_dir.parent,
    ) as temp_dir:
        temp_path = Path(temp_dir)
        training_arguments = TrainingArguments(
            output_dir=str(temp_path / "checkpoints"),
            batch_size=settings["batch_size"],
            num_epochs=settings["num_epochs"],
            num_iterations=settings["num_iterations"],
            body_learning_rate=settings["body_learning_rate"],
            seed=settings["seed"],
            use_amp=settings["use_amp"],
            report_to="none",
            show_progress_bar=True,
        )
        model = SetFitModel.from_pretrained(backbone["model"], labels=labels)
        trainer = Trainer(
            model=model,
            args=training_arguments,
            train_dataset=training_data,
        )
        trainer.train()
        probabilities = np.asarray(model.predict_proba(calibration_texts), dtype=float)
        if probabilities.shape != (len(calibration_rows), len(labels)):
            raise ValueError("SetFit returned an invalid calibration probability matrix.")
        if not np.isfinite(probabilities).all():
            raise ValueError("SetFit returned non-finite calibration scores.")
        predicted_indices = probabilities.argmax(axis=1)
        predicted_labels = [labels[index] for index in predicted_indices]
        top_scores = probabilities.max(axis=1).tolist()
        expected_correct = [
            predicted == expected
            for predicted, expected in zip(
                predicted_labels,
                calibration_expected,
                strict=True,
            )
        ]
        calibration = calibrate_confidence_threshold(
            top_scores,
            expected_correct,
            calibration_group_ids,
            target_precision=target_precision,
            confidence_level=confidence_level,
            minimum_accepted_groups=minimum_accepted_groups,
        )
        if calibration.threshold is None:
            raise ValueError(
                "The independent calibration set does not support the requested "
                "precision floor; refusing to produce an auto-labeling model."
            )

        model_dir = temp_path / "model"
        model.save_pretrained(str(model_dir))
        metadata = {
            "model": "SetFit",
            "status": "teacher_reviewed_selective",
            "training_source": "teacher-reviewed",
            "confidence_calibrated": False,
            "base_model": backbone["model"],
            "base_model_license": backbone["license"],
            "training_preset": settings_name,
            "training_settings": settings,
            "training_rows": len(training_rows),
            "training_label_counts": dict(
                sorted(Counter(row["error_category"].strip() for row in training_rows).items())
            ),
            "calibration_rows": len(calibration_rows),
            "calibration_method": "independent_group_bonferroni_wilson_precision_floor",
            "abstention_policy": {
                "minimum_top_score": calibration.threshold,
                "target_precision": target_precision,
                "confidence_level": confidence_level,
                "lower_precision_bound": calibration.lower_precision_bound,
                "observed_group_precision": calibration.observed_group_precision,
                "accepted_groups": calibration.accepted_groups,
                "calibration_groups": calibration.calibration_groups,
                "candidate_thresholds": calibration.candidate_thresholds,
                "minimum_accepted_groups": minimum_accepted_groups,
            },
            "limitations": (
                "Raw SetFit scores are not calibrated probabilities. The threshold "
                "is a selective-prediction rule estimated on independent, "
                "teacher-reviewed groups; classroom performance still requires "
                "ongoing external evaluation."
            ),
        }
        (model_dir / "mathmitra_model_metadata.json").write_text(
            json.dumps(metadata, indent=2),
            encoding="utf-8",
        )
        os.rename(model_dir, output_dir)

    return metadata


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Train a SetFit model only from consent-confirmed, de-identified "
            "teacher-reviewed rows, with a separate calibration dataset."
        )
    )
    parser.add_argument("--dataset", type=Path, default=TRAINING_DATA_PATH)
    parser.add_argument("--calibration-dataset", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=OUTPUT_DIR)
    parser.add_argument(
        "--backbone",
        choices=sorted(BACKBONES),
        default="minilm",
    )
    parser.add_argument(
        "--settings",
        choices=sorted(TRAINING_PRESETS),
        default="standard",
    )
    parser.add_argument("--target-precision", type=float, default=0.90)
    parser.add_argument("--confidence-level", type=float, default=0.95)
    parser.add_argument("--minimum-accepted-groups", type=int, default=30)
    args = parser.parse_args()

    training_rows = load_teacher_reviewed_rows(args.dataset)
    calibration_rows = load_teacher_reviewed_rows(args.calibration_dataset)
    metadata = train_teacher_reviewed_model(
        training_rows,
        calibration_rows,
        backbone_name=args.backbone,
        settings_name=args.settings,
        output_dir=args.output,
        target_precision=args.target_precision,
        confidence_level=args.confidence_level,
        minimum_accepted_groups=args.minimum_accepted_groups,
    )
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
