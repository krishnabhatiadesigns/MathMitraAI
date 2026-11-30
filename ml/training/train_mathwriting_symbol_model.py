import argparse
import json
import sys
import tarfile
import xml.etree.ElementTree as ET
from collections import defaultdict
from pathlib import Path

import joblib
import numpy as np
from PIL import Image, ImageDraw
from sklearn.dummy import DummyClassifier
from sklearn.metrics import classification_report
from sklearn.model_selection import GroupShuffleSplit
from sklearn.svm import LinearSVC
from sklearn.ensemble import RandomForestClassifier

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

ARCHIVE_PATH = Path.home() / "Downloads" / "mathwriting-2024.tgz"
ARTIFACT_DIR = ROOT / "ml" / "artifacts"
IMAGE_SIZE = 28


def parse_trace_text(text: str) -> list[tuple[float, float]]:
    points = []
    for raw_point in text.split(","):
        values = raw_point.split()
        if len(values) < 2:
            continue
        try:
            points.append((float(values[0]), float(values[1])))
        except ValueError:
            continue
    return points


def parse_inkml(source) -> dict[int, list[tuple[float, float]]]:
    root = ET.parse(source).getroot()
    traces = {}
    for element in root.iter():
        if element.tag.rsplit("}", 1)[-1] != "trace":
            continue
        trace_id = element.get("id")
        if trace_id is None or element.text is None:
            continue
        try:
            traces[int(trace_id)] = parse_trace_text(element.text)
        except ValueError:
            continue
    return traces


def rasterize_symbol(
    traces: dict[int, list[tuple[float, float]]],
    stroke_indices: list[int],
) -> np.ndarray | None:
    strokes = [traces[index] for index in stroke_indices if index in traces]
    strokes = [stroke for stroke in strokes if stroke]
    if not strokes:
        return None

    all_points = [point for stroke in strokes for point in stroke]
    min_x = min(point[0] for point in all_points)
    max_x = max(point[0] for point in all_points)
    min_y = min(point[1] for point in all_points)
    max_y = max(point[1] for point in all_points)
    width = max(max_x - min_x, 1e-6)
    height = max(max_y - min_y, 1e-6)
    scale = (IMAGE_SIZE - 4) / max(width, height)
    offset_x = (IMAGE_SIZE - width * scale) / 2
    offset_y = (IMAGE_SIZE - height * scale) / 2

    image = Image.new("L", (IMAGE_SIZE, IMAGE_SIZE), 0)
    draw = ImageDraw.Draw(image)
    for stroke in strokes:
        scaled = [
            (
                round((x - min_x) * scale + offset_x),
                round((y - min_y) * scale + offset_y),
            )
            for x, y in stroke
        ]
        if len(scaled) == 1:
            draw.point(scaled[0], fill=255)
        else:
            draw.line(scaled, fill=255, width=2)
    return np.asarray(image, dtype=np.uint8).reshape(-1)


def load_mathwriting_symbols(max_symbols: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    if not ARCHIVE_PATH.is_file():
        raise FileNotFoundError(f"MathWriting archive not found: {ARCHIVE_PATH}")
    if max_symbols < 2:
        raise ValueError("--max-symbols must be at least 2")

    annotations_by_sample: dict[str, list[dict]] = defaultdict(list)
    annotations_read = 0
    features = []
    labels = []
    groups = []
    valid_samples = 0
    invalid_annotations = 0
    excluded_test_samples = 0
    pending_samples: set[str] = set()

    with tarfile.open(ARCHIVE_PATH, mode="r|gz") as archive:
        members = iter(archive)
        labels_member = next(
            (
                member
                for member in members
                if member.name == "mathwriting-2024/symbols.jsonl"
            ),
            None,
        )
        if labels_member is None:
            raise RuntimeError("MathWriting symbols.jsonl was not found in the archive.")

        labels_file = archive.extractfile(labels_member)
        if labels_file is None:
            raise RuntimeError("MathWriting symbols.jsonl could not be read.")
        with labels_file:
            for raw_line in labels_file:
                try:
                    record = json.loads(raw_line)
                except json.JSONDecodeError:
                    continue
                sample_id = str(record.get("sourceSampleId", "")).strip()
                label = str(record.get("label", "")).strip()
                stroke_indices = record.get("strokeIndices")
                if (
                    not sample_id
                    or not label
                    or not isinstance(stroke_indices, list)
                    or not stroke_indices
                    or not all(isinstance(index, int) for index in stroke_indices)
                ):
                    continue
                annotations_by_sample[sample_id].append(
                    {"label": label, "stroke_indices": stroke_indices}
                )
                pending_samples.add(sample_id)
                annotations_read += 1
                if annotations_read >= max_symbols:
                    break

        for member in members:
            if not member.isfile() or not member.name.endswith(".inkml"):
                continue
            sample_id = Path(member.name).stem
            if member.name.startswith("mathwriting-2024/test/"):
                if sample_id in pending_samples:
                    pending_samples.discard(sample_id)
                    excluded_test_samples += 1
                continue
            if not member.name.startswith("mathwriting-2024/train/"):
                continue
            annotations = annotations_by_sample.get(sample_id)
            if not annotations:
                continue
            source = archive.extractfile(member)
            if source is None:
                continue
            with source:
                traces = parse_inkml(source)
            for annotation in annotations:
                feature = rasterize_symbol(
                    traces,
                    annotation["stroke_indices"],
                )
                if feature is None:
                    invalid_annotations += 1
                    continue
                features.append(feature)
                labels.append(annotation["label"])
                groups.append(sample_id)
            valid_samples += 1
            pending_samples.discard(sample_id)
            if not pending_samples:
                break

    if not features:
        raise RuntimeError(
            "No labeled MathWriting training symbols could be matched to InkML traces."
        )

    metadata = {
        "annotations_read": annotations_read,
        "expression_samples_found": valid_samples,
        "valid_symbol_instances": len(labels),
        "invalid_annotations": invalid_annotations,
        "annotated_test_expression_samples_excluded": excluded_test_samples,
        "unmatched_train_expression_samples": len(pending_samples),
        "classes": len(set(labels)),
    }
    return (
        np.asarray(features, dtype=np.uint8),
        np.asarray(labels, dtype=str),
        np.asarray(groups, dtype=str),
        metadata,
    )


def metrics_for(model, features, labels) -> dict:
    report = classification_report(
        labels,
        model.predict(features),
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
    parser = argparse.ArgumentParser(
        description="Train and evaluate a MathWriting symbol classifier."
    )
    parser.add_argument("--max-symbols", type=int, default=5000)
    args = parser.parse_args()

    features, labels, groups, data_metadata = load_mathwriting_symbols(
        args.max_symbols
    )
    splitter = GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=42)
    train_indices, test_indices = next(
        splitter.split(features, labels, groups=groups)
    )
    train_features = features[train_indices]
    train_labels = labels[train_indices]
    test_features = features[test_indices]
    test_labels = labels[test_indices]
    test_groups = groups[test_indices]

    known_mask = np.isin(test_labels, np.unique(train_labels))
    known_test_features = test_features[known_mask]
    known_test_labels = test_labels[known_mask]
    if not len(known_test_labels):
        raise RuntimeError("The grouped holdout has no labels represented in training.")

    candidates = {
        "linear_svc": LinearSVC(
            class_weight="balanced",
            max_iter=5000,
            random_state=42,
        ),
        "random_forest": RandomForestClassifier(
            n_estimators=100,
            class_weight="balanced_subsample",
            max_features="sqrt",
            min_samples_leaf=2,
            n_jobs=-1,
            random_state=42,
        ),
    }
    evaluations = {}
    for name, model in candidates.items():
        model.fit(train_features, train_labels)
        evaluations[name] = metrics_for(
            model,
            known_test_features,
            known_test_labels,
        )

    baseline = DummyClassifier(strategy="most_frequent")
    baseline.fit(train_features, train_labels)
    baseline_metrics = metrics_for(
        baseline,
        known_test_features,
        known_test_labels,
    )

    selected_name = max(
        evaluations,
        key=lambda name: evaluations[name]["macro_f1"],
    )
    selected_model = candidates[selected_name]
    selected_model.fit(features, labels)

    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "model": selected_model,
            "model_name": selected_name,
            "input_image_size": IMAGE_SIZE,
            "input_features": "normalized 28x28 raster of labeled InkML strokes",
            "training_dataset": "MathWriting 2024",
        },
        ARTIFACT_DIR / "mathwriting_symbol_classifier.joblib",
        compress=3,
    )
    report = {
        "dataset": "MathWriting 2024",
        "task": "isolated handwritten mathematical symbol recognition",
        "not_claimed": "full expression/page OCR or end-to-end mathematical understanding",
        "data": data_metadata,
        "split": {
            "method": "25 percent grouped holdout by source expression",
            "random_seed": 42,
            "train_symbols": int(len(train_indices)),
            "test_symbols": int(len(test_indices)),
            "test_expressions": int(len(set(test_groups))),
            "known_label_test_symbols": int(known_mask.sum()),
            "unseen_label_test_symbols": int((~known_mask).sum()),
            "train_classes": int(len(set(train_labels))),
        },
        "baseline_most_frequent": baseline_metrics,
        "evaluations": evaluations,
        "selected_model": selected_name,
        "artifact": str(ARTIFACT_DIR / "mathwriting_symbol_classifier.joblib"),
        "data_limitations": (
            "Metrics use only held-out symbols whose classes occur in training. "
            "Symbols from unseen classes are reported separately and excluded from "
            "the classifier metrics."
        ),
    }
    report_path = ARTIFACT_DIR / "mathwriting_symbol_evaluation.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
