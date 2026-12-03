"""Prepare a bounded MathWriting image-to-LaTeX evaluation bundle."""

from __future__ import annotations

import argparse
import json
import sys
import tarfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from ml.mathwriting_inkml import parse_inkml, rasterize_strokes


ARCHIVE_PATH = Path.home() / "Downloads" / "mathwriting-2024.tgz"
OUTPUT_PATH = ROOT / "ml" / "artifacts" / "mathwriting_ocr_small.npz"
SPLITS = ("train", "valid", "test")


def prepare_dataset(
    archive_path: Path,
    output_path: Path,
    *,
    max_per_split: int = 500,
    output_size: tuple[int, int] = (64, 256),
) -> dict:
    """Write a capped NPZ from official MathWriting expression splits."""
    if max_per_split < 1:
        raise ValueError("max_per_split must be at least 1")
    if not archive_path.is_file():
        raise FileNotFoundError(f"MathWriting archive not found: {archive_path}")

    images: list[np.ndarray] = []
    labels: list[str] = []
    normalized_labels: list[str] = []
    splits: list[str] = []
    sample_ids: list[str] = []
    counts = {split: 0 for split in SPLITS}
    malformed_inkml = 0
    missing_labels = 0
    empty_expressions = 0

    with tarfile.open(archive_path, mode="r|gz") as archive:
        for member in archive:
            parts = member.name.split("/")
            if (
                len(parts) != 3
                or parts[0] != "mathwriting-2024"
                or parts[1] not in counts
                or not member.isfile()
                or not member.name.lower().endswith(".inkml")
                or counts[parts[1]] >= max_per_split
            ):
                continue
            source = archive.extractfile(member)
            if source is None:
                continue
            with source:
                content = source.read()
            strokes, annotations = parse_inkml(content)
            if not annotations:
                malformed_inkml += 1
                continue
            label = annotations.get("label")
            if not label:
                missing_labels += 1
                continue
            if not strokes:
                empty_expressions += 1
                continue

            split = parts[1]
            images.append(rasterize_strokes(strokes, output_size))
            labels.append(label)
            normalized_labels.append(annotations.get("normalizedLabel") or label)
            splits.append(split)
            sample_ids.append(Path(member.name).stem)
            counts[split] += 1
            if all(counts[split] >= max_per_split for split in SPLITS):
                break

    if not images:
        raise ValueError("No labeled MathWriting expressions could be rasterized.")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    metadata = {
        "dataset": "MathWriting 2024",
        "source_archive": archive_path.name,
        "image_shape": list(output_size),
        "max_per_split": max_per_split,
        "rows_by_split": counts,
        "label_annotation": "label",
        "split_source": "archive directory",
        "selection_policy": "first labeled expressions in archive order per split",
    }
    np.savez_compressed(
        output_path,
        images=np.stack(images).astype(np.uint8, copy=False),
        latex=np.asarray(labels, dtype=np.str_),
        normalized_latex=np.asarray(normalized_labels, dtype=np.str_),
        splits=np.asarray(splits, dtype=np.str_),
        sample_ids=np.asarray(sample_ids, dtype=np.str_),
        metadata=np.asarray(json.dumps(metadata, ensure_ascii=False)),
    )
    return {
        "status": "prepared",
        "rows": len(images),
        "rows_by_split": counts,
        "malformed_inkml": malformed_inkml,
        "missing_labels": missing_labels,
        "empty_expressions": empty_expressions,
        "output": str(output_path),
        "image_shape": list(output_size),
        "max_per_split": max_per_split,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Prepare a small local image-to-LaTeX NPZ from MathWriting InkML."
    )
    parser.add_argument("--archive", type=Path, default=ARCHIVE_PATH)
    parser.add_argument("--output", type=Path, default=OUTPUT_PATH)
    parser.add_argument(
        "--max-per-split",
        type=int,
        default=500,
        help="Maximum examples from each official split (default: 500).",
    )
    parser.add_argument("--height", type=int, default=64)
    parser.add_argument("--width", type=int, default=256)
    args = parser.parse_args()
    result = prepare_dataset(
        args.archive,
        args.output,
        max_per_split=args.max_per_split,
        output_size=(args.height, args.width),
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
