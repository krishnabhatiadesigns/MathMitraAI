"""Combine bounded MathWriting and CROHME image-to-LaTeX evaluation bundles."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
ARTIFACTS = ROOT / "ml" / "artifacts"
SPLITS = ("train", "valid", "test")
IMAGE_SHAPE = (64, 256)
REQUIRED_ARRAYS = (
    "images",
    "latex",
    "normalized_latex",
    "splits",
    "sample_ids",
    "metadata",
)


def _load_bundle(path: Path, source: str) -> dict:
    with np.load(path, allow_pickle=False) as bundle:
        missing = set(REQUIRED_ARRAYS) - set(bundle.files)
        if missing:
            raise ValueError(f"{path} is missing required arrays: {sorted(missing)}")
        images = bundle["images"].astype(np.uint8, copy=True)
        labels = bundle["latex"].astype(str)
        normalized_labels = bundle["normalized_latex"].astype(str)
        splits = bundle["splits"].astype(str)
        sample_ids = bundle["sample_ids"].astype(str)
        metadata = json.loads(str(bundle["metadata"]))

    row_count = len(images)
    if images.ndim != 3 or images.shape[1:] != IMAGE_SHAPE:
        raise ValueError(
            f"{path} must contain images shaped (n, {IMAGE_SHAPE[0]}, "
            f"{IMAGE_SHAPE[1]}); received {images.shape}."
        )
    if not all(
        len(values) == row_count
        for values in (labels, normalized_labels, splits, sample_ids)
    ):
        raise ValueError(f"{path} arrays must have matching row counts.")
    if not row_count:
        raise ValueError(f"{path} contains no examples.")
    if set(splits) != set(SPLITS):
        raise ValueError(f"{path} must contain all splits {SPLITS}; found {set(splits)}.")
    if any(not label for label in labels):
        raise ValueError(f"{path} contains empty LaTeX labels.")
    if any(not label for label in normalized_labels):
        raise ValueError(f"{path} contains empty normalized LaTeX labels.")
    if any(not sample_id for sample_id in sample_ids):
        raise ValueError(f"{path} contains empty sample IDs.")
    if len(set(sample_ids)) != row_count:
        raise ValueError(f"{path} contains duplicate sample IDs.")
    if source.casefold() not in str(metadata.get("dataset", "")).casefold():
        raise ValueError(f"{path} metadata does not identify the {source} dataset.")

    return {
        "images": images,
        "latex": labels,
        "normalized_latex": normalized_labels,
        "splits": splits,
        "sample_ids": sample_ids,
        "metadata": metadata,
        "source": source,
    }


def combine_bundles(
    mathwriting_path: Path,
    crohme_path: Path,
    output_path: Path,
) -> dict:
    """Write a deterministic combined bundle, retaining source and split labels."""
    bundles = (
        _load_bundle(mathwriting_path, "MathWriting"),
        _load_bundle(crohme_path, "CROHME"),
    )
    images = np.concatenate([bundle["images"] for bundle in bundles], axis=0)
    labels = np.concatenate([bundle["latex"] for bundle in bundles])
    normalized_labels = np.concatenate(
        [bundle["normalized_latex"] for bundle in bundles]
    )
    splits = np.concatenate([bundle["splits"] for bundle in bundles])
    sample_ids: list[str] = []
    sources: list[str] = []
    for bundle in bundles:
        source = bundle["source"]
        prefix = f"{source}:"
        for sample_id in bundle["sample_ids"]:
            raw_id = sample_id[len(prefix) :] if sample_id.startswith(prefix) else sample_id
            sample_ids.append(f"{prefix}{raw_id}")
            sources.append(source)

    if len(set(sample_ids)) != len(sample_ids):
        raise ValueError("Combined sample IDs are not unique after source prefixing.")

    rows_by_split = {
        split: int(np.sum(splits == split))
        for split in SPLITS
    }
    rows_by_source_split = {
        bundle["source"]: {
            split: int(np.sum((splits == split) & (np.asarray(sources) == bundle["source"])))
            for split in SPLITS
        }
        for bundle in bundles
    }
    formula_keys_by_split = {
        split: set(normalized_labels[splits == split])
        for split in SPLITS
    }
    formula_overlap_counts = {
        f"{left}/{right}": len(formula_keys_by_split[left] & formula_keys_by_split[right])
        for left, right in (("train", "valid"), ("train", "test"), ("valid", "test"))
    }
    metadata = {
        "dataset": "MathWriting 2024 + CROHME 2023",
        "image_shape": list(IMAGE_SHAPE),
        "rows_by_split": rows_by_split,
        "rows_by_source_split": rows_by_source_split,
        "sources": [bundle["source"] for bundle in bundles],
        "source_bundles": [
            {
                "dataset": bundle["metadata"]["dataset"],
                "source_archive": bundle["metadata"].get("source_archive"),
                "selection_policy": bundle["metadata"].get("selection_policy"),
                "split_source": bundle["metadata"].get("split_source"),
            }
            for bundle in bundles
        ],
        "sample_id_policy": "source-prefixed original sample IDs",
        "formula_overlap_counts_between_splits": formula_overlap_counts,
        "selection_note": (
            "Combines existing bounded archive-order bundles; this is a smoke-test "
            "sample, not a representative benchmark."
        ),
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output_path,
        images=images,
        latex=labels.astype(np.str_),
        normalized_latex=normalized_labels.astype(np.str_),
        splits=splits.astype(np.str_),
        sample_ids=np.asarray(sample_ids, dtype=np.str_),
        sources=np.asarray(sources, dtype=np.str_),
        metadata=np.asarray(json.dumps(metadata, ensure_ascii=False)),
    )
    return {
        "output": str(output_path),
        "rows": len(images),
        "rows_by_split": rows_by_split,
        "rows_by_source_split": rows_by_source_split,
        "formula_overlap_counts_between_splits": formula_overlap_counts,
        "image_shape": list(IMAGE_SHAPE),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Combine the bounded MathWriting and CROHME OCR bundles."
    )
    parser.add_argument(
        "--mathwriting",
        type=Path,
        default=ARTIFACTS / "mathwriting_ocr_small.npz",
    )
    parser.add_argument(
        "--crohme",
        type=Path,
        default=ARTIFACTS / "crohme_ocr_small.npz",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=ARTIFACTS / "mathwriting_crohme_ocr_small.npz",
    )
    args = parser.parse_args()
    print(
        json.dumps(
            combine_bundles(args.mathwriting, args.crohme, args.output),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
