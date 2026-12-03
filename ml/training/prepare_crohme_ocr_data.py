"""Prepare a bounded CROHME image-to-LaTeX evaluation bundle."""

from __future__ import annotations

import argparse
import io
import json
import sys
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from ml.dataset_ingestion import iter_crohme_latex_rows


ARCHIVE_PATH = Path.home() / "Downloads" / "CROHME23.zip"
OUTPUT_PATH = ROOT / "ml" / "artifacts" / "crohme_ocr_small.npz"
SPLITS = ("train", "valid", "test")


def rasterize_crohme_image(
    content: bytes,
    output_size: tuple[int, int] = (64, 256),
    *,
    margin: int = 4,
    foreground_threshold: int = 16,
) -> np.ndarray:
    """Convert a white-background CROHME image to white ink on black."""
    height, width = output_size
    if height < 1 or width < 1:
        raise ValueError("output_size dimensions must be positive")
    if margin < 0 or margin * 2 >= min(height, width):
        raise ValueError("margin must leave a drawable area")
    if foreground_threshold < 0 or foreground_threshold > 255:
        raise ValueError("foreground_threshold must be between 0 and 255")

    with Image.open(io.BytesIO(content)) as source:
        ink = ImageOps.invert(source.convert("L"))
    foreground = np.asarray(ink) > foreground_threshold
    if not foreground.any():
        return np.zeros((height, width), dtype=np.uint8)

    ys, xs = np.nonzero(foreground)
    cropped = ink.crop((int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1))
    available_width = width - 2 * margin
    available_height = height - 2 * margin
    scale = min(available_width / cropped.width, available_height / cropped.height)
    resized_size = (
        max(1, round(cropped.width * scale)),
        max(1, round(cropped.height * scale)),
    )
    resized = cropped.resize(resized_size, Image.Resampling.LANCZOS)
    canvas = Image.new("L", (width, height), 0)
    canvas.paste(
        resized,
        ((width - resized.width) // 2, (height - resized.height) // 2),
    )
    return np.asarray(canvas, dtype=np.uint8)


def prepare_dataset(
    archive_path: Path,
    output_path: Path,
    *,
    max_per_split: int = 500,
    output_size: tuple[int, int] = (64, 256),
) -> dict:
    """Write paired CROHME images and InkML truth labels to a split-safe NPZ."""
    if max_per_split < 0:
        raise ValueError("max_per_split must be zero or greater")
    if not archive_path.is_file():
        raise FileNotFoundError(f"CROHME archive not found: {archive_path}")

    images: list[np.ndarray] = []
    labels: list[str] = []
    normalized_labels: list[str] = []
    splits: list[str] = []
    sample_ids: list[str] = []
    counts = {split: 0 for split in SPLITS}
    unreadable_images = 0
    empty_images = 0
    pairing_stats: dict[str, int] = {}

    with zipfile.ZipFile(archive_path) as package:
        rows = iter_crohme_latex_rows(
            package,
            archive_path,
            stats=pairing_stats,
        )
        for row in rows:
            split = "valid" if row["split"] == "val" else row["split"]
            if split not in counts or (
                max_per_split and counts[split] >= max_per_split
            ):
                continue
            try:
                raster = rasterize_crohme_image(
                    package.read(row["archive_member"]),
                    output_size,
                )
            except (OSError, ValueError):
                unreadable_images += 1
                continue
            if not raster.any():
                empty_images += 1
                continue

            label = row["latex"]
            images.append(raster)
            labels.append(label)
            normalized_labels.append(" ".join(label.split()))
            splits.append(split)
            sample_ids.append(f"CROHME:{row['archive_member']}")
            counts[split] += 1
            if max_per_split and all(
                count >= max_per_split for count in counts.values()
            ):
                break

    if not images:
        raise ValueError("No paired CROHME images with usable truth labels were found.")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    metadata = {
        "dataset": "CROHME 2023",
        "source_archive": archive_path.name,
        "image_shape": list(output_size),
        "max_per_split": max_per_split,
        "rows_by_split": counts,
        "label_annotation": "truth",
        "split_source": "archive directory; val mapped to valid",
        "selection_policy": "first uniquely paired labeled images in archive order per split",
        "image_preprocessing": "grayscale inversion, ink-bounds crop, aspect-preserving resize",
        "pairing_stats": pairing_stats,
        "unreadable_images": unreadable_images,
        "empty_images": empty_images,
    }
    np.savez_compressed(
        output_path,
        images=np.stack(images).astype(np.uint8, copy=False),
        latex=np.asarray(labels, dtype=np.str_),
        normalized_latex=np.asarray(normalized_labels, dtype=np.str_),
        splits=np.asarray(splits, dtype=np.str_),
        sample_ids=np.asarray(sample_ids, dtype=np.str_),
        sources=np.asarray(["CROHME"] * len(images), dtype=np.str_),
        metadata=np.asarray(json.dumps(metadata, ensure_ascii=False)),
    )
    return {
        "status": "prepared",
        "rows": len(images),
        "rows_by_split": counts,
        "pairing_stats": pairing_stats,
        "unreadable_images": unreadable_images,
        "empty_images": empty_images,
        "output": str(output_path),
        "image_shape": list(output_size),
        "max_per_split": max_per_split,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Prepare a capped image-to-LaTeX NPZ from CROHME23."
    )
    parser.add_argument("--archive", type=Path, default=ARCHIVE_PATH)
    parser.add_argument("--output", type=Path, default=OUTPUT_PATH)
    parser.add_argument(
        "--max-per-split",
        type=int,
        default=500,
        help="Maximum examples from each split; use 0 for all paired examples.",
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
