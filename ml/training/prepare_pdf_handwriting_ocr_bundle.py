"""Prepare a weakly aligned handwritten OCR bundle from marked PDF text.

This is not ground-truth line labeling. It heuristically pairs page-level text
lines with horizontal ink bands. The output is marked weak_supervision and must
not be described as verified training data.
"""

from __future__ import annotations

import argparse
import html
import json
import re
from pathlib import Path

import cv2
import fitz
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
ARTIFACTS = ROOT / "ml" / "artifacts"
IMAGE_HEIGHT = 64
IMAGE_WIDTH = 256
MARKER = re.compile(r"===== \[PDF page (\d+)\] =====")
URL = re.compile(r"https?://\S+", re.IGNORECASE)


def split_ground_truth(text: str) -> dict[int, str]:
    text = html.unescape(text)
    matches = list(MARKER.finditer(text))
    pages: dict[int, str] = {}
    for index, match in enumerate(matches):
        start = match.end()
        end = matches[index + 1].start() if index + 1 < len(matches) else len(text)
        pages[int(match.group(1))] = text[start:end].strip()
    return pages


def ground_truth_lines(page_text: str) -> list[str]:
    lines: list[str] = []
    for raw_line in page_text.splitlines():
        line = html.unescape(raw_line).strip()
        line = URL.sub("", line).strip()
        if not line:
            continue
        if re.fullmatch(r"\(\d+\)", line):
            continue
        if re.search(r"download net|download jam|submitted by|study material", line, re.I):
            continue
        lines.append(re.sub(r"\s+", " ", line).strip())
    return [line for line in lines if line]


def segment_bands(image: np.ndarray) -> list[np.ndarray]:
    height, width = image.shape[:2]
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    gray = cv2.fastNlMeansDenoising(gray, None, 10, 7, 21)
    threshold = cv2.adaptiveThreshold(
        gray,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,
        31,
        12,
    )
    row_ink = np.count_nonzero(threshold, axis=1)
    active_rows = np.flatnonzero(row_ink > max(1, int(width * 0.015)))
    if not active_rows.size:
        return []

    bands: list[tuple[int, int]] = []
    start = previous = int(active_rows[0])
    max_vertical_gap = max(8, int(height * 0.005))
    for row in active_rows[1:]:
        current = int(row)
        if current - previous > max_vertical_gap:
            bands.append((start, previous + 1))
            start = current
        previous = current
    bands.append((start, previous + 1))

    crops: list[np.ndarray] = []
    padding_y = max(5, int(height * 0.01))
    padding_x = max(8, int(width * 0.01))
    for y_start, y_end in bands:
        y0 = max(0, y_start - padding_y)
        y1 = min(height, y_end + padding_y)
        region = threshold[y0:y1, :]
        column_ink = np.count_nonzero(region, axis=0)
        columns = np.flatnonzero(
            column_ink > max(1, int(region.shape[0] * 0.1))
        )
        if not columns.size:
            continue
        x0 = max(0, int(columns[0]) - padding_x)
        x1 = min(width, int(columns[-1]) + 1 + padding_x)
        crop = image[y0:y1, x0:x1]
        if crop.size:
            crops.append(crop)
    return crops


def resize_band(crop: np.ndarray) -> np.ndarray:
    if crop.ndim == 3:
        crop = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    crop_height, crop_width = crop.shape
    if not crop_height or not crop_width:
        return np.full((IMAGE_HEIGHT, IMAGE_WIDTH), 255, dtype=np.uint8)
    scale = min(IMAGE_WIDTH / crop_width, IMAGE_HEIGHT / crop_height)
    resized_width = max(1, int(round(crop_width * scale)))
    resized_height = max(1, int(round(crop_height * scale)))
    resized = cv2.resize(
        crop,
        (resized_width, resized_height),
        interpolation=cv2.INTER_AREA,
    )
    canvas = np.full((IMAGE_HEIGHT, IMAGE_WIDTH), 255, dtype=np.uint8)
    x0 = (IMAGE_WIDTH - resized_width) // 2
    y0 = (IMAGE_HEIGHT - resized_height) // 2
    canvas[y0:y0 + resized_height, x0:x0 + resized_width] = resized
    return canvas


def split_for_page(page_number: int) -> str:
    bucket = page_number % 10
    if bucket == 9:
        return "test"
    if bucket == 8:
        return "valid"
    return "train"


def prepare(
    pdf_path: Path,
    text_path: Path,
    source_name: str,
    dpi: int,
) -> tuple[list[np.ndarray], list[str], list[str], list[str], list[str], dict]:
    pages = split_ground_truth(text_path.read_text(encoding="utf-8"))
    images: list[np.ndarray] = []
    labels: list[str] = []
    splits: list[str] = []
    sample_ids: list[str] = []
    sources: list[str] = []

    with fitz.open(pdf_path) as document:
        for page_number, page_text in sorted(pages.items()):
            if page_number < 1 or page_number > document.page_count:
                continue
            bands = segment_bands(
                cv2.imdecode(
                    np.frombuffer(
                        document[page_number - 1].get_pixmap(
                            matrix=fitz.Matrix(dpi / 72, dpi / 72),
                            alpha=False,
                        ).tobytes("png"),
                        dtype=np.uint8,
                    ),
                    cv2.IMREAD_COLOR,
                )
            )
            text_lines = ground_truth_lines(page_text)
            if not bands or not text_lines:
                continue

            pair_count = min(len(bands), len(text_lines))
            if abs(len(bands) - len(text_lines)) > max(8, pair_count):
                continue
            split = split_for_page(page_number)
            for band_index in range(pair_count):
                labels.append(text_lines[band_index])
                images.append(resize_band(bands[band_index]))
                splits.append(split)
                sample_ids.append(
                    f"{source_name}:p{page_number}:b{band_index + 1}"
                )
                sources.append(source_name)

    metadata = {
        "image_shape": [IMAGE_HEIGHT, IMAGE_WIDTH],
        "supervision": "weak_page_line_alignment",
        "verified": False,
        "source_pdf": str(pdf_path),
        "source_text": str(text_path),
        "selection_policy": (
            "Horizontal ink bands paired in order with non-empty page text lines "
            "only when their counts are not grossly mismatched."
        ),
        "dpi": dpi,
    }
    return images, labels, splits, sample_ids, sources, metadata


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Prepare weakly aligned PDF handwritten OCR training data."
    )
    parser.add_argument("--dpi", type=int, default=200)
    parser.add_argument(
        "--output",
        type=Path,
        default=ARTIFACTS / "pdf_weak_handwriting_ocr.npz",
    )
    args = parser.parse_args()

    pairs = [
        (
            Path.home() / "Downloads" / "probability-stats-93pagesfree.pdf",
            Path.home() / "OneDrive" / "Desktop" / "probability-stats-93pages.txt",
            "Probability",
        ),
        (
            Path.home() / "Downloads" / "linear-algebra-kalika102pages.pdf",
            Path.home() / "OneDrive" / "Desktop" / "linear-algebra-kalika102pages.txt",
            "LinearAlgebra",
        ),
        (
            Path.home() / "Downloads" / "number-theory-67pagesfree.pdf",
            Path.home() / "OneDrive" / "Desktop" / "number-theory-67pages.txt",
            "NumberTheory",
        ),
    ]

    all_images: list[np.ndarray] = []
    all_labels: list[str] = []
    all_splits: list[str] = []
    all_ids: list[str] = []
    all_sources: list[str] = []
    all_metadata: list[dict] = []
    for pdf_path, text_path, source_name in pairs:
        if not pdf_path.is_file() or not text_path.is_file():
            continue
        images, labels, splits, sample_ids, sources, metadata = prepare(
            pdf_path,
            text_path,
            source_name,
            args.dpi,
        )
        all_images.extend(images)
        all_labels.extend(labels)
        all_splits.extend(splits)
        all_ids.extend(sample_ids)
        all_sources.extend(sources)
        all_metadata.append(metadata)

    if not all_images:
        raise RuntimeError("No weakly aligned OCR rows were prepared.")

    metadata = {
        "dataset": "PDF weak handwriting OCR",
        "image_shape": [IMAGE_HEIGHT, IMAGE_WIDTH],
        "supervision": "weak_page_line_alignment",
        "verified": False,
        "rows": len(all_images),
        "rows_by_split": {
            split: all_splits.count(split)
            for split in ("train", "valid", "test")
        },
        "rows_by_source": {
            source: all_sources.count(source)
            for source in ("Probability", "LinearAlgebra", "NumberTheory")
        },
        "sources": all_metadata,
        "selection_note": (
            "Not a verified student-handwriting dataset. Bands and page text lines "
            "were paired heuristically and must be manually reviewed before training."
        ),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.output,
        images=np.asarray(all_images, dtype=np.uint8),
        text=np.asarray(all_labels, dtype=np.str_),
        splits=np.asarray(all_splits, dtype=np.str_),
        sample_ids=np.asarray(all_ids, dtype=np.str_),
        sources=np.asarray(all_sources, dtype=np.str_),
        metadata=np.asarray(json.dumps(metadata, ensure_ascii=False)),
    )
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
