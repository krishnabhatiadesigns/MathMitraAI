from dataclasses import dataclass

import cv2
import numpy as np

from .providers import OCRProvider


@dataclass(frozen=True)
class OCRLine:
    line_id: str
    latex: str
    confidence: float | None
    bbox: dict[str, int]


def segment_lines(image_bytes: bytes) -> list[tuple[np.ndarray, dict[str, int]]]:
    encoded = np.frombuffer(image_bytes, dtype=np.uint8)
    image = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("The uploaded bytes are not a supported image.")
    height, width = image.shape[:2]
    if height * width > 60_000_000:
        raise ValueError("Image resolution exceeds the allowed limit.")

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

    lines: list[tuple[np.ndarray, dict[str, int]]] = []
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
        if crop.size == 0:
            continue
        lines.append(
            (
                crop,
                {"x": x0, "y": y0, "width": x1 - x0, "height": y1 - y0},
            )
        )
    return lines


def scan_lines(image_bytes: bytes, provider: OCRProvider) -> list[OCRLine]:
    line_regions = segment_lines(image_bytes)
    results: list[OCRLine] = []
    for index, (line_image, bbox) in enumerate(line_regions):
        latex, confidence = provider.recognize_line(line_image)
        results.append(
            OCRLine(
                line_id=f"line-{index + 1}",
                latex=latex,
                confidence=confidence,
                bbox=bbox,
            )
        )
    return results
