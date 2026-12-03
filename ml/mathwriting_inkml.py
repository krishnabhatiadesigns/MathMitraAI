"""Parse MathWriting InkML strokes and rasterize complete expressions."""

from __future__ import annotations

import math
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import BinaryIO

import numpy as np
from PIL import Image, ImageDraw


Point = tuple[float, float]
Stroke = list[Point]


def _read_root(source: bytes | str | Path | BinaryIO) -> ET.Element | None:
    try:
        if isinstance(source, bytes):
            return ET.fromstring(source)
        if isinstance(source, str):
            return ET.fromstring(source)
        if isinstance(source, Path):
            return ET.parse(source).getroot()
        return ET.parse(source).getroot()
    except (ET.ParseError, OSError, TypeError, UnicodeError, ValueError):
        return None


def _parse_trace(text: str) -> Stroke:
    points: Stroke = []
    for raw_point in text.split(","):
        values = raw_point.split()
        if len(values) < 2:
            continue
        try:
            x, y = float(values[0]), float(values[1])
        except ValueError:
            continue
        if math.isfinite(x) and math.isfinite(y):
            points.append((x, y))
    return points


def parse_inkml(
    source: bytes | str | Path | BinaryIO,
) -> tuple[list[Stroke], dict[str, str]]:
    """Return separate trace strokes and non-empty InkML annotations.

    A malformed document yields no strokes and no annotations. InkML trace
    records are preserved independently so rasterization never draws across a
    pen lift.
    """
    root = _read_root(source)
    if root is None:
        return [], {}

    strokes: list[Stroke] = []
    annotations: dict[str, str] = {}
    for element in root.iter():
        name = element.tag.rsplit("}", 1)[-1]
        if name == "trace" and element.text:
            stroke = _parse_trace(element.text)
            if stroke:
                strokes.append(stroke)
        elif name == "annotation":
            annotation_type = element.attrib.get("type", "").strip()
            value = (element.text or "").strip()
            if annotation_type and value:
                annotations.setdefault(annotation_type, value)
    return strokes, annotations


def rasterize_strokes(
    strokes: list[Stroke],
    output_size: tuple[int, int] = (64, 256),
    *,
    margin: int = 4,
    stroke_width: int = 2,
) -> np.ndarray:
    """Rasterize expression strokes as a uint8 array shaped (height, width).

    Coordinates are translated and scaled to fit the canvas while preserving
    aspect ratio. The background is black and ink is white.
    """
    height, width = output_size
    if height < 1 or width < 1:
        raise ValueError("output_size dimensions must be positive")
    if margin < 0 or margin * 2 >= min(height, width):
        raise ValueError("margin must leave a drawable area")
    if stroke_width < 1:
        raise ValueError("stroke_width must be positive")

    image = Image.new("L", (width, height), 0)
    draw = ImageDraw.Draw(image)
    valid_strokes = [
        [(float(x), float(y)) for x, y in stroke if math.isfinite(x) and math.isfinite(y)]
        for stroke in strokes
    ]
    valid_strokes = [stroke for stroke in valid_strokes if stroke]
    if not valid_strokes:
        return np.asarray(image, dtype=np.uint8)

    points = [point for stroke in valid_strokes for point in stroke]
    min_x = min(point[0] for point in points)
    max_x = max(point[0] for point in points)
    min_y = min(point[1] for point in points)
    max_y = max(point[1] for point in points)
    span_x = max_x - min_x
    span_y = max_y - min_y
    available_width = width - 1 - 2 * margin
    available_height = height - 1 - 2 * margin
    scales = [
        available_width / span_x if span_x > 0 else math.inf,
        available_height / span_y if span_y > 0 else math.inf,
    ]
    scale = min(scales)
    if not math.isfinite(scale):
        scale = 1.0

    rendered_width = span_x * scale
    rendered_height = span_y * scale
    offset_x = margin + (available_width - rendered_width) / 2
    offset_y = margin + (available_height - rendered_height) / 2
    for stroke in valid_strokes:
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
            draw.line(scaled, fill=255, width=stroke_width)
    return np.asarray(image, dtype=np.uint8)


def rasterize_inkml_expression(
    source: bytes | str | Path | BinaryIO,
    output_size: tuple[int, int] = (64, 256),
    *,
    margin: int = 4,
    stroke_width: int = 2,
) -> np.ndarray:
    """Rasterize every trace in one expression, retaining stroke boundaries."""
    strokes, _ = parse_inkml(source)
    return rasterize_strokes(
        strokes,
        output_size,
        margin=margin,
        stroke_width=stroke_width,
    )
