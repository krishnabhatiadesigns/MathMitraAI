import argparse
import json
from pathlib import Path

from app.ocr.pipeline import scan_lines
from app.ocr.providers import get_ocr_provider


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate OCR against a real handwritten-line manifest."
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        help="JSONL file with source=real_handwritten, image_path, expected_lines.",
    )
    args = parser.parse_args()
    if args.manifest is None:
        print("Line-level exact match: not measured (no real handwritten set provided).")
        return

    manifest_path = args.manifest.resolve()
    entries = [
        json.loads(line)
        for line in manifest_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if not entries or any(
        entry.get("source") != "real_handwritten"
        or not isinstance(entry.get("expected_lines"), list)
        for entry in entries
    ):
        parser.error(
            "Each manifest row must identify real_handwritten source and "
            "provide expected_lines."
        )

    provider = get_ocr_provider()
    matched = 0
    compared = 0
    for entry in entries:
        image_path = Path(entry["image_path"])
        if not image_path.is_absolute():
            image_path = manifest_path.parent / image_path
        expected = [str(line).strip() for line in entry["expected_lines"]]
        actual = [
            line.latex.strip()
            for line in scan_lines(image_path.read_bytes(), provider)
        ]
        compared += max(len(expected), len(actual))
        matched += sum(
            expected[index] == actual[index]
            for index in range(min(len(expected), len(actual)))
        )

    if compared == 0:
        print("Line-level exact match: not measured (no solution lines found).")
    else:
        print(
            f"Line-level exact match: {matched}/{compared} "
            f"({matched / compared:.1%})"
        )


if __name__ == "__main__":
    main()
