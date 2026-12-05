import argparse
import html
import json
import re
import subprocess
import tempfile
from pathlib import Path

import fitz


ROOT = Path(__file__).resolve().parents[1]
DOWNLOADS = Path.home() / "Downloads"
DESKTOP = Path.home() / "OneDrive" / "Desktop"


def split_ground_truth(text_path: Path) -> dict[int, str]:
    text = html.unescape(text_path.read_text(encoding="utf-8"))
    marker = re.compile(r"===== \[PDF page (\d+)\] =====")
    matches = list(marker.finditer(text))
    pages: dict[int, str] = {}
    for index, match in enumerate(matches):
        start = match.end()
        end = matches[index + 1].start() if index + 1 < len(matches) else len(text)
        pages[int(match.group(1))] = text[start:end].strip()
    return pages


def normalize_text(text: str) -> str:
    text = html.unescape(text).lower()
    text = re.sub(r"https?://\S+", " ", text)
    text = re.sub(r"\bdownload\s+from\b", " ", text)
    text = re.sub(r"[^a-z0-9+\-=<>/().,%\[\]{}^_]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def edit_distance(left: str, right: str) -> int:
    previous = list(range(len(right) + 1))
    for row, left_char in enumerate(left, 1):
        current = [row]
        for column, right_char in enumerate(right, 1):
            current.append(
                min(
                    current[-1] + 1,
                    previous[column] + 1,
                    previous[column - 1] + (left_char != right_char),
                )
            )
        previous = current
    return previous[-1]


def render_page(pdf_path: Path, page_number: int, dpi: int) -> bytes:
    with fitz.open(pdf_path) as document:
        if page_number < 1 or page_number > document.page_count:
            raise ValueError(
                f"Page {page_number} is outside {pdf_path.name} "
                f"(1-{document.page_count})."
            )
        pixmap = document[page_number - 1].get_pixmap(
            matrix=fitz.Matrix(dpi / 72, dpi / 72),
            alpha=False,
        )
        return pixmap.tobytes("png")


def tesseract_page(image_bytes: bytes, psm: int) -> str:
    with tempfile.TemporaryDirectory() as temp_dir:
        image_path = Path(temp_dir) / "page.png"
        image_path.write_bytes(image_bytes)
        result = subprocess.run(
            [
                "tesseract",
                str(image_path),
                "stdout",
                "-l",
                "eng",
                "--psm",
                str(psm),
            ],
            check=False,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        if result.returncode != 0:
            raise RuntimeError(result.stderr.strip() or "Tesseract failed.")
        return result.stdout


def benchmark_pdf(
    pdf_path: Path,
    text_path: Path,
    psm: int,
    dpi: int,
    limit: int,
) -> dict:
    ground_truth = split_ground_truth(text_path)
    page_numbers = sorted(ground_truth)
    if limit > 0:
        page_numbers = page_numbers[:limit]

    rows = []
    with fitz.open(pdf_path) as document:
        pdf_page_count = document.page_count

    for page_number in page_numbers:
        if page_number > pdf_page_count:
            continue
        reference = normalize_text(ground_truth[page_number])
        prediction = normalize_text(
            tesseract_page(render_page(pdf_path, page_number, dpi), psm)
        )
        distance = edit_distance(reference, prediction)
        rows.append(
            {
                "page": page_number,
                "exact_match": reference == prediction,
                "character_error_rate": distance / max(len(reference), 1),
                "reference_chars": len(reference),
                "predicted_chars": len(prediction),
                "reference_preview": reference[:180],
                "prediction_preview": prediction[:180],
            }
        )

    exact = sum(row["exact_match"] for row in rows)
    edit_total = sum(
        row["character_error_rate"] * row["reference_chars"]
        for row in rows
    )
    reference_chars = sum(row["reference_chars"] for row in rows)
    return {
        "pdf": str(pdf_path),
        "ground_truth": str(text_path),
        "pdf_pages": pdf_page_count,
        "ground_truth_pages": len(ground_truth),
        "paired_pages": len(rows),
        "missing_ground_truth_pages": [
            page
            for page in range(1, pdf_page_count + 1)
            if page not in ground_truth
        ],
        "psm": psm,
        "dpi": dpi,
        "exact_match": exact / len(rows) if rows else None,
        "exact_matches": exact,
        "character_error_rate": edit_total / max(reference_chars, 1),
        "pages": rows,
    }


def default_pairs() -> list[tuple[Path, Path]]:
    return [
        (
            DOWNLOADS / "probability-stats-93pagesfree.pdf",
            DESKTOP / "probability-stats-93pages.txt",
        ),
        (
            DOWNLOADS / "linear-algebra-kalika102pages.pdf",
            DESKTOP / "linear-algebra-kalika102pages.txt",
        ),
        (
            DOWNLOADS / "number-theory-67pagesfree.pdf",
            DESKTOP / "number-theory-67pages.txt",
        ),
    ]


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Benchmark page OCR against supplied page-marked text ground truth."
    )
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--psm", type=int, default=6)
    parser.add_argument("--dpi", type=int, default=200)
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "ml" / "artifacts" / "pdf_text_ground_truth_benchmark.json",
    )
    args = parser.parse_args()

    report = {
        "engine": "Tesseract",
        "limitations": (
            "Page-level generic OCR benchmark; it is not a UniMERNet formula "
            "recognition benchmark and exact matches depend on text normalization."
        ),
        "pdfs": [],
    }
    for pdf_path, text_path in default_pairs():
        if not pdf_path.is_file():
            print(json.dumps({"skipped": str(pdf_path), "reason": "PDF missing"}))
            continue
        if not text_path.is_file():
            print(json.dumps({"skipped": str(text_path), "reason": "text missing"}))
            continue
        result = benchmark_pdf(
            pdf_path,
            text_path,
            psm=args.psm,
            dpi=args.dpi,
            limit=args.limit,
        )
        report["pdfs"].append(result)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
