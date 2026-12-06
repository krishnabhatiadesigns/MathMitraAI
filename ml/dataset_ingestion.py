import ast
import argparse
import hashlib
import json
import csv
import io
import zipfile
import tarfile
import xml.etree.ElementTree as ET
from collections.abc import Iterator
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
DOWNLOADS = Path.home() / "Downloads"
DATA_DIR = ROOT / "ml" / "datasets" / "ingested"
COLEARN_ARCHIVE = DOWNLOADS / "Archive.zip"


def write_jsonl(path: Path, rows: list[dict]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as output:
        for row in rows:
            output.write(json.dumps(row, ensure_ascii=False) + "\n")
    return len(rows)


def ingest_gsm8k(max_rows: int = 500) -> dict:
    archive = DOWNLOADS / "grade-school-math-master.zip"
    if not archive.exists():
        return {"status": "missing", "source": "GSM8K", "path": str(archive)}

    rows: list[dict] = []
    with zipfile.ZipFile(archive) as package:
        candidates = [
            name
            for name in package.namelist()
            if name.endswith("/train.jsonl") or name.endswith("/test.jsonl")
        ]
        for name in candidates:
            split = "train" if name.endswith("/train.jsonl") else "test"
            with package.open(name) as source:
                for line_index, line in enumerate(source):
                    if len(rows) >= max_rows:
                        break
                    data = json.loads(line)
                    rows.append(
                        {
                            "source": "GSM8K",
                            "split": split,
                            "question": data.get("question", ""),
                            "answer": data.get("answer", ""),
                        }
                    )
    output = DATA_DIR / "gsm8k_reasoning.jsonl"
    return {
        "status": "ingested",
        "source": "GSM8K",
        "rows": write_jsonl(output, rows),
        "path": str(output),
        "note": "Reasoning and explanations only; not used as misconception labels.",
    }


def _parse_drawedumath_teacher_qa(value: object) -> list[dict] | None:
    if not isinstance(value, str) or not value.strip():
        return []
    try:
        parsed = json.loads(value)
    except json.JSONDecodeError:
        try:
            parsed = ast.literal_eval(value)
        except (ValueError, SyntaxError):
            return None
    if not isinstance(parsed, list):
        return None
    return [item for item in parsed if isinstance(item, dict)]


def ingest_drawedumath(max_rows: int = 0) -> dict:
    qa_path = DOWNLOADS / "DrawEduMath_QA.csv"
    if not qa_path.exists():
        return {"status": "missing", "source": "DrawEduMath", "path": str(qa_path)}
    if max_rows < 0:
        raise ValueError("max_rows must be zero or greater")

    rows: list[dict] = []
    malformed_qa_rows = 0
    for chunk in pd.read_csv(
        qa_path,
        usecols=["Problem ID", "Image SHA256", "Image Caption", "QA Teacher"],
        chunksize=500,
    ):
        for row_index, row in chunk.iterrows():
            qa_items = _parse_drawedumath_teacher_qa(row["QA Teacher"])
            if qa_items is None:
                malformed_qa_rows += 1
                continue
            problem_id = "" if pd.isna(row["Problem ID"]) else str(row["Problem ID"])
            image_sha256 = (
                "" if pd.isna(row["Image SHA256"]) else str(row["Image SHA256"])
            )
            teacher_description = (
                "" if pd.isna(row["Image Caption"]) else str(row["Image Caption"]).strip()
            )
            for qa_index, qa in enumerate(qa_items, start=1):
                if max_rows and len(rows) >= max_rows:
                    break
                question_value = qa.get("question")
                answer_value = qa.get("answer")
                question = (
                    str(question_value).strip()
                    if question_value is not None
                    else ""
                )
                answer = str(answer_value).strip() if answer_value is not None else ""
                if question and answer:
                    rows.append(
                        {
                            "evidence_id": (
                                f"drawedumath:{image_sha256 or row_index}:qa:{qa_index}"
                            ),
                            "source": "DrawEduMath",
                            "source_license": "CC-BY-NC-4.0",
                            "problem_id": problem_id,
                            "image_sha256": image_sha256,
                            "teacher_description": teacher_description,
                            "teacher_question": question,
                            "teacher_answer": answer,
                            "annotation_provenance": "teacher-written",
                            "label_status": "teacher_evidence_only_not_misconception_label",
                        }
                    )
            if max_rows and len(rows) >= max_rows:
                break
        if max_rows and len(rows) >= max_rows:
            break

    output = DATA_DIR / "drawedumath_teacher_qa.jsonl"
    source_digest = hashlib.sha256()
    with qa_path.open("rb") as source_file:
        for chunk in iter(lambda: source_file.read(1024 * 1024), b""):
            source_digest.update(chunk)
    unique_images = {row["image_sha256"] for row in rows if row["image_sha256"]}
    return {
        "status": "ingested",
        "source": "DrawEduMath",
        "rows": write_jsonl(output, rows),
        "unique_images": len(unique_images),
        "rows_with_teacher_description": sum(
            bool(row["teacher_description"]) for row in rows
        ),
        "malformed_qa_rows": malformed_qa_rows,
        "source_sha256": source_digest.hexdigest(),
        "path": str(output),
        "note": (
            "Teacher descriptions and QA are retained as image-specific evidence; "
            "they are not converted into misconception labels. Model-generated QA "
            "and prediction files are excluded."
        ),
    }


def _inkml_annotations(content: bytes) -> dict[str, str]:
    root = ET.fromstring(content)
    annotations: dict[str, str] = {}
    for element in root.iter():
        if element.tag.rsplit("}", 1)[-1] != "annotation":
            continue
        annotation_type = element.attrib.get("type", "")
        value = (element.text or "").strip()
        if annotation_type and value and annotation_type not in annotations:
            annotations[annotation_type] = value
    return annotations


def iter_crohme_latex_rows(
    package: zipfile.ZipFile,
    archive: Path,
    *,
    max_rows: int = 0,
    stats: dict[str, int] | None = None,
) -> Iterator[dict]:
    if max_rows < 0:
        raise ValueError("max_rows must be zero or greater")
    counts = stats if stats is not None else {}
    counts.clear()
    counts.update(
        {
            "invalid_inkml": 0,
            "paired_without_truth": 0,
            "images_without_unique_inkml": 0,
        }
    )
    names = package.namelist()
    inkml_by_key: dict[tuple[str, tuple[str, ...], str], list[str]] = {}
    for name in names:
        parts = name.split("/")
        if (
            len(parts) < 5
            or parts[1] != "INKML"
            or not name.lower().endswith(".inkml")
        ):
            continue
        key = (parts[2], tuple(parts[3:-1]), Path(name).stem)
        inkml_by_key.setdefault(key, []).append(name)

    dataset_aliases = {
        ("train", ("CROHME2013_train",)): ("train", ("CROHME2023_train",))
    }
    image_names = [
        name
        for name in names
        if name.lower().endswith((".png", ".jpg", ".jpeg"))
        and len(name.split("/")) >= 5
        and name.split("/")[1] == "IMG"
    ]
    rows_emitted = 0
    for name in image_names:
        parts = name.split("/")
        split = parts[2]
        image_key = (split, tuple(parts[3:-1]), Path(name).stem)
        candidates = inkml_by_key.get(image_key, [])
        if not candidates:
            alias = dataset_aliases.get((split, image_key[1]))
            if alias:
                candidates = inkml_by_key.get((alias[0], alias[1], image_key[2]), [])
        if len(candidates) != 1:
            counts["images_without_unique_inkml"] += 1
            continue
        inkml_member = candidates[0]
        try:
            annotations = _inkml_annotations(package.read(inkml_member))
        except ET.ParseError:
            counts["invalid_inkml"] += 1
            continue
        latex = annotations.get("truth")
        if not latex:
            counts["paired_without_truth"] += 1
            continue
        yield {
            "source": "CROHME",
            "archive": str(archive),
            "archive_member": name,
            "inkml_archive_member": inkml_member,
            "sample_id": Path(name).stem,
            "split": split,
            "latex": latex,
            "label_status": "expression_latex_available",
        }
        rows_emitted += 1
        if max_rows and rows_emitted >= max_rows:
            break


def crohme_latex_index(max_rows: int = 5000) -> dict:
    archive = DOWNLOADS / "CROHME23.zip"
    if not archive.exists():
        return {"status": "missing", "source": "CROHME", "path": str(archive)}
    if max_rows < 0:
        raise ValueError("max_rows must be zero or greater")

    counts: dict[str, int] = {}
    with zipfile.ZipFile(archive) as package:
        rows = list(
            iter_crohme_latex_rows(
                package,
                archive,
                max_rows=max_rows,
                stats=counts,
            )
        )
    output = DATA_DIR / "crohme_manifest.jsonl"
    return {
        "status": "indexed",
        "source": "CROHME",
        "rows": write_jsonl(output, rows),
        "path": str(output),
        **counts,
        "note": (
            "Image rows are linked to full expression truth annotations from InkML "
            "within matching splits and dataset folders; the documented CROHME2013/"
            "CROHME2023 training-folder alias is handled explicitly. Symbol LG "
            "object lists are not used as LaTeX targets."
        ),
    }


def mathwriting_expression_index(max_rows_per_split: int = 5000) -> dict:
    archive = DOWNLOADS / "mathwriting-2024.tgz"
    if not archive.exists():
        return {"status": "missing", "source": "MathWriting", "path": str(archive)}
    if max_rows_per_split < 0:
        raise ValueError("max_rows_per_split must be zero or greater")

    splits = ("train", "valid", "test")
    rows_by_split: dict[str, list[dict]] = {split: [] for split in splits}
    invalid_inkml = 0
    unreadable_inkml = 0
    missing_expression_label = 0
    with tarfile.open(archive, "r:gz") as package:
        for member in package.getmembers():
            parts = member.name.split("/")
            if (
                len(parts) != 3
                or parts[0] != "mathwriting-2024"
                or parts[1] not in rows_by_split
                or not member.isfile()
                or not member.name.lower().endswith(".inkml")
            ):
                continue
            split = parts[1]
            if max_rows_per_split and len(rows_by_split[split]) >= max_rows_per_split:
                continue
            source = package.extractfile(member)
            if source is None:
                unreadable_inkml += 1
                continue
            try:
                annotations = _inkml_annotations(source.read())
            except ET.ParseError:
                invalid_inkml += 1
                continue
            latex = annotations.get("label")
            if not latex:
                missing_expression_label += 1
                continue
            rows_by_split[split].append(
                {
                    "source": "MathWriting",
                    "archive": str(archive),
                    "archive_member": member.name,
                    "sample_id": Path(member.name).stem,
                    "split": split,
                    "latex": latex,
                    "normalized_latex": annotations.get("normalizedLabel"),
                    "input_modality": "inkml_strokes_to_be_rasterized",
                    "label_status": "expression_latex_available",
                }
            )
    rows = [row for split in splits for row in rows_by_split[split]]
    output = DATA_DIR / "mathwriting_ocr_manifest.jsonl"
    return {
        "status": "indexed",
        "source": "MathWriting",
        "rows": write_jsonl(output, rows),
        "rows_by_split": {split: len(rows_by_split[split]) for split in splits},
        "path": str(output),
        "invalid_inkml": invalid_inkml,
        "unreadable_inkml": unreadable_inkml,
        "missing_expression_label": missing_expression_label,
        "note": (
            "Full expression labels are taken from InkML annotations, preserving "
            "the official train, valid, and test splits. Inputs are online strokes "
            "that must be rasterized before Uni-MuMER 3B image-to-LaTeX evaluation."
        ),
    }


def mathwriting_index() -> dict:
    archive = DOWNLOADS / "mathwriting-2024.tgz"
    if not archive.exists():
        return {"status": "missing", "source": "MathWriting", "path": str(archive)}

    rows: list[dict] = []
    with tarfile.open(archive, "r:gz") as package:
        symbol_annotations: dict[str, list[dict]] = {}
        try:
            labels_file = package.extractfile(
                "mathwriting-2024/symbols.jsonl"
            )
            if labels_file:
                for raw_line in labels_file:
                    try:
                        label_row = json.loads(raw_line)
                    except json.JSONDecodeError:
                        continue
                    source_id = str(label_row.get("sourceSampleId", "")).strip()
                    label = str(label_row.get("label", "")).strip()
                    stroke_indices = label_row.get("strokeIndices")
                    if (
                        source_id
                        and label
                        and isinstance(stroke_indices, list)
                        and all(isinstance(index, int) for index in stroke_indices)
                    ):
                        symbol_annotations.setdefault(source_id, []).append(
                            {
                                "label": label,
                                "stroke_indices": stroke_indices,
                            }
                        )
        except KeyError:
            pass
        members = [
            member
            for member in package.getmembers()
            if member.name.endswith(".inkml")
            and member.name.startswith(
                ("mathwriting-2024/train/", "mathwriting-2024/test/")
            )
        ]
        for member in members:
            sample_id = Path(member.name).stem
            annotations = symbol_annotations.get(sample_id)
            if not annotations:
                continue
            rows.append(
                {
                    "source": "MathWriting",
                    "archive": str(archive),
                    "archive_member": member.name,
                    "sample_id": sample_id,
                    "split": (
                        "train"
                        if member.name.startswith("mathwriting-2024/train/")
                        else "test"
                    ),
                    "symbol_annotations": annotations,
                    "label_status": "trace_level_symbol_labels_available",
                }
            )
            if len(rows) >= 5000:
                break
    output = DATA_DIR / "mathwriting_manifest.jsonl"
    return {
        "status": "indexed",
        "source": "MathWriting",
        "rows": write_jsonl(output, rows),
        "path": str(output),
        "note": (
            "Expression InkML samples are linked to symbol labels and trace indices; "
            "these are not full expression transcriptions."
        ),
    }


def _ingest_colearn_archive(
    *,
    max_rows: int,
    allowed_subjects: set[str],
    output_name: str,
    scope: str,
) -> dict:
    if not COLEARN_ARCHIVE.exists():
        return {
            "status": "missing",
            "source": f"CoLearn AI Tutor {scope} archive",
            "path": str(COLEARN_ARCHIVE),
        }
    if max_rows < 0:
        raise ValueError("max_rows must be zero or greater")

    output = DATA_DIR / output_name
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    count = 0
    subject_counts: dict[str, int] = {}
    with zipfile.ZipFile(COLEARN_ARCHIVE) as package:
        members = set(package.namelist())
        csv_member = "final_question_data_with_audio_url.csv"
        if csv_member not in members:
            return {
                "status": "invalid_archive",
                "source": f"CoLearn AI Tutor {scope} archive",
                "error": "Expected question metadata CSV was not found.",
            }
        with package.open(csv_member) as source, output.open(
            "w", encoding="utf-8"
        ) as target:
            text = io.TextIOWrapper(source, encoding="utf-8-sig", newline="")
            reader = csv.DictReader(text)
            for row in reader:
                subject = row.get("subject", "").strip()
                if subject.lower() not in allowed_subjects:
                    continue
                question_id = row.get("question_id", "").strip()
                if not question_id:
                    continue
                question_image = next(
                    (
                        f"question_images_english/{question_id}.{extension}"
                        for extension in ("png", "jpg", "jpeg")
                        if f"question_images_english/{question_id}.{extension}" in members
                    ),
                    None,
                )
                solution_image = next(
                    (
                        f"solution_images_english/{question_id}.{extension}"
                        for extension in ("jpg", "png", "jpeg")
                        if f"solution_images_english/{question_id}.{extension}" in members
                    ),
                    None,
                )
                normalized = {
                    "source": "CoLearn AI Tutor dataset",
                    "question_id": question_id,
                    "subject": subject,
                    "grade": row.get("grade", "").strip(),
                    "blooms_taxonomy": row.get("blooms_taxonomy", "").strip(),
                    "difficulty": row.get("difficulty_level", "").strip(),
                    "question_type": row.get("question_type", "").strip(),
                    "question_text_english": row.get("question_text_english", "").strip(),
                    "solution_text_english": row.get("solution_text_english", "").strip(),
                    "question_image_member": question_image,
                    "solution_image_member": solution_image,
                    "question_text_is_transcription_ground_truth": False,
                    "solution_text_is_line_level_ocr_ground_truth": False,
                    "misconception_label": None,
                    "review_status": "dataset_example_unreviewed",
                }
                target.write(json.dumps(normalized, ensure_ascii=False) + "\n")
                count += 1
                subject_counts[subject] = subject_counts.get(subject, 0) + 1
                if max_rows and count >= max_rows:
                    break

    return {
        "status": "indexed",
        "source": f"CoLearn AI Tutor {scope} archive",
        "rows": count,
        "rows_by_subject": subject_counts,
        "path": str(output),
        "archive": str(COLEARN_ARCHIVE),
        "note": (
            f"{scope} question/solution examples and paired image-member paths "
            "indexed. Not misconception-labeled and not line-level OCR ground truth."
        ),
    }


def ingest_local_colearn_archive(max_rows: int = 0) -> dict:
    return _ingest_colearn_archive(
        max_rows=max_rows,
        allowed_subjects={"math"},
        output_name="colearn_ai_tutor_math.jsonl",
        scope="Math",
    )


def ingest_local_colearn_stem_archive(max_rows: int = 0) -> dict:
    return _ingest_colearn_archive(
        max_rows=max_rows,
        allowed_subjects={"math", "physics", "chemistry"},
        output_name="colearn_stem.jsonl",
        scope="STEM",
    )


def download_network_datasets() -> list[dict]:
    results: list[dict] = []
    try:
        from datasets import load_dataset

        dataset = load_dataset("nanote/algebra_misconceptions")
        output = DATA_DIR / "nanote_algebra_misconceptions"
        output.mkdir(parents=True, exist_ok=True)
        dataset.save_to_disk(output)
        results.append(
            {
                "status": "downloaded",
                "source": "nanote/algebra_misconceptions",
                "path": str(output),
            }
        )
    except Exception as exc:
        results.append(
            {"status": "unavailable", "source": "nanote/algebra_misconceptions", "error": type(exc).__name__}
        )

    try:
        from huggingface_hub import snapshot_download

        output = ROOT / "data" / "colearn_k12"
        snapshot_download(
            repo_id="colearnlab/misconception-detection",
            repo_type="dataset",
            local_dir=str(output),
        )
        results.append(
            {
                "status": "downloaded",
                "source": "colearnlab/misconception-detection",
                "path": str(output),
            }
        )
    except Exception as exc:
        results.append(
            {"status": "unavailable", "source": "colearnlab/misconception-detection", "error": type(exc).__name__}
        )

    try:
        import kagglehub

        output = kagglehub.competition_download(
            "map-charting-student-math-misunderstandings"
        )
        results.append(
            {
                "status": "downloaded",
                "source": "MAP competition",
                "path": str(output),
                "note": "Competition license and leaderboard rules apply.",
            }
        )
    except Exception as exc:
        results.append(
            {"status": "unavailable", "source": "MAP competition", "error": type(exc).__name__}
        )
    return results


def normalize_nanote_expressions() -> dict:
    dataset_dir = DATA_DIR / "nanote_algebra_misconceptions"
    if not dataset_dir.exists():
        return {
            "status": "missing",
            "source": "nanote/algebra_misconceptions",
            "note": "Not used for misconception training until labeled schema is supplied.",
        }
    try:
        from datasets import load_from_disk

        dataset = load_from_disk(str(dataset_dir))
        rows = [
            {
                "source": "nanote/algebra_misconceptions",
                "expression": str(row.get("text", "")).strip(),
                "label_status": "expression_text_only",
                "misconception_label": None,
            }
            for row in dataset["train"]
        ]
        output = DATA_DIR / "nanote_algebra_expressions.jsonl"
        return {
            "status": "normalized",
            "source": "nanote/algebra_misconceptions",
            "rows": write_jsonl(output, rows),
            "path": str(output),
            "note": "Expression text has no misconception labels; excluded from classifier training.",
        }
    except Exception as exc:
        return {
            "status": "unavailable",
            "source": "nanote/algebra_misconceptions",
            "error": type(exc).__name__,
        }


def main() -> None:
    parser = argparse.ArgumentParser(description="Ingest and index MathMitra datasets.")
    parser.add_argument("--network", action="store_true", help="Download nanote, MAP, and CoLearn datasets.")
    parser.add_argument("--gsm-limit", type=int, default=500)
    parser.add_argument(
        "--drawedumath-limit",
        type=int,
        default=0,
        help="Maximum valid teacher QA pairs to ingest; use 0 for all pairs.",
    )
    parser.add_argument(
        "--crohme-ocr-limit",
        type=int,
        default=5000,
        help="Maximum CROHME image/InkML expression pairs to index; use 0 for no limit.",
    )
    parser.add_argument(
        "--mathwriting-ocr",
        action="store_true",
        help="Index full MathWriting expression labels for Uni-MuMER 3B evaluation.",
    )
    parser.add_argument(
        "--mathwriting-ocr-limit-per-split",
        type=int,
        default=5000,
        help="Maximum MathWriting expressions per split; use 0 for no limit.",
    )
    args = parser.parse_args()

    report = [
        ingest_gsm8k(args.gsm_limit),
        ingest_drawedumath(args.drawedumath_limit),
        crohme_latex_index(args.crohme_ocr_limit),
        mathwriting_index(),
        ingest_local_colearn_archive(),
        ingest_local_colearn_stem_archive(),
        normalize_nanote_expressions(),
    ]
    if args.mathwriting_ocr:
        report.append(
            mathwriting_expression_index(args.mathwriting_ocr_limit_per_split)
        )
    if args.network:
        report.extend(download_network_datasets())

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    report_path = DATA_DIR / "ingestion_report.json"
    report_path.write_text(
        json.dumps(
            {"report": report, "fabricated_labels": False},
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    print(json.dumps({"report": report, "report_path": str(report_path)}, indent=2))


if __name__ == "__main__":
    main()
