import argparse
import json
import csv
import io
import zipfile
import tarfile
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


def ingest_drawedumath(max_rows: int = 5000) -> dict:
    qa_path = DOWNLOADS / "DrawEduMath_QA.csv"
    if not qa_path.exists():
        return {"status": "missing", "source": "DrawEduMath", "path": str(qa_path)}

    rows: list[dict] = []
    for chunk in pd.read_csv(
        qa_path,
        usecols=["Problem ID", "Image SHA256", "QA Teacher"],
        chunksize=500,
    ):
        for _, row in chunk.iterrows():
            if len(rows) >= max_rows:
                break
            try:
                qa_items = json.loads(row["QA Teacher"])
            except (json.JSONDecodeError, TypeError):
                qa_items = []
            for qa in qa_items:
                if not isinstance(qa, dict):
                    continue
                question = str(qa.get("question", "")).strip()
                answer = str(qa.get("answer", "")).strip()
                if question and answer:
                    rows.append(
                        {
                            "source": "DrawEduMath",
                            "problem_id": str(row["Problem ID"]),
                            "image_sha256": str(row["Image SHA256"]),
                            "teacher_question": question,
                            "teacher_answer": answer,
                            "label_status": "teacher_qa_available",
                        }
                    )
        if len(rows) >= max_rows:
            break

    output = DATA_DIR / "drawedumath_teacher_qa.jsonl"
    return {
        "status": "ingested",
        "source": "DrawEduMath",
        "rows": write_jsonl(output, rows),
        "path": str(output),
        "note": "QA is evidence for handwritten-work analysis; model-prediction CSV is not a teacher label.",
    }


def crohme_latex_index() -> dict:
    archive = DOWNLOADS / "CROHME23.zip"
    if not archive.exists():
        return {"status": "missing", "source": "CROHME", "path": str(archive)}

    rows: list[dict] = []
    with zipfile.ZipFile(archive) as package:
        lg_labels: dict[str, list[str]] = {}
        for name in package.namelist():
            if not name.lower().endswith(".lg"):
                continue
            stem = Path(name).stem
            try:
                text = package.read(name).decode("utf-8", errors="replace")
            except Exception:
                continue
            symbols: list[str] = []
            for line in text.splitlines():
                if not line.startswith("O,"):
                    continue
                fields = [field.strip() for field in line.split(",")]
                if len(fields) >= 3:
                    symbol = fields[2]
                    if symbol:
                        symbols.append(symbol)
            if symbols:
                lg_labels[stem] = symbols
        image_names = [
            name
            for name in package.namelist()
            if name.lower().endswith((".png", ".jpg", ".jpeg"))
        ]
        for name in image_names[:5000]:
            stem = Path(name).stem
            rows.append(
                {
                    "source": "CROHME",
                    "archive": str(archive),
                    "archive_member": name,
                    "sample_id": stem,
                    "symbol_sequence": lg_labels.get(stem),
                    "latex": " ".join(lg_labels[stem]) if stem in lg_labels else None,
                    "label_status": (
                        "symbol_sequence_available"
                        if stem in lg_labels
                        else "image_available_ground_truth_unlinked"
                    ),
                }
            )
    output = DATA_DIR / "crohme_manifest.jsonl"
    return {
        "status": "indexed",
        "source": "CROHME",
        "rows": write_jsonl(output, rows),
        "path": str(output),
        "note": "Image files are indexed with symbol sequences from matching LG files where present; sequences are not full LaTeX transcriptions.",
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


def ingest_local_colearn_archive(max_rows: int = 0) -> dict:
    if not COLEARN_ARCHIVE.exists():
        return {
            "status": "missing",
            "source": "CoLearn AI Tutor archive",
            "path": str(COLEARN_ARCHIVE),
        }

    output = DATA_DIR / "colearn_ai_tutor_math.jsonl"
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    count = 0
    with zipfile.ZipFile(COLEARN_ARCHIVE) as package:
        members = set(package.namelist())
        csv_member = "final_question_data_with_audio_url.csv"
        if csv_member not in members:
            return {
                "status": "invalid_archive",
                "source": "CoLearn AI Tutor archive",
                "error": "Expected question metadata CSV was not found.",
            }
        with package.open(csv_member) as source, output.open(
            "w", encoding="utf-8"
        ) as target:
            text = io.TextIOWrapper(source, encoding="utf-8-sig", newline="")
            reader = csv.DictReader(text)
            for row in reader:
                if row.get("subject", "").strip().lower() != "math":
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
                    "subject": "Math",
                    "grade": row.get("grade", "").strip(),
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
                if max_rows and count >= max_rows:
                    break

    return {
        "status": "indexed",
        "source": "CoLearn AI Tutor archive",
        "rows": count,
        "path": str(output),
        "archive": str(COLEARN_ARCHIVE),
        "note": (
            "Math question/solution examples and paired image-member paths indexed. "
            "Not misconception-labeled and not line-level OCR ground truth."
        ),
    }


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
    parser.add_argument("--drawedumath-limit", type=int, default=5000)
    args = parser.parse_args()

    report = [
        ingest_gsm8k(args.gsm_limit),
        ingest_drawedumath(args.drawedumath_limit),
        crohme_latex_index(),
        mathwriting_index(),
        ingest_local_colearn_archive(),
        normalize_nanote_expressions(),
    ]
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
