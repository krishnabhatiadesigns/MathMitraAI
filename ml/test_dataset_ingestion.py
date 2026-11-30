import io
import json
import tarfile
import zipfile
from pathlib import Path

import ml.dataset_ingestion as ingestion
from ml.dataset_ingestion import (
    crohme_latex_index,
    ingest_gsm8k,
    ingest_local_colearn_archive,
    mathwriting_index,
)


def test_gsm8k_ingestion_keeps_reasoning_separate(
    tmp_path: Path,
    monkeypatch,
) -> None:
    monkeypatch.setattr(ingestion, "DATA_DIR", tmp_path / "out")
    report = ingest_gsm8k(max_rows=20)
    assert report["status"] in {"ingested", "missing"}
    if report["status"] == "ingested":
        assert report["source"] == "GSM8K"
        assert report["rows"] <= 20
        assert "not used as misconception labels" in report["note"].lower()


def test_handwriting_manifests_never_fabricate_ground_truth() -> None:
    crohme = crohme_latex_index()
    mathwriting = mathwriting_index()
    assert crohme["status"] in {"indexed", "missing"}
    assert mathwriting["status"] in {"indexed", "missing"}

    if crohme["status"] == "indexed":
        first_line = next(
            line
            for line in Path(crohme["path"]).read_text(
                encoding="utf-8"
            ).splitlines()
            if line.strip()
        )
        row = json.loads(first_line)
        assert row["source"] == "CROHME"


def test_mathwriting_index_links_source_ids_to_train_traces(
    tmp_path: Path,
    monkeypatch,
) -> None:
    downloads = tmp_path / "Downloads"
    downloads.mkdir()
    archive_path = downloads / "mathwriting-2024.tgz"
    annotation = {
        "sourceSampleId": "expression-1",
        "strokeIndices": [2],
        "label": "\\sqrt",
    }
    with tarfile.open(archive_path, "w:gz") as archive:
        labels = (json.dumps(annotation) + "\n").encode("utf-8")
        labels_info = tarfile.TarInfo("mathwriting-2024/symbols.jsonl")
        labels_info.size = len(labels)
        archive.addfile(labels_info, io.BytesIO(labels))
        inkml = b"<ink><trace id='2'>0 0 0,1 1 1</trace></ink>"
        train_info = tarfile.TarInfo("mathwriting-2024/train/expression-1.inkml")
        train_info.size = len(inkml)
        archive.addfile(train_info, io.BytesIO(inkml))
        symbol_info = tarfile.TarInfo("mathwriting-2024/symbols/expression-1.inkml")
        symbol_info.size = len(inkml)
        archive.addfile(symbol_info, io.BytesIO(inkml))
    monkeypatch.setattr(ingestion, "DOWNLOADS", downloads)
    monkeypatch.setattr(ingestion, "DATA_DIR", tmp_path / "out")

    report = mathwriting_index()
    rows = [
        json.loads(line)
        for line in Path(report["path"]).read_text(encoding="utf-8").splitlines()
    ]
    assert report["rows"] == 1
    assert rows[0]["archive_member"] == "mathwriting-2024/train/expression-1.inkml"
    assert rows[0]["symbol_annotations"] == [
        {"label": "\\sqrt", "stroke_indices": [2]}
    ]
    assert rows[0]["label_status"] == "trace_level_symbol_labels_available"


def test_colearn_archive_ingestion_preserves_images_and_no_labels(
    tmp_path: Path,
    monkeypatch,
) -> None:
    archive_path = tmp_path / "colearn.zip"
    csv_contents = (
        "question_id,subject,grade,difficulty_level,question_type,"
        "question_text_english,solution_text_english\n"
        "math-1,Math,8,D1,Algebra,Find x,Subtract 2 from both sides\n"
        "science-1,Science,8,D2,Physics,Find speed,Use distance over time\n"
    )
    with zipfile.ZipFile(archive_path, "w") as archive:
        archive.writestr(
            "final_question_data_with_audio_url.csv",
            csv_contents,
        )
        archive.writestr(
            "question_images_english/math-1.png",
            b"question",
        )
        archive.writestr(
            "solution_images_english/math-1.jpg",
            b"solution",
        )
    monkeypatch.setattr(ingestion, "COLEARN_ARCHIVE", archive_path)
    monkeypatch.setattr(ingestion, "DATA_DIR", tmp_path / "out")

    report = ingest_local_colearn_archive()
    assert report["rows"] == 1
    row = json.loads(Path(report["path"]).read_text(encoding="utf-8").strip())
    assert row["question_image_member"] == "question_images_english/math-1.png"
    assert row["solution_image_member"] == "solution_images_english/math-1.jpg"
    assert row["misconception_label"] is None
    assert row["solution_text_is_line_level_ocr_ground_truth"] is False
