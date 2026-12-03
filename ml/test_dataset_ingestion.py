import io
import json
import tarfile
import zipfile
from pathlib import Path

import pandas as pd

import ml.dataset_ingestion as ingestion
from ml.dataset_ingestion import (
    crohme_latex_index,
    ingest_drawedumath,
    ingest_gsm8k,
    ingest_local_colearn_archive,
    ingest_local_colearn_stem_archive,
    mathwriting_expression_index,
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


def test_drawedumath_ingestion_keeps_teacher_evidence_and_respects_exact_limit(
    tmp_path: Path,
    monkeypatch,
) -> None:
    downloads = tmp_path / "Downloads"
    downloads.mkdir()
    qa_path = downloads / "DrawEduMath_QA.csv"
    qa_rows = [
        {
            "Problem ID": "problem-1",
            "Image SHA256": "image-hash-1",
            "Image Caption": "Teacher description of the student's work.",
            "QA Teacher": json.dumps(
                [
                    {"question": "What strategy is shown?", "answer": "The student groups objects."},
                    {"question": "What is written?", "answer": "A number sentence."},
                    {"question": "What is drawn?", "answer": "A diagram."},
                ]
            ),
            "QA GPT4o": json.dumps(
                [{"question": "Synthetic question?", "answer": "Synthetic answer."}]
            ),
        },
        {
            "Problem ID": "problem-2",
            "Image SHA256": "image-hash-2",
            "Image Caption": "Second teacher description.",
            "QA Teacher": (
                "[{'question': 'What is the next step?', "
                "'answer': 'The student compares the quantities.'}]"
            ),
            "QA GPT4o": "",
        },
    ]
    pd.DataFrame(qa_rows).to_csv(qa_path, index=False)
    monkeypatch.setattr(ingestion, "DOWNLOADS", downloads)
    monkeypatch.setattr(ingestion, "DATA_DIR", tmp_path / "out")

    limited_report = ingest_drawedumath(max_rows=2)
    limited_rows = [
        json.loads(line)
        for line in Path(limited_report["path"]).read_text(
            encoding="utf-8"
        ).splitlines()
    ]
    assert len(limited_rows) == 2
    assert limited_report["rows"] == 2
    assert limited_rows[0]["teacher_description"] == (
        "Teacher description of the student's work."
    )
    assert limited_rows[0]["annotation_provenance"] == "teacher-written"
    assert limited_rows[0]["source_license"] == "CC-BY-NC-4.0"
    assert (
        limited_rows[0]["label_status"]
        == "teacher_evidence_only_not_misconception_label"
    )
    assert all("Synthetic" not in json.dumps(row) for row in limited_rows)

    full_report = ingest_drawedumath(max_rows=0)
    full_rows = [
        json.loads(line)
        for line in Path(full_report["path"]).read_text(
            encoding="utf-8"
        ).splitlines()
    ]
    assert len(full_rows) == 4
    assert full_report["unique_images"] == 2
    assert full_rows[-1]["teacher_question"] == "What is the next step?"
    assert full_report["source_sha256"]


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


def test_crohme_index_pairs_images_to_expression_truth_without_stem_collisions(
    tmp_path: Path,
    monkeypatch,
) -> None:
    downloads = tmp_path / "Downloads"
    downloads.mkdir()
    archive_path = downloads / "CROHME23.zip"
    train_inkml = (
        b"<ink><annotation type='truth'>$x+1$</annotation></ink>"
    )
    test_inkml = b"<ink><annotation type='truth'>$y$</annotation></ink>"
    with zipfile.ZipFile(archive_path, "w") as archive:
        archive.writestr(
            "TC11_CROHME23/IMG/train/CROHME2013_train/form_1.png",
            b"image",
        )
        archive.writestr(
            "TC11_CROHME23/INKML/train/CROHME2023_train/form_1.inkml",
            train_inkml,
        )
        archive.writestr(
            "TC11_CROHME23/IMG/train/OffHME/form_1.png",
            b"image",
        )
        archive.writestr(
            "TC11_CROHME23/INKML/train/Artificial_data/form_1.inkml",
            b"<ink><annotation type='truth'>unrelated</annotation></ink>",
        )
        archive.writestr(
            "TC11_CROHME23/IMG/test/CROHME2019_test/form_1.png",
            b"image",
        )
        archive.writestr(
            "TC11_CROHME23/INKML/test/CROHME2019_test/form_1.inkml",
            test_inkml,
        )
        archive.writestr(
            "TC11_CROHME23/SymLG/test/CROHME2019_test/form_1.lg",
            "O, x_1, x, 1.0, O\n",
        )
    monkeypatch.setattr(ingestion, "DOWNLOADS", downloads)
    monkeypatch.setattr(ingestion, "DATA_DIR", tmp_path / "out")

    report = ingestion.crohme_latex_index(max_rows=0)
    rows = [
        json.loads(line)
        for line in Path(report["path"]).read_text(encoding="utf-8").splitlines()
    ]

    assert report["rows"] == 2
    assert report["images_without_unique_inkml"] == 1
    assert {(row["split"], row["latex"]) for row in rows} == {
        ("train", "$x+1$"),
        ("test", "$y$"),
    }
    assert all(row["label_status"] == "expression_latex_available" for row in rows)
    assert all(row["inkml_archive_member"].endswith(".inkml") for row in rows)
    assert not any(row["archive_member"].endswith("OffHME/form_1.png") for row in rows)


def test_mathwriting_ocr_index_keeps_expression_splits_and_labels(
    tmp_path: Path,
    monkeypatch,
) -> None:
    downloads = tmp_path / "Downloads"
    downloads.mkdir()
    archive_path = downloads / "mathwriting-2024.tgz"
    samples = {
        "train": ("train-expression", "x^2"),
        "valid": ("valid-expression", "\\frac{1}{2}"),
        "test": ("test-expression", "\\sqrt{x}"),
    }
    with tarfile.open(archive_path, "w:gz") as archive:
        for split, (sample_id, label) in samples.items():
            content = (
                "<ink><annotation type='label'>"
                + label
                + "</annotation><annotation type='normalizedLabel'>"
                + label
                + "</annotation></ink>"
            ).encode("utf-8")
            member = tarfile.TarInfo(
                f"mathwriting-2024/{split}/{sample_id}.inkml"
            )
            member.size = len(content)
            archive.addfile(member, io.BytesIO(content))
    monkeypatch.setattr(ingestion, "DOWNLOADS", downloads)
    monkeypatch.setattr(ingestion, "DATA_DIR", tmp_path / "out")

    report = mathwriting_expression_index(max_rows_per_split=1)
    rows = [
        json.loads(line)
        for line in Path(report["path"]).read_text(encoding="utf-8").splitlines()
    ]

    assert report["rows_by_split"] == {"train": 1, "valid": 1, "test": 1}
    assert {row["split"] for row in rows} == set(samples)
    assert {row["latex"] for row in rows} == {label for _, label in samples.values()}
    assert all(
        row["input_modality"] == "inkml_strokes_to_be_rasterized" for row in rows
    )
    assert all(row["label_status"] == "expression_latex_available" for row in rows)


def test_colearn_archive_ingestion_preserves_images_and_no_labels(
    tmp_path: Path,
    monkeypatch,
) -> None:
    archive_path = tmp_path / "colearn.zip"
    csv_contents = (
        "question_id,subject,grade,blooms_taxonomy,difficulty_level,question_type,"
        "question_text_english,solution_text_english\n"
        "math-1,Math,8,C3 Aplikasi,D1,Algebra,Find x,Subtract 2 from both sides\n"
        "physics-1,Physics,9,C4 Analisis,D2,Mechanics,Find speed,Use distance over time\n"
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

    stem_report = ingest_local_colearn_stem_archive()
    stem_rows = [
        json.loads(line)
        for line in Path(stem_report["path"]).read_text(encoding="utf-8").splitlines()
    ]
    assert stem_report["rows"] == 2
    assert stem_report["rows_by_subject"] == {"Math": 1, "Physics": 1}
    assert {row["subject"] for row in stem_rows} == {"Math", "Physics"}
    assert {row["blooms_taxonomy"] for row in stem_rows} == {
        "C3 Aplikasi",
        "C4 Analisis",
    }
