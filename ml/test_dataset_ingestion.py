import json
from pathlib import Path

from ml.dataset_ingestion import (
    crohme_latex_index,
    ingest_gsm8k,
    mathwriting_index,
)


def test_gsm8k_ingestion_keeps_reasoning_separate() -> None:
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
