import json
from pathlib import Path

import numpy as np
import pytest

from ml.training.combine_ocr_bundles import combine_bundles


def _write_bundle(
    path: Path,
    dataset: str,
    labels: list[str],
    sample_ids: list[str],
    *,
    image_shape: tuple[int, int] = (64, 256),
) -> None:
    splits = np.asarray(["train", "valid", "test"], dtype=np.str_)
    metadata = {
        "dataset": dataset,
        "source_archive": f"{dataset}.zip",
        "selection_policy": "bounded fixture",
        "split_source": "fixture",
    }
    np.savez_compressed(
        path,
        images=np.ones((3, *image_shape), dtype=np.uint8),
        latex=np.asarray(labels, dtype=np.str_),
        normalized_latex=np.asarray(labels, dtype=np.str_),
        splits=splits,
        sample_ids=np.asarray(sample_ids, dtype=np.str_),
        metadata=np.asarray(json.dumps(metadata)),
    )


def test_combine_bundles_preserves_source_splits_and_formula_overlap(
    tmp_path: Path,
) -> None:
    mathwriting = tmp_path / "mathwriting.npz"
    crohme = tmp_path / "crohme.npz"
    output = tmp_path / "combined.npz"
    _write_bundle(
        mathwriting,
        "MathWriting 2024",
        ["x+1", "y", "z"],
        ["same-id", "mw-valid", "mw-test"],
    )
    _write_bundle(
        crohme,
        "CROHME 2023",
        ["u", "x+1", "q"],
        ["same-id", "CROHME:crohme-valid", "crohme-test"],
    )

    report = combine_bundles(mathwriting, crohme, output)
    with np.load(output, allow_pickle=False) as bundle:
        sources = bundle["sources"].tolist()
        splits = bundle["splits"].tolist()
        sample_ids = bundle["sample_ids"].tolist()
        metadata = json.loads(str(bundle["metadata"]))

    assert report["rows_by_split"] == {"train": 2, "valid": 2, "test": 2}
    assert report["rows_by_source_split"] == {
        "MathWriting": {"train": 1, "valid": 1, "test": 1},
        "CROHME": {"train": 1, "valid": 1, "test": 1},
    }
    assert sources == ["MathWriting"] * 3 + ["CROHME"] * 3
    assert splits == ["train", "valid", "test"] * 2
    assert sample_ids[0] == "MathWriting:same-id"
    assert sample_ids[3] == "CROHME:same-id"
    assert sample_ids[4] == "CROHME:crohme-valid"
    assert len(sample_ids) == len(set(sample_ids)) == 6
    assert metadata["dataset"] == "MathWriting 2024 + CROHME 2023"
    assert metadata["formula_overlap_counts_between_splits"]["train/valid"] == 1


def test_combine_bundles_rejects_wrong_image_shape(tmp_path: Path) -> None:
    mathwriting = tmp_path / "mathwriting.npz"
    crohme = tmp_path / "crohme.npz"
    _write_bundle(mathwriting, "MathWriting 2024", ["a", "b", "c"], ["1", "2", "3"])
    _write_bundle(
        crohme,
        "CROHME 2023",
        ["d", "e", "f"],
        ["4", "5", "6"],
        image_shape=(32, 128),
    )

    with pytest.raises(ValueError, match="images shaped"):
        combine_bundles(mathwriting, crohme, tmp_path / "combined.npz")
