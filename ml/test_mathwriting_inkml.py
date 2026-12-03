import io
import json
import tarfile
from pathlib import Path

import numpy as np

from ml.mathwriting_inkml import (
    parse_inkml,
    rasterize_inkml_expression,
    rasterize_strokes,
)
from ml.training.prepare_mathwriting_ocr_data import prepare_dataset


def test_rasterizer_normalizes_translated_coordinates_and_returns_image_shape() -> None:
    original = b"<ink><trace>10 20,20 30,30 20</trace></ink>"
    translated = b"<ink><trace>-90 220,-80 230,-70 220</trace></ink>"

    raster = rasterize_inkml_expression(original, (48, 96))
    shifted_raster = rasterize_inkml_expression(translated, (48, 96))

    assert raster.shape == (48, 96)
    assert raster.dtype == np.uint8
    assert raster.any()
    assert np.array_equal(raster, shifted_raster)


def test_rasterizer_keeps_distinct_strokes_separate() -> None:
    inkml = b"""
    <ink>
      <trace>0 0,10 0</trace>
      <trace>90 0,100 0</trace>
    </ink>
    """

    raster = rasterize_inkml_expression(inkml, (32, 128), margin=2)

    assert raster.shape == (32, 128)
    assert raster[16, 64] == 0
    assert raster.any()


def test_empty_and_malformed_inkml_produce_empty_images() -> None:
    assert parse_inkml(b"<ink><trace>bad input</trace></ink>") == ([], {})
    assert not rasterize_inkml_expression(b"<ink><trace>1</ink>").any()
    assert not rasterize_inkml_expression(b"<ink/>", (20, 40)).any()
    assert rasterize_strokes([], (20, 40)).shape == (20, 40)


def test_prepare_dataset_caps_each_split_and_writes_arrays(
    tmp_path: Path,
) -> None:
    archive_path = tmp_path / "mathwriting.tgz"
    output_path = tmp_path / "prepared.npz"
    examples = {
        "train": [("train-1", "x+1"), ("train-2", "y+2")],
        "valid": [("valid-1", "a=3"), ("valid-2", "b=4")],
        "test": [("test-1", "z^2"), ("test-2", "c^2")],
    }
    with tarfile.open(archive_path, "w:gz") as archive:
        for split, rows in examples.items():
            for sample_id, label in rows:
                content = (
                    f"<ink><annotation type='label'>{label}</annotation>"
                    f"<annotation type='normalizedLabel'>{label}</annotation>"
                    "<trace>0 0,10 10</trace></ink>"
                ).encode()
                member = tarfile.TarInfo(
                    f"mathwriting-2024/{split}/{sample_id}.inkml"
                )
                member.size = len(content)
                archive.addfile(member, io.BytesIO(content))

    report = prepare_dataset(
        archive_path,
        output_path,
        max_per_split=1,
        output_size=(24, 80),
    )

    assert report["rows"] == 3
    assert report["rows_by_split"] == {"train": 1, "valid": 1, "test": 1}
    with np.load(output_path, allow_pickle=False) as data:
        assert data["images"].shape == (3, 24, 80)
        assert data["images"].dtype == np.uint8
        assert set(data["splits"].tolist()) == {"train", "valid", "test"}
        assert set(data["latex"].tolist()) == {"x+1", "a=3", "z^2"}
        assert set(data["normalized_latex"].tolist()) == {"x+1", "a=3", "z^2"}
        metadata = json.loads(str(data["metadata"]))
        assert metadata["max_per_split"] == 1


def test_prepare_dataset_requires_positive_sample_cap(tmp_path: Path) -> None:
    with np.testing.assert_raises(ValueError):
        prepare_dataset(tmp_path / "missing.tgz", tmp_path / "out.npz", max_per_split=0)
