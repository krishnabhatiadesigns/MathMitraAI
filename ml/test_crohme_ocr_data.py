import io
import json
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from ml.training.prepare_crohme_ocr_data import (
    prepare_dataset,
    rasterize_crohme_image,
)


def _png_image() -> bytes:
    image = Image.new("L", (96, 24), 255)
    ImageDraw.Draw(image).line((3, 12, 92, 12), fill=0, width=3)
    output = io.BytesIO()
    image.save(output, format="PNG")
    return output.getvalue()


def _inkml(label: str) -> bytes:
    return (
        f"<ink><annotation type='truth'>{label}</annotation></ink>"
    ).encode()


def test_crohme_rasterizer_inverts_crops_and_preserves_aspect_ratio() -> None:
    raster = rasterize_crohme_image(_png_image(), (64, 256))

    assert raster.shape == (64, 256)
    assert raster.dtype == np.uint8
    assert raster[0, 0] == 0
    assert raster.max() == 255
    ys, xs = np.nonzero(raster)
    assert xs.max() - xs.min() > (ys.max() - ys.min()) * 4


def test_prepare_dataset_pairs_splits_caps_and_skips_unreadable_images(
    tmp_path: Path,
) -> None:
    archive_path = tmp_path / "CROHME23.zip"
    output_path = tmp_path / "crohme_ocr_small.npz"
    with zipfile.ZipFile(archive_path, "w") as archive:
        archive.writestr(
            "TC11_CROHME23/IMG/train/OffHME/unmatched.png",
            _png_image(),
        )
        archive.writestr(
            "TC11_CROHME23/IMG/train/CROHME2013_train/corrupt.png",
            b"not an image",
        )
        archive.writestr(
            "TC11_CROHME23/INKML/train/CROHME2023_train/corrupt.inkml",
            _inkml("bad"),
        )
        archive.writestr(
            "TC11_CROHME23/IMG/train/CROHME2013_train/good.png",
            _png_image(),
        )
        archive.writestr(
            "TC11_CROHME23/INKML/train/CROHME2023_train/good.inkml",
            _inkml("x+1"),
        )
        archive.writestr(
            "TC11_CROHME23/IMG/train/CROHME2013_train/good_2.png",
            _png_image(),
        )
        archive.writestr(
            "TC11_CROHME23/INKML/train/CROHME2023_train/good_2.inkml",
            _inkml("x-1"),
        )
        archive.writestr(
            "TC11_CROHME23/IMG/val/CROHME2023_val/valid.png",
            _png_image(),
        )
        archive.writestr(
            "TC11_CROHME23/INKML/val/CROHME2023_val/valid.inkml",
            _inkml("x\\in C"),
        )
        archive.writestr(
            "TC11_CROHME23/IMG/test/CROHME2019_test/test.png",
            _png_image(),
        )
        archive.writestr(
            "TC11_CROHME23/INKML/test/CROHME2019_test/test.inkml",
            _inkml("y"),
        )

    report = prepare_dataset(archive_path, output_path, max_per_split=2)
    with np.load(output_path, allow_pickle=False) as bundle:
        images = bundle["images"]
        labels = bundle["latex"].tolist()
        splits = bundle["splits"].tolist()
        sample_ids = bundle["sample_ids"].tolist()
        sources = bundle["sources"].tolist()
        metadata = json.loads(str(bundle["metadata"]))

    assert report["rows_by_split"] == {"train": 2, "valid": 1, "test": 1}
    assert report["unreadable_images"] == 1
    assert report["pairing_stats"]["images_without_unique_inkml"] == 1
    assert images.shape == (4, 64, 256)
    assert set(zip(splits, labels)) == {
        ("train", "x+1"),
        ("train", "x-1"),
        ("valid", "x\\in C"),
        ("test", "y"),
    }
    assert len(sample_ids) == len(set(sample_ids)) == 4
    assert all(sample_id.startswith("CROHME:") for sample_id in sample_ids)
    assert sources == ["CROHME"] * 4
    assert metadata["label_annotation"] == "truth"
    assert metadata["split_source"] == "archive directory; val mapped to valid"
