from types import SimpleNamespace

import numpy as np
import pytest

from backend.app.ocr.providers import UniMERNetProvider, get_ocr_provider
from backend.unimernet_service.normalization import normalize_formula_polarity


def test_unimernet_provider_posts_png_and_returns_latex_without_confidence(
    monkeypatch,
) -> None:
    observed: dict[str, object] = {}

    def fake_post(url: str, **kwargs: object) -> SimpleNamespace:
        observed["url"] = url
        observed.update(kwargs)
        return SimpleNamespace(
            raise_for_status=lambda: None,
            json=lambda: {"latex": r"\frac{1}{2}"},
        )

    monkeypatch.setattr("backend.app.ocr.providers.httpx.post", fake_post)
    provider = UniMERNetProvider("http://127.0.0.1:8001/recognize")

    latex, confidence = provider.recognize_line(np.zeros((8, 12, 3), dtype=np.uint8))

    assert latex == r"\frac{1}{2}"
    assert confidence is None
    assert observed["url"] == "http://127.0.0.1:8001/recognize"
    assert observed["headers"] == {"Content-Type": "image/png"}
    assert observed["content"].startswith(b"\x89PNG\r\n\x1a\n")


def test_provider_factory_returns_unimernet() -> None:
    assert isinstance(get_ocr_provider(), UniMERNetProvider)


def test_unimernet_provider_rejects_unsupported_channel_layout() -> None:
    provider = UniMERNetProvider()

    with pytest.raises(ValueError, match="grayscale or BGR"):
        provider.recognize_line(np.zeros((8, 12, 4), dtype=np.uint8))


def test_dark_background_formula_is_inverted_for_unimernet() -> None:
    pixels = np.zeros((12, 20), dtype=np.uint8)
    pixels[5:7, 8:12] = 255

    normalized = normalize_formula_polarity(pixels)

    assert normalized[0, 0] == 255
    assert normalized[5, 9] == 0


def test_light_background_formula_keeps_dark_ink() -> None:
    pixels = np.full((12, 20), 255, dtype=np.uint8)
    pixels[5:7, 8:12] = 0

    normalized = normalize_formula_polarity(pixels)

    assert normalized[0, 0] == 255
    assert normalized[5, 9] == 0
