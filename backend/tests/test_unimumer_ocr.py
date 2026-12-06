from types import SimpleNamespace

import numpy as np
import pytest

from backend.app.ocr.providers import UniMuMERProvider, get_ocr_provider


def test_unimumer_provider_posts_png_and_returns_latex(monkeypatch) -> None:
    observed: dict[str, object] = {}

    def fake_post(url: str, **kwargs: object) -> SimpleNamespace:
        observed["url"] = url
        observed.update(kwargs)
        return SimpleNamespace(
            raise_for_status=lambda: None,
            json=lambda: {"latex": r"x^2 + y^2"},
        )

    monkeypatch.setattr("backend.app.ocr.providers.httpx.post", fake_post)
    provider = UniMuMERProvider("http://127.0.0.1:8002/recognize")

    latex, confidence = provider.recognize_line(
        np.zeros((8, 12, 3), dtype=np.uint8)
    )

    assert latex == r"x^2 + y^2"
    assert confidence is None
    assert observed["url"] == "http://127.0.0.1:8002/recognize"
    assert observed["headers"] == {"Content-Type": "image/png"}
    assert observed["content"].startswith(b"\x89PNG\r\n\x1a\n")


def test_provider_factory_uses_unimumer() -> None:
    assert isinstance(get_ocr_provider(), UniMuMERProvider)


def test_unimumer_provider_rejects_unsupported_channel_layout() -> None:
    provider = UniMuMERProvider()

    with pytest.raises(ValueError, match="grayscale or BGR"):
        provider.recognize_line(np.zeros((8, 12, 4), dtype=np.uint8))
