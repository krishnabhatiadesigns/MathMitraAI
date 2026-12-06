import asyncio
from io import BytesIO
from types import SimpleNamespace

import httpx
import numpy as np
import pytest
from PIL import Image

from backend.app.ocr.providers import UniMuMERProvider, get_ocr_provider


def test_unimumer_provider_posts_png_and_returns_latex(monkeypatch) -> None:
    observed: dict[str, object] = {}
    monkeypatch.delenv("UNIMUMER_OCR_API_KEY", raising=False)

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


def test_unimumer_provider_sends_configured_api_key(monkeypatch) -> None:
    observed: dict[str, object] = {}

    def fake_post(url: str, **kwargs: object) -> SimpleNamespace:
        observed.update(kwargs)
        return SimpleNamespace(
            raise_for_status=lambda: None,
            json=lambda: {"latex": "x"},
        )

    monkeypatch.setenv("UNIMUMER_OCR_API_KEY", "demo-secret")
    monkeypatch.setattr("backend.app.ocr.providers.httpx.post", fake_post)

    UniMuMERProvider().recognize_line(np.zeros((8, 12, 3), dtype=np.uint8))

    assert observed["headers"] == {
        "Content-Type": "image/png",
        "Authorization": "Bearer demo-secret",
    }


def test_provider_factory_uses_unimumer() -> None:
    assert isinstance(get_ocr_provider(), UniMuMERProvider)


def test_unimumer_provider_rejects_unsupported_channel_layout() -> None:
    provider = UniMuMERProvider()

    with pytest.raises(ValueError, match="grayscale or BGR"):
        provider.recognize_line(np.zeros((8, 12, 4), dtype=np.uint8))


def test_ocr_service_auth_is_optional_for_local_use(monkeypatch) -> None:
    from backend.unimumer_service.app import require_api_key

    monkeypatch.delenv("UNIMUMER_OCR_API_KEY", raising=False)

    assert require_api_key(None) is None


def test_ocr_service_rejects_missing_or_invalid_api_key(monkeypatch) -> None:
    from fastapi import HTTPException

    from backend.unimumer_service.app import require_api_key

    monkeypatch.setenv("UNIMUMER_OCR_API_KEY", "expected-secret")

    with pytest.raises(HTTPException) as exc_info:
        require_api_key("Bearer wrong-secret")

    assert exc_info.value.status_code == 401


def test_ocr_service_requires_api_key_for_recognition(monkeypatch) -> None:
    import backend.unimumer_service.app as ocr_service

    monkeypatch.setenv("UNIMUMER_OCR_API_KEY", "expected-secret")
    monkeypatch.setattr(ocr_service, "_recognize_image", lambda image: "x + 1")
    image_buffer = BytesIO()
    Image.new("RGB", (4, 4), "white").save(image_buffer, format="PNG")

    async def post(headers: dict[str, str]) -> httpx.Response:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=ocr_service.app),
            base_url="http://test",
        ) as client:
            return await client.post(
                "/recognize",
                content=image_buffer.getvalue(),
                headers=headers,
            )

    unauthorized = asyncio.run(post({}))
    authorized = asyncio.run(post({"Authorization": "Bearer expected-secret"}))

    assert unauthorized.status_code == 401
    assert authorized.status_code == 200
    assert authorized.json() == {"latex": "x + 1"}
