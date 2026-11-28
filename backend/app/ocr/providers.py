import base64
import io
import json
import os
from abc import ABC, abstractmethod

import httpx
import numpy as np


class OCRProvider(ABC):
    @abstractmethod
    def recognize_line(self, image: np.ndarray) -> tuple[str, float | None]:
        raise NotImplementedError


class MathpixProvider(OCRProvider):
    def __init__(self, app_id: str, app_key: str) -> None:
        self.app_id = app_id
        self.app_key = app_key

    def recognize_line(self, image: np.ndarray) -> tuple[str, float | None]:
        import cv2

        encoded, buffer = cv2.imencode(".png", image)
        if not encoded:
            raise ValueError("Could not encode OCR line.")
        image_data = base64.b64encode(buffer.tobytes()).decode("ascii")
        response = httpx.post(
            "https://api.mathpix.com/v3/text",
            headers={
                "app_id": self.app_id,
                "app_key": self.app_key,
                "Content-Type": "application/json",
            },
            json={
                "src": f"data:image/png;base64,{image_data}",
                "formats": ["latex_styled"],
            },
            timeout=30.0,
        )
        response.raise_for_status()
        data = response.json()
        latex = str(data.get("latex_styled") or data.get("text") or "").strip()
        confidence_value = data.get("confidence")
        confidence = (
            float(confidence_value)
            if isinstance(confidence_value, (int, float))
            else None
        )
        if confidence is not None and not 0 <= confidence <= 1:
            confidence = None
        return latex, confidence


class Pix2TextProvider(OCRProvider):
    def __init__(self) -> None:
        from pix2text import Pix2Text

        self.engine = Pix2Text.from_config()

    def recognize_line(self, image: np.ndarray) -> tuple[str, float | None]:
        result = self.engine.recognize_formula(image)
        if isinstance(result, dict):
            latex = result.get("text") or result.get("latex") or ""
            confidence = result.get("confidence")
        else:
            latex = str(result)
            confidence = None
        confidence_number = (
            float(confidence)
            if isinstance(confidence, (int, float)) and 0 <= confidence <= 1
            else None
        )
        return str(latex).strip(), confidence_number


class OpenAIVisionProvider(OCRProvider):
    def __init__(self, api_key: str, model: str) -> None:
        self.api_key = api_key
        self.model = model

    def recognize_line(self, image: np.ndarray) -> tuple[str, float | None]:
        import cv2

        encoded, buffer = cv2.imencode(".png", image)
        if not encoded:
            raise ValueError("Could not encode OCR line.")
        image_data = base64.b64encode(buffer.tobytes()).decode("ascii")
        response = httpx.post(
            "https://api.openai.com/v1/chat/completions",
            headers={"Authorization": f"Bearer {self.api_key}"},
            json={
                "model": self.model,
                "temperature": 0,
                "messages": [
                    {
                        "role": "system",
                        "content": (
                            "Transcribe the mathematics in the image crop as one "
                            "LaTeX line. Return JSON with a single string field "
                            "'latex'. If unreadable return an empty string. Do "
                            "not solve or correct the student's work."
                        ),
                    },
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "image_url",
                                "image_url": {
                                    "url": f"data:image/png;base64,{image_data}"
                                },
                            }
                        ],
                    },
                ],
                "response_format": {"type": "json_object"},
            },
            timeout=45.0,
        )
        response.raise_for_status()
        content = response.json()["choices"][0]["message"]["content"]
        result = json.loads(content)
        return str(result.get("latex", "")).strip(), None


def get_ocr_provider() -> OCRProvider:
    mathpix_app_id = os.getenv("MATHPIX_APP_ID")
    mathpix_app_key = os.getenv("MATHPIX_APP_KEY")
    if mathpix_app_id and mathpix_app_key:
        return MathpixProvider(mathpix_app_id, mathpix_app_key)

    configured_provider = os.getenv("OCR_PROVIDER", "").lower()
    if configured_provider == "pix2text":
        return Pix2TextProvider()

    openai_key = os.getenv("OPENAI_API_KEY")
    if openai_key:
        return OpenAIVisionProvider(
            openai_key,
            os.getenv("OPENAI_VISION_MODEL", "gpt-4o-mini"),
        )
    raise RuntimeError(
        "Configure MATHPIX_APP_ID and MATHPIX_APP_KEY, "
        "OPENAI_API_KEY, or install Pix2Text and set OCR_PROVIDER=pix2text."
    )
