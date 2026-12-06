import os
from abc import ABC, abstractmethod

import cv2
import httpx
import numpy as np


class OCRProvider(ABC):
    @abstractmethod
    def recognize_line(self, image: np.ndarray) -> tuple[str, float | None]:
        raise NotImplementedError


class UniMuMERProvider(OCRProvider):
    def __init__(self, service_url: str | None = None) -> None:
        self.service_url = service_url or os.getenv(
            "UNIMUMER_OCR_URL",
            "http://127.0.0.1:8002/recognize",
        )

    def recognize_line(self, image: np.ndarray) -> tuple[str, float | None]:
        if image.ndim not in (2, 3) or (image.ndim == 3 and image.shape[2] != 3):
            raise ValueError("Uni-MuMER 3B expects a grayscale or BGR image.")

        encoded, buffer = cv2.imencode(".png", image)
        if not encoded:
            raise ValueError("Could not encode Uni-MuMER OCR line.")

        headers = {"Content-Type": "image/png"}
        api_key = os.getenv("UNIMUMER_OCR_API_KEY", "").strip()
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"

        response = httpx.post(
            self.service_url,
            content=buffer.tobytes(),
            headers=headers,
            timeout=httpx.Timeout(180.0, connect=10.0),
        )
        response.raise_for_status()
        result = response.json()
        latex = result.get("latex") if isinstance(result, dict) else None
        if not isinstance(latex, str):
            raise ValueError("Uni-MuMER 3B service returned an invalid response.")
        return latex.strip(), None


def get_ocr_provider() -> OCRProvider:
    return UniMuMERProvider()
