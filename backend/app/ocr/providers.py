import os
from abc import ABC, abstractmethod

import cv2
import httpx
import numpy as np


class OCRProvider(ABC):
    @abstractmethod
    def recognize_line(self, image: np.ndarray) -> tuple[str, float | None]:
        raise NotImplementedError


class UniMERNetProvider(OCRProvider):
    def __init__(self, service_url: str | None = None) -> None:
        self.service_url = service_url or os.getenv(
            "UNIMERNET_OCR_URL",
            "http://127.0.0.1:8001/recognize",
        )

    def recognize_line(self, image: np.ndarray) -> tuple[str, float | None]:
        if image.ndim not in (2, 3) or (image.ndim == 3 and image.shape[2] != 3):
            raise ValueError("UniMERNet expects a grayscale or BGR image.")

        encoded, buffer = cv2.imencode(".png", image)
        if not encoded:
            raise ValueError("Could not encode OCR line.")

        response = httpx.post(
            self.service_url,
            content=buffer.tobytes(),
            headers={"Content-Type": "image/png"},
            timeout=httpx.Timeout(120.0, connect=5.0),
        )
        response.raise_for_status()
        result = response.json()
        latex = result.get("latex") if isinstance(result, dict) else None
        if not isinstance(latex, str):
            raise ValueError("UniMERNet service returned an invalid response.")
        return latex.strip(), None


def get_ocr_provider() -> OCRProvider:
    return UniMERNetProvider()
