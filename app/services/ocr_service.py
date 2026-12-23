from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from app.config import settings

_last_error: str | None = None


@dataclass
class OCRLine:
    text: str
    confidence: float
    box: list[list[float]]


@dataclass
class OCRResult:
    available: bool
    lines: list[OCRLine]
    error: str | None = None


@lru_cache(maxsize=1)
def _create_engine():
    from paddleocr import PaddleOCR

    try:
        return PaddleOCR(use_angle_cls=True, lang="en", show_log=False)
    except TypeError:
        return PaddleOCR(lang="en")


def extract_text(image: np.ndarray) -> OCRResult:
    global _last_error
    try:
        engine = _create_engine()
        try:
            raw = engine.ocr(image, cls=True)
        except TypeError:
            raw = engine.ocr(image)
        lines = []
        for page in raw or []:
            for item in page or []:
                if not item or len(item) < 2:
                    continue
                box, recognition = item[0], item[1]
                if not recognition or len(recognition) < 2:
                    continue
                text, confidence = str(recognition[0]), float(recognition[1])
                if confidence >= settings.ocr_confidence_threshold and text.strip():
                    lines.append(
                        OCRLine(
                            text=text,
                            confidence=confidence,
                            box=[[float(point[0]), float(point[1])] for point in box],
                        )
                    )
        _last_error = None
        return OCRResult(available=True, lines=lines)
    except (ImportError, ModuleNotFoundError):
        _last_error = "PaddleOCR is not installed."
        return OCRResult(available=False, lines=[], error="PaddleOCR is not installed.")
    except Exception:
        _last_error = "OCR initialization or inference failed."
        return OCRResult(available=False, lines=[], error="OCR inference failed.")


def get_last_error() -> str | None:
    return _last_error
