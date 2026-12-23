from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

from app.config import settings
from app.schemas.validation_schema import DocumentType

_last_error: str | None = None


@dataclass
class ClassifierResult:
    available: bool
    label: str | None = None
    document_type: DocumentType | None = None
    confidence: float | None = None
    confident: bool = False
    error: str | None = None


@lru_cache(maxsize=1)
def _load_model(model_path: str):
    from ultralytics import YOLO

    model = YOLO(model_path)
    if getattr(model, "task", None) != "classify":
        raise ValueError("Configured YOLO weights are not an image classifier.")
    return model


def _class_names(model) -> dict[int, str]:
    names = model.names
    if isinstance(names, list):
        return {index: str(name).strip().lower() for index, name in enumerate(names)}
    return {int(index): str(name).strip().lower() for index, name in names.items()}


def _pad_to_square(image: np.ndarray) -> np.ndarray:
    height, width = image.shape[:2]
    if height == width:
        return image
    side = max(height, width)
    vertical = side - height
    horizontal = side - width
    color = tuple(
        int(value)
        for value in np.median(
            np.array(
                [image[0, 0], image[0, -1], image[-1, 0], image[-1, -1]],
                dtype=np.uint8,
            ),
            axis=0,
        )
    )
    return cv2.copyMakeBorder(
        image,
        vertical // 2,
        vertical - vertical // 2,
        horizontal // 2,
        horizontal - horizontal // 2,
        cv2.BORDER_CONSTANT,
        value=color,
    )


def classify_document_image(image: np.ndarray) -> ClassifierResult:
    global _last_error
    path = Path(settings.yolo_model_path)
    if not path.is_file():
        _last_error = "Configured YOLO weights are unavailable."
        return ClassifierResult(available=False, error="Configured YOLO weights are unavailable.")
    try:
        model = _load_model(str(path))
        if getattr(model, "task", None) != "classify":
            return ClassifierResult(
                available=False, error="Configured YOLO weights are not an image classifier."
            )
        names = _class_names(model)
        required = {"aadhaar", "other", "pan", "voter"}
        if not required.issubset(set(names.values())):
            return ClassifierResult(
                available=False,
                error="YOLO class labels do not match the configured document categories.",
            )
        prediction = model.predict(source=_pad_to_square(image), imgsz=224, verbose=False)[0]
        probabilities = getattr(prediction, "probs", None)
        if probabilities is None:
            return ClassifierResult(
                available=False, error="YOLO weights returned no classification probabilities."
            )
        index = int(probabilities.top1)
        confidence = float(probabilities.top1conf.item())
        label = names.get(index)
        if label is None:
            _last_error = "YOLO returned an unknown class index."
            return ClassifierResult(
                available=False, error="YOLO returned an unknown class index."
            )
        document_type = {
            "aadhaar": DocumentType.AADHAAR,
            "pan": DocumentType.PAN,
            "voter": DocumentType.VOTER_ID,
        }.get(label)
        _last_error = None
        return ClassifierResult(
            available=True,
            label=label,
            document_type=document_type,
            confidence=confidence,
            confident=confidence >= settings.classifier_confidence_threshold,
        )
    except (ImportError, ModuleNotFoundError):
        _last_error = "Ultralytics or PyTorch is not installed."
        return ClassifierResult(available=False, error="Ultralytics or PyTorch is not installed.")
    except ValueError as exc:
        _last_error = str(exc)
        return ClassifierResult(available=False, error=str(exc))
    except Exception:
        _last_error = "YOLO classification inference failed."
        return ClassifierResult(available=False, error="YOLO classification inference failed.")


def get_last_error() -> str | None:
    return _last_error
