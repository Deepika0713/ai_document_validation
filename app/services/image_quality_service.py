from dataclasses import dataclass

import cv2
import numpy as np

from app.config import settings


@dataclass
class QualityResult:
    sufficient: bool
    blur_variance: float
    width: int
    height: int
    brightness: float
    contrast: float
    issues: list[str]


def analyze_quality(image: np.ndarray) -> QualityResult:
    height, width = image.shape[:2]
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    blur_variance = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    brightness = float(np.mean(gray))
    contrast = float(np.std(gray))
    issues = []
    if min(width, height) < 180 or width * height < 40_000:
        issues.append("low_resolution")
    if blur_variance < settings.blur_threshold:
        issues.append("blur")
    if brightness < 25 or (brightness > 250 and blur_variance < settings.blur_threshold):
        issues.append("extreme_brightness")
    if contrast < 10 and blur_variance < settings.blur_threshold * 2:
        issues.append("low_contrast")
    return QualityResult(
        sufficient=not issues,
        blur_variance=blur_variance,
        width=width,
        height=height,
        brightness=brightness,
        contrast=contrast,
        issues=issues,
    )
