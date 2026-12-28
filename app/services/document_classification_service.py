import re
from dataclasses import dataclass

import cv2
import numpy as np

from app.services.ocr_service import OCRLine


# OCR indicator groups for YOLO-supported identity card types.
# For general certificates, OCR classification is not attempted here;
# VLM and description matching handle those.
_INDICATORS = {
    "AADHAAR": (
        (r"\baadhaar\b|\baadhar\b",),
        (r"\buidai\b|unique identification authority",),
        (r"\bgovernment of india\b|govt\.?\s+of\s+india",),
    ),
    "PAN": (
        (r"\bpermanent account number\b|\bpan card\b",),
        (r"\bincome tax department\b|income tax",),
        (r"\bgovt\.?\s+of\s+india\b|government of india",),
    ),
    "VOTER_ID": (
        (r"election commission of india|\beci\b",),
        (r"elector(?:'s)? photo identity card|voter identity card",),
        (r"\bepic\b|\bvoter id\b",),
    ),
}


@dataclass
class TypeEvidence:
    detected: str | None
    scores: dict[str, int]
    matched_indicators: dict[str, int]
    confident: bool


def classify_from_text(lines: list[OCRLine]) -> TypeEvidence:
    text = " ".join(line.text.lower() for line in lines)
    scores: dict[str, int] = {}
    indicators: dict[str, int] = {}
    for category, groups in _INDICATORS.items():
        count = sum(
            1 for patterns in groups if any(re.search(pattern, text) for pattern in patterns)
        )
        indicators[category] = count
        scores[category] = count
    ranked = sorted(scores.items(), key=lambda item: item[1], reverse=True)
    detected = ranked[0][0] if ranked and ranked[0][1] >= 2 else None
    confident = bool(
        detected
        and (len(ranked) < 2 or ranked[0][1] > ranked[1][1])
        and indicators[detected] >= 2
    )
    return TypeEvidence(detected if confident else None, scores, indicators, confident)


def has_document_layout(lines: list[OCRLine], width: int, height: int) -> bool:
    if len(lines) < 3:
        return False
    centers = []
    for line in lines:
        if line.box:
            centers.append(
                (
                    sum(point[0] for point in line.box) / len(line.box) / max(width, 1),
                    sum(point[1] for point in line.box) / len(line.box) / max(height, 1),
                )
            )
    if len(centers) < 3:
        return False
    distinct_rows = []
    for _, y in sorted(centers, key=lambda point: point[1]):
        if not distinct_rows or abs(y - distinct_rows[-1]) > 0.025:
            distinct_rows.append(y)
    return len(distinct_rows) >= 3


def looks_like_sparse_plain_paper(lines: list[OCRLine], image: np.ndarray) -> bool:
    height, width = image.shape[:2]
    if len(lines) > 2 or height < width * 1.15:
        return False
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    return float(np.count_nonzero(gray >= 235)) / gray.size >= 0.8
