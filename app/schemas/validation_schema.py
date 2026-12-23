from enum import Enum
from typing import Optional

from pydantic import BaseModel


class DocumentType(str, Enum):
    AADHAAR = "AADHAAR"
    PAN = "PAN"
    VOTER_ID = "VOTER_ID"


class ValidationStatus(str, Enum):
    MATCH = "MATCH"
    MISMATCH = "MISMATCH"
    UNABLE_TO_VERIFY = "UNABLE_TO_VERIFY"


class ValidationResponse(BaseModel):
    match: Optional[bool]
    result: str
    status: ValidationStatus
    expected_document: DocumentType
    detected_document: Optional[DocumentType]
    reason: str
    checks: dict[str, str]


class OCRLine(BaseModel):
    text: str
    confidence: float
    box: list[list[float]]
