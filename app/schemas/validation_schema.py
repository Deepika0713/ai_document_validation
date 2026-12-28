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


class HolderNameStatus(str, Enum):
    MATCH = "MATCH"
    MISMATCH = "MISMATCH"
    UNABLE_TO_VERIFY = "UNABLE_TO_VERIFY"


class HolderNameCheck(BaseModel):
    status: HolderNameStatus
    name_match: Optional[bool]
    evidence: str


class ValidationResponse(BaseModel):
    match: Optional[bool]
    result: str
    status: ValidationStatus
    expected_document: str
    detected_document: Optional[str]
    holder_name_check: HolderNameCheck
    reason: str
    checks: dict[str, str]


class OCRLine(BaseModel):
    text: str
    confidence: float
    box: list[list[float]]
