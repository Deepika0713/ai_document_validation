import re

from app.schemas.validation_schema import DocumentType


class UnsupportedDocumentDescription(ValueError):
    pass


_ALIASES = {
    DocumentType.AADHAAR: (r"\baadhaar\b", r"\baadhar\b", r"\buidai\b"),
    DocumentType.PAN: (r"\bpan\b", r"\bpermanent\s+account\s+number\b"),
    DocumentType.VOTER_ID: (
        r"\bvoter(?:'s)?\s*(?:id|identity)?\b",
        r"\belector(?:'s)?\s*(?:photo\s*)?identity\s*card\b",
        r"\bepic\b",
    ),
}


def expected_document(description: str) -> DocumentType:
    normalized = re.sub(r"[^a-z0-9]+", " ", description.lower())
    matches = [
        category
        for category, aliases in _ALIASES.items()
        if any(re.search(alias, normalized) for alias in aliases)
    ]
    if len(matches) != 1:
        raise UnsupportedDocumentDescription(
            "Description must identify exactly one supported document: Aadhaar, PAN, or Voter ID."
        )
    return matches[0]
