import re


class UnsupportedDocumentDescription(ValueError):
    pass


# Each entry: (canonical_category, tuple_of_regex_patterns)
# Patterns are matched against a lowercased, punctuation-normalised description.
_CATEGORIES: list[tuple[str, tuple[str, ...]]] = [
    ("AADHAAR", (r"\baadhaar\b", r"\baadhar\b", r"\buidai\b")),
    ("PAN", (r"\bpan\s+card\b", r"\bpermanent\s+account\s+number\b")),
    (
        "VOTER_ID",
        (
            r"\bvoter(?:'s)?\s*(?:id|identity)?\b",
            r"\belector(?:'s)?\s*(?:photo\s*)?identity\s*card\b",
            r"\bepic\b",
        ),
    ),
    (
        "DRIVING_LICENCE",
        (r"\bdriving\s+licen[cs]e\b", r"\bdriver(?:'s)?\s+licen[cs]e\b", r"\bdl\b"),
    ),
    ("PASSPORT", (r"\bpassport\b",)),
    ("INCOME_CERTIFICATE", (r"\bincome\s+certificate\b",)),
    ("CASTE_CERTIFICATE", (r"\bcaste\s+certificate\b",)),
    ("RESIDENCE_CERTIFICATE", (r"\bresidence\s+certificate\b",)),
    ("DOMICILE_CERTIFICATE", (r"\bdomicile\s+certificate\b",)),
    ("BIRTH_CERTIFICATE", (r"\bbirth\s+certificate\b",)),
    ("DEATH_CERTIFICATE", (r"\bdeath\s+certificate\b",)),
    ("COMMUNITY_CERTIFICATE", (r"\bcommunity\s+certificate\b",)),
    ("DISABILITY_CERTIFICATE", (r"\bdisability\s+certificate\b",)),
    (
        "EDUCATIONAL_CERTIFICATE",
        (
            r"\beducational\s+certificate\b",
            r"\bmark\s*sheet\b",
            r"\bdegree\s+certificate\b",
            r"\bdiploma\s+certificate\b",
        ),
    ),
    (
        "GOVERNMENT_CERTIFICATE",
        (r"\bgovernment[\s\-]issued\s+certificate\b", r"\bgovt\.?\s+certificate\b"),
    ),
]

# Canonical categories that the YOLO classifier can directly corroborate
YOLO_SUPPORTED: frozenset[str] = frozenset({"AADHAAR", "PAN", "VOTER_ID"})


def expected_document(description: str) -> str:
    """Return the canonical category string for the description.

    Raises UnsupportedDocumentDescription if zero or more than one category matches.
    """
    normalized = re.sub(r"[^a-z0-9]+", " ", description.lower())
    matches = [
        category
        for category, patterns in _CATEGORIES
        if any(re.search(pattern, normalized) for pattern in patterns)
    ]
    if len(matches) != 1:
        raise UnsupportedDocumentDescription(
            "Description must identify exactly one supported document type. "
            "Supported types include Aadhaar, PAN, Voter ID, Driving Licence, Passport, "
            "and various government-issued certificates."
        )
    return matches[0]


def is_yolo_supported(category: str) -> bool:
    return category in YOLO_SUPPORTED
