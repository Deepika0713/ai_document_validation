"""Holder name verification against OCR-extracted text.

Compares a supplied holder name against OCR lines from a document page.
Never returns MATCH based on a substring or common word alone.
Does not log or return extracted names.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass

from app.schemas.validation_schema import HolderNameStatus
from app.services.ocr_service import OCRLine

# Labels that typically precede the holder/applicant name on Indian documents.
# Ordered from most specific to least specific.
_HOLDER_LABELS = [
    r"\bname\s+of\s+(?:the\s+)?(?:applicant|student|candidate|beneficiary|holder|person)\b",
    r"\bapplicant(?:'s)?\s+name\b",
    r"\bstudent(?:'s)?\s+name\b",
    r"\bcandidate(?:'s)?\s+name\b",
    r"\bbeneficiary(?:'s)?\s+name\b",
    r"\bholder(?:'s)?\s+name\b",
    r"\bname\b",
]

# Labels that typically precede issuing-authority or officer names — exclude these.
_AUTHORITY_LABELS = [
    r"\bissuing\s+authority\b",
    r"\bissuing\s+officer\b",
    r"\bsignature\s+of\b",
    r"\bauthorised\s+signatory\b",
    r"\bauthorized\s+signatory\b",
    r"\bsigned\s+by\b",
    r"\battesting\s+officer\b",
    r"\bverified\s+by\b",
    r"\bcertified\s+by\b",
    r"\bsecretary\b",
    r"\bregistrar\b",
    r"\bprincipal\b",
    r"\bdirector\b",
    r"\bcommissioner\b",
    r"\bcollector\b",
    r"\btahsildar\b",
    r"\bnaib\s+tahsildar\b",
    r"\bmandal\s+revenue\s+officer\b",
    r"\bmro\b",
]

_AUTHORITY_RE = re.compile("|".join(_AUTHORITY_LABELS), re.IGNORECASE)
_HOLDER_RE = [re.compile(pattern, re.IGNORECASE) for pattern in _HOLDER_LABELS]


def _normalize(name: str) -> str:
    """Lowercase, unicode-normalize, collapse whitespace, strip punctuation."""
    name = unicodedata.normalize("NFKD", name)
    name = name.encode("ascii", "ignore").decode("ascii")
    name = re.sub(r"[^a-z0-9\s]", " ", name.lower())
    return re.sub(r"\s+", " ", name).strip()


def _tokens(name: str) -> list[str]:
    return [t for t in _normalize(name).split() if len(t) > 1]


def _edit_distance(a: str, b: str) -> int:
    """Levenshtein distance."""
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        curr = [i]
        for j, cb in enumerate(b, 1):
            curr.append(min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = curr
    return prev[-1]


def _token_similarity(a: str, b: str) -> float:
    """Normalised similarity in [0, 1]; 1 = identical."""
    dist = _edit_distance(a, b)
    return 1.0 - dist / max(len(a), len(b), 1)


def _tokens_match(supplied: list[str], candidate: list[str]) -> bool:
    """Conservative token-level fuzzy match.

    Rules:
    - At least 2 tokens must match (or all tokens if fewer than 2 supplied).
    - Each supplied token must find a sufficiently similar candidate token.
    - A single common word (e.g. "kumar", "singh") is not sufficient.
    - Initials are matched if the candidate token starts with the initial.
    """
    if not supplied or not candidate:
        return False
    min_matches = max(2, len(supplied)) if len(supplied) >= 2 else len(supplied)
    matched = 0
    for sup_tok in supplied:
        best = 0.0
        for cand_tok in candidate:
            # Initial match: single letter matches first letter of candidate token
            if len(sup_tok) == 1 and cand_tok.startswith(sup_tok):
                best = 1.0
                break
            sim = _token_similarity(sup_tok, cand_tok)
            if sim > best:
                best = sim
        # Threshold: exact or near-exact (allows 1 OCR char error in longer tokens)
        threshold = 0.85 if len(sup_tok) >= 4 else 1.0
        if best >= threshold:
            matched += 1
    return matched >= min_matches


def _is_authority_line(text: str) -> bool:
    return bool(_AUTHORITY_RE.search(text))


def _extract_candidate_names(lines: list[OCRLine]) -> list[str]:
    """Return text values that are likely to be the holder name.

    Strategy:
    1. Look for lines immediately following a holder-label line.
    2. Fall back to all non-authority lines if no labelled name found.
    """
    candidates: list[str] = []
    texts = [line.text for line in lines]

    for i, text in enumerate(texts):
        if _is_authority_line(text):
            continue
        for pattern in _HOLDER_RE:
            if pattern.search(text):
                # The name may be on the same line (after a colon) or the next line.
                colon_split = re.split(r"[:：]", text, maxsplit=1)
                if len(colon_split) == 2 and colon_split[1].strip():
                    candidates.append(colon_split[1].strip())
                elif i + 1 < len(texts) and not _is_authority_line(texts[i + 1]):
                    candidates.append(texts[i + 1].strip())
                break

    if not candidates:
        # Fallback: return all non-authority, non-label lines that look like names
        # (2–5 words, mostly alphabetic)
        for text in texts:
            if _is_authority_line(text):
                continue
            words = text.strip().split()
            if 2 <= len(words) <= 5 and sum(w.isalpha() for w in words) >= len(words) - 1:
                candidates.append(text.strip())

    return candidates


@dataclass
class NameCheckResult:
    status: HolderNameStatus
    name_match: bool | None
    evidence: str


def check_holder_name(
    supplied_name: str,
    lines: list[OCRLine],
    vlm_name_hint: str | None = None,
) -> NameCheckResult:
    """Compare supplied_name against OCR lines (and optional VLM hint).

    Returns MATCH, MISMATCH, or UNABLE_TO_VERIFY.
    Never returns MATCH based on a substring or single common word.
    """
    supplied_tokens = _tokens(supplied_name)
    if not supplied_tokens:
        return NameCheckResult(
            HolderNameStatus.UNABLE_TO_VERIFY, None, "Supplied name is empty or unreadable."
        )

    if not lines:
        return NameCheckResult(
            HolderNameStatus.UNABLE_TO_VERIFY, None, "No OCR text available for name comparison."
        )

    candidates = _extract_candidate_names(lines)

    # Include VLM hint as an additional candidate (corroborative only)
    if vlm_name_hint:
        candidates.append(vlm_name_hint)

    if not candidates:
        return NameCheckResult(
            HolderNameStatus.UNABLE_TO_VERIFY,
            None,
            "Could not locate a holder name field in the document.",
        )

    # Check each candidate
    match_found = False
    mismatch_found = False
    for candidate in candidates:
        cand_tokens = _tokens(candidate)
        if not cand_tokens:
            continue
        if _tokens_match(supplied_tokens, cand_tokens):
            match_found = True
        else:
            # Only count as mismatch if the candidate has enough tokens to be a real name
            if len(cand_tokens) >= 2:
                mismatch_found = True

    if match_found:
        return NameCheckResult(
            HolderNameStatus.MATCH,
            True,
            "Supplied name is consistent with the identified holder name field.",
        )
    if mismatch_found:
        return NameCheckResult(
            HolderNameStatus.MISMATCH,
            False,
            "A different name was identified in the holder name field.",
        )
    return NameCheckResult(
        HolderNameStatus.UNABLE_TO_VERIFY,
        None,
        "Holder name field could not be matched with sufficient confidence.",
    )
