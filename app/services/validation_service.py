from dataclasses import dataclass

import numpy as np

from app.schemas.validation_schema import (
    HolderNameCheck,
    HolderNameStatus,
    ValidationResponse,
    ValidationStatus,
)
from app.services import (
    image_preprocessing_service,
    image_quality_service,
    ocr_service,
    qwen_service,
)
from app.services.description_service import expected_document
from app.services.document_classification_service import (
    TypeEvidence,
    classify_from_text,
    has_document_layout,
)
from app.services.file_service import DocumentPage, process_upload
from app.services.holder_name_service import NameCheckResult, check_holder_name
from app.services.ocr_service import OCRResult
from app.services.qwen_service import QwenResult


@dataclass
class PageAnalysis:
    page_number: int
    image: np.ndarray
    quality_sufficient: bool
    ocr: OCRResult | None
    text_evidence: TypeEvidence | None
    document_layout: bool


def _response(
    expected: str,
    status: ValidationStatus,
    detected: str | None,
    name_check: NameCheckResult,
    reason: str,
    checks: dict[str, str],
) -> ValidationResponse:
    match = True if status == ValidationStatus.MATCH else (
        False if status == ValidationStatus.MISMATCH else None
    )
    result = "YES" if match is True else ("NO" if match is False else "UNABLE_TO_VERIFY")
    return ValidationResponse(
        match=match,
        result=result,
        status=status,
        expected_document=expected,
        detected_document=detected,
        holder_name_check=HolderNameCheck(
            status=name_check.status,
            name_match=name_check.name_match,
            evidence=name_check.evidence,
        ),
        reason=reason,
        checks=checks,
    )


def _analyze_pages(pages: list[DocumentPage]) -> list[PageAnalysis]:
    analyses = []
    for page in pages:
        prepared = image_preprocessing_service.preprocess_image(page.image)
        quality = image_quality_service.analyze_quality(prepared)
        if not quality.sufficient:
            analyses.append(
                PageAnalysis(page.page_number, prepared, False, None, None, False)
            )
            continue
        ocr = ocr_service.extract_text(prepared)
        evidence = classify_from_text(ocr.lines) if ocr.available else None
        layout = (
            has_document_layout(ocr.lines, prepared.shape[1], prepared.shape[0])
            if ocr.available
            else False
        )
        analyses.append(
            PageAnalysis(page.page_number, prepared, True, ocr, evidence, layout)
        )
    return analyses


def _text_type(page: PageAnalysis) -> str | None:
    return page.text_evidence.detected if page.text_evidence else None


def _select_vlm_page(pages: list[PageAnalysis], expected: str) -> PageAnalysis:
    return max(
        pages,
        key=lambda page: (
            _text_type(page) == expected,
            page.document_layout,
            bool(page.ocr and page.ocr.available),
            len(page.ocr.lines) if page.ocr and page.ocr.available else 0,
        ),
    )


def _run_vlm_check(
    page: PageAnalysis,
    description: str,
    holder_name: str,
    checks: dict[str, str],
) -> QwenResult:
    result = qwen_service.analyze_with_qwen(page.image, description, holder_name)
    if not result.available:
        checks["vlm_analysis"] = (
            "NOT_CONFIGURED"
            if result.error and "disabled" in result.error.lower()
            else "UNAVAILABLE"
        )
        return result

    checks["vlm_analysis"] = "PASSED"
    if (
        result.quality_sufficient is False
        or result.printed_document is False
        or result.handwritten_paper is True
        or result.cropped is True
        or result.obstructed is True
        or result.structure_visible is False
    ):
        checks["vlm_analysis"] = "CONFLICT"
    elif (
        result.description_match is None
        or result.detected_category in {None, "OTHER", "UNKNOWN"}
    ):
        checks["vlm_analysis"] = "INSUFFICIENT"
    return result


def _name_check_for_pages(
    usable_pages: list[PageAnalysis],
    holder_name: str,
    vlm_hint: str | None,
) -> NameCheckResult:
    all_lines = []
    for page in usable_pages:
        if page.ocr and page.ocr.available:
            all_lines.extend(page.ocr.lines)
    return check_holder_name(holder_name, all_lines, vlm_hint)


def _unable(
    expected: str,
    detected: str | None,
    holder_name: str,
    usable: list[PageAnalysis],
    reason: str,
    checks: dict[str, str],
    vlm_hint: str | None = None,
) -> ValidationResponse:
    name_check = _name_check_for_pages(usable, holder_name, vlm_hint)
    return _response(
        expected, ValidationStatus.UNABLE_TO_VERIFY, detected, name_check, reason, checks
    )


def validate_document(
    description: str,
    holder_name: str,
    filename: str,
    content_type: str | None,
    data: bytes,
) -> ValidationResponse:
    expected = expected_document(description)
    pages = process_upload(filename, content_type, data)
    qwen_service.prepare_torch_runtime()
    checks = {
        "image_quality": "INSUFFICIENT",
        "ocr": "UNAVAILABLE",
        "document_detection": "NOT_CONFIGURED",
        "visual_analysis": "INSUFFICIENT",
        "vlm_analysis": "NOT_CONFIGURED",
    }

    analyses = _analyze_pages(pages)
    usable = [page for page in analyses if page.quality_sufficient]
    if not usable:
        return _unable(
            expected,
            None,
            holder_name,
            [],
            "Image quality is insufficient for reliable validation.",
            checks,
        )
    checks["image_quality"] = "PASSED"

    available_ocr = [page for page in usable if page.ocr and page.ocr.available]
    if available_ocr:
        checks["ocr"] = "PASSED"
    if any(page.document_layout for page in usable):
        checks["visual_analysis"] = "PASSED"

    selected = _select_vlm_page(usable, expected)
    vlm = _run_vlm_check(selected, description, holder_name, checks)
    detected = vlm.detected_category_label or vlm.detected_category
    if not vlm.available:
        checks["document_detection"] = checks["vlm_analysis"]
        return _unable(
            expected,
            None,
            holder_name,
            usable,
            "VLM analysis is unavailable; reliable document validation is not possible.",
            checks,
        )

    checks["document_detection"] = (
        "PASSED"
        if checks["vlm_analysis"] == "PASSED"
        else checks["vlm_analysis"]
    )
    if checks["vlm_analysis"] != "PASSED":
        return _unable(
            expected,
            detected,
            holder_name,
            usable,
            "VLM evidence is insufficient or conflicts with the supplied description.",
            checks,
            vlm.holder_name_hint,
        )

    if not detected or vlm.description_match is None:
        checks["vlm_analysis"] = "INSUFFICIENT"
        checks["document_detection"] = "INSUFFICIENT"
        return _unable(
            expected,
            detected,
            holder_name,
            usable,
            "VLM did not provide enough document-category evidence.",
            checks,
            vlm.holder_name_hint,
        )

    text_type = _text_type(selected)
    if text_type and text_type != detected:
        checks["vlm_analysis"] = "CONFLICT"
        checks["document_detection"] = "CONFLICT"
        return _unable(
            expected,
            detected,
            holder_name,
            usable,
            "OCR and VLM evidence disagree on the document category.",
            checks,
            vlm.holder_name_hint,
        )

    if detected != expected:
        if vlm.description_match is False:
            name_check = _name_check_for_pages(
                usable, holder_name, vlm.holder_name_hint
            )
            return _response(
                expected,
                ValidationStatus.MISMATCH,
                detected,
                name_check,
                "VLM identifies a different document category than the supplied description.",
                checks,
            )
        checks["vlm_analysis"] = "CONFLICT"
        checks["document_detection"] = "CONFLICT"
        return _unable(
            expected,
            detected,
            holder_name,
            usable,
            "VLM category and description-match evidence disagree.",
            checks,
            vlm.holder_name_hint,
        )
    if vlm.description_match is False:
        checks["vlm_analysis"] = "CONFLICT"
        checks["document_detection"] = "CONFLICT"
        return _unable(
            expected,
            detected,
            holder_name,
            usable,
            "VLM category and description-match evidence disagree.",
            checks,
            vlm.holder_name_hint,
        )

    name_check = _name_check_for_pages(usable, holder_name, vlm.holder_name_hint)
    if name_check.status == HolderNameStatus.MISMATCH:
        return _response(
            expected,
            ValidationStatus.MISMATCH,
            detected,
            name_check,
            "VLM and OCR evidence match the document category, but the holder name does not match.",
            checks,
        )
    if name_check.status == HolderNameStatus.MATCH:
        return _response(
            expected,
            ValidationStatus.MATCH,
            detected,
            name_check,
            "VLM and available OCR evidence are consistent with the supplied description and holder name. "
            "This does not verify government authenticity.",
            checks,
        )
    return _response(
        expected,
        ValidationStatus.UNABLE_TO_VERIFY,
        detected,
        name_check,
        "Document category is consistent, but the holder name could not be verified with sufficient confidence.",
        checks,
    )
