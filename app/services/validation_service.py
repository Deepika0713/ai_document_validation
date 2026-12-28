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
    visual_classifier_service,
)
from app.services.description_service import expected_document, is_yolo_supported
from app.services.document_classification_service import (
    TypeEvidence,
    classify_from_text,
    has_document_layout,
    looks_like_sparse_plain_paper,
)
from app.services.file_service import DocumentPage, process_upload
from app.services.holder_name_service import NameCheckResult, check_holder_name
from app.services.ocr_service import OCRResult
from app.services.visual_classifier_service import ClassifierResult


@dataclass
class PageAnalysis:
    page_number: int
    image: np.ndarray
    quality_sufficient: bool
    ocr: OCRResult | None
    classifier: ClassifierResult | None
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
                PageAnalysis(page.page_number, prepared, False, None, None, None, False)
            )
            continue
        ocr = ocr_service.extract_text(prepared)
        classifier = visual_classifier_service.classify_document_image(prepared)
        evidence = classify_from_text(ocr.lines) if ocr.available else None
        layout = (
            has_document_layout(ocr.lines, prepared.shape[1], prepared.shape[0])
            if ocr.available
            else False
        )
        analyses.append(
            PageAnalysis(page.page_number, prepared, True, ocr, classifier, evidence, layout)
        )
    return analyses


def _text_type(page: PageAnalysis) -> str | None:
    return page.text_evidence.detected if page.text_evidence else None


def _classifier_is_confident(page: PageAnalysis) -> bool:
    return bool(page.classifier and page.classifier.available and page.classifier.confident)


def _classifier_type(page: PageAnalysis) -> str | None:
    return page.classifier.document_type if _classifier_is_confident(page) else None


def _has_conflicting_evidence(page: PageAnalysis) -> bool:
    text_type = _text_type(page)
    if text_type is None or not _classifier_is_confident(page):
        return False
    return _classifier_type(page) != text_type


def _run_qwen_check(
    page: PageAnalysis,
    description: str,
    expected: str,
    detected: str | None,
    holder_name: str,
    checks: dict[str, str],
) -> tuple[bool, str | None]:
    """Run Qwen on the selected page.

    Returns (conflicts: bool, holder_name_hint: str | None).
    """
    result = qwen_service.analyze_with_qwen(page.image, description, holder_name)
    checks["vlm_analysis"] = (
        "PASSED"
        if result.available
        else (
            "UNAVAILABLE"
            if result.error and "disabled" not in result.error.lower()
            else "NOT_CONFIGURED"
        )
    )
    if not result.available:
        return False, None
    if (
        result.quality_sufficient is False
        or result.printed_identity_card is False
        or result.handwritten_paper is True
        or result.cropped is True
        or result.obstructed is True
        or result.detected_category in {"OTHER", "UNKNOWN"}
    ):
        checks["vlm_analysis"] = "CONFLICT"
        return True, None
    if result.structure_visible is False:
        checks["visual_analysis"] = "CONFLICT"
        return True, None
    if result.description_match is None or result.detected_category is None:
        checks["vlm_analysis"] = "INSUFFICIENT"
        return True, None
    # For general categories, compare detected_category_label against expected
    vlm_detected = result.detected_category_label or result.detected_category
    if vlm_detected is not None and detected is not None and vlm_detected != detected:
        checks["vlm_analysis"] = "CONFLICT"
        return True, None
    if result.description_match is False and detected == expected:
        checks["vlm_analysis"] = "CONFLICT"
        return True, None
    if result.description_match is True and detected != expected:
        checks["vlm_analysis"] = "CONFLICT"
        return True, None
    return False, result.holder_name_hint


def _name_check_for_pages(
    usable_pages: list[PageAnalysis],
    holder_name: str,
    vlm_hint: str | None,
) -> NameCheckResult:
    """Aggregate OCR lines from usable pages and check the holder name."""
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
) -> ValidationResponse:
    name_check = _name_check_for_pages(usable, holder_name, None)
    return _response(expected, ValidationStatus.UNABLE_TO_VERIFY, detected, name_check, reason, checks)


def validate_document(
    description: str,
    holder_name: str,
    filename: str,
    content_type: str | None,
    data: bytes,
) -> ValidationResponse:
    expected = expected_document(description)
    yolo_applicable = is_yolo_supported(expected)
    pages = process_upload(filename, content_type, data)
    checks = {
        "image_quality": "INSUFFICIENT",
        "ocr": "UNAVAILABLE",
        "document_detection": "NOT_CONFIGURED",
        "classifier_analysis": "UNAVAILABLE",
        "visual_analysis": "INSUFFICIENT",
        "vlm_analysis": "NOT_CONFIGURED",
    }
    if not yolo_applicable:
        checks["document_detection"] = "NOT_APPLICABLE_CLASSIFIER"
        checks["classifier_analysis"] = "NOT_APPLICABLE_CLASSIFIER"

    analyses = _analyze_pages(pages)
    usable = [page for page in analyses if page.quality_sufficient]
    if not usable:
        return _unable(
            expected, None, holder_name, [],
            "Image quality is insufficient for reliable validation.",
            checks,
        )
    checks["image_quality"] = "PASSED"

    available_ocr = [page for page in usable if page.ocr and page.ocr.available]
    available_classifiers = [
        page for page in usable if page.classifier and page.classifier.available
    ]
    confident_classifiers = [
        page for page in available_classifiers if _classifier_is_confident(page)
    ]
    if available_ocr:
        checks["ocr"] = "PASSED"
    if yolo_applicable:
        if available_classifiers:
            checks["document_detection"] = "NOT_APPLICABLE_CLASSIFIER"
            checks["classifier_analysis"] = (
                "PASSED" if confident_classifiers else "INSUFFICIENT"
            )
    if any(
        page.document_layout or _classifier_is_confident(page)
        for page in usable
    ):
        checks["visual_analysis"] = "PASSED"

    # --- General certificate path (no YOLO support) ---
    if not yolo_applicable:
        if not available_ocr:
            return _unable(
                expected, None, holder_name, usable,
                "OCR is unavailable; reliable document text evidence cannot be checked.",
                checks,
            )
        # For general certificates, rely on VLM + OCR layout
        # Pick the best-quality page for VLM
        layout_pages = [p for p in available_ocr if p.document_layout]
        selected = layout_pages[0] if layout_pages else available_ocr[0]
        vlm_conflict, vlm_hint = _run_qwen_check(
            selected, description, expected, expected, holder_name, checks
        )
        name_check = _name_check_for_pages(usable, holder_name, vlm_hint)
        if vlm_conflict:
            return _response(
                expected,
                ValidationStatus.UNABLE_TO_VERIFY,
                None,
                name_check,
                "VLM evidence conflicts with the supplied description; reliable validation is not possible.",
                checks,
            )
        if not qwen_service.settings.qwen_enabled:
            # VLM disabled: can only verify if OCR layout is present
            if not layout_pages:
                return _response(
                    expected,
                    ValidationStatus.UNABLE_TO_VERIFY,
                    None,
                    name_check,
                    "VLM is not configured and OCR layout evidence is insufficient for this document type.",
                    checks,
                )
            # OCR layout present but no VLM — report UNABLE_TO_VERIFY for non-YOLO types
            return _response(
                expected,
                ValidationStatus.UNABLE_TO_VERIFY,
                None,
                name_check,
                "VLM is required to validate this document type but is not configured.",
                checks,
            )
        # VLM available and no conflict
        if name_check.status == HolderNameStatus.MISMATCH:
            return _response(
                expected,
                ValidationStatus.MISMATCH,
                expected,
                name_check,
                "Document category is consistent with the description, but the holder name does not match.",
                checks,
            )
        if name_check.status == HolderNameStatus.MATCH:
            return _response(
                expected,
                ValidationStatus.MATCH,
                expected,
                name_check,
                "VLM and OCR evidence are consistent with the supplied description and holder name. "
                "This does not verify government authenticity.",
                checks,
            )
        return _response(
            expected,
            ValidationStatus.UNABLE_TO_VERIFY,
            expected,
            name_check,
            "Document category is consistent, but the holder name could not be verified with sufficient confidence.",
            checks,
        )

    # --- YOLO-supported identity card path ---
    if not available_ocr:
        best_page = max(
            confident_classifiers,
            key=lambda page: page.classifier.confidence or 0,
            default=None,
        )
        return _unable(
            expected,
            _classifier_type(best_page) if best_page else None,
            holder_name,
            usable,
            "OCR is unavailable, so reliable document text evidence cannot be checked.",
            checks,
        )

    conflicts = [page for page in usable if _has_conflicting_evidence(page)]
    if conflicts:
        checks["classifier_analysis"] = "CONFLICT"
        return _unable(
            expected,
            _text_type(conflicts[0]),
            holder_name,
            usable,
            "OCR and the visual classifier disagree on a page; reliable validation is not possible.",
            checks,
        )

    matching_pages = [
        page
        for page in available_ocr
        if _text_type(page) == expected
        and page.document_layout
        and _classifier_type(page) == expected
    ]
    if matching_pages:
        selected = max(
            matching_pages,
            key=lambda page: page.classifier.confidence or 0,
        )
        vlm_conflict, vlm_hint = _run_qwen_check(
            selected, description, expected, expected, holder_name, checks
        )
        if vlm_conflict:
            return _unable(
                expected,
                expected,
                holder_name,
                usable,
                "OCR, classifier, and vision-language evidence conflict; reliable validation is not possible.",
                checks,
            )
        name_check = _name_check_for_pages(usable, holder_name, vlm_hint)
        if name_check.status == HolderNameStatus.MISMATCH:
            return _response(
                expected,
                ValidationStatus.MISMATCH,
                expected,
                name_check,
                "Document category matches, but the holder name does not match.",
                checks,
            )
        if name_check.status == HolderNameStatus.MATCH:
            return _response(
                expected,
                ValidationStatus.MATCH,
                expected,
                name_check,
                "OCR indicators, visible layout, and the trained visual classifier agree with the "
                "supplied description and holder name. This does not verify government authenticity.",
                checks,
            )
        return _response(
            expected,
            ValidationStatus.UNABLE_TO_VERIFY,
            expected,
            name_check,
            "Document category matches, but the holder name could not be verified with sufficient confidence.",
            checks,
        )

    mismatch_pages: list[tuple[PageAnalysis, str]] = []
    other_pages: list[PageAnalysis] = []
    for page in available_ocr:
        text_type = _text_type(page)
        classifier_type = _classifier_type(page)
        if text_type is not None and text_type != expected:
            mismatch_pages.append((page, text_type))
        elif classifier_type is not None and classifier_type != expected:
            mismatch_pages.append((page, classifier_type))
        elif (
            page.classifier
            and page.classifier.confident
            and page.classifier.label == "other"
            and text_type is None
        ):
            other_pages.append(page)

    mismatch_types = {document_type for _, document_type in mismatch_pages}
    if len(mismatch_types) == 1:
        selected, detected = max(
            mismatch_pages,
            key=lambda item: item[0].classifier.confidence
            if _classifier_is_confident(item[0]) and item[0].classifier.confidence
            else 0,
        )
        vlm_conflict, vlm_hint = _run_qwen_check(
            selected, description, expected, detected, holder_name, checks
        )
        name_check = _name_check_for_pages(usable, holder_name, vlm_hint)
        if vlm_conflict:
            return _unable(
                expected,
                detected,
                holder_name,
                usable,
                "OCR or classifier evidence conflicts with the vision-language analysis.",
                checks,
            )
        return _response(
            expected,
            ValidationStatus.MISMATCH,
            detected,
            name_check,
            "Reliable page-level evidence identifies a different supported document type.",
            checks,
        )
    if len(mismatch_types) > 1 or (mismatch_types and other_pages):
        return _unable(
            expected, None, holder_name, usable,
            "Different pages contain conflicting document-type evidence.",
            checks,
        )
    if other_pages:
        selected = other_pages[0]
        vlm_conflict, vlm_hint = _run_qwen_check(
            selected, description, expected, None, holder_name, checks
        )
        name_check = _name_check_for_pages(usable, holder_name, vlm_hint)
        if vlm_conflict:
            return _unable(
                expected, None, holder_name, usable,
                "The visual classifier and vision-language evidence conflict.",
                checks,
            )
        return _response(
            expected,
            ValidationStatus.MISMATCH,
            None,
            name_check,
            "The trained visual classifier identifies the page as other than a supported identity document.",
            checks,
        )

    sparse_paper = any(
        page.ocr
        and page.ocr.available
        and looks_like_sparse_plain_paper(page.ocr.lines, page.image)
        and page.text_evidence
        and page.text_evidence.scores.get(expected, 0) == 1
        for page in usable
    )
    if sparse_paper:
        name_check = _name_check_for_pages(usable, holder_name, None)
        return _response(
            expected,
            ValidationStatus.MISMATCH,
            None,
            name_check,
            "The image contains sparse text on a plain sheet and lacks a structured identity-document layout.",
            checks,
        )

    best_classifier = max(
        confident_classifiers,
        key=lambda page: page.classifier.confidence or 0,
        default=None,
    )
    detected = _classifier_type(best_classifier) if best_classifier else None
    if detected == expected:
        checks["classifier_analysis"] = "INSUFFICIENT"
    return _unable(
        expected,
        detected,
        holder_name,
        usable,
        "OCR indicators, layout, and visual classification do not provide sufficient page-level evidence for a reliable match.",
        checks,
    )
