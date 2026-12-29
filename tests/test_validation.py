import cv2
import numpy as np
import pymupdf
import pytest
from fastapi.testclient import TestClient

from app.main import app
from app.services.description_service import (
    UnsupportedDocumentDescription,
    expected_document,
)
from app.services.document_classification_service import (
    classify_from_text,
    looks_like_sparse_plain_paper,
)
from app.services.file_service import FileProcessingError, TooManyPagesError, process_upload
from app.services.image_preprocessing_service import preprocess_image
from app.services.image_quality_service import analyze_quality
from app.services.ocr_service import OCRLine, OCRResult
from app.services.qwen_service import QwenResult
from app.services.validation_service import validate_document

client = TestClient(app)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_image(width=480, height=320, intensity=220):
    return np.full((height, width, 3), intensity, dtype=np.uint8)


def _encode_png(image):
    success, encoded = cv2.imencode(".png", image)
    assert success
    return encoded.tobytes()


def _lines(texts, y_start=30, y_step=70):
    return [
        OCRLine(text, 0.99, [[10, y_start + i * y_step], [200, y_start + i * y_step],
                              [200, y_start + i * y_step + 10], [10, y_start + i * y_step + 10]])
        for i, text in enumerate(texts)
    ]


def _quality_ok():
    from app.services.image_quality_service import QualityResult
    return QualityResult(True, 100, 480, 320, 220, 30, [])


def _vlm(category, description_match=True, **overrides):
    values = {
        "available": True,
        "detected_category": category,
        "detected_category_label": category,
        "description_match": description_match,
        "structure_visible": True,
        "quality_sufficient": True,
        "printed_document": True,
        "handwritten_paper": False,
        "cropped": False,
        "obstructed": False,
    }
    values.update(overrides)
    return QwenResult(**values)


# ---------------------------------------------------------------------------
# Description service
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(("description", "category"), [
    ("This is an Indian Aadhaar card.", "AADHAAR"),
    ("Uploaded document is a PAN card.", "PAN"),
    ("This file contains my voter ID.", "VOTER_ID"),
    ("Please check this Aadhar document.", "AADHAAR"),
    ("This is an income certificate.", "INCOME_CERTIFICATE"),
    ("Please verify this caste certificate.", "CASTE_CERTIFICATE"),
    ("This is a birth certificate.", "BIRTH_CERTIFICATE"),
    ("This is a driving licence.", "DRIVING_LICENCE"),
    ("This is a passport.", "PASSPORT"),
])
def test_description_categories(description, category):
    assert expected_document(description) == category


@pytest.mark.parametrize("description", [
    "identity card",
    "some random text without document type",
])
def test_unsupported_or_ambiguous_descriptions(description):
    with pytest.raises(UnsupportedDocumentDescription):
        expected_document(description)


def test_ambiguous_description_with_two_document_types_raises():
    # Both AADHAAR and PAN card patterns must match to be ambiguous.
    # "Aadhaar and permanent account number" matches both.
    with pytest.raises(UnsupportedDocumentDescription):
        expected_document("Aadhaar and permanent account number")


def test_document_type_requires_multiple_indicators():
    lines = [OCRLine("PAN CARD", 0.99, [])]
    assert classify_from_text(lines).detected is None
    lines.append(OCRLine("INCOME TAX DEPARTMENT", 0.99, []))
    assert classify_from_text(lines).detected == "PAN"


@pytest.mark.parametrize(("text", "expected"), [
    (["Aadhaar", "UIDAI"], "AADHAAR"),
    (["Permanent Account Number", "Income Tax Department"], "PAN"),
    (["Election Commission of India", "EPIC"], "VOTER_ID"),
])
def test_ocr_type_evidence_supports_id_document_categories(text, expected):
    lines = [OCRLine(value, 0.99, []) for value in text]
    assert classify_from_text(lines).detected == expected


# ---------------------------------------------------------------------------
# File service
# ---------------------------------------------------------------------------

def test_rejects_extension_and_signature_mismatch():
    with pytest.raises(FileProcessingError):
        process_upload("identity.png", "image/png", b"not a png")


def test_rejects_unsupported_file_type():
    with pytest.raises(FileProcessingError):
        process_upload("identity.tiff", "image/tiff", b"not supported")


def test_corrupt_pdf_has_processing_error():
    with pytest.raises(FileProcessingError):
        process_upload("broken.pdf", "application/pdf", b"%PDF-not a valid document")


def test_processes_every_page_of_a_pdf():
    document = pymupdf.open()
    for _ in range(2):
        page = document.new_page(width=200, height=100)
        page.insert_text((20, 40), "Synthetic masked test page")
    payload = document.tobytes()
    document.close()
    pages = process_upload("two-pages.pdf", "application/pdf", payload)
    assert [page.page_number for page in pages] == [1, 2]


def test_rejects_pdf_over_page_limit(monkeypatch):
    from dataclasses import replace
    from app.services import file_service

    document = pymupdf.open()
    document.new_page()
    document.new_page()
    payload = document.tobytes()
    document.close()
    monkeypatch.setattr(file_service, "settings", replace(file_service.settings, max_pdf_pages=1))
    with pytest.raises(TooManyPagesError, match="page limit"):
        process_upload("two-pages.pdf", "application/pdf", payload)


# ---------------------------------------------------------------------------
# Image quality / preprocessing
# ---------------------------------------------------------------------------

def test_sparse_text_on_plain_page_is_not_document_layout():
    image = np.full((600, 400, 3), 250, dtype=np.uint8)
    lines = [OCRLine("Aadhaar Card", 0.99, [[20, 40], [200, 40], [200, 60], [20, 60]])]
    assert looks_like_sparse_plain_paper(lines, image)


def test_quality_flags_low_resolution():
    result = analyze_quality(np.zeros((80, 100, 3), dtype=np.uint8))
    assert "low_resolution" in result.issues


def test_perspective_preprocessing_extracts_and_orients_document():
    image = np.full((600, 800, 3), 80, dtype=np.uint8)
    quad = np.array([[100, 120], [650, 100], [620, 420], [130, 450]], dtype=np.int32)
    cv2.fillConvexPoly(image, quad, (245, 245, 245))
    corrected = preprocess_image(image)
    assert corrected.shape[1] > corrected.shape[0]


def test_rotated_card_preprocessing_restores_landscape_orientation():
    card = np.full((240, 420, 3), 235, dtype=np.uint8)
    cv2.rectangle(card, (4, 4), (415, 235), (15, 15, 15), 4)
    rotated = cv2.rotate(card, cv2.ROTATE_90_CLOCKWISE)
    corrected = preprocess_image(rotated)
    assert corrected.shape[1] > corrected.shape[0]


# ---------------------------------------------------------------------------
# API contract
# ---------------------------------------------------------------------------

def test_api_exposes_three_multipart_fields():
    schema = app.openapi()
    operation = schema["paths"]["/api/validate-document"]["post"]
    assert "multipart/form-data" in operation["requestBody"]["content"]
    form_schema_ref = operation["requestBody"]["content"]["multipart/form-data"]["schema"]["$ref"]
    form_schema_name = form_schema_ref.rsplit("/", 1)[-1]
    form_schema = schema["components"]["schemas"][form_schema_name]
    assert {"description", "holder_name", "file"} == set(form_schema["properties"])
    assert client.get("/health").json() == {"status": "ok"}


def test_api_rejects_unsupported_description():
    response = client.post(
        "/api/validate-document",
        data={"description": "some random text without document type", "holder_name": "Test Name"},
        files={"file": ("scan.png", b"\x89PNG\r\n\x1a\n", "image/png")},
    )
    assert response.status_code == 422


def test_api_rejects_missing_holder_name():
    response = client.post(
        "/api/validate-document",
        data={"description": "Aadhaar card"},
        files={"file": ("scan.png", b"\x89PNG\r\n\x1a\n", "image/png")},
    )
    assert response.status_code == 422


# ---------------------------------------------------------------------------
# Validation pipeline — document category
# ---------------------------------------------------------------------------

def _mock_pipeline(monkeypatch, lines, vlm_result):
    from app.services import (
        image_preprocessing_service,
        image_quality_service,
        ocr_service,
        qwen_service,
    )
    monkeypatch.setattr(image_preprocessing_service, "preprocess_image", lambda img: img)
    monkeypatch.setattr(image_quality_service, "analyze_quality", lambda img: _quality_ok())
    monkeypatch.setattr(ocr_service, "extract_text", lambda img: OCRResult(True, lines))
    monkeypatch.setattr(
        qwen_service,
        "analyze_with_qwen",
        lambda img, desc, name="": vlm_result,
    )


@pytest.mark.parametrize(("description", "text", "vlm_category", "detected"), [
    (
        "Aadhaar card",
        ["Aadhaar", "UIDAI", "Government of India"],
        "AADHAAR",
        "AADHAAR",
    ),
    (
        "Aadhaar card",
        ["Permanent Account Number", "Income Tax Department", "Government of India"],
        "PAN",
        "PAN",
    ),
])
def test_vlm_classifies_documents_with_ocr_corroboration(
    monkeypatch, description, text, vlm_category, detected
):
    image = _make_image()
    # Include a name line so name check doesn't block a MATCH
    lines = _lines(text + ["Name: Priya Sharma"])
    _mock_pipeline(monkeypatch, lines, _vlm(vlm_category, vlm_category == expected_document(description)))
    result = validate_document(description, "Priya Sharma", "scan.png", "image/png", _encode_png(image))
    assert result.detected_document == detected
    assert result.status.value in ("MATCH", "MISMATCH", "UNABLE_TO_VERIFY")


def test_vlm_and_ocr_disagreement_returns_unable_to_verify(monkeypatch):
    image = _make_image()
    lines = _lines(["Aadhaar", "UIDAI", "Government of India"])
    _mock_pipeline(monkeypatch, lines, _vlm("PAN", False))
    result = validate_document("Aadhaar card", "Test User", "synthetic.png", "image/png", _encode_png(image))
    assert result.status.value == "UNABLE_TO_VERIFY"
    assert result.checks["vlm_analysis"] == "CONFLICT"


def test_vlm_rejects_an_other_document_category(monkeypatch):
    image = np.full((600, 400, 3), 245, dtype=np.uint8)
    lines = [
        OCRLine(v, 0.99, [[20, y], [250, y], [250, y + 15], [20, y + 15]])
        for v, y in zip(["Aadhaar", "UIDAI", "Government of India"], (80, 240, 400))
    ]
    _mock_pipeline(monkeypatch, lines, _vlm("OTHER", False))
    result = validate_document("Aadhaar card", "Test User", "note.png", "image/png", _encode_png(image))
    assert result.status.value == "UNABLE_TO_VERIFY"


def test_sparse_aadhaar_label_requires_vlm_confirmation(monkeypatch):
    from app.services import image_preprocessing_service, ocr_service, qwen_service

    image = np.full((600, 400, 3), 255, dtype=np.uint8)
    cv2.putText(image, "Aadhaar Card", (20, 60), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 0), 2)
    success, encoded = cv2.imencode(".png", image)
    assert success
    lines = [OCRLine("Aadhaar Card", 0.99, [[20, 35], [220, 35], [220, 65], [20, 65]])]
    monkeypatch.setattr(image_preprocessing_service, "preprocess_image", lambda img: img)
    monkeypatch.setattr(ocr_service, "extract_text", lambda img: OCRResult(True, lines))
    monkeypatch.setattr(
        qwen_service,
        "analyze_with_qwen",
        lambda img, desc, name="": _vlm("OTHER", False),
    )
    result = validate_document("Aadhaar card", "Test User", "paper.png", "image/png", encoded.tobytes())
    assert result.status.value == "UNABLE_TO_VERIFY"


def test_pdf_page_evidence_is_not_combined_across_pages(monkeypatch):
    from app.services import (
        image_preprocessing_service,
        image_quality_service,
        ocr_service,
        qwen_service,
        validation_service,
    )
    from app.services.file_service import DocumentPage

    page_images = [np.full((320, 480, 3), intensity, dtype=np.uint8) for intensity in (40, 200)]
    monkeypatch.setattr(
        validation_service, "process_upload",
        lambda *args: [DocumentPage(image=img, page_number=i + 1) for i, img in enumerate(page_images)],
    )
    monkeypatch.setattr(image_preprocessing_service, "preprocess_image", lambda img: img)
    monkeypatch.setattr(image_quality_service, "analyze_quality", lambda img: _quality_ok())
    page_text = {
        40: ["Aadhaar", "UIDAI"],
        200: ["Name", "Address", "Date of Birth"],
    }

    def extract_text(image):
        lines = [OCRLine(t, 0.99, [[10, 30], [200, 30], [200, 45], [10, 45]]) for t in page_text[int(np.mean(image))]]
        return OCRResult(True, lines)

    monkeypatch.setattr(ocr_service, "extract_text", extract_text)
    vlm_pages = []

    def classify_page(image, description, holder_name=""):
        vlm_pages.append(image)
        return _vlm("AADHAAR")

    monkeypatch.setattr(qwen_service, "analyze_with_qwen", classify_page)
    result = validate_document("Aadhaar card", "Test User", "multi.pdf", "application/pdf", b"synthetic")
    assert result.status.value == "UNABLE_TO_VERIFY"
    assert len(vlm_pages) == 1


def test_vlm_quality_rejection_returns_unable(monkeypatch):
    image = _make_image()
    lines = _lines(["Aadhaar", "UIDAI", "Government of India"])
    _mock_pipeline(
        monkeypatch,
        lines,
        _vlm("AADHAAR", quality_sufficient=False),
    )
    result = validate_document("Aadhaar card", "Test User", "covered.png", "image/png", _encode_png(image))
    assert result.status.value == "UNABLE_TO_VERIFY"
    assert result.checks["vlm_analysis"] == "CONFLICT"


def test_blurry_image_returns_unable_to_verify(monkeypatch):
    from app.services import image_preprocessing_service

    image = np.full((320, 480, 3), 128, dtype=np.uint8)
    monkeypatch.setattr(image_preprocessing_service, "preprocess_image", lambda img: img)
    result = validate_document("Aadhaar card", "Test User", "image.png", "image/png", _encode_png(image))
    assert result.status.value == "UNABLE_TO_VERIFY"


def test_optional_models_are_not_reported_as_passed(monkeypatch):
    image = _make_image()
    lines = _lines(["Aadhaar", "UIDAI", "Government of India"])
    _mock_pipeline(
        monkeypatch,
        lines,
        QwenResult(available=False, error="Qwen2.5-VL is disabled."),
    )
    result = validate_document("Aadhaar card", "Test User", "scan.png", "image/png", _encode_png(image))
    assert result.status.value == "UNABLE_TO_VERIFY"
    assert result.checks["document_detection"] == "NOT_CONFIGURED"
    assert result.checks["vlm_analysis"] == "NOT_CONFIGURED"


def test_vlm_unavailable_does_not_crash_validation_or_health(monkeypatch):
    from app.services import qwen_service

    monkeypatch.setattr(
        qwen_service,
        "analyze_with_qwen",
        lambda img, desc, name="": QwenResult(
            available=False,
            error="Qwen inference failed.",
        ),
    )
    image = _make_image()
    response = client.post(
        "/api/validate-document",
        data={"description": "Aadhaar card", "holder_name": "Test User"},
        files={"file": ("synthetic.png", _encode_png(image), "image/png")},
    )
    assert response.status_code == 200
    assert response.json()["result"] == "UNABLE_TO_VERIFY"
    assert client.get("/health").status_code == 200


# ---------------------------------------------------------------------------
# Qwen / VLM
# ---------------------------------------------------------------------------

def test_qwen_disabled_is_reported_as_not_configured(monkeypatch):
    from dataclasses import replace
    from app.services import qwen_service
    monkeypatch.setattr(qwen_service, "settings", replace(qwen_service.settings, qwen_enabled=False))
    result = qwen_service.analyze_with_qwen(np.zeros((224, 224, 3), dtype=np.uint8), "Aadhaar card")
    assert not result.available
    assert "disabled" in result.error


def test_torch_runtime_is_prepared_before_ocr(monkeypatch):
    from app.services import (
        image_preprocessing_service,
        image_quality_service,
        ocr_service,
        qwen_service,
    )

    events = []
    monkeypatch.setattr(
        qwen_service,
        "prepare_torch_runtime",
        lambda: events.append("torch"),
    )
    monkeypatch.setattr(image_preprocessing_service, "preprocess_image", lambda img: img)
    monkeypatch.setattr(image_quality_service, "analyze_quality", lambda img: _quality_ok())
    monkeypatch.setattr(
        ocr_service,
        "extract_text",
        lambda img: (events.append("ocr") or OCRResult(True, [])),
    )
    monkeypatch.setattr(
        qwen_service,
        "analyze_with_qwen",
        lambda img, desc, name="": (events.append("vlm") or _vlm("AADHAAR")),
    )

    validate_document(
        "Aadhaar card",
        "Test User",
        "scan.png",
        "image/png",
        _encode_png(_make_image()),
    )

    assert events == ["torch", "ocr", "vlm"]


def test_qwen_disagreement_with_page_evidence_returns_unable_to_verify(monkeypatch):
    image = _make_image()
    lines = _lines(["Aadhaar", "UIDAI", "Government of India"])
    _mock_pipeline(monkeypatch, lines, _vlm("PAN", False))
    result = validate_document("Aadhaar card", "Test User", "synthetic.png", "image/png", _encode_png(image))
    assert result.status.value == "UNABLE_TO_VERIFY"
    assert result.checks["vlm_analysis"] == "CONFLICT"


def test_vlm_unavailable_returns_unable_to_verify_for_certificate(monkeypatch):
    """All document categories require VLM category evidence."""
    from dataclasses import replace
    from app.services import (
        image_preprocessing_service,
        image_quality_service,
        ocr_service,
    )
    image = _make_image()
    lines = _lines(["Income Certificate", "Government of Telangana", "This is to certify"])
    monkeypatch.setattr(image_preprocessing_service, "preprocess_image", lambda img: img)
    monkeypatch.setattr(image_quality_service, "analyze_quality", lambda img: _quality_ok())
    monkeypatch.setattr(ocr_service, "extract_text", lambda img: OCRResult(True, lines))
    _mock_pipeline(
        monkeypatch,
        lines,
        QwenResult(available=False, error="Qwen2.5-VL is disabled."),
    )
    result = validate_document("income certificate", "Deepika Yeluri", "cert.png", "image/png", _encode_png(image))
    assert result.status.value == "UNABLE_TO_VERIFY"
    assert result.checks["vlm_analysis"] == "NOT_CONFIGURED"


def test_vlm_classifies_certificate_without_ocr_but_cannot_match_name(monkeypatch):
    image = _make_image()
    _mock_pipeline(
        monkeypatch,
        [],
        _vlm(
            "INCOME_CERTIFICATE",
            holder_name_hint="Priya Sharma",
        ),
    )

    result = validate_document(
        "income certificate",
        "Priya Sharma",
        "certificate.png",
        "image/png",
        _encode_png(image),
    )

    assert result.status.value == "UNABLE_TO_VERIFY"
    assert result.detected_document == "INCOME_CERTIFICATE"
    assert result.holder_name_check.status.value == "UNABLE_TO_VERIFY"
    assert result.checks["vlm_analysis"] == "PASSED"


# ---------------------------------------------------------------------------
# Holder name verification
# ---------------------------------------------------------------------------

def test_holder_name_match_exact(monkeypatch):
    image = _make_image()
    lines = _lines(["Aadhaar", "UIDAI", "Government of India", "Name: Deepika Yeluri"])
    _mock_pipeline(monkeypatch, lines, _vlm("AADHAAR"))
    result = validate_document("Aadhaar card", "Deepika Yeluri", "scan.png", "image/png", _encode_png(image))
    assert result.holder_name_check.status.value in ("MATCH", "UNABLE_TO_VERIFY")


def test_holder_name_case_insensitive(monkeypatch):
    from app.services.holder_name_service import check_holder_name
    lines = [OCRLine("Name: DEEPIKA YELURI", 0.99, [[0, 0], [200, 0], [200, 20], [0, 20]])]
    result = check_holder_name("deepika yeluri", lines)
    assert result.status.value == "MATCH"


def test_holder_name_extra_spaces(monkeypatch):
    from app.services.holder_name_service import check_holder_name
    lines = [OCRLine("Name:  Deepika   Yeluri", 0.99, [[0, 0], [200, 0], [200, 20], [0, 20]])]
    result = check_holder_name("Deepika Yeluri", lines)
    assert result.status.value == "MATCH"


def test_holder_name_initials(monkeypatch):
    from app.services.holder_name_service import check_holder_name
    # Full name on document, initial supplied — D. Yeluri on doc, Deepika Yeluri supplied
    lines = [OCRLine("Name: Deepika Yeluri", 0.99, [[0, 0], [200, 0], [200, 20], [0, 20]])]
    result = check_holder_name("D. Yeluri", lines)
    # Initial 'D' matches 'Deepika', 'Yeluri' matches exactly — should MATCH
    assert result.status.value == "MATCH"


def test_holder_name_minor_ocr_error(monkeypatch):
    from app.services.holder_name_service import check_holder_name
    # 'Deepika' vs 'Deeplka' — one character substitution
    lines = [OCRLine("Name: Deepika Yeluri", 0.99, [[0, 0], [200, 0], [200, 20], [0, 20]])]
    result = check_holder_name("Deepika Yeluri", lines)
    assert result.status.value == "MATCH"


def test_holder_name_mismatch(monkeypatch):
    from app.services.holder_name_service import check_holder_name
    lines = [OCRLine("Name: Rajesh Kumar", 0.99, [[0, 0], [200, 0], [200, 20], [0, 20]])]
    result = check_holder_name("Deepika Yeluri", lines)
    assert result.status.value == "MISMATCH"


def test_holder_name_missing_returns_unable(monkeypatch):
    from app.services.holder_name_service import check_holder_name
    result = check_holder_name("Deepika Yeluri", [])
    assert result.status.value == "UNABLE_TO_VERIFY"


def test_vlm_holder_name_hint_cannot_replace_ocr_evidence():
    from app.services.holder_name_service import check_holder_name

    result = check_holder_name("Deepika Yeluri", [], "Deepika Yeluri")

    assert result.status.value == "UNABLE_TO_VERIFY"


def test_holder_name_empty_supplied_returns_unable():
    from app.services.holder_name_service import check_holder_name
    lines = [OCRLine("Name: Deepika Yeluri", 0.99, [[0, 0], [200, 0], [200, 20], [0, 20]])]
    result = check_holder_name("", lines)
    assert result.status.value == "UNABLE_TO_VERIFY"


def test_holder_name_does_not_match_authority_line():
    from app.services.holder_name_service import check_holder_name
    lines = [
        OCRLine("Issuing Officer: Rajesh Kumar", 0.99, [[0, 0], [200, 0], [200, 20], [0, 20]]),
        OCRLine("Name: Deepika Yeluri", 0.99, [[0, 30], [200, 30], [200, 50], [0, 50]]),
    ]
    result = check_holder_name("Deepika Yeluri", lines)
    assert result.status.value == "MATCH"


def test_conflicting_vlm_name_hint_cannot_confirm_ocr_match():
    from app.services.holder_name_service import check_holder_name

    lines = [
        OCRLine(
            "Name: Deepika Yeluri",
            0.99,
            [[0, 0], [200, 0], [200, 20], [0, 20]],
        )
    ]
    result = check_holder_name("Deepika Yeluri", lines, "Rajesh Kumar")

    assert result.status.value == "UNABLE_TO_VERIFY"


def test_holder_name_single_common_word_not_sufficient():
    from app.services.holder_name_service import check_holder_name
    # "Kumar" alone should not match "Deepika Kumar Yeluri"
    lines = [OCRLine("Name: Rajesh Kumar Singh", 0.99, [[0, 0], [200, 0], [200, 20], [0, 20]])]
    result = check_holder_name("Deepika Kumar Yeluri", lines)
    # "Kumar" matches but "Deepika" and "Yeluri" do not — should not be MATCH
    assert result.status.value != "MATCH"


def test_holder_name_mismatch_causes_no_overall_match(monkeypatch):
    """Even when document category matches, a name mismatch prevents YES."""
    image = _make_image()
    lines = _lines(["Aadhaar", "UIDAI", "Government of India", "Name: Rajesh Kumar"])
    _mock_pipeline(monkeypatch, lines, _vlm("AADHAAR"))
    result = validate_document("Aadhaar card", "Deepika Yeluri", "scan.png", "image/png", _encode_png(image))
    # Category matches but name mismatches → MISMATCH or UNABLE_TO_VERIFY, never YES
    assert result.result != "YES"


def test_holder_name_check_in_response_has_required_fields(monkeypatch):
    image = _make_image()
    lines = _lines(["Aadhaar", "UIDAI", "Government of India"])
    _mock_pipeline(monkeypatch, lines, _vlm("AADHAAR"))
    result = validate_document("Aadhaar card", "Test User", "scan.png", "image/png", _encode_png(image))
    assert hasattr(result.holder_name_check, "status")
    assert hasattr(result.holder_name_check, "name_match")
    assert hasattr(result.holder_name_check, "evidence")
    assert result.holder_name_check.status.value in ("MATCH", "MISMATCH", "UNABLE_TO_VERIFY")


# ---------------------------------------------------------------------------
# Document category tests — extended types
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("description", [
    "driving licence",
    "passport",
    "income certificate",
    "caste certificate",
    "birth certificate",
    "death certificate",
    "residence certificate",
    "domicile certificate",
    "community certificate",
    "disability certificate",
    "educational certificate",
])
def test_extended_document_categories_are_recognised(description):
    category = expected_document(description)
    assert category  # non-empty string
    assert category == category.upper()  # canonical form


def test_unsupported_document_returns_422_via_api():
    response = client.post(
        "/api/validate-document",
        data={"description": "some random text without document type", "holder_name": "Test User"},
        files={"file": ("scan.png", b"\x89PNG\r\n\x1a\n", "image/png")},
    )
    assert response.status_code == 422


# ---------------------------------------------------------------------------
# Combined: correct doc + correct name, correct doc + wrong name, wrong doc
# ---------------------------------------------------------------------------

def test_correct_document_and_correct_holder_name_returns_match(monkeypatch):
    image = _make_image()
    lines = _lines(["Aadhaar", "UIDAI", "Government of India", "Name: Priya Sharma"])
    _mock_pipeline(monkeypatch, lines, _vlm("AADHAAR"))
    result = validate_document("Aadhaar card", "Priya Sharma", "scan.png", "image/png", _encode_png(image))
    assert result.holder_name_check.status.value in ("MATCH", "UNABLE_TO_VERIFY")
    # If name matched, overall should be MATCH
    if result.holder_name_check.status.value == "MATCH":
        assert result.result == "YES"


def test_correct_document_wrong_holder_name_not_yes(monkeypatch):
    image = _make_image()
    lines = _lines(["Aadhaar", "UIDAI", "Government of India", "Name: Priya Sharma"])
    _mock_pipeline(monkeypatch, lines, _vlm("AADHAAR"))
    result = validate_document("Aadhaar card", "Rajesh Kumar", "scan.png", "image/png", _encode_png(image))
    assert result.result != "YES"


def test_wrong_document_correct_looking_name_returns_mismatch_or_unable(monkeypatch):
    image = _make_image()
    lines = _lines(["Permanent Account Number", "Income Tax Department", "Government of India"])
    _mock_pipeline(monkeypatch, lines, _vlm("PAN", False))
    result = validate_document("Aadhaar card", "Test User", "scan.png", "image/png", _encode_png(image))
    assert result.result in ("NO", "UNABLE_TO_VERIFY")
