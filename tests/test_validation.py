import cv2
import numpy as np
import pymupdf
import pytest
from types import SimpleNamespace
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
from app.services.validation_service import validate_document
from app.services.visual_classifier_service import ClassifierResult

client = TestClient(app)


@pytest.mark.parametrize(
    ("description", "category"),
    [
        ("This is an Indian Aadhaar card.", "AADHAAR"),
        ("Uploaded document is a PAN card.", "PAN"),
        ("This file contains my voter ID.", "VOTER_ID"),
        ("Please check this Aadhar document.", "AADHAAR"),
    ],
)
def test_description_categories(description, category):
    assert expected_document(description).value == category


@pytest.mark.parametrize(
    "description",
    ["passport", "Aadhaar and PAN", "identity card"],
)
def test_unsupported_or_ambiguous_descriptions(description):
    with pytest.raises(UnsupportedDocumentDescription):
        expected_document(description)


def test_document_type_requires_multiple_indicators():
    lines = [OCRLine("PAN CARD", 0.99, [])]
    assert classify_from_text(lines).detected is None
    lines.append(OCRLine("INCOME TAX DEPARTMENT", 0.99, []))
    assert classify_from_text(lines).detected.value == "PAN"


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        (["Aadhaar", "UIDAI"], "AADHAAR"),
        (["Permanent Account Number", "Income Tax Department"], "PAN"),
        (["Election Commission of India", "EPIC"], "VOTER_ID"),
    ],
)
def test_classifier_supports_each_document_category(text, expected):
    lines = [OCRLine(value, 0.99, []) for value in text]
    assert classify_from_text(lines).detected.value == expected


@pytest.mark.parametrize(
    ("index", "label", "expected"),
    [
        (0, "aadhaar", "AADHAAR"),
        (1, "other", None),
        (2, "pan", "PAN"),
        (3, "voter", "VOTER_ID"),
    ],
)
def test_yolo_classifier_maps_checkpoint_classes(monkeypatch, index, label, expected):
    from app.services import visual_classifier_service

    class FakeModel:
        task = "classify"
        names = {0: "aadhaar", 1: "other", 2: "pan", 3: "voter"}

        def predict(self, **kwargs):
            probabilities = SimpleNamespace(
                top1=index, top1conf=SimpleNamespace(item=lambda: 0.91)
            )
            return [SimpleNamespace(probs=probabilities)]

    monkeypatch.setattr(
        visual_classifier_service, "_load_model", lambda model_path: FakeModel()
    )
    result = visual_classifier_service.classify_document_image(
        np.zeros((224, 224, 3), dtype=np.uint8)
    )
    assert result.available
    assert result.label == label
    assert (result.document_type.value if result.document_type else None) == expected
    assert result.confident


def test_classifier_refuses_non_classification_weights(monkeypatch):
    from app.services import visual_classifier_service

    class FakeModel:
        task = "detect"

    monkeypatch.setattr(
        visual_classifier_service, "_load_model", lambda model_path: FakeModel()
    )
    result = visual_classifier_service.classify_document_image(
        np.zeros((224, 224, 3), dtype=np.uint8)
    )
    assert not result.available
    assert "not an image classifier" in result.error


def test_classifier_threshold_is_configurable(monkeypatch):
    from dataclasses import replace
    from app.services import visual_classifier_service

    class FakeModel:
        task = "classify"
        names = {0: "aadhaar", 1: "other", 2: "pan", 3: "voter"}

        def predict(self, **kwargs):
            probabilities = SimpleNamespace(
                top1=0, top1conf=SimpleNamespace(item=lambda: 0.6)
            )
            return [SimpleNamespace(probs=probabilities)]

    monkeypatch.setattr(
        visual_classifier_service, "_load_model", lambda model_path: FakeModel()
    )
    monkeypatch.setattr(
        visual_classifier_service,
        "settings",
        replace(visual_classifier_service.settings, classifier_confidence_threshold=0.7),
    )
    result = visual_classifier_service.classify_document_image(
        np.zeros((224, 320, 3), dtype=np.uint8)
    )
    assert result.available
    assert result.confidence == pytest.approx(0.6)
    assert not result.confident


def test_classifier_pads_landscape_image_instead_of_cropping():
    from app.services.visual_classifier_service import _pad_to_square

    image = np.full((200, 400, 3), 80, dtype=np.uint8)
    padded = _pad_to_square(image)
    assert padded.shape == (400, 400, 3)
    assert np.array_equal(padded[100:300], image)


def test_classifier_receives_aspect_preserved_square(monkeypatch):
    from app.services import visual_classifier_service

    class FakeModel:
        task = "classify"
        names = {0: "aadhaar", 1: "other", 2: "pan", 3: "voter"}

        def predict(self, source, imgsz, verbose):
            assert source.shape[0] == source.shape[1]
            assert imgsz == 224
            assert verbose is False
            return [
                SimpleNamespace(
                    probs=SimpleNamespace(
                        top1=1, top1conf=SimpleNamespace(item=lambda: 0.8)
                    )
                )
            ]

    monkeypatch.setattr(
        visual_classifier_service, "_load_model", lambda model_path: FakeModel()
    )
    result = visual_classifier_service.classify_document_image(
        np.zeros((200, 400, 3), dtype=np.uint8)
    )
    assert result.available
    assert result.label == "other"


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
    monkeypatch.setattr(
        file_service, "settings", replace(file_service.settings, max_pdf_pages=1)
    )
    with pytest.raises(TooManyPagesError, match="page limit"):
        process_upload("two-pages.pdf", "application/pdf", payload)


def test_sparse_text_on_plain_page_is_not_document_layout():
    image = np.full((600, 400, 3), 250, dtype=np.uint8)
    lines = [OCRLine("Aadhaar Card", 0.99, [[20, 40], [200, 40], [200, 60], [20, 60]])]
    assert looks_like_sparse_plain_paper(lines, image)


def test_sparse_aadhaar_label_on_plain_paper_is_mismatch(monkeypatch):
    from app.services import (
        image_preprocessing_service,
        ocr_service,
        visual_classifier_service,
    )
    from app.services.ocr_service import OCRResult
    from app.services.visual_classifier_service import ClassifierResult

    image = np.full((600, 400, 3), 255, dtype=np.uint8)
    cv2.putText(image, "Aadhaar Card", (20, 60), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 0), 2)
    success, encoded = cv2.imencode(".png", image)
    assert success
    lines = [OCRLine("Aadhaar Card", 0.99, [[20, 35], [220, 35], [220, 65], [20, 65]])]
    monkeypatch.setattr(image_preprocessing_service, "preprocess_image", lambda img: img)
    monkeypatch.setattr(ocr_service, "extract_text", lambda img: OCRResult(True, lines))
    monkeypatch.setattr(
        visual_classifier_service,
        "classify_document_image",
        lambda img: ClassifierResult(available=False),
    )
    result = validate_document("Aadhaar card", "paper.png", "image/png", encoded.tobytes())
    assert result.status.value == "MISMATCH"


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


def test_api_exposes_expected_multipart_fields():
    schema = app.openapi()
    operation = schema["paths"]["/api/validate-document"]["post"]
    assert "multipart/form-data" in operation["requestBody"]["content"]
    assert client.get("/health").json() == {"status": "ok"}


def test_api_rejects_unsupported_description():
    response = client.post(
        "/api/validate-document",
        data={"description": "This is a passport"},
        files={"file": ("scan.png", b"\x89PNG\r\n\x1a\n", "image/png")},
    )
    assert response.status_code == 422


@pytest.mark.parametrize(
    ("description", "text", "status", "detected"),
    [
        (
            "Aadhaar card",
            ["Aadhaar", "UIDAI", "Government of India"],
            "MATCH",
            "AADHAAR",
        ),
        (
            "Aadhaar card",
            ["Permanent Account Number", "Income Tax Department", "Government of India"],
            "MISMATCH",
            "PAN",
        ),
    ],
)
def test_validation_uses_multiple_ocr_indicators_and_layout(
    monkeypatch, description, text, status, detected
):
    from app.services import (
        image_preprocessing_service,
        image_quality_service,
        ocr_service,
        visual_classifier_service,
    )
    from app.services.image_quality_service import QualityResult
    from app.services.ocr_service import OCRResult
    from app.services.visual_classifier_service import ClassifierResult

    image = np.full((320, 480, 3), 220, dtype=np.uint8)
    success, encoded = cv2.imencode(".png", image)
    assert success
    lines = [
        OCRLine(value, 0.99, [[10, y], [200, y], [200, y + 10], [10, y + 10]])
        for value, y in zip(text, (30, 100, 190))
    ]
    monkeypatch.setattr(image_preprocessing_service, "preprocess_image", lambda img: img)
    monkeypatch.setattr(
        image_quality_service,
        "analyze_quality",
        lambda img: QualityResult(True, 100, 480, 320, 220, 30, []),
    )
    monkeypatch.setattr(
        ocr_service, "extract_text", lambda img: OCRResult(True, lines)
    )
    monkeypatch.setattr(
        visual_classifier_service,
        "classify_document_image",
        lambda img: ClassifierResult(
            available=True,
            label=detected.lower().replace("_id", ""),
            document_type=expected_document(detected),
            confidence=0.95,
            confident=True,
        ),
    )
    result = validate_document(
        description, "scan.png", "image/png", encoded.tobytes()
    )
    assert result.status.value == status
    assert result.detected_document.value == detected


def test_classifier_and_ocr_disagreement_returns_unable_to_verify(monkeypatch):
    from app.services import (
        image_preprocessing_service,
        image_quality_service,
        ocr_service,
        visual_classifier_service,
    )
    from app.services.image_quality_service import QualityResult

    image = np.full((320, 480, 3), 220, dtype=np.uint8)
    success, encoded = cv2.imencode(".png", image)
    assert success
    lines = [
        OCRLine(value, 0.99, [[10, y], [200, y], [200, y + 10], [10, y + 10]])
        for value, y in zip(
            ["Aadhaar", "UIDAI", "Government of India"], (30, 100, 190)
        )
    ]
    monkeypatch.setattr(image_preprocessing_service, "preprocess_image", lambda img: img)
    monkeypatch.setattr(
        image_quality_service,
        "analyze_quality",
        lambda img: QualityResult(True, 100, 480, 320, 220, 30, []),
    )
    monkeypatch.setattr(ocr_service, "extract_text", lambda img: OCRResult(True, lines))
    monkeypatch.setattr(
        visual_classifier_service,
        "classify_document_image",
        lambda img: ClassifierResult(
            True, "pan", expected_document("PAN"), 0.97, True
        ),
    )
    result = validate_document(
        "Aadhaar card", "synthetic.png", "image/png", encoded.tobytes()
    )
    assert result.status.value == "UNABLE_TO_VERIFY"
    assert result.result == "UNABLE_TO_VERIFY"
    assert result.checks["classifier_analysis"] == "CONFLICT"


def test_handwritten_paper_indicators_cannot_override_other_classifier(monkeypatch):
    from app.services import (
        image_preprocessing_service,
        image_quality_service,
        ocr_service,
        visual_classifier_service,
    )
    from app.services.image_quality_service import QualityResult

    image = np.full((600, 400, 3), 245, dtype=np.uint8)
    success, encoded = cv2.imencode(".png", image)
    assert success
    lines = [
        OCRLine(value, 0.99, [[20, y], [250, y], [250, y + 15], [20, y + 15]])
        for value, y in zip(
            ["Aadhaar", "UIDAI", "Government of India"], (80, 240, 400)
        )
    ]
    monkeypatch.setattr(image_preprocessing_service, "preprocess_image", lambda img: img)
    monkeypatch.setattr(
        image_quality_service,
        "analyze_quality",
        lambda img: QualityResult(True, 100, 400, 600, 245, 20, []),
    )
    monkeypatch.setattr(ocr_service, "extract_text", lambda img: OCRResult(True, lines))
    monkeypatch.setattr(
        visual_classifier_service,
        "classify_document_image",
        lambda img: ClassifierResult(True, "other", None, 0.96, True),
    )
    result = validate_document(
        "Aadhaar card", "synthetic-note.png", "image/png", encoded.tobytes()
    )
    assert result.status.value == "UNABLE_TO_VERIFY"
    assert result.status.value != "MATCH"


def test_pdf_page_evidence_is_not_combined_across_pages(monkeypatch):
    from app.services import (
        image_preprocessing_service,
        image_quality_service,
        ocr_service,
        validation_service,
        visual_classifier_service,
    )
    from app.services.file_service import DocumentPage
    from app.services.image_quality_service import QualityResult

    page_images = [
        np.full((320, 480, 3), intensity, dtype=np.uint8)
        for intensity in (40, 200)
    ]
    monkeypatch.setattr(
        validation_service,
        "process_upload",
        lambda *args: [
            DocumentPage(image=image, page_number=index + 1)
            for index, image in enumerate(page_images)
        ],
    )
    monkeypatch.setattr(image_preprocessing_service, "preprocess_image", lambda img: img)
    monkeypatch.setattr(
        image_quality_service,
        "analyze_quality",
        lambda img: QualityResult(True, 100, 480, 320, 120, 30, []),
    )
    page_text = {
        40: ["Aadhaar", "UIDAI"],
        200: ["Name", "Address", "Date of Birth"],
    }

    def extract_text(image):
        lines = [
            OCRLine(text, 0.99, [[10, 30], [200, 30], [200, 45], [10, 45]])
            for text in page_text[int(np.mean(image))]
        ]
        return OCRResult(True, lines)

    monkeypatch.setattr(ocr_service, "extract_text", extract_text)
    classified_pages = []

    def classify_page(image):
        classified_pages.append(image)
        return ClassifierResult(
            True, "aadhaar", expected_document("aadhaar"), 0.9, True
        )

    monkeypatch.setattr(
        visual_classifier_service,
        "classify_document_image",
        classify_page,
    )
    result = validate_document(
        "Aadhaar card", "multi-page.pdf", "application/pdf", b"synthetic"
    )
    assert result.status.value == "UNABLE_TO_VERIFY"
    assert len(classified_pages) == 2


def test_low_classifier_confidence_for_occluded_page_returns_unable(monkeypatch):
    from app.services import (
        image_preprocessing_service,
        image_quality_service,
        ocr_service,
        visual_classifier_service,
    )
    from app.services.image_quality_service import QualityResult

    image = np.full((360, 640, 3), 230, dtype=np.uint8)
    cv2.rectangle(image, (230, 80), (390, 260), (20, 20, 20), -1)
    success, encoded = cv2.imencode(".png", image)
    assert success
    lines = [
        OCRLine(value, 0.99, [[10, y], [200, y], [200, y + 10], [10, y + 10]])
        for value, y in zip(
            ["Aadhaar", "UIDAI", "Government of India"], (30, 100, 190)
        )
    ]
    monkeypatch.setattr(image_preprocessing_service, "preprocess_image", lambda img: img)
    monkeypatch.setattr(
        image_quality_service,
        "analyze_quality",
        lambda img: QualityResult(True, 100, 640, 360, 220, 30, []),
    )
    monkeypatch.setattr(ocr_service, "extract_text", lambda img: OCRResult(True, lines))
    monkeypatch.setattr(
        visual_classifier_service,
        "classify_document_image",
        lambda img: ClassifierResult(
            True, "aadhaar", expected_document("Aadhaar"), 0.54, False
        ),
    )
    result = validate_document(
        "Aadhaar card", "synthetic-covered.png", "image/png", encoded.tobytes()
    )
    assert result.status.value == "UNABLE_TO_VERIFY"
    assert result.checks["classifier_analysis"] == "INSUFFICIENT"


def test_qwen_disabled_is_reported_as_not_configured(monkeypatch):
    from app.services import qwen_service

    result = qwen_service.analyze_with_qwen(
        np.zeros((224, 224, 3), dtype=np.uint8), "Aadhaar card"
    )
    assert not result.available
    assert "disabled" in result.error


def test_qwen_disagreement_with_page_evidence_returns_unable_to_verify(monkeypatch):
    from app.services import (
        image_preprocessing_service,
        image_quality_service,
        ocr_service,
        qwen_service,
        visual_classifier_service,
    )
    from app.services.image_quality_service import QualityResult
    from app.services.qwen_service import QwenResult

    image = np.full((320, 480, 3), 220, dtype=np.uint8)
    success, encoded = cv2.imencode(".png", image)
    assert success
    lines = [
        OCRLine(value, 0.99, [[10, y], [200, y], [200, y + 10], [10, y + 10]])
        for value, y in zip(
            ["Aadhaar", "UIDAI", "Government of India"], (30, 100, 190)
        )
    ]
    monkeypatch.setattr(image_preprocessing_service, "preprocess_image", lambda img: img)
    monkeypatch.setattr(
        image_quality_service,
        "analyze_quality",
        lambda img: QualityResult(True, 100, 480, 320, 220, 30, []),
    )
    monkeypatch.setattr(ocr_service, "extract_text", lambda img: OCRResult(True, lines))
    monkeypatch.setattr(
        visual_classifier_service,
        "classify_document_image",
        lambda img: ClassifierResult(
            True, "aadhaar", expected_document("Aadhaar"), 0.97, True
        ),
    )
    monkeypatch.setattr(
        qwen_service,
        "analyze_with_qwen",
        lambda img, description: QwenResult(
            available=True,
            detected=expected_document("PAN"),
            description_match=False,
            structure_visible=True,
            quality_sufficient=True,
            printed_identity_card=True,
            handwritten_paper=False,
            cropped=False,
            obstructed=False,
        ),
    )

    result = validate_document(
        "Aadhaar card", "synthetic.png", "image/png", encoded.tobytes()
    )

    assert result.status.value == "UNABLE_TO_VERIFY"
    assert result.result == "UNABLE_TO_VERIFY"
    assert result.checks["vlm_analysis"] == "CONFLICT"


def test_classifier_model_failure_does_not_crash_validation_or_health(monkeypatch):
    from app.services import visual_classifier_service

    def broken_model(model_path):
        raise RuntimeError("synthetic model load failure")

    monkeypatch.setattr(visual_classifier_service, "_load_model", broken_model)
    image = np.random.default_rng(9).integers(0, 256, (360, 640, 3), dtype=np.uint8)
    success, encoded = cv2.imencode(".png", image)
    assert success
    response = client.post(
        "/api/validate-document",
        data={"description": "Aadhaar card"},
        files={"file": ("synthetic.png", encoded.tobytes(), "image/png")},
    )
    assert response.status_code == 200
    assert response.json()["result"] == "UNABLE_TO_VERIFY"
    assert client.get("/health").status_code == 200


def test_optional_models_are_not_reported_as_passed(monkeypatch):
    from app.services import (
        image_preprocessing_service,
        image_quality_service,
        ocr_service,
        visual_classifier_service,
    )
    from app.services.image_quality_service import QualityResult
    from app.services.ocr_service import OCRResult
    from app.services.visual_classifier_service import ClassifierResult

    image = np.full((320, 480, 3), 220, dtype=np.uint8)
    success, encoded = cv2.imencode(".png", image)
    assert success
    lines = [
        OCRLine(value, 0.99, [[10, y], [200, y], [200, y + 10], [10, y + 10]])
        for value, y in zip(
            ["Aadhaar", "UIDAI", "Government of India"], (30, 100, 190)
        )
    ]
    monkeypatch.setattr(image_preprocessing_service, "preprocess_image", lambda img: img)
    monkeypatch.setattr(
        image_quality_service,
        "analyze_quality",
        lambda img: QualityResult(True, 100, 480, 320, 220, 30, []),
    )
    monkeypatch.setattr(
        ocr_service, "extract_text", lambda img: OCRResult(True, lines)
    )
    monkeypatch.setattr(
        visual_classifier_service,
        "classify_document_image",
        lambda img: ClassifierResult(available=False),
    )
    result = validate_document(
        "Aadhaar card", "scan.png", "image/png", encoded.tobytes()
    )
    assert result.status.value == "UNABLE_TO_VERIFY"
    assert result.checks["document_detection"] == "NOT_CONFIGURED"
    assert result.checks["classifier_analysis"] == "UNAVAILABLE"
    assert result.checks["vlm_analysis"] == "NOT_CONFIGURED"


def test_blurry_image_returns_unable_to_verify(monkeypatch):
    from app.services import image_preprocessing_service

    image = np.full((320, 480, 3), 128, dtype=np.uint8)
    success, encoded = cv2.imencode(".png", image)
    assert success
    monkeypatch.setattr(image_preprocessing_service, "preprocess_image", lambda img: img)
    result = validate_document(
        "Aadhaar card", "image.png", "image/png", encoded.tobytes()
    )
    assert result.status.value == "UNABLE_TO_VERIFY"
    assert result.result == "UNABLE_TO_VERIFY"
