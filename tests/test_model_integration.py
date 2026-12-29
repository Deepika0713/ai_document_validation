import os
import cv2
import numpy as np
import pytest
import pymupdf
from fastapi.testclient import TestClient

from app.main import app
from app.services import (
    image_preprocessing_service,
    ocr_service,
    qwen_service,
)
from app.services.qwen_service import QwenResult


client = TestClient(app)


@pytest.mark.integration
@pytest.mark.skipif(
    os.getenv("RUN_OCR_INTEGRATION") != "1",
    reason="Set RUN_OCR_INTEGRATION=1 to initialize OCR models and permit model-weight downloads.",
)
def test_paddleocr_cpu_inference_on_synthetic_text():
    pytest.importorskip("paddleocr")
    from app.services.ocr_service import extract_text

    image = np.full((360, 1000, 3), 255, dtype=np.uint8)
    cv2.putText(
        image,
        "SYNTHETIC OCR TEST",
        (25, 190),
        cv2.FONT_HERSHEY_SIMPLEX,
        2.0,
        (0, 0, 0),
        4,
        cv2.LINE_AA,
    )

    result = extract_text(image)

    assert result.available, result.error
    assert any("SYNTHETIC" in line.text.upper() for line in result.lines)
    assert all(0.0 <= line.confidence <= 1.0 for line in result.lines)


def _synthetic_document_image() -> np.ndarray:
    image = np.full((900, 1400, 3), 125, dtype=np.uint8)
    cv2.rectangle(image, (110, 110), (1290, 790), (245, 245, 245), thickness=-1)
    cv2.rectangle(image, (110, 110), (1290, 790), (20, 20, 20), thickness=7)
    for text, y in (
        ("IDENTITY TEST CARD", 260),
        ("AADHAAR UIDAI", 390),
        ("GOVERNMENT OF INDIA", 520),
        ("SYNTHETIC SAMPLE ONLY", 650),
    ):
        cv2.putText(
            image,
            text,
            (175, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.5,
            (10, 10, 10),
            4,
            cv2.LINE_AA,
        )
    return image


def _synthetic_multipage_pdf() -> bytes:
    document = pymupdf.open()
    page_text = (
        ("AADHAAR UIDAI", "GOVERNMENT OF INDIA"),
        ("PERMANENT ACCOUNT NUMBER", "INCOME TAX DEPARTMENT"),
    )
    for headings in page_text:
        page = document.new_page(width=700, height=450)
        page.draw_rect(pymupdf.Rect(20, 20, 680, 430), color=(0, 0, 0), width=3)
        page.insert_text((55, 120), "SYNTHETIC TEST DOCUMENT", fontsize=30)
        page.insert_text((55, 220), headings[0], fontsize=30)
        page.insert_text((55, 310), headings[1], fontsize=30)
    data = document.tobytes()
    document.close()
    return data


@pytest.mark.integration
@pytest.mark.skipif(
    os.getenv("RUN_API_ML_INTEGRATION") != "1",
    reason="Set RUN_API_ML_INTEGRATION=1 to run PaddleOCR and VLM validation through FastAPI.",
)
def test_fastapi_image_and_pdf_use_vlm_and_ocr_per_page(monkeypatch):
    pytest.importorskip("paddleocr")
    pytest.importorskip("paddle")

    preprocessing_calls = []
    ocr_results = []
    original_preprocess = image_preprocessing_service.preprocess_image
    original_ocr = ocr_service.extract_text

    def tracked_preprocess(image):
        preprocessing_calls.append(image.shape)
        return original_preprocess(image)

    def tracked_ocr(image):
        result = original_ocr(image)
        ocr_results.append(result)
        return result

    vlm_results = []

    def tracked_vlm(image, description, holder_name=""):
        result = QwenResult(
            available=True,
            detected_category="AADHAAR",
            detected_category_label="AADHAAR",
            description_match=True,
            structure_visible=True,
            quality_sufficient=True,
            printed_document=True,
            handwritten_paper=False,
            cropped=False,
            obstructed=False,
        )
        vlm_results.append(result)
        return result

    monkeypatch.setattr(image_preprocessing_service, "preprocess_image", tracked_preprocess)
    monkeypatch.setattr(ocr_service, "extract_text", tracked_ocr)
    monkeypatch.setattr(qwen_service, "analyze_with_qwen", tracked_vlm)

    image_success, image_data = cv2.imencode(".png", _synthetic_document_image())
    assert image_success
    image_response = client.post(
        "/api/validate-document",
        data={"description": "Aadhaar card", "holder_name": "Synthetic Test"},
        files={"file": ("synthetic.png", image_data.tobytes(), "image/png")},
    )

    assert image_response.status_code == 200
    image_payload = image_response.json()
    assert image_payload["checks"]["image_quality"] == "PASSED"
    assert image_payload["checks"]["ocr"] == "PASSED"
    assert image_payload["checks"]["vlm_analysis"] == "PASSED"
    assert ocr_results[0].available and ocr_results[0].lines
    assert 0.0 <= ocr_results[0].lines[0].confidence <= 1.0

    image_call_count = len(ocr_results)
    vlm_call_count = len(vlm_results)
    pdf_response = client.post(
        "/api/validate-document",
        data={"description": "Aadhaar card", "holder_name": "Synthetic Test"},
        files={
            "file": (
                "synthetic-multipage.pdf",
                _synthetic_multipage_pdf(),
                "application/pdf",
            )
        },
    )

    assert pdf_response.status_code == 200
    assert len(preprocessing_calls) == 3
    assert len(ocr_results) == image_call_count + 2
    assert all(result.available and result.lines for result in ocr_results)
    assert len(vlm_results) == vlm_call_count + 1
    first_pdf_ocr, second_pdf_ocr = ocr_results[-2:]
    first_text = " ".join(line.text.lower() for line in first_pdf_ocr.lines)
    second_text = " ".join(line.text.lower() for line in second_pdf_ocr.lines)
    assert "aadhaar" in first_text
    assert "permanent account number" in second_text
    assert first_text != second_text
    assert pdf_response.json()["result"] in {
        "YES",
        "NO",
        "UNABLE_TO_VERIFY",
    }

    health = client.get("/health/models").json()
    assert health["opencv"]["version"] == cv2.__version__
    assert health["pytorch"]["available"]
    assert health["paddlepaddle"]["version"] is not None
    assert health["paddleocr"]["version"] == "2.10.0"
    assert health["paddlepaddle"]["available"]
    assert health["paddleocr"]["available"]
    assert health["paddleocr"]["engine_initialized"]
    assert health["runtime"]["device"] == "cpu"
