import csv
import importlib.util
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pymupdf

from app.schemas.validation_schema import DocumentType
from app.services import (
    image_preprocessing_service,
    image_quality_service,
    ocr_service,
    visual_classifier_service,
)
from app.services.image_quality_service import QualityResult
from app.services.ocr_service import OCRLine, OCRResult
from app.services.visual_classifier_service import ClassifierResult


SCRIPT_PATH = (
    Path(__file__).parents[0]
    / "evaluation"
    / "scripts"
    / "run_evaluation.py"
)
SPEC = importlib.util.spec_from_file_location("run_evaluation", SCRIPT_PATH)
evaluation = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = evaluation
SPEC.loader.exec_module(evaluation)


def _write_png(path: Path, intensity: int) -> bytes:
    image = np.full((320, 480, 3), intensity, dtype=np.uint8)
    success, encoded = cv2.imencode(".png", image)
    assert success
    payload = encoded.tobytes()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(payload)
    return payload


def _write_manifest(path: Path, rows: list[dict[str, str]]) -> None:
    fields = [
        "filename",
        "expected_category",
        "expected_result",
        "description",
        "holder_name",
        "quality_category",
        "image_condition",
        "source_type",
        "notes",
    ]
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def test_evaluation_writes_results_and_compares_thresholds(tmp_path, monkeypatch):
    dataset = tmp_path / "dataset"
    aadhaar_bytes = _write_png(dataset / "aadhaar" / "synthetic-aadhaar.png", 40)
    pan_bytes = _write_png(dataset / "pan" / "synthetic-pan.png", 210)
    manifest = dataset / "manifest.csv"
    _write_manifest(
        manifest,
        [
            {
                "filename": "aadhaar/synthetic-aadhaar.png",
                "expected_category": "aadhaar",
                "expected_result": "YES",
                "description": "Aadhaar card",
                "holder_name": "Synthetic User",
                "quality_category": "clear",
                "image_condition": "synthetic_clear",
                "source_type": "synthetic",
                "notes": "No real document content",
            },
            {
                "filename": "pan/synthetic-pan.png",
                "expected_category": "pan",
                "expected_result": "NO",
                "description": "Aadhaar card",
                "holder_name": "Synthetic User",
                "quality_category": "clear",
                "image_condition": "synthetic_clear",
                "source_type": "synthetic",
                "notes": "",
            },
            {
                "filename": "voter/missing.png",
                "expected_category": "voter",
                "expected_result": "UNABLE_TO_VERIFY",
                "description": "Voter ID",
                "holder_name": "Synthetic User",
                "quality_category": "degraded",
                "image_condition": "synthetic_missing",
                "source_type": "synthetic",
                "notes": "",
            },
        ],
    )

    monkeypatch.setattr(image_preprocessing_service, "preprocess_image", lambda image: image)
    monkeypatch.setattr(
        image_quality_service,
        "analyze_quality",
        lambda image: QualityResult(True, 100, 480, 320, 125, 50, []),
    )

    def extract_text(image):
        if int(np.mean(image)) < 100:
            text = ["Aadhaar", "UIDAI", "Government of India", "Name: Synthetic User"]
        else:
            text = [
                "Permanent Account Number",
                "Income Tax Department",
                "Government of India",
            ]
        lines = [
            OCRLine(value, 0.99, [[10, y], [200, y], [200, y + 10], [10, y + 10]])
            for value, y in zip(text, (30, 100, 190, 260))
        ]
        return OCRResult(True, lines)

    monkeypatch.setattr(ocr_service, "extract_text", extract_text)

    def classify(image):
        if int(np.mean(image)) < 100:
            label, category = "aadhaar", "AADHAAR"
        else:
            label, category = "pan", "PAN"
        confidence = 0.7
        return ClassifierResult(
            True,
            label,
            category,
            confidence,
            confidence >= visual_classifier_service.settings.classifier_confidence_threshold,
        )

    monkeypatch.setattr(visual_classifier_service, "classify_document_image", classify)
    original_threshold = visual_classifier_service.settings.classifier_confidence_threshold
    results_dir = tmp_path / "results"
    original_aadhaar = aadhaar_bytes
    original_pan = pan_bytes

    exit_code = evaluation.main(
        [
            "--manifest",
            str(manifest),
            "--dataset-root",
            str(dataset),
            "--results-dir",
            str(results_dir),
            "--thresholds",
            "0.5,0.75",
        ]
    )
    result = json.loads((results_dir / "evaluation_results.json").read_text())

    assert exit_code == 0
    assert visual_classifier_service.settings.classifier_confidence_threshold == original_threshold
    assert (dataset / "aadhaar" / "synthetic-aadhaar.png").read_bytes() == original_aadhaar
    assert (dataset / "pan" / "synthetic-pan.png").read_bytes() == original_pan
    assert result["dataset_size"] == 3
    assert result["decision_metrics"]["error_count"] == 1
    assert result["decision_metrics"]["accuracy"] == 2 / 3
    assert result["category_classification"]["confusion_matrix"]["rows_actual_columns_predicted"][
        "aadhaar"
    ]["aadhaar"] == 1
    assert result["category_classification"]["macro_f1"] == 2 / 3
    assert result["category_classification"]["per_category"]["voter"]["f1"] == 0.0
    assert [row["threshold"] for row in result["threshold_comparison"]] == [
        0.5,
        0.75,
        original_threshold,
    ]
    assert result["threshold_comparison"][1]["uncertain_predictions"] == 1
    assert (
        result["threshold_comparison"][1]["correct_predictions"]
        + result["threshold_comparison"][1]["incorrect_predictions"]
        == result["threshold_comparison"][1]["prediction_count"]
    )
    assert (results_dir / "evaluation_results.csv").is_file()
    assert (results_dir / "predictions.csv").is_file()
    assert (results_dir / "metrics.json").is_file()
    assert (results_dir / "confusion_matrix.csv").is_file()
    assert (results_dir / "threshold_comparison.csv").is_file()
    report = (results_dir / "evaluation_report.md").read_text(encoding="utf-8")
    assert "False-positive examples" in report
    assert "UNABLE_TO_VERIFY" in report
    saved_json = json.loads((results_dir / "evaluation_results.json").read_text())
    assert len(saved_json["records"]) == 3
    assert saved_json["records"][2]["prediction"] == "ERROR"
    assert saved_json["records"][0]["classifier_confidence"] == 0.7
    assert saved_json["records"][0]["ocr_evidence_status"] == "PASSED"
    assert saved_json["records"][0]["image_quality_status"] == "PASSED"
    page_evidence = json.loads(saved_json["records"][0]["page_evidence"])
    assert page_evidence[0]["yolo_category"] == "aadhaar"
    assert saved_json["quality_category_metrics"]["clear"]["sample_count"] == 2
    assert saved_json["quality_category_metrics"]["degraded"]["sample_count"] == 1
    assert "false_positive_rate" in saved_json["decision_metrics"]
    assert "false_negative_rate" in saved_json["decision_metrics"]


def test_empty_dataset_report_does_not_invent_metrics(tmp_path):
    manifest = tmp_path / "manifest.csv"
    _write_manifest(manifest, [])
    results = evaluation.run_evaluation(
        manifest, tmp_path, tmp_path / "results", [0.5]
    )
    report = (tmp_path / "results" / "evaluation_report.md").read_text()
    assert results["dataset_size"] == 0
    assert results["decision_metrics"]["accuracy"] is None
    assert results["category_classification"]["macro_f1"] is None
    assert results["decision_metrics"]["per_decision_class"]["YES"]["f1"] is None
    assert results["category_classification"]["per_category"]["aadhaar"]["f1"] is None
    assert "not available" in report.lower()
    assert "0.0000" not in report


def test_category_metrics_count_each_document_once_across_multiple_descriptions():
    base = {
        "filename": "aadhaar/sample-001.jpg",
        "sample_id": "S0001",
        "expected_category": "aadhaar",
        "classifier_category": "aadhaar",
    }
    result = evaluation._category_metrics(
        [
            {**base, "expected_result": "YES"},
            {**base, "sample_id": "S0002", "expected_result": "NO"},
        ]
    )
    assert result["sample_count"] == 1
    assert result["correct_count"] == 1
    assert (
        result["confusion_matrix"]["rows_actual_columns_predicted"]["aadhaar"][
            "aadhaar"
        ]
        == 1
    )


def test_evaluation_rejects_dataset_path_traversal(tmp_path):
    try:
        evaluation._sample_path(tmp_path, "../outside.png")
    except ValueError as error:
        assert "inside the dataset directory" in str(error)
    else:
        raise AssertionError("path traversal must be rejected")


def test_evaluator_keeps_multipage_classifier_and_ocr_evidence_page_local(
    tmp_path, monkeypatch
):
    dataset = tmp_path / "dataset"
    sample_path = dataset / "pdf" / "mixed-pages.pdf"
    sample_path.parent.mkdir(parents=True)
    document = pymupdf.open()
    for headings in (
        ("Aadhaar", "UIDAI", "Government of India"),
        ("Permanent Account Number", "Income Tax Department", "Government of India"),
    ):
        page = document.new_page(width=700, height=450)
        page.draw_rect(pymupdf.Rect(20, 20, 680, 430), color=(0, 0, 0), width=3)
        for index, text in enumerate(headings):
            page.insert_text((55, 120 + index * 90), text, fontsize=28)
    sample_path.write_bytes(document.tobytes())
    document.close()

    monkeypatch.setattr(
        image_quality_service,
        "analyze_quality",
        lambda image: QualityResult(True, 100, image.shape[1], image.shape[0], 125, 50, []),
    )
    headings = [
        ["Aadhaar", "UIDAI", "Government of India"],
        [
            "Permanent Account Number",
            "Income Tax Department",
            "Government of India",
        ],
    ]
    ocr_index = 0
    classifier_index = 0

    def extract_text(_image):
        nonlocal ocr_index
        text = headings[ocr_index]
        ocr_index += 1
        lines = [
            OCRLine(
                value,
                0.99,
                [[20, y], [400, y], [400, y + 30], [20, y + 30]],
            )
            for value, y in zip(text, (70, 180, 290))
        ]
        return OCRResult(True, lines)

    def classify(_image):
        nonlocal classifier_index
        label, category = (
            ("aadhaar", "AADHAAR")
            if classifier_index == 0
            else ("pan", "PAN")
        )
        classifier_index += 1
        return ClassifierResult(True, label, category, 0.99, True)

    monkeypatch.setattr(ocr_service, "extract_text", extract_text)
    monkeypatch.setattr(visual_classifier_service, "classify_document_image", classify)

    with evaluation.TestClient(evaluation.app) as client:
        result = evaluation._evaluate_sample(
            client,
            {
                "filename": "pdf/mixed-pages.pdf",
                "expected_category": "mixed",
                "expected_result": "YES",
                "description": "PAN card",
                "holder_name": "Synthetic User",
                "quality_category": "clear",
                "image_condition": "multi_page_mixed",
                "source_type": "synthetic",
                "notes": "",
            },
            dataset,
            sample_id=1,
        )

    assert result["prediction"] in ("YES", "UNABLE_TO_VERIFY", "NO")
    assert result["classifier_category"] == "MULTIPLE"
    page_evidence = json.loads(result["page_evidence"])
    assert [page["yolo_category"] for page in page_evidence] == ["aadhaar", "pan"]
    assert [page["page"] for page in page_evidence] == [1, 2]
    assert set(page_evidence[0]) == {
        "page",
        "image_quality",
        "ocr",
        "yolo_category",
        "yolo_confidence",
    }
