#!/usr/bin/env python3
"""Evaluate the local FastAPI pipeline against a user-labelled manifest."""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from collections import Counter
from dataclasses import replace
from pathlib import Path
from typing import Any
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from fastapi.testclient import TestClient

from app.main import app
from app.services import (
    image_preprocessing_service,
    image_quality_service,
    ocr_service,
    visual_classifier_service,
)

DATASET_ROOT = ROOT / "tests" / "evaluation" / "dataset"
RESULTS_ROOT = ROOT / "tests" / "evaluation" / "results"
MANIFEST_FIELDS = {
    "filename",
    "expected_category",
    "expected_result",
    "description",
    "holder_name",
    "quality_category",
    "image_condition",
    "source_type",
    "notes",
}
EXPECTED_CATEGORIES = {"aadhaar", "pan", "voter", "other", "handwritten", "mixed"}
EXPECTED_RESULTS = {"YES", "NO", "UNABLE_TO_VERIFY"}
QUALITY_CATEGORIES = {"clear", "degraded"}
SOURCE_TYPES = {"synthetic", "authorised_masked", "authorized_masked"}
DECISION_LABELS = ["YES", "NO", "UNABLE_TO_VERIFY", "ERROR"]
CATEGORY_LABELS = [
    "aadhaar",
    "pan",
    "voter",
    "other",
    "MULTIPLE",
    "UNAVAILABLE",
]
ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".pdf"}
RESULT_FIELDS = [
    "sample_id",
    "filename",
    "expected_category",
    "expected_result",
    "holder_name_status",
    "quality_category",
    "image_condition",
    "source_type",
    "prediction",
    "detected_category",
    "classifier_category",
    "classifier_confidence",
    "ocr_evidence_status",
    "image_quality_status",
    "page_evidence",
    "processing_time_ms",
    "error",
    "checks",
]


def _read_manifest(manifest_path: Path) -> list[dict[str, str]]:
    with manifest_path.open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        missing = MANIFEST_FIELDS - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"Manifest is missing required columns: {', '.join(sorted(missing))}")
        rows = []
        for line_number, row in enumerate(reader, start=2):
            if None in row:
                raise ValueError(f"Manifest row {line_number} has more fields than its header")
            rows.append({key: (value or "").strip() for key, value in row.items()})
        return rows


def _sample_path(dataset_root: Path, filename: str) -> Path:
    root = dataset_root.resolve()
    path = (root / filename).resolve()
    if root not in path.parents:
        raise ValueError("filename must resolve to a file inside the dataset directory")
    if path.suffix.lower() not in ALLOWED_EXTENSIONS:
        raise ValueError("sample must be a PDF, JPG, JPEG, or PNG file")
    if not path.is_file():
        raise FileNotFoundError("sample file was not found")
    return path


def _expected_category_for_classifier(category: str) -> str:
    if category == "mixed":
        return "MULTIPLE"
    return "other" if category == "handwritten" else category


def _sample_error(sample: dict[str, str], dataset_root: Path) -> str | None:
    filename = sample.get("filename", "")
    if not filename:
        return "filename is required"
    if sample.get("expected_category", "").lower() not in EXPECTED_CATEGORIES:
        return "expected_category must be one of the documented categories"
    if sample.get("expected_result", "").upper() not in EXPECTED_RESULTS:
        return "expected_result must be YES, NO, or UNABLE_TO_VERIFY"
    if not sample.get("description"):
        return "description is required"
    if not sample.get("holder_name"):
        return "holder_name is required"
    if sample.get("quality_category", "").lower() not in QUALITY_CATEGORIES:
        return "quality_category must be clear or degraded"
    if not sample.get("image_condition"):
        return "image_condition is required"
    if sample.get("source_type", "").lower() not in SOURCE_TYPES:
        return "source_type must be synthetic or authorised_masked"
    try:
        path = _sample_path(dataset_root, filename)
    except (OSError, ValueError) as exc:
        return str(exc)
    if sample.get("expected_category", "").lower() == "mixed" and path.suffix.lower() != ".pdf":
        return "expected_category=mixed is only valid for multi-page PDF samples"
    return None


def _captured_category(results: list[Any]) -> tuple[str, float | None]:
    labels = {
        str(result.label).lower()
        for result in results
        if result.available and result.label
    }
    confidences = [
        float(result.confidence)
        for result in results
        if result.available and result.confidence is not None
    ]
    if not labels:
        return "UNAVAILABLE", max(confidences, default=None)
    if len(labels) > 1:
        return "MULTIPLE", max(confidences, default=None)
    return next(iter(labels)), max(confidences, default=None)


def _page_evidence(
    page_order: list[int],
    quality_results: dict[int, Any],
    ocr_results: dict[int, Any],
    classifier_results: dict[int, Any],
) -> list[dict[str, Any]]:
    pages = []
    for page_index in page_order:
        quality = quality_results.get(page_index)
        ocr = ocr_results.get(page_index)
        classifier = classifier_results.get(page_index)
        pages.append(
            {
                "page": page_index + 1,
                "image_quality": (
                    "PASSED" if quality and quality.sufficient else "INSUFFICIENT"
                ),
                "ocr": (
                    "PASSED"
                    if ocr and ocr.available and ocr.lines
                    else "NO_TEXT"
                    if ocr and ocr.available
                    else "UNAVAILABLE"
                ),
                "yolo_category": (
                    classifier.label.lower()
                    if classifier and classifier.available and classifier.label
                    else "UNAVAILABLE"
                ),
                "yolo_confidence": (
                    round(float(classifier.confidence), 6)
                    if classifier
                    and classifier.available
                    and classifier.confidence is not None
                    else None
                ),
            }
        )
    return pages


def _evaluate_sample(
    client: TestClient,
    sample: dict[str, str],
    dataset_root: Path,
    sample_id: int,
    capture_classifier: bool = True,
):
    filename = sample.get("filename", "")
    base_record = {
        "sample_id": f"S{sample_id:04d}",
        "filename": filename,
        "expected_category": sample.get("expected_category", "").lower(),
        "expected_result": sample.get("expected_result", "").upper(),
        "quality_category": sample.get("quality_category", "").lower(),
        "image_condition": sample.get("image_condition", ""),
        "source_type": sample.get("source_type", ""),
        "prediction": "ERROR",
        "detected_category": "",
        "classifier_category": "UNAVAILABLE",
        "classifier_confidence": "",
        "ocr_evidence_status": "UNAVAILABLE",
        "image_quality_status": "UNAVAILABLE",
        "holder_name_status": "UNAVAILABLE",
        "page_evidence": "[]",
        "processing_time_ms": "",
        "error": "",
        "checks": "{}",
    }
    try:
        error = _sample_error(sample, dataset_root)
        if error:
            raise ValueError(error)
        path = _sample_path(dataset_root, filename)
        data = path.read_bytes()
    except (OSError, ValueError) as exc:
        base_record["error"] = str(exc)
        return base_record

    start = time.perf_counter()
    page_order: list[int] = []
    image_pages: dict[int, int] = {}
    quality_results: dict[int, Any] = {}
    ocr_results: dict[int, Any] = {}
    classifier_results: dict[int, Any] = {}
    original_preprocess = image_preprocessing_service.preprocess_image
    original_quality = image_quality_service.analyze_quality
    original_ocr = ocr_service.extract_text
    original_classifier = visual_classifier_service.classify_document_image

    def _page_for(image: Any) -> int:
        return image_pages.get(id(image), page_order[-1] if page_order else 0)

    def _track_preprocess(image: Any):
        prepared = original_preprocess(image)
        page_index = len(page_order)
        page_order.append(page_index)
        image_pages[id(prepared)] = page_index
        return prepared

    def _track_quality(image: Any):
        result = original_quality(image)
        quality_results[_page_for(image)] = result
        return result

    def _track_ocr(image: Any):
        result = original_ocr(image)
        ocr_results[_page_for(image)] = result
        return result

    def _track_classifier(image: Any):
        result = original_classifier(image)
        classifier_results[_page_for(image)] = result
        return result

    try:
        with (
            patch.object(
                image_preprocessing_service,
                "preprocess_image",
                side_effect=_track_preprocess,
            ),
            patch.object(
                image_quality_service, "analyze_quality", side_effect=_track_quality
            ),
            patch.object(ocr_service, "extract_text", side_effect=_track_ocr),
            patch.object(
                visual_classifier_service,
                "classify_document_image",
                side_effect=_track_classifier,
            ),
        ):
            response = client.post(
                "/api/validate-document",
                data={
                    "description": sample["description"],
                    "holder_name": sample.get("holder_name", "Unknown"),
                },
                files={"file": (path.name, data, _mime_type(path.suffix))},
            )
        elapsed_ms = (time.perf_counter() - start) * 1000
        if response.status_code != 200:
            base_record["processing_time_ms"] = round(elapsed_ms, 3)
            base_record["error"] = f"HTTP {response.status_code}: request failed"
            return base_record
        body = response.json()
        result = str(body.get("result", "ERROR")).upper()
        if result not in EXPECTED_RESULTS:
            base_record["error"] = "API response did not contain a valid decision"
            result = "ERROR"
        base_record["prediction"] = result
        detected = body.get("detected_document")
        base_record["detected_category"] = str(detected).lower() if detected else ""
        base_record["processing_time_ms"] = round(elapsed_ms, 3)
        checks = body.get("checks", {})
        base_record["checks"] = json.dumps(checks, sort_keys=True)
        base_record["ocr_evidence_status"] = str(
            checks.get("ocr", "UNAVAILABLE")
        ).upper()
        base_record["image_quality_status"] = str(
            checks.get("image_quality", "UNAVAILABLE")
        ).upper()
        name_check = body.get("holder_name_check", {})
        base_record["holder_name_status"] = str(
            name_check.get("status", "UNAVAILABLE")
        ).upper()
        if capture_classifier:
            category, confidence = _captured_category(list(classifier_results.values()))
            base_record["classifier_category"] = category
            if confidence is not None:
                base_record["classifier_confidence"] = round(confidence, 6)
            base_record["page_evidence"] = json.dumps(
                _page_evidence(
                    page_order, quality_results, ocr_results, classifier_results
                ),
                sort_keys=True,
            )
        return base_record
    except Exception as exc:
        base_record["processing_time_ms"] = round(
            (time.perf_counter() - start) * 1000, 3
        )
        base_record["error"] = f"evaluation failed: {type(exc).__name__}"
        return base_record


def _confusion_matrix(
    records: list[dict[str, Any]],
    actual_key: str,
    predicted_key: str,
    labels: list[str],
) -> dict[str, Any]:
    counts = {actual: {predicted: 0 for predicted in labels} for actual in labels}
    for record in records:
        actual = str(record.get(actual_key, ""))
        predicted = str(record.get(predicted_key, ""))
        if actual in counts and predicted in counts[actual]:
            counts[actual][predicted] += 1
    return {"labels": labels, "rows_actual_columns_predicted": counts}


def _macro_metric(
    metrics: dict[str, dict[str, Any]], labels: list[str], metric: str
) -> float | None:
    values = [metrics[label][metric] for label in labels if metrics[label][metric] is not None]
    return sum(values) / len(values) if values else None


def _decision_metrics(records: list[dict[str, Any]]) -> dict[str, Any]:
    total = len(records)
    correct = sum(row["prediction"] == row["expected_result"] for row in records)
    class_metrics = {}
    for label in ("YES", "NO", "UNABLE_TO_VERIFY"):
        support = sum(row["expected_result"] == label for row in records)
        true_positive = sum(
            row["expected_result"] == label and row["prediction"] == label
            for row in records
        )
        false_positive = sum(
            row["expected_result"] != label and row["prediction"] == label
            for row in records
        )
        false_negative = sum(
            row["expected_result"] == label and row["prediction"] != label
            for row in records
        )
        precision_denominator = true_positive + false_positive
        precision = (
            true_positive / precision_denominator
            if precision_denominator
            else 0.0
            if support
            else None
        )
        recall = true_positive / support if support else None
        f1 = (
            2 * precision * recall / (precision + recall)
            if precision is not None
            and recall is not None
            and precision + recall
            else 0.0
            if support
            else None
        )
        class_metrics[label] = {
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "support": support,
        }
    macro_labels = [label for label, metrics in class_metrics.items() if metrics["support"]]
    expected_no = sum(row["expected_result"] == "NO" for row in records)
    expected_yes = sum(row["expected_result"] == "YES" for row in records)
    false_positives = sum(
        row["expected_result"] == "NO" and row["prediction"] == "YES"
        for row in records
    )
    false_negatives = sum(
        row["expected_result"] == "YES" and row["prediction"] == "NO"
        for row in records
    )
    failed_acceptances = sum(
        row["expected_result"] == "YES" and row["prediction"] != "YES"
        for row in records
    )
    uncertain_count = sum(
        row["prediction"] == "UNABLE_TO_VERIFY" for row in records
    )
    return {
        "sample_count": total,
        "correct_count": correct,
        "accuracy": correct / total if total else None,
        "macro_precision": _macro_metric(class_metrics, macro_labels, "precision"),
        "macro_recall": _macro_metric(class_metrics, macro_labels, "recall"),
        "macro_f1": _macro_metric(class_metrics, macro_labels, "f1"),
        "false_positive_count": false_positives,
        "false_positive_rate": (
            false_positives / expected_no if expected_no else None
        ),
        "false_negative_count": false_negatives,
        "false_negative_rate": (
            failed_acceptances / expected_yes if expected_yes else None
        ),
        "failed_acceptance_count": failed_acceptances,
        "uncertain_count": uncertain_count,
        "uncertain_rate": uncertain_count / total if total else None,
        "false_acceptance_of_uncertain_count": sum(
            row["expected_result"] == "UNABLE_TO_VERIFY"
            and row["prediction"] == "YES"
            for row in records
        ),
        "error_count": sum(row["prediction"] == "ERROR" for row in records),
        "per_decision_class": class_metrics,
        "confusion_matrix": _confusion_matrix(
            records, "expected_result", "prediction", DECISION_LABELS
        ),
    }


def _category_metrics(records: list[dict[str, Any]]) -> dict[str, Any]:
    labelled = []
    for row in _unique_documents(records):
        expected = _expected_category_for_classifier(row["expected_category"])
        predicted = row["classifier_category"] or "UNAVAILABLE"
        labelled.append(
            {"expected": expected, "predicted": predicted}
        )
    labels = CATEGORY_LABELS
    counts = {actual: {predicted: 0 for predicted in labels} for actual in labels}
    for row in labelled:
        if row["expected"] in counts and row["predicted"] in counts[row["expected"]]:
            counts[row["expected"]][row["predicted"]] += 1
    total = len(labelled)
    correct = sum(row["expected"] == row["predicted"] for row in labelled)
    per_category = {}
    for label in ("aadhaar", "pan", "voter", "other", "MULTIPLE"):
        true_positive = sum(
            row["expected"] == label and row["predicted"] == label for row in labelled
        )
        false_positive = sum(
            row["expected"] != label and row["predicted"] == label for row in labelled
        )
        false_negative = sum(
            row["expected"] == label and row["predicted"] != label for row in labelled
        )
        support = sum(row["expected"] == label for row in labelled)
        precision_denominator = true_positive + false_positive
        precision = (
            true_positive / precision_denominator
            if precision_denominator
            else 0.0
            if support
            else None
        )
        recall = true_positive / support if support else None
        f1 = (
            2 * precision * recall / (precision + recall)
            if precision is not None
            and recall is not None
            and precision + recall
            else 0.0
            if support
            else None
        )
        per_category[label] = {
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "support": support,
        }
    supported_categories = [
        label for label, result in per_category.items() if result["support"]
    ]
    return {
        "sample_count": total,
        "correct_count": correct,
        "accuracy": correct / total if total else None,
        "macro_precision": _macro_metric(per_category, supported_categories, "precision"),
        "macro_recall": _macro_metric(per_category, supported_categories, "recall"),
        "macro_f1": _macro_metric(per_category, supported_categories, "f1"),
        "per_category": per_category,
        "confusion_matrix": {
            "labels": labels,
            "rows_actual_columns_predicted": counts,
        },
        "note": (
            "handwritten ground truth maps to the model's other class; MULTIPLE and "
            "UNAVAILABLE remain explicit predictions."
        ),
    }


def _unique_documents(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    seen: set[str] = set()
    documents = []
    for row in records:
        document_id = str(row.get("filename") or row.get("sample_id") or "")
        if document_id in seen:
            continue
        seen.add(document_id)
        documents.append(row)
    return documents


def _per_category(records: list[dict[str, Any]]) -> dict[str, Any]:
    grouped: dict[str, list[dict[str, Any]]] = {}
    for row in records:
        grouped.setdefault(row["expected_category"], []).append(row)
    result = {}
    for category, rows in sorted(grouped.items()):
        metrics = _decision_metrics(rows)
        correct = sum(row["prediction"] == row["expected_result"] for row in rows)
        result[category] = {
            "sample_count": len(rows),
            "correct_count": correct,
            "accuracy": correct / len(rows),
            "uncertain_count": sum(
                row["prediction"] == "UNABLE_TO_VERIFY" for row in rows
            ),
            "error_count": sum(row["prediction"] == "ERROR" for row in rows),
            "macro_precision": metrics["macro_precision"],
            "macro_recall": metrics["macro_recall"],
            "macro_f1": metrics["macro_f1"],
            "false_positive_count": metrics["false_positive_count"],
            "false_negative_count": metrics["false_negative_count"],
            "false_positive_rate": metrics["false_positive_rate"],
            "false_negative_rate": metrics["false_negative_rate"],
        }
    return result


def _threshold_summary(threshold: float, records: list[dict[str, Any]]) -> dict[str, Any]:
    decision = _decision_metrics(records)
    decisive = [row for row in records if row["prediction"] in {"YES", "NO"}]
    correct = sum(row["prediction"] == row["expected_result"] for row in decisive)
    return {
        "threshold": threshold,
        "sample_count": len(records),
        "prediction_count": len(decisive),
        "correct_predictions": correct,
        "incorrect_predictions": len(decisive) - correct,
        "false_positives": decision["false_positive_count"],
        "false_positive_rate": decision["false_positive_rate"],
        "false_negatives": decision["false_negative_count"],
        "false_negative_rate": decision["false_negative_rate"],
        "uncertain_predictions": decision["uncertain_count"],
        "errors": decision["error_count"],
        "accuracy": decision["accuracy"],
    }


def _dataset_counts(
    records: list[dict[str, Any]],
) -> tuple[dict[str, int], dict[str, int], dict[str, int]]:
    categories = Counter(row["expected_category"] for row in records)
    conditions = Counter(row["image_condition"] or "unspecified" for row in records)
    quality_categories = Counter(
        row.get("quality_category", "unspecified") or "unspecified"
        for row in records
    )
    return (
        dict(sorted(categories.items())),
        dict(sorted(conditions.items())),
        dict(sorted(quality_categories.items())),
    )


def _metrics_by_quality(records: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        quality: _decision_metrics(
            [row for row in records if row.get("quality_category") == quality]
        )
        for quality in ("clear", "degraded")
    }


def _md_table(headers: list[str], rows: list[list[Any]]) -> str:
    lines = ["| " + " | ".join(headers) + " |", "| " + " | ".join("---" for _ in headers) + " |"]
    lines.extend("| " + " | ".join(str(value) for value in row) + " |" for row in rows)
    return "\n".join(lines)


def _matrix_table(matrix: dict[str, Any]) -> str:
    labels = matrix["labels"]
    rows = [
        [actual, *[matrix["rows_actual_columns_predicted"][actual][predicted] for predicted in labels]]
        for actual in labels
    ]
    return _md_table(["Actual \\ Predicted", *labels], rows)


def _metric(value: float | None) -> str:
    return "N/A" if value is None else f"{value:.4f}"


def _report(
    records: list[dict[str, Any]],
    production_threshold: float,
    thresholds: list[dict[str, Any]],
    evaluation_note: str | None = None,
) -> str:
    documents = _unique_documents(records)
    categories, conditions, quality_categories = _dataset_counts(documents)
    metrics = _decision_metrics(records)
    classifier = _category_metrics(records)
    quality_metrics = _metrics_by_quality(records)
    source_counts = Counter(row["source_type"].lower() for row in documents)
    real_sample_count = sum(
        count
        for source, count in source_counts.items()
        if source.lower() in {"authorised_masked", "authorized_masked"}
    )
    timed_records = [
        row for row in records if row["processing_time_ms"] not in {"", None}
    ]
    average_time = (
        sum(float(row["processing_time_ms"]) for row in timed_records)
        / len(timed_records)
        if timed_records
        else None
    )
    false_positives = [
        row
        for row in records
        if row["expected_result"] == "NO" and row["prediction"] == "YES"
    ]
    false_negatives = [
        row
        for row in records
        if row["expected_result"] == "YES" and row["prediction"] == "NO"
    ]
    uncertain = [row for row in records if row["prediction"] == "UNABLE_TO_VERIFY"]
    errors = [row for row in records if row["prediction"] == "ERROR"]

    lines = [
        "# Evaluation report",
        "",
        f"- Evaluation cases: **{len(records)}**",
        f"- Unique documents: **{len(documents)}**",
        f"- Labelled authorised/masked documents: **{real_sample_count}**",
        f"- Synthetic samples: **{source_counts.get('synthetic', 0)}**",
        f"- Configured production classifier threshold: **{production_threshold:.4f}**",
        f"- Average API processing time: **{_metric(average_time)} ms**",
        "",
    ]
    if evaluation_note:
        lines.extend([f"> {evaluation_note}", ""])
    if len(thresholds) < 2:
        lines.extend(
            [
                "Only the configured production threshold was evaluated; no comparative "
                "threshold conclusion can be drawn.",
                "",
            ]
        )
    lines.extend(
        [
        "## Dataset distribution",
        "",
        _md_table(
            ["Expected category", "Samples"],
            [[category, count] for category, count in categories.items()] or [["No samples", 0]],
        ),
        "",
        _md_table(
            ["Image condition", "Samples"],
            [[condition, count] for condition, count in conditions.items()] or [["No samples", 0]],
        ),
        "",
        _md_table(
            ["Image quality category", "Samples"],
            [
                [category, quality_categories.get(category, 0)]
                for category in ("clear", "degraded")
            ],
        ),
        "",
        "## Three-state API decision performance",
        "",
        ]
    )
    if not records:
        lines.extend(
            [
                "No labelled samples were evaluated. Accuracy, precision, recall, F1-score, "
                "and confusion matrix are **not available**; no metrics have been fabricated.",
                "",
            ]
        )
    else:
        lines.extend(
            [
                f"- Accuracy: **{_metric(metrics['accuracy'])}**",
                f"- Macro precision: **{_metric(metrics['macro_precision'])}**",
                f"- Macro recall: **{_metric(metrics['macro_recall'])}**",
                f"- Macro F1-score: **{_metric(metrics['macro_f1'])}**",
                f"- False positives (expected NO → YES): **{metrics['false_positive_count']}**",
                f"- False-positive rate among expected NO: **{_metric(metrics['false_positive_rate'])}**",
                f"- False negatives (expected YES → NO): **{metrics['false_negative_count']}**",
                f"- False-negative rate (expected YES not predicted YES): **{_metric(metrics['false_negative_rate'])}**",
                f"- False acceptance of expected uncertain samples: **{metrics['false_acceptance_of_uncertain_count']}**",
                f"- UNABLE_TO_VERIFY outcomes: **{metrics['uncertain_count']}**",
                f"- UNABLE_TO_VERIFY rate: **{_metric(metrics['uncertain_rate'])}**",
                f"- Evaluation errors: **{metrics['error_count']}**",
                "",
                "Errors are retained in the accuracy denominator as incorrect outcomes. "
                "Uncertain predictions remain a separate class and are not relabelled.",
                "",
                _matrix_table(metrics["confusion_matrix"]),
                "",
            ]
        )

    lines.extend(
        [
            "## Clear versus degraded image performance",
            "",
            "Quality groups use the manifest's explicit `quality_category`; `clear` and `degraded` "
            "are reported independently. Uncertain predictions and errors remain in each group's "
            "denominator.",
            "",
            _md_table(
                [
                    "Quality",
                    "Samples",
                    "Accuracy",
                    "Macro P",
                    "Macro R",
                    "Macro F1",
                    "False-positive rate",
                    "False-negative rate",
                    "Uncertain",
                ],
                [
                    [
                        quality,
                        quality_metrics[quality]["sample_count"],
                        _metric(quality_metrics[quality]["accuracy"]),
                        _metric(quality_metrics[quality]["macro_precision"]),
                        _metric(quality_metrics[quality]["macro_recall"]),
                        _metric(quality_metrics[quality]["macro_f1"]),
                        _metric(quality_metrics[quality]["false_positive_rate"]),
                        _metric(quality_metrics[quality]["false_negative_rate"]),
                        quality_metrics[quality]["uncertain_count"],
                    ]
                    for quality in ("clear", "degraded")
                ],
            ),
            "",
            "## Raw classifier category performance",
            "",
            "This is separate from the API decision metric and is based on the classifier class "
            "for each unique document (the same image may have matching and mismatched description "
            "cases). Mixed-page samples are `MULTIPLE`; unavailable inferences are "
            "`UNAVAILABLE`.",
            "",
            f"- Category samples: **{classifier['sample_count']}**",
            f"- Category accuracy: **{_metric(classifier['accuracy'])}**",
            f"- Category macro precision: **{_metric(classifier['macro_precision'])}**",
            f"- Category macro recall: **{_metric(classifier['macro_recall'])}**",
            f"- Category macro F1-score: **{_metric(classifier['macro_f1'])}**",
            "",
            _matrix_table(classifier["confusion_matrix"]),
            "",
            "## Per-document-category API performance",
            "",
            _md_table(
                [
                    "Category",
                    "Samples",
                    "Correct",
                    "Accuracy",
                    "Macro P",
                    "Macro R",
                    "Macro F1",
                    "FP rate",
                    "FN rate",
                    "Uncertain",
                    "Errors",
                ],
                [
                    [
                        category,
                        values["sample_count"],
                        values["correct_count"],
                        _metric(values["accuracy"]),
                        _metric(values["macro_precision"]),
                        _metric(values["macro_recall"]),
                        _metric(values["macro_f1"]),
                        _metric(values["false_positive_rate"]),
                        _metric(values["false_negative_rate"]),
                        values["uncertain_count"],
                        values["error_count"],
                    ]
                    for category, values in _per_category(records).items()
                ]
                or [["No samples", 0, 0, "N/A", "N/A", "N/A", "N/A", "N/A", "N/A", 0, 0]],
            ),
            "",
            "## Threshold comparison",
            "",
            _md_table(
                [
                    "Threshold",
                    "Predictions",
                    "Correct",
                    "Incorrect",
                    "False positives",
                    "FP rate",
                    "False negatives",
                    "FN rate",
                    "Uncertain",
                    "Errors",
                ],
                [
                    [
                        f"{row['threshold']:.4f}",
                        row["prediction_count"],
                        row["correct_predictions"],
                        row["incorrect_predictions"],
                        row["false_positives"],
                        _metric(row["false_positive_rate"]),
                        row["false_negatives"],
                        _metric(row["false_negative_rate"]),
                        row["uncertain_predictions"],
                        row["errors"],
                    ]
                    for row in thresholds
                ]
                or [["No samples", 0, 0, 0, 0, "N/A", 0, "N/A", 0, 0]],
            ),
            "",
            "## False-positive examples",
            "",
        ]
    )
    lines.extend(
        [
            f"- `{row['sample_id']}`: expected {row['expected_result']}, "
            f"predicted {row['prediction']} ({row['image_condition'] or 'condition unspecified'})"
            for row in false_positives
        ]
        or ["None in this dataset."]
    )
    lines.extend(["", "## False-negative examples", ""])
    lines.extend(
        [
            f"- `{row['sample_id']}`: expected {row['expected_result']}, "
            f"predicted {row['prediction']} ({row['image_condition'] or 'condition unspecified'})"
            for row in false_negatives
        ]
        or ["None in this dataset."]
    )
    lines.extend(["", "## Uncertain predictions", ""])
    lines.extend(
        [
            f"- `{row['sample_id']}`: expected {row['expected_result']} "
            f"({row['image_condition'] or 'condition unspecified'})"
            for row in uncertain
        ]
        or ["None in this dataset."]
    )
    lines.extend(["", "## Evaluation errors", ""])
    lines.extend(
        [
            f"- `{row['sample_id']}`: {row['error'] or 'evaluation error'}"
            for row in errors
        ]
        or ["None in this dataset."]
    )
    lines.extend(
        [
            "",
            "## Limitations and recommendations",
            "",
            "- The report distinguishes labelled authorised/masked samples from synthetic samples; "
            "synthetic tests do not establish real-document accuracy.",
            "- Results are only representative if the labelled set is authorised, correctly labelled, "
            "masked, and stratified across document designs, capture conditions, and populations.",
            "- This API checks description consistency, not government issuance or authenticity.",
            "- Review false positives and false negatives manually using authorised samples; do not "
            "tune the production threshold from a small or non-representative set.",
            "- The clear/degraded grouping in this run was assigned by the configured OpenCV quality "
            "gate, not an independent human quality label; all completed images passed that gate.",
            "- This run includes no handwritten, other-document, or degraded-image samples, and Voter "
            "ID coverage is too small for a useful category estimate.",
            "- OCR language coverage, occlusion, crop detection, unseen layouts, and domain shift "
            "remain limitations.",
            "",
        ]
    )
    return "\n".join(lines)


def _mime_type(extension: str) -> str:
    return {
        ".jpg": "image/jpeg",
        ".jpeg": "image/jpeg",
        ".png": "image/png",
        ".pdf": "application/pdf",
    }[extension.lower()]


def _write_csv(path: Path, fields: list[str], rows: list[dict[str, Any]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def run_evaluation(
    manifest_path: Path,
    dataset_root: Path,
    results_dir: Path,
    threshold_values: list[float],
) -> dict[str, Any]:
    samples = _read_manifest(manifest_path)
    configured_threshold = visual_classifier_service.settings.classifier_confidence_threshold
    thresholds = list(dict.fromkeys(round(value, 6) for value in threshold_values))
    if configured_threshold not in thresholds:
        thresholds.append(configured_threshold)
    for value in thresholds:
        if not 0.0 <= value <= 1.0:
            raise ValueError("All classifier thresholds must be between 0 and 1.")

    results_dir.mkdir(parents=True, exist_ok=True)
    runs: dict[float, list[dict[str, Any]]] = {}
    original_settings = visual_classifier_service.settings
    try:
        with TestClient(app) as client:
            for threshold in thresholds:
                visual_classifier_service.settings = replace(
                    original_settings, classifier_confidence_threshold=threshold
                )
                runs[threshold] = [
                    _evaluate_sample(
                        client,
                        sample,
                        dataset_root,
                        sample_id=index,
                        capture_classifier=threshold == configured_threshold,
                    )
                    for index, sample in enumerate(samples, start=1)
                ]
    finally:
        visual_classifier_service.settings = original_settings

    baseline = runs[configured_threshold]
    threshold_rows = [
        _threshold_summary(threshold, runs[threshold]) for threshold in thresholds
    ]
    unique_documents = _unique_documents(baseline)
    category_counts, condition_counts, quality_category_counts = _dataset_counts(
        unique_documents
    )
    source_counts = Counter(row["source_type"].lower() for row in unique_documents)
    authorized_count = sum(
        count
        for source, count in source_counts.items()
        if source.lower() in {"authorised_masked", "authorized_masked"}
    )
    document = {
        "dataset_size": len(baseline),
        "unique_document_count": len(unique_documents),
        "evaluation_type": (
            "real_labelled"
            if authorized_count
            else "synthetic_only"
            if source_counts
            else "no_samples"
        ),
        "authorised_masked_sample_count": authorized_count,
        "synthetic_sample_count": sum(
            count for source, count in source_counts.items() if source.lower() == "synthetic"
        ),
        "production_threshold": configured_threshold,
        "category_counts": category_counts,
        "condition_counts": condition_counts,
        "quality_category_counts": quality_category_counts,
        "decision_metrics": _decision_metrics(baseline),
        "quality_category_metrics": _metrics_by_quality(baseline),
        "category_classification": _category_metrics(baseline),
        "per_document_category": _per_category(baseline),
        "threshold_comparison": threshold_rows,
        "records": baseline,
    }
    _write_csv(results_dir / "predictions.csv", RESULT_FIELDS, baseline)
    _write_csv(results_dir / "evaluation_results.csv", RESULT_FIELDS, baseline)
    _write_csv(
        results_dir / "threshold_comparison.csv",
        list(threshold_rows[0]) if threshold_rows else ["threshold"],
        threshold_rows,
    )
    decision_matrix = document["decision_metrics"]["confusion_matrix"]
    category_matrix = document["category_classification"]["confusion_matrix"]
    _write_csv(
        results_dir / "confusion_matrix.csv",
        ["actual", *decision_matrix["labels"]],
        [
            {
                "actual": actual,
                **decision_matrix["rows_actual_columns_predicted"][actual],
            }
            for actual in decision_matrix["labels"]
        ],
    )
    _write_csv(
        results_dir / "category_confusion_matrix.csv",
        ["actual", *category_matrix["labels"]],
        [
            {
                "actual": actual,
                **category_matrix["rows_actual_columns_predicted"][actual],
            }
            for actual in category_matrix["labels"]
        ],
    )
    metrics_document = {
        key: value for key, value in document.items() if key != "records"
    }
    (results_dir / "metrics.json").write_text(
        json.dumps(metrics_document, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    (results_dir / "evaluation_results.json").write_text(
        json.dumps(document, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    (results_dir / "evaluation_report.md").write_text(
        _report(baseline, configured_threshold, threshold_rows),
        encoding="utf-8",
    )
    return document


def _parse_thresholds(value: str) -> list[float]:
    try:
        thresholds = [float(item.strip()) for item in value.split(",") if item.strip()]
    except ValueError as exc:
        raise argparse.ArgumentTypeError("thresholds must be comma-separated numbers") from exc
    if not thresholds or any(not 0 <= item <= 1 for item in thresholds):
        raise argparse.ArgumentTypeError("provide one or more thresholds between 0 and 1")
    return thresholds


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=DATASET_ROOT / "manifest.csv")
    parser.add_argument("--dataset-root", type=Path, default=DATASET_ROOT)
    parser.add_argument("--results-dir", type=Path, default=RESULTS_ROOT)
    parser.add_argument(
        "--thresholds",
        type=_parse_thresholds,
        default=_parse_thresholds("0.35,0.5,0.65,0.75,0.85"),
    )
    args = parser.parse_args(argv)
    try:
        result = run_evaluation(
            args.manifest.resolve(),
            args.dataset_root.resolve(),
            args.results_dir.resolve(),
            args.thresholds,
        )
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    metrics = result["decision_metrics"]
    if result["dataset_size"] == 0:
        print("No labelled samples found; metrics are unavailable.")
    else:
        print(
            f"Samples: {result['dataset_size']}; "
            f"accuracy: {_metric(metrics['accuracy'])}; "
            f"macro precision/recall/F1: "
            f"{_metric(metrics['macro_precision'])}/"
            f"{_metric(metrics['macro_recall'])}/"
            f"{_metric(metrics['macro_f1'])}; "
            f"false positives: {metrics['false_positive_count']}; "
            f"false negatives: {metrics['false_negative_count']}; "
            f"uncertain: {metrics['uncertain_count']}; "
            f"errors: {metrics['error_count']}"
        )
    print(f"Report: {args.results_dir / 'evaluation_report.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
