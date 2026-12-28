import sys
import types
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.config import settings
from app.main import app
from app.services import model_status_service, ocr_service, visual_classifier_service


client = TestClient(app)
MODEL_PATH = Path(__file__).parents[1] / "app" / "models" / "best.pt"


def test_model_health_reports_runtime_and_optional_integrations(monkeypatch):
    monkeypatch.setattr(model_status_service, "_module_available", lambda name: name == "")
    original_package_status = model_status_service._package_status

    def package_status(module_name, distribution_name):
        if module_name in {"paddleocr", "paddle"}:
            return {
                "available": False,
                "initialized": False,
                "version": None,
                "error": "Package is not installed.",
            }
        return original_package_status(module_name, distribution_name)

    monkeypatch.setattr(model_status_service, "_package_status", package_status)
    monkeypatch.setattr(
        model_status_service,
        "settings",
        replace(model_status_service.settings, yolo_model_path="/private/model/best.pt"),
    )

    response = client.get("/health/models")

    assert response.status_code == 200
    status = response.json()
    assert status["opencv"]["available"] is True
    assert status["opencv"]["distribution"] == "opencv-python-headless"
    assert {"pytorch", "paddleocr", "paddlepaddle", "ocr"} <= status.keys()
    assert status["yolo_classifier"]["available"] is False
    assert status["ocr"]["available"] is False
    assert status["qwen2_5_vl"]["available"] is False
    assert status["runtime"]["device"] == "cpu"
    assert "/private/model" not in response.text
    assert client.get("/health").json() == {"status": "ok"}


def test_model_health_sanitizes_yolo_load_failures(monkeypatch):
    monkeypatch.setattr(model_status_service, "_module_available", lambda name: name != "")
    monkeypatch.setattr(
        model_status_service,
        "settings",
        replace(model_status_service.settings, yolo_model_path=str(MODEL_PATH)),
    )

    def fail_loading(path):
        raise RuntimeError(f"failed to load {path}")

    monkeypatch.setattr(model_status_service.visual_classifier_service, "_load_model", fail_loading)
    status = model_status_service.get_model_status()["yolo_classifier"]

    assert status["available"] is False
    assert status["error"] == "YOLO classifier could not be loaded."
    assert str(MODEL_PATH) not in str(status)


def test_model_health_endpoint_keeps_existing_validation_contract(monkeypatch):
    monkeypatch.setattr(
        model_status_service,
        "_yolo_status",
        lambda: {"available": False, "initialized": False, "error": "not installed"},
    )

    schema = app.openapi()
    operation = schema["paths"]["/api/validate-document"]["post"]
    request_schema = operation["requestBody"]["content"]["multipart/form-data"]["schema"]
    referenced_schema = schema["components"]["schemas"][request_schema["$ref"].rsplit("/", 1)[-1]]

    assert set(referenced_schema["properties"]) == {"description", "holder_name", "file"}
    assert client.get("/health/models").status_code == 200


def test_ocr_status_does_not_initialize_weights(monkeypatch):
    monkeypatch.setattr(model_status_service, "_module_available", lambda name: name != "")

    def should_not_load():
        raise AssertionError("health check tried to initialize OCR")

    monkeypatch.setattr(model_status_service.ocr_service, "_create_engine", should_not_load)

    status = model_status_service._ocr_status()

    assert status["dependencies_available"] is True
    assert status["initialized"] is False
    assert status["available"] is False
    assert "do not download weights" in status["error"]


def test_qwen_loader_defaults_to_local_files_only(monkeypatch, tmp_path):
    pytest.importorskip("torch")
    calls = []
    fake_transformers = types.ModuleType("transformers")

    class Processor:
        @staticmethod
        def from_pretrained(model_name, **kwargs):
            calls.append(("processor", model_name, kwargs))
            return object()

    class Model:
        @staticmethod
        def from_pretrained(model_name, **kwargs):
            calls.append(("model", model_name, kwargs))
            return object()

    class ModelConfig:
        @staticmethod
        def from_pretrained(model_name, **kwargs):
            calls.append(("config", model_name, kwargs))
            return types.SimpleNamespace(
                model_type="qwen2_5_vl",
                text_config=types.SimpleNamespace(hidden_size=2048, num_hidden_layers=36),
            )

    fake_transformers.AutoConfig = ModelConfig
    fake_transformers.AutoProcessor = Processor
    fake_transformers.Qwen2_5_VLForConditionalGeneration = Model
    monkeypatch.setitem(sys.modules, "transformers", fake_transformers)
    monkeypatch.setattr(
        model_status_service.qwen_service, "available_ram_gb", lambda: 32.0
    )
    monkeypatch.setattr(
        model_status_service.qwen_service,
        "settings",
        replace(
            model_status_service.qwen_service.settings,
            qwen_model_name=str(tmp_path),
            qwen_device="cpu",
            qwen_allow_download=False,
            qwen_min_available_ram_gb=0,
        ),
    )
    model_status_service.qwen_service._load_model.cache_clear()
    try:
        model_status_service.qwen_service._load_model()
    finally:
        model_status_service.qwen_service._load_model.cache_clear()

    assert [call[0] for call in calls] == ["config", "processor", "model"]
    assert all(call[2]["local_files_only"] is True for call in calls)


def test_qwen_health_reports_insufficient_memory_without_loading(monkeypatch):
    monkeypatch.setattr(model_status_service, "_module_available", lambda name: True)
    monkeypatch.setattr(
        model_status_service,
        "settings",
        replace(model_status_service.settings, qwen_enabled=True),
    )
    monkeypatch.setattr(
        model_status_service.qwen_service,
        "settings",
        replace(model_status_service.qwen_service.settings, qwen_enabled=True),
    )
    monkeypatch.setattr(
        model_status_service.qwen_service, "available_ram_gb", lambda: 3.8
    )

    status = model_status_service._qwen_status()

    assert status["enabled"] is True
    assert status["available"] is False
    assert status["resources"]["ram_sufficient"] is False
    assert "Insufficient available RAM" in status["error"]
    assert status["initialized"] is False


def test_ocr_initialization_failure_does_not_expose_exception(monkeypatch):
    def fail_initialization():
        raise RuntimeError("sensitive file path or extracted data")

    monkeypatch.setattr(ocr_service, "_create_engine", fail_initialization)
    result = ocr_service.extract_text(np.zeros((224, 224, 3), dtype=np.uint8))

    assert result.available is False
    assert result.error == "OCR inference failed."
    assert ocr_service.get_last_error() == "OCR initialization or inference failed."
    assert "sensitive" not in str(result)


def test_yolo_inference_failure_is_handled(monkeypatch):
    class FakeModel:
        task = "classify"
        names = {0: "aadhaar", 1: "other", 2: "pan", 3: "voter"}

        def predict(self, **_kwargs):
            raise RuntimeError(f"private model failure detail: {_kwargs!r}")

    monkeypatch.setattr(
        visual_classifier_service,
        "settings",
        replace(settings, yolo_model_path=str(MODEL_PATH)),
    )
    monkeypatch.setattr(
        visual_classifier_service,
        "_load_model",
        lambda model_path: FakeModel() if model_path == str(MODEL_PATH) else None,
    )

    result = visual_classifier_service.classify_document_image(
        np.zeros((224, 224, 3), dtype=np.uint8)
    )

    assert result.available is False
    assert result.error == "YOLO classification inference failed."
    assert visual_classifier_service.get_last_error() == result.error
    assert "private" not in str(result)
