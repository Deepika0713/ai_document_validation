import json
import sys
import time
import types
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from app.services import qwen_service
from app.config import Settings


@pytest.fixture(autouse=True)
def clear_qwen_state():
    qwen_service.reset_model_state()
    yield
    qwen_service.reset_model_state()


def _response(
    *,
    document_category="AADHAAR",
    requested_category_matches=True,
    printed_document=True,
    handwritten_paper=False,
    layout_consistent=True,
    image_quality="SUFFICIENT",
    cropped=False,
    obstructed=False,
    holder_name=None,
):
    payload = {
        "document_category": document_category,
        "printed_document": printed_document,
        "handwritten_paper": handwritten_paper,
        "layout_consistent": layout_consistent,
        "image_quality": image_quality,
        "cropped": cropped,
        "obstructed": obstructed,
        "requested_category_matches": requested_category_matches,
    }
    if holder_name is not None:
        payload["holder_name"] = holder_name
    return json.dumps(payload)


def _configure_qwen(monkeypatch, model_path, **overrides):
    values = {
        "qwen_enabled": True,
        "qwen_model_name": str(model_path),
        "qwen_device": "cpu",
        "qwen_allow_download": False,
        "qwen_max_image_side": 128,
        "qwen_max_new_tokens": 32,
        "qwen_timeout_seconds": 10,
        "qwen_min_available_ram_gb": 0,
        "qwen_min_free_disk_gb": 0,
    }
    values.update(overrides)
    monkeypatch.setattr(qwen_service, "settings", replace(qwen_service.settings, **values))
    monkeypatch.setattr(qwen_service, "available_ram_gb", lambda: 32.0)


def _fake_qwen_modules(monkeypatch, answer, generate=None):
    calls = []

    class FakeInputs(dict):
        input_ids = torch.ones((1, 2), dtype=torch.long)

        def to(self, device):
            calls.append(("inputs_device", str(device)))
            return self

    class FakeProcessor:
        @staticmethod
        def from_pretrained(source, **kwargs):
            calls.append(("processor_load", source, kwargs))
            return FakeProcessor()

        def apply_chat_template(self, messages, **kwargs):
            image = messages[0]["content"][0]["image"]
            calls.append(("image_size", image.size))
            return "local synthetic test prompt"

        def __call__(self, **kwargs):
            return FakeInputs()

        def batch_decode(self, generated, **kwargs):
            return [answer]

    class FakeModel:
        device = torch.device("cpu")

        @staticmethod
        def from_pretrained(source, **kwargs):
            calls.append(("model_load", source, kwargs))
            return FakeModel()

        def generate(self, **kwargs):
            calls.append(("generate", kwargs))
            if generate is not None:
                return generate(kwargs)
            return torch.ones((1, 3), dtype=torch.long)

    class FakeConfig:
        @staticmethod
        def from_pretrained(source, **kwargs):
            calls.append(("config_load", source, kwargs))
            return SimpleNamespace(
                model_type="qwen2_5_vl",
                text_config=SimpleNamespace(hidden_size=2048, num_hidden_layers=36),
            )

    fake_transformers = types.ModuleType("transformers")
    fake_transformers.AutoConfig = FakeConfig
    fake_transformers.AutoProcessor = FakeProcessor
    fake_transformers.Qwen2_5_VLForConditionalGeneration = FakeModel
    fake_qwen_utils = types.ModuleType("qwen_vl_utils")
    fake_qwen_utils.process_vision_info = lambda messages: ([object()], None)
    monkeypatch.setitem(sys.modules, "transformers", fake_transformers)
    monkeypatch.setitem(sys.modules, "qwen_vl_utils", fake_qwen_utils)
    return calls


def test_disabled_qwen_never_attempts_model_loading(monkeypatch):
    monkeypatch.setattr(
        qwen_service,
        "settings",
        replace(qwen_service.settings, qwen_enabled=False),
    )

    def must_not_load():
        raise AssertionError("disabled Qwen attempted to load")

    monkeypatch.setattr(qwen_service, "_get_model", must_not_load)

    result = qwen_service.analyze_with_qwen(
        np.zeros((300, 400, 3), dtype=np.uint8), "Aadhaar"
    )

    assert result.available is False
    assert result.error == "Qwen2.5-VL is disabled."


def test_torch_import_failure_is_reported_before_model_loading(monkeypatch, tmp_path):
    _configure_qwen(monkeypatch, tmp_path)

    def fail_import():
        raise OSError("synthetic Windows DLL failure")

    monkeypatch.setattr(qwen_service, "_import_torch", fail_import)
    result = qwen_service.analyze_with_qwen(
        np.zeros((300, 400, 3), dtype=np.uint8), "Aadhaar"
    )

    assert result.available is False
    assert result.error == "PyTorch could not be imported in the active runtime."
    assert "synthetic" not in result.error


def test_qwen_is_disabled_by_default(monkeypatch):
    for variable in (
        "ENABLE_QWEN",
        "VLM_ENABLED",
        "QWEN_ALLOW_DOWNLOAD",
        "VLM_ALLOW_DOWNLOAD",
    ):
        monkeypatch.delenv(variable, raising=False)

    settings = Settings.from_env()

    assert settings.qwen_enabled is False
    assert settings.qwen_model_name == qwen_service.QWEN_MODEL_ID
    assert settings.qwen_allow_download is False


def test_low_memory_prevents_model_load(monkeypatch, tmp_path):
    _configure_qwen(monkeypatch, tmp_path, qwen_min_available_ram_gb=16)
    monkeypatch.setattr(qwen_service, "available_ram_gb", lambda: 3.8)

    result = qwen_service.analyze_with_qwen(
        np.zeros((300, 400, 3), dtype=np.uint8), "Aadhaar"
    )

    assert result.available is False
    assert "Insufficient available RAM" in result.error


def test_successful_local_cpu_initialization_and_structured_inference(
    monkeypatch, tmp_path
):
    _configure_qwen(monkeypatch, tmp_path)
    calls = _fake_qwen_modules(monkeypatch, _response())

    result = qwen_service.analyze_with_qwen(
        np.zeros((400, 900, 3), dtype=np.uint8), "Aadhaar card"
    )

    assert result.available is True
    assert result.detected.value == "AADHAAR"
    assert result.description_match is True
    assert result.printed_document is True
    assert result.handwritten_paper is False
    assert ("image_size", (128, 57)) in calls
    processor_load = next(call for call in calls if call[0] == "processor_load")
    model_load = next(call for call in calls if call[0] == "model_load")
    assert processor_load[2]["local_files_only"] is True
    assert processor_load[2]["use_fast"] is True
    assert model_load[2]["local_files_only"] is True
    assert model_load[2]["device_map"] == "cpu"
    assert model_load[2]["torch_dtype"] == torch.bfloat16
    generate_call = next(call for call in calls if call[0] == "generate")
    assert generate_call[1]["max_new_tokens"] == 32
    assert generate_call[1]["max_time"] == 10


def test_default_generation_limit_is_bounded(monkeypatch):
    monkeypatch.delenv("QWEN_MAX_NEW_TOKENS", raising=False)

    settings = Settings.from_env()

    assert settings.qwen_max_new_tokens == 96


def test_missing_local_weights_fail_without_enabling_downloads(monkeypatch):
    _configure_qwen(
        monkeypatch,
        qwen_service.QWEN_MODEL_ID,
        qwen_min_available_ram_gb=0,
        qwen_allow_download=False,
    )

    class MissingProcessor:
        @staticmethod
        def from_pretrained(source, **kwargs):
            assert kwargs["local_files_only"] is True
            raise OSError("weights are not cached")

    class FakeConfig:
        @staticmethod
        def from_pretrained(source, **kwargs):
            return SimpleNamespace(
                model_type="qwen2_5_vl",
                text_config=SimpleNamespace(hidden_size=2048, num_hidden_layers=36),
            )

    fake_transformers = types.ModuleType("transformers")
    fake_transformers.AutoConfig = FakeConfig
    fake_transformers.AutoProcessor = MissingProcessor
    fake_transformers.Qwen2_5_VLForConditionalGeneration = object
    monkeypatch.setitem(sys.modules, "transformers", fake_transformers)
    monkeypatch.setitem(
        sys.modules,
        "qwen_vl_utils",
        types.SimpleNamespace(process_vision_info=lambda messages: ([], None)),
    )

    result = qwen_service.analyze_with_qwen(
        np.zeros((300, 400, 3), dtype=np.uint8), "PAN"
    )

    assert result.available is False
    assert result.error == "Qwen weights are unavailable locally; downloads are disabled."


def test_invalid_json_schema_is_reported_as_unavailable(monkeypatch, tmp_path):
    _configure_qwen(monkeypatch, tmp_path)
    _fake_qwen_modules(monkeypatch, '{"document_category":"AADHAAR"}')

    result = qwen_service.analyze_with_qwen(
        np.zeros((300, 400, 3), dtype=np.uint8), "Aadhaar"
    )

    assert result.available is False
    assert result.error == "Qwen returned invalid structured output."


def test_memory_error_disables_repeated_qwen_loads(monkeypatch, tmp_path):
    _configure_qwen(monkeypatch, tmp_path)
    generate_calls = []

    def out_of_memory(kwargs):
        generate_calls.append(kwargs)
        raise MemoryError("synthetic out-of-memory")

    _fake_qwen_modules(monkeypatch, _response(), generate=out_of_memory)
    image = np.zeros((300, 400, 3), dtype=np.uint8)

    first = qwen_service.analyze_with_qwen(image, "Aadhaar")
    second = qwen_service.analyze_with_qwen(image, "Aadhaar")

    assert first.available is False
    assert "out of memory" in first.error
    assert second.available is False
    assert "disabled after an out-of-memory" in second.error
    assert len(generate_calls) == 1


def test_inference_failure_is_sanitized(monkeypatch, tmp_path):
    _configure_qwen(monkeypatch, tmp_path)

    def fail_inference(kwargs):
        raise RuntimeError("sensitive image content")

    _fake_qwen_modules(monkeypatch, _response(), generate=fail_inference)
    result = qwen_service.analyze_with_qwen(
        np.zeros((300, 400, 3), dtype=np.uint8), "Aadhaar"
    )

    assert result.available is False
    assert result.error == "Qwen inference failed."
    assert "sensitive" not in result.error


def test_generation_timeout_is_reported(monkeypatch, tmp_path):
    _configure_qwen(monkeypatch, tmp_path, qwen_timeout_seconds=0.01)

    def slow_generation(kwargs):
        time.sleep(0.02)
        return torch.ones((1, 3), dtype=torch.long)

    calls = _fake_qwen_modules(monkeypatch, _response(), generate=slow_generation)
    result = qwen_service.analyze_with_qwen(
        np.zeros((300, 400, 3), dtype=np.uint8), "Aadhaar"
    )

    assert result.available is False
    assert result.error == "Qwen inference exceeded its configured time limit."
    generation = next(call[1] for call in calls if call[0] == "generate")
    assert generation["max_time"] == 0.01


def test_qwen_rejects_non_3b_remote_model_ids(monkeypatch, tmp_path):
    _configure_qwen(monkeypatch, tmp_path)
    monkeypatch.setattr(
        qwen_service,
        "settings",
        replace(qwen_service.settings, qwen_model_name="Qwen/Qwen2.5-VL-7B-Instruct"),
    )

    with pytest.raises(qwen_service.QwenResourceError, match="Only Qwen2.5-VL-3B"):
        qwen_service._model_source()
