import gc
import json
import os
import re
import shutil
import threading
import time
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np

from app.config import settings
from app.schemas.validation_schema import DocumentType

QWEN_MODEL_ID = "Qwen/Qwen2.5-VL-3B-Instruct"
_last_error: str | None = None
_memory_failure = False
_torch_import_error: str | None = None
_model_load_lock = threading.Lock()


@dataclass
class QwenResult:
    available: bool
    detected: DocumentType | None = None
    detected_category: str | None = None
    detected_category_label: str | None = None
    description_match: bool | None = None
    structure_visible: bool | None = None
    quality_sufficient: bool | None = None
    printed_document: bool | None = None
    handwritten_paper: bool | None = None
    cropped: bool | None = None
    obstructed: bool | None = None
    holder_name_hint: str | None = None
    error: str | None = None


class QwenResourceError(RuntimeError):
    pass


def available_ram_gb() -> float | None:
    # Try psutil first (cross-platform, most reliable)
    try:
        import psutil
        return psutil.virtual_memory().available / (1024**3)
    except ImportError:
        pass

    # Linux: /proc/meminfo
    try:
        with open("/proc/meminfo", encoding="ascii") as memory_info:
            for line in memory_info:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) / (1024 * 1024)
    except (OSError, ValueError, IndexError):
        pass

    # POSIX fallback
    try:
        page_size = os.sysconf("SC_PAGE_SIZE")
        available_pages = os.sysconf("SC_AVPHYS_PAGES")
        return page_size * available_pages / (1024**3)
    except (AttributeError, OSError, ValueError):
        return None


def _download_cache_path() -> Path:
    return Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface"))


def free_download_disk_gb() -> float | None:
    try:
        return shutil.disk_usage(_download_cache_path()).free / (1024**3)
    except OSError:
        return None


def _cuda_resources() -> tuple[bool, float | None]:
    try:
        import torch

        if not torch.cuda.is_available():
            return False, None
        available_bytes, _ = torch.cuda.mem_get_info()
        return True, available_bytes / (1024**3)
    except Exception:
        return False, None


def _effective_device(
    cuda_available: bool, available_vram: float | None
) -> str:
    if settings.qwen_device == "auto":
        if (
            cuda_available
            and available_vram is not None
            and available_vram >= settings.qwen_min_available_vram_gb
        ):
            return "cuda"
        return "cpu"
    return settings.qwen_device


def resource_status() -> dict[str, object]:
    available_memory = available_ram_gb()
    local_model = Path(settings.qwen_model_name).is_dir()
    free_disk = free_download_disk_gb() if settings.qwen_allow_download else None
    cuda_available, available_vram = _cuda_resources()
    device = _effective_device(cuda_available, available_vram)
    use_cuda = device.startswith("cuda")
    ram_requirement = (
        min(settings.qwen_min_available_ram_gb, 4.0)
        if use_cuda
        else settings.qwen_min_available_ram_gb
    )
    vram_sufficient = (
        available_vram is not None
        and available_vram >= settings.qwen_min_available_vram_gb
        if use_cuda
        else None
    )
    return {
        "available_ram_gb": (
            round(available_memory, 2) if available_memory is not None else None
        ),
        "minimum_available_ram_gb": ram_requirement,
        "ram_sufficient": (
            available_memory >= ram_requirement
            if available_memory is not None
            else False
        ),
        "cuda_available": cuda_available,
        "selected_device": device,
        "available_vram_gb": (
            round(available_vram, 2) if available_vram is not None else None
        ),
        "minimum_available_vram_gb": settings.qwen_min_available_vram_gb,
        "vram_sufficient": vram_sufficient,
        "local_model_directory": local_model,
        "downloads_allowed": settings.qwen_allow_download,
        "free_download_disk_gb": round(free_disk, 2) if free_disk is not None else None,
        "minimum_download_disk_gb": settings.qwen_min_free_disk_gb,
    }


def _model_source() -> str:
    configured = settings.qwen_model_name
    if Path(configured).is_dir():
        return configured
    if configured != QWEN_MODEL_ID:
        raise QwenResourceError(
            "Only Qwen2.5-VL-3B-Instruct or a local model directory is supported."
        )
    return configured


def _check_resources(source: str) -> str:
    try:
        import torch
    except ImportError as exc:
        raise QwenResourceError("PyTorch is not installed.") from exc

    available_memory = available_ram_gb()
    cuda_available, available_vram = _cuda_resources()
    device = _effective_device(cuda_available, available_vram)
    use_cuda = device.startswith("cuda")
    if use_cuda and not cuda_available:
        raise QwenResourceError("CUDA was requested but is unavailable.")
    required_ram = (
        min(settings.qwen_min_available_ram_gb, 4.0)
        if use_cuda
        else settings.qwen_min_available_ram_gb
    )
    if available_memory is None or available_memory < required_ram:
        raise QwenResourceError(
            "Insufficient available RAM to safely initialize Qwen2.5-VL-3B."
        )

    if use_cuda:
        if (
            available_vram is None
            or available_vram < settings.qwen_min_available_vram_gb
        ):
            raise QwenResourceError(
                "Insufficient available GPU memory for Qwen2.5-VL-3B."
            )

    if source == QWEN_MODEL_ID and settings.qwen_allow_download:
        free_disk = free_download_disk_gb()
        if free_disk is None or free_disk < settings.qwen_min_free_disk_gb:
            raise QwenResourceError(
                "Insufficient free disk space for the Qwen2.5-VL-3B model files."
            )
    return device


@lru_cache(maxsize=1)
def _load_model():
    source = _model_source()
    device = _check_resources(source)
    import torch
    from transformers import (
        AutoConfig,
        AutoProcessor,
        Qwen2_5_VLForConditionalGeneration,
    )

    dtype = torch.float16 if device.startswith("cuda") else torch.bfloat16
    local_files_only = not settings.qwen_allow_download
    config = AutoConfig.from_pretrained(
        source, local_files_only=local_files_only
    )
    text_config = getattr(config, "text_config", None)
    # hidden_size and num_hidden_layers may be on config directly or on text_config
    hidden_size = getattr(config, "hidden_size", None) or getattr(text_config, "hidden_size", None)
    num_layers = getattr(config, "num_hidden_layers", None) or getattr(text_config, "num_hidden_layers", None)
    if (
        getattr(config, "model_type", None) != "qwen2_5_vl"
        or hidden_size != 2048
        or num_layers != 36
    ):
        raise QwenResourceError(
            "Configured weights are not the Qwen2.5-VL-3B architecture."
        )
    processor = AutoProcessor.from_pretrained(
        source, local_files_only=local_files_only, use_fast=True
    )
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        source,
        config=config,
        torch_dtype=dtype,
        device_map=device,
        local_files_only=local_files_only,
        low_cpu_mem_usage=True,
    )
    return processor, model


def _get_model():
    with _model_load_lock:
        if _memory_failure:
            raise QwenResourceError(
                "Qwen inference was disabled after an out-of-memory failure."
            )
        return _load_model()


def _import_torch():
    import torch

    return torch


def prepare_torch_runtime() -> bool:
    global _last_error, _torch_import_error
    if not settings.qwen_enabled:
        return True
    if _torch_import_error is not None:
        return False
    try:
        _import_torch()
    except Exception:
        _torch_import_error = (
            "PyTorch could not be imported in the active runtime."
        )
        _last_error = _torch_import_error
        return False
    return True


def _resize_for_model(image: np.ndarray):
    from PIL import Image

    rgb = Image.fromarray(image[:, :, ::-1])
    rgb.thumbnail(
        (settings.qwen_max_image_side, settings.qwen_max_image_side),
        Image.Resampling.LANCZOS,
    )
    return rgb


# Canonical categories Qwen may return; open-ended to support general documents.
_QWEN_KNOWN_CATEGORIES = {
    "AADHAAR", "PAN", "VOTER_ID", "DRIVING_LICENCE", "PASSPORT",
    "INCOME_CERTIFICATE", "CASTE_CERTIFICATE", "RESIDENCE_CERTIFICATE",
    "DOMICILE_CERTIFICATE", "BIRTH_CERTIFICATE", "DEATH_CERTIFICATE",
    "COMMUNITY_CERTIFICATE", "DISABILITY_CERTIFICATE", "EDUCATIONAL_CERTIFICATE",
    "GOVERNMENT_CERTIFICATE", "OTHER", "UNKNOWN",
}


def _parse_response(answer: str) -> QwenResult:
    match = re.search(r"\{.*\}", answer, flags=re.DOTALL)
    if not match:
        raise ValueError("Qwen returned no JSON object.")
    payload = json.loads(match.group(0))
    if not isinstance(payload, dict):
        raise ValueError("Qwen returned a non-object JSON value.")

    category = str(payload.get("document_category", "")).upper()
    quality = str(payload.get("image_quality", "")).upper()
    boolean_fields = (
        "printed_document",
        "handwritten_paper",
        "layout_consistent",
        "cropped",
        "obstructed",
    )
    description_match = payload.get("requested_category_matches")
    holder_name_hint = payload.get("holder_name")
    # Accept any non-empty category string; unknown ones map to OTHER
    if not category:
        category = "UNKNOWN"
    if category not in _QWEN_KNOWN_CATEGORIES:
        category = "OTHER"
    if (
        quality not in {"SUFFICIENT", "INSUFFICIENT"}
        or any(not isinstance(payload.get(field), bool) for field in boolean_fields)
        or (
            description_match is not None
            and not isinstance(description_match, bool)
        )
    ):
        raise ValueError("Qwen JSON fields did not match the required schema.")

    document_types = {item.value: item for item in DocumentType}
    # holder_name_hint must be a non-empty string or None
    if not isinstance(holder_name_hint, str) or not holder_name_hint.strip():
        holder_name_hint = None
    return QwenResult(
        available=True,
        detected=document_types.get(category),
        detected_category=category,
        detected_category_label=category,
        description_match=description_match,
        structure_visible=payload["layout_consistent"],
        quality_sufficient=quality == "SUFFICIENT",
        printed_document=payload["printed_document"],
        handwritten_paper=payload["handwritten_paper"],
        cropped=payload["cropped"],
        obstructed=payload["obstructed"],
        holder_name_hint=holder_name_hint,
    )


def _memory_failure_result() -> QwenResult:
    global _last_error, _memory_failure
    _memory_failure = True
    _load_model.cache_clear()
    gc.collect()
    _last_error = "Qwen ran out of memory; further Qwen inference is disabled."
    return QwenResult(available=False, error=_last_error)


def analyze_with_qwen(image: np.ndarray, description: str, holder_name: str = "") -> QwenResult:
    global _last_error
    if not settings.qwen_enabled:
        return QwenResult(available=False, error="Qwen2.5-VL is disabled.")
    if not prepare_torch_runtime():
        return QwenResult(available=False, error=_torch_import_error)

    started_at = time.monotonic()
    try:
        source = _model_source()
        # Only check resources if the model is not yet loaded; once loaded, skip RAM re-check
        if _load_model.cache_info().currsize == 0:
            _check_resources(source)
        import torch
        from qwen_vl_utils import process_vision_info

        processor, model = _get_model()
        resized_image = _resize_for_model(image)
        name_instruction = (
            f" If a holder, applicant, beneficiary, or student name field is clearly visible "
            f"and readable, return it as holder_name (string); otherwise omit or set null. "
            f"Do not return issuing officer, authority, or signatory names as holder_name."
            if holder_name
            else ""
        )
        prompt = (
            "Assess only visible evidence in this image for consistency with the requested "
            "Indian government document category. Do not identify a person, transcribe identity "
            "numbers, infer hidden information, or certify government authenticity. Decide "
            "whether the page appears to be a printed document or handwritten ordinary paper, "
            "whether its layout is consistent with that category, whether image quality is "
            "sufficient, and whether it is cropped or obstructed. Return one JSON object only "
            "with keys: document_category (AADHAAR, PAN, VOTER_ID, DRIVING_LICENCE, PASSPORT, "
            "INCOME_CERTIFICATE, CASTE_CERTIFICATE, RESIDENCE_CERTIFICATE, "
            "DOMICILE_CERTIFICATE, BIRTH_CERTIFICATE, DEATH_CERTIFICATE, "
            "COMMUNITY_CERTIFICATE, DISABILITY_CERTIFICATE, EDUCATIONAL_CERTIFICATE, "
            "GOVERNMENT_CERTIFICATE, OTHER, or UNKNOWN), "
            "printed_document (boolean), handwritten_paper (boolean), "
            "layout_consistent (boolean), image_quality (SUFFICIENT or INSUFFICIENT), "
            "cropped (boolean), obstructed (boolean), "
            "requested_category_matches (true, false, or null)."
            + name_instruction
            + " Requested category: "
            + description
        )
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": resized_image},
                    {"type": "text", "text": prompt},
                ],
            }
        ]
        text = processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        image_inputs, video_inputs = process_vision_info(messages)
        inputs = processor(
            text=[text],
            images=image_inputs,
            videos=video_inputs,
            padding=True,
            return_tensors="pt",
        )
        inputs = inputs.to(model.device)
        with torch.inference_mode():
            generated = model.generate(
                **inputs,
                max_new_tokens=settings.qwen_max_new_tokens,
                max_time=settings.qwen_timeout_seconds,
            )
        if time.monotonic() - started_at > settings.qwen_timeout_seconds:
            raise TimeoutError("Qwen inference exceeded its configured time limit.")
        answer = processor.batch_decode(
            generated[:, inputs.input_ids.shape[1] :],
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        )[0]
        result = _parse_response(answer)
        _last_error = None
        return result

    except MemoryError:
        return _memory_failure_result()
    except QwenResourceError as exc:
        _last_error = str(exc)
        return QwenResult(available=False, error=_last_error)
    except (ImportError, ModuleNotFoundError):
        _last_error = "Qwen2.5-VL dependencies are not installed."
        return QwenResult(available=False, error=_last_error)
    except TimeoutError:
        _last_error = "Qwen inference exceeded its configured time limit."
        return QwenResult(available=False, error=_last_error)
    except (json.JSONDecodeError, ValueError, TypeError):
        _last_error = "Qwen returned invalid structured output."
        return QwenResult(available=False, error=_last_error)
    except OSError:
        _last_error = (
            "Qwen weights are unavailable locally; downloads are disabled."
            if not settings.qwen_allow_download
            else "Qwen model files could not be loaded."
        )
        return QwenResult(available=False, error=_last_error)
    except Exception as exc:
        if (
            "outofmemory" in type(exc).__name__.lower()
            or "out of memory" in str(exc).lower()
        ):
            return _memory_failure_result()
        _last_error = "Qwen inference failed."
        return QwenResult(available=False, error=_last_error)


def get_last_error() -> str | None:
    return _last_error


def reset_model_state() -> None:
    global _last_error, _memory_failure, _torch_import_error
    with _model_load_lock:
        _load_model.cache_clear()
        _last_error = None
        _memory_failure = False
        _torch_import_error = None
    gc.collect()
