import importlib
from importlib import metadata
from importlib.util import find_spec
from pathlib import Path

import cv2

from app.config import settings
from app.services import ocr_service, qwen_service, visual_classifier_service


def _module_available(name: str) -> bool:
    try:
        return find_spec(name) is not None
    except (ImportError, ValueError):
        return False


def _package_status(module_name: str, distribution_name: str) -> dict[str, object]:
    try:
        version = metadata.version(distribution_name)
    except metadata.PackageNotFoundError:
        version = None

    if version is None:
        return {
            "available": False,
            "initialized": False,
            "version": None,
            "error": "Package is not installed.",
        }
    try:
        importlib.import_module(module_name)
    except Exception:
        return {
            "available": False,
            "initialized": False,
            "version": version,
            "error": "Package could not be imported in the active runtime.",
        }
    return {
        "available": True,
        "initialized": True,
        "version": version,
        "error": None,
    }


def _is_initialized(loader) -> bool:
    cache_info = getattr(loader, "cache_info", None)
    if cache_info is None:
        return False
    try:
        return cache_info().currsize > 0
    except Exception:
        return False


def _yolo_status() -> dict[str, object]:
    if not _module_available("ultralytics") or not _module_available("torch"):
        return {
            "available": False,
            "initialized": False,
            "error": "Ultralytics or PyTorch is not installed.",
        }
    if not Path(settings.yolo_model_path).is_file():
        return {
            "available": False,
            "initialized": False,
            "error": "Configured YOLO weights are unavailable.",
        }
    try:
        model = visual_classifier_service._load_model(settings.yolo_model_path)
        names = visual_classifier_service._class_names(model)
        required = {"aadhaar", "other", "pan", "voter"}
        if getattr(model, "task", None) != "classify" or not required.issubset(
            set(names.values())
        ):
            return {
                "available": False,
                "initialized": _is_initialized(visual_classifier_service._load_model),
                "error": "YOLO weights have an incompatible task or class mapping.",
            }
        return {
            "available": True,
            "initialized": True,
            "error": (
                "YOLO classification inference previously failed."
                if visual_classifier_service.get_last_error()
                else None
            ),
        }
    except (ImportError, ModuleNotFoundError):
        return {
            "available": False,
            "initialized": False,
            "error": "Ultralytics or PyTorch could not be initialized.",
        }
    except Exception:
        return {
            "available": False,
            "initialized": _is_initialized(visual_classifier_service._load_model),
            "error": "YOLO classifier could not be loaded.",
        }


def _ocr_status(
    paddleocr_available: bool | None = None,
    paddlepaddle_available: bool | None = None,
) -> dict[str, object]:
    if paddleocr_available is None:
        paddleocr_available = _package_status("paddleocr", "PaddleOCR")["available"]
    if paddlepaddle_available is None:
        paddlepaddle_available = _package_status("paddle", "paddlepaddle")["available"]
    dependencies_available = paddleocr_available and paddlepaddle_available
    initialized = _is_initialized(ocr_service._create_engine)
    error = ocr_service.get_last_error()
    if not dependencies_available:
        error = "PaddleOCR and PaddlePaddle are not both installed."
    elif not initialized and error is None:
        error = "OCR weights have not been initialized; status checks do not download weights."
    return {
        "available": dependencies_available and initialized and error is None,
        "dependencies_available": dependencies_available,
        "initialized": initialized,
        "error": error,
    }


def _qwen_status() -> dict[str, object]:
    dependencies_available = all(
        _module_available(name)
        for name in ("transformers", "accelerate", "torch", "qwen_vl_utils")
    )
    initialized = _is_initialized(qwen_service._load_model)
    error = qwen_service.get_last_error()
    resources = qwen_service.resource_status()
    if not settings.qwen_enabled:
        error = "Qwen2.5-VL is disabled."
    elif not dependencies_available:
        error = "Qwen2.5-VL dependencies are not installed."
    elif (
        str(resources["selected_device"]).startswith("cuda")
        and not resources["cuda_available"]
    ):
        error = "CUDA was requested but is unavailable."
    elif not resources["ram_sufficient"]:
        error = "Insufficient available RAM to safely initialize Qwen2.5-VL-3B."
    elif (
        str(resources["selected_device"]).startswith("cuda")
        and resources["vram_sufficient"] is False
    ):
        error = "Insufficient available GPU memory for Qwen2.5-VL-3B."
    elif (
        settings.qwen_allow_download
        and not resources["local_model_directory"]
        and (
            resources["free_download_disk_gb"] is None
            or resources["free_download_disk_gb"]
            < settings.qwen_min_free_disk_gb
        )
    ):
        error = "Insufficient free disk space for Qwen2.5-VL-3B model files."
    elif not initialized and error is None:
        error = "Qwen2.5-VL weights have not been initialized."
    return {
        "available": (
            settings.qwen_enabled
            and dependencies_available
            and initialized
            and error is None
        ),
        "enabled": settings.qwen_enabled,
        "model": "Qwen2.5-VL-3B-Instruct",
        "dependencies_available": dependencies_available,
        "initialized": initialized,
        "local_only": not settings.qwen_allow_download,
        "inference_timeout_seconds": settings.qwen_timeout_seconds,
        "max_output_tokens": settings.qwen_max_new_tokens,
        "resources": resources,
        "error": error,
    }


def _runtime_status() -> dict[str, object]:
    if not _module_available("torch"):
        return {"device": "cpu", "cuda_available": False}
    try:
        import torch

        cuda_available = bool(torch.cuda.is_available())
        paddle_cuda_available = False
        if _module_available("paddle"):
            try:
                import paddle

                paddle_cuda_available = bool(paddle.device.is_compiled_with_cuda())
            except Exception:
                paddle_cuda_available = False
        return {
            "device": "cuda" if cuda_available else "cpu",
            "cuda_available": cuda_available,
            "gpu_available": cuda_available or paddle_cuda_available,
        }
    except Exception:
        return {
            "device": "unknown",
            "cuda_available": False,
            "gpu_available": False,
        }


def get_model_status() -> dict[str, object]:
    pytorch = _package_status("torch", "torch")
    paddlepaddle = _package_status("paddle", "paddlepaddle")
    paddleocr = _package_status("paddleocr", "PaddleOCR")
    ocr = _ocr_status(
        paddleocr_available=bool(paddleocr["available"]),
        paddlepaddle_available=bool(paddlepaddle["available"]),
    )
    return {
        "opencv": {
            "available": True,
            "initialized": True,
            "version": cv2.__version__,
            "distribution": "opencv-python-headless",
        },
        "pytorch": pytorch,
        "yolo_classifier": _yolo_status(),
        "paddleocr": {
            **paddleocr,
            "engine_initialized": _is_initialized(ocr_service._create_engine),
        },
        "paddlepaddle": paddlepaddle,
        "ocr": ocr,
        "qwen2_5_vl": _qwen_status(),
        "runtime": _runtime_status(),
    }
