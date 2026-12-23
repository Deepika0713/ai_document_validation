import os
from dataclasses import dataclass


def _bool_env(name: str, default: bool) -> bool:
    value = os.getenv(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


@dataclass(frozen=True)
class Settings:
    max_file_size_mb: int = 10
    max_pdf_pages: int = 5
    blur_threshold: float = 35.0
    ocr_confidence_threshold: float = 0.55
    yolo_model_path: str = "app/models/best.pt"
    yolo_confidence_threshold: float = 0.35
    classifier_confidence_threshold: float = 0.65
    qwen_enabled: bool = False
    qwen_model_name: str = "Qwen/Qwen2.5-VL-3B-Instruct"
    qwen_device: str = "auto"
    qwen_allow_download: bool = False
    qwen_max_image_side: int = 768
    qwen_max_new_tokens: int = 160
    qwen_timeout_seconds: float = 90.0
    qwen_min_available_ram_gb: float = 16.0
    qwen_min_available_vram_gb: float = 8.0
    qwen_min_free_disk_gb: float = 8.0
    temp_file_cleanup: bool = True

    @classmethod
    def from_env(cls) -> "Settings":
        return cls(
            max_file_size_mb=int(os.getenv("MAX_FILE_SIZE_MB", "10")),
            max_pdf_pages=int(os.getenv("MAX_PDF_PAGES", "5")),
            blur_threshold=float(os.getenv("BLUR_THRESHOLD", "35")),
            ocr_confidence_threshold=float(os.getenv("OCR_CONFIDENCE_THRESHOLD", "0.55")),
            yolo_model_path=os.getenv("YOLO_MODEL_PATH", "app/models/best.pt"),
            yolo_confidence_threshold=float(os.getenv("YOLO_CONFIDENCE_THRESHOLD", "0.35")),
            classifier_confidence_threshold=float(
                os.getenv("CLASSIFIER_CONFIDENCE_THRESHOLD", "0.65")
            ),
            qwen_enabled=_bool_env(
                "ENABLE_QWEN", _bool_env("VLM_ENABLED", False)
            ),
            qwen_model_name=os.getenv(
                "QWEN_MODEL_NAME",
                os.getenv("VLM_MODEL_NAME", "Qwen/Qwen2.5-VL-3B-Instruct"),
            ),
            qwen_device=os.getenv("QWEN_DEVICE", os.getenv("VLM_DEVICE", "auto")),
            qwen_allow_download=_bool_env(
                "QWEN_ALLOW_DOWNLOAD", _bool_env("VLM_ALLOW_DOWNLOAD", False)
            ),
            qwen_max_image_side=int(os.getenv("QWEN_MAX_IMAGE_SIDE", "768")),
            qwen_max_new_tokens=int(os.getenv("QWEN_MAX_NEW_TOKENS", "160")),
            qwen_timeout_seconds=float(os.getenv("QWEN_TIMEOUT_SECONDS", "90")),
            qwen_min_available_ram_gb=float(
                os.getenv("QWEN_MIN_AVAILABLE_RAM_GB", "16")
            ),
            qwen_min_available_vram_gb=float(
                os.getenv("QWEN_MIN_AVAILABLE_VRAM_GB", "8")
            ),
            qwen_min_free_disk_gb=float(os.getenv("QWEN_MIN_FREE_DISK_GB", "8")),
            temp_file_cleanup=_bool_env("TEMP_FILE_CLEANUP", True),
        )


settings = Settings.from_env()
