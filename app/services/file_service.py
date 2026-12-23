from dataclasses import dataclass

import cv2
import numpy as np
import pymupdf as fitz

from app.config import settings


class FileProcessingError(ValueError):
    pass


class FileTooLargeError(FileProcessingError):
    pass


class TooManyPagesError(FileProcessingError):
    pass


@dataclass
class DocumentPage:
    image: np.ndarray
    page_number: int


_MIME_BY_EXTENSION = {
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".png": "image/png",
    ".pdf": "application/pdf",
}


def _validate_image_signature(data: bytes, extension: str) -> None:
    if extension in {".jpg", ".jpeg"} and not data.startswith(b"\xff\xd8\xff"):
        raise FileProcessingError("File contents do not match a JPEG image.")
    if extension == ".png" and not data.startswith(b"\x89PNG\r\n\x1a\n"):
        raise FileProcessingError("File contents do not match a PNG image.")


def _decode_image(data: bytes) -> np.ndarray:
    image = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None or image.size == 0:
        raise FileProcessingError("The uploaded image is corrupted or cannot be decoded.")
    return image


def process_upload(filename: str, content_type: str | None, data: bytes) -> list[DocumentPage]:
    extension = "." + filename.rsplit(".", 1)[-1].lower() if "." in filename else ""
    if extension not in _MIME_BY_EXTENSION:
        raise FileProcessingError("Only PDF, JPG, JPEG, and PNG files are supported.")
    if not data:
        raise FileProcessingError("The uploaded file is empty.")
    if len(data) > settings.max_file_size_mb * 1024 * 1024:
        raise FileTooLargeError(f"File exceeds the {settings.max_file_size_mb} MB size limit.")

    expected_mime = _MIME_BY_EXTENSION[extension]
    supplied_mime = (content_type or "").split(";", 1)[0].strip().lower()
    if supplied_mime not in {"", "application/octet-stream", expected_mime}:
        raise FileProcessingError("The declared content type does not match the file extension.")

    if extension == ".pdf":
        if not data.startswith(b"%PDF-"):
            raise FileProcessingError("File contents do not match a PDF document.")
        try:
            document = fitz.open(stream=data, filetype="pdf")
        except Exception as exc:
            raise FileProcessingError("The uploaded PDF is corrupted or cannot be opened.") from exc
        try:
            if document.page_count < 1:
                raise FileProcessingError("The PDF contains no pages.")
            if document.page_count > settings.max_pdf_pages:
                raise TooManyPagesError(
                    f"PDF exceeds the {settings.max_pdf_pages} page limit."
                )
            pages = []
            for index, page in enumerate(document):
                pixmap = page.get_pixmap(matrix=fitz.Matrix(2, 2), alpha=False)
                image = cv2.imdecode(
                    np.frombuffer(pixmap.tobytes("png"), dtype=np.uint8), cv2.IMREAD_COLOR
                )
                if image is None:
                    raise FileProcessingError("A PDF page could not be rendered.")
                pages.append(DocumentPage(image=image, page_number=index + 1))
            return pages
        except (FileProcessingError, TooManyPagesError):
            raise
        except Exception as exc:
            raise FileProcessingError(
                "The PDF is corrupted, encrypted, or contains a page that cannot be rendered."
            ) from exc
        finally:
            document.close()

    _validate_image_signature(data, extension)
    return [DocumentPage(image=_decode_image(data), page_number=1)]
