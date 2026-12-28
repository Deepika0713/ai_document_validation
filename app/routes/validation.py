from fastapi import APIRouter, File, Form, HTTPException, UploadFile

from app.config import settings
from app.schemas.validation_schema import ValidationResponse
from app.services.description_service import UnsupportedDocumentDescription
from app.services.file_service import (
    FileProcessingError,
    FileTooLargeError,
    TooManyPagesError,
)
from app.services.validation_service import validate_document

router = APIRouter(prefix="/api", tags=["document validation"])


@router.post("/validate-document")
async def validate_document_endpoint(
    description: str = Form(..., min_length=1, max_length=500),
    holder_name: str = Form(..., min_length=1, max_length=200),
    file: UploadFile = File(...),
) -> ValidationResponse:
    try:
        if file.size is not None and file.size > settings.max_file_size_mb * 1024 * 1024:
            raise FileTooLargeError(
                f"File exceeds the {settings.max_file_size_mb} MB size limit."
            )
        data = await file.read()
        return validate_document(
            description, holder_name, file.filename or "", file.content_type, data
        )
    except UnsupportedDocumentDescription as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except FileTooLargeError as exc:
        raise HTTPException(status_code=413, detail=str(exc)) from exc
    except TooManyPagesError as exc:
        raise HTTPException(status_code=413, detail=str(exc)) from exc
    except FileProcessingError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    finally:
        await file.close()
