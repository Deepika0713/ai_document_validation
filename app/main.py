from dotenv import load_dotenv
load_dotenv()

from fastapi import FastAPI

from app.routes.validation import router as validation_router
from app.services.model_status_service import get_model_status

app = FastAPI(
    title="Indian Identity Document Validation API",
    description=(
        "Checks whether visible document content is consistent with a description. "
        "It does not verify government-issued authenticity."
    ),
    version="1.0.0",
)
app.include_router(validation_router)


@app.get("/health", tags=["health"])
def health():
    return {"status": "ok"}


@app.get("/health/models", tags=["health"])
def model_health():
    return get_model_status()
