# Indian Government Document Validation API

FastAPI endpoint for checking whether visible content in a PDF or image is consistent with a natural-language description of an Indian government-issued identity document or certificate, and whether the supplied holder name is consistent with the name visible on the document. This is a document-type and name consistency check — not verification of government issuance, identity, or authenticity.

## Architecture

`POST /api/validate-document` accepts exactly **three** multipart fields: `description`, `holder_name`, and `file`.

1. The description parser resolves exactly one supported category (Aadhaar, PAN, Voter ID, Driving Licence, Passport, or any of the supported certificate types).
2. The file service checks extension, MIME type, signatures, size, decoding, and PDF page count. PDFs are rendered page-by-page in memory; uploads are not saved to disk.
3. OpenCV checks blur, resolution, brightness, and contrast, and attempts perspective correction and contrast normalization.
4. PaddleOCR (optional) extracts text and confidence. OCR text and identity numbers are never included in responses.
5. For YOLO-supported identity card types (Aadhaar, PAN, Voter ID), the bundled YOLO11 classifier corroborates the OCR evidence. For general certificates and other document types, the classifier reports `NOT_APPLICABLE_CLASSIFIER` and VLM is used instead.
6. The holder name extracted from OCR lines is compared against the supplied `holder_name` using conservative fuzzy matching. Issuing-authority and officer names are excluded from the comparison.
7. Optional Qwen2.5-VL analysis is corroborative only. For general certificates it provides document-category understanding and a holder-name hint. It cannot approve a document without corroborating OCR evidence.
8. The decision engine compares evidence on each page independently. A `MATCH` (result `YES`) requires: sufficient image quality, consistent document category evidence, and a confirmed holder name match. A `MISMATCH` (result `NO`) requires clear contradictory evidence. Insufficient or conflicting evidence returns `UNABLE_TO_VERIFY`. Each response includes per-component states and a `holder_name_check` object.

The bundled `app/models/best.pt` is a YOLO11n image-classification checkpoint. Its embedded metadata identifies classes `aadhaar`, `other`, `pan`, and `voter`; it is not an object-detection model and does not provide bounding boxes. For document types outside these four classes the classifier reports `NOT_APPLICABLE_CLASSIFIER`.

## Supported document types

The description parser accepts any description that unambiguously identifies one of the following:

**Identity cards:** Aadhaar, PAN card, Voter ID / EPIC, Driving Licence, Passport

**Certificates:** Income certificate, Caste certificate, Residence certificate, Domicile certificate, Birth certificate, Death certificate, Community certificate, Disability certificate, Educational certificate, and other government-issued certificates

The list is extensible — add new entries to `_CATEGORIES` in `app/services/description_service.py`.

## Requirements and installation

Use Python 3.12 for the unified API, YOLO, and PaddleOCR runtime. The host's default Python may differ; activate `.venv` before running tests or starting the server.

Create the unified Python 3.12 environment in GitHub Codespaces:

```bash
python3.12 --version
virtualenv -p /usr/bin/python3.12 .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip install 'torch==2.6.0+cpu' 'torchvision==0.21.0+cpu' \
  --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements-ml.txt
python -m pip uninstall -y opencv-python opencv-contrib-python
python -m pip install --force-reinstall --no-deps 'opencv-python-headless==4.11.0.86'
```

Activate it in later terminal sessions with `source .venv/bin/activate` (Windows: `.venv\Scripts\activate`).

Qwen2.5-VL-3B is a separate optional dependency set:

```bash
python -m pip install -r requirements-vlm.txt
```

Set `ENABLE_QWEN=true` to enable Qwen. The default model is `Qwen/Qwen2.5-VL-3B-Instruct`; alternate remote model IDs including 7B and 72B are rejected. `VLM_MODEL_NAME` or `QWEN_MODEL_NAME` may point to a local 3B checkpoint directory. Loading is local-only by default; `VLM_ALLOW_DOWNLOAD=true` or `QWEN_ALLOW_DOWNLOAD=true` explicitly permits downloading model weights. The service refuses initialization below 16 GiB available RAM.

The current Codespace does **not** have enough resources to run Qwen safely (2 CPU cores, no GPU, ~2.5 GiB available RAM). Qwen remains disabled. The service refuses initialization below 16 GiB available RAM.

### Runtime audit status

| Component | Status |
| --- | --- |
| OpenCV headless 4.11.0.86 | Pass — imported and used for preprocessing |
| PyTorch 2.6.0+cpu | Pass — imported, used for YOLO inference |
| YOLO11 classifier (`best.pt`) | Pass — loaded, four classes verified, synthetic inference tested |
| PaddlePaddle 3.3.1 + PaddleOCR 2.10.0 | Pass — engine initialized, synthetic inference tested |
| Holder name service | Implemented — unit tested with synthetic OCR lines; not tested against real documents |
| General certificate VLM path | Implemented — unit tested with mocked VLM; not inference-tested (Qwen disabled) |
| Qwen2.5-VL-3B | Disabled — dependencies not installed, weights not cached, insufficient RAM |
| CUDA/GPU | Unavailable — CPU-only |

## Configuration

Copy `.env.example` to `.env` and set values for your deployment.

| Variable | Default | Purpose |
| --- | --- | --- |
| `MAX_FILE_SIZE_MB` | `10` | Maximum uploaded file size |
| `MAX_PDF_PAGES` | `5` | Maximum pages rendered from a PDF |
| `BLUR_THRESHOLD` | `35` | Minimum Laplacian-variance sharpness score |
| `OCR_CONFIDENCE_THRESHOLD` | `0.55` | Minimum PaddleOCR line confidence |
| `YOLO_MODEL_PATH` | `app/models/best.pt` | Bundled Ultralytics classification weights path |
| `CLASSIFIER_CONFIDENCE_THRESHOLD` | `0.65` | Minimum confidence for the bundled image-classification result |
| `ENABLE_QWEN` | `false` | Explicitly enable optional Qwen2.5-VL-3B inference |
| `VLM_MODEL_NAME` | `Qwen/Qwen2.5-VL-3B-Instruct` | Exact 3B model ID or local checkpoint directory (alias: `QWEN_MODEL_NAME`) |
| `VLM_ALLOW_DOWNLOAD` | `false` | Permit model-file downloads (alias: `QWEN_ALLOW_DOWNLOAD`) |
| `QWEN_DEVICE` | `auto` | `auto`, `cpu`, or a supported Torch device |
| `QWEN_MAX_IMAGE_SIDE` | `768` | Maximum Qwen input image dimension, in pixels |
| `QWEN_MAX_NEW_TOKENS` | `160` | Maximum structured-response generation length |
| `QWEN_TIMEOUT_SECONDS` | `90` | Generation time limit |
| `QWEN_MIN_AVAILABLE_RAM_GB` | `16` | Available system RAM required for CPU model load |
| `QWEN_MIN_AVAILABLE_VRAM_GB` | `8` | Available GPU memory required for CUDA model load |
| `QWEN_MIN_FREE_DISK_GB` | `8` | Free disk required before explicitly permitted downloads |
| `TEMP_FILE_CLEANUP` | `true` | Reserved for disk-backed processing; current processing stays in memory |

## Run the API

```bash
source .venv/bin/activate
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

Swagger UI: <http://localhost:8000/docs>

Health check: <http://localhost:8000/health>

Model integration status: <http://localhost:8000/health/models>

The endpoint takes exactly **three** multipart fields:

```bash
curl -X POST http://localhost:8000/api/validate-document \
  -F 'description=This is an Indian PAN card.' \
  -F 'holder_name=Deepika Yeluri' \
  -F 'file=@pan_sample.jpg;type=image/jpeg'
```

Supported extensions and signatures: PDF, JPG, JPEG, and PNG. Unsupported descriptions produce HTTP 422; invalid or corrupted files produce HTTP 400; size/page limits produce HTTP 413.

Example successful response:

```json
{
  "match": true,
  "result": "YES",
  "status": "MATCH",
  "expected_document": "PAN",
  "detected_document": "PAN",
  "holder_name_check": {
    "status": "MATCH",
    "name_match": true,
    "evidence": "Supplied name is consistent with the identified holder name field."
  },
  "reason": "OCR indicators, visible layout, and the trained visual classifier agree with the supplied description and holder name. This does not verify government authenticity.",
  "checks": {
    "image_quality": "PASSED",
    "ocr": "PASSED",
    "document_detection": "NOT_APPLICABLE_CLASSIFIER",
    "classifier_analysis": "PASSED",
    "visual_analysis": "PASSED",
    "vlm_analysis": "NOT_CONFIGURED"
  }
}
```

`holder_name_check.status` is one of `MATCH`, `MISMATCH`, or `UNABLE_TO_VERIFY`. No OCR text, Aadhaar/PAN/EPIC numbers, addresses, or dates of birth are returned.

## Tests

```bash
pytest -q
```

Run end-to-end model inference tests with:

```bash
RUN_OCR_INTEGRATION=1 RUN_API_ML_INTEGRATION=1 python -m pytest -q
```

## Labelled dataset evaluation

The manifest template at [tests/evaluation/dataset/manifest.csv](./tests/evaluation/dataset/manifest.csv) now includes a `holder_name` column. Copy it to the git-ignored `manifest.local.csv` and fill in all fields including `holder_name` for each sample.

```bash
cp tests/evaluation/dataset/manifest.csv tests/evaluation/dataset/manifest.local.csv
python tests/evaluation/scripts/run_evaluation.py \
  --manifest tests/evaluation/dataset/manifest.local.csv
```

The evaluator records `holder_name_status` per sample in addition to the existing decision and classifier metrics.

## Limitations and privacy

- This API checks description and name consistency only. It does not verify government issuance, identity, or document authenticity.
- Holder name matching uses conservative fuzzy matching against OCR-extracted text. It cannot detect forged names that visually resemble the supplied name, and it may return `UNABLE_TO_VERIFY` when the name field is not clearly structured or readable.
- For general certificates (non-YOLO types), a `MATCH` requires VLM to be enabled and available. Without VLM, the API returns `UNABLE_TO_VERIFY` for these document types.
- OCR and model inference errors are surfaced as unavailable checks without exposing extracted content. Uploads are processed in memory and are not persisted or logged.
- Use HTTPS, access controls, rate limits, retention controls, and appropriate legal/privacy safeguards in any deployment that handles identity documents.
