# Indian Government Document Validation API

FastAPI endpoint for checking whether visible content in a PDF or image is consistent with a natural-language description of an Indian government-issued identity document or certificate, and whether the supplied holder name is consistent with the name visible on the document. This is a document-type and name consistency check — not verification of government issuance, identity, or authenticity.

## Architecture

`POST /api/validate-document` accepts exactly **three** multipart fields: `description`, `holder_name`, and `file`.

1. The description parser resolves exactly one supported category (Aadhaar, PAN, Voter ID, Driving Licence, Passport, or any of the supported certificate types).
2. The file service checks extension, MIME type, signatures, size, decoding, and PDF page count. PDFs are rendered page-by-page in memory; uploads are not saved to disk.
3. OpenCV checks blur, resolution, brightness, and contrast, and attempts perspective correction and contrast normalization.
4. PaddleOCR extracts text and confidence. OCR text and identity numbers are never included in responses.
5. Qwen2.5-VL-3B is the visual document classifier for every supported category. OCR category indicators and layout are corroborating evidence where available; the VLM can still classify when OCR is unavailable.
6. The holder name extracted from OCR lines is compared against the supplied `holder_name` using conservative fuzzy matching. A VLM holder-name hint is corroborative only and cannot replace OCR evidence. Issuing-authority and officer names are excluded from the OCR comparison.
7. The decision engine requires sufficient image quality, a VLM category match, and a confirmed holder-name match for `MATCH` (result `YES`). Clear contradictory category or name evidence returns `MISMATCH` (result `NO`); unavailable, insufficient, or conflicting evidence returns `UNABLE_TO_VERIFY`. Each response includes per-component states and a `holder_name_check` object.

## Hardware Requirements

| Component | Minimum | Recommended |
| --- | --- | --- |
| RAM | 8 GB total | 16 GB total |
| Available RAM (Qwen enabled) | 4 GB free | 8 GB free |
| CPU | Any x86-64 | Intel/AMD 6+ cores |
| GPU | Not required | NVIDIA 8+ GB VRAM |
| Disk (model weights) | 10 GB free | 20 GB free |
| Python | 3.12 | 3.12 |

**Qwen2.5-VL-3B on CPU:** Loads in bfloat16 (~3.8 GB), inference ~90–120s per image on a 6-core CPU. On NVIDIA GPU with 8+ GB VRAM, inference is ~5–15s.

**Without Qwen:** Validation returns `UNABLE_TO_VERIFY` for every document category. Qwen is opt-in because its model weights and hardware requirements are substantial.

## Supported document types

The description parser accepts any description that unambiguously identifies one of the following:

**Identity cards:** Aadhaar, PAN card, Voter ID / EPIC, Driving Licence, Passport

**Certificates:** Income certificate, Caste certificate, Residence certificate, Domicile certificate, Birth certificate, Death certificate, Community certificate, Disability certificate, Educational certificate, and other government-issued certificates

The list is extensible — add new entries to `_CATEGORIES` in `app/services/description_service.py`.

## Requirements and installation

Use Python 3.12. The project requires a virtual environment.

### Windows (local)

```bat
py -3.12 -m venv .venv
.venv\Scripts\activate
python -m pip install -r requirements.txt
python -m pip install torch==2.6.0+cpu torchvision==0.21.0+cpu --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements-ml.txt
python -m pip uninstall -y opencv-python opencv-contrib-python
python -m pip install --force-reinstall --no-deps opencv-python-headless==4.11.0.86
python -m pip install -r requirements-vlm.txt
```

### Linux / GitHub Codespaces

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
python -m pip install -r requirements-vlm.txt
```

Activate in later sessions: `.venv\Scripts\activate` (Windows) or `source .venv/bin/activate` (Linux/macOS).

### PaddleOCR note (Windows)

PaddlePaddle 3.x has an oneDNN regression on Intel 12th-gen CPUs on Windows. Use PaddlePaddle 2.6.2 (pinned in `requirements-ocr.txt`). Also pin `albumentations==1.3.1` to avoid a torch `shm.dll` import conflict on Windows.

## Configuration

Copy `.env.example` to `.env` and set values for your deployment.

| Variable | Default | Purpose |
| --- | --- | --- |
| `MAX_FILE_SIZE_MB` | `10` | Maximum uploaded file size |
| `MAX_PDF_PAGES` | `5` | Maximum pages rendered from a PDF |
| `BLUR_THRESHOLD` | `35` | Minimum Laplacian-variance sharpness score |
| `OCR_CONFIDENCE_THRESHOLD` | `0.55` | Minimum PaddleOCR line confidence |
| `ENABLE_QWEN` | `false` | Explicitly enable optional Qwen2.5-VL-3B inference |
| `VLM_MODEL_NAME` | `Qwen/Qwen2.5-VL-3B-Instruct` | Exact 3B model ID or local checkpoint directory (alias: `QWEN_MODEL_NAME`) |
| `VLM_ALLOW_DOWNLOAD` | `false` | Permit model-file downloads (alias: `QWEN_ALLOW_DOWNLOAD`) |
| `QWEN_DEVICE` | `auto` | `auto`, `cpu`, or a supported Torch device |
| `QWEN_MAX_IMAGE_SIDE` | `768` | Maximum Qwen input image dimension, in pixels |
| `QWEN_MAX_NEW_TOKENS` | `96` | Maximum structured-response generation length; lower values can reduce CPU inference time |
| `QWEN_TIMEOUT_SECONDS` | `90` | Generation time limit |
| `QWEN_MIN_AVAILABLE_RAM_GB` | `16` | Available system RAM required for CPU model load (set to `4` for bfloat16 CPU loading) |
| `QWEN_MIN_AVAILABLE_VRAM_GB` | `8` | Available GPU memory required for CUDA model load |
| `QWEN_MIN_FREE_DISK_GB` | `8` | Free disk required before explicitly permitted downloads |
| `TEMP_FILE_CLEANUP` | `true` | Reserved for disk-backed processing; current processing stays in memory |

### Enabling Qwen on a machine with 16 GB RAM (CPU-only)

The model loads in bfloat16 and uses ~3.8 GB. Set:

```env
ENABLE_QWEN=true
VLM_ALLOW_DOWNLOAD=true
QWEN_MIN_AVAILABLE_RAM_GB=4
QWEN_DEVICE=cpu
QWEN_MAX_IMAGE_SIDE=512
QWEN_TIMEOUT_SECONDS=300
```

Model weights (~7.6 GB) are downloaded to `~/.cache/huggingface/hub/` on first run.

## Run the API

```bat
.venv\Scripts\activate
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

Swagger UI: <http://localhost:8000/docs>

Health check: <http://localhost:8000/health>

Model integration status: <http://localhost:8000/health/models>

The endpoint takes exactly **three** multipart fields:

```bash
curl -X POST http://localhost:8000/api/validate-document \
  -F "description=This is an Indian PAN card." \
  -F "holder_name=Deepika Yeluri" \
  -F "file=@pan_sample.jpg;type=image/jpeg"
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
  "reason": "VLM and available OCR evidence are consistent with the supplied description and holder name. This does not verify government authenticity.",
  "checks": {
    "image_quality": "PASSED",
    "ocr": "PASSED",
    "document_detection": "PASSED",
    "visual_analysis": "PASSED",
    "vlm_analysis": "PASSED"
  }
}
```

`holder_name_check.status` is one of `MATCH`, `MISMATCH`, or `UNABLE_TO_VERIFY`. No OCR text, Aadhaar/PAN/EPIC numbers, addresses, or dates of birth are returned.

## Tests

```bat
pytest -q
```

Run the real OCR integration and API pipeline tests with:

```bat
set RUN_OCR_INTEGRATION=1
set RUN_API_ML_INTEGRATION=1
python -m pytest tests\test_model_integration.py -v
```

Or use the provided batch script:

```bat
scripts\run_integration.bat
```

## Labelled dataset evaluation

The manifest template at [tests/evaluation/dataset/manifest.csv](./tests/evaluation/dataset/manifest.csv) now includes a `holder_name` column. Copy it to the git-ignored `manifest.local.csv` and fill in all fields including `holder_name` for each sample.

```bash
cp tests/evaluation/dataset/manifest.csv tests/evaluation/dataset/manifest.local.csv
python tests/evaluation/scripts/run_evaluation.py \
  --manifest tests/evaluation/dataset/manifest.local.csv
```

The evaluator records `holder_name_status`, the VLM category, and decision metrics for each sample.

## Runtime audit status

| Component | Status |
| --- | --- |
| OpenCV headless 4.11.0.86 | INFERENCE VERIFIED — imported and used for preprocessing |
| PyTorch 2.6.0+cpu | REQUIRED — used by Qwen2.5-VL |
| PaddleOCR 2.10.0 + PaddlePaddle 2.6.2 | INFERENCE VERIFIED — engine initialized, synthetic inference tested |
| Holder name service | INFERENCE VERIFIED — unit tested with synthetic OCR lines |
| Qwen2.5-VL-3B | MOCKED UNIT TESTS — configure and verify the model locally before deployment |
| CUDA/GPU | NOT AVAILABLE — CPU-only on this machine |

## Troubleshooting

**PaddleOCR fails with `NotFoundError: OneDnnContext`**
Downgrade PaddlePaddle: `pip install paddlepaddle==2.6.2`

**`OSError: shm.dll` when importing PaddleOCR**
Downgrade albumentations: `pip install albumentations==1.3.1`

**PyTorch is unavailable after PaddleOCR initializes**
Restart the API after updating the code. With Qwen enabled, the app now imports Torch before initializing PaddleOCR because their Windows DLL load order can conflict.

**Qwen fails with `Insufficient available RAM`**
Set `QWEN_MIN_AVAILABLE_RAM_GB=4` in `.env` for bfloat16 CPU loading.

**Qwen architecture check fails**
Ensure `VLM_MODEL_NAME=Qwen/Qwen2.5-VL-3B-Instruct` exactly. Only the 3B variant is supported.

**Tests fail with 422 on `/api/validate-document`**
The endpoint requires all three fields: `description`, `holder_name`, and `file`.

## Limitations and privacy

- This API checks description and name consistency only. It does not verify government issuance, identity, or document authenticity.
- Holder name matching uses conservative fuzzy matching against OCR-extracted text; a VLM name hint is corroborative only. It cannot detect forged names that visually resemble the supplied name, and it may return `UNABLE_TO_VERIFY` when the name field is not clearly structured or readable.
- For every supported document type, a `MATCH` requires VLM to be enabled and available. Without VLM, the API returns `UNABLE_TO_VERIFY`.
- Qwen CPU inference is slow (~90–120s per image). For production use, a GPU with 8+ GB VRAM is strongly recommended.
- OCR and model inference errors are surfaced as unavailable checks without exposing extracted content. Uploads are processed in memory and are not persisted or logged.
- Use HTTPS, access controls, rate limits, retention controls, and appropriate legal/privacy safeguards in any deployment that handles identity documents.
