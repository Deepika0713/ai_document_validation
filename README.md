# Indian Identity Document Validation API

FastAPI endpoint for checking whether visible content in a PDF or image is consistent with a natural-language description of an Aadhaar, PAN, or Voter ID (EPIC) document. This is a document-type consistency check—not verification of government issuance, identity, or authenticity.

## Architecture

`POST /api/validate-document` accepts the two multipart fields `description` and `file`.

1. The description parser resolves exactly one supported category.
2. The file service checks extension, MIME type, signatures, size, decoding, and PDF page count. PDFs are rendered page-by-page in memory; uploads are not saved to disk.
3. OpenCV checks blur, resolution, brightness, and contrast, and attempts perspective correction and contrast normalization.
4. PaddleOCR (optional) extracts text and confidence. Classification requires indicators from multiple independent text groups; OCR text and identity numbers are never included in responses.
5. The bundled Ultralytics YOLO11 classification model analyzes each usable page and classifies it as Aadhaar, PAN, Voter ID, or `other`. Its prediction is combined with OCR; disagreement returns `UNABLE_TO_VERIFY`.
6. Optional Qwen2.5-VL analysis is corroborative only. It cannot supply a category in the absence of OCR evidence or override conflicting OCR evidence.
7. The decision engine compares evidence on each page independently. A `MATCH` requires sufficient image quality, multiple OCR indicators, a structured visible layout, and a confident YOLO prediction for the same category on that page. Any same-page OCR/classifier disagreement, including a confident `other` prediction, returns `UNABLE_TO_VERIFY`. Each response includes per-component states such as `UNAVAILABLE` or `NOT_CONFIGURED`.

The bundled `app/models/best.pt` is a YOLO11n image-classification checkpoint. Its embedded metadata identifies classes `aadhaar`, `other`, `pan`, and `voter`; it is not an object-detection model and does not provide bounding boxes. Landscape/portrait classifier inputs are padded to square after image correction to avoid losing document edges to classifier center-cropping. Multiple OCR indicators and a structured layout are also required for a `MATCH`; the classifier is visual corroboration, not proof of authenticity. A separate licensed reference specimen set is not included.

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
The headless OpenCV reinstall avoids GUI OpenCV libraries that fail to import in this Codespaces image. PaddleOCR model weights download from Paddle's model hosting on first OCR use; no uploaded document is sent to that service. The YOLO checkpoint is loaded lazily and is not downloaded. Python 3.12 requirements pin NumPy below 2 for the tested Paddle stack.

Ultralytics and PaddleOCR declare GUI `opencv-python` (PaddleOCR also declares `opencv-contrib-python`) even though headless OpenCV supplies the required `cv2` API. The commands remove GUI wheels so only `opencv-python-headless` remains installed. `pip check` still reports these upstream distribution metadata dependencies as missing; imports and model inference work with the headless build. Do not install GUI and headless OpenCV together.

Qwen2.5-VL-3B is a separate optional dependency set. It reuses the installed PyTorch rather than installing or upgrading it:

```bash
python -m pip install -r requirements-vlm.txt
```

Set `ENABLE_QWEN=true` to enable Qwen. The default model is `Qwen/Qwen2.5-VL-3B-Instruct`; alternate remote model IDs, including 7B and 72B, are rejected. `QWEN_MODEL_NAME` may instead point to a local 3B checkpoint directory. Loading is local-only by default; `QWEN_ALLOW_DOWNLOAD=true` explicitly permits downloading model weights, but uploaded documents are always processed locally. Image size, output token count, inference timeout, and minimum free RAM/disk are configurable through the QWEN settings below.

The current Codespace does **not** have enough resources to run this model safely: it has 2 CPU cores, no CUDA/GPU, and only about 2.5 GiB RAM available at the latest health check (available RAM fluctuates; an earlier assessment measured 3.8 GiB). There is about 6.7 GiB free on the model-cache filesystem. Qwen2.5-VL-3B weights require roughly 6 GiB or more on disk; this service uses float32 on CPU, so weights alone can occupy about 12 GiB, before inference working memory. The model is not cached. I did not install Transformers/Qwen dependencies or download weights, and Qwen remains disabled. The service refuses initialization below 16 GiB available RAM and checks free disk before an explicitly enabled download.

### Runtime audit status

The unified runtime was verified in the project-local Python 3.12.3 environment. An end-to-end FastAPI test used both real model integrations in the same interpreter and processed synthetic image and PDF-page inputs. These are synthetic integration checks, not document-accuracy measurements.

| Component | Python version | Installed | Initialized | Inference tested | Status |
| --- | --- | --- | --- | --- | --- |
| OpenCV headless | 3.12.3 | 4.11.0.86 | Imported | Image preprocessing via endpoint | Pass |
| PyTorch CPU | 3.12.3 | 2.6.0+cpu | Imported | YOLO inference | Pass |
| YOLO11 classifier | 3.12.3 | Ultralytics 8.4.254 | `best.pt` loaded; four classes verified | Synthetic image and API request | Pass |
| PaddlePaddle CPU | 3.12.3 | 3.3.1 | Imported | PaddleOCR backend inference | Pass |
| PaddleOCR | 3.12.3 | 2.10.0 | Engine initialized | Synthetic image and PDF pages via API | Pass |
| Qwen2.5-VL-3B | 3.12.3 | Transformers/Qwen dependencies not installed; weights not cached | No | No | Disabled: insufficient RAM/disk |
| CUDA/GPU | 3.12.3 | Not applicable | Unavailable | CPU inference used | CPU-only |

The host's default Python 3.14 remains separate and cannot run PaddleOCR. The API uses YOLO and PaddleOCR in the same process when launched with `.venv` activated. Qwen was not installed or loaded because the runtime has no GPU and limited available memory; it remains optional and local-only by default.

## Configuration

Copy `.env.example` to `.env` and set values for your deployment. Export the values in the shell or use your deployment's environment-variable configuration; this application does not load `.env` files itself.

| Variable | Default | Purpose |
| --- | --- | --- |
| `MAX_FILE_SIZE_MB` | `10` | Maximum uploaded file size |
| `MAX_PDF_PAGES` | `5` | Maximum pages rendered from a PDF |
| `BLUR_THRESHOLD` | `35` | Minimum Laplacian-variance sharpness score |
| `OCR_CONFIDENCE_THRESHOLD` | `0.55` | Minimum PaddleOCR line confidence |
| `YOLO_MODEL_PATH` | `app/models/best.pt` | Bundled Ultralytics classification weights path |
| `YOLO_CONFIDENCE_THRESHOLD` | `0.35` | Reserved for a separately configured object detector; this checkpoint is a classifier |
| `CLASSIFIER_CONFIDENCE_THRESHOLD` | `0.65` | Minimum confidence for the bundled image-classification result |
| `ENABLE_QWEN` | `false` | Explicitly enable optional Qwen2.5-VL-3B inference |
| `QWEN_MODEL_NAME` | `Qwen/Qwen2.5-VL-3B-Instruct` | Exact 3B model ID or local checkpoint directory |
| `QWEN_DEVICE` | `auto` | `auto`, `cpu`, or a supported Torch device |
| `QWEN_ALLOW_DOWNLOAD` | `false` | Permit model-file downloads; local-only otherwise |
| `QWEN_MAX_IMAGE_SIDE` | `768` | Maximum Qwen input image dimension, in pixels |
| `QWEN_MAX_NEW_TOKENS` | `160` | Maximum structured-response generation length |
| `QWEN_TIMEOUT_SECONDS` | `90` | Generation time limit |
| `QWEN_MIN_AVAILABLE_RAM_GB` | `16` | Available system RAM required for CPU model load |
| `QWEN_MIN_AVAILABLE_VRAM_GB` | `8` | Available GPU memory required for CUDA model load |
| `QWEN_MIN_FREE_DISK_GB` | `8` | Free disk required before explicitly permitted downloads |
| `TEMP_FILE_CLEANUP` | `true` | Reserved for deployments that add disk-backed processing; current processing stays in memory |

### Model notes

- **YOLO classifier:** `app/models/best.pt` is bundled and classifies `aadhaar`, `other`, `pan`, and `voter`. It is not a bounding-box detector; `document_detection` therefore reports `NOT_APPLICABLE_CLASSIFIER`. The checkpoint metadata identifies Ultralytics version `8.4.245` and an AGPL-3.0 license. Review and comply with the checkpoint's license terms before redistribution or deployment.
- **Visual evidence:** The trained classifier is combined with OCR indicators and visible text layout. Its accuracy has not been independently evaluated in this repository, and no separate licensed reference specimen set is included.
- **Qwen2.5-VL-3B:** Optional, disabled by default, and local-only unless `QWEN_ALLOW_DOWNLOAD=true`. Its structured output is corroborative only; it cannot approve a document without same-page OCR, YOLO, quality, and layout agreement. Memory/timeout failures return unavailable and the existing pipeline remains usable.

## Run the API

```bash
source .venv/bin/activate
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

Swagger UI: <http://localhost:8000/docs>

Health check: <http://localhost:8000/health>

Model integration status (does not initialize/download OCR or Qwen weights): <http://localhost:8000/health/models>

The endpoint takes exactly two primary multipart fields:

```bash
curl -X POST http://localhost:8000/api/validate-document \
  -F 'description=This is an Indian PAN card.' \
  -F 'file=@pan_sample.jpg;type=image/jpeg'
```

Supported extensions and signatures: PDF, JPG, JPEG, and PNG. Unsupported descriptions produce HTTP 422; invalid, corrupted, or mismatched file content produces HTTP 400; file and page limits produce HTTP 413.

Example successful response (optional integrations report their actual state):

```json
{
  "match": true,
  "result": "YES",
  "status": "MATCH",
  "expected_document": "PAN",
  "detected_document": "PAN",
  "reason": "Uploaded document content and visible structure match the supplied description. This does not verify government authenticity.",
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

Ambiguous or low-quality evidence returns `"match": null` and `"result": "UNABLE_TO_VERIFY"`. No OCR text, Aadhaar/PAN/EPIC numbers, addresses, or dates of birth are returned.

## Tests

```bash
pytest -q
```

The suite covers synthetic OCR/classifier agreement and disagreement, a handwritten-keyword note, page-local multi-page evidence, a low-confidence occlusion simulation, blur and resolution gates, rotated and perspective-distorted synthetic cards, model-load failure handling, and actual checkpoint inference. Run end-to-end model inference tests with:

```bash
RUN_OCR_INTEGRATION=1 RUN_API_ML_INTEGRATION=1 python -m pytest -q
```

These are synthetic integration tests, not measurements of real-document accuracy. Use `.venv/bin/python` so OCR and YOLO share the same interpreter.

### Evaluation status and risks

No labelled, authorised, masked identity-document test dataset is present in this repository. Therefore precision, recall, F1-score, and a confusion matrix have **not** been calculated; synthetic unit tests and a random-image model smoke test are not substitutes for those metrics. Run quantitative evaluation only on a representative labelled set with consent and appropriate safeguards.

False-positive risks include a confidently misclassified handwritten/fabricated card-like page, OCR reading multiple document indicators from non-document content, and visual design variations outside the model's training distribution. Requiring same-page OCR, classifier, and layout agreement reduces but cannot eliminate these risks; the result is never an authenticity decision. False negatives can result from unseen official layouts, non-English text (the OCR configuration currently uses English), low resolution, glare, rotation, perspective, cropping, or obstruction. Confidence/quality thresholds are not calibrated against a labelled validation set. Partial obstruction is not explicitly localized; its synthetic test exercises the low-confidence refusal path, not real occluded-document recognition.

Do not add unmasked identity documents to the repository. Use a separately controlled, consented and appropriately masked evaluation dataset before making accuracy claims or tuning deployment thresholds.

## Labelled dataset evaluation

The repository includes an empty, git-ignored media dataset structure and a manifest template at [tests/evaluation/dataset/manifest.csv](./tests/evaluation/dataset/manifest.csv). Add authorised, appropriately masked or synthetic files under the relevant folders. Fill in the relative file path, expected category/result, API description, required `quality_category` (`clear` or `degraded`), detailed `image_condition`, source type, and non-sensitive notes. Use `mixed` for PDFs with different document classes on separate pages. Do not include OCR content or personal information in filenames or notes.

Run the in-process API evaluation in Codespaces from the repository root:

```bash
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip install 'torch==2.6.0+cpu' 'torchvision==0.21.0+cpu' \
  --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements-ml.txt
python -m pip uninstall -y opencv-python opencv-contrib-python
python -m pip install --force-reinstall --no-deps 'opencv-python-headless==4.11.0.86'
python tests/evaluation/scripts/run_evaluation.py
```

Compare several classifier confidence thresholds without changing the configured production threshold:

```bash
python tests/evaluation/scripts/run_evaluation.py --thresholds 0.35,0.50,0.65,0.75,0.85
```

The evaluator uses the actual in-process FastAPI endpoint and model services; it does not send files to external APIs. It writes `predictions.csv`, `metrics.json`, `confusion_matrix.csv`, and `evaluation_report.md` under [results/](./tests/evaluation/results/), with additional threshold and category reports. Prediction files remain git-ignored; the Markdown report uses anonymous sample IDs. Metrics distinguish three-state API decisions from raw document-category classification and separate clear from degraded samples. The current manifest has no samples, so real labelled accuracy, precision, recall, F1, confusion-matrix counts, and threshold performance are unavailable. Follow [tests/evaluation/README.md](./tests/evaluation/README.md) for metric definitions and privacy guidance. Synthetic tests are not real-world accuracy measurements.

## Limitations and privacy

- This API checks description/content consistency only and is not a government authenticity, identity, or fraud-detection service.
- Without PaddleOCR, a classifier prediction may be reported, but the API returns `UNABLE_TO_VERIFY` because a match requires OCR support. If Ultralytics/PyTorch is unavailable, the classifier check reports unavailable and a match is not returned. Qwen is disabled by default.
- `/health/models` reports package imports, model initialization, generic load/inference errors, and CPU/GPU status without exposing configured model paths. YOLO status may load the local checkpoint; PaddleOCR package status imports its library but does not initialize OCR weights; Qwen status does not load or download weights.
- Blur, resolution, brightness, and contrast have configurable checks. Perspective correction is best-effort; partial obstruction and crop detection are not reliably solved without a trained, validated document-region/classification model. Ambiguous cases should not be treated as a match.
- OCR and model inference errors are surfaced as unavailable checks without exposing extracted content. Uploads and rendered PDF pages are processed in memory and are not persisted or logged.
- Use HTTPS, access controls, rate limits, retention controls, and appropriate legal/privacy safeguards in any deployment that handles identity documents.
