# Real-world validation evaluation

This framework evaluates the existing FastAPI endpoint in-process through FastAPI `TestClient`. It does not contact or upload documents to an external service. Endpoint request time, including failed HTTP requests, is measured; preflight manifest/file errors have no processing time and are reported separately.

## Add samples and labels

Follow [dataset/README.md](./dataset/README.md). Add authorised and masked or synthetic files under `dataset/`, copy the tracked template to the git-ignored `dataset/manifest.local.csv`, and add one row per file there. The required columns are:

`filename, expected_category, expected_result, description, quality_category, image_condition, source_type, notes`

Categories are `aadhaar`, `pan`, `voter`, `other`, `handwritten`, and `mixed`; expected decisions are `YES`, `NO`, and `UNABLE_TO_VERIFY`. `quality_category` must be `clear` or `degraded`; `image_condition` describes the specific capture condition. `handwritten` maps to the model's `other` class because the checkpoint has no handwritten class. `mixed` is for multi-page samples with different document classes and maps to `MULTIPLE` in the category confusion matrix.

Use anonymous filenames and notes. The evaluator does not write OCR text or identity numbers to its outputs. Dataset media and generated CSV/JSON results are ignored by Git; only anonymised metadata and the report template should be committed.

## Run

From the repository root in GitHub Codespaces:

```bash
source .venv/bin/activate
python --version
python tests/evaluation/scripts/run_evaluation.py \
  --manifest tests/evaluation/dataset/manifest.local.csv
```

The interpreter should report Python 3.12.3 in the verified Codespaces environment. Set up dependencies and headless OpenCV using the root README if `.venv` is not configured. The evaluator invokes the in-process API with the actual locally loaded model services.

To evaluate confidence thresholds without changing the configured production value:

```bash
python tests/evaluation/scripts/run_evaluation.py \
  --thresholds 0.35,0.50,0.65,0.75,0.85
```

The configured production threshold is always included in the comparison. The script temporarily overrides only the in-process classifier setting for each run and restores it afterward. It does not edit `.env`, configuration files, model weights, or dataset files.

## Outputs

The evaluator writes the requested `results/predictions.csv`, `results/metrics.json`, `results/confusion_matrix.csv`, and `results/evaluation_report.md`, plus a category confusion matrix and threshold comparison CSV. It retains the earlier `evaluation_results.csv/json` outputs for compatibility. Results are local and git-ignored except for the aggregate Markdown report. That report uses anonymous sample IDs, not filenames. The predictions CSV includes manifest paths and must remain local.

Decision metrics treat `YES`, `NO`, and `UNABLE_TO_VERIFY` as separate classes. Errors are an additional explicit outcome and remain in the accuracy denominator. False positives are expected `NO` predicted `YES`; the false-positive rate denominator is all expected `NO` samples. The false-negative rate counts expected `YES` samples not predicted `YES` (including uncertain results and errors); exact `YES` to `NO` false-negative counts remain separately reported. Uncertain cases and errors are reported separately. Precision, recall, and F1 are macro-averaged over the three decision classes. Clear and degraded rows are measured separately based on `quality_category`.

The raw classifier category matrix is separate from API decision metrics. It captures classifier output from the same real endpoint request, without running a separate or mocked model pass. Page-local JSON evidence records only quality/OCR status, predicted class, and confidence—never recognized text. `handwritten` maps to `other`; `mixed` expected categories map to `MULTIPLE`; unavailable inferences remain explicit. Conditions such as multiple documents in one image should be labelled in `image_condition`; do not assume the classifier detects/crops each card independently. Multi-page PDFs are processed page by page and the evaluation output records evidence by page. This is not a government-authenticity test. A `UNABLE_TO_VERIFY` result must not be relabelled as `YES` or `NO`.

Threshold comparison is descriptive only. Raising the classifier threshold can reduce confident false acceptance but can also increase `UNABLE_TO_VERIFY` and missed matches; it does not guarantee fewer errors. Review false-positive rates and uncertain rates together, prioritise avoiding false acceptance of mismatched documents, and do not change the production threshold automatically.

An empty manifest produces a report stating that metrics are unavailable; it never fills in illustrative or fabricated scores. Unit/integration tests use synthetic images and do not establish real-document accuracy.
