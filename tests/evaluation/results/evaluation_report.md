# Evaluation report

> Historical results from the pre-VLM image-classification pipeline. These metrics are not representative of the current VLM implementation; rerun the evaluator before using performance claims.

- Evaluation cases: **95**
- Unique documents: **48**
- Labelled authorised/masked documents: **48**
- Synthetic samples: **0**
- Configured production classifier threshold: **0.6500**
- Average API processing time: **1411.3949 ms**

> Partial local real labelled evaluation only: all 47 Aadhaar/PAN held-out test images and 1 of 86 Voter ID test images completed. The Voter export is marked Private in its metadata; the user confirmed owner permission for local evaluation. Do not redistribute the source data or publish its evaluation results without appropriate permission. The runtime terminated subsequent PaddleOCR processes. Comparative threshold evaluation did not complete; these results are not full-dataset metrics.

Only the configured production threshold was evaluated; no comparative threshold conclusion can be drawn.

## Dataset distribution

| Expected category | Samples |
| --- | --- |
| aadhaar | 22 |
| pan | 25 |
| voter | 1 |

| Image condition | Samples |
| --- | --- |
| roboflow_test_split_clear_gate | 48 |

| Image quality category | Samples |
| --- | --- |
| clear | 48 |
| degraded | 0 |

## Three-state API decision performance

- Accuracy: **0.6947**
- Macro precision: **0.9667**
- Macro recall: **0.6968**
- Macro F1-score: **0.7899**
- False positives (expected NO → YES): **0**
- False-positive rate among expected NO: **0.0000**
- False negatives (expected YES → NO): **3**
- False-negative rate (expected YES not predicted YES): **0.5000**
- False acceptance of expected uncertain samples: **0**
- UNABLE_TO_VERIFY outcomes: **26**
- UNABLE_TO_VERIFY rate: **0.2737**
- Evaluation errors: **0**

Errors are retained in the accuracy denominator as incorrect outcomes. Uncertain predictions remain a separate class and are not relabelled.

| Actual \ Predicted | YES | NO | UNABLE_TO_VERIFY | ERROR |
| --- | --- | --- | --- | --- |
| YES | 24 | 3 | 21 | 0 |
| NO | 0 | 42 | 5 | 0 |
| UNABLE_TO_VERIFY | 0 | 0 | 0 | 0 |
| ERROR | 0 | 0 | 0 | 0 |

## Clear versus degraded image performance

Quality groups use the manifest's explicit `quality_category`; `clear` and `degraded` are reported independently. Uncertain predictions and errors remain in each group's denominator.

| Quality | Samples | Accuracy | Macro P | Macro R | Macro F1 | False-positive rate | False-negative rate | Uncertain |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| clear | 95 | 0.6947 | 0.9667 | 0.6968 | 0.7899 | 0.0000 | 0.5000 | 26 |
| degraded | 0 | N/A | N/A | N/A | N/A | N/A | N/A | 0 |

## Raw classifier category performance

This is separate from the API decision metric and is based on the classifier class for each unique document (the same image may have matching and mismatched description cases). Mixed-page samples are `MULTIPLE`; unavailable inferences are `UNAVAILABLE`.

- Category samples: **48**
- Category accuracy: **0.9167**
- Category macro precision: **0.7933**
- Category macro recall: **0.9467**
- Category macro F1-score: **0.8386**

| Actual \ Predicted | aadhaar | pan | voter | other | MULTIPLE | UNAVAILABLE |
| --- | --- | --- | --- | --- | --- | --- |
| aadhaar | 22 | 0 | 0 | 0 | 0 | 0 |
| pan | 3 | 21 | 1 | 0 | 0 | 0 |
| voter | 0 | 0 | 1 | 0 | 0 | 0 |
| other | 0 | 0 | 0 | 0 | 0 | 0 |
| MULTIPLE | 0 | 0 | 0 | 0 | 0 | 0 |
| UNAVAILABLE | 0 | 0 | 0 | 0 | 0 | 0 |

## Per-document-category API performance

| Category | Samples | Correct | Accuracy | Macro P | Macro R | Macro F1 | FP rate | FN rate | Uncertain | Errors |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| aadhaar | 44 | 30 | 0.6818 | 1.0000 | 0.6818 | 0.7667 | 0.0000 | 0.6364 | 14 | 0 |
| pan | 50 | 36 | 0.7200 | 0.9348 | 0.7200 | 0.8069 | 0.0000 | 0.3600 | 11 | 0 |
| voter | 1 | 0 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | N/A | 1.0000 | 1 | 0 |

## Threshold comparison

| Threshold | Predictions | Correct | Incorrect | False positives | FP rate | False negatives | FN rate | Uncertain | Errors |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0.6500 | 69 | 66 | 3 | 0 | 0.0000 | 3 | 0.5000 | 26 | 0 |

## False-positive examples

None in this dataset.

## False-negative examples

- `S0025`: expected YES, predicted NO (roboflow_test_split_clear_gate)
- `S0039`: expected YES, predicted NO (roboflow_test_split_clear_gate)
- `S0087`: expected YES, predicted NO (roboflow_test_split_clear_gate)

## Uncertain predictions

- `S0005`: expected YES (roboflow_test_split_clear_gate)
- `S0009`: expected YES (roboflow_test_split_clear_gate)
- `S0019`: expected YES (roboflow_test_split_clear_gate)
- `S0020`: expected NO (roboflow_test_split_clear_gate)
- `S0021`: expected YES (roboflow_test_split_clear_gate)
- `S0022`: expected NO (roboflow_test_split_clear_gate)
- `S0023`: expected YES (roboflow_test_split_clear_gate)
- `S0026`: expected NO (roboflow_test_split_clear_gate)
- `S0029`: expected YES (roboflow_test_split_clear_gate)
- `S0031`: expected YES (roboflow_test_split_clear_gate)
- `S0040`: expected NO (roboflow_test_split_clear_gate)
- `S0047`: expected YES (roboflow_test_split_clear_gate)
- `S0049`: expected YES (roboflow_test_split_clear_gate)
- `S0051`: expected YES (roboflow_test_split_clear_gate)
- `S0053`: expected YES (roboflow_test_split_clear_gate)
- `S0055`: expected YES (roboflow_test_split_clear_gate)
- `S0057`: expected YES (roboflow_test_split_clear_gate)
- `S0065`: expected YES (roboflow_test_split_clear_gate)
- `S0067`: expected YES (roboflow_test_split_clear_gate)
- `S0071`: expected YES (roboflow_test_split_clear_gate)
- `S0077`: expected YES (roboflow_test_split_clear_gate)
- `S0085`: expected YES (roboflow_test_split_clear_gate)
- `S0088`: expected NO (roboflow_test_split_clear_gate)
- `S0089`: expected YES (roboflow_test_split_clear_gate)
- `S0093`: expected YES (roboflow_test_split_clear_gate)
- `S0095`: expected YES (roboflow_test_split_clear_gate)

## Evaluation errors

None in this dataset.

## Limitations and recommendations

- The report distinguishes labelled authorised/masked samples from synthetic samples; synthetic tests do not establish real-document accuracy.
- Results are only representative if the labelled set is authorised, correctly labelled, masked, and stratified across document designs, capture conditions, and populations.
- This API checks description consistency, not government issuance or authenticity.
- Review false positives and false negatives manually using authorised samples; do not tune the production threshold from a small or non-representative set.
- The clear/degraded grouping in this run was assigned by the configured OpenCV quality gate, not an independent human quality label; all completed images passed that gate.
- This run includes no handwritten, other-document, or degraded-image samples, and Voter ID coverage is too small for a useful category estimate.
- OCR language coverage, occlusion, crop detection, unseen layouts, and domain shift remain limitations.
