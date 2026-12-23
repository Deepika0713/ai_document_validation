# Evaluation report

- Dataset samples: **0**
- Labelled authorised/masked samples: **0**
- Synthetic samples: **0**
- Configured production classifier threshold: **0.6500**
- Average API processing time: **N/A ms**

## Dataset distribution

| Expected category | Samples |
| --- | --- |
| No samples | 0 |

| Image condition | Samples |
| --- | --- |
| No samples | 0 |

| Image quality category | Samples |
| --- | --- |
| clear | 0 |
| degraded | 0 |

## Three-state API decision performance

No labelled samples were evaluated. Accuracy, precision, recall, F1-score, and confusion matrix are **not available**; no metrics have been fabricated.

## Clear versus degraded image performance

Quality groups use the manifest's explicit `quality_category`; `clear` and `degraded` are reported independently. Uncertain predictions and errors remain in each group's denominator.

| Quality | Samples | Accuracy | Macro P | Macro R | Macro F1 | False-positive rate | False-negative rate | Uncertain |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| clear | 0 | N/A | N/A | N/A | N/A | N/A | N/A | 0 |
| degraded | 0 | N/A | N/A | N/A | N/A | N/A | N/A | 0 |

## Raw classifier category performance

This is separate from the API decision metric and is based on the classifier class for each usable page. Mixed-page samples are `MULTIPLE`; unavailable inferences are `UNAVAILABLE`.

- Category samples: **0**
- Category accuracy: **N/A**
- Category macro precision: **N/A**
- Category macro recall: **N/A**
- Category macro F1-score: **N/A**

| Actual \ Predicted | aadhaar | pan | voter | other | MULTIPLE | UNAVAILABLE |
| --- | --- | --- | --- | --- | --- | --- |
| aadhaar | 0 | 0 | 0 | 0 | 0 | 0 |
| pan | 0 | 0 | 0 | 0 | 0 | 0 |
| voter | 0 | 0 | 0 | 0 | 0 | 0 |
| other | 0 | 0 | 0 | 0 | 0 | 0 |
| MULTIPLE | 0 | 0 | 0 | 0 | 0 | 0 |
| UNAVAILABLE | 0 | 0 | 0 | 0 | 0 | 0 |

## Per-document-category API performance

| Category | Samples | Correct | Accuracy | Macro P | Macro R | Macro F1 | FP rate | FN rate | Uncertain | Errors |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| No samples | 0 | 0 | N/A | N/A | N/A | N/A | N/A | N/A | 0 | 0 |

## Threshold comparison

| Threshold | Predictions | Correct | Incorrect | False positives | FP rate | False negatives | FN rate | Uncertain | Errors |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0.3500 | 0 | 0 | 0 | 0 | N/A | 0 | N/A | 0 | 0 |
| 0.5000 | 0 | 0 | 0 | 0 | N/A | 0 | N/A | 0 | 0 |
| 0.6500 | 0 | 0 | 0 | 0 | N/A | 0 | N/A | 0 | 0 |
| 0.7500 | 0 | 0 | 0 | 0 | N/A | 0 | N/A | 0 | 0 |
| 0.8500 | 0 | 0 | 0 | 0 | N/A | 0 | N/A | 0 | 0 |

## False-positive examples

None in this dataset.

## False-negative examples

None in this dataset.

## Uncertain predictions

None in this dataset.

## Evaluation errors

None in this dataset.

## Limitations and recommendations

- The report distinguishes labelled authorised/masked samples from synthetic samples; synthetic tests do not establish real-document accuracy.
- Results are only representative if the labelled set is authorised, correctly labelled, masked, and stratified across document designs, capture conditions, and populations.
- This API checks description consistency, not government issuance or authenticity.
- Review false positives and false negatives manually using authorised samples; do not tune the production threshold from a small or non-representative set.
- OCR language coverage, occlusion, crop detection, unseen layouts, and domain shift remain limitations.
