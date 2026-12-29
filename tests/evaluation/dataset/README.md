# Evaluation dataset

Place only authorised, appropriately masked samples or clearly labelled synthetic samples in the matching folders. Do not commit real identity documents; dataset image and PDF files are git-ignored.

Use JPG, JPEG, PNG, or PDF files. Copy the tracked `manifest.csv` template to the git-ignored `manifest.local.csv`, then add one row per sample there. Use paths relative to this directory, such as `aadhaar/sample-001.jpg` or `pdf/mixed-pages-001.pdf`. Use anonymous filenames and do not put names, identity numbers, addresses, or other personal information in filenames or notes.

`expected_category` describes the actual sample: `aadhaar`, `pan`, `voter`, `other`, `handwritten`, or `mixed`. Use `mixed` for a multi-page sample whose pages contain different document categories. The API records VLM evidence for the selected page; it does not claim to classify every page. `expected_result` describes the expected API decision for the supplied description: `YES`, `NO`, or `UNABLE_TO_VERIFY`. `quality_category` is required and must be `clear` or `degraded`; `image_condition` adds detail such as `blurry`, `rotated`, `perspective`, `cropped`, `low_resolution`, `shadow`, `glare`, `obstructed`, `multiple_documents`, `handwritten`, or `multi_page_mixed`. Use `source_type` values such as `synthetic` or `authorised_masked`. These are user-provided labels, not independently verified authorization claims. `notes` must contain test context only, never extracted personal data.

`manifest.csv` is the blank, tracked template. Keep user-specific labels in the git-ignored `manifest.local.csv` and pass it with `--manifest tests/evaluation/dataset/manifest.local.csv`. Never commit dataset media, even if it is masked or licensed.
