# Evaluation dataset

Place only authorised, appropriately masked samples or clearly labelled synthetic samples in the matching folders. Do not commit real identity documents; dataset image and PDF files are git-ignored.

Use JPG, JPEG, PNG, or PDF files. Add one row per sample to `manifest.csv`. Use paths relative to this directory, such as `aadhaar/sample-001.jpg` or `pdf/mixed-pages-001.pdf`. Use anonymous filenames and do not put names, identity numbers, addresses, or other personal information in filenames or notes.

`expected_category` describes the actual sample: `aadhaar`, `pan`, `voter`, `other`, `handwritten`, or `mixed`. Use `mixed` for a multi-page sample whose pages contain different document categories; expected classifier output is `MULTIPLE`. `expected_result` describes the expected API decision for the supplied description: `YES`, `NO`, or `UNABLE_TO_VERIFY`. `quality_category` is required and must be `clear` or `degraded`; `image_condition` adds detail such as `blurry`, `rotated`, `perspective`, `cropped`, `low_resolution`, `shadow`, `glare`, `obstructed`, `multiple_documents`, `handwritten`, or `multi_page_mixed`. Use `source_type` values such as `synthetic` or `authorised_masked`. These are user-provided labels, not independently verified authorization claims. `notes` must contain test context only, never extracted personal data.

The manifest is a blank template; no real or fabricated government-document specimens are provided.
