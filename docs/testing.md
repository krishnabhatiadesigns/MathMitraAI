# Testing Status

## Actual automated results

The current suite contains 39 passing tests for health, assessment, authentication,
persistence, role authorization, misconception diagnostics, tutor fallback,
practice, learning paths, demo data, video honesty, algebra content, class
management, international mappings, teacher intervention protection,
assessment ownership, secret configuration and diagnostic/OCR authorization.
It also includes mocked Apify YouTube-search handling and valid-ID embed checks,
per-line OCR response shape, conservative symbolic step verification,
confidence/Bug Bank updates, persisted model predictions, question-bank answer
checks, and teacher-scoped worksheet and intervention workflows.

Run:

```powershell
python -m pytest backend\tests
```

The current suite validates:

- Health and curriculum endpoints.
- Concept prerequisite relationships.
- Adaptive assessment answers and explanations.
- Registration, login, profile access, and assessment persistence.
- Protected-route authentication.
- Misconception uncertainty and correct-answer handling.
- Tutor fallback behavior.
- Practice and prerequisite learning-path endpoints.
- The no-link video behavior.
- Demo isolation/reset and teacher-role authorization.
- OCR authentication, line bounding boxes, and valid/invalid/unverifiable steps.
- Confidence capture before correctness feedback and supportive Bug Bank status.
- Teacher class progress and independently checked worksheet answer keys.
- Question count, unique IDs, answer choices, and misconception tags.

The frontend is validated with:

```powers
cd frontend
npm run build
```
Component-level frontend validation is also available:

```powershell
cd frontend
npm test
```

## Synthetic ML evaluation

Actual held-out evaluation stored in `ml/artifacts/misconception_evaluation.json`:

| Model | Accuracy | Macro precision | Macro recall | Macro F1 |
|---|---:|---:|---:|---:|
| Decision Tree | 33.33% | 25.00% | 33.33% | 27.78% |
| Random Forest | 33.33% | 17.86% | 28.57% | 20.00% |

These numbers are from a grouped holdout of six synthetic rows. There are zero
real teacher-labeled rows. They are not evidence of real student performance
or clinical/educational validity; see the model card and JSON evaluation
artifact for per-class metrics and limitations.

## OCR evaluation

Line-level exact match on a real handwritten set is **not measured**; no
human-transcribed evaluation set is currently available. Run
`python backend\evaluate_ocr.py` to see this status, or provide a JSONL manifest
with real handwritten samples (`source`, `image_path`, and `expected_lines`) to
evaluate a configured OCR provider. Synthetic/generated images are not an
acceptable substitute for the real handwritten evaluation set.

## Manual verification still required

- Register and log in in a real browser.
- Complete a diagnostic assessment while logged in.
- Verify the student dashboard changes after completion.
- Exercise the teacher dashboard with a teacher account.
- Test the Groq key and fallback without exposing the key.
- Capture genuine screenshots and performance observations.
