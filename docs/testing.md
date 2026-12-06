# Testing Status

## Actual automated results

The most recent executed checks are:

| Check | Actual result | Scope |
|---|---:|---|
| Backend suite | 74 passed, 0 failed, 0 skipped | Unit and API/integration tests |
| Frontend build | Passed | TypeScript + Vite production build |
| Frontend tests | 3 passed, 0 failed | 2 Vitest files |
| OCR provider/route tests | 9 passed, 0 failed | OCR unit and API route tests |
| SymPy conformance test | 14 passed, 0 failed | SymPy unit/regression coverage |
| Curated SymPy benchmark | 16/16 expected statuses matched | 12 determinate decisions + 4 abstentions |

These numbers are software-test/conformance results. They are not real-student
learning accuracy, real OCR handwriting accuracy, or classroom model accuracy.

The backend suite covers health, assessment, authentication,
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
- Incorrect target answers prioritize prerequisite questions before returning to the target sequence.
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

The frontend currently has two component tests, including no-login demo reset
and its explicit retention notice. It is also validated with:

```powers
cd frontend
npm run build
```
Component-level frontend validation is also available:

```powershell
cd frontend
npm test
```

## Misconception model status

The active diagnostic API uses SetFit with the free Apache-2.0
`sentence-transformers/all-MiniLM-L6-v2` backbone. The model has not been
trained in this workspace. The available training data contains only 23
synthetic rows and zero teacher-reviewed learner examples. Run
`ml/training/setfit_misconception_training_colab.ipynb` in Colab to produce a
small question-grouped exploratory evaluation; its four-row holdout cannot
support real-student accuracy claims.

Focused tests also cover enriched problem/work context, conservative
abstention for weak or ambiguous scores, teacher-review provenance checks, and
learner/question leakage prevention in the comparison folds, calibration
threshold selection on independent groups, and API use of a
teacher-reviewed model's stored abstention policy. The
`ml/training/benchmark_setfit_backbones.py` workflow compares two free
Apache-2.0 sentence encoders and two training presets only after sufficient
teacher-reviewed data is available; it intentionally fails on the current
empty reviewed-data template.
`ml/training/train_teacher_reviewed_setfit_model.py` additionally requires
separate learner-/question-disjoint training and calibration files, and fails
closed when the calibration sample cannot support its precision floor.

## OCR evaluation

There are separate OCR evidence categories:

- **Uni-MuMER 3B formula test:** 0/100 exact LaTeX-string matches (CER 0.7882)
  on a fixed, balanced held-out sample of 50 CROHME and 50 MathWriting test
  images (seed 42). Because the model emits inter-token spaces and some labels
  include outer `$` delimiters, a supplementary formatting-insensitive score
  that removes all whitespace and one outer `$` pair gives 33/100 exact
  matches (CER 0.2016). Mean inference latency was 1.176 seconds/image
  (0.85 images/second) on a Colab Tesla T4; model download and load took
  174.6 seconds. This small public-data evaluation is not real-student
  accuracy or a production-readiness result. The sample was run using
  `ml/colab_unimumer_ocr_benchmark.ipynb`.

Run `python backend\evaluate_ocr.py --manifest <path>` with a JSONL manifest
(`source`, `image_path`, and `expected_lines`) to evaluate the local Uni-MuMER
3B service on additional verified handwritten samples. This evaluator only
reports exact line matches; the Colab notebook also reports CER and inference
latency.

The OCR API also accepts a PDF at `POST /api/v1/ocr/scan`. It renders at most
10 pages (20 MB upload limit) to PNG in memory before invoking Uni-MuMER 3B.
`backend\tests\test_api.py` covers PDF acceptance, page numbers in returned
bounding boxes, invalid PDFs, and the page-count limit. PDF-page recognition
is qualitative unless the content has verified line-level LaTeX labels.

OCR results are ordered by PDF page, vertical position, and horizontal
position before analysis. SymPy status is computed independently for each
confirmed transcription. The solution-analysis endpoint also returns an
ordered `line_analyses` list; Groq, when configured, receives previous/current/
next line context and may add short Socratic hints. AI hints never replace or
change the independent symbolic status. Without Groq, reviewed deterministic
line-specific fallback hints are returned.

## SymPy step-verification benchmark

Run the OCR-independent curated verifier check with:

```powershell
python backend\evaluate_sympy_steps.py
```

The current 16-case conformance run matched the expected status on all cases:
11/11 supported valid/invalid decisions and 5/5 expected abstentions for
unsupported syntax or unconfirmed transcription. Manually confirming an OCR
line allows verification even when its model confidence is low.
Decision coverage was 68.75%. This small hand-authored set is not an estimate
of real-student or OCR-transcribed solution accuracy.

## Manual verification still required

- Register and log in in a real browser.
- Complete a diagnostic assessment while logged in.
- Verify the student dashboard changes after completion.
- Exercise the teacher dashboard with a teacher account.
- Test the Groq key and fallback without exposing the key.
- Capture genuine screenshots and performance observations.
