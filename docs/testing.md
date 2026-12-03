# Testing Status

## Actual automated results

The current backend suite contains 40 passing tests for health, assessment, authentication,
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

UniMERNet was evaluated in Colab on a balanced 100-formula sample from the
prepared CROHME and MathWriting validation data:

| Source | Normalized exact match | CER |
|---|---:|---:|
| CROHME (50) | 16/50 (32%) | 0.3962 |
| MathWriting (50) | 5/50 (10%) | 0.5606 |
| Overall (100) | 21/100 (21%) | 0.4802 |

This is a small, preselected sample, not a representative benchmark or a
production-readiness result. UniMERNet provides no calibrated confidence
score, so keep transcription confirmation enabled. Run
`python backend\evaluate_ocr.py` with a JSONL manifest (`source`, `image_path`,
and `expected_lines`) to evaluate the configured local UniMERNet service on
additional labeled samples. Generated images are not a substitute for
handwritten evaluation data.

## Manual verification still required

- Register and log in in a real browser.
- Complete a diagnostic assessment while logged in.
- Verify the student dashboard changes after completion.
- Exercise the teacher dashboard with a teacher account.
- Test the Groq key and fallback without exposing the key.
- Capture genuine screenshots and performance observations.
