# Misconception Intelligence Prototype

## Data

`ml/datasets/synthetic_misconceptions.csv` contains synthetic demonstration
records only. It does not contain real student responses or real student
behaviour. It must not be described as representative educational evidence.
The dataset has a `source` column and is cleaned by the training script:
conflicting labels for the same question and response are dropped and exact
duplicates are consolidated rather than invented or guessed. See
`docs/ml_model_card.md` for labeling and provenance rules.

## Features

The classifier derives operation pattern, numerator/denominator values and
relationships, sign and sign-flip status, off-by-one status, step index,
response length, question template, and
optional OCR hypotheses in addition to educational level, curriculum profile,
and topic. Raw question IDs and raw expected/student answer strings are retained
for provenance but excluded as categorical predictors.

## Models

The training script compares a Decision Tree and a Random Forest:

```powershell
python ml\training\train_misconception_models.py
```

The script uses a 25% grouped holdout by `question_id`, preventing the same
question template from appearing in both training and test. It reports synthetic
accuracy, macro precision/recall/F1, per-class metrics, and only reports real
teacher metrics when genuine reviewed teacher-labeled rows exist in the
separate header-only `ml/datasets/teacher_labeled_misconceptions.csv` file.
Those rows are evaluation-only and excluded from training. It saves the
better macro-F1 pipeline plus a JSON evaluation report to `ml/artifacts/`.

The artifact is a prototype result on synthetic data. It is not validated for
real classroom use.

## API behaviour

The `/api/v1/diagnostics/predict` route rejects correct answers, refuses
classification from low-quality evidence, and applies a confidence threshold
to uncertain predictions. Predictions are supporting context, not confirmed
diagnoses.
