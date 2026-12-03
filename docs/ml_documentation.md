# Misconception Intelligence Prototype

## Data

`ml/datasets/synthetic_misconceptions.csv` contains synthetic demonstration
records only. It does not contain real student responses or real student
behaviour. It must not be described as representative educational evidence.
The dataset has a `source` column and is cleaned by the training script:
conflicting labels for the same question and response are dropped and exact
duplicates are consolidated rather than invented or guessed. See
`docs/ml_model_card.md` for labeling and provenance rules.

## SetFit model

The SetFit text includes educational level, curriculum profile, topic,
operation pattern, expected answer, student response, and optional OCR
hypotheses. Question IDs are excluded. Train and evaluate the explicitly
synthetic demo in Google Colab using
[`ml/training/setfit_misconception_training_colab.ipynb`](../ml/training/setfit_misconception_training_colab.ipynb).
It uploads only the trainer, feature builder and synthetic CSV, runs the
existing grouped-holdout evaluation, and packages the model and report for
download. Alternatively, in an already SetFit-enabled environment:

```powershell
python ml\training\train_setfit_misconception_model.py --synthetic-demo
```

The script rejects non-synthetic sources, creates a question-grouped holdout
for a small exploratory report, then fits the saved demonstration model on all
available synthetic examples. Install backend dependencies first so SetFit is
available. Use Google Colab for training rather than a low-power local device.

There are zero teacher-reviewed training examples in the current
`teacher_labeled_misconceptions.csv`. The SetFit model is therefore an
experimental UI/backend demonstration only, not validated classroom evidence.
For genuine data, use the separate teacher-reviewed validation, grouped
benchmark, and calibrated training workflow in
[`teacher_misconception_review.md`](teacher_misconception_review.md). Its
trainer requires permission-confirmed, de-identified examples and a separate
calibration file; it refuses to save a model when the calibration sample does
not support the requested precision floor. The synthetic review queue is never
accepted by this training path.

## API behaviour

The `/api/v1/diagnostics/predict` route rejects correct answers, refuses
classification from too little learner attempt evidence, and always keeps
predictions uncertain. The synthetic demo reports its provenance and uses
uncalibrated heuristics. A separately trained teacher-reviewed artifact uses
its independent-group abstention threshold; the raw SetFit score is not a
calibrated probability. Predictions are supporting context, not confirmed
diagnoses.
