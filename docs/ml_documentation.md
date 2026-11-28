# Misconception Intelligence Prototype

## Data

`ml/datasets/synthetic_misconceptions.csv` contains synthetic demonstration
records only. It does not contain real student responses or real student
behaviour. It must not be described as representative educational evidence.

## Features

The initial classifier uses educational level, curriculum profile, topic,
question ID, expected answer, and student response. It does not train on
personal identifiers.

## Models

The training script compares a Decision Tree and a Random Forest:

```powershell
python ml\training\train_misconception_models.py
```

The script uses a random stratified held-out split and macro precision, recall,
and F1. It saves the better macro-F1 pipeline plus a JSON evaluation report to
`ml/artifacts/`.

The artifact is a prototype result on synthetic data. It is not validated for
real classroom use.

## API behaviour

The `/api/v1/diagnostics/predict` route rejects correct answers, refuses
classification from low-quality evidence, and applies a confidence threshold
to uncertain predictions. Predictions are supporting context, not confirmed
diagnoses.
