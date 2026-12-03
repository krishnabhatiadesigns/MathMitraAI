# SetFit Misconception Model Card

## Intended use

The SetFit prototype suggests a broad misconception category for an incorrect
response in a fraction or simple linear-equation diagnostic flow. The current
demo trains on synthetic examples only. It is not validated for student
responses, and it must not be used as a diagnosis, grade, or
curriculum-approved assessment.

## Data and evidence provenance

`ml/datasets/synthetic_misconceptions.csv` contains only
`synthetic-rule-generated` examples. It does not contain real student
responses, teacher observations, clinical observations, or human-labeled
classroom evidence. The `source` column records that provenance.

The labeling rules are limited and transparent:

- `error_category` describes the broad error category assigned to the
  synthetic response.
- `misconception_label` describes the specific reason used for that example.
- A row is dropped when the same `question_id` and `student_response` map to
  more than one broad category or more than one misconception label.
- Exact duplicate labels are consolidated, retaining the highest available
  evidence quality.
- No conflicting or missing label is guessed or invented.

The dataset includes fraction and algebra examples. Algebra examples cover
off-by-one and sign errors only as synthetic demonstrations.

## Features

The SetFit input is natural-language context containing educational level,
curriculum profile, topic, operation pattern, question prompt (or a labeled
question-template fallback), expected answer, student response, optional
student work, and optional OCR hypotheses. Question and learner IDs are
excluded from model text to avoid memorizing evaluation groups.

The free [`sentence-transformers/all-MiniLM-L6-v2`](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2)
Apache-2.0 sentence encoder is the SetFit backbone. It supplies general
sentence representations, not pre-trained math-misconception labels. Switching
to it is an experiment, not evidence that classification accuracy increased.

The synthetic-demo API abstains with an `undetermined` category when its top
score is below 0.60 or its margin over the next class is below 0.15. These are
uncalibrated heuristics. A separately trained, teacher-reviewed model uses an
abstention threshold estimated from an independent calibration file; raw
SetFit scores remain uncalibrated probabilities, and the API reports that
distinction.

## Training and validation

Train and evaluate the explicit synthetic demonstration model in Google Colab
with [`ml/training/setfit_misconception_training_colab.ipynb`](../ml/training/setfit_misconception_training_colab.ipynb).

The script rejects non-synthetic rows and conflicting labels, deduplicates
examples, evaluates on a question-grouped synthetic holdout, then fits the
demo model using all 23 available synthetic rows. It writes the model to
`ml/artifacts/setfit_misconception_classifier` and an evaluation report to
`ml/artifacts/setfit_misconception_evaluation.json`. The latest local CPU run
used a 19-row training partition and a four-row question-grouped holdout;
accuracy was 0.50 and macro-F1 was 0.1667. This tiny synthetic result must not
be treated as real-learner accuracy or evidence of improvement. The API also
marks all results as `experimental_synthetic`, keeps the uncertainty status at
`uncertain`, and discloses that the model score is uncalibrated. Each
prediction record stores the model status; legacy rows remain `NULL` after
schema migration.

## Evaluation status

`ml/datasets/teacher_labeled_misconceptions.csv` is currently header-only;
there are zero genuine teacher-reviewed examples. Do not mix future reviewed
examples with the synthetic demo model. The real-data benchmark is
`ml/training/benchmark_setfit_backbones.py`; it validates teacher-review
provenance and compares two Apache-2.0 backbones and two training presets on
the same three-fold split, grouped so neither learners nor questions cross
folds. It requires at least three independent groups per category and usable
reviewed work. Run it only after permission-confirmed, de-identified,
educator-reviewed examples have been collected. Its cross-validation scores
measure agreement with those labels, not proven classroom accuracy.

`ml/training/train_teacher_reviewed_setfit_model.py` trains a selected
backbone/preset only on validated teacher-reviewed rows and requires a separate
group-disjoint calibration dataset. It creates a deployable model only when a
Bonferroni-adjusted Wilson lower bound supports the configured accepted-group
precision floor. This calibration policy is not a probability calibration and
does not replace final, independent classroom evaluation. See
[`docs/teacher_misconception_review.md`](teacher_misconception_review.md) for
the collection, validation, benchmark, and activation workflow.

## Limits and misuse

- Small, artificial, hand-authored dataset;
- narrow fraction and algebra operation coverage;
- no real OCR/handswriting dataset;
- no real classroom or demographic validation;
- possible label and template bias;
- uncalibrated SetFit class scores (including for teacher-reviewed models);
- no causal or clinical interpretation.

Do not present this prototype as validated educational performance. A real
deployment requires reviewed questions, genuine teacher-labeled examples,
classroom holdout data, bias review, calibration, OCR evidence review, and
ongoing monitoring.
