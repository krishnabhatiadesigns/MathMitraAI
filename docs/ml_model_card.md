# Misconception Classifier Model Card

## Intended use

This prototype suggests a misconception category for a non-correct student
response in a fraction or simple linear-equation diagnostic flow. It is
decision support for further questioning, not a diagnosis, grade, or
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

The pipeline derives:

- operation pattern and question template;
- expected and response numerator/denominator, their deltas, denominator
  equality, and cross-product difference;
- sign and sign-flip indicator;
- off-by-one indicator;
- step index;
- response length;
- OCR hypothesis text when supplied by a future data source.

Educational level, curriculum profile, topic, operation pattern, question
template, sign, OCR hypothesis, numerator/denominator values, off-by-one,
step index, and response length are used as model inputs. Raw question IDs,
expected-answer strings, and student-response strings are not used as
categorical predictors. OCR hypotheses are optional and default to empty; no
OCR text is accepted as a ground-truth label.

## Training and validation

The script:

1. validates that a `source` column exists;
2. drops conflicting question/response label groups;
3. removes exact duplicate labels;
4. creates a 25% grouped holdout by `question_id`;
5. ensures every held-out label is represented in training;
6. compares a balanced Decision Tree and Random Forest;
7. reports synthetic accuracy and macro/per-class metrics;
8. writes the selected pipeline and JSON evaluation artifact.

Grouped splitting prevents rows from the same question ID from appearing in
both training and test. It is not a claim of generalization to new students,
topics, institutions, languages, or handwriting.

## Evaluation status

The JSON artifact under `ml/artifacts/` clearly labels synthetic metrics.
Real teacher-labeled metrics are recorded as unavailable unless a future
dataset contains genuine, reviewed, teacher-labeled rows. Add only human-
reviewed entries to `ml/datasets/teacher_labeled_misconceptions.csv`; rows in
that separate file are excluded from training and used only for evaluation.
The current file is header-only, so real metrics are unavailable. The current
implementation does not fabricate such rows or accuracy.

Per-class precision, recall, F1, and support are reported for the held-out
synthetic set where a class is included in the evaluation. Zero-division
handling is conservative.

## Limits and misuse

- Small, artificial, hand-authored dataset;
- narrow fraction and algebra operation coverage;
- no real OCR/handswriting dataset;
- no real classroom or demographic validation;
- possible label and template bias;
- no confidence calibration for real students;
- no causal or clinical interpretation.

Do not present this prototype as validated educational performance. A real
deployment requires reviewed questions, genuine teacher-labeled examples,
classroom holdout data, bias review, calibration, OCR evidence review, and
ongoing monitoring.
