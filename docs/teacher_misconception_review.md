# Backend misconception label review

This workflow uses the seven `error_category` values expected by the current
backend model. It is separate from the competition `root_code` classifier,
CoLearn taxonomy labels, and any automatic labels written by the app.

## Collecting genuine learner evidence

The training template is
`ml/datasets/teacher_labeled_misconceptions.csv`. It is intentionally
header-only; do not fill it with generated examples or labels inferred by the
live model. Add only examples for which documented permission is confirmed and
the evidence has been de-identified. Never put student names, email addresses,
account IDs, or free-text identifiers in the file. `learner_group_id` and
`reviewer_id` must be pseudonymous stable IDs.

Use the matching header-only
`ml/datasets/teacher_labeled_misconceptions_calibration.csv` for calibration
examples. Keep this file independent from the training file by learner,
question, and sample.
Copy both templates into the ignored
`ml/datasets/private_teacher_reviewed/` directory before adding real data, so
local review files cannot be committed accidentally:

```powershell
New-Item -ItemType Directory -Force ml\datasets\private_teacher_reviewed
Copy-Item ml\datasets\teacher_labeled_misconceptions.csv ml\datasets\private_teacher_reviewed\training.csv
Copy-Item ml\datasets\teacher_labeled_misconceptions_calibration.csv ml\datasets\private_teacher_reviewed\calibration.csv
```

Each training row must include the actual question prompt, expected answer and
reasoning, student response and work, topic/curriculum context, exact
`error_category`, evidence quality (`high` or `medium`), and educator review
provenance. Set `source=teacher-reviewed`, `teacher_reviewed=yes`,
`permission_confirmed=yes`, and `deidentified=yes` only after those conditions
are met. Use ISO dates or timestamps for `reviewed_at`. Rows with weak,
ambiguous, or incomplete work should not be assigned a training label.

Keep the training CSV and calibration CSV separate. Use the same schema for
both, and do not reuse a learner or question across them. Run the validator
before the more expensive model workflows:

```powershell
python ml/training/validate_teacher_reviewed_misconceptions.py --dataset ml\datasets\private_teacher_reviewed\training.csv
python ml/training/validate_teacher_reviewed_misconceptions.py --dataset ml\datasets\private_teacher_reviewed\calibration.csv
```

The validator reports label support, independent learner/question groups, and
whether three-fold grouped evaluation is possible. It rejects synthetic rows,
unconfirmed permission, and non-de-identified records. Private review files
and trained teacher-reviewed model artifacts are ignored by Git.

## Benchmark and train

Once each category has at least three independent groups in the training
dataset, compare both free backbones and both training presets:

```powershell
python -m pip install -r ml\requirements-setfit.txt
python ml/training/benchmark_setfit_backbones.py --dataset ml\datasets\private_teacher_reviewed\training.csv
```

Use the benchmark results to choose a backbone and preset. Train only after
that review, with the separate calibration file:

```powershell
python ml/training/train_teacher_reviewed_setfit_model.py `
  --dataset ml\datasets\private_teacher_reviewed\training.csv `
  --calibration-dataset ml\datasets\private_teacher_reviewed\calibration.csv `
  --backbone minilm `
  --settings standard
```

Training requires both files to have at least three independent groups per
category and rejects any learner, question, or sample overlap between them.
The calibration file must contain only one response per independent
learner/question group so each calibration observation is independent.
The model is not written unless the calibration groups support the requested
90% precision floor at a 95% confidence level, with at least 30 accepted
independent groups. This is a conservative selective-prediction threshold,
not probability calibration or a claim of classroom accuracy. If the evidence
is insufficient, the script fails closed instead of creating an auto-labeling
model.

The trained artifact is separate from the synthetic demo. To activate it,
configure `MATHMITRA_SETFIT_MODEL_PATH` in the local `.env` file to point to
`ml/artifacts/setfit_teacher_reviewed_classifier`, then restart the backend.
The API reads the calibrated abstention rule from the artifact metadata. Keep
the data and model artifacts local unless an approved data-handling process
explicitly permits sharing them.

## Create the review queue

```powershell
python ml/training/create_backend_misconception_review_queue.py
```

The generated `ml/artifacts/backend_misconception_review_queue.csv` contains
the 17 synthetic examples that map to a question prompt in the current
backend question bank. Six of the source's 23 rows lack a matching prompt and
are excluded rather than shown without enough context. The original generated
`error_category`, `misconception_label`, and evidence-quality fields are
omitted. Every row is marked `synthetic_starter` and none is marked as
teacher-reviewed.

These are synthetic workflow-calibration examples, not real learner responses.
Reviewing them can validate the labeling process and the backend label
vocabulary, but cannot establish performance on actual students.

## Labeling rubric

Select one exact backend category only when the displayed question, expected
answer and reasoning, and student response/work support it:

| `reviewed_error_category` | Use when the evidence indicates |
|---|---|
| `calculation error` | Arithmetic or calculation is wrong despite an otherwise appropriate method. |
| `conceptual misunderstanding` | The response shows a misunderstanding of the underlying mathematical idea. |
| `incorrect formula application` | A relevant formula or relationship is applied incorrectly. |
| `incorrect mathematical operation` | The response uses an inappropriate operation. |
| `misreading the question` | The response is consistent with interpreting the prompt incorrectly. |
| `prerequisite knowledge gap` | The error indicates a missing foundational skill needed for this question. |
| `procedural misunderstanding` | The method or sequence of steps is incorrectly carried out. |

Use `review_decision=insufficient_evidence` if a final answer alone does not
reveal the student's reasoning; use `ambiguous` if multiple categories remain
plausible, or `not_a_misconception` when the error is not one of these
categories. Those decisions are excluded from the training-schema export.
`reviewed_misconception_label` is optional and should be a concise, stable
subtype; it is not the backend model target.

For each completed row, set `teacher_reviewed=yes`, `reviewer_id`, and
`reviewed_at` (ISO date or datetime). For a `labeled` decision, also select an
exact category and `evidence_quality` (`high`, `medium`, or `low`). Keep notes
short and do not enter student names, emails, or other identifying details.

## Validate and export

After a teacher has edited the queue:

```powershell
python ml/training/validate_backend_misconception_reviews.py
```

The validator rejects unsupported labels, unconfirmed annotations, missing
review metadata, and duplicate review IDs. It writes accepted rows separately
to `ml/datasets/teacher_reviewed_synthetic_starter.csv`; it will not overwrite
an existing export unless `--overwrite` is explicitly supplied. It never
modifies `ml/datasets/teacher_labeled_misconceptions.csv` or the live model.

The starter export remains synthetic even after teacher review. It cannot be
copied into the genuine teacher-reviewed dataset or used to benchmark/train
the teacher-reviewed model. Account-linked database attempts are not exported
by this workflow. Do not use the synthetic starter to claim real-world
accuracy or replace the current backend classifier.
