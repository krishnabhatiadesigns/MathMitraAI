# Backend misconception label review

This workflow uses the seven `error_category` values expected by the current
backend model. It is separate from the competition `root_code` classifier,
CoLearn taxonomy labels, and any automatic labels written by the app.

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
answer, and student response support it:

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

The starter export remains synthetic even after teacher review. A genuine
backend dataset requires consented, de-identified learner evidence and
educator review; account-linked database attempts are not included in this
workflow. Do not use the synthetic starter to claim real-world accuracy or
replace the current backend classifier.
