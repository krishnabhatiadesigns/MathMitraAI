# Dataset Integration Status

## Implemented ingestion

The repository provides `ml/dataset_ingestion.py` for bounded, reproducible indexing.
Run it with:

```powershell
python ml/dataset_ingestion.py
python ml/dataset_ingestion.py --network
python ml/evaluate_gsm8k_reasoning.py
```

## Source purposes

| Dataset | Local status | Intended use |
|---|---|---|
| GSM8K/grade-school-math-master | 500 reasoning rows indexed by default; no model evaluation yet | Multi-step reasoning evaluation only |
| CROHME23 | Up to 5,000 image/InkML pairs indexed; 500-per-split image bundle prepared | Labeled evaluation input for UniMERNet |
| MathWriting | Up to 5,000 examples per split indexed; capped 500-per-split image bundle prepared | Rasterized-stroke labeled evaluation input for UniMERNet |
| DrawEduMath QA | 11,692 teacher-written QA pairs and 2,030 associated descriptions extracted from the local source CSV | Image-specific teacher evidence for research and human review; not misconception labels |
| DrawEduMath predictions | Present locally | Not a teacher label; excluded from ground truth |
| nanote/algebra_misconceptions | 1,130 expression-text rows normalized | Expression evidence only; no misconception labels |
| CoLearn AI Tutor `Archive.zip` | 692 Math records in the Math index and 1,000 Math/Physics/Chemistry records in the STEM index, with image-member paths | Text-only solution-retrieval and Bloom-metadata experiments; not verified solution ground truth or misconception labels |
| CoLearn Hugging Face repository | Gated network access | Unavailable until repository access is granted |
| `competition_data_v2.zip` | 1,500 labeled training rows, 3,498 unlabeled test rows, and 50,000 unlabeled image examples | Separate `root_code` category model experiment; archive provenance not independently verified |

## Honest limits

- No external model answer or DrawEduMath prediction is converted into a
  misconception label.
- DrawEduMath is licensed CC-BY-NC-4.0. Use it only for non-commercial research
  and educational work, provide attribution, and obtain separate permission
  before any commercial use. Its images originate from student work; do not
  attempt re-identification or publish the images or student-linked records.
- Source and citation: [Heffernan-WPI-Lab/DrawEduMath](https://huggingface.co/datasets/Heffernan-WPI-Lab/DrawEduMath);
  Baral et al. (2025), [NAACL paper](https://aclanthology.org/2025.naacl-long.352/).
- The local DrawEduMath CSV yielded 11,692 non-empty teacher QA pairs across
  2,030 images; the paper reports 11,661. The ingestion report records the
  source-file SHA-256 so this version/count discrepancy remains auditable.
- DrawEduMath teacher descriptions are retained alongside each teacher QA pair
  with explicit provenance. These image-specific observations are useful
  retrieval/review evidence, but are not independently validated misconception
  categories. The `QA Teacher` column alone is ingested; model-generated QA
  columns and prediction files are excluded.
- Nanote contains expression text but no confirmed misconception category in
  the current downloaded schema.
- GSM8K is not used for misconception classification. The current evaluation
  script records dataset readiness unless a reasoning model is available and
  actually run.
- The supplied CoLearn archive has question and worked-solution text plus
  corresponding image assets, but no student error categories. Its examples
  are indexed, not used as misconception labels or represented as verified
  solution ground truth. The local archive has no license or terms file;
  keep its data and derived models local pending rights verification.
- `competition_data_v2.zip` has a 75-entry taxonomy and 1,500 labeled
  `root_code` rows, but it is kept separate from CoLearn and from the existing
  seven-category synthetic model. Two taxonomy labels have no training rows;
  the unlabeled competition test file is not used for accuracy claims.
- The competition model's holdout is grouped by `question_id`, since question
  IDs are shared across examples. Its annotation provenance is not asserted to
  be teacher-reviewed.

- The OCR manifests contain expression-level labels used to prepare labeled
  evaluation data for UniMERNet. CROHME is capped at 5,000 paired images by
  default; MathWriting's OCR manifest is optional and capped at 5,000 examples
  per split by default.
- CROHME's full expression target comes from the InkML `truth` annotation, not
  the `.lg` symbol-object list. Image/InkML joins preserve the dataset split and
  folder; the documented `CROHME2013_train` image folder to
  `CROHME2023_train` InkML folder alias is explicit. CROHME includes many
  online-only InkML samples and offline-only images, which are not paired by
  filename alone.
- MathWriting's full expression target comes from InkML `label` annotations.
  Its OCR inputs are online pen strokes and must be rasterized before
  image-to-LaTeX evaluation. The older `mathwriting_manifest.jsonl` remains a
  separate symbol-to-stroke index and is not an expression OCR dataset.
- The separate CoLearn Hugging Face repository is gated, and MAP requires
  external authorization. The local competition-format bundle is available,
  but its source is not inferred solely from its filenames.

## DrawEduMath teacher-evidence retrieval experiment

Train and evaluate the text-only retrieval baseline with:

```powershell
python ml/training/train_drawedumath_evidence_retriever.py
```

The model retrieves a teacher-written answer using the held-out example's
teacher-written description and question. It uses a 75/25 split grouped by
`problem_id`, so images and QA pairs for the same math problem do not cross the
split. The run writes a local, git-ignored retrieval index and report under
`ml/datasets/ingested/`.

The report includes exact match and token F1 against one teacher answer, plus a
most-common-answer baseline. These are lexical reference-similarity metrics,
not accuracy, misconception detection, or proof of mathematical correctness.
Because the input includes a teacher description of the held-out image, this
experiment does not measure performance from a student's raw image. It is an
exploratory text-retrieval baseline only; human review and a separate image
evaluation are required before using it as a tutor feature.

## CoLearn question-to-solution retrieval experiment

Train and evaluate the text-only retrieval baseline with:

```powershell
python ml/training/train_colearn_solution_retriever.py
```

The input combines grade, difficulty, question type, and English question text;
the target is the archive's English solution text. The 75/25 holdout groups
normalized duplicate question text together. Missing question/solution rows are
excluded and counted in the report. The paired image references are retained
in the source index but are not used in this experiment.

The model and report are written under the git-ignored
`ml/datasets/ingested/` directory. Metrics compare retrieved solution text with
one dataset-provided solution and a most-common-solution baseline. The source
archive contains no license or terms file, and all rows are marked
`dataset_example_unreviewed`; do not distribute the data/model or present the
solutions as verified until source rights and educational correctness are
confirmed. This experiment does not train a misconception classifier or
evaluate OCR.

On the current 689 complete rows, a 516/173 split grouped by normalized
question text had zero question/image overlap. Retrieval scored 0.0% exact
match and 40.2% mean token F1; the most-common-solution baseline scored 2.9%
exact match and 37.9% token F1. This is mixed exploratory evidence: lexical
overlap improved slightly, but no retrieved answer matched exactly. It is not
a validated tutor-quality or correctness result.

## CoLearn STEM retrieval and Bloom-metadata experiments

Run both experiments with:

```powershell
python ml/training/train_colearn_stem_experiments.py
```

The local archive contains 1,000 rows: 692 Math, 205 Physics, and 103
Chemistry. The solution retriever used 996 complete question/solution pairs;
four incomplete rows were excluded. It retrieves within each subject using
subject, grade, difficulty, question type, and English question text. A
75/25 split grouped by normalized question text produced 747 training and 249
test rows with no question-group overlap.

| Subject | Retrieval exact match / token F1 | Majority baseline exact match / token F1 |
|---|---:|---:|
| Math | 0.6% / 40.4% | 2.3% / 36.9% |
| Physics | 0.0% / 37.1% | 4.1% / 35.7% |
| Chemistry | 0.0% / 31.5% | 0.0% / 27.3% |
| Overall | 0.4% / 38.8% | 2.4% / 35.7% |

The retriever improves mean lexical overlap overall but exact match is below
the majority baseline. These metrics compare text with one archive-provided
solution; they do not establish mathematical correctness or tutor quality.

A separate text classifier predicts the archive-provided Bloom code (C1-C6)
from question metadata and English question text. On a grouped 748/250
train/test split with no question-group overlap, it scored 90.8% accuracy,
68.9% macro-F1, and 90.0% weighted-F1; the majority-label baseline scored
25.6% accuracy and 6.8% macro-F1. The labels are imbalanced: C1 has only 23
examples overall and its four test examples had F1 0. The score measures
prediction of source metadata only, not mathematical reasoning, answer
correctness, or student understanding.

The report and fitted model are saved under the git-ignored
`ml/datasets/ingested/` directory. This is one internal holdout on a small,
unreviewed dataset; the question/solution image, audio, and video fields are
not used. Archive rights and solution correctness remain unverified, so do not
redistribute the data/model or present the experiments as validated product
capabilities.

## Full-expression OCR manifests

The CROHME manifest now pairs image members to InkML members within the same
split and dataset folder, with only the documented
`CROHME2013_train`/`CROHME2023_train` folder alias. The expression target is
the InkML `truth` annotation; `.lg` symbol lists are not treated as LaTeX.
The source archive contains 12,024 usable training pairs, 1,702 validation
pairs, and 3,499 test pairs. The default 5,000-row cap is for bounded
indexing, not a complete benchmark.

Prepare a capped image-to-LaTeX bundle with:

```powershell
python ml/training/prepare_crohme_ocr_data.py --max-per-split 500
```

The script writes `ml/artifacts/crohme_ocr_small.npz`, using InkML `truth`
labels, pairing within dataset folders, and mapping the archive's `val` split
to `valid`. Images are inverted to white ink on black, cropped to the ink
bounds, and resized without changing their aspect ratio. The prepared bundle
contains 500 rows per split, no blank or unreadable images, and no normalized
formula overlap between its selected train, validation, and test rows. It is
still a preparation sample, not a representative benchmark.

Combine the bounded MathWriting and CROHME bundles with:

```powershell
python ml/training/combine_ocr_bundles.py
```

This writes `ml/artifacts/mathwriting_crohme_ocr_small.npz` with 500 examples
per source per split (1,000 per split total), source tags, and source-prefixed
sample IDs. The current bundle has 12 normalized-formula overlaps between
train and validation, none between train and test, and one between validation
and test. The Colab notebook excludes training-overlapping validation formulas
before early stopping and reports a formula-disjoint test score separately.
This bounded combined bundle is prepared for UniMERNet evaluation; it is not
full-dataset training data or a representative benchmark.

Create the optional MathWriting expression manifest with:

```powershell
python ml/dataset_ingestion.py --mathwriting-ocr
```

By default this indexes up to 5,000 expressions in each of train, valid, and
test. Set `--mathwriting-ocr-limit-per-split 0` and
`--crohme-ocr-limit 0` to remove those caps. MathWriting records retain their
official split and full InkML `label`; their strokes still need rasterization.
These manifests validate data and label linkage only.

The MathWriting archive stores complete expression InkML under `train/`,
`valid/`, and `test/`, with LaTeX in the `label` annotation,
`normalizedLabel` as an alternate transcription, and one `<trace>` per pen
stroke. `ml/mathwriting_inkml.py` rasterizes those traces to a fixed-size
grayscale image while preserving pen lifts and aspect ratio. Prepare a bounded
local bundle for UniMERNet evaluation with:

```powershell
python ml/training/prepare_mathwriting_ocr_data.py --max-per-split 500
```

This writes `ml/artifacts/mathwriting_ocr_small.npz` with `images`, `latex`,
official `splits`, `sample_ids`, and metadata (default image shape 64×256).
The cap applies independently to each split. The command only reads the local
archive and writes a local artifact; it does not train a model, upload files,
or connect to Colab. It takes the first labeled expressions in archive order
for each split; the capped subset is a preparation/feasibility sample, not a
benchmark or a substitute for the complete official splits.

## UniMERNet evaluation

The supplied UniMERNet Base checkpoint was loaded with the official
`unimernet==0.2.3` package in an isolated Python 3.10 CPU environment. The
checkpoint loaded with no missing or unexpected weights. A balanced
100-formula evaluation on the prepared validation bundle produced:

| Source | Normalized exact match | CER |
|---|---:|---:|
| CROHME (50) | 16/50 (32%) | 0.3962 |
| MathWriting (50) | 5/50 (10%) | 0.5606 |
| Overall (100) | 21/100 (21%) | 0.4802 |

Inference took about 509 seconds. This is a small, preselected sample, not a
representative benchmark or production-readiness evidence. The prepared
dataset images use white ink on black, so evaluation inverted them to the
dark-ink-on-light background expected by UniMERNet. The deployed OCR service
performs the same polarity normalization when needed. No locally trained OCR
model is used by the application.

## Competition `root_code` model

Run the separate, unweighted text classifier with:

```powershell
python ml/training/train_competition_misconception_model.py
```

It uses word/character TF-IDF features from grade, topic, question text, and
transcribed student steps. The fixed 25% holdout is grouped by `question_id`;
the final artifact is then fit on all labeled training rows. The latest run
scored 41.8% accuracy and 16.1% macro-F1 on 361 holdout rows with labels seen
in training (41.6% strict accuracy counting two unseen-label rows as incorrect).
The majority baseline scored 34.1% accuracy. This is exploratory and is not
part of the existing live diagnostic classifier.

The model is connected to a separate teacher-only preview at
`POST /api/v1/teacher/experiments/competition-classifier/predict`. It does not
replace the seven-category backend model, persist predictions, or feed student
diagnoses, interventions, or class reports. The preview is explicitly marked
experimental because the archive labels are not independently verified; the
model artifact must be present locally or the endpoint returns `503`.

Run a fresh five-fold out-of-fold evaluation, grouped by question ID, with:

```powershell
python ml/training/evaluate_competition_grouped_cv.py
```

Across all 1,500 rows and 74 source labels, this run scored 38.4% accuracy,
9.5% macro-F1 (averaged over all labels), and 29.3% weighted-F1. The
fold-specific majority baseline scored 33.7%, 0.7%, and 17.0%, respectively.
All rows were evaluated once with zero question-group overlap; 25 test rows
had labels absent from that fold's training set and count as incorrect. The
archive's separate `test.csv` is unlabeled, so an external-label evaluation
is not available. The report is saved as
`ml/artifacts/competition_misconception_grouped_cv.json`.

These are measures of agreement with source-provided labels, not validated
misconception detection. Independent educator review is still required before
using the codes for learner-facing diagnosis or retraining.

### Overfitting-resistant follow-up

A 5-fold outer `StratifiedGroupKFold` evaluation, grouped by `question_id`,
compared the current `C=1.0` model with `C` selected from 0.25, 1.0, and 4.0
using 2-fold grouped validation inside each outer training fold. The baseline
reached 37.73% out-of-fold accuracy and 8.77% macro-F1; inner-fold tuning
reached 38.20% accuracy but lowered macro-F1 to 8.09%. `C=0.25` was selected
in only two of five outer folds, so the small accuracy gain is not sufficiently
consistent to justify changing the saved model.

A separate nested check of a single `NONE` decision-margin adjustment also
reduced out-of-fold accuracy (38.53% to 38.27%). The current artifact is
therefore unchanged. The next meaningful improvement requires reviewing
ambiguous examples and adding trustworthy labels, especially for rare codes;
unreviewed synthetic examples are not added.

### Colab multilingual model comparison

The Colab experiment used frozen `paraphrase-multilingual-MiniLM-L12-v2`
embeddings and compared them with the TF-IDF baseline and a hybrid. All
settings were evaluated with 5-fold outer `StratifiedGroupKFold` and 2-fold
inner grouped tuning of unweighted `LinearSVC` C values, repeated with seeds
42 and 2026. Scores include all 1,500 rows and all 74 labels; labels missing
from a fold's training set receive no predictions and count as incorrect.

| Model | Mean accuracy (std) | Mean macro-F1 (std) | Mean weighted-F1 (std) |
|---|---:|---:|---:|
| TF-IDF baseline | 37.37% (0.24 pp) | 6.93% (0.12 pp) | 26.39% (0.16 pp) |
| Frozen multilingual embeddings | 36.70% (0.80 pp) | 4.04% (0.30 pp) | 22.66% (0.80 pp) |
| TF-IDF + embedding hybrid | 38.17% (0.14 pp) | 7.85% (0.02 pp) | 27.75% (0.55 pp) |

The hybrid beat TF-IDF on both seeds: accuracy by 0.87 and 0.73 percentage
points, and macro-F1 by 0.998 and 0.851 percentage points. This is a modest
prototype signal, not proof of broad generalization: there are only two seed
runs and a small, long-tailed dataset. Do not treat it as a final test-set
score or as the model used by the separate TF-IDF preview endpoint.
The embedding-only model was worse than TF-IDF on both seeds.

The exact per-class results and fold-level C selections are in
`ml/artifacts/competition_multilingual_nested_cv_report.json`; the notebook
and anonymized input bundle are
`ml/notebooks/competition_multilingual_model_experiment.ipynb` and
`ml/artifacts/competition_text_training_data.zip`.

The local Tesseract OCR engine was checked on 20 sampled training images.
Mean character similarity to the supplied step transcription was 15% for
English and 16% for Indonesian; the math-only language model returned no text
on that sample. This small feasibility check is not a full OCR benchmark, but
the output was too noisy to add to classifier inputs.

Create a blind review sheet from low-margin out-of-fold examples with:

```powershell
python ml/training/create_competition_label_review_queue.py
```

It selects up to 100 examples, at most one per `question_id`, and writes
`ml/artifacts/competition_label_review_queue.csv`. The sheet omits current
labels and model predictions to reduce reviewer anchoring. A teacher should
fill `reviewed_root_code` using the taxonomy before any reviewed or corrected
labels are used for retraining.

For the multilingual pretrained-model comparison, the reduced
`ml/artifacts/competition_text_training_data.zip` contains only the six
required text/group/label columns, with question IDs replaced by anonymous
group IDs. The Colab notebook at
`ml/notebooks/competition_multilingual_model_experiment.ipynb` compares the
TF-IDF baseline, frozen multilingual embeddings, and their hybrid using two
fixed seeds of nested grouped CV. It is an evaluation notebook, not a backend
deployment workflow; it must be opened and run in the user's signed-in Colab
session.

## Misconception model status

The retired sklearn misconception classifier is not used by the live API.
SetFit is the only classifier on that path; it uses 23 synthetic examples and
has no teacher-reviewed learner data. Its current free Apache-2.0 sentence
encoder backbone is documented in `docs/ml_model_card.md`. The separate
competition `root_code` classifier uses a different taxonomy and is not
interchangeable with the backend's `error_category` labels.

For real-data evaluation, `ml/datasets/teacher_labeled_misconceptions.csv` is
an empty template. Add only permission-confirmed, de-identified rows with a
pseudonymous `learner_group_id`, question prompt, expected answer and
reasoning, student response and work, teacher-reviewed category, evidence
quality, and review provenance. Mark `permission_confirmed=yes` and
`deidentified=yes`; do not include student names, email addresses, account IDs,
or other identifying details. The benchmark accepts only
`source=teacher-reviewed` and `teacher_reviewed=yes`; it rejects the synthetic
starter queue.

Validate a training file and a separate calibration file independently:

```powershell
python ml/training/validate_teacher_reviewed_misconceptions.py --dataset ml\datasets\private_teacher_reviewed\training.csv
python ml/training/validate_teacher_reviewed_misconceptions.py --dataset ml\datasets\private_teacher_reviewed\calibration.csv
```

When there is sufficient reviewed data, compare two free Apache-2.0 backbones
and two training presets with the same question- and learner-grouped folds:

```powershell
python -m pip install -r ml\requirements-setfit.txt
python ml/training/benchmark_setfit_backbones.py --dataset ml\datasets\private_teacher_reviewed\training.csv
```

The script requires at least three independent learner/question groups per
category and stops when the dataset is empty or too sparse. This workspace
currently has no teacher-reviewed learner rows, so no benchmark score can yet
be produced. After choosing a candidate from the grouped benchmark, train with
the separate calibration set:

```powershell
python ml/training/train_teacher_reviewed_setfit_model.py --dataset ml\datasets\private_teacher_reviewed\training.csv --calibration-dataset ml\datasets\private_teacher_reviewed\calibration.csv --backbone minilm --settings standard
```

The trainer refuses to write a model unless calibration supports a
conservative precision floor across independent groups. See
[`teacher_misconception_review.md`](teacher_misconception_review.md) for the
full process and limitations.

## Teacher review queue for backend labels

The current backend model target is the seven-value `error_category` field;
it is not compatible with the competition `root_code` taxonomy. To prepare a
blind review workflow in that exact schema, run:

```powershell
python ml/training/create_backend_misconception_review_queue.py
```

This creates a blind queue of 17 examples from the existing synthetic starter
set, omitting all generated labels and leaving every review field blank. Six
rows without a matching question prompt in the backend question bank are
excluded. The user selected this synthetic starter rather than extracting
student attempts. It is useful for validating the labeling workflow only; it
is not real learner evidence and does not create teacher-reviewed labels
automatically.

After a teacher completes the queue, validate and export only explicitly
reviewed rows with:

```powershell
python ml/training/validate_backend_misconception_reviews.py
```

The export remains separate from the real teacher-labeled dataset and live
classifier. See [teacher_misconception_review.md](./teacher_misconception_review.md)
for the category rubric, review fields, and limitations. A genuine,
teacher-reviewed learner dataset and real-data model evaluation remain
pending human annotation and consented learner evidence.
