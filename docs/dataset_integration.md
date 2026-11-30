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
| CROHME23 | 5,000 image entries indexed | OCR and symbol recognition; full LaTeX linking is pending |
| MathWriting | Up to 5,000 expression InkML entries linked to symbol labels and stroke indices | Train/evaluate isolated-symbol recognition |
| DrawEduMath QA | 5,004 teacher-QA rows indexed | Handwritten-work QA evidence |
| DrawEduMath predictions | Present locally | Not a teacher label; excluded from ground truth |
| nanote/algebra_misconceptions | 1,130 expression-text rows normalized | Expression evidence only; no misconception labels |
| CoLearn AI Tutor `Archive.zip` | 692 Math records indexed from the supplied local archive, with image-member paths | Paired question/solution examples for OCR and tutor-retrieval experiments |
| CoLearn Hugging Face repository | Gated network access | Unavailable until repository access is granted |
| `competition_data_v2.zip` | 1,500 labeled training rows, 3,498 unlabeled test rows, and 50,000 unlabeled image examples | Separate `root_code` category model experiment; archive provenance not independently verified |

## Honest limits

- No external model answer or DrawEduMath prediction is converted into a
  misconception label.
- Nanote contains expression text but no confirmed misconception category in
  the current downloaded schema.
- GSM8K is not used for misconception classification. The current evaluation
  script records dataset readiness unless a reasoning model is available and
  actually run.
- The supplied CoLearn archive has question and worked-solution text plus
  corresponding image assets, but no student error categories. Its examples
  are indexed, not used as misconception labels or represented as verified
  solution ground truth.
- `competition_data_v2.zip` has a 75-entry taxonomy and 1,500 labeled
  `root_code` rows, but it is kept separate from CoLearn and from the existing
  seven-category synthetic model. Two taxonomy labels have no training rows;
  the unlabeled competition test file is not used for accuracy claims.
- The competition model's holdout is grouped by `question_id`, since question
  IDs are shared across examples. Its annotation provenance is not asserted to
  be teacher-reviewed.
- CROHME and MathWriting manifests contain symbolic labels where directly
  available; they are not presented as fully verified image-to-LaTeX line
  benchmarks. MathWriting labels map to selected InkML strokes, so the trained
  model recognizes isolated symbols rather than complete expressions.
- The separate CoLearn Hugging Face repository is gated, and MAP requires
  external authorization. The local competition-format bundle is available,
  but its source is not inferred solely from its filenames.

## MathWriting symbol model

Train and evaluate the prototype symbol classifier with:

```powershell
python ml/training/train_mathwriting_symbol_model.py --max-symbols 5000
```

It reads the local `Downloads/mathwriting-2024.tgz` archive, joins
`symbols.jsonl` labels to the referenced expression InkML traces, and uses a
grouped holdout by source expression to prevent symbols from the same
expression leaking across train and test. The model and evaluation report are
written under `ml/artifacts/`. These metrics do not measure full expression
OCR or mathematical reasoning.

The current 5,000-symbol run selected a random forest: 31.2% accuracy and
24.3% macro-F1 on 1,240 held-out symbols from 579 expressions. The majority
class baseline scored 1.3% accuracy. The report also includes class-level
metrics and the linear SVM comparison.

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
connected to the existing backend classifier.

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
score or connect it to the backend without further independent evaluation.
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

## Misconception classifier results

The existing classifier was trained only on 23 synthetic rows and evaluated
on a six-row grouped holdout. The decision tree scored 33.3% accuracy and
27.8% macro-F1; the random forest scored 33.3% accuracy and 20.0% macro-F1.
There are no reviewed teacher-labeled examples, so these results do not
measure real student misconceptions or educational effectiveness. See
`ml/artifacts/misconception_evaluation.json` for the split and per-class
metrics.
