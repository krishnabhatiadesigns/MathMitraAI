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
| GSM8K/grade-school-math-master | 500 reasoning rows indexed by default | Multi-step reasoning evaluation only |
| CROHME23 | 5,000 image entries indexed | OCR and symbol recognition; full LaTeX linking is pending |
| MathWriting | 5,000 InkML entries and symbol labels indexed | Handwriting/OCR symbol evaluation |
| DrawEduMath QA | 5,004 teacher-QA rows indexed | Handwritten-work QA evidence |
| DrawEduMath predictions | Present locally | Not a teacher label; excluded from ground truth |
| nanote/algebra_misconceptions | 1,130 expression-text rows normalized | Expression evidence only; no misconception labels |
| CoLearn AI Tutor `Archive.zip` | 692 Math records indexed from the supplied local archive, with image-member paths | Paired question/solution examples for OCR and tutor-retrieval experiments |
| CoLearn Hugging Face repository | Gated network access | Unavailable until repository access is granted |
| MAP Kaggle competition | Authentication required | Unavailable until Kaggle credentials are configured |

## Honest limits

- No external model answer or DrawEduMath prediction is converted into a
  misconception label.
- Nanote contains expression text but no confirmed misconception category in
  the current downloaded schema.
- The supplied CoLearn archive has question and worked-solution text plus
  corresponding image assets, but no student error categories. Its examples
  are indexed, not used as misconception labels or represented as verified
  solution ground truth.
- CROHME and MathWriting manifests contain symbolic labels where directly
  available; they are not presented as fully verified image-to-LaTeX line
  benchmarks.
- The separate CoLearn Hugging Face repository is gated, and MAP requires
  external authorization. The supplied local CoLearn archive is indexed as
  described above.
