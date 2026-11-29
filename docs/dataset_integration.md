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
| CoLearn | Gated network access | Unavailable until repository access is granted |
| MAP Kaggle competition | Authentication required | Unavailable until Kaggle credentials are configured |

## Honest limits

- No external model answer or DrawEduMath prediction is converted into a
  misconception label.
- Nanote contains expression text but no confirmed misconception category in
  the current downloaded schema.
- CROHME and MathWriting manifests contain symbolic labels where directly
  available; they are not presented as fully verified image-to-LaTeX line
  benchmarks.
- CoLearn and MAP require external authorization and are not claimed to have
  been ingested.
