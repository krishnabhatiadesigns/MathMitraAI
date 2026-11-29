import json
import re
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "ml" / "datasets" / "ingested" / "gsm8k_reasoning.jsonl"
REPORT_PATH = ROOT / "ml" / "artifacts" / "gsm8k_reasoning_evaluation.json"


def final_answer(answer: str) -> str | None:
    match = re.search(r"####\s*([+-]?(?:\d+(?:\.\d*)?|\.\d+))", answer)
    return match.group(1).strip() if match else None


def main() -> None:
    if not DATA_PATH.exists():
        print("GSM8K reasoning evaluation: not measured (dataset not ingested).")
        return
    rows = [
        json.loads(line)
        for line in DATA_PATH.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    with_answers = [
        row for row in rows
        if final_answer(str(row.get("answer", "")))
    ]
    report = {
        "dataset": "GSM8K",
        "purpose": "Evaluate multi-step reasoning content; not misconception labelling.",
        "rows": len(rows),
        "rows_with_final_answer": len(with_answers),
        "model_answered": 0,
        "model_exact_match": None,
        "status": "data_ingested_model_not_trained_or_evaluated",
    }
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
