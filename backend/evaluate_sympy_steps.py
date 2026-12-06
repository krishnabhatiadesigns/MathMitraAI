from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Literal

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from backend.app.ocr.verification import verify_steps


Status = Literal["valid", "invalid", "unverifiable"]


@dataclass(frozen=True)
class VerificationCase:
    name: str
    previous: str
    current: str
    expected_status: Status
    current_confirmed: bool = True
    current_confidence: float | None = None


CASES = (
    VerificationCase("isolate variable", "x+3=7", "x=4", "valid"),
    VerificationCase("balance equation", "2*x+4=10", "2*x=6", "valid"),
    VerificationCase("distribute factor", "3*(x+2)=15", "x+2=5", "valid"),
    VerificationCase("scale fraction equation", r"\frac{x}{2}=4", "x=8", "valid"),
    VerificationCase("reverse equality", "x+2=5", "5=x+2", "valid"),
    VerificationCase(
        "factor polynomial equation",
        "x^2-4=0",
        "(x-2)*(x+2)=0",
        "valid",
    ),
    VerificationCase("wrong isolated value", "x+3=7", "x=5", "invalid"),
    VerificationCase(
        "incorrect distribution",
        "3*(x+2)=15",
        "3*x+2=15",
        "invalid",
    ),
    VerificationCase(
        "incorrect fraction scaling",
        r"\frac{x+1}{2}=4",
        "x+1=4",
        "invalid",
    ),
    VerificationCase("lost polynomial root", "x^2=9", "x=3", "invalid"),
    VerificationCase("wrong equation value", "x=2", "x=3", "invalid"),
    VerificationCase(
        "unsupported trigonometry",
        r"\sin{x}=1",
        r"\sin{x}=1",
        "unverifiable",
    ),
    VerificationCase(
        "unsupported square root",
        r"\sqrt{x}=2",
        "x=4",
        "unverifiable",
    ),
    VerificationCase(
        "unsupported decimal syntax",
        "0.5*x=1",
        "x=2",
        "unverifiable",
    ),
    VerificationCase(
        "unconfirmed transcription",
        "x=2",
        "x=2",
        "unverifiable",
        current_confirmed=False,
    ),
    VerificationCase(
        "manual review overrides low OCR confidence",
        "x=2",
        "x=2",
        "valid",
        current_confidence=0.3,
    ),
)


def run_benchmark() -> dict[str, object]:
    results: list[dict[str, object]] = []
    for case in CASES:
        lines, _ = verify_steps(
            [
                {"line_id": "previous", "latex": case.previous, "confirmed": True},
                {
                    "line_id": "current",
                    "latex": case.current,
                    "confirmed": case.current_confirmed,
                    "confidence": case.current_confidence,
                },
            ]
        )
        actual_status = lines[1].status
        results.append(
            {
                **asdict(case),
                "actual_status": actual_status,
                "correct": actual_status == case.expected_status,
            }
        )

    determinate = [
        result
        for result in results
        if result["expected_status"] in {"valid", "invalid"}
    ]
    abstention_cases = [
        result for result in results if result["expected_status"] == "unverifiable"
    ]
    correct = sum(bool(result["correct"]) for result in results)
    correct_determinate = sum(bool(result["correct"]) for result in determinate)
    correct_abstentions = sum(bool(result["correct"]) for result in abstention_cases)
    return {
        "benchmark": "curated_sympy_step_verification_conformance",
        "cases": len(results),
        "status_agreement": {
            "correct": correct,
            "total": len(results),
            "rate": correct / len(results) if results else None,
        },
        "determinate_decisions": {
            "correct": correct_determinate,
            "total": len(determinate),
            "accuracy": (
                correct_determinate / len(determinate) if determinate else None
            ),
        },
        "expected_abstentions": {
            "correct": correct_abstentions,
            "total": len(abstention_cases),
            "rate": (
                correct_abstentions / len(abstention_cases)
                if abstention_cases
                else None
            ),
        },
        "decision_coverage": len(determinate) / len(results) if results else None,
        "limitations": (
            "Small hand-authored conformance set, not a representative estimate "
            "of classroom or OCR-transcribed student work."
        ),
        "results": results,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run a curated, OCR-independent SymPy step-verification benchmark."
    )
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    report = run_benchmark()
    report_json = json.dumps(report, indent=2)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(report_json + "\n", encoding="utf-8")
    print(report_json)


if __name__ == "__main__":
    main()
