import pytest

from backend.app.ocr.verification import (
    _equivalent,
    parse_latex_math_detail,
    verify_steps,
)
from backend.evaluate_sympy_steps import run_benchmark


def test_curated_sympy_step_benchmark_matches_expected_statuses() -> None:
    report = run_benchmark()

    assert report["status_agreement"] == {
        "correct": 16,
        "total": 16,
        "rate": 1.0,
    }
    assert report["determinate_decisions"] == {
        "correct": 11,
        "total": 11,
        "accuracy": 1.0,
    }
    assert report["expected_abstentions"] == {
        "correct": 5,
        "total": 5,
        "rate": 1.0,
    }
    assert report["decision_coverage"] == 0.6875


@pytest.mark.parametrize(
    ("left", "right", "left_kind", "right_kind", "expected"),
    [
        ("x+1", "2*x+2", "expression", "expression", False),
        ("2", "4", "expression", "expression", False),
        ("2*x=8", "x=4", "equation", "equation", True),
        ("x+2=5", "x=3", "equation", "equation", True),
        ("x+1", "x+1=0", "expression", "equation", False),
    ],
)
def test_equivalence_distinguishes_expressions_from_equations(
    left: str,
    right: str,
    left_kind: str,
    right_kind: str,
    expected: bool,
) -> None:
    left_detail = parse_latex_math_detail(left)
    right_detail = parse_latex_math_detail(right)

    assert left_detail.kind == left_kind
    assert right_detail.kind == right_kind
    assert _equivalent(
        left_detail.expression,
        right_detail.expression,
        left_detail.kind,
        right_detail.kind,
    ) is expected


def test_verify_steps_rejects_scalar_multiple_standalone_expressions() -> None:
    lines, first_invalid = verify_steps(
        [
            {
                "line_id": "line-1",
                "latex": "x+1",
                "confirmed": True,
                "confidence": 0.9,
            },
            {
                "line_id": "line-2",
                "latex": "2*x+2",
                "confirmed": True,
                "confidence": 0.9,
            },
        ]
    )

    assert lines[1].status == "invalid"
    assert first_invalid == "line-2"


def test_verify_steps_accepts_equivalent_scaled_equations() -> None:
    lines, first_invalid = verify_steps(
        [
            {
                "line_id": "line-1",
                "latex": "2*x=8",
                "confirmed": True,
                "confidence": 0.9,
            },
            {
                "line_id": "line-2",
                "latex": "x=4",
                "confirmed": True,
                "confidence": 0.9,
            },
        ]
    )

    assert lines[1].status == "valid"
    assert first_invalid is None


@pytest.mark.parametrize(
    "latex",
    [
        r"\sin{x}=1",
        r"\sqrt{x}=2",
        "0.5*x=1",
        r"\unknown{x}",
    ],
)
def test_verify_steps_abstains_for_unsupported_latex(latex: str) -> None:
    lines, _ = verify_steps(
        [
            {
                "line_id": "previous",
                "latex": "x=2",
                "confirmed": True,
                "confidence": 0.9,
            },
            {
                "line_id": "current",
                "latex": latex,
                "confirmed": True,
                "confidence": 0.9,
            },
        ]
    )

    assert lines[1].status == "unverifiable"


@pytest.mark.parametrize(
    ("confirmed", "confidence"),
    [
        (False, 0.9),
        (True, 0.30),
    ],
)
def test_verify_steps_abstains_for_unconfirmed_or_low_confidence(
    confirmed: bool,
    confidence: float,
) -> None:
    lines, first_invalid = verify_steps(
        [
            {
                "line_id": "previous",
                "latex": "x=2",
                "confirmed": True,
                "confidence": 0.9,
            },
            {
                "line_id": "current",
                "latex": "x=2",
                "confirmed": confirmed,
                "confidence": confidence,
            },
        ]
    )

    assert lines[1].status == "unverifiable"
    assert first_invalid is None
