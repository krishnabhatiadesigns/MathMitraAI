import ast
import re
from dataclasses import dataclass
from typing import Literal

import sympy as sp


@dataclass(frozen=True)
class VerifiedStep:
    line_id: str
    latex: str
    status: str
    message: str
    error_hypotheses: list[str]


@dataclass(frozen=True)
class ParsedLatexMath:
    expression: sp.Expr
    kind: Literal["expression", "equation"]


def _read_braced_group(text: str, opening: int) -> tuple[str, int]:
    depth = 0
    for index in range(opening, len(text)):
        if text[index] == "{":
            depth += 1
        elif text[index] == "}":
            depth -= 1
            if depth == 0:
                return text[opening + 1 : index], index + 1
    raise ValueError("Unclosed LaTeX group.")


def latex_to_python(latex: str) -> str:
    value = latex.strip().replace(r"\left", "").replace(r"\right", "")
    value = value.replace(r"\cdot", "*").replace(r"\times", "*")
    value = value.replace(r"\div", "/").replace(r"\,", "")
    for command in (r"\dfrac", r"\frac"):
        cursor = 0
        while True:
            position = value.find(command, cursor)
            if position < 0:
                break
            numerator_start = position + len(command)
            while numerator_start < len(value) and value[numerator_start].isspace():
                numerator_start += 1
            if numerator_start >= len(value) or value[numerator_start] != "{":
                raise ValueError("Malformed LaTeX fraction.")
            numerator, numerator_end = _read_braced_group(value, numerator_start)
            denominator_start = numerator_end
            while denominator_start < len(value) and value[denominator_start].isspace():
                denominator_start += 1
            if denominator_start >= len(value) or value[denominator_start] != "{":
                raise ValueError("Malformed LaTeX fraction.")
            denominator, end = _read_braced_group(value, denominator_start)
            replacement = f"(({latex_to_python(numerator)})/({latex_to_python(denominator)}))"
            value = value[:position] + replacement + value[end:]
            cursor = position + len(replacement)

    value = value.replace(r"\sqrt{", "sqrt(")
    if "sqrt(" in value and value.endswith("}"):
        value = value[:-1] + ")"
    value = value.replace("{", "(").replace("}", ")")
    value = value.replace("^", "**")
    value = re.sub(r"\\(?:mathrm|text)\s*\{([^{}]*)\}", r"\1", value)
    if "\\" in value:
        raise ValueError("Unsupported LaTeX command.")
    return value


def _safe_sympy_expression(source: str) -> sp.Expr:
    syntax = ast.parse(source, mode="eval")
    symbols: dict[str, sp.Symbol] = {}

    def convert(node: ast.AST) -> sp.Expr:
        if isinstance(node, ast.Expression):
            return convert(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, int):
            return sp.Integer(node.value)
        if isinstance(node, ast.Name) and re.fullmatch(r"[a-zA-Z]", node.id):
            if node.id == "pi":
                return sp.pi
            symbols.setdefault(node.id, sp.Symbol(node.id))
            return symbols[node.id]
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
            operand = convert(node.operand)
            return operand if isinstance(node.op, ast.UAdd) else -operand
        if isinstance(node, ast.BinOp):
            left = convert(node.left)
            right = convert(node.right)
            operations = {
                ast.Add: lambda: left + right,
                ast.Sub: lambda: left - right,
                ast.Mult: lambda: left * right,
                ast.Div: lambda: left / right,
                ast.Pow: lambda: left**right,
            }
            for operation, apply in operations.items():
                if isinstance(node.op, operation):
                    return apply()
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            if node.func.id == "sqrt" and len(node.args) == 1 and not node.keywords:
                return sp.sqrt(convert(node.args[0]))
        raise ValueError("Unsupported mathematical syntax.")

    return convert(syntax)


def parse_latex_math(latex: str) -> sp.Expr:
    return parse_latex_math_detail(latex).expression


def parse_latex_math_detail(latex: str) -> ParsedLatexMath:
    normalized = latex_to_python(latex).strip()
    normalized = re.sub(r"(?<=\d)(?=[A-Za-z(])", "*", normalized)
    normalized = re.sub(r"(?<=[A-Za-z)])(?=\d|\()", "*", normalized)
    if normalized.count("=") > 1:
        raise ValueError("Only one equality per step is supported.")
    if "=" in normalized:
        left, right = normalized.split("=", 1)
        return ParsedLatexMath(
            sp.simplify(
                _safe_sympy_expression(left.strip())
                - _safe_sympy_expression(right.strip())
            ),
            "equation",
        )
    return ParsedLatexMath(
        sp.simplify(_safe_sympy_expression(normalized)),
        "expression",
    )


def _equivalent(
    previous: sp.Expr,
    current: sp.Expr,
    previous_kind: Literal["expression", "equation"] = "expression",
    current_kind: Literal["expression", "equation"] = "expression",
) -> bool:
    if previous_kind != current_kind:
        return False

    difference = sp.simplify(previous - current)
    if difference == 0:
        return True
    if previous_kind == "expression":
        return False
    if previous == 0 or current == 0:
        return previous == 0 and current == 0

    ratio = sp.simplify(previous / current) if current != 0 else None
    return bool(ratio is not None and not ratio.free_symbols and ratio != 0)


def error_hypotheses(previous: str, current: str) -> list[str]:
    left = previous.replace(" ", "")
    right = current.replace(" ", "")
    hypotheses: list[str] = []
    if re.search(r"[+-]\d", left) and re.search(r"[+-]\d", right):
        if left.replace("+", "§").replace("-", "+").replace("§", "-") == right:
            hypotheses.append("possible_sign_flip")
    if len(re.findall(r"[a-zA-Z]", left)) > len(re.findall(r"[a-zA-Z]", right)):
        hypotheses.append("possible_dropped_term")
    if "*" in left and ("+" in right or "-" in right):
        hypotheses.append("possible_distribution_error")
    if any(operator in left for operator in ("+", "-", "*", "/")):
        hypotheses.append("possible_wrong_operation_or_arithmetic_slip")
    return hypotheses or ["possible_unclassified_algebraic_step_error"]


def verify_steps(lines: list[dict]) -> tuple[list[VerifiedStep], str | None]:
    parsed: list[ParsedLatexMath | None] = []
    line_status: list[VerifiedStep] = []
    first_invalid: str | None = None

    for index, line in enumerate(lines):
        line_id = line["line_id"]
        latex = line["latex"]
        confidence = line.get("confidence")
        confirmed = bool(line.get("confirmed", False))
        if not confirmed:
            parsed.append(None)
            line_status.append(
                VerifiedStep(
                    line_id,
                    latex,
                    "unverifiable",
                    "Confirm or edit this transcription before step verification.",
                    [],
                )
            )
            continue
        if confidence is not None and confidence < 0.65:
            parsed.append(None)
            line_status.append(
                VerifiedStep(
                    line_id,
                    latex,
                    "unverifiable",
                    "OCR confidence is low; edit and confirm this line before verification.",
                    [],
                )
            )
            continue
        try:
            parsed_math = parse_latex_math_detail(latex)
        except (ValueError, SyntaxError, TypeError, ZeroDivisionError):
            parsed.append(None)
            line_status.append(
                VerifiedStep(
                    line_id,
                    latex,
                    "unverifiable",
                    "This line could not be safely parsed as supported mathematics.",
                    [],
                )
            )
            continue
        parsed.append(parsed_math)
        if index == 0 or parsed[index - 1] is None:
            line_status.append(
                VerifiedStep(
                    line_id,
                    latex,
                    "unverifiable",
                    "There is no verifiable preceding step for comparison.",
                    [],
                )
            )
            continue
        previous = parsed[index - 1]
        if previous is not None and _equivalent(
            previous.expression,
            parsed_math.expression,
            previous.kind,
            parsed_math.kind,
        ):
            line_status.append(
                VerifiedStep(
                    line_id,
                    latex,
                    "valid",
                    "This step is algebraically equivalent to the preceding step.",
                    [],
                )
            )
        else:
            hypotheses = error_hypotheses(lines[index - 1]["latex"], latex)
            if first_invalid is None:
                first_invalid = line_id
            line_status.append(
                VerifiedStep(
                    line_id,
                    latex,
                    "invalid",
                    "This step does not appear equivalent to the preceding step.",
                    hypotheses,
                )
            )
    return line_status, first_invalid
