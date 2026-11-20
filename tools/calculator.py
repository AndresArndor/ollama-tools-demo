"""Bounded arithmetic evaluator; it never executes Python code."""

import ast
import math
import operator

MAX_EXPRESSION_CHARS = 500
MAX_AST_NODES = 100
MAX_DEPTH = 30
MAX_EXPONENT = 1000
MAX_INTEGER_BITS = 4096

SCHEMA = {
    "type": "function",
    "function": {
        "name": "calculator",
        "description": "Safely evaluates bounded numeric arithmetic.",
        "parameters": {
            "type": "object",
            "properties": {"expression": {"type": "string"}},
            "required": ["expression"],
            "additionalProperties": False,
        },
    },
}

_BINARY = {
    ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
    ast.Div: operator.truediv, ast.Mod: operator.mod,
}
_UNARY = {ast.USub: operator.neg, ast.UAdd: operator.pos}


def _check_result(value):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError("result is not numeric")
    if isinstance(value, int) and value.bit_length() > MAX_INTEGER_BITS:
        raise ValueError("integer result is too large")
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError("result is not finite")
    return value


def _safe_eval(node, depth=0):
    if depth > MAX_DEPTH:
        raise ValueError("expression is nested too deeply")
    if isinstance(node, ast.Constant):
        if isinstance(node.value, bool) or not isinstance(node.value, (int, float)):
            raise ValueError("only numeric constants are allowed")
        return _check_result(node.value)
    if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY:
        return _check_result(_UNARY[type(node.op)](_safe_eval(node.operand, depth + 1)))
    if isinstance(node, ast.BinOp):
        left = _safe_eval(node.left, depth + 1)
        right = _safe_eval(node.right, depth + 1)
        if isinstance(node.op, ast.Pow):
            if abs(right) > MAX_EXPONENT:
                raise ValueError(f"exponent magnitude exceeds {MAX_EXPONENT}")
            result = operator.pow(left, right)
        elif type(node.op) in _BINARY:
            result = _BINARY[type(node.op)](left, right)
        else:
            raise ValueError(f"operation {type(node.op).__name__} is not allowed")
        return _check_result(result)
    raise ValueError(f"element {type(node).__name__} is not allowed")


def execute(expression: str = "") -> dict:
    if not expression or len(expression) > MAX_EXPRESSION_CHARS:
        return {"ok": False, "error": "expression is empty or too long"}
    try:
        tree = ast.parse(expression, mode="eval")
        if sum(1 for _ in ast.walk(tree)) > MAX_AST_NODES:
            raise ValueError("expression has too many elements")
        return {"ok": True, "expression": expression, "result": _safe_eval(tree.body)}
    except (SyntaxError, ValueError, TypeError, ArithmeticError, OverflowError) as exc:
        return {"ok": False, "expression": expression, "error": str(exc)}
