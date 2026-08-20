"""Deterministic arithmetic and date deltas.

Harness rule #5: model prose is never trusted for arithmetic or date maths
(validated finding #7), so everything numeric routes through here.
"""
from __future__ import annotations

import ast
import datetime as dt
import math
import operator
import re

from .fs_tools import ToolError

_BINOPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}
_UNARY = {ast.UAdd: operator.pos, ast.USub: operator.neg}

_FUNCS = {
    "abs": abs, "round": round, "min": min, "max": max, "sum": sum,
    "sqrt": math.sqrt, "floor": math.floor, "ceil": math.ceil,
    "log": math.log, "log10": math.log10, "exp": math.exp,
    "sin": math.sin, "cos": math.cos, "tan": math.tan,
}
_CONSTS = {"pi": math.pi, "e": math.e, "tau": math.tau}


def _eval(node):
    if isinstance(node, ast.Expression):
        return _eval(node.body)
    if isinstance(node, ast.Constant):
        if isinstance(node.value, (int, float)):
            return node.value
        raise ToolError("only numeric literals are allowed")
    if isinstance(node, ast.BinOp) and type(node.op) in _BINOPS:
        return _BINOPS[type(node.op)](_eval(node.left), _eval(node.right))
    if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY:
        return _UNARY[type(node.op)](_eval(node.operand))
    if isinstance(node, ast.Name) and node.id in _CONSTS:
        return _CONSTS[node.id]
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in _FUNCS:
        return _FUNCS[node.func.id](*[_eval(a) for a in node.args])
    if isinstance(node, (ast.List, ast.Tuple)):
        return [_eval(el) for el in node.elts]
    raise ToolError("unsupported expression")


_DATE_DELTA = re.compile(
    r"^\s*(\d{4}-\d{2}-\d{2})\s*([+-])\s*(\d+)\s*(day|days|week|weeks)\s*$", re.I
)
_DATE_DIFF = re.compile(r"^\s*(\d{4}-\d{2}-\d{2})\s*-\s*(\d{4}-\d{2}-\d{2})\s*$")


def calculate(args: dict) -> dict:
    expr = (args.get("expression") or "").strip()
    if not expr:
        raise ToolError("calculate requires 'expression'")

    if m := _DATE_DIFF.match(expr):
        a = dt.date.fromisoformat(m.group(1))
        b = dt.date.fromisoformat(m.group(2))
        return {"expression": expr, "result": (a - b).days, "unit": "days"}

    if m := _DATE_DELTA.match(expr):
        base = dt.date.fromisoformat(m.group(1))
        n = int(m.group(3)) * (7 if m.group(4).lower().startswith("week") else 1)
        result = base + dt.timedelta(days=n if m.group(2) == "+" else -n)
        return {"expression": expr, "result": result.isoformat(), "unit": "date"}

    if expr.lower() in {"today", "now", "today()"}:
        return {"expression": expr, "result": dt.date.today().isoformat(), "unit": "date"}

    try:
        tree = ast.parse(expr, mode="eval")
    except SyntaxError as exc:
        raise ToolError(f"could not parse expression: {exc.msg}")
    value = _eval(tree)
    if isinstance(value, float) and value.is_integer():
        value = int(value)
    return {"expression": expr, "result": value}
