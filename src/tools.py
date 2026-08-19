"""Tools available to agent approaches.

Each tool is pure, deterministic and returns a string. Errors are returned as
'ERROR: ...' strings (never raised) so the agent can read them and retry.
"""

from __future__ import annotations

import ast
import hashlib
import math
import operator
from datetime import date

_BIN_OPS = {
    ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
    ast.Div: operator.truediv, ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod, ast.Pow: operator.pow,
}
_UNARY_OPS = {ast.USub: operator.neg, ast.UAdd: operator.pos}
_FUNCTIONS = {"sqrt": math.sqrt, "abs": abs, "round": round}


def _eval_node(node: ast.AST) -> float:
    # AST whitelist instead of eval(): the expression comes from an LLM
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _BIN_OPS:
        return _BIN_OPS[type(node.op)](_eval_node(node.left), _eval_node(node.right))
    if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY_OPS:
        return _UNARY_OPS[type(node.op)](_eval_node(node.operand))
    if (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
            and node.func.id in _FUNCTIONS and not node.keywords):
        return _FUNCTIONS[node.func.id](*[_eval_node(arg) for arg in node.args])
    raise ValueError(f"Unsupported expression element: {ast.dump(node)[:60]}")


def calculator(expression: str) -> str:
    value = _eval_node(ast.parse(expression, mode="eval").body)
    if isinstance(value, float) and value.is_integer():
        value = int(value)
    return str(value)


def date_info(day: str) -> str:
    parsed = date.fromisoformat(day)
    return f"{day} is a {parsed.strftime('%A')} (ISO week {parsed.isocalendar()[1]})"


def days_between(start: str, end: str) -> str:
    return str((date.fromisoformat(end) - date.fromisoformat(start)).days)


def sha256(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


TOOLS = [
    {
        "name": "calculator",
        "description": (
            "Evaluate an arithmetic expression exactly. Supports + - * / // % ** "
            "parentheses and the functions sqrt(x), abs(x), round(x). "
            "Use this for any non-trivial arithmetic instead of computing mentally."
        ),
        "input_schema": {
            "type": "object",
            "properties": {"expression": {"type": "string", "description": "e.g. '847293 * 652187'"}},
            "required": ["expression"],
        },
        "fn": calculator,
    },
    {
        "name": "date_info",
        "description": "Get the weekday and ISO week for a calendar date.",
        "input_schema": {
            "type": "object",
            "properties": {"day": {"type": "string", "description": "Date in YYYY-MM-DD format"}},
            "required": ["day"],
        },
        "fn": date_info,
    },
    {
        "name": "days_between",
        "description": "Number of days from start date (exclusive) to end date (inclusive).",
        "input_schema": {
            "type": "object",
            "properties": {
                "start": {"type": "string", "description": "YYYY-MM-DD"},
                "end": {"type": "string", "description": "YYYY-MM-DD"},
            },
            "required": ["start", "end"],
        },
        "fn": days_between,
    },
    {
        "name": "sha256",
        "description": "SHA-256 hash of a UTF-8 string, as lowercase hex.",
        "input_schema": {
            "type": "object",
            "properties": {"text": {"type": "string"}},
            "required": ["text"],
        },
        "fn": sha256,
    },
]

_BY_NAME = {tool["name"]: tool for tool in TOOLS}


def execute_tool(name: str, arguments: dict) -> str:
    tool = _BY_NAME.get(name)
    if tool is None:
        return f"ERROR: unknown tool '{name}'"
    try:
        return tool["fn"](**arguments)
    except Exception as exc:
        return f"ERROR: {type(exc).__name__}: {exc}"
