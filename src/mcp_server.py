"""MCP server exposing the benchmark tools to any MCP client.

The tool implementations are the exact same functions the agents use
(src/tools.py) — one source of truth, covered by the same tests.

Run over stdio:
    python -m src.mcp_server

Add to Claude Code:
    claude mcp add agent-tools -- python -m src.mcp_server
"""

from __future__ import annotations

from mcp.server import MCPServer

from . import tools

mcp = MCPServer("agent-tools")


@mcp.tool()
def calculator(expression: str) -> str:
    """Evaluate an arithmetic expression exactly. Supports + - * / // % **,
    parentheses and the functions sqrt(x), abs(x), round(x)."""
    return tools.calculator(expression)


@mcp.tool()
def date_info(day: str) -> str:
    """Weekday and ISO week for a calendar date (YYYY-MM-DD)."""
    return tools.date_info(day)


@mcp.tool()
def days_between(start: str, end: str) -> str:
    """Days from start date (exclusive) to end date (inclusive), YYYY-MM-DD."""
    return tools.days_between(start, end)


@mcp.tool()
def sha256(text: str) -> str:
    """SHA-256 hash of a UTF-8 string, as lowercase hex."""
    return tools.sha256(text)


if __name__ == "__main__":
    mcp.run()
