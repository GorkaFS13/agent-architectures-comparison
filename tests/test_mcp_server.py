import asyncio

from src.mcp_server import mcp


def test_mcp_exposes_all_four_tools():
    tools = asyncio.run(mcp.list_tools())
    assert {t.name for t in tools} == {"calculator", "date_info", "days_between", "sha256"}


def test_mcp_tool_call_matches_local_implementation():
    result = asyncio.run(mcp.call_tool("calculator", {"expression": "847293 * 652187"}))
    assert not result.is_error
    texts = [block.text for block in result.content if block.type == "text"]
    assert texts == ["552593479791"]
