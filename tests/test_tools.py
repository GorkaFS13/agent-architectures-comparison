from src.tools import calculator, execute_tool


def test_calculator_exact_big_multiplication():
    assert calculator("847293 * 652187") == "552593479791"


def test_calculator_sqrt_and_float_collapse():
    assert calculator("sqrt(98585041)") == "9929"


def test_calculator_rejects_code_injection():
    result = execute_tool("calculator", {"expression": "__import__('os').system('id')"})
    assert result.startswith("ERROR:")


def test_calculator_rejects_names():
    result = execute_tool("calculator", {"expression": "x + 1"})
    assert result.startswith("ERROR:")


def test_date_info_weekday():
    assert "Thursday" in execute_tool("date_info", {"day": "1994-03-17"})


def test_days_between():
    assert execute_tool("days_between", {"start": "2023-11-28", "end": "2026-02-14"}) == "809"


def test_sha256():
    assert execute_tool("sha256", {"text": "agent"}).startswith("d4f0bc5a")


def test_unknown_tool_and_bad_args_return_errors():
    assert execute_tool("nope", {}).startswith("ERROR:")
    assert execute_tool("date_info", {"day": "not-a-date"}).startswith("ERROR:")
