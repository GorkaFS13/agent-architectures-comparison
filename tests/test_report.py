import json

from src.report import build_table


def _write_result(tmp_path, approach, accuracy, passed):
    data = {
        "approach": approach, "provider": "anthropic:claude-opus-5",
        "summary": {
            "total": 15, "passed": passed, "accuracy": accuracy,
            "mean_latency_s": 2.5, "total_tokens": 12345, "total_llm_calls": 15,
            "by_category": {
                "extraction": {"passed": 5, "total": 5},
                "reasoning": {"passed": 4, "total": 5},
                "tool_use": {"passed": passed - 9, "total": 5},
            },
        },
        "tasks": [],
    }
    path = tmp_path / f"{approach}-anthropic.json"
    path.write_text(json.dumps(data))
    return path


def test_table_orders_approaches_and_formats_cells(tmp_path):
    files = [
        _write_result(tmp_path, "single-agent", 14 / 15, 14),
        _write_result(tmp_path, "prompting", 11 / 15, 11),
    ]
    table = build_table(files)
    lines = table.splitlines()
    assert lines[2].startswith("| prompting |")      # ordered despite input order
    assert lines[3].startswith("| single-agent |")
    assert "| 93% |" in lines[3]
    assert "| 12,345 |" in lines[3]
    assert "| 5/5 |" in lines[3]
