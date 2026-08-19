from src.evaluate import extract_answer, score


def test_extract_answer_takes_last_line():
    text = "Let me think.\nANSWER: 42\nWait, actually:\nANSWER: 150"
    assert extract_answer(text) == "150"


def test_extract_answer_missing():
    assert extract_answer("I am not sure about this one.") is None


def test_score_exact_case_insensitive():
    task = {"expected": {"type": "exact", "value": "Thursday"}}
    assert score(task, "thursday")
    assert not score(task, "Friday")


def test_score_numeric_with_formatting():
    task = {"expected": {"type": "numeric", "value": 1500.40}}
    assert score(task, "1,500.40 EUR")
    assert score(task, "1500.4")
    assert not score(task, "1500.39")


def test_score_contains():
    task = {"expected": {"type": "contains", "value": "K. Ibarra"}}
    assert score(task, "The owner is K. Ibarra (QA)")


def test_score_none_answer_fails():
    task = {"expected": {"type": "exact", "value": "x"}}
    assert not score(task, None)
