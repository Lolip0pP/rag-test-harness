"""Тесты page-scoped вопросов (реальные многостраничные документы)."""
from vision_bench.runner import questions_for_page

QS = [
    {"question_id": "ALL", "expected": "x", "q_type": "text"},
    {"question_id": "P1", "expected": "y", "q_type": "text", "page": 1},
    {"question_id": "P101", "expected": "z", "q_type": "text", "page": 101},
]


def _ids(page):
    return [q["question_id"] for q in questions_for_page(QS, page)]


def test_file_level_question_on_every_page():
    assert "ALL" in _ids(1)
    assert "ALL" in _ids(5)
    assert "ALL" in _ids(101)


def test_page_scoped_question_only_on_its_page():
    assert _ids(1) == ["ALL", "P1"]
    assert _ids(101) == ["ALL", "P101"]
    assert _ids(5) == ["ALL"]
    assert _ids(2) == ["ALL"]


def test_backward_compatible_empty_questions():
    assert questions_for_page([], 1) == []
