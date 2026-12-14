"""Тесты exact_match (numeric/text)."""
from vision_bench.evaluation.exact_match import exact, match_numeric, match_text, parse_number


def test_parse_number_ru():
    assert parse_number("1 234 567") == 1234567
    assert parse_number("456 789") == 456789


def test_parse_number_comma():
    assert parse_number("12,5") == 12.5
    assert parse_number("1.234") == 1234.0  # thousand separator
    assert parse_number("0.874") == 0.874  # decimal


def test_match_numeric():
    assert match_numeric("1 234 567", "Ответ: 1 234 567") is True
    assert match_numeric("1 234 567", "Выручка составила 1234567") is True
    assert match_numeric("1 234 567", "456 789") is False
    assert match_numeric("456 789", "нет данных") is False


def test_match_text():
    assert match_text("V3KX7291", "Код: V3KX7291") is True
    assert match_text("V3KX7291", "Код: V3KX7292") is False
    assert match_text("+15%", "Рост: +15%") is True


def test_exact_numeric():
    assert exact("1 234 567", "numeric", "Ответ: 1 234 567") == 1
    assert exact("1 234 567", "numeric", "456 789") == 0


def test_exact_text():
    assert exact("V3KX7291", "text", "Код: V3KX7291") == 1
    assert exact("V3KX7291", "text", "Код: V3KX7292") == 0


def test_exact_none():
    assert exact(None, "text", "ответ") is None
    assert exact("123", "none", "123") is None
    assert exact("123", "numeric", "") is None
