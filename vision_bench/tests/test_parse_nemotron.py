"""Тесты parse_nemotron: парсинг <predict_*> тегов в markdown."""
import pytest

from vision_bench.parse_nemotron import (
    is_nemotron_format,
    parse_nemotron_output,
)


def test_parse_standard_format():
    """Стандартный формат: <s><s><predict_*> ... <end>."""
    raw = (
        "<s><s><predict_bbox><predict_classes><output_markdown>"
        "<predict_text_in_pic>\n"
        "# Заголовок\n\n"
        "Таблица:\n\n"
        "| Показатель | Значение |\n"
        "|---|---|\n"
        "| Выручка | 1 234 567 |\n"
        "<end>"
    )
    result = parse_nemotron_output(raw)
    assert result.startswith("# Заголовок")
    assert "| Выручка | 1 234 567 |" in result
    assert "<s>" not in result
    assert "<end>" not in result


def test_parse_no_footer():
    """Без <end> в конце."""
    raw = (
        "<s><s><predict_bbox><predict_classes><output_markdown>"
        "<predict_text_in_pic>\n"
        "Просто текст"
    )
    result = parse_nemotron_output(raw)
    assert result == "Просто текст"


def test_parse_already_markdown():
    """Модель вернула markdown напрямую (без тегов)."""
    raw = "# Заголовок\n\nТекст\n\n| A | B |"
    result = parse_nemotron_output(raw)
    assert result == raw


def test_parse_empty():
    """Пустой ответ."""
    assert parse_nemotron_output("") == ""
    assert parse_nemotron_output(None) == ""


def test_is_nemotron_format_true():
    raw = "<s><s><predict_bbox><predict_classes>"
    assert is_nemotron_format(raw) is True


def test_is_nemotron_format_false():
    raw = "# Markdown без тегов"
    assert is_nemotron_format(raw) is False
