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


# --- M1: зачистка координатных/классовых токенов -----------------------------

def test_strip_coord_tokens_standard():
    """Построчные <x_..><y_..><class_..> удаляются, текст и таблица остаются."""
    raw = (
        "<s><s><predict_bbox><predict_classes><output_markdown>"
        "<predict_text_in_pic>\n"
        "<x_0.2666><y_0.0945>**Заголовок V3-S1**<x_0.7285><y_0.1187><class_Title>\n"
        "\n"
        "<x_0.125><y_0.143>Факты в таблице.<x_0.8><y_0.1586><class_Text>\n"
        "\n"
        "| Выручка | 1 234 567 | 987 654 |\n"
        "<end>"
    )
    result = parse_nemotron_output(raw)
    # координатный/классовый мусор исчез
    assert "<x_" not in result
    assert "<y_" not in result
    assert "<class_" not in result
    # содержимое сохранено
    assert "**Заголовок V3-S1**" in result
    assert "Факты в таблице." in result
    assert "| Выручка | 1 234 567 | 987 654 |" in result


def test_strip_coord_tokens_fixes_false_miss():
    """Реальный случай EXT-feec9053-F1: после зачистки substring-матч проходит."""
    from vision_bench.evaluation.exact_match import norm_text
    raw = (
        "<s><s><predict_bbox><predict_classes><output_markdown>"
        "<predict_text_in_pic>\n"
        "<x_0.0361><y_0.032>116 Integrated Annual Report 2023-24 Marico "
        "Limited<x_0.1924><y_0.0602><class_Page-header>\n"
        "\n"
        "<x_0.749><y_0.0336>Corporate Overview Statutory Reports Financial "
        "Statements | 117<x_0.9619><y_0.0555><class_Page-header>"
    )
    cleaned = parse_nemotron_output(raw)
    expected = ("116\nIntegrated Annual Report 2023-24\nMarico Limited\n"
                "Corporate Overview Statutory Reports Financial Statements\n117")
    # до фикса: False (координатный мусор между блоками); после — True
    assert norm_text(expected) in norm_text(cleaned)


def test_strip_coord_tokens_keeps_legit_angle_brackets():
    """Не ломаем валидный markdown/LaTeX с <> и \\begin{tabular}."""
    raw = ("\\begin{tabular}{cc}\n"
           "A & B \\\\\n"
           "\\end{tabular}\n"
           "x < y и y > x")
    assert parse_nemotron_output(raw) == raw
