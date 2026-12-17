"""Тесты русской типографики (A4d): дроби, NBSP, кавычки-ёлочки в метриках."""
from vision_bench.evaluation.exact_match import (extract_numbers, norm_text,
                                                 parse_number)
from vision_bench.evaluation.evaluate import fact_present


def test_parse_number_vulgar_fractions():
    assert parse_number("½") == 0.5
    assert parse_number("¼") == 0.25
    assert parse_number("¾") == 0.75
    assert parse_number("1\u20442") == 0.5  # fraction slash после NFKC


def test_parse_number_ascii_fraction():
    assert parse_number("1/2") == 0.5
    assert parse_number("3/4") == 0.75


def test_parse_number_nbsp_thousands():
    assert parse_number("1\u00a0234\u00a0567") == 1234567
    assert parse_number("12 345") == 12345


def test_extract_numbers_includes_fractions():
    nums = extract_numbers("скидка 1/2 цены, премия ¼ фонда")
    assert 0.5 in nums
    assert 0.25 in nums


def test_extract_numbers_does_not_glue_dates():
    """Даты/числа с двумя слэшами не должны схлопываться в мусор."""
    nums = extract_numbers("документ 12/05/2024 от склада 12 345")
    assert 12345 in nums


def test_norm_text_fraction_consistency():
    """"¼" и "1/4" нормализуются одинаково (текстовая presence-метрика)."""
    assert norm_text("¼") == norm_text("1/4")
    assert norm_text("½") == norm_text("1/2")


def test_fact_present_fraction_numeric():
    assert fact_present("½", "numeric", "скидка: 1/2 цены") == 1
    assert fact_present("½", "numeric", "скидка: ½ цены") == 1
    assert fact_present("½", "numeric", "скидка: 1/3 цены") == 0


def test_fact_present_fraction_text():
    assert fact_present("¼", "text", "скидка 1/4 цены") == 1
    assert fact_present("¼", "text", "скидка ¼ цены") == 1


def test_fact_present_nbsp_vs_regular_space():
    """Эталон с NBSP против ответа с обычными пробелами и наоборот."""
    assert fact_present("1\u00a0234\u00a0567", "numeric",
                        "выручка 1 234 567 руб") == 1
    assert fact_present("1 234 567", "numeric",
                        "выручка 1\u00a0234\u00a0567 руб") == 1


def test_fact_present_yo_and_quotes():
    assert fact_present("приёмка завершена", "text",
                        "статус: «приёмка завершена», объём согласован") == 1
