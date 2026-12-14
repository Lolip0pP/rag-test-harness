"""Тесты presence-метрики (extraction содержит факт?)."""
from vision_bench.evaluation.evaluate import fact_present


def test_numeric_present():
    assert fact_present("1 234 567", "numeric", "| Выручка | 1 234 567 | 987 654 |") == 1
    assert fact_present("456 789", "numeric", "EBITDA & 456 789 & 345 678") == 1


def test_numeric_absent():
    assert fact_present("999 999", "numeric", "| Выручка | 1 234 567 |") == 0
    assert fact_present("1 234 567", "numeric", "нет данных") == 0


def test_numeric_not_final_only():
    """Эталон НЕ обязан быть последним числом (в отличие от RAG-харнесса)."""
    ans = "Выручка 1 234 567, EBITDA 456 789, прибыль 123 456"
    assert fact_present("1 234 567", "numeric", ans) == 1
    assert fact_present("456 789", "numeric", ans) == 1


def test_text_present():
    assert fact_present("V3KX7291", "text", "Код доступа: V3KX7291") == 1
    assert fact_present("+15%", "text", "Центр: 456 789, рост +15%") == 1


def test_text_absent():
    assert fact_present("V3KX7291", "text", "Код: V3KX7292") == 0


def test_empty():
    assert fact_present("", "text", "что-то") == 0
    assert fact_present("123", "numeric", "") == 0
