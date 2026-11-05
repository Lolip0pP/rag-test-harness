import unittest

from evaluation.exact_match import (exact, extract_numbers,  # noqa: E402
                                    match_numeric, match_text,
                                    parse_number)


class TestNumericFinalNumber(unittest.TestCase):
    """1.4: numeric — только итоговое число (последнее / после «Ответ:»)."""

    def test_false_positives_9_4_20(self):
        # «9» внутри 19 — не ответ 9
        self.assertEqual(exact("9", "numeric", "Работает 19 человек"), 0)
        # «4» внутри 24 — не ответ 4
        self.assertEqual(exact("4", "numeric", "Всего 24 позиции"), 0)
        # «20» внутри года 2024 — не ответ 20
        self.assertEqual(exact("20", "numeric", "В 2024 году, итого 42"), 0)
        # упоминание 20 в середине — не ответ 20
        self.assertEqual(exact("20", "numeric", "Из 20 позиций 4 подходят"), 0)

    def test_last_number(self):
        self.assertEqual(exact("4", "numeric", "Из 20 позиций 4 подходят"), 1)
        self.assertEqual(
            exact("42 500,5", "numeric", "Итого: 42 500,50 руб."), 1)

    def test_answer_marker(self):
        self.assertEqual(exact("9", "numeric", "19 сотрудников, Ответ: 9"), 1)
        self.assertEqual(exact("9", "numeric", "Answer: 19, Ответ: 9"), 1)
        # маркер без числа — fallback на последнее число ответа
        self.assertEqual(exact("9", "numeric", "Подробности выше: 19"), 0)

    def test_word_not_matched(self):
        # «ответственный» не маркер
        self.assertEqual(
            exact("12", "numeric", "Ответственный менеджер: 12 человек"), 1)


class TestTextNegationAndEnumeration(unittest.TestCase):
    """1.4: text — отрицание и перечисление всех вариантов."""

    def test_negation(self):
        self.assertEqual(
            match_text("код КX-7391", "Кода КX-7391 в документе нет"), 0)
        self.assertEqual(match_text("Да", "Нет, такого нет"), 0)
        self.assertEqual(match_text("Да", "Да, есть"), 1)
        self.assertEqual(
            match_text("отдел Логистика", "Отдел Логистика не указан"), 0)

    def test_enumeration_penalized(self):
        ans = "Отделы: Продажи, Логистика, Сервис, Закупки"
        self.assertEqual(match_text("Закупки", ans), 0)
        self.assertEqual(
            match_text("Закупки", "Наибольший отдел — Закупки"), 1)

    def test_plain_match(self):
        self.assertEqual(match_text("LGT-04", "Код — LGT-04."), 1)
        self.assertEqual(match_text("LGT-04", "Код другой: PRD-11"), 0)


class TestNumberParsing(unittest.TestCase):
    def test_zero_point_is_decimal(self):
        # '0.874' — десятичное, НЕ тысячное (12.03.2026, PDF-S6-F1)
        self.assertAlmostEqual(parse_number("0.874"), 0.874)
        self.assertAlmostEqual(parse_number("0,874"), 0.874)
        self.assertAlmostEqual(parse_number("1.234"), 1234)  # тысячное

    def test_numbers_do_not_span_lines(self):
        # табличные числа на соседних строках не склеиваются
        # (12.03.2026, PDF-S6: "2024\n0,874" -> два числа)
        nums = extract_numbers("итого 2024\n0,874\n2023")
        self.assertIn(2024, nums)
        self.assertAlmostEqual(nums[1], 0.874)
        self.assertIn(2023, nums)
        self.assertEqual(len(nums), 3)

    def test_space_thousands(self):
        self.assertAlmostEqual(extract_numbers("89 345 670 руб.")[-1],
                               89345670)


if __name__ == "__main__":
    unittest.main()
