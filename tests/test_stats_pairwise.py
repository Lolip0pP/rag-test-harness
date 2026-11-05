import unittest

import polars as pl

import evaluation.stats as st
from runner.run import _expected_in_context


class TestContextHit(unittest.TestCase):
    """3.4: эталонный ответ в извлечённом контексте."""

    def test_text_hit(self):
        q = {"expected": "СКЛ-КЗН-17"}
        self.assertEqual(_expected_in_context(q, "Код: СКЛ-КЗН-17."), 1)
        self.assertEqual(_expected_in_context(q, "Код: СКЛ-КЗН-18"), 0)

    def test_number_hit_ignores_separators(self):
        q = {"expected": "1 245 678 руб."}
        self.assertEqual(_expected_in_context(q, "Итого: 1245678"), 1)
        q2 = {"expected": "1245678"}
        self.assertEqual(_expected_in_context(q2, "итого 1 245 678"), 1)

    def test_short_number_not_enough_digits(self):
        q = {"expected": "2024"}
        self.assertEqual(_expected_in_context(q, "заказ 2023"), 0)

    def test_no_expected(self):
        self.assertEqual(_expected_in_context({}, "любой контекст"), 0)


class TestMcNemar(unittest.TestCase):
    """4.2: McNemar + парный bootstrap."""

    def test_no_discordance(self):
        m = st.mcnemar([1, 1, 1], [1, 1, 1])
        self.assertEqual(m["n_disc"], 0)
        self.assertIsNone(m["p_exact"])

    def test_perfect_asymmetry(self):
        # a выигрывает во всех 10 discordant-парах (a=1, b=0) — p мало
        a = [1] * 10
        b = [0] * 10
        m = st.mcnemar(a, b)
        # n01 = a=0,b=1; n10 = a=1,b=0
        self.assertEqual((m["n10"], m["n01"]), (10, 0))
        self.assertLess(m["p_exact"], 0.05)

    def test_no_difference(self):
        a = [1, 1, 0, 0]
        b = [0, 0, 1, 1]
        m = st.mcnemar(a, b)
        self.assertAlmostEqual(m["p_exact"], 1.0)

    def test_bootstrap_ci_order(self):
        a = [1, 1, 1, 0, 1, 0, 1, 1]
        b = [0, 1, 0, 0, 1, 0, 0, 0]
        r = st.paired_bootstrap_diff(a, b, n_boot=500)
        self.assertAlmostEqual(r["diff"], 0.5, places=6)
        self.assertLessEqual(r["ci_lo"], r["diff"] <= r["ci_hi"])

    def test_pairwise_modes_alignment(self):
        df = pl.DataFrame({
            "mode": ["A", "A", "A", "B", "B", "B"],
            "file_id": ["f1", "f1", "f2", "f1", "f1", "f2"],
            "question_id": ["q1", "q2", "q1", "q1", "q2", "q1"],
            "repeat": [1, 1, 1, 1, 1, 1],
            "correct": [1, 1, 0, 1, 0, 0],
        })
        pw = st.pairwise_modes(df)
        self.assertEqual(len(pw), 1)
        row = pw[0]
        self.assertEqual(row["n_paired"], 3)
        # A: (1,1,0) B: (1,0,0) → n10=1, n01=0
        self.assertEqual((row["n10"], row["n01"]), (1, 0))
        self.assertAlmostEqual(row["diff_a_minus_b"], 1 / 3, places=3)


if __name__ == "__main__":
    unittest.main()