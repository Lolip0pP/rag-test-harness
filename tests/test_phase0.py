"""Unit-тесты фазы 0: исходы (D1), метрики (D2), токены (D3).

Запуск:  python -m unittest discover -s tests -v
"""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from evaluation.rubric import (classify, composite, is_correct, judge_avg,  # noqa: E402
                               looks_abstain)
from evaluation.stats import mode_summary, wilson_ci  # noqa: E402
import polars as pl  # noqa: E402


class TestJudgeAvgD1(unittest.TestCase):
    """D1: judge_avg/composite не падают на None-поля (out_of_context)."""

    def test_none_fields(self):
        self.assertAlmostEqual(judge_avg({"accuracy": None,
                                          "completeness": None,
                                          "no_halluc": None}), 0.0)

    def test_partial_none(self):
        self.assertAlmostEqual(
            judge_avg({"accuracy": 1, "completeness": None,
                       "no_halluc": 0.5}), 0.5)

    def test_composite_with_none_judge(self):
        c = composite("numeric", 1, {"accuracy": None, "completeness": None,
                                     "no_halluc": None, "verdict": "fail"})
        self.assertIsInstance(c, float)


class TestClassify(unittest.TestCase):
    """D1/D2: любой статус — это исход, а не пропуск."""

    def test_out_of_context_row(self):
        rec = {"status": "out_of_context", "answer": ""}
        self.assertEqual(classify(rec, None, None), "out_of_context")
        self.assertEqual(is_correct(classify(rec, None, None)), 0)

    def test_error_row(self):
        rec = {"status": "error", "error": "HTTP 500: boom", "answer": ""}
        self.assertEqual(classify(rec, None, None), "error")

    def test_timeout_row(self):
        rec = {"status": "error",
               "error": "hard_timeout: wall-clock 180 s exceeded",
               "answer": ""}
        self.assertEqual(classify(rec, None, None), "timeout")

    def test_correct_exact(self):
        rec = {"status": "ok", "answer": "Ответ: 1 245 678"}
        self.assertEqual(classify(rec, 1, None), "correct")
        self.assertEqual(is_correct("correct"), 1)

    def test_correct_judge(self):
        rec = {"status": "ok", "answer": "См. раздел 4"}
        j = {"verdict": "correct"}
        self.assertEqual(classify(rec, None, j), "correct")

    def test_wrong(self):
        rec = {"status": "ok", "answer": "Девять"}
        self.assertEqual(classify(rec, 0, {"verdict": "wrong"}), "wrong")

    def test_abstain_heuristic(self):
        rec = {"status": "ok",
               "answer": "В документе нет информации об этом показателе."}
        self.assertEqual(classify(rec, None, None), "abstain")
        self.assertTrue(looks_abstain("Не могу ответить на этот вопрос."))
        self.assertFalse(looks_abstain("Ответ: 42"))

    def test_abstain_final_marker(self):
        # 12.03.2026: отказ определяем по тексту ПОСЛЕ последнего «Ответ:»,
        # даже если вступление длинное (реальные ответы из R2)
        a = ("В предоставленных фрагментах документа отсутствует информация "
             "о номинальной температуре закалки. В тексте упоминается этап "
             "«Закалка» в схеме А-1, однако конкретные температурные "
             "параметры не приведены.\n\nОтвет: информации недостаточно")
        self.assertTrue(looks_abstain(a))
        rec = {"status": "ok", "answer": a}
        self.assertEqual(classify(rec, 0, None), "abstain")
        # нормальный длинный ответ с маркером — не отказ
        b = ("В документе указано много деталей о бюджете, расходах и "
             "квартальной динамике по филиалам, включая примечания и "
             "ограничения по методологии расчёта показателей.\n\n"
             "Ответ: 4 512 890 000 руб.")
        self.assertFalse(looks_abstain(b))
        # «данные отсутствуют» без маркера
        self.assertTrue(looks_abstain("Данные отсутствуют."))


class TestStats(unittest.TestCase):
    """D2: accuracy_all считает все не-correct как 0, null не теряются."""

    def _df(self):
        rows = [
            # full: 1 correct, 1 out_of_context (ранее выпадал из среднего)
            {"mode": "full_context", "outcome": "correct", "correct": 1,
             "composite": 1.0, "latency_ms": 100},
            {"mode": "full_context", "outcome": "out_of_context",
             "correct": 0, "composite": None, "latency_ms": 180000},
            {"mode": "full_context", "outcome": "timeout", "correct": 0,
             "composite": None, "latency_ms": 180000},
            {"mode": "full_context", "outcome": "abstain", "correct": 0,
             "composite": None, "latency_ms": 50},
            # rag: 2 correct, 1 wrong, 1 error
            {"mode": "rag_hybrid", "outcome": "correct", "correct": 1,
             "composite": 0.9, "latency_ms": 120},
            {"mode": "rag_hybrid", "outcome": "correct", "correct": 1,
             "composite": 0.8, "latency_ms": 130},
            {"mode": "rag_hybrid", "outcome": "wrong", "correct": 0,
             "composite": 0.3, "latency_ms": 110},
            {"mode": "rag_hybrid", "outcome": "error", "correct": 0,
             "composite": None, "latency_ms": 200},
        ]
        return pl.DataFrame(rows)

    def test_accuracy_all(self):
        s = {r["mode"]: r for r in mode_summary(self._df())}
        self.assertEqual(s["full_context"]["n_total"], 4)
        self.assertAlmostEqual(s["full_context"]["accuracy_all"], 0.25)
        self.assertEqual(s["rag_hybrid"]["n_total"], 4)
        self.assertAlmostEqual(s["rag_hybrid"]["accuracy_all"], 0.5)

    def test_rates(self):
        s = {r["mode"]: r for r in mode_summary(self._df())}
        # rag: отвечали 3 (2 correct + 1 wrong), 2 из них correct
        self.assertAlmostEqual(s["rag_hybrid"]["answered_rate"], 0.75)
        self.assertAlmostEqual(s["rag_hybrid"]["acc_given_answered"], 2 / 3,
                               places=3)
        self.assertAlmostEqual(s["rag_hybrid"]["abstain_rate"], 0.0)
        self.assertAlmostEqual(s["rag_hybrid"]["wrong_rate"], 0.25)
        self.assertAlmostEqual(s["full_context"]["abstain_rate"], 0.25)
        # CI — интервал
        lo, hi = s["rag_hybrid"]["accuracy_all_ci95"]
        self.assertLessEqual(lo, 0.5)
        self.assertGreaterEqual(hi, 0.5)

    def test_wilson(self):
        lo, hi = wilson_ci(1, 1)
        self.assertAlmostEqual(lo, 0.2066, places=3)
        self.assertAlmostEqual(hi, 1.0, places=3)
        lo, hi = wilson_ci(0, 1)
        self.assertAlmostEqual(lo, 0.0, places=3)
        self.assertAlmostEqual(hi, 0.7934, places=3)
        self.assertEqual(wilson_ci(0, 0), (None, None))


class TestTokenizer(unittest.TestCase):
    def test_empty(self):
        from client.tokenizer import estimate_tokens
        self.assertEqual(estimate_tokens(""), (0, "empty"))

    def test_estimates(self):
        from client.tokenizer import estimate_tokens
        n, method = estimate_tokens("абвгд" * 100)
        self.assertGreater(n, 0)
        self.assertIn(method.split(" ")[0],
                      ("chars_per_token", "autotokenizer", "chars"))

    def test_fallback(self):
        import client.tokenizer as tk
        old_th, old_limits = tk._th, __import__("config")._LIMITS
        tk._th = False  # AutoTokenizer недоступен
        __import__("config")._LIMITS = {}  # калибровки нет
        try:
            n, method = tk.estimate_tokens("абвгд" * 100)
        finally:
            tk._th, __import__("config")._LIMITS = old_th, old_limits
        self.assertGreater(n, 0)
        self.assertEqual(method, "chars/2.5 (fallback)")


if __name__ == "__main__":
    unittest.main()
