"""Тесты корпуса v2: спеки (M1/M2 арифметика, категории), генерация PDF
(факты в тексте, N-темы вне текста), blocklist filler, overlap перефразы."""
import re
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from generation import filler_v2  # noqa: E402
from generation.build_rephrased import lexical_overlap  # noqa: E402
from generation.pdf_generator_v2 import generate_pdf_spec_v2  # noqa: E402
from generation.spec_pdf_v2 import build_v2_specs  # noqa: E402


class TestSpecsV2(unittest.TestCase):
    def setUp(self):
        self.specs = build_v2_specs()

    def test_eight_files_lengths(self):
        self.assertEqual(len(self.specs), 8)
        toks = [s["tokens"] for s in self.specs]
        self.assertEqual(toks, [2000, 8000, 16000, 32000,
                                64000, 96000, 128000, 192000])

    def test_categories_per_file(self):
        for s in self.specs:
            cats = [f["q_type"] for f in s["facts"]]
            self.assertEqual(len(cats), 8, s["id"])
            self.assertEqual(cats.count("L"), 3)
            self.assertEqual(cats.count("M"), 2)
            self.assertEqual(cats.count("N"), 2)
            self.assertEqual(cats.count("G"), 1)
            # глубина иглы: позиции 0.10…0.90 без повторов
            pos = sorted(f["pos"] for f in s["facts"])
            self.assertEqual(len(set(pos)), len(pos))

    def test_multi_hop_arithmetic(self):
        def _f(s):
            return float(s.replace(" ", "").replace(",", "."))

        for s in self.specs:
            fid = s["id"]
            l1 = next(f for f in s["facts"] if f["fact_id"] == f"{fid}-L1")
            l2 = next(f for f in s["facts"] if f["fact_id"] == f"{fid}-L2")
            l3 = next(f for f in s["facts"] if f["fact_id"] == f"{fid}-L3")
            m1 = next(f for f in s["facts"] if f["fact_id"] == f"{fid}-M1")
            m2 = next(f for f in s["facts"] if f["fact_id"] == f"{fid}-M2")
            a, b, e = (_f(f["expected"]) for f in (l1, l3, l2))
            self.assertAlmostEqual(_f(m1["expected"]), a - b,
                                   places=6, msg=fid)
            self.assertAlmostEqual(_f(m2["expected"]), a + e,
                                   places=6, msg=fid)

    def test_values_unique_within_file(self):
        for s in self.specs:
            vals = [f["expected"] for f in s["facts"]
                    if f["expected_type"] == "numeric"]
            self.assertEqual(len(set(vals)), len(vals), s["id"])


class TestFillerV2(unittest.TestCase):
    def test_blocklist_filters_pools(self):
        topics, metrics, acts = filler_v2.safe_pools(["логистика"])
        self.assertTrue(all("логистика" not in t for t in topics))

    def test_paragraph_has_no_blocklist_words(self):
        rng = filler_v2.make_rng(7)
        pools = filler_v2.safe_pools(["роботизации", "дроновую"])
        for _ in range(50):
            p = filler_v2.safe_paragraph(rng, *pools)
            self.assertNotIn("роботизации", p.lower())
            self.assertNotIn("дроновую", p.lower())

    def test_paragraph_has_no_numbers(self):
        rng = filler_v2.make_rng(8)
        pools = filler_v2.safe_pools([])
        for _ in range(50):
            p = filler_v2.safe_paragraph(rng, *pools)
            self.assertNotRegex(p, r"\d")


class TestOverlap(unittest.TestCase):
    def test_same(self):
        self.assertEqual(lexical_overlap("abcde", "abcde"), 1.0)

    def test_disjoint(self):
        self.assertLess(lexical_overlap("выручка за 2024", "прибыль за 2019"), 0.5)


class TestExtractRephrased(unittest.TestCase):
    def test_thinking_trace(self):
        """Thinking-модель цитирует пример формата в рассуждениях —
        нужен ПОСЛЕДНИЙ осмысленный объект, не первый."""
        from generation.build_rephrased import _extract_rephrased
        text = ('Here\'s a thinking process: format is '
                '{"rephrased": "..."} ... final: '
                '{"rephrased": "Какова суммарная выручка корпорации за 2024 год?"}')
        self.assertEqual(
            _extract_rephrased(text),
            "Какова суммарная выручка корпорации за 2024 год?")

    def test_no_json(self):
        from generation.build_rephrased import _extract_rephrased
        self.assertIsNone(_extract_rephrased("нет здесь json"))

    def test_valid_rephrased(self):
        from generation.build_rephrased import _valid_rephrased
        orig = "Какова величина: сетевая выручка за 2024 год (в рублях)?"
        self.assertTrue(_valid_rephrased(orig,
                                         "Сколько составила сетевая выручка за 2024 год в рублях?"))
        self.assertFalse(_valid_rephrased(orig, "..."))
        self.assertFalse(_valid_rephrased(orig, orig))
        self.assertFalse(_valid_rephrased(orig, "Совершенно другая фраза"))
        self.assertTrue(_valid_rephrased(
            "Какова сумма: сетевая выручка за 2024 год плюс себестоимость продаж? Дайте итоговое число.",
            "Чему равна сумма сетевой выручки 2024 и себестоимости? Укажите итоговое число."))


class TestGenerateV2(unittest.TestCase):
    def _gen_all(self):
        out = []
        with tempfile.TemporaryDirectory() as td:
            from pypdf import PdfReader
            for spec in build_v2_specs():
                path, facts = generate_pdf_spec_v2(spec, Path(td))
                text = "\n".join((p.extract_text() or "")
                                 for p in PdfReader(str(path)).pages)
                out.append((spec, text))
        return out

    def test_facts_present(self):
        for spec, text in self._gen_all():
            t = re.sub(r"\s+", " ", text).lower()
            flat = re.sub(r"[\s,]+", ".", text)
            for f in spec["facts"]:
                with self.subTest(fid=spec["id"], fact=f["fact_id"]):
                    if f["q_type"] == "N":
                        continue
                    if f["fact_id"].endswith("-G"):
                        self.assertIn(spec["division"].lower(), t)
                        self.assertIn("2024 год", t)
                    elif f["expected_type"] == "numeric" and not \
                            f["fact_id"].endswith(("-M1", "-M2")):
                        n = re.sub(r"[\s,]+", ".", f["expected"])
                        self.assertIn(n, flat)

    def test_n_subjects_absent(self):
        for spec, text in self._gen_all():
            t = re.sub(r"\s+", " ", text).lower()
            for subj in (spec["n1"], spec["n2"]):
                core = subj.split()[0]
                self.assertNotIn(core, t,
                                 f"{spec['id']}: тема {subj} утекла в документ")

    def test_length_target(self):
        for spec, text in self._gen_all():
            est = len(text) / 3.6
            with self.subTest(fid=spec["id"], est=est):
                self.assertGreaterEqual(est, 0.85 * spec["tokens"])
                self.assertLessEqual(est, 1.15 * spec["tokens"])


if __name__ == "__main__":
    unittest.main()
