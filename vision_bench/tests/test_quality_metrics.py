"""Тесты C2 (markdown-validity), C4 (CI/McNemar), G1 (cost), K1 (ru/en)."""
import json
from pathlib import Path

import pytest

from vision_bench.evaluation.cost import (GPU_RATE_HIGH, GPU_RATE_LOW,
                                           accuracy_per_dollar,
                                           cost_per_page)
from vision_bench.evaluation.evaluate import evaluate_model
from vision_bench.evaluation.markdown_validity import (markdown_validity,
                                                       validity_rate)
from vision_bench.evaluation.stats import (mcnemar, paired_bootstrap_diff,
                                           paired_stats, wilson_ci)

# ------------------------- C2: markdown validity -------------------------

def test_valid_table():
    v = markdown_validity("| A | B |\n|---|---|\n| 1 | 2 |\n")
    assert v["valid"] == 1 and v["issues"] == []


def test_invalid_table_open_row():
    v = markdown_validity("| A | B\n| 1 | 2 |\n")
    assert v["valid"] == 0
    assert "table_row_without_edge_pipes" in v["issues"]


def test_invalid_table_no_separator():
    v = markdown_validity("| A | B |\n| 1 | 2 |\n")
    assert "table_without_separator_row" in v["issues"]


def test_invalid_inconsistent_columns():
    v = markdown_validity("| A | B |\n|---|---|\n| 1 | 2 | 3 |\n")
    assert "table_inconsistent_columns" in v["issues"]


def test_unbalanced_code_fence():
    v = markdown_validity("```python\nprint(1)\n")
    assert v["valid"] == 0


def test_empty_answer_invalid():
    assert markdown_validity("")["valid"] == 0
    assert markdown_validity(None)["valid"] == 0


def test_plain_text_valid():
    assert markdown_validity("Просто текст, без таблиц.\n")['valid'] == 1


def test_validity_rate():
    assert validity_rate([{"valid": 1}, {"valid": 0}, {"valid": 1}])["md_validity_rate"] == pytest_approx(2 / 3)


def pytest_approx(x):
    return round(x, 4)

# ------------------------- C4: stats -------------------------

def test_wilson_ci_bounds():
    lo, hi = wilson_ci(0, 10)
    assert lo == 0.0 and 0 < hi < 0.35
    lo, hi = wilson_ci(10, 10)
    assert 0.65 < lo and hi == 1.0
    assert wilson_ci(5, 0) == (None, None)


def test_mcnemar_discordant_pairs():
    r = mcnemar([1, 0, 0, 1], [0, 0, 1, 1])  # n01=1 (a=0,b=1), n10=1
    assert r["n_disc"] == 2 and r["n01"] == 1 and r["n10"] == 1
    assert r["p_exact"] == 1.0  # симметричные пары — нет различий


def test_mcnemar_significant():
    # 10 раз nem промахнулся, qwen попал — значимо
    a = [0] * 10
    b = [1] * 10
    assert mcnemar(a, b)["p_exact"] < 0.01


def test_mcnemar_no_discordant():
    r = mcnemar([1, 1], [1, 1])
    assert r["n_disc"] == 0 and r["p_exact"] is None


def test_bootstrap_deterministic():
    a = [1, 0, 1, 1, 0, 1] * 5
    b = [1, 1, 1, 0, 0, 1] * 5
    r1 = paired_bootstrap_diff(a, b)
    r2 = paired_bootstrap_diff(a, b)
    assert r1 == r2


def test_paired_stats_bundle():
    st = paired_stats([0] * 8 + [1] * 2, [1] * 8 + [1] * 2)
    assert st["n01"] == 8 and st["n10"] == 0
    assert st["p_exact"] < 0.05 and st["diff_a_minus_b"] < 0

# ------------------------- G1: cost -------------------------

def test_cost_per_page_bounds():
    # 20 s страницы при $2.50/час ≈ 1.39 цента, при $4.30 ≈ 2.39 цента
    lo = cost_per_page(20_000, GPU_RATE_LOW)
    hi = cost_per_page(20_000, GPU_RATE_HIGH)
    assert 0.013 < lo < 0.015
    assert 0.023 < hi < 0.025
    assert GPU_RATE_LOW < GPU_RATE_HIGH


def test_accuracy_per_dollar():
    assert accuracy_per_dollar(0.9, 0.03) == pytest.approx(30.0)
    assert accuracy_per_dollar(1.0, 0.0) == 0.0

# ------------------------- интеграция в evaluate -------------------------

QUESTIONS_DB = {
    "DOC-A": {"spec_id": "DOC-A", "file": "A.pdf", "file_type": "pdf",
              "n_pages": 1,
              "questions": [
                  {"question_id": "A-TB", "expected": "1234",
                   "q_type": "numeric", "category": "table"},
              ]},
    "EXT-XX": {"spec_id": "EXT-XX", "file": "XX.pdf", "file_type": "pdf",
               "n_pages": 1,
               "questions": [
                   {"question_id": "X-T", "expected": "alpha beta gamma",
                    "q_type": "text", "category": "text"},
               ]},
}


def _row(fid, qid, answer, model="nemotron", aug="none", dpi=150,
         latency=1000.0):
    return {"file_id": fid, "page": 1, "model": model, "status": "ok",
            "answer": answer, "latency_ms": latency, "bad_render": False,
            "dpi": dpi, "aug": aug, "questions": [qid]}


def test_eval_block_has_ci_validity_cost():
    rows = [_row("DOC-A", "A-TB", "| Выручка | 1234 |\n|---|---|\n| x | 1234 |")]
    s = evaluate_model(rows, "nemotron", QUESTIONS_DB)
    assert s["md_validity_rate"] == 1.0
    assert s["accuracy_all_ci95"][0] <= 1.0 <= s["accuracy_all_ci95"][1]
    assert 0 < s["cost_usd_per_page_low"] < s["cost_usd_per_page_high"]
    assert s["accuracy_per_dollar_low"] > 0


def test_eval_md_validity_catches_broken_table():
    rows = [_row("DOC-A", "A-TB", "| Выручка | 1234\nобрыв")]
    s = evaluate_model(rows, "nemotron", QUESTIONS_DB)
    assert s["md_validity_rate"] == 0.0
    assert any("table" in i for i in s["details"][0]["md_issues"])


def test_eval_by_source_ru_en():
    rows = [_row("DOC-A", "A-TB", "таблица 1234 есть"),
            _row("EXT-XX", "X-T", "alpha beta gamma")]
    s = evaluate_model(rows, "nemotron", QUESTIONS_DB)
    assert set(s["by_source"]) == {"ru", "en"}
    assert s["by_source"]["ru"]["n_questions"] == 1
    assert s["by_source"]["en"]["accuracy_all"] == 1.0


def test_eval_comparison_discordant(tmp_path):
    """Парное сравнение: qwen точнее nemotron на одной странице → n01=1."""
    rows = [
        _row("DOC-A", "A-TB", "нет числа", model="nemotron"),
        _row("DOC-A", "A-TB", "выручка 1234 в таблице", model="qwen"),
    ]
    from vision_bench.evaluation.evaluate import _pairwise_comparison
    result = {m: evaluate_model([r for r in rows if r["model"] == m], m,
                                QUESTIONS_DB)
              for m in ("nemotron", "qwen")}
    comp = _pairwise_comparison(result)
    key = "overall [nemotron vs qwen]"
    assert comp[key]["n01"] == 1 and comp[key]["n10"] == 0
    assert comp[key]["p_exact"] is not None
    assert comp["category:table [nemotron vs qwen]"]["n_paired"] == 1
    assert comp["source:ru [nemotron vs qwen]"]["n_paired"] == 1


def test_real_old_run_evaluation_fields():
    run_dir = (Path(__file__).parent.parent.parent / "results"
               / "run_20261217_130404")
    if not (run_dir / "evaluation.json").exists():
        return
    ev = json.loads((run_dir / "evaluation.json").read_text(encoding="utf-8"))
    for m in ("nemotron", "qwen"):
        s = ev[m]
        assert "md_validity_rate" in s
        assert "cost_usd_per_page_low" in s
        assert "accuracy_all_ci95" in s
        assert "by_source" in s
    assert "comparison" in ev and any(k.startswith("overall") for k in ev["comparison"])
