"""Тесты разбивки метрик по категориям контента и DPI (evaluate).

Обратная совместимость: вопросы без "category" -> "unknown",
строки results.jsonl без "dpi" -> default_dpi (из run_meta).
"""
import json
from pathlib import Path

from vision_bench import config
from vision_bench.evaluation.evaluate import (
    CATEGORY_UNKNOWN, _fact_index, evaluate_model,
)

QUESTIONS_DB = {
    "DOC-A": {
        "spec_id": "DOC-A", "file": "A.pdf", "file_type": "pdf", "n_pages": 1,
        "questions": [
            {"question_id": "A-T", "expected": "код доступа KX71",
             "q_type": "text", "category": "text"},
            {"question_id": "A-TB", "expected": "1234", "q_type": "numeric",
             "category": "table"},
            {"question_id": "A-CH", "expected": "567", "q_type": "numeric",
             "category": "chart"},
            {"question_id": "A-IM", "expected": "логотип ACME",
             "q_type": "text", "category": "image"},
            {"question_id": "A-OLD", "expected": "старый факт без категории",
             "q_type": "text"},  # без category -> unknown (обратная совместимость)
        ],
    },
}


def _rows(model="nemotron",
          answer="код доступа KX71 | 1234 | 567 | логотип ACME | "
          "старый факт без категории", dpi=None, bad_render=False,
          latency=100.0, qids=None):
    qids = qids or ["A-T", "A-TB", "A-CH", "A-IM", "A-OLD"]
    r = {"file_id": "DOC-A", "page": 1, "model": model, "status": "ok",
         "answer": answer, "latency_ms": latency, "bad_render": bad_render,
         "questions": list(qids)}
    if dpi is not None:
        r["dpi"] = dpi
    return [r]


def test_fact_index_category_fallback_unknown():
    idx = _fact_index(QUESTIONS_DB)
    assert idx["A-T"]["category"] == "text"
    assert idx["A-OLD"]["category"] == CATEGORY_UNKNOWN == "unknown"


def test_by_category_accuracy():
    s = evaluate_model(_rows(), "nemotron", QUESTIONS_DB)
    assert s["by_category"]["text"]["n_questions"] == 1  # A-T
    assert s["by_category"]["unknown"]["n_questions"] == 1  # A-OLD (без category)
    assert s["by_category"]["table"]["accuracy_all"] == 1.0
    assert s["by_category"]["chart"]["accuracy_all"] == 1.0
    assert s["by_category"]["image"]["accuracy_all"] == 1.0
    assert s["by_category"]["unknown"]["accuracy_all"] == 1.0
    # общий итог не изменился
    assert s["accuracy_all"] == 1.0
    assert s["n_questions"] == 5


def test_by_category_partial_miss():
    # chart-факт не найден -> промах только в категории chart
    s = evaluate_model(
        _rows(answer="код доступа KX71 | 1234 | логотип ACME | "
                      "старый факт без категории"),
        "nemotron", QUESTIONS_DB)
    assert s["by_category"]["chart"]["accuracy_all"] == 0.0
    assert s["by_category"]["table"]["accuracy_all"] == 1.0
    assert s["accuracy_all"] == 0.8


def test_backward_compat_rows_without_dpi():
    s = evaluate_model(_rows(), "nemotron", QUESTIONS_DB, default_dpi=150)
    assert list(s["by_dpi"].keys()) == ["150"]
    assert s["by_dpi"]["150"]["accuracy_all"] == s["accuracy_all"]


def test_by_dpi_matrix():
    rows = (_rows(dpi=150, latency=100.0, qids=["A-T"])
            + _rows(dpi=200, latency=180.0, qids=["A-T"]))
    s = evaluate_model(rows, "nemotron", QUESTIONS_DB)
    assert set(s["by_dpi"].keys()) == {"150", "200"}
    assert s["by_dpi"]["150"]["latency_p50_ms"] == 100.0
    assert s["by_dpi"]["200"]["latency_p50_ms"] == 180.0
    # внутри dpi — своя разбивка по категориям
    assert "text" in s["by_dpi"]["150"]["by_category"]


def test_by_dpi_old_rows_sorted_last():
    rows = _rows(dpi=200, qids=["A-T"]) + _rows(qids=["A-T"])  # одна без dpi
    s = evaluate_model(rows, "nemotron", QUESTIONS_DB, default_dpi=150)
    assert set(s["by_dpi"].keys()) == {"150", "200"}


def test_real_db_categories_and_unknown():
    """Реальная БД: V3-записи с категориями, STMT-TB-1 — fallback unknown."""
    db_path = (Path(__file__).parent.parent.parent / "ground_truth"
               / "vision_questions.db.json")
    if not db_path.exists():
        return
    db = json.loads(db_path.read_text(encoding="utf-8"))
    idx = _fact_index(db)
    assert idx["S1-F1"]["category"] == "table"
    assert idx["S3-F1"]["category"] == "text"
    assert idx["ST1-ACC"]["category"] == "unknown"


def test_judge_rescues_miss_only_in_categories():
    """Judge спасает промахи выбранных категорий; exact hit не трогает."""
    calls = []

    def fake_judge(question, expected, answer):
        calls.append((question, expected))
        return {"present": True, "reason": "значение в таблице графика"}

    # промах в chart (567 нет) и в unknown-категории (текст искажён)
    rows = _rows(answer="код доступа KX71 | 1234 | логотип ACME неверно")
    s = evaluate_model(rows, "nemotron", QUESTIONS_DB, judge_fn=fake_judge,
                       judge_categories=("chart", "image"))
    # judge вызван только для промахов chart/image (A-CH промах; A-IM хит)
    assert len(calls) == 1
    assert calls[0][1] == "567"
    # exact-метрика не изменилась
    assert s["accuracy_all"] == 0.6
    # judge-метрика: chart спасён
    assert s["accuracy_all_judge"] == 0.8
    assert s["by_category"]["chart"]["accuracy_all_judge"] == 1.0
    assert s["n_judge_rescued"] == 1


def test_judge_disabled_keeps_hit_judge_equal():
    s = evaluate_model(_rows(), "nemotron", QUESTIONS_DB)
    assert "accuracy_all_judge" not in s
    for p in s["details"]:
        assert p["hit_judge"] == p["hit"]


def test_judge_error_is_not_rescued():
    def failing_judge(question, expected, answer):
        return {"present": False, "reason": "[judge error] timeout"}

    rows = _rows(answer="ничего не извлечено")
    s = evaluate_model(rows, "nemotron", QUESTIONS_DB, judge_fn=failing_judge,
                       judge_categories=("chart",))
    assert s["n_judge_calls"] == 1
    assert s["n_judge_rescued"] == 0
    assert s["accuracy_all_judge"] == 0.0
