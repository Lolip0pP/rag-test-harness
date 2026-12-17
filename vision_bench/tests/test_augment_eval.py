"""Тесты by_aug-разбивки в evaluate (A3): поле aug, дедупликация, compat."""
import json
from pathlib import Path

import pytest

from vision_bench.evaluation.evaluate import evaluate_model

QUESTIONS_DB = {
    "DOC-A": {
        "spec_id": "DOC-A", "file": "A.pdf", "file_type": "pdf", "n_pages": 1,
        "questions": [
            {"question_id": "A-T", "expected": "код доступа KX71",
             "q_type": "text", "category": "text"},
            {"question_id": "A-TB", "expected": "1234", "q_type": "numeric",
             "category": "table"},
        ],
    },
}


def _rows(model="nemotron", answer="код доступа KX71 | 1234", aug="none",
          dpi=150, latency=100.0, bad_render=False):
    return [{"file_id": "DOC-A", "page": 1, "model": model, "status": "ok",
             "answer": answer, "latency_ms": latency,
             "bad_render": bad_render, "dpi": dpi, "aug": aug,
             "questions": ["A-T", "A-TB"]}]


def test_by_aug_breakdown():
    rows = (_rows(aug="none", latency=100.0)
            + _rows(aug="scan_l1", answer="код доступа KX71 | число затёрто",
                    latency=120.0)
            + _rows(aug="scan_l2", answer="ничего", latency=140.0))
    s = evaluate_model(rows, "nemotron", QUESTIONS_DB)
    assert set(s["by_aug"].keys()) == {"none", "scan_l1", "scan_l2"}
    assert s["by_aug"]["none"]["accuracy_all"] == 1.0
    assert s["by_aug"]["scan_l1"]["accuracy_all"] == 0.5
    assert s["by_aug"]["scan_l2"]["accuracy_all"] == 0.0
    # общий итог: 6 вопросов (2 × 3 варианта), 3 хита
    assert s["n_questions"] == 6
    assert s["accuracy_all"] == pytest.approx(3 / 6)


def test_by_aug_none_first():
    rows = (_rows(aug="jpeg30") + _rows(aug="none") + _rows(aug="gauss6"))
    s = evaluate_model(rows, "nemotron", QUESTIONS_DB)
    assert list(s["by_aug"].keys())[0] == "none"


def test_by_aug_pages_dedup_per_variant():
    """Одна страница с 2 фактами = 1 страница в КАЖДОМ варианте aug."""
    rows = _rows(aug="none") + _rows(aug="scan_l1")
    s = evaluate_model(rows, "nemotron", QUESTIONS_DB)
    assert s["n_pages"] == 2
    assert s["by_aug"]["none"]["n_pages"] == 1
    assert s["by_aug"]["scan_l1"]["n_pages"] == 1
    # latency дедуплицируется внутри варианта (1 страница, а не 2 вопроса)
    assert s["by_aug"]["none"]["latency_p50_ms"] == 100.0


def test_backward_compat_rows_without_aug():
    rows = _rows()
    del rows[0]["aug"]
    s = evaluate_model(rows, "nemotron", QUESTIONS_DB)
    assert list(s["by_aug"].keys()) == ["none"]
    assert s["by_aug"]["none"]["accuracy_all"] == 1.0


def test_judge_answer_uses_same_aug_variant():
    calls = []

    def fake_judge(question, expected, answer):
        calls.append(answer)
        return {"present": True, "reason": "ok"}

    rows = (_rows(aug="none", answer="код доступа KX71 | нет числа")
            + _rows(aug="scan_l1", answer="код доступа ZZZZ | 1234"))
    s = evaluate_model(rows, "nemotron", QUESTIONS_DB, judge_fn=fake_judge,
                       judge_categories=("text",))
    # judge получил ответ именно scan_l1-варианта (там промах по A-T)
    assert calls == ["код доступа ZZZZ | 1234"]
    assert s["by_aug"]["scan_l1"]["accuracy_all_judge"] == 1.0


def test_real_run_without_aug_field_still_evaluates():
    """Старый results.jsonl (без поля aug) оценивается без ошибок."""
    run_dir = (Path(__file__).parent.parent.parent / "results"
               / "run_20261217_130404")
    if not (run_dir / "results.jsonl").exists():
        return
    rows = [json.loads(l) for l in
            (run_dir / "results.jsonl").read_text(encoding="utf-8").splitlines()
            if l.strip()]
    db_path = (Path(__file__).parent.parent.parent / "ground_truth"
               / "vision_questions.db.json")
    db = json.loads(db_path.read_text(encoding="utf-8"))
    s = evaluate_model(rows, "nemotron", db)
    assert "by_aug" in s
