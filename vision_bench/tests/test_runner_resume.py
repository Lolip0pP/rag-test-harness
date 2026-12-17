"""Тесты --resume: доконечное выполнение прерванного прогона (офлайн)."""
import json
from pathlib import Path

import pytest

from vision_bench import runner

_DB = (Path(__file__).parent.parent.parent / "ground_truth"
       / "vision_questions.db.json")
_PDF = (Path(__file__).parent.parent.parent / "ground_truth"
        / "vision_docs" / "V3-S1.pdf")


def _db_v3s1():
    if not _PDF.exists():
        return None
    return {"V3-S1": json.loads(_DB.read_text(encoding="utf-8"))["V3-S1"]}


def _rows(run_dir: Path):
    return [json.loads(l) for l in
            (run_dir / "results.jsonl").read_text(encoding="utf-8").splitlines()
            if l.strip()]


def test_resume_completes_missing_models_only(tmp_path, monkeypatch):
    """После частичного прогона resume доканчивает только отсутствующие
    ключи (model, file, page, dpi, aug) — без дублей и повторных вызовов."""
    db = _db_v3s1()
    if db is None:
        return
    calls = []

    def fake_nem(png):
        calls.append("nemotron")
        return {"status": "ok", "answer": "Выручка 1 234 567",
                "latency_ms": 10.0, "tokens_in": 1, "tokens_out": 1, "http": 200}

    def fake_qwen(png):
        calls.append("qwen")
        return {"status": "ok", "answer": "Выручка 1 234 567",
                "latency_ms": 10.0, "tokens_in": 1, "tokens_out": 1, "http": 200}

    monkeypatch.setattr(runner.client_vision, "ask_nemotron", fake_nem)
    monkeypatch.setattr(runner.client_vision, "ask_qwen", fake_qwen)

    # Полный прогон: 1 страница × 1 dpi × 2 модели = 2 записи
    run_dir = runner.run(["V3-S1"], db, workers=1, out_dir=tmp_path,
                         max_pages=1, dpis=[100], augment_mode="none",
                         models=("nemotron", "qwen"))
    assert len(_rows(run_dir)) == 2
    assert sorted(calls) == ["nemotron", "qwen"]

    # Имитируем частичный прогон: оставляем только запись nemotron
    rows = _rows(run_dir)
    nem_row = [r for r in rows if r["model"] == "nemotron"]
    (run_dir / "results.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in nem_row) + "\n",
        encoding="utf-8")

    # resume: должен быть вызван ТОЛЬКО qwen
    calls.clear()
    run_dir2 = runner.run(None, db, workers=1, resume_dir=run_dir,
                              models=("nemotron", "qwen"))
    assert run_dir2 == run_dir
    assert calls == ["qwen"]
    final = _rows(run_dir)
    assert len(final) == 2
    keys = [(r["model"], r["file_id"], r["page"], r["dpi"], r["aug"])
            for r in final]
    assert len(keys) == len(set(keys)), "дубликаты записей после resume"


def test_resume_retries_error_records_by_default(tmp_path, monkeypatch):
    """Ошибочные записи ретраятся: при resume запись со status=error
    выполняется заново и заменяется успешной (дописанной в конец)."""
    db = _db_v3s1()
    if db is None:
        return

    def fake_nem(png):
        return {"status": "error", "answer": "", "latency_ms": 5.0,
                "tokens_in": 0, "tokens_out": 0, "http": 500}

    def fake_qwen(png):
        return {"status": "ok", "answer": "ок", "latency_ms": 5.0,
                "tokens_in": 1, "tokens_out": 1, "http": 200}

    monkeypatch.setattr(runner.client_vision, "ask_nemotron", fake_nem)
    monkeypatch.setattr(runner.client_vision, "ask_qwen", fake_qwen)
    run_dir = runner.run(["V3-S1"], db, workers=1, out_dir=tmp_path,
                         max_pages=1, dpis=[100], augment_mode="none",
                         models=("nemotron", "qwen"))
    assert len(_rows(run_dir)) == 2

    # nemotron теперь работает — resume должен его ретрайнуть
    monkeypatch.setattr(
        runner.client_vision, "ask_nemotron",
        lambda png: {"status": "ok", "answer": "Выручка 1 234 567",
                     "latency_ms": 9.0, "tokens_in": 1, "tokens_out": 1,
                     "http": 200})
    runner.run(None, db, workers=1, resume_dir=run_dir,
                models=("nemotron", "qwen"))
    rows = _rows(run_dir)
    nem_rows = [r for r in rows if r["model"] == "nemotron"]
    assert len(nem_rows) == 2  # старая error + новая ok
    assert nem_rows[-1]["status"] == "ok"


def test_resume_keep_errors_skips_failing(tmp_path, monkeypatch):
    db = _db_v3s1()
    if db is None:
        return

    def fake_nem(png):
        return {"status": "error", "answer": "", "latency_ms": 5.0,
                "tokens_in": 0, "tokens_out": 0, "http": 500}

    def fake_qwen(png):
        return {"status": "ok", "answer": "ок", "latency_ms": 5.0,
                "tokens_in": 1, "tokens_out": 1, "http": 200}

    monkeypatch.setattr(runner.client_vision, "ask_nemotron", fake_nem)
    monkeypatch.setattr(runner.client_vision, "ask_qwen", fake_qwen)
    run_dir = runner.run(["V3-S1"], db, workers=1, out_dir=tmp_path,
                         max_pages=1, dpis=[100], augment_mode="none",
                         models=("nemotron", "qwen"))
    assert len(_rows(run_dir)) == 2

    runner.run(None, db, workers=1, resume_dir=run_dir, keep_errors=True)
    # ошибочная запись НЕ ретраится — записей осталось 2
    assert len(_rows(run_dir)) == 2


def test_resume_uses_meta_params(tmp_path, monkeypatch):
    """При resume DPI/augment/files берутся из run_meta, а не из CLI."""
    db = _db_v3s1()
    if db is None:
        return
    monkeypatch.setattr(
        runner.client_vision, "ask_nemotron",
        lambda png: {"status": "ok", "answer": "x", "latency_ms": 1.0,
                     "tokens_in": 1, "tokens_out": 1, "http": 200})
    monkeypatch.setattr(
        runner.client_vision, "ask_qwen",
        lambda png: {"status": "ok", "answer": "x", "latency_ms": 1.0,
                     "tokens_in": 1, "tokens_out": 1, "http": 200})
    run_dir = runner.run(["V3-S1"], db, workers=1, out_dir=tmp_path,
                         max_pages=1, dpis=[150], augment_mode="none",
                         models=("nemotron", "qwen"))
    meta = json.loads((run_dir / "run_meta.json").read_text(encoding="utf-8"))
    assert meta["dpis"] == [150]
    # конфликтующий CLI-параметр не меняет мету
    runner.run(None, db, workers=1, resume_dir=run_dir, dpis=[300])
    meta2 = json.loads((run_dir / "run_meta.json").read_text(encoding="utf-8"))
    assert meta2["dpis"] == [150]
