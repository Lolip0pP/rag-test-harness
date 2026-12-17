"""Сквозной тест runner'а с --augment (офлайн: endpoint'ы подменены)."""
import json
from pathlib import Path

from vision_bench import runner

_DB = (Path(__file__).parent.parent.parent / "ground_truth"
       / "vision_questions.db.json")
_PDF_OK = (Path(__file__).parent.parent.parent / "ground_truth"
           / "vision_docs" / "V3-S1.pdf")


def _fake_answer(png_bytes):
    assert isinstance(png_bytes, bytes) and len(png_bytes) > 100
    return {"status": "ok", "answer": "Выручка 1 234 567",
            "latency_ms": 11.5, "tokens_in": 100, "tokens_out": 20,
            "http": 200}


def test_runner_augment_scan_produces_aug_records(tmp_path, monkeypatch):
    if not _PDF_OK.exists():
        return
    monkeypatch.setattr(runner.client_vision, "ask_nemotron", _fake_answer)
    monkeypatch.setattr(runner.client_vision, "ask_qwen", _fake_answer)
    db = {"V3-S1": json.loads(_DB.read_text(encoding="utf-8"))["V3-S1"]}
    run_dir = runner.run(["V3-S1"], db, workers=2, out_dir=tmp_path,
                         max_pages=1, dpis=[100], augment_mode="scan",
                         models=("nemotron", "qwen"))
    rows = [json.loads(l) for l in
            (run_dir / "results.jsonl").read_text(encoding="utf-8").splitlines()
            if l.strip()]
    # 1 страница × 4 варианта (none + scan_l1..l3) × 2 модели = 8 строк
    assert len(rows) == 8
    assert {r["aug"] for r in rows} == {"none", "scan_l1", "scan_l2",
                                        "scan_l3"}
    assert {r["model"] for r in rows} == {"nemotron", "qwen"}
    assert all(r["status"] == "ok" for r in rows)
    meta = json.loads((run_dir / "run_meta.json").read_text(encoding="utf-8"))
    assert meta["augment"] == "scan"
    assert meta["aug_specs"][0] == "none"
    assert meta["dpis"] == [100]


def test_runner_augment_none_backward_compat(tmp_path, monkeypatch):
    """Без аугментаций — строки с aug="none", по 2 на страницу (как раньше)."""
    if not _PDF_OK.exists():
        return
    monkeypatch.setattr(runner.client_vision, "ask_nemotron", _fake_answer)
    monkeypatch.setattr(runner.client_vision, "ask_qwen", _fake_answer)
    db = {"V3-S1": json.loads(_DB.read_text(encoding="utf-8"))["V3-S1"]}
    run_dir = runner.run(["V3-S1"], db, workers=2, out_dir=tmp_path,
                         max_pages=1, dpis=[150], augment_mode="none",
                         models=("nemotron", "qwen"))
    rows = [json.loads(l) for l in
            (run_dir / "results.jsonl").read_text(encoding="utf-8").splitlines()
            if l.strip()]
    assert len(rows) == 2
    assert {r["aug"] for r in rows} == {"none"}
    # детерминизм: две png одной страницы и dpi идентичны (aug=none — без изменений)
    assert rows[0]["answer"] == rows[1]["answer"]
