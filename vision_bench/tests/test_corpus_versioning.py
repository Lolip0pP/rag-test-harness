"""G4: версионирование корпуса — sha256 PDF и БД вопросов в run_meta."""
import json

from vision_bench import runner
from vision_bench.runner import check_versioning, versioning_meta


def test_versioning_meta_hashes_docs_and_db(tmp_path, monkeypatch):
    # фейковый «корпус»: два PDF в docs-каталоге подменяем через tmp
    db = {"A": {"file": "a.pdf"}, "B": {"file": "b.pdf"}, "C": {}}
    docs = tmp_path / "ground_truth" / "vision_docs"
    docs.mkdir(parents=True)
    (docs / "a.pdf").write_bytes(b"pdf-a-bytes")
    # b.pdf отсутствует -> "MISSING"
    monkeypatch.setattr(runner.config, "BASE_DIR", tmp_path)
    db_file = tmp_path / "db.json"
    db_file.write_text("{}", encoding="utf-8")

    meta = versioning_meta(["A", "B", "C"], db, db_file)
    assert meta["corpus_sha256"]["A"] == runner._sha256_file(docs / "a.pdf")
    assert meta["corpus_sha256"]["B"] == "MISSING"
    assert "C" not in meta["corpus_sha256"]  # нет file — нет хеша
    assert meta["questions_db_sha256"] == runner._sha256_file(db_file)
    assert meta["homoglyph_norm"] is True  # M11-флаг в отпечатке


def test_versioning_meta_changes_when_db_changes(tmp_path):
    db_file = tmp_path / "db.json"
    db_file.write_text("{\"a\": 1}", encoding="utf-8")
    h1 = versioning_meta([], {}, db_file)["questions_db_sha256"]
    db_file.write_text("{\"a\": 2}", encoding="utf-8")
    h2 = versioning_meta([], {}, db_file)["questions_db_sha256"]
    assert h1 != h2


def test_check_versioning_warns_on_db_change(caplog):
    meta = {"files": [], "questions_db_sha256": "old", "corpus_sha256": {}}
    with caplog.at_level("WARNING", logger="vision_bench.runner"):
        # current-хеш (None — db_path нет) != "old" -> warning
        check_versioning(meta, {}, None)
    assert any("изменился" in r.message for r in caplog.records)


def test_check_versioning_silent_for_old_runs(caplog):
    # прогон без версионирования (до G4) — не warning'аем
    meta = {"files": []}
    with caplog.at_level("WARNING", logger="vision_bench.runner"):
        check_versioning(meta, {}, None)
    assert not [r for r in caplog.records if "G4" in r.message]


def test_run_meta_written_with_versioning(tmp_path, monkeypatch):
    """Полный smoke: run() пишет corpus_sha256/questions_db_sha256 в meta."""
    import config as root_config
    docs = tmp_path / "ground_truth" / "vision_docs"
    docs.mkdir(parents=True)
    (docs / "V3-S1.pdf").write_bytes(b"%PDF-fake")
    db = {"V3-S1": {"spec_id": "V3-S1", "file": "V3-S1.pdf",
                    "n_pages": 1, "questions": []}}
    db_file = tmp_path / "db.json"
    db_file.write_text(json.dumps(db), encoding="utf-8")

    def fake_render(pdf_bytes, dpi=150):
        yield 1, b"png"

    monkeypatch.setattr(runner, "render", type("R", (), {
        "render_pdf_streaming": staticmethod(fake_render)}))
    monkeypatch.setattr(runner.client_vision, "ask_nemotron",
                        lambda png: {"answer": "x", "status": "ok",
                                     "latency_ms": 1.0})
    monkeypatch.setattr(runner.client_vision, "ask_qwen",
                        lambda png: {"answer": "x", "status": "ok",
                                     "latency_ms": 1.0})
    monkeypatch.setattr(runner, "compression_check", type("C", (), {
        "check_text": staticmethod(
            lambda md: type("K", (), {"ratio": 1.0, "category": "ok"})())}))
    monkeypatch.setattr(runner.config, "BASE_DIR", tmp_path)

    run_dir = runner.run(["V3-S1"], db, workers=1, out_dir=tmp_path / "res",
                         models=("nemotron",), db_path=db_file)
    meta = json.loads((run_dir / "run_meta.json").read_text(encoding="utf-8"))
    assert meta["corpus_sha256"]["V3-S1"] == runner._sha256_file(
        docs / "V3-S1.pdf")
    assert meta["questions_db_sha256"] == runner._sha256_file(db_file)
