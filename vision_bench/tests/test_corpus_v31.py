"""Тесты корпуса v3.1 (A4): сложная вёрстка + типографика."""
import json
from pathlib import Path

from vision_bench.corpus import build_corpus_v31, generate_pdf_v31, _v31_specs

TMP = Path(__file__).parent.parent / "results" / "_tmp_test_v31"


def test_build_corpus_v31_in_tmp():
    db = build_corpus_v31(out_dir=TMP)
    try:
        assert set(db.keys()) == {"V3-S5", "V3-S6", "V3-S7", "V3-S8"}
        for spec_id, entry in db.items():
            pdf = TMP / entry["file"]
            assert pdf.exists() and pdf.stat().st_size > 1000
            assert entry["n_pages"] >= 1
            for q in entry["questions"]:
                assert q["expected"] and q["question"]
                assert q["category"] in ("text", "table", "chart", "image")
        # layouts по спекам
        layouts = {sid: e["layout"] for sid, e in db.items()}
        assert layouts == {"V3-S5": "two_col", "V3-S6": "footnotes",
                           "V3-S7": "watermark", "V3-S8": "plain"}
        # NBSP-эталон сохранён в БД (A4d)
        f1 = db["V3-S8"]["questions"][0]
        assert f1["expected"] == "1\u00a0234\u00a0567"
        assert f1["q_type"] == "numeric"
        # дробь в эталоне (A4d)
        assert db["V3-S8"]["questions"][1]["expected"] == "¼"
    finally:
        for f in TMP.glob("*"):
            f.unlink()
        TMP.rmdir()


def test_v31_specs_fact_ids_unique():
    ids = [f["fact_id"] for spec in _v31_specs() for f in spec["facts"]]
    assert len(ids) == len(set(ids))
    assert set(ids) == {"S5-F1", "S5-F2", "S6-F1", "S6-F2",
                        "S7-F1", "S7-F2", "S8-F1", "S8-F2", "S8-F3"}


def test_real_db_has_v31_and_preserves_old_entries():
    db_path = (Path(__file__).parent.parent.parent / "ground_truth"
               / "vision_questions.db.json")
    if not db_path.exists():
        return
    db = json.loads(db_path.read_text(encoding="utf-8"))
    # v3.1 добавлена merge'ем
    for k in ("V3-S5", "V3-S6", "V3-S7", "V3-S8"):
        assert k in db, k
    # старые записи не потеряны
    assert "STMT-TB-1" in db
    assert any(k.startswith("EXT-") for k in db)
    assert "V3-S1" in db and "V3-S4" in db
