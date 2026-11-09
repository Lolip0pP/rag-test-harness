"""Регресс: --rephrased реально доходит до раннера (фикс 2026-11-09).

Прогоны 170021/124723: main.py применял перефразы к своей копии БД,
а run() перечитывал questions.db.json с диска (load_db) — раннер шёл
с оригиналами, run_meta врал. Здесь: run(db=...) обязан писать
перефразированные вопросы в results.jsonl, а без db= — оригиналы.

Запуск:  python -m unittest tests.test_rephrased_db
"""
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import config  # noqa: E402
import runner.run as rr  # noqa: E402

FULL = "ТЕКСТ-ДОКУМЕНТ v2. Ответ: 42."


class FakeOW:
    def __init__(self, *a, **k):
        pass

    def retrieval_config(self):
        return {"CHUNK_SIZE": 1000, "TOP_K_RERANKER": 3}

    def upload_file(self, path, name=None):
        return "fake-file-id"

    def wait_indexed(self, file_id, timeout_s=900, poll_s=3):
        return {"status": "ok", "content": FULL, "wait_s": 0.1}

    def retrieval_query_doc(self, collection_name, query, **kw):
        return {"status": "ok", "latency_ms": 1.0,
                "docs": [{"text": FULL, "metadata": {"start_index": 0}}]}

    def ask(self, question, system=None):
        return {"status": "ok", "answer": "Ответ: 42",
                "latency_ms": 5.0, "tokens_in": 10, "tokens_out": 5,
                "http": 200, "finish_reason": "stop",
                "reasoning_snippet": None}

    def delete_file(self, file_id):
        return True


def _make_db(with_rephrased: bool) -> dict:
    db = {
        "TEST-F": {
            "file": "TEST-F.pdf", "file_type": "pdf",
            "corpus": "v2",
            "questions": [
                {"fact_id": "f1", "q_type": "numeric", "expected": "42",
                 "question": "Оригинал вопроса один?"},
                {"fact_id": "f2", "q_type": "numeric", "expected": "7",
                 "question": "Оригинал вопроса два?"},
            ],
        }
    }
    if with_rephrased:
        for q in db["TEST-F"]["questions"]:
            q["rephrased"] = "Перефраз: " + q["question"]
    return db


class TestRephrasedDb(unittest.TestCase):
    def _run(self, tmp: Path, db, extra_meta=None):
        doc = tmp / "TEST-F.pdf"
        doc.write_bytes(b"%PDF-1.4 fake")
        (tmp / "limits.json").write_text(
            '{"t_limit_tokens": 1000}', encoding="utf-8")
        with mock.patch.object(rr, "OpenWebUI", FakeOW), \
             mock.patch.object(rr, "DOCS_DIR", tmp), \
             mock.patch.object(rr, "RESULTS_DIR", tmp), \
             mock.patch.object(rr, "doc_stats",
                               lambda p, k: {"file_size_mb": 0.001,
                                             "n_pages_or_rows": 1}), \
             mock.patch.object(rr, "estimate_tokens",
                               lambda t: (len(t) // 2, "mock")), \
             mock.patch.object(rr.config, "LIMITS_FILE", tmp / "limits.json"), \
             mock.patch.object(rr.config, "REPEATS", 1):
            return rr.run(["TEST-F"], ["full_context"], 1,
                          extra_meta=extra_meta, db=db)

    def test_db_param_used(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            db = _make_db(with_rephrased=True)
            # имитация main.py: «применить» перефразы к question
            for q in db["TEST-F"]["questions"]:
                q["question"] = q["rephrased"]
            run_dir = self._run(tmp, db, {"questions_rephrased": True})
            rows = [json.loads(l) for l in
                    (run_dir / "results.jsonl").read_text(encoding="utf-8")
                    .splitlines() if l.strip()]
            self.assertEqual(len(rows), 2)
            for r in rows:
                self.assertTrue(r["question"].startswith("Перефраз: "),
                                f"перефраза не дошла: {r['question']!r}")

    def test_no_db_param_reads_disk_originals(self):
        # без db= раннер читает QUESTIONS_DB с диска — там оригиналы;
        # проверяем, что load_db-ветка не сломана фиксом
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            dbdisk = _make_db(with_rephrased=False)
            qf = tmp / "qdb.json"
            qf.write_text(json.dumps(dbdisk, ensure_ascii=False),
                          encoding="utf-8")
            with mock.patch.object(rr, "QUESTIONS_DB", qf):
                run_dir = self._run(tmp, None)
            rows = [json.loads(l) for l in
                    (run_dir / "results.jsonl").read_text(encoding="utf-8")
                    .splitlines() if l.strip()]
            for r in rows:
                self.assertTrue(r["question"].startswith("Оригинал"),
                                f"ожидался оригинал: {r['question']!r}")


if __name__ == "__main__":
    unittest.main()
