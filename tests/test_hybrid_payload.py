"""Регресс: режим vector/hybrid передаётся серверу ЯВНО в payload.

Баг (найт 2026-11-09): до фикса payload не содержал `hybrid`, и при
серверном ENABLE_RAG_HYBRID_SEARCH=on «rag_vector» молча шёл hybrid-веткой
(прогоны 164924/170021/131941/132438/133656 — rag_vector == rag_hybrid
одним и тем же запросом). Сервер v0.11.4 (QueryDocForm) принимает
`hybrid: bool | None` — None = «по настройке сервера».

Запуск:  python -m unittest tests.test_hybrid_payload
"""
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import client.openwebui as cow  # noqa: E402
import runner.run as rr  # noqa: E402
from tests.test_rephrased_db import _make_db  # noqa: E402

FULL = "ТЕКСТ-ДОКУМЕНТ v2. Ответ: 42."


class TestClientPayload(unittest.TestCase):
    def _payloads(self):
        seen = []

        def fake_bounded_post(url, headers, json_body, deadline_s, tag=""):
            seen.append(json_body)
            # ответ в векторном формате (с ids)
            resp = mock.Mock(status_code=200)
            resp.json.return_value = {
                "ids": [["c1"]], "documents": [[FULL]],
                "metadatas": [[{"start_index": 0}]]}
            return resp, None
        with mock.patch.object(cow, "bounded_post", fake_bounded_post):
            ow = cow.OpenWebUI(url="http://fake", api_key="k")
            ow.retrieval_query_doc("file-x", "q", hybrid=False)
            ow.retrieval_query_doc("file-x", "q", hybrid=True)
            ow.retrieval_query_doc("file-x", "q")  # None — по серверу
        return seen

    def test_hybrid_flag_in_payload(self):
        p = self._payloads()
        self.assertEqual(p[0]["hybrid"], False)
        self.assertEqual(p[1]["hybrid"], True)
        self.assertNotIn("hybrid", p[2])


class RecordingOW:
    """FakeOW + запись kwarg hybrid каждого retrieval-запроса."""
    calls = []

    def __init__(self, *a, **k):
        pass

    def retrieval_config(self):
        return {"CHUNK_SIZE": 1000, "TOP_K_RERANKER": 3}

    def upload_file(self, path, name=None):
        return "fake-file-id"

    def wait_indexed(self, file_id, timeout_s=900, poll_s=3):
        return {"status": "ok", "content": FULL, "wait_s": 0.1}

    def retrieval_query_doc(self, collection_name, query, hybrid=None,
                            **kw):
        RecordingOW.calls.append(hybrid)
        return {"status": "ok", "latency_ms": 1.0,
                "docs": [{"text": FULL, "metadata": {"start_index": 0}}]}

    def ask(self, question, system=None):
        return {"status": "ok", "answer": "Ответ: 42",
                "latency_ms": 5.0, "tokens_in": 10, "tokens_out": 5,
                "http": 200, "finish_reason": "stop",
                "reasoning_snippet": None}

    def delete_file(self, file_id):
        return True


class TestRunnerHybridFlag(unittest.TestCase):
    def test_modes_mapped_to_hybrid(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            db = _make_db(with_rephrased=False)
            doc = tmp / "TEST-F.pdf"
            doc.write_bytes(b"%PDF-1.4 fake")
            (tmp / "limits.json").write_text(
                '{"t_limit_tokens": 1000}', encoding="utf-8")
            RecordingOW.calls = []
            with mock.patch.object(rr, "OpenWebUI", RecordingOW), \
                 mock.patch.object(rr, "DOCS_DIR", tmp), \
                 mock.patch.object(rr, "RESULTS_DIR", tmp), \
                 mock.patch.object(rr, "doc_stats",
                                   lambda p, k: {"file_size_mb": 0.001,
                                                 "n_pages_or_rows": 1}), \
                 mock.patch.object(rr, "estimate_tokens",
                                   lambda t: (len(t) // 2, "mock")), \
                 mock.patch.object(rr.config, "LIMITS_FILE",
                                   tmp / "limits.json"), \
                 mock.patch.object(rr.config, "REPEATS", 1):
                run_dir = rr.run(["TEST-F"],
                                 ["rag_vector", "rag_hybrid"], 2, db=db)
            # 2 вопроса × 2 режима: vector всегда False, hybrid всегда True
            self.assertEqual(RecordingOW.calls, [False, False, True, True])
            meta = json.loads((run_dir / "run_meta.json").read_text(
                encoding="utf-8"))
            self.assertEqual(meta["rag_payload_hybrid"],
                             {"rag_vector": False, "rag_hybrid": True})


if __name__ == "__main__":
    unittest.main()
