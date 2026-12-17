"""Тесты M2/M3/M4: раздельные max_tokens и флаг truncated (офлайн)."""
from pathlib import Path

import pytest

from vision_bench import config
from vision_bench import runner


_DB = (Path(__file__).parent.parent.parent / "ground_truth"
       / "vision_questions.db.json")
_PDF = (Path(__file__).parent.parent.parent / "ground_truth"
        / "vision_docs" / "V3-S1.pdf")


def _db_v3s1():
    if not _PDF.exists():
        return None
    import json
    return {"V3-S1": json.loads(_DB.read_text(encoding="utf-8"))["V3-S1"]}


def test_config_limits_are_separate():
    """M2/M3: лимиты вывода держатся раздельно и не ниже 4096 (был дефолт)."""
    assert config.NEMOTRON_MAX_TOKENS >= 8744  # по докам NVIDIA
    assert config.QWEN_MAX_TOKENS >= 8192
    assert config.NEMOTRON_MAX_TOKENS != config.QWEN_MAX_TOKENS


def test_process_one_sets_truncated_flag(tmp_path, monkeypatch):
    """M4: truncated=True, когда tokens_out дошёл до max_tokens."""
    db = _db_v3s1()
    if db is None:
        pytest.skip("нет V3-S1.pdf")
    import json

    # nemotron: tokens_out == max_tokens -> truncated True
    monkeypatch.setattr(
        runner.client_vision, "ask_nemotron",
        lambda png: {"status": "ok", "answer": "текст", "latency_ms": 1.0,
                     "tokens_in": 10, "tokens_out": 8744,
                     "max_tokens": 8744, "http": 200})
    rec = runner._process_one("V3-S1", 1, b"png",
                              db["V3-S1"]["questions"], 100, "none",
                              "nemotron")
    assert rec["max_tokens"] == 8744
    assert rec["truncated"] is True

    # qwen: tokens_out < max_tokens -> truncated False
    monkeypatch.setattr(
        runner.client_vision, "ask_qwen",
        lambda png: {"status": "ok", "answer": "текст", "latency_ms": 1.0,
                     "tokens_in": 10, "tokens_out": 300,
                     "max_tokens": 8192, "http": 200})
    rec_q = runner._process_one("V3-S1", 1, b"png",
                                db["V3-S1"]["questions"], 100, "none",
                                "qwen")
    assert rec_q["max_tokens"] == 8192
    assert rec_q["truncated"] is False
    # обратная совместимость: max_tokens в ответе клиента может отсутствовать
    monkeypatch.setattr(
        runner.client_vision, "ask_qwen",
        lambda png: {"status": "ok", "answer": "текст", "latency_ms": 1.0,
                     "tokens_in": 10, "tokens_out": 300, "http": 200})
    rec_q2 = runner._process_one("V3-S1", 1, b"png",
                                 db["V3-S1"]["questions"], 100, "none",
                                 "qwen")
    assert rec_q2["truncated"] is False


def test_client_passes_model_max_tokens(monkeypatch):
    """M2/M3: ask_nemotron/ask_qwen передают именно свой лимит в payload."""
    from vision_bench import client_vision
    monkeypatch.setattr(
        client_vision, "vision_request",
        lambda **kw: {"got": kw})
    import requests  # noqa: F401
    monkeypatch.setattr(client_vision.config, "NEMOTRON_BASE_URL", "http://x")
    monkeypatch.setattr(client_vision.config, "NEMOTRON_API_KEY", "k")
    monkeypatch.setattr(client_vision.config, "NEMOTRON_MODEL", "m")
    r = client_vision.ask_nemotron(b"png")
    assert r["got"]["max_tokens"] == config.NEMOTRON_MAX_TOKENS
    assert r["got"]["extra"]["top_k"] == config.NEMOTRON_TOP_K
    assert r["got"]["extra"]["repetition_penalty"] == \
        config.NEMOTRON_REPETITION_PENALTY

    import config as root_config
    monkeypatch.setattr(root_config, "API_URL", "http://x")
    monkeypatch.setattr(root_config, "BEARER", "b")
    monkeypatch.setattr(root_config, "LLM", "m")
    rq = client_vision.ask_qwen(b"png")
    assert rq["got"]["max_tokens"] == config.QWEN_MAX_TOKENS
