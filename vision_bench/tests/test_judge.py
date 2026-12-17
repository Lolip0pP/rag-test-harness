"""Тесты judge_present (без сети: chat_json подменяется)."""
import vision_bench.evaluation.judge as judge_mod


def test_judge_present_true(monkeypatch):
    def fake_chat_json(model, prompt, system=None):
        assert "567" in prompt  # эталон попал в промпт
        return {"present": True, "reason": "значение в таблице"}

    monkeypatch.setattr(judge_mod, "chat_json", fake_chat_json)
    res = judge_mod.judge_present("значение для Q4", "567",
                                  "| Q4 | 567 |\nтекст")
    assert res == {"present": True, "reason": "значение в таблице"}


def test_judge_present_false(monkeypatch):
    monkeypatch.setattr(judge_mod, "chat_json",
                        lambda model, prompt, system=None:
                        {"present": False, "reason": "значения нет"})
    res = judge_mod.judge_present("q", "567", "пусто")
    assert res["present"] is False


def test_judge_retries_then_error(monkeypatch):
    calls = []

    def failing(model, prompt, system=None):
        calls.append(1)
        raise RuntimeError("connection reset")

    monkeypatch.setattr(judge_mod, "chat_json", failing)
    monkeypatch.setattr(judge_mod.time, "sleep", lambda s: None)
    res = judge_mod.judge_present("q", "567", "ответ", attempts=3)
    assert res["present"] is False
    assert "judge error" in res["reason"]
    assert len(calls) == 3  # ретраи


def test_judge_uses_judge_model_from_env(monkeypatch):
    """При preferred=JUDGE_MODEL (Qwen3.6) судья ходит именно в неё.
    (Дефолтный preferred — CLOUD/GLM-5.3-Flash, см. test_judge_present_uses_resolved_model.)"""
    seen = []

    def fake_chat_json(model, prompt, system=None):
        seen.append(model)
        return {"present": True, "reason": ""}

    monkeypatch.setattr(judge_mod, "_resolved_model", None)
    monkeypatch.setattr(judge_mod, "judge_available", lambda m, timeout=15: True)
    monkeypatch.setattr(judge_mod, "chat_json", fake_chat_json)
    import config as root_config
    judge_mod.judge_present("q", "e", "a", model=root_config.JUDGE_MODEL)
    assert seen == [root_config.JUDGE_MODEL]


# --- resolve_judge_model: preferred GLM -> fallback Qwen3.6 с подтверждением ---

import vision_bench.config as vb_config


def _reset(monkeypatch, available=False, auto=False, preferred="CLOUD/GLM-5.3-Flash"):
    monkeypatch.setattr(judge_mod, "_resolved_model", None)
    monkeypatch.setattr(judge_mod, "judge_available", lambda m, timeout=15: available)
    monkeypatch.setattr(vb_config, "PREFERRED_JUDGE_MODEL", preferred)
    monkeypatch.setattr(vb_config, "JUDGE_FALLBACK_AUTO", auto)


def test_resolve_preferred_available(monkeypatch):
    _reset(monkeypatch, available=True)
    assert judge_mod.resolve_judge_model(interactive=False) == "CLOUD/GLM-5.3-Flash"


def test_resolve_preferred_is_cached(monkeypatch):
    _reset(monkeypatch, available=True)
    first = judge_mod.resolve_judge_model(interactive=False)
    # повторный вызов не должен даже спрашивать availability
    monkeypatch.setattr(judge_mod, "judge_available",
                        lambda m, timeout=15: (_ for _ in ()).throw(AssertionError))
    assert judge_mod.resolve_judge_model(interactive=False) == first


def test_resolve_fallback_with_explicit_confirm(monkeypatch):
    _reset(monkeypatch, available=False)
    answers = iter(["y"])
    got = judge_mod.resolve_judge_model(interactive=True,
                                        _input=lambda *a, **k: next(answers))
    import config as root_config
    assert got == root_config.JUDGE_MODEL  # NESTLE/Qwen3.6-35b-a3B-fp8 из .env


def test_resolve_fallback_rejected_disables_judge(monkeypatch):
    _reset(monkeypatch, available=False)
    got = judge_mod.resolve_judge_model(interactive=True,
                                        _input=lambda *a, **k: "n")
    assert got is None


def test_resolve_fallback_auto_env_no_prompt(monkeypatch):
    _reset(monkeypatch, available=False, auto=True)
    def _no_input(*a, **k):
        raise AssertionError("не должен спрашивать в auto-режиме")
    import config as root_config
    assert judge_mod.resolve_judge_model(interactive=True,
                                         _input=_no_input) == root_config.JUDGE_MODEL


def test_resolve_noninteractive_without_confirm_disables(monkeypatch):
    _reset(monkeypatch, available=False)
    assert judge_mod.resolve_judge_model(interactive=False) is None


def test_resolve_da_confirmation(monkeypatch):
    _reset(monkeypatch, available=False)
    got = judge_mod.resolve_judge_model(interactive=True,
                                        _input=lambda *a, **k: "да")
    assert got is not None  # «да» тоже принимаем


def test_judge_present_uses_resolved_model(monkeypatch):
    monkeypatch.setattr(judge_mod, "_resolved_model", None)
    monkeypatch.setattr(judge_mod, "judge_available", lambda m, timeout=15: True)
    seen = []

    def fake_chat_json(model, prompt, system=None):
        seen.append(model)
        return {"present": True, "reason": ""}

    monkeypatch.setattr(judge_mod, "chat_json", fake_chat_json)
    judge_mod.judge_present("q", "e", "a")
    assert seen == ["CLOUD/GLM-5.3-Flash"]


def test_judge_present_disabled_model(monkeypatch):
    monkeypatch.setattr(judge_mod, "_resolved_model", None)
    monkeypatch.setattr(judge_mod, "resolve_judge_model",
                        lambda *a, **k: None)
    res = judge_mod.judge_present("q", "e", "a")
    assert res["present"] is False
    assert "disabled" in res["reason"]
