"""Vision-запросы к LiteLLM (Nemotron и Qwen3.8).

Обе модели принимают PNG-изображения в формате OpenAI vision:
    messages = [{"role": "user", "content": [
        {"type": "image_url", "image_url": {"url": "data:image/png;base64,..."}},
        {"type": "text", "text": prompt},
    ]}]

Nemotron (Nestle/Nemotron-3.5-Parse) — TASK_PROMPT, возвращает <predict_*> теги.
Qwen3.8 (NESTLE/Qwen3.8-27B-FP8) — FALLBACK_PROMPT, возвращает markdown.
"""
from __future__ import annotations

import base64
import logging
import time
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FuturesTimeoutError
from pathlib import Path

import requests
import urllib3

from vision_bench import config
from vision_bench import prompts

urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)
log = logging.getLogger("vision_bench.client")


def _headers(api_key: str) -> dict:
    return {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {api_key}",
    }


def _png_to_data_url(png_bytes: bytes, mime: str = "image/png") -> str:
    b64 = base64.b64encode(png_bytes).decode("ascii")
    return f"data:{mime};base64,{b64}"


def vision_request(
    base_url: str,
    api_key: str,
    model: str,
    png_bytes: bytes,
    prompt: str,
    timeout: float = None,
    temperature: float = 0.0,
    max_tokens: int = 4096,
    extra: dict = None,
    mime: str = "image/png",
) -> dict:
    """Один vision-запрос к LiteLLM. Возвращает dict:
        status: "ok" | "error"
        answer: str (markdown или <predict_*> теги)
        latency_ms: float
        tokens_in: int | None
        tokens_out: int | None
        max_tokens: int (лимит, которым был сделан запрос)
        http: int | None
        raw: dict | str (исходный ответ или текст ошибки)

    extra: дополнительные параметры сэмплинга (top_k, repetition_penalty, ...),
    пробрасываются в payload как есть (LiteLLM передаёт их в бэкенд).
    """
    base_url = base_url.rstrip("/")
    if not base_url.endswith("/v1"):
        base_url = f"{base_url}/v1"

    payload = {
        "model": model,
        "messages": [
            {"role": "user", "content": [
                {"type": "image_url",
                 "image_url": {"url": _png_to_data_url(png_bytes, mime)}},
                {"type": "text", "text": prompt},
            ]},
        ],
        "stream": False,
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    if extra:
        payload.update(extra)

    t0 = time.time()
    res = {
        "status": "error", "answer": "", "latency_ms": 0,
        "tokens_in": None, "tokens_out": None,
        "max_tokens": max_tokens,
        "http": None, "raw": "",
    }

    def _do_request():
        r = requests.post(
            f"{base_url}/chat/completions",
            headers=_headers(api_key),
            json=payload,
            timeout=timeout or config.VISION_TIMEOUT_S,
            verify=config.VERIFY_SSL,
        )
        res["latency_ms"] = (time.time() - t0) * 1000
        res["http"] = r.status_code
        if r.status_code != 200:
            res["raw"] = r.text[:2000]
            return res
        data = r.json()
        choice = (data.get("choices") or [{}])[0]
        msg = choice.get("message") or {}
        content = msg.get("content") or ""
        res["answer"] = content
        usage = data.get("usage") or {}
        res["tokens_in"] = usage.get("prompt_tokens")
        res["tokens_out"] = usage.get("completion_tokens")
        res["status"] = "ok"
        res["raw"] = data
        return res

    # M9: requests-timeout действует на чтение сокета, а не на весь запрос —
    # медленно «капающий» сервер обходил 180 с (реальный случай: 370 c).
    # Жёсткий wall-clock дедлайн: запрос в отдельном потоке, ожидание с
    # таймаутом; при превышении — error-запись (поток-сирота добьёт сокет
    # своим read-timeout, метрику он уже не портит).
    deadline = config.WALL_CLOCK_TIMEOUT_S
    ex = ThreadPoolExecutor(max_workers=1, thread_name_prefix="vision-req")
    try:
        return ex.submit(_do_request).result(timeout=deadline)
    except FuturesTimeoutError:
        res["latency_ms"] = (time.time() - t0) * 1000
        res["status"] = "error"
        res["raw"] = f"WallClockTimeout: {deadline:.0f}s exceeded"
        return res
    finally:
        ex.shutdown(wait=False, cancel_futures=True)


def ask_nemotron(png_bytes: bytes, timeout: float = None) -> dict:
    """Запрос к Nemotron (TASK_PROMPT, <predict_*> теги)."""
    if not config.NEMOTRON_BASE_URL or not config.NEMOTRON_API_KEY:
        raise RuntimeError("NEMOTRON_BASE_URL / NEMOTRON_API_KEY не заданы в .env")
    # M2: лимит вывода по докам NVIDIA (max_new_tokens=8744) + greedy-сэмплинг.
    return vision_request(
        base_url=config.NEMOTRON_BASE_URL,
        api_key=config.NEMOTRON_API_KEY,
        model=config.NEMOTRON_MODEL,
        png_bytes=png_bytes,
        prompt=prompts.TASK_PROMPT,
        timeout=timeout,
        temperature=config.NEMOTRON_TEMPERATURE,
        max_tokens=config.NEMOTRON_MAX_TOKENS,
        extra={
            "top_k": config.NEMOTRON_TOP_K,
            "repetition_penalty": config.NEMOTRON_REPETITION_PENALTY,
        },
    )


def ask_nemotron_stage(png_bytes: bytes, *, prompt: str,
                       mime: str = "image/png", temperature: float = None,
                       repetition_penalty: float = None,
                       max_tokens: int = None, timeout: float = None) -> dict:
    """Один проход Nemotron с явными настройками (для triple_pass: fullpage /
    detection / crop). Настройки по умолчанию — как в single-руке."""
    if not config.NEMOTRON_BASE_URL or not config.NEMOTRON_API_KEY:
        raise RuntimeError("NEMOTRON_BASE_URL / NEMOTRON_API_KEY не заданы в .env")
    extra = {}
    if repetition_penalty is not None:
        extra["repetition_penalty"] = repetition_penalty
    return vision_request(
        base_url=config.NEMOTRON_BASE_URL,
        api_key=config.NEMOTRON_API_KEY,
        model=config.NEMOTRON_MODEL,
        png_bytes=png_bytes,
        prompt=prompt,
        timeout=timeout,
        temperature=config.NEMOTRON_TEMPERATURE if temperature is None
        else temperature,
        max_tokens=max_tokens or config.NEMOTRON_MAX_TOKENS,
        extra=extra or None,
        mime=mime,
    )


def ask_qwen(png_bytes: bytes, timeout: float = None) -> dict:
    """Запрос к Qwen3.8 (FALLBACK_PROMPT, markdown)."""
    # Переиспользуем API_URL и BEARER из корневой config (RAG-харнесс)
    import config as root_config
    if not root_config.API_URL or not root_config.BEARER:
        raise RuntimeError("API_URL / BEARER не заданы в .env")
    # M3: лимит вывода Qwen держим отдельно (32k+ контекст, 8192 безопасно).
    return vision_request(
        base_url=root_config.API_URL,
        api_key=root_config.BEARER,
        model=root_config.LLM,
        png_bytes=png_bytes,
        prompt=prompts.FALLBACK_PROMPT,
        timeout=timeout,
        max_tokens=config.QWEN_MAX_TOKENS,
    )
