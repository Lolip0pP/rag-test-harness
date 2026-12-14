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


def _png_to_data_url(png_bytes: bytes) -> str:
    b64 = base64.b64encode(png_bytes).decode("ascii")
    return f"data:image/png;base64,{b64}"


def vision_request(
    base_url: str,
    api_key: str,
    model: str,
    png_bytes: bytes,
    prompt: str,
    timeout: float = None,
    temperature: float = 0.0,
    max_tokens: int = 4096,
) -> dict:
    """Один vision-запрос к LiteLLM. Возвращает dict:
        status: "ok" | "error"
        answer: str (markdown или <predict_*> теги)
        latency_ms: float
        tokens_in: int | None
        tokens_out: int | None
        http: int | None
        raw: dict | str (исходный ответ или текст ошибки)
    """
    base_url = base_url.rstrip("/")
    if not base_url.endswith("/v1"):
        base_url = f"{base_url}/v1"

    payload = {
        "model": model,
        "messages": [
            {"role": "user", "content": [
                {"type": "image_url",
                 "image_url": {"url": _png_to_data_url(png_bytes)}},
                {"type": "text", "text": prompt},
            ]},
        ],
        "stream": False,
        "temperature": temperature,
        "max_tokens": max_tokens,
    }

    t0 = time.time()
    res = {
        "status": "error", "answer": "", "latency_ms": 0,
        "tokens_in": None, "tokens_out": None,
        "http": None, "raw": "",
    }
    try:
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
    except requests.RequestException as e:
        res["latency_ms"] = (time.time() - t0) * 1000
        res["raw"] = f"{type(e).__name__}: {e}"
        return res


def ask_nemotron(png_bytes: bytes, timeout: float = None) -> dict:
    """Запрос к Nemotron (TASK_PROMPT, <predict_*> теги)."""
    if not config.NEMOTRON_BASE_URL or not config.NEMOTRON_API_KEY:
        raise RuntimeError("NEMOTRON_BASE_URL / NEMOTRON_API_KEY не заданы в .env")
    return vision_request(
        base_url=config.NEMOTRON_BASE_URL,
        api_key=config.NEMOTRON_API_KEY,
        model=config.NEMOTRON_MODEL,
        png_bytes=png_bytes,
        prompt=prompts.TASK_PROMPT,
        timeout=timeout,
    )


def ask_qwen(png_bytes: bytes, timeout: float = None) -> dict:
    """Запрос к Qwen3.8 (FALLBACK_PROMPT, markdown)."""
    # Переиспользуем API_URL и BEARER из корневой config (RAG-харнесс)
    import config as root_config
    if not root_config.API_URL or not root_config.BEARER:
        raise RuntimeError("API_URL / BEARER не заданы в .env")
    return vision_request(
        base_url=root_config.API_URL,
        api_key=root_config.BEARER,
        model=root_config.LLM,
        png_bytes=png_bytes,
        prompt=prompts.FALLBACK_PROMPT,
        timeout=timeout,
    )
