"""Прямые вызовы LiteLLM (LLM / embedding / rerank / judge)."""
import json
import re

import requests
import urllib3

import config

urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

_HEADERS = {
    "Content-Type": "application/json",
    "Authorization": f"Bearer {config.BEARER}",
}


def litellm_available() -> bool:
    """GET /v1/models — проверка подключения и ключа."""
    try:
        r = requests.get(f"{config.API_URL}/models", headers=_HEADERS,
                         verify=config.VERIFY_SSL, timeout=15)
        return r.status_code == 200
    except requests.RequestException:
        return False


def chat(model: str, prompt: str, system: str = None,
         temperature: float = 0.1, max_tokens: int = 1500,
         timeout: float = 180) -> str:
    """Один chat-запрос. Возвращает text (или бросает исключение)."""
    messages = []
    if system:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": prompt})
    r = requests.post(
        f"{config.API_URL}/chat/completions",
        headers=_HEADERS,
        json={"model": model, "messages": messages, "temperature": temperature,
              "max_tokens": max_tokens},
        verify=config.VERIFY_SSL, timeout=timeout,
    )
    r.raise_for_status()
    msg = r.json()["choices"][0]["message"]
    content = msg.get("content")
    if content is None:
        # некоторые reasoning-модели возвращают None в content
        content = msg.get("reasoning_content") or ""
    return content


def chat_json(model: str, prompt: str, system: str = None) -> dict:
    """Chat-запрос с разбором JSON из ответа (терпимо к лишнему тексту).

    Берёт ПЕРВОЕ валидное JSON-объект: модель иногда дублирует объект
    или добавляет хвост («Extra data: line 2» — судья, 12.03.2026)."""
    text = chat(model, prompt, system=system)
    dec = json.JSONDecoder()
    for i, ch in enumerate(text):
        if ch != "{":
            continue
        try:
            obj, _ = dec.raw_decode(text[i:])
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict):
            return obj
    raise ValueError(f"JSON не найден в ответе модели: {text[:300]}")


def rerank(query: str, documents: list, top_n: int = None,
           timeout: float = 60) -> list:
    """Rerank: POST {API_URL}/rerank (модель RERANK_MODEL).

    Возвращает список {index, relevance_score}, отсортированный по
    relevance_score по убыванию. `index` — позиция документа в `documents`.
    (Тот же endpoint/модель, что использует OpenWebUI для hybrid-реранка.)
    """
    payload = {"model": config.RERANK_MODEL, "query": query,
               "documents": list(documents)}
    if top_n is not None:
        payload["top_n"] = top_n
    r = requests.post(
        f"{config.API_URL}/rerank",
        headers=_HEADERS,
        json=payload,
        verify=config.VERIFY_SSL,
        timeout=timeout,
    )
    r.raise_for_status()
    results = (r.json() or {}).get("results", []) or []
    results = [x for x in results if isinstance(x, dict) and "index" in x]
    return sorted(results, key=lambda x: x.get("relevance_score", 0.0),
                  reverse=True)
