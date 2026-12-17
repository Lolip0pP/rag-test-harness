"""Парсер ручных выгрузок OpenWebUI из excel_bench/results_manual/.

Именование (единственный контракт):
    <SCEN>__<approach>__run<k>.json   — экспорт чата OpenWebUI (Download → JSON)
    <SCEN>__<approach>__run<k>.txt    — fallback: просто текст ответа

Пример: M2__truncate_tool__run1.json, M5__full_context__run1.txt

Парсер терпим к структуре JSON: ищет первый список сообщений (role/content)
на любой глубине (как в экспорте одного чата, так и в bulk-экспорте),
берёт ПОСЛЕДНЕЕ непустое assistant-сообщение, вырезает <think>…,
и собирает метаданные (model, usage, timestamps), если они есть.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
NAME_RE = re.compile(r"^(?P<scen>[A-Za-z0-9]+)__"
                     r"(?P<approach>[A-Za-z0-9_]+)__"
                     r"(?P<run>run\d+)$", re.IGNORECASE)


def parse_name(path: Path) -> dict | None:
    m = NAME_RE.match(path.stem)
    if not m:
        return None
    d = m.groupdict()
    d["run_num"] = int(re.sub(r"\D", "", d["run"]) or 1)
    d["source"] = path.suffix.lower().lstrip(".")
    return d


def _find_message_lists(obj, depth=0):
    """Все списки {'role': ..., 'content': ...} на любой глубине JSON."""
    found = []
    if depth > 8:
        return found
    if isinstance(obj, list):
        if obj and all(isinstance(x, dict) and "role" in x for x in obj):
            found.append(obj)
        for x in obj:
            found.extend(_find_message_lists(x, depth + 1))
    elif isinstance(obj, dict):
        for v in obj.values():
            found.extend(_find_message_lists(v, depth + 1))
    return found


def _content_to_text(content) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):  # multimodal parts
        parts = []
        for p in content:
            if isinstance(p, dict) and isinstance(p.get("text"), str):
                parts.append(p["text"])
            elif isinstance(p, str):
                parts.append(p)
        return "\n".join(parts)
    return ""


def extract_chat(data) -> tuple[str, dict]:
    """(последний ответ assistant, метаданные)."""
    meta = {}
    best = ("", None)
    for msgs in _find_message_lists(data):
        for msg in msgs:
            if msg.get("role") != "assistant":
                continue
            text = _content_to_text(msg.get("content"))
            if not text.strip():
                # OpenWebUI иногда хранит контент в history.messages[*].content
                text = _content_to_text(msg.get("originalContent"))
            if text.strip():
                best = (text, msg)
    if best[1] is not None:
        msg = best[1]
        info = msg.get("info") or msg.get("meta") or {}
        if isinstance(info, dict):
            usage = info.get("usage") or (info.get("openai") or {}).get("usage") or {}
            if isinstance(usage, dict):
                meta["prompt_tokens"] = usage.get("prompt_tokens")
                meta["completion_tokens"] = usage.get("completion_tokens")
                meta["total_tokens"] = usage.get("total_tokens")
        for key in ("model", "model_name", "createdAt", "timestamp"):
            if msg.get(key) is not None:
                meta[key] = msg[key]
    answer = THINK_RE.sub("", best[0]).strip()
    return answer, meta


def load_export(path: Path) -> dict | None:
    """Читает выгрузку → {scenario, approach, run, answer, meta} или None.

    JSON: берёт последнее assistant-сообщение. Если assistant нет — ответ
    пустой (hit=0), НЕ fallback на raw JSON (иначе UUID/timestamp дают
    ложные хиты по numeric-вопросам). Raw-text fallback — только .txt.
    """
    name = parse_name(path)
    if name is None:
        return None
    raw = path.read_text(encoding="utf-8", errors="replace")
    if path.suffix.lower() == ".txt":
        answer, meta = raw.strip(), {"source": "raw_text"}
    else:
        try:
            data = json.loads(raw)
        except json.JSONDecodeError:
            # не JSON — считаем сырым текстом ответа
            answer, meta = raw.strip(), {"source": "raw_text"}
        else:
            answer, meta = extract_chat(data)
            # Если assistant нет — ответ пустой (это ошибка/незавершённый чат)
            if not answer:
                meta["no_assistant"] = True
    return {"scenario": name["scen"].upper(),
            "approach": name["approach"].lower(),
            "run": name["run"], "run_num": name["run_num"],
            "answer": answer, "meta": meta, "path": str(path)}


def discover(results_dir: Path) -> list:
    out = []
    for p in sorted(Path(results_dir).iterdir()):
        if p.suffix.lower() in (".json", ".txt") and parse_name(p):
            rec = load_export(p)
            if rec:
                out.append(rec)
    return out
