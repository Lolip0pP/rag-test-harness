r"""Markdown-validity rate (C2): доля страниц с валидной структурой.

Детерминированно и дёшево (без LLM): проверяем структурные признаки
извлечённого Markdown — то, что ломает прод-пайплайн downstream:
  * сбалансированные код-блоки (``` чётное число раз);
  * таблицы: строки с \| начинаются и заканчиваются \|, есть
    separator-строка (|---|), нет «оборванных» строк таблицы;
  * сбалансированные инлайн-маркеры (` и **) — грубый признак обрезки.

Пустой ответ (error/timeout) — невалидный: прод не сможет его распарсить.
Возвращает verdict 0/1 + список причин (для спот-чека в отчёте).
"""
from __future__ import annotations

import re

_SEPARATOR_RE = re.compile(r"^\s*\|?(\s*:?-{3,}:?\s*\|)+\s*(:?-{3,}:?\s*)?\|?\s*$")


def markdown_validity(md: str) -> dict:
    """Проверяет структурную валидность Markdown страницы.

    Returns: {"valid": 0|1, "issues": [str, ...]}
    """
    issues = []
    text = md or ""
    if not text.strip():
        return {"valid": 0, "issues": ["empty"]}

    # 1) Код-блоки ``` должны быть закрыты (чётное число ограждений)
    if text.count("```") % 2 != 0:
        issues.append("unbalanced_code_fence")

    # 2) Инлайн-обратные кавычки (грубый признак обрезки)
    if text.count("`") % 2 != 0:
        issues.append("unbalanced_inline_code")

    # 3) Таблицы
    lines = text.splitlines()
    table_lines = [(i, ln) for i, ln in enumerate(lines)
                   if ln.count("|") >= 2]
    if table_lines:
        # 3a: каждая строка таблицы начинается и заканчивается |
        bad_edges = [i for i, ln in table_lines
                     if not ln.strip().startswith("|")
                     or not ln.strip().endswith("|")]
        if bad_edges:
            issues.append("table_row_without_edge_pipes")
        # 3b: есть ли separator-строка под заголовком (markdown-таблица
        # без |---| рендерится как обычный текст)
        has_sep = any(_SEPARATOR_RE.match(ln) for _, ln in table_lines)
        if not has_sep:
            issues.append("table_without_separator_row")
        # 3c: консистентность числа колонок внутри одной таблицы
        # (разные |---|-блоки считаем отдельно)
        blocks = []
        cur = []
        prev_idx = None
        for i, ln in table_lines:
            if prev_idx is not None and i != prev_idx + 1:
                blocks.append(cur)
                cur = []
            cur.append((i, ln))
            prev_idx = i
        if cur:
            blocks.append(cur)
        for blk in blocks:
            ncols = {ln.count("|") for _, ln in blk}
            if len(ncols) > 1:
                issues.append("table_inconsistent_columns")
                break

    return {"valid": 0 if issues else 1, "issues": issues}


def validity_rate(rows: list) -> dict:
    """Rate по списку verdict'ов [{valid: 0|1}, ...] — доля валидных."""
    n = len(rows)
    if not n:
        return {"n": 0, "md_validity_rate": 0.0}
    k = sum(r["valid"] for r in rows)
    return {"n": n, "md_validity_rate": round(k / n, 4)}
