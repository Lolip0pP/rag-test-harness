"""C1: эталонные таблицы для TEDS из спеков корпуса (corpus.py).

Спеки v3/v3.1 уже содержат `rows` табличных фактов — это и есть
эталонная структура таблиц. Модуль собирает их в поле "tables" БД
вопросов: [{page, rows, fact_id}, ...] — привязка к странице: явный
"page" факта, иначе 1 (корпус v3/v3.1 — одностраничные, кроме S4/S8,
где таблиц нет). STMT-TB-1 (реальная выписка, 403 стр.) и EXT-*
(ParseBench) эталонов таблиц не получают — TEDS считается только
по страницам, где эталон задан (n_teds_pages в evaluation.json).

CLI: python -m vision_bench.reference_tables [--db PATH]
MERGE-обновление: существующие записи только дополняются полем
"tables", остальные (STMT/EXT) не трогаются.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from vision_bench.corpus import _v31_specs, _v3_specs, QUESTIONS_DB


def collect_reference_tables() -> dict:
    """{spec_id: [{"page": n, "rows": [[...]], "fact_id": fid}, ...]}."""
    out = {}
    for spec in _v3_specs() + _v31_specs():
        tables = []
        for fact in spec["facts"]:
            if fact.get("type") != "table" or not fact.get("rows"):
                continue
            tables.append({
                "page": fact.get("page", 1),
                "rows": fact["rows"],
                "fact_id": fact.get("fact_id"),
            })
        if tables:
            out[spec["id"]] = tables
    return out


def inject_reference_tables(db: dict, refs: dict = None) -> dict:
    """Дополняет записи БД полем "tables" (idempotent, merge-safe)."""
    refs = refs if refs is not None else collect_reference_tables()
    for spec_id, tables in refs.items():
        if spec_id in db:
            db[spec_id]["tables"] = tables
    return db


def main():
    ap = argparse.ArgumentParser(
        description="Инжект эталонных таблиц (TEDS) в questions.db.json")
    ap.add_argument("--db", default=str(QUESTIONS_DB))
    args = ap.parse_args()
    db_path = Path(args.db)
    db = json.loads(db_path.read_text(encoding="utf-8"))
    refs = collect_reference_tables()
    inject_reference_tables(db, refs)
    db_path.write_text(json.dumps(db, ensure_ascii=False, indent=2),
                       encoding="utf-8")
    n = sum(len(t) for t in refs.values())
    print(f"Инжектировано {n} эталонных таблиц "
          f"в {len(refs)} записей: {', '.join(refs)}")


if __name__ == "__main__":
    main()
