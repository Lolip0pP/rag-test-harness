"""Сборка тестовых файлов + ground truth (questions.db.json).

Запуск:  python -m generation.build_all [--corpus v1|v2|both]
  v1 — PDF-S1..S6 (корпус v1, по умолчанию)
  v2 — PDF-V2-L02..L192 (корпус v2: длина 2k..192k токенов, категории G/L/M/N)
"""
import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config import DOCS_DIR, QUESTIONS_DB  # noqa: E402
from generation.specs import ALL_SPECS  # noqa: E402


def _db_entry(spec: dict, path: Path, facts: list, corpus: str) -> dict:
    questions = []
    for f in facts:
        q = {
            "question_id": f["fact_id"],
            "q_type": f["q_type"],
            "question": f["question"],
            "expected": f["expected"],
            "expected_type": f["expected_type"],
            "loc": f.get("loc", ""),
        }
        if corpus == "v2" and f["fact_id"].endswith("-G"):
            q["division"] = spec["division"]
        questions.append(q)
    entry = {
        "file": path.name,
        "file_type": "pdf" if spec["id"].startswith("PDF") else "xlsx",
        "auto": True,
        "corpus": corpus,
        "questions": questions,
    }
    if corpus == "v2":
        entry["target_tokens"] = spec["tokens"]
        entry["blocklist"] = spec["blocklist"]
    return entry


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*", default=None,
                    help="только эти id (PDF-S1 PDF-V2-L02 ...)")
    ap.add_argument("--corpus", default="v1", choices=["v1", "v2", "both"],
                    help="какой корпус собирать (по умолчанию v1)")
    args = ap.parse_args()

    v2 = args.corpus in ("v2", "both")
    v1 = args.corpus in ("v1", "both")

    DOCS_DIR.mkdir(parents=True, exist_ok=True)
    db = json.loads(QUESTIONS_DB.read_text(encoding="utf-8")) \
        if QUESTIONS_DB.exists() else {}

    if v1:
        for spec in ALL_SPECS:
            if args.only and spec["id"] not in args.only:
                continue
            t0 = time.time()
            from generation.pdf_generator import generate_pdf_spec
            path, facts = generate_pdf_spec(spec, DOCS_DIR)
            db[spec["id"]] = _db_entry(spec, path, facts, "v1")
            print(f"{spec['id']:10s} {path.stat().st_size / 1e6:8.2f} МБ  "
                  f"{len(facts)} вопросов  ({time.time() - t0:.1f} с)")

    if v2:
        from generation.pdf_generator_v2 import generate_pdf_spec_v2
        from generation.spec_pdf_v2 import build_v2_specs
        for spec in build_v2_specs():
            if args.only and spec["id"] not in args.only:
                continue
            t0 = time.time()
            path, facts = generate_pdf_spec_v2(spec, DOCS_DIR)
            db[spec["id"]] = _db_entry(spec, path, facts, "v2")
            print(f"{spec['id']:14s} {path.stat().st_size / 1e6:8.2f} МБ  "
                  f"цель {spec['tokens'] / 1000:.0f}k токенов  "
                  f"{len(facts)} вопросов  ({time.time() - t0:.1f} с)")

    # Убираем записи файлов, которых больше нет в ALL_SPECS
    # (например, заархивированные XLSX-S*), чтобы БД не «воскресала»
    if v1:
        known = {s["id"] for s in ALL_SPECS}
        db = {k: v for k, v in db.items() if k in known or k.startswith("PDF-V2")}
    QUESTIONS_DB.write_text(
        json.dumps(db, ensure_ascii=False, indent=2), encoding="utf-8")
    total_q = sum(len(v["questions"]) for v in db.values())
    print(f"\nGround truth: {QUESTIONS_DB}  ({len(db)} файлов, {total_q} вопросов)")


if __name__ == "__main__":
    main()
