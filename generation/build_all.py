"""Сборка всех тестовых файлов + ground truth (questions.db.json).

Запуск:  python -m generation.build_all  (из корня проекта)
или:     python generation/build_all.py --only PDF-S1 XLSX-S6
"""
import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config import DOCS_DIR, QUESTIONS_DB  # noqa: E402
from generation.specs import ALL_SPECS  # noqa: E402

_KINDS = {s["id"][:3]: s for s in ALL_SPECS}


def build_one(spec: dict) -> tuple:
    if spec["id"].startswith("PDF"):
        from generation.pdf_generator import generate_pdf_spec
    else:
        from generation.xlsx_generator import generate_xlsx_spec
    return generate_pdf_spec if spec["id"].startswith("PDF") else generate_xlsx_spec, \
        spec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*", default=None,
                    help="только эти id (PDF-S1 XLSX-S3 ...)")
    args = ap.parse_args()

    DOCS_DIR.mkdir(parents=True, exist_ok=True)
    db = json.loads(QUESTIONS_DB.read_text(encoding="utf-8")) \
        if QUESTIONS_DB.exists() else {}

    for spec in ALL_SPECS:
        if args.only and spec["id"] not in args.only:
            continue
        t0 = time.time()
        gen, _ = build_one(spec)
        path, facts = gen(spec, DOCS_DIR)
        size_mb = path.stat().st_size / (1024 * 1024)
        kind = "pdf" if spec["id"].startswith("PDF") else "xlsx"
        db[spec["id"]] = {
            "file": path.name,
            "file_type": kind,
            "auto": True,
            "questions": [
                {
                    "question_id": f["fact_id"],
                    "q_type": f["q_type"],
                    "question": f["question"],
                    "expected": f["expected"],
                    "expected_type": f["expected_type"],
                    "loc": f.get("loc", ""),
                }
                for f in facts
            ],
        }
        print(f"{spec['id']:10s} {size_mb:8.2f} МБ  {path.stat().st_size//1024:7d} КБ"
              f"  {len(facts)} вопросов  ({time.time() - t0:.1f} с)")

    # Убираем записи файлов, которых больше нет в ALL_SPECS
    # (например, заархивированные XLSX-S*), чтобы БД не «воскресала»
    known = {s["id"] for s in ALL_SPECS}
    db = {k: v for k, v in db.items() if k in known}
    QUESTIONS_DB.write_text(
        json.dumps(db, ensure_ascii=False, indent=2), encoding="utf-8")
    total_q = sum(len(v["questions"]) for v in db.values())
    print(f"\nGround truth: {QUESTIONS_DB}  ({len(db)} файлов, {total_q} вопросов)")


if __name__ == "__main__":
    main()
