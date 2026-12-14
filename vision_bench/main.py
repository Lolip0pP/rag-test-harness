"""Vision-bench: полный цикл (runner → evaluate → report).

Запуск:
  python -m vision_bench.main                  # все файлы
  python -m vision_bench.main --files V3-S1    # только выбранные
"""
import argparse
import json
import logging
import sys
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from vision_bench import config
from vision_bench.runner import run, load_questions_db
from vision_bench.evaluation.evaluate import evaluate
from vision_bench.report import build_report

log = logging.getLogger("vision_bench.main")


def main():
    ap = argparse.ArgumentParser(description="Vision-bench: Nemotron vs Qwen3.8")
    ap.add_argument("--files", nargs="*", default=None,
                    help="spec_ids (по умолчанию все)")
    ap.add_argument("--workers", type=int, default=2,
                    help="параллельных запросов")
    ap.add_argument("--db", default=None,
                    help="путь к questions.db.json")
    args = ap.parse_args()

    # Preflight
    print("=" * 60)
    print("PREFLIGHT")
    print("=" * 60)
    ok = True
    if not config.NEMOTRON_BASE_URL or not config.NEMOTRON_API_KEY:
        print("  FAIL: NEMOTRON_BASE_URL / NEMOTRON_API_KEY не заданы в .env")
        ok = False
    # LLM / BEARER — в корневом config (RAG-харнесс)
    import config as root_config
    if not root_config.LLM:
        print("  FAIL: LLM (Qwen) не задан в .env")
        ok = False
    if not ok:
        raise SystemExit("Preflight не прошёл — проверьте .env")
    print(f"  Nemotron: {config.NEMOTRON_MODEL} @ {config.NEMOTRON_BASE_URL}")
    print(f"  Qwen: {root_config.LLM}")
    print(f"  DPI: {config.PDF_DPI}, workers: {args.workers}")
    print("  PREFLIGHT: PASS")

    # Загрузка questions
    db_path = Path(args.db) if args.db else config.BASE_DIR / "ground_truth" / "vision_questions.db.json"
    questions_db = load_questions_db(db_path)
    files = args.files or list(questions_db.keys())

    # Run
    print("=" * 60)
    print(f"RUN: {len(files)} файлов")
    print("=" * 60)
    run_dir = run(files, questions_db, workers=args.workers)

    # Evaluate
    print("=" * 60)
    print("EVALUATE")
    print("=" * 60)
    evaluate(run_dir, questions_db)

    # Report
    print("=" * 60)
    print("REPORT")
    print("=" * 60)
    build_report(run_dir)

    print(f"\nГотово. Результаты: {run_dir}")


if __name__ == "__main__":
    main()
