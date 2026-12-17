"""Vision-bench: полный цикл (runner → evaluate → report).

Запуск:
  python -m vision_bench.main                  # все файлы
  python -m vision_bench.main --files V3-S1    # только выбранные
  python -m vision_bench.main --dpis 150 200   # матрица DPI за один прогон
  python -m vision_bench.main --judge          # LLM-судья для промахов exact match
"""
import argparse
import logging
import sys
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from vision_bench import config
from vision_bench.runner import run, load_questions_db, resolve_dpis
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
    ap.add_argument("--pages", type=int, default=None,
                    help="ограничить число страниц (первые N) — smoke-прогон")
    ap.add_argument("--dpis", nargs="*", type=int, default=None,
                    help="матрица DPI (напр. --dpis 150 200); дефолт — VISION_DPI из .env")
    ap.add_argument("--judge", action="store_true", default=config.JUDGE_ENABLED,
                    help="LLM-судья для промахов exact match "
                         f"(категории: {','.join(config.JUDGE_CATEGORIES)}; JUDGE_MODEL из .env)")
    args = ap.parse_args()

    dpis = resolve_dpis(args.dpis)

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
    if args.judge and not root_config.JUDGE_MODEL:
        print("  FAIL: --judge включён, но JUDGE_MODEL не задан в .env")
        ok = False
    if not ok:
        raise SystemExit("Preflight не прошёл — проверьте .env")
    print(f"  Nemotron: {config.NEMOTRON_MODEL} @ {config.NEMOTRON_BASE_URL}")
    print(f"  Qwen: {root_config.LLM}")
    print(f"  DPI: {dpis}, workers: {args.workers}")
    if args.judge:
        print(f"  Judge: предпочтительно {config.PREFERRED_JUDGE_MODEL}, "
              f"fallback {root_config.JUDGE_MODEL} (спросим при недоступности; "
              f"категории: {','.join(config.JUDGE_CATEGORIES)})")
    print("  PREFLIGHT: PASS")

    # Загрузка questions
    db_path = Path(args.db) if args.db else config.BASE_DIR / "ground_truth" / "vision_questions.db.json"
    questions_db = load_questions_db(db_path)
    files = args.files or list(questions_db.keys())

    # Run
    print("=" * 60)
    print(f"RUN: {len(files)} файлов, dpi={dpis}")
    print("=" * 60)
    run_dir = run(files, questions_db, workers=args.workers,
                  max_pages=args.pages, dpis=dpis)

    # Evaluate
    print("=" * 60)
    print("EVALUATE")
    print("=" * 60)
    evaluate(run_dir, questions_db, use_judge=args.judge,
             judge_categories=config.JUDGE_CATEGORIES)

    # Report
    print("=" * 60)
    print("REPORT")
    print("=" * 60)
    build_report(run_dir)

    print(f"\nГотово. Результаты: {run_dir}")


if __name__ == "__main__":
    main()
