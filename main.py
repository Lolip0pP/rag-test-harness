"""RAG Test Harness — полный цикл: preflight → прогон → оценка → отчёт.

RAG-настройки OpenWebUI экзогенны: меняются вручную в UI между прогонами
и в запрос не передаются. Таблица прогонов — RUNS.md.

Запуск:
  python main.py                           # все файлы, все режимы
  python main.py --files PDF-S1 PDF-S3     # только выбранные
  python main.py --modes rag_hybrid        # только выбранные режимы
  python main.py --repeats 3               # повторов на задачу
"""
import argparse
import json
import sys
from pathlib import Path

# Windows: консоль cp1251 не печатает box-drawing символы таблиц polars
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

sys.path.insert(0, str(Path(__file__).resolve().parent))

import config  # noqa: E402
from client.preflight import preflight  # noqa: E402
from evaluation.evaluate import evaluate  # noqa: E402
from report.report import build as build_report  # noqa: E402
from runner.run import run as run_tests  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description="RAG Test Harness")
    ap.add_argument("--skip-preflight", action="store_true",
                    help="не запускать preflight-проверки")
    ap.add_argument("--files", nargs="*", default=None,
                    help="id файлов (по умолчанию все выбранного корпуса)")
    ap.add_argument("--corpus", default="v2", choices=["v1", "v2", "both"],
                    help="корпус вопросов (по умолчанию v2; v1 — PDF-S1..S6)")
    ap.add_argument("--rephrased", action="store_true",
                    help="использовать перефразированные вопросы (2.4), "
                         "если они есть в questions.db.json")
    ap.add_argument("--modes", nargs="*", default=None,
                    help="режимы (по умолчанию все три)")
    ap.add_argument("--workers", type=int, default=None,
                    help="параллельных запросов (по умолчанию MAX_WORKERS из .env)")
    ap.add_argument("--repeats", type=int, default=None,
                    help="повторов на (файл×вопрос×режим), по умолчанию REPEATS из .env")
    args = ap.parse_args()

    if args.repeats:
        config.REPEATS = args.repeats

    db = json.loads(config.QUESTIONS_DB.read_text(encoding="utf-8"))
    if args.corpus != "both":
        db = {k: v for k, v in db.items()
              if v.get("corpus", "v1") == args.corpus}
    extra_meta = {"questions_rephrased": bool(args.rephrased)}
    if args.rephrased:
        n_rep, n_miss = 0, 0
        for v in db.values():
            for q in v["questions"]:
                if q.get("rephrased"):
                    q["question"] = q["rephrased"]
                    n_rep += 1
                else:
                    n_miss += 1
        extra_meta.update(rephrased_applied=n_rep, rephrased_missing=n_miss)
        print(f"Перефразированные вопросы: {n_rep} применено, "
              f"{n_miss} без перефразы (оригинал). "
              f"Собрать: python -m generation.build_rephrased --corpus {args.corpus}")
    files = args.files or (config.BENCH_FILES or list(db.keys()))
    modes = args.modes or list(config.MODES)

    if not args.skip_preflight:
        print("=" * 60)
        print("ПРЕФЛАЙТ")
        print("=" * 60)
        if not preflight(modes=modes):
            raise SystemExit("Preflight не прошёл — прогон отменён.\n"
                             "Проверьте: OpenWebUI, LiteLLM, доступ к API, "
                             "RAG-индексацию.")

    print("=" * 60)
    print(f"ПРОГОН: {len(files)} файлов × {len(modes)} режимов")
    print("=" * 60)
    run_dir = run_tests(files, modes, args.workers, extra_meta=extra_meta)

    print("=" * 60)
    print("ОЦЕНКА (exact + LLM-judge + rubric)")
    print("=" * 60)
    evaluate(run_dir)

    print("=" * 60)
    print("ОТЧЁТ")
    print("=" * 60)
    build_report(run_dir)
    print(f"\nГотово. Результаты: {run_dir}")


if __name__ == "__main__":
    main()
