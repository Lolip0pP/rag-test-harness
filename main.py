"""RAG Test Harness — полный цикл: preflight → прогон → оценка → отчёт.

Запуск:
  python main.py                          # все 12 файлов, 3 режима
  python main.py --files PDF-S1 XLSX-S1   # только выбранные
  python main.py --modes rag_vector       # только выбранные режимы
"""
import argparse
import sys
from pathlib import Path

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
                    help="id файлов (по умолчанию все)")
    ap.add_argument("--modes", nargs="*", default=None,
                    help="режимы (по умолчанию все три)")
    ap.add_argument("--workers", type=int, default=None,
                    help="параллельных запросов (по умолчанию MAX_WORKERS из .env)")
    args = ap.parse_args()

    if not args.skip_preflight:
        print("=" * 60)
        print("ПРЕФЛАЙТ")
        print("=" * 60)
        if not preflight():
            raise SystemExit("Preflight не прошёл — прогон отменён.\n"
                             "Проверьте: OpenWebUI, LiteLLM, доступ к API, "
                             "RAG-индексацию.")

    from generation.specs import ALL_SPECS
    files = args.files or [s["id"] for s in ALL_SPECS]
    modes = args.modes or list(config.MODES)

    print("=" * 60)
    print(f"ПРОГОН: {len(files)} файлов × {len(modes)} режимов")
    print("=" * 60)
    run_dir = run_tests(files, modes, args.workers)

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
