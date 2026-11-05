"""Оценка результатов прогона: exact (3a) + LLM-judge (3b) параллельно,
rubric (3c) + агрегация в CSV/JSON (aggregator).

Запуск:  python evaluation/evaluate.py results/run_YYYYmmdd_HHMMSS
"""
import argparse
import json
import logging
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import config  # noqa: E402
from evaluation import aggregator, stats  # noqa: E402
from evaluation.exact_match import exact  # noqa: E402
from evaluation.llm_judge import judge  # noqa: E402
from evaluation.rubric import classify, composite, is_correct, verdict  # noqa: E402

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s %(levelname)-7s %(message)s",
                    datefmt="%H:%M:%S")
log = logging.getLogger("evaluate")

JUDGE_WORKERS = int(__import__("os").getenv("JUDGE_WORKERS", "4"))


def load_db() -> dict:
    return json.loads(config.QUESTIONS_DB.read_text(encoding="utf-8"))


def _qtype(rec: dict) -> str:
    """Тип вопроса: numeric / factual / descriptive (или из ground truth)."""
    t = rec.get("q_type") or "descriptive"
    return t


def _expected_type(rec: dict) -> str:
    if rec.get("expected_type"):
        return rec["expected_type"]
    t = _qtype(rec)
    if t == "numeric":
        return "numeric"
    if t == "factual":
        return "text"
    return "none"


def evaluate(run_dir: Path, judge_workers: int = JUDGE_WORKERS) -> Path:
    run_dir = Path(run_dir)
    rows = aggregator.load_jsonl(run_dir)
    if not rows:
        raise SystemExit(f"Нет строк в {run_dir / 'results.jsonl'}")
    log.info(f"Строк: {len(rows)}, judge модель: {config.JUDGE_MODEL}, "
             f"workers: {judge_workers}")

    # 3a: exact — детерминированно, в основном потоке
    for r in rows:
        r["exact"] = exact(r.get("expected"), _expected_type(r),
                           r.get("answer", ""))

    # 3b: judge — только для status ok (error и out_of_context не судим).
    # Судья видит контекст, реально отправленный решателю (1.5).
    todo = [r for r in rows if r.get("status") == "ok"]
    no_judge = [r for r in rows if r not in todo]
    for r in no_judge:
        r["accuracy"] = r["completeness"] = r["no_halluc"] = None
        r["judge_reason"] = None

    t0 = time.time()
    with ThreadPoolExecutor(max_workers=judge_workers) as ex:
        futs = {ex.submit(judge, r.get("question", ""),
                          r.get("expected") or "", r.get("answer", ""),
                          r.get("context_snippet") or ""): r
                for r in todo}
        done = 0
        for fut in as_completed(futs):
            r = futs[fut]
            done += 1
            try:
                j = fut.result()
            except Exception as e:
                j = {"verdict": "error", "accuracy": 0,
                     "reason": str(e)[:200]}
            r["accuracy"] = j.get("accuracy")
            r["completeness"] = None  # устарело (legacy)
            r["no_halluc"] = None     # устарело: удалён из композита (1.5)
            r["judge_verdict"] = j.get("verdict")
            r["judge_reason"] = j.get("reason")
            if done % 10 == 0 or done == len(todo):
                log.info(f"judge: {done}/{len(todo)} "
                         f"({time.time() - t0:.0f} с)")

    # 3c: rubric — composite + verdict + исход (D1: для строк не-ok
    # composite НЕ вызывается — пишем None и явный outcome)
    for r in rows:
        j = {"accuracy": r.get("accuracy"),
             "completeness": r.get("completeness"),
             "no_halluc": r.get("no_halluc"),
             "verdict": r.get("judge_verdict")}
        if r.get("status") == "ok":
            r["composite"] = round(
                composite(_qtype(r), r.get("exact"), j), 3)
            r["verdict"] = verdict(r["composite"], "ok", j)
        else:
            r["composite"] = None
            r["verdict"] = r.get("status")
        # основная метрика: исход + correct (все не-correct = 0)
        r["outcome"] = classify(r, r.get("exact"), j)
        r["correct"] = is_correct(r["outcome"])

    # агрегация: единый DataFrame -> CSV + JSON
    df = aggregator.to_frame(rows)
    csv_path, json_path = aggregator.save(run_dir, df)
    log.info(f"Сохранено: {csv_path}")
    log.info(f"Полный аудит: {json_path}")

    # сверка знаменателя: строк должно быть = файлов×вопросов×режимов×повторов
    try:
        import json as _json
        meta = _json.loads((run_dir / "run_meta.json").read_text(
            encoding="utf-8"))
        db = load_db()
        planned = (sum(len(db.get(f, {}).get("questions", []))
                       for f in meta.get("files", []))
                   * len(meta.get("modes", []))
                   * int(config.REPEATS))
        if df.height != planned:
            log.warning(f"ЗНАМЕНАТЕЛЬ: строк {df.height}, "
                        f"план {planned} (файлы×вопросы×режимы×повторы) — "
                        f"проверьте пропуск задач/ретраи")
        else:
            log.info(f"Знаменатель сверен: строк {df.height} = план {planned}")
    except (OSError, ValueError) as e:
        log.warning(f"Сверка знаменателя не выполнена: {e}")

    # сводка по режимам (основная метрика accuracy_all, все строки в
    # знаменателе; composite — вторично)
    import polars as pl
    summary = stats.summary_frame(df)
    print("\n=== Сводка по режимам (accuracy_all = доля correct, "
          "все не-correct = 0) ===")
    print(summary)
    by_status = df.group_by("outcome").agg(pl.len().alias("n"))
    print("\n=== Исходы ===")
    print(by_status)
    n_jerr = df.filter(pl.col("judge_verdict") == "error").height
    if n_jerr:
        log.warning(f"JUDGE-ERROR: {n_jerr}/{df.height} строк без вердикта "
                    f"судьи (после ретраев) — классифицированы по "
                    f"эвристике; детали в колонке judge_reason")
    else:
        log.info("Judge-ошибок нет — все вердикты получены")

    # 4.2: парные сравнения режимов (McNemar + bootstrap)
    if df.get_column("mode").unique().len() > 1:
        pw = stats.pairwise_modes(df)
        print("\n=== Парные сравнения режимов (McNemar + bootstrap) ===")
        print(pl.DataFrame(pw))
    return csv_path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir", help="папка results/run_...")
    ap.add_argument("--judge-workers", type=int, default=JUDGE_WORKERS)
    args = ap.parse_args()
    evaluate(Path(args.run_dir), args.judge_workers)


if __name__ == "__main__":
    main()
