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

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import config  # noqa: E402
from evaluation import aggregator  # noqa: E402
from evaluation.exact_match import exact  # noqa: E402
from evaluation.llm_judge import judge  # noqa: E402
from evaluation.rubric import composite, verdict  # noqa: E402

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s %(levelname)-7s %(message)s",
                    datefmt="%H:%M:%S")
log = logging.getLogger("evaluate")

JUDGE_WORKERS = int(__import__("os").getenv("JUDGE_WORKERS", "4"))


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

    # 3b: judge — только для status ok (error и out_of_context не судим)
    todo = [r for r in rows if r.get("status") == "ok"]
    no_judge = [r for r in rows if r not in todo]
    for r in no_judge:
        r["accuracy"] = r["completeness"] = r["no_halluc"] = None
        r["judge_reason"] = None

    t0 = time.time()
    with ThreadPoolExecutor(max_workers=judge_workers) as ex:
        futs = {ex.submit(judge, r.get("question", ""),
                          r.get("expected") or "", r.get("answer", "")): r
                for r in todo}
        done = 0
        for fut in as_completed(futs):
            r = futs[fut]
            done += 1
            try:
                j = fut.result()
            except Exception as e:
                j = {"accuracy": 0, "completeness": 0, "no_halluc": 0,
                     "verdict": "error", "reason": str(e)[:200]}
            r["accuracy"] = j.get("accuracy")
            r["completeness"] = j.get("completeness")
            r["no_halluc"] = j.get("no_halluc")
            r["judge_verdict"] = j.get("verdict")
            r["judge_reason"] = j.get("reason")
            if done % 10 == 0 or done == len(todo):
                log.info(f"judge: {done}/{len(todo)} "
                         f"({time.time() - t0:.0f} с)")

    # 3c: rubric — composite + verdict
    for r in rows:
        j = {"accuracy": r.get("accuracy"),
             "completeness": r.get("completeness"),
             "no_halluc": r.get("no_halluc"),
             "verdict": r.get("judge_verdict")}
        if r.get("status") == "error":
            r["composite"] = None
        else:
            r["composite"] = round(
                composite(_qtype(r), r.get("exact"), j), 3)
        r["verdict"] = verdict(r["composite"], r.get("status"), j) \
            if r.get("composite") is not None else r.get("status")

    # агрегация: единый DataFrame -> CSV + JSON
    df = aggregator.to_frame(rows)
    csv_path, json_path = aggregator.save(run_dir, df)
    log.info(f"Сохранено: {csv_path}")
    log.info(f"Полный аудит: {json_path}")

    # сводка по режимам
    import polars as pl
    summary = df.group_by("mode").agg([
        pl.col("composite").mean().alias("composite_mean"),
        pl.col("composite").count().alias("n_scored"),
        pl.col("latency_ms").median().alias("latency_median_ms"),
    ])
    print("\n=== Сводка по режимам ===")
    print(summary)
    by_status = df.group_by("status").agg(pl.len().alias("n"))
    print("\n=== Статусы ===")
    print(by_status)
    return csv_path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir", help="папка results/run_...")
    ap.add_argument("--judge-workers", type=int, default=JUDGE_WORKERS)
    args = ap.parse_args()
    evaluate(Path(args.run_dir), args.judge_workers)


if __name__ == "__main__":
    main()
