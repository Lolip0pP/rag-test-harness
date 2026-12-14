"""Оценка: exact_match + recomputed accuracy (без bad_render) + latency.

Для каждой модели:
  - accuracy_all: доля correct (все строки в знаменателе)
  - accuracy_good: доля correct (только good pages, без bad_render)
  - fallback_rate: доля bad_render страниц
  - latency p50/p90/p95
"""
import json
import statistics
from pathlib import Path

from vision_bench.evaluation.exact_match import exact


def load_jsonl(run_dir: Path) -> list:
    """Загружает results.jsonl."""
    jsonl = run_dir / "results.jsonl"
    if not jsonl.exists():
        raise SystemExit(f"Нет {jsonl}")
    return [json.loads(l) for l in jsonl.read_text(encoding="utf-8").splitlines()
            if l.strip()]


def _pct(vals: list, p: float) -> float:
    """Перцентиль (linear interpolation)."""
    if not vals:
        return 0.0
    s = sorted(vals)
    if len(s) == 1:
        return float(s[0])
    idx = p / 100.0 * (len(s) - 1)
    lo = int(idx)
    hi = min(lo + 1, len(s) - 1)
    frac = idx - lo
    return s[lo] * (1 - frac) + s[hi] * frac


def evaluate_model(rows: list, model: str, questions_db: dict) -> dict:
    """Оценка одной модели."""
    total = len(rows)
    correct = 0
    correct_good = 0
    bad_count = 0
    good_count = 0
    latencies = []

    for r in rows:
        if r["model"] != model:
            continue
        # Exact match
        qid = r["questions"][0] if r["questions"] else None
        expected = None
        expected_type = None
        if qid:
            for fid, entry in questions_db.items():
                for q in entry["questions"]:
                    if q["question_id"] == qid:
                        expected = q["expected"]
                        expected_type = q["q_type"]
                        break
        exc = exact(expected, expected_type or "text", r["answer"]) if expected else None
        r["exact"] = exc
        is_correct = (exc == 1)
        if is_correct:
            correct += 1
        # Bad render?
        is_bad = r.get("bad_render") is True
        if is_bad:
            bad_count += 1
        else:
            good_count += 1
            if is_correct:
                correct_good += 1
        latencies.append(r["latency_ms"])

    return {
        "model": model,
        "n_total": total,
        "accuracy_all": round(correct / total, 4) if total else 0.0,
        "n_bad_render": bad_count,
        "n_good": good_count,
        "fallback_rate": round(bad_count / total, 4) if total else 0.0,
        "accuracy_good": round(correct_good / good_count, 4) if good_count else 0.0,
        "latency_p50_ms": round(_pct(latencies, 50), 1),
        "latency_p90_ms": round(_pct(latencies, 90), 1),
        "latency_p95_ms": round(_pct(latencies, 95), 1),
        "latency_max_ms": round(max(latencies), 1) if latencies else 0.0,
    }


def evaluate(run_dir: Path, questions_db: dict) -> dict:
    """Оценка всего прогона. Возвращает {model: stats}."""
    rows = load_jsonl(run_dir)
    result = {}
    for model in ("nemotron", "qwen"):
        result[model] = evaluate_model(rows, model, questions_db)
    # Сохраняем
    out = run_dir / "evaluation.json"
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2),
                   encoding="utf-8")
    print(f"\n=== Evaluation ===")
    for model, s in result.items():
        print(f"  {model}: acc_all={s['accuracy_all']:.3f} "
              f"acc_good={s['accuracy_good']:.3f} "
              f"fallback={s['fallback_rate']:.3f} "
              f"lat_p50={s['latency_p50_ms']:.0f}ms "
              f"p95={s['latency_p95_ms']:.0f}ms")
    return result


def main():
    import argparse
    ap = argparse.ArgumentParser(description="Vision-bench evaluation")
    ap.add_argument("run_dir", help="папка results/run_...")
    ap.add_argument("--db", default=None)
    args = ap.parse_args()
    from vision_bench import config
    run_dir = Path(args.run_dir)
    db_path = Path(args.db) if args.db else config.BASE_DIR / "ground_truth" / "vision_questions.db.json"
    questions_db = json.loads(db_path.read_text(encoding="utf-8"))
    evaluate(run_dir, questions_db)


if __name__ == "__main__":
    main()
