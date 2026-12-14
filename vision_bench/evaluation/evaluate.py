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

from vision_bench.evaluation.exact_match import (extract_numbers,  # noqa: F401
                                                  norm_text, parse_number)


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


def _fact_index(questions_db: dict) -> dict:
    """question_id -> {expected, q_type} по всей БД."""
    idx = {}
    for entry in questions_db.values():
        for q in entry["questions"]:
            idx[q["question_id"]] = {"expected": q["expected"],
                                     "q_type": q["q_type"]}
    return idx


def fact_present(expected: str, q_type: str, answer: str) -> int:
    """Presence-метрика для extraction: факт присутствует в извлечённом
    Markdown страницы?

    numeric: число-эталон встречается среди чисел ответа (с допуском);
    text: нормализованный эталон — подстрока нормализованного ответа.
    Это НЕ «итоговое число ответа» (как в RAG-харнессе): страница
    содержит много фактов, извлечение — весь контент страницы.
    """
    if not expected or not answer:
        return 0
    if q_type == "numeric":
        try:
            exp = parse_number(expected)
        except ValueError:
            return 0
        tol = max(abs(exp) * 1e-6, 0.01)
        return 1 if any(abs(n - exp) <= tol
                        for n in extract_numbers(answer)) else 0
    e = norm_text(expected)
    return 1 if e and e in norm_text(answer) else 0


def evaluate_model(rows: list, model: str, questions_db: dict) -> dict:
    """Оценка одной модели: presence по КАЖДОМУ вопросу страницы.

    Единица метрики — (page × question), не page: одна страница несёт
    несколько фактов, все проверяются против одного extraction.
    """
    fidx = _fact_index(questions_db)
    per_question = []
    latencies = []

    for r in rows:
        if r["model"] != model:
            continue
        is_bad = r.get("bad_render") is True
        for qid in r["questions"]:
            meta = fidx.get(qid, {})
            expected = meta.get("expected")
            q_type = meta.get("q_type", "text")
            hit = fact_present(expected, q_type, r["answer"])
            per_question.append({
                "file_id": r["file_id"], "page": r["page"], "qid": qid,
                "expected": expected, "q_type": q_type, "hit": hit,
                "bad_render": is_bad, "latency_ms": r["latency_ms"],
            })
        latencies.append(r["latency_ms"])

    n_total = len(per_question)
    correct = sum(p["hit"] for p in per_question)
    good = [p for p in per_question if not p["bad_render"]]
    correct_good = sum(p["hit"] for p in good)

    return {
        "model": model,
        "n_pages": sum(1 for r in rows if r["model"] == model),
        "n_questions": n_total,
        "accuracy_all": round(correct / n_total, 4) if n_total else 0.0,
        "n_bad_render": sum(1 for r in rows
                            if r["model"] == model and r.get("bad_render") is True),
        "n_good_pages": len(good) and len({(p['file_id'], p['page']) for p in good}),
        "fallback_rate": round(
            sum(1 for r in rows if r["model"] == model and r.get("bad_render") is True)
            / max(1, sum(1 for r in rows if r["model"] == model)), 4),
        "accuracy_good": round(correct_good / len(good), 4) if good else 0.0,
        "latency_p50_ms": round(_pct(latencies, 50), 1),
        "latency_p90_ms": round(_pct(latencies, 90), 1),
        "latency_p95_ms": round(_pct(latencies, 95), 1),
        "latency_max_ms": round(max(latencies), 1) if latencies else 0.0,
        "details": per_question,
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
        misses = [d for d in s.get("details", []) if not d["hit"]]
        for d in misses:
            print(f"    MISS: {d['file_id']} p{d['page']} {d['qid']} "
                  f"expected={d['expected']!r} (bad_render={d['bad_render']})")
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
