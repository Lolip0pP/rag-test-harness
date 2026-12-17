"""Скоринг ручных выгрузок excel_bench против scenarios.json.

Запуск:  python -m excel_bench.evaluation.evaluate [--dir results_manual]
Выход:   results_manual/evaluation.json + сводка в консоль.

Единица метрики — (сценарий × подход × прогон × вопрос). Все вопросы
в знаменателе (нет ответа / ошибка / отказ без основания = 0).
"""
from __future__ import annotations

import json
import statistics
from pathlib import Path

from excel_bench.evaluation.exact_match import match, split_segments
from excel_bench.evaluation.parse_openwebui import discover, parse_name

BENCH_DIR = Path(__file__).resolve().parent.parent
DEFAULT_RESULTS = BENCH_DIR / "results_manual"
SCENARIOS_PATH = BENCH_DIR / "scenarios.json"


def _scenario_index(db: dict) -> dict:
    return {sc["scenario_id"]: sc for sc in db["scenarios"]}


def _pct(vals, p):
    if not vals:
        return None
    s = sorted(vals)
    idx = p / 100.0 * (len(s) - 1)
    lo, hi = int(idx), min(int(idx) + 1, len(s) - 1)
    frac = idx - lo
    return s[lo] * (1 - frac) + s[hi] * frac


def score_export(rec: dict, scen: dict) -> list:
    """Оценка одной выгрузки по всем вопросам сценария."""
    qs = scen["questions"]
    segs = split_segments(rec["answer"], len(qs))
    used_segments = bool(segs)
    rows = []
    for i, q in enumerate(qs, 1):
        qnum = int(q["qid"].rsplit("Q", 1)[-1]) if "Q" in q["qid"] else i
        # qid вида M1-Q3 → номер после Q; сегмент ищем по этому номеру,
        # иначе по порядковому индексу
        seg = segs.get(qnum, segs.get(i)) if segs else None
        if seg is None and segs:
            seg = ""  # модель не ответила на этот вопрос
        text = seg if seg is not None else rec["answer"]
        hit = match(q.get("expected", ""), q["q_type"], text,
                    tol=q.get("tol"), alts=q.get("alt"))
        rows.append({
            "scenario": scen["scenario_id"], "qid": q["qid"],
            "q_type": q["q_type"], "expected": q.get("expected", ""),
            "approach": rec["approach"], "run": rec["run"],
            "hit": int(hit),
            "answered": bool((seg if segs else rec["answer"]).strip()),
            "segment_scoring": used_segments,
            "answer_snippet": (text or "")[:160],
        })
    return rows


def evaluate(results_dir: Path, db: dict) -> dict:
    exports = discover(results_dir)
    if not exports:
        raise SystemExit(f"Нет выгрузок в {results_dir} (см. EXPORT_FORMAT.md)")
    sidx = _scenario_index(db)
    unrecognized = [str(p) for p in sorted(Path(results_dir).iterdir())
                    if p.suffix.lower() in (".json", ".txt") and not parse_name(p)
                    and p.name != "evaluation.json"]

    details, skipped = [], list(unrecognized)
    for rec in exports:
        scen = sidx.get(rec["scenario"])
        if scen is None:
            skipped.append(rec["path"])
            continue
        details.extend(score_export(rec, scen))

    approaches = sorted({d["approach"] for d in details})

    def agg(rows):
        n = len(rows)
        hits = sum(r["hit"] for r in rows)
        lat = [r["meta_latency"] for r in rows if r.get("meta_latency")]
        return {
            "n_questions": n,
            "n_hits": hits,
            "accuracy": round(hits / n, 4) if n else 0.0,
            "latency_p50": _pct(lat, 50), "latency_p90": _pct(lat, 90),
        }

    # метаданные (latency/tokens) — из выгрузок, если были
    meta_by_key = {(r["scenario"], r["approach"], r["run"]): r.get("meta", {})
                   for r in exports}
    for d in details:
        m = meta_by_key.get((d["scenario"], d["approach"], d["run"]), {})
        d["meta_latency"] = m.get("latency")
        d["prompt_tokens"] = m.get("prompt_tokens")

    by_approach = {a: agg([d for d in details if d["approach"] == a])
                   for a in approaches}
    scenarios = sorted({d["scenario"] for d in details})
    by_scenario = {}
    for s in scenarios:
        by_scenario[s] = {
            a: agg([d for d in details
                    if d["scenario"] == s and d["approach"] == a])
            for a in approaches}
    by_question = {}
    for d in details:
        bucket = by_question.setdefault((d["scenario"], d["qid"]), {})
        bucket[d["approach"]] = bucket.get(d["approach"], []) + [d["hit"]]

    result = {
        "n_exports": len(exports),
        "n_skipped": len(skipped),
        "skipped": skipped,
        "approaches": approaches,
        "by_approach": by_approach,
        "by_scenario": by_scenario,
        "by_question": {
            f"{s}|{q}": {a: sum(v) / len(v) for a, v in m.items()}
            for (s, q), m in by_question.items()},
        "details": details,
    }
    out = results_dir / "evaluation.json"
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2),
                   encoding="utf-8")

    print(f"\n=== Evaluation ({len(exports)} выгрузок) ===")
    for a, st in by_approach.items():
        print(f"  {a:16s} acc={st['accuracy']:.3f} ({st['n_hits']}/{st['n_questions']})")
    print("\nПо сценариям:")
    for s, per in by_scenario.items():
        cells = "  ".join(f"{a}={per[a]['accuracy']:.2f}" for a in approaches
                          if a in per)
        print(f"  {s:5s} {cells}")
    misses = [d for d in details if not d["hit"]]
    print(f"\nПромахи: {len(misses)}")
    for d in misses[:30]:
        print(f"  {d['scenario']} {d['qid']} [{d['approach']}/{d['run']}] "
              f"expected={d['expected']!r} answer={d['answer_snippet']!r}")
    if skipped:
        print(f"\nПропущены (не распознано имя): {skipped}")
    return result


def main():
    import argparse
    ap = argparse.ArgumentParser(description="excel_bench evaluation")
    ap.add_argument("--dir", default=str(DEFAULT_RESULTS))
    ap.add_argument("--db", default=str(SCENARIOS_PATH))
    args = ap.parse_args()
    db = json.loads(Path(args.db).read_text(encoding="utf-8"))
    evaluate(Path(args.dir), db)


if __name__ == "__main__":
    main()
