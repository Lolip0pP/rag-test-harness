"""Оценка: exact_match + recomputed accuracy (без bad_render) + latency.

Для каждой модели:
  - accuracy_all: доля correct (все строки в знаменателе)
  - accuracy_good: доля correct (только good pages, без bad_render)
  - fallback_rate: доля bad_render страниц
  - latency p50/p90/p95
  - by_category: те же метрики в разрезе категорий контента
    (text / table / chart / image; вопросы без "category" -> "unknown")
  - by_dpi: в разрезе матрицы DPI (150/200), внутри dpi — своя by_category
  - при --judge: accuracy_*_judge — exact match, где промахи выбранных
    категорий (по умолчанию chart/image) перепроверены LLM-судьёй
    (vision_bench/evaluation/judge.py)
"""
import json
from pathlib import Path

from vision_bench.evaluation.exact_match import (extract_numbers,  # noqa: F401
                                                  norm_text, parse_number)
from vision_bench.evaluation.exact_match import fact_present_diag
from vision_bench.evaluation.markdown_validity import markdown_validity
from vision_bench.evaluation.stats import paired_stats, wilson_ci
from vision_bench.evaluation.teds import best_teds
from vision_bench.evaluation.cost import (GPU_RATE_HIGH, GPU_RATE_LOW,
                                          accuracy_per_dollar,
                                          cost_per_page)

# Категории контента (схема vision_questions.db.json, поле "category").
CATEGORY_UNKNOWN = "unknown"


def _src(file_id: str) -> str:
    """K1: язык корпуса-источника: EXT-* (ParseBench) = en, остальное = ru."""
    return "en" if str(file_id).startswith("EXT") else "ru"
CATEGORY_ORDER = ["text", "table", "chart", "image"]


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
    """question_id -> {expected, q_type, category, question} по всей БД.

    Обратная совместимость: вопросы без поля "category" получают
    CATEGORY_UNKNOWN ("unknown"), старые прогоны не ломаются.
    """
    idx = {}
    for entry in questions_db.values():
        for q in entry["questions"]:
            idx[q["question_id"]] = {
                "expected": q["expected"],
                "q_type": q["q_type"],
                "category": q.get("category", CATEGORY_UNKNOWN),
                "question": q.get("question", ""),
            }
    return idx


def fact_present(expected: str, q_type: str, answer: str) -> int:
    """Presence-метрика для extraction: факт присутствует в извлечённом
    Markdown страницы?

    numeric: число-эталон встречается среди чисел ответа (с допуском);
    text: нормализованный эталон — подстрока нормализованного ответа.
    Это НЕ «итоговое число ответа» (как в RAG-харнессе): страница
    содержит много фактов, извлечение — весь контент страницы.
    """
    hit, _ = fact_present_diag(expected, q_type, answer)
    return hit


def _block_stats(per_question: list, latencies: list = None,
                 hit_key: str = "hit") -> dict:
    """Метрики блока (общий итог / категория / dpi).

    per_question: строки деталей (см. evaluate_model). Если latencies не
    заданы, берутся уникальные latency страниц блока (одна страница с
    несколькими фактами считается один раз). hit_key позволяет построить
    блок по exact-match ('hit') или по judge-спасённым хитам ('hit_judge').
    """
    if latencies is None:
        seen = {}
        for p in per_question:
            seen[(p["file_id"], p["page"], p.get("dpi"),
                  p.get("aug", "none"))] = p["latency_ms"]
        latencies = list(seen.values())
    pages = {(p["file_id"], p["page"], p.get("dpi"), p.get("aug", "none")):
             p["bad_render"] for p in per_question}
    bad_pages = sum(1 for b in pages.values() if b)
    # C2: markdown-validity — одна страница = один вердикт (дедуп по ключу)
    vpages = {(p["file_id"], p["page"], p.get("dpi"), p.get("aug", "none")):
              p.get("md_valid", 0) for p in per_question}
    # C1: TEDS — одна страница = один вердикт (там, где есть эталон таблиц)
    tpages = {(p["file_id"], p["page"], p.get("dpi"), p.get("aug", "none")):
              p.get("teds") for p in per_question}
    tpages = {k: v for k, v in tpages.items() if v is not None}
    n_total = len(per_question)
    correct = sum(p[hit_key] for p in per_question)
    good = [p for p in per_question if not p["bad_render"]]
    correct_good = sum(p[hit_key] for p in good)
    # M11: сколько хитов спасено нормализацией омоглифов (прозрачность)
    n_hg = sum(1 for p in per_question
               if p.get("homoglyph_rescue") and p[hit_key])
    # C4: 95% CI Уилсона для accuracy
    acc_all_lo, acc_all_hi = wilson_ci(correct, n_total)
    acc_good_lo, acc_good_hi = wilson_ci(correct_good, len(good))
    # G1: средняя latency → $/страница (диапазон ставок H100)
    lat_mean = sum(latencies) / len(latencies) if latencies else 0.0
    cost_lo = cost_per_page(lat_mean, GPU_RATE_LOW)
    cost_hi = cost_per_page(lat_mean, GPU_RATE_HIGH)
    acc_all = round(correct / n_total, 4) if n_total else 0.0
    return {
        "n_questions": n_total,
        "n_homoglyph_rescues": n_hg,  # M11: спасения нормализацией омоглифов
        "accuracy_all": acc_all,
        "accuracy_all_ci95": (round(acc_all_lo, 4), round(acc_all_hi, 4))
                             if acc_all_lo is not None else None,
        "accuracy_good_ci95": (round(acc_good_lo, 4), round(acc_good_hi, 4))
                              if acc_good_lo is not None else None,
        "latency_mean_ms": round(lat_mean, 1),
        "cost_usd_per_page_low": round(cost_lo, 6),
        "cost_usd_per_page_high": round(cost_hi, 6),
        "accuracy_per_dollar_low": round(accuracy_per_dollar(acc_all, cost_lo), 1),
        "accuracy_per_dollar_high": round(accuracy_per_dollar(acc_all, cost_hi), 1),
        "md_validity_rate": (round(sum(vpages.values()) / len(vpages), 4)
                             if vpages else 0.0),
        # C1: TEDS по страницам с эталонными таблицами (может отсутствовать)
        **({"teds_mean": round(sum(tpages.values()) / len(tpages), 4),
            "n_teds_pages": len(tpages)} if tpages else {}),
        "n_good_questions": len(good),
        "accuracy_good": round(correct_good / len(good), 4) if good else 0.0,
        "n_pages": len(pages),
        "n_bad_render_pages": bad_pages,
        "fallback_rate": round(bad_pages / len(pages), 4) if pages else 0.0,
        "latency_p50_ms": round(_pct(latencies, 50), 1),
        "latency_p90_ms": round(_pct(latencies, 90), 1),
        "latency_p95_ms": round(_pct(latencies, 95), 1),
        "latency_max_ms": round(max(latencies), 1) if latencies else 0.0,
    }


def _cat_sort_key(cat: str) -> tuple:
    """Порядок категорий в отчётах: text, table, chart, image, остальное."""
    if cat in CATEGORY_ORDER:
        return (CATEGORY_ORDER.index(cat), cat)
    return (len(CATEGORY_ORDER), cat)


def _mk_block(sub: list, judge_used: bool, latencies: list = None) -> dict:
    """Блок метрик (+ accuracy_*_judge, если судья был включён)."""
    block = _block_stats(sub, latencies=latencies)
    if judge_used:
        js = _block_stats(sub, latencies=latencies, hit_key="hit_judge")
        block["accuracy_all_judge"] = js["accuracy_all"]
        block["accuracy_good_judge"] = js["accuracy_good"]
    return block


def _aug_sort_key(aug: str) -> tuple:
    """"none" (базовый рендер) первым, остальные по алфавиту."""
    return (0, "") if aug == "none" else (1, aug)


def _sorted_dpis(dpis) -> list:
    """Сортировка dpi: числа по возрастанию, None (старые прогоны) в конце."""
    return sorted({d for d in dpis}, key=lambda x: (x is None, x if x else 0))


def _table_refs(questions_db: dict) -> dict:
    """C1: (file_id, page) -> [эталонные таблицы rows] из поля "tables".

    Записи без "tables" (STMT-TB-1, EXT-*) не дают эталонов — TEDS для
    таких страниц None и в метрики не попадает.
    """
    refs = {}
    for entry in questions_db.values():
        for t in entry.get("tables", []):
            refs.setdefault((entry["spec_id"], t.get("page", 1)),
                            []).append(t["rows"])
    return refs


def evaluate_model(rows: list, model: str, questions_db: dict,
                   default_dpi=None, judge_fn=None,
                   judge_categories=("chart", "image")) -> dict:
    """Оценка одной модели: presence по КАЖДОМУ вопросу страницы.

    Единица метрики — (page × question), не page: одна страница несёт
    несколько фактов, все проверяются против одного extraction.

    default_dpi: подстановка для строк results.jsonl без поля "dpi"
    (старые прогоны); берётся из run_meta.json (см. evaluate).
    judge_fn: callable(question, expected, answer) -> {present: bool, ...}
    — LLM-судья для промахов judge_categories (None = выключен).
    """
    fidx = _fact_index(questions_db)
    trefs = _table_refs(questions_db)  # C1: эталоны таблиц для TEDS
    per_question = []
    answers = {}  # (file_id, page, dpi, aug) -> извлечённый Markdown (для judge)
    latencies = []
    n_pages = 0
    n_bad_rows = 0

    for r in rows:
        if r["model"] != model:
            continue
        n_pages += 1
        is_bad = r.get("bad_render") is True
        if is_bad:
            n_bad_rows += 1
        dpi = r.get("dpi", default_dpi)
        aug = r.get("aug", "none")
        mv = markdown_validity(r.get("answer", ""))  # C2
        # C1: TEDS — один вердикт на страницу (эталоны страницы есть ->
        # максимум похожести среди таблиц, извлечённых из markdown)
        page_refs = trefs.get((r["file_id"], r["page"]))
        teds = (best_teds(page_refs, r.get("answer", ""))
                if page_refs else None)
        answers[(r["file_id"], r["page"], dpi, aug)] = r.get("answer", "")
        for qid in r["questions"]:
            meta = fidx.get(qid, {})
            expected = meta.get("expected")
            q_type = meta.get("q_type", "text")
            hit, hg_rescue = fact_present_diag(expected, q_type, r["answer"])
            per_question.append({
                "file_id": r["file_id"], "page": r["page"], "qid": qid,
                "expected": expected, "q_type": q_type, "hit": hit,
                "homoglyph_rescue": hg_rescue,  # M11
                "bad_render": is_bad, "latency_ms": r["latency_ms"],
                "category": meta.get("category", CATEGORY_UNKNOWN),
                "question": meta.get("question", ""),
                "dpi": dpi, "aug": aug,
                "source": _src(r["file_id"]),  # K1: ru/en
                "md_valid": mv["valid"], "md_issues": mv["issues"],
                "teds": teds,  # C1: page-level, None если нет эталона
            })
        latencies.append(r["latency_ms"])


    # Judge-спасение промахов (только выбранные категории). exact match
    # остаётся первичным: hit не меняется, результат судьи — в hit_judge.
    for p in per_question:
        p["hit_judge"] = p["hit"]
    judge_used = judge_fn is not None
    n_calls = 0
    n_rescued = 0
    if judge_used:
        for p in per_question:
            if p["hit"] == 0 and p["category"] in judge_categories and p["expected"]:
                ans = answers.get((p["file_id"], p["page"], p.get("dpi"),
                                   p.get("aug", "none")), "")
                res = judge_fn(p["question"], p["expected"], ans)
                p["judge_verdict"] = "present" if res.get("present") else "absent"
                p["judge_reason"] = res.get("reason", "")
                n_calls += 1
                if res.get("present"):
                    p["hit_judge"] = 1
                    n_rescued += 1

    stats = _mk_block(per_question, judge_used, latencies=latencies)
    stats.update({
        "model": model,
        "n_pages": n_pages,
        "n_bad_render": n_bad_rows,
        "details": per_question,
    })
    if judge_used:
        stats["n_judge_calls"] = n_calls
        stats["n_judge_rescued"] = n_rescued

    # Разбивка по категориям контента (text/table/chart/image/unknown)
    by_category = {}
    for cat in sorted({p["category"] for p in per_question}, key=_cat_sort_key):
        sub = [p for p in per_question if p["category"] == cat]
        by_category[cat] = _mk_block(sub, judge_used)
    stats["by_category"] = by_category

    # Разбивка по DPI (матрица 150/200); внутри dpi — своя by_category
    by_dpi = {}
    for dpi in _sorted_dpis(p.get("dpi") for p in per_question):
        sub = [p for p in per_question if p.get("dpi") == dpi]
        block = _mk_block(sub, judge_used)
        block["by_category"] = {}
        for cat in sorted({p["category"] for p in sub}, key=_cat_sort_key):
            block["by_category"][cat] = _mk_block(
                [p for p in sub if p["category"] == cat], judge_used)
        by_dpi[str(dpi)] = block
    stats["by_dpi"] = by_dpi

    # Разбивка по аугментациям (блок A): деградация качества относительно
    # базового рендера ("none"). Старые прогоны без поля aug -> "none".
    by_aug = {}
    for aug in sorted({p.get("aug", "none") for p in per_question},
                      key=_aug_sort_key):
        sub = [p for p in per_question if p.get("aug", "none") == aug]
        by_aug[aug] = _mk_block(sub, judge_used)
    stats["by_aug"] = by_aug

    # K1: разбивка ru (V3*, STMT-TB-1) vs en (EXT*, импорт внешних бенчей)
    by_source = {}
    for src in sorted({p["source"] for p in per_question}):
        sub = [p for p in per_question if p["source"] == src]
        by_source[src] = _mk_block(sub, judge_used)
    stats["by_source"] = by_source

    return stats


def _print_block(prefix: str, s: dict):
    line = (f"{prefix} n={s['n_questions']} acc_all={s['accuracy_all']:.3f} "
            f"acc_good={s['accuracy_good']:.3f} fallback={s['fallback_rate']:.3f} "
            f"lat_p50={s['latency_p50_ms']:.0f}ms p95={s['latency_p95_ms']:.0f}ms")
    if "accuracy_all_judge" in s:
        line += f" acc_judge={s['accuracy_all_judge']:.3f}"
    if "md_validity_rate" in s:
        line += f" md_valid={s['md_validity_rate']:.3f}"
    if "teds_mean" in s:  # C1: печатаем, если есть эталонные таблицы
        line += f" teds={s['teds_mean']:.3f}(n={s['n_teds_pages']})"
    if s.get("n_homoglyph_rescues"):  # M11: печатаем только если есть спасения
        line += f" hg_rescue={s['n_homoglyph_rescues']}"
    if s.get("cost_usd_per_page_low") is not None:
        line += (f" $/p={s['cost_usd_per_page_low']:.4f}.."
                 f"{s['cost_usd_per_page_high']:.4f}")
    print(line)


def _pairwise_comparison(result: dict, n_boot: int = 1000) -> dict:
    """Парная статистика по срезам (C4): nemotron vs qwen, nemotron vs
    nemotron_triple (M10), nemotron_triple vs qwen.

    Пары выравниваются по (file_id, page, qid, dpi, aug); сравнивается
    exact-match hit. Срезы: overall + by_category + by_dpi + by_source.
    Ключ результата: "<scope> [<a> vs <b>]".
    """
    def compare_pair(a: str, b: str) -> dict:
        det = {}
        for m in (a, b):
            det[m] = {(d["file_id"], d["page"], d["qid"], d.get("dpi"),
                       d.get("aug", "none")): d["hit"]
                      for d in result.get(m, {}).get("details", [])}
        common = sorted(set(det[a]) & set(det[b]))
        if not common:
            return {}
        full_a = [det[a][k] for k in common]
        full_b = [det[b][k] for k in common]
        out = {"overall": paired_stats(full_a, full_b)}
        # per-question metadata для срезов
        meta = {}
        for d in result[a].get("details", []):
            meta[(d["file_id"], d["page"], d["qid"], d.get("dpi"),
                  d.get("aug", "none"))] = d
        scopes = {}
        for k in common:
            d = meta.get(k)
            if d:
                scopes.setdefault("category:" + d["category"], []).append(k)
                scopes.setdefault("dpi:" + str(d.get("dpi")), []).append(k)
                scopes.setdefault("source:" + d.get("source", "ru"), []).append(k)
        for scope, keys in sorted(scopes.items()):
            va = [det[a][k] for k in keys]
            vb = [det[b][k] for k in keys]
            out[scope] = paired_stats(va, vb)
        return out

    available = [m for m in ("nemotron", "nemotron_triple", "qwen")
                 if result.get(m, {}).get("details")]
    pairs = [("nemotron", "nemotron_triple"), ("nemotron", "qwen"),
             ("nemotron_triple", "qwen")]
    out = {}
    for a, b in pairs:
        if a not in available or b not in available:
            continue
        for scope, st in compare_pair(a, b).items():
            out[f"{scope} [{a} vs {b}]"] = st
    return out


def evaluate(run_dir: Path, questions_db: dict, use_judge: bool = False,
             judge_categories=None) -> dict:
    """Оценка всего прогона. Возвращает {model: stats}."""
    rows = load_jsonl(run_dir)
    if judge_categories is None:
        from vision_bench import config
        judge_categories = config.JUDGE_CATEGORIES
    judge_fn = None
    if use_judge:
        from vision_bench.evaluation.judge import judge_present, resolve_judge_model
        judge_model = resolve_judge_model()
        if judge_model is not None:
            judge_fn = (lambda q, e, a, _m=judge_model:
                        judge_present(q, e, a, model=_m))
        else:
            print("  JUDGE: отключён — продолжаем с точным exact match.")
    # Дефолт dpi для старых строк results.jsonl без поля "dpi": из run_meta
    default_dpi = None
    meta_path = run_dir / "run_meta.json"
    if meta_path.exists():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        dpis = meta.get("dpis") or ([meta["dpi"]] if meta.get("dpi") else None)
        if dpis:
            default_dpi = dpis[0]
    # Модели берём из результатов (порядок: single, triple, qwen).
    # Старые прогоны без nemotron_triple работают как раньше.
    present = {r.get("model") for r in rows}
    models = [m for m in ("nemotron", "nemotron_triple", "qwen")
              if m in present] or ["nemotron", "qwen"]
    result = {}
    for model in models:
        result[model] = evaluate_model(rows, model, questions_db,
                                       default_dpi=default_dpi,
                                       judge_fn=judge_fn,
                                       judge_categories=judge_categories)

    # C4: парное сравнение (McNemar + bootstrap diff): nemotron vs qwen,
    # nemotron vs nemotron_triple, nemotron_triple vs qwen (M10).
    result["comparison"] = _pairwise_comparison(result)
    # Сохраняем
    out = run_dir / "evaluation.json"
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2),
                   encoding="utf-8")
    print("\n=== Evaluation ===")
    for model, s in result.items():
        if model == "comparison":
            continue
        _print_block(f"  {model}:", s)
        if judge_fn is not None:
            print(f"    judge: calls={s.get('n_judge_calls', 0)} "
                  f"rescued={s.get('n_judge_rescued', 0)}")
        for cat, c in s.get("by_category", {}).items():
            _print_block(f"    [{cat}]", c)
        if len(s.get("by_dpi", {})) > 1:
            for dpi, d in s["by_dpi"].items():
                _print_block(f"    dpi={dpi}", d)
                for cat, c in d.get("by_category", {}).items():
                    _print_block(f"      [{cat}]", c)
        if len(s.get("by_aug", {})) > 1:
            base = s["by_aug"].get("none", {}).get("accuracy_all", 0.0)
            for aug, a in s["by_aug"].items():
                _print_block(f"    aug={aug}", a)
                if aug != "none":
                    delta = a["accuracy_all"] - base
                    print(f"      delta acc vs none: {delta:+.3f}")
        misses = [d for d in s.get("details", []) if not d["hit"]]
        for d in misses:
            verdict = d.get("judge_verdict", "")
            suffix = f" judge={verdict}" if verdict else ""
            print(f"    MISS: {d['file_id']} p{d['page']} {d['qid']} "
                  f"expected={d['expected']!r} (bad_render={d['bad_render']}){suffix}")
    # C4: сводка парного сравнения
    comp = result.get("comparison", {})
    if comp:
        print("\n=== McNemar + bootstrap (парные сравнения) ===")
        for scope, st in comp.items():
            if st.get("p_exact") is None:
                rel = "no discordant pairs"
            else:
                rel = (f"p={st['p_exact']:.4g} "
                       f"({'значимо' if st['p_exact'] < 0.05 else 'n.s.'})")
            print(f"  {scope}: n={st['n_paired']} "
                  f"a=0,b+={st['n01']} a+,b=0={st['n10']} "
                  f"diff={st['diff_a_minus_b']:+.3f} "
                  f"CI=({st['diff_ci_lo']}; {st['diff_ci_hi']}) {rel}")
    return result


def main():
    # Windows-консоль (cp1251) не умеет печатать «¼» и прочую типографику
    import sys
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    import argparse
    ap = argparse.ArgumentParser(description="Vision-bench evaluation")
    ap.add_argument("run_dir", help="папка results/run_...")
    ap.add_argument("--db", default=None)
    ap.add_argument("--judge", action="store_true",
                    help="LLM-судья для промахов (JUDGE_MODEL из .env)")
    args = ap.parse_args()
    from vision_bench import config
    run_dir = Path(args.run_dir)
    db_path = Path(args.db) if args.db else config.BASE_DIR / "ground_truth" / "vision_questions.db.json"
    questions_db = json.loads(db_path.read_text(encoding="utf-8"))
    evaluate(run_dir, questions_db, use_judge=args.judge)


if __name__ == "__main__":
    main()
