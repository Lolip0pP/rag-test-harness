"""Отчёт: HTML + сводка в консоль.

Структура:
  - Сводка по моделям (accuracy_all, accuracy_good, fallback_rate, latency)
  - Разбивка по категориям контента (text/table/chart/image/unknown)
  - Матрица DPI (150/200): деградация качества и рост latency, по категориям
  - Деградация по аугментациям (блок A): accuracy vs степень искажения
    (--augment scan/all в раннере; поле "aug" в results.jsonl)
  - Парное сравнение (delta)
"""
import json
import re
from pathlib import Path

CATEGORY_ORDER = ["text", "table", "chart", "image"]


def _aug_key(aug: str):
    """Порядок аугментаций в отчёте: none первым, далее семейство+уровень
    (gauss6 < gauss12 < gauss25 — числовой суффикс сортируется как число)."""
    if aug == "none":
        return (0, "", 0)
    m = re.match(r"^(.*?)(-?[0-9]+)$", aug)
    if m:
        return (1, m.group(1), int(m.group(2)))
    return (1, aug, 0)
MODEL_LABELS = {"nemotron": "Nemotron", "nemotron_triple": "Nemotron-TP (triple)",
                "qwen": "Qwen3.8"}
MODEL_ORDER = ("nemotron", "nemotron_triple", "qwen")


MODELS_ORDER_FALLBACK = (("nemotron", "Nemotron"), ("qwen", "Qwen3.8"))


def _model_list(ev: dict):
    """Активные модели отчёта (в порядке MODEL_ORDER, только присутствующие)."""
    return [(k, MODEL_LABELS.get(k, k)) for k in MODEL_ORDER if ev.get(k)]


def _cat_sorted(cats):
    return sorted(cats, key=lambda c: (CATEGORY_ORDER.index(c)
                                       if c in CATEGORY_ORDER else len(CATEGORY_ORDER), c))


def _acc_cells(s: dict) -> str:
    cells = (_td(_cls_acc(s.get("accuracy_all")), s.get("accuracy_all", 0),
                 "{:.3f}")
             + _td(_cls_acc(s.get("accuracy_good")), s.get("accuracy_good", 0),
                   "{:.3f}"))
    if "accuracy_all_judge" in s:
        cells += _td(_cls_acc(s.get("accuracy_all_judge")),
                     s.get("accuracy_all_judge", 0), "{:.3f}")
    return cells


# --- Цветовая индикация (C2/C4/G1 визуализация) ---
# td.g — зелёный (хорошо), td.y — жёлтый (терпимо), td.r — красный (плохо),
# td.n — серый (нейтрально/не значимо). Пороги в легенде отчёта.


def _td(cls: str, v, fmt: str) -> str:
    c = f" class='{cls}'" if cls else ""
    return f"<td{c}>{fmt.format(v)}</td>"


def _cls_acc(v) -> str:
    """Accuracy-подобные метрики: выше — лучше (пороги 0.90/0.70)."""
    if v is None:
        return ""
    return "g" if v >= 0.9 else ("y" if v >= 0.7 else "r")


def _cls_fb(v) -> str:
    """Fallback/ошибки: ниже — лучше (0 / до 0.2 / больше)."""
    if v is None:
        return ""
    return "g" if v == 0 else ("y" if v <= 0.2 else "r")


def _cls_rel(values: list, v, lower_better: bool = True) -> str:
    """Относительная оценка в таблице: лучший — зелёный, худший — красный."""
    vals = [x for x in values if x is not None]
    if v is None or len(vals) < 2:
        return ""
    best, worst = ((min(vals), max(vals)) if lower_better
                   else (max(vals), min(vals)))
    if v == best:
        return "g"
    if v == worst:
        return "r"
    return "y"


def _cls_delta(d) -> str:
    if d is None:
        return ""
    return "g" if d > 0 else ("r" if d < 0 else "n")


def _summary_table(ev: dict, judge_used: bool, models) -> str:
    head = "<tr><th>Модель</th><th>Accuracy (все)</th><th>Accuracy (good)</th>"
    if judge_used:
        head += "<th>Acc (judge)</th>"
    head += ("<th>Fallback rate</th><th>MD valid (C2)</th><th>Lat p50, ms</th>"
             "<th>Lat p95, ms</th><th>Lat max, ms</th>"
             "<th>$/стр @2.50$/ч (C1)</th><th>$/стр @4.30$/ч (C2)</th></tr>")
    rows = []
    cost_lo_vals = [ev.get(k, {}).get("cost_usd_per_page_low") for k, _ in models]
    cost_hi_vals = [ev.get(k, {}).get("cost_usd_per_page_high") for k, _ in models]
    p50_vals = [ev.get(k, {}).get("latency_p50_ms") for k, _ in models]
    p95_vals = [ev.get(k, {}).get("latency_p95_ms") for k, _ in models]
    for key, label in models:
        s = ev.get(key, {})
        if s.get("cost_usd_per_page_low") is not None:
            cost_lo_cell = (f"<td class='{_cls_rel(cost_lo_vals, s['cost_usd_per_page_low'])}'>"
                            f"{s['cost_usd_per_page_low']:.4f} $</td>")
            cost_hi_cell = (f"<td class='{_cls_rel(cost_hi_vals, s['cost_usd_per_page_high'])}'>"
                            f"{s['cost_usd_per_page_high']:.4f} $</td>")
        else:
            cost_lo_cell = "<td>—</td>"
            cost_hi_cell = "<td>—</td>"
        rows.append(
            f"<tr><td>{label}</td>{_acc_cells(s)}"
            f"<td>{s.get('fallback_rate', 0):.3f} ({s.get('n_bad_render', 0)}/{s.get('n_pages', 0)})</td>"
            f"<td class='{_cls_acc(s.get('md_validity_rate', 0))}'>{s.get('md_validity_rate', 0):.3f}</td>"
            f"<td class='{_cls_rel(p50_vals, s.get('latency_p50_ms'))}'>{s.get('latency_p50_ms', 0):.0f}</td>"
            f"<td class='{_cls_rel(p95_vals, s.get('latency_p95_ms'))}'>{s.get('latency_p95_ms', 0):.0f}</td>"
            f"<td>{s.get('latency_max_ms', 0):.0f}</td>"
            f"{cost_lo_cell}{cost_hi_cell}</tr>")
    return f"<table>{head}{''.join(rows)}</table>"


def _category_table(ev: dict, judge_used: bool, models) -> str:
    head = ("<tr><th>Модель</th><th>Категория</th><th>n</th>"
            "<th>Acc (все)</th><th>Acc (good)</th>")
    if judge_used:
        head += "<th>Acc (judge)</th>"
    head += ("<th>Fallback</th><th>Lat p50, ms</th><th>Lat p95, ms</th>"
             "<th>TEDS (C1)</th></tr>")
    rows = []
    for key, label in models:
        by_cat = ev.get(key, {}).get("by_category", {})
        if not by_cat:
            continue
        for cat in _cat_sorted(by_cat):
            c = by_cat[cat]
            teds = (f"{c['teds_mean']:.3f} ({c.get('n_teds_pages', 0)})"
                    if "teds_mean" in c else "—")
            rows.append(
                f"<tr><td>{label}</td><td>{cat}</td><td>{c.get('n_questions', 0)}</td>"
                f"{_acc_cells(c)}"
                f"<td class='{_cls_fb(c.get('fallback_rate', 0))}'>{c.get('fallback_rate', 0):.3f}</td>"
                f"<td>{c.get('latency_p50_ms', 0):.0f}</td>"
                f"<td>{c.get('latency_p95_ms', 0):.0f}</td>"
                f"<td>{teds}</td></tr>")
    if not rows:
        return ""
    return f"<table>{head}{''.join(rows)}</table>"


def _dpi_table(ev: dict, judge_used: bool, models) -> str:
    """Матрица DPI × модель × категория: деградация качества и рост latency."""
    head = ("<tr><th>DPI</th><th>Модель</th><th>Категория</th><th>n</th>"
            "<th>Acc (все)</th><th>Acc (good)</th>")
    if judge_used:
        head += "<th>Acc (judge)</th>"
    head += "<th>Fallback</th><th>Lat p50, ms</th><th>Lat p95, ms</th></tr>"
    rows = []
    for key, label in models:
        by_dpi = ev.get(key, {}).get("by_dpi", {})
        if len(by_dpi) < 2:
            continue
        for dpi in sorted(by_dpi, key=lambda d: (d == "None", d)):
            d = by_dpi[dpi]
            cats = list(d.get("by_category", {})) or [None]
            for cat in _cat_sorted(cats) if cats[0] else [None]:
                c = d.get("by_category", {}).get(cat, d) if cat else d
                cat_cell = cat if cat else "<b>итог</b>"
                rows.append(
                    f"<tr><td>{dpi}</td><td>{label}</td><td>{cat_cell}</td>"
                    f"<td>{c.get('n_questions', 0)}</td>{_acc_cells(c)}"
                    f"<td class='{_cls_fb(c.get('fallback_rate', 0))}'>{c.get('fallback_rate', 0):.3f}</td>"
                    f"<td>{c.get('latency_p50_ms', 0):.0f}</td>"
                    f"<td>{c.get('latency_p95_ms', 0):.0f}</td></tr>")
    if not rows:
        return ""
    return f"<table>{head}{''.join(rows)}</table>"


def _aug_table(ev: dict, judge_used: bool, models) -> str:
    """Деградация по аугментациям: aug × модель, Δ accuracy vs базовый рендер."""
    head = ("<tr><th>Аугментация</th><th>Модель</th><th>n</th>"
            "<th>Acc (все)</th><th>Acc (good)</th>")
    if judge_used:
        head += "<th>Acc (judge)</th>"
    head += ("<th>Fallback</th><th>Lat p50, ms</th><th>Lat p95, ms</th>"
             "<th>Δ acc vs none</th></tr>")
    rows = []
    for key, label in models:
        by_aug = ev.get(key, {}).get("by_aug", {})
        if not by_aug:
            continue
        base = by_aug.get("none", {}).get("accuracy_all")
        for aug in sorted(by_aug, key=_aug_key):
            a = by_aug[aug]
            if aug != "none" and base is not None:
                delta = f"{a.get('accuracy_all', 0) - base:+.3f}"
            elif aug == "none":
                delta = "—"
            else:
                delta = "база недоступна"
            aug_cell = "<b>none (база)</b>" if aug == "none" else aug
            rows.append(
                f"<tr><td>{aug_cell}</td><td>{label}</td>"
                f"<td>{a.get('n_questions', 0)}</td>{_acc_cells(a)}"
                f"<td class='{_cls_fb(a.get('fallback_rate', 0))}'>{a.get('fallback_rate', 0):.3f}</td>"
                f"<td>{a.get('latency_p50_ms', 0):.0f}</td>"
                f"<td>{a.get('latency_p95_ms', 0):.0f}</td>"
                f"<td class='{_cls_delta(a.get('accuracy_all', 0) - base if (aug != 'none' and base is not None) else None)}'>{delta}</td></tr>")
    if not rows:
        return ""
    return f"<table>{head}{''.join(rows)}</table>"


def _source_table(ev: dict, judge_used: bool, models) -> str:
    """K1: разборка по корпусам-источникам: ru (V3*, STMT-TB-1) vs en (EXT*).
    Заготовка секции «Cyrillic readiness» финального отчёта."""
    head = ("<tr><th>Источник</th><th>Модель</th><th>n</th>"
            "<th>Acc (все)</th><th>Acc (good)</th>")
    if judge_used:
        head += "<th>Acc (judge)</th>"  # M-fix: _acc_cells добавляет ячейку
    head += ("<th>Acc CI95</th>"
             "<th>Fallback</th><th>MD valid</th><th>HG-спасения (M11)</th>"
             "<th>$/стр (C1)</th></tr>")
    rows = []
    titles = {"ru": "ru (V3*/V3.1/STMT)", "en": "en (ParseBench EXT)"}
    for key, label in models:
        by_src = ev.get(key, {}).get("by_source", {})
        if not by_src:
            continue
        for src in sorted(by_src):
            s = by_src[src]
            ci = s.get("accuracy_all_ci95")
            ci_str = f"({ci[0]:.3f}; {ci[1]:.3f})" if ci else "—"
            cost = (f"{s['cost_usd_per_page_low']:.4f} $"
                    if s.get("cost_usd_per_page_low") is not None else "—")
            rows.append(
                f"<tr><td>{titles.get(src, src)}</td><td>{label}</td>"
                f"<td>{s.get('n_questions', 0)}</td>{_acc_cells(s)}"
                f"<td>{ci_str}</td>"
                f"<td class='{_cls_fb(s.get('fallback_rate', 0))}'>{s.get('fallback_rate', 0):.3f}</td>"
                f"<td class='{_cls_acc(s.get('md_validity_rate', 0))}'>{s.get('md_validity_rate', 0):.3f}</td>"
                f"<td>{s.get('n_homoglyph_rescues', 0)}</td>"
                f"<td>{cost}</td></tr>")
    if not rows:
        return ""
    return f"<table>{head}{''.join(rows)}</table>"


def _significance_table(ev: dict) -> str:
    """C4: парное сравнение nemotron vs qwen (McNemar + bootstrap diff).
    Строки — срезы: overall, категория, dpi, источник."""
    comp = ev.get("comparison", {})
    if not comp:
        return ""
    rows = []
    for scope in sorted(comp):
        st = comp[scope]
        if st.get("p_exact") is None:
            verdict = "нет различий (нет discordant-пар)"
        elif st["p_exact"] < 0.05:
            verdict = "<b class='g'>значимо</b>"
        else:
            verdict = "<span class='n'>n.s.</span>"
        rows.append(
            f"<tr><td>{scope}</td><td>{st.get('n_paired', 0)}</td>"
            f"<td>{st.get('n01', 0)}</td><td>{st.get('n10', 0)}</td>"
            f"<td>{st.get('p_exact') if st.get('p_exact') is not None else '—'}</td>"
            f"<td>{st.get('diff_a_minus_b', 0):+.3f}</td>"
            f"<td>({st.get('diff_ci_lo')}; {st.get('diff_ci_hi')})</td>"
            f"<td>{verdict}</td></tr>")
    head = ("<tr><th>Срез</th><th>n пар</th><th>nem=0,qwen=1</th>"
            "<th>nem=1,qwen=0</th><th>p (McNemar exact)</th>"
            "<th>Δ acc (nem−qwen)</th><th>Δ CI95</th><th>Вывод (α=0.05)</th></tr>")
    note = ("<p><em>Δ acc &gt; 0 — nemotron точнее на этом срезе; "
            "CI, не содержащий 0, и p &lt; 0.05 — различие значимо "
            "(парный бутстрап, 2000 итераций, seed 42).</em></p>")
    return f"<table>{head}{''.join(rows)}</table>{note}"


def _accuracy_per_dollar_table(ev: dict, models) -> str:
    """G1: accuracy per $ (главная метрика tradeoff качество/стоимость)."""
    cost_lo_vals = [ev.get(k, {}).get("cost_usd_per_page_low") for k, _ in models]
    cost_hi_vals = [ev.get(k, {}).get("cost_usd_per_page_high") for k, _ in models]
    apd_lo_vals = [ev.get(k, {}).get("accuracy_per_dollar_low") for k, _ in models]
    apd_hi_vals = [ev.get(k, {}).get("accuracy_per_dollar_high") for k, _ in models]
    lat_mean_vals = [ev.get(k, {}).get("latency_mean_ms") for k, _ in models]
    head = ("<tr><th>Модель</th><th>Acc (все)</th><th>Acc (good)</th>")
    if any("accuracy_all_judge" in ev.get(k, {}) for k, _ in models):
        head += "<th>Acc (judge)</th>"  # M-fix: _acc_cells добавляет ячейку
    head += ("<th>$/стр @2.50$/ч</th><th>Acc/$ @2.50$/ч</th>"
             "<th>$/стр @4.30$/ч</th><th>Acc/$ @4.30$/ч</th>"
             "<th>Latency mean, ms</th></tr>")
    rows = []
    for key, label in models:
        s = ev.get(key, {})
        if s.get("cost_usd_per_page_low") is None:
            continue
        rows.append(
            f"<tr><td>{label}</td>{_acc_cells(s)}"
            f"<td class='{_cls_rel(cost_lo_vals, s['cost_usd_per_page_low'])}'>{s['cost_usd_per_page_low']:.4f} $</td>"
            f"<td class='{_cls_rel(apd_lo_vals, s.get('accuracy_per_dollar_low'), lower_better=False)}'>{s.get('accuracy_per_dollar_low', 0):.1f}</td>"
            f"<td class='{_cls_rel(cost_hi_vals, s['cost_usd_per_page_high'])}'>{s['cost_usd_per_page_high']:.4f} $</td>"
            f"<td class='{_cls_rel(apd_hi_vals, s.get('accuracy_per_dollar_high'), lower_better=False)}'>{s.get('accuracy_per_dollar_high', 0):.1f}</td>"
            f"<td class='{_cls_rel(lat_mean_vals, s.get('latency_mean_ms'))}'>{s.get('latency_mean_ms', 0):.0f}</td></tr>")
    if not rows:
        return ""
    note = ("<p><em>Модель стоимости: self-hosted H100, "
            "$2.50–4.30/час аренды; $/стр = latency_mean / 3.6e6 × ставка. "
            "Acc/$ — сколько единиц accuracy даёт 1$ инференса.</em></p>")
    return f"<table>{head}{''.join(rows)}</table>{note}"


def _compare_table(ev: dict, models) -> str:
    """Дельты всех рук относительно базовой (первой в списке)."""
    if len(models) < 2:
        return ""
    base_key, base_label = models[0]
    base = ev.get(base_key, {})
    head_cells = "".join(f"<th>{label}</th>" for _, label in models)
    head = (f"<tr><th>Метрика</th>{head_cells}"
            f"<th>Δ (посл. − база)</th></tr>")
    rows = []
    lower_better = {"fallback_rate", "latency_p50_ms"}
    for metric, fmt, suffix in (
        ("accuracy_all", "{:.3f}", ""),
        ("accuracy_good", "{:.3f}", ""),
        ("fallback_rate", "{:.3f}", ""),
        ("latency_p50_ms", "{:.0f}", " ms"),
    ):
        vals = [ev.get(k, {}).get(metric, 0) for k, _ in models]
        cells = "".join(f"<td>{fmt.format(v)}{suffix}</td>" for v in vals)
        # дельта: последняя рука относительно базовой
        d = vals[-1] - vals[0]
        lb = metric in lower_better
        d_cls = _cls_delta(-d if lb else d)
        rows.append(
            f"<tr><td>{metric}</td>{cells}"
            f"<td class='{d_cls}'>{fmt.format(d)}{suffix}</td></tr>")
    return (f"<table><tr><th>Метрика</th>{head_cells}"
            f"<th>Delta</th></tr>{''.join(rows)}</table>")


def _load_page_latencies(run_dir: Path) -> dict:
    """Читает results.jsonl -> {model: [latency_ms на страницу]}.

    Дедуп по (model, file_id, page, dpi, aug): страница с несколькими
    фактами считается один раз (как latency-дедуп в evaluate).
    """
    jsonl = run_dir / "results.jsonl"
    if not jsonl.exists():
        return {}
    seen = {}
    for line in jsonl.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            r = json.loads(line)
        except json.JSONDecodeError:
            continue  # недописанная строка (прогон ещё идёт)
        key = (r["model"], r["file_id"], r["page"], r.get("dpi"),
               r.get("aug", "none"))
        seen[key] = r.get("latency_ms") or 0.0
    out = {}
    for (model, *_rest), lat in seen.items():
        out.setdefault(model, []).append(float(lat))
    return out


def _pct(vals: list, p: float) -> float:
    """Перцентиль (linear interpolation) — как в evaluate._pct."""
    if not vals:
        return 0.0
    s = sorted(vals)
    if len(s) == 1:
        return float(s[0])
    idx = p / 100.0 * (len(s) - 1)
    lo, hi = int(idx), min(int(idx) + 1, len(s) - 1)
    frac = idx - lo
    return s[lo] * (1 - frac) + s[hi] * frac


NEM_COLOR = "#4472C4"  # синий — single
NTP_COLOR = "#70AD47"  # зелёный — triple
QWEN_COLOR = "#C0392B"  # красный — Qwen
SERIES_COLORS = {"nemotron": NEM_COLOR, "nemotron_triple": NTP_COLOR,
                 "qwen": QWEN_COLOR}


def _latency_svg(lat_by_model: dict, bins: int = 25,
                 width: int = 900, height: int = 380) -> str:
    """Гистограмма распределения latency (inline SVG, без matplotlib).

    По одной серии на модель (single/triple/Qwen). Диапазон оси X — [0, p99]:
    выбросы (timeout'ы) уходят в последний бин и не сплющивают картинку.
    Возвращает пустую строку, если данных нет.
    """
    series = []
    for key in MODEL_ORDER:
        vals = lat_by_model.get(key) or []
        if vals:
            series.append((MODEL_LABELS.get(key, key), vals,
                           SERIES_COLORS.get(key, "#888")))
    if not any(vals for _, vals, _ in series):
        return ""
    all_vals = sorted(v for _, vals, _ in series for v in vals)
    hi = all_vals[min(len(all_vals) - 1, int(len(all_vals) * 0.99))]
    hi = max(hi, 1.0)
    bin_w = hi / bins

    def hist(vals):
        h = [0] * bins
        for v in vals:
            h[min(int(v / bin_w), bins - 1)] += 1
        return h

    hists = [(name, hist(vals), color, vals) for name, vals, color in series]
    max_cnt = max(max(h) for _, h, _, _ in hists)
    max_cnt = max(max_cnt, 1)

    m = {"l": 60, "r": 15, "t": 24 + 16 * len(hists), "b": 45}  # поля (верх — под легенду)
    pw, ph = width - m["l"] - m["r"], height - m["t"] - m["b"]

    def x(v_ms):
        return m["l"] + pw * min(v_ms / hi, 1.0)

    def y(cnt):
        return m["t"] + ph * (1 - cnt / max_cnt)

    parts = [f"<svg xmlns='http://www.w3.org/2000/svg' width='{width}' "
             f"height='{height}' role='img' aria-label='Распределение latency'>"]
    # фон и оси
    parts.append(f"<rect x='0' y='0' width='{width}' height='{height}' "
                 f"fill='white'/>")
    parts.append(f"<line x1='{m['l']}' y1='{m['t']}' x2='{m['l']}' "
                 f"y2='{m['t'] + ph}' stroke='#999' stroke-width='1'/>")
    parts.append(f"<line x1='{m['l']}' y1='{m['t'] + ph}' "
                 f"x2='{m['l'] + pw}' y2='{m['t'] + ph}' stroke='#999' "
                 f"stroke-width='1'/>")
    # сетка Y и подписи
    for i in range(5):
        cnt = round(max_cnt * i / 4)
        yy = y(cnt)
        parts.append(f"<line x1='{m['l']}' y1='{yy:.1f}' x2='{m['l'] + pw}' "
                     f"y2='{yy:.1f}' stroke='#eee' stroke-width='1'/>")
        parts.append(f"<text x='{m['l'] - 6}' y='{yy + 4:.1f}' font-size='11' "
                     f"text-anchor='end' fill='#666'>{cnt}</text>")
    # подписи X (мс); последняя — с anchor=end, чтобы не обрезалась справа
    for i in range(6):
        v = hi * i / 5
        xx = x(v)
        parts.append(f"<line x1='{xx:.1f}' y1='{m['t'] + ph}' x2='{xx:.1f}' "
                     f"y2='{m['t'] + ph + 4}' stroke='#999'/>")
        anchor = "end" if i == 5 else "middle"
        parts.append(f"<text x='{xx:.1f}' y='{m['t'] + ph + 18}' "
                     f"font-size='11' text-anchor='{anchor}' fill='#666'>"
                     f"{v:.0f} ms</text>")
    # бары: первая серия плотно, остальные полупрозрачно
    bar_w = pw / bins
    for si, (name, h, color, _vals) in enumerate(hists):
        opacity = 0.95 if si == 0 else 0.55
        for i, cnt in enumerate(h):
            if not cnt:
                continue
            bx = m["l"] + i * bar_w
            by = y(cnt)
            parts.append(
                f"<rect x='{bx + 1:.1f}' y='{by:.1f}' "
                f"width='{max(bar_w - 2, 1):.1f}' height='{m['t'] + ph - by:.1f}' "
                f"fill='{color}' fill-opacity='{opacity}'/>")
    # маркеры p50/p95 по каждой модели
    for name, _h, color, vals in hists:
        if not vals:
            continue
        for p, dash in ((50, "4,3"), (95, "2,3")):
            v = _pct(vals, p)
            xx = x(v)
            parts.append(f"<line x1='{xx:.1f}' y1='{m['t']}' x2='{xx:.1f}' "
                         f"y2='{m['t'] + ph}' stroke='{color}' "
                         f"stroke-width='1.5' stroke-dasharray='{dash}'/>")
    # легенда: вертикальный блок в верхней части (не наезжает на себя)
    lx = m["l"] + 10
    ly = m["t"] - 16 * len(hists) - 4
    for i, (name, _h, color, vals) in enumerate(hists):
        yy = ly + i * 16
        parts.append(f"<rect x='{lx}' y='{yy}' width='12' height='12' "
                     f"fill='{color}' fill-opacity='0.75'/>")
        n = len(vals)
        p50, p95 = _pct(vals, 50), _pct(vals, 95)
        parts.append(
            f"<text x='{lx + 16}' y='{yy + 11}' font-size='12' fill='#333'>"
            f"{name}: n={n}, p50={p50:.0f} ms, p95={p95:.0f} ms</text>")
    parts.append("</svg>")
    return "".join(parts)


def build_report(run_dir: Path) -> Path:
    """Строит HTML-отчёт из evaluation.json + run_meta.json."""
    run_dir = Path(run_dir)
    eval_path = run_dir / "evaluation.json"
    if not eval_path.exists():
        raise SystemExit(f"Нет {eval_path} — запустите evaluate.py")
    ev = json.loads(eval_path.read_text(encoding="utf-8"))
    meta = json.loads((run_dir / "run_meta.json").read_text(encoding="utf-8"))

    nem = ev.get("nemotron", {})
    models = _model_list(ev) or MODELS_ORDER_FALLBACK
    judge_used = any("accuracy_all_judge" in ev.get(k, {}) for k, _ in models)
    dpis = meta.get("dpis") or ([meta.get("dpi")] if meta.get("dpi") else [])
    dpi_str = ", ".join(str(d) for d in dpis) or "?"
    aug_str = meta.get("augment", "none")
    files_str = ", ".join(meta.get("files", [])) or "?"

    aug_html = ""
    cat_section = _category_table(ev, judge_used, models)
    dpi_section = _dpi_table(ev, judge_used, models)
    aug_section = _aug_table(ev, judge_used, models)
    src_section = _source_table(ev, judge_used, models)
    sig_section = _significance_table(ev)
    cost_section = _accuracy_per_dollar_table(ev, models)
    lat_svg = _latency_svg(_load_page_latencies(run_dir))

    cat_html = (f"\n<h2>Разбивка по категориям контента</h2>\n{cat_section}"
                if cat_section else "")
    if aug_section:
        aug_html = ("\n<h2>Деградация по аугментациям (устойчивость рендера)</h2>\n"
                    f"{aug_section}")
    src_html = ("\n<h2>Cyrillic readiness: ru vs en (K1)</h2>\n" + src_section
                if src_section else "")
    lat_html = ("\n<h2>Распределение времени обработки страницы</h2>\n"
                f"{lat_svg}\n<p><em>Гистограмма по страницам (дедуп "
                "file×page×dpi×aug); ось X ограничена p99 — выбросы "
                "(timeout'ы) уходят в последний бин. Пунктир — p50/p95 "
                "по каждой модели.</em></p>" if lat_svg else "")
    dpi_html = ""
    if dpi_section:
        dpi_html = f"\n<h2>Матрица DPI ({dpi_str}): качество и latency</h2>\n{dpi_section}"

    html = f"""<!DOCTYPE html>
<html><head><meta charset="utf-8">
<title>Vision-bench: {meta.get('run_id', '')}</title>
<style>
body {{ font-family: system-ui, sans-serif; margin: 2em; max-width: 1200px; }}
table {{ border-collapse: collapse; margin: 1em 0; }}
th, td {{ border: 1px solid #ccc; padding: 6px 12px; text-align: left;
          white-space: nowrap; }}
th {{ background: #4472C4; color: white; }}
.good {{ color: green; }} .bad {{ color: red; }}
td.g {{ background: #d9ead3; }} td.y {{ background: #fff2cc; }} td.r {{ background: #f4cccc; }}
td.n, .n {{ color: #999; }}
.legend {{ font-size: 0.9em; color: #555; }}
</style></head><body>
<h1>Vision-bench: {' vs '.join(label for _, label in models)}</h1>
<p class="legend">🟢 хорошо · 🟡 терпимо · 🔴 плохо · ⚪ нейтрально.<br>
Пороги: accuracy / MD-valid — ≥0.90 зелёный, 0.70–0.90 жёлтый, &lt;0.70 красный;
fallback — 0 зелёный, до 0.2 жёлтый, выше красный;
$/страница, latency и Acc/$ — относительная шкала: лучший в таблице зелёный, худший красный.
Δ accuracy: &gt;0 зелёный (модель точнее), &lt;0 красный.</p>
<p>Run: {meta.get('run_id', '')} | DPI: {dpi_str} | Augment: {aug_str} |
Файлов: {len(meta.get('files', []))} | Max pages: {meta.get('max_pages', 'все')} |
Модели: {', '.join(label for _, label in models)}</p>
<p><em>Файлы: {files_str}</em></p>

<h2>Сводка</h2>
{_summary_table(ev, judge_used, models)}
{lat_html}
{cat_html}
{dpi_html}
{aug_html}
{src_html}
<h2>Стоимость и accuracy per $ (G1)</h2>
{cost_section}
<h2>Значимость различий (C4: McNemar + bootstrap)</h2>
{sig_section}
<h2>Сравнение</h2>
{_compare_table(ev, models)}

</body></html>"""

    out = run_dir / "report.html"
    out.write_text(html, encoding="utf-8")
    print(f"Отчёт: {out}")
    return out


def main():
    import argparse
    ap = argparse.ArgumentParser(description="Vision-bench report")
    ap.add_argument("run_dir", help="папка results/run_...")
    args = ap.parse_args()
    build_report(Path(args.run_dir))


if __name__ == "__main__":
    main()
