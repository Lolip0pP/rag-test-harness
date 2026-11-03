"""Статистика: CI Уилсона и сводка по режимам (фаза 0.2/0.3).

Основная метрика — accuracy_all = доля correct среди ВСЕХ запланированных
строк (error/timeout/out_of_context/wrong/abstain = 0).
"""
import math

import polars as pl


def wilson_ci(k: int, n: int, z: float = 1.96) -> tuple:
    """95 % доверительный интервал Уилсона для доли k/n."""
    if n <= 0:
        return None, None
    p = k / n
    denom = 1 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return max(0.0, center - half), min(1.0, center + half)


def _rate(df: pl.DataFrame, pred: pl.Expr) -> tuple:
    n = df.height
    k = int(pred.sum()) if n else 0
    lo, hi = wilson_ci(k, n)
    return (k / n) if n else None, lo, hi


def mode_summary(df: pl.DataFrame) -> list:
    """Сводка по режимам: все строки в знаменателе, null не теряются."""
    out = []
    for mode, d in df.group_by("mode", maintain_order=True):
        mode = mode[0] if isinstance(mode, tuple) else mode
        d = d[0] if isinstance(d, list) else d
        n = d.height
        occ = d.get_column("outcome").to_list()

        def _rate_of(*names):
            k = sum(1 for o in occ if o in names)
            lo, hi = wilson_ci(k, n)
            return (k / n) if n else None, lo, hi, k

        acc, acc_lo, acc_hi, n_corr = _rate_of("correct")
        ans, ans_lo, ans_hi, n_ans = _rate_of("correct", "wrong")
        abstr, abstr_lo, abstr_hi, n_abst = _rate_of("abstain")
        wr, _, _, n_wrong = _rate_of("wrong")
        err, _, _, n_err = _rate_of("error", "timeout", "out_of_context")
        # acc_given_answered: доля correct среди отвечавших (не-отказ)
        k_ga = sum(1 for o in occ if o == "correct")
        if n_ans:
            ga = k_ga / n_ans
            ga_lo, ga_hi = wilson_ci(k_ga, n_ans)
        else:
            ga, ga_lo, ga_hi = None, None, None
        comp = d.filter(pl.col("composite").is_not_null())
        lat = d.get_column("latency_ms").drop_nulls()
        out.append({
            "mode": str(mode),
            "n_total": n,
            "n_ok": sum(1 for o in occ if o in ("correct", "wrong", "abstain")),
            "n_correct": n_corr,
            "accuracy_all": round(acc, 4) if acc is not None else None,
            "accuracy_all_ci95": (round(acc_lo, 4), round(acc_hi, 4))
                                 if acc_lo is not None else None,
            "answered_rate": round(ans, 4) if ans is not None else None,
            "acc_given_answered": round(ga, 4) if ga is not None else None,
            "acc_given_answered_ci95": (round(ga_lo, 4), round(ga_hi, 4))
                                       if ga_lo is not None else None,
            "abstain_rate": round(abstr, 4) if abstr is not None else None,
            "wrong_rate": round(wr, 4) if wr is not None else None,
            "error_rate": round(err, 4) if err is not None else None,
            "composite_mean": (float(comp.get_column("composite").mean())
                               if comp.height else None),
            "latency_p50_ms": float(lat.quantile(0.5)) if lat.len() else None,
            "latency_p95_ms": float(lat.quantile(0.95)) if lat.len() else None,
        })
    return out


def summary_frame(df: pl.DataFrame) -> pl.DataFrame:
    rows = mode_summary(df)
    df2 = pl.DataFrame(rows)
    # CI — строкой "(lo, hi)" для CSV
    for colname in ("accuracy_all_ci95", "acc_given_answered_ci95"):
        if colname in df2.columns:
            vals = df2.get_column(colname).to_list()
            df2 = df2.with_columns(pl.Series(
                colname, [f"({x[0]:.3f}; {x[1]:.3f})" if x else ""
                          for x in vals]))
    return df2
