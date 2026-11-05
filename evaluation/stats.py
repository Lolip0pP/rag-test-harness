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


# ---------------------------------------------------------------------------
# 4.2: парные сравнения режимов (McNemar + bootstrap)
# ---------------------------------------------------------------------------

def mcnemar(a: list, b: list) -> dict:
    """Тест МакНемара для парных бинарных исходов (correct 0/1).

    a, b — aligned-списки по одной и той же задаче (file, question, repeat).
    Возвращает discordant-пары и двусторонний точный p (биномиальный,
    H0: p=0.5) + хи-квадрат с коррекцией Йетса (ориентир)."""
    n01 = sum(1 for x, y in zip(a, b) if x == 0 and y == 1)
    n10 = sum(1 for x, y in zip(a, b) if x == 1 and y == 0)
    n = n01 + n10
    if n == 0:
        return {"n_disc": 0, "n01": n01, "n10": n10,
                "p_exact": None, "chi2": None}
    from math import comb
    k = min(n01, n10)
    p = 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n
    chi2 = (abs(n01 - n10) - 1) ** 2 / n
    return {"n_disc": n, "n01": n01, "n10": n10,
            "p_exact": round(min(1.0, p), 6), "chi2": round(chi2, 3)}


def paired_bootstrap_diff(a: list, b: list, n_boot: int = 2000,
                          seed: int = 42, ci: float = 0.95) -> dict:
    """CI для разности долей (mean a − mean b) парным bootstrap'ом."""
    n = len(a)
    if n == 0:
        return {"diff": None, "ci_lo": None, "ci_hi": None}
    import random
    rng = random.Random(seed)
    d = [x - y for x, y in zip(a, b)]
    diff = sum(d) / n
    boots = []
    for _ in range(n_boot):
        idx = [rng.randrange(n) for _ in range(n)]
        boots.append(sum(d[i] for i in idx) / n)
    boots.sort()
    lo = boots[max(0, int((1 - ci) / 2 * len(boots)))]
    hi = boots[min(len(boots) - 1, int((1 + ci) / 2 * len(boots)) - 1)]
    return {"diff": round(diff, 4), "ci_lo": round(lo, 4),
            "ci_hi": round(hi, 4)}


def pairwise_modes(df: pl.DataFrame) -> list:
    """Парные сравнения всех режимов по correct (McNemar + bootstrap).

    Пары выравниваются по (file_id, question_id, repeat); строки,
    отсутствующие в одном из режимов, отбрасываются."""
    modes = [str(m) for m, in
             df.select("mode").unique().sort("mode").iter_rows()]
    out = []
    for i in range(len(modes)):
        for j in range(i + 1, len(modes)):
            ma, mb = modes[i], modes[j]
            da = df.filter(pl.col("mode") == ma).select(
                "file_id", "question_id", "repeat", "correct")
            dbb = df.filter(pl.col("mode") == mb).select(
                "file_id", "question_id", "repeat", "correct")
            dd = da.join(dbb, on=["file_id", "question_id", "repeat"],
                         suffix="_b")
            pa = dd.get_column("correct").to_list()
            pb = dd.get_column("correct_b").to_list()
            a, b = [], []
            for x, y in zip(pa, pb):
                if x is None or y is None:
                    continue
                a.append(1 if x == 1 else 0)
                b.append(1 if y == 1 else 0)
            m = mcnemar(a, b)
            bs = paired_bootstrap_diff(a, b)
            out.append({"mode_a": ma, "mode_b": mb, "n_paired": len(a),
                        **m,
                        "diff_a_minus_b": bs["diff"],
                        "diff_ci95": (f"({bs['ci_lo']}; {bs['ci_hi']})"
                                      if bs["ci_lo"] is not None else "")})
    return out
