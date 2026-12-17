"""Статистика для vision_bench (C4): CI Уилсона, парный McNemar, bootstrap.

Скопировано из ../evaluation/stats.py (RAG-харнесс) для self-contained'ности
vision_bench (та же конвенция, что в exact_match.py). Взяты только чистые
(pure-python) функции — polars-часть RAG-харнесса не нужна.

С4 требует CI и значимость ВНУТРИ категорий и DPI: пары выравниваются по
(file_id, page, qid, dpi, aug), сравнение nemotron vs qwen.
"""
from __future__ import annotations

import math
from math import comb
import random


def wilson_ci(k: int, n: int, z: float = 1.96) -> tuple:
    """95% доверительный интервал Уилсона для доли k/n."""
    if n <= 0:
        return None, None
    p = k / n
    denom = 1 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return max(0.0, center - half), min(1.0, center + half)


def mcnemar(a: list, b: list) -> dict:
    """Тест МакНемара для парных бинарных исходов (hit 0/1).

    a, b — aligned-списки по одному и тому же (file, page, question, dpi, aug).
    Двусторонний точный биномиальный p (H0: p=0.5 на discordant-парах)
    + хи-квадрат с коррекцией Йетса (ориентир).
    """
    n01 = sum(1 for x, y in zip(a, b) if x == 0 and y == 1)
    n10 = sum(1 for x, y in zip(a, b) if x == 1 and y == 0)
    n = n01 + n10
    if n == 0:
        return {"n_disc": 0, "n01": n01, "n10": n10,
                "p_exact": None, "chi2": None}
    k = min(n01, n10)
    p = 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n
    chi2 = (abs(n01 - n10) - 1) ** 2 / n
    return {"n_disc": n, "n01": n01, "n10": n10,
            "p_exact": round(min(1.0, p), 6), "chi2": round(chi2, 3)}


def paired_bootstrap_diff(a: list, b: list, n_boot: int = 2000,
                          seed: int = 42, ci: float = 0.95) -> dict:
    """CI для разности долей (mean a − mean b) парным bootstrap'ом.

    Детерминирован (фиксированный seed) — повторный вызов даёт тот же CI.
    """
    n = len(a)
    if n == 0:
        return {"diff": None, "ci_lo": None, "ci_hi": None}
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


def paired_stats(a: list, b: list) -> dict:
    """Комплект C4 для одной пары (модели) в одном срезе: McNemar + bootstrap."""
    m = mcnemar(a, b)
    bs = paired_bootstrap_diff(a, b)
    return {"n_paired": len(a), **m, "diff_a_minus_b": bs["diff"],
            "diff_ci_lo": bs["ci_lo"], "diff_ci_hi": bs["ci_hi"]}
