"""Стоимость (G1): $/страница из latency × ставка аренды GPU.

Модель стоимости (по согласованию с владельцем бенчмарка): обе модели —
self-hosted VLM на H100, стоимость страницы пропорциональна latency.
$ / page = latency_ms / 3_600_000 × rate_per_hour, rate ∈ [2.50, 4.30]
(типичная ставка аренды H100, $/час).

Производные метрики:
  * cost_usd_per_page_low / high — при нижней и верхней ставке;
  * accuracy_per_dollar — accuracy_all / $ за страницу (главная метрика
    tradeoff «качество на доллар»).

tokens_in/out при такой модели не используются (это GPU-время, не токены);
данные tokens_* остаются в results.jsonl для будущего token-based расчёта,
если часть трафика уйдёт на API.
"""
from __future__ import annotations

import os

# $/час аренды H100 (границы диапазона; env-override для пересчёта)
GPU_RATE_LOW = float(os.getenv("VISION_GPU_RATE_LOW", "2.50"))
GPU_RATE_HIGH = float(os.getenv("VISION_GPU_RATE_HIGH", "4.30"))


def cost_per_page(latency_ms: float, rate_per_hour: float) -> float:
    """$ за одну страницу при данной latency (ms) и ставке ($/час)."""
    return (latency_ms / 3_600_000.0) * rate_per_hour


def accuracy_per_dollar(accuracy: float, cost_usd_per_page: float) -> float:
    """«Качество на доллар»: сколько единиц accuracy даёт 1$ инференса."""
    if not cost_usd_per_page:
        return 0.0
    return accuracy / cost_usd_per_page
