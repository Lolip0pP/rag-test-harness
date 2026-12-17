"""Центральная конфигурация vision-bench.

Все настройки — из .env (видим в корне репо, load_dotenv один раз).
Модели:
  * Nemotron — NEMOTRON_*  (внешний endpoint LiteLLM, TASK_PROMPT, parse)
  * Qwen3.8  — LLM + API_URL (текущий endpoint LiteLLM, FALLBACK_PROMPT)

Рендер: PyMuPDF (fitz), ProcessPoolExecutor (RENDER_WORKERS процессов).
Детект bad render: compression_check (zlib-ratio), пороги SUSPECT/STRONG.
"""
from __future__ import annotations

import os
import threading
from pathlib import Path

from dotenv import load_dotenv

# Корень репо (vision_bench/ лежит в корне)
BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")

# --- Nemotron (внешний endpoint LiteLLM, parse-модель) ---
NEMOTRON_BASE_URL = os.getenv("NEMOTRON_BASE_URL", "").rstrip("/")
NEMOTRON_API_KEY = os.getenv("NEMOTRON_API_KEY")
NEMOTRON_MODEL = os.getenv("NEMOTRON_MODEL")

# --- Qwen3.8 (текущий LiteLLM endpoint из .env, RAG-харнесс) ---
# Переиспользуем из ../config.py: API_URL, LLM, BEARER
# (не читаем их повторно, чтобы не дублировать)

# --- Рендер ---
PDF_DPI = int(os.getenv("VISION_DPI", "150"))
RENDER_WORKERS = int(os.getenv("VISION_RENDER_WORKERS", "4"))

# --- Матрица DPI (A1): дефолтная матрица для прогонов ---
# VISION_DPIS="100,150,200,300" — полный свип устойчивости к разрешению;
# по умолчанию (env не задан) — одиночный VISION_DPI (обратная совместимость).
def _parse_dpis(s: str) -> list:
    return [int(x) for x in s.split(",") if x.strip()]

DEFAULT_DPIS = _parse_dpis(os.getenv("VISION_DPIS", "")) or [PDF_DPI]

# --- Аугментации (A2/A3): режим по умолчанию (none|scan|all) ---
DEFAULT_AUGMENT = os.getenv("VISION_AUGMENT", "none")

# CPU-семмафор: лимит на суммарное количество процессов рендера
# (чтобы не съесть все ядра на больших PDF). По умолчанию — RENDER_WORKERS.
CPU_LIMIT = int(os.getenv("VISION_CPU_LIMIT", str(RENDER_WORKERS)))
cpu_semaphore = threading.Semaphore(CPU_LIMIT)

# --- Compression check (пороги для detекта bad render) ---
# Значения совпадают с дефолтами в compression_check.py (env-override там же).
COMPRESSION_SUSPECT = float(os.getenv("COMPRESSION_SUSPECT", "6.0"))
COMPRESSION_STRONG = float(os.getenv("COMPRESSION_STRONG", "8.0"))

# --- LLM-as-a-judge для промахов exact_match (см. evaluation/judge.py) ---
# VISION_JUDGE=1 — включить по умолчанию (CLI --judge перекрывает);
# судья вызывается только для промахов выбранных категорий.
JUDGE_ENABLED = os.getenv("VISION_JUDGE", "0") in ("1", "true", "True", "yes")
JUDGE_CATEGORIES = [c.strip() for c in
                    os.getenv("VISION_JUDGE_CATEGORIES", "chart,image").split(",")
                    if c.strip()]
# Предпочтительная модель судьи; при её недоступности в каталоге LiteLLM —
# fallback на JUDGE_MODEL (NESTLE/Qwen3.6) ТОЛЬКО с явным подтверждением
# в консоли (или VISION_JUDGE_ALLOW_FALLBACK=1 для CI/ночных прогонов).
PREFERRED_JUDGE_MODEL = os.getenv("VISION_JUDGE_MODEL", "CLOUD/GLM-5.3-Flash")
JUDGE_FALLBACK_AUTO = os.getenv("VISION_JUDGE_ALLOW_FALLBACK", "0") in (
    "1", "true", "True", "yes")

# --- Пути ---
RESULTS_DIR = BASE_DIR / "vision_bench" / "results"

# --- Таймауты (wall-clock, сек) ---
VISION_TIMEOUT_S = float(os.getenv("VISION_TIMEOUT_S", "180"))
RENDER_TIMEOUT_S = float(os.getenv("VISION_RENDER_TIMEOUT_S", "600"))
# M9: жёсткий wall-clock дедлайн на запрос (requests-timeout — только
# на чтение сокета; медленный сервер обходил 180 с — реальный случай 370 c).
WALL_CLOCK_TIMEOUT_S = float(os.getenv("VISION_WALL_CLOCK_TIMEOUT_S", "180"))

# --- Лимит вывода (M2/M3): держать РАЗДЕЛЬНО для честного сравнения ---
# Дефолт 4096 недодан по докам. NVIDIA (nvidia/Nemotron-3.5-Parse) рекомендует
# max_new_tokens=8744 (temperature=0, top_k=1, repetition_penalty=1.1). Qwen-27B
# имеет 32k+ контекст, 8192 безопасно. Поднять лимит → падает доля обрезанных
# страниц (STMT-TB-1) и исчезают ложные промахи «не хватило окна».
NEMOTRON_MAX_TOKENS = int(os.getenv("NEMOTRON_MAX_TOKENS", "8744"))
QWEN_MAX_TOKENS = int(os.getenv("QWEN_MAX_TOKENS", "8192"))
# Рекомендуемые параметры сэмплинга Nemotron по докам NVIDIA (greedy).
NEMOTRON_TEMPERATURE = float(os.getenv("NEMOTRON_TEMPERATURE", "0"))
NEMOTRON_TOP_K = int(os.getenv("NEMOTRON_TOP_K", "1"))
NEMOTRON_REPETITION_PENALTY = float(
    os.getenv("NEMOTRON_REPETITION_PENALTY", "1.1"))

# --- Нормализация омоглифов (M11) в exact-match (evaluation/homoglyphs.py) ---
# VISION_HOMOGLYPH_NORM=0 — выключить (A/B-сравнение «с фолдом / без»).
# Применяется симметрично к эталону и ответу; контекстная эвристика
# «не порти текст» (L1 ран / L2 блоб / L3 априор документа).
HOMOGLYPH_NORM = os.getenv("VISION_HOMOGLYPH_NORM", "1") in (
    "1", "true", "True", "yes")

# --- Triple pass (M10): третья рука сравнения, nemotron_triple ---------------
# Порт референс-протокола NVIDIA (reference/dflash2-passes): fullpage+parse
# cap 8744, detection cap 4096, crops temp 0.1 rep 1.0; union регионов
# (детекция + полнопажные, IoU-фильтры 0.85/0.5), кроп с margin 12px+4%,
# JPEG q95. Temperature по умолчанию 0 (greedy, как в single-руке) —
# изолируем эффект стратегии проходов от эффекта сэмплинга; референсные
# 0.2/0.2/0.1 включаются через .env (NEMOTRON_TP_*_TEMPERATURE).
NEMOTRON_TRIPLE_ENABLED = os.getenv("VISION_NEMOTRON_TRIPLE", "1") in (
    "1", "true", "True", "yes")
NEMOTRON_TP_MAX_REGIONS = int(os.getenv("NEMOTRON_TP_MAX_REGIONS", "80"))
NEMOTRON_TP_CROP_MARGIN_PX = int(os.getenv("NEMOTRON_TP_CROP_MARGIN_PX", "12"))
NEMOTRON_TP_CROP_MARGIN_RATIO = float(
    os.getenv("NEMOTRON_TP_CROP_MARGIN_RATIO", "0.04"))


def _stage_settings(env_prefix: str, default_temp: float,
                    default_rep: float, default_max: int) -> dict:
    return {
        "temperature": float(os.getenv(f"{env_prefix}_TEMPERATURE",
                                       default_temp)),
        "repetition_penalty": float(os.getenv(f"{env_prefix}_REPETITION_PENALTY",
                                              default_rep)),
        "max_tokens": int(os.getenv(f"{env_prefix}_MAX_TOKENS", default_max)),
    }


# fullpage = та же конфигурация, что single-рука (greedy, rep 1.1, 8744)
NEMOTRON_TP_FULLPAGE_SETTINGS = _stage_settings(
    "NEMOTRON_TP_FULLPAGE", NEMOTRON_TEMPERATURE,
    NEMOTRON_REPETITION_PENALTY, NEMOTRON_MAX_TOKENS)
# detection: референсный cap 4096, rep 1.05, temp как в полной руке
NEMOTRON_TP_DETECT_SETTINGS = _stage_settings(
    "NEMOTRON_TP_DETECT", NEMOTRON_TEMPERATURE, 1.05, 4096)
# crop: референс temp 0.1 rep 1.0 (тут осознанно берём референсные 0.0/1.0
# как greedy; crop-текст маленький — rep penalty почти не влияет)
NEMOTRON_TP_CROP_SETTINGS = _stage_settings(
    "NEMOTRON_TP_CROP", NEMOTRON_TEMPERATURE, 1.0, NEMOTRON_MAX_TOKENS)

# --- SSL (корпоративный CA: Linux -> CA-bundle, Windows -> verify=False) ---
# Тот же паттерн, что в корневом config.py (RAG-харнесс).
CERT_PATH = "/etc/pki/ca-trust/extracted/pem/tls-ca-bundle.pem"
VERIFY_SSL = CERT_PATH if os.path.exists(CERT_PATH) else False
