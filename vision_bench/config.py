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

# CPU-семмафор: лимит на суммарное количество процессов рендера
# (чтобы не съесть все ядра на больших PDF). По умолчанию — RENDER_WORKERS.
CPU_LIMIT = int(os.getenv("VISION_CPU_LIMIT", str(RENDER_WORKERS)))
cpu_semaphore = threading.Semaphore(CPU_LIMIT)

# --- Compression check (пороги для detекта bad render) ---
# Значения совпадают с дефолтами в compression_check.py (env-override там же).
COMPRESSION_SUSPECT = float(os.getenv("COMPRESSION_SUSPECT", "6.0"))
COMPRESSION_STRONG = float(os.getenv("COMPRESSION_STRONG", "8.0"))

# --- Пути ---
RESULTS_DIR = BASE_DIR / "vision_bench" / "results"

# --- Таймауты (wall-clock, сек) ---
VISION_TIMEOUT_S = float(os.getenv("VISION_TIMEOUT_S", "180"))
RENDER_TIMEOUT_S = float(os.getenv("VISION_RENDER_TIMEOUT_S", "600"))

# --- SSL (корпоративный CA: Linux -> CA-bundle, Windows -> verify=False) ---
# Тот же паттерн, что в корневом config.py (RAG-харнесс).
CERT_PATH = "/etc/pki/ca-trust/extracted/pem/tls-ca-bundle.pem"
VERIFY_SSL = CERT_PATH if os.path.exists(CERT_PATH) else False
