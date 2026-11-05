"""Центральная конфигурация RAG Test Harness.

Все настройки берутся из .env (с дефолтами), здесь же описаны
параметры режимов и общие пути.

ВАЖНО: RAG-настройки OpenWebUI (CHUNK_SIZE, CHUNK_OVERLAP, TOP_K,
TOP_K_RERANKER, RELEVANCE_THRESHOLD, HYBRID_BM25_WEIGHT, RAG_FULL_CONTEXT
и т.п.) считаются ЭКЗОГЕННЫМИ: они меняются вручную в UI OpenWebUI
(Admin → Settings → Documents) между прогонами. Харнесс НЕ передаёт их
в запрос /api/v1/retrieval/query/doc (только collection_name + query)
и фиксирует фактический снимок конфига в run_meta.json.
"""
import json
import os
from pathlib import Path

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")

# --- LiteLLM (LLM / embedding / rerank) ---
API_URL = os.getenv("API_URL", "").rstrip("/")
LLM = os.getenv("LLM")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL")
RERANK_MODEL = os.getenv("RERANK_MODEL")
BEARER = os.getenv("BEARER")
# Модель-судья; ОБЯЗАТЕЛЬНО должна отличаться от LLM (проверяет preflight)
JUDGE_MODEL = os.getenv("JUDGE_MODEL") or LLM
# Модель перефразирования вопросов (2.4); по умолчанию = JUDGE_MODEL,
# должно отличаться от LLM (проверяет build_rephrased)
REPHRASE_MODEL = os.getenv("REPHRASE_MODEL") or JUDGE_MODEL

# Детерминированность LLM-запросов (D5)
LLM_TEMPERATURE = float(os.getenv("LLM_TEMPERATURE", "0"))
LLM_MAX_TOKENS = int(os.getenv("LLM_MAX_TOKENS", "512"))
LLM_SEED = int(os.getenv("LLM_SEED", "0"))
# Отключить thinking-режим Qwen (chat_template_kwargs); при 0 — не отправляем
DISABLE_THINKING = os.getenv("DISABLE_THINKING", "1") not in ("0", "false", "False", "")

# --- OpenWebUI ---
OPENWEBUI_URL = os.getenv("OPENWEBUI_URL", "http://localhost:3001").rstrip("/")
OPENWEBUI_API_KEY = os.getenv("OPENWEBUI_API_KEY")

# --- Параметры прогона ---
REQUEST_TIMEOUT_S = float(os.getenv("REQUEST_TIMEOUT_S", "180"))  # жёсткий wall-clock лимит на 1 запрос
INDEX_TIMEOUT_S = float(os.getenv("INDEX_TIMEOUT_S", "180"))     # лимит ожидания завершения индексации
RETRY = int(os.getenv("RETRY", "1"))                             # число ретраев (по статусу ошибки)
MAX_WORKERS = int(os.getenv("MAX_WORKERS", "2"))                 # параллельных чатов
REPEATS = int(os.getenv("REPEATS", "1"))                         # повторов на (файл×вопрос×режим)

# Набор файлов бенчмарка по умолчанию: ВСЕ файлы из questions.db.json
# (указать подмножество через BENCH_FILES в .env или --files в CLI)
BENCH_FILES = [f for f in os.getenv("BENCH_FILES", "").split() if f]

# --- Реальные пределы контекста (D3): limits.json пишет tools/find_max_context.py ---
LIMITS_FILE = BASE_DIR / "limits.json"


def _load_limits() -> dict:
    try:
        return json.loads(LIMITS_FILE.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


_LIMITS = _load_limits()


def context_limit_tokens() -> int:
    """Порог out_of_context: env > t_limit_tokens из limits.json > дефолт."""
    if os.getenv("CONTEXT_LIMIT_TOKENS"):
        return int(os.getenv("CONTEXT_LIMIT_TOKENS"))
    t = _LIMITS.get("t_limit_tokens")
    if isinstance(t, (int, float)) and t > 0:
        return int(t)
    return 128000


CONTEXT_LIMIT_TOKENS = context_limit_tokens()

# Выровнять контекст: прогонять rag_vector через тот же реранкер (RERANK_MODEL),
# что и rag_hybrid. Механизм харнесса (не настройка OpenWebUI). В фазе 3.2
# станет отдельным режимом vector_rerank; пока — флаг-переключатель.
VECTOR_RERANK = os.getenv("VECTOR_RERANK", "1") not in ("0", "false", "False", "")

# Сертификат корпоративного CA LiteLLM (пути для Linux); на Windows -> verify=False
CERT_PATH = "/etc/pki/ca-trust/extracted/pem/tls-ca-bundle.pem"
VERIFY_SSL = CERT_PATH if os.path.exists(CERT_PATH) else False

# --- Пути ---
GROUNDS_DIR = BASE_DIR / "ground_truth"
DOCS_DIR = GROUNDS_DIR / "docs"
QUESTIONS_DB = GROUNDS_DIR / "questions.db.json"
RESULTS_DIR = BASE_DIR / "results"

# --- Режимы: как собирается контекст (retrieval делает OpenWebUI, LLM — LiteLLM) ---
# RAG-параметры запроса не передаются — их задаёт сервер из своих настроек.
MODES = {
    "full_context": {
        "retrieval": "full",        # весь извлечённый текст документа (data.content)
    },
    "rag_vector": {
        "retrieval": "vector",      # поиск при ENABLE_RAG_HYBRID_SEARCH=off
    },
    "rag_hybrid": {
        "retrieval": "hybrid",      # поиск при ENABLE_RAG_HYBRID_SEARCH=on
    },
}

# --- Промпт ответа: одинаковый для всех режимов (переменная только контекст) ---
SYSTEM_PROMPT = (
    "Ты — ассистент, отвечающий на вопросы по предоставленному документу. "
    "Опирайся ТОЛЬКО на предоставленный контекст. Если ответа в контексте нет — "
    "прямо скажи, что информации недостаточно. "
    "Отвечай кратко и по делу, на языке вопроса. В последнем предложении "
    "дай ответ в формате «Ответ: …» (для чисел — только итоговое число, "
    "без перечисления всех вариантов)."
)

CONTEXT_HEADER_RAG = (
    "Ниже приведены фрагменты документа, найденные поиском.\n\n"
    "{context}\n\n---\n"
)

CONTEXT_HEADER_FULL = (
    "Ниже приведён полный текст документа.\n\n"
    "{context}\n\n---\n"
)
