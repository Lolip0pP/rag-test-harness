"""Центральная конфигурация RAG Test Harness.

Все настройки берутся из .env (с дефолтами), здесь же описаны
параметры трёх режимов OpenWebUI и общие пути.
"""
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
# Модель-судья; должна отличаться от LLM (меняется в .env)
JUDGE_MODEL = os.getenv("JUDGE_MODEL") or LLM

# --- OpenWebUI ---
OPENWEBUI_URL = os.getenv("OPENWEBUI_URL", "http://localhost:3001").rstrip("/")
OPENWEBUI_API_KEY = os.getenv("OPENWEBUI_API_KEY")

# --- Параметры прогона ---
TOP_K = int(os.getenv("TOP_K", "8"))                       # кандидатов до реранка (передаём в query/doc)
K_RERANKER = int(os.getenv("K_RERANKER", "3"))             # чанков в контекст после реранка
RELEVANCE_THRESHOLD = float(os.getenv("RELEVANCE_THRESHOLD", "0.0"))  # порог релевантности
HYBRID_WEIGHT = float(os.getenv("HYBRID_WEIGHT", "0.7"))  # вес вектора в hybrid (BM25 = 0.3)
REQUEST_TIMEOUT_S = float(os.getenv("REQUEST_TIMEOUT_S", "180"))  # жёсткий wall-clock лимит на 1 запрос
LATENCY_LIMIT_S = float(os.getenv("LATENCY_LIMIT_S", "30"))   # только информационно (run_meta)
RETRY = int(os.getenv("RETRY", "1"))                        # число ретраев (по статусу ошибки)
MAX_WORKERS = int(os.getenv("MAX_WORKERS", "2"))             # параллельных чатов
CONTEXT_LIMIT_TOKENS = int(os.getenv("CONTEXT_LIMIT_TOKENS", "128000"))
INDEX_DELAY_S = float(os.getenv("INDEX_DELAY_S", "20"))      # пауза после upload (индексация)
INDEX_TIMEOUT_S = float(os.getenv("INDEX_TIMEOUT_S", "180")) # лимит ожидания завершения индексации
# Набор файлов бенчмарка по умолчанию: 3 XLSX
BENCH_FILES = [f for f in os.getenv(
    "BENCH_FILES", "XLSX-S1 XLSX-S2 XLSX-S3").split()]
# грубая оценка токенов: символы / CHAR_PER_TOKEN
CHAR_PER_TOKEN = float(os.getenv("CHAR_PER_TOKEN", "3.5"))

# Выровнять контекст: прогонять rag_vector через тот же реранкер (RERANK_MODEL),
# что и rag_hybrid, и давать в контекст K_RERANKER чанков. Нужно, потому что
# серверная ветка vector игнорирует k_reranker (отдаёт k чанков), а hybrid — нет.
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
# hybrid_bm25_weight — вес BM25 в API /retrieval/query/doc; вес вектора = 1 - weight
MODES = {
    "full_context": {
        "retrieval": "full",        # весь извлечённый текст документа
    },
    "rag_vector": {
        "retrieval": "vector",      # только векторный поиск (hybrid=False)
    },
    "rag_hybrid": {
        "retrieval": "hybrid",      # вектор + BM25 (веса по HYBRID_WEIGHT)
        "hybrid_bm25_weight": 1.0 - HYBRID_WEIGHT,
    },
}

# --- Промпт ответа: одинаковый для всех режимов (переменная только контекст) ---
SYSTEM_PROMPT = (
    "Ты — ассистент, отвечающий на вопросы по предоставленному документу. "
    "Опирайся ТОЛЬКО на предоставленный контекст. Если ответа в контексте нет — "
    "прямо скажи, что информации недостаточно. "
    "Отвечай кратко и по делу, на языке вопроса."
)

CONTEXT_HEADER_RAG = (
    "Ниже приведены фрагменты документа, найденные поиском.\n\n"
    "{context}\n\n---\n"
)

CONTEXT_HEADER_FULL = (
    "Ниже приведён полный текст документа.\n\n"
    "{context}\n\n---\n"
)
