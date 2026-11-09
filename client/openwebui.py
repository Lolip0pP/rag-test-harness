"""Клиент OpenWebUI REST API (Bearer OPENWEBUI_API_KEY).

Ключевые точки (проверено на инстансе 0.11.4):
  POST /api/v1/files/                  — загрузка документа (индексация)
  GET  /api/v1/files/{id}              — метаданные + полный текст (data.content)
  DELETE /api/v1/files/{id}            — удаление документа (и его индекса)
  POST /api/v1/retrieval/query/doc     — RAG-поиск (vector / hybrid + BM25 + reranker);
                                         ответ: SearchResult (ids/documents/metadatas/distances)
  POST /api/v1/chat/completions        — прокси в LiteLLM (контекст собирает раннер)
Каждый (file × question × mode) — отдельный запрос без истории.
"""
import json
import os
import time
from pathlib import Path

import concurrent.futures
import logging

import requests

import config

log = logging.getLogger("openwebui")

# Пул потоков для жёсткого wall-clock лимита: HTTP-вызов выполняется в
# одноразовом потоке, а вызывающий ждёт его с дедлайном. При достижении
# дедлайна вызывающий перестаёт ждать; «сиротский» запрос обрывается, когда
# сработает его собственный read-timeout (равный дедлайну) или сервер
# в конце концов ответит.
_BOUNDED_POOL = concurrent.futures.ThreadPoolExecutor(
    max_workers=8, thread_name_prefix="http-bounded")


def bounded_post(url: str, headers: dict, json_body: dict,
                 deadline_s: float, tag: str = "") -> tuple:
    """requests.post с жёстким wall-clock дедлайном.

    Обычный timeout у requests — это таймаут «затишья»: зависший сервер,
    периодически каплящий данные, может жить дольше лимита. Здесь
    deadline_s — потолок ОБЩЕГО времени запроса.

    Возвращает (response, error): error == None при успехе, иначе строка —
    «hard_timeout: ...» или текст исключения requests.
    """
    def _work():
        try:
            return requests.post(url, headers=headers, json=json_body,
                                 timeout=deadline_s)
        except requests.RequestException as e:
            return f"{type(e).__name__}: {e}"

    fut = _BOUNDED_POOL.submit(_work)
    try:
        out = fut.result(timeout=deadline_s)
    except concurrent.futures.TimeoutError:
        log.warning("жёсткий лимит %.0f с превышен%s — запрос отброшен "
                    "на клиенте (на сервере может догенерировываться)",
                    deadline_s, f" [{tag}]" if tag else "")
        return None, f"hard_timeout: wall-clock {deadline_s:.0f} s exceeded"
    if isinstance(out, requests.Response):
        return out, None
    return None, out


class OpenWebUI:
    def __init__(self, url: str = None, api_key: str = None):
        self.url = (url or config.OPENWEBUI_URL).rstrip("/")
        self.key = api_key or config.OPENWEBUI_API_KEY
        if not self.key:
            raise RuntimeError("OPENWEBUI_API_KEY не задан в .env")
        self.headers = {"Authorization": f"Bearer {self.key}"}

    # ---------- health / models ----------
    def health(self) -> bool:
        try:
            r = requests.get(f"{self.url}/health", timeout=10)
            return r.status_code == 200
        except requests.RequestException:
            return False

    def models(self) -> list:
        r = requests.get(f"{self.url}/api/v1/models", headers=self.headers, timeout=15)
        r.raise_for_status()
        return [m.get("id") for m in r.json().get("data", [])]

    # ---------- files ----------
    def upload_file(self, path: Path, name: str = None) -> str:
        """Загружает файл, возвращает file_id.

        Эндпоинт этого инстанса (OpenWebUI 0.11.4): POST /api/v1/files/
        """
        path = Path(path)
        with open(path, "rb") as f:
            r = requests.post(
                f"{self.url}/api/v1/files/",
                headers=self.headers,
                files={"file": (name or path.name, f)},
                timeout=900,
            )
        r.raise_for_status()
        return r.json()["id"]

    def delete_file(self, file_id: str) -> bool:
        try:
            r = requests.delete(f"{self.url}/api/v1/files/{file_id}",
                                headers=self.headers, timeout=120)
            return r.status_code == 200
        except requests.RequestException:
            return False

    # ---------- RAG retrieval (стек OpenWebUI: embedding + BM25 + reranker) ----------
    def retrieval_config(self) -> dict:
        """GET /api/v1/retrieval/config — актуальные RAG-настройки сервера."""
        try:
            r = requests.get(f"{self.url}/api/v1/retrieval/config",
                             headers=self.headers, timeout=15)
            if r.status_code == 200:
                return r.json() or {}
        except requests.RequestException:
            pass
        return {}

    def get_file_meta(self, file_id: str) -> dict:
        """GET /api/v1/files/{id} -> {status, content, data, error}.
        content — полный извлечённый текст (data.content)."""
        try:
            r = requests.get(f"{self.url}/api/v1/files/{file_id}",
                             headers=self.headers, timeout=60)
            if r.status_code != 200:
                return {"status": "error", "content": "", "data": {},
                        "error": f"HTTP {r.status_code}: {r.text[:300]}"}
            data = r.json() or {}
            d = data.get("data") or {}
            return {"status": "ok", "content": d.get("content") or "",
                    "data": d}
        except requests.RequestException as e:
            return {"status": "error", "content": "", "data": {},
                    "error": f"{type(e).__name__}: {e}"}

    def wait_indexed(self, file_id: str, timeout_s: float = 900,
                     poll_s: float = 3) -> dict:
        """Ждём завершения индексации: data.status == 'completed'.

        Логит статус каждые 30 с (висящая индексация видна в логе),
        при timeout возвращает wait_s + last_status/last_error
        (доказательство: серверный статус и data.error).
        """
        log = logging.getLogger("openwebui")
        t0 = time.time()
        last_st, last_err = None, None
        polls = 0
        while time.time() - t0 < timeout_s:
            meta = self.get_file_meta(file_id)
            d = meta.get("data") or {}
            st, err = d.get("status"), d.get("error")
            last_st, last_err = st, err
            polls += 1
            if st == "completed":
                return {"status": "ok", "content": meta.get("content", ""),
                        "wait_s": time.time() - t0}
            if st in ("error", "failed"):
                return {"status": "error",
                        "error": err or "indexing error",
                        "wait_s": time.time() - t0,
                        "last_status": st, "last_error": err}
            if polls % 10 == 1:
                log.info(f"  индексация {file_id[:8]}: status={st}, "
                         f"прошло {time.time() - t0:.0f} с")
            time.sleep(poll_s)
        return {"status": "error",
                "error": f"indexing timeout {timeout_s}s",
                "wait_s": time.time() - t0,
                "last_status": last_st, "last_error": last_err}

    def retrieval_query_doc(self, collection_name: str, query: str,
                            hybrid: bool = None, timeout: float = 120) -> dict:
        """POST /api/v1/retrieval/query/doc.

        НАСТРОЙКИ ЭКЗОГЕННЫ: k, k_reranker, порог, вес BM25 применяются
        сервером из настроек OpenWebUI (снимок — в retrieval_config(),
        харнесс фиксирует в run_meta.json). Режим vector/hybrid задаётся
        полем payload `hybrid` (сервер: v0.11.4 QueryDocForm):
        True  — hybrid-ветка (Ensemble + серверный реранкер, TOP_K_RERANKER);
        False — чистый векторный поиск (k = TOP_K);
        None  — решение сервера по ENABLE_RAG_HYBRID_SEARCH (НЕ ИСПОЛЬЗУТЬ:
        при setting=on rag_vector молча деградировал в hybrid — баг,
        найден 2026-11-09 по прогонам 164924/131941/132438/133656).
        ВНИМАНИЕ: при setting=off сервер игнорирует hybrid=True
        (векторная ветка) — preflight это проверяет.

        Ответ сервера: [ids, metadatas] — два списка (id чанков + metadata),
        БЕЗ текста чанка. Возвращаем {status, docs: [{id, metadata}],
        latency_ms, error}.
        """
        t0 = time.time()
        payload = {"collection_name": collection_name, "query": query}
        if hybrid is not None:
            payload["hybrid"] = hybrid
        res = {"status": "error", "docs": [], "latency_ms": 0, "error": None}
        resp, err = bounded_post(
            f"{self.url}/api/v1/retrieval/query/doc",
            {**self.headers, "Content-Type": "application/json"},
            payload, timeout, tag="retrieval")
        res["latency_ms"] = (time.time() - t0) * 1000
        if resp is None:
            res["error"] = err
            return res
        try:
            if resp.status_code != 200:
                res["error"] = f"HTTP {resp.status_code}: {resp.text[:500]}"
                return res
            data = resp.json()
            if os.getenv("DEBUG_RETRIEVAL"):
                with open(os.path.join(os.getenv("DEBUG_RETRIEVAL"),
                                       f"retr_{time.time_ns()}.json"),
                          "w", encoding="utf-8") as f:
                    json.dump({"payload": payload, "raw": data}, f,
                              ensure_ascii=False)
            docs = []
            if isinstance(data, dict) and \
                    any(k in data for k in ("ids", "documents", "metadatas")):
                # vector: {ids, documents, metadatas};
                # hybrid: {distances, documents, metadatas} (без ключа ids)
                ids = (data.get("ids") or [[]])[0]
                metas = (data.get("metadatas") or [[]])[0]
                texts = (data.get("documents") or [[]])[0]
                dists = (data.get("distances") or [[]])[0]
                # ВАЖНО: в hybrid-ответе ids может быть пустым,
                # а documents/metadatas заполнены — идём по длине
                n = max(len(texts), len(metas), len(ids))
                for idx in range(n):
                    docs.append({
                        "id": ids[idx] if idx < len(ids) else None,
                        "metadata": metas[idx] if idx < len(metas) else {},
                        "text": texts[idx] if idx < len(texts) else "",
                        "distance": dists[idx] if idx < len(dists) else None,
                    })
            elif isinstance(data, list) and len(data) == 2 \
                    and all(isinstance(x, list) for x in data):
                # legacy: [ids, metadatas]
                ids, metadatas = data
                for i, m in zip(ids, metadatas):
                    docs.append({"id": i, "metadata": m or {}, "text": "",
                                 "distance": None})
            elif isinstance(data, list):
                # на будущее: список {text, metadata}
                for d in data:
                    if isinstance(d, dict):
                        docs.append({"id": d.get("id"),
                                     "metadata": d.get("metadata") or d,
                                     "text": d.get("text") or "",
                                     "distance": None})
            res["docs"] = docs
            res["status"] = "ok"
            return res
        except ValueError as e:
            res["error"] = f"invalid JSON: {e}"
            return res

    # ---------- chat (прокси в LiteLLM; контекст собирает раннер) ----------
    def ask(self, question: str, system: str = None,
            timeout: float = None) -> dict:
        """Один чат-запрос (один вопрос, без истории).

        Детерминированность (D5): temperature=0, max_tokens, seed; thinking
        отключён через chat_template_kwargs (если DISABLE_THINKING).
        Fallback на reasoning_content ЗАПРЕЩЁН: answer только из content;
        reasoning (если пришёл) логируется отдельно как reasoning_snippet.

        Возвращает dict: status: ok | error, answer, latency_ms,
        tokens_in, tokens_out, finish_reason, http.
        Жёсткий wall-clock лимит: timeout or REQUEST_TIMEOUT_S; при
        превышении status=error, raw="hard_timeout: ...". """
        t0 = time.time()
        messages = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": question})
        payload = {"model": config.LLM, "messages": messages, "stream": False,
                   "temperature": config.LLM_TEMPERATURE,
                   "max_tokens": config.LLM_MAX_TOKENS,
                   "seed": config.LLM_SEED}
        if config.DISABLE_THINKING:
            payload["chat_template_kwargs"] = {"enable_thinking": False}
        res = {"status": "error", "answer": "", "latency_ms": 0,
               "tokens_in": None, "tokens_out": None, "http": None, "raw": "",
               "finish_reason": None, "reasoning_snippet": None}
        deadline = timeout or config.REQUEST_TIMEOUT_S
        r, err = bounded_post(
            f"{self.url}/api/v1/chat/completions",
            {**self.headers, "Content-Type": "application/json"},
            payload, deadline, tag="chat")
        res["latency_ms"] = (time.time() - t0) * 1000
        if r is None:
            res["raw"] = err
            return res
        res["http"] = r.status_code
        if r.status_code != 200:
            res["raw"] = r.text[:2000]
            return res
        data = r.json()
        choice = (data.get("choices") or [{}])[0]
        msg = choice.get("message") or {}
        content = msg.get("content")
        # Вырезаем <think>…</think>, если сервер всё же прокинул thinking
        if isinstance(content, str):
            import re as _re
            content = _re.sub(r"<think>.*?</think>", "", content,
                              flags=_re.DOTALL).strip()
        res["answer"] = content or ""
        reasoning = msg.get("reasoning_content")
        if reasoning:
            res["reasoning_snippet"] = str(reasoning)[:300]
            if not res["answer"]:
                log.warning("content пуст, есть reasoning — ответ считаем "
                            "пустым (fallback запрещён)")
        res["finish_reason"] = choice.get("finish_reason")
        usage = data.get("usage") or {}
        res["tokens_in"] = usage.get("prompt_tokens")
        res["tokens_out"] = usage.get("completion_tokens")
        res["status"] = "ok"
        res["raw"] = data
        return res
