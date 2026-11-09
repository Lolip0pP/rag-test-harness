"""Runner: прогон (file × question × mode) через OpenWebUI.

Правила:
  * каждый (file × question × mode) — отдельный чат-запрос (без истории);
  * файл загружается ОДИН раз на файл (общий индекс для всех режимов файла)
    и удаляется после;
  * при status!=ok — лог + ретрай (1); по медленности ответа ретраев нет;
  * на каждый запрос действует жёсткий wall-clock лимит REQUEST_TIMEOUT_S
    (по превышении — status error, error="hard_timeout: ...");
  * full_context + оценка токенов > CONTEXT_LIMIT_TOKENS -> out_of_context
    (валидный результат, не ошибка).
Результат пишется потоково в results/run_{ts}/results.jsonl.
"""
import argparse
import json
import logging
import re
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import config  # noqa: E402
from client.litellm import rerank as rerank_chunks  # noqa: E402
from client.openwebui import OpenWebUI  # noqa: E402
from client.tokenizer import estimate_tokens  # noqa: E402
from config import (CONTEXT_LIMIT_TOKENS, DOCS_DIR, INDEX_TIMEOUT_S,  # noqa: E402
                    MAX_WORKERS, MODES, QUESTIONS_DB, RESULTS_DIR, RETRY,
                    VECTOR_RERANK)

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s %(levelname)-7s %(message)s",
                    datefmt="%H:%M:%S")
log = logging.getLogger("runner")


def doc_stats(path: Path, kind: str) -> dict:
    """file_size_mb + n_pages_or_rows.

    Токены здесь НЕ оцениваются (D3): оценка по исходному файлу
    (chars/3.5) расходилась с реальным prompt_tokens. ctx_tokens считается
    в run() по извлечённому из OpenWebUI тексту (data.content) — там, где
    он равен отправляемому контексту full_context.
    """
    size_mb = path.stat().st_size / (1024 * 1024)
    n = None
    if kind == "pdf":
        import pypdf
        reader = pypdf.PdfReader(str(path))
        n = len(reader.pages)
    else:
        from openpyxl import load_workbook
        wb = load_workbook(str(path), read_only=True, data_only=False)
        n = 0
        for ws in wb.worksheets:
            n = max(n, ws.max_row or 0)
        wb.close()
    return {
        "file_size_mb": round(size_mb, 2),
        "n_pages_or_rows": n,
    }


def _snippet(s: str, limit: int = 12000) -> str:
    """Сниппет контекста для судьи: head + tail, середина опускается."""
    s = s or ""
    if len(s) <= limit:
        return s
    half = limit // 2
    return (s[:half] + "\n…[середина опущена]…\n" + s[-half:])


def load_db() -> dict:
    return json.loads(QUESTIONS_DB.read_text(encoding="utf-8"))

def _expected_in_context(q: dict, context: str) -> int:
    """3.4: есть ли эталонный ответ в извлечённом контексте (0/1).

    Диагностика «провал retrieval (context_hit=0) vs ошибка генерации»
    (фаза 5.4). Числа сравниваются по цифрам, текст — по
    нормализованной буквенно-цифровой последовательности."""
    exp = str(q.get("expected") or "")
    if not exp:
        return 0
    norm = lambda s: re.sub(r"[^\w]", "", s, flags=re.UNICODE).lower()
    if norm(exp) and norm(exp) in norm(context or ""):
        return 1
    digits = re.sub(r"\D", "", exp)
    if len(digits) >= 4 and digits in re.sub(r"\D", "", context or ""):
        return 1
    return 0


def run(files: list, modes: list, workers: int = None,
        extra_meta: dict = None, db: dict = None) -> Path:
    # db передаётся из main.py (там же применяются --rephrased); при None
    # перечитываем с диска. Фикс 2026-11-09: раннер раньше игнорировал
    # перефразы main.py, т.к. load_db() перечитывал оригиналы с диска.
    db = db if db is not None else load_db()
    missing = [f for f in files if f not in db]
    if missing:
        raise SystemExit(f"Нет файлов в {QUESTIONS_DB.name}: {missing}")
    bad_modes = [m for m in modes if m not in MODES]
    if bad_modes:
        raise SystemExit(f"Неизвестные режимы: {bad_modes}")
    workers = workers or MAX_WORKERS

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = RESULTS_DIR / f"run_{ts}"
    run_dir.mkdir(parents=True, exist_ok=True)
    jsonl = run_dir / "results.jsonl"

    ow = OpenWebUI()
    if not config.LIMITS_FILE.exists():
        log.warning("limits.json не найден — CONTEXT_LIMIT_TOKENS="
                    f"{CONTEXT_LIMIT_TOKENS} дефолтный/из env; "
                    "запустите tools/find_max_context.py (фаза 3.1)")
    try:
        sha = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=Path(__file__).resolve().parents[1],
            capture_output=True, text=True, timeout=10).stdout.strip()
        dirty = subprocess.run(
            ["git", "status", "--porcelain"],
            cwd=Path(__file__).resolve().parents[1],
            capture_output=True, text=True, timeout=10).stdout.strip() != ""
        git_meta = {"git_sha": sha, "git_dirty": dirty}
    except Exception:
        git_meta = {"git_sha": None}
    meta = {
        "run_id": run_dir.name, "ts": ts, "files": files, "modes": modes,
        "workers": workers,
        **git_meta,
        # RAG-настройки экзогенны: харнесс не передаёт их в запрос;
         # фактическая конфигурация сервера зафиксирована ниже
         "rag_settings": "exogenous (OpenWebUI UI; см. RUNS.md)",
         "vector_rerank": VECTOR_RERANK,
         "llm": config.LLM,
         "llm_temperature": config.LLM_TEMPERATURE,
         "llm_max_tokens": config.LLM_MAX_TOKENS,
         "llm_seed": config.LLM_SEED,
         "request_timeout_s": config.REQUEST_TIMEOUT_S,
         "index_timeout_s": INDEX_TIMEOUT_S,
         "context_limit_tokens": CONTEXT_LIMIT_TOKENS,
         # 2026-11-09: режим теперь явно в payload (был баг: hybrid=None
         # при серверном setting=on — rag_vector молча шёл hybrid)
         "rag_payload_hybrid": {m: MODES[m]["retrieval"] == "hybrid"
                                for m in modes if m != "full_context"},
         "owui_retrieval_config": ow.retrieval_config()}
    if extra_meta:
        meta.update(extra_meta)
    (run_dir / "run_meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    lock = threading.Lock()
    done = {"n": 0}
    total = sum(len(db[f]["questions"]) for f in files) * len(modes)

    def save(rec: dict):
        with lock:
            with open(jsonl, "a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            done["n"] += 1
            log.info(f"[{done['n']}/{total}] {rec['file_id']} "
                     f"{rec['question_id']} {rec['mode']} -> "
                     f"{rec['status']} {rec['latency_ms']:.0f} мс")

    def build_context(spec_id: str, q: dict, mode: str, fid: str,
                      stats: dict, full: str, chunk_size: int,
                      k_reranker: int) -> dict:
        """Собирает контекст по режиму. Возвращает
        {context, retrieval_ms, n_chunks, error, ...}."""
        mode_cfg = MODES[mode]
        kind = mode_cfg["retrieval"]
        if kind == "full":
            if stats["ctx_tokens"] > CONTEXT_LIMIT_TOKENS:
                return {"context": "", "retrieval_ms": 0, "n_chunks": 0,
                        "error": "out_of_context"}
            if not full:
                return {"context": "", "retrieval_ms": 0, "n_chunks": 0,
                        "error": "no full text (data.content пуст)"}
            return {"context": config.CONTEXT_HEADER_FULL.format(
                        context=full),
                    "retrieval_ms": 0, "n_chunks": 1, "error": None}
        # vector / hybrid: поиск в file-{fid}; все RAG-параметры применяет
        # сервер (экзогенные настройки), запрос — только collection + query
        res = ow.retrieval_query_doc(
            collection_name=f"file-{fid}",
            query=q["question"],
            hybrid=(kind == "hybrid"),
        )
        if res["status"] != "ok":
            return {"context": "", "retrieval_ms": res["latency_ms"],
                    "n_chunks": 0, "error": res["error"]}
        texts, dists, positions, rerank_score = [], [], [], None
        for d in res["docs"]:
            if d.get("distance") is not None:
                dists.append(d["distance"])
            m = d.get("metadata") or {}
            si = m.get("start_index")
            if si is not None:
                positions.append(int(si))
            t = (d.get("text") or "").strip()
            if not t and si is not None and full:
                si = int(si)
                t = full[si:si + chunk_size].strip()
            if t:
                texts.append(t)
        # Выравнивание контекста: серверная ветка vector игнорирует
        # k_reranker и отдаёт k чанков, а hybrid — TOP_K_RERANKER. Прогоняем
        # vector через тот же реранкер (RERANK_MODEL), чтобы в контекст шло
        # столько же чанков (значение берём из конфига сервера).
        if kind == "vector" and VECTOR_RERANK and len(texts) > k_reranker:
            try:
                ranked = rerank_chunks(q["question"], texts,
                                       top_n=k_reranker)
                if ranked:
                    texts = [texts[r["index"]] for r in ranked]
                    positions = [positions[i] for i in
                                 (r["index"] for r in ranked)]
                    rerank_score = ranked[0].get("relevance_score")
            except Exception as e:
                log.warning(f"{spec_id}/{q.get('question_id')}/vector: "
                            f"rerank сбой, fallback top-{k_reranker}: {e}")
                texts = texts[:k_reranker]
                positions = positions[:k_reranker]
        return {"context": config.CONTEXT_HEADER_RAG.format(
                    context="\n\n".join(
                        f"[Фрагмент {i + 1}]\n{t}"
                        for i, t in enumerate(texts)))
                    if texts else "(поиск не вернул фрагментов)",
                "retrieval_ms": res["latency_ms"],
                "n_chunks": len(texts), "error": None,
                "chunk_positions": positions,
                "distance": min(dists) if dists else None,
                "rerank_score": (round(rerank_score, 4)
                                  if rerank_score is not None else None)}

    def task(spec_id: str, q: dict, mode: str, fid: str, stats: dict,
             full: str, chunk_size: int, k_reranker: int,
             repeat: int = 1):
        qid = q.get("question_id") or q["fact_id"]
        rec = {
            "file_id": spec_id,
            "file_type": db[spec_id]["file_type"],
            "file_size_mb": stats["file_size_mb"],
            "n_pages_or_rows": stats["n_pages_or_rows"],
            "ctx_tokens": stats["ctx_tokens"],
            "token_method": stats["token_method"],
            "question_id": qid,
            "q_type": q["q_type"],
            "mode": mode,
            "repeat": repeat,
            "question": q["question"],
            "expected": q.get("expected"),
            "status": "error",
            "answer": "",
            "latency_ms": 0,
            "retrieval_ms": 0,
            "n_chunks": 0,
            "tokens_in": None,
            "tokens_out": None,
            "http": None,
            "finish_reason": None,
            "context_snippet": None,
        }
        ctx = build_context(spec_id, q, mode, fid, stats, full, chunk_size,
                            k_reranker)
        rec["context_snippet"] = _snippet(ctx["context"]) \
            if not ctx["error"] else None
        rec["retrieval_ms"] = round(ctx["retrieval_ms"], 1)
        rec["n_chunks"] = ctx["n_chunks"]
        rec["chunk_positions"] = ctx.get("chunk_positions")
        rec["context_hit"] = (
            _expected_in_context(q, ctx["context"])
            if q.get("expected") else None)
        rec["retrieval_distance"] = (
            round(ctx["distance"], 4)
            if ctx.get("distance") is not None else None)
        rec["rerank_score"] = (
            round(ctx["rerank_score"], 4)
            if ctx.get("rerank_score") is not None else None)
        if ctx["error"] == "out_of_context":
            rec["status"] = "out_of_context"
            log.warning(f"{spec_id}/{qid}: out_of_context "
                        f"(ctx_tokens {stats['ctx_tokens']} "
                        f"> {CONTEXT_LIMIT_TOKENS})")
            save(rec)
            return rec
        if ctx["error"]:
            log.error(f"{spec_id}/{qid}/{mode}: retrieval error: {ctx['error']}")
        question = (ctx["context"] + "\nВопрос: " + q["question"]) \
            if ctx["context"] else q["question"]
        res = None
        for attempt in range(RETRY + 1):
            res = ow.ask(question, system=config.SYSTEM_PROMPT)
            if res["status"] == "ok":
                break
            if attempt < RETRY:
                log.warning(f"ретраем {spec_id}/{qid}/{mode} "
                            f"(status={res['status']}, "
                            f"latency={res['latency_ms']:.0f} мс)")
        rec.update({
            "answer": res.get("answer", ""),
            "latency_ms": round(res["latency_ms"] + ctx["retrieval_ms"], 1),
            "tokens_in": res.get("tokens_in"),
            "prompt_tokens": res.get("tokens_in"),
            "tokens_out": res.get("tokens_out"),
            "http": res.get("http"),
            "finish_reason": res.get("finish_reason"),
            "reasoning_snippet": res.get("reasoning_snippet"),
        })
        if res["status"] != "ok":
            rec["status"] = "error"
            rec["error"] = res.get("raw")
        else:
            rec["status"] = "ok"
        save(rec)
        return rec

    owcfg = ow.retrieval_config()
    # Читаем (не передаём!) значения сервера: для реконструкции текста чанков
    # и для выравнивания vector-режима через клиентский реранк
    chunk_size = int(owcfg.get("CHUNK_SIZE") or 1000)
    k_reranker = int(owcfg.get("TOP_K_RERANKER") or 3)

    for spec_id in files:
        entry = db[spec_id]
        path = DOCS_DIR / entry["file"]
        if not path.exists():
            log.error(f"Файл не найден: {path}")
            continue
        log.info(f"=== {spec_id}: статистика документа ===")
        t0 = time.time()
        stats = doc_stats(path, entry["file_type"])
        log.info(f"  size {stats['file_size_mb']} МБ, "
                 f"страниц/строк: {stats['n_pages_or_rows']} "
                 f"({time.time() - t0:.1f} с)")

        fid = ow.upload_file(path, name=entry["file"])
        log.info(f"  file_id={fid} | ждём индексацию...")
        w = ow.wait_indexed(fid, timeout_s=INDEX_TIMEOUT_S, poll_s=3)
        if w["status"] != "ok":
            log.error(f"  индексация НЕ завершилась: {w.get('error')} "
                      f"(статус сервера: {w.get('last_status')}, "
                      f"прошло {w.get('wait_s', 0):.0f} с)")
            if w.get("last_error"):
                log.error(f"  data.error сервера: {w['last_error'][:300]}")
            log.error(f"  Файл НЕ удалён (сохранён для диагностики): "
                      f"file_id={fid}; удалите в UI или "
                      f"python tools/diag_index.py --clean")
            continue
        full_text = w.get("content", "")
        log.info(f"  индекс готов за {w['wait_s']:.1f} с, "
                 f"полный текст: {len(full_text)} симв.")
        # Токены считаем по извлечённому тексту (D3): это и есть контекст
        # full_context, который будет отправлен решателю
        stats["ctx_tokens"], stats["token_method"] = estimate_tokens(full_text)
        log.info(f"  ctx_tokens: {stats['ctx_tokens']} "
                 f"({stats['token_method']})")
        if not full_text:
            log.warning("  data.content пуст — реконструкция текста чанков "
                        "и full_context для этого файла невозможны")
        try:
            with ThreadPoolExecutor(max_workers=workers) as ex:
                futs = [ex.submit(task, spec_id, q, mode, fid, stats,
                                  full_text, chunk_size, k_reranker,
                                  rep)
                        for rep in range(1, config.REPEATS + 1)
                        for mode in modes
                        for q in entry["questions"]]
                for fut in as_completed(futs):
                    try:
                        fut.result()
                    except Exception as e:
                        log.exception(f"task failed: {e}")
        finally:
            log.info(f"  delete {fid}: {ow.delete_file(fid)}")

    log.info(f"Готово: {jsonl}")
    return run_dir


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--files", nargs="*", default=None,
                    help="id файлов (по умолчанию все из questions.db.json)")
    ap.add_argument("--modes", nargs="*", default=list(MODES.keys()))
    ap.add_argument("--workers", type=int, default=None)
    args = ap.parse_args()

    db = load_db()
    files = args.files or config.BENCH_FILES or list(db.keys())
    run(files, args.modes, args.workers)


if __name__ == "__main__":
    main()
