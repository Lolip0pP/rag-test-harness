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
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import config  # noqa: E402
from client.litellm import rerank as rerank_chunks  # noqa: E402
from client.openwebui import OpenWebUI  # noqa: E402
from config import (CONTEXT_LIMIT_TOKENS, DOCS_DIR, HYBRID_WEIGHT,  # noqa: E402
                    INDEX_DELAY_S, INDEX_TIMEOUT_S, K_RERANKER,
                    MAX_WORKERS, MODES, QUESTIONS_DB, RELEVANCE_THRESHOLD,
                    RESULTS_DIR, RETRY, TOP_K, VECTOR_RERANK, CHAR_PER_TOKEN)

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s %(levelname)-7s %(message)s",
                    datefmt="%H:%M:%S")
log = logging.getLogger("runner")


def doc_stats(path: Path, kind: str) -> dict:
    """file_size_mb + n_pages_or_rows + оценка токенов документа."""
    size_mb = path.stat().st_size / (1024 * 1024)
    n, text_len = None, 0
    if kind == "pdf":
        import pypdf
        reader = pypdf.PdfReader(str(path))
        n = len(reader.pages)
        for pg in reader.pages:
            text_len += len(pg.extract_text() or "")
    else:
        from openpyxl import load_workbook
        wb = load_workbook(str(path), read_only=True, data_only=False)
        n = 0
        for ws in wb.worksheets:
            n = max(n, ws.max_row or 0)
        # оценка объёма текста: первые 5000 строк каждого листа
        for ws in wb.worksheets:
            for i, row in enumerate(ws.iter_rows(values_only=True)):
                if i >= 5000:
                    break
                text_len += sum(len(str(c)) for c in row if c is not None)
            text_len *= max(1, (n - 5000) // 5000)
        wb.close()
    return {
        "file_size_mb": round(size_mb, 2),
        "n_pages_or_rows": n,
        "est_tokens": int(text_len / CHAR_PER_TOKEN),
    }


def load_db() -> dict:
    return json.loads(QUESTIONS_DB.read_text(encoding="utf-8"))

def run(files: list, modes: list, workers: int = None) -> Path:
    db = load_db()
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
    (run_dir / "run_meta.json").write_text(json.dumps(
        {"ts": ts, "files": files, "modes": modes, "workers": workers,
         "top_k": TOP_K, "k_reranker": K_RERANKER,
         "vector_rerank": VECTOR_RERANK,
         "relevance_threshold": RELEVANCE_THRESHOLD,
         "hybrid_weight": HYBRID_WEIGHT,
         "hybrid_bm25_weight": 1.0 - HYBRID_WEIGHT,
         "llm": config.LLM,
         "request_timeout_s": config.REQUEST_TIMEOUT_S,
         "index_timeout_s": INDEX_TIMEOUT_S,
         "context_limit_tokens": CONTEXT_LIMIT_TOKENS,
         "owui_retrieval_config": ow.retrieval_config()},
        ensure_ascii=False, indent=2), encoding="utf-8")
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
                      stats: dict, full: str, chunk_size: int) -> dict:
        """Собирает контекст по режиму. Возвращает
        {context, retrieval_ms, n_chunks, error}."""
        mode_cfg = MODES[mode]
        kind = mode_cfg["retrieval"]
        if kind == "full":
            if stats["est_tokens"] > CONTEXT_LIMIT_TOKENS:
                return {"context": "", "retrieval_ms": 0, "n_chunks": 0,
                        "error": "out_of_context"}
            if not full:
                return {"context": "", "retrieval_ms": 0, "n_chunks": 0,
                        "error": "no full text (data.content пуст)"}
            return {"context": config.CONTEXT_HEADER_FULL.format(
                        context=full),
                    "retrieval_ms": 0, "n_chunks": 1, "error": None}
        # vector / hybrid: поиск в file-{fid}, текст чанков восстанавливаем
        res = ow.retrieval_query_doc(
            collection_name=f"file-{fid}",
            query=q["question"],
            k=TOP_K, k_reranker=K_RERANKER, r=RELEVANCE_THRESHOLD,
            hybrid=(kind == "hybrid"),
            hybrid_bm25_weight=mode_cfg.get("hybrid_bm25_weight"),
        )
        if res["status"] != "ok":
            return {"context": "", "retrieval_ms": res["latency_ms"],
                    "n_chunks": 0, "error": res["error"]}
        texts, dists, rerank_score = [], [], None
        for d in res["docs"]:
            if d.get("distance") is not None:
                dists.append(d["distance"])
            t = (d.get("text") or "").strip()
            if not t:
                m = d.get("metadata") or {}
                si = m.get("start_index")
                if si is not None and full:
                    si = int(si)
                    t = full[si:si + chunk_size].strip()
            if t:
                texts.append(t)
        # Выравнивание контекста: серверная ветка vector игнорирует k_reranker
        # и отдаёт k чанков, а hybrid — K_RERANKER. Прогоняем vector через тот
        # же реранкер (RERANK_MODEL), чтобы в контекст шло K_RERANKER чанков.
        if kind == "vector" and VECTOR_RERANK and len(texts) > K_RERANKER:
            try:
                ranked = rerank_chunks(q["question"], texts, top_n=K_RERANKER)
                if ranked:
                    texts = [texts[r["index"]] for r in ranked]
                    rerank_score = ranked[0].get("relevance_score")
            except Exception as e:
                log.warning(f"{spec_id}/{q.get('question_id')}/vector: "
                            f"rerank сбой, fallback top-{K_RERANKER}: {e}")
                texts = texts[:K_RERANKER]
        return {"context": config.CONTEXT_HEADER_RAG.format(
                    context="\n\n".join(
                        f"[Фрагмент {i + 1}]\n{t}"
                        for i, t in enumerate(texts)))
                    if texts else "(поиск не вернул фрагментов)",
                "retrieval_ms": res["latency_ms"],
                "n_chunks": len(texts), "error": None,
                "distance": min(dists) if dists else None,
                "rerank_score": (round(rerank_score, 4)
                                  if rerank_score is not None else None)}

    def task(spec_id: str, q: dict, mode: str, fid: str, stats: dict,
             full: str, chunk_size: int):
        qid = q.get("question_id") or q["fact_id"]
        rec = {
            "file_id": spec_id,
            "file_type": db[spec_id]["file_type"],
            "file_size_mb": stats["file_size_mb"],
            "n_pages_or_rows": stats["n_pages_or_rows"],
            "question_id": qid,
            "q_type": q["q_type"],
            "mode": mode,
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
            "est_tokens": stats["est_tokens"],
        }
        ctx = build_context(spec_id, q, mode, fid, stats, full, chunk_size)
        rec["retrieval_ms"] = round(ctx["retrieval_ms"], 1)
        rec["n_chunks"] = ctx["n_chunks"]
        rec["retrieval_distance"] = (
            round(ctx["distance"], 4)
            if ctx.get("distance") is not None else None)
        rec["rerank_score"] = (
            round(ctx["rerank_score"], 4)
            if ctx.get("rerank_score") is not None else None)
        if ctx["error"] == "out_of_context":
            rec["status"] = "out_of_context"
            log.warning(f"{spec_id}/{qid}: out_of_context "
                        f"(est {stats['est_tokens']} > {CONTEXT_LIMIT_TOKENS})")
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
            "tokens_out": res.get("tokens_out"),
            "http": res.get("http"),
        })
        if res["status"] != "ok":
            rec["status"] = "error"
            rec["error"] = res.get("raw")
        else:
            rec["status"] = "ok"
        save(rec)
        return rec

    owcfg = ow.retrieval_config()
    chunk_size = int(owcfg.get("CHUNK_SIZE") or 1000)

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
                 f"страниц/строк: {stats['n_pages_or_rows']}, "
                 f"est_tokens: {stats['est_tokens']} ({time.time() - t0:.1f} с)")

        fid = ow.upload_file(path, name=entry["file"])
        log.info(f"  file_id={fid} | ждём индексацию...")
        w = ow.wait_indexed(fid, timeout_s=INDEX_TIMEOUT_S, poll_s=3)
        if w["status"] != "ok":
            log.error(f"  индексация НЕ завершилась: {w.get('error')} "
                      f"({w.get('wait_s', 0):.0f} с)")
            ow.delete_file(fid)
            continue
        full_text = w.get("content", "")
        log.info(f"  индекс готов за {w['wait_s']:.1f} с, "
                 f"полный текст: {len(full_text)} симв.")
        if not full_text:
            log.warning("  data.content пуст — реконструкция текста чанков "
                        "и full_context для этого файла невозможны")
        try:
            with ThreadPoolExecutor(max_workers=workers) as ex:
                futs = [ex.submit(task, spec_id, q, mode, fid, stats,
                                  full_text, chunk_size)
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
    from generation.specs import ALL_SPECS
    ap = argparse.ArgumentParser()
    ap.add_argument("--files", nargs="*", default=None,
                    help="id файлов (по умолчанию все 12)")
    ap.add_argument("--modes", nargs="*", default=list(MODES.keys()))
    ap.add_argument("--workers", type=int, default=None)
    args = ap.parse_args()

    files = args.files or [s["id"] for s in ALL_SPECS]
    run(files, args.modes, args.workers)


if __name__ == "__main__":
    main()
