"""Preflight-проверки перед прогоном + smoke-тест RAG.

1) GET /health OpenWebUI, /api/v1/models (auth)
2) GET /v1/models LiteLLM (+ chat smoke на LLM)
3) RAG smoke: генерируем 1-страничный PDF с кодом KX7391, загружаем,
   задаём вопрос в режиме rag_vector и проверяем, что retrieval нашёл код.
"""
import io
import tempfile
import time
from pathlib import Path

import requests

from client.litellm import chat, litellm_available
from client.openwebui import OpenWebUI

import config

SMOKE_CODE = "KX7391"


def _make_smoke_pdf(path: Path):
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import getSampleStyleSheet
    from reportlab.platypus import Paragraph, SimpleDocTemplate
    base = getSampleStyleSheet()
    doc = SimpleDocTemplate(str(path), pagesize=A4, title="smoke")
    doc.build([
        Paragraph("Служебный документ для проверки RAG", base["Title"]),
        Paragraph(f"Код доступа к системе учёта: {SMOKE_CODE}.", base["Normal"]),
    ])


def check_openwebui(ow: OpenWebUI, modes: list = None) -> bool:
    print("— OpenWebUI —")
    ok_health = ow.health()
    print(f"  /health: {'OK' if ok_health else 'FAIL'}")
    try:
        models = ow.models()
        ok_models = config.LLM in models
        print(f"  /api/v1/models: OK, моделей: {len(models)}; "
              f"LLM {config.LLM} {'найдена' if ok_models else 'НЕ найдена!'}")
    except Exception as e:
        print(f"  /api/v1/models: FAIL ({e})")
        ok_models = False
    # судья — другая модель, чем решатель (D9)
    if config.JUDGE_MODEL == config.LLM:
        print("  ⚠️ JUDGE_MODEL совпадает с LLM (self-preference) — "
              "укажите другую модель в .env")
    # фактические RAG-настройки сервера (экзогенные; харнесс только
    # фиксирует их и сверяет с запрашиваемыми режимами)
    rc = ow.retrieval_config()
    if rc:
        print(f"  RAG-конфиг сервера: CHUNK_SIZE={rc.get('CHUNK_SIZE')}, "
              f"TOP_K={rc.get('TOP_K')}, TOP_K_RERANKER={rc.get('TOP_K_RERANKER')}, "
              f"RELEVANCE_THRESHOLD={rc.get('RELEVANCE_THRESHOLD')}, "
              f"HYBRID={rc.get('ENABLE_RAG_HYBRID_SEARCH')}, "
              f"BM25_W={rc.get('HYBRID_BM25_WEIGHT')}")
        print(f"  reranker: engine={rc.get('RAG_RERANKING_ENGINE')}, "
              f"model={rc.get('RAG_RERANKING_MODEL')}")
        if rc.get("RAG_RERANKING_ENGINE") == "external" and not \
                rc.get("RAG_RERANKING_MODEL"):
            print("  ⚠️ external-реранкер без модели!")
        # консистентность режимов vs серверный hybrid-флаг.
        # 2026-11-09: режим передаётся явно в payload (hybrid=True/False);
        # rag_vector теперь не зависит от настройки, но rag_hybrid при
        # setting=off сервер СЕРЬЁЗНО деградирует в vector.
        hybrid = rc.get("ENABLE_RAG_HYBRID_SEARCH")
        for m in (modes or []):
            if m == "rag_hybrid" and hybrid is False:
                print("  ⚠️ режим rag_hybrid, но сервер "
                      "ENABLE_RAG_HYBRID_SEARCH=off — hybrid-ветка сервером "
                      "не активируется, поиск пойдёт vector!")
    else:
        print("  RAG-конфиг: не удалось получить")
    return ok_health and ok_models


def check_litellm() -> bool:
    print("— LiteLLM —")
    ok = litellm_available()
    print(f"  GET /v1/models: {'OK' if ok else 'FAIL'}")
    if not ok:
        return False
    try:
        ans = chat(config.LLM, "Ответь одним словом: хорошо", max_tokens=10)
        print(f"  LLM chat smoke: OK (ответ: {ans.strip()[:40]})")
    except Exception as e:
        print(f"  LLM chat smoke: FAIL ({e})")
        return False
    return True


def rag_smoke_test(ow: OpenWebUI) -> bool:
    """Загрузка PDF → индексация → retrieval (vector) → реконструкция текста
    → LLM-ответ с кодом. Плюс сверка embedding-модели с .env."""
    print("— RAG smoke-тест (vector) —")
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "smoke.pdf"
        _make_smoke_pdf(p)
        fid = ow.upload_file(p, name="rag_smoke.pdf")
        print(f"  upload: OK (file_id={fid[:12]}…)")
        w = ow.wait_indexed(fid, timeout_s=300, poll_s=3)
        if w["status"] != "ok":
            print(f"  индексация: FAIL ({w.get('error')})")
            ow.delete_file(fid)
            return False
        full = w.get("content", "")
        print(f"  индекс: OK за {w['wait_s']:.1f} с, текст: {len(full)} симв.")
        try:
            r = ow.retrieval_query_doc(
                collection_name=f"file-{fid}",
                query="код доступа к системе учёта")
            if r["status"] != "ok":
                print(f"  retrieval: FAIL ({r['error']})")
                return False
            # текст чанка приходит в documents; fallback — реконструкция
            # из полного текста по start_index
            chunk_size = int((ow.retrieval_config() or {}).get("CHUNK_SIZE") or 1000)
            texts, embed_model, dists = [], None, []
            for d in r["docs"]:
                m = d.get("metadata") or {}
                embed_model = m.get("embedding_config") or embed_model
                if d.get("distance") is not None:
                    dists.append(d["distance"])
                t = (d.get("text") or "").strip()
                if not t:
                    si = m.get("start_index")
                    if si is not None and full:
                        t = full[int(si):int(si) + chunk_size].strip()
                if t:
                    texts.append(t)
            found = any(SMOKE_CODE in t for t in texts)
            print(f"  retrieval: OK, {len(r['docs'])} чанков "
                  f"({r['latency_ms']:.0f} мс), "
                  f"{'код найден' if found else 'код НЕ найден'}"
                  + (f", distance={dists[0]:.3f}" if dists else ""))
            if embed_model:
                embed_ok = config.EMBEDDING_MODEL in str(embed_model)
                print(f"  embedding (фактически): {embed_model}")
                if not embed_ok:
                    print(f"  ⚠️ НЕ совпадает с .env "
                          f"(EMBEDDING_MODEL={config.EMBEDDING_MODEL})")
            else:
                print("  embedding: metadata пуст")
            if not found:
                print("  RAG pipeline НЕ работает!")
                return False
            context = config.CONTEXT_HEADER_RAG.format(
                context="\n\n".join(f"[Фрагмент {i + 1}]\n{t}"
                                    for i, t in enumerate(texts)))
            res = ow.ask(context + "\nВопрос: Каков код доступа к системе "
                                   "учёта? Ответьте только кодом.",
                         system=config.SYSTEM_PROMPT)
            ok = res["status"] == "ok" and SMOKE_CODE in (res.get("answer") or "")
            print(f"  LLM: {res['status']}, {res['latency_ms']:.0f} мс, "
                  f"tokens_in={res['tokens_in']}")
            print(f"  ответ: {(res.get('answer') or '')[:120]}")
            print(f"  RAG pipeline {'работает' if ok else 'НЕ работает!'}")
            return ok
        finally:
            ow.delete_file(fid)


def preflight(modes: list = None) -> bool:
    ow = OpenWebUI()
    ok = True
    try:
        ok = check_openwebui(ow, modes=modes) and ok
        ok = check_litellm() and ok
        ok = rag_smoke_test(ow) and ok
    except Exception:
        import traceback
        traceback.print_exc()
        ok = False
    print("=" * 50)
    print("PREFLIGHT:", "✅ PASS" if ok else "❌ FAIL")
    return ok
