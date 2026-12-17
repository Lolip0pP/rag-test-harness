#!/usr/bin/env python3
"""Единый самодостаточный HTML-отчёт: эволюция RAG-пайплайна vs Full Context.

Читает results/run_*/ (CSV, results.jsonl, run_meta.json),
ground_truth/questions.db.json, limits.json — и пишет
results/evolution_report.html (single-file, все данные — JSON внутри,
открывается локально без сервера; Tailwind/Chart.js/marked — CDN).

Запуск:  python tools/build_evolution_report.py
"""
import csv
import glob
import json
import os
import re
import statistics
from datetime import datetime

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS = os.path.join(ROOT, "results")
OUT = os.path.join(RESULTS, "evolution_report.html")

ANSWER_MAX = 420      # обрезка ответов в карточках
CHUNK_MAX = 320       # обрезка одного чанка
SNIPPET_MAX = 2800    # обрезка всего контекста


# ---------------------------------------------------------------- utils
def run_path(run):
    return os.path.join(RESULTS, run)


def run_csv(run):
    fs = [f for f in glob.glob(os.path.join(run_path(run), "run_*.csv"))
          if not f.endswith("_summary.csv")]
    assert fs, f"no csv for {run}"
    return fs[0]


def load_rows(run):
    with open(run_csv(run), encoding="utf-8") as f:
        return list(csv.DictReader(f))


def load_summary(run):
    fs = glob.glob(os.path.join(run_path(run), "*_summary.csv"))
    if not fs:
        return None
    with open(fs[0], encoding="utf-8") as f:
        return {r["mode"]: r for r in csv.DictReader(f)}


def load_meta(run):
    with open(os.path.join(run_path(run), "run_meta.json"), encoding="utf-8") as f:
        return json.load(f)


def load_jsonl(run):
    rec = {}
    p = os.path.join(run_path(run), "results.jsonl")
    if os.path.exists(p):
        with open(p, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                r = json.loads(line)
                rec[(r["file_id"], r["question_id"], r["mode"],
                     str(r.get("repeat", 1)))] = r
    return rec


def pct(xs, p):
    xs = sorted(xs)
    if not xs:
        return None
    if len(xs) == 1:
        return xs[0]
    k = (len(xs) - 1) * p / 100.0
    fl = int(k)
    return xs[fl] + (xs[fl + 1] - xs[fl]) * (k - fl)


def parse_ci(s):
    if not s:
        return None
    m = re.findall(r"[\d.]+", s)
    return [float(x) for x in m] if len(m) == 2 else None


def env_val(key):
    try:
        with open(os.path.join(ROOT, ".env"), encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line.startswith(key + "="):
                    return line.split("=", 1)[1].strip()
    except OSError:
        pass
    return None


def norm(s):
    return re.sub(r"[^0-9a-zа-яё]", "", (s or "").lower())


def expected_tokens(expected):
    return re.findall(r"[0-9]+(?:[.,][0-9]+)?|[a-zа-яё]{2,}",
                      (expected or "").lower())


def chunk_hits(expected, chunks):
    toks = expected_tokens(expected)
    if not toks:
        return [False] * len(chunks)
    return [all(t in norm(c) for t in toks) for c in chunks]


CHUNK_SPLIT = re.compile(r"\s*\[[^\]\n]*\d{1,3}\]\s*")


def split_chunks(snippet):
    if not snippet:
        return []
    parts = CHUNK_SPLIT.split(snippet)
    out = [p.strip() for p in parts[1:] if p and p.strip()]
    out = [p if len(p) <= CHUNK_MAX else p[:CHUNK_MAX] + "…" for p in out]
    return out


def trunc(s, n):
    s = s or ""
    return s if len(s) <= n else s[:n] + "…"


# ---------------------------------------------------------------- шаги
# phase: 'v1' — 30 вопросов (PDF-S1..S6), 'v2' — 64 вопроса (L02..L192)
STEPS = [
    dict(sid="A0", phase="v1", run="run_20261105_133256", mode="full_context",
         baseline=True, title="Full Context — baseline (v1)",
         tag="Весь документ в контексте · 30 вопросов",
         note="Эталон: модель видит документ целиком. Самый устойчивый "
              "full-прогон на v1 (90 строк, repeats=3, 1.000)."),
    dict(sid="A1", phase="v1", run="run_20261105_115827", mode="rag_hybrid",
         title="Naive RAG (v1)",
         tag="CHUNK=2000 · BM25=0.5 · qwen-rerank-06",
         note="Базовый конфиг сервера. BM25 case-sensitive и токсичен для "
              "русского (покрытие токенов 29%): 13 abstain + 1 wrong."),
    dict(sid="A2", phase="v1", run="run_20261105_123121", mode="rag_hybrid",
         title="Grid: CHUNK_SIZE=4000",
         tag="CHUNK_SIZE 2000→4000",
         note="Двойной чанк: меньше разрыва таблиц и фактов по границам."),
    dict(sid="A3", phase="v1", run="run_20261105_123425", mode="rag_hybrid",
         title="Grid: BM25 выключен",
         tag="HYBRID_BM25_WEIGHT 0.5→0",
         note="Выключена BM25-ветка: чистый вектор + реранкер. +10 pp — "
              "лексический поиск работает против, а не с нами."),
    dict(sid="A4", phase="v1", run="run_20261105_123755", mode="rag_hybrid",
         title="Grid: CHUNK_SIZE=10000",
         tag="CHUNK_SIZE 4000→10000",
         note="Большой чанк сохраняет таблицу и контекст фактов. "
              "**Паритет с Full Context: 1.000**."),
    dict(sid="A5", phase="v1", run="run_20261105_133256", mode="rag_hybrid",
         title="F2: валидация repeats=3",
         tag="3 повтора · 90 строк",
         note="Паритет подтверждён тремя повторами: 90/90 correct."),
    dict(sid="A6", phase="v1", run="run_20261113_111825", mode="rag_hybrid",
         title="Реранкер → ctxl-rerank-v2 @ v1",
         tag="qwen-rerank-06 → ctxl-v2 (shim:8090) · CHUNK=6000 · TOP_K_RERANKER=5",
         note="Кросс-валидация нового реранкера на старом корпусе: hybrid "
              "держит **1.000**; чистый vector — 0.500 (15 abstain): "
              "чистая vector-ветка (поиск только по смыслу) заметно слабее hybrid."),
    dict(sid="B0", phase="v2", run="run_20261113_103612", mode="full_context",
         baseline=True, title="Full Context — baseline (v2)",
         tag="Весь документ · 8 файлов · 64 вопроса · 2k–192k токенов",
         note="Эталон на жёстком корпусе: длина от 2k до 192k токенов "
              "(L192 ≈ 165k prompt-токенов). 1.000."),
    dict(sid="B1", phase="v2", run="run_20261109_132438", mode="rag_hybrid",
         title="Naive RAG на v2 (qwen-06)",
         tag="CHUNK=10000 · TOP_K_RERANKER=6 · qwen-rerank-06",
         bug=True,
         note="**Retrieval-cliff при ≥64k**: 19 abstain (все из документов "
              "64k+). Hub-chunk коллапс: одни и те же 3–4 «общих» чанка "
              "вытесняют фактовые. N-вопросы — 16/16, галлюцинаций нет. "
              "Внимание: `rag_vector` в этом прогоне реально шёл "
              "hybrid-веткой (баг payload, зафиксирован audit_note)."),
    dict(sid="B2", phase="v2", run="run_20261109_145602", mode="rag_hybrid",
         title="Фикс payload + CHUNK=6000 + TOP_K_RERANKER=10",
         tag="hybrid в payload · CHUNK 10000→6000 · TOP_K_RERANKER 6→10",
         note="Явный `hybrid` в payload + preflight + регресс-тест. "
              "Починено 11 вопросов (96k–192k). Первый честный "
              "vector↔hybrid на v2: 0.797 vs 0.8125."),
    dict(sid="B3", phase="v2", run="run_20261113_095838", mode="rag_hybrid",
         title="Реранкер → ctxl-rerank-v2",
         tag="qwen-rerank-06 → ctxl-rerank-v2 (rerank-shim:8090)",
         note="Тот же конфиг, что и B2 — **чистый вклад реранкера: +19 pp**. "
              "Починено 12 вопросов (32k–128k). **Паритет 1.000**."),
    dict(sid="B4", phase="v2", run="run_20261113_103612", mode="rag_hybrid",
         final=True, title="Final: TOP_K_RERANKER=5",
         tag="TOP_K_RERANKER 10→5",
         note="Паритет держится и на 5 чанках: контекст **−44%** "
              "(12.1k → 6.7k токенов), p50 5.7s → 4.1s. Точность "
              "реранкера позволяет короткий топ."),
]

RERANKER_RUNS = [
    ("run_20261105_123755", "G4v (v1)", "qwen-rerank-06", "v1"),
    ("run_20261109_132438", "B1 (v2)", "qwen-rerank-06", "v2"),
    ("run_20261109_135403", "R5v2 (vector, setting=off)", "qwen-rerank-06", "v2"),
    ("run_20261109_145602", "B2 (v2)", "qwen-rerank-06", "v2"),
    ("run_20261113_095838", "B3 (v2)", "ctxl-rerank-v2", "v2"),
    ("run_20261113_103224", "topk=5, 2 файла", "ctxl-rerank-v2", "v2"),
    ("run_20261113_103612", "B4 final (v2)", "ctxl-rerank-v2", "v2"),
    ("run_20261113_111825", "A6 (v1)", "ctxl-rerank-v2", "v1"),
]


# ---------------------------------------------------------------- метрики
def step_metrics(step):
    run, mode = step["run"], step["mode"]
    rows = [r for r in load_rows(run) if r["mode"] == mode]
    n = len(rows)
    correct = sum(1 for r in rows if r["outcome"] == "correct")
    ab = sum(1 for r in rows if r["outcome"] == "abstain")
    wr = sum(1 for r in rows if r["outcome"] == "wrong")
    er = sum(1 for r in rows if r["outcome"] in
             ("error", "timeout", "out_of_context"))
    lats = [float(r["latency_ms"]) for r in rows if r["latency_ms"]]
    tins = [int(r["tokens_in"]) for r in rows if r["tokens_in"]]
    retr = [r2["retrieval_ms"] for r2 in load_jsonl(run).values()
            if r2["mode"] == mode and r2.get("retrieval_ms")]
    retr = [float(x) for x in retr]
    ci = None
    summ = load_summary(run)
    if summ and mode in summ:
        ci = parse_ci(summ[mode].get("accuracy_all_ci95", ""))
    return dict(
        n=n, correct=correct, acc=(correct / n if n else 0.0),
        abstain=ab, wrong=wr, err=er, ci=ci,
        lat_p50=(pct(lats, 50) or 0), lat_p95=(pct(lats, 95) or 0),
        tokens_mean=(statistics.mean(tins) if tins else 0),
        tokens_max=(max(tins) if tins else 0),
        retr_mean=(statistics.mean(retr) if retr else 0),
    )


def build_step_payloads():
    out, prev_acc = {}, {}
    for s in STEPS:
        m = step_metrics(s)
        ph = s["phase"]
        prev = prev_acc.get(ph)
        delta = None if prev is None else m["acc"] - prev
        # все режимы прогона — для таблицы latency/tokens
        mm = {}
        for mode in ("full_context", "rag_vector", "rag_hybrid"):
            mrows = [r for r in load_rows(s["run"]) if r["mode"] == mode]
            if not mrows:
                continue
            ml = [float(r["latency_ms"]) for r in mrows if r["latency_ms"]]
            mt = [int(r["tokens_in"]) for r in mrows if r["tokens_in"]]
            jl = load_jsonl(s["run"])
            mr = [float(r2["retrieval_ms"]) for r2 in jl.values()
                  if r2["mode"] == mode and r2.get("retrieval_ms")]
            mm[mode] = dict(
                n=len(mrows),
                acc=sum(1 for r in mrows if r["outcome"] == "correct") / len(mrows),
                p50=round(pct(ml, 50)), p95=round(pct(ml, 95)),
                tokens=round(statistics.mean(mt)),
                retr=round(statistics.mean(mr)) if mr else None)
        # вторичный режим vector, если в прогоне был
        sec = None
        if not s.get("baseline"):
            vrows = [r for r in load_rows(s["run"]) if r["mode"] == "rag_vector"]
            if vrows:
                vn = len(vrows)
                sec = dict(acc=sum(1 for r in vrows
                                   if r["outcome"] == "correct") / vn,
                           n=vn)
        meta = load_meta(s["run"])
        cfg = (meta.get("owui_retrieval_config") or {})
        out[s["sid"]] = dict(
            title=s["title"], tag=s["tag"], note=s["note"],
            baseline=bool(s.get("baseline")), final=bool(s.get("final")),
            bug=bool(s.get("bug")), phase=ph, run=s["run"],
            mode=s["mode"], **m, delta=delta, vector=sec, modes=mm,
            rerank=cfg.get("RAG_RERANKING_MODEL"),
            chunk=cfg.get("CHUNK_SIZE"), bm25=cfg.get("HYBRID_BM25_WEIGHT"),
            topk_rerank=cfg.get("TOP_K_RERANKER"),
            git=meta.get("git_sha"),
            audit_note=meta.get("audit_note"),
        )
        prev_acc[ph] = m["acc"]
    return out


def build_questions(db):
    """Question-level данные для explorer: по каждому вопросу — исход на
    каждом шаге фазы (incl. baseline), ответ, judge-причина, чанки."""
    out = []
    for phase in ("v1", "v2"):
        steps = [s for s in STEPS if s["phase"] == phase]
        base = next(s for s in steps if s.get("baseline"))
        full_rows = {r["question_id"]: r for r in load_rows(base["run"])
                     if r["mode"] == "full_context" and r["repeat"] == "1"}
        rag = {}
        for s in steps:
            if s.get("baseline"):
                continue
            rows = {r["question_id"]: r for r in load_rows(s["run"])
                    if r["repeat"] == "1"}
            vrows = {r["question_id"]: r for r in load_rows(s["run"])
                     if r["mode"] == "rag_vector" and r["repeat"] == "1"}
            rag[s["sid"]] = dict(rows=rows, vrows=vrows,
                                 jsonl=load_jsonl(s["run"]))
        qids = sorted(set(full_rows) |
                      {q for d in rag.values() for q in d["rows"]})
        for qid in qids:
            frow = full_rows.get(qid)
            frow = frow or next(iter(rag.values()))["rows"].get(qid)
            if not frow:
                continue
            file_id = frow["file_id"]
            fdb = db.get(file_id, {})
            qinfo = next((q for q in fdb.get("questions", [])
                          if q.get("question_id") == qid), {})
            entry = dict(
                qid=qid, file=file_id, phase=phase,
                qtype=frow["q_type"],
                question=(qinfo.get("question")
                          or frow.get("question") or "")[:300],
                expected=frow["expected"][:200],
                rephrased=(qinfo.get("rephrased") or "")[:300],
                overlap=qinfo.get("rephrase_overlap"),
                target_k=(fdb.get("target_tokens") or 0) / 1000.0,
                steps={},
            )
            if frow.get("mode") == "full_context" or frow is full_rows.get(qid):
                fr = full_rows.get(qid)
                if fr:
                    entry["steps"]["__full__"] = dict(
                        outcome=fr["outcome"], answer=trunc(fr["answer"],
                                                             ANSWER_MAX),
                        verdict=fr.get("judge_verdict"),
                        reason=trunc(fr.get("judge_reason"), 220),
                        lat=round(float(fr["latency_ms"]), 1),
                        tin=int(fr["tokens_in"] or 0))
            for sid, d in rag.items():
                r = d["rows"].get(qid)
                if not r:
                    continue
                rec = None
                for (fid, q, mode, rep), val in d["jsonl"].items():
                    if q == qid and mode == "rag_hybrid" and rep == "1":
                        rec = val
                        break
                chunks, hits = [], []
                if rec is not None:
                    chunks = split_chunks(trunc(rec.get("context_snippet")
                                                or "", SNIPPET_MAX))
                    if entry["qtype"] != "N":
                        hits = chunk_hits(entry["expected"], chunks)
                vr = d["vrows"].get(qid)
                entry["steps"][sid] = dict(
                    outcome=r["outcome"],
                    answer=trunc(r["answer"], ANSWER_MAX),
                    verdict=r.get("judge_verdict"),
                    reason=trunc(r.get("judge_reason"), 220),
                    lat=round(float(r["latency_ms"]), 1)
                    if r["latency_ms"] else None,
                    tin=int(r["tokens_in"] or 0),
                    ctx_hit=None if rec is None
                    else int(rec.get("context_hit") or 0),
                    n_chunks=None if rec is None else rec.get("n_chunks"),
                    retr=round(rec["retrieval_ms"], 1)
                    if rec is not None and rec.get("retrieval_ms") else None,
                    chunks=chunks, hits=hits,
                    vector_outcome=vr["outcome"] if vr else None,
                )
            out.append(entry)
    return out


def build_by_length(steps_payload):
    files = ["PDF-V2-L02", "PDF-V2-L08", "PDF-V2-L16", "PDF-V2-L32",
             "PDF-V2-L64", "PDF-V2-L96", "PDF-V2-L128", "PDF-V2-L192"]
    data = {}
    for sid in ("B1", "B2", "B3", "B4"):
        run = next(s["run"] for s in STEPS if s["sid"] == sid)
        rows = [r for r in load_rows(run)
                if r["mode"] == "rag_hybrid" and r["repeat"] == "1"]
        per = {}
        for f in files:
            fr = [r for r in rows if r["file_id"] == f]
            per[f.split("-")[-1]] = (sum(1 for r in fr
                                         if r["outcome"] == "correct")
                                     / len(fr)) if fr else None
        data[sid] = per
    return files, data


def build_hero():
    run = "run_20261113_103612"
    rows = load_rows(run)
    def agg(mode):
        rs = [r for r in rows if r["mode"] == mode and r["repeat"] == "1"]
        lats = [float(r["latency_ms"]) for r in rs if r["latency_ms"]]
        tins = [int(r["tokens_in"]) for r in rs if r["tokens_in"]]
        return dict(
            n=len(rs),
            acc=sum(1 for r in rs if r["outcome"] == "correct") / len(rs),
            lat_p50=round(pct(lats, 50) / 1000, 2),
            lat_p90=round(pct(lats, 90) / 1000, 2),
            lat_p95=round(pct(lats, 95) / 1000, 2),
            lat_max=round(max(lats) / 1000, 2),
            lat_mean=round(statistics.mean(lats) / 1000, 2),
            tokens_mean=round(statistics.mean(tins)),
            tokens_max=max(tins))
    # p50 по длине документа (L02..L192) — полный рост vs плоскость RAG
    bylen = {}
    for r in rows:
        if r["repeat"] != "1" or r["mode"] not in ("full_context", "rag_hybrid"):
            continue
        m = re.match(r"PDF-V2-(L\d+)", r["file_id"])
        if not m or not r["latency_ms"]:
            continue
        bylen.setdefault(m.group(1), {})[r["mode"]] = \
            bylen.get(m.group(1), {}).get(r["mode"], []) + [float(r["latency_ms"])]
    for L, d in bylen.items():
        d["full_p50"] = round(pct(d["full_context"], 50) / 1000, 1)
        d["rag_p50"] = round(pct(d["rag_hybrid"], 50) / 1000, 1)
    by_len = [dict(L=L, full=bylen[L]["full_p50"], rag=bylen[L]["rag_p50"])
              for L in sorted(bylen, key=lambda x: int(x[2:]))]
    return dict(full=agg("full_context"), rag=agg("rag_hybrid"),
                run=run, by_len=by_len)


def build_rerank_table():
    out = []
    for run, label, model, corpus in RERANKER_RUNS:
        summ = load_summary(run) or {}
        def acc(mode):
            r = summ.get(mode)
            return float(r["accuracy_all"]) if r and r["accuracy_all"] \
                else None
        meta = load_meta(run)
        cfg = (meta.get("owui_retrieval_config") or {})
        out.append(dict(
            run=run, label=label, model=model, corpus=corpus,
            chunk=cfg.get("CHUNK_SIZE"), bm25=cfg.get("HYBRID_BM25_WEIGHT"),
            topk=cfg.get("TOP_K_RERANKER"),
            vector=acc("rag_vector"), hybrid=acc("rag_hybrid"),
            full=acc("full_context"),
            url=(cfg.get("RAG_EXTERNAL_RERANKER_URL") or "")))
    return out


def build_dataset():
    db = json.load(open(os.path.join(ROOT, "ground_truth",
                                     "questions.db.json"), encoding="utf-8"))
    def corpus(files):
        qt, nq = {}, 0
        rows = []
        for f in files:
            fd = db.get(f, {})
            qs = fd.get("questions", [])
            for q in qs:
                qt[q["q_type"]] = qt.get(q["q_type"], 0) + 1
                nq += 1
            ov = [q.get("rephrase_overlap") for q in qs
                  if q.get("rephrase_overlap") is not None]
            rows.append(dict(
                file=f,
                target_k=(fd.get("target_tokens") or 0) / 1000.0,
                nq=len(qs),
                overlap=(round(statistics.mean(ov), 2) if ov else None)))
        return nq, qt, rows
    v2_files = [k for k in db if "V2" in k]
    v1_files = [k for k in db if "V2" not in k]
    n2, qt2, rows2 = corpus(v2_files)
    n1, qt1, _ = corpus(v1_files)
    tin = {}
    for r in load_rows("run_20261113_103612"):
        if r["mode"] == "full_context":
            tin[r["file_id"]] = max(tin.get(r["file_id"], 0),
                                    int(r["tokens_in"] or 0))
    for row in rows2:
        row["prompt_max"] = tin.get(row["file"])
    return dict(v2=dict(n=n2, qtypes=qt2, files=rows2),
                v1=dict(n=n1, qtypes=qt1, files=v1_files, pages=157))


def build_incidents():
    return [
        dict(title="Баг payload `hybrid` (найт/фикс 09.11)",
             runs="164924 · 170021 · 124723 · 131941 · 132438 · 133656",
             text="`/api/v1/retrieval/query/doc` принимает поле `hybrid`, но "
                  "харнесс его не слал: при серверном "
                  "ENABLE_RAG_HYBRID_SEARCH=on «rag_vector» молча шёл "
                  "hybrid-веткой. Все vector-цифры этих прогонов — "
                  "hybrid-пайплайн. Фикс: явный `hybrid` в payload + "
                  "preflight-проверка + регресс `tests/test_hybrid_payload.py`; "
                  "audit_note в run_meta затронутых прогонов. До фикса "
                  "сравнения vector↔hybrid на v2 недействительны."),
        dict(title="A/A-повторы из-за бага `--rephrased`",
             runs="170021 · 124723",
             text="Флаг `--rephrased` в первых попытках не менял вопрос: "
                  "прогоны оказались A/A-повторами R2v2. Помечены в RUNS.md, "
                  "в отчёт не входят."),
        dict(title="Прерванный прогон (нет результатов)",
             runs="152134",
             text="Остался только run_meta.json — прогон не завершился, "
                  "в анализ не входит."),
        dict(title="Проб-прогон TEST-F",
             runs="130410",
             text="Одиночный full_context-прогон на тестовом файле "
                  "(проверка граничного контекста); в анализ не входит."),
        dict(title="Фича, а не баг: перефразы ≈ 0",
             runs="133656 (R4v2)",
             text="Перефразированные вопросы (rephrased_verified=ok) дали "
                  "Δ ≈ 0 к R3v2 (±0.015) — лексическая привязка на векторном "
                  "пайплайне почти не bottleneck. Оставлено как валидация "
                  "устойчивости к формулировке."),
    ]


def build_all():
    db = json.load(open(os.path.join(ROOT, "ground_truth",
                                     "questions.db.json"), encoding="utf-8"))
    limits = json.load(open(os.path.join(ROOT, "limits.json"),
                            encoding="utf-8"))
    steps_payload = build_step_payloads()
    meta_b4 = load_meta("run_20261113_103612")
    files_by_len, by_len = build_by_length(steps_payload)
    return dict(
        generated_at=datetime.now().strftime("%Y-%m-%d %H:%M"),
        meta=dict(
            llm=meta_b4.get("llm"),
            judge_model=env_val("JUDGE_MODEL"),
            solver_temperature=meta_b4.get("llm_temperature"),
            solver_max_tokens=meta_b4.get("llm_max_tokens"),
            solver_seed=meta_b4.get("llm_seed"),
            rerank_final=(meta_b4.get("owui_retrieval_config") or {})
            .get("RAG_RERANKING_MODEL"),
            rerank_prev="Nestle/qwen-rerank-06",
            context_limit_tokens=limits.get("t_limit_tokens"),
            git=meta_b4.get("git_sha"),
        ),
        hero=build_hero(),
        steps=[dict(sid=s["sid"], **steps_payload[s["sid"]]) for s in STEPS],
        questions=build_questions(db),
        by_length=dict(files=[f.split("-")[-1] for f in files_by_len],
                       data=by_len),
        rerank=build_rerank_table(),
        dataset=build_dataset(),
        incidents=build_incidents(),
    )


TPL_A = r"""<!doctype html>
<html lang="ru">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>RAG Evolution Report — Full Context vs RAG</title>
<script src="https://cdn.tailwindcss.com"></script>
<script>
tailwind.config = { theme: { extend: { fontFamily: {
  sans: ['Inter','system-ui','sans-serif'],
  mono: ['"JetBrains Mono"','ui-monospace','monospace'] } } } };
</script>
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=JetBrains+Mono:wght@400;500;600&display=swap" rel="stylesheet">
<script src="https://cdn.jsdelivr.net/npm/chart.js@4.4.3/dist/chart.umd.min.js"></script>
<script src="https://cdn.jsdelivr.net/npm/marked@12.0.2/marked.min.js"></script>
<style>
  html{scroll-behavior:smooth}
  .tl-card{transition:all .15s}
  .tl-card:hover{transform:translateX(2px);box-shadow:0 4px 14px rgba(15,23,42,.08)}
  .tl-card.active{border-color:#6366f1 !important;box-shadow:0 0 0 3px rgba(99,102,241,.15)}
  .chip{display:inline-flex;align-items:center;gap:4px;border:1px solid #e2e8f0;border-radius:9999px;padding:1px 8px;font-size:11px;font-family:'JetBrains Mono',monospace;background:#f8fafc;color:#475569;white-space:nowrap}
  .qtype{font-size:10px;font-weight:700;border-radius:4px;padding:1px 6px;font-family:'JetBrains Mono',monospace}
  details>summary{cursor:pointer;list-style:none}
  details>summary::-webkit-details-marker{display:none}
  .chunk-hit{border-color:#34d399 !important;background:#ecfdf5}
  .tbl th{text-align:left;font-size:11px;text-transform:uppercase;letter-spacing:.05em;color:#64748b;padding:6px 10px;border-bottom:1px solid #e2e8f0}
  .tbl td{padding:6px 10px;border-bottom:1px solid #f1f5f9;font-size:13px}
  .badge{display:inline-flex;align-items:center;gap:5px;border-radius:9999px;padding:3px 12px;font-size:12px;font-weight:600}
</style>
</head>
<body class="bg-[#F8FAFC] text-slate-800 font-sans antialiased">
<div class="max-w-6xl mx-auto px-5 py-8 space-y-10">

<header class="flex flex-wrap items-end justify-between gap-4">
  <div>
    <div class="text-[11px] font-mono tracking-widest text-slate-400 mb-1">R&amp;D REPORT · rag-test-harness · __GENERATED_AT__</div>
    <h1 class="text-3xl font-extrabold tracking-tight text-slate-900">Эволюция RAG-пайплайна <span class="text-slate-300">vs</span> Full Context</h1>
    <p class="text-sm text-slate-500 mt-1">OpenWebUI 0.11.4 · решатель <span id="m-llm" class="font-mono"></span> · судья <span id="m-judge" class="font-mono"></span> (другая модель) · корпус v2: 8 PDF, 2k–192k токенов, 64 вопроса</p>
  </div>
  <div class="flex gap-2 flex-wrap">
    <span class="chip">git <b id="m-git"></b></span>
    <span class="chip">reranker финал: <b id="m-rerank"></b></span>
    <span class="chip">T<sub>limit</sub> = <b id="m-ctx"></b> tok</span>
  </div>
</header>

<!-- ============ 1. HERO ============ -->
<section id="hero" class="bg-white rounded-2xl border border-slate-200 p-6">
  <div class="text-[11px] font-mono tracking-widest text-slate-400 mb-4">1 · EXECUTIVE SUMMARY — Full Context (baseline) vs финальный RAG (run <span id="hero-run"></span>)</div>
  <div class="grid md:grid-cols-[1fr_auto_1fr] gap-4 items-center">
    <div class="rounded-xl border border-slate-200 bg-slate-50 p-5">
      <div class="text-xs font-semibold text-slate-500 mb-2">FULL CONTEXT — эталон</div>
      <div class="flex items-end gap-6 flex-wrap">
        <div><div class="text-4xl font-extrabold text-slate-900" id="h-f-acc">—</div><div class="text-[11px] text-slate-500">accuracy_all</div></div>
        <div><div class="text-4xl font-extrabold text-slate-900" id="h-f-lat">—</div><div class="font-mono text-[11px] text-slate-500" id="h-f-lats">—</div></div>
        <div><div class="text-4xl font-extrabold text-slate-900" id="h-f-tok">—</div><div class="text-[11px] text-slate-500">prompt токенов (ср.)</div></div>
      </div>
    </div>
    <div class="text-center text-slate-300 text-3xl hidden md:block">→</div>
    <div class="rounded-xl border-2 border-emerald-300 bg-emerald-50/50 p-5">
      <div class="text-xs font-semibold text-emerald-700 mb-2">FINAL RAG — hybrid · <span id="h-r-rerank"></span> · TOP_K_RERANKER=5</div>
      <div class="flex items-end gap-6 flex-wrap">
        <div><div class="text-4xl font-extrabold text-emerald-600" id="h-r-acc">—</div><div class="text-[11px] text-slate-500">accuracy_all</div></div>
        <div><div class="text-4xl font-extrabold text-slate-900" id="h-r-lat">—</div><div class="font-mono text-[11px] text-slate-600" id="h-r-lats">—</div></div>
        <div><div class="text-4xl font-extrabold text-emerald-600" id="h-r-tok">—</div><div class="text-[11px] text-slate-500">prompt токенов (ср.)</div></div>
      </div>
    </div>
  </div>
  <div class="mt-5">
    <div class="text-[11px] font-mono tracking-widest text-slate-400 mb-2">LATENCY ПО ДЛИНЕ ДОКУМЕНТА — p50, s (n=8 вопросов на длину)</div>
    <div class="overflow-x-auto rounded-xl border border-slate-200">
      <table class="tbl w-full"><thead><tr><th>Длина</th><th>2k</th><th>8k</th><th>16k</th><th>32k</th><th>64k</th><th>96k</th><th>128k</th><th>192k</th></tr></thead>
      <tbody id="lat-by-len"></tbody></table>
    </div>
    <p class="text-[11px] text-slate-400 mt-1.5">Full Context: верхняя строка — p50 растёт линейно с длиной (промпт = весь документ). RAG: нижняя — плоская (контекст = TOP_K × CHUNK, не зависит от длины). Заштрихованные ячейки — где Full уже медленнее. Среда: 9.5s vs 6.0s, CI₉₅ (6.6–12.9) vs (4.4–8.0) пересекаются при n=64 — среднее тоже не значимо; p95 (33.2s vs 28.2s) тоже различаются, но хвосты из разных документов (L192 у Full — до 62.6s, L128 у RAG — спайк 34.1s) — без разбивки по длине p95/p90 сравнивать некорректно.</p>
  </div>
  <div class="flex gap-2 flex-wrap mt-5" id="hero-badges"></div>
  <ul class="mt-5 grid md:grid-cols-2 gap-3 text-[13px] text-slate-600 list-none">
    <li class="rounded-lg border border-slate-200 p-3"><b class="text-slate-800">Паритет по качеству достигнут</b>: 64/64 correct на жёстком корпусе (до 192k токенов) — как и у Full Context. 0 errors, 0 wrong, 0 abstain в финале.</li>
    <li class="rounded-lg border border-slate-200 p-3"><b class="text-slate-800">−88.5% prompt-токенов</b>: 58.2k → 6.7k (×8.7). Цены моделей не измерялись — экономия показана в токенах (при любой цене prompt-токена выигрыш тот же).</li>
    <li class="rounded-lg border border-slate-200 p-3"><b class="text-slate-800">Latency — честный разбор по слоям</b>: <b>p50 статистически неотличим</b> (3.7s vs 4.1s; среднее 9.5s vs 6.0s, CI₉₅ пересекаются, n=64) — на коротких документах RAG даже медленнее (overhead retrieval + rerank). Разница — <b>в хвосте: p90 27.5s → 6.9s (4.0×)</b>, max 62.6s → 35.5s (1.8×). Причина: Full Context растёт линейно с длиной документа, RAG плоский — см. таблицу выше.</li>
    <li class="rounded-lg border border-slate-200 p-3"><b class="text-slate-800">Два решающих фактора эволюции</b>: большой чанк (10k→6k) + качественный реранкер. Чистая смена реранкера qwen-rerank-06 → ctxl-rerank-v2 при одинаковом конфиге = <b>+19 pp</b> (81.25% → 100%).</li>
  </ul>
</section>

<!-- ============ 1b. GLOSSARY ============ -->
<section id="glossary" class="bg-white rounded-2xl border border-slate-200 p-6">
  <div class="text-[11px] font-mono tracking-widest text-slate-400 mb-1">1b · ОБОЗНАЧЕНИЯ — глоссарий для первого чтения</div>
  <p class="text-sm text-slate-500 mb-4">Минимум терминов, без которых отчёт непонятен. Всё остальное — стандартные ML/RAG-термины.</p>
  <div class="grid md:grid-cols-2 gap-x-8 gap-y-1.5 text-[13px] text-slate-600">
    <div><b class="text-slate-800">Full Context</b> — всей LLM отдаётся ЦЕЛИКОМ документ (эталон, с чем сравниваем).</div>
    <div><b class="text-slate-800">RAG</b> — из документа извлекаются фрагменты (чанки) и LLM видет только их.</div>
    <div><b class="text-slate-800">Чанк, CHUNK</b> — кусок документа в токенах; CHUNK — максимальный размер куска.</div>
    <div><b class="text-slate-800">Retrieval (поиск)</b> — подбор кандидатов-чанков под вопрос, до вызова LLM.</div>
    <div><b class="text-slate-800">hybrid / vector</b> — hybrid: семантический поиск (по смыслу) + лексический (по словам, BM25) + реранкер; vector: только по смыслу.</div>
    <div><b class="text-slate-800">Реранкер</b> — доп. модель, переупорядочивает кандидатов; <b class="text-slate-800">TOP_K_RERANKER</b> — сколько лучших чанков дойдёт до LLM.</div>
    <div><b class="text-slate-800">BM25 (вес)</b> — доля лексического поиска; вес 0 = выключен.</div>
    <div><b class="text-slate-800">L02…L192</b> — «лестница длин»: 8 файлов, число = целевая длина в k токенов (L192 ≈ 192k токенов).</div>
    <div><b class="text-slate-800">G / L / M / N</b> — категории вопросов: <b>G</b> — глобальный факт (подразделение/год); <b>L</b> — точечный «факт-игла» в тексте; <b>M</b> — multi-hop: ответ нужно вычислить из 2 фактов в разных местах (сумма/разность); <b>N</b> — тема гарантированно отсутствует, правильный ответ — отказ.</div>
    <div><b class="text-slate-800">Дистрактор</b> — похожий, но чужой факт рядом с верным (напр., значение за 2023 г. в том же абзаце, что и за 2024 г.).</div>
    <div><b class="text-slate-800">Перефраз / overlap</b> — сгенерированная моделью парафраз-версия вопроса; overlap — лексическое пересечение с оригиналом.</div>
    <div><b class="text-slate-800">abstain / out_of_context</b> — отказ модели / ошибка «промпт не влезает в контекстное окно».</div>
    <div><b class="text-slate-800">T<sub>limit</sub></b> — максимум контекста модели (295 875 токенов).</div>
    <div><b class="text-slate-800">accuracy_all</b> — доля correct по ВСЕМ запросам (ошибки и таймауты тоже считаются провалом).</div>
    <div><b class="text-slate-800">p50 / p95</b> — медиана / 95-й перцентиль времени ответа (ср. время / худшие 5%).</div>
    <div><b class="text-slate-800">Cliff</b> — обрыв: точка по длине, после которой точность резко падает.</div>
    <div><b class="text-slate-800">context_hit</b> — был ли верный ответ в извлечённом контексте: разделяет «не нашёл» (retrieval) от «не догадался» (генерация).</div>
  </div>
</section>

<!-- ============ 2. TIMELINE ============ -->
<section id="timeline" class="bg-white rounded-2xl border border-slate-200 p-6">
  <div class="text-[11px] font-mono tracking-widest text-slate-400 mb-1">2 · PIPELINE EVOLUTION — таймлайн итераций</div>
  <p class="text-sm text-slate-500 mb-5">Клик по карточке фильтрует детальный разбор вопросов внизу (Regression &amp; Fix Explorer). Δ — прирост accuracy к предыдущему шагу фазы.</p>
  <div class="mb-2 text-xs font-bold text-slate-700 uppercase tracking-wide">Фаза 1 · v1-корпус (30 вопросов) — наработка конфига</div>
  <div id="phase-v1" class="space-y-3 mb-7"></div>
  <div class="mb-2 text-xs font-bold text-slate-700 uppercase tracking-wide">Фаза 2 · v2-корпус (64 вопроса, 2k–192k) — удержание паритета на жёстком корпусе</div>
  <div id="phase-v2" class="space-y-3"></div>
</section>

<!-- ============ 3. EVOLUTION CHARTS ============ -->
<section class="grid md:grid-cols-2 gap-5">
  <div class="bg-white rounded-2xl border border-slate-200 p-5">
    <div class="text-[11px] font-mono tracking-widest text-slate-400 mb-1">3 · EVOLUTION CHART</div>
    <div class="text-sm font-semibold text-slate-700 mb-3">Accuracy по шагам (bar) + prompt-токены RAG (линия, 2-я ось)</div>
    <div class="relative" style="height:240px"><canvas id="chartEvolution"></canvas></div>
  </div>
  <div class="bg-white rounded-2xl border border-slate-200 p-5">
    <div class="text-[11px] font-mono tracking-widest text-slate-400 mb-1">3 · RETRIEVAL CLIFF</div>
    <div class="text-sm font-semibold text-slate-700 mb-3">Где точность «обрушивается» с ростом длины (v2, hybrid, B1→B4)</div>
    <div class="relative" style="height:240px"><canvas id="chartLength"></canvas></div>
    <p class="text-[11px] text-slate-400 mt-2">Cliff ≥64k (B1) закрыт к B3/B4: на всех длинах 8/8. N-вопросы (ожидается отказ) корректны на всех шагах.</p>
  </div>
</section>

<!-- ============ 4. RERANKER ============ -->
<section id="reranker" class="bg-white rounded-2xl border border-slate-200 p-6">
  <div class="text-[11px] font-mono tracking-widest text-slate-400 mb-1">4 · RERANKER QUALITY — сравнение реранкеров</div>
  <p class="text-sm text-slate-500 mb-4">Все прогоны: OpenWebUI external reranker. qwen-rerank-06 (0.6B) через LiteLLM; ctxl-rerank-v2 — через локальный shim <span class="font-mono text-xs">rerank-shim:8090/rerank</span>.</p>
  <div class="overflow-x-auto rounded-xl border border-slate-200">
    <table class="tbl w-full"><thead><tr>
      <th>Прогон</th><th>Реранкер</th><th>Корпус</th><th>CHUNK</th><th>BM25</th><th>TOP_K_RERANKER</th>
      <th>rag_vector</th><th>rag_hybrid</th><th>full_ctx</th>
    </tr></thead><tbody id="rerank-tbody"></tbody></table>
  </div>
  <p class="text-[11px] text-slate-400 mt-2">† «vector» в B1 — на деле hybrid-ветка (баг payload, до фикса). R5v2 — единственный настоящий vector-прогон до фикса (setting=off).</p>
  <div class="grid md:grid-cols-2 gap-5 mt-5">
    <div><div class="text-sm font-semibold text-slate-700 mb-2">A/B по прогонам (0..1)</div><div class="relative" style="height:220px"><canvas id="chartRerank"></canvas></div></div>
    <div class="space-y-3 text-[13px] text-slate-600">
      <div class="rounded-lg border border-indigo-200 bg-indigo-50/50 p-3"><b class="text-indigo-800">Чистый вклад реранкера = +19 pp.</b> B2 (qwen-06) и B3 (ctxl-v2) — один и тот же конфиг (CHUNK=6000, TOP_K_RERANKER=10, BM25=0): 81.25% → 100%. Ни чанк, ни TOP_K, ни BM25 не менялись.</div>
      <div class="rounded-lg border border-slate-200 p-3"><b class="text-slate-800">ctxl-v2 держит 100% и на TOP_K_RERANKER=5</b> (B4) — при 10 чанках контекст 12.1k токенов, при 5 — 6.7k (−44%). Точность отбора чанков выше, чем у qwen-06, который при 6 чанках даёт 19 провалов.</div>
      <div class="rounded-lg border border-slate-200 p-3"><b class="text-slate-800">Ветка hybrid заметно сильнее чистого vector</b>: 1.000 vs 0.59–0.80 (B2–B4, BM25=0 у обоих). Вклад — не в BM25 (вес 0 у обоих), а в reranker.</div>
      <div class="rounded-lg border border-slate-200 p-3"><b class="text-slate-800">Кросс-валидация на v1 (A6)</b>: ctxl-v2 на старом корпусе hybrid = 1.000 (parity к qwen-06), vector = 0.500 (15 abstain) — деградация vector-ветки воспроизводится на обоих корпусах.</div>
    </div>
  </div>
</section>

<!-- ============ 5. LATENCY & TOKENS ============ -->
<section id="latency" class="bg-white rounded-2xl border border-slate-200 p-6">
  <div class="text-[11px] font-mono tracking-widest text-slate-400 mb-1">5 · LATENCY &amp; TOKENS по шагам (v2-корпус)</div>
  <p class="text-sm text-slate-500 mb-4">p50/p95 wall-clock на запрос (индексация не входит — файлы загружаются до прогонов). Retrieval — только у RAG-веток.</p>
  <div class="overflow-x-auto rounded-xl border border-slate-200">
    <table class="tbl w-full"><thead><tr>
      <th>Шаг</th><th>Режим</th><th>n</th><th>acc</th><th>p50</th><th>p95</th><th>prompt токенов (ср.)</th><th>retrieval (ср.)</th>
    </tr></thead><tbody id="lat-tbody"></tbody></table>
  </div>
  <p class="text-[11px] text-slate-400 mt-2">Latency p50 Full Context растёт с длиной документа (L192 — файл ~192k токенов: p50 ≈ 33s, до 62.6s; RAG на той же длине — 4.6s); RAG стабилен (6.7k токенов контекста не зависит от длины). На коротких документах (≤32k) RAG чуть медленнее за счёт overhead retrieval + rerank — «x быстрее» по p50 честно не заявляется, выигрыш RAG — в хвосте (p90) и масштабируемости.</p>
</section>
"""

TPL_B = r"""
<!-- ============ 6. EXPLORER ============ -->
<section id="explorer" class="bg-white rounded-2xl border border-slate-200 p-6">
  <div class="text-[11px] font-mono tracking-widest text-slate-400 mb-1">6 · REGRESSION &amp; FIX EXPLORER — что не работало и как починили</div>
  <p class="text-sm text-slate-500 mb-4">Выберите шаг (чип или клик по таймлайну выше), затем вкладку: <b>Fixed here</b> — падали раньше, стали correct на этом шаге; <b>Failed here</b> — всё ещё не работали; <b>Все</b> — полный список.</p>
  <div id="step-chips" class="flex gap-2 flex-wrap mb-3"></div>
  <div class="flex gap-2 mb-4" id="tabs"></div>
  <div class="text-xs text-slate-500 mb-3 font-mono" id="q-count"></div>
  <div id="q-grid" class="grid md:grid-cols-2 gap-4"></div>
</section>

<!-- ============ 7. DATASET & JUDGE ============ -->
<section id="dataset" class="grid md:grid-cols-2 gap-5">
  <div class="bg-white rounded-2xl border border-slate-200 p-6">
    <div class="text-[11px] font-mono tracking-widest text-slate-400 mb-1">7a · ДАТАСЕТ</div>
    <div class="text-sm font-semibold text-slate-700 mb-3">Корпус v2 (актуальный): 8 PDF, 64 вопроса</div>
    <ul class="text-[13px] text-slate-600 space-y-2 list-disc ml-4 mb-4">
      <li>Длина развёрнута <b>2k → 192k токенов</b> (файл ≈ N токенов, ±3%), PDF — reportlab, filler без лексики фактов (blocklist), в воде нет чисел.</li>
      <li>В каждом файле 8 вопросов: <b>G</b> — глобальный факт (подразделение/год); <b>L×3</b> — «игла» в позициях 0.10–0.90, L3 — с дистрактором-аналогом (2024 vs 2023 в одном абзаце); <b>M×2</b> — multi-hop (сумма/разность двух фактов; эталон вычисляется, в документе НЕ приведён); <b>N×2</b> — тема гарантированно отсутствует (ожидаем честный отказ).</li>
      <li>Факты и в прозе, и в таблицах. Перефразированные версии вопросов (модель-судья) с overlap-метрикой — проверка устойчивости к формулировке.</li>
      <li>Автопроверка: <span class="font-mono text-xs">tools/verify_v2.py</span> (факты в тексте, N-темы вне текста, длина ±15%).</li>
    </ul>
    <div class="overflow-x-auto rounded-xl border border-slate-200">
      <table class="tbl w-full"><thead><tr><th>Файл</th><th>Цель, k ток.</th><th>Факт. prompt (full), tok</th><th>Вопросов</th><th>Overlap рефраз</th></tr></thead><tbody id="ds-v2"></tbody></table>
    </div>
    <div class="mt-4 text-[13px] text-slate-600"><b class="text-slate-800">v1-корпус (архивный):</b> 6 PDF, 157 страниц, 30 вопросов (numeric ×12, factual ×7, comparative ×5, multimodal ×4, descriptive ×2). Использован для наработки конфига (фаза 1).</div>
  </div>
  <div class="bg-white rounded-2xl border border-slate-200 p-6">
    <div class="text-[11px] font-mono tracking-widest text-slate-400 mb-1">7b · LLM-AS-A-JUDGE — пайплайн оценки</div>
    <div class="text-sm font-semibold text-slate-700 mb-3">Каждый ответ судит ДРУГАЯ модель, чем решатель</div>
    <div class="rounded-xl border border-slate-200 p-3 mb-4 text-[13px] space-y-1">
      <div class="flex justify-between"><span class="text-slate-500">Решатель</span><span class="font-mono" id="j-solver"></span></div>
      <div class="flex justify-between"><span class="text-slate-500">temp / seed / max_tokens</span><span class="font-mono" id="j-params"></span></div>
      <div class="flex justify-between"><span class="text-slate-500">Судья</span><span class="font-mono" id="j-judge"></span></div>
      <div class="flex justify-between"><span class="text-slate-500">Вердикты</span><span class="font-mono text-xs">correct / partial / wrong / abstain + accuracy 0|0.5|1</span></div>
    </div>
    <ul class="text-[13px] text-slate-600 space-y-2 list-disc ml-4">
      <li>Судья видит: вопрос, эталон, фактический ответ и <b>контекст, реально отправленный решателю</b> (сниппет из прогона) — проверяет, опирается ли ответ на контекст.</li>
      <li>Жёсткие правила: шаблон отказа → <span class="font-mono">abstain</span> (не wrong); вычисления (сумма/разность) судья <b>пересчитывает сам</b>; точное совпадение после маркера «Ответ:» — не может быть wrong.</li>
      <li>3 ретрая с бэкоффом: транзиентные таймауты LiteLLM не попадают в метрику как wrong.</li>
      <li>Метрики: <span class="font-mono">accuracy_all</span> — доля correct по ВСЕМ строкам (error/timeout/out_of_context/wrong/abstain = 0; survivorship bias убран), Wilson 95% CI; вторичная <span class="font-mono">composite = 0.5·exact + 0.5·judge</span>.</li>
      <li>Диагностика провалов: <span class="font-mono">context_hit</span> — есть ли эталон в извлечённом контексте (retrieval vs генерация), <span class="font-mono">chunk_positions</span>, <span class="font-mono">n_chunks</span>.</li>
    </ul>
  </div>
</section>
"""

TPL_C = r"""
<!-- ============ 8. CONTEXT LIMIT ============ -->
<section id="ctxlimit" class="bg-white rounded-2xl border-2 border-rose-200 p-6">
  <div class="text-[11px] font-mono tracking-widest text-rose-400 mb-1">8 · КОНТЕКСТНЫЙ ЛИМИТ — где Full Context физически не может работать</div>
  <div class="grid md:grid-cols-3 gap-4 items-stretch mb-4">
    <div class="rounded-xl border border-slate-200 p-4 flex flex-col justify-center text-center">
      <div class="text-3xl font-extrabold text-slate-900" id="cl-limit">—</div>
      <div class="text-[11px] text-slate-500 mt-1">T<sub>limit</sub> (токенов промпта) — бинарный поиск (tools/find_max_context.py), промпт-проба ≈ 197k токенов</div>
    </div>
    <div class="rounded-xl border border-rose-300 bg-rose-50/50 p-4 text-[13px] text-slate-700">
      <b>Full Context выше T<sub>limit</sub> → <span class="font-mono text-rose-700">out_of_context</span> = провал</b> (считается 0 в accuracy_all, а не пропуск). Жёсткий потолок LLM: документ 300k+ токенов Full Context уже «не уместится» — независимо от качества модели.
    </div>
    <div class="rounded-xl border border-emerald-300 bg-emerald-50/50 p-4 text-[13px] text-slate-700">
      <b>RAG неограничен по длине</b>: контекст = TOP_K_RERANKER × CHUNK (финал: 5 × 6k ≈ 6.7k токенов) — не зависит от размера документа. <b class="text-emerald-700">При превышении контекста работать будет ТОЛЬКО RAG.</b>
    </div>
  </div>
  <div class="overflow-x-auto rounded-xl border border-slate-200">
    <table class="tbl w-full"><thead><tr><th>Сценарий</th><th>Full Context</th><th>RAG (финальный)</th></tr></thead>
    <tbody>
      <tr><td>Документ 192k токенов (L192 — предел корпуса v2)</td><td class="text-emerald-700">✅ работает (165k prompt &lt; T<sub>limit</sub>) — но p95 ≈ 33s</td><td class="text-emerald-700">✅ 6.7k токенов, 100%</td></tr>
      <tr><td>Документ ~300k+ токенов</td><td class="text-rose-700">⛔ out_of_context — 0, физически не уместится</td><td class="text-emerald-700">✅ 6.7k токенов — длина не важна</td></tr>
      <tr><td>Стоимость / latency при росте документа</td><td class="text-rose-700">растут линейно: промпт = весь документ</td><td class="text-emerald-700">постоянно: ≈ 6.7k токенов + retrieval &lt; 0.6s</td></tr>
    </tbody>
  </div>
</section>

<!-- ============ 9. INCIDENTS ============ -->
<section id="incidents" class="bg-white rounded-2xl border border-slate-200 p-6">
  <div class="text-[11px] font-mono tracking-widest text-slate-400 mb-1">9 · AUDIT — инциденты и аномалии в пуле прогонов</div>
  <div id="incident-list" class="mt-4 space-y-3"></div>
</section>

<footer class="text-[11px] text-slate-400 border-t border-slate-200 pt-4 space-y-1">
  <div>Методология: accuracy_all с 95% CI (Уилсон); judge — независимая модель; парные сравнения (McNemar + bootstrap) — в JSON прогонов. Данные: results/run_*/ (CSV, results.jsonl, run_meta со снимком конфига OpenWebUI). Полная таблица прогонов — RUNS.md.</div>
  <div>Цены моделей не измерялись — экономия показана в prompt-токенах. Генерация: tools/build_evolution_report.py · __GENERATED_AT__</div>
</footer>

</div>
"""

TPL_JS1 = r"""
<script type="application/json" id="report-data">
__DATA__
</script>
<script>
let D;
try {
  D = JSON.parse(document.getElementById('report-data').textContent);
} catch (e) {
  document.body.insertAdjacentHTML('afterbegin',
    '<div style="background:#fef2f2;color:#991b1b;padding:12px 16px;font-family:system-ui">Не удалось разобрать встроенные данные отчёта: ' + e.message + '</div>');
  throw e;
}
const $ = s => document.querySelector(s);
const esc = s => String(s ?? '').replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const md = s => typeof marked !== 'undefined' ? marked.parse(s || '') : esc(s);
const pct1 = x => x == null ? '—' : Math.round(x * 100) + '%';
const pct1d = x => x == null ? '—' : (x * 100).toFixed(1) + '%';
const kfmt = x => x == null ? '—' : (x >= 1000 ? (x / 1000).toFixed(x >= 10000 ? 0 : 1) + 'k' : Math.round(x));
const sfmt = ms => ms == null ? '—' : (ms / 1000).toFixed(1) + 's';
const OUT = {
  correct: ['✅', 'text-emerald-600', 'correct'],
  wrong: ['❌', 'text-rose-600', 'wrong'],
  abstain: ['⏸', 'text-amber-600', 'abstain'],
  error: ['⛔', 'text-rose-700', 'error'],
  timeout: ['⏱', 'text-rose-700', 'timeout'],
  out_of_context: ['⤫', 'text-rose-700', 'out_of_context']
};
const ico = o => OUT[o] ? OUT[o][0] : '·';
const STEPS = D.steps;
const byPhase = ph => STEPS.filter(s => s.phase === ph);
const step = sid => STEPS.find(s => s.sid === sid);
const state = { step: 'B2', tab: 'failed' };

function fillHero() {
  const h = D.hero;
  $('#hero-run').textContent = h.run;
  $('#h-f-acc').textContent = pct1(h.full.acc);
  $('#h-f-lat').textContent = sfmt(h.full.lat_p50 * 1000);
  $('#h-f-tok').textContent = kfmt(h.full.tokens_mean);
  $('#h-r-acc').textContent = pct1(h.rag.acc);
  $('#h-r-lat').textContent = sfmt(h.rag.lat_p50 * 1000);
  $('#h-r-tok').textContent = kfmt(h.rag.tokens_mean);
  $('#h-r-rerank').textContent = D.meta.rerank_final;
  const latRow = m => 'max ' + m.lat_max.toFixed(1) + 's · ср. ' + m.lat_mean.toFixed(1) + 's';
  $('#h-f-lats').textContent = latRow(h.full);
  $('#h-r-lats').textContent = latRow(h.rag);
  const tokDrop = (1 - h.rag.tokens_mean / h.full.tokens_mean) * 100;
  const p90x = h.full.lat_p90 / h.rag.lat_p90;
  $('#hero-badges').innerHTML =
    '<span class="badge bg-emerald-100 text-emerald-800">Parity Achieved · accuracy ' + pct1(h.full.acc) + ' vs ' + pct1(h.rag.acc) + '</span>' +
    '<span class="badge bg-indigo-100 text-indigo-800">−' + tokDrop.toFixed(1) + '% prompt-токенов (' + kfmt(h.full.tokens_mean) + ' → ' + kfmt(h.rag.tokens_mean) + ', ×' + (h.full.tokens_mean / h.rag.tokens_mean).toFixed(1) + ')</span>' +
    '<span class="badge bg-emerald-100 text-emerald-800">latency p90: ' + h.full.lat_p90.toFixed(1) + 's → ' + h.rag.lat_p90.toFixed(1) + 's · ' + p90x.toFixed(1) + '× в хвосте</span>' +
    '<span class="badge bg-slate-100 text-slate-700">latency p50: ' + h.full.lat_p50.toFixed(1) + 's → ' + h.rag.lat_p50.toFixed(1) + 's (статистически паритет)</span>' +
    '<span class="badge bg-slate-100 text-slate-700">0 errors · 0 wrong · 0 abstain (финал)</span>' +
    '<span class="badge bg-amber-100 text-amber-800">цены не измерялись — экономия в токенах</span>';
  const bl = h.by_len || [];
  const cell = (v, slow) => '<td class="' + (slow ? 'bg-rose-50 ' : '') + 'font-mono">' + v + '</td>';
  $('#lat-by-len').innerHTML =
    '<tr><td class="font-semibold text-slate-600">Full Context p50</td>' + bl.map(x => cell(x.full.toFixed(1) + 's', false)).join('') + '</tr>' +
    '<tr><td class="font-semibold text-slate-600">RAG p50</td>' + bl.map(x => cell(x.rag.toFixed(1) + 's', x.full > x.rag)).join('') + '</tr>';
  $('#m-llm').textContent = D.meta.llm;
  $('#m-judge').textContent = D.meta.judge_model;
  $('#m-git').textContent = D.meta.git || '—';
  $('#m-rerank').textContent = D.meta.rerank_final;
  $('#m-ctx').textContent = (D.meta.context_limit_tokens || 0).toLocaleString('ru');
  $('#cl-limit').textContent = (D.meta.context_limit_tokens || 0).toLocaleString('ru');
  $('#j-solver').textContent = D.meta.llm + ' (temp ' + D.meta.solver_temperature + ')';
  $('#j-params').textContent = 'temp ' + D.meta.solver_temperature + ' · seed ' + D.meta.solver_seed + ' · max ' + D.meta.solver_max_tokens;
  $('#j-judge').textContent = D.meta.judge_model;
}

function stepCard(d) {
  const failed = d.n - d.correct;
  const delta = d.delta == null ? '' :
    '<span class="chip ' + (d.delta >= 0 ? 'border-emerald-300 bg-emerald-50 text-emerald-700' : 'border-rose-300 bg-rose-50 text-rose-700') + '">' + (d.delta >= 0 ? '+' : '') + (d.delta * 100).toFixed(1) + ' pp</span>';
  const ci = d.ci ? ' <span class="text-[10px] text-slate-400">95% CI ' + d.ci[0].toFixed(3) + '–' + d.ci[1].toFixed(3) + '</span>' : '';
  const vec = d.vector ? '<span class="chip">vector ' + pct1d(d.vector.acc) + '</span>' : '';
  return '<div class="tl-card rounded-xl border border-slate-200 bg-white p-4 cursor-pointer" data-sid="' + d.sid + '" onclick="selectStep(\'' + d.sid + '\')">' +
    '<div class="flex items-start justify-between gap-3 flex-wrap">' +
      '<div class="min-w-0">' +
        '<div class="flex items-center gap-2 flex-wrap">' +
          '<span class="font-mono text-xs font-bold px-1.5 py-0.5 rounded ' + (d.phase === 'v1' ? 'bg-slate-100 text-slate-500' : 'bg-indigo-50 text-indigo-600') + '">' + d.sid + '</span>' +
          '<span class="font-semibold text-slate-800 text-sm">' + esc(d.title) + '</span>' +
          (d.baseline ? '<span class="chip">baseline</span>' : '') +
          (d.final ? '<span class="chip border-emerald-300 bg-emerald-50 text-emerald-700">FINAL</span>' : '') +
          (d.bug ? '<span class="chip border-amber-300 bg-amber-50 text-amber-700">⚠ payload bug</span>' : '') +
        '</div>' +
        '<div class="font-mono text-[11px] text-slate-500 mt-1" title="CHUNK — макс. размер чанка (токены) · BM25 — вес ключевого поиска · TOP_K_RERANKER — сколько чанков доходит до LLM">' + esc(d.tag) + '</div>' +
      '</div>' +
      '<div class="text-right shrink-0">' +
        '<div class="text-3xl font-extrabold ' + (d.baseline ? 'text-slate-700' : d.acc >= 0.999 ? 'text-emerald-600' : d.acc >= 0.8 ? 'text-amber-600' : 'text-rose-600') + '">' + pct1d(d.acc) + '</div>' +
        '<div class="text-[10px] text-slate-400">accuracy_all · n=' + d.n + ci + '</div>' +
      '</div>' +
    '</div>' +
    '<div class="flex gap-1.5 flex-wrap mt-2">' + delta +
      (d.baseline ? '' : '<span class="chip">' + failed + ' failed</span>') +
      (d.baseline ? '' : '<span class="chip">' + kfmt(d.tokens_mean) + ' tok ср.</span>') +
      '<span class="chip">p50 ' + sfmt(d.lat_p50) + '</span>' + vec +
      (d.baseline ? '' : '<span class="chip">' + esc(d.rerank || '—') + '</span>') +
    '</div>' +
    '<div class="text-[13px] text-slate-600 mt-2">' + md(d.note) + '</div>' +
    '<div class="font-mono text-[10px] text-slate-400 mt-2">run ' + d.run + ' · git ' + (d.git || '—') + '</div>' +
  '</div>';
}

function renderTimeline() {
  $('#phase-v1').innerHTML = byPhase('v1').map(stepCard).join('');
  $('#phase-v2').innerHTML = byPhase('v2').map(stepCard).join('');
  $('#step-chips').innerHTML = STEPS.map(s =>
    '<button data-sid="' + s.sid + '" class="chip transition hover:bg-indigo-50 cursor-pointer">' + s.sid + ' · ' + esc(s.title.split('—')[0].trim().slice(0, 36)) + '</button>').join('');
  document.querySelectorAll('#step-chips button').forEach(b => b.onclick = () => selectStep(b.dataset.sid));
}

function selectStep(sid, scroll = true) {
  state.step = sid;
  document.querySelectorAll('.tl-card').forEach(c => c.classList.toggle('active', c.dataset.sid === sid));
  document.querySelectorAll('#step-chips button').forEach(b => {
    b.style.background = b.dataset.sid === sid ? '#eef2ff' : '';
    b.style.borderColor = b.dataset.sid === sid ? '#6366f1' : '';
  });
  renderExplorer();
  if (scroll) $('#explorer').scrollIntoView({ behavior: 'smooth', block: 'start' });
}

function renderTabs() {
  const tabs = [['fixed', 'Починено на шаге (Fixed here)'], ['failed', 'Ошибки шага (Failed here)'], ['all', 'Все вопросы']];
  $('#tabs').innerHTML = tabs.map(t =>
    '<button data-tab="' + t[0] + '" class="px-3 py-1.5 rounded-lg text-[13px] font-medium border transition ' +
    (state.tab === t[0] ? 'bg-slate-900 text-white border-slate-900' : 'bg-white text-slate-600 border-slate-200 hover:bg-slate-50') +
    '">' + t[1] + '</button>').join('');
  document.querySelectorAll('#tabs button').forEach(b => b.onclick = () => { state.tab = b.dataset.tab; renderExplorer(); });
}

const QT = {
  G: ['bg-sky-100 text-sky-700', 'G · глобальный факт'],
  L: ['bg-violet-100 text-violet-700', 'L · игла'],
  M: ['bg-orange-100 text-orange-700', 'M · multi-hop'],
  N: ['bg-slate-200 text-slate-600', 'N · отказ (тема отсутствует)'],
  numeric: ['bg-sky-100 text-sky-700', 'numeric'],
  factual: ['bg-violet-100 text-violet-700', 'factual'],
  descriptive: ['bg-slate-200 text-slate-600', 'descriptive'],
  comparative: ['bg-orange-100 text-orange-700', 'comparative'],
  multimodal: ['bg-teal-100 text-teal-700', 'multimodal']
};

function qcard(q) {
  const st = step(state.step);
  const cur = state.step;
  const curD = q.steps[cur] || (st.baseline && q.steps.__full__) || null;
  const trajs = [];
  byPhase(q.phase).forEach(s => {
    const rec = s.baseline ? q.steps.__full__ : q.steps[s.sid];
    const o = rec ? rec.outcome : null;
    const cls = o === 'correct' ? 'bg-emerald-50 border-emerald-300 text-emerald-700'
      : o === 'abstain' ? 'bg-amber-50 border-amber-300 text-amber-700'
      : o ? 'bg-rose-50 border-rose-300 text-rose-700' : 'bg-slate-50 border-slate-200 text-slate-400';
    trajs.push('<span class="inline-flex items-center gap-1 border rounded-md px-1.5 py-0.5 text-[11px] font-mono ' + cls + (s.sid === cur ? ' ring-2 ring-indigo-400' : '') + '">' + (s.baseline ? 'F' : s.sid) + ': ' + ico(o) + '</span>');
  });
  let diag = '';
  if (curD && !st.baseline && curD.outcome !== 'correct') {
    if (q.qtype === 'N') diag = '<span class="chip border-rose-300 bg-rose-50 text-rose-700">N: ожидался честный отказ, модель ответила</span>';
    else if (curD.ctx_hit === 0) diag = '<span class="chip border-rose-300 bg-rose-50 text-rose-700">retrieval-провал: верного чанка нет в топе</span>';
    else if (curD.ctx_hit === 1) diag = '<span class="chip border-amber-300 bg-amber-50 text-amber-800">генерация: чанк был в контексте, модель ошиблась</span>';
  }
  if (curD && q.qtype === 'N' && curD.outcome === 'correct')
    diag = '<span class="chip border-emerald-300 bg-emerald-50 text-emerald-700">N: честный отказ (данных нет в документе)</span>';
  const verdictChip = curD && curD.verdict
    ? '<div class="mt-1"><span class="chip ' + (curD.verdict === 'correct' ? 'border-emerald-300 bg-emerald-50 text-emerald-700' : 'border-rose-300 bg-rose-50 text-rose-700') + '">judge: ' + esc(curD.verdict) + '</span></div>' : '';
  return '<div class="bg-white rounded-xl border border-slate-200 p-4">' + qcardBody(q, curD, st, cur, trajs, diag, verdictChip) + '</div>';
}

function qcardBody(q, curD, st, cur, trajs, diag, verdictChip) {
  let chunksHtml = '';
  if (curD && curD.chunks && curD.chunks.length) {
    chunksHtml = '<details class="mt-2"><summary class="text-[11px] font-mono text-slate-500">Извлечённые чанки (' + curD.chunks.length + (curD.ctx_hit != null ? ' · context_hit=' + curD.ctx_hit : '') + ')</summary>' +
      '<div class="mt-2 space-y-1.5">' + curD.chunks.map((c, i) => {
        const hit = curD.hits && curD.hits[i];
        return '<div class="border rounded-lg p-2 text-[11px] font-mono whitespace-pre-wrap text-slate-600 ' + (hit ? 'chunk-hit' : 'border-slate-200') + '">' +
          (hit ? '<span class="inline-block bg-emerald-600 text-white text-[10px] px-1.5 rounded mb-1">✓ чанк с эталоном</span><br>' : '') +
          '[' + (i + 1) + '] ' + esc(c) + '</div>';
      }).join('') + '</div></details>';
  }
  const ragChips = curD && !st.baseline ?
    '<div class="flex gap-1.5 flex-wrap mt-1.5">' +
    (curD.ctx_hit != null ? (curD.ctx_hit ? '<span class="chip border-emerald-300 bg-emerald-50 text-emerald-700">факт в контексте</span>' : '<span class="chip border-rose-300 bg-rose-50 text-rose-700">факта нет в контексте</span>') : '') +
    (curD.retr != null ? '<span class="chip">retrieval ' + curD.retr + 'ms</span>' : '') +
    (curD.lat != null ? '<span class="chip">' + sfmt(curD.lat) + '</span>' : '') +
    '<span class="chip">' + kfmt(curD.tin) + ' tok</span>' +
    (curD.vector_outcome ? '<span class="chip">vector: ' + ico(curD.vector_outcome) + '</span>' : '') +
    diag + '</div>' : '';
  const fullD = q.steps.__full__;
  const fullHtml = fullD ?
    '<details class="mt-2"><summary class="text-[11px] font-mono text-slate-500">Ответ Full Context (эталонный режим): ' + ico(fullD.outcome) + ' · ' + sfmt(fullD.lat) + ' · ' + kfmt(fullD.tin) + ' tok</summary>' +
    '<div class="mt-1.5 text-[12px] text-slate-600 whitespace-pre-wrap border-l-2 border-slate-200 pl-2">' + esc(fullD.answer) + '</div></details>' : '';
  const selLabel = st.baseline ? 'Full Context (baseline)' : cur + ' · ' + esc(st.tag);
  return '<div class="flex items-center gap-2 flex-wrap">' +
    '<span class="font-mono text-xs font-bold text-slate-800">' + esc(q.qid) + '</span>' +
    '<span class="chip">' + esc(q.file) + ' · ' + Math.round(q.target_k) + 'k</span>' +
    '<span class="qtype ' + (QT[q.qtype] ? QT[q.qtype][0] : 'bg-slate-100 text-slate-600') + '">' + (QT[q.qtype] ? QT[q.qtype][1] : q.qtype) + '</span>' +
    (q.rephrased ? '<span class="chip">rephrase overlap=' + (q.overlap != null ? q.overlap : '—') + '</span>' : '') +
    '</div>' +
    '<div class="flex gap-1 flex-wrap mt-2">' + trajs.join('') + '</div>' +
    '<div class="text-[13px] text-slate-800 mt-2">' + esc(q.question) + '</div>' +
    '<div class="mt-2 text-[12px]"><span class="text-slate-400">Эталон:</span> <span class="font-mono text-emerald-700 font-semibold">' + esc(q.expected) + '</span></div>' +
    '<div class="mt-2 rounded-lg bg-slate-50 border border-slate-200 p-2.5">' +
      '<div class="text-[10px] font-mono text-slate-400 mb-1">' + selLabel + '</div>' +
      (curD ? '<div class="text-[12px] text-slate-700 whitespace-pre-wrap">' + esc(curD.answer) + '</div>' : '<div class="text-[12px] text-slate-400">нет данных на этом шаге</div>') +
      (curD && curD.reason ? '<div class="text-[11px] text-slate-500 mt-1">' + esc(curD.reason) + '</div>' : '') +
      verdictChip + ragChips + chunksHtml +
    '</div>' + fullHtml;
}

function renderExplorer() {
  renderTabs();
  const st = step(state.step);
  const qs = D.questions.filter(q => q.phase === st.phase);
  const sids = byPhase(st.phase).filter(s => !s.baseline).map(s => s.sid);
  let list = qs;
  if (!st.baseline && state.tab === 'fixed') {
    const i = sids.indexOf(state.step);
    const prev = i > 0 ? sids[i - 1] : null;
    list = qs.filter(q => q.steps[state.step] && q.steps[state.step].outcome === 'correct' &&
      prev && q.steps[prev] && q.steps[prev].outcome !== 'correct');
  } else if (!st.baseline && state.tab === 'failed') {
    list = qs.filter(q => q.steps[state.step] && q.steps[state.step].outcome !== 'correct');
  }
  $('#q-count').textContent = st.sid + ' · ' + (st.baseline ? 'baseline' : st.title) + ' · вкладка: ' + state.tab + ' · показано ' + list.length + ' из ' + qs.length;
  $('#q-grid').innerHTML = list.length ? list.map(qcard).join('') :
    '<div class="col-span-full text-center py-10 text-slate-400 text-sm">Нет вопросов в этой категории.' + (!st.baseline && state.tab === 'fixed' && sids.indexOf(state.step) === 0 ? ' (первый RAG-шаг фазы — сравнивать не с чем)' : '') + '</div>';
}

function renderTables() {
  $('#rerank-tbody').innerHTML = D.rerank.map(r => {
    const isB1 = r.run === 'run_20261109_132438';
    return '<tr><td class="font-mono text-xs">' + esc(r.label) + ' <span class="text-slate-400">' + r.run.slice(-6) + '</span></td>' +
      '<td class="font-mono text-xs">' + esc(r.model) + (r.url.includes('shim') ? ' <span class="text-slate-400">(shim:8090)</span>' : ' <span class="text-slate-400">(LiteLLM)</span>') + '</td>' +
      '<td>' + r.corpus + '</td><td>' + (r.chunk != null ? r.chunk : '—') + '</td><td>' + (r.bm25 != null ? r.bm25 : '—') + '</td><td>' + (r.topk != null ? r.topk : '—') + '</td>' +
      '<td class="' + (r.vector == null ? 'text-slate-400' : r.vector >= 0.999 ? 'text-emerald-600 font-bold' : r.vector >= 0.7 ? 'text-amber-600' : 'text-rose-600') + '">' + (r.vector == null ? '—' : (r.vector * 100).toFixed(2) + (isB1 ? ' †' : '')) + '</td>' +
      '<td class="' + (r.hybrid == null ? 'text-slate-400' : r.hybrid >= 0.999 ? 'text-emerald-600 font-bold' : 'text-amber-600') + '">' + (r.hybrid == null ? '—' : (r.hybrid * 100).toFixed(2)) + '</td>' +
      '<td>' + (r.full == null ? '—' : (r.full * 100).toFixed(2)) + '</td></tr>';
  }).join('');
  let lat = '';
  ['B0', 'B1', 'B2', 'B3', 'B4'].forEach(sid => {
    const s = step(sid);
    const ms = s.modes || {};
    ['full_context', 'rag_vector', 'rag_hybrid'].forEach(m => {
      const x = ms[m];
      if (!x) return;
      lat += '<tr><td class="font-mono text-xs">' + (m === 'full_context' ? '' : sid) + ' ' + (s.baseline ? 'baseline' : '') + '</td>' +
        '<td class="text-xs">' + m + '</td><td>' + x.n + '</td>' +
        '<td class="' + (x.acc >= 0.999 ? 'text-emerald-600 font-bold' : x.acc >= 0.7 ? 'text-amber-600' : 'text-rose-600') + '">' + (x.acc * 100).toFixed(1) + '%</td>' +
        '<td>' + sfmt(x.p50) + '</td><td>' + sfmt(x.p95) + '</td><td>' + kfmt(x.tokens) + '</td>' +
        '<td>' + (m === 'full_context' ? '—' : (x.retr != null ? x.retr.toFixed(0) + 'ms' : '—')) + '</td></tr>';
    });
  });
  $('#lat-tbody').innerHTML = lat;
  $('#ds-v2').innerHTML = D.dataset.v2.files.map(f =>
    '<tr><td class="font-mono text-xs">' + esc(f.file) + '</td><td>' + f.target_k + 'k</td><td>' + (f.prompt_max ? f.prompt_max.toLocaleString('ru') : '—') + '</td><td>' + f.nq + '</td><td>' + (f.overlap != null ? f.overlap : '—') + '</td></tr>').join('');
  $('#incident-list').innerHTML = D.incidents.map(i =>
    '<div class="rounded-xl border border-slate-200 p-4"><div class="flex items-center gap-2 flex-wrap"><span class="font-semibold text-sm text-slate-800">' + esc(i.title) + '</span><span class="chip">runs: ' + esc(i.runs) + '</span></div><div class="text-[13px] text-slate-600 mt-1.5">' + esc(i.text) + '</div></div>').join('');
}

function chartFallback() {
  ['chartEvolution', 'chartLength', 'chartRerank'].forEach(id => {
    const c = document.getElementById(id);
    if (c && c.parentNode) c.parentNode.innerHTML =
      '<div class="h-56 flex items-center justify-center text-center text-[13px] text-slate-400 border border-dashed border-slate-200 rounded-lg px-6">' +
      'Chart.js не загрузился (нет доступа к CDN jsdelivr). Все данные доступны в таблицах, таймлайне и разборчике ниже.</div>';
  });
}

function initCharts() {
  if (typeof Chart === 'undefined') { chartFallback(); return; }
  Chart.defaults.font.family = "'Inter', system-ui, sans-serif";
  Chart.defaults.color = '#64748b';
  try {
  const barColors = STEPS.map(s => s.phase === 'v1' ? '#cbd5e1' : s.final ? '#10b981' : s.bug ? '#f59e0b' : '#818cf8');
  new Chart($('#chartEvolution'), {
    data: {
      labels: STEPS.map(s => s.sid),
      datasets: [
        { type: 'bar', label: 'RAG accuracy (hybrid)', data: STEPS.map(s => s.baseline ? null : s.acc), backgroundColor: barColors, yAxisID: 'y', borderRadius: 4 },
        { type: 'line', label: 'Full Context (baseline)', data: STEPS.map(() => 1), borderColor: '#334155', borderDash: [6, 4], borderWidth: 1.5, pointRadius: 0, yAxisID: 'y' },
        { type: 'line', label: 'RAG prompt-токены (ср.)', data: STEPS.map(s => s.baseline ? null : s.tokens_mean), borderColor: '#f59e0b', backgroundColor: '#f59e0b', pointRadius: 3, spanGaps: true, yAxisID: 'y2' }
      ]
    },
    options: {
      maintainAspectRatio: false,
      scales: {
        y: { min: 0, max: 1, title: { display: true, text: 'accuracy' } },
        y2: { position: 'right', grid: { drawOnChartArea: false }, title: { display: true, text: 'токенов (ср.)' } }
      }
    }
  });
  } catch (e) { console.warn('chartEvolution error:', e); }
  try {
  const L = D.by_length;
  const lColors = { B1: '#f43f5e', B2: '#f59e0b', B3: '#6366f1', B4: '#10b981' };
  new Chart($('#chartLength'), {
    type: 'line',
    data: {
      labels: L.files.map(f => parseInt(f.replace(/^L/, ''), 10) + 'k'),
      datasets: ['B1', 'B2', 'B3', 'B4'].map(sid => ({
        label: sid, data: L.files.map(f => L.data[sid][f]),
        borderColor: lColors[sid], backgroundColor: lColors[sid],
        tension: 0.25, pointRadius: 4, spanGaps: true
      }))
    },
    options: { maintainAspectRatio: false, scales: { y: { min: 0, max: 1, ticks: { stepSize: 0.25 } }, x: { title: { display: true, text: 'длина документа, k токенов' } } } }
  });
  } catch (e) { console.warn('chartLength error:', e); }
  try {
  const RR = D.rerank;
  new Chart($('#chartRerank'), {
    type: 'bar',
    data: {
      labels: RR.map(r => (r.run === 'run_20261109_132438' ? 'B1†' : r.label.split(' ')[0]) + '\n' + (r.model === 'ctxl-rerank-v2' ? 'ctxl-v2' : 'qwen-06')),
      datasets: [
        { label: 'rag_vector', data: RR.map(r => r.vector), backgroundColor: '#cbd5e1' },
        { label: 'rag_hybrid', data: RR.map(r => r.hybrid), backgroundColor: '#6366f1' }
      ]
    },
    options: {
      maintainAspectRatio: false,
      scales: { y: { min: 0, max: 1 } },
      plugins: { legend: { position: 'bottom' } }
    }
  });
  } catch (e) { console.warn('chartRerank error:', e); }
}

function safe(name, fn) { try { fn(); } catch (e) { console.warn(name + ' error:', e); } }
safe('fillHero', fillHero);
safe('renderTimeline', renderTimeline);
safe('renderTables', renderTables);
safe('initCharts', initCharts);
safe('selectStep', () => selectStep('B2', false));
</script>
</body>
</html>
"""


def build_html(data):
    payload = json.dumps(data, ensure_ascii=False).replace("</", "<\\/")
    tpl = TPL_A + TPL_B + TPL_C + TPL_JS1
    tpl = tpl.replace("__GENERATED_AT__", data["generated_at"])
    tpl = tpl.replace("__DATA__", payload)
    assert "__DATA__" not in tpl and "__GENERATED_AT__" not in tpl
    return tpl


def main():
    data = build_all()
    html = build_html(data)
    with open(OUT, "w", encoding="utf-8", newline="\n") as f:
        f.write(html)
    print("Готово:", os.path.relpath(OUT, ROOT), f"({len(html) / 1024 / 1024:.1f} MB)")


if __name__ == "__main__":
    main()
