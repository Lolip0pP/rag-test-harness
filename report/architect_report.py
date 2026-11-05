"""5.1/5.3/5.4/5.7: кросс-рановый отчёт для архитектора.

Резюме-политика + 3 числа с ДИ, таблица accuracy_all/answered/
acc_given_answered, разбор провалов (retrieval vs генерация vs
инфраструктура), шапка с конфигурацией (конфиг OpenWebUI из
run_meta.owui_retrieval_config, LLM, git sha, дата).

Запуск:  python report/architect_report.py <run_dir> [<run_dir> ...]
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

import polars as pl  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from evaluation import stats  # noqa: E402

RAG_MODES = ("rag_vector", "rag_hybrid")
CFG_KEYS = ("CHUNK_SIZE", "CHUNK_OVERLAP", "TOP_K", "TOP_K_RERANKER",
            "RELEVANCE_THRESHOLD", "HYBRID_BM25_WEIGHT",
            "ENABLE_RAG_HYBRID_SEARCH")


def _git_sha() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"],
                              capture_output=True, text=True,
                              cwd=Path(__file__).parent.parent).stdout.strip()
    except Exception:
        return "?"


def load_run(run_dir: Path):
    csvs = sorted(run_dir.glob(f"{run_dir.name}.csv"))
    df = pl.read_csv(csvs[-1]) if csvs else None
    try:
        meta = json.loads((run_dir / "run_meta.json").read_text(
            encoding="utf-8"))
    except (OSError, ValueError):
        meta = {}
    return df, meta


def ci_str(ci):
    if isinstance(ci, (tuple, list)) and len(ci) == 2:
        return f"{ci[0]:.3f}–{ci[1]:.3f}"
    if isinstance(ci, str) and ci:
        return ci
    return "—"


def _table(rows):
    if not rows:
        return "<p>—</p>"
    cols = list(rows[0].keys())
    return ("<table border='1' cellpadding='5'>"
            + "".join(f"<th>{c}</th>" for c in cols)
            + "".join("".join(f"<td>{r.get(c, '')}</td>" for c in cols)
                      for r in rows) + "</table>")


def build(runs: list) -> Path:
    out_dir = Path("results")
    out_dir.mkdir(exist_ok=True)
    out_path = out_dir / "architect_report.html"

    # ---------- шапка (5.7): конфигурация каждого прогона ----------
    head_rows = []
    data = []
    for d in runs:
        df, meta = load_run(d)
        if df is None:
            continue
        rc = meta.get("owui_retrieval_config") or {}
        cfg = "; ".join(f"{k}={rc.get(k)}" for k in CFG_KEYS
                        if rc.get(k) is not None)
        head_rows.append(
            f"<tr><td>{d.name}</td><td>{meta.get('ts', '—')}</td>"
            f"<td>{', '.join(map(str, meta.get('modes', [])))}</td>"
            f"<td>{len(meta.get('files', []))}</td>"
            f"<td>{meta.get('llm', '—')} "
            f"(t={meta.get('llm_temperature', '—')}, "
            f"seed={meta.get('llm_seed', '—')})</td>"
            f"<td>{cfg or '—'}</td></tr>")
        data.append((d.name, df, meta))

    # ---------- сводка 5.3: прогон × режим ----------
    summary_rows = []
    for name, df, meta in data:
        for row in stats.mode_summary(df):
            r = {"run": name, **row}
            r["accuracy_all_ci95"] = ci_str(r["accuracy_all_ci95"])
            r["acc_given_answered_ci95"] = ci_str(
                r["acc_given_answered_ci95"])
            summary_rows.append(r)

    # ---------- резюме: 3 числа (5.1), по последнему RAG-прогону ----------
    key_numbers = []
    for name, df, meta in reversed(data):
        m = stats.mode_summary(df)
        full = next((r for r in m if r["mode"] == "full_context"), None)
        rag = next((r for r in m if r["mode"] in RAG_MODES), None)
        if rag:
            key_numbers = [
                f"<b>accuracy_all RAG ({rag['mode']}): "
                f"{rag['accuracy_all']:.3f}</b> (95% CI "
                f"{ci_str(rag['accuracy_all_ci95'])}, n={rag['n_total']})",
                (f"<b>accuracy_all full_context: "
                 f"{full['accuracy_all']:.3f}</b> (95% CI "
                 f"{ci_str(full['accuracy_all_ci95'])}, "
                 f"n={full['n_total']})" if full else
                 "full_context в этот прогон не входил"),
                f"<b>abstain_rate RAG: {rag['abstain_rate']:.3f}</b> / "
                f"acc_given_answered {rag['acc_given_answered']:.3f} "
                f"(CI {ci_str(rag['acc_given_answered_ci95'])})",
            ]
            break

    # ---------- парные сравнения (4.2) ----------
    pw_html = ""
    for name, df, meta in data:
        if df.get_column("mode").unique().len() < 2:
            continue
        pw_html += (f"<h3>Парные сравнения — {name}</h3>"
                    + _table(stats.pairwise_modes(df)))

    # ---------- разбор провалов (5.4) ----------
    fails_html = ""
    for name, df, meta in data:
        bad = df.filter(~pl.col("outcome").is_in(["correct"]))
        if not bad.height:
            fails_html += f"<h3>{name}</h3><p>Провалов нет.</p>"
            continue
        has_ch = "context_hit" in bad.columns
        n_retr = (int(bad.filter(pl.col("context_hit") == 0).height)
                  if has_ch else None)
        n_infra = int(bad.filter(
            pl.col("outcome").is_in(["error", "timeout",
                                     "out_of_context"])).height)
        n_gen = (bad.height - (n_retr or 0) - n_infra
                 if n_retr is not None else None)
        head = f"<h3>{name}: {bad.height} не-correct строк"
        if n_retr is not None:
            head += (f" (retrieval-провал: {n_retr}, "
                     f"ошибка генерации: {n_gen}, "
                     f"инфраструктура: {n_infra})")
        else:
            head += f" (инфраструктура: {n_infra})"
        ch_note = ""
        if not has_ch:
            ch_note = ("<p><i>Колонка context_hit появилась позже — "
                       "разбивка retrieval/генерация для этого прогона "
                       "недоступна (ре-оценка не пересобирает контекст).</i>"
                       "</p>")
        fails_html += head + "</h3>" + ch_note + (
            "<table border='1' cellpadding='5'>"
            "<tr><th>режим</th><th>файл</th><th>вопрос</th>"
            "<th>исход</th><th>эталон</th><th>ответ (сниппет)</th>"
            "<th>судья</th></tr>"
            + "".join(
                f"<tr><td>{r['mode']}</td><td>{r['file_id']}</td>"
                f"<td>{r['question_id']}</td><td>{r['outcome']}</td>"
                f"<td>{r['expected']}</td>"
                f"<td>{(r['answer'] or '')[:300]}</td>"
                f"<td>{r['judge_verdict']}: "
                f"{(r['judge_reason'] or '')[:200]}</td></tr>"
                for r in bad.iter_rows(named=True)))
        fails_html += "</table>"

    html = f"""<!DOCTYPE html><html><head><meta charset="utf-8">
<title>RAG Test Harness — отчёт для архитектора</title></head>
<body style="font-family:sans-serif;max-width:1300px;margin:auto">
<h1>RAG Test Harness — отчёт для архитектора</h1>
<p>Собран: {_now()} · git <code>{_git_sha()}</code> ·
прогонов: {len(data)}</p>

<h2>Резюме (3 числа)</h2>
<ol>{''.join(f'<li>{s}</li>' for s in key_numbers)
     or '<li>нет RAG-режима</li>'}</ol>

<h2>5.3 — Сводка по прогонам × режимам</h2>
{_table(summary_rows)}
<p><i>accuracy_all — доля correct по ВСЕМ строкам (error/timeout/
out_of_context/abstain/wrong = 0); acc_given_answered — доля correct
среди ответивших. ДИ — Уилсон 95 %.</i></p>
{pw_html}

<h2>5.7 — Конфигурация прогонов</h2>
<table border='1' cellpadding='5'>
<tr><th>прогон</th><th>дата</th><th>режимы</th><th>файлов</th>
<th>LLM</th><th>настройки OpenWebUI (снапшот run_meta)</th></tr>
{''.join(head_rows)}</table>
<p><i>Настройки экзогенные: фиксированы в run_meta.json в момент прогона;
изменение требует отдельного прогона (RUNS.md).</i></p>

<h2>5.4 — Разбор провалов</h2>
{fails_html}
</body></html>"""
    out_path.write_text(html, encoding="utf-8")
    return out_path


def _now():
    import datetime
    return datetime.datetime.now().strftime("%Y-%m-%d %H:%M")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    args = ap.parse_args()
    out = build([Path(r) for r in args.runs])
    print(f"Отчёт: {out}")


if __name__ == "__main__":
    main()