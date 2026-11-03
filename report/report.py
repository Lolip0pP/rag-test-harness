"""Отчёт: таблица для архитектора + интерактивные графики (plotly, HTML).

Основная метрика — accuracy_all (доля correct, все не-correct = 0,
ВСЕ строки в знаменателе: error/timeout/out_of_context не выбрасываются).
Composite — вторичная метрика (для ok-строк).

Запуск:  python report/report.py results/run_YYYYmmdd_HHMMSS
"""
import json
import sys
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from evaluation import stats  # noqa: E402

OUTCOMES = ["correct", "wrong", "abstain", "timeout", "error",
            "out_of_context"]
OC_COLORS = {"correct": "#2ca02c", "wrong": "#d62728", "abstain": "#ff9f43",
             "timeout": "#9467bd", "error": "#7f7f7f",
             "out_of_context": "#8c564b"}


def load(run_dir: Path) -> pl.DataFrame:
    run_dir = Path(run_dir)
    csvs = sorted(run_dir.glob(f"{run_dir.name}.csv"))
    if csvs:
        df = pl.read_csv(csvs[-1])
    else:
        # без evaluate — собираем без оценок
        rows = [json.loads(l) for l in
                (run_dir / "results.jsonl").read_text(encoding="utf-8").splitlines()
                if l.strip()]
        df = pl.DataFrame(rows)
    return df


def summary_table(df: pl.DataFrame) -> pl.DataFrame:
    """Одна строка на режим: accuracy_all + CI + латентность + исходы.
    Знаменатель — ВСЕ строки режима (survivorship bias убран, D2)."""
    if "outcome" not in df.columns:
        # отчёт без evaluate: грубое приближение по status
        df = df.with_columns(
            pl.when(pl.col("status") == "ok").then("ok").otherwise(
                pl.col("status")).alias("outcome"))
        df = df.with_columns(
            (pl.col("status") == "ok").cast(pl.Int64).alias("correct"))
    return stats.summary_frame(df)


def build_html(run_dir: Path, df: pl.DataFrame) -> Path:
    run_dir = Path(run_dir)
    summ = summary_table(df)
    summ_rows = list(summ.iter_rows(named=True))
    x = [str(r["mode"]) for r in summ_rows]

    # --- 1. accuracy_all по режимам (bar + CI) и структура исходов ---
    fig1 = make_subplots(rows=2, cols=1, vertical_spacing=0.2,
                         subplot_titles=(
                             "accuracy_all (доля correct, 95% CI) — все "
                             "строки в знаменателе",
                             "Структура исходов по режимам"))
    y = [r["accuracy_all"] if r["accuracy_all"] is not None else 0
         for r in summ_rows]
    err_lo, err_hi = [], []
    for r in summ_rows:
        ci = r.get("accuracy_all_ci95")
        if isinstance(ci, (tuple, list)):
            err_lo.append(r["accuracy_all"] - ci[0])
            err_hi.append(ci[1] - r["accuracy_all"])
        else:
            err_lo.append(0)
            err_hi.append(0)
    fig1.add_trace(go.Bar(x=x, y=y, name="accuracy_all", marker_color="#1f77b4",
                          error_y=dict(type="data", array=err_lo,
                                       arrayminus=err_hi)), row=1, col=1)
    fig1.update_yaxes(range=[0, 1], row=1, col=1)
    # plotly 7.x: нет stackgroup — считаем накопленный base вручную
    counts_per_oc = {}
    for oc in OUTCOMES:
        sel = df.filter(pl.col("outcome") == oc)
        cdict = {m: 0 for m in x}
        for m in sel.get_column("mode").to_list():
            cdict[m] = cdict.get(m, 0) + 1
        counts_per_oc[oc] = [cdict.get(m, 0) for m in x]
    bases = [0] * len(x)
    for oc in OUTCOMES:
        fig1.add_trace(go.Bar(x=x, y=counts_per_oc[oc], base=bases,
                              name=oc, marker_color=OC_COLORS[oc]),
                       row=2, col=1)
        bases = [b + c for b, c in zip(bases, counts_per_oc[oc])]
    fig1.update_layout(height=640)

    # --- 2. латентность по режимам (box, log) ---
    oklat = df.filter(pl.col("latency_ms") > 0)
    fig2 = px.box(oklat, x="mode", y="latency_ms",
                  title="Полная латентность, мс (retrieval + LLM)")
    fig2.update_layout(yaxis_type="log")

    # --- 3. correct от длины контекста (токены) — точка переключения T ---
    if "ctx_tokens" in df.columns and "correct" in df.columns:
        fig3 = px.scatter(df, x="ctx_tokens", y="correct", color="mode",
                          symbol="file_type", opacity=0.7,
                          title="correct (0/1) от длины контекста, токены")
        fig3.update_layout(yaxis_range=[-0.1, 1.1], yaxis_tickvals=[0, 1])
    else:
        fig3 = go.Figure()
        fig3.update_layout(title="нет данных ctx_tokens/correct")

    # --- 4. heatmap accuracy_all: файл × режим ---
    piv_df = (df.group_by(["file_id", "mode"]).agg(
        pl.col("correct").mean().round(3)))
    fig4 = px.imshow(piv_df.pivot(index="file_id", on="mode",
                                  values="correct"),
                     text_auto=".2f", aspect="auto",
                     title="accuracy_all (доля correct) по файлам × режимы")
    fig4.update_layout(coloraxis_colorscale="RdYlGn")

    # --- 5. composite (вторично, ok-строки) ---
    scored = df.filter(pl.col("composite").is_not_null())
    fig5 = px.box(scored, x="mode", y="composite",
                  title="Composite (0–1, только ok-строки; вторичная метрика)")
    fig5.update_layout(yaxis_range=[0, 1])

    # --- таблица ---
    rows_html = "".join(
        "<tr>" + "".join(
            f"<td>{'' if v is None else v}</td>" for v in r.values()) + "</tr>"
        for r in summ_rows)
    head_html = "".join(f"<th>{h}</th>" for h in summ.columns)
    table = (f"<table border='1' cellpadding='6' cellspacing='0'>"
             f"<tr>{head_html}</tr>{rows_html}</table>")

    html = f"""<!DOCTYPE html><html><head><meta charset="utf-8">
<title>RAG Test Harness — {run_dir.name}</title></head>
<body style="font-family: sans-serif; max-width: 1200px; margin: auto">
<h1>RAG Test Harness — {run_dir.name}</h1>
<h2>Сводка по режимам (основная метрика: accuracy_all)</h2>
{table}
<h2>Графики</h2>
{fig1.to_html(full_html=False)}
{fig2.to_html(full_html=False)}
{fig3.to_html(full_html=False)}
{fig4.to_html(full_html=False)}
{fig5.to_html(full_html=False)}
</body></html>"""
    out = run_dir / f"{run_dir.name}.html"
    out.write_text(html, encoding="utf-8")
    return out


def build(run_dir: Path) -> tuple:
    run_dir = Path(run_dir)
    df = load(run_dir)
    summ = summary_table(df)
    csv_out = build_html(run_dir, df)
    summ_out = run_dir / f"{run_dir.name}_summary.csv"
    summ.write_csv(summ_out)
    print("\n=== СВОДКА ДЛЯ АРХИТЕКТОРА ===")
    print(summ)
    return summ_out, csv_out


def main():
    ap = __import__("argparse").ArgumentParser()
    ap.add_argument("run_dir")
    args = ap.parse_args()
    build(Path(args.run_dir))


if __name__ == "__main__":
    main()
