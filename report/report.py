"""Отчёт: таблица для архитектора + интерактивные графики (plotly, HTML).

Запуск:  python report/report.py results/run_YYYYmmdd_HHMMSS
"""
import json
import sys
from pathlib import Path

import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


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
    """Одна строка на режим: качество + латентность + статусы."""
    ok = df.filter(pl.col("status").is_in(["ok", "out_of_context"]))
    g = ok.group_by("mode").agg(
        pl.len().alias("n"),
        (pl.col("status") == "ok").sum().alias("n_ok"),
        (pl.col("status") == "out_of_context").sum().alias("n_oo_ctx"),
        (pl.col("verdict") == "pass").sum().alias("n_pass"),
        (pl.col("verdict") == "partial").sum().alias("n_partial"),
        (pl.col("verdict") == "fail").sum().alias("n_fail"),
        pl.col("composite").mean().round(3).alias("composite_mean"),
        pl.col("composite").median().round(3).alias("composite_med"),
        (pl.col("exact") == 1).sum().alias("n_exact"),
        pl.col("latency_ms").median().round(0).alias("latency_med_ms"),
        pl.col("latency_ms").max().round(0).alias("latency_max_ms"),
        pl.col("tokens_in").median().round(0).alias("tokens_in_med"),
    )
    err = (df.filter(pl.col("status") == "error")
           .group_by("mode").agg(pl.len().alias("n_error")).sort("mode"))
    err_counts = dict(zip(err.get_column("mode"), err.get_column("n_error")))
    rows = g.sort("mode").to_dicts()
    for row in rows:
        row["n_error"] = err_counts.get(row["mode"], 0)
    return pl.DataFrame(rows)


def build_html(run_dir: Path, df: pl.DataFrame) -> Path:
    run_dir = Path(run_dir)
    summ = summary_table(df)
    scored = df.filter(pl.col("composite").is_not_null())

    # --- 1. composite по режимам (box) ---
    fig1 = px.box(scored, x="mode", y="composite",
                  title="Качество ответа (composite, 0–1) по режимам")
    fig1.update_layout(yaxis_range=[0, 1])

    # --- 2. латентность по режимам (box, log) ---
    oklat = df.filter(pl.col("latency_ms") > 0)
    fig2 = px.box(oklat, x="mode", y="latency_ms",
                  title="Полная латентность, мс (retrieval + LLM)")
    fig2.update_layout(yaxis_type="log")

    # --- 3. качество от размера файла ---
    fig3 = px.line(scored, x="file_size_mb", y="composite", color="mode",
                    symbol="file_type", markers=True,
                    title="Composite от размера файла (MB)")
    fig3.update_layout(yaxis_range=[0, 1])

    # --- 4. heatmap mode × file ---
    piv_df = scored.group_by(["file_id", "mode"]).agg(
        pl.col("composite").mean().round(3))
    fig4 = px.imshow(piv_df.pivot(index="file_id", on="mode", values="composite"),
                     text_auto=".3f", aspect="auto",
                     title="Composite по файлам × режимы")
    fig4.update_layout(coloraxis_colorscale="RdYlGn")

    # --- таблица ---
    rows_html = "".join(
        "<tr>" + "".join(f"<td>{v}</td>" for v in row) + "</tr>"
        for row in summ.iter_rows())
    head_html = "".join(f"<th>{h}</th>" for h in summ.columns)
    table = (f"<table border='1' cellpadding='6' cellspacing='0'>"
             f"<tr>{head_html}</tr>{rows_html}</table>")

    html = f"""<!DOCTYPE html><html><head><meta charset="utf-8">
<title>RAG Test Harness — {run_dir.name}</title></head>
<body style="font-family: sans-serif; max-width: 1200px; margin: auto">
<h1>RAG Test Harness — {run_dir.name}</h1>
<h2>Сводка по режимам</h2>
{table}
<h2>Графики</h2>
{fig1.to_html(full_html=False)}
{fig2.to_html(full_html=False)}
{fig3.to_html(full_html=False)}
{fig4.to_html(full_html=False)}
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
