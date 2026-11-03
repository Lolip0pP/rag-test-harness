"""Кросс-рановый отчёт по сетке RAG-настроек (OpenWebUI экзогенны).

Собирает *_summary.csv из прогонов, где в run_meta.json заполнен параметр
`rag_config` (снимок настроек OpenWebUI на момент прогона), и строит:
  - grid_summary.csv — все режимы всех конфигураций в одной таблице;
  - grid_report.html — accuracy_all по конфигурациям × режимы.

Запуск:  python report/grid_report.py run1 run2 ...   (или --all)
"""
import argparse
import json
import sys
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from config import RESULTS_DIR

MODE_COLORS = {"full_context": "#1f77b4", "rag_vector": "#ff7f0e",
               "rag_hybrid": "#2ca02c"}


def _rag_config_str(m: dict) -> str:
    rc = m.get("owui_retrieval_config") or m.get("rag_config") or {}
    if not isinstance(rc, dict) or not rc:
        return ""
    return ("chunk={} topk={} rr={} th={} bm25={} hybrid={}".format(
        rc.get("CHUNK_SIZE"), rc.get("TOP_K"), rc.get("TOP_K_RERANKER"),
        rc.get("RELEVANCE_THRESHOLD"), rc.get("HYBRID_BM25_WEIGHT"),
        rc.get("ENABLE_RAG_HYBRID_SEARCH")))


def load_grids(run_dirs: list) -> pl.DataFrame:
    frames = []
    for rd in run_dirs:
        rd = Path(rd)
        meta, summ = rd / "run_meta.json", sorted(rd.glob("*_summary.csv"))
        if not meta.exists() or not summ:
            print(f"пропущено (нет meta/summary): {rd.name}")
            continue
        m = json.loads(meta.read_text(encoding="utf-8"))
        cfg = _rag_config_str(m)
        if not cfg:
            print(f"пропущено (нет снимка RAG-конфига в run_meta): {rd.name}")
            continue
        df = pl.read_csv(summ[0])
        df = df.with_columns([pl.lit(m.get("run_id") or rd.name)
                              .alias("run_id"),
                              pl.lit(cfg).alias("rag_config")])
        frames.append(df)
    if not frames:
        return pl.DataFrame()
    return pl.concat(frames, how="vertical")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="*")
    ap.add_argument("--all", action="store_true")
    args = ap.parse_args()
    runs = sorted(RESULTS_DIR.glob("run_*")) if args.all \
        else [Path(r) for r in args.runs]
    if not runs:
        ap.error("укажите каталоги прогонов или --all")

    df = load_grids(runs)
    if df.height == 0:
        print("нет данных с rag_config — отчёт не собран")
        return
    n_cfg = df.get_column("rag_config").unique().len()
    n_runs = df.get_column("run_id").unique().len()

    out = RESULTS_DIR / "grid_report"
    out.mkdir(parents=True, exist_ok=True)
    (out / "grid_summary.csv").write_text(df.write_csv(), encoding="utf-8")

    import plotly.graph_objects as go
    import plotly.io as pio
    fig = go.Figure()
    for mode in ("full_context", "rag_vector", "rag_hybrid"):
        sub = df.filter(pl.col("mode") == mode)
        if sub.height == 0:
            continue
        # порядок по алфавиту конфигурации; точка на каждый прогон
        xs, ys = [], []
        for r in sub.iter_rows(named=True):
            xs.append(f"{r['rag_config']}\nrun {r['run_id']}")
            ys.append(r["accuracy_all"])
        fig.add_trace(go.Scatter(
            x=xs, y=ys, mode="lines+markers", name=mode,
            marker=dict(color=MODE_COLORS[mode])))
    fig.update_layout(
        title=(f"accuracy_all по сетке RAG-настроек "
               f"({n_runs} прогонов, {n_cfg} конфигураций)"),
        yaxis_title="accuracy_all (CI — в grid_summary.csv)",
        xaxis_title="конфигурация (chunk_size/top_k/threshold/bm25) — строка из run_meta.rag_config",
        height=500)
    html = out / "grid_report.html"
    with open(html, "w", encoding="utf-8") as f:
        pio.write_html(fig, f, include_plotlyjs="cdn")
    print(f"сетка: {n_runs} прогонов, {n_cfg} конфигураций, {df.height} строк")
    print(f"артефакты: {out / 'grid_summary.csv'} и {html}")


if __name__ == "__main__":
    main()
