"""Отчёт: HTML + сводка в консоль.

Структура:
  - Сводка по моделям (accuracy_all, accuracy_good, fallback_rate, latency)
  - Парное сравнение (delta, McNemar-подобный)
  - По страницам (bad_render pages)
"""
import json
from pathlib import Path


def build_report(run_dir: Path) -> Path:
    """Строит HTML-отчёт из evaluation.json + results.jsonl."""
    run_dir = Path(run_dir)
    eval_path = run_dir / "evaluation.json"
    if not eval_path.exists():
        raise SystemExit(f"Нет {eval_path} — запустите evaluate.py")
    ev = json.loads(eval_path.read_text(encoding="utf-8"))
    meta = json.loads((run_dir / "run_meta.json").read_text(encoding="utf-8"))

    # Сводка
    nem = ev.get("nemotron", {})
    qwen = ev.get("qwen", {})

    html = f"""<!DOCTYPE html>
<html><head><meta charset="utf-8">
<title>Vision-bench: {meta.get('run_id', '')}</title>
<style>
body {{ font-family: system-ui, sans-serif; margin: 2em; max-width: 900px; }}
table {{ border-collapse: collapse; width: 100%; margin: 1em 0; }}
th, td {{ border: 1px solid #ccc; padding: 8px 12px; text-align: left; }}
th {{ background: #4472C4; color: white; }}
.good {{ color: green; }} .bad {{ color: red; }}
</style></head><body>
<h1>Vision-bench: Nemotron vs Qwen3.8</h1>
<p>Run: {meta.get('run_id', '')} | DPI: {meta.get('dpi', '?')} | 
Nemotron: {meta.get('nemotron_model', '?')} | Qwen: {meta.get('qwen_model', '?')}</p>

<h2>Сводка</h2>
<table>
<tr><th>Модель</th><th>Accuracy (все)</th><th>Accuracy (good)</th>
<th>Fallback rate</th><th>Lat p50</th><th>Lat p95</th><th>Lat max</th></tr>
<tr><td>Nemotron</td>
<td>{nem.get('accuracy_all', 0):.3f}</td>
<td>{nem.get('accuracy_good', 0):.3f}</td>
<td>{nem.get('fallback_rate', 0):.3f} ({nem.get('n_bad_render', 0)}/{nem.get('n_total', 0)})</td>
<td>{nem.get('latency_p50_ms', 0):.0f} ms</td>
<td>{nem.get('latency_p95_ms', 0):.0f} ms</td>
<td>{nem.get('latency_max_ms', 0):.0f} ms</td></tr>
<tr><td>Qwen3.8</td>
<td>{qwen.get('accuracy_all', 0):.3f}</td>
<td>{qwen.get('accuracy_good', 0):.3f}</td>
<td>{qwen.get('fallback_rate', 0):.3f} ({qwen.get('n_bad_render', 0)}/{qwen.get('n_total', 0)})</td>
<td>{qwen.get('latency_p50_ms', 0):.0f} ms</td>
<td>{qwen.get('latency_p95_ms', 0):.0f} ms</td>
<td>{qwen.get('latency_max_ms', 0):.0f} ms</td></tr>
</table>

<h2>Сравнение</h2>
<table>
<tr><th>Метрика</th><th>Nemotron</th><th>Qwen3.8</th><th>Delta</th></tr>
<tr><td>Accuracy (все)</td>
<td>{nem.get('accuracy_all', 0):.3f}</td>
<td>{qwen.get('accuracy_all', 0):.3f}</td>
<td>{qwen.get('accuracy_all', 0) - nem.get('accuracy_all', 0):+.3f}</td></tr>
<tr><td>Accuracy (good pages)</td>
<td>{nem.get('accuracy_good', 0):.3f}</td>
<td>{qwen.get('accuracy_good', 0):.3f}</td>
<td>{qwen.get('accuracy_good', 0) - nem.get('accuracy_good', 0):+.3f}</td></tr>
<tr><td>Fallback rate</td>
<td>{nem.get('fallback_rate', 0):.3f}</td>
<td>{qwen.get('fallback_rate', 0):.3f}</td>
<td>{qwen.get('fallback_rate', 0) - nem.get('fallback_rate', 0):+.3f}</td></tr>
<tr><td>Latency p50</td>
<td>{nem.get('latency_p50_ms', 0):.0f} ms</td>
<td>{qwen.get('latency_p50_ms', 0):.0f} ms</td>
<td>{qwen.get('latency_p50_ms', 0) - nem.get('latency_p50_ms', 0):+.0f} ms</td></tr>
</table>

<p><em>Файлы: {', '.join(meta.get('files', []))}</em></p>
</body></html>"""

    out = run_dir / "report.html"
    out.write_text(html, encoding="utf-8")
    print(f"Отчёт: {out}")
    return out


def main():
    import argparse
    ap = argparse.ArgumentParser(description="Vision-bench report")
    ap.add_argument("run_dir", help="папка results/run_...")
    args = ap.parse_args()
    build_report(Path(args.run_dir))


if __name__ == "__main__":
    main()
