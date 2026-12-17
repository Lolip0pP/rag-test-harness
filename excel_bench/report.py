"""Отчёт excel_bench: markdown + HTML из results_manual/evaluation.json.

Запуск: python -m excel_bench.report [--dir results_manual]
Если evaluation.json нет — сначала выполнится evaluate автоматически.
"""
from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

BENCH_DIR = Path(__file__).resolve().parent
DEFAULT_RESULTS = BENCH_DIR / "results_manual"
SCENARIOS_PATH = BENCH_DIR / "scenarios.json"


def _fmt_acc(st: dict | None) -> str:
    if not st or not st.get("n_questions"):
        return "—"
    return f"{st['accuracy']:.2f} ({st['n_hits']}/{st['n_questions']})"


def build_report(results_dir: Path) -> tuple[Path, Path]:
    results_dir = Path(results_dir)
    eval_path = results_dir / "evaluation.json"
    if not eval_path.exists():
        from excel_bench.evaluation.evaluate import evaluate
        db = json.loads(SCENARIOS_PATH.read_text(encoding="utf-8"))
        evaluate(results_dir, db)
    ev = json.loads(eval_path.read_text(encoding="utf-8"))
    db = json.loads(SCENARIOS_PATH.read_text(encoding="utf-8"))
    titles = {sc["scenario_id"]: sc["title"] for sc in db["scenarios"]}
    cats = {sc["scenario_id"]: sc["category"] for sc in db["scenarios"]}

    approaches = ev["approaches"]
    scenarios = list(ev["by_scenario"].keys())
    meta = db.get("meta", {})
    ts = datetime.now().strftime("%Y-%m-%d %H:%M")

    md = [f"# Excel-bench: {meta.get('llm', '?')} — "
          f"{'+'.join(approaches)}", "",
          f"Отчёт: {ts} · выгрузок: {ev['n_exports']} · "
          f"truncate<={meta.get('truncate_limit_tokens')} tok · "
          f"full_context<={meta.get('full_context_limit_tokens')} tok", ""]

    md += ["## Итог по подходам", "",
           "| Подход | Accuracy | Вопросов |",
           "|---|---|---|"]
    for a in approaches:
        st = ev["by_approach"].get(a, {})
        md.append(f"| `{a}` | {st.get('accuracy', 0):.3f} | "
                  f"{st.get('n_hits', 0)}/{st.get('n_questions', 0)} |")
    md.append("")

    md += ["## Сценарий × подход", "",
           "| Сценарий | Категория | " + " | ".join(f"`{a}`" for a in approaches) + " |",
           "|---|---|" + "---|" * len(approaches)]
    for s in scenarios:
        row = [s, cats.get(s, ""),
               *[_fmt_acc(ev["by_scenario"][s].get(a)) for a in approaches]]
        md.append("| " + " | ".join(row) + " |")
    md.append("")

    md += ["## По вопросам", "",
           "| Вопрос | " + " | ".join(f"`{a}`" for a in approaches) + " |",
           "|---|" + "---|" * len(approaches)]
    for key, per in ev["by_question"].items():
        cells = [f"{per[a]:.2f}" if a in per else "—" for a in approaches]
        md.append(f"| {key} | " + " | ".join(cells) + " |")
    md.append("")

    misses = [d for d in ev["details"] if not d["hit"]]
    if misses:
        md += ["## Промахи", "",
               "| Сценарий | Вопрос | Подход | Прогон | Ожидалось | Ответ (фрагмент) |",
               "|---|---|---|---|---|---|"]
        for d in misses:
            snip = d["answer_snippet"].replace("|", chr(92) + "|").replace("\n", " ")
            md.append(f"| {d['scenario']} | {d['qid']} | `{d['approach']}` | "
                      f"{d['run']} | {d['expected']} | {snip} |")
        md.append("")
    if ev.get("skipped"):
        md += ["## Нераспознанные файлы (нарушено именование)", ""] + \
            [f"- `{p}`" for p in ev["skipped"]] + [""]

    # HTML
    def table(headers, rows):
        h = "".join(f"<th>{x}</th>" for x in headers)
        body = "".join("<tr>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>"
                       for r in rows)
        return f"<table><tr>{h}</tr>{body}</table>"

    html = ["<!DOCTYPE html><html><head><meta charset='utf-8'>",
            "<title>excel_bench report</title><style>",
            "body{font-family:system-ui,sans-serif;margin:2em;max-width:960px}",
            "table{border-collapse:collapse;margin:1em 0}",
            "th,td{border:1px solid #ccc;padding:6px 10px;text-align:left}",
            "th{background:#4472C4;color:white}",
            "</style></head><body>",
            f"<h1>Excel-bench: truncate_tool vs full_context</h1>",
            f"<p>{ts} · выгрузок: {ev['n_exports']} · LLM: {meta.get('llm','?')}</p>"]
    html.append("<h2>Итог по подходам</h2>")
    html.append(table(["Подход", "Accuracy", "Вопросов"],
                      [[f"<code>{a}</code>",
                        f"{ev['by_approach'].get(a, {}).get('accuracy', 0):.3f}",
                        f"{ev['by_approach'].get(a, {}).get('n_hits', 0)}/"
                        f"{ev['by_approach'].get(a, {}).get('n_questions', 0)}"]
                       for a in approaches]))
    html.append("<h2>Сценарий × подход</h2>")
    html.append(table(["Сценарий", "Категория"] + approaches,
                      [[s, cats.get(s, "")] +
                       [_fmt_acc(ev["by_scenario"][s].get(a)) for a in approaches]
                       for s in scenarios]))
    html.append("<h2>По вопросам</h2>")
    html.append(table(["Вопрос"] + approaches,
                      [[k] + [f"{v[a]:.2f}" if a in v else "—"
                              for a in approaches]
                       for k, v in ev["by_question"].items()]))
    if misses:
        html.append("<h2>Промахи</h2>")
        html.append(table(["Сценарий", "Вопрос", "Подход", "Прогон",
                           "Ожидалось", "Ответ"],
                          [[d['scenario'], d['qid'], f"<code>{d['approach']}</code>",
                            d['run'], d['expected'], d['answer_snippet']]
                           for d in misses]))
    html.append("</body></html>")

    md_path = results_dir / "report.md"
    html_path = results_dir / "report.html"
    md_path.write_text("\n".join(md), encoding="utf-8")
    html_path.write_text("\n".join(html), encoding="utf-8")
    print(f"Отчёт: {md_path}\n       {html_path}")
    return md_path, html_path


def main():
    import argparse
    ap = argparse.ArgumentParser(description="excel_bench report")
    ap.add_argument("--dir", default=str(DEFAULT_RESULTS))
    args = ap.parse_args()
    build_report(Path(args.dir))


if __name__ == "__main__":
    main()
