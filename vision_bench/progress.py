"""Прогресс активного прогона vision_bench (M12).

Использование (из корня репо):
    python -m vision_bench.progress            # последний run_*
    python -m vision_bench.progress run_20261217_200000
Показывает: записи по моделям / ожидаемый итог, ошибок/таймаутов,
последнюю обработанную страницу, ETA по текущей скорости.
"""
from __future__ import annotations

import json
import sys
import time
from collections import Counter
from pathlib import Path

RESULTS_DIR = Path(__file__).resolve().parent / "results"


def _latest_run_dir() -> Path:
    runs = sorted(RESULTS_DIR.glob("run_*"))
    if not runs:
        raise SystemExit("Нет прогонов в vision_bench/results/")
    return runs[-1]


def _expected_total(run_dir: Path) -> int:
    meta = run_dir / "run_meta.json"
    if not meta.exists():
        return 0
    m = json.loads(meta.read_text(encoding="utf-8"))
    n_files = len(m.get("files") or [])
    # страницы берём из уже отрендеренных папок (точнее n_pages из БД)
    db_path = Path(__file__).resolve().parent.parent / "ground_truth" / \
        "vision_questions.db.json"
    db = json.loads(db_path.read_text(encoding="utf-8"))
    n_pages = sum(int(db[f].get("n_pages", 1)) for f in (m.get("files") or [])
                  if f in db)
    if m.get("max_pages"):
        n_pages = sum(min(int(m["max_pages"]), int(db[f].get("n_pages", 1)))
                      for f in (m.get("files") or []) if f in db)
    return n_pages * len(m.get("models") or ["nemotron", "qwen"])


def main():
    run_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else _latest_run_dir()
    jsonl = run_dir / "results.jsonl"
    if not jsonl.exists():
        raise SystemExit(f"Нет {jsonl} — прогон ещё не начал писать записи")
    counts = Counter()
    statuses = Counter()
    last_line = ""
    mtime = jsonl.stat().st_mtime
    for line in jsonl.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            r = json.loads(line)
        except json.JSONDecodeError:
            continue
        counts[r.get("model", "?")] += 1
        statuses[r.get("status", "?")] += 1
        last_line = (f"{r.get('file_id')} p{r.get('page')} dpi{r.get('dpi')} "
                     f"{r.get('model')} -> {r.get('status')} "
                     f"{r.get('latency_ms', 0):.0f} ms")
    total = sum(counts.values())
    expected = _expected_total(run_dir)
    age = time.time() - mtime
    print(f"Run:    {run_dir.name}")
    print(f"Итого:  {total} / ~{expected} записей ({total / max(expected, 1) * 100:.1f}%)")
    for model, n in sorted(counts.items()):
        print(f"  {model:16s} {n}")
    bad = {s: n for s, n in statuses.items() if s != "ok"}
    print(f"Статусы: {dict(statuses)}" + (f"  <-- НЕ ok: {bad}" if bad else ""))
    print(f"Последняя запись: {last_line}")
    print(f"Возраст последней записи: {age:.0f} с"
          + ("  <-- похоже, прогон остановился" if age > 600 else ""))


if __name__ == "__main__":
    main()