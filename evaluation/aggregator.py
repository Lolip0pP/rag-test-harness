"""Агрегатор: results.jsonl -> единый DataFrame (polars) -> CSV + JSON.

Схема: file_id | file_type | file_size_mb | n_pages_or_rows | question_id |
q_type | mode | answer | expected | exact | accuracy | completeness |
no_halluc | verdict | composite | latency_ms | tokens_in | tokens_out | status
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import polars as pl  # noqa: E402

COLUMNS = [
    "file_id", "file_type", "file_size_mb", "n_pages_or_rows",
    "ctx_tokens", "token_method",
    "question_id", "q_type", "mode", "repeat", "answer", "expected",
    "exact", "accuracy", "completeness", "no_halluc",
    "judge_verdict", "judge_reason", "verdict", "composite", "outcome", "correct",
    "latency_ms", "tokens_in", "tokens_out", "prompt_tokens",
    "finish_reason", "context_hit", "status",
]


def load_jsonl(run_dir: Path) -> list:
    rows = []
    p = Path(run_dir) / "results.jsonl"
    with open(p, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def to_frame(rows: list) -> pl.DataFrame:
    recs = []
    for r in rows:
        recs.append({
            "file_id": r.get("file_id"),
            "file_type": r.get("file_type"),
            "file_size_mb": r.get("file_size_mb"),
            "n_pages_or_rows": r.get("n_pages_or_rows"),
            "ctx_tokens": r.get("ctx_tokens"),
            "token_method": r.get("token_method"),
            "question_id": r.get("question_id"),
            "q_type": r.get("q_type"),
            "mode": r.get("mode"),
            "repeat": r.get("repeat", 1),
            "answer": (r.get("answer") or "")[:5000],
            "expected": r.get("expected"),
            "exact": r.get("exact"),
            "accuracy": r.get("accuracy"),
            "completeness": r.get("completeness"),
            "no_halluc": r.get("no_halluc"),
            "judge_verdict": r.get("judge_verdict"),
            "judge_reason": (r.get("judge_reason") or "")[:300] or None,
            "verdict": r.get("verdict"),
            "composite": r.get("composite"),
            "outcome": r.get("outcome"),
            "correct": r.get("correct"),
            "latency_ms": r.get("latency_ms"),
            "tokens_in": r.get("tokens_in"),
            "tokens_out": r.get("tokens_out"),
            "prompt_tokens": r.get("prompt_tokens", r.get("tokens_in")),
            "finish_reason": r.get("finish_reason"),
            "context_hit": r.get("context_hit"),
            "status": r.get("status"),
        })
    return pl.DataFrame(recs, schema=COLUMNS)


def save(run_dir: Path, df: pl.DataFrame):
    run_dir = Path(run_dir)
    df.write_csv(run_dir / f"{run_dir.name}.csv")
    # JSON: полные записи для ручного аудита
    with open(run_dir / "results.jsonl", encoding="utf-8") as f:
        full = [json.loads(l) for l in f if l.strip()]
    (run_dir / f"{run_dir.name}.json").write_text(
        json.dumps(full, ensure_ascii=False, indent=2), encoding="utf-8")
    return run_dir / f"{run_dir.name}.csv", run_dir / f"{run_dir.name}.json"
