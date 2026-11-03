"""1.5: выборочная ручная валидация судьи (50 пар, κ судья↔человек).

Шаг 1 (выбрать пары):
    python tools/judge_audit.py results/run_YYYYmmdd_HHMMSS --n 50 --seed 42
    -> audit/audit_<run>.csv  (колонки human_verdict / human_notes пустые)

Шаг 2 (разметка): заполнить human_verdict одной из
    correct / partial / wrong / abstain  (пропустить строку — оставить пустым)

Шаг 3 (проверить κ):
    python tools/judge_audit.py --label audit/audit_<run>.csv
    Критерий: κ >= 0.7, иначе судья переписывается (план 1.5).
"""
import argparse
import csv
import json
import random
import sys
from collections import Counter
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

ROOT = Path(__file__).resolve().parent.parent
AUDIT_DIR = ROOT / "audit"
VERDICTS = ("correct", "partial", "wrong", "abstain")


def _load_rows(run_dir: Path) -> list:
    p = Path(run_dir) / "results.jsonl"
    return [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]


def sample(rows: list, n: int, seed: int) -> list:
    """Стратификация: не менее 25 % на each outcome (при наличии),
    остаток — случайный из оставшихся."""
    rng = random.Random(seed)
    by_out = {}
    for r in rows:
        by_out.setdefault(r.get("outcome") or "?", []).append(r)
    picked, pool = [], []
    quota = max(1, n // 4)
    for oc in ("correct", "wrong", "abstain", "partial"):
        grp = by_out.pop(oc, [])
        rng.shuffle(grp)
        picked.extend(grp[:quota])
        pool.extend(grp[quota:])
    for grp in by_out.values():
        pool.extend(grp)
    rng.shuffle(pool)
    picked.extend(pool[: max(0, n - len(picked))])
    picked = picked[:n]
    rng.shuffle(picked)
    return picked


def cmd_sample(run_dir: Path, n: int, seed: int) -> Path:
    rows = _load_rows(run_dir)
    picked = sample(rows, n, seed)
    out = AUDIT_DIR / f"audit_{run_dir.name}.csv"
    AUDIT_DIR.mkdir(exist_ok=True)
    cols = ["idx", "file_id", "question_id", "q_type", "mode",
            "question", "expected", "answer", "judge_verdict", "judge_reason",
            "human_verdict", "human_notes"]
    with open(out, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(cols)
        for i, r in enumerate(picked, 1):
            w.writerow([i, r.get("file_id"), r.get("question_id"),
                        r.get("q_type"), r.get("mode"),
                        (r.get("question") or "")[:500],
                        (r.get("expected") or "")[:500],
                        (r.get("answer") or "")[:2000],
                        r.get("judge_verdict"), r.get("judge_reason"),
                        "", ""])
    print(f"Выдано пар: {len(picked)} -> {out}")
    print("Заполните human_verdict (correct/partial/wrong/abstain), затем:")
    print(f"  python tools/judge_audit.py --label {out}")
    return out


def cohen_kappa(a: list, b: list) -> tuple:
    """Кокен κ по Nомурасу для категориальных оценок."""
    pairs = [(x, y) for x, y in zip(a, b) if x and y]
    if not pairs:
        return None, 0
    n = len(pairs)
    cats = sorted(set(pairs))
    obs = Counter(pairs)
    po = sum(c for (x, y), c in obs.items() if x == y) / n
    ra = Counter(x for x, _ in pairs)
    rb = Counter(y for _, y in pairs)
    pe = sum(ra[c] * rb[c] for c in cats) / (n * n)
    if pe >= 1.0:
        return 1.0 if po == 1.0 else 0.0, n
    return (po - pe) / (1.0 - pe), n


def cmd_label(label_file: Path) -> None:
    with open(label_file, encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    judge, human = [], []
    for r in rows:
        h = (r.get("human_verdict") or "").strip().lower()
        if h not in VERDICTS:
            continue
        j = (r.get("judge_verdict") or "").strip().lower()
        if j not in VERDICTS:
            print(f"пропуск #{r.get('idx')}: judge_verdict={j!r} некорректен")
            continue
        judge.append(j)
        human.append(h)
    if len(human) < 10:
        raise SystemExit(f"Размечено только {len(human)} пар — нужно >= 10")
    k, n = cohen_kappa(judge, human)
    agree = sum(1 for x, y in zip(judge, human) if x == y) / n
    print(f"Сравнено пар: {n}; сходимость: {agree:.3f}; κ (Cohen): {k:.3f}")
    dist = Counter(zip(judge, human))
    print("\nСовпадения по классам (judge -> human):")
    for (j, h), c in sorted(dist.items(), key=lambda kv: -kv[1]):
        mark = "  " if j == h else "✗ "
        print(f"  {mark}{j:8s} -> {h:8s}  {c}")
    if k >= 0.7:
        print("\n✔ κ >= 0.7 — судья принят (критерий плана 1.5)")
    else:
        print("\n✘ κ < 0.7 — судью нужно переписать/переконфигурировать (1.5)")
        sys.exit(1)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("run_dir", nargs="?", help="папка прогона (для --sample)")
    ap.add_argument("--label", help="размеченный CSV — посчитать κ")
    ap.add_argument("--n", type=int, default=50)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    if args.label:
        cmd_label(Path(args.label))
    elif args.run_dir:
        cmd_sample(Path(args.run_dir), args.n, args.seed)
    else:
        ap.error("укажите run_dir (выборка) или --label (проверка κ)")


if __name__ == "__main__":
    main()
