"""Планировщик прогонов по таблице RUNS.md.

    python tools/grid_planner.py next     # следующий невыполненный прогон
    python tools/grid_planner.py status   # сводка по статусам
    python tools/grid_planner.py done R1  # пометить прогон выполненным (✔)
    python tools/grid_planner.py run R1   # помечено + показать команду

Статусы в таблице: ☐ не начат · ▶ идёт · ✔ готов · ✖ сбой.
"""
import re
import sys
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

ROOT = Path(__file__).resolve().parent.parent
RUNS_MD = ROOT / "RUNS.md"


def parse_runs() -> list:
    """-> [(line_idx, id, purpose, settings, command, status)]"""
    lines = RUNS_MD.read_text(encoding="utf-8").splitlines()
    out = []
    for i, ln in enumerate(lines):
        if not ln.startswith("|"):
            continue
        cells = [c.strip() for c in ln.strip("|").split("|")]
        if len(cells) < 7 or cells[0] in ("ID", "----") \
                or set(cells[0]) <= {"-"}:
            continue
        m = re.match(r"^(R\d+[a-z]?|G\d+|F\d+)$", cells[0])
        if not m:
            continue
        out.append({"line": i, "id": cells[0], "purpose": cells[1],
                    "settings": cells[2], "command": cells[3],
                    "status": cells[4]})
    return out


def set_status(run_id: str, status: str) -> None:
    lines = RUNS_MD.read_text(encoding="utf-8").splitlines()
    for i, ln in enumerate(lines):
        if ln.startswith("|") and ln.strip("|").split("|")[0].strip() == run_id:
            cells = ln.strip("|").split("|")
            cells[4] = f" {status} "
            lines[i] = "|" + "|".join(cells) + "|"
            break
    else:
        raise SystemExit(f"{run_id} не найден в RUNS.md")
    RUNS_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    cmd = sys.argv[1] if len(sys.argv) > 1 else "status"
    runs = parse_runs()
    if cmd == "status":
        for r in runs:
            print(f"{r['status']:2s} {r['id']:4s} {r['purpose'][:60]}")
        done = sum(1 for r in runs if r["status"].startswith("✔"))
        print(f"\nГотово {done}/{len(runs)}")
    elif cmd == "next":
        for r in runs:
            if not r["status"].startswith("✔"):
                print(f"Следующий прогон: {r['id']}: {r['purpose']}")
                print(f"  настройки: {r['settings']}")
                print(f"  сверка:  python tools/config_check.py {r['id']}")
                print(f"  команда: {r['command']}")
                return
        print("Все прогоны выполнены")
    elif cmd == "done":
        if len(sys.argv) != 3:
            raise SystemExit("usage: grid_planner.py done <ID>")
        set_status(sys.argv[2], "✔")
        print(f"{sys.argv[2]} помечен как ✔")
    elif cmd == "run":
        if len(sys.argv) != 3:
            raise SystemExit("usage: grid_planner.py run <ID>")
        rid = sys.argv[2]
        r = next((x for x in runs if x["id"] == rid), None)
        if not r:
            raise SystemExit(f"{rid} не найден")
        set_status(rid, "▶")
        print(f"{rid}: ▶ идёт")
        print(f"  1) python tools/config_check.py {rid}")
        print(f"  2) {r['command']}")
        print(f"  3) python tools/grid_planner.py done {rid}   (после успеха)")
    else:
        raise SystemExit("usage: grid_planner.py [status|next|done <ID>|run <ID>]")


if __name__ == "__main__":
    main()
