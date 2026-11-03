"""Сверка настроек OpenWebUI с требованиями прогона (RUNS.md).

    python tools/config_check.py G1

Запрашивает у сервера GET /api/v1/retrieval/config, сравнивает с
base+overrides из tools/run_configs.json и печатает расхождения:
поле | требуется | фактически. Exit 1, если есть расхождения —
поменять поля в UI OpenWebUI и повторить.

RAG-настройки экзогенны: харнесс НЕ передаёт их в запрос и НЕ меняет
их — только проверяет перед прогоном и фиксирует снимок в run_meta.json.
"""
import json
import sys
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from client.openwebui import OpenWebUI  # noqa: E402

CFG_FILE = Path(__file__).resolve().parent / "run_configs.json"


def norm(v) -> tuple:
    """Нормализация для сравнения: числа — float, остальное — lowercase."""
    if isinstance(v, bool):
        return ("bool", str(v).lower())
    try:
        return ("num", repr(float(v)))
    except (TypeError, ValueError):
        return ("str", str(v).strip().lower())


def expected_for(run_id: str, cfg: dict) -> dict:
    ov = cfg.get(run_id)
    if ov is None:
        raise SystemExit(f"{run_id}: конфигурация ещё не заполнена в "
                         f"run_configs.json (null) — уточните после осей")
    if "_copy" in ov:
        ov = cfg.get(ov["_copy"])
        if ov is None:
            raise SystemExit(f"{run_id}: _copy на незаполненный прогон")
    out = dict(cfg["base"])
    out.update(ov or {})
    return out


def main():
    if len(sys.argv) != 2:
        raise SystemExit("usage: python tools/config_check.py <RUN_ID>")
    run_id = sys.argv[1]
    cfg = json.loads(CFG_FILE.read_text(encoding="utf-8"))
    expected = expected_for(run_id, cfg)

    ow = OpenWebUI()
    live = ow.retrieval_config()
    if not live:
        raise SystemExit("Не удалось получить конфиг с OpenWebUI "
                         "(GET /api/v1/retrieval/config)")

    print(f"Прогон {run_id}: сверка с требованиями (base + overrides)")
    diffs = 0
    for field in sorted(expected):
        req, act = expected[field], live.get(field)
        mark = "OK" if norm(req) == norm(act) else "РАСХОДИТСЯ"
        if mark != "OK":
            diffs += 1
        print(f"  {mark:10s} {field:26s} требуется: {req!s:<12} "
              f"фактически: {act!s}")
    missing = [k for k in expected if k not in live]
    if missing:
        print(f"  Поля не найдены в конфиге сервера: {missing}")
    if diffs == 0 and not missing:
        print("\n✔ Конфиг совпадает — можно запускать прогон")
    else:
        print(f"\n✘ Расхождений: {diffs} — поменяйте поля в UI "
              "OpenWebUI (Admin → Settings → Documents) и повторите")
        raise SystemExit(1)


if __name__ == "__main__":
    main()
