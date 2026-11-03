"""Диагностика индексации OpenWebUI: загрузить файл, поллить статус,
видеть данные.error, при успехе — длину текста и число чанков.

    python tools/diag_index.py ground_truth/docs/XLSX-S3.xlsx
    python tools/diag_index.py ground_truth/docs/XLSX-S3.xlsx --keep
    python tools/diag_index.py --clean            # удалить файлы харнесса
    python tools/diag_index.py --list             # что сейчас в хранилище

Типичные находки:
  status=failed + data.error='Cannot connect to host litellm.ai.nestle.ru
  [Too many open files]'  -> ulimit nofile контейнера OpenWebUI; поднять
  --ulimit nofile=65536:65536 и рестарнуть контейнер.
  status=running бесконечно -> воркер эмбеддингов завис (обычно после того же).
"""
import argparse
import sys
import time
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import requests  # noqa: E402
from client.openwebui import OpenWebUI  # noqa: E402

HARNESS_PREFIXES = ("PDF-S", "XLSX-S")


def list_files(ow: OpenWebUI):
    r = requests.get(ow.url + "/api/v1/files/", headers=ow.headers, timeout=20)
    r.raise_for_status()
    items = r.json().get("items", [])
    print(f"В хранилище файлов: {len(items)}")
    for f in items:
        d = f.get("data") or {}
        print(f"  {f.get('filename')!s:45s} status={d.get('status')!s:10s} "
              f"content={len(d.get('content') or '')} с.  id={f.get('id')}")
        if d.get("error"):
            print(f"    error: {d.get('error')[:200]}")
    return items


def clean(ow: OpenWebUI):
    items = list_files(ow)
    n = 0
    for f in items:
        if (f.get("filename") or "").startswith(HARNESS_PREFIXES):
            print(f"удаляю {f.get('filename')}: {ow.delete_file(f['id'])}")
            n += 1
    print(f"удалено: {n}")


def diagnose(ow: OpenWebUI, path: Path, keep: bool) -> int:
    t0 = time.time()
    fid = ow.upload_file(path, name=path.name)
    print(f"file_id={fid}; ждём индексацию (poll 5 c)...")
    w = ow.wait_indexed(fid, timeout_s=900, poll_s=5)
    if w["status"] == "ok":
        content = w.get("content") or ""
        print(f"\n✔ индекс готов за {w['wait_s']:.1f} с")
        print(f"  content: {len(content)} симв.")
        print(f"  первые 200 симв.: {content[:200]!r}")
    else:
        print(f"\n✘ {w.get('error')}  (статус сервера: {w.get('last_status')})")
        if w.get("last_error"):
            print(f"  data.error: {w['last_error']}")
        keep = True  # доказательство не удаляем
    if keep:
        print(f"\nФайл сохранён (file_id={fid}); удалить: UI или --clean")
    else:
        print(f"\nудаляю {fid}: {ow.delete_file(fid)}")
    return 0 if w["status"] == "ok" else 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("file", nargs="?")
    ap.add_argument("--keep", action="store_true")
    ap.add_argument("--clean", action="store_true")
    ap.add_argument("--list", action="store_true")
    args = ap.parse_args()
    ow = OpenWebUI()
    if args.clean:
        clean(ow)
        return
    if args.list:
        list_files(ow)
        return
    if not args.file:
        ap.error("укажите файл или --clean / --list")
    p = Path(args.file)
    if not p.exists():
        raise SystemExit(f"файл не найден: {p}")
    sys.exit(diagnose(ow, p, args.keep))


if __name__ == "__main__":
    main()
