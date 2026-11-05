"""1.2: Answerability-проверка по реальному извлечению OpenWebUI.

После загрузки каждого файла в OpenWebUI берём data.content (тот же текст,
который уходит в full_context и режется на чанки) и проверяем:
  (а) для direct-вопросов (numeric/factual) — эталон присутствует в
      data.content (нормализация чисел и пробелов);
  (б) для агрегаций (сумма/итого/средний/наибольш.../количество/доля) —
      источник (названия столбцов/термины из вопроса) присутствует, вопрос
      помечается requires_full_scan=True (RAG без full-скана не гарантирован).

Падение (exit 1) с отчётом, если хоть один вопрос не проходит.

Запуск:
    python tools/check_answerable.py                 # все файлы
    python tools/check_answerable.py --files PDF-S2 PDF-S3
    python tools/check_answerable.py --keep           # не удалять файлы после
"""
import argparse
import json
import re
import sys
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import config  # noqa: E402
from client.openwebui import OpenWebUI  # noqa: E402
from evaluation.exact_match import (extract_numbers, norm_text,  # noqa: E402
                                    parse_number)

AGG_RE = re.compile(
    r"(сумм[ауы]|итого|всего|средн[еийяо]|наибол|наимен|"
    r"количество|доля|максимум|минимум|общая)", re.IGNORECASE)
SKIP_TYPES = {"none"}


def _expected_type(q: dict) -> str:
    return q.get("expected_type") or ("numeric" if q.get("q_type") == "numeric"
                                      else "text")


def check_question(q: dict, content_norm: str, content: str) -> tuple:
    """-> (status, detail, requires_full_scan)."""
    et = _expected_type(q)
    if et in SKIP_TYPES:
        return "skip", "descriptive — ответ в тексте не требуется", False
    exp = q.get("expected")
    if exp is None:
        return "FAIL", "expected пуст в questions.db.json", False
    exp_s = str(exp)
    agg = bool(AGG_RE.search(q.get("question") or ""))
    if et == "numeric":
        try:
            e = parse_number(exp_s)
        except ValueError:
            return "FAIL", f"expected не число: {exp_s!r}", False
        hits = any(abs(n - e) <= max(abs(e) * 1e-6, 0.01)
                   for n in extract_numbers(content))
        if hits:
            if agg:
                return "ok-agg", "число в тексте; агрегация", True
            return "ok", "число найдено в data.content", False
        if agg:
            # для агрегации: ищем источник (столбцы из вопроса)
            words = [w for w in norm_text(q.get("question", "")).split()
                     if len(w) > 4]
            found = sum(1 for w in words if w in content_norm)
            if found >= max(1, len(words) // 3):
                return "ok-agg", (f"числа нет (вычисляется), источник есть; "
                                  f"requires_full_scan=True"), True
        return "FAIL", f"эталон {exp_s} не найден в data.content", False
    # text / factual
    e = norm_text(exp_s)
    if e in content_norm:
        st = "ok-agg" if agg else "ok"
        return st, "эталон найден в data.content", agg
    words = [w for w in e.split() if len(w) > 3]
    if words:
        found = sum(1 for w in words if w in content_norm)
        if found >= max(1, int(len(words) * 0.7)):
            return ("ok-agg" if agg else "ok"), "эталон найден (ключевые слова)", agg
    return "FAIL", f"эталон {exp_s!r} не найден в data.content", False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--files", nargs="*", default=None)
    ap.add_argument("--keep", action="store_true",
                    help="не удалять файлы из OpenWebUI после проверки")
    args = ap.parse_args()

    db = json.loads(config.QUESTIONS_DB.read_text(encoding="utf-8"))
    files = args.files or list(db)
    unknown = [f for f in files if f not in db]
    if unknown:
        raise SystemExit(f"Нет в {config.QUESTIONS_DB.name}: {unknown}")

    ow = OpenWebUI()
    results, fails = [], 0
    for fid in files:
        entry = db[fid]
        path = config.DOCS_DIR / entry["file"]
        if not path.exists():
            results.append((fid, "—", "—", "FAIL", f"файл не найден: {path}"))
            fails += 1
            continue
        print(f"=== {fid}: загрузка и индексация ===")
        file_id = ow.upload_file(path, name=entry["file"])
        w = ow.wait_indexed(file_id, timeout_s=config.INDEX_TIMEOUT_S, poll_s=3)
        if w["status"] != "ok":
            results.append((fid, "—", "—", "FAIL", f"индексация: {w['error']}"))
            fails += 1
            continue
        content = w.get("content") or ""
        # Длинные числа из PDF обрезаются по строке («900\n000 000») —
        # склеиваем для числового поиска (LLM при чтении такое «лечит»
        # сама; _NUM_RE намеренно не склеивает по переносам)
        content_num = re.sub(r"(?<=\d)\n(?=\d)", " ", content)
        content_norm = norm_text(content)
        for q in entry["questions"]:
            qid = q.get("question_id")
            try:
                status, detail, _ = check_question(q, content_norm, content_num)
            except Exception as e:
                status, detail = "FAIL", f"исключение: {e}"
            mark = {"ok": "OK", "ok-agg": "OK*", "skip": "—"}.get(status, "✘")
            print(f"  {mark:3s} {qid:20s} {q.get('q_type'):12s} {detail}")
            results.append((fid, qid, q.get("q_type"), status, detail))
            if status == "FAIL":
                fails += 1
        if not args.keep:
            ow.delete_file(file_id)

    print("\n=== Итог ===")
    n_fail = sum(1 for r in results if r[3] == "FAIL")
    n_ok = sum(1 for r in results if r[3].startswith("ok"))
    n_skip = sum(1 for r in results if r[3] == "skip")
    print(f"OK: {n_ok} (из них агрегации, requires_full_scan: "
          f"{sum(1 for r in results if r[3] == 'ok-agg')}), "
          f"skipped: {n_skip}, FAIL: {n_fail}")
    if n_fail:
        print("\nПровалились:")
        for r in results:
            if r[3] == "FAIL":
                print(f"  ✘ {r[0]}/{r[1]}: {r[4]}")
        raise SystemExit(1)
    print("Answerability: все вопросы проходят")


if __name__ == "__main__":
    main()
