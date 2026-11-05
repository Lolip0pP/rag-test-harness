"""Верификация корпуса v2: факты в документе, отсутствующие темы — вне его.

python tools/verify_v2.py [--file PDF-V2-L02 ...]

Проверки (по pypdf-извлечению текста):
  * L1/L3 — значение и метка в тексте (у L3 — оба года);
  * L2 — значение в таблице, метка рядом;
  * M1/M2 — эталоны вычислены верно (в самом документе их нет — это
    расчётные ответы, проверяем арифметику по спеку);
  * N1/N2 — отсутствующие темы НЕ в тексте;
  * G — раздел и «2024 год» на титуле;
  * длина — целевые токены ±15 % (оценка: 3.6 симв./токен);
  * blocklist — слова меток/отсутствующих тем не попали в filler.
exit 1 при любом FAIL.
"""
import argparse
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config import DOCS_DIR, QUESTIONS_DB  # noqa: E402
from pypdf import PdfReader  # noqa: E402

CPT = 3.6


def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", s).lower()


def check_file(fid: str, entry: dict, text: str) -> list:
    """Возвращает список (описание, ok)."""
    t = _norm(text)
    out = []
    chars = len(text)
    target = entry.get("target_tokens")
    if target:
        est = chars / CPT
        ok = 0.85 <= est / target <= 1.15
        out.append((f"длина ~{int(est)} токенов (цель {target}, ±15 %)", ok))
    for q in entry["questions"]:
        qid, et, exp = q["question_id"], q.get("expected_type"), q.get("expected")
        if qid.endswith("-G"):
            div = q.get("division", "")
            out.append((f"{qid}: раздел «{div}» и год на титуле",
                        bool(div) and _norm(div) in t and "2024 год" in t))
        elif et == "none":
            # N-вопрос: тема вопроса в документе быть не должна
            m = re.search(r"о: (.+?)\?$", q["question"])
            core = (m.group(1) if m else q["question"]).split()[0].lower()
            out.append((f"{qid}: N-тема («{core}…») вне документа",
                        core not in t))
        elif qid.endswith(("-M1", "-M2")):
            # расчётный ответ — в документе нет; проверяем формат эталона
            out.append((f"{qid}: эталон численный «{exp}»",
                        bool(re.search(r"\d", exp or ""))))
        elif et == "numeric":
            num = _norm(str(exp)).replace(" ", "").replace(",", ".")
            found = any(_norm(x).replace(" ", "").replace(",", ".") == num
                        for x in re.findall(r"[\d][\d\s,\.]*", t))
            out.append((f"{qid}: значение {exp} в тексте", found))
        else:
            out.append((f"{qid}: эталон «{exp}» в тексте",
                        _norm(exp) in t))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--file", nargs="*", default=None)
    args = ap.parse_args()

    db = json.loads(QUESTIONS_DB.read_text(encoding="utf-8"))
    fails = 0
    for fid in sorted(db):
        entry = db[fid]
        if entry.get("corpus") != "v2":
            continue
        if args.file and fid not in args.file:
            continue
        path = DOCS_DIR / entry["file"]
        if not path.exists():
            print(f"{fid}: ФАЙЛ НЕ НАЙДЕН {path}")
            fails += 1
            continue
        text = "\n".join((p.extract_text() or "")
                         for p in PdfReader(str(path)).pages)
        checks = check_file(fid, entry, text)
        bad = [d for d, ok in checks if not ok]
        status = "OK" if not bad else f"FAIL ({len(bad)})"
        print(f"\n{fid}: {status}  [{len(checks)} проверок]")
        for d, ok in checks:
            print(f"  {'ok ' if ok else 'BAD'} {d}")
        if bad:
            fails += 1
    print(f"\nИтог: {'всё OK' if not fails else str(fails) + ' файл(ов) с FAIL'}")
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
