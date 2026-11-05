"""BM25-диагностика: показывает, почему «гибрид» OpenWebUI вредит на русском.

OpenWebUI v0.11.4 (backend/open_webui/retrieval/utils.py) строит BM25 так:
    BM25Okapi([text.split() for text in bm25_texts])
    get_top_n(query.split(), docs, n=k)
т.е. токенизация = разбивка по пробелам: БЕЗ lower(), БЕЗ удаления
пунктуации, БЕЗ стемминга. BM25 — точное совпадение токенов, поэтому
каждый токен вопроса, который в таком виде отсутствует в документе, —
«мёртвый» (не даёт никакого вклада, зато шумит через TF/IDF).

Прогон:
    python tools/bm25_probe.py            # весь корпус
    python tools/bm25_probe.py PDF-S5     # один файл

Метрика: покрытие — доля уникальных «существенных» токенов вопроса
(длина >= 2, без стоп-слов), встречающихся в тексте файла ПОД СТРОКУ.
Сравниваем схему OpenWebUI (как есть) и «нормальную» (lower + пунктуация).
"""
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import json  # noqa: E402

import config  # noqa: E402

STOP = set("""и в на не но или а то что это с по от до у за при над под
между через после перед из для к от об он она они они они его её их
мы вы я ты как если когда куда где здесь там так очень больше меньше
руб шт год мес""".split())
PUNCT = re.compile(r"[^\w\s-]", re.UNICODE)


def tokens_owui(text: str) -> list:
    """Токенизация OpenWebUI: split() как есть (case-sensitive,
    пунктуация приклеена)."""
    return [t for t in text.split() if len(t) >= 2 and t.lower() not in STOP]


def tokens_norm(text: str) -> list:
    """Нормальная токенизация: lower + без пунктуации."""
    t = PUNCT.sub(" ", text.lower())
    return [x for x in t.split() if len(x) >= 2 and x not in STOP]


def coverage(q_tokens: list, doc_tokens: set) -> float:
    if not q_tokens:
        return 0.0
    hits = sum(1 for t in set(q_tokens) if t in doc_tokens)
    return hits / len(set(q_tokens))


def main():
    only = sys.argv[1:] or None
    db = json.loads(config.QUESTIONS_DB.read_text(encoding="utf-8"))
    from pypdf import PdfReader

    tot = {"owui": 0.0, "norm": 0.0, "n": 0}
    for fid, fdata in db.items():
        if only and fid not in only:
            continue
        path = config.DOCS_DIR / f"{fid}.pdf"
        if not path.exists():
            continue
        text = "\n".join((p.extract_text() or "")
                         for p in PdfReader(str(path)).pages)
        doc_owui = set(t.lower() for t in text.split())  # корпус case-insensitive
        doc_norm = set(PUNCT.sub(" ", text.lower()).split())
        rows = []
        for q in fdata["questions"]:
            qtext = q["question"]
            c_raw = coverage(tokens_owui(qtext),
                             {t for t in text.split() if len(t) >= 2})
            c_norm = coverage(tokens_norm(qtext), doc_norm)
            rows.append((q["question_id"], c_raw, c_norm))
            tot["owui"] += c_raw
            tot["norm"] += c_norm
            tot["n"] += 1
        rows.sort(key=lambda r: r[1])
        print(f"\n=== {fid} (текст {len(text):,} симв.) ===")
        print(f"{'вопрос':16s} {'OWUI (как есть)':>18s} {'норм. (lower+пункт.)':>24s}")
        for qid, c_raw, c_norm in rows:
            print(f"{qid:16s} {c_raw:18.0%} {c_norm:24.0%}")
    if tot["n"]:
        print(f"\nИТОГО по {tot['n']} вопросам: покрытие OWUI={tot['owui']/tot['n']:.0%}, "
              f"нормальное={tot['norm']/tot['n']:.0%}")
        print("OWUI-покрытие — доля токенов вопроса, совпадающих с документом "
              "ПОД СТРОКУ (case-sensitive, с пунктуацией); всё остальное — "
              "мёртвые токены для BM25.")


if __name__ == "__main__":
    main()