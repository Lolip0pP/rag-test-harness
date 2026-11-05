"""2.4: перефразирование вопросов ДРУГОЙ моделью + замер лексического
пересечения (нормализованный trigram Jaccard оригинал↔перефраз).

Запуск:  python -m generation.build_rephrased [--corpus v2]

Модель: REPHRASE_MODEL из .env, по умолчанию JUDGE_MODEL (≠ LLM-решателя,
чтобы перефраз не был «решением» той же модели). Результат пишется в
questions.db.json: q["rephrased"], q["rephrase_overlap"], q["rephrase_model"].
Для прогонов: python main.py --rephrased.
"""
import argparse
import json
import re
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import config  # noqa: E402

SYSTEM = ("Ты — редактор формулировок. Перефразируй вопрос другим словами, "
          "сохранив смысл, все числа/годы/единицы и вопросительную форму. "
          "Верни ТОЛЬКО JSON: {\"rephrased\": \"...\"} без пояснений.")


def _norm_trigrams(s: str) -> set:
    s = re.sub(r"\s+", " ", s.lower().strip())
    return {s[i:i + 3] for i in range(len(s) - 2)} if len(s) >= 3 else {s}


def lexical_overlap(a: str, b: str) -> float:
    """Trigram Jaccard (нормализация: lower, пробелы)."""
    ta, tb = _norm_trigrams(a), _norm_trigrams(b)
    if not ta or not tb:
        return 0.0
    return round(len(ta & tb) / len(ta | tb), 3)


def _extract_rephrased(text: str):
    """Последний валидный JSON-объект с осмысленным 'rephrased'.

    Thinking-модели (Qwen) сначала выводят цепочку рассуждений, где
    цитируют пример формата {\"rephrased\": \"...\"} — поэтому берём
    ПОСЛЕДНИЙ объект с len(value) > 15 (chat_json брал первый и ловил
    пример из промпта)."""
    dec = json.JSONDecoder()
    best = None
    for i, ch in enumerate(text):
        if ch != "{":
            continue
        try:
            obj, _ = dec.raw_decode(text[i:])
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict):
            v = obj.get("rephrased")
            if isinstance(v, str) and len(v.strip()) > 15:
                best = v.strip()
    return best


def _valid_rephrased(orig: str, cand: str) -> bool:
    """Контроль качества перефразы: не плейсхолдер, не оригинал,
    осмысленная длина, вопросительная форма, лексически близка
    (overlap в 0.05…0.95)."""
    if not cand or cand == orig:
        return False
    if len(cand) < 15:
        return False
    c2 = cand.rstrip()
    if "?" not in c2 or c2[-1] not in ("?", ".", "!"):
        return False
    o = lexical_overlap(orig, cand)
    return 0.05 <= o <= 0.95


def rephrase_one(model: str, q: dict, retries: int = 2) -> dict:
    from client.litellm import chat
    last = None
    for _ in range(retries + 1):
        try:
            text = chat(model, f"Перефразируй вопрос:\n{q['question']}",
                        system=SYSTEM, max_tokens=4000)
            cand = _extract_rephrased(text)
            if cand and _valid_rephrased(q["question"], cand):
                return {"rephrased": cand,
                        "rephrase_overlap": lexical_overlap(q["question"], cand)}
            last = f"не принят: {cand!r}"
        except Exception as e:
            last = str(e)
    raise RuntimeError(f"перефраз не удался: {last}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", default="v2", choices=["v1", "v2", "both"])
    ap.add_argument("--files", nargs="*", default=None)
    ap.add_argument("--workers", type=int, default=2)
    args = ap.parse_args()

    model = config.REPHRASE_MODEL or config.JUDGE_MODEL
    if model == config.LLM:
        raise SystemExit("REPHRASE_MODEL = LLM: нужен другой модельный профиль "
                         "(п. 2.4). Задайте REPHRASE_MODEL в .env.")

    db = json.loads(config.QUESTIONS_DB.read_text(encoding="utf-8"))
    tasks = []
    for fid, entry in db.items():
        if args.files and fid not in args.files:
            continue
        if args.corpus != "both" and entry.get("corpus", "v1") != args.corpus:
            continue
        for q in entry["questions"]:
            if not q.get("rephrased"):
                tasks.append((fid, q["question_id"], q))

    print(f"Перефраз: модель={model}, вопросов={len(tasks)}", flush=True)
    done, failed = 0, []
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(rephrase_one, model, q): (fid, qid)
                for fid, qid, q in tasks}
        for fut in as_completed(futs):
            fid, qid = futs[fut]
            try:
                res = fut.result()
                for q in db[fid]["questions"]:
                    if q["question_id"] == qid:
                        q.update(res)
                        q["rephrase_model"] = model
                done += 1
                print(f"  {done}/{len(tasks)} {fid}/{qid} "
                      f"overlap={res['rephrase_overlap']}  «{res['rephrased'][:70]}»",
                      flush=True)
            except Exception as e:
                failed.append((fid, qid, str(e)))
                print(f"  FAIL {fid}/{qid}: {e}", flush=True)

    config.QUESTIONS_DB.write_text(
        json.dumps(db, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nГотово: {done} перефразов, {len(failed)} ошибок.")
    if failed:
        sys.exit(1)


if __name__ == "__main__":
    main()
