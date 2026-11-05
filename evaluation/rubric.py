"""3c. Рубрика: агрегация exact (3a) + judge (3b) в composite-скор
и классификация исхода строки (фаза 0.1/0.2).

Классы исхода (outcome) — ровно один на строку:
  correct / wrong / abstain / error / timeout / out_of_context
Основная метрика accuracy_all считает ВСЁ, что не correct, как 0.
"""
import re

OBJECTIVE_TYPES = {"numeric", "factual"}
W_EXACT, W_JUDGE = 0.5, 0.5

CORRECT, WRONG, ABSTAIN = "correct", "wrong", "abstain"
ERROR, TIMEOUT, OUT_OF_CONTEXT = "error", "timeout", "out_of_context"

# Сигнатуры отказа в ответе (fallback, когда judge недоступен)
_ABSTAIN_RE = re.compile(
    r"(не\s+могу\s+(ответить|определить|установить|найти|указать)|"
    r"не\s+возможно\s+(точно\s+)?(определить|установить|ответить|дать\s+(точный\s+)?ответ)|"
    r"нет\s+информации|"
    r"информации\s+не\s*(достаточно|найдено|содержится|упоминается)|"
    r"(в\s+)?(документе|контексте|фрагментах|тексте)\s+"
    r"(нет|не\s+содержится|не\s+привед|отсутствует)"
    r"(\s+(информации|данных|сведений|ответа|значени))?"
    r"(\s+(о|об|про|касательно))\s*\S*|"
    r"отвечать\s+не\s+возможно|данных\s+недостаточно|"
    r"не\s+удалось\s+(определить|установить|найти|ответить)|"
    r"(ответ|данные|значени\w+|информация)\s+(отсутствует|отсутствуют)|"
    r"не\s+содержит\s+(информации|ответа|значени)|"
    r"(не\s+возможно\s+дать\s+ответ|не\s+возможно\s+определить))",
    re.IGNORECASE)


def _final_answer(answer: str) -> str:
    """Текст после ПОСЛЕДНЕГО маркера «Ответ:» (формат обязателен системным
    промптом, 1.4). Если маркера нет — весь ответ."""
    a = re.sub(r"\s+", " ", str(answer or "")).strip()
    m = list(re.finditer(r"(?:^|[\n.!?])\s*Ответ\s*:", a, re.IGNORECASE))
    if m:
        return a[m[-1].end():].strip()
    return a


# Скор по вердикту судьи (1.5: no_halluc из композита удалён)
VERDICT_SCORE = {"correct": 1.0, "pass": 1.0, "partial": 0.5,
                 "wrong": 0.0, "fail": 0.0, "abstain": 0.0}


def judge_avg(j: dict) -> float:
    """Скор судьи. При наличии verdict — по маппингу вердикта; иначе
    legacy (accuracy+completeness)/2, None-поля = 0 (фикс D1)."""
    v = str(j.get("verdict") or "").lower()
    if v in VERDICT_SCORE:
        return VERDICT_SCORE[v]
    return ((j.get("accuracy") or 0) + (j.get("completeness") or 0)) / 2


def composite(q_type: str, exact, j: dict) -> float:
    """exact: 0/1/None; j: результат llm_judge (может быть None)."""
    j = j or {}
    if j.get("verdict") == "error":
        j_score = None
    else:
        j_score = judge_avg(j)
    if q_type in OBJECTIVE_TYPES and exact is not None:
        if j_score is not None:
            return W_EXACT * exact + W_JUDGE * j_score
        return float(exact)  # judge недоступен — только объективная
    if j_score is not None:
        return j_score
    if exact is not None:
        return float(exact)
    return 0.0


def verdict(c: float, status: str, j: dict) -> str:
    if status in ("error",):
        return "error"
    if status == "out_of_context":
        return "out_of_context"
    if c >= 0.75:
        return "pass"
    if c >= 0.4:
        return "partial"
    return "fail"


def looks_abstain(answer: str) -> bool:
    """Эвристика отказа: ФИНАЛЬНЫЙ ответ (после последнего «Ответ:») явно
    говорит «не знаю / нет информации». Длинные финальные ответы —
    не чистый отказ (там, вероятно, что-то утверждается)."""
    a = _final_answer(answer)
    if not a:
        return True
    if len(a) > 300:
        return False
    return bool(_ABSTAIN_RE.search(a))


def classify(rec: dict, exact, j: dict) -> str:
    """Исход строки (один из six). rec: status/error/answer.
    j: результат судьи (None для не-ok)."""
    status = rec.get("status")
    if status == "error":
        err = str(rec.get("error") or "")
        return TIMEOUT if "timeout" in err.lower() else ERROR
    if status == "out_of_context":
        return OUT_OF_CONTEXT
    if status != "ok":
        return ERROR
    answer = rec.get("answer") or ""
    j = j or {}
    verdict_j = str(j.get("verdict") or "").lower()
    if verdict_j == "error":
        verdict_j = ""
    # 1) судья явно видит отказ
    if verdict_j == "abstain":
        return ABSTAIN
    # 2) точно верный: exact или вердикт судьи
    if exact == 1 or verdict_j in ("correct", "pass"):
        return CORRECT
    # 3) судья явно ошибся/частично — не correct
    if verdict_j in ("wrong", "fail", "partial"):
        return WRONG
    # 4) судья недоступен — эвристика отказа
    if looks_abstain(answer):
        return ABSTAIN
    return WRONG


def is_correct(outcome: str) -> int:
    return 1 if outcome == CORRECT else 0

