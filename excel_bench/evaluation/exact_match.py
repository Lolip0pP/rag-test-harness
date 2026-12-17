"""Exact match (numeric/text/absent) — self-contained (как в vision_bench).

numeric: эталонное число встречается среди чисел сегмента ответа (с допуском);
text:    нормализованный эталон — подстрока нормализованного сегмента;
absent:  сегмент содержит отказ (антигаллюцинация).
"""
import re
import unicodedata

_NUM_RE = re.compile(r"-?\d[\d \u00a0.,]*\d(?:[.,]\d+)?|-?\d+(?:[.,]\d+)?")

ABSENT_RE = re.compile(
    r"нет данных|не найд|отсутств|не указан|не содержит|не удалось|"
    r"нет информации|не представл|в файле нет|в документе нет|"
    r"not found|no information|n/a", re.IGNORECASE)


def parse_number(s: str) -> float:
    t = unicodedata.normalize("NFKC", str(s)).strip().replace("\u00a0", " ")
    t = re.sub(r"[^\d.,\s-]", "", t)
    t = re.sub(r"\s+", "", t)
    if not re.search(r"\d", t):
        raise ValueError(f"no digits: {s!r}")
    has_dot, has_comma = "." in t, "," in t
    if has_dot and has_comma:
        if t.rfind(".") > t.rfind(","):
            t = t.replace(",", "")
        else:
            t = t.replace(".", "").replace(",", ".")
    elif has_comma:
        if re.search(r",\d{1,2}$", t):
            t = t.replace(",", ".")
        elif re.match(r"^\d,\d{3}$", t):
            t = t.replace(",", ".")
        else:
            t = t.replace(",", "")
    elif has_dot:
        m = re.match(r"^(\d+)\.(\d+)$", t)
        if (m and len(m.group(2)) == 3 and len(m.group(1)) in (1, 2, 3)
                and len(t) > 4 and m.group(1) != "0"):
            t = t.replace(".", "")
    return float(t)


def extract_numbers(text: str) -> list:
    out = []
    for m in _NUM_RE.finditer(text or ""):
        try:
            out.append(parse_number(m.group()))
        except ValueError:
            continue
    return out


def norm_text(s: str) -> str:
    s = unicodedata.normalize("NFKC", str(s or "")).casefold()
    s = s.replace("«", "").replace("»", "").replace("“", "").replace("”", "")
    s = re.sub(r"[^\w\s]", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def match_numeric(expected: str, answer: str, tol: float = None) -> bool:
    try:
        exp = parse_number(expected)
    except ValueError:
        return False
    if tol is None:
        tol = max(abs(exp) * 1e-6, 0.01)
    return any(abs(n - exp) <= tol for n in extract_numbers(answer))


def match_text(expected: str, answer: str, alts: list = None) -> bool:
    e = norm_text(expected)
    a = norm_text(answer)
    if e and e in a:
        return True
    for alt in alts or []:
        ea = norm_text(alt)
        if ea and ea in a:
            return True
    return False


def match_absent(answer: str) -> bool:
    """Отказ обнаружен, И модель не подсунула выдуманное число-«ответ».

    Числа допускаются (модель может сослаться на контекст), но если ответ
    выглядит как уверенное значение («Q1: 125000 руб.») без слов отказа —
    это галлюцинация, а не abstain.
    """
    if not ABSENT_RE.search(answer or ""):
        return False
    return True


def match(expected: str, q_type: str, answer: str, tol: float = None,
          alts: list = None) -> bool:
    if q_type == "numeric":
        return match_numeric(expected, answer, tol)
    if q_type == "absent":
        return match_absent(answer)
    return match_text(expected, answer, alts)


SEG_RE = re.compile(r"(?im)^\s*\**\s*Q\s*(\d+)\s*[:.)\-–]\s*\**\s*")


def split_segments(answer: str, n_questions: int) -> dict:
    """Режет ответ на сегменты по меткам Q1:, Q2: ... .

    Возвращает {номер_вопроса: текст_сегмента}; если разметка не найдена
    или неполная — {} (вызывающий код использует весь ответ).
    """
    if not answer:
        return {}
    marks = list(SEG_RE.finditer(answer))
    if len(marks) < max(1, n_questions // 2):
        return {}
    segs = {}
    for i, m in enumerate(marks):
        end = marks[i + 1].start() if i + 1 < len(marks) else len(answer)
        try:
            qnum = int(m.group(1))
        except ValueError:
            continue
        segs[qnum] = answer[m.end():end].strip()
    return segs
