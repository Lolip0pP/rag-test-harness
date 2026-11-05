"""3a. Объективная метрика exact match (детерминированная, бесплатная).

Для вопросов с numeric/text expected. None — если метрика неприменима
(descriptive-вопросы, expected_type == 'none').
"""
import re
import unicodedata

# Внутренние разделители числа — пробел/nbsp (разряды "89 345 670"),
# но НЕ перевод строки: иначе табличные числа на соседних строках
# ("2024\n0,874") склеиваются в одно огромное число.
_NUM_RE = re.compile(r"-?\d[\d \u00a0.,]*\d(?:[.,]\d+)?|-?\d+(?:[.,]\d+)?")


def parse_number(s: str) -> float:
    """'1 245 678,90' / '1,245,678.90' / '1245678' / '68,5' -> float."""
    t = unicodedata.normalize("NFKC", str(s)).strip().replace("\u00a0", " ")
    t = re.sub(r"[^\d.,\s-]", "", t)
    t = re.sub(r"\s+", "", t)
    if not re.search(r"\d", t):
        raise ValueError(f"no digits: {s!r}")
    has_dot, has_comma = "." in t, "," in t
    if has_dot and has_comma:
        # последний встретившийся разделитель — десятичный
        if t.rfind(".") > t.rfind(","):
            t = t.replace(",", "")
        else:
            t = t.replace(".", "").replace(",", ".")
    elif has_comma:
        # '1,234' (тыс.) vs '12,5' (десятичная): запятая в конце с 1-2 цифрами
        if re.search(r",\d{1,2}$", t):
            t = t.replace(",", ".")
        elif re.match(r"^\d,\d{3}$", t):
            # '0,874' — десятичная (короткая целая часть)
            t = t.replace(",", ".")
        else:
            t = t.replace(",", "")
    elif has_dot:
        m = re.match(r"^(\d+)\.(\d+)$", t)
        if (m and len(m.group(2)) == 3 and len(m.group(1)) in (1, 2, 3)
                and len(t) > 4 and m.group(1) != "0"):
            t = t.replace(".", "")  # '1.234' как тысячное (но '0.874' — десятичное)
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


def match_numeric(expected: str, answer: str) -> bool:
    """Сравниваем с ИТОГОВЫМ числом ответа (1.4): число после последнего
    маркера «Ответ:» (если есть), иначе последнее число ответа. Любое
    «промелькнувшее» совпадение в тексте не считается верным ответом.
    """
    try:
        exp = parse_number(expected)
    except ValueError:
        return False
    target = _final_number(answer)
    if target is None:
        return False
    tol = max(abs(exp) * 1e-6, 0.01)
    return abs(target - exp) <= tol


_ANSWER_MARK = re.compile(r"(?:ответ|answer)\s*[:\-–]\s*", re.IGNORECASE)


def _final_number(answer: str):
    """Итоговое число: последнее число после последнего маркера «Ответ:»,
    иначе последнее число всего ответа."""
    marks = list(_ANSWER_MARK.finditer(answer or ""))
    seg = answer[marks[-1].end():] if marks else answer
    for n in reversed(extract_numbers(seg)):
        return n
    if marks:
        # маркер есть, но после него нет числа — берём последнее целиком
        nums = extract_numbers(answer)
        return nums[-1] if nums else None
    return None


NEGATION_HINTS = (" нет", "нет ", "не ", "нея", "отсутствует",
                  "не существует", "не содержит", "не указано",
                  "no ", "not ", "absent", "does not", "no answer")



def _is_negated(a: str, start: int, end: int) -> bool:
    """Есть ли отрицание в окне перед/вокруг вхождения (в нормализованном
    тексте, где за отрицательными частицами стоит пробел)."""
    window = a[max(0, start - 25):end + 40]
    return any(h in window for h in NEGATION_HINTS)


def _is_enumeration(answer: str) -> bool:
    """Перечисление всех вариантов: ≥3 сегмента, разделённых , ; / (слэш),
    или ≥4 сегмента по «и/а/а также»."""
    segs = re.split(r"[,;/;]", answer)
    if len([s for s in segs if s.strip()]) >= 3:
        return True
    if len(re.findall(r"\s(?:и|а|а также)\s", answer)) >= 3:
        return True
    return False


def _found(a: str, w: str) -> bool:
    """Слово найдено в НЕ-отрицательном контексте хотя бы в одном месте."""
    hits = [m.start() for m in re.finditer(re.escape(w), a)]
    return any(not _is_negated(a, h, h + len(w)) for h in hits)


def match_text(expected: str, answer: str) -> bool:
    e, a = norm_text(expected), norm_text(answer)
    if not e:
        return False
    # перечисление всех вариантов — штраф (1.4): короткий expected внутри
    # перечисления не считается ответом (кроме списочного expected с запятыми)
    expected_is_list = "," in e or ";" in e
    if _is_enumeration(answer) and not expected_is_list:
        return False
    # 1) прямое вхождение (без отрицания рядом)
    for m in re.finditer(re.escape(e), a):
        if not _is_negated(a, m.start(), m.end()):
            return True
    # 2) ключевые слова: большинство найдено вне отрицания
    words = [w for w in e.split() if len(w) > 3]
    if words:
        if sum(1 for w in words if _found(a, w)) >= max(1, int(len(words) * 0.7)):
            return True
    return False


def exact(expected: str, expected_type: str, answer: str):
    """Возвращает 1/0 или None (неприменимо)."""
    if not expected or expected_type == "none" or not answer:
        return None
    if expected_type == "numeric":
        return 1 if match_numeric(expected, answer) else 0
    return 1 if match_text(expected, answer) else 0
