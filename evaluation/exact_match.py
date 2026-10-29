"""3a. Объективная метрика exact match (детерминированная, бесплатная).

Для вопросов с numeric/text expected. None — если метрика неприменима
(descriptive-вопросы, expected_type == 'none').
"""
import re
import unicodedata

_NUM_RE = re.compile(r"-?\d[\d\s.,]*\d(?:[.,]\d+)?|-?\d+(?:[.,]\d+)?")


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
        if re.search(r"\.\d{3}$", t) and t.count(".") == 1 and len(t) > 4:
            t = t.replace(".", "")  # '1.234' как тысячное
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
    try:
        exp = parse_number(expected)
    except ValueError:
        return False
    for n in extract_numbers(answer):
        tol = max(abs(exp) * 1e-6, 0.01)
        if abs(n - exp) <= tol:
            return True
    return False


def match_text(expected: str, answer: str) -> bool:
    e, a = norm_text(expected), norm_text(answer)
    if not e:
        return False
    if e in a:
        return True
    # частичное совпадение: все «ключевые» слова expected найдены в answer
    words = [w for w in e.split() if len(w) > 3]
    if not words:
        return e in a
    return sum(1 for w in words if w in a) >= max(1, int(len(words) * 0.7))


def exact(expected: str, expected_type: str, answer: str):
    """Возвращает 1/0 или None (неприменимо)."""
    if not expected or expected_type == "none" or not answer:
        return None
    if expected_type == "numeric":
        return 1 if match_numeric(expected, answer) else 0
    return 1 if match_text(expected, answer) else 0
