"""Exact match (numeric/text) -- переиспользуем логику из ../evaluation/exact_match.py.

Скопировано для self-contained'ности vision_bench (без импорта из RAG-харнесса).
"""
import re
import unicodedata

_NUM_RE = re.compile(r"-?\d[\d \u00a0.,]*\d(?:[.,]\d+)?|-?\d+(?:[.,]\d+)?")

# Простые дроби (A4d): "1/2", "3/4" — без окружения цифрами/разделителями,
# чтобы не склеивать даты вида 12/05/2024.
_FRAC_RE = re.compile(r"(?<![0-9.,])([0-9]{1,2})/([0-9]{1,2})(?![0-9.,])")

def parse_number(s: str) -> float:
    t = unicodedata.normalize("NFKC", str(s)).strip().replace("\u00a0", " ")
    # A4d: вульгарные дроби NFKC разворачивает в "1\u20442" (fraction slash);
    # приводим к "1/2" и считаем делением (иначе "\u00bd" -> "12").
    t = t.replace("\u2044", "/")
    m = re.match(r"^(-?[0-9]+)\s*/\s*([0-9]+)$", t)
    if m:
        den = int(m.group(2))
        return float(m.group(1)) / den if den else 0.0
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
    # A4d: NFKC разворачивает вульгарные дроби ("\u00bd" -> "1\u20442") и
    # fullwidth-цифры; fraction slash приводим к "/" — тогда дроби ловит
    # _FRAC_RE. Для остального текста NFKC безопасен.
    text = unicodedata.normalize("NFKC", text or "").replace("\u2044", "/")
    for m in _NUM_RE.finditer(text):
        try:
            out.append(parse_number(m.group()))
        except ValueError:
            continue
    # A4d: простые дроби ("1/2", "3/4") отдельным проходом
    for m in _FRAC_RE.finditer(text):
        den = int(m.group(2))
        if den:
            out.append(int(m.group(1)) / den)
    return out

def norm_text(s: str) -> str:
    s = unicodedata.normalize("NFKC", str(s or "")).casefold()
    s = s.replace("«", "").replace("»", "").replace("“", "").replace("”", "")
    # A4d: fraction slash U+2044 -> "/", иначе "\u00bd" склеится в "12"
    s = s.replace("\u2044", "/")
    s = re.sub(r"[^\w\s]", " ", s)
    return re.sub(r"\s+", " ", s).strip()

def match_numeric(expected: str, answer: str) -> bool:
    try:
        exp = parse_number(expected)
    except ValueError:
        return False
    nums = extract_numbers(answer or "")
    if not nums:
        return False
    target = nums[-1]
    tol = max(abs(exp) * 1e-6, 0.01)
    return abs(target - exp) <= tol

def match_text(expected: str, answer: str) -> bool:
    e, a = norm_text(expected), norm_text(answer)
    if not e:
        return False
    for m in re.finditer(re.escape(e), a):
        return True
    words = [w for w in e.split() if len(w) > 3]
    if words:
        found = sum(1 for w in words if w in a)
        if found >= max(1, int(len(words) * 0.7)):
            return True
    return False

def exact(expected: str, expected_type: str, answer: str):
    if not expected or expected_type == "none" or not answer:
        return None
    if expected_type == "numeric":
        return 1 if match_numeric(expected, answer) else 0
    return 1 if match_text(expected, answer) else 0
