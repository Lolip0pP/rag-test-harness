"""C1: TEDS — Tree-Edit-Distance Similarity для таблиц.

Закрывает СТРУКТУРУ таблицы, а не только числа (exact match): сколько
строк/колонок потеряно, не «склеились» ли ячейки, сохранены ли заголовки.
Метрика из PubTabNet (Zhong et al., 2020): оба дерева — table > tbody >
tr > td (текст ячейки — «атрибут» узла td):

    TEDS = 1 - TreeEditDistance(T_ref, T_pred) / max(|T_ref|, |T_pred|)

1.0 — идентичные таблицы, 0.0 — непохожие. Оценка детерминированная,
без внешних зависимостей: специализированный точный TED для фиксированной
структуры таблицы table > tbody > tr > td (ограничение «td не переезжает
между строками» — многочлен, см. ниже).

Извлечение таблиц из markdown ответа: pipe-таблицы (`| a | b |` с
сепаратором `---`), HTML (`<table>…</table>`, td/th) и LaTeX
`\begin{tabular}` — родной формат таблиц Nemotron (все табличные
страницы A6-b возвращены именно им).
"""
from __future__ import annotations

import re

# --- Извлечение таблиц из markdown/HTML ответа ----------------------------

_MD_SEP_RE = re.compile(r"^\s*\|?\s*:?-{2,}[-:|\s]*\|?\s*$")
_MD_ROW_RE = re.compile(r"^\s*\|.*\|\s*$")
_HTML_TABLE_RE = re.compile(r"<table\b.*?</table>", re.DOTALL | re.IGNORECASE)
_HTML_ROW_RE = re.compile(r"<tr\b.*?</tr>", re.DOTALL | re.IGNORECASE)
_HTML_CELL_RE = re.compile(r"<t[hd]\b.*?</t[hd]>", re.DOTALL | re.IGNORECASE)
_TAG_RE = re.compile(r"<[^>]+>")
# LaTeX tabular — родной формат таблиц Nemotron (M-аудит: все табличные
# страницы A6-b возвращены \begin{tabular}).
_TABULAR_RE = re.compile(r"\\begin\{tabular\}\{[^{}]*\}(.*?)\\end\{tabular\}",
                         re.DOTALL)
_THEAD_RE = re.compile(r"\\thead\{([^{}]*)\}")
_RULE_RE = re.compile(r"^\s*\\(?:hline|toprule|midrule|bottomrule)\s*$")
_LETTER_CMD_RE = re.compile(r"\\[a-zA-Z]+\*?")


def _clean_cell(s: str) -> str:
    return re.sub(r"\s+", " ", _TAG_RE.sub("", s or "")).strip()


def _parse_md_row(line: str) -> list:
    parts = line.strip().strip("|").split("|")
    return [_clean_cell(p) for p in parts]


def parse_markdown_tables(text: str) -> list:
    """Pipe-таблицы из markdown -> [таблица], таблица = [строка] = [ячейка].

    Сепараторная строка (`|---|---|`) распознаётся и исключается.
    Граница таблицы — пустая строка ИЛИ смена числа колонок (модели
    часто выдают смежные таблицы без пустой строки между ними).
    """
    tables, cur = [], []
    for line in (text or "").splitlines():
        if _MD_ROW_RE.match(line):
            if _MD_SEP_RE.match(line):
                continue  # разделитель заголовка
            row = _parse_md_row(line)
            if cur and len(row) != len(cur[-1]):
                # смена числа колонок = новая таблица
                if len(cur) >= 2:
                    tables.append(cur)
                cur = []
            cur.append(row)
        else:
            if len(cur) >= 2:  # как минимум шапка + одна строка
                tables.append(cur)
            cur = []
    if len(cur) >= 2:
        tables.append(cur)
    return tables


def parse_html_tables(text: str) -> list:
    """HTML-таблицы (<table>) -> [таблица], ячейки td/th (теги счищены)."""
    out = []
    for tbl in _HTML_TABLE_RE.findall(text or ""):
        rows = []
        for row in _HTML_ROW_RE.findall(tbl):
            cells = [_clean_cell(c) for c in _HTML_CELL_RE.findall(row)]
            if cells:
                rows.append(cells)
        if len(rows) >= 2:
            out.append(rows)
    return out


def _clean_latex_cell(s: str) -> str:
    s = _THEAD_RE.sub(r"\1", s or "")      # \thead{X} -> X
    s = _LETTER_CMD_RE.sub(" ", s)          # \textbf, \centering, ...
    s = s.replace("\\&", "&").replace("\\\\", "")
    return re.sub(r"\s+", " ", s).strip()


def parse_latex_tables(text: str) -> list:
    """LaTeX \\begin{tabular} -> [таблица]; строки по \\\\, ячейки по &.
    \\thead{} разворачивается, \\hline/\\toprule/\\midrule/\\bottomrule
    и прочие команды счищаются."""
    out = []
    for body in _TABULAR_RE.findall(text or ""):
        rows = []
        for raw in re.split(r"\\\\", body):
            line = raw.strip()
            if not line or _RULE_RE.match(line):
                continue
            cells = [_clean_latex_cell(c) for c in line.split("&")]
            cells = [c for c in cells if c != ""]
            if cells:
                rows.append(cells)
        if len(rows) >= 2:
            out.append(rows)
    return out


def extract_tables(text: str) -> list:
    """Все таблицы ответа (markdown + HTML + LaTeX tabular), без дублей."""
    seen, out = set(), []
    for rows in (parse_markdown_tables(text) + parse_html_tables(text)
                 + parse_latex_tables(text)):
        key = tuple(tuple(r) for r in rows)
        if key not in seen:
            seen.add(key)
            out.append(rows)
    return out


# --- Деревья и tree edit distance ------------------------------------------
#
# Дерево таблицы фиксировано: table > tbody > tr > td (текст ячейки —
# «атрибут» узла td). Теги table/tbody/tr у обеих сторон совпадают по
# построению; содержательное сравнение — выравнивание строк и ячеек.
# Специализированный ТОЧНЫЙ TED с ограничением «td-узлы не переезжают
# между строками» (для таблиц это соответствует реальным ошибкам
# извлечения: потеря/склейка строк, потеря/искажение ячеек):
#   * удалить/вставить строку стоит 1 (tr) + её ячейки;
#   * выровнять две строки — редакционное расстояние между
#     последовательностями ячеек (замена 0 при равенстве текста, 1 иначе).
# Это многочлен O(R^2) по строкам и O(C^2) по ячейкам внутри строки.

def _seq_dist(xs: list, ys: list) -> int:
    """Редакционное расстояние между последовательностями ячеек-листьев."""
    prev = list(range(len(ys) + 1))
    for i, x in enumerate(xs, 1):
        cur = [i]
        for j, y in enumerate(ys, 1):
            cur.append(min(prev[j] + 1,            # удалить x
                           cur[j - 1] + 1,         # вставить y
                           prev[j - 1] + (0 if x == y else 1)))
        prev = cur
    return prev[-1]


def _row_cost(row: list) -> int:
    return 1 + len(row)  # tr + ячейки


def teds_distance(ref_rows: list, pred_rows: list) -> int:
    """Tree edit distance между двумя таблицами ([строка][ячейка])."""
    n, m = len(ref_rows), len(pred_rows)
    dp = [[0] * (m + 1) for _ in range(n + 1)]
    for j in range(m - 1, -1, -1):  # ref исчерпан — вставить остаток pred
        dp[n][j] = dp[n][j + 1] + _row_cost(pred_rows[j])
    for i in range(n - 1, -1, -1):
        dp[i][m] = dp[i + 1][m] + _row_cost(ref_rows[i])  # удалить остаток ref
        for j in range(m - 1, -1, -1):
            dp[i][j] = min(
                _row_cost(ref_rows[i]) + dp[i + 1][j],    # удалить строку
                _row_cost(pred_rows[j]) + dp[i][j + 1],   # вставить строку
                _seq_dist(ref_rows[i], pred_rows[j]) + dp[i + 1][j + 1],
            )
    return dp[0][0]


def _tree_size(rows: list) -> int:
    """Число узлов дерева: table + tbody + по строке (tr) + ячейки (td)."""
    return 2 + sum(_row_cost(r) for r in rows)


def teds_score(ref_rows: list, pred_rows: list) -> float:
    """TEDS в [0, 1]: 1.0 — идентичны; нормализация — max размеров."""
    if not ref_rows or not pred_rows:
        return 0.0
    d = teds_distance(ref_rows, pred_rows)
    denom = max(_tree_size(ref_rows), _tree_size(pred_rows))
    return max(0.0, 1.0 - d / denom)


def best_teds(ref_tables: list, answer_md: str) -> float:
    """Лучший TEDS: эталонные таблицы страницы против всех таблиц,
    извлечённых из markdown ответа (модель может вернуть таблицу
    частями/несколько — берём максимум похожести)."""
    preds = extract_tables(answer_md or "")
    if not ref_tables or not preds:
        return 0.0
    return max(teds_score(ref, pred)
               for ref in ref_tables for pred in preds)
