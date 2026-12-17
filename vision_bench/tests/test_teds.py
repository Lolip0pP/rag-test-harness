"""C1: TEDS для таблиц (evaluation/teds.py) + эталонные таблицы в БД.

TEDS = 1 - TreeEditDistance / max(|T1|, |T2|); 1.0 — идентичные таблицы.
"""
import json

from vision_bench.corpus import _v3_specs, _v31_specs
from vision_bench.evaluation.teds import (best_teds, extract_tables,
                                          parse_html_tables,
                                          parse_markdown_tables,
                                          teds_distance, teds_score)
from vision_bench.reference_tables import (collect_reference_tables,
                                           inject_reference_tables)

REF = [["Показатель", "2024", "2023"],
       ["Выручка", "1 234 567", "987 654"],
       ["EBITDA", "456 789", "345 678"]]


def _md_table(rows):
    head = "| " + " | ".join(rows[0]) + " |"
    sep = "|" + "---|" * len(rows[0])
    body = ["| " + " | ".join(r) + " |" for r in rows[1:]]
    return "\n".join([head, sep] + body)


# --- Парсинг ---------------------------------------------------------------

def test_parse_markdown_table():
    md = _md_table(REF) + "\n\nКакова выручка? 1 234 567"
    assert parse_markdown_tables(md) == [REF]


def test_parse_markdown_separators_and_prose():
    md = ("Вводный текст\n"
          "| A | B |\n|:---|---:|\n| 1 | 2 |\n"
          "| 3 | 4 |\nТекст после")
    assert parse_markdown_tables(md) == [[["A", "B"], ["1", "2"],
                                          ["3", "4"]]]


def test_parse_html_table():
    html = ("<table><tr><th>A</th><th>B</th></tr>"
            "<tr><td>1</td><td><b>2</b></td></tr></table>")
    assert parse_html_tables(html) == [[["A", "B"], ["1", "2"]]]


def test_parse_latex_tabular_nemotron_format():
    # реальный формат Nemotron (M-аудит): \begin{tabular} + \thead,
    # 4 строки — как в корпусе V3-S1
    tex = ("\\begin{tabular}{ccc}\n"
           "\\thead{Показатель} & \\thead{2024} & \\thead{2023}\\\\\n"
           "Выручка & 1 234 567 & 987 654\\\\\n"
           "EBITDA & 456 789 & 345 678\\\\\n"
           "Чистая прибыль & 234 567 & 123 456\\\\\n"
           "\\end{tabular}")
    from vision_bench.evaluation.teds import parse_latex_tables
    assert parse_latex_tables(tex) == [REF + [["Чистая прибыль", "234 567",
                                               "123 456"]]]


def test_extract_tables_includes_latex():
    tex = ("\\begin{tabular}{cc}\n"
           "Склад & Количество\\\\\nМосква & 12 345\\\\\nКазань & 6 789\\\\\n"
           "\\end{tabular}")
    tabs = extract_tables(tex)
    assert tabs == [[["Склад", "Количество"], ["Москва", "12 345"],
                     ["Казань", "6 789"]]]


def test_extract_tables_mixed_and_dedup():
    md = _md_table(REF) + "\n" + _md_table(REF)
    tabs = extract_tables(md)
    assert len(tabs) == 1  # дубль по содержимому убран


# --- TEDS -------------------------------------------------------------------

def test_teds_identical_is_one():
    assert teds_score(REF, REF) == 1.0


def test_teds_cell_changed_partial():
    pred = [row[:] for row in REF]
    pred[1][1] = "999 999"  # одна ячейка изменилась
    score = teds_score(REF, pred)
    assert 0.5 < score < 1.0


def test_teds_row_lost_worse_than_cell_changed():
    pred_cell = [row[:] for row in REF]
    pred_cell[1][1] = "999 999"
    pred_row = REF[:2]  # потеряна целая строка
    assert teds_score(REF, pred_row) < teds_score(REF, pred_cell)


def test_teds_structure_beats_nothing():
    # таблица с верной структурой, но «грязными» числами лучше отсутствия
    dirty = [["Показатель", "2024", "2023"],
             ["Выручка", "х", "у"],
             ["EBITDA", "х", "у"]]
    assert teds_score(REF, dirty) > 0.5
    assert teds_score(REF, []) == 0.0


def test_teds_distance_symmetric_consistent():
    pred = REF[:2]
    d1 = teds_distance(REF, pred)
    d2 = teds_distance(pred, REF)
    assert d1 == d2 > 0


def test_best_teds_max_over_extracted():
    md = (_md_table([["A", "B"], ["1", "2"]]) + "\n" + _md_table(REF))
    score = best_teds([REF], md)
    assert score == 1.0  # вторая таблица совпадает с эталоном


def test_best_teds_no_prediction_is_zero():
    assert best_teds([REF], "просто текст без таблиц") == 0.0


# --- Эталонные таблицы (reference_tables.py) --------------------------------

def test_collect_reference_tables_from_specs():
    refs = collect_reference_tables()
    # V3-S1 (2 таблицы на стр.1), S3, S5, S6, S7; S4/S8 — chart/text, нет
    assert set(refs) == {"V3-S1", "V3-S3", "V3-S5", "V3-S6", "V3-S7"}
    assert len(refs["V3-S1"]) == 2
    assert refs["V3-S1"][0]["page"] == 1
    assert refs["V3-S6"][0]["rows"] == [["Склад", "Количество"],
                                        ["Москва", "12 345"],
                                        ["Казань", "6 789"]]


def test_inject_reference_tables_merge_safe(tmp_path):
    db = {"V3-S1": {"spec_id": "V3-S1", "questions": []},
          "STMT-TB-1": {"spec_id": "STMT-TB-1", "questions": []}}
    inject_reference_tables(db)
    assert "tables" in db["V3-S1"]
    assert "tables" not in db["STMT-TB-1"]  # записи вне корпуса не тронуты


def test_inject_idempotent():
    db = {"V3-S1": {"spec_id": "V3-S1", "questions": []}}
    inject_reference_tables(db)
    before = json.dumps(db, sort_keys=True)
    inject_reference_tables(db)
    assert json.dumps(db, sort_keys=True) == before
