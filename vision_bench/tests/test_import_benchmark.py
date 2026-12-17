"""Тесты чистых функций импортёра ParseBench (без сети)."""
import json

from vision_bench.import_benchmark import (
    SUBSETS, _page_from_pdf, _q_type, _row_facts, select_pages,
)


def test_subsets_category_mapping():
    m = dict(SUBSETS)
    assert m["chart.jsonl"] == "chart"
    assert m["table.jsonl"] == "table"
    assert m["text_content.jsonl"] == "text"
    assert m["text_formatting.jsonl"] == "text"
    assert m["layout.jsonl"] == "image"


def test_page_from_pdf():
    assert _page_from_pdf("docs/chart/doc_p101.pdf") == 101
    assert _page_from_pdf("docs/table/0000027_page1.pdf") == 1
    assert _page_from_pdf("docs/text/text_dense__baoutou.pdf") is None
    assert _page_from_pdf("") is None


def test_q_type():
    assert _q_type("209") == "numeric"
    assert _q_type("97%") == "numeric"
    assert _q_type("1 234 567") == "numeric"
    assert _q_type("ACME") == "text"


def test_row_facts_chart_data_point():
    row = {
        "pdf": "docs/chart/x_p101.pdf", "category": "chart",
        "type": "chart_data_point",
        "rule": json.dumps({"labels": ["IF", "193 UN Member States"],
                            "value": "0.8079"}),
        "page": None,
    }
    facts = _row_facts(row)
    assert len(facts) == 1
    assert facts[0]["expected"] == "0.8079"
    assert facts[0]["q_type"] == "numeric"
    assert "IF" in facts[0]["hint"]


def test_row_facts_missing_sentence():
    row = {
        "pdf": "docs/text/dense.pdf", "type": "missing_sentence_percent",
        "rule": json.dumps({"bag_of_sentence": {
            "Baotou is the largest city": 1, "x": 1}}),
    }
    facts = _row_facts(row)
    assert [f["expected"] for f in facts] == ["Baotou is the largest city"]
    assert all(f["q_type"] == "text" for f in facts)


def test_row_facts_is_title_and_layout():
    title = _row_facts({"type": "is_title",
                        "rule": json.dumps({"text": "BAOTOU 包头", "level": 1})})
    assert title[0]["expected"] == "BAOTOU 包头"
    layout = _row_facts({"type": "layout", "rule": json.dumps(
        {"content": {"text": "Meeting Notice", "type": "text"},
         "canonical_class": "Section"})})
    assert layout[0]["expected"] == "Meeting Notice"


def test_row_facts_table_from_html_cells():
    row = {
        "pdf": "docs/table/t_page1.pdf", "category": "table",
        "type": "expected_markdown", "rule": "{}",
        "expected_markdown": (
            "<table><tr><th>Base Rate</th><th>21 Day</th></tr>"
            "<tr><td>Overnight</td><td>4.32%</td></tr>"
            "<tr><td>30 Day</td><td>4,58</td></tr>"
            "<tr><td>Note</td><td>see annex</td></tr></table>"),
    }
    facts = _row_facts(row)
    vals = [f["expected"] for f in facts]
    assert "4.32%" in vals and "4,58" in vals
    assert all(f["q_type"] == "numeric" for f in facts)


def test_row_facts_generic_rule_value():
    row = {"type": "unknown_future_type",
           "rule": json.dumps({"value": "42"})}
    assert _row_facts(row)[0]["expected"] == "42"


def test_row_facts_empty_rule_no_crash():
    assert _row_facts({"type": "expected_markdown", "rule": "not-json",
                       "expected_markdown": ""}) == []


def test_select_pages_deterministic_and_stratified():
    buckets = {
        "chart": {f"docs/chart/p{i}.pdf": {"page": i, "facts": [{"expected": "1"}]}
                  for i in range(20)},
        "table": {f"docs/table/p{i}.pdf": {"page": 1, "facts": [{"expected": "2"}]}
                  for i in range(10)},
        "text": {},
        "image": {},
    }
    a = select_pages(buckets, per_category=5, seed=42)
    b = select_pages(buckets, per_category=5, seed=42)
    assert a == b  # детерминизм
    assert len(a["chart"]) == 5 and len(a["table"]) == 5
    assert a["text"] == []  # пустая категория не ломает выборку
    assert len(set(a["chart"])) == 5  # без дублей
