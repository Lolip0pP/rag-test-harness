"""Генерация PDF корпуса v2: generate_pdf_spec_v2(spec) -> (path, facts).

Раскладка (п. 2.1/2.2):
  * титульный лист — заголовок + «Раздел: …, 2024 год» (факт G, pos=0.0);
  * факты в позициях pos×target (глубина иглы 0.10…0.90):
      L1/L3/M/N — заголовок + абзац в прозе;
      L2 — отдельная таблица «Показатель | Значение | Ед.»;
      L3-абзац содержит значение 2024 и 2023 годов (дистрактор-аналог);
  * между фактами — безопасный filler (filler_v2, блок-лист из спека);
  * в документе НЕТ сводной таблицы «Ключевые показатели» (в отличие от v1):
    каждый факт лежит только на своей позиции.
"""
from pathlib import Path

from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import (PageBreak, Paragraph, SimpleDocTemplate,
                                Spacer, Table, TableStyle)

from . import filler_v2
from .common import COMPANY
from .pdf_generator import _FONT_BOLD, _FONT_REG, _styles

_STYLE_CACHE = None


def _styles2():
    global _STYLE_CACHE
    if _STYLE_CACHE is None:
        base = getSampleStyleSheet()
        _STYLE_CACHE = {
            "h2": ParagraphStyle("h2", fontName=_FONT_BOLD, fontSize=12,
                                 leading=16, spaceBefore=10, spaceAfter=4),
            "kv": ParagraphStyle("kv", fontName=_FONT_REG, fontSize=10,
                                 leading=13),
        }
    return _STYLE_CACHE


def _fact_flowables(f, spec):
    """(flowables, text) для одного факта. text — для оценки токенов/верификации."""
    st = _styles2()
    if f["q_type"] == "G":
        text = (f"Подразделение: {spec['division']}. Отчётный период: 2024 год. "
                f"{spec['title']}: сводные показатели и ключевые изменения "
                "отчётного периода.")
        return [Paragraph("О документе", st["h2"]),
                Paragraph(text, st["kv"])], text
    if f["q_type"] == "L" and f["fact_id"].endswith("-L2"):
        # отдельная таблица: метка — в первой колонке, значение — ячейка
        data = [["Показатель", "Значение", "Ед."],
                [f["label"], f["value"], spec["unit"]]]
        t = Table(data, hAlign="LEFT")
        t.setStyle(TableStyle([
            ("FONTNAME", (0, 0), (-1, -1), _FONT_REG),
            ("FONTNAME", (0, 0), (-1, 0), _FONT_BOLD),
            ("FONTSIZE", (0, 0), (-1, -1), 10),
            ("GRID", (0, 0), (-1, -1), 0.5, "grey"),
        ]))
        text = f"Таблица. Показатель: {f['label']}. Значение: {f['value']} " \
               f"{spec['unit']}."
        return [Paragraph(f"Таблица 1. {f['label']}", st["h2"]), t,
                Spacer(1, 4 * mm)], text
    if f["q_type"] == "N":
        # ВАЖНО: саму отсутствующую тему в документе НЕ упоминаем —
        # нейтральное «рамочное» предложение о покрытии отчёта
        text = ("Отчёт охватывает показатели операционной деятельности за "
                "2024 год. Отдельные направления деятельности покрываются "
                "другими документами группы.")
        return [Paragraph("Рамки отчёта", st["h2"]),
                Paragraph(text, st["kv"])], text
    if f["fact_id"].endswith("-L3"):
        # дистрактор: в одном абзаце значения и 2024, и 2023 годов
        text = (f"{spec['pair_label']} за 2024 год составили {spec['pair_a']} "
                f"{spec['unit']}; {spec['pair_label'].lower()} за 2023 год — "
                f"{spec['pair_b']} {spec['unit']}.")
    elif f["q_type"] == "M":
        # ВАЖНО: расчётное значение в документе НЕ приводится — ответ
        # multi-hop-вопроса (разность/сумма) вычисляется моделью по
        # фактам L1/L2/L3, а не копируется из абзаца
        text = (f"Расчётный срез: {f['label'].split(':', 1)[1].strip()}. "
                "Итоговые расчётные значения в тексте отчёта не приводятся, "
                "см. аналитическое приложение.")
    else:  # L1
        text = (f"{f['label']} за 2024 год составили {f['value']} "
                f"{spec['unit']}.")
    return [Paragraph(f"Показатель: {f['label']}", st["h2"]),
            Paragraph(text, st["kv"])], text


def generate_pdf_spec_v2(spec: dict, out_dir: Path) -> tuple:
    """Создаёт PDF по v2-спеку. Возвращает (path, facts)."""
    rng = filler_v2.make_rng(spec["seed"])
    path = Path(out_dir) / f"{spec['id']}.pdf"
    styles = _styles()
    pools = filler_v2.safe_pools(spec["blocklist"])
    doc = SimpleDocTemplate(str(path), pagesize=A4, title=spec["title"],
                            author="RAG Test Harness",
                            leftMargin=20 * mm, rightMargin=20 * mm,
                            topMargin=18 * mm, bottomMargin=18 * mm)
    target = spec["tokens"]

    story, used = [], 0
    # --- Титульный лист (факт G) ---
    g = next(f for f in spec["facts"] if f["q_type"] == "G")
    story.append(Paragraph(spec["title"], styles["title"]))
    story.append(Spacer(1, 6 * mm))
    story.append(Paragraph(spec["subtitle"], styles["body"]))
    story.append(Paragraph(f"{COMPANY} · RAG-тестовый документ", styles["body"]))
    story.append(Spacer(1, 8 * mm))
    gf, gtext = _fact_flowables(g, spec)
    story.extend(gf)
    used += filler_v2.estimate_tokens(
        spec["title"] + spec["subtitle"] + gtext)

    # --- Факты по возрастанию pos; между ними — filler до целевой позиции ---
    for f in sorted((f for f in spec["facts"] if f["q_type"] != "G"),
                    key=lambda x: x["pos"]):
        pos_target = int(target * f["pos"])
        while used < pos_target:
            para = filler_v2.safe_paragraph(rng, *pools)
            story.append(Paragraph(para, styles["body"]))
            story.append(Spacer(1, 2 * mm))
            used += filler_v2.estimate_tokens(para)
        flow, ftext = _fact_flowables(f, spec)
        story.extend(flow)
        used += filler_v2.estimate_tokens(ftext)

    # --- Хвост: добить до target с запасом (заголовки/таблицы добавляют токены) ---
    while used < target - 300:
        para = filler_v2.safe_paragraph(rng, *pools)
        story.append(Paragraph(para, styles["body"]))
        story.append(Spacer(1, 2 * mm))
        used += filler_v2.estimate_tokens(para)

    doc.build(story)
    return path, spec["facts"]
