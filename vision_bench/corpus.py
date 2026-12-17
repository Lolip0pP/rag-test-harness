"""Генерация тестовых PDF с фактами в картинках (корпус v3).

Типы картинок: table (PIL), text (PIL), scan (PIL + шум). Filler без фактов.
"""
from __future__ import annotations
import json, random
from pathlib import Path
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import Image, Paragraph, SimpleDocTemplate, Spacer

DOCS_DIR = Path(__file__).resolve().parent.parent / "ground_truth" / "vision_docs"
QUESTIONS_DB = Path(__file__).resolve().parent.parent / "ground_truth" / "vision_questions.db.json"
_REPO_FONTS = Path(__file__).resolve().parent.parent / "generation" / "fonts"

# --- Кириллический шрифт для reportlab: 1) DejaVuSans из репозитория
#     (generation/fonts), 2) Arial из Windows, 3) fallback Helvetica
#     (base-14, БЕЗ кириллицы — вместо текста рисуются чёрные квадраты).
#     Первый успешно зарегистрированный шрифт побеждает. ---
_FONT_REG, _FONT_BOLD = "Helvetica", "Helvetica-Bold"
for _name, _path, _bold in (
    ("DejaVuSans", str(_REPO_FONTS / "DejaVuSans.ttf"), False),
    ("DejaVuSans-Bold", str(_REPO_FONTS / "DejaVuSans-Bold.ttf"), True),
    ("Arial", r"C:\Windows\Fonts\arial.ttf", False),
    ("ArialB", r"C:\Windows\Fonts\arialbd.ttf", True),
):
    try:
        pdfmetrics.registerFont(TTFont(_name, _path))
        if _bold and _FONT_BOLD == "Helvetica-Bold":
            _FONT_BOLD = _name
        elif not _bold and _FONT_REG == "Helvetica":
            _FONT_REG = _name
    except Exception:
        pass

_BASE = getSampleStyleSheet()
_TITLE = ParagraphStyle("title", parent=_BASE["Title"], fontName=_FONT_BOLD)
_H2 = ParagraphStyle("h2", fontName=_FONT_BOLD, fontSize=12,
                     leading=16, spaceBefore=10, spaceAfter=4)
_BODY = ParagraphStyle("body", parent=_BASE["Normal"], fontName=_FONT_REG)

FILLER = [
    "Настоящий отчёт подготовлен в соответствии с внутренними стандартами документирования.",
    "Показатели сформированы на основе данных бухгалтерского учёта и операционных отчётов.",
    "Все значения приведены в рублях, если не указано иное.",
    "Методология расчёта согласована со службой внутреннего контроля.",
    "Документ хранится в архиве компании в течение 5 лет.",
    "Подпись ответственного лица подтверждает достоверность данных.",
]


def _filler(rng, n=2):
    return [Paragraph(rng.choice(FILLER), _BODY) for _ in range(n)]


def _font(size=13, bold=False):
    from PIL import ImageFont
    import os
    candidates = [
        str(_REPO_FONTS / ("DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf")),
        "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf",
        "arialbd.ttf" if bold else "arial.ttf",
        "segoeui-bold.ttf" if bold else "segoeui.ttf",
    ]
    for name in candidates:
        try:
            return ImageFont.truetype(name, size)
        except (IOError, OSError):
            continue
    win = r"C:\Windows\Fonts"
    for name in ("tahoma.ttf", "verdana.ttf", "calibri.ttf", "times.ttf"):
        path = os.path.join(win, name)
        if os.path.exists(path):
            return ImageFont.truetype(path, size)
    return ImageFont.load_default()


def _img_flowable(buf, w, h):
    """reportlab Image из BytesIO."""
    buf.seek(0)
    return Image(buf, width=w, height=h)


def _table_img(rows):
    """Таблица через PIL (надёжнее reportlab Table)."""
    from io import BytesIO
    from PIL import Image as PI, ImageDraw
    n_cols = max(len(r) for r in rows)
    col_w = [max(len(str(r[c])) for r in rows if c < len(r)) * 14 + 20
             for c in range(n_cols)]
    row_h = 28
    w, h = sum(col_w) + 20, len(rows) * row_h + 10
    img = PI.new("RGB", (w, h), "white")
    d = ImageDraw.Draw(img)
    f_reg, f_bold = _font(13), _font(13, bold=True)
    y = 5
    for ri, row in enumerate(rows):
        x = 10
        for ci in range(n_cols):
            cw = col_w[ci]
            val = str(row[ci]) if ci < len(row) else ""
            if ri == 0:
                d.rectangle([x, y, x + cw, y + row_h], fill="#4472C4", outline="grey")
                d.text((x + 8, y + 7), val, fill="white", font=f_bold)
            else:
                bg = "#D9E1F2" if ri % 2 == 0 else "white"
                d.rectangle([x, y, x + cw, y + row_h], fill=bg, outline="grey")
                d.text((x + 8, y + 7), val, fill="black", font=f_reg)
            x += cw
        y += row_h
    buf = BytesIO()
    img.save(buf, format="PNG")
    return _img_flowable(buf, w, h)


def _text_img(text, w=400, h=200):
    """Текст в картинке (PIL ImageDraw) С ПЕРЕНОСАМИ (M7).

    Раньше длинные строки обрезались правым краем холста (S8: «…объём
    согласован» теряла хвост; вопрос становился неотечаемым ни для одной
    модели). Теперь текст переносится по словам по фактической ширине
    глифов (font.getlength), высота холста растёт под число строк."""
    from io import BytesIO
    from PIL import Image as PI, ImageDraw
    font = _font(14)
    # перенос по словам
    words = str(text).split()
    lines, cur = [], ""
    for word in words:
        probe = (cur + " " + word).strip()
        if font.getlength(probe) <= w - 20:
            cur = probe
        else:
            if cur:
                lines.append(cur)
            cur = word
    if cur:
        lines.append(cur)
    lines = lines or [""]
    need_h = max(h, 20 + len(lines) * 22 + 10)
    img = PI.new("RGB", (w, need_h), "white")
    d = ImageDraw.Draw(img)
    for i, line in enumerate(lines):
        d.text((10, 10 + i * 22), line, fill="black", font=font)
    buf = BytesIO()
    img.save(buf, format="PNG")
    return _img_flowable(buf, w, need_h)


def _scan_img(text, w=450, h=250):
    """Текст с шумом (симуляция скана)."""
    from io import BytesIO
    from PIL import Image as PI, ImageDraw
    import numpy as np
    img = PI.new("RGB", (w, h), (240, 240, 240))
    noise = np.random.randint(0, 30, (h, w, 3), dtype=np.uint8)
    img = PI.fromarray(np.clip(np.array(img).astype(np.int16) - noise, 0,
                               255).astype(np.uint8))
    d = ImageDraw.Draw(img)
    for i, line in enumerate(text.split("\n")[:8]):
        d.text((15 + (i % 2) * 3, 20 + i * 25), line, fill=(30, 30, 30),
               font=_font(12))
    buf = BytesIO()
    img.save(buf, format="PNG")
    return _img_flowable(buf, w, h)
def _chart_img(points, w=480, h=300):
    """Столбчатая диаграмма с подписанными значениями (PIL).

    points: [(label, value), ...]. Значения подписаны над столбцами —
    их можно извлечь без «оценки на глаз» (детерминированный exact match).
    """
    from io import BytesIO
    from PIL import Image as PI, ImageDraw
    img = PI.new("RGB", (w, h), "white")
    d = ImageDraw.Draw(img)
    f_reg, f_bold = _font(11), _font(11, bold=True)
    pad_l, pad_b, pad_t = 50, 40, 25
    max_v = max(v for _, v in points) or 1
    n = len(points)
    slot = (w - pad_l - 15) / n
    bar_w = slot * 0.55
    baseline = h - pad_b
    colors = ["#4472C4", "#ED7D31", "#70AD47", "#FFC000", "#7030A0"]
    for i, (label, val) in enumerate(points):
        x = pad_l + i * slot + (slot - bar_w) / 2
        bh = (baseline - pad_t) * (val / max_v)
        d.rectangle([x, baseline - bh, x + bar_w, baseline],
                    fill=colors[i % len(colors)])
        d.text((x, baseline - bh - 16), str(val), fill="black", font=f_bold)
        lbl = str(label)
        if len(lbl) > 10:
            lbl = lbl[:9] + "…"
        d.text((x, baseline + 6), lbl, fill="black", font=f_reg)
    d.line([pad_l, pad_t - 10, pad_l, baseline], fill="black", width=2)
    d.line([pad_l, baseline, w - 10, baseline], fill="black", width=2)
    buf = BytesIO()
    img.save(buf, format="PNG")
    return _img_flowable(buf, w, h)


# Категория контента (поле "category" в questions.db): явный override
# в факте, иначе — по типу картинки. image — фото/пиктограммы/инфографика.
FACT_TYPE_TO_CATEGORY = {
    "table": "table",
    "text": "text",
    "scan": "text",
    "chart": "chart",
    "image": "image",
}


def _category_for_fact(fact):
    if fact.get("category"):
        return fact["category"]
    return FACT_TYPE_TO_CATEGORY.get(fact.get("type", "table"), "image")


def generate_pdf_v3(spec_id, facts, out_path):
    """Генерирует PDF с фактами в картинках. Возвращает dict для questions.db."""
    rng = random.Random(spec_id)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    doc = SimpleDocTemplate(str(out_path), pagesize=A4,
                            title=f"Vision Test {spec_id}")
    story = [
        Paragraph(f"Тестовый документ {spec_id}", _TITLE),
        Spacer(1, 5 * mm),
        Paragraph("Факты представлены в виде картинок. "
                  "Отвечайте только по изображению.", _BODY),
        Spacer(1, 10 * mm),
    ]
    questions = []
    for i, fact in enumerate(facts):
        fid = fact.get("fact_id", f"F{i + 1}")
        ftype = fact.get("type", "table")
        story.append(Paragraph(f"Блок {i + 1}: {fid}", _H2))
        story.append(Spacer(1, 2 * mm))
        if ftype == "table":
            story.append(_table_img(fact.get("rows", [])))
        elif ftype == "text":
            story.append(_text_img(fact.get("text", "")))
        elif ftype == "scan":
            story.append(_scan_img(fact.get("text", "")))
        elif ftype == "chart":
            story.append(_chart_img(fact.get("points", [])))
        elif ftype == "image":
            story.append(_scan_img(fact.get("text", "")))
        else:
            story.append(Paragraph(f"[картинка {fid}]", _BODY))
        story.extend(_filler(rng, n=1))
        story.append(Spacer(1, 8 * mm))
        question = {
            "fact_id": fid,
            "question_id": fid,
            "q_type": fact.get("q_type", "numeric"),
            "question": fact.get("question", ""),
            "expected": fact.get("expected", ""),
            "category": _category_for_fact(fact),
        }
        if fact.get("page") is not None:
            question["page"] = fact["page"]  # M5: привязка к странице
        questions.append(question)
    doc.build(story)
    import pypdf
    n_pages = len(pypdf.PdfReader(str(out_path)).pages)
    return {"spec_id": spec_id, "file": out_path.name, "file_type": "pdf",
            "n_pages": n_pages, "questions": questions}


def _v3_specs():
    """Спецификации корпуса v3 (факты в картинках)."""
    return [
        {"id": "V3-S1", "facts": [
            {"fact_id": "S1-F1", "type": "table",
             "rows": [["Показатель", "2024", "2023"],
                      ["Выручка", "1 234 567", "987 654"],
                      ["EBITDA", "456 789", "345 678"],
                      ["Чистая прибыль", "234 567", "123 456"]],
             "question": "Какова выручка в 2024 году?",
             "expected": "1 234 567", "q_type": "numeric"},
            {"fact_id": "S1-F2", "type": "table",
             "rows": [["Показатель", "2024", "2023"],
                      ["Выручка", "1 234 567", "987 654"],
                      ["EBITDA", "456 789", "345 678"],
                      ["Чистая прибыль", "234 567", "123 456"]],
             "question": "Каков EBITDA в 2023 году?",
             "expected": "345 678", "q_type": "numeric"},
        ]},
        {"id": "V3-S2", "facts": [
            {"fact_id": "S2-F1", "type": "text",
             "text": "Код доступа к системе учёта: V3KX7291\nОтдел: Логистика",
             "question": "Каков код доступа к системе учёта?",
             "expected": "V3KX7291", "q_type": "text"},
            {"fact_id": "S2-F2", "type": "text",
             "text": "Количество сотрудников: 1 247\nСредняя зарплата: 87 500 руб.",
             "question": "Сколько сотрудников в компании?",
             "expected": "1 247", "q_type": "numeric"},
        ]},
        {"id": "V3-S3", "facts": [
            {"fact_id": "S3-F1", "type": "scan",
             "text": "Скан-копия отчёта\nВыручка Q1 2024: 456 789\nEBITDA Q1 2024: 123 456",
             "question": "Какова выручка в Q1 2024 (по скану)?",
             "expected": "456 789", "q_type": "numeric"},
            {"fact_id": "S3-F2", "type": "table",
             "rows": [["Регион", "Продажи", "Рост"],
                      ["Север", "234 567", "+12%"],
                      ["Юг", "345 678", "+8%"],
                      ["Центр", "456 789", "+15%"]],
             "question": "Каков рост продаж в Центральном регионе?",
             "expected": "+15%", "q_type": "text"},
        ]},
        {"id": "V3-S4", "facts": [
            {"fact_id": "S4-F1", "type": "chart", "page": 1,
             "points": [["Q1", 123], ["Q2", 187], ["Q3", 154], ["Q4", 209]],
             "question": "Каково значение показателя в Q4 (по графику)?",
             "expected": "209", "q_type": "numeric"},
            {"fact_id": "S4-F2", "type": "chart", "page": 2,
             "points": [["Север", 45], ["Юг", 78], ["Центр", 112]],
             "question": "Каково значение для региона Юг (по графику)?",
             "expected": "78", "q_type": "numeric"},
        ]},
    ]


def build_corpus_v3():
    """Генерирует весь корпус v3 и возвращает dict для questions.db.json."""
    db = {}
    for spec in _v3_specs():
        spec_id = spec["id"]
        result = generate_pdf_v3(spec_id, spec["facts"],
                                 DOCS_DIR / f"{spec_id}.pdf")
        db[spec_id] = result
        print(f"  {spec_id}: {result['n_pages']} стр., "
              f"{len(result['questions'])} вопросов")
    return db


def main():
    """CLI: python -m vision_bench.corpus"""
    import argparse
    ap = argparse.ArgumentParser(description="Генерация корпуса v3")
    ap.add_argument("--out", default=str(QUESTIONS_DB),
                    help="путь к questions.db.json")
    args = ap.parse_args()
    print("Генерация корпуса v3 + v3.1 (факты в картинках)...")
    db = build_corpus_v3()
    db.update(build_corpus_v31())
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    # MERGE, а не overwrite: сохраняем STMT-TB-1, EXT-* и прочие записи,
    # добавленные импортами (import_benchmark.py)
    if out.exists():
        existing = json.loads(out.read_text(encoding="utf-8"))
        existing.update(db)
        db = existing
    out.write_text(json.dumps(db, ensure_ascii=False, indent=2),
                   encoding="utf-8")
    print(f"Готово: {out} ({len(db)} файлов, "
          f"{sum(len(v['questions']) for v in db.values())} вопросов)")






# ==================================================================
# Корпус v3.1 (блок A4): сложная вёрстка и русская типографика
# ==================================================================

from reportlab.platypus import (BaseDocTemplate, Frame, PageTemplate,
                                FrameBreak)
from reportlab.lib.colors import Color

_SMALL = ParagraphStyle("small", parent=_BODY, fontSize=8, leading=11,
                        textColor=Color(0.35, 0.35, 0.35))


def _fit_to_width(flowable, max_w):
    """Масштабирует image-flowable под max_w (M7: в two_col колонка ~250pt,
    а картинки до 480px уезжали за край страницы и обрезались рендером)."""
    dw = getattr(flowable, "drawWidth", None)
    if dw and dw > max_w > 0:
        k = max_w / dw
        flowable.drawWidth = dw * k
        flowable.drawHeight = getattr(flowable, "drawHeight", 0) * k
    return flowable


def _decor_header_footer(canvas, doc):
    """A4b: колонтитулы (шапка + подвал с нумерацией)."""
    canvas.saveState()
    w, h = A4
    canvas.setFont(_FONT_REG, 8)
    canvas.setFillColorRGB(0.35, 0.35, 0.35)
    canvas.drawString(20 * mm, h - 12 * mm,
                      "Внутренний документ • Конфиденциально • Копирование запрещено")
    canvas.line(20 * mm, h - 14 * mm, w - 20 * mm, h - 14 * mm)
    canvas.line(20 * mm, 14 * mm, w - 20 * mm, 14 * mm)
    canvas.drawString(20 * mm, 10 * mm,
                      "ООО «Ромашка» — Отдел документооборота")
    canvas.drawRightString(w - 20 * mm, 10 * mm, f"Страница {doc.page}")
    canvas.restoreState()


def _decor_watermark_stamp(canvas, doc):
    """A4c: полупрозрачный водяной знак «КОПИЯ» + красный штамп «ДУБЛИКАТ»
    поверх фактов + колонтитулы (как в реальных корпоративных доках)."""
    _decor_header_footer(canvas, doc)
    w, h = A4
    canvas.saveState()
    canvas.setFillColor(Color(0.55, 0.55, 0.62, alpha=0.30))
    canvas.setFont(_FONT_BOLD, 72)
    canvas.translate(w / 2, h / 2)
    canvas.rotate(45)
    canvas.drawCentredString(0, 0, "КОПИЯ")
    canvas.restoreState()
    canvas.saveState()
    canvas.setFillColor(Color(0.75, 0.1, 0.1, alpha=0.55))
    canvas.setStrokeColor(Color(0.75, 0.1, 0.1, alpha=0.55))
    canvas.setFont(_FONT_BOLD, 16)
    canvas.translate(w - 55 * mm, h - 60 * mm)
    canvas.rotate(12)
    canvas.rect(-25 * mm, -8 * mm, 50 * mm, 14 * mm)
    canvas.drawCentredString(0, -3 * mm, "ДУБЛИКАТ № 27")
    canvas.restoreState()


def generate_pdf_v31(spec_id, facts, out_path, layout="plain"):
    """PDF сложной вёрстки (v3.1). Возвращает dict для questions.db.

    layout:
      plain     — однополотная страница (для типографики, A4d)
      two_col   — 2-колоночная страница (A4a)
      footnotes — колонтитулы + сноски внизу (A4b)
      watermark — водяной знак + штамп поверх фактов (A4c)
    """
    out_path.parent.mkdir(parents=True, exist_ok=True)
    rng = random.Random(spec_id)
    w, h = A4
    margin = 20 * mm
    doc = BaseDocTemplate(str(out_path), pagesize=A4,
                          title=f"Vision Test {spec_id}")
    img_max_w = w - 2 * margin  # максимум для картинок (M7)
    if layout == "two_col":
        col_w = (w - 2 * margin - 8 * mm) / 2
        img_max_w = col_w
        f1 = Frame(margin, margin, col_w, h - 2 * margin, id="col1")
        f2 = Frame(margin + col_w + 8 * mm, margin, col_w, h - 2 * margin,
                   id="col2")
        doc.addPageTemplates([PageTemplate(id="two", frames=[f1, f2])])
    else:
        def _noop(canvas, doc):  # BaseDocTemplate требует callable onPage
            pass

        decorator = {"footnotes": _decor_header_footer,
                     "watermark": _decor_watermark_stamp}.get(layout, _noop)
        f = Frame(margin, margin, w - 2 * margin, h - 2 * margin, id="body")
        doc.addPageTemplates([PageTemplate(id="one", frames=[f],
                                           onPage=decorator)])
    story = [Paragraph(f"Тестовый документ {spec_id}", _TITLE),
             Spacer(1, 5 * mm)]
    questions = []
    for i, fact in enumerate(facts):
        fid = fact.get("fact_id", f"F{i + 1}")
        ftype = fact.get("type", "table")
        story.append(Paragraph(f"Блок {i + 1}: {fid}", _H2))
        story.append(Spacer(1, 2 * mm))
        flowable = None
        if ftype == "table":
            flowable = _table_img(fact.get("rows", []))
        elif ftype in ("text", "image"):
            flowable = _text_img(fact.get("text", ""))
        elif ftype == "scan":
            flowable = _scan_img(fact.get("text", ""))
        elif ftype == "chart":
            flowable = _chart_img(fact.get("points", []))
        else:
            story.append(Paragraph(f"[картинка {fid}]", _BODY))
        if flowable is not None:
            story.append(_fit_to_width(flowable, img_max_w))
        story.extend(_filler(rng, n=1))
        story.append(Spacer(1, 6 * mm))
        if layout == "two_col" and i == len(facts) // 2 - 1:
            story.append(FrameBreak())
        question = {
            "fact_id": fid,
            "question_id": fid,
            "q_type": fact.get("q_type", "numeric"),
            "question": fact.get("question", ""),
            "expected": fact.get("expected", ""),
            "category": _category_for_fact(fact),
        }
        if fact.get("page") is not None:
            question["page"] = fact["page"]  # M5: привязка к странице
        questions.append(question)
    if layout == "footnotes":
        story.append(Spacer(1, 8 * mm))
        story.append(Paragraph(
            "<super>1</super> Данные приведены без учёта возвратов и "
            "корректировок прошлых периодов.", _SMALL))
        story.append(Paragraph(
            "<super>2</super> Суммы указаны в рублях по курсу ЦБ на дату "
            "документа.", _SMALL))
    doc.build(story)
    import pypdf
    n_pages = len(pypdf.PdfReader(str(out_path)).pages)
    return {"spec_id": spec_id, "file": out_path.name, "file_type": "pdf",
            "n_pages": n_pages, "questions": questions, "layout": layout}


def _v31_specs():
    """Спецификации корпуса v3.1: сложная вёрстка + типографика."""
    nbsp = "\u00a0"
    return [
        {"id": "V3-S5", "layout": "two_col", "facts": [
            {"fact_id": "S5-F1", "type": "text",
             "text": "Регистрационный номер сделки: 77-АБ-2024\n"
                     "Подразделение: Казначейство",
             "question": "Каков регистрационный номер сделки (левая колонка)?",
             "expected": "77-АБ-2024", "q_type": "text", "category": "text"},
            {"fact_id": "S5-F2", "type": "table",
             "rows": [["Контрагент", "Сумма, руб."],
                      ["ООО «Вектор»", "2 500 000"],
                      ["АО «Стрела»", "1 175 300"]],
             "question": "Какова сумма по ООО «Вектор» (правая колонка)?",
             "expected": "2 500 000", "q_type": "numeric",
             "category": "table"},
        ]},
        {"id": "V3-S6", "layout": "footnotes", "facts": [
            {"fact_id": "S6-F1", "type": "text",
             "text": "Номер накладной: 0098-Н/2024\nДата отгрузки: 14.03.2024",
             "question": "Каков номер накладной?",
             "expected": "0098-Н/2024", "q_type": "text", "category": "text"},
            {"fact_id": "S6-F2", "type": "table",
             "rows": [["Склад", "Количество"], ["Москва", "12 345"],
                      ["Казань", "6 789"]],
             "question": "Каково количество на складе в Москве (со сноской ¹)?",
             "expected": "12 345", "q_type": "numeric", "category": "table"},
        ]},
        {"id": "V3-S7", "layout": "watermark", "facts": [
            {"fact_id": "S7-F1", "type": "table",
             "rows": [["Показатель", "Значение"],
                      ["Остаток на счёте", "876 543"],
                      ["Заблокировано", "54 321"]],
             "question": "Каков остаток на счёте (под водяным знаком)?",
             "expected": "876 543", "q_type": "numeric", "category": "table"},
            {"fact_id": "S7-F2", "type": "text",
             "text": "Код партии: KOD-9931\nГодность: до 31.12.2026",
             "question": "Каков код партии?",
             "expected": "KOD-9931", "q_type": "text", "category": "text"},
        ]},
        {"id": "V3-S8", "layout": "plain", "facts": [
            {"fact_id": "S8-F1", "type": "text", "page": 1,
             "text": f"Годовой объём поставки — 1{nbsp}234{nbsp}567 шт. "
                     "(«объём указан без НДС»)",
             "question": "Каков годовой объём поставки (NBSP-разделители)?",
             "expected": f"1{nbsp}234{nbsp}567", "q_type": "numeric",
             "category": "text"},
            {"fact_id": "S8-F2", "type": "text", "page": 1,
             "text": "Скидка: ¼ цены; премия подрядчику: ½ квартального фонда",
             "question": "Какова скидка (дробь)?",
             "expected": "¼", "q_type": "text", "category": "text"},
            {"fact_id": "S8-F3", "type": "text", "page": 2,
             "text": "Статус: «приёмка-передача выполнена, объём согласован»",
             "question": "Каков статус (в кавычках-ёлочках)?",
             "expected": "приёмка-передача выполнена, объём согласован",
             "q_type": "text", "category": "text"},
        ]},
    ]


def build_corpus_v31(out_dir=None):
    """Генерирует корпус v3.1 и возвращает dict для questions.db.json."""
    docs_dir = Path(out_dir) if out_dir else DOCS_DIR
    db = {}
    for spec in _v31_specs():
        spec_id = spec["id"]
        result = generate_pdf_v31(spec_id, spec["facts"],
                                  docs_dir / f"{spec_id}.pdf",
                                  layout=spec["layout"])
        db[spec_id] = result
        print(f"  {spec_id} ({spec['layout']}): {result['n_pages']} стр., "
              f"{len(result['questions'])} вопросов")
    return db


if __name__ == "__main__":
    main()
