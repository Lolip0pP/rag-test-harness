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
    """Текст в картинке (PIL ImageDraw)."""
    from io import BytesIO
    from PIL import Image as PI, ImageDraw
    img = PI.new("RGB", (w, h), "white")
    d = ImageDraw.Draw(img)
    d.text((10, 10), text, fill="black", font=_font(14))
    buf = BytesIO()
    img.save(buf, format="PNG")
    return _img_flowable(buf, w, h)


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
        else:
            story.append(Paragraph(f"[график {fid}]", _BODY))
        story.extend(_filler(rng, n=1))
        story.append(Spacer(1, 8 * mm))
        questions.append({
            "fact_id": fid,
            "question_id": fid,
            "q_type": fact.get("q_type", "numeric"),
            "question": fact.get("question", ""),
            "expected": fact.get("expected", ""),
        })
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
    print("Генерация корпуса v3 (факты в картинках)...")
    db = build_corpus_v3()
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(db, ensure_ascii=False, indent=2),
                   encoding="utf-8")
    print(f"Готово: {out} ({len(db)} файлов, "
          f"{sum(len(v['questions']) for v in db.values())} вопросов)")


if __name__ == "__main__":
    main()

