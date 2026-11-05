"""Спеки тестовых документов со seed-фактами.

Текущий корпус: **только PDF-S1..S6**.

XLSX-S1..S6 ЗААРХИВИРОВаны (решение 12.03.2026): пайплайн извлечения
Office-форматов в OpenWebUI зависит от spaCy-модели, которую контейнер
не может докачать без интернета, и от ulimit контейнера (Too many open
files). Код генератора (spec_xlsx.py, xlsx_generator.py) сохранён —
при появлении spaCy в образе раскомментировать импорт ниже.

Fact:
  label / value      — как факт встраивается в документ
  question / expected— вопрос и эталонный ответ (ground truth)
  expected_type      — numeric | text | none (descriptive)
  q_type             — numeric | factual | comparative | descriptive | multimodal
"""
from .common import COMPANY  # noqa: F401
from .spec_pdf import PDF_SPECS
# from .spec_xlsx import XLSX_SPECS  # АРХИВ: XLSX-S1..S6, см. docstring
# ALL_SPECS = PDF_SPECS + XLSX_SPECS
ALL_SPECS = PDF_SPECS
