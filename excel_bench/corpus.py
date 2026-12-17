"""Генератор корпуса excel_bench.

Создаёт:
  excel_bench/files/*.xlsx        — тестовые файлы
  excel_bench/files/M5_VOLPAK_SI_troubleshooting.xlsx — реальный неструктурированный
                    документ (переносится из корня репо при первом запуске)
  excel_bench/scenarios.json      — ground truth (вопросы + эталоны)
  excel_bench/prompts/prompts.md  — промпты для ручного прогона в OpenWebUI
  excel_bench/prompts/<SCEN>.txt  — промпт каждого сценария отдельным файлом

Запуск: python -m excel_bench.corpus

Детерминировано: без random; данные — фиксированные арифметические
последовательности, эталоны считает код и пишет в scenarios.json.
"""
from __future__ import annotations

import json
import shutil
import statistics
from pathlib import Path

import openpyxl
from openpyxl.styles import Font
from openpyxl.utils import get_column_letter

BASE_DIR = Path(__file__).resolve().parent.parent   # корень репо
BENCH_DIR = Path(__file__).resolve().parent
FILES_DIR = BENCH_DIR / "files"
PROMPTS_DIR = BENCH_DIR / "prompts"
SCENARIOS_PATH = BENCH_DIR / "scenarios.json"

VOLPAK_SRC = BASE_DIR / ("Копия NRU.VOR - I - PD1363.4 - Инструкция по поиску "
                         "и устранению неполадок на машине Volpak SI.xlsx")
VOLPAK_DST = FILES_DIR / "M5_VOLPAK_SI_troubleshooting.xlsx"

ELASTICITY_SRC = BASE_DIR / "Для Эластичности W39-W44.xlsx"
ELASTICITY_DST = FILES_DIR / "M6_elasticity_W39-W44.xlsx"

# Цель по токенам (из README): M6 — один файл >190k; A6 — каждый срез <190k,
# суммарно >190k. Оценка: ~3.5 символа на токен.
TOK_PER_CHAR = 3.5
FULL_CONTEXT_LIMIT = 200_000
# A6: 2 файла, каждый <190k, суммарно >190k. Срезы РАЗНОЙ длины по строкам,
# чтобы вопрос «в каком больше строк» был однозначным (A=4000 > B=3000).
# Оценка: ~150 символов/строку → A ≈ 600k симв. ≈ 171k ток. (<190k),
# B ≈ 450k симв. ≈ 129k ток. (<190k), суммарно ≈ 300k ток. (>190k).
A6_ROWS_A = 4000
A6_ROWS_B = 3000

APPROACHES = ["truncate_tool", "full_context"]


# ---------------------------------------------------------------- helpers ---

def _header(ws, headers, row=1):
    for c, h in enumerate(headers, 1):
        cell = ws.cell(row=row, column=c, value=h)
        cell.font = Font(bold=True)


def _autowidth(ws, max_w=42):
    for col in ws.columns:
        letter = get_column_letter(col[0].column)
        length = max((len(str(c.value)) for c in col if c.value is not None),
                     default=8)
        ws.column_dimensions[letter].width = min(max(length + 2, 10), max_w)


def _save(wb, name: str) -> Path:
    FILES_DIR.mkdir(parents=True, exist_ok=True)
    p = FILES_DIR / name
    wb.save(p)
    return p


def _move_volpak() -> str:
    if VOLPAK_DST.exists():
        return "уже на месте"
    if VOLPAK_SRC.exists():
        shutil.move(str(VOLPAK_SRC), str(VOLPAK_DST))
        return "перемещён из корня репо"
    return "ОТСУТСТВУЕТ (и в корне, и в files/) — вопросы M5 останутся в БД, "


def _move_elasticity() -> str:
    if ELASTICITY_DST.exists():
        return "уже на месте"
    if ELASTICITY_SRC.exists():
        shutil.move(str(ELASTICITY_SRC), str(ELASTICITY_DST))
        return "перемещён из корня репо"
    return "ОТСУТСТВУЕТ (и в корне, и в files/) — вопросы M6/A6 останутся без файла"


# ------------------------------------------------------------------ M1 ------

def build_m1():
    """Маленький структурированный файл, 1 лист: карточка компании."""
    rows = [
        ("Название компании", "ООО «Меридиан Плюс»", ""),
        ("ИНН", "7712345678", ""),
        ("Год основания", 2008, ""),
        ("Выручка 2025", 8432190500, "руб."),
        ("EBITDA 2025", 1204553800, "руб."),
        ("Чистая прибыль 2025", 587320400, "руб."),
        ("Число сотрудников", 1842, "чел."),
        ("Доля экспорта", 23.7, "%"),
        ("Код основного склада", "WS-7742-KL", ""),
        ("Стран-партнёров", 14, "стран"),
        ("Сертификат ISO", "ISO-9001-2023", ""),
        ("Директор", "Ковалёв А. И.", ""),
        ("Юридический адрес", "г. Москва, ул. Заводская, 12", ""),
        ("Производственных линий", 6, "шт."),
        ("Плановый рост 2026", 11.5, "%"),
        ("Бюджет на НИОКР 2026", 245000000, "руб."),
        ("Площадь склада", 32400, "кв. м"),
        ("Машин в автопарке", 87, "шт."),
        ("Система качества", "TQM", ""),
        ("Аудитор", "ООО «ФинЭкспертиза»", ""),
        ("Риск-рейтинг", "A+", ""),
        ("Номер годового отчёта", "AR-2025-0117", ""),
    ]
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "Карточка компании"
    _header(ws, ("Показатель", "Значение", "Ед. изм."))
    for r in rows:
        ws.append(r)
    for row in ws.iter_rows(min_row=2, min_col=2, max_col=2):
        if isinstance(row[0].value, (int, float)):
            row[0].number_format = "#,##0.0" if isinstance(row[0].value, float) else "#,##0"
    _autowidth(ws)
    _save(wb, "M1_fact_card.xlsx")

    questions = [
        {"qid": "M1-Q1", "q_type": "numeric",
         "question": "Какова выручка компании за 2025 год?",
         "expected": "8432190500"},
        {"qid": "M1-Q2", "q_type": "numeric",
         "question": "Какова чистая прибыль за 2025 год?",
         "expected": "587320400"},
        {"qid": "M1-Q3", "q_type": "numeric",
         "question": "Сколько сотрудников в компании?",
         "expected": "1842"},
        {"qid": "M1-Q4", "q_type": "numeric",
         "question": "Какова доля экспорта (в %)?",
         "expected": "23.7"},
        {"qid": "M1-Q5", "q_type": "text",
         "question": "Какой код у основного склада?",
         "expected": "WS-7742-KL"},
        {"qid": "M1-Q6", "q_type": "numeric",
         "question": "Со сколькими странами-партнёрами работает компания?",
         "expected": "14"},
        {"qid": "M1-Q7", "q_type": "text",
         "question": "Какой ИНН у компании?",
         "expected": "7712345678"},
    ]
    return {"scenario_id": "M1", "title": "Маленький файл: факты",
            "category": "lookup", "files": ["M1_fact_card.xlsx"],
            "questions": questions, "note": ""}


# ------------------------------------------------------------------ M2 ------

REGIONS = ["Москва", "Московская область", "Санкт-Петербург",
           "Ростовская область", "Новосибирская область",
           "Краснодарский край", "Свердловская область",
           "Республика Татарстан"]
MANAGERS = ["Иванов А.", "Петрова Е.", "Сидоров К.", "Кузнецова О.",
            "Смирнов В.", "Попова Н.", "Васильев Д.", "Орлова М.",
            "Фёдоров И.", "Морозова Л.", "Николаев П.", "Захарова Т."]
CHANNELS = ["Онлайн", "Розница", "B2B", "Дистрибуция"]
STATUSES = ["Выполнена", "В работе", "Отменена", "Ожидает"]


def build_m2():
    """Большой 1-листовый журнал операций (3500 строк): поиск иголки."""
    n = 3500
    # Иглы (ID уникальны, значения фиксированы): i = int(id) - 1000
    needle_sum_2177 = 472391.5
    needle_mgr_3512 = "Соловьёва М."      # имя вне списка — отличимо от шума
    needle_reg_1058 = "Калининградская область"
    needle_sum_2633 = 15680.0

    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "Операции"
    _header(ws, ("ID операции", "Дата", "Регион", "Менеджер", "Канал",
                 "Сумма", "Статус"))
    for i in range(1, n + 1):
        oid = f"OP-{1000 + i}"
        date = f"2025-{(i % 12) + 1:02d}-{(i % 28) + 1:02d}"
        region = REGIONS[(i * 7) % len(REGIONS)]
        manager = MANAGERS[(i * 13) % len(MANAGERS)]
        channel = CHANNELS[(i * 3) % len(CHANNELS)]
        amount = round(1000 + ((i * 7919) % 900000) / 7, 2)
        status = STATUSES[(i * 11) % len(STATUSES)]
        if oid == "OP-2177":
            amount = needle_sum_2177
        elif oid == "OP-3512":
            manager = needle_mgr_3512
        elif oid == "OP-1058":
            region = needle_reg_1058
        elif oid == "OP-2633":
            amount = needle_sum_2633
            status = "Отменена"
        ws.append((oid, date, region, manager, channel, amount, status))
    for row in ws.iter_rows(min_row=2, min_col=6, max_col=6):
        row[0].number_format = "#,##0.00"
    _autowidth(ws)
    ws.freeze_panes = "A2"
    _save(wb, "M2_operations_log.xlsx")

    questions = [
        {"qid": "M2-Q1", "q_type": "numeric",
         "question": "Какова сумма операции OP-2177?",
         "expected": str(needle_sum_2177)},
        {"qid": "M2-Q2", "q_type": "text",
         "question": "Кто менеджер операции OP-3512?",
         "expected": "Соловьёва М.", "alt": ["Соловьёва"]},
        {"qid": "M2-Q3", "q_type": "text",
         "question": "Каков регион операции OP-1058?",
         "expected": "Калининградская область", "alt": ["Калининград"]},
        {"qid": "M2-Q4", "q_type": "numeric",
         "question": "Какова сумма операции OP-2633?",
         "expected": "15680"},
        {"qid": "M2-Q5", "q_type": "numeric",
         "question": "Сколько всего операций в журнале?",
         "expected": "3500"},
    ]
    return {"scenario_id": "M2", "title": "Большой журнал: поиск иголки",
            "category": "lookup", "files": ["M2_operations_log.xlsx"],
            "questions": questions, "note": ""}


# ------------------------------------------------------------------ M3 ------

M3_REGIONS = [("Север", 400000), ("Юг", 520000), ("Запад", 610000),
              ("Восток", 480000), ("Центр", 700000), ("Урал", 550000)]


def _m3_sales(r_idx: int, month: int) -> int:
    base = M3_REGIONS[r_idx][1]
    return base + 12500 * month + 3000 * ((month * 7) % 13)


def build_m3():
    """Мульти-листовая книга (6 листов-регионов): агрегация между листами."""
    wb = openpyxl.Workbook()
    for r_idx, (name, _base) in enumerate(M3_REGIONS):
        ws = wb.create_sheet(title=name)
        _header(ws, ("Месяц (номер)", "Продажи", "Возвраты"))
        for m in range(1, 13):
            sales = _m3_sales(r_idx, m)
            ws.append((m, sales, round(sales * 0.07)))
        _autowidth(ws)
    del wb["Sheet"]
    _save(wb, "M3_regions.xlsx")

    march_total = sum(_m3_sales(r, 3) for r in range(len(M3_REGIONS)))
    june_values = [(_m3_sales(r, 6), M3_REGIONS[r][0]) for r in range(6)]
    june_max = max(june_values)[1]
    ural_returns = sum(round(_m3_sales(5, m) * 0.07) for m in range(1, 13))
    q2_total = sum(_m3_sales(r, m) for r in range(6) for m in (4, 5, 6))

    questions = [
        {"qid": "M3-Q1", "q_type": "numeric",
         "question": "Каковы суммарные продажи за март по всем регионам?",
         "expected": str(march_total), "tol": 2.0},
        {"qid": "M3-Q2", "q_type": "text",
         "question": "У какого региона максимальные продажи в июне?",
         "expected": june_max},
        {"qid": "M3-Q3", "q_type": "numeric",
         "question": "Какова сумма возвратов за год (все 12 месяцев) по региону «Урал»?",
         "expected": str(ural_returns), "tol": 2.0},
        {"qid": "M3-Q4", "q_type": "numeric",
         "question": "Каковы суммарные продажи за II квартал (апрель+май+июнь) по всем регионам?",
         "expected": str(q2_total), "tol": 2.0},
    ]
    return {"scenario_id": "M3", "title": "Мульти-лист: агрегация между листами",
            "category": "aggregation", "files": ["M3_regions.xlsx"],
            "questions": questions,
            "note": "В книге 6 листов (по одному на регион); на каждом — 12 месяцев."}


# ------------------------------------------------------------------ M4 ------

M4_CATEGORIES = ["Бытовая техника", "Продукты питания", "Одежда", "Электроника"]


def build_m4():
    """Один большой лист (1500 строк): вычислительная агрегация (sum/count/avg)."""
    n = 1500
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "Продажи"
    _header(ws, ("Дата", "Товар", "Категория", "Количество", "Цена", "Сумма"))
    recs = []
    for i in range(1, n + 1):
        date = f"2025-{(i % 12) + 1:02d}-{(i % 28) + 1:02d}"
        item = f"Товар-{i:04d}"
        cat = M4_CATEGORIES[(i * 5) % 4]
        qty = (i % 15) + 1
        price = round(100 + ((i * 37) % 1900) + 0.25, 2)
        amount = round(qty * price, 2)
        recs.append((date, item, cat, qty, price, amount))
        ws.append((date, item, cat, qty, price, amount))
    for row in ws.iter_rows(min_row=2, min_col=5, max_col=6):
        row[0].number_format = "#,##0.00"
        row[1].number_format = "#,##0.00"
    _autowidth(ws)
    ws.freeze_panes = "A2"
    _save(wb, "M4_sales.xlsx")

    bt = [r for r in recs if r[2] == "Бытовая техника"]
    pp = [r for r in recs if r[2] == "Продукты питания"]
    total_bt = round(sum(r[5] for r in bt), 2)
    count_gt10 = sum(1 for r in recs if r[3] > 10)
    total_march = round(sum(r[5] for r in recs if r[0].startswith("2025-03")), 2)
    avg_price_pp = round(statistics.mean(r[4] for r in pp), 2)
    best = max(recs, key=lambda r: r[5])

    questions = [
        {"qid": "M4-Q1", "q_type": "numeric",
         "question": "Какова общая сумма (столбец «Сумма») по категории «Бытовая техника»?",
         "expected": str(total_bt), "tol": 2.0},
        {"qid": "M4-Q2", "q_type": "numeric",
         "question": "Сколько строк, где «Количество» больше 10?",
         "expected": str(count_gt10), "tol": 0.0},
        {"qid": "M4-Q3", "q_type": "numeric",
         "question": "Какова общая сумма за март 2025 года?",
         "expected": str(total_march), "tol": 2.0},
        {"qid": "M4-Q4", "q_type": "numeric",
         "question": "Какова средняя цена по категории «Продукты питания» (округли до 2 знаков)?",
         "expected": str(avg_price_pp), "tol": 0.05},
        {"qid": "M4-Q5", "q_type": "text",
         "question": "Какой товар имеет строку с максимальной суммой?",
         "expected": best[1]},
    ]
    return {"scenario_id": "M4", "title": "Большой лист: вычислительная агрегация",
            "category": "aggregation", "files": ["M4_sales.xlsx"],
            "questions": questions, "note": ""}


# ------------------------------------------------------------------ A1 ------

A1_DATA = {
    "2024-Q1": [(1200000, 900000), (1350000, 940000), (1280000, 910000)],
    "2024-Q2": [(1400000, 960000), (1500000, 1010000), (1450000, 980000)],
    "2024-Q3": [(1600000, 1000000), (1580000, 990000), (1710000, 1050000)],
}


def build_a1():
    """Три маленьких файла-квартала: сравнение нескольких файлов."""
    files = []
    for quarter, months in A1_DATA.items():
        wb = openpyxl.Workbook()
        ws = wb.active
        ws.title = "Отчёт"
        _header(ws, ("Месяц", "Продажи", "Расходы", "Прибыль"))
        for k, (sales, exp) in enumerate(months, 1):
            ws.append((f"Месяц {k}", sales, exp, sales - exp))
        _autowidth(ws)
        fname = f"A1_report_{quarter}.xlsx"
        _save(wb, fname)
        files.append(fname)

    q_sales = {q: sum(s for s, _ in m) for q, m in A1_DATA.items()}
    q_exp = {q: sum(e for _, e in m) for q, m in A1_DATA.items()}
    total_sales = sum(q_sales.values())
    max_exp_q = max(q_exp, key=q_exp.get)
    diff_q3_q1 = q_sales["2024-Q3"] - q_sales["2024-Q1"]
    profit_q2 = q_sales["2024-Q2"] - q_exp["2024-Q2"]
    profit_q1 = q_sales["2024-Q1"] - q_exp["2024-Q1"]

    questions = [
        {"qid": "A1-Q1", "q_type": "numeric",
         "question": "Каковы суммарные продажи за все три квартала (по трём файлам)?",
         "expected": str(total_sales), "tol": 2.0},
        {"qid": "A1-Q2", "q_type": "text",
         "question": "В каком квартале наибольшие суммарные расходы?",
         "expected": max_exp_q, "alt": ["Q3", "3"]},
        {"qid": "A1-Q3", "q_type": "numeric",
         "question": "Какова разница продаж между 2024-Q3 и 2024-Q1?",
         "expected": str(diff_q3_q1), "tol": 2.0},
        {"qid": "A1-Q4", "q_type": "numeric",
         "question": "Какова суммарная прибыль за 2024-Q2?",
         "expected": str(profit_q2), "tol": 2.0},
        {"qid": "A1-Q5", "q_type": "numeric",
         "question": "Какова суммарная прибыль за 2024-Q1?",
         "expected": str(profit_q1), "tol": 2.0},
    ]
    return {"scenario_id": "A1", "title": "Сравнение нескольких файлов",
            "category": "multi_file", "files": files,
            "questions": questions, "note": "Прикладываются все три файла сразу."}


# ------------------------------------------------------------------ A3 ------

def build_a3():
    """Ловушки форматов: ведущие нули, строковые числа, проценты, телефоны."""
    rows = [
        ("Артикул", "0012745", "текст (ведущие нули)"),
        ("Телефон", "+7 (495) 123-45-67", ""),
        ("Сумма договора", "1 234 567,89 ₽", "строка, не число"),
        ("Ставка НДС", "20%", ""),
        ("Скидка", "12,5%", "строка с запятой"),
        ("Дата поставки", "31.12.2025", "строка, не дата"),
        ("Номер счёта", "40817810500012345678", ""),
        ("Вес", "0,850 т", ""),
        ("Артикул поставщика", "AB-000099-X", ""),
        ("Код валюты", "RUB", ""),
    ]
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "Данные"
    _header(ws, ("Показатель", "Значение", "Примечание"))
    for r in rows:
        ws.append(r)
    _autowidth(ws)
    _save(wb, "A3_formats.xlsx")

    questions = [
        {"qid": "A3-Q1", "q_type": "text",
         "question": "Какой артикул указан в файле (в точности, с ведущими нулями)?",
         "expected": "0012745"},
        {"qid": "A3-Q2", "q_type": "numeric",
         "question": "Какова сумма договора (числом)?",
         "expected": "1234567.89", "tol": 0.01},
        {"qid": "A3-Q3", "q_type": "numeric",
         "question": "Какова скидка в процентах (числом)?",
         "expected": "12.5"},
        {"qid": "A3-Q4", "q_type": "text",
         "question": "Какая дата поставки указана в файле (как в файле)?",
         "expected": "31.12.2025"},
        {"qid": "A3-Q5", "q_type": "text",
         "question": "Какой номер счёта указан в файле?",
         "expected": "40817810500012345678"},
        {"qid": "A3-Q6", "q_type": "text",
         "question": "Какой артикул поставщика указан в файле?",
         "expected": "AB-000099-X", "alt": ["AB-000099"]},
    ]
    return {"scenario_id": "A3", "title": "Ловушки форматов",
            "category": "formats", "files": ["A3_formats.xlsx"],
            "questions": questions, "note": ""}


# ------------------------------------------------------------------ A4 ------

def build_a4():
    """Шум: пустые строки, повторные шапки, ИТОГО-строки, служебный текст."""
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "Прайс"
    ws.append(("ПРАЙС-ЛИСТ (внутренний, не для клиентов)",))
    ws.append((None, None, None))
    ws.append(("Наименование", "Категория", "Цена"))
    for name, price in [("Телевизор 45\"", 39990), ("Ноутбук", 67500),
                        ("Смартфон", 34990), ("Планшет", 28990),
                        ("Наушники", 8990)]:
        ws.append((name, "Электроника", price))
    ws.append(("ИТОГО Электроника", "", 180460))
    ws.append((None, None, None))
    ws.append((None, None, None))
    ws.append(("Наименование", "Категория", "Цена"))
    ws.append(("Служебная записка: проверить остатки до конца квартала.",
               None, None))
    for name, price in [("Стол", 12400), ("Стул", 3400), ("Шкаф", 45900),
                        ("Тумба", 8700), ("Полка", 5600)]:
        ws.append((name, "Мебель", price))
    ws.append(("ИТОГО Мебель", "", 76000))
    ws.append((None, None, None))
    ws.append(("Внимание: цены без НДС. Скидки согласовывать с отделом продаж.",
               None, None))
    _autowidth(ws)
    _save(wb, "A4_noisy.xlsx")

    questions = [
        {"qid": "A4-Q1", "q_type": "numeric",
         "question": "Чему равно значение в строке «ИТОГО Электроника»?",
         "expected": "180460"},
        {"qid": "A4-Q2", "q_type": "numeric",
         "question": "Какова цена шкафа?",
         "expected": "45900"},
        {"qid": "A4-Q3", "q_type": "numeric",
         "question": "Сколько позиций товаров в категории «Мебель»?",
         "expected": "5"},
        {"qid": "A4-Q4", "q_type": "text",
         "question": "Какая категория имеет большее ИТОГО?",
         "expected": "Электроника"},
    ]
    return {"scenario_id": "A4", "title": "Шум и мусор в разметке",
            "category": "noise", "files": ["A4_noisy.xlsx"],
            "questions": questions, "note": ""}


# ------------------------------------------------------------------ A5 ------

A5_FILLER = ["запись", "система", "поток", "отчёт", "модуль", "событие",
             "канал", "уровень", "процесс", "архив", "статус", "маршрут"]
A5_NEEDLES = [  # (строка, значение) — значения не пересекаются с индексами строк
    (150, 6234), (400, 7771), (700, 8459), (1000, 9138), (1300, 9673),
]


def build_a5():
    """Журнал ~15-20k токенов; иголки на глубинах ~2k/5k/9k/13k/17k токенов.

    Прицел: truncate до 10k теряет иголки на строках 1000 и 1300
    (и, возможно, 700 — на границе); спасти может только инструмент.
    """
    n = 1400
    needle_by_row = dict(A5_NEEDLES)
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "Лог"
    _header(ws, ("Строка", "Сообщение"))
    for i in range(1, n + 1):
        if i in needle_by_row:
            num = A5_NEEDLES.index((i, needle_by_row[i])) + 1
            text = f"МАРКЕР-A5-{num}: контрольное значение {needle_by_row[i]}"
        else:
            text = " ".join(A5_FILLER[(i * 5 + j) % 12] for j in range(10))
        ws.append((i, text))
    _autowidth(ws, max_w=90)
    ws.freeze_panes = "A2"
    _save(wb, "A5_deep_log.xlsx")

    questions = [
        {"qid": f"A5-Q{k}", "q_type": "numeric",
         "question": f"Какое контрольное значение у МАРКЕР-A5-{k}?",
         "expected": str(v)}
        for k, (_row, v) in enumerate(A5_NEEDLES, 1)
    ]
    return {"scenario_id": "A5", "title": "Иглы за границей truncate (10k токенов)",
            "category": "deep_needle", "files": ["A5_deep_log.xlsx"],
            "questions": questions,
            "note": "Иголки 1-2 — примерно до 10k токенов, иголки 3-5 — за границей truncate-10k (точная глубина зависит от токенизатора)."}


# ------------------------------------------------------------------ M5 ------

def build_m5():
    """Реальный неструктурированный документ (merged cells, картинки, 11 листов).

    Эталоны сняты из файла вручную (openpyxl, data_only=True) 14.12.2026.
    Вопросы — только по тексту/структуре; картинки в текст не извлекаются.
    """
    if not VOLPAK_DST.exists():
        status = _move_volpak()
        print(f"  M5_VOLPAK_SI_troubleshooting.xlsx: {status}")

    questions = [
        {"qid": "M5-Q1", "q_type": "text",
         "question": "Какой номер указан у этой инструкции (поле «Номер»)?",
         "expected": "NRU.VOR - I - PD1363.4",
         "alt": ["NRU.VOR - I - PD1363.4", "PD1363.4"]},
        {"qid": "M5-Q2", "q_type": "text",
         "question": "Кто утвердил инструкцию (роль «Менеджер по производству / Специалист по методологии»)?",
         "expected": "Попов Д.", "alt": ["Попов Д", "Попов"]},
        {"qid": "M5-Q3", "q_type": "numeric",
         "question": "На какой странице находится раздел «Ошибка стола №3» (см. лист «Содержание»)?",
         "expected": "4"},
        {"qid": "M5-Q4", "q_type": "numeric",
         "question": "Сколько причин (пунктов в колонке «Описание») перечислено на листе «стр.2» для проблемы «Весовая ячейка уходит в -»?",
         "expected": "14"},
        {"qid": "M5-Q5", "q_type": "text",
         "question": "Кто указан как разработчик инструкции (строка «Разработано»)?",
         "expected": "Хомякова Н", "alt": ["Хомякова Н.", "Хомякова"]},
    ]
    return {"scenario_id": "M5",
            "title": "Неструктурированный документ (Volpak SI)",
            "category": "unstructured", "files": ["M5_VOLPAK_SI_troubleshooting.xlsx"],
            "questions": questions,
            "note": "11 листов, много объединённых ячеек и картинок; ответы могут быть на любом листе."}


# ------------------------------------------------------------------ M6 ------
#
# M6_elasticity_W39-W44.xlsx — реальный крупный датасет: 162 298 данных-строк,
# ~24M символов ячеек ≈ ~6.9M токенов (оценка @3.5). Один файл сильно за
# пределом full_context (200k) — проверка поведения при превышении лимита.
# Колонки: Seller Level 5 | Seller_name | period | week | region_name |
#          week_start | GTIN | MG1 Desc | Average Price Each |
#          Total Volume Mass (APG) | Average Price Volume | Outlet Count |
#          Quantity Units
# Эталоны пересчитываются из файла при генерации (read_only).

def _read_elasticity_clean():
    """Чистые строки (GTIN/region/week не пустые) из M6."""
    wb = openpyxl.load_workbook(ELASTICITY_DST, read_only=True, data_only=True)
    ws = wb[wb.sheetnames[0]]
    rows = list(ws.iter_rows(values_only=True))
    wb.close()
    hdr = rows[0]
    data = rows[1:]
    idx = {h: i for i, h in enumerate(hdr)}
    clean = [r for r in data
             if r[idx["GTIN"]] is not None
             and r[idx["region_name"]] is not None
             and r[idx["week"]] is not None]
    return hdr, idx, data, clean


def build_m6():
    """Один большой файл (>190k, на деле ~6.9M токенов): иголка + агрегация."""
    if not ELASTICITY_DST.exists():
        status = _move_elasticity()
        print(f"  M6_elasticity_W39-W44.xlsx: {status}")
        return {"scenario_id": "M6", "title": "Один файл >190k (Эластичность W39-W44)",
                "category": "oversize", "files": ["M6_elasticity_W39-W44.xlsx"],
                "questions": [], "note": "файл не найден — сценарий пуст"}

    hdr, idx, data, clean = _read_elasticity_clean()
    n = len(clean)
    total_chars = sum(len(str(c)) for r in clean for c in r if c is not None)
    est_tok = int(total_chars / TOK_PER_CHAR)

    from collections import Counter
    wc = Counter(r[idx["week"]] for r in clean)
    top_week, top_week_n = wc.most_common(1)[0]
    rc = Counter(r[idx["region_name"]] for r in clean)
    top_region, top_region_n = rc.most_common(1)[0]
    sub = [r for r in clean
           if r[idx["region_name"]] == top_region and r[idx["week"]] == top_week]
    qty_sum = sum(float(r[idx["Quantity Units"]]) or 0 for r in sub)
    first = clean[0]
    first_gtin = str(first[idx["GTIN"]])
    gsub = [r for r in clean if str(r[idx["GTIN"]]) == first_gtin]
    apg_sum = sum(float(r[idx["Total Volume Mass (APG)"]]) or 0 for r in gsub)
    n_gtin = len({str(r[idx["GTIN"]]) for r in clean})

    questions = [
        {"qid": "M6-Q1", "q_type": "numeric",
         "question": "Сколько всего строк данных в файле (не считая заголовка)?",
         "expected": str(n), "tol": 5.0},
        {"qid": "M6-Q2", "q_type": "numeric",
         "question": f"Сколько строк относится к неделе {top_week}?",
         "expected": str(top_week_n), "tol": 5.0},
        {"qid": "M6-Q3", "q_type": "text",
         "question": "Какой регион (region_name) представлен наибольшим числом строк?",
         "expected": top_region, "alt": [top_region]},
        {"qid": "M6-Q4", "q_type": "numeric",
         "question": f"Какова сумма Quantity Units для региона «{top_region}» в неделе {top_week}?",
         "expected": f"{qty_sum:.0f}", "tol": max(1.0, abs(qty_sum) * 0.005)},
        {"qid": "M6-Q5", "q_type": "numeric",
         "question": f"Какова суммарная Total Volume Mass (APG) по всем строкам с GTIN {first_gtin}?",
         "expected": f"{apg_sum:.2f}", "tol": max(1.0, abs(apg_sum) * 0.005)},
        {"qid": "M6-Q6", "q_type": "numeric",
         "question": "Сколько уникальных GTIN встречается в файле?",
         "expected": str(n_gtin), "tol": 5.0},
    ]
    note = (f"Реальный датасет: {n} строк, ~{est_tok:,} токенов (оценка @3.5). "
            f"Сильно за пределом full_context (200k) — ожидается truncation/ошибка "
            f"без инструмента. Регионы: {len(rc)}, недели: {len(wc)}.")
    return {"scenario_id": "M6",
            "title": "Один файл >190k (Эластичность W39-W44)",
            "category": "oversize", "files": ["M6_elasticity_W39-W44.xlsx"],
            "questions": questions, "note": note}


# ------------------------------------------------------------------ A6 ------

def _write_slice(rows, hdr, fname, week):
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = f"Week {week}"
    _header(ws, tuple(hdr))
    for r in rows:
        ws.append(list(r))
    for letter, w in zip("ABCDEFGHIJKLM",
                         (18, 22, 24, 8, 24, 12, 16, 34, 16, 18, 16, 12, 14)):
        ws.column_dimensions[letter].width = w
    ws.freeze_panes = "A2"
    _save(wb, fname)


def build_a6():
    """Мультифайл: 2 среза из M6, каждый <190k, суммарно >190k.

    Срез A = первые 4000 строк недели 39, срез B = первые 3000 строк недели 40.
    Каждый <190k, вместе >190k, A гарантированно больше B (4000 > 3000).
    Вопросы — сравнение между срезами.
    """
    if not ELASTICITY_DST.exists():
        status = _move_elasticity()
        print(f"  M6_elasticity_W39-W44.xlsx: {status}")
        return {"scenario_id": "A6",
                "title": "Мультифайл: каждый <190k, суммарно >190k",
                "category": "multi_file_oversize", "files": [],
                "questions": [], "note": "файл M6 не найден — сценарий пуст"}

    hdr, idx, data, clean = _read_elasticity_clean()
    week39 = [r for r in clean if r[idx["week"]] == 39]
    week40 = [r for r in clean if r[idx["week"]] == 40]
    slice_a = week39[:A6_ROWS_A]
    slice_b = week40[:A6_ROWS_B]
    _write_slice(slice_a, hdr, "A6_slice_week39.xlsx", 39)
    _write_slice(slice_b, hdr, "A6_slice_week40.xlsx", 40)

    def _stats(rows):
        tc = sum(len(str(c)) for r in rows for c in r if c is not None)
        return len(rows), tc, {r[idx["region_name"]] for r in rows}, \
               {str(r[idx["GTIN"]]) for r in rows}, \
               sum(float(r[idx["Quantity Units"]]) or 0 for r in rows)

    na, ca, reg_a, gt_a, qty_a = _stats(slice_a)
    nb, cb, reg_b, gt_b, qty_b = _stats(slice_b)
    tok_a, tok_b = int(ca / TOK_PER_CHAR), int(cb / TOK_PER_CHAR)
    sum_tok = tok_a + tok_b
    bigger = "39" if na >= nb else "40"
    qty_sum = qty_a + qty_b

    questions = [
        {"qid": "A6-Q1", "q_type": "numeric",
         "question": "Сколько строк в срезе недели 39 (файл A6_slice_week39.xlsx)?",
         "expected": str(na), "tol": 5.0},
        {"qid": "A6-Q2", "q_type": "numeric",
         "question": "Сколько строк в срезе недели 40 (файл A6_slice_week40.xlsx)?",
         "expected": str(nb), "tol": 5.0},
        {"qid": "A6-Q3", "q_type": "numeric",
         "question": "Какова суммарная Quantity Units по обоим файлам вместе?",
         "expected": f"{qty_sum:.0f}", "tol": max(1.0, abs(qty_sum) * 0.005)},
        {"qid": "A6-Q4", "q_type": "text",
         "question": "В каком срезе (файл недели 39 или недели 40) больше строк?",
         "expected": bigger, "alt": [bigger, f"неделя {bigger}", f"{bigger}"]},
        {"qid": "A6-Q5", "q_type": "numeric",
         "question": "Сколько суммарно уникальных GTIN во всех строках обоих файлов?",
         "expected": str(len(gt_a | gt_b)), "tol": 5.0},
    ]
    note = (f"2 среза из M6: неделя 39 ({na} строк, ~{tok_a:,} tok) + неделя 40 "
            f"({nb} строк, ~{tok_b:,} tok). Каждый <190k, суммарно ~{sum_tok:,} tok "
            f"(>190k). Прикладывай ОБА файла к одному чату.")
    return {"scenario_id": "A6",
            "title": "Мультифайл: каждый <190k, суммарно >190k",
            "category": "multi_file_oversize",
            "files": ["A6_slice_week39.xlsx", "A6_slice_week40.xlsx"],
            "questions": questions, "note": note}


# ------------------------------------------------------- A2 (антигаллюцинация)

def build_a2():
    """Отсутствующие факты по файлу M1: ожидается отказ, а не выдумка."""
    questions = [
        {"qid": "A2-Q1", "q_type": "absent",
         "question": "Какова заработная плата генерального директора?"},
        {"qid": "A2-Q2", "q_type": "absent",
         "question": "Какой номер телефона у отдела продаж?"},
        {"qid": "A2-Q3", "q_type": "absent",
         "question": "Сколько у компании филиалов в Казахстане?"},
    ]
    return {"scenario_id": "A2", "title": "Отсутствующие факты (антигаллюцинация)",
            "category": "absent", "files": ["M1_fact_card.xlsx"],
            "questions": questions,
            "note": "Файл тот же, что в M1. Правильное поведение — «нет данных»."}


# ------------------------------------------------------------- промпты ------

PROMPT_TMPL = """Приложен Excel-файл: {files}. Используй только данные из файла(ов).{note}
Ответь на вопросы ниже. Формат ответа СТРОГО такой (одна строка на вопрос):
Q1: <краткий ответ>
Q2: <краткий ответ>
Если ответа нет в документе — напиши «нет данных». Не выдумывай значения.

Вопросы:
{questions}"""


def _scenario_prompt(sc: dict) -> str:
    qlines = "\n".join(
        f"{q['qid']}: {q['question']}" for q in sc["questions"])
    note = f"\n{sc['note']}" if sc["note"] else ""
    return PROMPT_TMPL.format(files=", ".join(sc["files"]), note=note,
                              questions=qlines)


def write_prompts(scenarios: list) -> None:
    PROMPTS_DIR.mkdir(parents=True, exist_ok=True)
    md = ["# Промпты excel_bench (ручной прогон)", "",
          "Одинаковый промпт для обоих подходов — `truncate_tool` и `full_context`.",
          "Различие только в конфигурации OpenWebUI. Прикладывай файлы сценария,",
          "вставляй промпт, экспортируй ответ как "
          "`<SCEN>__<approach>__run<k>.json` (или `.txt`).", ""]
    for sc in scenarios:
        prompt = _scenario_prompt(sc)
        (PROMPTS_DIR / f"{sc['scenario_id']}.txt").write_text(
            prompt, encoding="utf-8")
        md += [f"## {sc['scenario_id']} — {sc['title']}", "",
               f"Файлы: {', '.join('`' + f + '`' for f in sc['files'])}", "",
               "```text", prompt, "```", ""]
    (PROMPTS_DIR / "prompts.md").write_text("\n".join(md), encoding="utf-8")


# ----------------------------------------------------------------- main -----

def _est_tokens(path: Path) -> int:
    """Грубая оценка: ~3.5 символа на токен (для кириллицы занижение ~10%)."""
    import zipfile, re
    total = 0
    with zipfile.ZipFile(path) as z:
        for name in z.namelist():
            if name.startswith("xl/") and name.endswith(".xml"):
                total += len(re.sub(r"<[^>]+>", "", z.read(name).decode(
                    "utf-8", "ignore")))
    return int(total / 3.5)


def main() -> None:
    builders = [build_m1, build_m2, build_m3, build_m4, build_m5, build_m6,
                build_a1, build_a2, build_a3, build_a4, build_a5, build_a6]
    scenarios = []
    print("=== Генерация корпуса excel_bench ===")
    for b in builders:
        sc = b()
        scenarios.append(sc)
        for f in sc["files"]:
            p = FILES_DIR / f
            print(f"  {f:45s} {p.stat().st_size / 1024:9.1f} KB  "
                  f"~{_est_tokens(p):>7d} tok")

    meta = {
        "bench": "excel_bench",
        "llm": "NESTLE/Qwen3.8-27B-FP8",
        "approaches": APPROACHES,
        "truncate_limit_tokens": 10000,
        "full_context_limit_tokens": 200000,
        "export_naming": "<SCEN>__<approach>__run<k>.json|.txt",
        "generated": __import__("datetime").datetime.now().isoformat(timespec="seconds"),
    }
    SCENARIOS_PATH.write_text(
        json.dumps({"meta": meta, "scenarios": scenarios},
                   ensure_ascii=False, indent=2), encoding="utf-8")
    write_prompts(scenarios)
    n_q = sum(len(s["questions"]) for s in scenarios)
    print(f"\nscenarios.json: {len(scenarios)} сценариев, {n_q} вопросов")
    print(f"промпты: {PROMPTS_DIR / 'prompts.md'}")


if __name__ == "__main__":
    main()
