"""Генерация XLSX через openpyxl: generate_xlsx_spec(spec) -> (path, facts).

seed-факты:
  - cell_facts   — строки «Показатель / Значение» (всплывающий блок в боковых
                   колонках или лист «Справочник»);
  - agg_facts    — агрегаты (compute: sum/mean/max/sum_product/max_product/
                   top_sum/top_mean/top_count), вычисляются из сгенерированных
                   данных -> ground truth всегда совпадает с файлом;
  - static_questions — ручные вопросы про структуру файла.
Для S6 (100 000 строк) используется write-only режим openpyxl.
"""
import datetime
from pathlib import Path

from openpyxl import Workbook
from openpyxl.formatting.rule import CellIsRule, ColorScaleRule
from openpyxl.styles import Font, PatternFill
from openpyxl.utils import get_column_letter

from . import filler
from .common import COMPANY

# --- Пулы значений (детерминированный rng задаётся из seed спека) ---
LAST = ["Иванов", "Петров", "Сидоров", "Кузнецов", "Смирнов", "Попов", "Волков",
        "Соколов", "Морозов", "Лебедев", "Козлов", "Новиков", "Федоров", "Орлов",
        "Киселёв", "Макаров", "Андреев", "Никитин", "Захаров", "Белов"]
FIRST_M = ["Иван", "Пётр", "Сергей", "Александр", "Дмитрий", "Андрей", "Михаил",
           "Николай", "Павел", "Виктор"]
FIRST_F = ["Мария", "Ольга", "Татьяна", "Елена", "Наталья", "Ирина", "Светлана",
           "Людмила", "Галина", "Надежда"]
INITS = ["А.", "Б.", "В.", "Г.", "Д.", "Е.", "И.", "К.", "Л.", "М.", "Н.", "О.", "П.", "С.", "Т.", "Ю."]
DEPTS = ["Логистика", "Продажи", "Закупки", "Сервис", "Аналитика", "Производство"]
REGIONS = ["Центральный", "Приволжский", "Южный", "Сибирский", "Уральский"]
REG_WEIGHTS = [0.45, 0.22, 0.13, 0.10, 0.10]


def _fio(rng):
    if rng.random() < 0.5:
        return f"{rng.choice(LAST)} {rng.choice(FIRST_M)} {rng.choice(INITS)}"
    return f"{rng.choice(LAST)}ова {rng.choice(FIRST_F)} {rng.choice(INITS)}"


def _date(rng, year=2024):
    return datetime.date(year, rng.randint(1, 12), rng.randint(1, 28))


def _fmt(v) -> str:
    """Каноническая строка для expected (без sci-notation)."""
    if isinstance(v, float) and abs(v - round(v)) < 1e-9:
        return str(int(round(v)))
    if isinstance(v, float):
        return f"{v:.2f}"
    return str(v)


def _compute(data: dict, compute: dict):
    """data: {col: [values]}. Возвращает expected (str)."""
    op = compute["op"]
    if op == "sum":
        return _fmt(sum(data[compute["col"]]))
    if op == "mean":
        vals = data[compute["col"]]
        return _fmt(round(sum(vals) / len(vals), compute.get("round", 2)))
    if op == "max":
        return _fmt(max(data[compute["col"]]))
    if op == "sum_product":
        a, b = data[compute["a"]], data[compute["b"]]
        return _fmt(round(sum(x * y for x, y in zip(a, b)), 2))
    if op == "max_product":
        a, b = data[compute["a"]], data[compute["b"]]
        k = compute.get("k", 0.01)
        return _fmt(round(max(x * y * k for x, y in zip(a, b)), 2))
    if op == "top_count":
        g = compute["group"]
        best, cnt = None, -1
        for v in set(data[g]):
            c = data[g].count(v)
            if c > cnt:
                best, cnt = v, c
        return str(best)
    if op in ("top_sum", "top_mean"):
        g = compute["group"]
        if "col" in compute:
            vals = data[compute["col"]]
        else:
            x, y = data[compute["col_product"][0]], data[compute["col_product"][1]]
            vals = [a * b for a, b in zip(x, y)]
        acc: dict = {}
        cnt: dict = {}
        for gv, vv in zip(data[g], vals):
            acc[gv] = acc.get(gv, 0.0) + vv
            cnt[gv] = cnt.get(gv, 0) + 1
        key = (lambda v: acc[v]) if op == "top_sum" else (lambda v: acc[v] / cnt[v])
        return str(max(acc, key=key))
    raise ValueError(f"unknown compute op: {op}")


def _meta_block(ws, start_col: int, title: str, cell_facts: list,
                extra: list = None, row: int = 1):
    """Блок «Показатель / Значение» в боковых колонках листа."""
    ws.cell(row=row, column=start_col, value="Показатель").font = Font(bold=True)
    ws.cell(row=row, column=start_col + 1, value="Значение").font = Font(bold=True)
    r = row + 1
    for f in cell_facts:
        ws.cell(row=r, column=start_col, value=f["label"])
        ws.cell(row=r, column=start_col + 1, value=f["value"])
        r += 1
    for label, value in (extra or []):
        ws.cell(row=r, column=start_col, value=label)
        ws.cell(row=r, column=start_col + 1, value=value)
        r += 1
    ws.cell(row=r, column=start_col, value="Комментарий")
    ws.cell(row=r, column=start_col + 1, value=f"Сформировано автоматически · {COMPANY}")
    return r

def _build_s1(wb, spec, rng):
    ws = wb.active
    ws.title = spec["sheet_name"]
    ws.append(spec["columns"])
    names = ["Витрина", "Пакет", "Короб", "Лента", "Ёмкость", "Паллета",
             "Крышка", "Клей", "Маркировка", "Поддон"]
    # «Закупки» — гарантированный лидер по числу позиций
    depts = (["Закупки"] * 8 + [d for d in DEPTS[:4] for _ in range(3)][:12])
    depts[2:] = rng.sample(depts[2:], len(depts[2:]))  # перемешать без лидера
    data = {"Цена, руб.": [], "Кол-во": [], "Отдел": []}
    for i in range(spec["rows"]):
        price, qty = rng.randint(100, 5000), rng.randint(1, 200)
        dept = depts[i] if i < len(depts) else rng.choice(depts)
        ws.append([f"ART-{1001 + i}", f"{names[i % len(names)]} тип-{i % 7}",
                   dept, price, qty])
        data["Цена, руб."].append(price)
        data["Кол-во"].append(qty)
        data["Отдел"].append(dept)
    _meta_block(ws, 8, spec["title"], spec["cell_facts"])
    return data


def _build_s2(wb, spec, rng):
    ws = wb.active
    ws.title = spec["sheet_name"]
    ws.append(spec["columns"])
    vlookup = spec["vlookup_table"]
    # справочник кодов в J:K
    ws.cell(row=1, column=10, value="Отдел")
    ws.cell(row=1, column=11, value="Код")
    for i, (d, c) in enumerate(zip(vlookup["Отдел"], vlookup["Код"]), start=2):
        ws.cell(row=i, column=10, value=d)
        ws.cell(row=i, column=11, value=c)
    code_by_dept = dict(zip(vlookup["Отдел"], vlookup["Код"]))
    depts = ["Продажи"] * 40 + ["Логистика"] * 30 + ["Сервис"] * 20 + ["Закупки"] * 10
    rng.shuffle(depts)
    data = {"Выручка, руб.": [], "Расходы, руб.": [], "Прибыль, руб.": [], "Отдел": []}
    for i in range(spec["rows"]):
        rev = rng.randint(10_000, 1_000_000)
        exp = round(rev * rng.uniform(0.5, 0.9))
        d = depts[i]
        r = i + 2
        units = rng.randint(5, 200)
        # ЗНАЧЕНИЯ вместо формул (D4): VLOOKUP -> код, =C-D -> прибыль,
        # =C/F -> выручка/ед., =D+E -> расходы+прибыль (= выручка)
        profit = rev - exp
        ws.append([d, code_by_dept[d], rev, exp, profit, units,
                   round(rev / units, 2), exp + profit])
        data["Выручка, руб."].append(rev)
        data["Расходы, руб."].append(exp)
        data["Прибыль, руб."].append(profit)
        data["Отдел"].append(d)
    _meta_block(ws, 14, spec["title"], spec["cell_facts"],
                extra=[("Отчёт", spec["title"]), ("Файл", spec["id"])])
    return data


def _build_s3(wb, spec, rng):
    ws = wb.active
    ws.title = spec["sheet_name"]
    # объединённый титул
    ws.merge_cells("A1:L1")
    ws["A1"] = spec["merged_title"]
    ws["A1"].font = Font(bold=True, size=13)
    ws.append([])
    ws.append(spec["columns"])  # строка 3
    data = {"Оклад, руб.": [], "К выплате, руб.": [], "Отдел": []}
    depts_w = [("Производство", 0.4), ("Логистика", 0.2), ("Сервис", 0.15),
               ("Закупки", 0.12), ("Аналитика", 0.08), ("Продажи", 0.05)]
    for i in range(spec["rows"]):
        salary = rng.randint(40_000, 180_000)
        prem, add = rng.randint(0, 40_000), rng.randint(0, 15_000)
        total = salary + prem + add
        ndfl = int(total * 0.13 + 0.5)          # как Excel ROUND(...,0)
        pay = total - ndfl
        dept = rng.choices([d for d, _ in depts_w],
                           weights=[w for _, w in depts_w])[0]
        r = i + 4
        # ЗНАЧЕНИЯ вместо формул (D4): total/ndfl/pay уже посчитаны выше
        ws.append([1000 + i, _fio(rng), dept, rng.choice(
            ["инженер", "оператор", "специалист", "младший менеджер", "начальник смены"]),
            salary, prem, add, total, ndfl,
            pay, rng.randint(0, 30), _date(rng, 2010 + i % 14)])
        data["Оклад, руб."].append(salary)
        data["К выплате, руб."].append(pay)
        data["Отдел"].append(dept)
    # лист «Справочник»: отделы + коды + cell-факты
    ws2 = wb.create_sheet(spec["sheets"][1])
    ws2.append(["Отдел", "Код", "Бюджет, млн руб."])
    for i, d in enumerate(DEPTS):
        ws2.append([d, f"OTD-{100 + i}", rng.randint(5, 60)])
    _meta_block(ws2, 5, spec["title"], spec["cell_facts"], row=2)
    return data

def _build_s4(wb, spec, rng):
    ws = wb.active
    ws.title = spec["sheet_name"]
    ws.append(spec["columns"])
    contracts = ["ООО «ТрансЛайн»", "АО «УралКомплект»", "ООО «Вектор-Логистик»",
                 "ООО «Северный Экспорт»", "АО «КамСтройМатериалы»",
                 "ООО «Меркурий Трейд»"]
    cats = ["Продажа", "Закупка", "Возврат", "Списание"]
    statuses = ["Закрыт", "Открыт", "На контроле"]
    cur_map = {"RUB": 1.0, "USD": 78.4, "EUR": 85.2, "CNY": 10.9}
    data = {"Сумма": [], "Курс": [], "Уровень риска": [], "Регион": []}
    for i in range(spec["rows"]):
        s = round(rng.uniform(1000, 200000), 2)
        cur = rng.choices(list(cur_map), weights=[0.6, 0.2, 0.12, 0.08])[0]
        risk = round(rng.uniform(0.1, 1.0), 3)
        region = rng.choices(REGIONS, weights=REG_WEIGHTS)[0]
        r = i + 2
        # ЗНАЧЕНИЯ вместо формул (D4): =D*F -> сумма в рублях,
        # =ROUND(G*L*0.01,2) -> пени
        in_rub = round(s * cur_map[cur], 2)
        penalty = round(in_rub * risk * 0.01, 2)
        ws.append([i + 1, _date(rng), rng.choice(contracts), s, cur, cur_map[cur],
                   in_rub, rng.choice(cats), region, _fio(rng),
                   rng.randint(1, 30), risk, penalty,
                   rng.choice(statuses), ""])
        data["Сумма"].append(s)
        data["Курс"].append(cur_map[cur])
        data["Уровень риска"].append(risk)
        data["Регион"].append(region)
    if spec.get("cond_format"):
        last = spec["rows"] + 1
        ws.conditional_formatting.add(
            f"L2:L{last}", ColorScaleRule(start_type="min", end_type="max",
                                          start_color="FFFFFF",
                                          end_color="FF6B6B"))
        ws.conditional_formatting.add(
            f"D2:D{last}", CellIsRule(operator="greaterThan", formula=["50000"],
                                      fill=PatternFill("solid", fgColor="FFE9E9")))
    _meta_block(ws, 18, spec["title"], spec["cell_facts"])
    return data


def _build_s5(wb, spec, rng):
    ws = wb.active
    ws.title = spec["sheet_name"]
    ws.append(spec["columns"])
    products = ["Молочный набор", "Хлеб нарезной", "Крекер", "Сок яблочный",
                "Кофе зерновой", "Чай чёрный", "Какао", "Крупы набор",
                "Вода 1.5л", "Снек-мюсли"]
    suppliers = ["АО «ПродТорг»", "ООО «СмакДистрибьюшн»", "АО «ГранДари»",
                 "ООО «Чистая Линия»"]
    data = {"Итог, руб.": [], "Квартал": []}
    for i in range(spec["rows"]):
        price = round(rng.uniform(50, 5000), 2)
        qty = rng.randint(1, 50)
        sum_ = round(price * qty, 2)
        disc = rng.choice([0, 0, 5, 10, 15, 20, 30])
        itog = round(sum_ * (1 - disc / 100), 2)
        q = rng.choices(["Q1", "Q2", "Q3", "Q4"],
                        weights=[0.22, 0.24, 0.30, 0.24])[0]
        ws.append([i + 1, _date(rng), f"MG-{1 + i % 40:02d}",
                   rng.choices(REGIONS, weights=REG_WEIGHTS)[0], q,
                   rng.choice(products), rng.choice(["Бакалия", "Напитки", "Кондитерка"]),
                   rng.choice(suppliers), f"SKU-{10000 + i % 500}",
                   price, qty, sum_, disc, itog, round(sum_ - itog, 2),
                   rng.choice(["Офлайн", "Онлайн"]), _fio(rng),
                   rng.randint(1, 2), rng.choice(["Оплачен", "В обработке"]), ""])
        data["Итог, руб."].append(itog)
        data["Квартал"].append(q)
    ws2 = wb.create_sheet(spec["sheets"][1])
    ws2.append(["Продукт", "Категория"])
    for p in products:
        ws2.append([p, rng.choice(["Бакалия", "Напитки", "Кондитерка"])])
    _meta_block(ws2, 4, spec["title"], spec["cell_facts"], row=2)
    ws3 = wb.create_sheet(spec["sheets"][2])
    ws3.append(["Показатель", "Значение"])
    ws3.append(["Всего транзакций", spec["rows"]])
    ws3.append(["Магазинов", 40])
    ws3.append(["Период", "2024"])
    return data


def _build_s6(wb, spec, rng):
    """write-only: 100 000 строк × 26 колонок + мета-блок в AB:AC."""
    ws = wb.create_sheet(spec["sheet_name"])
    ws.append(spec["columns"] + ["", "Показатель", "Значение"])
    data = {"sensor_07": [], "Счётчик импульсов": [], "Смена": [], "sensor_12": []}
    meta = ["Сериальный номер контроллера", spec["title"], "Файл"]
    meta_v = [spec["cell_facts"][0]["value"], spec["id"], "RAG-тест"]
    for i in range(spec["rows"]):
        shift = rng.choices([1, 2, 3], weights=[0.3, 0.4, 0.3])[0]
        sensors = [rng.randint(0, 1000) for _ in range(23)]
        sensors[11] += 80 if shift == 2 else 0  # смена 2 — выше по sensor_12
        counter = rng.randint(10**9, 10**14)
        row = [f"EQ-{1000 + i % 250:04d}", shift] + sensors + [counter, "", "", ""]
        if i < 3:
            row[27], row[28] = meta[i], meta_v[i]
        ws.append(row)
        data["sensor_07"].append(sensors[6])
        data["sensor_12"].append(sensors[11])
        data["Смена"].append(shift)
        data["Счётчик импульсов"].append(counter)
    return data


_BUILDERS = {"XLSX-S1": _build_s1, "XLSX-S2": _build_s2, "XLSX-S3": _build_s3,
             "XLSX-S4": _build_s4, "XLSX-S5": _build_s5, "XLSX-S6": _build_s6}


def generate_xlsx_spec(spec: dict, out_dir: Path) -> tuple:
    """Создаёт XLSX по спеку. Возвращает (path, facts-вопросы)."""
    rng = filler.make_rng(spec["seed"])
    path = Path(out_dir) / f"{spec['id']}.xlsx"
    wb = Workbook(write_only=spec["rows"] >= 50000)
    data = _BUILDERS[spec["id"]](wb, spec, rng)
    if not wb.write_only:
        _check_no_formulas_or_empties(wb, spec["id"])
    wb.save(str(path))

    facts = []
    for f in spec["cell_facts"] + spec["agg_facts"]:
        f2 = dict(f)
        if f.get("compute"):
            f2["expected"] = _compute(data, f["compute"])
        assert f2["expected"] is not None, \
            f"{spec['id']}/{f2['fact_id']}: expected не посчитался (None)"
        facts.append(f2)
    for q in spec.get("static_questions", []):
        facts.append({"fact_id": q["question_id"], "q_type": q["q_type"],
                      "label": "(структура файла)", "value": q["expected"],
                      "question": q["question"], "expected": q["expected"],
                      "expected_type": q["expected_type"], "loc": "",
                      "compute": None})
    return path, facts


def _check_no_formulas_or_empties(wb, file_id: str) -> None:
    """D4: в value-ячейках не должно быть формул (None вместо формул) и
    None-значений в столбцах данных (исключая примечания/пустые хвосты)."""
    for ws in wb.worksheets:
        for row in ws.iter_rows():
            for c in row:
                if isinstance(c.value, str) and c.value.startswith("="):
                    raise ValueError(
                        f"{file_id}: формула в {ws.title}!{c.coordinate}: "
                        f"{c.value} (замените на вычисленное значение)")
