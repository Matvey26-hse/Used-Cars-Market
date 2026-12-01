"""Шаг 8. Excel-файл с данными и результатами (Calibri 11, тонкие границы, титульный лист)."""
import json, numpy as np, pandas as pd
from openpyxl import Workbook
from openpyxl.styles import Font, Border, Side, Alignment
from openpyxl.utils import get_column_letter
from common import *

F = Font(name="Calibri", size=11); FB = Font(name="Calibri", size=11, bold=True)
thin = Side(style="thin"); BORD = Border(left=thin, right=thin, top=thin, bottom=thin)
wb = Workbook()

def put(ws, r, c, v, bold=False, border=True, wrap=False, fmt=None, align=None):
    cell = ws.cell(r, c, v); cell.font = FB if bold else F
    if border: cell.border = BORD
    if wrap or align: cell.alignment = Alignment(wrap_text=wrap, horizontal=align, vertical="top" if wrap else None)
    if fmt: cell.number_format = fmt
    return cell

def table(ws, r0, header, rows, widths=None, fmts=None):
    for j, h in enumerate(header, 1): put(ws, r0, j, h, bold=True, wrap=True, align="center")
    for i, row in enumerate(rows, 1):
        for j, v in enumerate(row, 1):
            put(ws, r0 + i, j, v, fmt=(fmts or {}).get(j))
    if widths:
        for j, w in enumerate(widths, 1): ws.column_dimensions[get_column_letter(j)].width = w
    return r0 + len(rows)

# 1. Титульный лист
ws = wb.active; ws.title = "Титул"
lines = [("Национальный исследовательский университет «Высшая школа экономики»", False), ("Пермский филиал", False), ("", False),
         ("Самостоятельная работа по дисциплине «Введение в нейронные сети»", True), ("", False),
         ("Тема: нейросетевая модель цены подержанной Toyota Corolla и исследование её зависимостей методом замораживания", True), ("", False),
         ("Данные и результаты расчётов", False), ("", False),
         ("Выполнил: Окулов Матвей, группа РИС-24-2", False), ("", False), ("Пермь, 2026", False)]
for i, (t, b) in enumerate(lines, 2):
    c = ws.cell(i, 2, t); c.font = FB if b else F; c.alignment = Alignment(horizontal="center", wrap_text=True)
    ws.merge_cells(start_row=i, start_column=2, end_row=i, end_column=9)
ws.column_dimensions["A"].width = 3
for j in range(2, 10): ws.column_dimensions[get_column_letter(j)].width = 14
ws.row_dimensions[7].height = 45
r = 16
put(ws, r, 2, "Содержание листов", bold=True, border=False)
contents = [("Данные", "6000 примеров после очистки и балансировки, разбиение на обучающее, валидационное и тестовое множества"),
            ("Очистка", "Число объявлений после каждого шага предобработки"),
            ("Статистика", "Описательная статистика входов и выхода"),
            ("Архитектуры", "Ошибки моделей на тесте: Нейросимулятор 5 и Keras"),
            ("Тест НС 14-8-1", "600 тестовых примеров, прогноз Нейросимулятора и ошибки (формулы)"),
            ("Замораживание", "Прогнозы на 167 наборах входов в Нейросимуляторе и Keras"),
            ("Эффекты", "Сводка эффектов замораживания")]
for k, (a, b) in enumerate(contents, r + 1):
    put(ws, k, 2, a); ws.merge_cells(start_row=k, start_column=3, end_row=k, end_column=9); put(ws, k, 3, b, wrap=True)
    for cc in range(4, 10): ws.cell(k, cc).border = BORD

# 2. Данные
d, tr, va, te = load()
ws = wb.create_sheet("Данные")
hdr = ["Множество", "X1 год выпуска", "X2 год объявления", "X3 пробег, тыс. км", "X4 объём, л", "X5 мощность, л.с.", "X6 автомат",
       "X7 полный привод", "X8 правый руль", "X9 универсал", "X10 хэтчбек", "X11 фирма", "X12 Сибирь", "X13 Дальний Восток", "X14 Урал", "D1 цена, тыс. руб."]
names = {"train": "обучение", "valid": "валидация", "test": "тест"}
rows = [[names[r.subset]] + [r[f] for f in FEATS] + [r.price_k] for _, r in d.iterrows()]
table(ws, 1, hdr, rows, widths=[13] + [12] * 15)
ws.freeze_panes = "A2"; ws.row_dimensions[1].height = 45

# 3. Очистка
ws = wb.create_sheet("Очистка")
log = json.load(open("results/cleaning_log.json"))
rows = [[x["step"], x["rows"]] for x in log if "step" in x]
rows += [["Разбиение: обучение", log[-1]["split"]["train"]], ["Разбиение: валидация", log[-1]["split"]["valid"]], ["Разбиение: тест", log[-1]["split"]["test"]]]
end = table(ws, 1, ["Шаг", "Число объявлений"], rows, widths=[75, 18], fmts={2: "#,##0"})
for i in range(2, end + 1): ws.cell(i, 1).alignment = Alignment(wrap_text=True)

# 4. Статистика
ws = wb.create_sheet("Статистика")
ds = pd.read_csv("results/descriptive_stats.csv", index_col=0)
hdr = ["Показатель"] + list(ds.columns)
rows = [[i] + [None if pd.isna(v) else float(v) for v in r] for i, r in ds.iterrows()]
table(ws, 1, hdr, rows, widths=[30] + [12] * (len(hdr) - 1), fmts={j: "0.00" for j in range(2, len(hdr) + 1)})

# 5. Архитектуры
ws = wb.create_sheet("Архитектуры")
a = pd.read_csv("results/architectures_summary.csv")
rows = [[r.model, r.params, r.keras_MAPE, r.keras_medAPE, r.keras_MAE_k, r.keras_R2] + [None if pd.isna(r.get(c)) else r.get(c) for c in ["ns_MAPE", "ns_medAPE", "ns_MAE_k", "ns_R2"]] for _, r in a.iterrows()]
end = table(ws, 1, ["Модель", "Параметров", "Keras MAPE, %", "Keras медиана, %", "Keras MAE, тыс. руб.", "Keras R2",
                    "Нейросимулятор MAPE, %", "Нейросимулятор медиана, %", "Нейросимулятор MAE, тыс. руб.", "Нейросимулятор R2"],
            rows, widths=[32, 12, 13, 14, 16, 10, 18, 18, 20, 16], fmts={j: "0.00" for j in range(3, 11)})
ws.row_dimensions[1].height = 48
put(ws, end + 2, 1, "Keras: среднее по двум запускам; Нейросимулятор: один запуск (14-8-1 повторён, результат 16,94 и 16,89 процента). Тест: 600 примеров.", border=False)

# 6. Тест НС 14-8-1 (с формулами)
ws = wb.create_sheet("Тест НС 14-8-1")
g = np.array([[float(x.replace(",", ".")) for x in l.split("\t")] for l in open("results/neurosim/test_neurosim_14-8-1_v3.txt").read().strip().splitlines()])
n = len(g); r0 = 8
put(ws, 1, 1, "Метрика", bold=True); put(ws, 1, 2, "Значение", bold=True)
last = r0 + n
put(ws, 2, 1, "MAPE, %"); put(ws, 2, 2, f"=AVERAGE(E{r0+1}:E{last})*100", fmt="0.00")
put(ws, 3, 1, "Медианная ошибка, %"); put(ws, 3, 2, f"=MEDIAN(E{r0+1}:E{last})*100", fmt="0.00")
put(ws, 4, 1, "MAE, тыс. руб."); put(ws, 4, 2, f"=AVERAGE(D{r0+1}:D{last})", fmt="0.00")
put(ws, 5, 1, "R2"); put(ws, 5, 2, f"=1-SUMXMY2(B{r0+1}:B{last},C{r0+1}:C{last})/DEVSQ(B{r0+1}:B{last})", fmt="0.0000")
put(ws, 6, 1, "Доля примеров с ошибкой до 20%, %"); put(ws, 6, 2, f"=COUNTIF(E{r0+1}:E{last},\"<0.2\")/COUNT(E{r0+1}:E{last})*100", fmt="0.0")
rows = [[i + 1, g[i, 14], g[i, 15], f"=ABS(C{r0+1+i}-B{r0+1+i})", f"=D{r0+1+i}/B{r0+1+i}"] for i in range(n)]
table(ws, r0, ["Пример", "Факт, тыс. руб.", "Прогноз, тыс. руб.", "Абсолютная ошибка", "Относительная ошибка"], rows,
      widths=[34, 16, 18, 18, 20], fmts={2: "0.0", 3: "0.0", 4: "0.0", 5: "0.000"})

# 7. Замораживание
ws = wb.create_sheet("Замораживание")
m = pd.read_csv("results/freezing_ns_vs_keras.csv")
cn = {"old": "старый (2000 г.)", "mid": "средний (2006 г.)", "new": "новый (2014 г.)"}
fn = {"mileage_k": "пробег, тыс. км", "year_listed": "год объявления", "power": "мощность, л.с.", "volume": "объём, л", "year_made": "год выпуска",
      "auto": "автомат", "awd": "полный привод", "rhd": "правый руль", "wagon": "универсал"}
rows = [[cn[r.car], fn[r.feature], r.value, r.ns, r.keras] for _, r in m.iterrows()]
table(ws, 1, ["Эталон", "Меняемый вход", "Значение входа", "Нейросимулятор, тыс. руб.", "Keras, тыс. руб."], rows, widths=[20, 20, 16, 24, 18],
      fmts={3: "0.0##", 4: "0.0", 5: "0.0"})
ws.freeze_panes = "A2"; ws.row_dimensions[1].height = 32

# 8. Эффекты
ws = wb.create_sheet("Эффекты")
e = pd.read_csv("results/freezing_effects_ns_vs_keras.csv")
rows = []
for _, r in e.iterrows():
    rows.append([cn[r.car], r["mileage 0->500, ns"], r["mileage 0->500, keras"], r["listing 2018->2025, ns"], r["listing 2018->2025, keras"]])
end = table(ws, 1, ["Эталон", "Пробег 0 -> 500 тыс. км, НС, %", "Пробег 0 -> 500 тыс. км, Keras, %", "Год объявления 2018 -> 2025, НС, %", "Год объявления 2018 -> 2025, Keras, %"],
            rows, widths=[22, 20, 20, 22, 22], fmts={j: "0.0" for j in range(2, 6)})
ws.row_dimensions[1].height = 48
cmp_ = json.load(open("results/freezing_compare.json"))
put(ws, end + 2, 1, "Эффект включения признака, изменение цены в процентах", bold=True, border=False)
rows = []
for f in ["rhd", "auto", "awd", "wagon"]:
    for car in ["old", "mid", "new"]:
        rows.append([fn[f], cn[car], cmp_["binary_effects"][f"{f}|{car}|ns"], cmp_["binary_effects"][f"{f}|{car}|keras"]])
table(ws, end + 3, ["Признак", "Эталон", "Нейросимулятор, %", "Keras, %"], rows, fmts={3: "0.0", 4: "0.0"})
wb.save("/mnt/user-data/outputs/Окулов_СР_данные_и_результаты.xlsx"); print("ok")
