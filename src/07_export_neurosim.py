"""Шаг 7. Выгрузка выборок для Нейросимулятора 5 (xlsx с заголовками: обучение, валидация, тест, всего)."""
import pandas as pd
from common import *
d, tr, va, te = load()
cols = ["X1 год выпуска", "X2 год объявления", "X3 пробег тыс км", "X4 объем двигателя", "X5 мощность", "X6 автомат",
        "X7 полный привод", "X8 правый руль", "X9 универсал", "X10 хэтчбек", "X11 фирма", "X12 Сибирь",
        "X13 Дальний Восток", "X14 Урал", "D цена тыс руб"]
for name, part in [("0_all_6000", d), ("1_train_4200", tr), ("2_valid_1200", va), ("3_test_600", te)]:
    out = part[FEATS + ["price_k"]].copy(); out.columns = cols
    out.to_excel(f"neurosim/{name}.xlsx", index=False)
