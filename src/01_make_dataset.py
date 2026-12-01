"""
Шаг 1. Формирование датасета Toyota Corolla из архива Drom.ru (Kaggle, CC0).
Вход:  data/corolla_raw.csv  (все объявления, где 'Название машины' начинается с 'Toyota Corolla',
       выбраны потоковым проходом по исходному файлу 12,1 млн строк, см. src/00_extract_corolla.py)
Выход: data/corolla_clean.csv (после очистки, все строки), data/dataset_6000.csv (сбалансированная выборка),
       results/cleaning_log.json (сколько строк убрано на каждом шаге)
"""
import json, sys
import numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import cross_val_predict, KFold

RAW = sys.argv[1] if len(sys.argv) > 1 else "data/corolla_raw.csv"
rng_seed = 42
log = []
def step(name, df):
    log.append({"step": name, "rows": int(len(df))}); print(f"{name:60s}{len(df):9d}")

d = pd.read_csv(RAW, low_memory=False)
d = d[d["Название машины"] == "Toyota Corolla"].copy()
step("0. Все объявления Toyota Corolla в архиве", d)

d["year_made"] = d["Год"].astype(int)
d["year_listed"] = pd.to_datetime(d["Дата размещения объявления"]).dt.year
d = d[d["year_listed"].between(2018, 2025)]
step("1. Объявления 2018-2025 (раньше архив неполный)", d)

d = d[d["Тип двигателя"] == "бензин"]
step("2. Только бензиновые (дизелей ~2%)", d)

d = d[d["Привод"].isin(["передний", "4WD"])]
step("3. Исключён задний привод (187 шт., слишком мало)", d)

d = d[d["Тип кузова"].isin(["седан", "универсал", "хэтчбек 5 дв."])]
step("4. Кузова: седан, универсал, хэтчбек 5 дв.", d)

d = d[d["Пробег"].notna()]
step("5. Удалены пропуски в пробеге", d)

d["age"] = d["year_listed"] - d["year_made"]
d = d[(d["age"] >= 0) & (d["age"] <= 35)]
step("6. Возраст 0..35 лет (год выпуска не позже года объявления)", d)

# пробег 0/почти 0 у машин старше 2 лет - заглушка, а не реальное значение; свыше 60 тыс. км/год нереалистично
bad_low = (d["Пробег"] < 1000) & (d["age"] >= 3)
bad_high = (d["Пробег"] > 600_000) | (d["Пробег"] > 60_000 * d["age"].clip(lower=1))
d = d[~bad_low & ~bad_high]
step("7. Нереалистичный пробег (заглушки 0, >600 тыс., >60 тыс./год)", d)

d = d[d["Цена"].between(30_000, 3_500_000)]
step("8. Цена от 30 тыс. до 3,5 млн руб.", d)

key = ["year_made", "Цена", "Пробег", "Мощность", "Объем двигателя", "Город", "Дата размещения объявления"]
d = d.drop_duplicates(key)
step("9. Удалены дубликаты объявлений", d)

# признаки в числовом виде (как их подадим в нейросеть)
d["mileage_k"] = d["Пробег"] / 1000.0
d["volume"] = d["Объем двигателя"]
d["power"] = d["Мощность"]
d["auto"] = (d["Коробка передач"] != "МКПП").astype(int)
d["awd"] = (d["Привод"] == "4WD").astype(int)
d["rhd"] = (d["Руль"] == "правый").astype(int)
d["wagon"] = (d["Тип кузова"] == "универсал").astype(int)
d["hatch"] = (d["Тип кузова"] == "хэтчбек 5 дв.").astype(int)
d["firm"] = d["Владелец"].fillna("").str.startswith("Фирма").astype(int)
reg = {"СФО": "siberia", "Новосибирск": "siberia", "ДФО": "far_east", "УрФО": "ural", "Екатеринбург": "ural"}
d["region"] = d["Макро-регион"].map(reg).fillna("europe")
for r in ["siberia", "far_east", "ural"]:
    d["reg_" + r] = (d["region"] == r).astype(int)
d["price"] = d["Цена"].astype(float)
FEATS = ["year_made", "year_listed", "mileage_k", "volume", "power", "auto", "awd", "rhd",
         "wagon", "hatch", "firm", "reg_siberia", "reg_far_east", "reg_ural"]

# фильтр выбросов по ошибке модели (аналог нейросетевого фильтра выбросов):
# предсказание "вне выборки" (5-fold), удаляем примеры, цена которых сильно не вписывается в общую закономерность
X, y = d[FEATS], np.log(d["price"])
gb = HistGradientBoostingRegressor(max_iter=200, random_state=rng_seed)
oof = cross_val_predict(gb, X, y, cv=KFold(5, shuffle=True, random_state=rng_seed))
res = y - oof
sigma = 1.4826 * np.median(np.abs(res - np.median(res)))
keep = np.abs(res - np.median(res)) <= 3.5 * sigma
d = d[keep.values]
log.append({"step": "10. Фильтр выбросов по остаткам (|r| > 3.5 робастных сигм)", "rows": int(len(d)),
            "robust_sigma_log": float(sigma)})
print(f"{'10. Фильтр выбросов по остаткам':60s}{len(d):9d}  sigma(log)={sigma:.3f}")

d[["year_made", "year_listed", "age", "Город", "Макро-регион", "Ссылка", "price"] + FEATS[2:]].to_csv("data/corolla_clean.csv", index=False)

# выборка: поровну по году объявления (баланс по времени), как в большинстве задач ограниченного объёма
N_PER_YEAR = 750
parts = []
for y_, g in d.groupby("year_listed"):
    parts.append(g.sample(n=min(N_PER_YEAR, len(g)), random_state=rng_seed))
s = pd.concat(parts).sample(frac=1.0, random_state=rng_seed).reset_index(drop=True)
step("11. Выборка поровну по годам объявления", s)

# разбиение 70/20/10
n = len(s); n_tr = int(round(0.7 * n)); n_va = int(round(0.2 * n))
s["subset"] = ["train"] * n_tr + ["valid"] * n_va + ["test"] * (n - n_tr - n_va)
s[["subset", "price"] + FEATS].to_csv("data/dataset_6000.csv", index=False)
s[["subset", "Ссылка"]].to_csv("data/dataset_6000_source_links.csv", index=False)
log.append({"split": {k: int(v) for k, v in s["subset"].value_counts().items()}})
json.dump(log, open("results/cleaning_log.json", "w"), ensure_ascii=False, indent=1)
print(s["subset"].value_counts().to_dict())
