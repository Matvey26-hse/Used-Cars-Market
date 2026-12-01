"""Шаг 5. Сравнение Нейросимулятора 5 и Keras: метрики на тесте и метод замораживания на одной и той же сетке входов."""
import os, json
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
import numpy as np, pandas as pd, keras, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from common import *
plt.rcParams.update({"font.size": 9, "axes.grid": True, "grid.alpha": .3, "figure.dpi": 150})
R = "results/neurosim/"

def rd(f):
    return np.array([[float(x.replace(",", ".")) for x in l.split("\t")] for l in open(R + f, encoding="utf-8").read().strip().splitlines()])

# --- 1. метрики Нейросимулятора на тесте (600 примеров), считаем по выгрузке прогнозов ---
files = {"14-1-1": "test_neurosim_14-1-1.txt", "14-8-1": "test_neurosim_14-8-1_v3.txt", "14-16-1": "test_neurosim_14-16-1.txt",
         "14-8-1 (первый прогон)": "test_neurosim_14-8-1.txt"}
ns = {}
for k, f in files.items():
    a = rd(f); ns[k] = metrics(a[:, 14], a[:, 15])
kr = json.load(open("results/keras_architectures.json"))
json.dump({"neurosim_test": ns}, open("results/neurosim_metrics.json", "w"), ensure_ascii=False, indent=1)
print("NS", {k: {m: round(v, 2) for m, v in x.items()} for k, x in ns.items()})

# --- 2. замораживание: те же 167 входов подаём в ансамбль Keras ---
d, tr, va, te = load()
Xtr = tr[FEATS].values; ytr = tr.price_k.values
xmin, xmax = Xtr.min(0), Xtr.max(0); ymin, ymax = ytr.min(), ytr.max()
sx = lambda X: (X - xmin) / (xmax - xmin); inv = lambda z: z * (ymax - ymin) + ymin
models = [keras.models.load_model(f"results/mlp_14_8_1_seed{s}.keras") for s in range(5)]
pk = lambda X: inv(np.mean([m.predict(sx(X), verbose=0)[:, 0] for m in models], axis=0))
g = rd("freeze_neurosim_14-8-1.txt"); meta = pd.read_csv(R + "freeze_grid_meta.csv")
meta["ns"] = g[:, 15]; meta["keras"] = pk(g[:, :14])
meta.to_csv("results/freezing_ns_vs_keras.csv", index=False)

names = {"old": "Старый (2000 г.)", "mid": "Средний (2006 г.)", "new": "Новый (2014 г.)"}
titles = {"mileage_k": "Пробег, тыс. км", "year_listed": "Год объявления", "power": "Мощность, л.с.", "volume": "Объём двигателя, л", "year_made": "Год выпуска"}
fig, axes = plt.subplots(2, 3, figsize=(7.4, 4.6)); axes = axes.ravel()
cor = {}
for k, feat in enumerate(titles):
    for car, st in zip(["old", "mid", "new"], ["-", "--", ":"]):
        s = meta[(meta.feature == feat) & (meta.car == car)]
        axes[k].plot(s.value, s.ns, "k" + st, lw=1.3, label=names[car] + ", НС")
        axes[k].plot(s.value, s.keras, color="0.6", ls=st, lw=1.3, label=names[car] + ", Keras")
        cor[f"{feat}|{car}"] = float(np.corrcoef(s.ns, s.keras)[0, 1])
    axes[k].set_xlabel(titles[feat]); axes[k].set_ylabel("Цена, тыс. руб.")
axes[0].legend(fontsize=5)
bins = ["rhd", "auto", "awd", "wagon"]; ax = axes[5]; w = .13; eff = {}
for q, car in enumerate(["old", "mid", "new"]):
    for t, (src, col) in enumerate([("ns", "0.2"), ("keras", "0.7")]):
        vals = []
        for f in bins:
            s = meta[(meta.feature == f) & (meta.car == car)].sort_values("value")
            vals.append(float(s[src].iloc[1] / s[src].iloc[0] * 100 - 100)); eff[f"{f}|{car}|{src}"] = vals[-1]
        ax.bar(np.arange(len(bins)) + (q * 2 + t - 2.5) * w, vals, w, color=col, hatch=["", "//", "xx"][q], edgecolor="k", lw=.3)
ax.set_xticks(range(len(bins))); ax.set_xticklabels(["правый\nруль", "авто-\nмат", "полный\nпривод", "уни-\nверсал"], fontsize=6); ax.set_ylabel("Изменение цены, %")
plt.tight_layout(); plt.savefig("figures/fig_freezing_ns_vs_keras.png"); plt.close()

# --- 3. сводная таблица эффектов (в процентах изменения цены) ---
def span(feat, car, a, b, col):
    s = meta[(meta.feature == feat) & (meta.car == car)].set_index("value")[col]; return float(s[b] / s[a] * 100 - 100)
tab = []
for car in ["old", "mid", "new"]:
    row = {"car": car}
    for col in ["ns", "keras"]:
        row[f"mileage 0->500, {col}"] = span("mileage_k", car, 0, 500, col)
        row[f"listing 2018->2025, {col}"] = span("year_listed", car, 2018, 2025, col)
    tab.append(row)
pd.DataFrame(tab).round(1).to_csv("results/freezing_effects_ns_vs_keras.csv", index=False)
print(pd.DataFrame(tab).round(1).T)
print("corr NS vs Keras:", {k: round(v, 3) for k, v in cor.items()})
print("effects", {k: round(v, 1) for k, v in eff.items()})
json.dump({"corr": cor, "binary_effects": eff}, open("results/freezing_compare.json", "w"), indent=1)
