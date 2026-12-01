"""Шаг 2. Разведочный анализ данных: графики и таблицы для статьи и Excel."""
import json
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from common import *
plt.rcParams.update({"font.size": 9, "axes.grid": True, "grid.alpha": .3, "figure.dpi": 150})

raw = pd.read_csv("data/corolla_raw.csv", usecols=["Название машины", "Цена", "Пробег", "Год"], low_memory=False)
raw = raw[raw["Название машины"] == "Toyota Corolla"]
d, tr, va, te = load()
log = json.load(open("results/cleaning_log.json"))

# 1. До/после очистки: цена и пробег
fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.6))
ax[0].hist(raw["Цена"].clip(upper=3e6) / 1000, bins=60, density=True, color="0.65", label="до очистки"); ax[0].hist(d["price_k"], bins=60, density=True, color="0.2", alpha=.7, label="выборка 6000")
ax[0].set_xlabel("Цена, тыс. руб."); ax[0].set_ylabel("Плотность"); ax[0].legend()
ax[1].hist(raw["Пробег"].dropna().clip(upper=1e6) / 1000, bins=60, density=True, color="0.65", label="до очистки"); ax[1].hist(d["mileage_k"], bins=60, density=True, color="0.2", alpha=.7, label="выборка 6000")
ax[1].set_xlabel("Пробег, тыс. км"); ax[1].legend()
plt.tight_layout(); plt.savefig("figures/fig_eda_before_after.png"); plt.close()

# 2. Цена от возраста и пробега
d["age"] = d.year_listed - d.year_made
fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.8))
ax[0].scatter(d["age"], d["price_k"], s=2, c="0.4", alpha=.35); med = d.groupby("age")["price_k"].median()
ax[0].plot(med.index, med.values, "k-", lw=1.5, label="медиана"); ax[0].set_xlabel("Возраст автомобиля, лет"); ax[0].set_ylabel("Цена, тыс. руб."); ax[0].legend()
ax[1].scatter(d["mileage_k"], d["price_k"], s=2, c="0.4", alpha=.35); ax[1].set_xlabel("Пробег, тыс. км")
plt.tight_layout(); plt.savefig("figures/fig_eda_price_age_mileage.png"); plt.close()

# 3. Корреляции (Спирмен)
cols = ["price_k"] + FEATS
c = d[cols].corr(method="spearman")
fig, ax = plt.subplots(figsize=(6.2, 5.2)); im = ax.imshow(c.values, cmap="gray_r", vmin=-1, vmax=1)
ax.set_xticks(range(len(cols))); ax.set_yticks(range(len(cols)))
lab = ["Цена"] + [f"X{i+1}" for i in range(len(FEATS))]
ax.set_xticklabels(lab, rotation=90); ax.set_yticklabels(lab); ax.grid(False); plt.colorbar(im, shrink=.8)
for i in range(len(cols)):
    for j in range(len(cols)):
        ax.text(j, i, f"{c.values[i,j]:.1f}", ha="center", va="center", fontsize=5.5, color="w" if abs(c.values[i,j]) > .55 else "k")
plt.tight_layout(); plt.savefig("figures/fig_eda_corr.png"); plt.close()

# 4. Сколько строк убрано на каждом шаге очистки
steps = [l for l in log if "step" in l]
fig, ax = plt.subplots(figsize=(7.2, 3.2)); ax.barh([s["step"][:46] for s in steps][::-1], [s["rows"] for s in steps][::-1], color="0.35")
ax.set_xlabel("Число строк после шага"); plt.tight_layout(); plt.savefig("figures/fig_eda_cleaning_steps.png"); plt.close()

desc = d[["price_k"] + FEATS].describe().T[["count", "mean", "std", "min", "50%", "max"]].round(2)
desc.index = ["Цена, тыс. руб."] + [NAMES[f] for f in FEATS]
desc.to_csv("results/descriptive_stats.csv")
c.round(3).to_csv("results/spearman_corr.csv")
print(desc); print(c["price_k"].round(2).to_dict())
