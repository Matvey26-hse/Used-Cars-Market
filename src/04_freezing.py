"""Шаг 4. Значимость входов и метод замораживания на ансамбле перцептронов 14-8-1 (Keras)."""
import os, json
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
import numpy as np, pandas as pd, tensorflow as tf, keras, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from keras import layers
from common import *
plt.rcParams.update({"font.size": 9, "axes.grid": True, "grid.alpha": .3, "figure.dpi": 150})

d, tr, va, te = load()
X_tr, X_va, X_te = tr[FEATS].values, va[FEATS].values, te[FEATS].values
y_tr, y_va, y_te = tr.price_k.values, va.price_k.values, te.price_k.values
xmin, xmax = X_tr.min(0), X_tr.max(0); ymin, ymax = y_tr.min(), y_tr.max()
sx = lambda X: (X - xmin) / (xmax - xmin); sy = lambda y: (y - ymin) / (ymax - ymin); inv = lambda z: z * (ymax - ymin) + ymin
HID, N_ENS = 8, 5
def build(seed):
    keras.utils.set_random_seed(seed)
    m = keras.Sequential([keras.Input((len(FEATS),)), layers.Dense(HID, activation="sigmoid"), layers.Dense(1, activation="sigmoid")])
    m.compile(optimizer=keras.optimizers.Adam(0.01), loss="mse"); return m
models = []
for s in range(N_ENS):
    path = f"results/mlp_14_8_1_seed{s}.keras"
    if os.path.exists(path):
        models.append(keras.models.load_model(path)); continue
    m = build(s)
    m.fit(sx(X_tr), sy(y_tr), validation_data=(sx(X_va), sy(y_va)), epochs=400, batch_size=256, verbose=0,
          callbacks=[keras.callbacks.EarlyStopping(monitor="val_loss", patience=40, restore_best_weights=True)])
    models.append(m); m.save(f"results/mlp_14_8_1_seed{s}.keras")
def predict(X):  # ансамбль: среднее по 5 сетям
    return inv(np.mean([m.predict(sx(X), verbose=0)[:, 0] for m in models], axis=0))
single = [metrics(y_te, inv(m.predict(sx(X_te), verbose=0)[:, 0])) for m in models]
ens = metrics(y_te, predict(X_te)); print("single MAPE", [round(s['MAPE'], 2) for s in single], "ensemble", ens)
json.dump({"single": single, "ensemble_test": ens, "ensemble_valid": metrics(y_va, predict(X_va))}, open("results/ensemble_metrics.json", "w"), indent=1)

# --- ошибки прогноза на тесте (график как "фактическое vs прогноз" на 50 примерах) ---
p_te = predict(X_te)
fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.8))
ax[0].bar(np.arange(50) - .2, y_te[:50], .4, color="0.25", label="факт"); ax[0].bar(np.arange(50) + .2, p_te[:50], .4, color="0.7", label="прогноз")
ax[0].set_xlabel("Номер тестового примера"); ax[0].set_ylabel("Цена, тыс. руб."); ax[0].legend()
ax[1].scatter(y_te, p_te, s=4, c="0.3", alpha=.6); lim = [0, max(y_te.max(), p_te.max())]; ax[1].plot(lim, lim, "k--", lw=1)
ax[1].set_xlabel("Фактическая цена, тыс. руб."); ax[1].set_ylabel("Прогноз, тыс. руб.")
plt.tight_layout(); plt.savefig("figures/fig_test_fit.png"); plt.close()
pd.DataFrame({"fact_k": y_te, "pred_k": p_te, "ape_%": np.abs(p_te - y_te) / y_te * 100}).to_csv("results/test_predictions_keras.csv", index=False)

# --- значимость: перестановочная (рост MAPE при перемешивании входа) ---
rng = np.random.default_rng(0); base = metrics(y_te, p_te)["MAPE"]; imp = {}
for j, f in enumerate(FEATS):
    inc = []
    for _ in range(10):
        Xp = X_te.copy(); Xp[:, j] = rng.permutation(Xp[:, j]); inc.append(metrics(y_te, predict(Xp))["MAPE"] - base)
    imp[f] = float(np.mean(inc))
order = sorted(imp, key=imp.get, reverse=True)
fig, ax = plt.subplots(figsize=(6.4, 3.2)); ax.barh([NAMES[f] for f in order][::-1], [imp[f] for f in order][::-1], color="0.3")
ax.set_xlabel("Рост ошибки MAPE при перемешивании входа, п.п."); plt.tight_layout(); plt.savefig("figures/fig_importance.png"); plt.close()
json.dump(imp, open("results/importance_permutation.json", "w"), ensure_ascii=False, indent=1)
print({NAMES[f]: round(imp[f], 2) for f in order})

# --- метод замораживания: эталонные автомобили из тестовой выборки ---
d["age"] = d.year_listed - d.year_made
groups = {"Старый (до 2000 г.)": d.year_made <= 2000, "Средний (2001-2012)": d.year_made.between(2001, 2012), "Новый (2013 и позже)": d.year_made >= 2013}
refs = {}
Z = sx(d[FEATS].values)
for name, mask in groups.items():
    sub = d[mask & (d.subset == "test")]
    med = sub[FEATS].median().values; zs = sx(sub[FEATS].values)
    i = np.argmin(((zs - sx(med[None, :])) ** 2).sum(1)); refs[name] = sub.iloc[i]
ref_df = pd.DataFrame(refs).T[["subset", "price_k"] + FEATS]; ref_df.to_csv("results/freezing_reference_cars.csv"); print(ref_df.T)

curves = {}
def sweep(base_row, feat, grid):
    X = np.tile(base_row[FEATS].values.astype(float), (len(grid), 1)); X[:, FEATS.index(feat)] = grid; return predict(X)
grids = {"mileage_k": np.linspace(0, 500, 51), "year_made": "AUTO", "year_listed": np.arange(2018, 2026),
         "power": np.linspace(75, 160, 30), "volume": np.linspace(1.3, 1.8, 26)}
titles = {"mileage_k": "Пробег, тыс. км", "year_made": "Год выпуска", "year_listed": "Год объявления", "power": "Мощность, л.с.", "volume": "Объём двигателя, л"}
fig, axes = plt.subplots(2, 3, figsize=(7.4, 4.6)); axes = axes.ravel(); styles = ["k-", "k--", "k:"]
for k, (feat, grid) in enumerate(grids.items()):
    for (name, row), st in zip(refs.items(), styles):
        g = np.arange(1990, int(row["year_listed"]) + 1) if isinstance(grid, str) else grid
        v = sweep(row, feat, g); axes[k].plot(g, v, st, lw=1.3, label=name); curves[f"{feat}|{name}"] = {"x": g.tolist(), "y": v.tolist()}
    axes[k].set_xlabel(titles[feat]); axes[k].set_ylabel("Цена, тыс. руб.")
axes[0].legend(fontsize=6)
# бинарные признаки: столбцы "без / с"
bins = ["rhd", "auto", "awd", "wagon", "firm"]
ax = axes[5]; w = .25
for q, (name, row) in enumerate(refs.items()):
    vals = []
    for f in bins:
        X0 = row[FEATS].values.astype(float)[None, :].copy(); X1 = X0.copy(); X0[0, FEATS.index(f)] = 0; X1[0, FEATS.index(f)] = 1
        vals.append(float(predict(X1)[0] / predict(X0)[0] * 100 - 100)); curves[f"bin|{f}|{name}"] = vals[-1]
    ax.bar(np.arange(len(bins)) + (q - 1) * w, vals, w, color=["0.2", "0.55", "0.8"][q], label=name)
ax.set_xticks(range(len(bins))); ax.set_xticklabels(["правый\nруль", "авто-\nмат", "полный\nпривод", "уни-\nверсал", "фирма"], fontsize=6); ax.set_ylabel("Изменение цены, %")
plt.tight_layout(); plt.savefig("figures/fig_freezing.png"); plt.close()
json.dump(curves, open("results/freezing_curves.json", "w"))
print("done")
