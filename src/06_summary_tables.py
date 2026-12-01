"""Шаг 6. Сводная таблица сравнения архитектур: Keras (среднее по 2 запускам) и Нейросимулятор 5 (один запуск)."""
import json, pandas as pd
k = json.load(open("results/keras_architectures.json"))["results"]
ns = json.load(open("results/neurosim_metrics.json"))["neurosim_test"]
rows = []
for name, runs in k.items():
    t = pd.DataFrame([r["test"] for r in runs]).mean()
    rows.append({"model": name, "params": runs[0]["params"], "keras_MAPE": t.MAPE, "keras_medAPE": t.medAPE, "keras_MAE_k": t.MAE_k, "keras_R2": t.R2})
df = pd.DataFrame(rows)
for a in ["14-1-1", "14-8-1", "14-16-1"]:
    i = df.model == "MLP " + a
    for m, c in [("MAPE", "ns_MAPE"), ("medAPE", "ns_medAPE"), ("MAE_k", "ns_MAE_k"), ("R2", "ns_R2")]:
        df.loc[i, c] = ns[a][m]
df.round(2).to_csv("results/architectures_summary.csv", index=False)
print(df.round(2).to_string())
