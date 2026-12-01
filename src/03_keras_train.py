"""Шаг 3. Сравнение архитектур перцептрона (Keras) и альтернативных типов сетей (RBF) + линейная регрессия как ориентир."""
import os, json, time
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
import numpy as np, tensorflow as tf, keras
from keras import layers
from sklearn.linear_model import LinearRegression
from sklearn.cluster import KMeans
from common import *

d, tr, va, te = load()
X_tr, X_va, X_te = tr[FEATS].values, va[FEATS].values, te[FEATS].values
y_tr, y_va, y_te = tr.price_k.values, va.price_k.values, te.price_k.values
# масштабирование как в Нейросимуляторе: min-max по обучающей выборке в [0,1]
xmin, xmax = X_tr.min(0), X_tr.max(0); ymin, ymax = y_tr.min(), y_tr.max()
sx = lambda X: (X - xmin) / (xmax - xmin); sy = lambda y: (y - ymin) / (ymax - ymin); inv = lambda z: z * (ymax - ymin) + ymin

def mlp(hidden, act="sigmoid", seed=0):
    keras.utils.set_random_seed(seed)
    m = keras.Sequential([keras.Input((len(FEATS),))] + [layers.Dense(h, activation=act) for h in hidden] + [layers.Dense(1, activation="sigmoid")])
    m.compile(optimizer=keras.optimizers.Adam(0.01), loss="mse"); return m

class RBF(layers.Layer):
    def __init__(self, centers, gamma, **kw):
        super().__init__(**kw); self.c = tf.constant(centers, tf.float32); self.g = gamma
    def call(self, x):
        d2 = tf.reduce_sum((x[:, None, :] - self.c[None, :, :]) ** 2, axis=-1)
        return tf.exp(-self.g * d2)
def rbf(k, seed=0):
    keras.utils.set_random_seed(seed)
    c = KMeans(k, n_init=3, random_state=seed).fit(sx(X_tr)).cluster_centers_
    dmean = np.mean([np.sort(np.linalg.norm(c - ci, axis=1))[1] for ci in c]); g = 1.0 / (2 * dmean ** 2)
    m = keras.Sequential([keras.Input((len(FEATS),)), RBF(c, g), layers.Dense(1, activation="sigmoid")])
    m.compile(optimizer=keras.optimizers.Adam(0.01), loss="mse"); return m

def fit(m, epochs=400, patience=40):
    cb = keras.callbacks.EarlyStopping(monitor="val_loss", patience=patience, restore_best_weights=True)
    h = m.fit(sx(X_tr), sy(y_tr), validation_data=(sx(X_va), sy(y_va)), epochs=epochs, batch_size=256, verbose=0, callbacks=[cb])
    return h.history

configs = [("MLP 14-1-1", lambda s: mlp([1], seed=s)), ("MLP 14-4-1", lambda s: mlp([4], seed=s)),
           ("MLP 14-8-1", lambda s: mlp([8], seed=s)), ("MLP 14-16-1", lambda s: mlp([16], seed=s)),
           ("MLP 14-32-1", lambda s: mlp([32], seed=s)), ("MLP 14-16-8-1", lambda s: mlp([16, 8], seed=s)),
           ("MLP 14-32-16-1", lambda s: mlp([32, 16], seed=s)), ("MLP 14-16-1 (ReLU)", lambda s: mlp([16], "relu", s)),
           ("RBF 14-30-1", lambda s: rbf(30, s)), ("RBF 14-100-1", lambda s: rbf(100, s))]
SEEDS = [0, 1]
res = {}; hist_store = {}; models = {}
for name, mk in configs:
    runs = []
    for s in SEEDS:
        t0 = time.time(); m = mk(s); h = fit(m)
        r = {"seed": s, "epochs": len(h["loss"]), "val": metrics(y_va, inv(m.predict(sx(X_va), verbose=0)[:, 0])),
             "test": metrics(y_te, inv(m.predict(sx(X_te), verbose=0)[:, 0])), "params": int(m.count_params()), "sec": round(time.time()-t0, 1)}
        runs.append(r)
        if s == 0: hist_store[name] = {"loss": h["loss"], "val_loss": h["val_loss"]}
        if s == 0: models[name] = m
    res[name] = runs
    print(f"{name:22s} test MAPE {np.mean([r['test']['MAPE'] for r in runs]):5.2f}%  val MAPE {np.mean([r['val']['MAPE'] for r in runs]):5.2f}%  R2 {np.mean([r['test']['R2'] for r in runs]):.3f}  params {runs[0]['params']}", flush=True)
lr = LinearRegression().fit(sx(X_tr), y_tr)
res["Линейная регрессия (ориентир)"] = [{"val": metrics(y_va, lr.predict(sx(X_va))), "test": metrics(y_te, lr.predict(sx(X_te))), "params": len(FEATS)+1}]
print("LinReg test", res["Линейная регрессия (ориентир)"][0]["test"])
json.dump({"results": res, "history": hist_store}, open("results/keras_architectures.json", "w"), ensure_ascii=False)
