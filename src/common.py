import numpy as np, pandas as pd
FEATS = ["year_made","year_listed","mileage_k","volume","power","auto","awd","rhd","wagon","hatch","firm",
         "reg_siberia","reg_far_east","reg_ural"]
NAMES = {"year_made":"X1 Год выпуска","year_listed":"X2 Год объявления","mileage_k":"X3 Пробег, тыс. км",
         "volume":"X4 Объём двигателя, л","power":"X5 Мощность, л.с.","auto":"X6 Автоматическая КПП",
         "awd":"X7 Полный привод","rhd":"X8 Правый руль","wagon":"X9 Кузов универсал","hatch":"X10 Кузов хэтчбек",
         "firm":"X11 Продавец фирма","reg_siberia":"X12 Регион Сибирь","reg_far_east":"X13 Регион Дальний Восток",
         "reg_ural":"X14 Регион Урал"}
def load(path="data/dataset_6000.csv"):
    d = pd.read_csv(path)
    d["price_k"] = d["price"] / 1000.0
    tr, va, te = (d[d.subset == s] for s in ["train", "valid", "test"])
    return d, tr, va, te
def metrics(y, p):
    y = np.asarray(y, float); p = np.asarray(p, float)
    ape = np.abs(p - y) / y
    return {"MAPE": float(ape.mean()*100), "medAPE": float(np.median(ape)*100),
            "MAE_k": float(np.abs(p - y).mean()), "R2": float(1 - ((y-p)**2).sum()/((y-y.mean())**2).sum())}
