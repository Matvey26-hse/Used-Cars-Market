"""Шаг 0. Потоковая выборка строк Toyota Corolla из исходного файла Kaggle (5,4 ГБ, 12,1 млн строк)."""
import pandas as pd, sys
src, out = sys.argv[1], sys.argv[2]
cols = ['Название машины','Год','Дата размещения объявления','Цена','Кол-во просмотров','Скрыто','Объем двигателя',
        'Тип двигателя','Мощность','Коробка передач','Привод','Пробег','Руль','Поколение','Рестайлинг','Цвет',
        'Владелец','Тип кузова','Метка','Город','Регион','Макро-регион','Ссылка']
first = True
for ch in pd.read_csv(src, usecols=cols, chunksize=500_000, low_memory=False):
    s = ch[ch['Название машины'].astype(str).str.startswith('Toyota Corolla')]
    s.to_csv(out, mode='w' if first else 'a', header=first, index=False); first = False
