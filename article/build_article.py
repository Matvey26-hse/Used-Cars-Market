# -*- coding: utf-8 -*-
"""Сборка статьи по шаблону XI Пермской конференции по ИИ (Letter, поля 2,40 / 1,31 / 1,87 / 0,49 см, TNR 14)."""
import sys
from docx import Document
from docx.shared import Pt, Cm, Twips
from docx.enum.text import WD_ALIGN_PARAGRAPH as AL
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.oxml.ns import qn
from docx.oxml import OxmlElement

AUTHOR_RU = "Окулов Матвей Алексеевич"
EMAIL = "okulov260206@gmail.com"
AUTHOR_EN = "Matvei A. Okulov"

d = Document()
s = d.sections[0]
s.page_width, s.page_height = Twips(12240), Twips(15840)
s.top_margin, s.right_margin, s.bottom_margin, s.left_margin = Twips(1060), Twips(740), Twips(280), Twips(1360)
s.header_distance = s.footer_distance = Twips(720)
st = d.styles["Normal"]; st.font.name = "Times New Roman"; st.font.size = Pt(14)
rpr = st.element.get_or_add_rPr(); rf = rpr.find(qn("w:rFonts"))
for a in ("w:ascii", "w:hAnsi", "w:cs", "w:eastAsia"): rf.set(qn(a), "Times New Roman")
st.paragraph_format.space_before = st.paragraph_format.space_after = Pt(0)
st.paragraph_format.line_spacing = 1.0

def para(text="", size=14, bold=False, italic=False, align=AL.JUSTIFY, first=None, left=None, right=None, after=0, keep=False, lang=None):
    p = d.add_paragraph(); pf = p.paragraph_format; p.alignment = align
    if first is not None: pf.first_line_indent = Cm(first)
    if left is not None: pf.left_indent = Twips(left)
    if right is not None: pf.right_indent = Twips(right)
    pf.space_after = Pt(after / 20 if after else 0)
    if keep: pf.keep_with_next = True
    if text: run(p, text, size, bold, italic, lang)
    return p

def run(p, text, size=14, bold=False, italic=False, lang=None):
    r = p.add_run(text); r.font.size = Pt(size); r.bold = bold; r.italic = italic; r.font.name = "Times New Roman"
    rp = r._r.get_or_add_rPr(); rf = rp.find(qn("w:rFonts"))
    for a in ("w:ascii", "w:hAnsi", "w:cs", "w:eastAsia"): rf.set(qn(a), "Times New Roman")
    if lang:
        l = OxmlElement("w:lang"); l.set(qn("w:val"), lang); rp.append(l)
    return r

def body(head, text, size=14):
    p = para(first=1.25)
    if head: run(p, head + " ", size, bold=True)
    run(p, text, size); return p

def figure(path, width_cm, caption):
    p = para(align=AL.CENTER, keep=True); p.add_run().add_picture(path, width=Cm(width_cm))
    c = para(caption, 14, bold=False, align=AL.CENTER, after=120); return c

def cell_borders(table):
    tbl = table._tbl; pr = tbl.tblPr; b = OxmlElement("w:tblBorders")
    for e in ("top", "left", "bottom", "right", "insideH", "insideV"):
        x = OxmlElement("w:" + e); x.set(qn("w:val"), "single"); x.set(qn("w:sz"), "4"); x.set(qn("w:space"), "0"); x.set(qn("w:color"), "000000"); b.append(x)
    pr.append(b)

# ---------- титул ----------
para("УДК 004.032.26", 14, align=AL.JUSTIFY, after=240)
para("НЕЙРОСЕТЕВАЯ МОДЕЛЬ ЦЕНЫ ПОДЕРЖАННОЙ TOYOTA COROLLA И ИССЛЕДОВАНИЕ ЕЁ ЗАВИСИМОСТЕЙ МЕТОДОМ ЗАМОРАЖИВАНИЯ", 14, bold=True, align=AL.CENTER, after=120)
para(AUTHOR_RU, 14, bold=True, italic=True, align=AL.CENTER, keep=True)
para("Национальный исследовательский университет «Высшая школа экономики» в Перми,", 14, align=AL.CENTER)
para("614070, Россия, г. Пермь, ул. Студенческая, 38", 14, align=AL.CENTER)
para(EMAIL, 13, align=AL.CENTER, after=120)
para("Построена нейросетевая модель цены подержанной Toyota Corolla по 14 параметрам объявления. Данные взяты из открытого архива Drom.ru, после очистки и балансировки по годам отобрано 6000 примеров. Сети проектировались и обучались в Нейросимуляторе 5 и в Python (Keras); лучший перцептрон 14-8-1 показал на тесте среднюю ошибку 16,9% и медианную 11,4%. Методом замораживания входов показано, что цена определяется главным образом годом выпуска и годом объявления, а пробег на диапазоне 0-500 тыс. км снижает её на 15-41%. Модель пригодна для ориентировочной оценки цены и поиска завышенных и заниженных объявлений.", 13, left=284, right=283)
para("Ключевые слова: нейронные сети, подержанные автомобили, прогнозирование цены, метод замораживания, Нейросимулятор.", 13, left=284, right=283, after=240)

# ---------- основной текст ----------
body("Введение.", "Цена подержанного автомобиля важна покупателям, продавцам, банкам при оценке залога и страховым компаниям. Сервисы оценки опираются на цены объявлений, поэтому важны и точность модели, и понятность её логики. В найденных работах [1-8] цену прогнозируют линейной регрессией, деревьями, ансамблями и нейронными сетями, в том числе по фотографиям, и модели в основном сравнивают по точности. Вопрос о том, какие зависимости выучила сеть, остаётся на втором плане. Пермская научная школа ИИ использует для этого метод замораживания, когда один вход меняется, а остальные фиксируются [9, 10]. Цель работы: на открытых данных построить нейросетевую модель цены Toyota Corolla, проверить её в двух независимых средах (Нейросимулятор 5 и Keras) и исследовать зависимости методом замораживания. Особенность работы в том, что закономерности сверяются на двух реализациях сети, а год объявления введён отдельным входом, что позволяет отделить старение автомобиля от общего изменения цен на рынке.")
body("Постановка задачи и формирование DataSet.", "Источник данных: открытый архив объявлений Drom.ru за 2007-2025 годы, 12,1 млн строк, лицензия CC0 [11]. Чтобы убрать влияние марки, выбрана одна модель, Toyota Corolla (255 977 объявлений). Входы: X1 год выпуска, X2 год объявления, X3 пробег (тыс. км), X4 объём двигателя (л), X5 мощность (л.с.), X6 автоматическая КПП, X7 полный привод, X8 правый руль, X9 кузов универсал, X10 кузов хэтчбек, X11 продавец-фирма, X12-X14 регион (Сибирь, Дальний Восток, Урал). Выход D1: цена, тыс. руб. Оставлены объявления 2018-2025 годов (раньше архив неполон), бензиновые, не заднеприводные, кузова седан, универсал и хэтчбек; удалены объявления без пробега, с нереальным пробегом (заглушки 0, более 600 тыс. км или 60 тыс. км в год), с ценой вне диапазона от 30 тыс. до 3,5 млн руб. и дубликаты. Выбросы искались по остаткам пятикратной перекрёстной проверки градиентного бустинга: удалены объявления с остатком более 3,5 робастных сигм (9404 объявления, 4,4%); это аналог нейросетевого фильтра выбросов [13]. После очистки осталось 202 792 объявления. Дисбаланс по времени (ранних лет в архиве мало) убран выборкой поровну по годам объявления: по 750 примеров, всего 6000, разбиение 4200 / 1200 / 600 на обучающее, валидационное и тестовое множества. Коэффициенты Спирмена с ценой: год выпуска 0,88, мощность 0,63, правый руль -0,64, объём 0,50, пробег -0,44. Дисбаланс по регионам сохранён (Сибирь 56%, Дальний Восток 16%, Урал 15% выборки) и учтён как ограничение.")
body("Проектирование, обучение и тестирование.", "В Нейросимуляторе 5 [12] использованы многослойные перцептроны с активацией tanh, линейным масштабированием данных в диапазон от -1 до 1 и алгоритмом упругого распространения (Rprop); обучение шло до выхода кривой на плато (1000-2000 итераций). Сети с 1, 8 и 16 нейронами скрытого слоя сопоставлены с вариантами в Keras [14] (сигмоида, Adam, ранняя остановка по валидации), с RBF-сетью и линейной регрессией (табл. 1). Ошибки посчитаны на тесте из 600 примеров, которых сеть не видела.")
para("Таблица 1. Ошибки моделей на тестовом множестве", 14, align=AL.CENTER, keep=True)
rows = [("Модель", "MAPE, %", "Медиана, %", "MAE, тыс. руб.", "R²"),
        ("Нейросимулятор 14-1-1", "20,6", "13,9", "75,6", "0,929"),
        ("Нейросимулятор 14-8-1", "16,9", "11,4", "65,7", "0,942"),
        ("Нейросимулятор 14-16-1", "21,4", "14,5", "76,8", "0,927"),
        ("Keras 14-1-1", "23,9", "14,6", "80,5", "0,92"),
        ("Keras 14-8-1", "17,7", "12,1", "69,1", "0,94"),
        ("Keras 14-16-1", "18,2", "12,6", "71,0", "0,93"),
        ("Keras 14-16-8-1", "19,5", "13,4", "73,0", "0,93"),
        ("RBF-сеть 14-100-1", "32,3", "20,3", "121,4", "0,78"),
        ("Линейная регрессия", "41,7", "18,7", "120,0", "0,80")]
t = d.add_table(rows=len(rows), cols=5); t.alignment = WD_TABLE_ALIGNMENT.CENTER; t.autofit = False; cell_borders(t)
widths = [6.2, 2.4, 3.0, 3.6, 2.2]
for j, w in enumerate(widths): t.columns[j].width = Cm(w)
for i, r in enumerate(rows):
    for j, v in enumerate(r):
        c = t.cell(i, j); c.width = Cm(widths[j]); c.paragraphs[0].alignment = AL.LEFT if j == 0 else AL.CENTER
        run(c.paragraphs[0], v, 12, bold=(i == 0))
para(after=60)
body("", "Лучшей в обеих средах оказалась сеть с 8 скрытыми нейронами: MAPE 16,9% в Нейросимуляторе и 17,7% в Keras (рис. 1). Сеть с одним нейроном заметно хуже, а увеличение числа нейронов до 16 и второй скрытый слой качества не дают. Ухудшение 14-16-1 в Нейросимуляторе (21,4%), вероятно, связано со случайной инициализацией весов и недообучением широкой сети, а не с особенностью программы: в Keras эти архитектуры различаются на 0,5 п.п. RBF-сети и линейная регрессия существенно хуже. Медианная ошибка 11,4% означает, что у половины объявлений прогноз отличается меньше чем на 11%; в пределах 10%, 20% и 30% оказываются 44%, 73% и 84% тестовых примеров. Робастный разброс остатков градиентного бустинга на этих данных около 15%, поэтому ошибка 17% близка к пределу, достижимому по имеющимся входам.")
figure("fig1.png", 14.5, "Рисунок 1. Результат тестирования сети 14-8-1 в Нейросимуляторе 5")
body("Исследование предметной области.", "Значимость входов оценена перестановкой (рост MAPE при перемешивании входа) на ансамбле из пяти сетей 14-8-1 в Keras (рис. 2). Значимы два входа: год выпуска (+76,5 п.п.) и год объявления (+18,2 п.п.), остальные дают менее 2 п.п. Малая значимость пробега (1,8 п.п.), вероятно, объясняется его связью с возрастом автомобиля.")
figure("fig2.png", 9.0, "Рисунок 2. Значимость входных параметров")
body("", "Зависимости исследованы методом замораживания на трёх эталонных автомобилях из тестовой выборки: 2000 г. (пробег 286 тыс. км, 1,5 л, 100 л.с., правый руль), 2006 г. (209 тыс. км, 1,6 л, 110 л.с.) и 2014 г. (45 тыс. км, 1,6 л, 122 л.с.). Менялся один вход, остальные оставались равными значениям эталона. Одни и те же 167 наборов входов подавались в Нейросимулятор и в ансамбль Keras (рис. 3).")
figure("fig3.png", 12.8, "Рисунок 3. Замораживание: Нейросимулятор (чёрные линии) и Keras (серые), столбцы справа показывают изменение цены при включении признака")
body("", "Год объявления при замороженных остальных входах поднимает цену одной и той же машины в 2025 г. относительно 2018 г. на 81-104% (Нейросимулятор) и 94-114% (Keras): это общее изменение цен на рынке за период, а не свойство автомобиля. Рост пробега от 0 до 500 тыс. км снижает цену на 22, 19 и 41% (Нейросимулятор) и 15, 30 и 37% (Keras) для старой, средней и новой машины. Кривые двух реализаций по году выпуска, году объявления и пробегу совпадают по форме (коэффициент корреляции 0,98-1,00). Для мощности согласие есть у старой и средней машины, у новой кривые расходятся (корреляция -0,68), поскольку таких сочетаний входов в данных мало. Знак эффекта совпал для полного привода (от -1 и -2% у старой до +15 и +18% у новой), для кузова универсал у старой (-18 и -15%) и новой (+26 и +23%) машины, для правого руля у новой (-20 и -17%). Знак не совпал для правого руля у старой и средней машины, для остальных признаков выводы ненадёжны.")
body("Заключение.", "Построена и проверена в двух средах нейросетевая модель цены Toyota Corolla: средняя ошибка 16,9% (Нейросимулятор) и 17,7% (Keras), медианная около 11-12%. Методом замораживания установлено, что цена определяется годом выпуска и годом объявления, пробег снижает её на 15-41%, а крупные эффекты воспроизводятся в обеих реализациях. Практическая ценность: ориентировочная оценка цены, поиск завышенных и заниженных объявлений, учёт сдвига рынка по времени. Ограничения: используются цены объявлений, а не сделок; выборка смещена к Сибири и Дальнему Востоку; зависимости показывают связи в данных, а не причинные эффекты; малозначимые признаки интерпретировать нельзя. Код и данные: https://github.com/Matvey26-hse/Used-Cars-Market.")

# ---------- литература (11 пт, как в шаблоне) ----------
para("Библиографический список", 14, bold=True, align=AL.CENTER, after=0)
refs = [
 "Мезин Е.А. Прототип гибридной интеллектуальной системы массовой оценки рыночной стоимости // Прикладная математика и вопросы управления. 2025. № 2. С. 117-130. DOI 10.15593/2499-9873/2025.2.08.",
 "Li E., Lin B. Predicting used car prices with deep learning. Stanford CS230 project report. [Электронный ресурс]. Режим доступа: https://cs230.stanford.edu/projects_fall_2021/reports/102475818.pdf",
 "Zhu A. Pre-Owned Car Price Prediction Using Machine Learning Techniques // Proc. DAML 2023. SciTePress, 2023. P. 356-360. DOI 10.5220/0012810100003885.",
 "Lin J. Predicting Used Car Price Based on Machine Learning // Proc. ECAI 2024. SciTePress, 2024. P. 553-560. DOI 10.5220/0013270500004568.",
 "Huang D. Predicted Used Car Price in the UK Using Linear Regression and Machine Learning Models. SciTePress, 2025. [Электронный ресурс]. Режим доступа: https://www.scitepress.org/publishedPapers/2025/138290/pdf/index.html",
 "Ковпак Е.О., Орлов Ф.І. Порівняльний аналіз моделей машинного навчання і регресій для прогнозування ціни легкового авто // Вісник ХНУ ім. В.Н. Каразіна. Серія «Економічна». 2019. Вип. 97. DOI 10.26565/2311-2379-2019-97-04.",
 "Reddy S.N., Kumar S. A Comparative Analysis of XGBoost Model and AdaBoost Regressor for Prediction of Used Car Price // Proc. AI4IoT 2023. SciTePress, 2023. P. 441-446. DOI 10.5220/0012510700003739.",
 "Yang R.R., Chen S., Chou E. AI Blue Book: Vehicle Price Prediction using Visual Features. arXiv:1803.11227. [Электронный ресурс]. Режим доступа: https://arxiv.org/abs/1803.11227",
 "Ясницкий Л.Н., Мезенцев А.С. Об управлении химическим составом сырьевого материала и режимом плавки для обеспечения требуемых механических свойств стальных изделий серийного производства // Прикладная математика и вопросы управления. 2023. № 3. С. 109-126. DOI 10.15593/2499-9873/2023.3.08.",
 "Ясницкий Л.Н. Интеллектуальные системы. М.: Лаборатория знаний, 2016. 221 с.",
 "Resaled cars from drom.ru archive (2007-2025): открытый набор данных объявлений, автор assaabramovich, Kaggle, лицензия CC0. [Электронный ресурс]. Режим доступа: https://www.kaggle.com/datasets/assaabramovich/resaled-cars-from-drom-ruarchive-2018-2023. Парсер архива: https://github.com/zavzyatiy/drom_archive_parser",
 "Черепанов Ф.М., Ясницкий Л.Н. Нейросимулятор 4.0. Свидетельство о регистрации программы для ЭВМ RUS 2014612546. Заявка № 2014610341 от 15.01.2014.",
 "Черепанов Ф.М., Ясницкий Л.Н. Нейросетевой фильтр для исключения выбросов в статистической информации // Вестник Пермского университета. Серия: Математика. Механика. Информатика. 2008. № 4. С. 151-155.",
 "Chollet F. Keras. 2015. [Электронный ресурс]. Режим доступа: https://keras.io",
]
for i, r in enumerate(refs, 1):
    p = para(f"{i}. {r}", 11, align=AL.JUSTIFY, left=357); p.paragraph_format.first_line_indent = Twips(-357)

# ---------- англоязычный блок ----------
para("", 14)
para("NEURAL NETWORK MODEL OF THE PRICE OF A USED TOYOTA COROLLA AND ITS STUDY BY THE FREEZING METHOD", 14, bold=True, align=AL.CENTER, after=120, lang="en-US")
para(AUTHOR_EN, 14, bold=True, italic=True, align=AL.CENTER, keep=True, lang="en-US")
para("HSE University,", 14, align=AL.CENTER, lang="en-US")
para("Str. Studencheskaya, 38, Perm, Russia, 614070", 14, align=AL.CENTER, lang="en-US")
para(EMAIL, 13, align=AL.CENTER, after=120, lang="en-US")
para("A neural network model of the price of a used Toyota Corolla based on 14 listing parameters was built. The data come from the open Drom.ru archive; after cleaning and balancing by listing year, 6000 examples were selected. Networks were designed and trained in Neurosimulator 5 and in Python (Keras). The best perceptron 14-8-1 had a mean test error of 16.9% and a median error of 11.4%. The freezing method of input parameters showed that the price is determined mainly by the year of manufacture and the year of the listing, while mileage from 0 to 500 thousand km lowers it by 15-41%. The model is suitable for a rough price estimate and for finding overpriced and underpriced listings.", 13, align=AL.JUSTIFY, lang="en-US")
para("Keywords: neural networks, used cars, price forecasting, freezing method, Neurosimulator.", 13, align=AL.JUSTIFY, lang="en-US")
d.save("article_okulov.docx")
print("saved")
