"""Создать полный Word-отчёт с оформлением предоставленной ЛР 2.

Из каталога lab3: python build_reports/build_report.py --template /путь/к/образцу.docx
"""

import argparse
import json
from pathlib import Path
import shutil
import sys

from docx import Document
from docx.enum.table import WD_CELL_VERTICAL_ALIGNMENT, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_LINE_SPACING
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor, Twips
import pandas as pd

BUILD_DIRECTORY = Path(__file__).resolve().parent
LAB_DIRECTORY = BUILD_DIRECTORY.parent
if str(LAB_DIRECTORY) not in sys.path:
    sys.path.insert(0, str(LAB_DIRECTORY))

from prepare_analysis import BASE, RESULTS, FEATURES, NAMES, SOURCE_URL
from build_reports.report_results import write_results, teacher_review_texts

OUTPUT = BASE / "Отчёт_ЛР3_Кластеризация.docx"
TEMPLATE = BUILD_DIRECTORY / "template" / "Оформление_ЛР2.docx"


def number(value, digits=4):
    return f"{value:.{digits}f}".replace(".", ",")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--template", type=Path, default=None)
    args = parser.parse_args()
    if args.template is not None:
        TEMPLATE.parent.mkdir(exist_ok=True)
        shutil.copyfile(args.template, TEMPLATE)
    if not TEMPLATE.exists():
        raise FileNotFoundError("Укажите образец: --template /путь/к/отчёту_ЛР2.docx")
    d = Document(TEMPLATE)
    # Сохраняем титульную страницу целиком, включая авторов, группу и преподавателя.
    body = d._element.body
    title_end = next(child for child in body if child.tag == qn("w:p")
                     and child.find(".//" + qn("w:sectPr")) is not None)
    remove = False
    for child in list(body):
        if remove and child.tag != qn("w:sectPr"):
            body.remove(child)
        if child is title_end:
            remove = True
    used_images = set(d._element.xpath("//@r:embed"))
    for rid, relation in list(d.part.rels.items()):
        if relation.reltype.endswith("/image") and rid not in used_images:
            d.part.drop_rel(rid)

    def font(run, size=14, bold=False, name="Times New Roman"):
        run.font.name, run.font.size, run.font.bold = name, Pt(size), bold
        run.font.color.rgb = RGBColor(0, 0, 0)
        for key in ["ascii", "hAnsi", "eastAsia", "cs"]:
            run._element.get_or_add_rPr().rFonts.set(qn("w:" + key), name)

    for p in d.paragraphs:
        if "ЛАБОРАТОРНАЯ РАБОТА №" in p.text:
            p.clear()
            font(p.add_run("ЛАБОРАТОРНАЯ РАБОТА №3"), bold=True)
        elif "«Классификация»" in p.text:
            p.clear()
            font(p.add_run("«Кластеризация»"), bold=True)
            p.add_run().add_break()
            font(p.add_run("по дисциплине «Методы анализа данных»"), size=12)

    normal = d.styles["Normal"]
    normal.font.name, normal.font.size = "Times New Roman", Pt(14)
    pf = normal.paragraph_format
    pf.alignment, pf.first_line_indent = WD_ALIGN_PARAGRAPH.JUSTIFY, Cm(1.25)
    pf.line_spacing_rule = WD_LINE_SPACING.ONE_POINT_FIVE
    pf.space_before = pf.space_after = Pt(0)
    for name in ["Heading 1", "Heading 2"]:
        style = d.styles[name]
        style.font.name, style.font.size = "Times New Roman", Pt(14)
        style.font.bold, style.font.color.rgb = True, RGBColor(0, 0, 0)
        pf = style.paragraph_format
        pf.first_line_indent, pf.left_indent = Cm(1.25), Cm(0)
        pf.alignment = WD_ALIGN_PARAGRAPH.LEFT
        pf.space_before, pf.space_after = Pt(12), Pt(8)
        pf.line_spacing_rule = WD_LINE_SPACING.ONE_POINT_FIVE
        pf.keep_with_next, pf.page_break_before = True, False
    section = d.sections[-1]
    section.page_width, section.page_height = Cm(21), Cm(29.7)
    section.left_margin, section.right_margin = Cm(3), Cm(1.5)
    section.top_margin = section.bottom_margin = Cm(2)
    d.core_properties.title = "Лабораторная работа №3. Кластеризация"
    d.core_properties.subject = "Rice: Gaussian Mixture (EM) и иерархическая кластеризация Ward"
    d.core_properties.keywords = "Rice, кластеризация, корреляции, GMM, EM, Ward, силуэт"
    d.core_properties.comments = ""
    table_number, figure_number = 0, 0

    def text(value):
        return d.add_paragraph(value)

    def heading(value, new_page=True, level=1):
        p = d.add_heading(value, level=level)
        p.paragraph_format.page_break_before = new_page
        return p

    def table(caption, headers, rows, widths=None):
        nonlocal table_number
        table_number += 1
        p = d.add_paragraph(f"Таблица {table_number}. {caption}")
        p.alignment = WD_ALIGN_PARAGRAPH.RIGHT
        pf = p.paragraph_format
        pf.first_line_indent, pf.line_spacing = Cm(0), 1.0
        pf.space_before, pf.space_after, pf.keep_with_next = Pt(7), Pt(4), True
        for run in p.runs:
            font(run, 12)
        t = d.add_table(rows=1, cols=len(headers))
        t.style = "Table Grid"
        for cell, val in zip(t.rows[0].cells, headers):
            cell.text = str(val)
        t.rows[0]._tr.get_or_add_trPr().append(OxmlElement("w:tblHeader"))
        for row in rows:
            for cell, val in zip(t.add_row().cells, row):
                cell.text = str(val)
        available = section.page_width.twips - section.left_margin.twips - section.right_margin.twips
        weights = widths or [1] * len(headers)
        column_widths = [round(available * w / sum(weights)) for w in weights]
        column_widths[-1] += available - sum(column_widths)
        t.alignment, t.autofit = WD_TABLE_ALIGNMENT.CENTER, False
        preferred = t._tbl.tblPr.find(qn("w:tblW"))
        preferred.set(qn("w:type"), "dxa")
        preferred.set(qn("w:w"), str(available))
        for col, width in zip(t.columns, column_widths):
            col.width = Twips(width)
        for i, row in enumerate(t.rows):
            row._tr.get_or_add_trPr().append(OxmlElement("w:cantSplit"))
            for cell, width in zip(row.cells, column_widths):
                cell.width, cell.vertical_alignment = Twips(width), WD_CELL_VERTICAL_ALIGNMENT.CENTER
                for p in cell.paragraphs:
                    p.alignment = WD_ALIGN_PARAGRAPH.LEFT
                    pf = p.paragraph_format
                    pf.first_line_indent, pf.line_spacing = Cm(0), 1.0
                    pf.space_before = pf.space_after = Pt(3)
                    pf.keep_with_next = i < len(t.rows) - 1
                    for run in p.runs:
                        font(run, 10 if len(headers) >= 6 else 11, i == 0)

    def figure(filename, caption, width=16):
        nonlocal figure_number
        figure_number += 1
        p = d.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        pf = p.paragraph_format
        pf.first_line_indent, pf.line_spacing, pf.keep_with_next = Cm(0), 1.0, True
        p.add_run().add_picture(str(RESULTS / filename), width=Cm(width))
        p = d.add_paragraph(f"Рис. {figure_number} – {caption}")
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        pf = p.paragraph_format
        pf.first_line_indent, pf.line_spacing, pf.space_after = Cm(0), 1.0, Pt(12)
        for run in p.runs:
            font(run, 12)

    summary = json.loads((RESULTS / "summary.json").read_text(encoding="utf-8"))
    desc = pd.read_csv(RESULTS / "descriptive_statistics.csv", index_col="Feature")
    balance = pd.read_csv(RESULTS / "class_balance.csv", index_col="Class")
    review = teacher_review_texts(pd.read_csv(RESULTS / "parameter_search.csv"), balance)
    norm = pd.read_csv(RESULTS / "normality_shapiro.csv", index_col="Feature")
    outliers = pd.read_csv(RESULTS / "outliers_iqr.csv", index_col="Feature")
    pairs = pd.read_csv(RESULTS / "correlation_pairs.csv")
    scaling = pd.read_csv(RESULTS / "scaling.csv", index_col="Feature")
    pca = pd.read_csv(RESULTS / "pca_variance.csv")

    heading("Цель работы", new_page=False)
    text("Изучение алгоритмов кластеризации, методов оценки качества разбиения и "
         "интерпретации групп объектов на примере морфологических характеристик зёрен риса.")
    text("Выполнены дескриптивный и корреляционный анализ, проверка выбросов и стандартизация. "
         "По матрицам рассеивания выбраны Gaussian Mixture (EM-алгоритм) и иерархический "
         "метод Ward. Число групп определено силуэтным анализом; результаты сопоставлены "
         "по внутренним и внешним метрикам. Исследованы влияние типа ковариации GMM, "
         "устойчивость разбиений и геометрический смысл выделенных групп.")
    text("Все алгоритмы обучаются без Class. Известные сорта используются после выбора "
         "параметров для внешней оценки. Цель — описать структуру имеющихся 3810 объектов; "
         "независимая проверка прогноза для новых зёрен в задачу не входит.")

    heading("1 Дескриптивный анализ")
    heading("1.1 Датасет и постановка задачи", new_page=False, level=2)
    text("Использован Rice (Cammeo and Osmancik) из UCI Machine Learning Repository: "
         "3810 зёрен риса, семь морфологических признаков и известный сорт Class. "
         "Задача кластеризации — выделить группы по сходству геометрии зёрен и затем "
         "проверить их соответствие сортам. Метки исключены из матрицы признаков и "
         "не используются при масштабировании, PCA, отборе переменных и настройке методов.")
    table("Переменные датасета", ["Переменная", "Смысл и тип"], [
        ["Area", "Площадь зерна, число пикселей; количественный дискретный."],
        ["Perimeter", "Периметр границы зерна; количественный непрерывный."],
        ["Major_Axis_Length", "Длина большой оси эквивалентного эллипса; непрерывный."],
        ["Minor_Axis_Length", "Длина малой оси эквивалентного эллипса; непрерывный."],
        ["Eccentricity", "Эксцентриситет эквивалентного эллипса; непрерывный."],
        ["Convex_Area", "Площадь выпуклой оболочки, число пикселей; дискретный."],
        ["Extent", "Отношение площади к площади ограничивающего прямоугольника; непрерывный."],
        ["Class", "Известный сорт: Osmancik / Cammeo; категориальный, только для внешней оценки."],
    ], [4.5, 12])
    text("Размер исходной таблицы — 3810 × 8, матрицы признаков — 3810 × 7. "
         "При чтении ARFF числовые столбцы представлены float64; значения Area и Convex_Area "
         "целочисленны. Пропусков и совпадающих векторов признаков нет. Исходный файл "
         "побайтово совпадает с копией, использованной в отчёте по классификации.")
    table("Известные сорта — справочная информация", ["Сорт", "Количество", "Доля, %"], [
        [label, int(row.Count), number(row.Percent, 2)] for label, row in balance.iterrows()
    ])
    text(review["balance"])
    text("Эталонные классы скрыты от алгоритмов и нужны для внешней оценки. "
         "Число кластеров определяется отдельно, без фиксации по числу сортов.")

    heading("1.2 Описательные статистики", new_page=True, level=2)
    table("Основные характеристики признаков", ["Признак", "Среднее", "s", "Min", "Медиана", "Max"], [
        [NAMES[f], *[number(desc.loc[f, key], 4 if f in ["Eccentricity", "Extent"] else 2)
                     for key in ["mean", "std", "min", "50%", "max"]]] for f in FEATURES
    ], [3.2, 2, 2, 2, 2, 2])
    text("Для всех признаков n = 3810; s — выборочное стандартное отклонение с делителем "
         "n − 1. Полные квартили, дисперсии и асимметрии сохранены в descriptive_statistics.csv. "
         "Различие единиц измерения существенно: средняя площадь составляет 12667,73, "
         "а средний эксцентриситет — 0,8869. Без масштабирования евклидово расстояние "
         "определялось бы преимущественно площадями.")
    figure("01_distributions.png", "Распределения признаков по всей выборке", width=16)

    heading("1.3 Оценка нормальности и выбросов", new_page=True, level=2)
    text("Гистограммы показывают форму распределений без использования меток сортов. "
         "Дополнительно применён критерий Шапиро–Уилка: H₀ — распределение признака "
         "нормально, уровень значимости для каждой проверки α = 0,05. При большом объёме "
         "выборки критерий чувствителен к небольшим отклонениям, поэтому результаты "
         "рассматриваются совместно с гистограммами.")
    table("Критерий Шапиро–Уилка", ["Признак", "W", "p"], [
        [NAMES[f], number(norm.loc[f, "W"]), f"{norm.loc[f, 'p_value']:.2e}".replace(".", ",")]
        for f in FEATURES
    ], [7, 4, 5])
    text("Для всех семи признаков p < 0,05, гипотеза нормальности отвергается. "
         "Это не запрещает кластеризацию. Стандартизация меняет масштаб и центр, "
         "но не превращает распределение в нормальное. Одномерные тесты также "
         "не определяют форму многомерных кластеров.")
    text("Потенциальные выбросы определены отдельно по каждому признаку: значения "
         "ниже Q₁ − 1,5·IQR или выше Q₃ + 1,5·IQR, где IQR = Q₃ − Q₁. "
         "Такой флаг указывает на крайнее значение, но сам по себе не доказывает ошибку.")
    table("Потенциальные выбросы по правилу IQR", ["Признак", "Количество", "Доля, %"], [
        [NAMES[f], int(outliers.loc[f, "Count"]), number(outliers.loc[f, "Percent"], 2)]
        for f in FEATURES
    ])
    text(f"Хотя бы по одному признаку отмечено {summary['outliers_iqr_any']} объектов "
         f"({number(100 * summary['outliers_iqr_any'] / summary['n'], 2)}%). "
         "Сумма отметок по столбцам выше числа объектов, поскольку флаги пересекаются. "
         "Все площади и длины положительны; большая ось не короче малой, выпуклая "
         "оболочка не меньше зерна, эксцентриситет и заполненность лежат от 0 до 1. "
         "Нарушений этих ограничений нет. Причин считать отмеченные строки ошибками "
         "не установлено, поэтому используются все 3810 наблюдений. Условие отсутствия "
         "статистических выбросов буквально не выполнено; влияние крайних объектов "
         "проверено отдельным экспериментом в разделе 6.")
    figure("02_outliers.png", "Диаграммы размаха в сопоставимом масштабе")

    heading("2 Корреляционный анализ")
    text("Корреляции рассчитаны по всем 3810 наблюдениям. В отчёте по классификации "
         "корреляционная матрица строилась на обучающем подмножестве, поэтому здесь "
         "она вычислена заново. Для основной оценки линейной связи использован "
         "коэффициент Пирсона.")
    figure("03_correlations.png", "Матрица корреляций Пирсона", width=14)
    text("Рабочий порог сильного дублирования — |r| ≥ 0,95. Это эвристика "
         "для уменьшения повторного вклада одинаковых геометрических свойств "
         "в расстояния, а не статистический уровень значимости.")
    table("Пары с |r Пирсона| ≥ 0,95", ["Пара признаков", "Пирсон"], [
        [f"{row.Feature_1} / {row.Feature_2}", number(row.Pearson, 5)]
        for row in pairs.itertuples() if row.Abs_Pearson >= .95
    ], [10, 6])

    heading("2.1 Избыточность и варианты сокращения", new_page=True, level=2)
    table("Сокращение набора признаков", ["Признак", "Решение и основание"], [
        ["Area", "Оставить как непосредственно измеренную характеристику размера."],
        ["Convex_Area", "Убрать: почти полное дублирование Area."],
        ["Perimeter", "Убрать: |r| > 0,95 с большой осью и обеими площадями."],
        ["Major_Axis_Length", "Оставить: длина зерна; после двух удалений |r| < 0,95."],
        ["Minor_Axis_Length", "Оставить: ширина зерна; после двух удалений |r| < 0,95."],
        ["Eccentricity", "Оставить как меру вытянутости; учесть зависимость от осей."],
        ["Extent", "Оставить: заполненность прямоугольника, слабые парные корреляции."],
    ], [4.5, 12])
    text("Для обоих методов принят набор из пяти признаков: Area, Major_Axis_Length, Minor_Axis_Length, "
         "Eccentricity и Extent. Среди них максимальная абсолютная парная корреляция "
         "равна 0,90301 (Area и Major_Axis_Length). Удаление двух переменных уменьшает "
         "линейное дублирование, но не устраняет всю геометрическую зависимость.")
    text("В частности, эксцентриситет определяется осями эллипса: "
         "e = √(1 − (b/a)²), где a — Major_Axis_Length, b — Minor_Axis_Length. "
         f"Максимальная ошибка этой формулы в данных — "
         f"{summary['eccentricity_formula_max_error']:.2e}. "
         "Кроме того, Area близка к площади эквивалентного эллипса πab/4: "
         f"медиана относительного различия — "
         f"{number(100 * summary['ellipse_area_relative_error_median'], 2)}%, "
         f"95-й процентиль — {number(100 * summary['ellipse_area_relative_error_q95'], 2)}%. "
         "Таким образом, небольшая парная корреляция не гарантирует отсутствия "
         "нелинейной или совместной избыточности.")
    text(review["redundancy"])
    text("Информационная значимость оценивается по вариативности, смыслу и избыточности. "
         "Постоянных признаков нет. Слабая корреляция Extent с другими переменными "
         "не гарантирует полезности для кластеризации. Важность из модели классификации "
         "в отбор не переносится, чтобы не использовать эталонный ответ.")

    heading("2.2 Объединение признаков: диагностика PCA", new_page=True, level=2)
    text("В качестве альтернативы удалению переменных исследована структура дисперсии "
         "всех семи стандартизированных признаков методом PCA. Это диагностический расчёт "
         "без построения кластеров; поворот координат не использует Class.")
    table("Объяснённая дисперсия PCA", ["Компонента", "Доля, %", "Накопленная доля, %"], [
        [int(row.Component), number(100 * row.Explained_ratio, 3),
         number(100 * row.Cumulative_ratio, 3)] for row in pca.itertuples()
    ])
    text(f"Три компоненты сохраняют {number(100 * summary['pca_first3_explained'], 3)}% "
         "дисперсии, две — 86,839%. Это согласуется с высокой геометрической избыточностью. "
         "При необходимости признаки можно объединить в три компоненты с потерей "
         "около 0,292% общей дисперсии. Компоненты некоррелированы, но это не означает "
         "их статистическую независимость.")
    text(review["pca_geometry"])

    heading("3 Стандартизация данных")
    text("Применён StandardScaler: zⱼ = (xⱼ − μⱼ)/σⱼ, где μⱼ и σⱼ вычислены "
         "по всей исследуемой выборке, σⱼ использует делитель n. Здесь решается "
         "описательная задача группировки имеющихся объектов, без отдельного тестового "
         "набора и прогноза для новых наблюдений. Class при оценке параметров не используется.")
    text("Выбор стандартизации соответствует заданию: она приводит признаки "
         "к среднему 0 и дисперсии 1 и делает их масштабы сопоставимыми. "
         "MinMaxScaler не выбран, поскольку его масштаб напрямую зависит от крайних "
         "значений. StandardScaler также чувствителен к выбросам; наличие IQR-флагов "
         "учитывается, но без подтверждённых ошибок автоматическое обрезание не выполняется.")
    table("Параметры StandardScaler", ["Признак", "μ", "σ (ddof = 0)"], [
        [NAMES[f], number(scaling.loc[f, "Mean"]), number(scaling.loc[f, "Scale_ddof0"])]
        for f in FEATURES
    ], [7, 4.5, 5])
    text("Проверено: средние преобразованных столбцов близки к 0 с погрешностью "
         "не более 10⁻¹², стандартные отклонения с делителем n равны 1 с машинной "
         "точностью. Корреляции Пирсона не изменились. Таким образом, стандартизация "
         "устраняет различие масштабов, а уменьшение избыточности требует отдельного решения.")
    text("Сохранены стандартизированные таблицы для всех семи признаков и для "
         "выбранного набора из пяти. Метки сортов лежат в отдельном reference_labels.csv; "
         "порядок строк зафиксирован столбцом Row во всех файлах.")

    heading("3.1 Матрица всех признаков", new_page=True, level=2)
    text("Все 3810 наблюдений показаны одинаковым цветом, без раскраски по сортам. "
         "Вне диагонали представлены двумерные проекции, на диагонали — гистограммы. "
         "Обозначения Major axis, Minor axis и Convex area соответствуют "
         "Major_Axis_Length, Minor_Axis_Length и Convex_Area.")
    figure("04_scatter_all.png", "Матрица рассеивания семи стандартизированных признаков")
    text("Узкие почти линейные полосы между площадями и другими характеристиками "
         "размера отражают избыточность. Масштабирование не меняет форму этих зависимостей.")

    heading("3.2 Матрица после удаления двух дублей", new_page=True, level=2)
    text("На рисунке показан выбранный набор из пяти переменных. "
         "Отдельные двумерные проекции помогают оценить вытянутость, плотность "
         "и возможное перекрытие областей, но не доказывают существование определённого "
         "числа кластеров в полном пространстве.")
    figure("05_scatter_reduced.png", "Матрица для Area, двух осей, Eccentricity и Extent")
    text("Вытянутые облака мотивируют GMM с полной ковариацией и сравнение с Ward. "
         "Визуальная гипотеза о двух группах проверяется далее по силуэту.")

    write_results(heading, text, table, figure, number)

    for i, filename in enumerate(["prepare_analysis.py", "clustering_analysis.py"]):
        heading("Приложение " + ("А. Предобработка и анализ данных" if i == 0
                                  else "Б. Кластеризация и оценка качества"))
        text("Полный листинг " + filename + ". Воспроизведение: python " + filename + ".")
        for line in (BASE / filename).read_text(encoding="utf-8").splitlines():
            p = d.add_paragraph()
            pf = p.paragraph_format
            pf.first_line_indent = pf.left_indent = Cm(0)
            pf.line_spacing = Pt(8.5 if line.strip() else 4)
            pf.space_before = pf.space_after = Pt(0)
            p.alignment = WD_ALIGN_PARAGRAPH.LEFT
            font(p.add_run(line), 7.5, name="Consolas")

    d.save(OUTPUT)
    print(OUTPUT)
    print(f"Таблиц результатов: {table_number}; рисунков: {figure_number}")


if __name__ == "__main__":
    main()
