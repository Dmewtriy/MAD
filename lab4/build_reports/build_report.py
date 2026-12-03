"""Собрать отчёт ЛР 4 по сохранённым результатам с оформлением текущей РГР.

Запуск из корня проекта: lab3/.venv/bin/python lab4/build_reports/build_report.py
Шаблон содержит титульный лист и стили РГР; исходный отчёт РГР не изменяется.
"""

import json
from pathlib import Path
import sys

from docx import Document
from docx.enum.table import WD_CELL_VERTICAL_ALIGNMENT, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor, Twips
import pandas as pd

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE))
from config import FEATURES, NAMES, SOURCE_URL

RESULTS = BASE / "results"
TEMPLATE = Path(__file__).resolve().parent / "template" / "Оформление_РГР.docx"
OUTPUT = BASE / "ЛР4_Бикмухаметов_АВТ-314.docx"


def format_number(value, digits=4):
    return f"{float(value):.{digits}f}".replace(".", ",")


def format_scientific(value, digits=2):
    return f"{float(value):.{digits}e}".replace(".", ",")


def set_font(run, size=14, bold=False):
    run.font.name = "Times New Roman"
    run.font.size = Pt(size)
    run.font.bold = bold
    run.font.color.rgb = RGBColor(0, 0, 0)
    for key in ["ascii", "hAnsi", "eastAsia", "cs"]:
        run._element.get_or_add_rPr().rFonts.set(qn("w:" + key), "Times New Roman")


class Report:
    """Оформление абзацев, таблиц и рисунков по шаблону РГР."""

    def __init__(self):
        self.document = Document(TEMPLATE)
        self.table_number = 0
        self.figure_number = 0
        for paragraph in self.document.paragraphs:
            for run in paragraph.runs:
                if "РАСЧЁТНО-ГРАФИЧЕСКАЯ РАБОТА" in run.text:
                    run.text = run.text.replace("РАСЧЁТНО-ГРАФИЧЕСКАЯ РАБОТА", "ЛАБОРАТОРНАЯ РАБОТА №4")
                if "«Кластеризация»" in run.text:
                    run.text = run.text.replace("«Кластеризация»", "«Факторный анализ»")
        props = self.document.core_properties
        props.title = "Лабораторная работа №4. Факторный анализ"
        props.subject = "Rice: PCA, Varimax, критерии Кайзера, KMO и Бартлетта"
        props.keywords = "Rice, PCA, Varimax, KMO, Bartlett, факторный анализ"
        props.comments = ""

    def text(self, value):
        return self.document.add_paragraph(value)

    def heading(self, value, level=1, new_page=True):
        paragraph = self.document.add_heading(value, level=level)
        paragraph.paragraph_format.page_break_before = new_page
        return paragraph

    def table(self, caption, headers, rows, widths=None, emphasize=None):
        self.table_number += 1
        paragraph = self.document.add_paragraph(f"Таблица {self.table_number}. {caption}")
        paragraph.alignment = WD_ALIGN_PARAGRAPH.RIGHT
        paragraph_format = paragraph.paragraph_format
        paragraph_format.first_line_indent, paragraph_format.line_spacing = Cm(0), 1.0
        paragraph_format.space_before, paragraph_format.space_after, paragraph_format.keep_with_next = Pt(7), Pt(4), True
        for run in paragraph.runs:
            set_font(run, 12)
        table = self.document.add_table(rows=1, cols=len(headers))
        table.style = "Table Grid"
        table.alignment, table.autofit = WD_TABLE_ALIGNMENT.CENTER, False
        for cell, value in zip(table.rows[0].cells, headers):
            cell.text = str(value)
        table.rows[0]._tr.get_or_add_trPr().append(OxmlElement("w:tblHeader"))
        for row in rows:
            for cell, value in zip(table.add_row().cells, row):
                cell.text = str(value)
        section = self.document.sections[-1]
        available = section.page_width.twips - section.left_margin.twips - section.right_margin.twips
        weights = widths or [1] * len(headers)
        column_widths = [round(available * v / sum(weights)) for v in weights]
        column_widths[-1] += available - sum(column_widths)
        preferred = table._tbl.tblPr.find(qn("w:tblW"))
        preferred.set(qn("w:type"), "dxa")
        preferred.set(qn("w:w"), str(available))
        for column, width in zip(table.columns, column_widths):
            column.width = Twips(width)
        for row_index, row in enumerate(table.rows):
            row._tr.get_or_add_trPr().append(OxmlElement("w:cantSplit"))
            for column_index, (cell, width) in enumerate(zip(row.cells, column_widths)):
                cell.width = Twips(width)
                cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
                for para in cell.paragraphs:
                    para.alignment = WD_ALIGN_PARAGRAPH.LEFT
                    paragraph_format = para.paragraph_format
                    paragraph_format.first_line_indent, paragraph_format.line_spacing = Cm(0), 1.0
                    paragraph_format.space_before = paragraph_format.space_after = Pt(3)
                    paragraph_format.keep_with_next = row_index < len(table.rows) - 1
                    bold = row_index == 0 or bool(emphasize and emphasize(row_index, column_index))
                    for run in para.runs:
                        set_font(run, 10 if len(headers) >= 6 else 11, bold)
        return table

    def figure(self, filename, caption, width=16):
        self.figure_number += 1
        paragraph = self.document.add_paragraph()
        paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
        paragraph_format = paragraph.paragraph_format
        paragraph_format.first_line_indent, paragraph_format.line_spacing, paragraph_format.keep_with_next = Cm(0), 1.0, True
        paragraph.add_run().add_picture(str(RESULTS / filename), width=Cm(width))
        paragraph = self.document.add_paragraph(f"Рис. {self.figure_number} – {caption}")
        paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
        paragraph_format = paragraph.paragraph_format
        paragraph_format.first_line_indent, paragraph_format.line_spacing, paragraph_format.space_after = Cm(0), 1.0, Pt(12)
        for run in paragraph.runs:
            set_font(run, 12)


def load_report_results():
    """Прочитать готовые CSV/JSON; расчёты здесь не выполняются."""
    preparation_summary = json.loads((RESULTS / "preparation_summary.json").read_text())
    factor_summary = json.loads((RESULTS / "factor_summary.json").read_text())
    adequacy = json.loads((RESULTS / "adequacy.json").read_text())
    descriptive_statistics = pd.read_csv(RESULTS / "descriptive_statistics.csv", index_col="Feature")
    class_balance = pd.read_csv(RESULTS / "class_balance.csv", index_col="Class")
    normality_results = pd.read_csv(RESULTS / "normality_shapiro.csv", index_col="Feature")
    outlier_statistics = pd.read_csv(RESULTS / "outliers_iqr.csv", index_col="Feature")
    correlation_matrix = pd.read_csv(RESULTS / "correlations_pearson.csv", index_col="Feature")
    scaling_parameters = pd.read_csv(RESULTS / "scaling.csv", index_col="Feature")
    spectrum = pd.read_csv(RESULTS / "eigenvalues.csv")
    unrotated_loadings = pd.read_csv(RESULTS / "loadings_unrotated.csv", index_col="Feature")
    rotated_loadings = pd.read_csv(RESULTS / "loadings_varimax.csv", index_col="Feature")
    explained_variance = pd.read_csv(RESULTS / "factor_variance.csv")
    communalities = pd.read_csv(RESULTS / "communalities.csv", index_col="Feature")
    communalities_by_count = pd.read_csv(RESULTS / "communalities_by_count.csv", index_col="Feature")
    component_comparison = pd.read_csv(RESULTS / "component_count_comparison.csv", index_col="Components")
    feature_msa = pd.read_csv(RESULTS / "kmo_msa.csv", index_col="Feature")
    extent_comparison = pd.read_csv(RESULTS / "extent_sensitivity.csv", index_col="Variant")


    return {
        "preparation_summary": preparation_summary,
        "factor_summary": factor_summary,
        "adequacy": adequacy,
        "descriptive_statistics": descriptive_statistics,
        "class_balance": class_balance,
        "normality_results": normality_results,
        "outlier_statistics": outlier_statistics,
        "correlation_matrix": correlation_matrix,
        "scaling_parameters": scaling_parameters,
        "spectrum": spectrum,
        "unrotated_loadings": unrotated_loadings,
        "rotated_loadings": rotated_loadings,
        "explained_variance": explained_variance,
        "communalities": communalities,
        "communalities_by_count": communalities_by_count,
        "component_comparison": component_comparison,
        "feature_msa": feature_msa,
        "extent_comparison": extent_comparison,
    }


def write_goal(report):
    """Цель работы."""
    report.heading("Цель работы", new_page=False)
    report.text("Изучение методов факторного анализа.")


def write_dataset(report, results):
    """1 Описание исходных данных."""
    class_balance = results["class_balance"]

    report.heading("1 Описание исходных данных", new_page=False)
    report.text("Использован набор Rice (Cammeo and Osmancik) из UCI Machine Learning Repository: "
      "3810 зёрен риса и семь количественных морфологических признаков. Сохранён исходный "
      "массив из РГР. Задача данной работы − описать взаимосвязи признаков меньшим числом "
      "компонент и интерпретировать полученную структуру [1].")
    report.table("Переменные исходного массива", ["Переменная", "Содержание и тип"], [
        ["Area", "Площадь зерна в пикселях; количественный дискретный."],
        ["Perimeter", "Периметр границы; количественный непрерывный."],
        ["Major_Axis_Length", "Длина большой оси эквивалентного эллипса; непрерывный."],
        ["Minor_Axis_Length", "Длина малой оси эквивалентного эллипса; непрерывный."],
        ["Eccentricity", "Эксцентриситет эллипса; непрерывный, безразмерный."],
        ["Convex_Area", "Площадь выпуклой оболочки в пикселях; дискретный."],
        ["Extent", "Площадь зерна / площадь ограничивающего прямоугольника; непрерывный."],
        ["Class", "Известный сорт; категориальный, в анализ не включается."],
    ], [4.8, 11.7])
    report.text("Исходная таблица имеет размер 3810 × 8, матрица анализируемых признаков − 3810 × 7. "
      "Пропусков и совпадающих векторов признаков нет. Объём выборки существенно больше "
      "числа переменных: 3810/7 ≈ 544 объекта на признак. Метки сортов сохраняются отдельно; "
      "они не используются при стандартизации, выборе числа компонент, вращении и оценке адекватности.")
    report.table("Состав массива по сортам − справочная информация", ["Сорт", "Количество", "Доля, %"], [
        [label, int(row.Count), format_number(row.Percent, 2)] for label, row in class_balance.iterrows()
    ], [7, 4.5, 5])
    report.text("Анализ выполнен по объединённой выборке двух сортов. Полученная структура описывает "
      "этот массив в целом; принадлежность к сорту не задаёт число факторов.")


def write_descriptive_analysis(report, results):
    """2 Результаты дескриптивного анализа."""
    preparation_summary = results["preparation_summary"]
    descriptive_statistics = results["descriptive_statistics"]
    normality_results = results["normality_results"]
    outlier_statistics = results["outlier_statistics"]

    report.heading("2 Результаты дескриптивного анализа")
    report.heading("2.1 Описательные статистики", level=2, new_page=False)
    report.text("Для всех признаков n = 3810; s − выборочное стандартное отклонение с делителем n − 1. "
      "Площади и длины измерены в существенно разных масштабах по сравнению с "
      "эксцентриситетом и заполненностью. Для дальнейшего анализа используется корреляционная "
      "матрица стандартизированных переменных.")
    report.table("Основные характеристики признаков", ["Признак", "Среднее", "s", "Min", "Медиана", "Max"], [
        [NAMES[feature], *[format_number(descriptive_statistics.loc[feature, statistic_name], 4 if feature in ["Eccentricity", "Extent"] else 2)
                     for statistic_name in ["mean", "std", "min", "50%", "max"]]] for feature in FEATURES
    ], [3.5, 2.5, 2.1, 2.3, 2.8, 2.3])
    report.figure("01_distributions.png", "Распределения семи исходных признаков")

    report.heading("2.2 Оценка нормальности", level=2)
    report.text("Применён критерий Шапиро–Уилка: H₀ − распределение отдельного признака нормально, "
      "α = 0,05. Проверяются все 3810 наблюдений каждого столбца. При таком объёме критерий "
      "чувствителен к небольшим отклонениям, поэтому результат рассматривается вместе с гистограммами.")
    report.table("Критерий Шапиро–Уилка", ["Признак", "W", "p"], [
        [NAMES[feature], format_number(normality_results.loc[feature, "W"]), format_scientific(normality_results.loc[feature, "p_value"])]
        for feature in FEATURES
    ], [8, 3.5, 5])
    report.text("Для всех семи признаков гипотеза нормальности отвергается. Вывод сохраняется при "
      "поправке Бонферрони на семь проверок. Следовательно, предположение о совместном "
      "многомерном нормальном распределении также не подтверждается.")
    report.text("Для описательного метода главных компонент нормальность не является условием "
      "вычисления: выделение компонент основано на собственных числах корреляционной матрицы. "
      "Поэтому выбран PCA. Вероятностные выводы критерия Бартлетта далее интерпретируются "
      "с учётом ненормальности и большого объёма выборки.")

    report.heading("2.3 Крайние наблюдения", level=2, new_page=False)
    report.text("Потенциальные выбросы отмечены по правилу Q₁ − 1,5·IQR и Q₃ + 1,5·IQR, "
      "где IQR = Q₃ − Q₁. Это диагностический признак крайнего значения, а не доказательство ошибки.")
    report.table("Потенциальные выбросы по правилу IQR", ["Признак", "Количество", "Доля, %"], [
        [NAMES[feature], int(outlier_statistics.loc[feature, "Count"]), format_number(outlier_statistics.loc[feature, "Percent"], 2)]
        for feature in FEATURES
    ], [8, 3.5, 5])
    report.text(f"Хотя бы по одному признаку отмечено {preparation_summary['outliers_iqr_any']} объектов "
      f"({format_number(100 * preparation_summary['outliers_iqr_any'] / preparation_summary['n'], 2)}%). Нарушений геометрических "
      "ограничений нет: площади и длины положительны, большая ось не короче малой, "
      "выпуклая оболочка не меньше площади зерна, Eccentricity и Extent находятся от 0 до 1. "
      "Все строки сохранены; решение относится к исходному массиву.")
    report.figure("02_boxplots.png", "Диаграммы размаха после стандартизации")


def write_correlations(report, results):
    """3 Корреляционный анализ."""
    preparation_summary = results["preparation_summary"]
    correlation_matrix = results["correlation_matrix"]
    scaling_parameters = results["scaling_parameters"]

    report.heading("3 Корреляционный анализ")
    report.heading("3.1 Связи между наблюдаемыми переменными", level=2, new_page=False)
    report.text("Вычислены коэффициенты корреляции Пирсона по всем наблюдениям. Сильные связи "
      "между несколькими количественными переменными позволяют предположить, что "
      "часть их изменчивости можно описать общими обобщёнными характеристиками.")
    report.figure("03_correlations.png", "Матрица корреляций Пирсона")
    pairs = []
    for row_index, first in enumerate(FEATURES):
        for second in FEATURES[row_index+1:]:
            value = correlation_matrix.loc[first, second]
            if abs(value) >= 0.95:
                pairs.append((first, second, value))
    pairs.sort(key=lambda row: abs(row[2]), reverse=True)
    report.table("Наиболее сильные парные связи: |r| ≥ 0,95", ["Пара признаков", "Пирсон"], [
        [f"{first_feature} / {second_feature}", format_number(value, 5)] for first_feature, second_feature, value in pairs
    ], [12, 4.5])

    report.heading("3.2 Предположения о скрытых факторах", level=2)
    report.text("Сильная связь площадей, периметра и длин осей мотивирует предположение об "
      "обобщённой характеристике размера зерна. Связь эксцентриситета с большой и малой "
      "осями указывает на характеристику вытянутости. Extent слабее связан с остальными "
      "измерениями и может задавать отдельное направление заполненности ограничивающего прямоугольника.")
    report.text("В этой работе оставлены все семь признаков. Сильные корреляции являются частью "
      "исследуемой структуры, которую требуется сжать. При этом повторное описание размера "
      "несколькими переменными увеличивает его вес в общей дисперсии; интерпретация учитывает этот эффект.")
    report.text("Часть зависимостей задана геометрией: e = √(1 − (b/a)²), где a и b − длины осей. "
      f"Максимальное отличие от Eccentricity в данных составляет {format_scientific(preparation_summary['eccentricity_formula_max_error'])}. "
      "Поэтому выделенные направления рассматриваются как описательные компоненты; "
      "они сами по себе не доказывают существование независимых причин изменения формы.")

    report.heading("3.3 Стандартизация переменных", level=2, new_page=False)
    report.text("Применено преобразование zⱼ = (xⱼ − x̄ⱼ)/sⱼ, где sⱼ рассчитано с делителем n − 1. "
      "У каждого преобразованного столбца выборочное среднее равно 0, выборочная дисперсия "
      "равна 1. Поэтому R = ZᵀZ/(n − 1) совпадает с корреляционной матрицей исходных признаков.")
    report.table("Параметры стандартизации", ["Признак", "Среднее", "s (ddof = 1)"], [
        [NAMES[feature], format_number(scaling_parameters.loc[feature, "Mean"]), format_number(scaling_parameters.loc[feature, "Std_ddof1"])]
        for feature in FEATURES
    ], [7, 4.75, 4.75])
    report.text("Проверены нулевые средние с погрешностью менее 10⁻¹², единичные выборочные "
      "стандартные отклонения и сохранение корреляций. Масштабирование не меняет форму "
      "распределений и не устраняет геометрические зависимости.")


def write_component_selection(report, results):
    """4 Выбор метода и количества факторов."""
    factor_summary = results["factor_summary"]
    spectrum = results["spectrum"]
    communalities_by_count = results["communalities_by_count"]
    component_comparison = results["component_comparison"]

    report.heading("4 Выбор метода и количества факторов")
    report.heading("4.1 Метод главных компонент", level=2, new_page=False)
    report.text("Выбран метод главных компонент, разрешённый заданием. Разлагается корреляционная "
      "матрица R = VΛVᵀ, где V содержит ортонормированные собственные векторы, "
      "Λ − собственные числа в порядке убывания. Сумма собственных чисел равна числу "
      "стандартизированных переменных p = 7. Доля дисперсии компоненты равна λₖ/7 [2, 3].")
    report.text("PCA описывает полную дисперсию наблюдаемых признаков. Ниже используются "
      "компонентные нагрузки; по заданию они представлены как факторное решение, "
      "полученное методом главных компонент. Специфическая дисперсия и ошибка измерения "
      "отдельно не оцениваются. Начальные общности полного PCA равны 1.")
    report.text("Сначала вычислен полный спектр R и выбрано число сохраняемых компонент. "
      "После этого построены итоговые матрицы нагрузок и выполнено вращение. Метки сортов "
      "ни на одном этапе выбора не использованы.")

    report.heading("4.2 Собственные числа и график каменистой осыпи", level=2)
    report.table("Собственные числа корреляционной матрицы", ["Компонента", "λ", "Доля, %", "Накоплено, %", "λ > 1"], [
        [int(row.Component), format_number(row.Eigenvalue, 6), format_number(row.Explained_percent, 3),
         format_number(row.Cumulative_percent, 3), "да" if row.Kaiser_gt_1 else "нет"]
        for row in spectrum.itertuples()
    ], [3, 3.5, 3, 4, 3])
    report.figure("04_scree.png", "Каменистая осыпь и порог критерия Кайзера")
    report.text(f"После третьей компоненты собственное число снижается с {format_number(spectrum.iloc[2].Eigenvalue, 6)} "
      f"до {format_number(spectrum.iloc[3].Eigenvalue, 6)}. Оставшиеся значения близки к нулю, "
      "на графике образуется пологий хвост. Видимый переход к этому хвосту после третьей "
      "компоненты поддерживает трёхкомпонентное описание.")

    report.heading("4.3 Критерии Кайзера и каменистой осыпи", level=2, new_page=False)
    report.text("По строгому критерию Кайзера сохраняются только компоненты с λ > 1. Здесь "
      "это две компоненты: третье собственное число меньше единицы. Критерий каменистой "
      "осыпи основан на форме спектра; по переходу к почти нулевым значениям он поддерживает три компоненты [4].")
    report.table("Сопоставление решений о числе компонент", ["Основание", "Число", "Накопленная доля, %", "Оценка"], [
        ["Кайзер: λ > 1", 2, format_number(component_comparison.loc[2, "Explained_percent"], 3), "Более сильное сокращение."],
        ["Каменистая осыпь", 3, format_number(component_comparison.loc[3, "Explained_percent"], 3), "Сохранение третьего содержательного направления."],
    ], [4.8, 1.7, 4, 6])
    report.text(f"Для основного решения выбраны три компоненты. Две воспроизводят только "
      f"{format_number(100 * communalities_by_count.loc['Extent', 'h2_2PC'], 2)}% дисперсии Extent; третья "
      f"повышает эту долю до {format_number(100 * communalities_by_count.loc['Extent', 'h2_3PC'], 3)}%. "
      f"Общая доля дисперсии возрастает до {format_number(factor_summary['selected_explained_percent'], 3)}%. "
      "Выбор дополнительно проверяется по общностям и остаткам корреляций в разделе 7.3.")
    report.text("Критерии дали разные рекомендации; результат Кайзера сохранён в сравнении. "
      "Выбор трёх компонент обусловлен целью представить все семь переменных. "
      "Третья компонента преимущественно описывает Extent, что ограничивает её трактовку как общего фактора.")


def write_loadings(report, results):
    """5 Матрицы нагрузок до и после вращения."""
    factor_summary = results["factor_summary"]
    unrotated_loadings = results["unrotated_loadings"]
    rotated_loadings = results["rotated_loadings"]
    explained_variance = results["explained_variance"]
    communalities = results["communalities"]

    def is_strong_loading(row_index, column_index):
        """Выделять только числовые нагрузки с модулем не менее 0,7."""
        if row_index == 0 or column_index == 0:
            return False
        loading = rotated_loadings.iloc[row_index - 1, column_index - 1]
        return abs(loading) >= 0.7

    report.heading("5 Матрицы нагрузок до и после вращения")
    report.heading("5.1 Метод и параметры вращения", level=2, new_page=False)
    report.text("Для выбранных трёх компонент матрица нагрузок A = V₃√Λ₃. Её элементы "
      "равны корреляциям признаков с компонентами, приведёнными к единичной дисперсии. "
      "Коэффициенты собственных векторов V и нагрузки A различаются множителем √λₖ.")
    report.text("Применено ортогональное вращение Varimax с нормировкой Кайзера. При поиске "
      "поворота строки A делятся на √h²ⱼ; после вращения масштаб строк восстанавливается. "
      "Это способствует простой структуре нагрузок. Нормировка Кайзера при вращении "
      "и критерий Кайзера для выбора числа компонент − разные процедуры [2, 6].")
    report.text("Итоговые нагрузки Aᵣ = AT, где TᵀT = I. Вращение выполнено готовой "
      "реализацией factor_analyzer.Rotator с методом varimax и нормировкой Кайзера. "
      "Столбцы после вращения упорядочены по суммам квадратов нагрузок, "
      "знак каждого столбца выбран так, чтобы его наибольшая по модулю нагрузка была положительной.")
    report.table("Параметры выделения и вращения", ["Параметр", "Значение"], [
        ["Матрица для PCA", "Корреляционная, 7 × 7; стандартизация с ddof = 1."],
        ["Сохраняемые компоненты", "3; дополнительно рассмотрено решение с 2 компонентами."],
        ["Вращение", "Varimax, ортогональное; нормировка Кайзера включена."],
        ["Реализация", "factor_analyzer.Rotator, версия 0.5.1."],
        ["Остановка", "max_iter = 1000; tol = 10⁻¹⁰, внутренний критерий Varimax."],
        ["Запуск", "Один детерминированный запуск из единичной матрицы вращения."],
    ], [5.5, 11])

    report.heading("5.2 Нагрузки до вращения", level=2)
    report.table("Компонентные нагрузки до вращения", ["Признак", "PC1", "PC2", "PC3"], [
        [NAMES[feature], *[format_number(unrotated_loadings.loc[feature, component_name]) for component_name in unrotated_loadings.columns]] for feature in FEATURES
    ], [7, 3.2, 3.2, 3.1])
    report.text("Первое направление в основном связано с размером. Второе и третье объединяют "
      "несколько свойств формы; для содержательного описания удобно повернуть сохранённое "
      "трёхмерное пространство, не меняя точности воспроизведения данных.")

    report.heading("5.3 Нагрузки после Varimax", level=2, new_page=False)
    report.table("Нагрузки после ортогонального вращения", ["Признак", "F1", "F2", "F3"], [
        [NAMES[feature], *[format_number(rotated_loadings.loc[feature, component_name]) for component_name in rotated_loadings.columns]] for feature in FEATURES
    ], [7, 3.2, 3.2, 3.1], emphasize=is_strong_loading)
    report.text("Жирным выделены нагрузки |a| ≥ 0,7 как ориентир сильной связи. Это рабочий "
      "порог интерпретации, а не уровень статистической значимости. Varimax делает "
      "заметнее направление размера, направление вытянутости и отдельную компоненту заполненности.")
    report.figure("05_loadings.png", "Матрицы нагрузок до и после вращения")

    report.heading("5.4 Общности и полнота факторизации", level=2)
    report.text("Общность h²ⱼ = Σₖ a²ⱼₖ показывает долю дисперсии переменной, воспроизведённую "
      "сохранёнными компонентами. Невоспроизведённая часть равна 1 − h²ⱼ. Для усечённого "
      "PCA этот остаток относится к отброшенным направлениям; он не разделён на ошибку "
      "измерения и специфическую дисперсию [2, 3].")
    report.table("Общности трёхкомпонентного решения", ["Признак", "До вращения", "После вращения", "Остаток 1 − h²"], [
        [NAMES[feature], format_number(communalities.loc[feature, "Extracted_h2"], 6),
         format_number(communalities.loc[feature, "Rotated_h2"], 6),
         format_number(communalities.loc[feature, "Unrepresented_variance"], 6)] for feature in FEATURES
    ], [6.5, 3.4, 3.4, 3.2])
    report.text("Сумма квадратов нагрузок по столбцу характеризует вклад направления в общую "
      "дисперсию. До вращения она равна собственному числу; после вращения это уже "
      "сумма квадратов повёрнутых нагрузок, к которой критерий Кайзера повторно не применяется.")
    report.table("Распределение объяснённой дисперсии", ["Этап", "Компонента / фактор", "Σa²", "Доля общей дисперсии, %"], [
        ["До вращения" if row.Stage == "PCA" else "Varimax", int(row.Factor),
         format_number(row.Sum_squared_loadings, 6), format_number(row.Percent_total_variance, 3)]
        for row in explained_variance.itertuples()
    ], [4, 4, 3.7, 4.8])
    report.text(f"Полнота факторизации Σⱼh²ⱼ/7 равна {format_number(factor_summary['selected_explained_percent'] / 100, 6)} "
      f"({format_number(factor_summary['selected_explained_percent'], 3)}%). Ортогональное вращение "
      "сохраняет каждую общность, суммарную объяснённую дисперсию и произведение AAᵀ. "
      f"Максимальное численное отличие общностей − {format_scientific(factor_summary['communality_preservation_max_error'])}.")


def write_factor_diagrams(report):
    """6 Диаграммы рассеивания для факторов."""
    report.heading("6 Диаграммы рассеивания для факторов")
    report.heading("6.1 Признаки в пространстве нагрузок", level=2, new_page=False)
    report.text("Каждая точка на диаграммах нагрузок соответствует одному признаку. Показаны "
      "все три пары осей до и после вращения. Обозначения Perim, Major, Minor, Ecc и Convex "
      "соответствуют Perimeter, Major_Axis_Length, Minor_Axis_Length, Eccentricity и Convex_Area.")
    report.figure("06_loading_scatter.png", "Попарные проекции нагрузок до и после Varimax")
    report.text("После вращения площадь и площадь оболочки практически совпадают по направлению "
      "нагрузок F1. Эксцентриситет располагается близко к оси F2, а Extent − к оси F3. "
      "Большая и малая оси сохраняют перекрёстные нагрузки: они связаны как с размером, "
      "так и с формой зерна. Поэтому простая структура является приближённой.")

    report.heading("6.2 Объекты в пространстве факторных оценок", level=2)
    report.text("Для наблюдений рассчитаны единичные компонентные координаты "
      "U = ZV₃(√Λ₃)⁻¹ и повёрнутые оценки F = UT. Тогда cov(U) = cov(F) = I, "
      "а корреляции исходных стандартизированных признаков с F совпадают с нагрузками Aᵣ. "
      "Обычные главные компоненты ZV₃ до приведения к единичной дисперсии имеют дисперсии λₖ.")
    report.figure("07_factor_scores.png", "Зёрна риса в попарных проекциях единичных координат до и после вращения")
    report.text("На каждой диаграмме показаны все 3810 объектов одинаковым цветом. "
      "Метки сортов не используются. Большие значения F1 соответствуют большему размеру, "
      "F2 − большей вытянутости, F3 − большей заполненности ограничивающего прямоугольника.")
    report.text("Ортогональное вращение сохраняет геометрию этих единичных трёхмерных координат. "
      "Предварительное деление компонент на √λ изменяет их масштабы, поэтому расстояния "
      "на рисунке не равны расстояниям в семимерном стандартизированном пространстве. "
      "Некоррелированность осей также не означает статистической независимости.")


def write_adequacy(report, results):
    """7 Оценка адекватности полученного решения."""
    adequacy = results["adequacy"]
    component_comparison = results["component_comparison"]
    feature_msa = results["feature_msa"]
    extent_comparison = results["extent_comparison"]

    report.heading("7 Оценка адекватности полученного решения")
    report.heading("7.1 KMO и индивидуальные показатели MSA", level=2, new_page=False)
    report.text("KMO сопоставляет сумму квадратов обычных корреляций с суммой квадратов частных "
      "корреляций при фиксации остальных признаков: KMO = Σᵢ<ⱼr²ᵢⱼ / "
      "(Σᵢ<ⱼr²ᵢⱼ + Σᵢ<ⱼq²ᵢⱼ). Для каждого признака аналогично рассчитан MSA. "
      "Частные корреляции получены из обратной матрицы R [4, 5].")
    report.text(f"Общий KMO = {format_number(adequacy['KMO'])}. По шкале из теории диапазон 0,6–0,7 "
      "соответствует удовлетворительной адекватности. Это умеренная оценка; высокий "
      "процент объяснённой дисперсии сам по себе не делает KMO высоким.")
    report.table("Индивидуальные показатели MSA", ["Признак", "MSA", "Оценка по порогу 0,5"], [
        [NAMES[feature], format_number(feature_msa.loc[feature, "MSA"]), "ниже порога" if feature_msa.loc[feature, "Below_05"] else "выше порога"]
        for feature in FEATURES
    ], [7, 3.5, 6])
    report.text(f"У Extent MSA = {format_number(feature_msa.loc['Extent', 'MSA'])}, ниже 0,5; "
      "для остальных признаков значения выше этого порога. Следовательно, Extent слабо "
      "поддерживает модель общих факторов. Его сохранение оправдано целью описательного "
      "PCA − представить все семь исходных переменных; третья компонента отражает преимущественно его собственный разброс.")
    report.text(f"Матрица R положительно определена: минимальное собственное число равно "
      f"{format_scientific(adequacy['minimum_eigenvalue_R'])}. Число обусловленности составляет "
      f"{format_number(adequacy['condition_number_R'], 2)}, что отражает почти дублирующие "
      "геометрические измерения. Для частных корреляций библиотека factor_analyzer "
      "использует псевдообратную матрицу из-за малого определителя. Численная "
      "обусловленность учитывается при интерпретации KMO.")

    report.heading("7.2 Критерий сферичности Бартлетта", level=2)
    report.text("Проверяется H₀: корреляционная матрица генеральной совокупности равна единичной "
      "матрице I. Альтернатива − наличие ненулевых корреляций. Это проверка сферичности, "
      "которая не является тестом нормальности и не определяет достаточное число факторов [5].")
    report.text("Использована стандартная поправка: χ² = −[n − 1 − (2p + 5)/6]·ln|R|, "
      "число степеней свободы df = p(p − 1)/2. Для устойчивого вычисления применяется "
      "логарифм определителя, а не предварительное округление |R|.")
    report.table("Результат критерия Бартлетта", ["Показатель", "Значение"], [
        ["n; p", f"{adequacy['n']}; {adequacy['p']}"],
        ["Определитель |R|", format_scientific(adequacy["det_R"], 5)],
        ["ln|R|", format_number(adequacy["log_det_R"], 6)],
        ["χ²", format_number(adequacy["bartlett_chi2"], 4)],
        ["df", adequacy["bartlett_df"]],
        ["p", "< 10⁻³⁰⁰"],
        ["Критическое χ² при α = 0,05", format_number(adequacy["bartlett_critical_005"], 4)],
    ], [10, 6.5])
    report.text("Формально гипотеза единичной корреляционной матрицы отвергается. "
      "В расчёте вероятность выходит за нижнюю границу машинного представления, "
      "поэтому в отчёте указан верхний предел, а не p = 0. Сильные связи видны и непосредственно в R.")
    report.text("Классическая χ²-аппроксимация Бартлетта опирается на многомерную нормальность. "
      "Здесь нормальность отвергнута, а n велико, поэтому тест используется как приближённая "
      "дополнительная диагностика. Он не доказывает адекватность трёхфакторной модели; "
      "качество конкретного решения проверяется по общностям и остаткам.")

    report.heading("7.3 Воспроизведение корреляций: две и три компоненты", level=2)
    report.text("Внедиагональные элементы воспроизведённой матрицы равны элементам AAᵀ. "
      "Для сравнения корреляций диагональ установлена равной 1; остатки рассчитаны "
      "как R − R̂. Рассматриваются 21 различная пара признаков. RMSR − корень из среднего "
      "квадрата внедиагональных остатков. Порог |остаток| > 0,05 является описательным ориентиром, а не p-значением [4].")
    report.table("Качество двух- и трёхкомпонентного решений", ["Показатель", "2 компоненты", "3 компоненты"], [
        ["Объяснённая дисперсия, %", format_number(component_comparison.loc[2, "Explained_percent"], 3), format_number(component_comparison.loc[3, "Explained_percent"], 3)],
        ["Минимальная общность", format_number(component_comparison.loc[2, "Minimum_communality"], 6), format_number(component_comparison.loc[3, "Minimum_communality"], 6)],
        ["Общность Extent", format_number(component_comparison.loc[2, "Extent_communality"], 6), format_number(component_comparison.loc[3, "Extent_communality"], 6)],
        ["RMSR", format_number(component_comparison.loc[2, "RMSR_offdiagonal"], 6), format_number(component_comparison.loc[3, "RMSR_offdiagonal"], 6)],
        ["Максимальный |остаток|", format_number(component_comparison.loc[2, "Max_abs_residual"], 6), format_number(component_comparison.loc[3, "Max_abs_residual"], 6)],
        ["Пар с |остаток| > 0,05", int(component_comparison.loc[2, "Residual_pairs_abs_gt_005"]), int(component_comparison.loc[3, "Residual_pairs_abs_gt_005"])],
    ], [8.5, 4, 4])
    report.figure("08_residuals.png", "Остатки корреляций для двух и трёх компонент; общая цветовая шкала")
    report.figure("09_communalities.png", "Общности признаков при сохранении двух и трёх компонент")
    report.text(f"У трёхкомпонентного решения RMSR = {format_number(component_comparison.loc[3, 'RMSR_offdiagonal'], 6)}, "
      f"наибольший остаток по модулю − {format_number(component_comparison.loc[3, 'Max_abs_residual'], 6)}. "
      "Все попарные корреляции воспроизведены с малой ошибкой. Ортогональный Varimax "
      "сохраняет AAᵀ, поэтому эти показатели одинаковы до и после вращения.")

    report.heading("7.4 Диагностика роли Extent", level=2)
    report.text("Дополнительно повторены расчёт спектра и оценка KMO для шести признаков без Extent. "
      "Этот расчёт помогает понять источник третьего направления; основное решение по семи "
      "переменным сохраняется.")
    report.table("Дополнительный анализ без Extent", ["Набор", "KMO", "Min MSA", "Число по Кайзеру", "Дисперсия двух ПК, %"], [
        ["Все 7 признаков", format_number(extent_comparison.loc["All_7_features", "KMO"]),
         format_number(extent_comparison.loc["All_7_features", "Minimum_MSA"]),
         int(extent_comparison.loc["All_7_features", "Kaiser_components"]),
         format_number(extent_comparison.loc["All_7_features", "Two_component_percent"], 3)],
        ["6 без Extent", format_number(extent_comparison.loc["Without_Extent", "KMO"]),
         format_number(extent_comparison.loc["Without_Extent", "Minimum_MSA"]),
         int(extent_comparison.loc["Without_Extent", "Kaiser_components"]),
         format_number(extent_comparison.loc["Without_Extent", "Two_component_percent"], 3)],
    ], [4.5, 2.5, 2.5, 3.5, 3.5])
    report.text("Без Extent две компоненты описывают почти всю дисперсию шести оставшихся "
      "измерений; индивидуальные MSA превышают 0,5. Это согласуется с представлением "
      "основных общих направлений как размера и вытянутости. Третье направление полного "
      "решения требуется главным образом для сохранения информации о заполненности.")


def write_interpretation(report, results):
    """8 Интерпретация результатов."""
    rotated_loadings = results["rotated_loadings"]
    explained_variance = results["explained_variance"]

    report.heading("8 Интерпретация результатов")
    report.heading("8.1 Содержательный смысл повёрнутых компонент", level=2, new_page=False)
    report.table("Интерпретация структуры после Varimax", ["Направление", "Наиболее характерные нагрузки", "Смысл"], [
        ["F1", f"Area: {format_number(rotated_loadings.loc['Area', 'F1'])}; Convex_Area: {format_number(rotated_loadings.loc['Convex_Area', 'F1'])}; "
         f"Perimeter: {format_number(rotated_loadings.loc['Perimeter', 'F1'])}.", "Общий размер зерна."],
        ["F2", f"Eccentricity: {format_number(rotated_loadings.loc['Eccentricity', 'F2'])}; Major axis: {format_number(rotated_loadings.loc['Major_Axis_Length', 'F2'])}; "
         f"Minor axis: {format_number(rotated_loadings.loc['Minor_Axis_Length', 'F2'])}.", "Вытянутость: длина относительно ширины."],
        ["F3", f"Extent: {format_number(rotated_loadings.loc['Extent', 'F3'])}; остальные нагрузки по модулю малы.",
         "Заполненность ограничивающего прямоугольника."],
    ], [2.2, 8.8, 5.5])
    report.text("F1 имеет высокие положительные нагрузки площадей, периметра и обеих осей: "
      "с ростом этой координаты зерно в целом крупнее. F2 положительно связан с "
      "эксцентриситетом и большой осью, отрицательно − с малой осью; он описывает "
      "удлинение относительно ширины. F3 почти полностью определяется Extent.")
    report.text("После вращения доли общей дисперсии направлений составляют "
      + ", ".join(format_number(variance_share, 3) + "%" for variance_share in explained_variance[explained_variance.Stage == "Varimax"].Percent_total_variance)
      + ". Эти доли относятся к повёрнутой системе координат, а не к новому спектру R.")

    report.heading("8.2 Ограничения интерпретации", level=2, new_page=False)
    report.text("Знак каждой компоненты условен: одновременное изменение знака её нагрузок и "
      "оценок не меняет решения. Ортогональность даёт некоррелированность координат, "
      "но не устанавливает их независимость или причинное влияние на форму зерна.")
    report.text("Третье направление преимущественно связано с одним признаком и имеет низкий "
      "индивидуальный MSA. Поэтому его корректнее трактовать как отдельную описательную "
      "компоненту, а не как убедительно подтверждённый общий латентный фактор. Для "
      "построения именно модели общих факторов разумно отдельно рассматривать шесть "
      "геометрических признаков и анализировать Extent самостоятельно.")
    report.text("Высокая полнота факторизации связана в том числе с геометрической избыточностью "
      "площадей, осей и эксцентриситета. Результат относится к объединённому массиву двух "
      "сортов и зависит от состава переменных. Здесь решена задача описательного сокращения "
      "размерности; причинная модель свойств зерна не оценивалась.")


def write_conclusion(report, results):
    """9 Заключение."""
    factor_summary = results["factor_summary"]
    adequacy = results["adequacy"]
    component_comparison = results["component_comparison"]

    report.heading("9 Заключение")
    report.text("Выполнены дескриптивный и корреляционный анализ семи морфологических признаков "
      "3810 зёрен риса. Пропусков и ошибочных геометрических значений не обнаружено; "
      "крайние наблюдения сохранены. По Шапиро–Уилку нормальность всех признаков отвергается. "
      "Для описательного анализа выбран PCA по корреляционной матрице.")
    report.text(f"Критерий Кайзера даёт две компоненты с общей долей дисперсии "
      f"{format_number(component_comparison.loc[2, 'Explained_percent'], 3)}%. По графику каменистой осыпи "
      "и качеству представления Extent выбраны три компоненты, сохраняющие "
      f"{format_number(factor_summary['selected_explained_percent'], 3)}% дисперсии. Решения сопоставлены "
      "по общностям и остаткам корреляций.")
    report.text("Ортогональное вращение Varimax упрощает интерпретацию направлений как размера, "
      "вытянутости и заполненности. Проверено сохранение общностей, суммарной объяснённой "
      "дисперсии и воспроизведённых корреляций. Факторные оценки рассчитаны без использования сортов.")
    report.text(f"Общий KMO = {format_number(adequacy['KMO'])} соответствует удовлетворительной адекватности. "
      "Критерий Бартлетта формально отвергает сферичность; его p-значение трактуется "
      "приближённо из-за ненормальности. Низкий MSA у Extent ограничивает интерпретацию "
      "третьей компоненты как общего фактора, что подтверждено дополнительным анализом без этого признака.")


def write_sources(report):
    """Источники."""
    report.heading("Источники", level=2)
    for source in [
        f"1. Rice (Cammeo and Osmancik). UCI Machine Learning Repository. {SOURCE_URL}. DOI: 10.24432/C5MW4Z.",
        "2. Факторн.АД.pdf. Предоставленные материалы по факторному анализу, 92 слайда.",
        "3. PCA.pdf. Предоставленные материалы по методу главных компонент, 19 слайдов.",
        "4. Факт.АД.Критер.Адекв.Критер.Кач.Отбор.Факт.pdf. Предоставленные материалы по критериям адекватности и отбору факторов, 19 слайдов.",
        "5. factor_analyzer: calculate_kmo, calculate_bartlett_sphericity. Формулы и исходный код. https://factor-analyzer.readthedocs.io/en/latest/_modules/factor_analyzer/factor_analyzer.html",
        "6. factor_analyzer: Rotator. Описание Varimax и нормировки Кайзера. https://factor-analyzer.readthedocs.io/en/latest/_modules/factor_analyzer/rotator.html",
    ]:
        paragraph = report.text(source)
        for run in paragraph.runs:
            set_font(run, 12)


def main():
    report = Report()
    results = load_report_results()

    # Порядок вызовов повторяет разделы готового отчёта.
    write_goal(report)
    write_dataset(report, results)
    write_descriptive_analysis(report, results)
    write_correlations(report, results)
    write_component_selection(report, results)
    write_loadings(report, results)
    write_factor_diagrams(report)
    write_adequacy(report, results)
    write_interpretation(report, results)
    write_conclusion(report, results)
    write_sources(report)

    report.document.save(OUTPUT)
    print(OUTPUT)
    print(f"Таблиц: {report.table_number}; рисунков: {report.figure_number}")


if __name__ == "__main__":
    main()
