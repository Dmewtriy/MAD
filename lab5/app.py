"""ЛР5: python lab5/app.py, затем http://127.0.0.1:8050."""

import argparse
import math

from dash import Dash, Input, Output, State, dcc, html

from analysis import (CLASSES, CLASSIFIERS, FEATURES, NAMES, anova_results, association_rules,
                      classification, classifier_notes, distribution_notes, filter_data,
                      label, load_data, number, p_value, projection, regression_results)
import figures as charts

DATA = load_data()
AREA_RANGE = [int(DATA.Area.min()), int(DATA.Area.max())]
OPTIONS = [{"label": label(f), "value": f} for f in FEATURES]
TABS = [("data", "Данные"), ("descriptive", "Дескриптивный анализ"),
        ("correlation", "Корреляционный анализ"), ("regression", "Регрессионный анализ"),
        ("anova", "Дисперсионный анализ"), ("factor", "Факторный анализ"),
        ("classification", "Классификация"), ("clustering", "Кластеризация"),
        ("association", "Ассоциативные правила"), ("timeseries", "Временные ряды")]
GRAPH_CONFIG = {"displaylogo": False, "toImageButtonOptions": {"format": "png", "scale": 2}}
app = Dash(__name__, title="Rice · Лабораторная №5", update_title="Обновление…")
server = app.server


def graph(identifier, figure=None):
    return dcc.Graph(id=identifier, figure=figure if figure is not None else charts.empty("Загрузка…"), config=GRAPH_CONFIG)


def panel(title, subtitle, content):
    return html.Section([html.Div([html.H3(title), html.P(subtitle)], className="panel-heading"), content], className="panel")


def metric(title, value, note=""):
    return html.Div([html.Span(title, className="metric-label"), html.Strong(value), html.Small(note)], className="metric")


def note(lines):
    return [html.P(value) for value in lines]


def table(headers, rows, css=""):
    return html.Div(html.Table([
        html.Thead(html.Tr([html.Th(value) for value in headers])),
        html.Tbody([html.Tr([html.Td(value) for value in row]) for row in rows]),
    ], className="stats-table " + css), className="table-wrap")


def dropdown(identifier, value):
    return dcc.Dropdown(id=identifier, options=OPTIONS, value=value, clearable=False)


def section(name, children):
    if children and getattr(children[-1], "id", "").endswith("-overview-block"):
        content = [html.Div(children[:-1], id=name + "-detail"), children[-1]]
    else:
        content = [html.Div(children, id=name + "-detail")]
    return html.Div(content, id=name + "-section", style={"display": "block" if name == "data" else "none"})


def overview(name, title, description, figure=None):
    return html.Div(panel("Общий вид: " + title, description, graph(name + "-overview", figure)),
                    id=name + "-overview-block", className="overview-block")


def selected(classes, area, outliers):
    return filter_data(classes, area, "exclude" in (outliers or []))


app.layout = html.Div([
    html.Aside([
        html.A([html.Span("◒", className="brand-icon"), "RICE", html.Small("DATA LAB")], href="/", className="brand"),
        html.Div("ЛАБОРАТОРНАЯ РАБОТА 05", className="eyebrow"),
        html.H2("Данные Rice"),
        html.P("Морфологические признаки\nсортов Cammeo и Osmancik.", className="sidebar-intro"),
        html.Hr(), html.Label("Сорта риса", className="control-label"),
        dcc.Checklist(id="classes", options=CLASSES, value=CLASSES, className="class-checks"),
        html.Label("Интервал площади, пикс.²", className="control-label"),
        dcc.RangeSlider(id="area", min=AREA_RANGE[0], max=AREA_RANGE[1], value=AREA_RANGE, step=1,
                        marks={AREA_RANGE[0]: str(AREA_RANGE[0]), AREA_RANGE[1]: str(AREA_RANGE[1])},
                        tooltip={"placement": "bottom"}),
        dcc.Checklist(id="outliers", options=[{"label": " Исключить крайние значения", "value": "exclude"}], value=[], className="outlier-check"),
        html.Button("Сбросить фильтры ↺", id="reset", className="button secondary"),
        html.Button("Скачать выборку ↓", id="download-button", className="button primary"), dcc.Download(id="download"),
        html.Div([html.Strong("Cammeo & Osmancik"), html.P("3 810 зёрен · 7 признаков")], className="source-card"),
    ], className="sidebar"),
    html.Main([
        html.Header([
            html.Div([html.Div("МЕТОДЫ АНАЛИЗА ДАННЫХ / ВИЗУАЛИЗАЦИЯ", className="eyebrow"),
                      html.H1("Сравнение сортов риса"), html.P("Отдельный раздел для каждого вида анализа.")]),
            html.Div([html.Span(className="status-dot"), "Python Dash"], className="status-badge"),
        ], className="page-header"),
        html.Div(id="metrics", className="metrics"), html.Div(id="filter-status", role="status", className="filter-status"),
        dcc.Tabs(id="tabs", value="data", className="tabs", children=[
            dcc.Tab(label=title, value=name, className="tab", selected_className="tab selected") for name, title in TABS]),
        section("data", [
            panel("Загруженный массив Rice", "3810 зёрен, семь числовых признаков и известный сорт.",
                  html.Div([html.Div(id="raw-table"), html.Div([html.Label("Страница", htmlFor="data-page"),
                            dcc.Input(id="data-page", type="number", min=1, max=318, step=1, value=1),
                            html.Span(id="raw-count")], className="pagination")])),
        ]),
        section("descriptive", [
            html.Div([dropdown("feature", "Area"), html.Div([html.Label("Интервалов гистограммы (до)"),
                      dcc.Slider(id="bins", min=10, max=70, step=10, value=30, marks={10: "10", 30: "30", 50: "50", 70: "70"})])], className="axis-controls local-controls"),
            html.Div([
                panel("Распределение признака", "Частоты значений отдельно для каждого сорта.", graph("histogram")),
                panel("Медиана и разброс", "Коробки охватывают среднюю половину наблюдений.", graph("boxplot")),
                panel("Состав выборки", "Количество зёрен двух сортов.", graph("balance")),
                panel("Описательные статистики", "Показатели выбранного признака.", html.Div(id="statistics")),
            ], className="chart-grid"), html.Div(id="distribution-note", className="analysis-note"),
            overview("descriptive", "распределения всех семи признаков", "Частоты в процентах внутри каждого сорта."),
        ]),
        section("correlation", [
            dcc.RadioItems(id="correlation-method", options=[{"label": " Пирсон", "value": "pearson"},
                           {"label": " Спирмен", "value": "spearman"}], value="pearson", inline=True, className="radio-row"),
            html.Div([dropdown("correlation-x", "Area"), dropdown("correlation-y", "Convex_Area")], className="axis-controls local-controls"),
            html.Div([panel("Корреляционная матрица", "Сила и направление связи каждой пары признаков.", graph("correlations")),
                      panel("Выбранная пара признаков", "По форме облака можно оценить тесноту связи.", graph("correlation-scatter"))], className="chart-grid"),
            html.Div(id="correlation-note", className="analysis-note"),
            overview("correlation", "все пары признаков", "Матрица диаграмм рассеивания по всем зёрнам выбранного среза."),
        ]),
        section("regression", [
            html.Div([dropdown("x-feature", "Major_Axis_Length"), dropdown("y-feature", "Area")], className="axis-controls local-controls"),
            html.Div(id="regression-metrics", className="metrics three-metrics"),
            html.Div([panel("Линейная регрессия", "Линия описывает зависимость выбранного отклика от признака X.", graph("regression-fit")),
                      panel("Остатки модели", "Разность фактических и расчётных значений.", graph("regression-residuals"))], className="chart-grid"),
            html.Div(id="regression-note", className="analysis-note"),
            overview("regression", "R² для всех пар признаков", "Линейные модели с константой. Оценки относятся к показанным данным."),
        ]),
        section("anova", [
            html.Div(dropdown("anova-feature", "Area"), className="classifier-control"),
            html.Div(id="anova-metrics", className="metrics three-metrics"),
            html.Div([panel("Различия между сортами", "Разброс выбранного признака внутри каждой группы.", graph("anova-boxes")),
                      panel("Средние и 95% интервалы", "Интервалы относятся к среднему, а не к отдельным зёрнам.", graph("anova-means"))], className="chart-grid"),
            html.Div(id="anova-note", className="analysis-note"),
            panel("Q–Q-графики по сортам", "Сравнение с нормальным распределением отдельно внутри Cammeo и Osmancik.", graph("anova-qq")),
            overview("anova", "межгрупповые различия по всем признакам", "η² показывает, какая доля разброса связана с различиями средних двух сортов."),
        ]),
        section("factor", [
            html.Div("Метод главных компонент (PCA), семь стандартизированных признаков.", className="insight"),
            html.Div([
                panel("Проекция объектов", "Раскраска по известным сортам.", graph("pca-scatter")),
                panel("Объяснённая дисперсия", "Вклад компонент и накопленная доля.", graph("variance", charts.variance())),
                panel("Нагрузки компонент", "Связи исходных признаков с первыми тремя компонентами.", graph("loadings", charts.loadings())),
                panel("Интерпретация", "Оценки дисперсии относятся к полному массиву.", html.Div([
                    html.P("Первые две компоненты сохраняют 86,84%, три – 99,708% дисперсии."),
                    html.P("PC1 связана с размером зерна. PC2 противопоставляет эксцентриситет и малую ось, то есть описывает вытянутость."),
                    html.P("Заполненность имеет большую нагрузку на PC3 (0,875). Поэтому двумерная карта частично теряет различия по этому признаку."),
                ], className="reading-note")),
            ], className="chart-grid"),
            overview("factor", "все проекции первых трёх компонент", "Сразу показаны PC1/PC2, PC1/PC3 и PC2/PC3."),
        ]),
        section("classification", [
            html.Div("Качество проверено на 762 тестовых зёрнах. Эти результаты не зависят от фильтров слева.", className="insight"),
            html.Div(dcc.Dropdown(id="classifier", options=CLASSIFIERS, value="SVM", clearable=False), className="classifier-control"),
            html.Div(id="model-metrics", className="metrics"),
            html.Div([panel("Матрица ошибок", "Строка – истинный сорт, столбец – предсказанный.", graph("confusion", charts.confusion())),
                      panel("ROC-кривые", "Положительный класс – Cammeo.", graph("roc", charts.roc()))], className="chart-grid"),
            html.Div(id="classifier-note", className="analysis-note"),
            overview("classification", "ошибки обеих моделей", "Одна тестовая выборка и общая цветовая шкала.", charts.classification_overview()),
        ]),
        section("clustering", [
            html.Div("GMM и Ward: по два кластера, пять стандартизированных признаков. Номера кластеров условны.", className="insight"),
            html.Div(id="clustering-metrics", className="metrics"),
            panel("Сравнение разбиений", "Оба метода показаны в одной проекции.", graph("cluster-comparison")),
            html.Div(dcc.Dropdown(id="cluster-method", options=["GMM", "Ward"], value="GMM", clearable=False), className="classifier-control local-controls"),
            panel("Силуэтный анализ", "Силуэты рассчитаны для полного разбиения. Фильтры выбирают отображаемые зёрна.", graph("cluster-silhouette")),
            html.Div(id="cluster-note", className="analysis-note"),
            overview("clustering", "силуэты GMM и Ward", "Объекты упорядочены внутри кластеров; пунктир показывает средний силуэт полного разбиения."),
        ]),
        section("association", [
            html.Div("Поиск парных правил по семи признакам Rice. Условие «высокое значение» означает превышение медианы полного массива.", className="insight"),
            html.Div([html.Div([html.Label("Минимальная поддержка"), dcc.Slider(id="rule-support", min=.05, max=.5, step=.05, value=.1,
                                               marks={.05: "0,05", .1: "0,1", .3: "0,3", .5: "0,5"})]),
                      html.Div([html.Label("Минимальная достоверность"), dcc.Slider(id="rule-confidence", min=.1, max=1, step=.05, value=.45,
                                               marks={.1: "0,1", .45: "0,45", .7: "0,7", 1: "1"})])], className="axis-controls local-controls"),
            html.Div([panel("Поддержка и достоверность", "Цвет показывает lift. Наведите курсор на правило.", graph("association-example")),
                      panel("Найденные правила", "Правила упорядочены по lift.", html.Div(id="rules-table", className="rules-scroll"))], className="chart-grid"),
            html.Div(id="association-note", className="analysis-note"),
            overview("association", "все найденные связи", "Строка – условие, столбец – следствие. Пустая ячейка означает, что правило не прошло выбранные пороги."),
        ]),
        section("timeseries", [
            panel("К массиву Rice не применяется", "Временной порядок наблюдений неизвестен.",
                  html.Div(note([
                      "Временной ряд – наблюдения, упорядоченные во времени. Отдельная колонка даты необязательна, если временной порядок известен из условий сбора данных.",
                      "В Rice каждая строка описывает отдельное зерно. Дат и подтверждённого порядка измерений во времени нет. Номер строки такого порядка не задаёт.",
                      "Поэтому для этого массива не оцениваются тренд, сезонность и временной прогноз.",
                  ]), className="reading-note")),
        ]),
        html.Footer([html.Span("ЛР №5 · Визуализация данных"), html.Span("Rice / 3 810 наблюдений / 7 признаков")]),
    ], className="main"),
], className="app-shell")


@app.callback(*[Output(name + "-section", "style") for name, _ in TABS], Input("tabs", "value"))
def switch_tab(active):
    return [{"display": "block" if name == active else "none"} for name, _ in TABS]


@app.callback(Output("classes", "value"), Output("area", "value"), Output("outliers", "value"),
              Input("reset", "n_clicks"), prevent_initial_call=True)
def reset_filters(_):
    return CLASSES, AREA_RANGE, []


@app.callback(Output("download", "data"), Input("download-button", "n_clicks"),
              State("classes", "value"), State("area", "value"), State("outliers", "value"), prevent_initial_call=True)
def download_csv(_, classes, area, outliers):
    return dcc.send_data_frame(selected(classes, area, outliers)[["Row", *FEATURES, "Class"]].to_csv, "rice_selection.csv", index=False)


FILTERS = [Input("classes", "value"), Input("area", "value"), Input("outliers", "value")]


@app.callback(Output("metrics", "children"), Output("filter-status", "children"), Output("raw-table", "children"),
              Output("raw-count", "children"), Output("data-page", "max"), *FILTERS, Input("data-page", "value"))
def update_data(classes, area, outliers, page):
    frame = selected(classes, area, outliers)
    pages = max(1, math.ceil(len(frame) / 12)); page = min(pages, max(1, int(page or 1)))
    start = (page - 1) * 12
    rows = frame.iloc[start:start + 12]
    mean = number(frame.Area.mean(), 1) if len(frame) else "–"
    metrics = [metric("Зёрен в выборке", f"{len(frame):,}".replace(",", " "), f"{len(frame) / len(DATA):.1%} от массива"),
               metric("Сортов", frame.Class.nunique()), metric("Средняя площадь", mean, "пикс.²"),
               metric("Крайних наблюдений", int(frame.Outlier.sum()))]
    cols = ["Row", "Class", *FEATURES]
    values = [[str(int(row.Row)), row.Class, *[number(getattr(row, f), 0 if f in ["Area", "Convex_Area"] else 4) for f in FEATURES]]
              for row in rows.itertuples()]
    count = f"Строки {start + 1}–{start + len(rows)} из {len(frame)} · страниц {pages}" if len(frame) else "Нет строк"
    return metrics, f"Показано {len(frame)} из 3810 зёрен", table(cols, values, "raw-table"), count, pages


@app.callback(Output("histogram", "figure"), Output("boxplot", "figure"), Output("balance", "figure"),
              Output("statistics", "children"), Output("distribution-note", "children"), Output("descriptive-overview", "figure"), *FILTERS,
              Input("feature", "value"), Input("bins", "value"))
def update_descriptive(classes, area, outliers, feature, bins):
    frame = selected(classes, area, outliers)
    rows = []
    for name in CLASSES:
        v = frame.loc[frame.Class == name, feature]
        if len(v): rows.append([name, len(v), number(v.mean(), 4), number(v.median(), 4), number(v.std(), 4) if len(v) > 1 else "–"])
    return charts.histogram(frame, feature, bins), charts.boxes(frame, feature), charts.balance(frame), table(
        ["Сорт", "N", "Среднее", "Медиана", "Ст. откл."], rows), note(distribution_notes(frame, feature)), charts.all_distributions(frame, bins)


@app.callback(Output("correlations", "figure"), Output("correlation-scatter", "figure"), Output("correlation-note", "children"),
              Output("correlation-overview", "figure"),
              *FILTERS, Input("correlation-x", "value"), Input("correlation-y", "value"), Input("correlation-method", "value"))
def update_correlation(classes, area, outliers, x, y, method):
    frame = selected(classes, area, outliers)
    r = frame[x].corr(frame[y], method=method) if len(frame) > 2 and frame[x].nunique() > 1 and frame[y].nunique() > 1 else None
    lines = [f"Связь «{NAMES[x]} – {NAMES[y]}»: коэффициент {'Пирсона' if method == 'pearson' else 'Спирмена'} {number(r, 4)}. "
             "Чем ближе модуль к единице, тем теснее связь."] if r is not None else ["Для оценки связи недостаточно разных значений."]
    return charts.correlations(frame, method), charts.scatter(frame, x, y, False), note(lines), charts.scatter_matrix(frame)


@app.callback(Output("regression-fit", "figure"), Output("regression-residuals", "figure"), Output("regression-metrics", "children"),
              Output("regression-note", "children"), Output("regression-overview", "figure"), *FILTERS, Input("x-feature", "value"), Input("y-feature", "value"))
def update_regression(classes, area, outliers, x, y):
    frame = selected(classes, area, outliers); result = regression_results(frame, x, y)
    metrics, lines = [], ["Нужно хотя бы три наблюдения с разными значениями X и Y."]
    if result:
        metrics = [metric("R²", number(result['r2'], 3)), metric("RMSE", number(result['rmse'], 2)), metric("MAE", number(result['mae'], 2))]
        lines = [f"Линия описывает {number(result['r2'] * 100, 1)}% разброса признака «{NAMES[y]}». "
                 f"Средняя абсолютная ошибка на показанных данных – {number(result['mae'], 2)}.",
                 "Остатки показывают, насколько отдельные зёрна отклоняются от линии. R² относится к тем же данным, на которых построена модель."]
    return charts.scatter(frame, x, y, True), charts.residuals(frame, x, y), metrics, note(lines), charts.regression_matrix(frame)


@app.callback(Output("anova-boxes", "figure"), Output("anova-means", "figure"), Output("anova-metrics", "children"),
              Output("anova-note", "children"), Output("anova-overview", "figure"), Output("anova-qq", "figure"), *FILTERS, Input("anova-feature", "value"))
def update_anova(classes, area, outliers, feature):
    frame = selected(classes, area, outliers); result = anova_results(frame, feature)
    metrics, lines = [], ["Для сравнения нужны оба сорта и хотя бы два разных наблюдения в каждом."]
    if result:
        metrics = [metric("F Уэлча", number(result['F'], 2)), metric("p", p_value(result['p'])),
                   metric("Межгрупповая доля η²", number(result['eta2'] * 100, 2) + "%")]
        lines = [f"Проверяется равенство средних двух сортов по признаку «{NAMES[feature]}». "
                 + ("При α = 0,05 различие средних подтверждается." if result['p'] < .05 else "При α = 0,05 различие средних не подтверждается."),
                 f"Различиями средних групп описывается {number(result['eta2'] * 100, 2)}% общего разброса признака. "
                 "Узкие интервалы средних не означают, что отдельные зёрна сортов не перекрываются."]
    return charts.anova_boxes(frame, feature), charts.mean_intervals(frame, feature), metrics, note(lines), charts.anova_overview(frame), charts.qq_groups(frame, feature)


@app.callback(Output("pca-scatter", "figure"), Output("factor-overview", "figure"), *FILTERS)
def update_factor(classes, area, outliers):
    frame = selected(classes, area, outliers)
    return charts.pca_scatter(frame, "Class"), charts.factor_overview(frame)


@app.callback(Output("model-metrics", "children"), Output("confusion", "figure"), Output("classifier-note", "children"), Input("classifier", "value"))
def update_classifier(name):
    model = classification(name)
    metrics = [metric("Accuracy", number(model['accuracy'] * 100, 2) + "%"),
               metric("Balanced accuracy", number(model['balanced_accuracy'] * 100, 2) + "%"),
               metric("F1 macro", number(model['f1'], 4)), metric("AUC", number(model['auc'], 4))]
    return metrics, charts.confusion(name), note(classifier_notes(name))


@app.callback(Output("cluster-comparison", "figure"), Output("cluster-silhouette", "figure"), Output("clustering-metrics", "children"),
              Output("cluster-note", "children"), Output("clustering-overview", "figure"), *FILTERS, Input("cluster-method", "value"))
def update_clustering(classes, area, outliers, method):
    frame = selected(classes, area, outliers); pca = projection()
    metrics = [metric(f"Силуэт {m}", number(pca['metrics'].loc[m, 'Silhouette'], 3), "полный массив") for m in ['GMM', 'Ward']]
    metrics += [metric(f"ARI {m}", number(pca['metrics'].loc[m, 'ARI'], 3), "с известными сортами") for m in ['GMM', 'Ward']]
    points = pca['points'].loc[frame.index]
    lines = ["Чем ближе силуэт к единице, тем лучше объект согласуется со своим кластером. "
             "Отрицательный силуэт означает, что в среднем объект ближе к другой группе."]
    if len(frame):
        lines += [f"{m}: отрицательных силуэтов {int((points[m + '_silhouette'] < 0).sum())} "
                  f"из {len(frame)} показанных объектов ({number((points[m + '_silhouette'] < 0).mean() * 100, 2)}%)."
                  for m in ['GMM', 'Ward']]
    return charts.cluster_comparison(frame), charts.silhouettes(frame, method), metrics, note(lines), charts.clustering_overview(frame)


@app.callback(Output("association-example", "figure"), Output("rules-table", "children"), Output("association-note", "children"),
              Output("association-overview", "figure"),
              *FILTERS, Input("rule-support", "value"), Input("rule-confidence", "value"))
def update_association(classes, area, outliers, support, confidence):
    rules = association_rules(selected(classes, area, outliers), support, confidence)
    rows = [[int(r.ID), r.Rule, number(r.Support, 3), number(r.Confidence, 3), number(r.Lift, 3)] for r in rules.itertuples()]
    lines = [f"Найдено правил: {len(rules)}. Порог поддержки – {number(support)}, достоверности – {number(confidence)}."]
    if len(rules):
        best = rules.iloc[0]
        lines.append(f"Наибольший lift у правила «{best.Rule}»: {number(best.Lift, 3)}. "
                     f"Его достоверность – {number(best.Confidence * 100, 1)}%. Связь описывает совместную встречаемость признаков.")
    return charts.associations(rules), table(["№", "Правило", "Support", "Confidence", "Lift"], rows, "rules-table"), note(lines), charts.association_overview(rules)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1"); parser.add_argument("--port", type=int, default=8050)
    parser.add_argument("--debug", action="store_true"); args = parser.parse_args()
    app.run(host=args.host, port=args.port, debug=args.debug)
