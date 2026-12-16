"""Небольшие функции построения интерактивных диаграмм Plotly."""

import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from scipy.stats import linregress, probplot

from analysis import (CLASSES, CLASSIFIERS, COLORS, FEATURES, NAMES, association_rules,
                      anova_results, classification,
                      label, projection, regression_results)

LABELS = {**{f: label(f) for f in FEATURES}, "Class": "Сорт", "Row": "№ зерна",
          "GMM": "Группа GMM", "Ward": "Группа Ward", "PC1": "Главная компонента 1", "PC2": "Главная компонента 2"}


def style(fig, height=355):
    fig.update_layout(template="plotly_white", height=height,
                      font=dict(family="Arial, sans-serif", color="#293c34", size=12),
                      margin=dict(l=50, r=24, t=30, b=50),
                      paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                      legend=dict(orientation="h", y=1.12, x=0),
                      colorway=list(COLORS.values()))
    fig.update_xaxes(gridcolor="#edf0e9", zeroline=False)
    fig.update_yaxes(gridcolor="#edf0e9", zeroline=False)
    return fig


def empty(message="Нет данных. Измените фильтры."):
    fig = go.Figure()
    fig.add_annotation(text=message, x=.5, y=.5, xref="paper", yref="paper", showarrow=False)
    fig.update_xaxes(visible=False)
    fig.update_yaxes(visible=False)
    return style(fig)


def histogram(frame, feature, bins):
    if frame.empty:
        return empty()
    fig = px.histogram(frame, x=feature, color="Class", nbins=bins, barmode="overlay",
                       opacity=.7, color_discrete_map=COLORS, labels=LABELS,
                       category_orders={"Class": CLASSES})
    fig.update_yaxes(title="Количество зёрен")
    return style(fig)


def boxes(frame, feature):
    if frame.empty:
        return empty()
    return style(px.box(frame, x="Class", y=feature, color="Class", points="outliers",
                        color_discrete_map=COLORS, labels=LABELS,
                        category_orders={"Class": CLASSES}))


def balance(frame):
    counts = frame["Class"].value_counts().reindex(CLASSES, fill_value=0)
    return style(go.Figure(go.Bar(x=counts.index, y=counts.values,
                                  marker_color=[COLORS[c] for c in counts.index],
                                  text=counts.values, textposition="auto")).update_layout(
        yaxis_title="Количество зёрен", xaxis_title="Сорт"), height=270)


def correlations(frame, method):
    if len(frame) < 3:
        return empty("Для корреляций нужны хотя бы три наблюдения.")
    corr = frame[FEATURES].corr(method=method)
    return style(go.Figure(go.Heatmap(z=corr.to_numpy(), x=list(NAMES.values()),
                                      y=list(NAMES.values()), zmin=-1, zmax=1,
                                      colorscale="BrBG", texttemplate="%{z:.2f}",
                                      colorbar=dict(title="r"),
                                      hovertemplate="%{y} / %{x}<br>r = %{z:.4f}<extra></extra>")), 440)


def scatter(frame, x, y, regression):
    if frame.empty:
        return empty()
    fig = px.scatter(frame, x=x, y=y, color="Class", color_discrete_map=COLORS,
                      labels=LABELS, hover_data=["Row"], opacity=.55,
                      category_orders={"Class": CLASSES}, render_mode="svg")
    fig.update_traces(marker_size=5)
    if regression and len(frame) >= 3 and frame[x].nunique() > 1:
        fitted = linregress(frame[x], frame[y])
        grid = np.linspace(frame[x].min(), frame[x].max(), 100)
        fig.add_scatter(x=grid, y=fitted.intercept + fitted.slope * grid, mode="lines",
                        line=dict(color="#263c33", width=2),
                        name=f"Линейная модель · R² = {fitted.rvalue ** 2:.3f}")
    return style(fig, 440)


def pca_scatter(frame, color):
    if frame.empty:
        return empty()
    result = projection()
    points = result["points" if color == "Class" else "cluster_points"].loc[frame.index]
    explained = result["variance" if color == "Class" else "cluster_variance"]
    fig = px.scatter(points, x="PC1", y="PC2", color=color, color_discrete_map=COLORS,
                      labels=LABELS, hover_data=["Row", "Class", "GMM", "Ward"], opacity=.55,
                      render_mode="svg")
    fig.update_traces(marker_size=5)
    fig.update_xaxes(title=f"PC1 · {explained[0]:.1%} дисперсии")
    fig.update_yaxes(title=f"PC2 · {explained[1]:.1%} дисперсии")
    return style(fig, 440)


def variance():
    values = projection()["variance"] * 100
    fig = go.Figure(go.Bar(x=[f"PC{i+1}" for i in range(len(values))], y=values,
                           marker_color="#246b55", name="Доля дисперсии"))
    fig.add_scatter(x=[f"PC{i+1}" for i in range(len(values))], y=np.cumsum(values),
                    name="Накопленная доля", mode="lines+markers", line_color="#db8e48")
    fig.update_yaxes(title="Объяснённая дисперсия, %", range=[0, 105])
    return style(fig)


def loadings():
    return style(go.Figure(go.Heatmap(z=projection()["loadings"][:, :3],
                                      x=["PC1", "PC2", "PC3"], y=list(NAMES.values()),
                                      zmin=-1, zmax=1, colorscale="BrBG",
                                      texttemplate="%{z:.2f}", colorbar_title="Нагрузка")))


def confusion(name="SVM"):
    fig = go.Figure(go.Heatmap(z=classification(name)["confusion"], x=CLASSES, y=CLASSES,
                               colorscale="Greens", showscale=False, texttemplate="%{z}",
                               hovertemplate="Истинный: %{y}<br>Прогноз: %{x}<br>%{z} зёрен<extra></extra>"))
    fig.update_xaxes(title="Предсказанный сорт")
    fig.update_yaxes(title="Истинный сорт", autorange="reversed")
    return style(fig, 390)


def roc():
    fig = go.Figure()
    for name in CLASSIFIERS:
        result = classification(name)
        fig.add_scatter(x=result["fpr"], y=result["tpr"], mode="lines",
                        name=f"{name} · AUC = {result['auc']:.4f}")
    fig.add_scatter(x=[0, 1], y=[0, 1], mode="lines", line=dict(dash="dash", color="#aaa"),
                    name="Случайный прогноз")
    fig.update_xaxes(title="Доля ложноположительных (FPR)", range=[0, 1])
    fig.update_yaxes(title="Доля истинноположительных (TPR)", range=[0, 1.01])
    fig = style(fig, 390)
    fig.update_layout(legend=dict(orientation="v", x=1, y=0, xanchor="right", yanchor="bottom",
                                   bgcolor="rgba(255,255,255,.85)"))
    return fig


def cluster_comparison(frame):
    if frame.empty:
        return empty()
    result = projection()
    points = result["cluster_points"].loc[frame.index]
    fig = make_subplots(rows=1, cols=2, subplot_titles=["GMM", "Ward"], horizontal_spacing=.12)
    for col, method in enumerate(["GMM", "Ward"], 1):
        for name in ["Кластер 1", "Кластер 2"]:
            subset = points.loc[points[method] == name]
            fig.add_trace(go.Scatter(x=subset.PC1, y=subset.PC2, mode="markers", name=name,
                                     legendgroup=name, showlegend=col == 1,
                                     marker=dict(size=4, color=COLORS[name], opacity=.5),
                                     customdata=subset[["Row", "Class"]].to_numpy(),
                                     hovertemplate="№ %{customdata[0]} · %{customdata[1]}<extra></extra>"), row=1, col=col)
        fig.update_xaxes(title_text="PC1", row=1, col=col)
        fig.update_yaxes(title_text="PC2", row=1, col=col)
    fig = style(fig, 400)
    fig.update_layout(margin_t=65, legend=dict(y=1.2))
    return fig


def associations(rules=None):
    rules = association_rules() if rules is None else rules
    if rules.empty:
        return empty("Правил с такими порогами нет.")
    fig = go.Figure(go.Scatter(x=rules.Support, y=rules.Confidence,
                               mode="markers+text" if len(rules) <= 20 else "markers",
                               text=rules.ID, textposition="middle center", textfont_color="white",
                               marker=dict(size=24, color=rules.Lift, colorscale="Viridis", showscale=True,
                                           colorbar=dict(title="Lift")),
                               customdata=rules[["Rule", "Lift"]].to_numpy(),
                               hovertemplate="%{customdata[0]}<br>Поддержка %{x:.3f}<br>Достоверность %{y:.3f}"
                                             "<br>Lift %{customdata[1]:.3f}<extra></extra>"))
    fig.update_xaxes(title="Поддержка", range=[0, .55])
    fig.update_yaxes(title="Достоверность", range=[0, 1.06])
    return style(fig, 350)


def residuals(frame, x, y):
    result = regression_results(frame, x, y)
    if result is None:
        return empty("Нужно хотя бы три наблюдения с разными значениями.")
    data = frame[["Class", "Row"]].copy()
    data["Fitted"], data["Residual"] = result["fitted"], result["residuals"]
    fig = px.scatter(data, x="Fitted", y="Residual", color="Class", hover_data=["Row"],
                      color_discrete_map=COLORS, opacity=.5,
                      labels={"Fitted": "Расчётное значение", "Residual": "Остаток", "Class": "Сорт"})
    fig.update_traces(marker_size=4)
    fig.add_hline(y=0, line_color="#263d33", line_width=1)
    return style(fig, 420)


def anova_boxes(frame, feature):
    return boxes(frame, feature)


def mean_intervals(frame, feature):
    result = anova_results(frame, feature)
    if result is None:
        return empty("Для каждого сорта нужны хотя бы два разных наблюдения.")
    groups = result["groups"]
    fig = go.Figure(go.Scatter(x=groups.Class, y=groups.Mean, mode="markers",
                               marker=dict(size=12, color=[COLORS[c] for c in groups.Class]),
                               error_y=dict(type="data", array=groups.CI, thickness=2, width=8),
                               hovertemplate="%{x}<br>Среднее %{y:.4f}<extra></extra>"))
    fig.update_yaxes(title=label(feature))
    fig.update_xaxes(title="Сорт")
    return style(fig, 390)


def qq_groups(frame, feature):
    if frame.empty:
        return empty()
    fig = make_subplots(rows=1, cols=2, subplot_titles=CLASSES, horizontal_spacing=.12)
    for col, name in enumerate(CLASSES, 1):
        values = frame.loc[frame.Class == name, feature]
        if len(values) < 3 or values.std(ddof=1) == 0:
            fig.add_annotation(text="Недостаточно разных наблюдений", x=.5, y=.5,
                               xref=f"x{col if col > 1 else ''} domain",
                               yref=f"y{col if col > 1 else ''} domain", showarrow=False)
            continue
        standardized = (values - values.mean()) / values.std(ddof=1)
        theoretical, observed = probplot(standardized, dist="norm", fit=False)
        fig.add_trace(go.Scatter(x=theoretical, y=observed, mode="markers", name=name,
                                 showlegend=False, marker=dict(size=4, color=COLORS[name], opacity=.55),
                                 hovertemplate="Теоретический квантиль %{x:.3f}<br>Наблюдаемый %{y:.3f}<extra></extra>"), row=1, col=col)
        ends = [min(theoretical.min(), observed.min()), max(theoretical.max(), observed.max())]
        fig.add_trace(go.Scatter(x=ends, y=ends, mode="lines", line=dict(color="#293c34", dash="dash"),
                                 showlegend=False, hoverinfo="skip"), row=1, col=col)
        fig.update_xaxes(title_text="Квантили нормального распределения", row=1, col=col)
        fig.update_yaxes(title_text="Стандартизированные наблюдения", row=1, col=col)
    fig = style(fig, 430)
    fig.update_layout(margin_t=55, meta={"feature": feature})
    return fig


def _silhouette_panel(fig, frame, method, col=None, showlegend=True):
    result = projection()
    points = result["points"].loc[frame.index]
    tickvals, ticktext = [], []
    start = max(5, int(len(points) * .02))
    gap = start
    for cluster in ["Кластер 1", "Кластер 2"]:
        values = np.sort(points.loc[points[method] == cluster, method + "_silhouette"].to_numpy())
        if not len(values):
            continue
        ranks = np.arange(start, start + len(values))
        trace = go.Scatter(x=np.r_[0., values, 0.], y=np.r_[ranks[0], ranks, ranks[-1]],
                           fill="toself", mode="lines", line=dict(width=0),
                           fillcolor=COLORS[cluster], name=cluster, legendgroup=cluster,
                           showlegend=showlegend, hovertemplate="Силуэт %{x:.3f}<extra></extra>")
        if col is None: fig.add_trace(trace)
        else: fig.add_trace(trace, row=1, col=col)
        tickvals.append(float((ranks[0] + ranks[-1]) / 2))
        ticktext.append(f"{cluster} · {len(values)}")
        start += len(values) + gap
    location = {} if col is None else {"row": 1, "col": col}
    fig.update_xaxes(title_text="Силуэт объекта", range=[-1, 1], **location)
    fig.update_yaxes(tickvals=tickvals, ticktext=ticktext, showgrid=False, zeroline=False, **location)
    mean = float(result["metrics"].loc[method, "Silhouette"])
    fig.add_vline(x=0, line_width=1, line_color="#b9c3bc", **location)
    fig.add_vline(x=mean, line_width=2, line_dash="dash", line_color="#293c34",
                  annotation_text=f"Среднее {mean:.3f}", annotation_position="top right", **location)


def silhouettes(frame, method):
    if frame.empty:
        return empty()
    fig = go.Figure()
    _silhouette_panel(fig, frame, method)
    fig = style(fig, 460)
    fig.update_layout(margin_t=70, legend=dict(y=1.13))
    return fig


def all_distributions(frame, bins=30):
    if frame.empty:
        return empty()
    fig = make_subplots(rows=3, cols=3, subplot_titles=[NAMES[f] for f in FEATURES],
                        horizontal_spacing=.09, vertical_spacing=.14)
    for i, feature in enumerate(FEATURES):
        row, col = i // 3 + 1, i % 3 + 1
        low, high = float(frame[feature].min()), float(frame[feature].max())
        step = (high - low) / bins if high > low else 1.
        if high == low:
            low, high = low - .5, high + .5
        for name in CLASSES:
            fig.add_trace(go.Histogram(x=frame.loc[frame.Class == name, feature], name=name,
                                      legendgroup=name, showlegend=i == 0, histnorm="percent",
                                      marker_color=COLORS[name], opacity=.6,
                                      xbins=dict(start=low, end=high, size=step)), row=row, col=col)
        fig.update_xaxes(title_text=label(feature), row=row, col=col)
        fig.update_yaxes(title_text="%", row=row, col=col)
    for col in [2, 3]:
        fig.update_xaxes(visible=False, row=3, col=col)
        fig.update_yaxes(visible=False, row=3, col=col)
    fig = style(fig, 1000)
    fig.update_layout(barmode="overlay", margin_t=75, legend=dict(y=1.08))
    return fig


def scatter_matrix(frame):
    if frame.empty:
        return empty()
    fig = px.scatter_matrix(frame, dimensions=FEATURES, color="Class", labels=LABELS,
                            color_discrete_map=COLORS, category_orders={"Class": CLASSES})
    fig.update_traces(diagonal_visible=False, showupperhalf=False, marker=dict(size=2, opacity=.4))
    fig = style(fig, 1080)
    fig.update_layout(margin=dict(l=115, r=35, t=55, b=115), font_size=10, legend=dict(y=1.04))
    return fig


def regression_matrix(frame):
    if len(frame) < 3:
        return empty("Нужно хотя бы три наблюдения.")
    scores = frame[FEATURES].corr().pow(2).to_numpy(copy=True)
    np.fill_diagonal(scores, np.nan)
    fig = go.Figure(go.Heatmap(z=scores, x=list(NAMES.values()), y=list(NAMES.values()),
                               zmin=0, zmax=1, colorscale="Greens", texttemplate="%{z:.3f}",
                               colorbar_title="R²", hovertemplate="Y: %{y}<br>X: %{x}<br>R² = %{z:.4f}<extra></extra>"))
    fig.update_xaxes(title="Признак X")
    fig.update_yaxes(title="Отклик Y")
    return style(fig, 590)


def anova_overview(frame):
    values = [(NAMES[f], result["eta2"] * 100) for f in FEATURES if (result := anova_results(frame, f)) is not None]
    if not values:
        return empty("Для сравнения нужны оба сорта и хотя бы два разных значения в каждой группе.")
    names, effects = zip(*sorted(values, key=lambda value: value[1]))
    fig = go.Figure(go.Bar(y=names, x=effects, orientation="h", marker_color="#246b55",
                           text=[f"{v:.2f}%" for v in effects], textposition="outside", cliponaxis=False))
    fig.update_xaxes(title="Доля межгрупповой дисперсии η², %", range=[0, min(105, max(effects) * 1.15)])
    fig.update_yaxes(title="")
    return style(fig, 430)


def factor_overview(frame):
    if frame.empty:
        return empty()
    points = projection()["points"].loc[frame.index]
    pairs = [("PC1", "PC2"), ("PC1", "PC3"), ("PC2", "PC3")]
    fig = make_subplots(rows=1, cols=3, subplot_titles=[f"{x} / {y}" for x, y in pairs], horizontal_spacing=.09)
    for col, (x, y) in enumerate(pairs, 1):
        for name in CLASSES:
            group = points.loc[points.Class == name]
            fig.add_trace(go.Scatter(x=group[x], y=group[y], mode="markers", name=name,
                                     legendgroup=name, showlegend=col == 1,
                                     marker=dict(size=3, opacity=.4, color=COLORS[name])), row=1, col=col)
        fig.update_xaxes(title_text=x, row=1, col=col)
        fig.update_yaxes(title_text=y, row=1, col=col)
    fig = style(fig, 430)
    fig.update_layout(margin_t=65, legend=dict(y=1.18))
    return fig


def classification_overview():
    fig = make_subplots(rows=1, cols=len(CLASSIFIERS), subplot_titles=CLASSIFIERS, horizontal_spacing=.1)
    maximum = max(classification(name)["confusion"].max() for name in CLASSIFIERS)
    for col, name in enumerate(CLASSIFIERS, 1):
        fig.add_trace(go.Heatmap(z=classification(name)["confusion"], x=CLASSES, y=CLASSES,
                                 zmin=0, zmax=maximum, colorscale="Greens", texttemplate="%{z}",
                                 showscale=False), row=1, col=col)
        fig.update_xaxes(title_text="Прогноз", row=1, col=col)
        fig.update_yaxes(title_text="Истинный сорт" if col == 1 else "", autorange="reversed", row=1, col=col)
    return style(fig, 390)


def clustering_overview(frame):
    if frame.empty:
        return empty()
    fig = make_subplots(rows=1, cols=2, subplot_titles=["GMM", "Ward"], horizontal_spacing=.11)
    for col, method in enumerate(["GMM", "Ward"], 1):
        _silhouette_panel(fig, frame, method, col=col, showlegend=col == 1)
    fig = style(fig, 500)
    fig.update_layout(margin_t=80, legend=dict(y=1.18))
    return fig


def association_overview(rules):
    if rules.empty:
        return empty("Правил с выбранными порогами нет.")
    matrix = np.full((len(FEATURES), len(FEATURES)), np.nan)
    for rule in rules.itertuples():
        matrix[FEATURES.index(rule.Antecedent), FEATURES.index(rule.Consequent)] = rule.Lift
    fig = go.Figure(go.Heatmap(z=matrix, x=list(NAMES.values()), y=list(NAMES.values()),
                               zmin=0, zmax=max(2., float(rules.Lift.max())), colorscale="YlGnBu",
                               texttemplate="%{z:.2f}", colorbar_title="Lift",
                               hovertemplate="%{y} → %{x}<br>Lift %{z:.3f}<extra></extra>"))
    fig.update_xaxes(title="Следствие: выше медианы")
    fig.update_yaxes(title="Условие: выше медианы")
    return style(fig, 600)
