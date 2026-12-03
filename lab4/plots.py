"""Графики ЛР 4. Здесь только оформление изображений, без расчёта факторов.

Основные вычисления находятся в prepare_analysis.py и factor_analysis.py.
Все рисунки сохраняются в results/; окно Matplotlib открывать не требуется.
"""

import os
from itertools import combinations

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mad_lab4_matplotlib")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from config import RESULTS, FEATURES, NAMES, SHORT


def configure_plot_style():
    """Использовать то же оформление рисунков, что в готовом отчёте."""
    sns.set_theme(style="whitegrid", font="DejaVu Sans", font_scale=0.95)


def savefig(figure, filename):
    """Записать рисунок в results/ и освободить память Matplotlib."""
    figure.savefig(RESULTS / filename, dpi=190, bbox_inches="tight", facecolor="white")
    plt.close(figure)


def plot_results(features, standardized, correlation):
    """Показать распределения, диаграммы размаха и исходные корреляции."""
    sns.set_theme(style="whitegrid", font="DejaVu Sans", font_scale=0.95)
    figure, axes = plt.subplots(3, 3, figsize=(12, 8))
    for axis, feature in zip(axes.flat, FEATURES):
        axis.hist(features[feature], bins=35, density=True, color="#2878a4", alpha=0.85)
        axis.set_title(f"{NAMES[feature]} / {SHORT[feature]}", fontsize=10)
        axis.set_ylabel("Плотность")
    for axis in list(axes.flat)[len(FEATURES):]:
        axis.set_visible(False)
    figure.suptitle(f"Распределения исходных признаков; n = {len(features)}")
    figure.tight_layout()
    savefig(figure, "01_distributions.png")

    figure, axis = plt.subplots(figsize=(11, 4))
    axis.boxplot(standardized.to_numpy(), tick_labels=[SHORT[f] for f in FEATURES],
                 flierprops={"markersize": 2, "alpha": 0.4})
    axis.set_ylabel("Стандартизированное значение")
    axis.set_title("Диаграммы размаха; крайние наблюдения сохранены")
    figure.tight_layout()
    savefig(figure, "02_boxplots.png")

    figure, axis = plt.subplots(figsize=(9, 7))
    sns.heatmap(correlation, vmin=-1, vmax=1, cmap="RdBu_r", annot=True, fmt=".3f",
                xticklabels=[SHORT[f] for f in FEATURES],
                yticklabels=[SHORT[f] for f in FEATURES], square=True, ax=axis,
                annot_kws={"fontsize": 9})
    axis.set_title("Корреляции Пирсона; все семь количественных признаков")
    figure.tight_layout()
    savefig(figure, "03_correlations.png")


def plot_spectrum(eigen_table):
    """Каменистая осыпь и единичный порог критерия Кайзера."""
    figure, axis = plt.subplots(figsize=(10.5, 4.8))
    axis.plot(eigen_table.Component, eigen_table.Eigenvalue, "o-", color="#2878a4")
    axis.axhline(1, color="#c44444", linestyle="--", label="Кайзер: λ > 1")
    axis.axvspan(3.5, 7.3, color="#dddddd", alpha=0.4, label="Почти нулевые компоненты")
    for row in eigen_table.iloc[:4].itertuples():
        axis.annotate(f"{row.Eigenvalue:.4f}", (row.Component, row.Eigenvalue),
                      xytext=(8, 9), textcoords="offset points", fontsize=10)
    axis.set(xlabel="Номер компоненты", ylabel="Собственное число λ",
             xticks=list(range(1, 8)), xlim=(0.7, 7.3), ylim=(-0.08, 5.2),
             title="Каменистая осыпь: резкий переход к почти нулевым λ после третьей компоненты")
    axis.legend(loc="upper right")
    figure.tight_layout()
    savefig(figure, "04_scree.png")


def plot_loadings(before, after):
    """Сопоставить матрицы нагрузок до и после вращения."""
    figure, axes = plt.subplots(1, 2, figsize=(10.5, 6), sharey=True)
    for axis, matrix, title, labels in zip(
        axes, [before, after], ["До вращения", "После Varimax"],
        [["PC1", "PC2", "PC3"], ["F1", "F2", "F3"]],
    ):
        sns.heatmap(matrix, ax=axis, vmin=-1, vmax=1, cmap="RdBu_r", annot=True,
                    fmt=".3f", yticklabels=[SHORT[f] for f in FEATURES],
                    xticklabels=labels, cbar=axis is axes[1], annot_kws={"fontsize": 10})
        axis.set_title(title)
    figure.tight_layout()
    savefig(figure, "05_loadings.png")


def plot_loading_scatter(before, after):
    """Показать семь признаков в трёх попарных проекциях нагрузок."""
    pairs = list(combinations(range(3), 2))
    figure, axes = plt.subplots(2, 3, figsize=(10.5, 7.8))
    abbreviations = ["Area", "Perim", "Major", "Minor", "Ecc", "Convex", "Extent"]
    for row, (matrix, prefix, title) in enumerate(
        [(before, "PC", "До вращения"), (after, "F", "После Varimax")]
    ):
        for axis, (first, second) in zip(axes[row], pairs):
            axis.add_patch(plt.Circle((0, 0), 1, fill=False, linestyle="--", color="#aaaaaa"))
            axis.axhline(0, color="#aaaaaa", linewidth=0.8)
            axis.axvline(0, color="#aaaaaa", linewidth=0.8)
            for i, name in enumerate(abbreviations):
                point = matrix[i, [first, second]]
                axis.plot([0, point[0]], [0, point[1]], color="#2878a4", alpha=0.4)
                axis.scatter(*point, s=25, color="#2878a4")
            # Разнести подписи по сторонам графика: площади почти совпадают,
            # а в проекциях с F3 несколько точек лежат около одной оси.
            for right_side in [False, True]:
                indices = [i for i in range(len(FEATURES))
                           if bool(matrix[i, first] >= 0) == right_side]
                indices.sort(key=lambda i: matrix[i, second])
                if not indices:
                    continue
                heights = np.clip(matrix[indices, second], -0.95, 0.95)
                for i in range(1, len(heights)):
                    heights[i] = max(heights[i], heights[i-1] + 0.23)
                heights -= max(0.0, heights[-1] - 1.0)
                label_x = 1.12 if right_side else -1.12
                for i, label_y in zip(indices, heights):
                    axis.annotate(abbreviations[i], matrix[i, [first, second]],
                                  xytext=(label_x, label_y), fontsize=11,
                                  ha="left" if right_side else "right", va="center",
                                  arrowprops={"arrowstyle": "-", "color": "#888888", "lw": 0.6})
            axis.set(xlabel=f"{prefix}{first+1}", ylabel=f"{prefix}{second+1}",
                     xlim=(-1.9, 1.9), ylim=(-1.25, 1.25), title=title,
                     xticks=[-1, 0, 1], yticks=[-1, 0, 1])
            axis.set_aspect("equal", adjustable="box")
    figure.tight_layout()
    savefig(figure, "06_loading_scatter.png")


def plot_scores(before, after):
    """Показать все наблюдения в единичных координатах до и после вращения."""
    pairs = list(combinations(range(3), 2))
    figure, axes = plt.subplots(2, 3, figsize=(12.5, 8))
    limit = max(abs(before).max(), abs(after).max()) + 0.25
    for row, (matrix, prefix, title) in enumerate(
        [(before, "U", "До вращения"), (after, "F", "После Varimax")]
    ):
        for axis, (first, second) in zip(axes[row], pairs):
            axis.scatter(matrix[:, first], matrix[:, second], s=4, alpha=0.18,
                         color="#2878a4", edgecolors="none")
            axis.set(xlabel=f"{prefix}{first+1}", ylabel=f"{prefix}{second+1}",
                     title=title, xlim=(-limit, limit), ylim=(-limit, limit))
            axis.set_aspect("equal", adjustable="box")
    figure.suptitle("Все 3810 объектов; дисперсия каждой изображённой координаты равна 1")
    figure.tight_layout()
    savefig(figure, "07_factor_scores.png")


def plot_quality(communalities):
    """Сопоставить остатки корреляций и общности для двух и трёх компонент."""
    figure, axes = plt.subplots(1, 2, figsize=(12, 5.5))
    matrices = [pd.read_csv(RESULTS / f"residual_correlations_{m}PC.csv", index_col=0)
                for m in [2, 3]]
    limit = max(abs(matrix.to_numpy()).max() for matrix in matrices)
    for axis, matrix, count in zip(axes, matrices, [2, 3]):
        sns.heatmap(matrix, ax=axis, cmap="RdBu_r", vmin=-limit, vmax=limit, annot=True,
                    fmt=".3f", square=True, xticklabels=[SHORT[f] for f in FEATURES],
                    yticklabels=[SHORT[f] for f in FEATURES], annot_kws={"fontsize": 8},
                    cbar=axis is axes[1])
        axis.set_title(f"{count} компоненты: остатки корреляций")
    figure.tight_layout()
    savefig(figure, "08_residuals.png")

    figure, axis = plt.subplots(figsize=(11, 4.5))
    positions = np.arange(len(FEATURES))
    axis.bar(positions - 0.18, communalities.h2_2PC, width=0.36, label="2 компоненты", color="#2878a4")
    axis.bar(positions + 0.18, communalities.h2_3PC, width=0.36, label="3 компоненты", color="#e58a32")
    axis.set(xticks=positions, xticklabels=[SHORT[f] for f in FEATURES],
             ylim=(0, 1.1), ylabel="Доля воспроизведённой дисперсии h²",
             title="Общности признаков: вклад третьей компоненты особенно важен для Extent")
    axis.legend(loc="lower left")
    figure.tight_layout()
    savefig(figure, "09_communalities.png")

