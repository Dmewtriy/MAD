"""ЛР 3. Подготовка Rice: описательные статистики, корреляции и масштабирование.

Запуск: python prepare_analysis.py
Метки сортов сохраняются отдельно и не участвуют в преобразовании признаков.
"""

import hashlib
import json
import os
import shutil
from itertools import combinations
from pathlib import Path

# Научные графики сохраняются в файлы, графический интерфейс не требуется.
os.environ.setdefault("MPLCONFIGDIR", "/tmp/rice_lab3_matplotlib")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.io import arff
from scipy.stats import shapiro
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

BASE = Path(__file__).resolve().parent
DATA = BASE / "data"
RESULTS = BASE / "results"
SOURCE_URL = "https://archive.ics.uci.edu/dataset/545/rice+cammeo+and+osmancik"

FEATURES = [
    "Area",
    "Perimeter",
    "Major_Axis_Length",
    "Minor_Axis_Length",
    "Eccentricity",
    "Convex_Area",
    "Extent",
]
REMOVED_FEATURES = ["Convex_Area", "Perimeter"]
RETAINED = [feature for feature in FEATURES if feature not in REMOVED_FEATURES]

NAMES = {
    "Area": "Площадь",
    "Perimeter": "Периметр",
    "Major_Axis_Length": "Большая ось",
    "Minor_Axis_Length": "Малая ось",
    "Eccentricity": "Эксцентриситет",
    "Convex_Area": "Площадь оболочки",
    "Extent": "Заполненность",
}
SHORT = {
    "Area": "Area",
    "Perimeter": "Perimeter",
    "Major_Axis_Length": "Major axis",
    "Minor_Axis_Length": "Minor axis",
    "Eccentricity": "Eccentricity",
    "Convex_Area": "Convex area",
    "Extent": "Extent",
}


def savefig(figure, filename):
    """Сохранить рисунок в results и освободить память Matplotlib."""
    figure.savefig(RESULTS / filename, dpi=190, bbox_inches="tight", facecolor="white")
    plt.close(figure)


def load_dataset():
    source = DATA / "Rice_Cammeo_Osmancik.arff"
    records, _ = arff.loadarff(source)
    dataset = pd.DataFrame(records)
    labels = dataset.pop("Class").str.decode("utf-8")
    features = dataset[FEATURES].astype(float)
    assert features.shape == (3810, 7) and features.notna().all().all()

    features.to_csv(DATA / "features_raw.csv", index_label="Row")
    labels.to_frame("Class").to_csv(DATA / "reference_labels.csv", index_label="Row")
    return source, features, labels


def save_descriptive_statistics(features, labels):
    """Сохранить описательные статистики, баланс сортов и проверки нормальности."""
    descriptive = features.describe().T
    descriptive["variance"] = features.var(ddof=1)
    descriptive["skewness"] = features.skew()
    descriptive.to_csv(RESULTS / "descriptive_statistics.csv", index_label="Feature")

    class_balance = labels.value_counts().rename("Count").to_frame()
    class_balance["Percent"] = class_balance["Count"] / len(features) * 100
    class_balance.to_csv(RESULTS / "class_balance.csv", index_label="Class")

    normality_rows = []
    for feature in FEATURES:
        statistic, p_value = shapiro(features[feature])
        normality_rows.append({"Feature": feature, "W": statistic, "p_value": p_value})
    pd.DataFrame(normality_rows).to_csv(RESULTS / "normality_shapiro.csv", index=False)


def analyze_outliers(features):
    """Отметить крайние значения по IQR и проверить геометрические ограничения."""
    first_quartile = features.quantile(0.25)
    third_quartile = features.quantile(0.75)
    interquartile_range = third_quartile - first_quartile
    lower_bounds = first_quartile - 1.5 * interquartile_range
    upper_bounds = third_quartile + 1.5 * interquartile_range
    outlier_flags = features.lt(lower_bounds) | features.gt(upper_bounds)

    outlier_statistics = pd.DataFrame({
        "Lower": lower_bounds,
        "Upper": upper_bounds,
        "Count": outlier_flags.sum(),
        "Percent": outlier_flags.mean() * 100,
    })
    outlier_statistics.to_csv(RESULTS / "outliers_iqr.csv", index_label="Feature")

    row_flags = outlier_flags.add_prefix("IQR_")
    row_flags["Any"] = outlier_flags.any(axis=1)
    row_flags.to_csv(RESULTS / "outlier_flags.csv", index_label="Row")

    invalid_measurements = (
        (features["Area"] <= 0)
        | (features["Perimeter"] <= 0)
        | (features["Minor_Axis_Length"] <= 0)
        | (features["Major_Axis_Length"] < features["Minor_Axis_Length"])
        | (features["Convex_Area"] < features["Area"])
        | ~features["Eccentricity"].between(0, 1)
        | ~features["Extent"].between(0, 1)
    )
    return outlier_flags, invalid_measurements


def analyze_feature_dependencies(features):
    """Оценить линейное дублирование и зависимости геометрических признаков."""
    correlations = features.corr()
    correlations.to_csv(RESULTS / "correlations_pearson.csv", index_label="Feature")

    correlation_pairs = pd.DataFrame([
        {"Feature_1": first, "Feature_2": second, "Pearson": correlations.loc[first, second]}
        for first, second in combinations(FEATURES, 2)
    ])
    correlation_pairs["Abs_Pearson"] = correlation_pairs["Pearson"].abs()
    correlation_pairs.sort_values("Abs_Pearson", ascending=False).to_csv(
        RESULTS / "correlation_pairs.csv", index=False,
    )
    feature_selection = pd.DataFrame({
        "Feature": FEATURES,
        "Retained_candidate": [feature in RETAINED for feature in FEATURES],
    })
    feature_selection.to_csv(RESULTS / "feature_selection.csv", index=False)

    major_axis = features["Major_Axis_Length"]
    minor_axis = features["Minor_Axis_Length"]
    expected_eccentricity = np.sqrt(1 - (minor_axis / major_axis) ** 2)
    ellipse_area = np.pi * major_axis * minor_axis / 4
    relative_area_error = abs(features["Area"] - ellipse_area) / features["Area"]
    geometry_checks = {
        "eccentricity_formula_max_error": float(
            abs(features["Eccentricity"] - expected_eccentricity).max()
        ),
        "ellipse_area_relative_error_median": float(relative_area_error.median()),
        "ellipse_area_relative_error_q95": float(relative_area_error.quantile(0.95)),
    }
    return correlations, geometry_checks


def standardize_features(features):
    """Обучить StandardScaler без меток и сохранить оба набора признаков."""
    scaler = StandardScaler()
    standardized = pd.DataFrame(
        scaler.fit_transform(features), columns=FEATURES, index=features.index,
    )
    standardized.to_csv(DATA / "features_standardized_all.csv", index_label="Row")
    standardized[RETAINED].to_csv(
        DATA / "features_standardized_reduced.csv", index_label="Row",
    )
    scaling_parameters = pd.DataFrame({
        "Feature": FEATURES,
        "Mean": scaler.mean_,
        "Scale_ddof0": scaler.scale_,
        "Z_mean": standardized.mean(),
        "Z_std_ddof0": standardized.std(ddof=0),
    })
    scaling_parameters.to_csv(RESULTS / "scaling.csv", index=False)

    assert np.allclose(standardized.mean(), 0, atol=1e-12)
    assert np.allclose(standardized.std(ddof=0), 1)
    assert np.allclose(standardized.corr(), features.corr())
    return standardized


def analyze_pca(standardized):
    """Исследовать размерность всех семи признаков; whitening не применяется."""
    pca = PCA(svd_solver="full")
    scores = pca.fit_transform(standardized)
    component_count = standardized.shape[1]
    variance = pd.DataFrame({
        "Component": np.arange(1, component_count + 1),
        "Explained_ratio": pca.explained_variance_ratio_,
        "Cumulative_ratio": pca.explained_variance_ratio_.cumsum(),
    })
    variance.to_csv(RESULTS / "pca_variance.csv", index=False)
    coefficients = pd.DataFrame(
        pca.components_.T,
        index=FEATURES,
        columns=[f"PC{number}" for number in range(1, component_count + 1)],
    )
    coefficients.to_csv(RESULTS / "pca_coefficients.csv", index_label="Feature")
    return pca, scores


def scatter_matrix(features, filename, title):
    """Показать все объекты: на диагонали гистограммы, вне диагонали точки."""
    feature_count = features.shape[1]
    figure, axes = plt.subplots(
        feature_count, feature_count,
        figsize=(2.05 * feature_count, 2.05 * feature_count), squeeze=False,
    )
    for row, y_feature in enumerate(features):
        for column, x_feature in enumerate(features):
            axis = axes[row, column]
            if row == column:
                axis.hist(features[x_feature], bins=35, color="#2878a4", alpha=0.85)
            else:
                axis.scatter(
                    features[x_feature], features[y_feature], s=3, alpha=0.16,
                    color="#196b98", edgecolors="none", rasterized=True,
                )
            axis.xaxis.set_major_locator(MaxNLocator(3))
            axis.yaxis.set_major_locator(MaxNLocator(3))
            axis.tick_params(labelsize=7, pad=1)
            axis.grid(alpha=0.18)
            if row == feature_count - 1:
                axis.set_xlabel(SHORT.get(x_feature, x_feature), fontsize=10)
            else:
                axis.tick_params(labelbottom=False)
            if column == 0:
                axis.set_ylabel(SHORT.get(y_feature, y_feature), fontsize=10)
            else:
                axis.tick_params(labelleft=False)

    figure.suptitle(title, fontsize=13, y=0.995)
    figure.text(
        0.5, 0.005,
        "Все 3810 объектов; цвет одинаковый; Class не используется. На диагонали — частоты.",
        ha="center", fontsize=10,
    )
    figure.tight_layout(rect=(0, 0.025, 1, 0.97), pad=0.5)
    savefig(figure, filename)


def plot_distributions(features):
    figure, axes = plt.subplots(3, 3, figsize=(12, 8))
    for axis, feature in zip(axes.flat, FEATURES):
        axis.hist(features[feature], bins=35, density=True, color="#2878a4", alpha=0.8)
        axis.set_title(NAMES[feature] + " / " + feature, fontsize=10)
        axis.set_ylabel("Плотность")
    for axis in axes.flat[len(FEATURES):]:
        axis.axis("off")
    figure.suptitle("Распределения исходных признаков; n = 3810", fontsize=13)
    figure.tight_layout(rect=(0, 0, 1, 0.97))
    savefig(figure, "01_distributions.png")


def plot_outliers(standardized):
    figure, axis = plt.subplots(figsize=(10, 3.8))
    axis.boxplot(
        [standardized[feature] for feature in FEATURES],
        tick_labels=[SHORT[feature] for feature in FEATURES],
        flierprops={"markersize": 2, "alpha": 0.4},
    )
    axis.set_ylabel("Стандартизированное значение")
    axis.set_title("Выбросы по правилу 1,5 IQR; точки не удалены")
    axis.tick_params(axis="x", labelsize=9)
    figure.tight_layout()
    savefig(figure, "02_outliers.png")


def plot_correlations(correlations):
    figure, axis = plt.subplots(figsize=(9, 7.6))
    sns.heatmap(
        correlations.rename(index=SHORT, columns=SHORT),
        annot=True, fmt=".3f", cmap="RdBu_r", vmin=-1, vmax=1, square=True,
        ax=axis, cbar_kws={"label": "r Пирсона"}, annot_kws={"size": 9},
    )
    axis.set_title("Корреляции на всей выборке; n = 3810")
    figure.tight_layout()
    savefig(figure, "03_correlations.png")


def plot_preparation_results(features, standardized, correlations, pca_scores):
    sns.set_theme(style="whitegrid", font="DejaVu Sans", font_scale=0.95)
    plot_distributions(features)
    plot_outliers(standardized)
    plot_correlations(correlations)
    scatter_matrix(standardized, "04_scatter_all.png", "Все семь стандартизированных признаков")
    scatter_matrix(
        standardized[RETAINED], "05_scatter_reduced.png",
        "Пять признаков после удаления Convex_Area и Perimeter",
    )
    first_components = pd.DataFrame(pca_scores[:, :3], columns=["PC1", "PC2", "PC3"])
    scatter_matrix(
        first_components, "06_scatter_pca_diagnostic.png",
        "Диагностическая проекция PCA: первые три компоненты всех семи признаков",
    )


def build_summary(source, features, outlier_flags, invalid_measurements, geometry_checks, pca):
    return {
        "stage": "data_preparation",
        "dataset_url": SOURCE_URL,
        "dataset_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "n": len(features),
        "n_features": features.shape[1],
        "missing": int(features.isna().sum().sum()),
        "duplicate_features": int(features.duplicated().sum()),
        "outliers_iqr_any": int(outlier_flags.any(axis=1).sum()),
        "physical_violations": int(invalid_measurements.sum()),
        "candidate_features": RETAINED,
        "removed_candidate": REMOVED_FEATURES,
        **geometry_checks,
        "pca_first3_explained": float(pca.explained_variance_ratio_[:3].sum()),
        "clustering_performed_by_this_script": False,
    }


def main():
    DATA.mkdir(exist_ok=True)
    RESULTS.mkdir(exist_ok=True)

    # 1. Загрузка и дескриптивный анализ.
    source, features, labels = load_dataset()
    save_descriptive_statistics(features, labels)
    outlier_flags, invalid_measurements = analyze_outliers(features)

    # 2. Зависимости признаков, стандартизация и диагностика размерности.
    correlations, geometry_checks = analyze_feature_dependencies(features)
    standardized = standardize_features(features)
    pca, pca_scores = analyze_pca(standardized)

    # 3. Рисунки и итоговая сводка подготовительного этапа.
    plot_preparation_results(features, standardized, correlations, pca_scores)
    summary = build_summary(
        source, features, outlier_flags, invalid_measurements, geometry_checks, pca,
    )
    summary_text = json.dumps(summary, ensure_ascii=False, indent=2)
    (RESULTS / "summary.json").write_text(summary_text, encoding="utf-8")
    print(summary_text)


if __name__ == "__main__":
    main()
