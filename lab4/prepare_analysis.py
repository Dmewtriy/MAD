"""ЛР 4. Подготовка Rice к анализу главных компонент и вращению Varimax.

Запуск из корня проекта: lab3/.venv/bin/python lab4/prepare_analysis.py
Метки сортов сохраняются отдельно и в факторном анализе не используются.
"""

import hashlib
import json
import os
from pathlib import Path
import shutil

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mad_lab4_matplotlib")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.io import arff
from scipy.stats import shapiro
import seaborn as sns

BASE = Path(__file__).resolve().parent
DATA = BASE / "data"
RESULTS = BASE / "results"
SOURCE_URL = "https://archive.ics.uci.edu/dataset/545/rice+cammeo+and+osmancik"
FEATURES = [
    "Area", "Perimeter", "Major_Axis_Length", "Minor_Axis_Length",
    "Eccentricity", "Convex_Area", "Extent",
]
NAMES = {
    "Area": "Площадь", "Perimeter": "Периметр",
    "Major_Axis_Length": "Большая ось", "Minor_Axis_Length": "Малая ось",
    "Eccentricity": "Эксцентриситет", "Convex_Area": "Площадь оболочки",
    "Extent": "Заполненность",
}
SHORT = {
    "Area": "Area", "Perimeter": "Perimeter",
    "Major_Axis_Length": "Major axis", "Minor_Axis_Length": "Minor axis",
    "Eccentricity": "Eccentricity", "Convex_Area": "Convex area", "Extent": "Extent",
}


def savefig(figure, filename):
    figure.savefig(RESULTS / filename, dpi=190, bbox_inches="tight", facecolor="white")
    plt.close(figure)


def load_dataset():
    DATA.mkdir(exist_ok=True)
    source = DATA / "Rice_Cammeo_Osmancik.arff"
    if not source.exists():
        previous = BASE.parent / "RGR_B" / "data" / source.name
        if not previous.exists():
            raise FileNotFoundError(f"Поместите исходный ARFF из UCI в {source}")
        shutil.copyfile(previous, source)
    records, _ = arff.loadarff(source)
    dataset = pd.DataFrame(records)
    labels = dataset.pop("Class").str.decode("utf-8")
    features = dataset[FEATURES].astype(float)
    assert features.shape == (3810, 7)
    assert np.isfinite(features.to_numpy()).all()
    features.to_csv(DATA / "features_raw.csv", index_label="Row")
    labels.to_frame("Class").to_csv(DATA / "reference_labels.csv", index_label="Row")
    return source, features, labels


def descriptive_analysis(features, labels):
    descriptive = features.describe().T
    descriptive["variance"] = features.var(ddof=1)
    descriptive["skewness"] = features.skew()
    descriptive["excess_kurtosis"] = features.kurt()
    descriptive.to_csv(RESULTS / "descriptive_statistics.csv", index_label="Feature")
    balance = labels.value_counts().rename("Count").to_frame()
    balance["Percent"] = 100 * balance.Count / len(labels)
    balance.to_csv(RESULTS / "class_balance.csv", index_label="Class")
    normality = []
    for feature in FEATURES:
        statistic, p_value = shapiro(features[feature])
        normality.append({
            "Feature": feature, "W": statistic, "p_value": p_value,
            "p_bonferroni": min(1.0, len(FEATURES) * p_value),
        })
    pd.DataFrame(normality).to_csv(RESULTS / "normality_shapiro.csv", index=False)
    q1, q3 = features.quantile(0.25), features.quantile(0.75)
    lower, upper = q1 - 1.5 * (q3 - q1), q3 + 1.5 * (q3 - q1)
    flags = features.lt(lower) | features.gt(upper)
    pd.DataFrame({
        "Lower": lower, "Upper": upper, "Count": flags.sum(),
        "Percent": flags.mean() * 100,
    }).to_csv(RESULTS / "outliers_iqr.csv", index_label="Feature")
    row_flags = flags.add_prefix("IQR_")
    row_flags["Any"] = flags.any(axis=1)
    row_flags.to_csv(RESULTS / "outlier_flags.csv", index_label="Row")
    invalid = (
        (features["Area"] <= 0) | (features["Perimeter"] <= 0)
        | (features["Minor_Axis_Length"] <= 0)
        | (features["Major_Axis_Length"] < features["Minor_Axis_Length"])
        | (features["Convex_Area"] < features["Area"])
        | ~features["Eccentricity"].between(0, 1)
        | ~features["Extent"].between(0, 1)
    )
    return flags, invalid


def standardize(features):
    """Выборочная стандартизация: ZᵀZ/(n−1) точно совпадает с матрицей R."""
    means, scales = features.mean(), features.std(ddof=1)
    standardized = (features - means) / scales
    standardized.to_csv(DATA / "features_standardized.csv", index_label="Row")
    pd.DataFrame({
        "Mean": means, "Std_ddof1": scales,
        "Z_mean": standardized.mean(), "Z_std_ddof1": standardized.std(ddof=1),
    }).to_csv(RESULTS / "scaling.csv", index_label="Feature")
    assert np.allclose(standardized.mean(), 0, atol=1e-12)
    assert np.allclose(standardized.std(ddof=1), 1)
    assert np.allclose(standardized.cov(), features.corr())
    return standardized


def plot_results(features, standardized, correlation):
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


def main():
    RESULTS.mkdir(exist_ok=True)
    source, features, labels = load_dataset()
    flags, invalid = descriptive_analysis(features, labels)
    correlation = features.corr()
    correlation.to_csv(RESULTS / "correlations_pearson.csv", index_label="Feature")
    standardized = standardize(features)
    plot_results(features, standardized, correlation)
    major, minor = features.Major_Axis_Length, features.Minor_Axis_Length
    expected_eccentricity = np.sqrt(1 - (minor / major) ** 2)
    summary = {
        "dataset": "Rice (Cammeo and Osmancik)", "dataset_url": SOURCE_URL,
        "dataset_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "n": len(features), "p": len(FEATURES), "features": FEATURES,
        "missing": int(features.isna().sum().sum()),
        "duplicate_features": int(features.duplicated().sum()),
        "outliers_iqr_any": int(flags.any(axis=1).sum()),
        "physical_violations": int(invalid.sum()),
        "eccentricity_formula_max_error": float(abs(features.Eccentricity - expected_eccentricity).max()),
        "standardization_ddof": 1, "labels_used_in_factor_analysis": False,
        "rows_removed": 0, "features_removed": [],
    }
    (RESULTS / "preparation_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8",
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
