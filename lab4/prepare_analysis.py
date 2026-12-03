"""ЛР 4: подготовка Rice с помощью pandas и scipy.

Запуск: lab3/.venv/bin/python lab4/prepare_analysis.py
"""

import numpy as np
import pandas as pd
from scipy.io import arff
from scipy.stats import shapiro, zscore

from config import DATA, RESULTS, FEATURES
from result_files import save_preparation_summary
from plots import plot_results


def main():
    RESULTS.mkdir(exist_ok=True)

    # 1. Читаем ARFF. Метки сортов отделяем от семи числовых признаков.
    source = DATA / "Rice_Cammeo_Osmancik.arff"
    records, _ = arff.loadarff(source)
    dataset = pd.DataFrame(records)
    labels = dataset.pop("Class").str.decode("utf-8")
    features = dataset[FEATURES].astype(float)
    assert features.shape == (3810, 7) and np.isfinite(features.to_numpy()).all()
    features.to_csv(DATA / "features_raw.csv", index_label="Row")
    labels.to_frame("Class").to_csv(DATA / "reference_labels.csv", index_label="Row")

    # 2. Описательные статистики рассчитывает pandas, нормальность — scipy.
    statistics = features.describe().T
    statistics["variance"] = features.var(ddof=1)
    statistics["skewness"] = features.skew()
    statistics["excess_kurtosis"] = features.kurt()
    statistics.to_csv(RESULTS / "descriptive_statistics.csv", index_label="Feature")
    balance = labels.value_counts().rename("Count").to_frame()
    balance["Percent"] = 100 * balance["Count"] / len(labels)
    balance.to_csv(RESULTS / "class_balance.csv", index_label="Class")
    normality = []
    for feature in FEATURES:
        statistic, p_value = shapiro(features[feature])
        normality.append({"Feature": feature, "W": statistic, "p_value": p_value,
                          "p_bonferroni": min(1.0, len(FEATURES) * p_value)})
    pd.DataFrame(normality).to_csv(RESULTS / "normality_shapiro.csv", index=False)

    # 3. Отмечаем значения вне Q1 − 1,5·IQR и Q3 + 1,5·IQR. Строки сохраняем.
    first_quartile, third_quartile = features.quantile(0.25), features.quantile(0.75)
    iqr = third_quartile - first_quartile
    lower, upper = first_quartile - 1.5 * iqr, third_quartile + 1.5 * iqr
    flags = features.lt(lower) | features.gt(upper)
    pd.DataFrame({"Lower": lower, "Upper": upper, "Count": flags.sum(),
                  "Percent": 100 * flags.mean()}).to_csv(
        RESULTS / "outliers_iqr.csv", index_label="Feature",
    )
    row_flags = flags.add_prefix("IQR_")
    row_flags["Any"] = flags.any(axis=1)
    row_flags.to_csv(RESULTS / "outlier_flags.csv", index_label="Row")
    invalid = (
        (features["Area"] <= 0) | (features["Perimeter"] <= 0)
        | (features["Minor_Axis_Length"] <= 0)
        | (features["Major_Axis_Length"] < features["Minor_Axis_Length"])
        | (features["Convex_Area"] < features["Area"])
        | ~features["Eccentricity"].between(0, 1) | ~features["Extent"].between(0, 1)
    )

    # 4. Готовая стандартизация scipy: среднее 0, выборочная дисперсия 1.
    standardized = pd.DataFrame(zscore(features, ddof=1), index=features.index, columns=FEATURES)
    standardized.to_csv(DATA / "features_standardized.csv", index_label="Row")
    pd.DataFrame({"Mean": features.mean(), "Std_ddof1": features.std(ddof=1),
                  "Z_mean": standardized.mean(), "Z_std_ddof1": standardized.std(ddof=1)}).to_csv(
        RESULTS / "scaling.csv", index_label="Feature",
    )
    correlation = features.corr()
    correlation.to_csv(RESULTS / "correlations_pearson.csv", index_label="Feature")
    assert np.allclose(standardized.cov(), correlation)

    # 5. Записываем служебную сводку и строим три рисунка.
    save_preparation_summary(source, features, flags, invalid)
    plot_results(features, standardized, correlation)


if __name__ == "__main__":
    main()
