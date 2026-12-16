"""Rice и сохранённые результаты ЛР2, ЛР4 и РГР для визуализации в Dash."""

from functools import lru_cache
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.io import arff
from scipy.stats import f_oneway, linregress, t
from sklearn.metrics import (
    accuracy_score, adjusted_rand_score, balanced_accuracy_score,
    confusion_matrix, f1_score, roc_auc_score, roc_curve,
)

BASE = Path(__file__).resolve().parent
ROOT = BASE.parent
SOURCE = BASE.parent / "RGR_B/data/Rice_Cammeo_Osmancik.arff"
SOURCE_URL = "https://archive.ics.uci.edu/dataset/545/rice+cammeo+and+osmancik"
FEATURES = ["Area", "Perimeter", "Major_Axis_Length", "Minor_Axis_Length",
            "Eccentricity", "Convex_Area", "Extent"]
NAMES = dict(zip(FEATURES, ["Площадь", "Периметр", "Большая ось", "Малая ось",
                            "Эксцентриситет", "Площадь оболочки", "Заполненность"]))
UNITS = dict(zip(FEATURES, ["пикс.²", "пикс.", "пикс.", "пикс.", "", "пикс.²", ""]))
CLASSES = ["Cammeo", "Osmancik"]
CLASSIFIERS = ["SVM", "Дерево"]
COLORS = {"Cammeo": "#246b55", "Osmancik": "#db8e48", "Кластер 1": "#537bb8", "Кластер 2": "#b36e94"}


def label(feature):
    return NAMES[feature] + (f", {UNITS[feature]}" if UNITS[feature] else "")


@lru_cache(maxsize=1)
def load_data():
    """ARFF читается напрямую; входной файл никогда не перезаписывается."""
    if not SOURCE.exists():
        raise FileNotFoundError(f"Не найден исходный датасет: {SOURCE}")
    records, _ = arff.loadarff(SOURCE)
    frame = pd.DataFrame(records)
    frame["Class"] = frame["Class"].str.decode("utf-8")
    if list(frame.columns) != FEATURES + ["Class"]:
        raise ValueError("Состав признаков Rice не соответствует ожидаемому.")
    if frame.isna().any().any() or not np.isfinite(frame[FEATURES]).all().all():
        raise ValueError("В исходных данных обнаружены пропуски или бесконечности.")
    if set(frame["Class"]) != set(CLASSES):
        raise ValueError("Ожидались сорта Cammeo и Osmancik.")
    frame["Row"] = np.arange(1, len(frame) + 1)
    q1, q3 = frame[FEATURES].quantile(.25), frame[FEATURES].quantile(.75)
    iqr = q3 - q1
    frame["Outlier"] = ((frame[FEATURES] < q1 - 1.5 * iqr) |
                        (frame[FEATURES] > q3 + 1.5 * iqr)).any(axis=1)
    return frame


def filter_data(classes, area_range, exclude_outliers=False):
    frame = load_data()
    mask = frame["Class"].isin(classes or []) & frame["Area"].between(*area_range)
    if exclude_outliers:
        mask &= ~frame["Outlier"]
    return frame.loc[mask].copy()


@lru_cache(maxsize=1)
def projection():
    """Читать PCA из ЛР4, разбиения GMM/Ward и их проекцию из РГР."""
    frame = load_data()
    scores = pd.read_csv(ROOT / "lab4/results/component_scores.csv").set_index("Row").loc[frame.index]
    spectrum = pd.read_csv(ROOT / "lab4/results/eigenvalues.csv")
    loadings = pd.read_csv(ROOT / "lab4/results/loadings_unrotated.csv").set_index("Feature").loc[FEATURES]
    clusters = pd.read_csv(ROOT / "RGR_B/results/assignments.csv").set_index("Row").loc[frame.index]
    cluster_scores = pd.read_csv(ROOT / "RGR_B/results/pca_for_visualization.csv").set_index("Row").loc[frame.index]
    metrics = pd.read_csv(ROOT / "RGR_B/results/metrics.csv").set_index("Method")
    if not np.array_equal(clusters["Class"], frame["Class"]):
        raise ValueError("Порядок объектов РГР отличается от исходного Rice.")
    if not np.isfinite(scores.to_numpy()).all() or not np.isfinite(loadings.to_numpy()).all():
        raise ValueError("Координаты PCA или нагрузки содержат некорректные значения.")
    points = frame[["Row", "Class", "Outlier"]].copy()
    points[["PC1", "PC2", "PC3"]] = scores[["PC1", "PC2", "PC3"]]
    for method in ["GMM", "Ward"]:
        points[method] = clusters[method].map(lambda value: f"Кластер {value}")
        points[method + "_silhouette"] = clusters[method + "_silhouette"]
        actual = [clusters[method + "_silhouette"].mean(), adjusted_rand_score(frame.Class, clusters[method])]
        expected = metrics.loc[method, ["Silhouette", "ARI"]].to_numpy(dtype=float)
        if not np.allclose(actual, expected, atol=1e-10):
            raise ValueError(f"Метрики {method} не соответствуют сохранённым назначениям РГР.")
    cluster_points = points.copy()
    cluster_points[["PC1", "PC2", "PC3"]] = cluster_scores[["PC1", "PC2", "PC3"]]
    # У РГР файл pca_variance.csv относится к диагностике 7 признаков;
    # сохранённые координаты кластерной проекции содержат все 5 компонент.
    cluster_variance = cluster_scores.var(ddof=1)
    cluster_variance = (cluster_variance / cluster_variance.sum()).to_numpy()
    return {"points": points, "cluster_points": cluster_points,
            "variance": spectrum["Explained_percent"].to_numpy() / 100,
            "cluster_variance": cluster_variance,
            "loadings": loadings.to_numpy(), "metrics": metrics,
            "gmm_parameters": json.loads((ROOT / "RGR_B/results/gmm_parameters.json").read_text())}


@lru_cache(maxsize=3)
def classification(name="SVM"):
    """Читать предсказания ЛР2; повторно вычислить метрики для их сверки."""
    if name not in CLASSIFIERS:
        raise ValueError(f"Неизвестный классификатор: {name}")
    frame = load_data()
    saved = pd.read_csv(ROOT / "lab2/results/test_predictions.csv")
    split = pd.read_csv(ROOT / "lab2/results/split_assignment.csv").set_index("Row").loc[frame.index]
    if saved.Row.duplicated().any() or set(saved.Row) != set(split.index[split.Subset == "test"]):
        raise ValueError("Строки тестовой выборки ЛР2 не соответствуют сохранённому разбиению.")
    binary = saved["True_class"].to_numpy()
    expected_labels = frame.loc[saved.Row, "Class"].map({"Osmancik": 0, "Cammeo": 1})
    if not np.array_equal(binary, expected_labels):
        raise ValueError("Метки тестовой выборки ЛР2 не соответствуют Rice.")
    predicted = saved[name + "_prediction"].to_numpy()
    scores = saved[name + "_score"].to_numpy()
    metrics = {"accuracy": float(accuracy_score(binary, predicted)),
               "balanced_accuracy": float(balanced_accuracy_score(binary, predicted)),
               "f1": float(f1_score(binary, predicted, average="macro")),
               "auc": float(roc_auc_score(binary, scores))}
    reference = pd.read_csv(ROOT / "lab2/results/metrics.csv").set_index(["Model", "Subset"])
    if not np.allclose([metrics["accuracy"], metrics["f1"], metrics["auc"]],
                       reference.loc[(name, "test"), ["Accuracy", "F1_macro", "AUC"]].to_numpy(dtype=float)):
        raise ValueError(f"Предсказания {name} расходятся с метриками ЛР2.")
    fpr, tpr, _ = roc_curve(binary, scores)
    truth_names = np.where(binary == 1, "Cammeo", "Osmancik")
    prediction_names = np.where(predicted == 1, "Cammeo", "Osmancik")
    return {"name": name, "train_n": int((split.Subset == "train").sum()), "test_n": len(saved), **metrics,
            "confusion": confusion_matrix(truth_names, prediction_names, labels=CLASSES),
            "fpr": fpr, "tpr": tpr,
            "predictions": pd.DataFrame({"Row": saved.Row + 1, "Actual": truth_names,
                                         "Predicted": prediction_names, "Score_Cammeo": scores})}


def number(value, digits=2):
    return f"{value:,.{digits}f}".replace(",", " ").replace(".", ",")


def distribution_notes(frame, feature):
    """Выводы по тому же срезу, который показан на гистограмме и boxplot."""
    if frame.empty:
        return ["В выбранном срезе нет наблюдений."]
    groups = {c: frame.loc[frame.Class == c, feature] for c in CLASSES}
    present = {c: v for c, v in groups.items() if not v.empty}
    digits = 4 if feature in ["Eccentricity", "Extent"] else 1
    notes = [f"{name}: среднее {number(values.mean(), digits)}, медиана {number(values.median(), digits)}, "
             f"наблюдений {len(values)}." for name, values in present.items()]
    if len(present) == 2:
        cammeo, osmancik = groups["Cammeo"], groups["Osmancik"]
        lower = max(cammeo.min(), osmancik.min())
        upper = min(cammeo.max(), osmancik.max())
        if lower <= upper:
            notes.append(f"Диапазоны пересекаются от {number(lower, digits)} до {number(upper, digits)}. "
                         "По одному этому признаку нельзя безошибочно определить сорт.")
        else:
            notes.append("В выбранном срезе диапазоны сортов не пересекаются.")
        if feature == "Area":
            delta = (cammeo.mean() / osmancik.mean() - 1) * 100
            if abs(delta) > .01:
                notes.append(f"Средняя площадь Cammeo {'больше' if delta > 0 else 'меньше'} "
                             f"на {number(abs(delta))}%. Средний уровень его распределения "
                             f"смещён {'вправо' if delta > 0 else 'влево'}.")
            else:
                notes.append("Средние площади двух сортов в этом срезе практически совпадают.")
        elif feature == "Extent":
            spread = np.sqrt((cammeo.var() + osmancik.var()) / 2)
            if np.isfinite(spread) and abs(cammeo.mean() - osmancik.mean()) < spread:
                notes.append("Разница средних мала по сравнению с разбросом внутри сортов. "
                             "Заполненность слабо разделяет два сорта в этом срезе.")
    return notes


def relationship_notes(frame, x, y, method="pearson"):
    if len(frame) < 3 or frame[x].nunique() < 2 or frame[y].nunique() < 2:
        return ["В этом срезе недостаточно разных значений для оценки связи."]
    corr = frame[x].corr(frame[y], method=method)
    fit = linregress(frame[x], frame[y])
    notes = [f"Связь «{NAMES[x]} — {NAMES[y]}»: коэффициент {'Пирсона' if method == 'pearson' else 'Спирмена'} "
             f"{number(corr, 3)}. Линейная модель описывает {number(fit.rvalue ** 2 * 100, 1)}% "
             "разброса выбранного отклика в этом срезе."]
    if frame.Class.nunique() == 2:
        values = []
        for name, group in frame.groupby("Class", sort=False):
            if len(group) > 2 and group[x].nunique() > 1 and group[y].nunique() > 1:
                values.append(f"{name}: {number(group[x].corr(group[y], method=method), 3)}")
        if values:
            notes.append("Внутри сортов коэффициенты составляют " + "; ".join(values) +
                         ". Часть общей связи может быть связана с различиями между сортами.")
    return notes


def classifier_notes(name="SVM"):
    model = classification(name)
    cm = model["confusion"]
    errors = int(cm[0, 1] + cm[1, 0])
    return [f"Модель {name} правильно определила сорт у {int(np.trace(cm))} из {model['test_n']} зёрен. "
            f"Ошибок {errors} ({number(errors / model['test_n'] * 100)}%).",
            f"За Osmancik ошибочно приняты {cm[0, 1]} зёрен Cammeo; "
            f"за Cammeo — {cm[1, 0]} зёрен Osmancik.",
            "ROC-кривые двух моделей проходят близко друг к другу и выше диагонали. "
            "Различия AUC невелики; полного разделения сортов нет."]


def association_rules(frame=None, min_support=.1, min_confidence=.45):
    """Найти парные правила среди всех 7 × 6 направленных пар признаков."""
    frame = load_data() if frame is None else frame
    columns = ["ID", "Antecedent", "Consequent", "Rule", "Support", "Confidence", "Lift"]
    if frame.empty:
        return pd.DataFrame(columns=columns)
    high = frame[FEATURES] > load_data()[FEATURES].median()
    rules = []
    for left, right in [(a, b) for a in FEATURES for b in FEATURES if a != b]:
        if high[left].mean() == 0 or high[right].mean() == 0:
            continue
        support = float((high[left] & high[right]).mean())
        confidence = support / high[left].mean()
        if support < min_support or confidence < min_confidence:
            continue
        rules.append({"Antecedent": left, "Consequent": right,
                      "Rule": f"{NAMES[left]} выше медианы → {NAMES[right]} выше медианы",
                      "Support": support, "Confidence": confidence,
                      "Lift": confidence / high[right].mean()})
    if not rules:
        return pd.DataFrame(columns=columns)
    result = pd.DataFrame(rules).sort_values(["Lift", "Support", "Rule"], ascending=[False, False, True]).reset_index(drop=True)
    result.insert(0, "ID", np.arange(1, len(result) + 1))
    return result[columns]


def regression_results(frame, x, y):
    if len(frame) < 3 or frame[x].nunique() < 2 or frame[y].nunique() < 2:
        return None
    fit = linregress(frame[x], frame[y])
    fitted = fit.intercept + fit.slope * frame[x]
    residuals = frame[y] - fitted
    return {"slope": float(fit.slope), "intercept": float(fit.intercept), "r2": float(fit.rvalue ** 2),
            "fitted": fitted, "residuals": residuals,
            "rmse": float(np.sqrt(np.mean(residuals ** 2))), "mae": float(np.mean(np.abs(residuals)))}


def anova_results(frame, feature):
    """Сравнить средние двух сортов: ANOVA Уэлча и интервалы средних."""
    groups = [frame.loc[frame.Class == name, feature] for name in CLASSES]
    if any(len(group) < 2 or group.var(ddof=1) <= 0 for group in groups):
        return None
    result = f_oneway(*groups, equal_var=False)
    grand_mean = frame[feature].mean()
    between = sum(len(group) * (group.mean() - grand_mean) ** 2 for group in groups)
    total = ((frame[feature] - grand_mean) ** 2).sum()
    rows = [{"Class": name, "N": len(group), "Mean": float(group.mean()),
             "SD": float(group.std(ddof=1)),
             "CI": float(t.ppf(.975, len(group) - 1) * group.std(ddof=1) / np.sqrt(len(group)))}
            for name, group in zip(CLASSES, groups)]
    return {"F": float(result.statistic), "p": float(result.pvalue),
            "eta2": float(between / total) if total > 0 else 0., "groups": pd.DataFrame(rows)}


def p_value(value):
    return "< 0,001" if value < .001 else number(value, 4)




