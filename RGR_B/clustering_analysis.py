"""ЛР 3. Кластеризация Rice методами Gaussian Mixture и Ward.

Запуск после prepare_analysis.py: python clustering_analysis.py
Число групп выбирается по силуэту. Сорта читаются после выбора числа групп
и используются только для внешней оценки уже построенных разбиений.
"""

import json
from itertools import combinations

# Импорт также настраивает Matplotlib для сохранения графиков без GUI.
from prepare_analysis import DATA, RESULTS, RETAINED, NAMES, savefig

import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import cut_tree, dendrogram, linkage
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist
from scipy.stats import chi2
import seaborn as sns
from sklearn.cluster import AgglomerativeClustering
from sklearn.decomposition import PCA
from sklearn.metrics import (
    adjusted_rand_score,
    calinski_harabasz_score,
    davies_bouldin_score,
    normalized_mutual_info_score,
    pair_confusion_matrix,
    rand_score,
    silhouette_samples,
)
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

SEED = 42
CLUSTER_COUNTS = range(2, 9)
COVARIANCE_TYPES = ["full", "tied", "diag", "spherical"]
CLUSTER_COLORS = ["#2678ad", "#e58a32"]
STABILITY_REPEATS = 10
SUBSAMPLE_FRACTION = 0.8


def create_gmm(cluster_count, random_state=SEED, covariance_type="full"):
    """Создать GMM с одинаковыми настройками для всех экспериментов."""
    return GaussianMixture(
        n_components=cluster_count,
        covariance_type=covariance_type,
        n_init=10,
        init_params="kmeans",
        random_state=random_state,
        max_iter=1000,
        tol=1e-4,
        reg_covar=1e-6,
    )


def order_cluster_labels(cluster_labels, grain_area):
    """Пронумеровать группы от 1 по средней площади зерна, без учёта сорта."""
    component_order = sorted(
        np.unique(cluster_labels),
        key=lambda cluster: grain_area[cluster_labels == cluster].mean(),
    )
    label_mapping = {
        old_label: new_label
        for new_label, old_label in enumerate(component_order, start=1)
    }
    ordered_labels = np.array([label_mapping[label] for label in cluster_labels])
    return ordered_labels, component_order


def calculate_internal_metrics(features, cluster_labels, distances):
    """Вернуть внутренние метрики и точный силуэт каждого объекта."""
    silhouettes = silhouette_samples(distances, cluster_labels, metric="precomputed")
    metrics = {
        "Silhouette": float(silhouettes.mean()),
        "Calinski_Harabasz": float(calinski_harabasz_score(features, cluster_labels)),
        "Davies_Bouldin": float(davies_bouldin_score(features, cluster_labels)),
        "Negative_silhouette_percent": float(100 * (silhouettes < 0).mean()),
    }
    return metrics, silhouettes


def calculate_external_metrics(reference_labels, cluster_labels):
    """Сопоставить разбиение с сортами независимо от номеров кластеров."""
    # sklearn считает упорядоченные пары; деление на 2 даёт неупорядоченные.
    pair_counts = pair_confusion_matrix(reference_labels, cluster_labels).ravel() // 2
    true_negative, false_positive, false_negative, true_positive = pair_counts.tolist()
    jaccard_denominator = true_positive + false_positive + false_negative
    return {
        "Rand": float(rand_score(reference_labels, cluster_labels)),
        "ARI": float(adjusted_rand_score(reference_labels, cluster_labels)),
        "Jaccard_pairs": true_positive / jaccard_denominator,
        "NMI": float(normalized_mutual_info_score(reference_labels, cluster_labels)),
        "TP_pairs": true_positive,
        "FP_pairs": false_positive,
        "FN_pairs": false_negative,
        "TN_pairs": true_negative,
    }


def search_cluster_counts(features, distances):
    """Сравнить k = 2…8 для GMM и срезов одного полного дерева Ward."""
    ward_tree = linkage(features, method="ward", metric="euclidean")
    np.save(RESULTS / "ward_linkage.npy", ward_tree)
    search_rows = []
    candidate_labels = {}
    mixture_models = {}

    for cluster_count in CLUSTER_COUNTS:
        mixture_model = create_gmm(cluster_count).fit(features)
        if not mixture_model.converged_:
            raise RuntimeError(f"EM не сошёлся при k = {cluster_count}")
        labels_for_count = {
            "GMM": mixture_model.predict(features),
            "Ward": cut_tree(ward_tree, n_clusters=cluster_count).ravel(),
        }
        for method, labels in labels_for_count.items():
            metrics, _ = calculate_internal_metrics(features, labels, distances)
            cluster_sizes = np.bincount(labels)
            search_rows.append({
                "Method": method,
                "k": cluster_count,
                **metrics,
                "Min_cluster_size": int(cluster_sizes.min()),
                "Max_cluster_size": int(cluster_sizes.max()),
                "EM_iterations": mixture_model.n_iter_ if method == "GMM" else None,
            })
            candidate_labels[method, cluster_count] = labels
        mixture_models[cluster_count] = mixture_model
        print(f"k={cluster_count}: расчёт завершён", flush=True)

    return pd.DataFrame(search_rows), candidate_labels, mixture_models, ward_tree


def select_cluster_counts(search_results):
    """Для каждого метода выбрать k с максимальным средним силуэтом."""
    selected_counts = {}
    for method, candidates in search_results.groupby("Method"):
        best_row = candidates.loc[candidates["Silhouette"].idxmax()]
        selected_counts[method] = int(best_row["k"])
    return selected_counts


def add_external_search_scores(search_results, candidate_labels, reference_labels):
    """Добавить внешние оценки после фиксации k по внутреннему критерию."""
    for row_index, row in search_results.iterrows():
        labels = candidate_labels[row["Method"], int(row["k"])]
        scores = calculate_external_metrics(reference_labels, labels)
        for metric, value in scores.items():
            search_results.loc[row_index, metric] = value
    search_results.to_csv(RESULTS / "parameter_search.csv", index=False)


def calculate_cluster_statistics(standardized, raw_features, labels, silhouettes, distances):
    """Описать размеры, центры и расстояния кластеров в одном разбиении."""
    features = standardized.to_numpy()
    profiles = []
    centers = []
    intercluster_distances = []
    cluster_centers = {}
    total_squared_error = 0.0
    total_pair_distance = 0.0
    total_pair_count = 0

    for cluster in np.unique(labels):
        cluster_mask = labels == cluster
        cluster_points = features[cluster_mask]
        center = cluster_points.mean(axis=0)
        radii = np.linalg.norm(cluster_points - center, axis=1)
        within_distances = distances[np.ix_(cluster_mask, cluster_mask)]
        cluster_size = int(cluster_mask.sum())
        pair_count = cluster_size * (cluster_size - 1) // 2
        pair_distance_sum = within_distances.sum() / 2
        squared_error = float((radii ** 2).sum())

        cluster_centers[cluster] = center
        total_squared_error += squared_error
        total_pair_distance += pair_distance_sum
        total_pair_count += pair_count
        profiles.append({
            "Cluster": cluster,
            "Count": cluster_size,
            "Percent": float(100 * cluster_mask.mean()),
            "SSE": squared_error,
            "Mean_radius": float(radii.mean()),
            "RMS_radius": float(np.sqrt((radii ** 2).mean())),
            "Mean_pair_distance": float(pair_distance_sum / pair_count),
            "Silhouette": float(silhouettes[cluster_mask].mean()),
            "Negative_silhouette_percent": float(100 * (silhouettes[cluster_mask] < 0).mean()),
        })
        for feature in raw_features.columns:
            standardized_mean = None
            if feature in RETAINED:
                standardized_mean = float(standardized.loc[cluster_mask, feature].mean())
            centers.append({
                "Cluster": cluster,
                "Feature": feature,
                "Mean_raw": float(raw_features.loc[cluster_mask, feature].mean()),
                "Std_raw": float(raw_features.loc[cluster_mask, feature].std()),
                "Mean_z": standardized_mean,
            })

    for first_cluster, second_cluster in combinations(np.unique(labels), 2):
        between_distances = distances[np.ix_(labels == first_cluster, labels == second_cluster)]
        center_distance = np.linalg.norm(
            cluster_centers[first_cluster] - cluster_centers[second_cluster]
        )
        intercluster_distances.append({
            "Cluster_1": first_cluster,
            "Cluster_2": second_cluster,
            "Centroid_distance": float(center_distance),
            "Mean_intercluster_distance": float(between_distances.mean()),
            "Min_intercluster_distance": float(between_distances.min()),
        })

    compactness = {
        "SSE": total_squared_error,
        "RMS_radius": float(np.sqrt(total_squared_error / len(features))),
        "Mean_intracluster_distance": float(total_pair_distance / total_pair_count),
    }
    return profiles, centers, intercluster_distances, compactness


def evaluate_partitions(standardized, raw_features, reference_labels, partitions, distances):
    """Сохранить метрики, описания групп и соответствие известным сортам."""
    metric_rows = []
    profile_rows = []
    center_rows = []
    distance_rows = []
    assignments = reference_labels.to_frame()

    for method, labels in partitions.items():
        internal_metrics, silhouettes = calculate_internal_metrics(
            standardized.to_numpy(), labels, distances,
        )
        profiles, centers, between_distances, compactness = calculate_cluster_statistics(
            standardized, raw_features, labels, silhouettes, distances,
        )
        profile_rows.extend({"Method": method, **row} for row in profiles)
        center_rows.extend({"Method": method, **row} for row in centers)
        distance_rows.extend({"Method": method, **row} for row in between_distances)
        metric_rows.append({
            "Method": method,
            "k": len(np.unique(labels)),
            **internal_metrics,
            **calculate_external_metrics(reference_labels, labels),
            **compactness,
        })
        assignments[method] = labels
        assignments[f"{method}_silhouette"] = silhouettes
        contingency = pd.crosstab(
            pd.Series(labels, name="Cluster"), reference_labels.reset_index(drop=True),
        )
        contingency.to_csv(RESULTS / f"{method}_class_contingency.csv")

    metrics = pd.DataFrame(metric_rows)
    metrics.to_csv(RESULTS / "metrics.csv", index=False)
    pd.DataFrame(profile_rows).to_csv(RESULTS / "cluster_profiles.csv", index=False)
    pd.DataFrame(center_rows).to_csv(RESULTS / "cluster_centers.csv", index=False)
    pd.DataFrame(distance_rows).to_csv(RESULTS / "intercluster_distances.csv", index=False)
    return metrics, assignments


def save_assignments_with_probabilities(assignments, mixture_model, features, component_order):
    """Добавить вероятности GMM рядом с её метками и сохранить назначения."""
    probabilities = mixture_model.predict_proba(features)[:, component_order]
    column_position = assignments.columns.get_loc("GMM_silhouette") + 1
    for cluster_index in range(mixture_model.n_components):
        assignments.insert(
            column_position, f"GMM_probability_C{cluster_index + 1}",
            probabilities[:, cluster_index],
        )
        column_position += 1
    assignments.insert(column_position, "GMM_max_probability", probabilities.max(axis=1))
    assignments.to_csv(RESULTS / "assignments.csv", index_label="Row")


def save_gmm_parameters(mixture_model, raw_features, component_order):
    """Сохранить параметры компонент в стандартном и исходном масштабе."""
    means_standardized = mixture_model.means_[component_order]
    means_raw = (
        means_standardized * raw_features[RETAINED].std(ddof=0).to_numpy()
        + raw_features[RETAINED].mean().to_numpy()
    )
    parameters = {
        "n_components": mixture_model.n_components,
        "covariance_type": mixture_model.covariance_type,
        "n_init": mixture_model.n_init,
        "random_state": mixture_model.random_state,
        "max_iter": mixture_model.max_iter,
        "tol": mixture_model.tol,
        "reg_covar": mixture_model.reg_covar,
        "converged": bool(mixture_model.converged_),
        "n_iter": int(mixture_model.n_iter_),
        "features": RETAINED,
        "weights": mixture_model.weights_[component_order].tolist(),
        "means_z": means_standardized.tolist(),
        "means_raw": means_raw.tolist(),
        "covariances_z": mixture_model.covariances_[component_order].tolist(),
    }
    (RESULTS / "gmm_parameters.json").write_text(
        json.dumps(parameters, indent=2), encoding="utf-8",
    )


def analyze_feature_significance(standardized, partitions):
    """Описать вклад пяти выбранных признаков в готовые жёсткие разбиения.

    eta² = B / T показывает долю разброса признака, объясняемую различиями
    между центрами кластеров. Разбиения не переобучаются, сорта не используются.
    Это описательная оценка разделения, а не проверка статистической гипотезы.
    """
    features = standardized[RETAINED].to_numpy()
    overall_mean = features.mean(axis=0)
    total_ss = ((features - overall_mean) ** 2).sum(axis=0)
    rows = []

    for method, labels in partitions.items():
        between_ss = np.zeros(len(RETAINED))
        within_ss = np.zeros(len(RETAINED))
        for cluster in np.unique(labels):
            points = features[labels == cluster]
            center = points.mean(axis=0)
            between_ss += len(points) * (center - overall_mean) ** 2
            within_ss += ((points - center) ** 2).sum(axis=0)
        assert np.allclose(total_ss, between_ss + within_ss)
        eta_squared = np.divide(
            between_ss, total_ss, out=np.zeros_like(total_ss), where=total_ss > 0,
        )
        ranks = pd.Series(eta_squared).rank(ascending=False, method="min").astype(int)
        for index, feature in enumerate(RETAINED):
            rows.append({
                "Method": method,
                "Feature": feature,
                "Between_SS": float(between_ss[index]),
                "Within_SS": float(within_ss[index]),
                "Total_SS": float(total_ss[index]),
                "Eta_squared": float(eta_squared[index]),
                "Explained_percent": float(100 * eta_squared[index]),
                "Rank": int(ranks.iloc[index]),
            })

    significance = pd.DataFrame(rows)
    significance.to_csv(RESULTS / "feature_significance.csv", index=False)
    return significance


def analyze_stability(features, partitions, selected_counts):
    """Сравнить инициализации GMM и десять подвыборок по 80% объектов."""
    stability_rows = []
    sample_count = len(features)
    for seed in range(STABILITY_REPEATS):
        initialization_labels = create_gmm(
            selected_counts["GMM"], random_state=seed,
        ).fit_predict(features)
        stability_rows.append({
            "Experiment": "GMM_initialization",
            "Method": "GMM",
            "Seed": seed,
            "n": sample_count,
            "ARI_to_full": adjusted_rand_score(partitions["GMM"], initialization_labels),
        })
        subset_indices = np.sort(np.random.default_rng(seed).choice(
            sample_count, int(SUBSAMPLE_FRACTION * sample_count), replace=False,
        ))
        # Масштаб фиксирован по полной выборке: меняется только состав объектов.
        for method, cluster_count in selected_counts.items():
            if method == "GMM":
                model = create_gmm(cluster_count, random_state=seed)
            else:
                model = AgglomerativeClustering(
                    n_clusters=cluster_count, linkage="ward", metric="euclidean",
                )
            subset_labels = model.fit_predict(features[subset_indices])
            stability_rows.append({
                "Experiment": "Subsample_80_percent",
                "Method": method,
                "Seed": seed,
                "n": len(subset_indices),
                "ARI_to_full": adjusted_rand_score(
                    partitions[method][subset_indices], subset_labels,
                ),
            })
    pd.DataFrame(stability_rows).to_csv(RESULTS / "stability.csv", index=False)


def analyze_outlier_sensitivity(raw_features, reference_labels, partitions, selected_counts):
    """Повторить разбиение без IQR-выбросов, заново обучив StandardScaler."""
    outlier_flags = pd.read_csv(RESULTS / "outlier_flags.csv", index_col="Row")
    clean_mask = ~outlier_flags["Any"].to_numpy()
    clean_features = StandardScaler().fit_transform(raw_features.loc[clean_mask, RETAINED])
    clean_distances = cdist(clean_features, clean_features)
    sensitivity_rows = []

    for method, cluster_count in selected_counts.items():
        if method == "GMM":
            model = create_gmm(cluster_count)
        else:
            model = AgglomerativeClustering(
                n_clusters=cluster_count, linkage="ward", metric="euclidean",
            )
        clean_labels = model.fit_predict(clean_features)
        internal_metrics, _ = calculate_internal_metrics(
            clean_features, clean_labels, clean_distances,
        )
        sensitivity_rows.append({
            "Method": method,
            "n_clean": int(clean_mask.sum()),
            "ARI_to_full_on_common": adjusted_rand_score(
                partitions[method][clean_mask], clean_labels,
            ),
            **internal_metrics,
            **calculate_external_metrics(reference_labels[clean_mask], clean_labels),
        })
    pd.DataFrame(sensitivity_rows).to_csv(RESULTS / "outlier_sensitivity.csv", index=False)


def compare_methods(partitions):
    """Сопоставить номера групп и оценить согласие GMM с Ward."""
    agreement = pd.crosstab(partitions["GMM"], partitions["Ward"])
    row_indices, column_indices = linear_sum_assignment(-agreement.to_numpy())
    matched_count = int(agreement.to_numpy()[row_indices, column_indices].sum())
    assert np.trace(agreement.to_numpy()) == matched_count
    agreement.to_csv(RESULTS / "method_agreement.csv", index_label="GMM_cluster")
    return {
        "method_agreement_ARI": adjusted_rand_score(partitions["GMM"], partitions["Ward"]),
        "method_agreement_matched": matched_count,
        "method_disagreements": len(partitions["GMM"]) - matched_count,
    }


def prepare_visualization_pca(features, row_index):
    """Построить проекцию только для рисунков, не меняя вход кластеризации."""
    pca = PCA(svd_solver="full").fit(features)
    coordinates = pca.transform(features)
    pd.DataFrame(
        coordinates, index=row_index,
        columns=[f"PC{number + 1}" for number in range(features.shape[1])],
    ).to_csv(RESULTS / "pca_for_visualization.csv", index_label="Row")
    return pca, coordinates


def covariance_experiment(features, reference_labels, distances):
    """Проверить четыре типа ковариаций при фиксированных двух компонентах."""
    experiment_rows = []
    experiment_labels = []
    for covariance_type in COVARIANCE_TYPES:
        model = create_gmm(2, covariance_type=covariance_type).fit(features)
        if not model.converged_:
            raise RuntimeError(f"EM не сошёлся для covariance_type={covariance_type}")
        labels = model.predict(features)
        internal_metrics, _ = calculate_internal_metrics(features, labels, distances)
        cluster_sizes = np.bincount(labels, minlength=2)
        experiment_rows.append({
            "Covariance_type": covariance_type,
            "n_components": 2,
            **internal_metrics,
            "Min_cluster_size": int(cluster_sizes.min()),
            "Max_cluster_size": int(cluster_sizes.max()),
            "EM_iterations": int(model.n_iter_),
            "Converged": True,
        })
        experiment_labels.append(labels)

    # Внешняя оценка добавляется после обучения всех вариантов.
    for row, labels in zip(experiment_rows, experiment_labels):
        row.update(calculate_external_metrics(reference_labels, labels))
    effect = pd.DataFrame(experiment_rows)
    effect["Best_silhouette"] = effect["Silhouette"] == effect["Silhouette"].max()
    effect.to_csv(RESULTS / "gmm_covariance_effect.csv", index=False)
    plot_covariance_comparison(effect)
    return effect


def build_clustering_summary(features, selected_counts, method_comparison, pca, assignments):
    return {
        "stage": "complete",
        "features": RETAINED,
        "n": len(features),
        "selection": selected_counts,
        "criterion": "maximum exact silhouette for k=2..8; no labels used",
        **method_comparison,
        "pca_visualization_explained_first2": float(pca.explained_variance_ratio_[:2].sum()),
        "gmm_uncertain_probability_below_08": int((assignments["GMM_max_probability"] < 0.8).sum()),
        "all_gmm_searches_converged": True,
    }


def plot_cluster_count_search(search_results):
    figure, axis = plt.subplots(figsize=(11, 4.5))
    for method, candidates in search_results.groupby("Method"):
        axis.plot(candidates["k"], candidates["Silhouette"], "o-", label=method)
    axis.set_ylabel("Средний силуэт (выше — лучше)")
    axis.set_xlabel("Число групп k")
    axis.set_xticks(list(CLUSTER_COUNTS))
    axis.legend()
    figure.tight_layout()
    savefig(figure, "07_number_of_clusters.png")


def plot_ward_dendrogram(ward_tree, ward_labels):
    figure, axis = plt.subplots(figsize=(11, 5))
    cut_height = float((ward_tree[-2, 2] + ward_tree[-1, 2]) / 2)

    # Ветви дерева окрашиваются в цвет итогового кластера.
    branch_clusters = {index: int(cluster) for index, cluster in enumerate(ward_labels)}
    for merge_index, (left, right, _, _) in enumerate(ward_tree):
        left_cluster = branch_clusters[int(left)]
        right_cluster = branch_clusters[int(right)]
        parent_index = len(ward_labels) + merge_index
        if left_cluster == right_cluster:
            branch_clusters[parent_index] = left_cluster
        else:
            branch_clusters[parent_index] = 0

    def branch_color(node_index):
        cluster = branch_clusters[node_index]
        if cluster:
            return CLUSTER_COLORS[cluster - 1]
        return "#555555"

    dendrogram(
        ward_tree, truncate_mode="lastp", p=25, show_leaf_counts=True,
        link_color_func=branch_color, ax=axis,
    )
    axis.axhline(
        cut_height, color="#aa3333", linestyle="--",
        label=f"Срез на 2 группы: h = {cut_height:.2f}",
    )
    axis.set_xlabel("Укрупнённые ветви; в скобках — число объектов")
    axis.set_ylabel("Высота слияния Ward")
    axis.legend()
    figure.tight_layout()
    savefig(figure, "08_ward_dendrogram.png")


def plot_silhouette_profiles(partitions, assignments):
    figure, axes = plt.subplots(1, 2, figsize=(11, 5))
    for axis, method in zip(axes, ["GMM", "Ward"]):
        first_row = 10
        silhouettes = assignments[f"{method}_silhouette"]
        for cluster in np.unique(partitions[method]):
            cluster_mask = partitions[method] == cluster
            values = np.sort(silhouettes.loc[cluster_mask])
            last_row = first_row + len(values)
            axis.fill_betweenx(
                np.arange(first_row, last_row), 0, values,
                color=CLUSTER_COLORS[cluster - 1], alpha=0.8,
            )
            axis.text(-0.38, first_row + len(values) / 2, f"C{cluster}")
            first_row = last_row + 10
        axis.axvline(silhouettes.mean(), color="black", linestyle="--")
        axis.set_title(method)
        axis.set_xlabel("Силуэт объекта")
        axis.set_yticks([])
        axis.set_xlim(-0.4, 0.6)
    figure.tight_layout()
    savefig(figure, "09_silhouette_profiles.png")


def add_gmm_ellipses(axis, mixture_model, pca, component_order):
    """Показать 90% массы компонент в двумерной проекции PCA."""
    projection = pca.components_[:2]
    for color_index, component in enumerate(component_order):
        projected_covariance = projection @ mixture_model.covariances_[component] @ projection.T
        eigenvalues, eigenvectors = np.linalg.eigh(projected_covariance)
        major_direction = eigenvectors[:, 1]
        angle = np.degrees(np.arctan2(major_direction[1], major_direction[0]))
        center = pca.transform(mixture_model.means_[[component]])[0, :2]
        width, height = 2 * np.sqrt(eigenvalues[::-1] * chi2.ppf(0.9, 2))
        axis.add_patch(Ellipse(
            center, width, height, angle=angle, fill=False,
            color=CLUSTER_COLORS[color_index], linewidth=1.5,
        ))


def plot_pca_projection(coordinates, partitions, reference_labels, mixture_model,
                        pca, component_order, summary):
    figure, axes = plt.subplots(2, 2, figsize=(11, 8.5))

    # Верхняя строка: разбиения двух методов в общей системе координат.
    for axis, method in zip(axes[0], ["GMM", "Ward"]):
        for cluster in [1, 2]:
            cluster_mask = partitions[method] == cluster
            axis.scatter(
                coordinates[cluster_mask, 0], coordinates[cluster_mask, 1],
                s=7, alpha=0.35, color=CLUSTER_COLORS[cluster - 1], label=f"C{cluster}",
            )
        axis.set_title(method)
        axis.legend(markerscale=2)
    add_gmm_ellipses(axes[0, 0], mixture_model, pca, component_order)

    # Нижняя строка: эталонные сорта и объекты, на которых методы расходятся.
    for class_name, color in zip(["Osmancik", "Cammeo"], CLUSTER_COLORS):
        class_mask = reference_labels.to_numpy() == class_name
        axes[1, 0].scatter(
            coordinates[class_mask, 0], coordinates[class_mask, 1],
            s=7, alpha=0.35, color=color, label=class_name,
        )
    axes[1, 0].set_title("Эталонные сорта: только внешняя оценка")
    axes[1, 0].legend(markerscale=2)
    different_labels = partitions["GMM"] != partitions["Ward"]
    axes[1, 1].scatter(
        coordinates[~different_labels, 0], coordinates[~different_labels, 1],
        s=5, alpha=0.15, color="gray",
    )
    axes[1, 1].scatter(
        coordinates[different_labels, 0], coordinates[different_labels, 1],
        s=8, alpha=0.5, color="#c73939",
    )
    axes[1, 1].set_title(f"Различия между методами: {summary['method_disagreements']} объектов")
    for axis in axes.flat:
        axis.set_xlabel("PC1")
        axis.set_ylabel("PC2")
        axis.set_xlim(coordinates[:, 0].min() - 0.3, coordinates[:, 0].max() + 0.3)
        axis.set_ylim(coordinates[:, 1].min() - 0.3, coordinates[:, 1].max() + 0.3)
    explained_percent = 100 * summary["pca_visualization_explained_first2"]
    figure.suptitle(
        f"PCA пяти признаков: первые две компоненты — {explained_percent:.2f}% дисперсии",
        fontsize=12,
    )
    figure.tight_layout(rect=(0, 0, 1, 0.96))
    savefig(figure, "10_pca_clusters.png")


def plot_feature_space(features, partitions):
    feature_pairs = [
        ("Area", "Major_Axis_Length"),
        ("Area", "Eccentricity"),
        ("Minor_Axis_Length", "Extent"),
    ]
    figure, axes = plt.subplots(2, 3, figsize=(13, 8))
    for row, method in enumerate(["GMM", "Ward"]):
        for axis, (x_feature, y_feature) in zip(axes[row], feature_pairs):
            x_index = RETAINED.index(x_feature)
            y_index = RETAINED.index(y_feature)
            for cluster in [1, 2]:
                cluster_mask = partitions[method] == cluster
                axis.scatter(
                    features[cluster_mask, x_index], features[cluster_mask, y_index],
                    s=6, alpha=0.35, color=CLUSTER_COLORS[cluster - 1], label=f"C{cluster}",
                )
            axis.set_xlabel(NAMES[x_feature] + " (z)")
            axis.set_ylabel(NAMES[y_feature] + " (z)")
            axis.set_title(method)
            axis.legend(markerscale=2)
    figure.tight_layout()
    savefig(figure, "11_feature_space_clusters.png")


def plot_covariance_comparison(effect):
    sns.set_theme(style="whitegrid", font="DejaVu Sans")
    figure, axes = plt.subplots(1, 3, figsize=(13, 4))
    plot_metrics = [
        ("Silhouette", "Средний силуэт"),
        ("Calinski_Harabasz", "Calinski–Harabasz"),
        ("ARI", "ARI с сортом"),
    ]
    colors = [CLUSTER_COLORS[0], "#79a7c7", CLUSTER_COLORS[1], "#55a788"]
    for axis, (metric, title) in zip(axes, plot_metrics):
        axis.bar(effect["Covariance_type"], effect[metric], color=colors)
        axis.set_title(title, fontsize=11)
        axis.set_xlabel("Тип ковариации; n_components = 2")
        axis.tick_params(axis="x", labelsize=9)
    figure.tight_layout()
    savefig(figure, "12_gmm_parameter_effect.png")


def main():
    # 1. Числовые признаки и общая матрица евклидовых расстояний.
    standardized = pd.read_csv(DATA / "features_standardized_reduced.csv", index_col="Row")
    raw_features = pd.read_csv(DATA / "features_raw.csv", index_col="Row")
    assert list(standardized.columns) == RETAINED
    assert standardized.index.equals(raw_features.index)
    features = standardized.to_numpy()
    distances = cdist(features, features)
    np.fill_diagonal(distances, 0)

    # 2. Выбор числа групп без меток сортов.
    search_results, candidate_labels, mixture_models, ward_tree = search_cluster_counts(
        features, distances,
    )
    selected_counts = select_cluster_counts(search_results)
    ward_check = AgglomerativeClustering(
        n_clusters=selected_counts["Ward"], linkage="ward", metric="euclidean",
    ).fit_predict(features)
    assert adjusted_rand_score(ward_check, candidate_labels["Ward", selected_counts["Ward"]]) == 1

    # 3. Внешняя оценка и единая нумерация выбранных кластеров.
    reference_labels = pd.read_csv(DATA / "reference_labels.csv", index_col="Row")["Class"]
    assert reference_labels.index.equals(standardized.index)
    add_external_search_scores(search_results, candidate_labels, reference_labels)
    partitions = {}
    gmm_component_order = None
    for method, cluster_count in selected_counts.items():
        partitions[method], component_order = order_cluster_labels(
            candidate_labels[method, cluster_count], raw_features["Area"].to_numpy(),
        )
        if method == "GMM":
            gmm_component_order = component_order
    metrics, assignments = evaluate_partitions(
        standardized, raw_features, reference_labels, partitions, distances,
    )
    mixture_model = mixture_models[selected_counts["GMM"]]
    save_assignments_with_probabilities(assignments, mixture_model, features, gmm_component_order)
    save_gmm_parameters(mixture_model, raw_features, gmm_component_order)
    analyze_feature_significance(standardized, partitions)

    # 4. Устойчивость, влияние выбросов и согласие методов.
    analyze_stability(features, partitions, selected_counts)
    analyze_outlier_sensitivity(raw_features, reference_labels, partitions, selected_counts)
    method_comparison = compare_methods(partitions)
    pca, coordinates = prepare_visualization_pca(features, standardized.index)
    summary = build_clustering_summary(
        features, selected_counts, method_comparison, pca, assignments,
    )
    summary_text = json.dumps(summary, ensure_ascii=False, indent=2)
    (RESULTS / "clustering_summary.json").write_text(summary_text, encoding="utf-8")

    # 5. Рисунки основного сравнения и отдельный эксперимент с ковариациями.
    sns.set_theme(style="whitegrid", font="DejaVu Sans")
    plot_cluster_count_search(search_results)
    plot_ward_dendrogram(ward_tree, partitions["Ward"])
    plot_silhouette_profiles(partitions, assignments)
    plot_pca_projection(
        coordinates, partitions, reference_labels, mixture_model, pca, gmm_component_order, summary,
    )
    plot_feature_space(features, partitions)
    covariance_experiment(features, reference_labels, distances)
    print(metrics.round(5).to_string(index=False), flush=True)
    print(summary_text, flush=True)


if __name__ == "__main__":
    with threadpool_limits(limits=2):
        main()
