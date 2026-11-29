"""ЛР 4. PCA по корреляционной матрице, Varimax, KMO и Бартлетт.

Запуск после prepare_analysis.py: python lab4/factor_analysis.py
Число компонент фиксируется по спектру до расчёта итогового вращения.
Метки Class в этом модуле не читаются.
"""

import importlib.metadata
import json
from itertools import combinations

from prepare_analysis import DATA, RESULTS, FEATURES, NAMES, SHORT, savefig

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import chi2
import seaborn as sns
from sklearn.decomposition import PCA
from threadpoolctl import threadpool_limits

SELECTED_COMPONENTS = 3
VARIMAX_STARTS = 10
VARIMAX_MAX_ITER = 1000
VARIMAX_TOL = 1e-10
SEED = 42


def adequacy_statistics(features):
    """KMO и MSA по частным корреляциям; критерий сферичности Бартлетта."""
    n, p = features.shape
    correlation = np.corrcoef(features, rowvar=False)
    eigenvalues = np.linalg.eigvalsh(correlation)
    if eigenvalues.min() <= 0:
        raise ValueError("Для обычного KMO требуется невырожденная корреляционная матрица")
    precision = np.linalg.solve(correlation, np.eye(p))
    partial = -precision / np.sqrt(np.outer(precision.diagonal(), precision.diagonal()))
    np.fill_diagonal(partial, 0)
    squares = correlation ** 2
    np.fill_diagonal(squares, 0)
    partial_squares = partial ** 2
    msa = squares.sum(axis=0) / (squares.sum(axis=0) + partial_squares.sum(axis=0))
    kmo = squares.sum() / (squares.sum() + partial_squares.sum())
    sign, log_determinant = np.linalg.slogdet(correlation)
    assert sign == 1
    statistic = -(n - 1 - (2 * p + 5) / 6) * log_determinant
    degrees = p * (p - 1) // 2
    p_value = float(chi2.sf(statistic, degrees))
    # Нулевое машинное значение не означает, что истинная вероятность равна 0.
    p_text = "< 1e-300" if statistic > chi2.isf(1e-300, degrees) else f"{p_value:.6g}"
    summary = {
        "n": n, "p": p, "KMO": float(kmo),
        "minimum_MSA": float(msa.min()),
        "det_R": float(np.exp(log_determinant)), "log_det_R": float(log_determinant),
        "condition_number_R": float(eigenvalues.max() / eigenvalues.min()),
        "minimum_eigenvalue_R": float(eigenvalues.min()),
        "bartlett_chi2": float(statistic), "bartlett_df": degrees,
        "bartlett_p_float": p_value, "bartlett_p_text": p_text,
        "bartlett_alpha": 0.05, "bartlett_critical_005": float(chi2.isf(0.05, degrees)),
        "bartlett_reject_identity": bool(statistic > chi2.isf(0.05, degrees)),
    }
    return summary, msa, partial


def principal_components(standardized):
    """Нагрузки V√Λ соответствуют корреляциям признаков с единичными ПК."""
    features = standardized.to_numpy()
    correlation = features.T @ features / (len(features) - 1)
    eigenvalues, eigenvectors = np.linalg.eigh(correlation)
    order = np.argsort(eigenvalues)[::-1]
    eigenvalues, eigenvectors = eigenvalues[order], eigenvectors[:, order]
    # Зафиксировать произвольные знаки собственных векторов для воспроизводимости.
    for column in range(len(eigenvalues)):
        anchor = np.argmax(abs(eigenvectors[:, column]))
        if eigenvectors[anchor, column] < 0:
            eigenvectors[:, column] *= -1
    columns = [f"PC{i+1}" for i in range(len(eigenvalues))]
    pd.DataFrame(eigenvectors, index=FEATURES, columns=columns).to_csv(
        RESULTS / "pca_coefficients.csv", index_label="Feature",
    )
    pd.DataFrame(features @ eigenvectors, index=standardized.index, columns=columns).to_csv(
        RESULTS / "component_scores.csv", index_label="Row",
    )
    eigen_table = pd.DataFrame({
        "Component": np.arange(1, len(eigenvalues) + 1), "Eigenvalue": eigenvalues,
        "Explained_percent": 100 * eigenvalues / len(eigenvalues),
        "Cumulative_percent": 100 * eigenvalues.cumsum() / len(eigenvalues),
        "Kaiser_gt_1": eigenvalues > 1,
    })
    eigen_table.to_csv(RESULTS / "eigenvalues.csv", index=False)
    assert np.allclose(eigenvalues.sum(), len(FEATURES))
    check = PCA(svd_solver="full").fit(features)
    assert np.allclose(check.explained_variance_, eigenvalues)
    return correlation, eigenvalues, eigenvectors, eigen_table


def varimax_objective(normalized_loadings):
    squared = normalized_loadings ** 2
    return float((np.mean(squared ** 2, axis=0) - np.mean(squared, axis=0) ** 2).sum())


def varimax(loadings):
    """Ортогональный Varimax с нормировкой Кайзера и десятью стартами.

    Нормировка строк применяется только при поиске поворота. Итоговые
    нагрузки возвращаются в исходном масштабе: A_rot = A @ T.
    """
    p, m = loadings.shape
    row_norms = np.linalg.norm(loadings, axis=1)
    if np.any(row_norms == 0):
        raise ValueError("Нельзя нормировать строку с нулевой общностью")
    normalized = loadings / row_norms[:, None]
    rng = np.random.default_rng(SEED)
    best = None
    attempts = []
    for start in range(VARIMAX_STARTS):
        rotation = np.eye(m) if start == 0 else np.linalg.qr(rng.normal(size=(m, m)))[0]
        previous = varimax_objective(normalized @ rotation)
        converged = False
        for iteration in range(1, VARIMAX_MAX_ITER + 1):
            current = normalized @ rotation
            target = normalized.T @ (
                current ** 3 - current @ np.diag((current ** 2).sum(axis=0)) / p
            )
            left, _, right = np.linalg.svd(target)
            rotation = left @ right
            objective = varimax_objective(normalized @ rotation)
            if abs(objective - previous) <= VARIMAX_TOL * max(1.0, abs(previous)):
                converged = True
                break
            previous = objective
        attempts.append({"Start": start, "Iterations": iteration,
                         "Converged": converged, "Objective": objective})
        if converged and (best is None or objective > best[0]):
            best = objective, rotation.copy(), iteration, start
    if best is None:
        raise RuntimeError("Varimax не сошёлся ни в одном старте")
    objective, rotation, iteration, best_start = best
    rotated = loadings @ rotation
    order = np.argsort((rotated ** 2).sum(axis=0))[::-1]
    rotation, rotated = rotation[:, order], rotated[:, order]
    for column in range(m):
        anchor = np.argmax(abs(rotated[:, column]))
        if rotated[anchor, column] < 0:
            rotation[:, column] *= -1
            rotated[:, column] *= -1
    assert np.allclose(rotation.T @ rotation, np.eye(m), atol=1e-12)
    assert np.allclose(loadings @ loadings.T, rotated @ rotated.T, atol=1e-12)
    assert objective >= varimax_objective(normalized) - 1e-10
    pd.DataFrame(attempts).to_csv(RESULTS / "varimax_starts.csv", index=False)
    return rotated, rotation, {
        "method": "Varimax", "kaiser_normalization": True,
        "n_starts": VARIMAX_STARTS, "seed": SEED, "max_iter": VARIMAX_MAX_ITER,
        "tolerance": VARIMAX_TOL, "best_start": best_start, "iterations": iteration,
        "objective_before": varimax_objective(normalized), "objective_after": objective,
        "all_starts_converged": all(row["Converged"] for row in attempts),
    }


def evaluate_component_counts(correlation, eigenvalues, eigenvectors):
    """Ошибка воспроизведения связей оценивается по p(p−1)/2 разным парам."""
    p = len(eigenvalues)
    upper = np.triu_indices(p, k=1)
    rows = []
    communalities = {}
    for count in range(1, p + 1):
        loadings = eigenvectors[:, :count] * np.sqrt(eigenvalues[:count])
        h2 = (loadings ** 2).sum(axis=1)
        reproduced = loadings @ loadings.T
        # При сравнении корреляционных матриц оставить единичную диагональ.
        np.fill_diagonal(reproduced, 1)
        residual = correlation - reproduced
        unique_residuals = residual[upper]
        rows.append({
            "Components": count, "Explained_percent": 100 * eigenvalues[:count].sum() / p,
            "Minimum_communality": float(h2.min()), "Extent_communality": float(h2[-1]),
            "RMSR_offdiagonal": float(np.sqrt(np.mean(unique_residuals ** 2))),
            "Max_abs_residual": float(abs(unique_residuals).max()),
            "Residual_pairs_abs_gt_005": int((abs(unique_residuals) > 0.05).sum()),
            "Residual_pairs_total": len(unique_residuals),
            "Residual_pairs_abs_gt_005_percent": float(100 * (abs(unique_residuals) > 0.05).mean()),
        })
        communalities[f"h2_{count}PC"] = h2
        if count in [2, SELECTED_COMPONENTS]:
            for name, matrix in [("reproduced", reproduced), ("residual", residual)]:
                pd.DataFrame(matrix, index=FEATURES, columns=FEATURES).to_csv(
                    RESULTS / f"{name}_correlations_{count}PC.csv", index_label="Feature",
                )
    quality = pd.DataFrame(rows)
    quality.to_csv(RESULTS / "component_count_comparison.csv", index=False)
    pd.DataFrame(communalities, index=FEATURES).to_csv(
        RESULTS / "communalities_by_count.csv", index_label="Feature",
    )
    return quality


def plot_spectrum(eigen_table):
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


def plot_quality(quality, communalities):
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


def main():
    RESULTS.mkdir(exist_ok=True)
    standardized = pd.read_csv(DATA / "features_standardized.csv", index_col="Row")
    assert list(standardized.columns) == FEATURES
    assert np.allclose(standardized.cov().to_numpy().diagonal(), 1)
    correlation, eigenvalues, eigenvectors, eigen_table = principal_components(standardized)

    # Решение о трёх компонентах принято по осыпи и представлению всех признаков.
    # Строгий критерий Кайзера даёт две; результаты обоих решений сохраняются.
    count = SELECTED_COMPONENTS
    before = eigenvectors[:, :count] * np.sqrt(eigenvalues[:count])
    after, rotation, rotation_summary = varimax(before)
    scores_before = standardized.to_numpy() @ eigenvectors[:, :count] / np.sqrt(eigenvalues[:count])
    scores_after = scores_before @ rotation
    pc_columns, factor_columns = [f"PC{i+1}" for i in range(count)], [f"F{i+1}" for i in range(count)]
    for name, matrix, index, columns, label in [
        ("loadings_unrotated.csv", before, FEATURES, pc_columns, "Feature"),
        ("loadings_varimax.csv", after, FEATURES, factor_columns, "Feature"),
        ("rotation_matrix.csv", rotation, pc_columns, factor_columns, "Component"),
        ("factor_scores_unrotated.csv", scores_before, standardized.index, pc_columns, "Row"),
        ("factor_scores_varimax.csv", scores_after, standardized.index, factor_columns, "Row"),
    ]:
        pd.DataFrame(matrix, index=index, columns=columns).to_csv(RESULTS / name, index_label=label)
    h2_before, h2_after = (before ** 2).sum(axis=1), (after ** 2).sum(axis=1)
    pd.DataFrame({
        "Initial_PCA": np.ones(len(FEATURES)), "Extracted_h2": h2_before,
        "Rotated_h2": h2_after, "Unrepresented_variance": 1 - h2_after,
    }, index=FEATURES).to_csv(RESULTS / "communalities.csv", index_label="Feature")
    variance_rows = []
    for stage, matrix in [("PCA", before), ("Varimax", after)]:
        strengths = (matrix ** 2).sum(axis=0)
        for i, strength in enumerate(strengths, 1):
            variance_rows.append({"Stage": stage, "Factor": i, "Sum_squared_loadings": strength,
                                  "Percent_total_variance": 100 * strength / len(FEATURES)})
    pd.DataFrame(variance_rows).to_csv(RESULTS / "factor_variance.csv", index=False)
    quality = evaluate_component_counts(correlation, eigenvalues, eigenvectors)
    adequacy, msa, partial = adequacy_statistics(standardized.to_numpy())
    pd.DataFrame({"MSA": msa, "Below_05": msa < 0.5}, index=FEATURES).to_csv(
        RESULTS / "kmo_msa.csv", index_label="Feature",
    )
    pd.DataFrame(partial, index=FEATURES, columns=FEATURES).to_csv(
        RESULTS / "partial_correlations.csv", index_label="Feature",
    )
    (RESULTS / "adequacy.json").write_text(json.dumps(adequacy, indent=2), encoding="utf-8")

    sensitivity = []
    for name, subset in [("All_7_features", standardized),
                         ("Without_Extent", standardized.drop(columns="Extent"))]:
        subset_adequacy, subset_msa, _ = adequacy_statistics(subset.to_numpy())
        subset_eigenvalues = np.linalg.eigvalsh(subset.corr())[::-1]
        sensitivity.append({"Variant": name, "p": subset.shape[1],
                            "KMO": subset_adequacy["KMO"], "Minimum_MSA": float(subset_msa.min()),
                            "Kaiser_components": int((subset_eigenvalues > 1).sum()),
                            "Two_component_percent": float(100 * subset_eigenvalues[:2].sum() / subset.shape[1])})
    pd.DataFrame(sensitivity).to_csv(RESULTS / "extent_sensitivity.csv", index=False)

    # Проверки масштаба оценок и инвариантов ортогонального вращения.
    feature_factor_corr = np.corrcoef(np.column_stack((standardized.to_numpy(), scores_after)), rowvar=False)
    assert np.allclose(feature_factor_corr[:len(FEATURES), len(FEATURES):], after)
    assert np.allclose(np.cov(scores_after, rowvar=False), np.eye(count), atol=1e-12)
    assert np.allclose(h2_before, h2_after, atol=1e-12)
    assert np.allclose(scores_before @ before.T, scores_after @ after.T, atol=1e-12)
    residual = standardized.to_numpy() - scores_after @ after.T
    reconstruction_mse = float(np.mean(residual ** 2))
    expected_mse = (len(standardized) - 1) / len(standardized) * eigenvalues[count:].sum() / len(FEATURES)
    assert np.isclose(reconstruction_mse, expected_mse)
    summary = {
        "method": "PCA of correlation matrix", "n": len(standardized), "p": len(FEATURES),
        "features": FEATURES, "standardization_ddof": 1,
        "kaiser_components": int((eigenvalues > 1).sum()), "scree_components": count,
        "selected_components": count,
        "selection_reason": "scree elbow after PC3; two components poorly represent Extent",
        "selected_explained_percent": float(100 * eigenvalues[:count].sum() / len(FEATURES)),
        "variance_after_rotation_percent": float(100 * (after ** 2).sum() / len(FEATURES)),
        "rotation": rotation_summary, "KMO": adequacy["KMO"],
        "reconstruction_MSE": reconstruction_mse,
        "rotation_orthogonality_max_error": float(abs(rotation.T @ rotation - np.eye(count)).max()),
        "communality_preservation_max_error": float(abs(h2_before - h2_after).max()),
        "labels_used": False,
        "versions": {name: importlib.metadata.version(name) for name in
                     ["numpy", "pandas", "scipy", "scikit-learn", "matplotlib", "python-docx"]},
    }
    (RESULTS / "factor_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8",
    )
    sns.set_theme(style="whitegrid", font="DejaVu Sans", font_scale=0.95)
    plot_spectrum(eigen_table)
    plot_loadings(before, after)
    plot_loading_scatter(before, after)
    plot_scores(scores_before, scores_after)
    plot_quality(quality, pd.read_csv(RESULTS / "communalities_by_count.csv"))
    print(eigen_table.round(6).to_string(index=False), flush=True)
    print(pd.DataFrame(after, index=FEATURES, columns=factor_columns).round(4).to_string(), flush=True)
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    with threadpool_limits(limits=2):
        main()
