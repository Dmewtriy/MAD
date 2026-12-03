import importlib.metadata
import hashlib
import json
import warnings

import numpy as np
import pandas as pd
from scipy.stats import chi2
from sklearn.decomposition import PCA
from factor_analyzer import calculate_kmo
from factor_analyzer.utils import partial_correlations

from config import RESULTS, FEATURES, SOURCE_URL


def save_matrix(filename, matrix, index, columns, index_label="Feature"):
    pd.DataFrame(matrix, index=index, columns=columns).to_csv(
        RESULTS / filename, index_label=index_label,
    )


def compare_component_counts(correlation, full_loadings, eigenvalues):
    """Сохранить общности и ошибки воспроизведения для 1–7 компонент."""
    feature_count = len(FEATURES)
    pair_indices = np.triu_indices(feature_count, k=1)
    rows, common_by_count = [], {}
    for count in range(1, feature_count + 1):
        loadings = full_loadings[:, :count]
        communalities = (loadings ** 2).sum(axis=1)
        reproduced = loadings @ loadings.T
        np.fill_diagonal(reproduced, 1)
        residuals = correlation - reproduced
        pairs = residuals[pair_indices]
        common_by_count[f"h2_{count}PC"] = communalities
        rows.append({
            "Components": count,
            "Explained_percent": 100 * eigenvalues[:count].sum() / feature_count,
            "Minimum_communality": float(communalities.min()),
            "Extent_communality": float(communalities[FEATURES.index("Extent")]),
            "RMSR_offdiagonal": float(np.sqrt(np.mean(pairs ** 2))),
            "Max_abs_residual": float(abs(pairs).max()),
            "Residual_pairs_abs_gt_005": int((abs(pairs) > 0.05).sum()),
            "Residual_pairs_total": len(pairs),
            "Residual_pairs_abs_gt_005_percent": float(100 * (abs(pairs) > 0.05).mean()),
        })
        if count in [2, 3]:
            save_matrix(f"reproduced_correlations_{count}PC.csv", reproduced, FEATURES, FEATURES)
            save_matrix(f"residual_correlations_{count}PC.csv", residuals, FEATURES, FEATURES)
    comparison = pd.DataFrame(rows)
    common_table = pd.DataFrame(common_by_count, index=FEATURES)
    comparison.to_csv(RESULTS / "component_count_comparison.csv", index=False)
    common_table.to_csv(RESULTS / "communalities_by_count.csv", index_label="Feature")
    return comparison, common_table


def save_factor_results(*, data, pca, spectrum, coefficients, component_scores,
                        loadings, rotated_loadings, rotation, scores, rotated_scores,
                        msa, kmo, bartlett_statistic, bartlett_p):
    """Записать результаты готовых библиотек в CSV и JSON для отчёта."""
    sample_count, feature_count = data.shape
    factor_count = loadings.shape[1]
    pc_names = [f"PC{i+1}" for i in range(factor_count)]
    factor_names = [f"F{i+1}" for i in range(factor_count)]
    all_pc_names = [f"PC{i+1}" for i in range(feature_count)]
    eigenvalues = pca.explained_variance_
    correlation = data.corr().to_numpy()

    spectrum.to_csv(RESULTS / "eigenvalues.csv", index=False)
    save_matrix("pca_coefficients.csv", coefficients, FEATURES, all_pc_names)
    save_matrix("component_scores.csv", component_scores, data.index, all_pc_names, "Row")
    save_matrix("loadings_unrotated.csv", loadings, FEATURES, pc_names)
    save_matrix("loadings_varimax.csv", rotated_loadings, FEATURES, factor_names)
    save_matrix("rotation_matrix.csv", rotation, pc_names, factor_names, "Component")
    save_matrix("factor_scores_unrotated.csv", scores, data.index, pc_names, "Row")
    save_matrix("factor_scores_varimax.csv", rotated_scores, data.index, factor_names, "Row")

    communalities = pd.DataFrame({
        "Initial_PCA": np.ones(feature_count),
        "Extracted_h2": (loadings ** 2).sum(axis=1),
        "Rotated_h2": (rotated_loadings ** 2).sum(axis=1),
        "Unrepresented_variance": 1 - (rotated_loadings ** 2).sum(axis=1),
    }, index=FEATURES)
    communalities.to_csv(RESULTS / "communalities.csv", index_label="Feature")
    variance_rows = []
    for stage, matrix in [("PCA", loadings), ("Varimax", rotated_loadings)]:
        for factor, strength in enumerate((matrix ** 2).sum(axis=0), start=1):
            variance_rows.append({"Stage": stage, "Factor": factor,
                                  "Sum_squared_loadings": strength,
                                  "Percent_total_variance": 100 * strength / feature_count})
    pd.DataFrame(variance_rows).to_csv(RESULTS / "factor_variance.csv", index=False)
    comparison, common_table = compare_component_counts(
        correlation, coefficients * np.sqrt(eigenvalues), eigenvalues,
    )

    pd.DataFrame({"MSA": msa, "Below_05": msa < 0.5}, index=FEATURES).to_csv(
        RESULTS / "kmo_msa.csv", index_label="Feature",
    )
    # KMO уже сообщил о малом определителе. Повторный вызов нужен только для CSV.
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="The inverse of the variance-covariance matrix.*")
        partial = partial_correlations(data.to_numpy())
    save_matrix("partial_correlations.csv", partial, FEATURES, FEATURES)
    sign, log_determinant = np.linalg.slogdet(correlation)
    assert sign > 0
    degrees = feature_count * (feature_count - 1) // 2
    adequacy = {
        "n": sample_count, "p": feature_count, "KMO": float(kmo),
        "minimum_MSA": float(msa.min()),
        "det_R": float(np.exp(log_determinant)), "log_det_R": float(log_determinant),
        "condition_number_R": float(np.linalg.cond(correlation)),
        "minimum_eigenvalue_R": float(eigenvalues.min()),
        "bartlett_chi2": float(bartlett_statistic), "bartlett_df": degrees,
        "bartlett_p_float": float(bartlett_p),
        "bartlett_p_text": "< 1e-300" if bartlett_p == 0 else f"{bartlett_p:.6g}",
        "bartlett_alpha": 0.05, "bartlett_critical_005": float(chi2.isf(0.05, degrees)),
        "bartlett_reject_identity": bool(bartlett_p < 0.05),
        "implementation": "factor_analyzer", "partial_inverse_method": "library pseudoinverse",
    }
    (RESULTS / "adequacy.json").write_text(json.dumps(adequacy, indent=2), encoding="utf-8")

    sensitivity = []
    for name, subset in [("All_7_features", data), ("Without_Extent", data.drop(columns="Extent"))]:
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="The inverse of the variance-covariance matrix.*")
            subset_msa, subset_kmo = calculate_kmo(subset.to_numpy())
        subset_pca = PCA(svd_solver="full").fit(subset)
        sensitivity.append({
            "Variant": name, "p": subset.shape[1], "KMO": float(subset_kmo),
            "Minimum_MSA": float(subset_msa.min()),
            "Kaiser_components": int((subset_pca.explained_variance_ > 1).sum()),
            "Two_component_percent": float(100 * subset_pca.explained_variance_ratio_[:2].sum()),
        })
    pd.DataFrame(sensitivity).to_csv(RESULTS / "extent_sensitivity.csv", index=False)

    packages = ["numpy", "pandas", "scipy", "scikit-learn", "factor-analyzer", "matplotlib", "python-docx"]
    summary = {
        "method": "sklearn.decomposition.PCA", "n": sample_count, "p": feature_count,
        "features": FEATURES, "standardization_ddof": 1,
        "kaiser_components": int((eigenvalues > 1).sum()), "scree_components": factor_count,
        "selected_components": factor_count,
        "selection_reason": "scree elbow after PC3; two components poorly represent Extent",
        "selected_explained_percent": float(100 * pca.explained_variance_ratio_[:factor_count].sum()),
        "variance_after_rotation_percent": float(100 * (rotated_loadings ** 2).sum() / feature_count),
        "rotation": {"method": "Varimax", "implementation": "factor_analyzer.Rotator",
                     "kaiser_normalization": True, "n_starts": 1,
                     "max_iter": 1000, "tolerance": 1e-10},
        "KMO": float(kmo),
        "reconstruction_MSE": float(np.mean((data.to_numpy() - rotated_scores @ rotated_loadings.T) ** 2)),
        "rotation_orthogonality_max_error": float(abs(rotation.T @ rotation - np.eye(factor_count)).max()),
        "communality_preservation_max_error": float(abs((loadings ** 2).sum(axis=1) - (rotated_loadings ** 2).sum(axis=1)).max()),
        "labels_used": False,
        "versions": {package: importlib.metadata.version(package) for package in packages},
    }
    (RESULTS / "factor_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8",
    )
    return comparison, common_table


def save_preparation_summary(source_path, features, outlier_flags, invalid_measurements):
    """Сохранить сведения об исходном файле и результаты проверок данных."""
    major_axis = features["Major_Axis_Length"]
    minor_axis = features["Minor_Axis_Length"]
    expected_eccentricity = np.sqrt(1 - (minor_axis / major_axis) ** 2)
    eccentricity_error = abs(features["Eccentricity"] - expected_eccentricity).max()

    summary = {
        "dataset": "Rice (Cammeo and Osmancik)",
        "dataset_url": SOURCE_URL,
        "dataset_sha256": hashlib.sha256(source_path.read_bytes()).hexdigest(),
        "n": len(features),
        "p": len(FEATURES),
        "features": FEATURES,
        "missing": int(features.isna().sum().sum()),
        "duplicate_features": int(features.duplicated().sum()),
        "outliers_iqr_any": int(outlier_flags.any(axis=1).sum()),
        "physical_violations": int(invalid_measurements.sum()),
        "eccentricity_formula_max_error": float(eccentricity_error),
        "standardization_ddof": 1,
        "labels_used_in_factor_analysis": False,
        "rows_removed": 0,
        "features_removed": [],
    }
    summary_text = json.dumps(summary, ensure_ascii=False, indent=2)
    (RESULTS / "preparation_summary.json").write_text(summary_text, encoding="utf-8")
    print(summary_text, flush=True)

