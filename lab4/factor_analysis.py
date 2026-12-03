"""ЛР 4: готовые реализации PCA, Varimax, KMO и критерия Бартлетта.

Запуск: lab3/.venv/bin/python lab4/factor_analysis.py
Запись файлов вынесена в result_files.py, построение рисунков — в plots.py.
"""

import numpy as np
import pandas as pd
from factor_analyzer import Rotator, calculate_kmo, calculate_bartlett_sphericity
from sklearn.decomposition import PCA
from threadpoolctl import threadpool_limits

from config import DATA, RESULTS, FEATURES
from result_files import save_factor_results
from plots import (
    configure_plot_style, plot_spectrum, plot_loadings,
    plot_loading_scatter, plot_scores, plot_quality,
)

# Кайзер даёт 2; по графику осыпи и общности Extent выбраны 3 компоненты.
COMPONENT_COUNT = 3


def main():
    RESULTS.mkdir(exist_ok=True)
    data = pd.read_csv(DATA / "features_standardized.csv", index_col="Row")
    assert list(data.columns) == FEATURES

    # 1. PCA: sklearn рассчитывает направления, оценки объектов и дисперсии.
    pca = PCA(svd_solver="full").fit(data)
    eigenvalues = pca.explained_variance_
    coefficients = pca.components_.T.copy()
    component_scores = pca.transform(data)

    # Знак компоненты условен. Фиксируем его для сопоставления с отчётом.
    signs = np.sign(coefficients[np.argmax(abs(coefficients), axis=0), np.arange(len(FEATURES))])
    coefficients *= signs
    component_scores *= signs

    # 2. Сначала рассматриваем весь спектр и выбираем число компонент.
    spectrum = pd.DataFrame({
        "Component": np.arange(1, len(FEATURES) + 1),
        "Eigenvalue": eigenvalues,
        "Explained_percent": 100 * pca.explained_variance_ratio_,
        "Cumulative_percent": 100 * pca.explained_variance_ratio_.cumsum(),
        "Kaiser_gt_1": eigenvalues > 1,
    })
    print(spectrum.round(6).to_string(index=False))
    print(f"По Кайзеру: {(eigenvalues > 1).sum()}; выбрано по осыпи: {COMPONENT_COUNT}")

    # 3. Нагрузки A = V sqrt(λ). Varimax целиком выполняет готовый Rotator.
    selected_values = eigenvalues[:COMPONENT_COUNT]
    loadings = coefficients[:, :COMPONENT_COUNT] * np.sqrt(selected_values)
    rotator = Rotator(method="varimax", normalize=True, max_iter=1000, tol=1e-10)
    rotated_loadings = rotator.fit_transform(loadings)
    rotation = rotator.rotation_.copy()

    # Упорядочиваем факторы по мощности и выбираем положительный ведущий знак.
    order = np.argsort((rotated_loadings ** 2).sum(axis=0))[::-1]
    rotated_loadings, rotation = rotated_loadings[:, order], rotation[:, order]
    signs = np.sign(rotated_loadings[np.argmax(abs(rotated_loadings), axis=0), np.arange(COMPONENT_COUNT)])
    rotated_loadings *= signs
    rotation *= signs

    # 4. Единичные оценки объектов U = ZV / sqrt(λ); после вращения F = UT.
    scores = component_scores[:, :COMPONENT_COUNT] / np.sqrt(selected_values)
    rotated_scores = scores @ rotation
    communalities = (rotated_loadings ** 2).sum(axis=1)

    # 5. KMO/MSA и Бартлетт также рассчитываются готовыми функциями библиотеки.
    msa, kmo = calculate_kmo(data.to_numpy())
    bartlett_statistic, bartlett_p = calculate_bartlett_sphericity(data.to_numpy())
    print(f"KMO = {kmo:.4f}; Бартлетт χ² = {bartlett_statistic:.4f}")
    print(pd.DataFrame(rotated_loadings, index=FEATURES, columns=["F1", "F2", "F3"]).round(4))
    print(f"Полнота факторизации: {100 * communalities.mean():.3f}%")

    # 6. Проверяем основные свойства ортогонального вращения.
    assert np.allclose(loadings @ loadings.T, rotated_loadings @ rotated_loadings.T)
    assert np.allclose(np.cov(rotated_scores, rowvar=False), np.eye(COMPONENT_COUNT))
    assert np.allclose(communalities, (loadings ** 2).sum(axis=1))

    # Служебная запись CSV/JSON отделена от расчётов, которые показываем на защите.
    comparison, common_by_count = save_factor_results(
        data=data, pca=pca, spectrum=spectrum, coefficients=coefficients,
        component_scores=component_scores, loadings=loadings,
        rotated_loadings=rotated_loadings, rotation=rotation,
        scores=scores, rotated_scores=rotated_scores, msa=msa, kmo=kmo,
        bartlett_statistic=bartlett_statistic, bartlett_p=bartlett_p,
    )

    # 7. Все рисунки строятся по тем же результатам.
    configure_plot_style()
    plot_spectrum(spectrum)
    plot_loadings(loadings, rotated_loadings)
    plot_loading_scatter(loadings, rotated_loadings)
    plot_scores(scores, rotated_scores)
    plot_quality(common_by_count)


if __name__ == "__main__":
    with threadpool_limits(limits=2):
        main()
