"""Содержательная часть полного отчёта по рассчитанным результатам."""

import json
import numpy as np
import pandas as pd
from prepare_analysis import RESULTS, RETAINED, NAMES, SOURCE_URL


def teacher_review_texts(search, balance):
    """Уточнения к интерпретации результатов по замечаниям преподавателя."""
    silhouette = search.pivot(index="k", columns="Method", values="Silhouette")
    number = lambda value: f"{value:.4f}".replace(".", ",")
    counts = balance["Count"].astype(int)
    within_class_pairs = counts * (counts - 1) // 2
    pair_number = lambda value: f"{int(value):,}".replace(",", " ")
    return {
        "balance": "Классы умеренно несбалансированы: Osmancik − 2180 объектов "
        "(57,22%), Cammeo − 1630 (42,78%). Разметка используется только для внешней "
        "оценки; искусственное выравнивание классов не выполнялось.",
        "balance_metrics": "При интерпретации Rand и Jaccard учитывается соотношение "
        "сортов 57,22/42,78. Число внутриклассовых пар равно nₖ(nₖ − 1)/2: "
        f"{pair_number(within_class_pairs.loc['Osmancik'])} для Osmancik и "
        f"{pair_number(within_class_pairs.loc['Cammeo'])} для Cammeo. Поэтому более "
        "многочисленный сорт имеет больший вес в попарных оценках. Rand учитывает "
        "также TN − пары разных сортов, отнесённые к разным кластерам. "
        "Jaccard их исключает; значения зависят "
        "от размеров классов и кластеров. ARI дополнительно корректирует ожидаемое "
        "случайное согласие, поэтому метрики рассматриваются совместно.",
        "redundancy": "После удаления Convex_Area и Perimeter остаётся нелинейная "
        "избыточность: Area ≈ πab/4, Eccentricity = √(1 − (b/a)²). Поэтому пять "
        "оставленных признаков не являются независимыми; устранены два явных "
        "линейных дубля, а не все зависимости между размером и формой.",
        "pca_geometry": "Полное PCA-преобразование без whitening сохраняет евклидовы "
        "расстояния точно: центрирование и ортогональный поворот координат "
        "не меняют их. Это относится к сохранению всех компонент. При оставлении "
        "только двух или трёх компонент проекция обычно уменьшает расстояния; "
        "точное сохранение для усечённого PCA не гарантируется. Полное PCA также "
        "сохраняет весовые акценты исходного стандартизированного набора, включая "
        "повторный вклад коррелирующих признаков размера. Основная кластеризация "
        "выполнена на пяти признаках; PCA используется для изображения результатов.",
        "gmm_complexity": "При переходе от k = 2 к k = 3 силуэт GMM с full covariance "
        f"падает с {number(silhouette.loc[2, 'GMM'])} до "
        f"{number(silhouette.loc[3, 'GMM'])}; у Ward снижение плавнее: "
        f"с {number(silhouette.loc[2, 'Ward'])} до {number(silhouette.loc[3, 'Ward'])}. "
        "Резкое ухудшение у GMM согласуется с избыточным дроблением облаков "
        "более гибкой моделью и может служить признаком переобучения. "
        "Для строгой проверки ухудшения обобщения потребовалась бы отдельная "
        "проверка на отложенных данных; здесь подтверждено ухудшение "
        "разделённости на исследуемой выборке.",
        "ward_height": "Высота слияния Ward равна h = √(2·ΔSSE), поэтому "
        "ΔSSE = h²/2. Она отражает прирост суммы квадратов отклонений при "
        "объединении двух текущих групп, а не расстояние между отдельными "
        "объектами. Последний скачок дендрограммы согласуется с выбором двух "
        "групп по силуэту.",
        "comparison": "В базовом сравнении GMM с full covariance и Ward последний "
        "лучше по силуэту и Davies–Bouldin, а также по попарному Jaccard. "
        "GMM лучше по Calinski–Harabasz, Rand, ARI и NMI. Ни один метод "
        "не выигрывает по всем метрикам. Силуэты около 0,31 указывают "
        "на перекрытие групп; вывод зависит от выбранного критерия качества.",
        "within_distances": "Среднее внутрикластерное попарное расстояние определяется "
        "как d̄ₖ = 2/[nₖ(nₖ − 1)] · Σᵢ<ⱼ‖zᵢ − zⱼ‖ внутри группы. В таблице "
        "приведены отдельные значения для C1 и C2 каждого метода. "
        "Средний радиус и RMS-радиус характеризуют расстояния до центра; "
        "все эти расстояния рассчитаны по пяти стандартизированным признакам.",
        "matrix_note": "Квадратные матрицы расстояний между центрами приведены "
        "отдельными блоками для GMM и Ward. Они симметричны, диагональ равна нулю; "
        "центры здесь − средние векторы жёстких кластеров в пяти стандартизированных "
        "координатах. Центры в исходных единицах представлены выше в этом разделе.",
        "centers": "Ниже приведены центры кластеров в исходных единицах: средние "
        "значения raw_features до стандартизации. Area − число пикселей зерна; "
        "длины осей даны в исходном масштабе измерений, Eccentricity и Extent "
        "безразмерны. Это центры жёсткого разбиения, согласованные с расчётом "
        "внутрикластерных и межцентровых расстояний.",
        "pca_scatter": "На диаграммах PC1–PC2 каждая точка соответствует одному "
        "из 3810 зёрен, цвет задаётся полученным кластером C1 или C2. "
        "Для GMM используется жёсткое назначение компоненте. Оба разбиения "
        "построены до PCA по пяти стандартизированным признакам. Проекция "
        "на две компоненты усечена, поэтому расстояния на рисунке могут "
        "быть меньше расстояний исходного пространства.",
        "conclusion": "Ward лучше по силуэту, Davies–Bouldin и Jaccard; "
        "базовая GMM с full covariance − по Calinski–Harabasz, Rand, ARI и NMI. "
        "Единого победителя по всем метрикам нет. В проверенных подвыборках "
        "GMM устойчивее: средний ARI с полным решением 0,9851 против 0,5845 "
        "у Ward. Эта устойчивость относится к базовому full, а преимущество "
        "других типов ковариации исследовано отдельно при k = 2.",
    }


def centroid_distance_matrices(between):
    """Развернуть рассчитанные межцентровые расстояния в симметричные матрицы."""
    matrices = {}
    for method, rows in between.groupby(level=0):
        clusters = sorted(set(rows.Cluster_1) | set(rows.Cluster_2))
        labels = [f"C{cluster}" for cluster in clusters]
        matrix = pd.DataFrame(0.0, index=labels, columns=labels)
        matrix.index.name = "Cluster"
        for row in rows.itertuples():
            first, second = f"C{row.Cluster_1}", f"C{row.Cluster_2}"
            matrix.loc[first, second] = row.Centroid_distance
            matrix.loc[second, first] = row.Centroid_distance
        matrices[method] = matrix
    return matrices


def plot_pca_cluster_scatter():
    """Отдельный scatter PC1–PC2 с цветами кластеров двух методов."""
    import matplotlib.pyplot as plt
    import seaborn as sns

    coordinates = pd.read_csv(RESULTS / "pca_for_visualization.csv", index_col="Row")
    assignments = pd.read_csv(RESULTS / "assignments.csv", index_col="Row")
    summary = json.loads((RESULTS / "clustering_summary.json").read_text(encoding="utf-8"))
    assert coordinates.index.equals(assignments.index)
    colors = ["#2678ad", "#e58a32"]
    sns.set_theme(style="whitegrid", font="DejaVu Sans")
    figure, axes = plt.subplots(1, 2, figsize=(11, 4.5), sharex=True, sharey=True)
    for axis, method in zip(axes, ["GMM", "Ward"]):
        for cluster, color in zip([1, 2], colors):
            mask = assignments[method] == cluster
            axis.scatter(coordinates.loc[mask, "PC1"], coordinates.loc[mask, "PC2"],
                         s=7, alpha=0.4, color=color, label=f"C{cluster}", edgecolors="none")
        axis.set_title(method)
        axis.set_xlabel("PC1")
        axis.set_ylabel("PC2")
        axis.legend(markerscale=2)
    explained = 100 * summary["pca_visualization_explained_first2"]
    figure.suptitle(f"Кластеры в PC1–PC2: {explained:.2f}% дисперсии", fontsize=12)
    figure.tight_layout(rect=(0, 0, 1, 0.94))
    figure.savefig(RESULTS / "13_pca_cluster_scatter.png", dpi=190,
                   bbox_inches="tight", facecolor="white")
    plt.close(figure)


def calinski_analysis(search):
    """Дополнительная интерпретация CH после силуэтного анализа."""
    groups = {name: part.sort_values("k") for name, part in search.groupby("Method")}
    best = {name: part.loc[part.Calinski_Harabasz.idxmax()] for name, part in groups.items()}
    last = {name: part.iloc[-1] for name, part in groups.items()}
    fmt = lambda value: f"{value:.2f}".replace(".", ",")
    return [
        "Дополнительно рассчитан индекс Calinski–Harabasz: "
        "CH = (B/(k − 1))/(W/(n − k)), где B и W − межкластерная и внутрикластерная "
        "суммы квадратов отклонений соответственно; n − число объектов, k − число кластеров. "
        "Чем выше CH, тем сильнее различаются центры относительно разброса внутри групп. "
        "Сравнение выполнено на одних и тех же пяти стандартизированных признаках.",
        f"В диапазоне k = {int(search.k.min())}, …, {int(search.k.max())} максимум CH "
        f"у GMM достигается при k = {int(best['GMM'].k)} и равен "
        f"{fmt(best['GMM'].Calinski_Harabasz)}, у Ward − при k = {int(best['Ward'].k)} "
        f"и равен {fmt(best['Ward'].Calinski_Harabasz)}. При увеличении k индекс "
        f"снижается: при k = {int(last['GMM'].k)} получено "
        f"{fmt(last['GMM'].Calinski_Harabasz)} для GMM и "
        f"{fmt(last['Ward'].Calinski_Harabasz)} для Ward. Таким образом, "
        "Calinski–Harabasz согласуется с силуэтом и дополнительно поддерживает выбор двух групп.",
        "При k = 2 GMM немного лучше по CH, а Ward − по силуэту. "
        "Такое различие связано с устройством критериев: CH использует суммы квадратов "
        "отклонений, а силуэт − средние попарные расстояния. Основным критерием выбора k "
        "оставлен силуэт; CH служит дополнительной проверкой. Универсального порога "
        "«хорошего» значения CH нет, поэтому небольшую разницу между методами "
        "не следует трактовать как существенное преимущество.",
    ]


def covariance_analysis(effect):
    """Интерпретация параметрического эксперимента при двух компонентах."""
    best_sil = effect.loc[effect.Silhouette.idxmax()]
    best_ari = effect.loc[effect.ARI.idxmax()]
    full = effect.set_index("Covariance_type").loc["full"]
    number = lambda value: f"{value:.4f}".replace(".", ",")
    return {
        "intro": "Исследован параметр covariance_type при n_components = 2. "
        "Фиксированы n_init = 10, random_state = 42, reg_covar = 10⁻⁶, tol = 10⁻⁴ "
        "и max_iter = 1000; используются те же пять стандартизированных признаков.",
        "types": "full − отдельная полная матрица ковариаций каждой компоненты; "
        "tied − одна общая полная матрица; diag − отдельные диагональные матрицы; "
        "spherical − своя скалярная дисперсия каждой компоненты. Эти ограничения "
        "задают допустимую форму групп при неизменном их числе.",
        "interpretation": f"Наибольший силуэт получен для {best_sil.Covariance_type}: "
        f"{number(best_sil.Silhouette)} против {number(full.Silhouette)} у full. "
        f"Наибольший ARI с сортами даёт {best_ari.Covariance_type}: "
        f"{number(best_ari.ARI)} против {number(full.ARI)} у full. Разница силуэтов "
        "diag и spherical мала (около 0,0003). Более гибкая полная ковариация "
        "не гарантирует лучшей кластеризации: EM максимизирует правдоподобие, "
        "а силуэт оценивает евклидову разделённость. Все четыре варианта сошлись.",
        "scope": "По силуэту среди проверенных типов предпочтителен spherical; "
        "метки сортов использованы только для внешней оценки. Таблицы, центры, "
        "визуализации и устойчивость в разделах 5, 6.1 и 7 относятся к базовой "
        "GMM с full. Данный эксперимент отдельно показывает влияние формы ковариации "
        "при фиксированном числе групп; устойчивость других типов здесь не исследована.",
        "conclusion": f"При двух компонентах {best_sil.Covariance_type} даёт "
        f"наибольший силуэт, а {best_ari.Covariance_type} − наибольший ARI "
        "среди проверенных типов ковариации.",
    }


def write_results(heading, text, table, figure, number):
    summary = json.loads((RESULTS / "clustering_summary.json").read_text(encoding="utf-8"))
    params = json.loads((RESULTS / "gmm_parameters.json").read_text(encoding="utf-8"))
    metrics = pd.read_csv(RESULTS / "metrics.csv").set_index("Method")
    search = pd.read_csv(RESULTS / "parameter_search.csv")
    covariance_effect = pd.read_csv(RESULTS / "gmm_covariance_effect.csv")
    profiles = pd.read_csv(RESULTS / "cluster_profiles.csv")
    centers = pd.read_csv(RESULTS / "cluster_centers.csv")
    between = pd.read_csv(RESULTS / "intercluster_distances.csv").set_index("Method")
    stability = pd.read_csv(RESULTS / "stability.csv")
    outliers = pd.read_csv(RESULTS / "outlier_sensitivity.csv").set_index("Method")
    balance = pd.read_csv(RESULTS / "class_balance.csv", index_col="Class")
    review = teacher_review_texts(search, balance)
    distance_matrices = centroid_distance_matrices(between)
    for method, matrix in distance_matrices.items():
        matrix.to_csv(RESULTS / f"{method}_centroid_distance_matrix.csv")
    plot_pca_cluster_scatter()
    tree = np.load(RESULTS / "ward_linkage.npy")
    g, w = metrics.loc["GMM"], metrics.loc["Ward"]

    heading("4 Методы кластеризации и выбор параметров")
    text("Оба метода получают одну матрицу 3810 × 5 после StandardScaler. "
         "Полная ковариационная матрица Gaussian Mixture допускает вытянутые "
         "эллипсоидальные компоненты с разными ориентациями и размерами. "
         "Ward выбран для сравнения как метод построения иерархии компактных групп. "
         "Он сильнее ориентирован на евклидову компактность и не предполагает "
         "такой же гибкости формы, как GMM.")
    text("В GMM плотность моделируется смесью p(z) = Σ πₖ·N(z | μₖ, Σₖ). "
         "EM чередует оценку вероятностей принадлежности компонентам и обновление "
         "весов, средних и ковариаций. Для сравнения с Ward получено жёсткое "
         "разбиение: объект относится к компоненте с максимальной апостериорной "
         "вероятностью. Из десяти инициализаций для каждого k сохраняется "
         "модель с наибольшим правдоподобием, затем k сравниваются по силуэту.")
    text("Ward начинает с отдельных объектов и на каждом шаге объединяет группы "
         "с минимальным приростом суммы квадратов отклонений: "
         "ΔSSE = nₐnᵦ/(nₐ + nᵦ) · ‖μₐ − μᵦ‖². Использована евклидова метрика. "
         "По полному дереву SciPy получены срезы на разные k; итоговый срез "
         "совпадает с AgglomerativeClustering(linkage='ward') по ARI = 1.")
    table("Параметры основного эксперимента", ["Метод", "Параметры"], [
        ["GMM (EM)", "covariance_type='full'; n_components=2; n_init=10; init_params='kmeans'; "
         "random_state=42; max_iter=1000; tol=0,0001; reg_covar=0,000001."],
        ["Ward", "linkage='ward'; metric='euclidean'; число групп 2; без ограничения связности."],
        ["Выбор k", "Для каждого метода: k = 2, 3, …, 8; максимум среднего силуэта по всем 3810 объектам."],
    ], [3, 13.5])
    text(f"Выбранная модель GMM сошлась за {params['n_iter']} итераций. "
         "Добавка reg_covar к диагонали ковариаций предотвращает численное вырождение "
         "при геометрически зависимых признаках. Отказ от нормальности общей выборки "
         "не запрещает смесь нормальных компонент; соответствие компонент "
         "реальным группам оценивается по результатам.")

    heading("4.1 Подбор числа кластеров", new_page=True, level=2)
    text("Для объекта i вычисляется sᵢ = (bᵢ − aᵢ)/max(aᵢ, bᵢ), где aᵢ — среднее "
         "расстояние до остальных объектов своей группы, bᵢ — наименьшее среднее "
         "расстояние до другой группы. Средний силуэт лежит от −1 до 1; большее "
         "значение предпочтительно. Расстояния вычислены точно, без подвыборки.")
    pivot = search.pivot(index="k", columns="Method", values="Silhouette")
    table("Средний силуэт при изменении k", ["k", "GMM", "Ward"], [
        [int(k), number(row.GMM), number(row.Ward)] for k, row in pivot.iterrows()
    ], [2, 7, 7])
    figure("07_number_of_clusters.png", "Выбор k по силуэту")
    text(f"Максимум обоих методов в проверенном диапазоне достигается при k = 2: "
         f"{number(g.Silhouette)} для GMM и {number(w.Silhouette)} для Ward. "
         "Гипотеза о двух группах поддержана выбранным критерием. Это не "
         "доказательство единственно возможной структуры: силуэт не определён "
         "для k = 1 и зависит от выбранных признаков и метрики.")
    for paragraph in calinski_analysis(search):
        text(paragraph)
    text(review["gmm_complexity"])

    heading("4.2 Дендрограмма Ward", new_page=True, level=2)
    figure("08_ward_dendrogram.png", "Дендрограмма Ward: последние 25 укрупнённых ветвей")
    cutoff = (tree[-2, 2] + tree[-1, 2]) / 2
    text(f"Последнее слияние происходит на высоте {number(tree[-1, 2], 2)}, "
         f"предпоследнее — {number(tree[-2, 2], 2)}. Горизонтальный срез между ними "
         f"(на рисунке {number(cutoff, 2)}) даёт две группы. Дендрограмма построена "
         "по всем объектам; отображение усечено для читаемости. В скобках указано "
         "число объектов в свёрнутой ветви. Цвета соответствуют нумерации кластеров.")
    text(review["ward_height"])

    heading("5 Сравнение качества кластеризации")
    table("Внутренние и внешние метрики на всех объектах", ["Метрика", "GMM", "Ward", "Предпочтение"], [
        ["Silhouette", number(g.Silhouette), number(w.Silhouette), "выше"],
        ["Calinski–Harabasz", number(g.Calinski_Harabasz, 2), number(w.Calinski_Harabasz, 2), "выше"],
        ["Davies–Bouldin", number(g.Davies_Bouldin), number(w.Davies_Bouldin), "ниже"],
        ["Отрицательный силуэт, %", number(g.Negative_silhouette_percent, 2), number(w.Negative_silhouette_percent, 2), "ниже"],
        ["Rand", number(g.Rand), number(w.Rand), "выше"],
        ["Adjusted Rand (ARI)", number(g.ARI), number(w.ARI), "выше"],
        ["Jaccard по парам", number(g.Jaccard_pairs), number(w.Jaccard_pairs), "выше"],
        ["NMI", number(g.NMI), number(w.NMI), "выше"],
    ], [6, 3.2, 3.2, 4.1])
    text(review["comparison"])
    text("Rand — доля пар объектов, для которых совпадает решение «в одной группе "
         "/ в разных группах» у кластеров и сортов. ARI корректирует такое согласие "
         "на случайность: 1 означает совпадение, около 0 — случайный уровень. "
         "NMI оценивает общую информацию между двумя разбиениями в масштабе от 0 до 1. "
         "По ARI, Rand и NMI GMM немного лучше соответствует известным сортам.")
    text("Попарный Jaccard = TP/(TP + FP + FN), где TP — пары одного сорта "
         "в одном кластере, FP — пары разных сортов в одном кластере, FN — пары "
         "одного сорта в разных кластерах. TN не учитываются. Ward имеет несколько "
         "большее значение Jaccard; иная оценка согласуется с различием размеров групп. "
         "Все внешние метрики инвариантны к номерам кластеров и рассчитаны "
         "после фиксации параметров по внутреннему критерию.")
    text(review["balance_metrics"])
    heading("5.1 Силуэты отдельных объектов", new_page=True, level=2)
    figure("09_silhouette_profiles.png", "Силуэты объектов; пунктир — среднее для метода")
    text("Отрицательный силуэт имеют 295 объектов GMM (7,74%) и 363 объекта Ward "
         "(9,53%). В среднем по расстояниям таким объектам ближе другая группа. "
         "Это признак неоднозначности геометрического разбиения и не равнозначно "
         "ошибке определения сорта: внешнее соответствие оценивается отдельно.")
    text("У GMM менее отделена C2: средний силуэт 0,2572 против 0,3674 у C1. "
         "У Ward менее отделена более многочисленная C1: 0,2893 против 0,3645 "
         "у C2. Группа C1 Ward охватывает широкий диапазон небольших "
         "и промежуточных зёрен; её однородность ниже.")

    heading("5.2 Центры кластеров, компактность и расстояния", new_page=True, level=2)
    text(review["centers"])
    values = centers.pivot(index="Feature", columns=["Method", "Cluster"], values="Mean_raw")
    table("Центры кластеров в исходных единицах", ["Признак", "GMM C1", "GMM C2", "Ward C1", "Ward C2"], [
        [NAMES[f], *[number(values.loc[f, (m, c)], 4 if f in ["Eccentricity", "Extent"] else 2)
                     for m, c in [("GMM", 1), ("GMM", 2), ("Ward", 1), ("Ward", 2)]]]
        for f in RETAINED
    ], [4.8, 3, 3, 3, 3])
    table("Численность выделенных групп", ["Метод", "Кластер", "n", "Доля, %"], [
        [row.Method, f"C{row.Cluster}", row.Count, number(row.Percent, 2)] for row in profiles.itertuples()
    ])
    text("В GMM C1 объединяет относительно небольшие и менее вытянутые зёрна "
         "(площадь 11563,19; большая ось 174,37; эксцентриситет 0,8709). "
         "C2 соответствует более крупным и вытянутым зёрнам "
         "(13747,04; 202,86; 0,9025). Ширина различается слабее: 85,46 против 87,15. "
         "Это разделение сочетает размер и форму.")
    text("У Ward C2 меньше по числу объектов и отличается более крупными "
         "размерами: площадь 14564,76, большая ось 208,51 и малая ось 89,99. "
         "C1 шире по составу и включает часть промежуточных крупных зёрен. "
         "Такой результат согласуется с построением компактных групп "
         "и объясняет отличие от почти равных по численности групп GMM.")
    text("В таблице приведены обычные средние объектов жёсткого разбиения. "
         "Параметры μₖ самой GMM вычислены с вероятностными весами и могут "
         "отличаться от этих центров. Их значения в исходном и стандартном "
         "масштабе, ковариации и веса сохранены в gmm_parameters.json. "
         f"Веса компонент равны {number(params['weights'][0])} и "
         f"{number(params['weights'][1])}; это не точно те же доли, что у жёстких кластеров.")

    text("Все расстояния далее евклидовы, в пятимерном стандартизированном "
         "пространстве. Центр кластера — средний вектор объектов жёсткого разбиения. "
         "RMS-радиус равен √(SSE/nₖ), где SSE — сумма квадратов расстояний до центра; "
         "попарное расстояние усредняется по всем различным неупорядоченным парам.")
    table("Характеристики отдельных кластеров",
          ["Метод / кластер", "n", "Средний радиус", "RMS-радиус", "Среднее попарное расстояние"], [
        [f"{row.Method} C{row.Cluster}", row.Count, number(row.Mean_radius),
         number(row.RMS_radius), number(row.Mean_pair_distance)] for row in profiles.itertuples()
    ], [4, 2, 3.5, 3.5, 3.5])
    text(review["within_distances"])
    distance_specs = [("Суммарная SSE", "SSE", False), ("Общий RMS-радиус", "RMS_radius", False),
                      ("Среднее внутрикластерное расстояние", "Mean_intracluster_distance", False),
                      ("Расстояние между центрами", "Centroid_distance", True),
                      ("Среднее между объектами разных групп", "Mean_intercluster_distance", True),
                      ("Минимальное между объектами разных групп", "Min_intercluster_distance", True)]
    table("Обобщённые показатели геометрии", ["Показатель", "GMM", "Ward"], [
        [label, *[number((between if is_between else metrics).loc[m, key], 4)
                   for m in ["GMM", "Ward"]]] for label, key, is_between in distance_specs
    ], [8.5, 4, 4])
    text(review["matrix_note"])
    matrix_rows = []
    for method, matrix in distance_matrices.items():
        for cluster, row in matrix.iterrows():
            matrix_rows.append([method, cluster, *[number(value) for value in row]])
    table("Матрицы расстояний между центрами кластеров",
          ["Метод", "Центр", *next(iter(distance_matrices.values())).columns], matrix_rows)
    text("Компактность методов близка: суммарные SSE различаются менее чем на 0,1%. "
         "Большое среднее расстояние между группами относительно внутригруппового "
         "согласуется с их различием, но малые минимальные межгрупповые расстояния "
         "показывают наличие близких пограничных объектов. Более далёкие центры Ward "
         "сочетаются с меньшей и более компактной группой крупных зёрен.")

    heading("5.3 Соответствие кластеров известным сортам", new_page=True, level=2)
    contingency_rows = []
    for method in ["GMM", "Ward"]:
        ct = pd.read_csv(RESULTS / f"{method}_class_contingency.csv", index_col="Cluster")
        for c, row in ct.iterrows():
            contingency_rows.append([method, f"C{c}", int(row.Osmancik), int(row.Cammeo)])
    table("Таблица сопряжённости кластеров и сортов", ["Метод", "Кластер", "Osmancik", "Cammeo"], contingency_rows)
    text("В каждом методе номера C1 и C2 определены по возрастанию средней площади, "
         "без использования сортов. GMM C1 преимущественно соответствует Osmancik "
         "(1779 из 1883), C2 — Cammeo (1526 из 1927). Ward C1 содержит 2102 "
         "Osmancik из 2547 объектов, C2 — 1185 Cammeo из 1263. Таким образом, "
         "Ward выделяет более узкую группу крупных зёрен, оставляя часть Cammeo в C1.")
    table("Согласие методов друг с другом", ["Показатель", "Значение"], [
        ["ARI между GMM и Ward", number(summary["method_agreement_ARI"])],
        ["Совпавшие назначения после сопоставления меток", summary["method_agreement_matched"]],
        ["Различающиеся назначения", f"{summary['method_disagreements']} "
         f"({number(100 * summary['method_disagreements'] / summary['n'], 2)}%)"],
    ], [12, 4.5])
    text("Одинаковое число групп не означает одинакового разбиения: методы "
         "расходятся для 712 объектов, главным образом в переходной области. "
         "ARI между методами ниже ARI каждого с сортом. Результат зависит "
         "от критерия группировки, а не только от предположения о двух сортах.")
    text(f"В GMM максимальная апостериорная вероятность ниже 0,8 у "
         f"{summary['gmm_uncertain_probability_below_08']} объектов "
         f"({number(100 * summary['gmm_uncertain_probability_below_08'] / summary['n'], 2)}%). "
         "Это неопределённость внутри подогнанной модели, а не гарантия "
         "правильного определения сорта. Внешняя оценка не является проверкой "
         "прогнозирования на независимых новых данных.")

    heading("6 Влияние типа ковариации GMM при двух компонентах")
    covariance_text = covariance_analysis(covariance_effect)
    text(covariance_text["intro"])
    text(covariance_text["types"])
    table("Влияние типа ковариации GMM при двух компонентах",
          ["Тип", "Силуэт", "CH", "ARI", "Итерации EM"], [
        [row.Covariance_type, number(row.Silhouette), number(row.Calinski_Harabasz, 2),
         number(row.ARI), int(row.EM_iterations)] for row in covariance_effect.itertuples()
    ], [4, 3.4, 3.6, 3, 2.5])
    figure("12_gmm_parameter_effect.png", "Влияние covariance_type при n_components = 2")
    text(covariance_text["interpretation"])
    text(covariance_text["scope"])

    heading("6.1 Устойчивость и влияние выбросов", new_page=True, level=2)
    stability_rows = []
    for (exp, method), sub in stability.groupby(["Experiment", "Method"]):
        stability_rows.append(["Инициализации" if exp == "GMM_initialization" else "80% объектов",
                               method, number(sub.ARI_to_full.mean()),
                               number(sub.ARI_to_full.min()), number(sub.ARI_to_full.max())])
    text("Для GMM выполнены десять запусков с seed от 0 до 9, в каждом n_init = 10. "
         "Дополнительно для обоих методов взяты десять случайных подвыборок по 80% "
         "(3048 объектов), без повторения строк. Разбиение каждой подвыборки "
         "сопоставлено с полным решением на тех же объектах по ARI; масштаб "
         "зафиксирован по исходным данным, k = 2.")
    table("ARI относительно основного разбиения", ["Эксперимент", "Метод", "Средний", "Min", "Max"], stability_rows,
          [5, 2.2, 3.1, 3.1, 3.1])
    text("В проверенных запусках GMM не меняет жёсткое разбиение при изменении "
         "инициализации. При подвыборках средний ARI GMM равен 0,9851, "
         "Ward — 0,5845. Детерминированность Ward при неизменных данных "
         "не означает устойчивости к изменению состава выборки: ранние "
         "слияния могут изменить всю последующую иерархию.")
    text("Для проверки крайних наблюдений исключены 85 объектов с IQR-флагами. "
         "На оставшихся 3725 объектах заново обучен StandardScaler; "
         "число групп и параметры алгоритмов сохранены. Этот эксперимент "
         "оценивает суммарное влияние удаления строк и изменения масштаба.")
    table("Эксперимент без IQR-выбросов", ["Метод", "ARI с полным решением*", "Силуэт", "ARI с сортом"], [
        [m, number(outliers.loc[m, "ARI_to_full_on_common"]), number(outliers.loc[m, "Silhouette"]),
         number(outliers.loc[m, "ARI"])] for m in ["GMM", "Ward"]
    ], [2.5, 6, 4, 4])
    text("* Сопоставлены только объекты, оставшиеся в обоих разбиениях. "
         "GMM сохраняет близкое решение (ARI = 0,9575), Ward меняется заметнее "
         "(ARI = 0,5617). У Ward на очищенной выборке ARI с сортом возрастает "
         "до 0,6309; у GMM равен 0,5256. Основным оставлен результат на всех строках: "
         "ошибочность крайних значений не установлена, а выбирать удаляемые объекты "
         "по улучшению соответствия сорту означало бы использовать ответ в настройке.")

    heading("7 Визуализация и интерпретация кластеров")
    figure("11_feature_space_clusters.png", "Кластеры в трёх парах стандартизированных признаков")
    text("Цвета C1 и C2 согласованы по возрастанию площади. По площади и длине "
         "большой оси C2 сдвинут к более крупным зёрнам, но диапазоны перекрываются. "
         "GMM сильнее учитывает сочетание размера и вытянутости; Ward "
         "формирует меньшую группу крупных и широких зёрен. По Extent "
         "нет выраженного общего разделения, поэтому одинаковое число "
         "кластеров не следует трактовать как идеальное восстановление сортов.")

    heading("7.1 Проекция PCA", new_page=True, level=2)
    text("PCA заново рассчитана по пяти признакам основного эксперимента, "
         "без whitening. Она используется только для изображения результатов, "
         "обучение алгоритмов и расчёт метрик выполнены в пяти измерениях. "
         f"Первые две компоненты сохраняют "
         f"{number(100 * summary['pca_visualization_explained_first2'], 2)}% дисперсии. "
         "Это другой расчёт, чем диагностика всех семи признаков в разделе 2.2.")
    figure("13_pca_cluster_scatter.png", "Кластеры GMM и Ward в плоскости PC1–PC2")
    text(review["pca_scatter"])

    heading("8 Заключение")
    text("После корреляционного анализа исключены Convex_Area и Perimeter "
         "как дублирующие другие характеристики размера. Пять оставшихся признаков "
         "стандартизированы. Зависимости между осями, площадью и эксцентриситетом "
         "сохраняются и ограничивают интерпретацию результатов.")
    text("Среди k = 2, …, 8 оба метода дают максимальный силуэт при двух группах. "
         "Таким образом, визуальная гипотеза о двух кластерах поддержана, "
         "но разделение не является однозначным: силуэт около 0,31, "
         "ARI с известными сортами около 0,53–0,54, в переходной области "
         "присутствуют неоднозначные назначения.")
    text(review["conclusion"])
    text("Меньшие и менее вытянутые зёрна преимущественно соответствуют Osmancik, "
         "более крупные и вытянутые — Cammeo. "
         f"{covariance_text['conclusion']} "
         "Вывод относится к выбранным признакам и имеющейся выборке; "
         "качество распознавания новых зёрен отдельно не проверялось.")
    heading("Источник данных", new_page=False, level=2)
    text("Rice (Cammeo and Osmancik). UCI Machine Learning Repository. " + SOURCE_URL)
