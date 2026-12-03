# ЛР4. Факторный анализ

Текущий отчёт — `Отчёт_ЛР4.docx`. Задание и теория находятся в `theory/`.
Данные: Rice, 3810 объектов и семь числовых признаков. Метки сортов в PCA не участвуют.

## Что показывать на защите

Два основных файла: `prepare_analysis.py` и `factor_analysis.py`. В них короткие последовательные `main()` с комментариями по этапам.

| Расчёт | Готовая функция библиотеки |
|---|---|
| Описательные статистики | `pandas.DataFrame.describe`, `var`, `skew`, `kurt` |
| Нормальность | `scipy.stats.shapiro` |
| Стандартизация | `scipy.stats.zscore(..., ddof=1)` |
| Корреляции | `pandas.DataFrame.corr` |
| PCA | `sklearn.decomposition.PCA` |
| Varimax | `factor_analyzer.Rotator` |
| KMO и MSA | `factor_analyzer.calculate_kmo` |
| Бартлетт | `factor_analyzer.calculate_bartlett_sphericity` |

PCA, Varimax, KMO и Бартлетт не реализуются вручную. В основном скрипте остаются формулы перехода от результатов PCA к нагрузкам и оценкам объектов:

```python
loadings = coefficients[:, :3] * np.sqrt(eigenvalues[:3])
rotated_loadings = rotator.fit_transform(loadings)
scores = component_scores[:, :3] / np.sqrt(eigenvalues[:3])
rotated_scores = scores @ rotation
communalities = (rotated_loadings ** 2).sum(axis=1)
```

Собственные векторы — направления компонент; нагрузки — связи признаков с единичными компонентами; оценки — координаты объектов. Строки матрицы нагрузок соответствуют семи признакам, строки матрицы оценок — 3810 объектам.

## Число компонент и ограничения

Критерий Кайзера даёт **2** компоненты. По графику осыпи и представлению Extent выбраны **3**, сохраняющие **99,708%** дисперсии. `COMPONENT_COUNT = 3` фиксирует это исследовательское решение.

Varimax выполняет один детерминированный запуск `Rotator(normalize=True, max_iter=1000, tol=1e-10)`. Счётчик итераций библиотека не предоставляет. Знаки и порядок факторов приводятся к обозначениям отчёта.

KMO удовлетворительный, но MSA у Extent ниже 0,5. Из-за малого определителя библиотека использует псевдообратную матрицу для частных корреляций; сообщение об этом при запуске ожидаемо. Бартлетт проверяет гипотезу `R = I`, а не нормальность. Из-за ненормальности его p-значение трактуется приближённо; машинное `p=0` в отчёте записано как `p < 10⁻³⁰⁰`.

## Служебные файлы

- `result_files.py` — CSV/JSON для отчёта и описательные показатели качества.
- `plots.py` — девять рисунков.
- `config.py` — пути и названия признаков.
- `build_reports/` — оформление Word; готовые расчёты читаются из `results/`.
- `data/`, `results/` — исходные данные и результаты.

## Запуск

В текущем окружении зависимость `factor-analyzer==0.5.1` уже установлена:

```bash
lab3/.venv/bin/python lab4/prepare_analysis.py
lab3/.venv/bin/python lab4/factor_analysis.py
```

Для отдельного окружения:

```bash
python3 -m venv lab4/.venv
lab4/.venv/bin/python -m pip install -r lab4/requirements.txt
lab4/.venv/bin/python lab4/prepare_analysis.py
lab4/.venv/bin/python lab4/factor_analysis.py
```

Сборщик `lab4/build_reports/build_report.py` по умолчанию создаёт отдельный файл `ЛР4_Бикмухаметов_АВТ-314.docx`. Текущая версия с правками пользователя хранится в `Отчёт_ЛР4.docx`.

Документация: [PCA](https://scikit-learn.org/stable/modules/generated/sklearn.decomposition.PCA.html), [factor_analyzer](https://factor-analyzer.readthedocs.io/en/latest/factor_analyzer.html). Источник данных: [UCI Rice](https://archive.ics.uci.edu/dataset/545/rice+cammeo+and+osmancik).
