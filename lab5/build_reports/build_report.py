"""Дополнить текущий отчёт ЛР5, сохраняя пользовательский текст и оформление."""

import argparse
from copy import deepcopy
import json
from pathlib import Path
import re
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml.ns import qn
from docx.shared import Cm, Emu, Pt
from docx.text.paragraph import Paragraph
from analysis import (BASE, CLASSIFIERS, anova_results, association_rules,
                      classification, load_data, number, projection, regression_results)

RESULTS = BASE / "results"


def capture_dashboard(url):
    """Снять все самостоятельные разделы работающего Dash."""
    from playwright.sync_api import sync_playwright
    RESULTS.mkdir(exist_ok=True)
    errors = []
    shots = [('descriptive', 'Дескриптивный анализ', 'dashboard_overview.png'),
             ('correlation', 'Корреляционный анализ', 'dashboard_correlation.png'),
             ('regression', 'Регрессионный анализ', 'dashboard_regression.png'),
             ('anova', 'Дисперсионный анализ', 'dashboard_anova.png'),
             ('factor', 'Факторный анализ', 'dashboard_pca.png'),
             ('classification', 'Классификация', 'dashboard_model.png'),
             ('clustering', 'Кластеризация', 'dashboard_clusters.png'),
             ('association', 'Ассоциативные правила', 'dashboard_association.png')]
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(headless=True)
        page = browser.new_page(viewport={'width': 1512, 'height': 1100}, device_scale_factor=1.5)
        page.on('pageerror', lambda error: errors.append(str(error)))
        page.goto(url, wait_until='networkidle')
        page.wait_for_function("document.querySelector('#metrics strong')?.textContent === '3 810'")
        page.wait_for_function("document.querySelector('#raw-count')?.textContent.includes('из 3810')")
        page.screenshot(path=str(RESULTS / 'dashboard_data.png'), full_page=True)
        def tab(label, section):
            page.locator('#tabs').get_by_text(label, exact=True).click()
            page.locator('#' + section + '-section').wait_for(state='visible')
            page.wait_for_timeout(450)
        def choose(identifier, label):
            page.locator('#' + identifier).click()
            page.get_by_role('dialog').get_by_text(label, exact=True).click()
        for name, title, filename in shots:
            tab(title, name)
            if name != 'clustering':
                page.locator('#' + name + '-detail').screenshot(path=str(RESULTS / filename))
            page.locator('#' + name + '-overview-block').scroll_into_view_if_needed()
            page.wait_for_timeout(700)
            page.locator('#' + name + '-overview-block').screenshot(path=str(RESULTS / ('overview_' + name + '.png')))
            if name == 'clustering':
                capture_clustering(page, RESULTS / filename)
            if name == 'descriptive':
                choose('feature', 'Заполненность')
                page.locator('#histogram').get_by_text('Заполненность', exact=True).wait_for()
                page.wait_for_timeout(250)
                page.locator('#histogram').screenshot(path=str(RESULTS / 'dashboard_extent.png'))
                choose('feature', 'Площадь, пикс.²')
            if name == 'anova':
                assert page.locator('#anova-qq .js-plotly-plot').count() == 1
                choose('anova-feature', 'Заполненность')
                page.wait_for_function("document.querySelector('#anova-metrics')?.textContent.includes('1,39%')")
                page.wait_for_function("document.querySelector('#anova-qq .js-plotly-plot')?.layout.meta.feature === 'Extent'")
                choose('anova-feature', 'Площадь, пикс.²')
                page.wait_for_function("document.querySelector('#anova-qq .js-plotly-plot')?.layout.meta.feature === 'Area'")
            if name == 'classification':
                assert page.locator('#classification-section').get_by_text('Дерево, отбор', exact=True).count() == 0
                choose('classifier', 'Дерево')
                page.wait_for_function("document.querySelector('#model-metrics strong')?.textContent === '91,73%'")
            if name == 'clustering':
                assert page.locator('#cluster-silhouette .js-plotly-plot').count() == 1
                assert 'Профили' not in page.locator('#clustering-section').inner_text()
                choose('cluster-method', 'Ward')
                page.wait_for_function("document.querySelector('#cluster-silhouette .js-plotly-plot')?.layout.annotations.some(a => a.text.includes('0.314'))")
            if name == 'association':
                page.locator('#rule-support [role=slider]').press('End')
                page.wait_for_function("document.querySelector('#association-note')?.textContent.includes('Найдено правил: 0.')")
                page.locator('#rule-support [role=slider]').press('Home')

        tab('Временные ряды', 'timeseries')
        assert page.locator('#timeseries-section .js-plotly-plot').count() == 0
        assert 'не применяется' in page.locator('#timeseries-section').inner_text()
        tab('Данные', 'data')
        page.locator('#data-page').fill('318')
        page.wait_for_function("document.querySelector('#raw-count')?.textContent.includes('3805–3810')")
        page.locator('#classes input').nth(1).uncheck()
        page.wait_for_function("document.querySelector('#metrics strong')?.textContent === '1 630'")
        page.locator('#classes input').nth(0).uncheck()
        page.wait_for_function("document.querySelector('#raw-count')?.textContent === 'Нет строк'")
        page.locator('#reset').click()
        page.wait_for_function("document.querySelector('#metrics strong')?.textContent === '3 810'")
        page.locator('#outliers input').check()
        page.wait_for_function("document.querySelector('#metrics strong')?.textContent === '3 725'")
        with page.expect_download() as downloaded:
            page.locator('#download-button').click()
        saved = RESULTS / 'temporary_export.csv'
        downloaded.value.save_as(saved)
        assert len(saved.read_text().splitlines()) == 3726
        saved.unlink()
        page.set_viewport_size({'width': 390, 'height': 844})
        page.wait_for_timeout(400)
        assert page.evaluate('document.documentElement.scrollWidth <= window.innerWidth')
        browser.close()
    if errors:
        raise RuntimeError('Ошибки JavaScript: ' + '; '.join(errors))
    (RESULTS / 'browser_checks.json').write_text(json.dumps({
        'loaded_rows': 3810, 'analysis_tabs': 9, 'last_page': True, 'empty_selection': True,
        'class_filter': True, 'outlier_filter': True, 'csv_download': True,
        'anova_feature_switch': True, 'qq_by_class': True, 'clustering_silhouette_switch': True,
        'classification_models': CLASSIFIERS, 'association_threshold': True, 'overview_figures': 8,
        'time_series_applicable': False,
        'mobile_width': 390, 'javascript_errors': errors,
    }, ensure_ascii=False, indent=2), encoding='utf-8')


def capture_clustering(page, filename):
    """В отчёте показать проекции и силуэты обоих методов без повторного графика GMM."""
    stylesheet = page.add_style_tag(content='''
        #clustering-detail > .classifier-control,
        #clustering-detail > .panel:has(#cluster-silhouette),
        #cluster-note { display: none !important; }
    ''')
    try:
        page.locator('#clustering-section').screenshot(path=str(filename))
    finally:
        stylesheet.evaluate('(style) => style.remove()')



def text_of(element):
    return ''.join(element.xpath('.//w:t/text()'))


def set_text(element, value):
    """Сохранить оформление абзаца и первого текстового фрагмента."""
    nodes = element.xpath('.//w:t')
    if nodes:
        nodes[0].text = value
        for node in nodes[1:]:
            node.text = ''
    else:
        Paragraph(element, None).add_run(value)


def paragraph(doc, value='', heading=False, prototype=None):
    p = doc.add_heading(value, level=2) if heading else doc.add_paragraph(value)
    if prototype is not None:
        props = prototype.find(qn('w:pPr'))
        if props is not None:
            if p._p.pPr is not None:
                p._p.remove(p._p.pPr)
            p._p.insert(0, deepcopy(props))
    if heading:
        p.paragraph_format.page_break_before = True
        p.paragraph_format.keep_with_next = True
    return p._p


def blank(doc, keep=False):
    p = doc.add_paragraph()
    p.paragraph_format.first_line_indent = Cm(0)
    p.paragraph_format.line_spacing = 1.5
    p.paragraph_format.space_before = p.paragraph_format.space_after = Pt(0)
    p.paragraph_format.keep_with_next = keep
    p.add_run().font.size = Pt(14)
    return p._p


def picture_block(doc, filename, caption):
    prototype = next((p for p in doc.paragraphs if p.text.startswith('Рис. ')), None)
    before_needed = prototype is None or not prototype._p.getprevious().xpath('.//w:drawing')
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.first_line_indent = Cm(0)
    p.paragraph_format.line_spacing = 1.
    p.paragraph_format.keep_with_next = True
    p.add_run().add_picture(str(RESULTS / filename), width=Cm(16))
    image = p._p
    before = [blank(doc, True)] if before_needed else []
    p = doc.add_paragraph(caption)
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.first_line_indent = Cm(0)
    p.paragraph_format.line_spacing = 1.
    p.paragraph_format.space_after = Pt(0)
    p.paragraph_format.keep_with_next = True
    for run in p.runs:
        run.font.size = Pt(12)
    if prototype is not None and prototype._p.pPr is not None:
        p._p.remove(p._p.pPr)
        p._p.insert(0, deepcopy(prototype._p.pPr))
    return [image, *before, p._p, blank(doc)]


def refresh_picture(doc, caption, filename):
    target = caption.getprevious()
    while target is not None and not target.xpath('.//w:drawing'):
        target = target.getprevious()
    if target is None:
        raise ValueError('Не найден рисунок перед подписью: ' + text_of(caption))
    old = target.xpath('.//w:drawing')[0]
    extent = old.xpath('.//wp:extent')[0]
    p = doc.add_paragraph()
    p.add_run().add_picture(str(RESULTS / filename), width=Emu(int(extent.get('cx'))))
    new = p._p.xpath('.//w:drawing')[0]
    old.getparent().replace(old, new)
    p._p.getparent().remove(p._p)


def update_report():
    """Дополнять текущий Word, сохраняя пользовательский текст и порядок абзацев."""
    path = BASE / 'Отчёт_ЛР5.docx'
    doc = Document(path)
    body = doc.element.body
    original_texts = [p.text for p in doc.paragraphs if p.text.strip() and not p.style.name.startswith('Heading')
                      and not p.text.startswith('Рис. ')]
    children = list(body)
    starts = [i for i, element in enumerate(children)
              if element.tag == qn('w:p') and re.match(r'^3\.\d+\s', text_of(element))]
    if not starts:
        raise ValueError('В текущем отчёте не найдены подразделы раздела 3.')
    endings = starts[1:] + [len(children) - 1]
    blocks = [children[start:end] for start, end in zip(starts, endings)]
    by_name = {}
    for block in blocks:
        title = text_of(block[0]).lower()
        if 'загруз' in title: key = 'data'
        elif 'дескриптив' in title or 'распределени' in title: key = 'descriptive'
        elif 'корреляци' in title: key = 'correlation'
        elif 'регрессион' in title: key = 'regression'
        elif 'дисперсион' in title: key = 'anova'
        elif 'факторн' in title or 'pca' in title: key = 'factor'
        elif 'кластер' in title: key = 'clustering'
        elif 'классификац' in title or 'ошиб' in title: key = 'classification'
        elif 'ассоциатив' in title: key = 'association'
        elif 'временн' in title: key = 'timeseries'
        else: raise ValueError('Неизвестный подраздел: ' + title)
        by_name[key] = block
    expected = ['data', 'descriptive', 'correlation', 'regression', 'anova', 'factor',
                'classification', 'clustering', 'association', 'timeseries']
    if set(expected) != set(by_name):
        raise ValueError('Ожидается текущий отчёт с отдельными подразделами анализа. Перезапись остановлена.')
    removed_by_request = set()
    # Меняются только упоминания удалённой модели; остальной пользовательский текст сохраняется.
    for element in by_name['classification']:
        value = text_of(element)
        if 'отбор' in value.lower():
            revised = re.sub(r', дерева с отбором признаков [–—-] \d+(?:[,.]\d+)?', '', value)
            revised = re.sub(r', дерево с отбором [–—-] \d+', '', revised)
            revised = revised.replace('пять–шесть объектов', 'пять объектов').replace('трёх моделей', 'двух моделей')
            if revised != value:
                removed_by_request.add(value)
                set_text(element, revised)
    if not any('Q–Q' in text_of(element) or 'Q-Q' in text_of(element) for element in by_name['anova']):
        explanation = paragraph(doc,
            'Q–Q-графики площади построены отдельно для каждого сорта. В центральной части точки близки к прямой, '
            'что согласуется с приблизительно нормальной формой распределений. В хвостах есть отклонения, '
            'особенно у Osmancik. Поэтому точную нормальность по рисунку утверждать нельзя.')
        by_name['factor'][0].addprevious(explanation)
        by_name['anova'].append(explanation)
    if not any('отрицательных силуэтов' in text_of(element) for element in by_name['clustering']):
        points = projection()['points']
        gmm = int((points.GMM_silhouette < 0).sum())
        ward = int((points.Ward_silhouette < 0).sum())
        explanation = paragraph(doc,
            f'На силуэтных диаграммах значения каждого кластера упорядочены. Пунктир показывает средний силуэт. '
            f'У GMM отрицательных силуэтов {gmm} ({number(gmm / len(points) * 100, 2)}%), '
            f'у Ward – {ward} ({number(ward / len(points) * 100, 2)}%). '
            'Такие объекты в среднем ближе к другой группе, чем к своей. У Ward отрицательная область заметно больше '
            'и уходит левее, поэтому неоднозначных назначений больше. У обоих методов большинство силуэтов положительно, '
            'но умеренные средние значения соответствуют перекрывающимся группам.')
        by_name['association'][0].addprevious(explanation)
        by_name['clustering'].append(explanation)
    for row in doc.tables[1].rows:
        if row.cells[0].text == 'Дисперсионный':
            set_text(row.cells[1].paragraphs[0]._p, 'Boxplot, средние с интервалами, Q–Q-графики')
        elif row.cells[0].text == 'Кластеризация':
            set_text(row.cells[1].paragraphs[0]._p, 'Проекции и силуэтные диаграммы')
    time_block = by_name['timeseries']
    if any(element.xpath('.//w:drawing') for element in time_block):
        removed_by_request.update(text_of(element) for element in time_block[1:] if text_of(element).strip())
        content = next(element for element in time_block[1:]
                       if text_of(element).strip() and not text_of(element).startswith('Рис. '))
        set_text(content, 'В наборе Rice нет дат наблюдений и известного временного порядка измерений. '
                 'Каждая строка описывает отдельное зерно; номер строки не является временем. '
                 'Отдельная колонка даты необязательна для временного ряда, если порядок наблюдений во времени известен, '
                 'но для Rice такого порядка не установлено. Поэтому тренд, сезонность и временной прогноз по этому массиву не оцениваются.')
        keep = [time_block[0]]
        if len(time_block) > 1 and not text_of(time_block[1]).strip() and not time_block[1].xpath('.//w:drawing'):
            keep.append(time_block[1])
        keep.append(content)
        for element in time_block:
            if element not in keep:
                body.remove(element)
        by_name['timeseries'] = keep
    for p in doc.paragraphs:
        obsolete = 'Временной ряд приведён отдельно как пример визуализации: временных меток в Rice нет.'
        if obsolete in p.text:
            removed_by_request.add(p.text)
            set_text(p._p, p.text.replace(obsolete, '').strip())
    row = doc.tables[1].rows[-1]
    set_text(row.cells[1].paragraphs[0]._p, 'Линейный график значений во времени')
    set_text(row.cells[2].paragraphs[0]._p, 'К Rice не применяется: временной порядок наблюдений неизвестен (раздел 3.10)')

    photos = {'data': [('dashboard_data.png', 'Массив Rice, загруженный в Python Dash')],
              'descriptive': [('dashboard_overview.png', 'Распределение площади, boxplot и состав выборки'),
                              ('dashboard_extent.png', 'Распределение заполненности по сортам в дашборде')],
              'correlation': [('dashboard_correlation.png', 'Корреляционная матрица и выбранная пара признаков')],
              'regression': [('dashboard_regression.png', 'Линейная регрессия и остатки модели')],
              'anova': [('dashboard_anova.png', 'Различия сортов, интервалы средних и Q–Q-графики')],
              'factor': [('dashboard_pca.png', 'Проекция объектов, объяснённая дисперсия и нагрузки PCA')],
              'classification': [('dashboard_model.png', 'Результаты классификации: SVM и сравнение ROC-кривых')],
              'clustering': [('dashboard_clusters.png', 'Сравнение разбиений и силуэтный анализ')],
              'association': [('dashboard_association.png', 'Результаты поиска ассоциативных правил')],
              'timeseries': []}
    figure = 0
    for key in expected:
        captions = [e for e in by_name[key] if text_of(e).startswith('Рис. ')]
        if len(captions) != len(photos[key]):
            raise ValueError('Число рисунков не соответствует разделу ' + key)
        for caption, (filename, description) in zip(captions, photos[key]):
            figure += 1
            refresh_picture(doc, caption, filename)
            set_text(caption, f'Рис. {figure} – {description}')
    used_images = set(doc.element.xpath('//@r:embed'))
    for rid, relation in list(doc.part.rels.items()):
        if relation.reltype.endswith('/image') and rid not in used_images:
            doc.part.drop_rel(rid)
    doc.core_properties.subject = 'Визуализация данных Rice в Python Dash'
    # Проверяем сохранность всех обычных пользовательских абзацев, кроме двух изменённых вводных.
    current = [p.text for p in doc.paragraphs]
    omitted = [value for value in original_texts if value not in current and value not in removed_by_request]
    if omitted:
        raise AssertionError('Не сохранены пользовательские абзацы: ' + repr(omitted))
    doc.save(path)
    print(f'Обновлён текущий отчёт: 9 видов анализа, {figure} рисунков. Пользовательские абзацы сохранены.')


def main():
    update_report()
    frame = load_data()
    a = anova_results(frame, 'Area')
    summary = {'rows': len(frame), 'analysis_sections': 9, 'applicable_analyses': 8, 'report_images': 10, 'time_series_applicable': False,
               'anova_area': {key: a[key] for key in ['F', 'p', 'eta2']},
               'association_rules': len(association_rules()),
               'classification': {name: classification(name)['accuracy'] for name in CLASSIFIERS}}
    (RESULTS / 'summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf-8')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--capture', action='store_true', help='Обновить снимки работающего Dash')
    parser.add_argument('--url', default='http://127.0.0.1:8050')
    args = parser.parse_args()
    if args.capture:
        capture_dashboard(args.url)
    main()
