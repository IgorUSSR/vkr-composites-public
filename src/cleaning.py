"""Пункты 10 и 11: базовые физические проверки и однопроходная очистка IQR."""
from pathlib import Path
import argparse
import importlib.metadata
import json
import platform
import textwrap

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

from src.eda import ANGLE, SHORT, UNITS, descriptive, digest, iqr_candidates, load_joined


def physical_check(frame, config):
    """Проверки знака по смыслу заголовков. Спорные пределы только маркируются."""
    checks, violations, reviews = [], [], []
    for key, operator in [('physical_positive_columns', '> 0'),
                          ('physical_nonnegative_columns', '>= 0')]:
        for column in config[key]:
            bad = frame[column].le(0) if operator == '> 0' else frame[column].lt(0)
            checks.append({'column': column, 'condition': operator,
                           'checked_rows': len(frame), 'violation_count': int(bad.sum()),
                           'action': 'exclude_if_violated'})
            for idx, value in frame.loc[bad, column].items():
                violations.append({'source_index': int(idx), 'column': column,
                                   'value': value, 'reason': f'Нарушение {operator}'})
    for column, condition in config['review_only'].items():
        mask = frame[column].gt(100) if condition == 'greater_than_100' else frame[column].eq(0)
        reason = ('Значение > 100; база массового процента не установлена'
                  if condition == 'greater_than_100'
                  else 'Нулевое значение; единица и допустимость нуля не установлены')
        for idx, value in frame.loc[mask, column].items():
            reviews.append({'source_index': int(idx), 'column': column,
                            'value': value, 'reason': reason, 'action': 'review_only'})
    fields = ['source_index', 'column', 'value', 'reason']
    return pd.DataFrame(checks), pd.DataFrame(violations, columns=fields), pd.DataFrame(
        reviews, columns=fields+['action'])


def clean_iqr(frame, coefficient=1.5, excluded_columns=(ANGLE,)):
    """Один расчет границ и одно исключение объединения строк; вход не меняется."""
    selected = frame.drop(columns=list(excluded_columns))
    bounds, mask = iqr_candidates(selected, coefficient)
    bounds['apply_to_cleaning'] = True
    removed = mask.any(axis=1)
    return frame.loc[~removed].copy(), bounds, mask


def make_report(original, clean, bounds, mask, summary, out):
    """Графики используют одинаковые границы интервалов и шкалы до/после."""
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 9,
                          'axes.spines.top': False, 'axes.spines.right': False,
                          'pdf.fonttype': 42})
    figures = out/'figures'
    figures.mkdir(exist_ok=True)
    with PdfPages(out/'Физическая_проверка_и_очистка.pdf') as pdf:
        fig = plt.figure(figsize=(8.27, 11.69))
        fig.text(.09, .92, 'Физическая проверка\nи статистическая очистка',
                 fontsize=21, weight='bold', va='top')
        paragraphs = [
            ('Фактический результат', f"Исходная таблица: {len(original)} строк, 13 показателей. По базовым физическим проверкам исключено {summary['physical_excluded_rows']} строк. IQR отметил {summary['iqr_flagged_cells']} ячейки в {summary['iqr_excluded_rows']} строках. Сохранено {len(clean)} строк."),
            ('Пункт 10: границы проверки', 'Проверены положительность плотности и неотрицательность перечисленных в конфигурации количественных показателей. Универсальные верхние пределы прочности, плотности и модулей не вводились. Проверка не подтверждает корректность всех значений: состав материала и условия измерений неизвестны.'),
            ('Пункт 11: правило исключения', 'IQR с коэффициентом 1,5 рассчитан один раз по 12 непрерывным колонкам, включая три цели. Угол нашивки исключен из правила. Удаляется строка при строгом выходе хотя бы одной выбранной величины за границы. Повторной очистки нет.'),
            ('Что означает результат', 'Статистические крайности не объявляются физическими ошибками. Очистка по целевым свойствам сужает оцениваемую совокупность. Размер возможного смещения будущих метрик не измерялся. Оригинальная таблица сохраняется для исследования происхождения данных.'),
            ('Стадия работы', f"Среда расчета: {summary['environment']}. Нормализация, новое разбиение и обучение моделей не выполнялись. Случайность на этом этапе не используется. Отдельная проверка Colab фиксируется в своем протоколе."),
        ]
        y = .78
        for title, body in paragraphs:
            fig.text(.09, y, title, fontsize=11, weight='bold', va='top')
            wrapped = textwrap.fill(body, 87)
            fig.text(.09, y-.032, wrapped, fontsize=10, va='top', linespacing=1.35)
            y -= .061+.019*(wrapped.count('\n')+1)
        pdf.savefig(fig); plt.close(fig)
        for start in range(0, 12, 3):
            cols = list(bounds.index[start:start+3])
            fig, axes = plt.subplots(3, 2, figsize=(11.69, 8.27))
            for row, c in enumerate(cols):
                k = list(original.columns).index(c)
                bins = np.histogram_bin_edges(original[c], bins=30)
                ax = axes[row, 0]
                ax.hist(original[c], bins=bins, histtype='step', color='#356b96',
                        linewidth=1.5, label=f'До: {len(original)}')
                ax.hist(clean[c], bins=bins, alpha=.45, color='#d68145',
                        label=f'После: {len(clean)}')
                ax.set_title(f'F{k+1:02d}. {SHORT[k]}', fontsize=10)
                ax.set_xlabel(UNITS[k]); ax.set_ylabel('Строк'); ax.legend(fontsize=8)
                ax = axes[row, 1]
                ax.boxplot([original[c], clean[c]], orientation='horizontal',
                           tick_labels=['До', 'После'], whis=1.5,
                           flierprops={'marker': '.', 'markersize': 3})
                ax.set_xlim(axes[row, 0].get_xlim()); ax.set_xlabel(UNITS[k])
                ax.set_title(f"Отмечено по колонке: {int(mask[c].sum())} ячеек", fontsize=10)
            fig.suptitle('Распределения до и после однопроходной очистки IQR', fontsize=14)
            fig.text(.05, .018, 'Повторный boxplot может показать новые крайности: это не основание для повторной очистки.', fontsize=8)
            fig.tight_layout(rect=[.02, .045, .99, .95], h_pad=1.8)
            pdf.savefig(fig)
            fig.savefig(figures/f'before_after_{start//3+1:02d}.png', dpi=130)
            plt.close(fig)
        fig, axes = plt.subplots(1, 2, figsize=(11.69, 5.8))
        codes = [f'F{list(original.columns).index(c)+1:02d}' for c in bounds.index]
        axes[0].barh(codes, mask.sum().to_numpy(), color='#356b96')
        axes[0].set_xlabel('Ячейки за исходными границами IQR')
        axes[0].set_title('Число отметок по колонкам')
        counts = pd.DataFrame({'До': original[ANGLE].value_counts(),
                               'После': clean[ANGLE].value_counts()}).sort_index()
        counts.plot.bar(ax=axes[1], color=['#356b96', '#d68145'], rot=0)
        axes[1].set_xlabel('Угол нашивки, град'); axes[1].set_ylabel('Строк')
        axes[1].set_title('Обе категории угла сохранены')
        for container in axes[1].containers:
            axes[1].bar_label(container, fontsize=9)
        fig.suptitle('Контроль удаления строк и сохранения категорий', fontsize=14)
        fig.text(.05, .025, 'Одна строка может быть отмечена в нескольких колонках; сумма ячеек не равна числу удаленных строк.', fontsize=9)
        fig.tight_layout(rect=[.02, .06, .99, .92])
        pdf.savefig(fig); fig.savefig(figures/'cleaning_overview.png', dpi=130)
        plt.close(fig)


def run(root, environment='local'):
    if environment not in ('local', 'colab'):
        raise ValueError('Неизвестная среда')
    root = Path(root).resolve()
    config_path = root/'config/cleaning.json'
    config = json.loads(config_path.read_text())
    if (config['passes'] != 1 or config['comparison'] != 'strict'
            or config['quantile_interpolation'] != 'linear'
            or config['iqr_excluded_columns'] != [ANGLE] or not config['include_targets']):
        raise ValueError('Изменился утвержденный протокол очистки')
    original = load_joined(root)
    saved = original.copy(deep=True)
    out = root/'artifacts/cleaning'/environment
    out.mkdir(parents=True, exist_ok=True)
    checks, violations, reviews = physical_check(original, config)
    physical_ids = set(violations.source_index)
    physical_frame = original.loc[~original.index.isin(physical_ids)].copy()
    # При новых физических исключениях нужна новая версия протокола, а не тихая смена базы IQR.
    if physical_ids:
        raise ValueError('Обнаружены физические нарушения; требуется отдельный разбор до IQR')
    clean, bounds, mask = clean_iqr(physical_frame, config['iqr_coefficient'],
                                     config['iqr_excluded_columns'])
    cells = []
    for c in bounds.index:
        for idx, value in original.loc[mask[c], c].items():
            cells.append({'source_index': int(idx), 'column': c, 'value': value,
                          'lower': bounds.loc[c, 'lower'], 'upper': bounds.loc[c, 'upper']})
    removed_ids = mask.index[mask.any(axis=1)]
    excluded = original.loc[removed_ids].copy()
    excluded['iqr_flagged_cells'] = mask.loc[removed_ids].sum(axis=1)
    excluded['iqr_columns'] = ['; '.join(mask.columns[mask.loc[i]]) for i in removed_ids]
    membership = pd.DataFrame({'source_index': original.index,
                              'status': np.where(original.index.isin(removed_ids), 'excluded_iqr', 'retained')})
    angle = pd.DataFrame({'before': original[ANGLE].value_counts(),
                          'after': clean[ANGLE].value_counts()}).fillna(0).astype(int).sort_index()
    angle.index.name = 'angle_degrees'
    tables = {'physical_checks.csv': (checks, False),
              'physical_violations.csv': (violations, False),
              'physical_review.csv': (reviews, False),
              'iqr_bounds.csv': (bounds, True), 'iqr_cell_mask.csv': (mask, True),
              'excluded_cells.csv': (pd.DataFrame(cells), False),
              'excluded_rows.csv': (excluded, True), 'cleaned.csv': (clean, True),
              'row_membership.csv': (membership, False),
              'statistics_before.csv': (descriptive(original), True),
              'statistics_after.csv': (descriptive(clean), True),
              'angle_counts.csv': (angle, True)}
    pd.testing.assert_frame_equal(original, saved, check_exact=True)
    pd.testing.assert_frame_equal(clean, original.loc[clean.index], check_exact=True)
    assert set(clean.index).isdisjoint(removed_ids)
    assert set(clean.index) | set(removed_ids) == set(original.index)
    assert len(clean)+len(removed_ids) == len(original)
    assert (angle['after'] > 0).all()
    assert np.isfinite(clean.to_numpy()).all()
    for filename, (table, keep_index) in tables.items():
        table.to_csv(out/filename, index=keep_index)
    summary = {'revision': config['revision'], 'environment': environment,
               'python': platform.python_version(),
               'versions': {p: importlib.metadata.version(p) for p in ['numpy', 'pandas', 'matplotlib', 'openpyxl']},
               'source_sha256': {p.name: digest(p) for p in (root/'data/raw').glob('*.xlsx')},
               'config_sha256': digest(config_path),
               'code_sha256': {p: digest(root/p) for p in ['src/cleaning.py', 'src/eda.py', 'src/data_contract.py']},
               'input_rows': len(original), 'physical_excluded_rows': len(physical_ids),
               'physical_review_cells': len(reviews),
               'physical_review_rows': int(reviews.source_index.nunique()),
               'iqr_selected_columns': list(bounds.index), 'iqr_coefficient': config['iqr_coefficient'],
               'iqr_passes': 1, 'iqr_flagged_cells': len(cells),
               'iqr_excluded_rows': len(removed_ids), 'retained_rows': len(clean),
               'removed_fraction': len(removed_ids)/len(original),
               'angle_counts': angle.reset_index().to_dict('records'),
               'invariants_checked': ['input_unchanged', 'retained_values_unchanged',
                                      'disjoint_complete_partition', 'both_angle_categories_retained', 'finite_output'],
               'normalized': False, 'split': False, 'models_trained': False,
               'artifact_sha256': {p.name: digest(p) for p in sorted(out.glob('*.csv'))}}
    make_report(original, clean, bounds, mask, summary, out)
    (out/'summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps({k: summary[k] for k in ['environment', 'input_rows', 'physical_excluded_rows',
          'physical_review_cells', 'iqr_flagged_cells', 'iqr_excluded_rows', 'retained_rows', 'angle_counts']},
          ensure_ascii=False, indent=2))
    print('CLEANING_OK')
    return summary


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument('--environment', choices=['local', 'colab'], default='local')
    args = parser.parse_args()
    run(args.root, args.environment)
