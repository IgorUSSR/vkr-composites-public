"""Рисунки до/после нормализации и протокол фактического разбиения."""
from pathlib import Path
import argparse
import json
import textwrap

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

from src.eda import ANGLE, SHORT, UNITS, digest


def run(root, environment='local'):
    root = Path(root).resolve()
    if environment not in ('local', 'colab'):
        raise ValueError('Неизвестная среда')
    normal = root/'artifacts/preprocessing'/environment
    split = root/'artifacts/splits'/environment
    ns = json.loads((normal/'summary.json').read_text())
    ss = json.loads((split/'summary.json').read_text())
    raw_path = root/'artifacts/cleaning/local/cleaned.csv'
    if (digest(raw_path) != ns['cleaned_sha256']
            or digest(normal/'normalized.csv') != ss['input_normalized_sha256']):
        raise ValueError('Отчет требует согласованных результатов двух пунктов')
    raw = pd.read_csv(raw_path, index_col='source_index', float_precision='round_trip')
    scaled = pd.read_csv(normal/'normalized.csv', index_col='source_index', float_precision='round_trip')
    ranges = pd.read_csv(normal/'ranges.csv', index_col='column', float_precision='round_trip')
    errors = pd.read_csv(normal/'roundtrip.csv', float_precision='round_trip').set_index('column')
    counts = pd.read_csv(split/'angle_counts.csv')
    folds = pd.read_csv(split/'fold_sizes.csv')
    out = root/'artifacts/preparation'/environment
    figures = out/'figures'; figures.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 9,
                          'axes.spines.top': False, 'axes.spines.right': False, 'pdf.fonttype': 42})
    with PdfPages(out/'Нормализация_и_разбиение.pdf') as pdf:
        fig = plt.figure(figsize=(8.27, 11.69))
        fig.text(.09, .92, 'Нормализация\nи основное разбиение', fontsize=22, weight='bold', va='top')
        paragraphs = [
            ('Вход', f"Пункты 12 и 13. Очищенная таблица: {ns['rows']} строк, {ns['columns']} показателей. Контрольные суммы проверены. Повторного удаления строк нет."),
            ('Преобразование', 'MinMax рассчитан на всей очищенной таблице до разбиения. Сохранены коэффициенты девяти непрерывных кандидатов во входы и отдельные scaler трех целей. Состав входов моделей пока не утвержден. Угол 0/90 градусов закодирован как 0/1 с сохранением исходных категорий.'),
            ('Обратимость', f"Параметры сохранены в JSON и перечитаны. Максимальная ошибка восстановления: {ns['roundtrip_max_abs_error']:.3g} в единицах соответствующей колонки; допуск rtol=atol=1e-12 выполнен для всех колонок. Констант в этой таблице нет; их обработка проверена отдельным тестом."),
            ('Разбиение', f"Train: {ss['train_rows']}; test: {ss['test_rows']}. Доля test: {100*ss['test_fraction_actual']:.4f}%; задано 30%, размер округляется до целого. Shuffle=True, seed 42, без стратификации. 10-fold KFold задан только для train; validation: по 65 или 66 строк."),
            ('Границы оценки', 'Очистка и MinMax выполнены до split по согласованному плану. Возможное влияние на будущие оценки не измерялось. Test не используется для дальнейшего выбора моделей и параметров. Этот этап не содержит обучения моделей и метрик качества.'),
            ('Происхождение', f"Среда расчета: {environment}. Версии, входные хеши, индексы и проверки сохранены в JSON/CSV. Этот отчет относится к указанной среде; отдельная фактическая проверка Colab описывается в своем протоколе.")]
        y = .79
        for title, body in paragraphs:
            fig.text(.09, y, title, fontsize=11, weight='bold', va='top')
            wrapped = textwrap.fill(body, 87)
            fig.text(.09, y-.031, wrapped, fontsize=10, va='top', linespacing=1.3)
            y -= .058+.0185*(wrapped.count('\n')+1)
        pdf.savefig(fig); plt.close(fig)

        fig, ax = plt.subplots(figsize=(11.69, 8.27)); ax.axis('off')
        rows = []
        for i, c in enumerate(raw):
            v = ranges.loc[c]
            rows.append([f'F{i+1:02d}', textwrap.fill(SHORT[i], 25),
                         f"{v.raw_min:.6g}", f"{v.raw_max:.6g}",
                         f"{v.normalized_min:.6g}", f"{v.normalized_max:.6g}",
                         f"{errors.loc[c, 'max_abs_error']:.2g}"])
        table = ax.table(cellText=rows,
                         colLabels=['Код', 'Показатель', 'Мин. до', 'Макс. до', 'Мин. после', 'Макс. после', 'Ошибка обр.'],
                         colWidths=[.06, .30, .13, .13, .12, .12, .14], cellLoc='left',
                         bbox=[.015, .14, .97, .77])
        table.auto_set_font_size(False); table.set_fontsize(8.5)
        for (row, col), cell in table.get_celld().items():
            cell.set_edgecolor('#d6dde5')
            if row == 0: cell.set_facecolor('#dae6f1'); cell.set_text_props(weight='bold')
            elif row % 2 == 0: cell.set_facecolor('#f3f6f9')
        fig.suptitle('Диапазоны и проверка обратного преобразования', fontsize=15)
        fig.text(.055, .065, 'До: исходные единицы заголовков; после: безразмерные значения. F11: код категории, 0 градусов → 0; 90 градусов → 1.', fontsize=9)
        fig.text(.055, .035, 'Значения на границе [0, 1] проверены с допуском 1e-12; принудительное обрезание не применяется.', fontsize=9)
        pdf.savefig(fig); fig.savefig(figures/'normalization_ranges.png', dpi=140); plt.close(fig)

        cols = [c for c in raw if c != ANGLE]
        for start in range(0, len(cols), 3):
            fig, axes = plt.subplots(3, 2, figsize=(11.69, 8.27))
            for row, c in enumerate(cols[start:start+3]):
                j = list(raw.columns).index(c)
                a, b = axes[row]
                a.hist(raw[c], bins=30, color='#356b96', edgecolor='white')
                b.hist(scaled[c], bins=30, color='#d68145', edgecolor='white')
                a.set_xlabel(UNITS[j]); b.set_xlabel('Безразмерное значение')
                a.set_title(f'F{j+1:02d}. {SHORT[j]}: до', fontsize=10)
                b.set_title('После MinMax', fontsize=10)
                ymax = max(a.get_ylim()[1], b.get_ylim()[1])
                for ax in (a, b): ax.set_ylim(0, ymax); ax.set_ylabel('Строк')
            fig.suptitle('Распределения до и после нормализации: те же 936 строк', fontsize=14)
            fig.text(.05, .018, 'Изменяется масштаб показателя; преобразование не добавляет наблюдений и не является проверкой прогнозируемости.', fontsize=8)
            fig.tight_layout(rect=[.02, .045, .99, .95], h_pad=1.8)
            pdf.savefig(fig); fig.savefig(figures/f'normalization_{start//3+1:02d}.png', dpi=130); plt.close(fig)

        fig, axes = plt.subplots(1, 3, figsize=(11.69, 5.7))
        axes[0].bar(['Train', 'Test'], [ss['train_rows'], ss['test_rows']], color=['#356b96', '#d68145'])
        axes[0].set_title('Основное разбиение'); axes[0].set_ylabel('Строк')
        for container in axes[0].containers: axes[0].bar_label(container, fontsize=10)
        axes[0].set_ylim(0, ss['train_rows']*1.15)
        counts.set_index('angle_degrees')[['train_rows', 'test_rows']].rename(
            columns={'train_rows': 'Train', 'test_rows': 'Test'}).plot.bar(ax=axes[1], rot=0, color=['#356b96', '#d68145'])
        axes[1].set_title('Категории угла'); axes[1].set_xlabel('Градусы'); axes[1].set_ylabel('Строк')
        for container in axes[1].containers: axes[1].bar_label(container, fontsize=8)
        axes[1].set_ylim(0, 390)
        axes[2].bar(folds.validation_fold+1, folds.validation_rows, color='#356b96')
        axes[2].set_xticks(range(1, 11)); axes[2].set_ylim(0, 80)
        axes[2].set_title('Validation внутри train'); axes[2].set_xlabel('Блок CV'); axes[2].set_ylabel('Строк')
        fig.suptitle('655 обучающих и 281 отложенная строка; seed 42', fontsize=15)
        fig.text(.045, .025, 'Test не входит ни в один блок CV. Каждая обучающая строка один раз служит validation. Модели еще не обучались.', fontsize=9)
        fig.tight_layout(rect=[.015, .065, .99, .91])
        pdf.savefig(fig); fig.savefig(figures/'split_overview.png', dpi=140); plt.close(fig)
    print('PREPARATION_REPORT_OK', out/'Нормализация_и_разбиение.pdf')
    return out/'Нормализация_и_разбиение.pdf'


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument('--environment', choices=['local', 'colab'], default='local')
    args = parser.parse_args()
    run(args.root, args.environment)
