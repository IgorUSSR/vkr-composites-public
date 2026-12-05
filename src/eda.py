"""Разведочный анализ исходной таблицы без очистки и масштабирования."""
from pathlib import Path
from itertools import combinations
import argparse
import hashlib
import importlib.metadata
import json
import platform
import textwrap

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

from src.data_contract import read_source, BP_COLUMNS, NUP_COLUMNS, quality

ANGLE = 'Угол нашивки, град'
SHORT = ['Отношение матрица/наполнитель', 'Плотность', 'Исходный модуль упругости',
         'Количество отвердителя', 'Эпоксидные группы', 'Температура вспышки',
         'Поверхностная плотность', 'Модуль при растяжении', 'Прочность при растяжении',
         'Потребление смолы', 'Угол нашивки', 'Шаг нашивки', 'Плотность нашивки']
UNITS = ['основа отношения не установлена', 'кг/м³', 'ГПа', 'м.%: база не установлена',
         '%: определение не уточнено', '°C: прочтение заголовка', 'г/м²', 'ГПа', 'МПа',
         'г/м²', 'градусы', 'единица не указана', 'единица не указана']


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_joined(root):
    root = Path(root)
    expected = json.loads((root/'config/source_hashes.json').read_text())
    bp = read_source(root/'data/raw/X_bp.xlsx', BP_COLUMNS, expected['X_bp.xlsx'])
    nu = read_source(root/'data/raw/X_nup.xlsx', NUP_COLUMNS, expected['X_nup.xlsx'])
    frame = bp.join(nu, how='inner', sort=False, validate='one_to_one')
    if frame.shape != (1023, 13) or not np.isfinite(frame.to_numpy()).all():
        raise ValueError('Неожиданная структура или нечисловые конечные значения')
    return frame


def iqr_candidates(frame, coefficient=1.5):
    """Строгие границы. Маска маркирует ячейки, но не удаляет строки."""
    q1, q3 = frame.quantile(.25), frame.quantile(.75)
    iqr = q3-q1
    lower, upper = q1-coefficient*iqr, q3+coefficient*iqr
    mask = frame.lt(lower, axis='columns') | frame.gt(upper, axis='columns')
    bounds = pd.DataFrame({'q1': q1, 'q3': q3, 'iqr': iqr,
                           'lower': lower, 'upper': upper,
                           'candidate_cells': mask.sum(),
                           'apply_to_cleaning': ['решение не принято']*len(q1)})
    bounds.index = bounds.index.copy().rename('column')
    return bounds, mask


def descriptive(frame):
    s = frame.describe(percentiles=[.25, .5, .75]).T.rename(
        columns={'50%': 'median', '25%': 'q1', '75%': 'q3'})
    s['missing'] = frame.isna().sum()
    s['unique'] = frame.nunique()
    s['zero_count'] = frame.eq(0).sum()
    s['negative_count'] = frame.lt(0).sum()
    s.index = s.index.copy().rename('column')
    return s


def repetition_summary(frame):
    rows = []
    for col in frame:
        s = frame[col]
        sizes = s.groupby(s.ne(s.shift()).cumsum()).size()
        rows.append({'column': col, 'unique': int(s.nunique()),
                     'most_frequent_count': int(s.value_counts().iloc[0]),
                     'longest_equal_run': int(sizes.max())})
    return pd.DataFrame(rows)


def table_page(pdf, title, cells, labels, widths=None, note=''):
    fig, ax = plt.subplots(figsize=(8.27, 11.69))
    ax.axis('off')
    fig.suptitle(title, fontsize=15, x=.075, ha='left', y=.95)
    table = ax.table(cellText=cells, colLabels=labels, cellLoc='left',
                     colWidths=widths, loc='upper center', bbox=[0, .15, 1, .78])
    table.auto_set_font_size(False)
    table.set_fontsize(8)
    for (row, col), cell in table.get_celld().items():
        cell.set_edgecolor('#d5dce4')
        if row == 0:
            cell.set_facecolor('#dce8f3')
            cell.set_text_props(weight='bold')
        elif row % 2 == 0:
            cell.set_facecolor('#f4f6f8')
    fig.text(.075, .10, textwrap.fill(note, 100), fontsize=9, va='top')
    fig.subplots_adjust(left=.075, right=.95, top=.90, bottom=.06)
    pdf.savefig(fig)
    plt.close(fig)


def figure_page(pdf, fig, png_dir, name, title):
    fig.suptitle(title, fontsize=13, y=.975)
    fig.text(.06, .018, 'Исходные 1023 строки. Очистка и нормализация не выполнялись.', fontsize=8)
    fig.tight_layout(rect=[.035, .045, .98, .94], h_pad=2.8, w_pad=2)
    pdf.savefig(fig, dpi=120)
    fig.savefig(png_dir/(name+'.png'), dpi=100)
    plt.close(fig)


def run(root, environment='local', output=None):
    if environment not in ('local', 'colab'):
        raise ValueError('Среда должна быть local или colab')
    root = Path(root).resolve()
    out = Path(output).resolve() if output else root/'artifacts/eda'/environment
    out.mkdir(parents=True, exist_ok=True)
    png = out/'figures'
    png.mkdir(exist_ok=True)
    original_hashes = {p.name: digest(p) for p in (root/'data/raw').glob('*.xlsx')}
    d = load_joined(root)
    original = d.copy(deep=True)
    cols = list(d.columns)
    codes = {c: f'F{i+1:02d}' for i, c in enumerate(cols)}
    stat = descriptive(d)
    bounds, mask = iqr_candidates(d)
    pearson, spearman = d.corr(method='pearson'), d.corr(method='spearman')
    pairs = pd.DataFrame([{'x': a, 'y': b, 'pearson': pearson.loc[a,b],
                           'spearman': spearman.loc[a,b], 'n': len(d)}
                          for a,b in combinations(cols, 2)])
    pairs['abs_pearson'] = pairs.pearson.abs()
    pairs['abs_spearman'] = pairs.spearman.abs()
    pairs = pairs.sort_values('abs_pearson', ascending=False)
    flagged = []
    for col in cols:
        for idx, value in d.loc[mask[col], col].items():
            flagged.append({'source_index': int(idx), 'column': col, 'value': value,
                            'lower': bounds.loc[col,'lower'], 'upper': bounds.loc[col,'upper']})
    candidate_rows = pd.DataFrame({'source_index': d.index[mask.any(axis=1)]})
    candidate_rows['candidate_count'] = mask.loc[candidate_rows.source_index].sum(axis=1).to_numpy()
    candidate_rows['columns'] = ['; '.join(mask.columns[mask.loc[i]]) for i in candidate_rows.source_index]
    angle_counts = d[ANGLE].value_counts().sort_index().rename_axis('angle_degrees').rename('rows').reset_index()
    repeats = repetition_summary(d)
    dictionary = pd.DataFrame({'code': list(codes.values()), 'column': cols,
                                'short_label': SHORT, 'unit_note': UNITS})
    tables = {'descriptive_statistics.csv': stat, 'iqr_bounds.csv': bounds,
              'iqr_cell_mask.csv': mask, 'pearson.csv': pearson, 'spearman.csv': spearman,
              'correlation_pairs.csv': pairs, 'iqr_candidates.csv': pd.DataFrame(flagged),
              'candidate_rows.csv': candidate_rows, 'angle_counts.csv': angle_counts,
              'repetition_summary.csv': repeats, 'column_codes.csv': dictionary}
    for filename, frame in tables.items():
        frame.to_csv(out/filename, index=filename in {
            'descriptive_statistics.csv','iqr_bounds.csv','iqr_cell_mask.csv','pearson.csv','spearman.csv'})
    n_cells, n_rows = int(mask.to_numpy().sum()), int(mask.any(axis=1).sum())
    maxp = pairs.iloc[0]
    maxs = pairs.loc[pairs.abs_spearman.idxmax()]
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 9,
                          'axes.spines.top': False, 'axes.spines.right': False,
                          'pdf.fonttype': 42})
    pdf_path = out/'Разведочный_анализ.pdf'
    with PdfPages(pdf_path, metadata={'Title': 'Разведочный анализ исходного датасета',
                                      'Author': 'ВКР Data Science PRO'}) as pdf:
        fig = plt.figure(figsize=(8.27,11.69))
        fig.text(.09,.92,'Разведочный анализ\nисходного датасета',fontsize=22,weight='bold',va='top')
        sections = [
            ('Постановка', 'Пункт 9 рабочего списка; этап 1 плана 6.0. Описать распределения и зависимости, отметить статистические крайности и наблюдения для дальнейшего исследования структуры данных.'),
            ('Вход', 'Исходные X_bp.xlsx и X_nup.xlsx. INNER JOIN по исходному индексу: 1023 строки и 13 показателей. Номер строки не является признаком модели.'),
            ('Выполнено', f'Статистики всех показателей, 13 гистограмм и диаграмм размаха, 78 попарных диаграмм, корреляции Pearson/Spearman, частоты угла, графики по индексу. IQR: {n_cells} отмеченных ячеек в {n_rows} строках.'),
            ('Границы выводов', 'Графики и корреляции описывают наблюдаемую таблицу. Они не доказывают независимость, причинность, физическую ошибочность или синтетическое происхождение. IQR не является физическим нормативом.'),
            ('Проверка и среда', f'Выполнено: {environment}. Код не удаляет строки и не изменяет значения. Нет обучения моделей, CV и тестовых метрик. Random state не используется: семплирования нет. Этот отчет не подтверждает отдельный запуск Colab.'),
            ('Чтение отчета', 'Далее приведены словарь кодов, статистики и графики. F01-F13 однозначно соответствуют колонкам. Полные численные таблицы и список кандидатов сохранены в CSV рядом с отчетом.')]
        y=.78
        for heading, body in sections:
            fig.text(.09,y,heading,fontsize=12,weight='bold',va='top')
            wrapped=textwrap.fill(body,88)
            fig.text(.09,y-.035,wrapped,fontsize=10,va='top',linespacing=1.4)
            y-= .055 + .019*(wrapped.count('\n')+1)
        pdf.savefig(fig); plt.close(fig)
        table_page(pdf,'Коды и единицы показателей',
            [[codes[c], textwrap.fill(c,33), textwrap.fill(UNITS[i],21)] for i,c in enumerate(cols)],
            ['Код','Название исходной колонки','Единица / ограничение'],[.09,.57,.34],
            'Единицы взяты из заголовков. Подробные неустановленные определения описаны в docs/Словарь_показателей.md. Нормативные физические пределы не вводились.')
        for title, keys in [('Положение и диапазон значений',['mean','median','min','max']),
                             ('Разброс и кандидаты в выбросы',['std','q1','q3'])]:
            cells=[]
            for c in cols:
                row=[codes[c]]+[f'{stat.loc[c,k]:.5g}' for k in keys]
                if len(keys)==3:row+=[str(int(bounds.loc[c,'candidate_cells']))]
                cells.append(row)
            labels=['Код']+(['Среднее','Медиана','Минимум','Максимум'] if len(keys)==4 else ['Станд. откл.','Q1','Q3','IQR-ячейки'])
            table_page(pdf,title,cells,labels,note=f'Для каждой колонки n=1023; пропуски отсутствуют. Стандартное отклонение выборочное (ddof=1). IQR: строгие границы Q1 - 1,5 IQR и Q3 + 1,5 IQR. Всего {n_cells} ячейки в {n_rows} строках; строки не удалены.')
        for i,c in enumerate(cols):
            fig,axs=plt.subplots(2,1,figsize=(8.27,11.69),gridspec_kw={'height_ratios':[2,1]})
            if c==ANGLE:
                axs[0].bar(angle_counts.angle_degrees.astype(str),angle_counts.rows,color='#356b96')
                for k,v in enumerate(angle_counts.rows):axs[0].text(k,v+5,str(v),ha='center')
                axs[0].set_xlabel('Угол, градусы (категории)')
            else:
                axs[0].hist(d[c],bins=30,color='#356b96',edgecolor='white')
                axs[0].axvline(stat.loc[c,'mean'],color='#b24c39',label='Среднее')
                axs[0].axvline(stat.loc[c,'median'],color='#52915a',linestyle='--',label='Медиана')
                axs[0].legend()
                axs[0].set_xlabel(UNITS[i])
            axs[0].set_ylabel('Количество строк')
            axs[0].set_title('Распределение исходных значений')
            axs[1].boxplot(d[c],orientation='horizontal',whis=1.5,
                           flierprops={'marker':'.','markersize':4,'markerfacecolor':'#b24c39'})
            axs[1].set_yticks([]);axs[1].set_xlabel(UNITS[i]);axs[1].set_title('Диаграмма размаха, коэффициент 1,5')
            axs[1].text(0,-.29,f"IQR-кандидаты: {int(bounds.loc[c,'candidate_cells'])}; уникальных значений: {int(stat.loc[c,'unique'])}",transform=axs[1].transAxes)
            figure_page(pdf,fig,png,f'feature_{i+1:02d}',f'{codes[c]}. '+textwrap.fill(c,55))
        for method,matrix in [('Pearson',pearson),('Spearman',spearman)]:
            fig,ax=plt.subplots(figsize=(8.27,11.69))
            im=ax.imshow(matrix,vmin=-1,vmax=1,cmap='RdBu_r')
            ax.set_xticks(range(13),list(codes.values()),rotation=45)
            ax.set_yticks(range(13),list(codes.values()))
            for i in range(13):
                for j in range(13):ax.text(j,i,f'{matrix.iloc[i,j]:.2f}',ha='center',va='center',fontsize=6.5,color='white' if abs(matrix.iloc[i,j])>.65 else 'black')
            fig.colorbar(im,ax=ax,fraction=.045,pad=.04,shrink=.6)
            figure_page(pdf,fig,png,'correlation_'+method.lower(),'Корреляции '+method+'; расшифровка кодов на стр. 2')
        all_pairs=list(combinations(cols,2))
        for start in range(0,len(all_pairs),12):
            fig,axs=plt.subplots(4,3,figsize=(8.27,11.69))
            for ax in axs.flat:ax.set_visible(False)
            for ax,(a,b) in zip(axs.flat,all_pairs[start:start+12]):
                ax.set_visible(True)
                ax.scatter(d[a],d[b],s=3,alpha=.25,c='#356b96',rasterized=True)
                ax.set_xlabel(codes[a]);ax.set_ylabel(codes[b]);ax.tick_params(labelsize=6)
                ax.set_title(f'r={pearson.loc[a,b]:.3f}; ρ={spearman.loc[a,b]:.3f}',fontsize=8)
            figure_page(pdf,fig,png,f'pairs_{start//12+1:02d}',f'Попарные зависимости {start+1}-{min(start+12,78)} из 78; коды на стр. 2')
        for start in range(0,13,4):
            fig,axs=plt.subplots(4,2,figsize=(8.27,11.69))
            for ax in axs.flat:ax.set_visible(False)
            for row,c in enumerate(cols[start:start+4]):
                for side,frame in enumerate([d,d.iloc[:60]]):
                    ax=axs[row,side];ax.set_visible(True)
                    ax.scatter(frame.index,frame[c],s=3,alpha=.5,color='#356b96',rasterized=True)
                    ax.set_xlabel('Исходный индекс');ax.set_ylabel(codes[c])
                    ax.set_title(codes[c]+': '+('все строки' if side==0 else 'первые 60 строк'),fontsize=9)
                    ax.tick_params(labelsize=7)
            figure_page(pdf,fig,png,f'index_{start//4+1:02d}','Значения по исходному индексу; индекс не является временем')
    # Все проверки выполняются до объявления завершения этапа.
    pd.testing.assert_frame_equal(d,original,check_exact=True)
    assert original_hashes=={p.name:digest(p) for p in (root/'data/raw').glob('*.xlsx')}
    assert len(pairs)==78 and len(candidate_rows)==n_rows and len(flagged)==n_cells
    assert set(candidate_rows.source_index)==set(d.index[mask.any(axis=1)])
    assert int(angle_counts.rows.sum())==len(d)
    for matrix in (pearson,spearman):
        np.testing.assert_allclose(matrix,matrix.T)
        np.testing.assert_allclose(np.diag(matrix),np.ones(13))
    summary={'environment':environment,'rows':len(d),'columns':len(cols),
        'quality':quality(d),'iqr_coefficient':1.5,'iqr_comparison':'strict < lower or > upper',
        'candidate_cells':n_cells,'candidate_rows':n_rows,'rows_removed':0,'scaled':False,
        'models_trained':False,'pair_count':len(pairs),
        'angle_counts':{str(int(x)):int(y) for x,y in angle_counts.itertuples(index=False,name=None)},
        'max_abs_pearson':{'x':maxp.x,'y':maxp.y,'value':float(maxp.pearson)},
        'max_abs_spearman':{'x':maxs.x,'y':maxs.y,'value':float(maxs.spearman)},
        'source_sha256':original_hashes,'python':platform.python_version(),
        'versions':{p:importlib.metadata.version(p) for p in ['numpy','pandas','matplotlib','scipy','openpyxl']},
        'checks':'input hashes, exact dataframe invariance, candidate coverage, 78 unique pairs, correlations symmetry, angle coverage: passed',
        'prior_exposure':'Вся исходная таблица просмотрена; будущий test не объявляется полностью независимым.',
        'random_state':None,'reason_no_random_state':'Детерминированный описательный анализ всех строк; семплирование не выполняется.'}
    paragraphs=[
        f'# Разведочный анализ: результаты\n\nВыполнено: {environment}. Исходная таблица: {len(d)} строки, {len(cols)} показателей. Строки и значения сохранены.',
        f'## Качество и распределения\n\nПропусков, бесконечностей и полных дубликатов нет. Угол нашивки имеет частоты: {summary["angle_counts"]}. Все 13 распределений и диаграмм размаха представлены в PDF. Средние, медианы, стандартные отклонения и квартили сохранены в descriptive_statistics.csv.',
        f'## Кандидаты в выбросы\n\nПри коэффициенте IQR 1,5 и строгих сравнениях отмечены {n_cells} ячейки в {n_rows} строках ({100*n_rows/len(d):.2f}% строк). Это кандидаты для следующего этапа, не удаленные строки и не подтвержденные физические ошибки. Угол проверен описательно; правила будущего исключения утверждаются отдельно.',
        f'## Попарные связи\n\nПроверены все 78 пар. Наибольшая абсолютная корреляция Pearson: {maxp.pearson:.4f} для «{maxp.x}» и «{maxp.y}». Наибольшая абсолютная корреляция Spearman: {maxs.spearman:.4f} для «{maxs.x}» и «{maxs.y}». Это описательные оценки без проверки значимости и корректировки множественных сравнений. Малые корреляции не доказывают независимость и не исключают нелинейных или групповых зависимостей.',
        '## Порядок записей\n\nДля всех колонок построены графики по исходному индексу и увеличенные фрагменты первых 60 строк. Сохранены частоты повторений и максимальные длины серий одинаковых значений. Индекс не трактуется как время. Кандидаты границ сегментов здесь не оцениваются; свойства порядка требуют отдельного исследования.',
        '## Следующие решения\n\nНа этапе очистки требуется утвердить проверяемые колонки и обработку дискретного угла, сохранить причины исключений. Спорные единицы и определения остаются ограничениями. Статистические крайности и повторения не доказывают синтетическое происхождение. Исследование генератора выполняется отдельно на исходных данных.',
        '## Воспроизводимость\n\nМодуль: src/eda.py; блокнот: notebooks/01_Разведочный_анализ.ipynb. Baseline, train/test и CV неприменимы к этому описательному этапу; новые выборки не создавались. Отдельное выполнение в Colab данным локальным отчетом не подтверждается. Полные CSV и PDF сохраняются в artifacts/eda/<среда>/.']
    (out/'Выводы_разведочного_анализа.md').write_text('\n\n'.join(paragraphs)+'\n',encoding='utf-8')
    summary['artifact_sha256']={p.name:digest(p) for p in sorted(out.iterdir()) if p.is_file() and p.name!='summary.json'}
    (out/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(summary,ensure_ascii=False,indent=2))
    print('EDA_OK: исходные строки сохранены; очистка и обучение не выполнялись')
    return summary


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[1])
    ap.add_argument('--environment',choices=['local','colab'],default='local')
    args=ap.parse_args()
    run(args.root,args.environment)
