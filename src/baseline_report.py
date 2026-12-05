"""Проверенные таблицы и научные графики базовых моделей, без оценки test."""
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

from src.eda import SHORT
from src.baselines import MODELS

LABELS = {'modulus': 'Модуль при растяжении', 'strength': 'Прочность при растяжении',
          'ratio': 'Отношение матрица-наполнитель'}
MODEL_LABELS = {'dummy_mean': 'Dummy: среднее', 'dummy_median': 'Dummy: медиана', 'ridge': 'Ridge, alpha=1'}
COLORS = ['#7d8d9d', '#d0934f', '#356b96']


def run(root, environment='local'):
    if environment not in ('local', 'colab'): raise ValueError('Неизвестная среда')
    root = Path(root).resolve(); out = root/'artifacts/baselines'/environment
    cfg = json.loads((root/'config/baselines.json').read_text())
    summary = json.loads((out/'summary.json').read_text())
    metrics = pd.read_csv(out/'metrics.csv')
    cv = pd.read_csv(out/'cv_summary.csv')
    folds = pd.read_csv(out/'fold_metrics.csv')
    oof = pd.read_csv(out/'oof_predictions.csv', float_precision='round_trip')
    comparison = pd.read_csv(out/'ridge_vs_dummy.csv')
    diag = pd.read_csv(out/'target_diagnostics.csv')
    roles = pd.read_csv(out/'feature_roles.csv')
    figures = out/'figures'; figures.mkdir(exist_ok=True)
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 9,
                          'axes.spines.top': False, 'axes.spines.right': False, 'pdf.fonttype': 42})
    pdf_path = out/'Базовые_прогнозы.pdf'
    with PdfPages(pdf_path) as pdf:
        fig = plt.figure(figsize=(8.27,11.69))
        fig.text(.09,.93,'Входные признаки\nи базовые прогнозы',fontsize=22,weight='bold',va='top')
        sections = [
            ('Постановка', 'Пункт 14. Три отдельные задачи: модуль и прочность при растяжении, отношение компонентов. Для каждой сравниваются постоянный прогноз среднего, медианы и Ridge с alpha=1 и solver=svd. Подбор гиперпараметров здесь не выполняется.'),
            ('Вход', 'Зафиксированные 655 строк train, исходный порядок индексов и 10 блоков CV. Показатели уже нормализованы по согласованному порядку до split. Для двух конечных свойств 11 входов, для отношения 10. Обе колонки конечных свойств исключены из X всех задач.'),
            ('Контроль', 'OOF: каждая строка train прогнозируется ровно один раз моделью, обученной без этой строки. Проверены хеши входов, целевые колонки, блоки и сохраненные параметры. Отложенные 281 строка не используются для обучения моделей или расчета метрик этого этапа.'),
            ('Критерий', 'Ridge должен снизить среднюю RMSE по блокам против обеих Dummy, снизить RMSE общего OOF-прогноза против Dummy со средним и выиграть у него не менее 7 из 10 блоков. Это рабочий критерий устойчивости, не проверка статистической значимости.'),
            ('Результат', 'В трех задачах критерий устойчивого преимущества Ridge не выполнен. Числа приведены далее в исходных единицах; MAPE в процентах. Низкий R2 не доказывает независимости признаков или синтетического происхождения.'),
            ('Ограничения', 'Доступность входов принята для учебной постановки, но не подтверждена для производства по каждой колонке. Смысл отдельного модуля упругости требует уточнения. Общая предобработка до split ограничивает независимость CV.'),
            ('Происхождение', f"Среда: {environment}. Версии, хеши, OOF, ошибки, модели и таблицы сохранены рядом. Этот отчет относится к указанной среде; отдельный запуск Colab подтверждается своим протоколом.")]
        y=.80
        for title, body in sections:
            fig.text(.09,y,title,fontsize=11,weight='bold',va='top')
            text=textwrap.fill(body,87)
            fig.text(.09,y-.03,text,fontsize=9.5,va='top',linespacing=1.3)
            y-=.052+.017*(text.count('\n')+1)
        pdf.savefig(fig);plt.close(fig)

        fig, ax=plt.subplots(figsize=(11.69,8.27));ax.axis('off')
        columns=roles[roles.task.eq('modulus')]['column'].tolist()
        rows=[]
        for i,c in enumerate(columns):
            row=[f'F{i+1:02d}',textwrap.fill(SHORT[i],30)]
            for task in ['modulus','strength','ratio']:
                role=roles.loc[roles.task.eq(task)&roles.column.eq(c),'role'].iloc[0]
                row.append({'input':'Вход','target':'Цель','excluded_final_property':'Исключено'}[role])
            rows.append(row)
        table=ax.table(cellText=rows,colLabels=['Код','Показатель','Модуль: 11 входов','Прочность: 11','Отношение: 10'],
                       cellLoc='left',colWidths=[.06,.39,.19,.18,.18],bbox=[.02,.14,.96,.78])
        table.auto_set_font_size(False);table.set_fontsize(9)
        for (row,col),cell in table.get_celld().items():
            cell.set_edgecolor('#d6dde5')
            if row==0:cell.set_facecolor('#dce7f1');cell.set_text_props(weight='bold')
            elif row%2==0:cell.set_facecolor('#f3f6f9')
        fig.suptitle('Зафиксированные входы для трех отдельных задач',fontsize=15)
        fig.text(.05,.065,'Индекс строки не входит в X. F03: объект измерения и доступность до изготовления не подтверждены; принят как учебный вход.',fontsize=9)
        fig.text(.05,.035,'Никаких производных целевых свойств, дополнительных физических признаков или отбора по результатам test здесь нет.',fontsize=9)
        pdf.savefig(fig);plt.close(fig)

        fig,ax=plt.subplots(figsize=(11.69,8.27));ax.axis('off');rows=[]
        for task in ['modulus','strength','ratio']:
            for model in MODELS:
                pooled=metrics.loc[metrics.task.eq(task)&metrics.model.eq(model)&metrics.scope.eq('oof_pooled')].iloc[0]
                apparent=metrics.loc[metrics.task.eq(task)&metrics.model.eq(model)&metrics.scope.eq('train_apparent')].iloc[0]
                c=cv.loc[cv.task.eq(task)&cv.model.eq(model)].iloc[0]
                rows.append([textwrap.fill(LABELS[task],21),MODEL_LABELS[model],f'{apparent.rmse:.5g}',
                             f'{c.rmse_mean:.5g} ± {c.rmse_std_ddof1:.3g}',f'{pooled.rmse:.5g}',
                             f'{pooled.mae:.5g}',f'{pooled.r2:.5f}',f'{pooled.mape_percent:.3f}'])
        table=ax.table(cellText=rows,colLabels=['Задача','Модель','Train RMSE','CV RMSE: среднее ± SD','OOF RMSE','OOF MAE','OOF R²','MAPE, %'],
                       cellLoc='left',colWidths=[.20,.16,.11,.22,.12,.11,.10,.10],bbox=[.01,.17,.98,.72])
        table.auto_set_font_size(False);table.set_fontsize(8.1)
        for (row,col),cell in table.get_celld().items():
            cell.set_edgecolor('#d6dde5')
            if row==0:cell.set_facecolor('#dce7f1');cell.set_text_props(weight='bold')
            elif (row-1)//3%2==0:cell.set_facecolor('#f3f6f9')
        fig.suptitle('Результаты на train и перекрестной проверке',fontsize=15)
        fig.text(.045,.095,'RMSE и MAE: ГПа для модуля, МПа для прочности, исходная единица отношения для третьей задачи. R² безразмерен.',fontsize=9)
        fig.text(.045,.065,'CV: среднее и выборочное SD 10 блоков. OOF: метрика на объединенных прогнозах 655 строк; это разные агрегирования.',fontsize=9)
        fig.text(.045,.035,'Train: оптимистичная оценка на строках обучения. Test не оценивался. SD блоков не является доверительным интервалом.',fontsize=9)
        pdf.savefig(fig);plt.close(fig)

        fig,axes=plt.subplots(1,3,figsize=(11.69,5.5))
        for ax,task in zip(axes,['modulus','strength','ratio']):
            rows=metrics[metrics.task.eq(task)&metrics.scope.eq('oof_pooled')].set_index('model').loc[MODELS]
            ax.bar(['Среднее','Медиана','Ridge'],rows.r2,color=COLORS)
            ax.axhline(0,color='#333',linewidth=.8)
            ax.set_title(LABELS[task],fontsize=10);ax.set_ylabel('R² общего OOF-прогноза')
            for i,v in enumerate(rows.r2):ax.text(i,v-.001,f'{v:.4f}',ha='center',va='top',fontsize=9)
            ax.set_ylim(min(rows.r2)*1.4-.002,.004)
        fig.suptitle('Базовые модели: OOF R² на 655 строках train',fontsize=15)
        fig.text(.04,.025,'Отрицательный R² относится к этой проверке; он не доказывает отсутствия зависимостей. Отложенный test не использован.',fontsize=9)
        fig.tight_layout(rect=[.015,.07,.99,.91]);pdf.savefig(fig);fig.savefig(figures/'baseline_comparison.png',dpi=140);plt.close(fig)

        for task in ['modulus','strength','ratio']:
            fig,axes=plt.subplots(1,3,figsize=(11.69,6.0))
            truth=oof[task+'__true'];pred=oof[task+'__ridge'];base=oof[task+'__dummy_mean']
            ax=axes[0];ax.scatter(truth,base,s=10,alpha=.35,color=COLORS[0],label='Dummy: среднее')
            ax.scatter(truth,pred,s=11,alpha=.45,color=COLORS[2],label='Ridge')
            lower=min(truth.min(),pred.min(),base.min());upper=max(truth.max(),pred.max(),base.max())
            ax.plot([lower,upper],[lower,upper],color='#777',linestyle='--',linewidth=1)
            ax.set_xlabel('Фактическое значение');ax.set_ylabel('OOF-прогноз');ax.set_title('Истинное и прогноз');ax.legend(fontsize=8)
            f=folds[folds.task.eq(task)].pivot(index='fold',columns='model',values='rmse')
            delta=f.dummy_mean-f.ridge;ax=axes[1]
            ax.bar(np.arange(1,11),delta,color=['#56875a' if v>0 else '#b8684a' for v in delta])
            ax.axhline(0,color='#444',linewidth=.8);ax.set_xticks(range(1,11));ax.set_xlabel('Блок CV')
            ax.set_ylabel('RMSE Dummy минус RMSE Ridge');ax.set_title('Положительное: Ridge лучше',fontsize=10)
            ax=axes[2];ax.hist(base-truth,bins=25,histtype='step',linewidth=1.3,color=COLORS[0],label='Dummy: среднее')
            ax.hist(pred-truth,bins=25,alpha=.5,color=COLORS[2],label='Ridge');ax.axvline(0,color='#444',linewidth=.8)
            ax.set_xlabel('Ошибка: прогноз минус факт');ax.set_ylabel('Строк');ax.set_title('Ошибки OOF');ax.legend(fontsize=8)
            c=comparison[comparison.task.eq(task)].iloc[0];d=diag[diag.task.eq(task)].iloc[0]
            fig.suptitle(LABELS[task]+': проверка базового прогноза',fontsize=15)
            footer=f'Ridge выиграл {int(c.ridge_fold_wins_vs_mean)} из 10 блоков. Критерий преимущества не выполнен. Разброс цели / |среднее|: {d.relative_std_percent:.2f}%.'
            fig.text(.04,.07,footer,fontsize=9)
            fig.text(.04,.035,'Небольшая относительная ошибка возможна и у постоянного прогноза. Единицы показателя исходные; test не оценивался.',fontsize=9)
            fig.tight_layout(rect=[.01,.12,.99,.91]);pdf.savefig(fig);fig.savefig(figures/('baseline_'+task+'.png'),dpi=140);plt.close(fig)
    print('BASELINE_REPORT_OK',pdf_path)
    return pdf_path


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[1])
    parser.add_argument('--environment',choices=['local','colab'],default='local')
    args=parser.parse_args();run(args.root,args.environment)
