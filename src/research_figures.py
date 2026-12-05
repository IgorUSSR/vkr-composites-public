"""Рисунки для анализа структуры, генератора и отложенной оценки."""

from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.data_contract import BP_COLUMNS, NUP_COLUMNS, TARGETS
from src.eda import load_joined
from src.generator import cdf
from src.physics_features import read_json


def run(root):
    out=root/'artifacts/research_18_24/local'
    figures=root/'artifacts/research_18_24/figures'
    figures.mkdir(exist_ok=True)
    plt.rcParams.update({'axes.spines.top':False,'axes.spines.right':False,'font.size':10})
    raw=load_joined(root).sort_index()
    scan=pd.read_csv(out/'19_structure/scan.csv')
    fig,axs=plt.subplots(1,2,figsize=(11,4.2),layout='constrained')
    axs[0].plot(scan.right_first_id,scan.score,color='#276386')
    for cut in (23,40):
        axs[0].axvline(cut,color='#aa4e26',linestyle='--')
    axs[0].text(85,31,'23 и 40',color='#aa4e26',va='center')
    axs[0].set(xlabel='Индекс первой строки правого сегмента',ylabel='Статистика поиска',title='Поиск изменений по порядку строк')
    codes=[BP_COLUMNS[1],BP_COLUMNS[6],BP_COLUMNS[9],NUP_COLUMNS[1],NUP_COLUMNS[2]]
    labels=['Объемная плотность','Поверхностная плотность','Потребление смолы','Шаг нашивки','Плотность нашивки']
    a=raw[codes].iloc[:80].to_numpy().T
    axs[1].imshow(np.isclose(a,np.round(a),rtol=0,atol=1e-9),aspect='auto',cmap='Blues',vmin=0,vmax=1)
    axs[1].set_yticks(range(len(labels)),labels)
    axs[1].set(xlabel='Исходный индекс',title='Целые значения (синие), первые 80 строк')
    for cut in (23,40):
        axs[1].axvline(cut-.5,color='#aa4e26',linestyle='--',linewidth=1)
    fig.savefig(figures/'Структура_и_точность.png',dpi=165)
    plt.close(fig)

    fig,axes=plt.subplots(1,3,figsize=(11,3.8),layout='constrained')
    pairs=[(BP_COLUMNS[2],TARGETS[0],'Исходный модуль, ГПа','Модуль при растяжении, ГПа'),
           (BP_COLUMNS[1],TARGETS[1],'Плотность, кг/м³','Прочность, МПа'),
           (BP_COLUMNS[9],TARGETS[2],'Потребление смолы, г/м²','Отношение компонентов')]
    for ax,(x,y,xlabel,ylabel) in zip(axes,pairs):
        ax.scatter(raw.loc[40:,x],raw.loc[40:,y],s=8,alpha=.20,color='#276386',label='983 строки с 40')
        ax.scatter(raw.loc[:39,x],raw.loc[:39,y],s=12,alpha=.85,color='#aa4e26',label='Первые 40')
        ax.set(xlabel=xlabel,ylabel=ylabel)
    axes[0].legend(fontsize=8,loc='best')
    fig.savefig(figures/'Совместные_распределения.png',dpi=165)
    plt.close(fig)

    specs=read_json(out/'22_generator/generator_parameters.json')
    split=pd.read_csv(out/'22_generator/generator_split.csv')
    check=raw.loc[split.loc[split.role.eq('check'),'source_index']]
    qq=pd.read_csv(out/'22_generator/qq_quantiles.csv')
    fig,axs=plt.subplots(2,3,figsize=(11,6.7),layout='constrained')
    for j,(col,label) in enumerate([(BP_COLUMNS[6],'Поверхностная плотность'),(TARGETS[0],'Модуль при растяжении'),(TARGETS[1],'Прочность')]):
        x=np.sort(check[col])
        ax=axs[0,j]
        ax.step(x,np.arange(1,len(x)+1)/len(x),where='post',label='Проверочные строки',color='#276386')
        ax.plot(x,cdf(x,specs[col]),label='Модель распределения',color='#aa4e26')
        ax.set(title=label,xlabel='Исходное значение',ylabel='Накопленная доля')
        if j==0: ax.legend(fontsize=8)
        ax=axs[1,j]
        q=qq[qq.column.eq(col)]
        ax.scatter(q.fitted,q.observed,s=22,color='#276386')
        lo,hi=min(q.fitted.min(),q.observed.min()),max(q.fitted.max(),q.observed.max())
        ax.plot([lo,hi],[lo,hi],linestyle='--',color='#666666')
        ax.set(xlabel='Квантиль модели',ylabel='Квантиль проверки')
    fig.savefig(figures/'Проверка_распределений.png',dpi=165)
    plt.close(fig)

    p=pd.read_csv(out/'24_evaluation/predictions.csv')
    p=p[p.scope.eq('test')&p.selected_by_cv]
    fig,axs=plt.subplots(2,3,figsize=(11,6.7),layout='constrained')
    for j,(task,label,unit) in enumerate([('modulus','Модуль: среднее','ГПа'),
                                         ('strength','Прочность: ExtraTrees','МПа'),
                                         ('ratio','Отношение: медиана','исх. ед.')]):
        z=p[p.task.eq(task)]
        lo=min(z.actual.min(),z.prediction.min());hi=max(z.actual.max(),z.prediction.max())
        axs[0,j].scatter(z.actual,z.prediction,s=10,alpha=.38,color='#276386')
        axs[0,j].plot([lo,hi],[lo,hi],linestyle='--',color='#666666')
        axs[0,j].set(xlabel=f'Измерение, {unit}',ylabel=f'Прогноз, {unit}',title=label)
        axs[1,j].scatter(z.actual,z.residual,s=10,alpha=.38,color='#276386')
        axs[1,j].axhline(0,linestyle='--',color='#666666')
        axs[1,j].set(xlabel=f'Измерение, {unit}',ylabel=f'Измерение минус прогноз, {unit}')
    fig.savefig(figures/'Прогнозы_и_остатки_test.png',dpi=165)
    plt.close(fig)


if __name__=='__main__':
    run(Path.cwd())
