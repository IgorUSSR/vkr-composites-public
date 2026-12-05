#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Производные таблицы, графики и манифест для аудита. Не затрагивает исходники."""
import argparse,csv,sys,hashlib,json,math,platform
from pathlib import Path
from scipy.stats import binomtest
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def load(f):
 with open(f,encoding='utf-8-sig',newline='') as a:return list(csv.DictReader(a))
def out(f,rr):
 with open(f,'w',encoding='utf-8-sig',newline='') as a:
  w=csv.DictWriter(a,fieldnames=list(rr[0]));w.writeheader();w.writerows(rr)
def main():
 parser=argparse.ArgumentParser();parser.add_argument('--input-dir',type=Path,default=None);parser.add_argument('--output-dir',type=Path,default=None)
 args=parser.parse_args()
 root=Path(__file__).resolve().parents[1];target=args.output_dir or root;originals=args.input_dir or root/'input'
 r=target/'results';fig=target/'figures';fig.mkdir(exist_ok=True)
 cuts=load(r/'DS04_проверка_границ.csv');rows=[]
 for q in cuts:
  n=int(q['n_early']); m=int(q['n_late']); a=round(float(q['early_rate'])*n); b=round(float(q['late_rate'])*m)
  ci1=binomtest(a,n).proportion_ci(.95,method='exact');ci2=binomtest(b,m).proportion_ci(.95,method='exact')
  rows.append({'table':q['table'],'column':q['column'],'marker':q['marker'],'cut':q['cut'],'n_early':n,'hits_early':a,
       'early_fraction':a/n,'early_ci_low':ci1.low,'early_ci_high':ci1.high,'n_late':m,'hits_late':b,
       'late_fraction':b/m,'late_ci_low':ci2.low,'late_ci_high':ci2.high,
       'note':'точные биномиальные границы условны на выбранный сегмент; не корректируют поиск границ'})
 out(r/'DS04_интервалы_долей.csv',rows)
 from run_trace import read_xlsx_ooxml
 nup,_,_,_=read_xlsx_ooxml(originals/'X_nup.xlsx')
 out(r/'DS03_нулевая_строка_чувствительность.csv',[
   {'table':'X_nup.xlsx','angle':'0°','column':name,'early_indices_included':segment,'n':len(a),
    'mean':float(np.mean(a)),'sample_std':float(np.std(a,ddof=1)),'unique_values':len(np.unique(a)),
    'zero_values':int(np.sum(a==0))} for j,name in [(2,'Шаг нашивки'),(3,'Плотность нашивки')]
   for segment,a in [('0..19 (с нулем)',nup[:20,j]),('0..18 (без нуля)',nup[:19,j])]
 ])
 # Raw token precision profiles by source index: only sampled diagnostic columns
 for fn,cols,maxx,breaks,title in [
  ('X_bp.xlsx',[7,10],75,[23,40],'X_bp: сигнальные цифры в исходных токенах'),
  ('X_nup.xlsx',[2,3],75,[40],'X_nup: сигнальные цифры в исходных токенах')]:
  arr,h,cc,_=read_xlsx_ooxml(originals/fn)
  figu,ax=plt.subplots(figsize=(10,4.5))
  for j in cols:
   c=[z['sig_digits'] for z in cc if z['column']==h[j-1] and z['position']<maxx]
   ax.plot(np.arange(len(c)),c,marker='.',markersize=2,linewidth=1.5,label=h[j-1])
  for cut in breaks:ax.axvline(cut-.5,linestyle='--',label=f'граница {cut}')
  ax.set(xlabel='Исходный индекс строки',ylabel='Значащие цифры в OOXML-токене',title=title,ylim=(0,17))
  ax.legend(fontsize=8,loc='lower right');ax.grid(alpha=.2);figu.tight_layout()
  figu.savefig(fig/('01_Точность_X_bp.png' if fn=='X_bp.xlsx' else '02_Точность_X_nup.png'),dpi=160);plt.close(figu)
 models=load(r/'DS05_сценарии_отложенная_проверка.csv')
 keys=[]
 for q in models:
  k=(q['table'],q['segment'],q['column'])
  if k not in keys: keys.append(k)
 scenarios=['normal','abs_normal','clip_normal','trunc_normal','round_0.01_normal','empirical_bootstrap','calibrated_jitter']
 m=np.array([[float(next(v['p_predictive_maxstat'] for v in models if (v['table'],v['segment'],v['column'])==k and v['scenario']==s)) for s in scenarios] for k in keys])
 figu,ax=plt.subplots(figsize=(11,5.2))
 im=ax.imshow(m,vmin=0,vmax=1,aspect='auto')
 ax.set_xticks(range(len(scenarios)),scenarios,rotation=32,ha='right',fontsize=9)
 ax.set_yticks(range(len(keys)),[('BP ' if k[0].endswith('bp.xlsx') else 'NUP ')+k[1]+' / '+('поверхностная плотность' if k[2].startswith('Поверхностная') else 'расход смолы' if k[2].startswith('Потребление') else k[2]) for k in keys],fontsize=8)
 for i in range(len(keys)):
  for j in range(len(scenarios)):
   ax.text(j,i,f'{m[i,j]:.3f}',ha='center',va='center',fontsize=8)
 figu.colorbar(im,ax=ax,label='Имитационное p (условная проверка)')
 ax.set_title('Сценарии на последовательных отложенных строках')
 figu.tight_layout();figu.savefig(fig/'03_Сопоставление_сценариев.png',dpi=160);plt.close(figu)
 print('auxiliary tables & images generated')
if __name__=='__main__':main()
