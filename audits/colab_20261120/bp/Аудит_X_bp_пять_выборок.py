#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Воспроизводимый статистический аудит исходной таблицы X_bp.xlsx.

Статистическая постановка разведочная: границы найдены после просмотра данных.
Не использовать перестановочные p как подтверждающий тест происхождения строк.
"""
import argparse
import csv
import hashlib
import json
import platform
from pathlib import Path
import sys

import numpy as np
import scipy
from scipy import stats
from scipy.stats import rankdata, norm

EXPECTED_HASH = '14b6a82bdc7511c15a8e58397cf42855e9ffa51baa289b8253cec288dca812c8'
PAIR_COUNT = 45
SEED_DEFAULT = 20261118


def write_csv(path, rows, headers):
    with path.open('w', newline='', encoding='utf-8-sig') as f:
        w = csv.writer(f)
        w.writerow(headers)
        w.writerows(rows)


def adjust_bh(raw):
    v = np.asarray(raw, float)
    m = len(v); ix = np.argsort(v)
    adj = np.minimum.accumulate((v[ix] * m / np.arange(1, m + 1))[::-1])[::-1]
    out = np.empty(m); out[ix] = np.clip(adj, 0, 1)
    return out


def adjust_holm(raw):
    v = np.asarray(raw, float)
    m = len(v); ix = np.argsort(v)
    adj = np.maximum.accumulate(v[ix] * np.arange(m, 0, -1))
    out = np.empty(m); out[ix] = np.clip(adj, 0, 1)
    return out


def paired_corr(a, b):
    x = np.asarray(a, dtype=np.float64)
    y = np.asarray(b, dtype=np.float64)
    return ((x-x.mean(axis=0))/x.std(axis=0,ddof=0)).T @ ((y-y.mean(axis=0))/y.std(axis=0,ddof=0)) / len(x)


def matrix_corr(x):
    n = len(x)
    z = (x-x.mean(0)) / x.std(0, ddof=0)
    return z.T @ z / n


def effects(arr, pairs):
    x = np.asarray(arr, float)
    return {m: matrix_corr(z)[pairs] for m,z in [('Pearson',x),('Spearman',rankdata(x, axis=0, method='average'))]}


def standardize(a):
    return (a-a.mean(axis=0)) / a.std(axis=0,ddof=0)


def wilson(hits, trials):
    z = norm.ppf(.975)
    x = hits / trials
    d = 1 + z*z/trials
    c = (x+z*z/(2*trials))/d
    w = z*np.sqrt(x*(1-x)/trials+z*z/(4*trials*trials))/d
    return float(max(0,c-w)),float(min(1,c+w))


def read_xlsx_with_stdlib(path):
    """Резервный OOXML-парсер для Google Colab без artifact_tool.

    Поддерживает только оригинальный XLSX с числовыми ячейками и строковыми заголовками.
    SHA-256 известного XLSX проверяется до чтения. Не используется для произвольных книг.
    """
    from zipfile import ZipFile
    import xml.etree.ElementTree as ET
    ns={'m':'http://schemas.openxmlformats.org/spreadsheetml/2006/main'}
    with ZipFile(path) as z:
        shared=[]
        if 'xl/sharedStrings.xml' in z.namelist():
            root=ET.fromstring(z.read('xl/sharedStrings.xml'))
            for si in root.findall('m:si',ns):
                shared.append(''.join(node.text or '' for node in si.findall('.//m:t',ns)))
        root=ET.fromstring(z.read('xl/worksheets/sheet1.xml'))
    data=[[None]*11 for _ in range(1024)]
    import re
    for row in root.findall('.//m:sheetData/m:row',ns):
        rowindex=int(row.attrib['r'])-1
        if not 0<=rowindex<1024: continue
        for cell in row.findall('m:c',ns):
            label=cell.attrib['r']
            letters=re.match(r'^([A-Z]+)',label).group(1)
            col=0
            for ch in letters: col=col*26+ord(ch)-64
            col-=1
            if not 0<=col<11: continue
            val=cell.find('m:v',ns)
            if val is not None and val.text is not None:
                if cell.attrib.get('t')=='s': value=shared[int(val.text)]
                elif cell.attrib.get('t')=='str':value=val.text
                else:value=float(val.text)
            elif cell.attrib.get('t')=='inlineStr':
                value=''.join(q.text or '' for q in cell.findall('.//m:t',ns))
            else:value=None
            data[rowindex][col]=value
    return data[0], data[1:]


def load_original(path, reader='auto'):
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != EXPECTED_HASH:
        raise ValueError(f'SHA-256 оригинала не совпадает: {digest}, требуется {EXPECTED_HASH}')
    if reader not in ('auto','artifact','xml'):raise ValueError(reader)
    if reader=='xml':
        headers, values=read_xlsx_with_stdlib(path)
    else:
        try:
            from artifact_tool import Blob, SpreadsheetFile
            wb = SpreadsheetFile.import_xlsx(Blob.load(str(path)))
            sheet = wb.worksheets.items[0]
            headers = sheet.get_range('A1:K1').values[0]
            values = sheet.get_range('A2:K1024').values
        except ImportError:
            if reader=='artifact':raise
            headers, values=read_xlsx_with_stdlib(path)
    b = np.asarray(values, dtype=np.float64)
    if b.shape != (1023,11): raise ValueError(f'Размеры данных {b.shape} != (1023,11)')
    if not np.array_equal(b[:,0],np.arange(1023)): raise ValueError('Индексы 0..1022 нарушены')
    if not np.isfinite(b).all(): raise ValueError('Присутствуют пропуски или nonfinite')
    if any(np.std(b[:,k]) == 0 for k in range(1,11)):
        raise ValueError('Есть константный признак')
    return b, headers[1:], digest


def permutation_tests(samples, names, pairs, headers, out, B, master_seed):
    summaries = []; pairrows=[]; nullrows=[]; state={}
    for block_id,(key,lo,hi) in enumerate(samples):
        a = names[lo:hi]
        print(f'Перестановки: {key}, n={len(a)}', flush=True)
        for method_id,method in enumerate(['Pearson','Spearman']):
            z = a if method=='Pearson' else rankdata(a,axis=0,method='average')
            z = standardize(z)
            obs = (z.T @ z / len(z))[pairs]
            absobs = np.abs(obs)
            r = np.random.default_rng(np.random.SeedSequence([master_seed,100,block_id,method_id]))
            null = np.empty((B,PAIR_COUNT),dtype=np.float64)
            # Под полной H0 независимо перемешиваем каждый признак внутри заданного блока.
            for i in range(B):
                yp = np.empty_like(z)
                for col in range(z.shape[1]): yp[:,col] = z[r.permutation(len(z)),col]
                null[i,:] = np.abs((yp.T @ yp / len(z))[pairs])
            null_max = null.max(1); null_med=np.median(null,axis=1)
            p_pair = (1+(null >= absobs[None,:]).sum(axis=0))/(B+1)
            p_bh = adjust_bh(p_pair); p_holm = adjust_holm(p_pair)
            # Максимум-статистика корректирует всю семью пар при полной нулевой гипотезе.
            p_fwer = (1+(null_max[:,None]>=absobs[None,:]).sum(axis=0))/(B+1)
            p_global=(1+np.count_nonzero(null_max>=absobs.max()))/(B+1)
            p_med=(1+np.count_nonzero(null_med>=np.median(absobs)))/(B+1)
            order=np.argsort(-absobs)
            summary={'sample':key,'method':method,'n':len(a),'source_index_start':lo,
                     'source_index_end':hi-1,'n_pairs':PAIR_COUNT,
                     'max_abs':float(absobs.max()), 'median_abs':float(np.median(absobs)),
                     'q90_abs':float(np.quantile(absobs,.90)),
                     'mean_abs_top5':float(np.mean(np.sort(absobs)[-5:])),
                     'n_abs_above_0_3':int(np.count_nonzero(absobs>=.30)),
                     'BH_significant':int(np.count_nonzero(p_bh<=.05)),
                     'Holm_significant':int(np.count_nonzero(p_holm<=.05)),
                     'maxstat_significant':int(np.count_nonzero(p_fwer<=.05)),
                     'p_global_maxstat':float(p_global),
                     'p_global_median':float(p_med),
                     'q95_null_max':float(np.quantile(null_max,.95)),
                     'q95_null_median':float(np.quantile(null_med,.95)),
                     'top_pair':f'{pairs[0][order[0]]}-{pairs[1][order[0]]}',
                     'top_pair_corr':float(obs[order[0]]),
                     'permutation_B':B}
            summaries.append(summary)
            nullrows.extend([[key,method,i,float(null_max[i]),float(null_med[i])] for i in range(B)])
            for k,(j,l) in enumerate(zip(*pairs)):
                pairrows.append([key,method,len(a),lo,hi-1,j,l,headers[j],headers[l],float(obs[k]),
                                 float(p_pair[k]),float(p_bh[k]),float(p_holm[k]),float(p_fwer[k]),
                                 int(absobs[k]>=.3), int(len(np.unique(a[:,[j,l]],axis=0)))])
            state[(key,method)]=summary
    write_csv(out/'Парные_связи_и_коррекция.csv',pairrows,
             ['Выборка','Метод','n','Индекс_от','Индекс_до','j','k','Признак_1','Признак_2','r_или_rho',
              'p_перестановочное','q_BH_45','p_Holm_45','p_maxstat_FWER_45','abs_r_не_меньше_0_3','Уникальных_пар_значений'])
    write_csv(out/'Перестановочная_нулевая_модель.csv',nullrows,
             ['Выборка','Метод','Повтор','Макс_abs_r_45','Медиана_abs_r_45'])
    return summaries,state


def match_sizes(x, samples, pairs, out, B, master_seed):
    rows=[]; raw=[]; state={}
    for bound in (23,40):
        early=x[:bound]; later=x[bound:]; obs=effects(early,pairs)
        for mid,method in enumerate(('Pearson','Spearman')):
            rng=np.random.default_rng(np.random.SeedSequence([master_seed,200,bound,mid]))
            metrics=np.empty((B,3))
            for rep in range(B):
                selected=later[rng.choice(len(later),size=bound,replace=False)]
                vals=np.abs(effects(selected,pairs)[method])
                metrics[rep]=[vals.max(),np.median(vals),np.quantile(vals,.9)]
            ev=np.abs(obs[method]); reference=[ev.max(),np.median(ev),np.quantile(ev,.9)]
            for k,metric in enumerate(['max_abs','median_abs','q90_abs']):
                a=metrics[:,k]; p=(1+np.count_nonzero(a>=reference[k]))/(B+1)
                rows.append([bound,method,metric,float(reference[k]),float(a.mean()),float(np.median(a)),
                             float(np.quantile(a,.025)),float(np.quantile(a,.95)),float(np.quantile(a,.975)),
                             float(p),B,bound,len(later),f'0..{bound-1}',f'{bound}..1022'])
                state[(bound,method,metric)]=(reference[k],float(np.quantile(a,.95)),p)
            raw.extend([[bound,method,rep,*map(float,metrics[rep])] for rep in range(B)])
        print('Сравнение равных объемов:',bound,flush=True)
    write_csv(out/'Равные_объемы_поздних_подвыборок.csv',rows,
              ['Граница','Метод','Эффект','Ранний_блок','Среднее_поздних','Медиана_поздних',
               'q2_5_поздних','q95_поздних','q97_5_поздних','p_верхнего_хвоста','B',
               'n_ранний','Размер_позднего_пула','Индексы_ранние','Индексы_поздние'])
    write_csv(out/'Распределения_равных_объемов.csv',raw,
              ['Граница','Метод','Повтор','max_abs','median_abs','q90_abs'])
    return rows,state


def simulation_power(x, out, R, master_seed):
    """Генератор: точное сохранение одномерных эмпирических распределений при n=983/1000.

    Одна внедренная зависимость в паре 3/5, остальные 44 пары независимы в латентном пространстве.
    Линейный сценарий задается корреляцией двух стандартных нормальных латентных переменных.
    U-образный: сила eta при (z^2-1)/sqrt(2), линейная корреляция латентной пары равна 0.
    """
    pairs=np.triu_indices(10,1)
    target_idx=np.where((pairs[0]==3)&(pairs[1]==5))[0].item()
    rows=[];state={}
    scenarios=[('независимость',0.),('монотонная_копула',.05),('монотонная_копула',.10),
               ('монотонная_копула',.15),('монотонная_копула',.20),('монотонная_копула',.30),
               ('U_образная',.15),('U_образная',.30),('U_образная',.50)]
    for seg_id,(lo,hi) in enumerate([(23,1023),(40,1023)]):
        data=x[lo:hi]; n=len(data)
        sortedvals=np.sort(data,axis=0)
        sorted_ranks=np.apply_along_axis(rankdata,0,sortedvals)
        for scenario_id,(family,rho) in enumerate(scenarios):
            rg=np.random.default_rng(np.random.SeedSequence([master_seed,300,seg_id,scenario_id]))
            records={(method,adjust):[0,0,0,0,0] for method in ('Pearson','Spearman') for adjust in ('без_поправки','BH_45','Holm_45')}
            observed={'Pearson':[],'Spearman':[]}
            for rep in range(R):
                z=rg.normal(size=(n,10))
                if family=='монотонная_копула':
                    z[:,5]=rho*z[:,3]+np.sqrt(1-rho*rho)*z[:,5]
                elif family=='U_образная':
                    z[:,5]=rho*(z[:,3]**2-1)/np.sqrt(2)+np.sqrt(1-rho*rho)*z[:,5]
                a=np.empty_like(z); ranks=np.empty_like(z)
                for col in range(10):
                    ordering=np.argsort(z[:,col],kind='mergesort')
                    a[ordering,col]=sortedvals[:,col]
                    ranks[ordering,col]=sorted_ranks[:,col]
                for method,v in (('Pearson',a),('Spearman',ranks)):
                    co=matrix_corr(v)[pairs]
                    r2=np.clip(co**2, 0., 1-1e-14)
                    t=np.abs(co)*np.sqrt((n-2)/(1-r2))
                    p=2*stats.t.sf(t,df=n-2)
                    observed[method].append(float(co[target_idx]))
                    for method_adj,padj in [('без_поправки',p),('BH_45',adjust_bh(p)),('Holm_45',adjust_holm(p))]:
                        flagged=padj<.05
                        v=records[(method,method_adj)]
                        v[0]+=int(flagged[target_idx])  # обнаружение в целевой паре
                        v[1]+=int(np.any(flagged))  # любое отклонение в семействе
                        v[2]+=int(np.any(flagged[np.arange(PAIR_COUNT)!=target_idx]))
                        v[3]+=int(flagged.sum())
                        v[4]+=int(flagged.sum()-(flagged[target_idx]))
            for (method,adj),r in records.items():
                hits,anyhits,false_other,total_hits,other_hits=r
                lo_ci,hi_ci=wilson(hits,R)
                fp_ci=wilson(anyhits,R)
                vals=observed[method]
                row=[f'BP_{n}_после_{lo}',lo,hi-1,n,family,rho,
                     'латентная_rho' if family=='монотонная_копула' else ('eta_квадратичная' if family=='U_образная' else 'нет'),
                     '3:Количество отвердителя, м.% / 5:Температура вспышки, С_2',
                     method,adj,R,hits,hits/R,lo_ci,hi_ci,anyhits,anyhits/R,
                     fp_ci[0],fp_ci[1],false_other,false_other/R,other_hits/R,
                     float(np.mean(vals)),float(np.median(np.abs(vals))),
                     'При H0 (независимость) любое отклонение = семейная частота ложных срабатываний']
                rows.append(row);state[(n,family,rho,method,adj)]={'hits':hits,'rate':hits/R,'family_rate':anyhits/R,
                                                                     'other_rate':false_other/R,'mean_r':float(np.mean(vals))}
            print(f'Мощность: поздний n={n}, {family} {rho:.2f}, {R} повторов',flush=True)
    write_csv(out/'Мощность_проверок_поздних_сегментов.csv',rows,
              ['Выборка','Индекс_от','Индекс_до','n','Сценарий','Заданная_сила','Определение_силы',
               'Внедренная_пара','Тест','Поправка','Повторов','Обнаружений_пары','Доля_обнаружений',
               'Wilson_доля_нижняя','Wilson_доля_верхняя','Семейных_отклонений','Доля_семейных_отклонений',
               'Wilson_семейная_нижняя','Wilson_семейная_верхняя','Отклонений_в_других_парах',
               'Доля_других_пар','Среднее_число_ложных_пар','Среднее_r_внедренной_пары',
               'Медиана_abs_r_внедренной_пары','Пояснение'])
    return rows,state


def early_robustness(x, out):
    records=[]
    pairs=np.triu_indices(10,1)
    for b in (23,40):
        z=x[:b]
        for method in ('Pearson','Spearman'):
            m=effects(z,pairs)[method]; ix=int(np.argmax(np.abs(m)))
            i,j=int(pairs[0][ix]),int(pairs[1][ix])
            vals=[]
            for k in range(b):
                reduced=np.delete(z,k,axis=0)
                vals.append(float(effects(reduced,pairs)[method][ix]))
            uniq=int(np.unique(z[:,[i,j]],axis=0).shape[0])
            records.append([b,method,i,j,float(m[ix]),uniq,float(min(vals)),float(max(vals)),
                           float(min(map(abs,vals))),float(max(map(abs,vals)))])
    write_csv(out/'Устойчивость_ранних_пар_LOO.csv',records,
              ['Граница','Метод','j','k','r_полный','Число_уникальных_пар','LOO_min_r','LOO_max_r','LOO_min_abs','LOO_max_abs'])
    return records


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--input',default='X_bp.xlsx')
    ap.add_argument('--output',default='.')
    ap.add_argument('--permutations',type=int,default=1999)
    ap.add_argument('--subsamples',type=int,default=5000)
    ap.add_argument('--simulations',type=int,default=600)
    ap.add_argument('--seed',type=int,default=SEED_DEFAULT)
    ap.add_argument('--reader', choices=['auto','artifact','xml'],default='auto')
    opts=ap.parse_args()
    out=Path(opts.output);out.mkdir(parents=True,exist_ok=True)
    inp=Path(opts.input)
    full,headers,digest=load_original(inp, opts.reader)
    x=full[:,1:]
    samples=[('Все_1023',0,1023),('Первые_23',0,23),('Первые_40',0,40),
             ('Поздние_1000',23,1023),('Поздние_983',40,1023)]
    pairs=np.triu_indices(10,1)
    summaries,st=permutation_tests(samples,x,pairs,headers,out,opts.permutations,opts.seed)
    matched,match_state=match_sizes(x,samples,pairs,out,opts.subsamples,opts.seed)
    power,power_state=simulation_power(x,out,opts.simulations,opts.seed)
    robust=early_robustness(x,out)
    # Итоговая сводка содержит одну строку на блок и метод; раздельные равновеликие эталоны.
    rows=[]
    for s in summaries:
        boundary=(23 if s['sample'] in ('Первые_23','Поздние_1000') else
                  40 if s['sample'] in ('Первые_40','Поздние_983') else None)
        ref=match_state.get((boundary,s['method'],'max_abs')) if s['sample'].startswith('Первые') else None
        rows.append([s['sample'],s['method'],s['source_index_start'],s['source_index_end'],s['n'],
                     s['n_pairs'],s['max_abs'],s['median_abs'],s['q90_abs'],s['mean_abs_top5'],
                     s['n_abs_above_0_3'],s['BH_significant'],s['Holm_significant'],s['maxstat_significant'],
                     s['p_global_maxstat'],s['p_global_median'],s['q95_null_max'],s['q95_null_median'],
                     s['top_pair'],s['top_pair_corr'],boundary if ref else '',
                     ref[1] if ref else '',ref[2] if ref else '',
                     opts.permutations,opts.subsamples if ref else '',digest])
    write_csv(out/'Сводка_по_пяти_выборкам.csv',rows,
              ['Выборка','Метод','Индекс_от','Индекс_до','Строк','Пар','Макс_abs_r',
               'Медиана_abs_r','P90_abs_r','Среднее_abs_5_сильнейших',
               'Пар_abs_r_от_0_3','Значимых_BH_45','Значимых_Holm_45','Значимых_maxstat_45',
               'p_максимума_перестановочное_скорр','p_медианы_перестановочное',
               'Q95_максимума_при_независимости','Q95_медианы_при_независимости',
               'j_k_самой_сильной','r_самой_сильной_пары','Граница_сравнения_равных_объемов',
               'Q95_макс_поздних_того_же_размера','p_верхнего_хвоста_равные_объемы',
               'Перестановок','Подвыборок_равного_объема','SHA256_источника'])
    summary={'hash':digest,'headers':headers,'seed':opts.seed,'permutations':opts.permutations,
             'subsamples':opts.subsamples,'simulations':opts.simulations,
             'samples':summaries,'matched':matched,'power':power,
             'robustness':robust,'python':sys.version,'platform':platform.platform(),
             'numpy':np.__version__,'scipy':scipy.__version__,
             'reader':opts.reader}
    (out/'Итоги_для_отчета.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
    print('ГОТОВО: '+str(out),flush=True)

if __name__=='__main__':main()
