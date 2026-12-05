#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""PHY01–PHY18: условные физико-технологические правила на ИСХОДНЫХ X_bp и X_nup.

Не заменяет паспорта материала и оборудования. Буквальный выход из диапазона публикации
не равен физическому нарушению. Не объединяет таблицы по индексу и не меняет XLSX.
"""
from __future__ import annotations
import argparse, collections, datetime, hashlib, json, pathlib, sys
import numpy as np
from run_trace import read_xlsx_ooxml, csv_out, json_out, sha, INPUT_HASHES

SRC = {
 'XLSX':'Исходные X_bp.xlsx и X_nup.xlsx, листы X_bp.csv и X_nup.csv, заголовки и числовые токены',
 'ORLOV':'Орлов М. А., диссертация, 2020, с. 33–35, табл. 8 | https://mai.ru/upload/iblock/8c2/Dissertatsiya_Orlov.pdf',
 'AUT':'Орлов М. А., автореферат, 2020, с. 11, табл. 2 | https://mai.ru/upload/iblock/969/Avtoreferat_Orlov.pdf',
 'RU8789':'Патент RU2718789C1, формула п. 1, описание | https://patents.google.com/patent/RU2718789C1/ru',
 'RU7228':'Патент RU2717228C1, формула п. 1, описание | https://patents.google.com/patent/RU2717228C1/ru',
 'ZSK':'GiS/ZSK BasePac, FAQ: параметры вышивки могут теряться при экспорте stitch-файлов | https://www.zsk.de/en/services/faq.php',
 'ZSK_DOC':'ZSK/GiS BasePac news 1998–2024: параметры и машинные настройки; не паспорт оборудования исходного XLSX | https://www.zsk.de/pdf/software/basepac/basepac-news-history-1998-2024.pdf',
 'ISO3374':'ISO 3374:2000: масса на единицу площади матов/тканей | https://www.iso.org/standard/26877.html',
 'GOST25601':'ГОСТ 25.601-80, Росстандарт: растяжение полимерных композитов, область применения | https://protect.gost.ru/gost/details/cba273cc-782c-4248-a88f-732056111e8c',
 'HUNTSMAN':'Huntsman TDS Araldite LY556/Aradur 917-1/DY070, 2017, с. 1: дозирование в частях по массе, 100:90:(0.5–2) | https://www.samaro.fr/app/uploads/2024/09/69296929224fd4dfa1b6564784118c2bbcdb4d425d65_Araldite_LY_556_Aradur_917_1_Accelerator_DY070_eur_e.pdf'
}

def make_rule(rid, tb, title, category, severity, source_ids, condition, definition, predicate, note, units=''):
 return dict(id=rid,table=tb,name=title,classification=category,proof_level=severity,source_ids=source_ids,
             source='; '.join(SRC[s] for s in source_ids),applies_if=condition,math_rule=definition,
             limitation=note,unit=units,flag=predicate)

def make_rules(a,b,ah,bh):
 nup={h:a[:,i+1] for i,h in enumerate(ah)}
 bp={h:b[:,i+1] for i,h in enumerate(bh)}
 step=nup['Шаг нашивки']; dens=nup['Плотность нашивки']; angle=nup['Угол нашивки, град']
 hard=bp['Количество отвердителя, м.%']; ear=bp['Поверхностная плотность, г/м2']; resin=bp['Потребление смолы, г/м2']
 e1=bp['модуль упругости, ГПа'];e2=bp['Модуль упругости при растяжении, ГПа']
 nonzero=(step>0)&(dens>0)
 vals=[]
 def r(*args): vals.append(make_rule(*args))
 r('PHY01','X_nup','Шаг вне диапазона исследования Орлова 4–10 мм','вне_плана_Орлова','только_сопоставление', ['ORLOV','AUT','XLSX'],
   'Числа шага XLSX выражены в мм, а наблюдения сопоставимы с тем же TFP-процессом.', 'step < 4 или step > 10', (step<4)|(step>10),
   'Диапазон конкретных 20 режимов, не предел оборудования; индекс 19 может быть условным контролем.','мм (только в источнике)')
 r('PHY02','X_nup','Плотность вне диапазона исследования Орлова 47–70 у.е.','вне_плана_Орлова','только_сопоставление',['ORLOV','AUT','XLSX'],
   'Плотность XLSX совпадает с настройкой GIS BasePac (у.е.), а не физической плотностью г/м².','density < 47 или density > 70',(dens<47)|(dens>70),
   '1 у.е. = 0,05 мм в исследовании Орлова. Это перевод шкалы, не паспорт разрешения ввода XLSX.','у.е. (только условно)')
 r('PHY03','X_nup','Оба значения не входят одновременно в прямоугольник режимов Орлова','вне_плана_Орлова','только_сопоставление',['ORLOV','AUT','XLSX'],
   'Применяются одновременно обе условные единицы из работы Орлова.','step∉[4,10] или density∉[47,70]',(step<4)|(step>10)|(dens<47)|(dens>70),
   'Для индекса 19 может быть специальная контрольная запись. Вне плана не означает невозможность нашивки.','мм + у.е. условно')
 r('PHY04','X_nup','Отличается от исследованной дискретной сетки Орлова 5×4','вне_плана_Орлова','только_сопоставление',['ORLOV','AUT','XLSX'],
   'Сравнивается с 20 выбранными экспериментатором точками, не с общими настройками станка.','step∉{4,5,7,9,10} или density∉{47,57,60,70}',(~np.isin(step,[4,5,7,9,10]))|(~np.isin(dens,[47,57,60,70])),
   'Сетка экспериментального плана не устанавливает дискретность оборудования; 0/0 вынесен отдельно.','условные настройки')
 r('PHY05','X_nup','Вне режима патента RU2718789C1, шаг 5–7, плотность 55–58','режим_конкретного_патента','только_сопоставление',['RU8789','XLSX'],
   'Материал, ориентация, технология и цель соответствуют заявленному способу плоских TFP-преформ.','step∉[5,7] или density∉[55,58]',(step<5)|(step>7)|(dens<55)|(dens>58),
   'Не универсальный физический предел. Усл. единицы относятся к патенту.','мм + у.е. условно')
 r('PHY06','X_nup','Вне режима патента RU2717228C1, шаг 7–10, плотность 57–60','режим_конкретного_патента','только_сопоставление',['RU7228','XLSX'],
   'Материал, подложка, оборудование и объект соответствуют способу для лопаток компрессора.','step∉[7,10] или density∉[57,60]',(step<7)|(step>10)|(dens<57)|(dens>60),
   'Вне диапазона патента не означает невозможность изготовления другого материала.','мм + у.е. условно')
 r('PHY07','X_nup','Неположительный шаг как физическая длина стежка','условное_физическое_ограничение','условно_при_реальной_нашивке',['ORLOV','RU8789','XLSX'],
   'Строка описывает реальную машинную нашивку с созданным стежком, а не контроль или отсутствие процесса.','step <= 0',step<=0,
   'Нуль на индексе 19 может кодировать контроль; принадлежность к реально нашитым образцам не доказана.','мм условно')
 r('PHY08','X_nup','Неположительное расстояние как физическое расстояние укладки','условное_физическое_ограничение','условно_при_реальной_нашивке',['ORLOV','RU8789','XLSX'],
   'Плотность означает межосевое расстояние в положительных у.е. BasePac и это реально нашитая заготовка.','density <= 0',dens<=0,
   'Нулевой режим может быть контрольным; параметр в XLSX не расшифрован.','у.е. условно')
 r('PHY09','X_nup','Только один из двух параметров нашивки равен нулю','внутристрочная_логика','условное_несовпадение',['ORLOV','XLSX'],
   'Оба поля описывают один режим изготовленной преформы; нули являются маркерами отсутствия операции.','(step == 0) XOR (density == 0)',(step==0)^(dens==0),
   'Если условие подтверждено, противоречие отсутствует: 0 случаев.','')
 r('PHY10','X_nup','Оба параметра равны нулю, особый режим','нулевой_контроль','наблюдение_без_вердикта',['ORLOV','XLSX'],
   'Проверяется наличие потенциального кодирования контроля, не физический запрет.','step == 0 and density == 0',(step==0)&(dens==0),
   'Индекс 19; нельзя установить, соответствует ли это контрольной пластине Орлова.','')
 r('PHY11','X_nup','Дробная настройка плотности (только гипотеза целых у.е.)','дискретность_не_подтверждена','не_считать_нарушением',['ORLOV','ZSK','ZSK_DOC','XLSX'],
   'Только если найдена документация данной версии BasePac/станка с шагом ввода 1 у.е.','density != round(density)',np.abs(dens-np.rint(dens))>1e-10,
   'Значение единицы 0,05 мм не означает, что ввод возможен лишь целыми у.е.; универсальный квант не найден.','у.е. при условии')
 r('PHY12','X_nup','Дробная настройка шага (только гипотеза 1 мм)','дискретность_не_подтверждена','не_считать_нарушением',['ORLOV','ZSK','XLSX'],
   'Только если установлен шаг настройки именно 1 мм.','step != round(step)',np.abs(step-np.rint(step))>1e-10,
   'Набор шагов 4/5/7/9/10 в публикации не задает шаг интервала станка.','мм при условии')
 r('PHY13','X_bp','Неположительный общий модуль упругости','условное_физическое_ограничение','семантика_не_подтверждена',['XLSX','GOST25601'],
   'Поле действительно является модулем упругости стабильного материала в ГПа (без отрицательного эффективного динамического модуля).','E_general <= 0',e1<=0,
   'ГОСТ относится к модулю при растяжении; для общего модуля неизвестен вид испытания и материал.','ГПа как в XLSX')
 r('PHY14','X_bp','Неположительный модуль упругости при растяжении','условное_физическое_ограничение','условно_для_испытания',['XLSX','GOST25601'],
   'Величина является модулем при растяжении обычного полимерного композита в условиях применимости ГОСТ.','E_tensile <= 0',e2<=0,
   'Возможная несовместимость при <=0 не обнаружена; образцы и метод не документированы.','ГПа как в XLSX')
 r('PHY15','X_bp','Неположительная поверхностная плотность','условное_физическое_ограничение','условно_для_материала',['XLSX','ISO3374'],
   'Показатель есть масса на единицу положительной площади материальной ткани/мата, не поправка или разность.','areal_density <= 0',ear<=0,
   'ISO 3374 определяет массу на единицу площади армирующих матов и тканей, но объект конкретной колонки не подтвержден.','г/м2 как в XLSX')
 r('PHY16','X_bp','Неположительное потребление смолы','условное_физическое_ограничение','условно_для_операции',['XLSX'],
   'Показатель есть фактическое положительное потребление смолы на единицу площади операции.','resin <= 0',resin<=0,
   'Потребление может быть нулевым в ненагруженной операции; карта техпроцесса отсутствует.','г/м2 как в XLSX')
 r('PHY17','X_bp','Количество отвердителя >100 только при базе процента от всей смеси','неизвестна_база_процента','не_считать_нарушением',['XLSX','HUNTSMAN'],
   'м.% означает массовую долю отвердителя от полной массы одной смеси; не «частей на 100 частей смолы».','hardener > 100',hard>100,
   'Доля массы смеси обязана <=100%, но phr/части по массе имеют другую базу. Нет паспорта смеси и единиц; не называть фактическим нарушением.','м.% (нерасшифровано)')
 r('PHY18','X_bp','Отличие двух модулей >10% от меньшего, диагностический маркер','неизвестно_тождество_измерений','не_считать_нарушением',['XLSX','GOST25601'],
   'Оба модуля от одного образца, одной ориентации, температуры, метода испытания и протокола; ошибка измерения подтвержденно <10%.','abs(E_general-E_tensile)/min(E_general,E_tensile)>0.1',np.abs(e1-e2)/np.minimum(e1,e2)>0.1,
   'Нет свидетельств тождества измерений, указанная граница 10% произвольна для описания различий, не стандарт приемки.','ГПа')
 r('PHY19','X_bp','Различие модулей более чем в 10 раз, диагностический маркер','неизвестно_тождество_измерений','не_считать_нарушением',['XLSX','GOST25601'],
   'Оба значения описывают один и тот же тип линейного модуля одного образца при одинаковых условиях.','max(E1,E2)/min(E1,E2)>10',np.maximum(e1,e2)/np.minimum(e1,e2)>10,
   'Без доказательства одинакового измеряемого свойства невозможно объявить ошибкой или физической невозможностью.','ГПа')
 r('PHY20','X_bp','Поверхностная плотность меньше потребления смолы, описательный контроль','неизвестна_связь_двух_масс','не_считать_нарушением',['XLSX','ISO3374'],
   'Оба г/м2 относятся к одному образцу и одной и той же площади; тип ткани и стадия нанесения известны.','areal_density < resin_consumption',ear<resin,
   'Даже при общем образце смола может быть тяжелее армирования на единицу площади; физического запрета нет.','г/м2')
 r('PHY21','X_bp','Неположительное количество отвердителя','условное_физическое_ограничение','условно_для_операции',['XLSX'],
   'Количество задает фактическую положительную добавку отвердителя в смесь.','hardener <= 0',hard<=0,
   'Нулевое значение могло бы обозначать состав без отвердителя, зависит от химии и стадии.','неизвестно')
 return vals

def main():
 p=argparse.ArgumentParser();p.add_argument('--root',default=str(pathlib.Path(__file__).resolve().parents[1]));p.add_argument('--input-dir',default=None);p.add_argument('--output-dir',default=None);args=p.parse_args()
 root=pathlib.Path(args.root); out=pathlib.Path(args.output_dir) if args.output_dir else root/'results';out.mkdir(parents=True,exist_ok=True)
 inp=pathlib.Path(args.input_dir) if args.input_dir else root/'input';a,ah,ac,am=read_xlsx_ooxml(inp/'X_nup.xlsx');b,bh,bc,bm=read_xlsx_ooxml(inp/'X_bp.xlsx')
 assert a.shape==(1040,4) and b.shape==(1023,11)
 assert sha(inp/'X_nup.xlsx')==INPUT_HASHES['X_nup.xlsx'] and sha(inp/'X_bp.xlsx')==INPUT_HASHES['X_bp.xlsx']
 assert np.array_equal(a[:,0],np.arange(1040)) and np.array_equal(b[:,0],np.arange(1023))
 rules=make_rules(a,b,ah,bh)
 rule_rows=[];result=[];idx_rows=[]; verified=0
 for r in rules:
  tb=r['table']; ar=a if tb=='X_nup' else b; n=len(ar); flags=np.asarray(r['flag'],bool)
  assert flags.shape==(n,)
  rule_rows.append({k:(v if k!='source_ids' else '|'.join(v)) for k,v in r.items() if k!='flag'})
  for cut in [23,40]:
   for part,lo,hi in [('до',0,cut),('после',cut,n)]:
    inds=np.flatnonzero(flags[lo:hi])+lo
    result.append(dict(rule_id=r['id'],table=tb,cut=cut,part=part,index_range=f'{lo}..{hi-1}',
     n=hi-lo,flagged=len(inds),share=len(inds)/(hi-lo),examples='; '.join(str(x) for x in inds[:8]),
     category=r['classification'],proof_level=r['proof_level'],source_ids='|'.join(r['source_ids']),
     is_confirmed_violation='нет',applicability=r['applies_if'],limitation=r['limitation']))
  if tb=='X_nup':
   for part,lo,hi in [('ранние_0°',0,20),('ранние_90°',20,40),('поздние_0°',40,540),('поздние_90°',540,1040),('ранние_0°_без_нуля',0,19)]:
    inds=np.flatnonzero(flags[lo:hi])+lo
    result.append(dict(rule_id=r['id'],table=tb,cut=40,part=part,index_range=f'{lo}..{hi-1}',
     n=hi-lo,flagged=len(inds),share=len(inds)/(hi-lo),examples='; '.join(str(x) for x in inds[:8]),
     category=r['classification'],proof_level=r['proof_level'],source_ids='|'.join(r['source_ids']),
     is_confirmed_violation='нет',applicability=r['applies_if'],limitation=r['limitation']))
  for i in np.flatnonzero(flags):
   values={head:float(ar[i,j+1]) for j,head in enumerate(ah if tb=='X_nup' else bh)}
   idx_rows.append({'rule_id':r['id'],'table':tb,'source_index':int(i),'xlsx_row':int(i+2),'classification':r['classification'],
     'is_confirmed_violation':'нет','values':json.dumps(values,ensure_ascii=False,separators=(',',':'))})
  verified+=1
 csv_out(out/'PHY_Реестр_правил.csv',rule_rows)
 csv_out(out/'PHY_Статистика_границ.csv',result)
 csv_out(out/'PHY_Флаги_индексов.csv',idx_rows)
 # Tallies stable and no changing original; verify cut partitions for every rule
 for rule in rules:
  tb=rule['table']; n=len(a if tb=='X_nup' else b)
  for cut in [23,40]:
   sel=[r for r in result if r['rule_id']==rule['id'] and r['cut']==cut and r['part'] in ('до','после')]
   assert len(sel)==2 and sum(s['n'] for s in sel)==n
   assert sum(s['flagged'] for s in sel)==sum((x['rule_id']==rule['id']) for x in idx_rows)
 assert sum((x['rule_id']=='PHY10') for x in idx_rows)==1
 assert len([x for x in idx_rows if x['rule_id']=='PHY09'])==0
 config={'protocol_revision':'1.0', 'data_date':'2026-11-18', 'script':'src/run_physical.py',
         'input_sha256':{x:sha(inp/x) for x in INPUT_HASHES},'source_index':'0-based XLSX row minus 2',
         'no_join':True,'no_renormalization':True,'bounds':[23,40], 'num_rules':len(rules),
         'rules_applied':verified,'confirmed_violations':0, 'notes':'Все количественные флаги условны на семантику/единицы. Выход за план Орлова не физическое нарушение. Нет паспорта образцов.',
         'external_sources':SRC, 'validation':'assert hashes, shape, sequential IDs, tally equality, explicit NUP zero'}
 json_out(out/'PHY_Протокол_проверки.json',config)
 for rid in ['PHY03','PHY04','PHY10','PHY11','PHY12','PHY17','PHY18','PHY19','PHY20']:
  print('\n',rid)
  for row in result:
   if row['rule_id']==rid and ((row['cut']==23 and row['part'] in ('до','после')) or (row['cut']==40 and row['part'] in ('до','после','поздние_0°','поздние_90°'))):
    print(row['cut'],row['part'],row['flagged'],'/',row['n'],'examples:',row['examples'])
 print('\nDONE',len(rule_rows),'rules',len(result),'segment records',len(idx_rows),'flags')

if __name__=='__main__': main()
