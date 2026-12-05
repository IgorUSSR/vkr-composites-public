#!/usr/bin/env python3
# Исследовательские, заведомо условные критерии необычных строк X_bp / X_nup.
# Оригиналы XLSX читаются непосредственно из OOXML; никакая очистка не выполняется.
from __future__ import annotations
import csv, math, json, hashlib, zipfile, re, os, sys
import xml.etree.ElementTree as ET
from pathlib import Path
from datetime import datetime
from collections import Counter,defaultdict
import numpy as np

HOME=Path(__file__).resolve().parent
BASE=HOME.parent if HOME.name=="src" else HOME
INPUT=BASE/'input'
OUT=BASE/'results'
OUT.mkdir(exist_ok=True)
NS={'x':'http://schemas.openxmlformats.org/spreadsheetml/2006/main'}
SRC={
 'XLSX':'X_bp.xlsx / X_nup.xlsx, SHA-256 в manifest.json',
 'ORLOV':'https://mai.ru/upload/iblock/8c2/Dissertatsiya_Orlov.pdf , с. 33-35, табл. 8',
 'PATENT':'https://patents.google.com/patent/RU2718789C1/ru',
 'ZSK_API':'https://catalog.zsk.de/api/web-api/custom_text_stitch_parameter.html',
 'ZSK_B':'https://www.zsk.de/de/software/base-pac.php',
 'TORAY':'https://www.toraycma.com/products/carbon-fiber/',
 'HEX':'https://www.hexcel.com/Products/Fabrics-Reinforcements/Carbon-Fiber-Reinforcements/',
 'DICT':os.environ['VKR_DICTIONARY_SOURCE'],
 'EPOXY':'https://www.biesterfeld.com/fileadmin/documents/product/Epoxy_Curing_Agents_Product_Guide_EMEA.pdf',
 'ISO':'https://www.iso.org/standard/26877.html',
}
EXPECTED={'X_bp.xlsx':'14b6a82bdc7511c15a8e58397cf42855e9ffa51baa289b8253cec288dca812c8', 'X_nup.xlsx':'1c7aa1be64596020f5621ca72f0d0de43d2dc689ca48ff2229bb393f1e08cb52'}

def load_xlsx(fname):
 path=INPUT/fname
 checksum=hashlib.sha256(path.read_bytes()).hexdigest()
 assert checksum==EXPECTED[fname],f'Несовпадение SHA: {fname}'
 with zipfile.ZipFile(path) as z:
  strings=[]
  if 'xl/sharedStrings.xml' in z.namelist():
   root=ET.fromstring(z.read('xl/sharedStrings.xml'))
   strings=[''.join(t.text or '' for t in n.iter('{'+NS['x']+'}t')) for n in root.findall('x:si',NS)]
  root=ET.fromstring(z.read('xl/worksheets/sheet1.xml'))
  raw=[]; headers=[]
  for row in root.findall('.//x:sheetData/x:row',NS):
   cells={re.match(r'[A-Z]+',c.get('r')).group(0):(c.get('t'),c.find('x:v',NS)) for c in row.findall('x:c',NS)}
   if not headers:
    cols=sorted(k for k in cells if k!='A')
    headers=[strings[int(cells[k][1].text)] if cells[k][0]=='s' else cells[k][1].text for k in cols]
   else:
    assert all(cells[k][1] is not None for k in cols+['A'])
    ind=int(float(cells['A'][1].text))
    vals=[float(cells[k][1].text) for k in cols]
    raw.append((ind, vals, [cells[k][1].text for k in cols]))
  assert len(set(k for k,*_ in raw))==len(raw)
  return headers,raw,checksum

D={}
for fn in EXPECTED:
 name=fn[:-5]; h,rows,sha=load_xlsx(fn);D[name]={'headers':h,'rows':rows,'sha':sha,'X':np.array([r[1] for r in rows]),'ind':np.array([r[0] for r in rows])}
assert len(D['X_bp']['rows'])==1023 and len(D['X_nup']['rows'])==1040
for t,dat in D.items():
 assert np.array_equal(dat['ind'],np.arange(len(dat['rows']))),f'{t} индексы должны следовать строкам'

RULES=[]; FLAGS=defaultdict(list)
def add(id,table,title,category,level,source,condition,description,assumption,func,kind='conditional'):
 RULES.append(dict(id=id,table=table,title=title,category=category,level=level,source=source,condition=condition,description=description,assumption=assumption,kind=kind))
 x=D[table]['X'];out=np.asarray(func(x),dtype=bool)
 assert out.shape==(len(x),), (id,out.shape)
 for j in np.flatnonzero(out): FLAGS[(table,int(D[table]['ind'][j]))].append(id)
 return out

# Правила, не являющиеся нормами/ограничениями станка.
x=D['X_nup']['X'];step=x[:,1];dens=x[:,2];mm=dens*0.05
add('N01','X_nup','Шаг вне опубликованных 4–10 мм','вне экспериментального плана','ориентир','ORLOV|PATENT','Те же определения и мм, что у Орлова','шаг<4 или >10','Опытный диапазон, не диапазон станка',lambda x:(x[:,1]<4)|(x[:,1]>10))
add('N02','X_nup','Плотность вне 47–70 у.е.','вне экспериментального плана','ориентир','ORLOV|PATENT','Значение является у.е. BasePac','плотность<47 или >70','В XLSX единица не установлена',lambda x:(x[:,2]<47)|(x[:,2]>70))
add('N03','X_nup','Особенно малый шаг <1 мм','сценарная технологическая настороженность','высокая','PATENT|ZSK_B','Шаг реально задает длину зигзагообразного стежка в мм','шаг<1','Исследовательский порог, не установленный минимум для данного станка',lambda x:x[:,1]<1)
add('N04','X_nup','Сильный уход шага за 4–10 мм','сильный выход за ранний диапазон','средняя','ORLOV','Тот же процесс и единица','шаг<2 или >12.5 (0.5×min; 1.25×max)','Порог задан исследователем для отбора кандидатов',lambda x:(x[:,1]<2)|(x[:,1]>12.5))
add('N05','X_nup','Сильный уход плотности за 47–70 у.е.','сильный выход за ранний диапазон','средняя','ORLOV','У.е. совпадают с BasePac','плотность<35.25 или >87.5 (0.75×min; 1.25×max)','Порог от ранее опубликованного плана, не предел оборудования',lambda x:(x[:,2]<35.25)|(x[:,2]>87.5))
add('N06','X_nup','Условное межосевое расстояние <1 мм','плотная укладка, условно','средняя','PATENT','1 у.е. =0.05 мм и поле есть межосевой шаг','0.05×плотность<1 мм','Может быть технологически допустимо при малой ширине жгута',lambda x:(0.05*x[:,2]<1))
add('N07','X_nup','Шаг не лежит на сетке 0.001 мм','условная сетка параметров','диагностика','ZSK_API','Прямой неусредненный экспорт параметра в мм по разрешению API','abs(шаг×1000-round(шаг×1000))>1e-7','API другой версии/семантики; не абсолютный предел BasePac 8',lambda x:np.abs(x[:,1]*1000-np.rint(x[:,1]*1000))>1e-7,kind='digital')
add('N08','X_nup','Переведенная плотность не на сетке 0.001 мм','условная сетка параметров','диагностика','ZSK_API|PATENT','0.05 мм/у.е.; прямой экспорт без усреднения в мм','abs(плотность×50-round(плотность×50))>1e-7','API ZSK документирует иной параметр, а не эти колонки напрямую',lambda x:np.abs(x[:,2]*50-np.rint(x[:,2]*50))>1e-7,kind='digital')
add('N09','X_nup','Пара не совпадает с 20 узлами плана','вне экспериментального плана','ориентир','ORLOV','Сравнение с сеткой Орлова, а не всем станком','(шаг,плотность) не одна из 20 пар','Нулевая запись индекс 19 отдельно; вне сетки не невозможно',lambda x:~np.isin(x[:,1],[4,5,7,9,10])|~np.isin(x[:,2],[47,57,60,70]),kind='digital')
add('N10','X_nup','Одновременно сильные отклонения шага и плотности','совместный сценарный флаг','высокая','ORLOV','Единицы как у Орлова','(шаг<2 или >12.5) И (плотность<35.25 или >87.5)','Комбинация статистических критериев, не доказанная несовместимость',lambda x:((x[:,1]<2)|(x[:,1]>12.5))&((x[:,2]<35.25)|(x[:,2]>87.5)))
add('N11','X_nup','Дробное значение шага или плотности','условная дискретность уставок','диагностика','ORLOV','Весь XLSX есть прямой экспорт уставок из исходного дискретного плана','число нецелых в паре >0','Дробные настройки в другом плане и результаты усреднений допустимы',lambda x:(np.abs(x[:,1]-np.rint(x[:,1]))>1e-9)|(np.abs(x[:,2]-np.rint(x[:,2]))>1e-9),kind='digital')

# X_bp: мягкие условные ориентиры производителя, а не общефизические пределы.
add('B01','X_bp','Общий модуль >588 ГПа (Toray M60J, волокно)','сравнение с конструкционным материалом','средняя','TORAY','Поле модуль материала в ГПа, аналогичный высокомодульному углепластику','модуль1>588','588 относится к волокну Toray M60J, не универсальный максимум материалов',lambda x:x[:,2]>588)
add('B02','X_bp','Общий модуль >1000 ГПа','исследовательский экстремум','высокая','TORAY','Поле модуль обычного полимерного композита, корректная единица ГПа','модуль1>1000','1000 ГПа условный экран для очень жестких материалов, не нормативный потолок',lambda x:x[:,2]>1000)
add('B03','X_bp','Общий модуль >1176 ГПа (2× M60J)','разительное превышение референса','высокая','TORAY','Модуль композита или его типичного волокна, не особая структура','модуль1>1176','Умножение на 2 задано для ранжирования, не физический предел',lambda x:x[:,2]>1176)
add('B04','X_bp','Отвердитель >100 при массовой доле от всей смеси','нарушение условной массовой доли','средняя','DICT|EPOXY','м.% = массовая доля отвердителя во ВСЕЙ смеси','отвердитель>100','Если м.% означает phr/относительно смолы, 100 не является потолком',lambda x:x[:,3]>100)
add('B05','X_bp','Отвердитель >150 при массовой доле от всей смеси','сильное превышение условной доли','высокая','DICT|EPOXY','м.% = процент от всей смеси, а не phr','отвердитель>150','Невозможно при доле смеси, но значения могут быть phr',lambda x:x[:,3]>150)
add('B06','X_bp','Поверхностная плотность <10 г/м²','очень легкий армирующий материал','средняя','ISO|DICT','Это сухая структурная ткань или полноценный армирующий слой','поверхностная плотность<10 г/м2','Порог исследовательский; сверхлегкие вуали и покрытия бывают',lambda x:x[:,6]<10)
add('B07','X_bp','Условная эквивалентная толщина <0.01 мм','размерная согласованность массы и плотности','средняя','ISO|DICT','Плотность кг/м3 и поверхностная г/м2 описывают один и тот же однородный слой','(масса/площадь)/(объемная плотность) <10 мкм','Если разные компоненты или слои, расчет неприменим',lambda x:x[:,6]/x[:,1]<.01)
add('B08','X_bp','Условная эквивалентная толщина <0.001 мм','размерная согласованность массы и плотности','высокая','ISO|DICT','Плотность и поверхностная плотность описывают одно и то же тело','(масса/площадь)/(объемная плотность) <1 мкм','Эквивалентная толщина не фактическая толщина образца',lambda x:x[:,6]/x[:,1]<.001)
add('B09','X_bp','Отношение прочности к Eраст >3%','условная деформация разрушения','средняя','TORAY|DICT','E при растяжении и прочность получены на одном материале по одной оси, линейное поведение до предела','σ_раст/[1000×E_раст]>0.03','При нелинейности и разных образцах нельзя интерпретировать как деформацию',lambda x:x[:,8]/(x[:,7]*1000)>.03)
add('B10','X_bp','Отношение прочности к Eраст >5%','экстремальная условная деформация','высокая','TORAY|DICT','Одна ось/образец, линейное поведение','σ_раст/[1000×E_раст]>0.05','Это диагностическое отношение, не измеренная предельная деформация',lambda x:x[:,8]/(x[:,7]*1000)>.05)
add('B11','X_bp','Два модуля отличаются более чем в 10 раз','несопоставимые столбцы','средняя','DICT','Оба поля являются модулями одного материала, одной оси, одинаковый тип измерения','max(E1/E2,E2/E1)>10','Названия исходных полей уже различны; объект первого неизвестен',lambda x:np.maximum(x[:,2]/x[:,7],x[:,7]/x[:,2])>10)
add('B12','X_bp','Два модуля отличаются более чем в 20 раз','несопоставимые столбцы','высокая','DICT','Одно физическое свойство, одна ось и одна партия','max(E1/E2,E2/E1)>20','Разные модульные характеристики могут существенно различаться',lambda x:np.maximum(x[:,2]/x[:,7],x[:,7]/x[:,2])>20)

# Единый исследовательский экран значений вне первых 23 и 40 строк, с намеренно простым порогом 25%.
for table in ('X_bp','X_nup'):
 X=D[table]['X']; cols=D[table]['headers']
 for boundary in (23,40):
  ref=X[:boundary,:]
  for j,name in enumerate(cols):
   if table=='X_nup' and j==0:continue # категориальный угол нельзя сравнивать как непрерывный
   # Для NUP нулевая строка 19 НЕ служит нижней границей физического рабочего режима.
   arr=ref[:,j]
   if table=='X_nup' and j in (1,2):arr=ref[(ref[:,1]>0)&(ref[:,2]>0),j]
   lo=float(np.min(arr));hi=float(np.max(arr))
   code=('B' if table=='X_bp' else 'N')+f'_E{boundary}_{j+1:02}'
   add(code,table,f'{name}: более чем на 25% ниже min или выше max первых {boundary}',
     'сильное отклонение от раннего эмпирического диапазона','ориентир','XLSX',
     f'Ранние строки [0,{boundary-1}], для NUP исключен контроль 19; распределение сопоставимо',
     f'x < {lo:.8g}×0.75 или x > {hi:.8g}×1.25',
     'Произвольный исследовательский запас; ранние 23/40 выбраны после изучения данных, не нормы',
     lambda x,j=j,lo=lo,hi=hi:(x[:,j]<.75*lo)|(x[:,j]>1.25*hi),kind='empirical')

# Генерируем сводку по четырем блокам с точными индексами в каждом файле.
partitions={'X_bp':[(0,23,'BP_0_22'),(23,1023,'BP_23_1022'),(0,40,'BP_0_39'),(40,1023,'BP_40_1022')],
            'X_nup':[(0,23,'NUP_0_22'),(23,1040,'NUP_23_1039'),(0,40,'NUP_0_39'),(40,1040,'NUP_40_1039'),(40,540,'NUP_40_539_0deg'),(540,1040,'NUP_540_1039_90deg')]}
meta={r['id']:r for r in RULES}
summary=[]
for r in RULES:
 t=r['table']
 for start,end,pid in partitions[t]:
  hits=[int(D[t]['ind'][i]) for i in range(start,end) if r['id'] in FLAGS.get((t,int(D[t]['ind'][i])),[])]
  summary.append({**{k:r[k] for k in ('id','table','title','category','level','source','assumption','condition','description','kind')},
   'partition':pid,'index_start':start,'index_end_inclusive':end-1,'n':end-start,'hits':len(hits),'share_percent':round(100*len(hits)/(end-start),4),
   'examples':'; '.join(map(str,hits[:12])),'source_links':' | '.join(SRC[s] for s in r['source'].split('|') if s in SRC)})

# Строки с подробностями; цифровой след/ранний выход не участвуют в высоком ранге.
rowout=[]
for t,dat in D.items():
 for idx,vals,tokens in dat['rows']:
  ids=FLAGS.get((t,idx),[])
  primary=[i for i in ids if meta[i]['kind']=='conditional']
  critical=[i for i in primary if meta[i]['level']=='высокая']
  mid=[i for i in primary if meta[i]['level']=='средняя']
  empirical=[i for i in ids if meta[i]['kind']=='empirical']
  digital=[i for i in ids if meta[i]['kind']=='digital']
  # Дублирующие взаимовложенные правила не увеличивают приоритет произвольно.
  group=set(meta[i]['category'] for i in primary)
  score=3*len(set(meta[i]['category'] for i in critical))+len(group)
  priority='сильный кандидат' if (critical and len(group)>=2) or len(critical)>=2 else ('кандидат' if critical or len(group)>=2 else ('контекстный флаг' if primary or empirical else 'цифровой след' if digital else 'нет флагов'))
  v=lambda j:float(vals[j]); ar={}
  if t=='X_bp':
   ar={'модуль_общий_ГПа':v(2),'модуль_растяж_ГПа':v(7),'прочность_МПа':v(8),'отвердитель_число':v(3),'поверхн_г_м2':v(6),
       'плотность_кг_м3':v(1),'т_экв_мм':v(6)/v(1),'σ_делить_на_E':v(8)/(v(7)*1000),'соотношение_матрица_наполнитель':v(0),'расход_смолы_г_м2':v(9)}
  else:
   ar={'угол_град':v(0),'шаг_число':v(1),'плотность_нашивки_число':v(2),'дистанция_мм_ЕСЛИ_BasePac':v(2)*.05}
  rowout.append({'table':t,'source_index':idx,'excel_row':idx+2,'segment_23':'ранние [0,22]' if idx<23 else 'поздние [23,...]',
   'segment_40':'ранние [0,39]' if idx<40 else 'поздние [40,...]',
   'priority':priority,'score':score,'independent_categories_count':len(group),'conditional_high':'|'.join(critical),
   'conditional_other':'|'.join(i for i in primary if i not in critical),'empirical_25pct':'|'.join(empirical),
   'digital_only':'|'.join(digital),'all_flags':'|'.join(ids),**ar})

rows_detail=[r for r in rowout if r['all_flags']]
# Многострочная таблица 0..2062 в порядке исходных индексов, без искусственного join.
def csv_out(name,rows):
 keys=list(dict.fromkeys(k for r in rows for k in r))
 with (OUT/name).open('w',encoding='utf-8-sig',newline='') as f:
  w=csv.DictWriter(f,fieldnames=keys,extrasaction='ignore');w.writeheader();w.writerows(rows)
 return (OUT/name)
csv_out('Кандидаты_по_строкам.csv',rows_detail)
csv_out('Все_строки_и_флаги.csv',rowout)
csv_out('Сводка_по_условным_правилам.csv',summary)
csv_out('Реестр_сценарных_правил.csv',[{**r,'source_links':' | '.join(SRC[s] for s in r['source'].split('|') if s in SRC)} for r in RULES])

# Список для обсуждения: отдельный приоритет по каждой таблице после границы (не включаем ранние).
priority_sort={'сильный кандидат':0,'кандидат':1,'контекстный флаг':2,'цифровой след':3,'нет флагов':4}
top=[]
for t,cut in (('X_bp',23),('X_nup',40)):
 arr=[r for r in rowout if r['table']==t and r['source_index']>=cut]
 arr.sort(key=lambda r:(priority_sort[r['priority']],-r['score'],r['source_index']))
 top+=arr[:60]
csv_out('Приоритетные_120_строк.csv',top)

manifest={'input':{fn:{'sha256':D[fn[:-5]]['sha'],'records':len(D[fn[:-5]]['rows'])} for fn in EXPECTED},
 'rules_count':len(RULES),'all_row_count':len(rowout),'flagged_rows':len(rows_detail),'seed':None,
 'simulation':False,'run_type':'детерминированные скрининговые критерии', 'python':sys.version.split()[0],'numpy':np.__version__,
 'note':'Значимость и FDR не применяются: границы и пороги исследовательские; не выполняется оценка p.'}
(OUT/'manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf-8')

print('RULES',len(RULES),'ROWS',len(rowout),'FLAGGED',len(rows_detail))
for t in ('X_bp','X_nup'):
 print('\n'+t)
 for rule in [r for r in RULES if r['table']==t and not r['kind']=='empirical']:
  s=[x for x in summary if x['id']==rule['id']]
  print(rule['id'],rule['title'],' '.join(f"{z['partition']}={z['hits']}/{z['n']}" for z in s[:4]))
 print('priorities late',Counter(r['priority'] for r in rowout if r['table']==t and r['source_index']>=(23 if t=='X_bp' else 40)))
 for row in [z for z in top if z['table']==t][:15]:
  print('TOP',row['source_index'],row['priority'],row['score'],row['conditional_high'],row['conditional_other'])
