"""Адресная физическая проверка PH01–PH12, ред. 1.0.
Входы: независимые исходные CSV из Work и опубликованная табл. 8 Орлова.
Без изменения оригиналов; все новые значения сохраняются с метками статуса источников.
"""
from __future__ import annotations
import sys, json, hashlib, math, platform, pathlib, itertools
import numpy as np
import pandas as pd
from scipy import stats, special
from scipy.special import logsumexp
from scipy.stats import norm, truncnorm
from matplotlib import pyplot as plt
from matplotlib import rcParams

ROOT = pathlib.Path(__file__).resolve().parent.parent
IN, OUT, FIG, LOG = (ROOT/x for x in ('input','results','figures','logs'))
for p in (OUT,FIG,LOG): p.mkdir(exist_ok=True, parents=True)
SEED=20261117
rng=np.random.default_rng(SEED)
rcParams['font.family']='DejaVu Sans'
rcParams['axes.grid']=True
rcParams['grid.alpha']=0.25

BP=pd.read_csv(IN/'bp_original.csv')
NUP=pd.read_csv(IN/'nup_original.csv')
source=pd.read_csv(IN/'scientific_regimes.csv')
effects=pd.read_csv(IN/'scientific_effects.csv')
assert BP.shape[0]==1023 and NUP.shape[0]==1040
assert BP.iloc[:,0].tolist()==list(range(1023)) and NUP.iloc[:,0].tolist()==list(range(1040))
expected={'X_bp.xlsx':'14b6a82bdc7511c15a8e58397cf42855e9ffa51baa289b8253cec288dca812c8',
          'X_nup.xlsx':'1c7aa1be64596020f5621ca72f0d0de43d2dc689ca48ff2229bb393f1e08cb52'}
for fn,hexd in expected.items():
 d=hashlib.sha256((IN/fn).read_bytes()).hexdigest();assert d==hexd,(fn,d)

step_col='Шаг нашивки'; density_col='Плотность нашивки'; angle_col='Угол нашивки, град'; idx_col=NUP.columns[0]
E=NUP.iloc[:40].copy(); L=NUP.iloc[40:].copy()
ref=source[(source.source_id=='ORL') & (source['figure_or_table']=='табл. 8') & (source['metric']=='толщина пластины')].copy()
ref['step_mm']=pd.to_numeric(ref.step_mm, errors='coerce');ref['density_basepac']=pd.to_numeric(ref.density_basepac,errors='coerce');ref['thickness_mm']=pd.to_numeric(ref.value,errors='coerce')
ref=ref.dropna(subset=['step_mm','density_basepac','thickness_mm']).sort_values(['step_mm','density_basepac']).copy()
assert len(ref)==20,('Неполная таблица 8',len(ref))
assert ref['step_mm'].tolist()==[4]*4+[5]*4+[7]*4+[9]*4+[10]*4
assert ref['density_basepac'].tolist()==[47,57,60,70]*5
# Независимый контроль значений h по веб-публикации (перепроверены по индексированному тексту).
assert np.allclose(ref.thickness_mm.to_numpy(),[4.4,3.9,4.2,3.2,4.0,3.6,3.5,3.1,4.4,3.6,3.6,3.2,4.0,3.25,3.3,3.1,3.9,3.3,3.2,3.0])
ref=ref[['step_mm','density_basepac','thickness_mm','link']]
ref.to_csv(OUT/'PH06_орлов_таблица8_толщина.csv',index=False)

# PH01: полное соответствие упорядоченного перечня без придуманного маппинга образцов.
pairs=list(zip(ref.step_mm.astype(int),ref.density_basepac.astype(int)))
records=[]
for angle in (0,90):
 d=E[E[angle_col]==angle].copy()
 actual=[(int(a),int(b)) for a,b in zip(d[step_col],d[density_col]) if (a>0 and b>0)]
 canon=[x for x in pairs if x in actual]
 for j,(step,density) in enumerate(pairs,1):
  match=d[(d[step_col]==step)&(d[density_col]==density)]
  records.append({'angle_xlsx':angle,'Orlov_table8_order':j,'step':step,'density':density,
    'in_xlsx':len(match)==1,'source_index':int(match[idx_col].iloc[0]) if len(match) else np.nan,
    'within_angle_order':int(np.where(d.index==match.index[0])[0][0])+1 if len(match) else np.nan,
    'position_in_orlov_subsequence':canon.index((step,density))+1 if (step,density) in canon else np.nan,
    'physical_id_proven':False})
 assert actual==canon,(angle,actual,canon)
 pd.DataFrame([{'angle':angle,'nonzero_rows':len(actual),'exact_order_subsequence':actual==canon,
     'absent_pairs':str(set(pairs)-set(actual)),'zero_rows':int(((d[step_col]==0)&(d[density_col]==0)).sum())}]).to_csv(OUT/f'PH01_сводка_{angle}.csv',index=False)
res01=pd.DataFrame(records);res01.to_csv(OUT/'PH01_grid_provenance.csv',index=False)

# PH02: единица BasePac относится к источнику; в XLSX подстановка сценарная.
unit=pd.DataFrame({'density_basepac':[47,57,60,70]})
unit['spacing_mm_conditional']=unit.density_basepac*0.05
unit['relative_roving_lines_per_mm_conditional']=1/unit.spacing_mm_conditional
unit['supported_in_orlov']=True;unit['confirmed_units_xlsx']=False
unit.to_csv(OUT/'PH02_units.csv',index=False)

# PH03: наложение групп на индекс; на оригинале угол конфаундирован с порядком
ranges=[]
for name,d in [('ранний 0',NUP.iloc[:20]),('ранний 90',NUP.iloc[20:40]),('поздний 0',NUP.iloc[40:540]),('поздний 90',NUP.iloc[540:1040])]:
 ranges.append({'segment':name,'n':len(d),'index_min':int(d[idx_col].min()),'index_max':int(d[idx_col].max()),
  'unique_angles':','.join(str(int(v)) for v in d[angle_col].unique()),'label_equals_order_block':True})
pd.DataFrame(ranges).to_csv(OUT/'PH03_angle_evidence.csv',index=False)

# PH04: параметрический KS, сравнения и вероятность отсутствия нулевого режима.
A=E[E[angle_col]==0].copy();B=A[(A[step_col]>0)&(A[density_col]>0)].copy()
late0=L[L[angle_col]==0];late90=L[L[angle_col]==90]
rec=[]
for label,early in [('A_включая_0',A),('B_исключая_0',B),('C_угол_90',E[E[angle_col]==90])]:
 for var in [step_col,density_col]:
  mu=early[var].mean();sd=early[var].std(ddof=1)
  observed=late90[var].to_numpy() if label=='C_угол_90' else late0[var].to_numpy()
  for mdl,dist in [('Normal',norm(mu,sd)),('Folded_Normal',None),('Truncated_Normal',truncnorm((0-mu)/sd,np.inf,loc=mu,scale=sd))]:
   if mdl=='Folded_Normal':
    cdf=lambda x,mu=mu,sd=sd: norm.cdf((np.asarray(x)-mu)/sd)-norm.cdf((-np.asarray(x)-mu)/sd)
   else: cdf=dist.cdf
   val=float(stats.kstest(observed,cdf).statistic)
   rec.append({'base':label,'variable':var,'model':mdl,'mu_early':mu,'sd_early_ddof1':sd,
    'n_early':len(early),'n_late':len(observed),'KS_fixed_early_parameters':val,
    'note':'Подбор по раннему режиму; граница и модель исследовательские'})
pd.DataFrame(rec).to_csv(OUT/'PH04_zero_scenarios.csv',index=False)
# Bayesian posterior predictive is explicit alternative to plug-in Bernoulli 1/20
n=500; a,b=1.5,19.5
p_post=float(np.exp(special.betaln(a,b+n)-special.betaln(a,b)))
zero={'p_empirical':1/20,'expected_zero_if_fixed_p':500/20,
      'P_zero_in_500_fixed_p':0.95**500,
      'P_zero_in_500_Jeffreys_posterior_predictive':p_post,
      'Jeffreys_posterior_a_b':[a,b],
      'observed_exact_zero_late0':int(((late0[step_col]==0)&(late0[density_col]==0)).sum()),
      'upper_95pct_one_sided_frequency_bound_zero_in_500':1-0.05**(1/500),
      'interpretation':'Серия из 20 режимов не является случайными независимыми испытаниями Бернулли; обе вероятности только условные сценарии'}
(OUT/'PH04_zero_mixture_probabilities.json').write_text(json.dumps(zero,ensure_ascii=False,indent=2))

# PH05-07: опубликованная толщина, 20 ячеек без независимых повторов и формального шума.
mat=ref.pivot(index='step_mm',columns='density_basepac',values='thickness_mm').sort_index().sort_index(axis=1)
assert mat.shape==(5,4)
step_con=[]
for density in mat.columns:
 step_con.append({'density':int(density),'thickness_4':float(mat.loc[4,density]),'thickness_10':float(mat.loc[10,density]),
 'delta_h_10_minus_4_mm':float(mat.loc[10,density]-mat.loc[4,density]),
 'mean_short_4_5':float(mat.loc[[4,5],density].mean()),
 'mean_long_7_9_10':float(mat.loc[[7,9,10],density].mean()),
 'delta_long_minus_short_mm':float(mat.loc[[7,9,10],density].mean()-mat.loc[[4,5],density].mean())})
pd.DataFrame(step_con).to_csv(OUT/'PH05_step_contrasts.csv',index=False)
space_con=[]
for step in mat.index:
 space_con.append({'step':int(step),'h_47_mm':float(mat.loc[step,47]),'h_70_mm':float(mat.loc[step,70]),
    'delta_h_70_minus_47_mm':float(mat.loc[step,70]-mat.loc[step,47]),
    'h_57_60_mean_mm':float(mat.loc[step,[57,60]].mean()),'delta_h_57_60_minus_70_mm':float(mat.loc[step,[57,60]].mean()-mat.loc[step,70]),
    'spearman_density_thickness':float(stats.spearmanr(mat.columns.to_numpy(),mat.loc[step].to_numpy()).statistic)})
sc=pd.DataFrame(space_con);sc.to_csv(OUT/'PH06_spacing_contrasts.csv',index=False)
# Exact ANOVA decomposition of balanced 5x4 with one observation per cell (no independent error df).
y=mat.to_numpy(); grand=float(y.mean());row_mean=y.mean(axis=1);col_mean=y.mean(axis=0)
ss_total=((y-grand)**2).sum();ss_step=4*((row_mean-grand)**2).sum();ss_dens=5*((col_mean-grand)**2).sum();interaction=y-row_mean[:,None]-col_mean[None,:]+grand;ss_int=(interaction**2).sum()
inter={'n_cells':20,'grand_mean_thickness_mm':grand,'ss_total':float(ss_total),'ss_step':float(ss_step),'ss_density':float(ss_dens),'ss_interaction_unreplicated':float(ss_int),
'fraction_variance_step':float(ss_step/ss_total),'fraction_variance_density':float(ss_dens/ss_total),'fraction_variance_interaction':float(ss_int/ss_total),
'additive_R2_descriptive':float((ss_step+ss_dens)/ss_total),'interaction_residual_rms_mm':float(np.sqrt(np.mean(interaction**2))),
'independent_plate_replicates':None,'formal_interaction_p':None,
'warning':'Полная модель step*density насыщена: без повторов шум и взаимодействие неразличимы'}
(OUT/'PH07_interactions.json').write_text(json.dumps(inter,ensure_ascii=False,indent=2))
# Sensitivity bootstrap across 5 different step levels, not uncertainty of physical manufacturing.
base_diff=sc.delta_h_70_minus_47_mm.to_numpy(); boot=np.mean(rng.choice(base_diff,size=(5000,5),replace=True),axis=1)
bs={'mean_delta_70_47_mm':float(base_diff.mean()),'range_by_step_mm':[float(base_diff.min()),float(base_diff.max())],
'bootstrap_step_level_sensitivity_2_5_97_5':[float(x) for x in np.quantile(boot,[.025,.975])],
'bootstrap_unit':'5 уникальных шагов (НЕ независимые изготовленные пластины)',
'not_measurement_confidence_interval':True}
(OUT/'PH06_thickness_sensitivity.json').write_text(json.dumps(bs,ensure_ascii=False,indent=2))
# permutation under hypothetical exchangeability within each fixed step and/or density
# joint scan family of two explorative stats, permutation restricted within other factor
Bperm=9999
obs_dens=float(np.corrcoef(np.tile(np.arange(4),5), y.flatten())[0,1]);
obs_step=float(np.corrcoef(np.repeat(np.arange(5),4),y.flatten())[0,1]);
null_d=np.empty(Bperm);null_s=np.empty(Bperm)
for i in range(Bperm):
 p_d=np.vstack([rng.permutation(row) for row in y])
 p_s=np.column_stack([rng.permutation(col) for col in y.T])
 null_d[i]=np.corrcoef(np.tile(np.arange(4),5),p_d.flatten())[0,1]
 null_s[i]=np.corrcoef(np.repeat(np.arange(5),4),p_s.flatten())[0,1]
p_d=(1+np.sum(np.abs(null_d)>=abs(obs_dens)))/(Bperm+1)
p_s=(1+np.sum(np.abs(null_s)>=abs(obs_step)))/(Bperm+1)
permutation={'B':Bperm,'seed':SEED,'density_index_corr':obs_dens,'step_index_corr':obs_step,
'p_density_within_steps':p_d,'p_step_within_densities':p_s,
'Holm_Bonferroni_two_tests':{'density':float(min(1,2*p_d)) if p_d<=p_s else float(p_d),
   'step':float(min(1,2*p_s)) if p_s<=p_d else float(p_s)},
'validity':'Демонстрационная условная рандомизация матрицы режимов, не доказанный случайный дизайн изготовленных пластин и не производственная статистическая значимость'}
(OUT/'PH05_PH06_exploratory_permutation.json').write_text(json.dumps(permutation,ensure_ascii=False,indent=2))

# published table 3 separate outcomes: no linkage to XLSX, no direct mechanical targets per regime.
abs_aggregates=effects[(effects.source_id=='ABS') & (effects['figure_or_table']=='табл. 3')].copy()
rows=[]
for met,d in abs_aggregates.groupby('metric'):
 try:
  stitched=float(pd.to_numeric(d.loc[d.regime.str.contains('нашивка',na=False),'value'],errors='coerce').iloc[0]);
  control=float(pd.to_numeric(d.loc[d.regime.str.contains('контроль',na=False),'value'],errors='coerce').iloc[0]);
 except Exception:continue
 rows.append({'metric':met,'stitch_approx':stitched,'control':control,'difference_approx':stitched-control,'ratio_approx':stitched/control,
 'note':'Нашивные значения ~, контроль ± с неустановленным типом интервала. Только выбранная область режимов; виды испытаний нельзя объединять'})
pd.DataFrame(rows).to_csv(OUT/'PH05_PH10_author_aggregates.csv',index=False)

# PH08: поздние NUP как сценарный перевод, проверяем только диапазоны опубликованного плана
rec=[]
for angle,d in L.groupby(angle_col,sort=True):
 f=pd.DataFrame({'source_index':d[idx_col].astype(int),'angle_xlsx':int(angle),'step':d[step_col].astype(float),
 'density':d[density_col].astype(float)})
 f['spacing_mm_IF_BasePac']=.05*f.density
 f['step_in_4_10']=f.step.between(4,10,inclusive='both')
 f['density_in_47_70']=f.density.between(47,70,inclusive='both')
 f['both_in_published_ranges']=f.step_in_4_10&f.density_in_47_70
 f['step_positive']=f.step>0;f['density_positive']=f.density>0
 f['both_positive']=f.step_positive&f.density_positive
 f['step_exact_grid']=f.step.isin([4,5,7,9,10]);f['density_exact_grid']=f.density.isin([47,57,60,70]);f['exact_pair']=f.step_exact_grid&f.density_exact_grid
 f['step_integer']=np.isclose(f.step,np.round(f.step),rtol=0,atol=1e-12)
 f['density_integer']=np.isclose(f.density,np.round(f.density),rtol=0,atol=1e-12)
 f['outside_published_ranges']=~f.both_in_published_ranges
 f['outside_unsupported_not_impossible']=f.outside_published_ranges
 rec.append(f)
all_late=pd.concat(rec).sort_values('source_index');all_late.to_csv(OUT/'PH08_physical_scenarios_rows.csv',index=False)
count_rows=[]
for angle,d in all_late.groupby('angle_xlsx'):
 n=len(d)
 for field in ['step_in_4_10','density_in_47_70','both_in_published_ranges','both_positive','exact_pair','step_integer','density_integer']:
  k=int(d[field].sum());
  # descriptive iid Wilson interval only, not physical/serial confidence
  low,hi=stats.binomtest(k,n).proportion_ci(confidence_level=.95,method='wilson')
  count_rows.append({'angle_xlsx':angle,'criterion':field,'k':k,'n':n,'fraction':k/n,
  'Wilson_low_iid_assumption':float(low),'Wilson_high_iid_assumption':float(hi),
  'unit_assumption':'step: mm; density: BasePac conditional (только у Орлова)'})
pd.DataFrame(count_rows).to_csv(OUT/'PH08_physical_scenarios.csv',index=False)

# PH09 models: fixed pre-early params, separately for angles, compare common-scale densities and forecast stats
# Normal, abs(Normal), positive-truncated Normal, and grid+jitter (5x4 early design excluding zero for shape)
from scipy.stats import spearmanr
models=['normal','folded','trunc0','grid_jitter']
# Раздельные фиксированные seed для четырех рецептов и двух углов
fit_rows=[]; simulations=[]
for angle,late in [(0,late0),(90,late90)]:
 early=E[E[angle_col]==angle]
 X=late[[step_col,density_col]].to_numpy(float)
 m=np.array([early[step_col].mean(),early[density_col].mean()]);s=np.array([early[step_col].std(ddof=1),early[density_col].std(ddof=1)])
 grid_e=early[(early[step_col]>0)&(early[density_col]>0)][[step_col,density_col]].to_numpy(float)
 # Early-derived widths: half smallest positive increment in each factor, fixed before looking at late
 gs=np.array([.5*np.diff(np.unique(grid_e[:,j])).min() for j in range(2)])
 def logpdf_col(model,vals,j):
  if model=='normal':return norm.logpdf(vals,m[j],s[j])
  if model=='folded':return np.logaddexp(norm.logpdf(vals,m[j],s[j]),norm.logpdf(-vals,m[j],s[j])) if np.all(vals>=0) else np.where(vals>=0,np.logaddexp(norm.logpdf(vals,m[j],s[j]),norm.logpdf(-vals,m[j],s[j])),-np.inf)
  if model=='trunc0':return truncnorm.logpdf(vals,-m[j]/s[j],np.inf,loc=m[j],scale=s[j])
  return logsumexp(norm.logpdf(vals[:,None],grid_e[None,:,j],gs[j]),axis=1)-np.log(len(grid_e))
 def simulate(model,r):
  if model=='normal':return r.normal(m,s,size=(500,2))
  if model=='folded':return np.abs(r.normal(m,s,size=(500,2)))
  if model=='trunc0':
   return np.column_stack([truncnorm.rvs(-m[j]/s[j],np.inf,loc=m[j],scale=s[j],size=500,random_state=r) for j in range(2)])
  p=r.integers(0,len(grid_e),size=(500,2)) # independent marginal mixture, not bootstrap whole rows
  return np.column_stack([grid_e[p[:,j],j]+r.normal(0,gs[j],size=500) for j in range(2)])
 for model in models:
  lpdf=sum(logpdf_col(model,X[:,j],j) for j in range(2))
  obs_mean_ll=float(lpdf.mean())
  # KS based on simulation control: 999 sims for min fraction within ranges, 2 continuous vars, correlation, negative
  r=np.random.default_rng(SEED+angle*100+models.index(model))
  vals=[]
  for k in range(999):
   sim=simulate(model,r)
   vals.append([float(np.mean((sim[:,0]>=4)&(sim[:,0]<=10)&(sim[:,1]>=47)&(sim[:,1]<=70))),
     float(np.mean(np.any(sim<=0,axis=1))),float(spearmanr(sim[:,0],sim[:,1]).statistic),
     float(np.std(sim[:,0],ddof=1)),float(np.std(sim[:,1],ddof=1))])
  vals=np.array(vals)
  obs=np.array([float(np.mean((X[:,0]>=4)&(X[:,0]<=10)&(X[:,1]>=47)&(X[:,1]<=70))),
   float(np.mean(np.any(X<=0,axis=1))),float(spearmanr(X[:,0],X[:,1]).statistic),
   float(np.std(X[:,0],ddof=1)),float(np.std(X[:,1],ddof=1))])
  vars=['share_in_paper_ranges','share_any_nonpositive','spearman_step_density','sd_step','sd_density']
  for j,nm in enumerate(vars):
   simulations.append({'angle':angle,'model':model,'statistic':nm,'observed':float(obs[j]),
    'sim_median':float(np.median(vals[:,j])),'sim_q025':float(np.quantile(vals[:,j],.025)),
    'sim_q975':float(np.quantile(vals[:,j],.975)),
    'outside_95pct_sim_envelope':bool((obs[j]<np.quantile(vals[:,j],.025)) or(obs[j]>np.quantile(vals[:,j],.975))),
    'B_sim':999,'seed':SEED+angle*100+models.index(model)})
  fit_rows.append({'angle':angle,'model':model,'n_late':len(late),'early_mu_step':m[0],'early_sd_step':s[0],
   'early_mu_density':m[1],'early_sd_density':s[1],
   'grid_noise_sd_step':gs[0] if model=='grid_jitter' else np.nan,
   'grid_noise_sd_density':gs[1] if model=='grid_jitter' else np.nan,
   'avg_joint_log_density_nats_per_row':obs_mean_ll,
   'fixed_early_params':True,'tuned_late':False})
pd.DataFrame(fit_rows).to_csv(OUT/'PH09_predictive_models.csv',index=False)
pd.DataFrame(simulations).to_csv(OUT/'PH09_predictive_envelopes.csv',index=False)
# max-stat perm for within-angle correlations (central inferential test, 9999), conditioned on fixed angle groups
obs_r=np.array([stats.spearmanr(late0[step_col],late0[density_col]).statistic,stats.spearmanr(late90[step_col],late90[density_col]).statistic]);obsmax=float(np.max(np.abs(obs_r)))
r=np.random.default_rng(SEED+88);null=np.empty(9999)
for i in range(9999):
 null[i]=max(abs(stats.spearmanr(late0[step_col].to_numpy(),r.permutation(late0[density_col].to_numpy())).statistic),
   abs(stats.spearmanr(late90[step_col].to_numpy(),r.permutation(late90[density_col].to_numpy())).statistic))
(OUT/'PH09_rank_dependence.json').write_text(json.dumps({'observed_by_angle':{'0':float(obs_r[0]),'90':float(obs_r[1])},'maxabs':obsmax,'maxstat_permutation_p':float((1+np.sum(null>=obsmax))/10000),'B':9999,'seed':SEED+88,
 'warning':'Перестановка строк плотности внутри каждого угла предполагает обменность во времени'},ensure_ascii=False,indent=2))

# PH10: exact properties of BP, no borrowed targets from sources.
property_map={
 'Соотношение матрица-наполнитель':('компонентное соотношение','без установленной базы','не является механической целью'),
 'Плотность, кг/м3':('объемная плотность материала','кг/м³','не равна плотности нашивки BasePac'),
 'модуль упругости, ГПа':('модуль упругости, неуточненная методика','ГПа','не отождествлять с растяжением или изгибом без паспорта'),
 'Количество отвердителя, м.%':('массовый процент, база не определена','м.%','нет данных о составе ORL по строкам BP'),
 'Содержание эпоксидных групп,%_2':('содержание эпоксидных групп','%, база не указана','показатель связующего; нет прямого эквивалента табл. 8'),
 'Температура вспышки, С_2':('температура вспышки','°C по заголовку','методика отсутствует'),
 'Поверхностная плотность, г/м2':('поверхностная плотность','г/м²','не равна BasePac'),
 'Модуль упругости при растяжении, ГПа':('модуль при растяжении композита','ГПа','ORL Eb = изгиб; Fiber E = волокно, обе величины не равны'),
 'Прочность при растяжении, МПа':('прочность при растяжении композита','МПа','ORL σb/s/d = изгиб, нельзя переносить как растяжение'),
 'Потребление смолы, г/м2':('потребление смолы','г/м²','нет первичных значений по режимам ORL')}
mp=[]
for name in BP.columns[1:]:
 t,u,lim=property_map[name];mp.append({'dataset':'X_bp','xlsx_column':name,'interpretation':t,'xlsx_unit_status':u,
  'Orlov_comparable_target':'нет без паспорта серии и схемы испытаний','limitation':lim,'sample_ID_mapping':'не установлено',
  'source_primary':'https://mai.ru/upload/iblock/8c2/Dissertatsiya_Orlov.pdf'})
for name in NUP.columns[1:]:
 t,u,lim={'Угол нашивки, град':('угол нашивки или направление купона','град. в XLSX','в ORL [0°,90°] схема укладки; 0° и 90° при вырезании'),
 'Шаг нашивки':('параметр шага','единица XLSX неизвестна','в ORL Δ, мм; условное сопоставление'),
 'Плотность нашивки':('параметр BasePac?','единица XLSX неизвестна','в ORL условные единицы ×0.05 мм; условное сопоставление')}[name]
 mp.append({'dataset':'X_nup','xlsx_column':name,'interpretation':t,'xlsx_unit_status':u,
 'Orlov_comparable_target':'технологические режимы условно','limitation':lim,'sample_ID_mapping':'не установлено',
 'source_primary':'https://mai.ru/upload/iblock/8c2/Dissertatsiya_Orlov.pdf'})
pd.DataFrame(mp).to_csv(OUT/'PH10_property_crosswalk.csv',index=False)

# PH11 angle contrasts with iid/bootstrap and nonparametric scenario: confounded block order.
anglecomps=[]
for j_name,name in enumerate([step_col,density_col]):
 x=late0[name].to_numpy();y=late90[name].to_numpy();diff=float(y.mean()-x.mean())
 r=np.random.default_rng(SEED+101+j_name)
 bix=r.integers(0,500,size=(5000,500));biy=r.integers(0,500,size=(5000,500));
 boot=y[biy].mean(axis=1)-x[bix].mean(axis=1)
 anglecomps.append({'name':name,'mean0':x.mean(),'mean90':y.mean(),'difference_90_minus_0':diff,
  'iid_bootstrap_95_low':float(np.quantile(boot,.025)),'iid_bootstrap_95_high':float(np.quantile(boot,.975)),
  'causal_angle_effect_identifiable':False,'reason':'angle и порядковый блок полностью совпадают'})
pd.DataFrame(anglecomps).to_csv(OUT/'PH11_anisotropy.csv',index=False)

# PH12 staged evidence with proof requirements
levels=[
 (1,'Совпадение технологической сетки','подтверждено численно','Все 20 узлов ORL присутствуют при NUP 90°, 19/20 при 0°, порядок совпадает','Неидентифицированная типовая сетка или копирование плана без испытаний'),
 (2,'Та же физическая экспериментальная серия','не установлено','Нет журнала пластин/купонов, нет карты угла/контроля, нет сырого паспорта XLSX','Ручное составление по публикации'),
 (3,'Соответствие X_bp и X_nup','не установлено','Совпадение индексов не удостоверяет пары; разные размеры ранних блоков','Независимые таблицы без общего ID'),
 (4,'Исторический генератор поздних тысяч','не установлено','Распределительные модели совместимы, точный PRNG/seed не восстановлен','Другая процедура измерения/симуляции или совместимый стохастический код')]
pd.DataFrame(levels,columns=['level','claim','status','evidence','strongest_alternative']).to_csv(OUT/'PH12_provenance_levels.csv',index=False)

# Pictures (single plots, no joint subplots).
def save(name):
 plt.tight_layout();plt.savefig(FIG/(name+'.png'),dpi=160,bbox_inches='tight');plt.savefig(FIG/(name+'.svg'),bbox_inches='tight');plt.close()
plt.figure(figsize=(8,5))
for angle,mark in [(0,'o'),(90,'s')]:
 sub=E[(E[angle_col]==angle)&(E[step_col]>0)]
 plt.scatter(sub[step_col]+(-.07 if angle==0 else .07),sub[density_col],label=f'X_nup, {angle}°, n={len(sub)}',marker=mark,s=45,alpha=.85)
plt.scatter(ref.step_mm,ref.density_basepac,facecolors='none',edgecolors='black',s=180,linewidth=1.3,label='Орлов: табл. 8, 20 узлов')
plt.xlabel('Шаг (мм только по источнику Орлова)');plt.ylabel('Плотность (у.е. BasePac только по Орлову)')
plt.title('PH01. Совпадение сетки режимов и отсутствующая пара (4, 47)');plt.legend(fontsize=8)
save('PH01_совпадение_сеток')

plt.figure(figsize=(8,5));im=plt.imshow(mat.to_numpy(),aspect='auto',origin='lower',cmap='viridis');
plt.xticks(np.arange(4),[str(int(x)) for x in mat.columns]);plt.yticks(np.arange(5),[str(int(x)) for x in mat.index]);
for i in range(5):
 for j in range(4):plt.text(j,i,f'{mat.iloc[i,j]:.2g}',ha='center',va='center',color='white' if mat.iloc[i,j]<3.65 else 'black',fontsize=9)
plt.colorbar(im,label='Толщина пластины, мм (Орлов, табл. 8)')
plt.xlabel('Плотность BasePac, у.е.');plt.ylabel('Шаг, мм')
plt.title('PH06. Опубликованная толщина пластин, 20 режимов, без реплик');save('PH06_толщина_орлов')

plt.figure(figsize=(8,5))
for angle,ls in [(0,'-'),(90,'--')]:
 dat=all_late[all_late.angle_xlsx==angle]
 for axis,col in [('плотность','density')]:
  xx=np.sort(dat[col].to_numpy()); yy=np.arange(1,len(xx)+1)/len(xx)
  plt.plot(xx,yy,ls,label=f'Поздний NUP {angle}°, n=500')
plt.axvline(47,linestyle=':',color='grey',label='47 у.е. Орлова');plt.axvline(70,linestyle=':',color='black',label='70 у.е. Орлова')
plt.title('PH08. Плотность поздних NUP относительно опубликованного диапазона')
plt.xlabel('Значение колонки NUP (у.е. только при гипотезе BasePac)');plt.ylabel('Эмпирическая CDF');plt.legend(fontsize=8)
save('PH08_плотности_поздние')

plt.figure(figsize=(8,5))
for angle,marker in [(0,'.'),(90,'x')]:
 dat=all_late[all_late.angle_xlsx==angle]
 plt.scatter(dat.step,dat.density,marker=marker,s=16,alpha=.35,label=f'Поздние NUP {angle}°, n=500')
plt.scatter(ref.step_mm,ref.density_basepac,facecolors='none',edgecolors='black',s=115,label='Режимы Орлова',linewidths=1)
plt.xlabel('Шаг NUP (единица не подтверждена)');plt.ylabel('Плотность NUP (единица не подтверждена)')
plt.title('PH08. Поздние непрерывные значения и исходная сетка');plt.legend(fontsize=8)
save('PH08_совместимость_области')

plt.figure(figsize=(8,5))
f=pd.read_csv(OUT/'PH09_predictive_models.csv')
for angle in (0,90):
 d=f[f.angle==angle]
 plt.plot(d.model,d.avg_joint_log_density_nats_per_row,marker='o',label=f'Поздние {angle}°, n=500')
plt.ylabel('Средний log density, нат/строку (больше лучше)');plt.title('PH09. Прогнозные плотности с фиксированными ранними параметрами');plt.xlabel('Семейство модели');plt.legend();save('PH09_логарифмические_плотности')

plt.figure(figsize=(8,5))
d=sc
plt.plot(d.step,d.delta_h_70_minus_47_mm,marker='o')
plt.axhline(0,color='black',linestyle=':');plt.xlabel('Шаг, мм');plt.ylabel('h(70) − h(47), мм');
plt.title('PH06. Контраст толщины при фиксированном шаге, 5 условий');save('PH06_контраст_толщины')

runtime={'python':platform.python_version(),'numpy':np.__version__,'pandas':pd.__version__,'scipy':stats.__version__ if hasattr(stats,'__version__') else __import__('scipy').__version__,
 'seed':SEED,'bootstrap_repeats':5000,'permutation_repeats':9999,'model_simulation_repeats':999,'original_xlsx_sha256':expected,
 'expected_data_shapes':{'X_bp':[1023,10],'X_nup':[1040,3]}}
(LOG/'run_config.json').write_text(json.dumps(runtime,ensure_ascii=False,indent=2))
summary={'source_grid_complete':len(ref)==20,'early0_present':19,'early90_present':20,'early0_zero':1,
'late0_n':len(late0),'late90_n':len(late90),'thickness':inter,'thickness_contrast':bs,'zero':zero,'permutation':permutation}
(OUT/'PH_summaries.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2))
print(json.dumps({'completed':'PH01–PH12 addressed','thickness':inter,'zeros':zero,'scenario_percentages':pd.read_csv(OUT/'PH08_physical_scenarios.csv')[['angle_xlsx','criterion','fraction']].to_dict('records'),
'predictive_log_density':pd.read_csv(OUT/'PH09_predictive_models.csv')[['angle','model','avg_joint_log_density_nats_per_row']].to_dict('records'),
'rank_corr':json.loads((OUT/'PH09_rank_dependence.json').read_text())},ensure_ascii=False,indent=2))
