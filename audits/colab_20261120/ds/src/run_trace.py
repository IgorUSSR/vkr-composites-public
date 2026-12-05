#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Цифровые следы исходных OOXML: DS01-DS06. Исходные XLSX не изменяются."""
from __future__ import annotations
import argparse, csv, hashlib, json, logging, math, os, platform, re, sys, time, zipfile
from collections import Counter
from datetime import datetime, timezone
from decimal import Decimal, ROUND_HALF_EVEN
from pathlib import Path
import xml.etree.ElementTree as ET
import numpy as np
from scipy import stats, optimize
import scipy

SEED = 20261118
B = 999
B_SIM = 999
INPUT_HASHES = {
 'X_bp.xlsx':'14b6a82bdc7511c15a8e58397cf42855e9ffa51baa289b8253cec288dca812c8',
 'X_nup.xlsx':'1c7aa1be64596020f5621ca72f0d0de43d2dc689ca48ff2229bb393f1e08cb52'
}
NAMESPACE = '{http://schemas.openxmlformats.org/spreadsheetml/2006/main}'
M = NAMESPACE


def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def csv_out(path, rows, keys=None):
 rows=list(rows)
 if not rows: return
 keys=list(keys or rows[0].keys())
 with open(path,'w',newline='',encoding='utf-8-sig') as f:
  w=csv.DictWriter(f,keys,extrasaction='ignore');w.writeheader();w.writerows(rows)
def json_out(path,obj): Path(path).write_text(json.dumps(obj,ensure_ascii=False,indent=2,default=lambda x:float(x) if isinstance(x,np.floating) else int(x) if isinstance(x,np.integer) else str(x)),encoding='utf-8')
def safe(x): return x if np.isfinite(x) else None

def dec_features(token):
 d=Decimal(token)
 exp = d.as_tuple().exponent
 sig = len(d.normalize().as_tuple().digits) if d!=0 else 1
 fract = max(0, -exp)
 in_exp=('e' in token.lower())
 return {'token':token,'dec_places':fract,'sig_digits':sig,'scientific':int(in_exp),
         'integer':int(d==d.to_integral_value()),'zero':int(d==0),'negative':int(d<0),
         'trailing_dot_zero':int(token.endswith('.0'))}

def read_xlsx_ooxml(path):
 p=Path(path)
 with zipfile.ZipFile(p) as z:
  members=z.namelist()
  sx=ET.fromstring(z.read('xl/sharedStrings.xml')) if 'xl/sharedStrings.xml' in members else None
  shared=[] if sx is None else [''.join(t.text or '' for t in si.iter(M+'t')) for si in sx.findall(M+'si')]
  root=ET.fromstring(z.read('xl/worksheets/sheet1.xml'))
  rows=root.find(M+'sheetData').findall(M+'row')
  styles=ET.fromstring(z.read('xl/styles.xml'))
  fmt_defs={int(o.attrib['numFmtId']):o.attrib.get('formatCode') for o in styles.findall('.//'+M+'numFmt')}
  xf=list(styles.find(M+'cellXfs'))
  headers=[]; cells=[]; matrix=[]
  for c in rows[0]:
   if c.tag==M+'c' and c.attrib.get('r')!='A1':
    v=c.findtext(M+'v')
    headers.append(shared[int(v)] if c.attrib.get('t')=='s' else (v or ''))
  for position,row in enumerate(rows[1:]):
   rr=[]
   for ci,c in enumerate(row):
    if c.tag != M+'c':continue
    token=c.findtext(M+'v')
    formula=c.findtext(M+'f')
    typ=c.attrib.get('t','n');sty=int(c.attrib.get('s','0'))
    fmtid=int(xf[sty].attrib.get('numFmtId','0'))
    value=float(token) if typ in ('n','') and token is not None else None
    feat=dec_features(token) if value is not None else {}
    rr.append(value)
    cells.append({'file':p.name,'sheet':'Sheet1','position':position,'index':position,
       'coord':c.attrib.get('r'),'column':('source_index' if ci==0 else headers[ci-1]),
       'cell_type':typ,'style_id':sty,'numfmt_id':fmtid,'numfmt_code':fmt_defs.get(fmtid,('General' if fmtid==0 else 'builtin_'+str(fmtid))),
       'formula':formula or '','token':token,'float64':repr(value) if value is not None else '', **feat})
   matrix.append(rr)
  arr=np.array(matrix,float)
  assert arr.ndim==2 and arr.shape[1]==len(headers)+1
  assert np.array_equal(arr[:,0],np.arange(len(arr),dtype=float))
  meta={'source':p.name,'sha256':sha(p),'rows':len(arr),'content_columns':len(headers),'columns':headers,
   'sheet_names':[], 'xlsx_members':members, 'docProps_present':[a for a in members if a.startswith('docProps/')],
   'custom_number_formats':fmt_defs,'cell_style_table':[a.attrib for a in xf],
   'cell_style_counts':dict(Counter(str(r['style_id']) for r in cells)),
   'formula_cells':sum(bool(r['formula']) for r in cells),
   'numeric_cells':sum(r['cell_type']=='n' for r in cells),
   'blank_cells':len(arr)*(1+len(headers))-len(cells),
   'worksheet_dimension':root.find(M+'dimension').attrib if root.find(M+'dimension') is not None else None}
  if 'xl/workbook.xml' in members:
   wb=ET.fromstring(z.read('xl/workbook.xml'))
   meta['sheet_names']=[s.attrib.get('name') for s in wb.findall('.//'+M+'sheet')]
   props=wb.find(M+'calcPr'); meta['workbook_calcPr']=props.attrib if props is not None else None
  return arr,headers,cells,meta

def segs(name,arr):
 if name=='X_bp.xlsx':return {'все':(0,len(arr)),'ранние_23':(0,23),'поздние_1000':(23,len(arr)),
                               'ранние_40':(0,40),'поздние_983':(40,len(arr))}
 return {'все':(0,len(arr)),'ранние_40':(0,40),'ранние_0':(0,20),'ранние_90':(20,40),
         'ранние_0_без_нуля':(0,19),'поздние_1000':(40,1040),'поздние_0':(40,540),'поздние_90':(540,1040)}

def holm(p):
 ps=np.asarray(p,float);result=np.full(len(ps),np.nan)
 valid=np.where(np.isfinite(ps))[0]
 if not len(valid):return result.tolist()
 ids=valid[np.argsort(ps[valid])];m=len(ids); q=np.maximum.accumulate(np.clip(ps[ids]*(m-np.arange(m)),0,1));result[ids]=q
 return result.tolist()

def dgrid(token,k):
 d=Decimal(token); step=Decimal(1).scaleb(-k)
 return d == (d/step).to_integral_value(rounding=ROUND_HALF_EVEN)*step

def profile_rows(name,arr,heads,cells):
 bycol={}
 for c in cells:bycol.setdefault((c['column'],c['position']),c)
 rows=[]; gr=[]; samples=[]
 for sn,(a,b) in segs(name,arr).items():
  for ci,col in enumerate(heads,1):
   cs=[bycol[(col,i)] for i in range(a,b)]
   tokens=[c['token'] for c in cs]; values=arr[a:b,ci];num=len(values)
   sigs=np.array([c['sig_digits'] for c in cs]); decs=np.array([c['dec_places'] for c in cs]);
   intfrac=np.mean([c['integer'] for c in cs])
   eq15=np.mean([export_token(float(t))==t for t in tokens])
   eq16=np.mean([export_token(float(t),16)==t for t in tokens]);eq17=np.mean([export_token(float(t),17)==t for t in tokens])
   row={'table':name,'segment':sn,'index_start':a,'index_end':b-1,'n':num,'column':col,
       'integer_fraction':intfrac,'zero_fraction':float(np.mean(values==0)),'negative_fraction':float(np.mean(values<0)),
       'unique_values':int(len(set(values))),'unique_tokens':len(set(tokens)),
       'sig_digits_mean':float(np.mean(sigs)),'sig_digits_median':float(np.median(sigs)),'sig_digits_10plus_fraction':float(np.mean(sigs>=10)),
       'decimal_digits_6plus_fraction':float(np.mean(decs>=6)),
       'sig_digits_max':int(max(sigs)),'scientific_fraction':float(np.mean([c['scientific'] for c in cs])),
       'float15_format_exact_fraction':eq15,'float16_format_exact_fraction':eq16,'float17_format_exact_fraction':eq17,
       'adjacent_equal_count':int(np.sum(values[1:]==values[:-1])),
       'positive_min':float(np.min(values[values>0])) if np.any(values>0) else None,
       'max':float(np.max(values)), 'min':float(np.min(values))}
   exact=[]
   for k in range(13):
    hits=[dgrid(t,k) for t in tokens];fraction=np.mean(hits)
    eps=5e-13*np.maximum(1,np.abs(values));step=10.**(-k)
    dist=np.abs(values/step-np.rint(values/step))*step
    near=np.mean(dist<=eps)
    gr.append({'table':name,'segment':sn,'column':col,'k':k,'step':f'1e-{k}',
       'exact_fraction':fraction,'approx_fraction_tolerance_scaled':near,
       'max_grid_distance':float(np.max(dist)),'median_grid_distance':float(np.median(dist)),
       'tolerance_rule':'5e-13*max(1,abs(value))'})
    if fraction>=.95: exact.append(k)
   row['minimum_k_exact_95pct']=min(exact) if exact else None
   rows.append(row)
   # Strict same-number near collisions, not just duplicates
   sorted_vals=np.sort(values)
   deltas=np.diff(sorted_vals);close=deltas<=1e-12*np.maximum(1,np.maximum(np.abs(sorted_vals[:-1]),np.abs(sorted_vals[1:])))
   samples.append({'table':name,'segment':sn,'column':col,'n':num,
      'exact_pair_neighbors':int(np.sum(deltas==0)),'near_but_not_equal_neighbors':int(np.sum(close & (deltas>0))),
      'near_tolerance':'1e-12*max(1,abs(x),abs(y))',
      'duplicate_values_count':int(num-len(set(values))),'duplicate_tokens_count':int(num-len(set(tokens))),
      'max_multiplicity':max(Counter(values).values()),'adjacent_equal_count':int(np.sum(values[:-1]==values[1:]))})
 return rows,gr,samples

def export_token(value,sig=15):
 s=format(float(value),f'.{sig}g')
 if 'e' not in s and '.' not in s:s+='.0'
 return s

def lag_corr(x,k):
 x=np.asarray(x,float)
 if not np.isfinite(np.std(x)) or np.std(x)<1e-14:return 0.
 a=x[:-k];b=x[k:]
 aa=a-a.mean();bb=b-b.mean();den=math.sqrt(np.sum(aa*aa)*np.sum(bb*bb));return float(np.dot(aa,bb)/den) if den else 0.

def maxlag(x):return float(np.max(np.abs([lag_corr(x,k) for k in range(1,11)])))

def serial_tests(name,arr,heads,cells,seed):
 bycol={(c['column'],c['position']):c for c in cells}
 segments=['поздние_983','поздние_1000','ранние_23','ранние_40'] if name=='X_bp.xlsx' else ['ранние_0','ранние_90','поздние_0','поздние_90']
 output=[];summaries=[];rng=np.random.default_rng(seed)
 for sn in segments:
  a,b=segs(name,arr)[sn]
  indices=range(1,len(heads)+1)
  if name=='X_nup.xlsx':indices=range(2,len(heads)+1)
  for j in indices:
   col=heads[j-1]
   for typ in ['значение','цифровая_точность']:
    xx=(arr[a:b,j] if typ=='значение' else np.array([bycol[(col,p)]['sig_digits'] for p in range(a,b)],float))
    observed=np.array([lag_corr(xx,k) for k in range(1,11)])
    if len(xx)<12: continue
    mx=float(np.max(np.abs(observed)))
    null=np.array([maxlag(rng.permutation(xx)) for _ in range(B)])
    p=(1+int(np.sum(null>=mx-1e-12)))/(B+1)
    for k,v in enumerate(observed,1):
     output.append({'table':name,'segment':sn,'column':col,'signal':typ,'lag':k,'correlation':float(v),
          'family_max_stat_observed':mx,'p_max_lags_10':p,'B':B})
    summaries.append({'table':name,'segment':sn,'column':col,'signal':typ,'n':len(xx),'max_abs_autocorr':mx,
             'lag_argmax':int(np.argmax(np.abs(observed))+1),'p_max_lags_10':p,
             'null_95percent':float(np.quantile(null,.95))})
 for gr in sorted(set((d['table'],d['segment'],d['signal']) for d in summaries)):
  ids=[i for i,d in enumerate(summaries) if (d['table'],d['segment'],d['signal'])==gr]
  qs=holm([summaries[i]['p_max_lags_10'] for i in ids]);
  for idx,q in zip(ids,qs):summaries[idx]['p_holm_across_columns']=q
 return output,summaries

def scan_stat(z,ks):
 z=np.asarray(z,float); cs=np.cumsum(z);n=len(z)
 return np.abs(cs[ks-1]/ks-(cs[-1]-cs[ks-1])/(n-ks))

def changepoints(name,arr,heads,cells,seed):
 rng=np.random.default_rng(seed); bycol={(c['column'],c['position']):c for c in cells}
 out=[]; scans=[]
 for ci,col in enumerate(heads,1):
  if name=='X_nup.xlsx' and ci==1:continue
  for marker in ['integer','sig_digits_10plus']:
   z=np.array([(bycol[(col,p)]['integer'] if marker=='integer' else int(bycol[(col,p)]['sig_digits']>=10)) for p in range(len(arr))],int)
   ks=np.arange(20,len(z)-19)
   v=scan_stat(z,ks); obs=float(v.max()); imax=int(ks[np.argmax(v)]);
   null=np.array([scan_stat(rng.permutation(z),ks).max() for _ in range(B)])
   p=(1+sum(null>=obs-1e-12))/(B+1)
   scans.append({'table':name,'column':col,'marker':marker,'best_boundary_before_index':imax,'absolute_rate_difference':obs,
                 'p_maxscan':p,'B':B,'null95':float(np.quantile(null,.95)),'exploratory_scan':1})
   cuts=(23,40) if name=='X_bp.xlsx' else (40,)
   for cut in cuts:
    a=z[:cut];b=z[cut:];tab=np.array([[np.sum(a==0),np.sum(a==1)],[np.sum(b==0),np.sum(b==1)]])
    fisher_p=float(stats.fisher_exact(tab).pvalue)
    out.append({'table':name,'column':col,'marker':marker,'cut':cut,'n_early':len(a),'n_late':len(b),
        'early_rate':float(np.mean(a)),'late_rate':float(np.mean(b)),
        'rate_difference':float(np.mean(b)-np.mean(a)), 'p_fisher_raw':fisher_p,
        'boundary_selected_post_hoc':1,'conditioned_on_cut':'историческая, после просмотра данных'})
 qs=holm([d['p_fisher_raw'] for d in out]);
 for d,q in zip(out,qs):d['p_holm_across_all_boundary_tests']=q
 qs=holm([d['p_maxscan'] for d in scans]);
 for d,q in zip(scans,qs):d['p_holm_across_scans']=q
 return out,scans

def generate_scenario(rng, kind, n, params, empirical):
 mu=float(params['mu']);sd=max(float(params['sd']),1e-9)
 if kind=='normal': return rng.normal(mu,sd,n)
 if kind=='abs_normal': return np.abs(rng.normal(float(params.get('fold_mu',mu)),float(params.get('fold_sd',sd)),n))
 if kind=='clip_normal':return np.maximum(0,rng.normal(mu,sd,n))
 if kind=='trunc_normal':
  tm=float(params.get('trunc_mu',mu)); ts=max(1e-9,float(params.get('trunc_sd',sd)))
  return stats.truncnorm.rvs((0-tm)/ts,np.inf,loc=tm,scale=ts,size=n,random_state=rng)
 if kind=='round_0.01_normal':return np.round(rng.normal(mu,sd,n),2)
 if kind=='empirical_bootstrap':return rng.choice(empirical,n,replace=True)
 if kind=='calibrated_jitter':return rng.choice(empirical,n,replace=True)+rng.normal(0,.02*sd,n)
 raise KeyError(kind)

def fit_params(train):
 tr=np.asarray(train,float);mu=float(np.mean(tr));sd=float(np.std(tr,ddof=1));
 out={'mu':mu,'sd':sd}
 if np.all(tr>=0):
  # folded normal with nonnegative latent mean and scale
  def fn(par):
   m,s=par[0],math.exp(par[1]);return -np.sum(stats.foldnorm.logpdf(tr,c=m/s,scale=s))
  opt=optimize.minimize(fn,[max(0.,mu*.8),math.log(max(.01,sd))],method='Nelder-Mead',options={'maxiter':300})
  mm=max(0.,float(opt.x[0]));ss=float(np.exp(opt.x[1]));
  out.update(fold_mu=mm,fold_sd=ss,fold_fit_success=bool(opt.success))
  def tn(par):
   m,s=float(par[0]),float(np.exp(par[1]));
   vals=stats.truncnorm.logpdf(tr,(0-m)/s,np.inf,loc=m,scale=s)
   return -np.sum(vals) if np.all(np.isfinite(vals)) else 1e100
  opt2=optimize.minimize(tn,[mu,math.log(max(.01,sd))],method='Nelder-Mead',options={'maxiter':300})
  out.update(trunc_mu=float(opt2.x[0]),trunc_sd=float(np.exp(opt2.x[1])),trunc_fit_success=bool(opt2.success))
 return out

def as_exported(x):
 # Deterministic 15-significant-digit decimal storage, parsed back to float.
 # The same map is tested separately with a real OOXML round-trip control.
 return np.array([float(export_token(t)) for t in np.asarray(x)],float)

def scenario_metrics(y):
 y=np.asarray(y,float);n=len(y)
 return np.array([np.mean(y<0),np.mean(y==0),np.mean(y==np.round(y)),
      np.mean(np.abs(y*100-np.rint(y*100))<=5e-11*np.maximum(1,np.abs(y*100))),
      (n-len(np.unique(y)))/n, np.quantile(y,.10),np.median(y),np.quantile(y,.90),np.std(y,ddof=1)],float)

def candidate_tests(name,arr,heads,seed):
 rng=np.random.default_rng(seed); rows=[];params_rows=[]
 if name=='X_bp.xlsx':
  items=[('поздние_1000',7),('поздние_1000',10),('поздние_983',7),('поздние_983',10)]
 else:items=[('поздние_0',2),('поздние_0',3),('поздние_90',2),('поздние_90',3)]
 kinds=['normal','abs_normal','clip_normal','trunc_normal','round_0.01_normal','empirical_bootstrap','calibrated_jitter']
 mnames=['negative_rate','zero_rate','integer_rate','grid_0.01_rate','duplicate_rate','q10','median','q90','std']
 for sn,j in items:
  a,b=segs(name,arr)[sn]; vals=arr[a:b,j];n=len(vals);m=int(math.floor(n*.70))
  train=vals[:m];test=vals[m:];fit=fit_params(train)
  observed=scenario_metrics(test)
  params_rows.append({'table':name,'segment':sn,'column':heads[j-1],'n_train':len(train),'n_test':len(test),
                      'train_index_range':f'{a}..{a+m-1}','test_index_range':f'{a+m}..{b-1}',**fit,
                      'note':'первые 70% позднего блока для подбора; последние 30% для контроля'})
  for kind in kinds:
   sim=np.array([scenario_metrics(as_exported(generate_scenario(rng,kind,len(test),fit,train))) for _ in range(B_SIM)])
   mean=sim.mean(axis=0);std=sim.std(axis=0,ddof=1)
   # An effectively constant diagnostic is either exactly compatible or incompatible.
   denom=np.where(std>1e-12,std,np.nan)
   zobs=np.abs((observed-mean)/denom)
   zsim=np.abs((sim-mean)/denom)
   for i in range(len(std)):
    if not np.isfinite(zobs[i]):
     zobs[i]=0 if abs(observed[i]-mean[i])<=1e-12 else 1e6
     zsim[:,i]=0 if np.max(np.abs(sim[:,i]-mean[i]))<=1e-12 else np.abs(sim[:,i]-mean[i])
   obsmax=float(np.max(zobs)); simmax=np.max(zsim,axis=1)
   p=(1+int(np.sum(simmax>=obsmax-1e-12)))/(B_SIM+1)
   r={'table':name,'segment':sn,'column':heads[j-1],'scenario':kind,'n_train':len(train),'n_test':len(test),
      'train_index_start':a,'train_index_end':a+m-1,'test_index_start':a+m,'test_index_end':b-1,
      'B_sim':B_SIM,'seed':seed,'max_standardized_diagnostic':obsmax,'p_predictive_maxstat':p,
      'compatible_at_pointwise_conservative_0.05':int(p>=.05),
      'montecarlo_qualifier':'условная predictive check; параметры оценены по последовательной train части'}
   for k,mname in enumerate(mnames):
    r['obs_'+mname]=float(observed[k]);r['sim_'+mname+'_p025']=float(np.quantile(sim[:,k],.025));
    r['sim_'+mname+'_p975']=float(np.quantile(sim[:,k],.975))
   rows.append(r)
 # Holm on scenarios within segment as descriptive sensitivity, not identification
 for key in set((d['table'],d['segment'],d['column']) for d in rows):
  ids=[i for i,d in enumerate(rows) if (d['table'],d['segment'],d['column'])==key]
  qs=holm([rows[i]['p_predictive_maxstat'] for i in ids]);
  for i,q in zip(ids,qs):rows[i]['p_holm_within_column_7_scenarios']=q
 return rows,params_rows

def quality_controls(seed):
 rng=np.random.default_rng(seed)
 # Sample tuples are run through the same storage format and parsed back.
 raw=[0.,10.,1.2345678901234567,1e-7,123456789.876543]
 tokens=[export_token(v) for v in raw]
 assert all(float(t)==float(export_token(float(t))) for t in tokens)
 rounddata=np.round(rng.normal(5,2,500),2)
 clipdata=np.maximum(0,rng.normal(-.2,1,500))
 homog=rng.normal(0,1,1000);cut=40
 hetero=np.r_[np.round(homog[:cut],2),homog[cut:]]
 def p_scan(z,B=999):
  ks=np.arange(20,len(z)-19);obs=scan_stat(z,ks).max();null=[scan_stat(rng.permutation(z),ks).max() for _ in range(B)]
  return float((1+sum(np.asarray(null)>=obs))/(B+1)),int(ks[np.argmax(scan_stat(z,ks))])
 # Exported rounded values quantized at 0.01. Explicit change in precision after cut detected.
 mark_hom=np.array([len(Decimal(export_token(v)).normalize().as_tuple().digits)>=10 for v in homog],int)
 mark_het=np.array([len(Decimal(export_token(v)).normalize().as_tuple().digits)>=10 for v in hetero],int)
 pp,where=p_scan(mark_het);pn,whn=p_scan(mark_hom)
 return {'rounded_grid_0.01_share':float(np.mean([dgrid(export_token(v),2) for v in rounddata])),
  'clipped_normal_zeros':int(np.sum(clipdata==0)), 'clipped_normal_n':len(clipdata),
  'known_precision_change_boundary':40,'scan_detected_change':where,'change_p_maxscan_999':pp,
  'homogeneous_negative_control_scan_boundary':whn,'homogeneous_negative_control_p_maxscan_999':pn,
  'export_test_tokens':tokens,
  'roundtrip_expected_values':list(map(float,tokens)),
  'all_controls_passed':bool(np.mean([dgrid(export_token(v),2) for v in rounddata])>.999 and np.sum(clipdata==0)>50 and where==40 and pp<=.01 and pn>.01)}

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--input-dir',type=Path,required=True);ap.add_argument('--output-dir',type=Path,required=True);ap.add_argument('--seed',type=int,default=SEED)
 args=ap.parse_args(); root=args.output_dir;rs=root/'results';logs=root/'logs';rs.mkdir(parents=True,exist_ok=True);logs.mkdir(parents=True,exist_ok=True)
 logging.basicConfig(filename=logs/'run.log',format='%(asctime)s [%(levelname)s] %(message)s',level=logging.INFO,filemode='w')
 start=time.time();logging.info('start seed=%s B=%s B_SIM=%s',args.seed,B,B_SIM)
 allcells=[];allprofiles=[];allgrids=[];allnear=[];alllag=[];alllagsummary=[];allcuts=[];allscans=[];allmodels=[];allparams=[];allmetadata=[]
 for nm in INPUT_HASHES:
  fp=args.input_dir/nm
  if sha(fp)!=INPUT_HASHES[nm]:raise RuntimeError('SHA-256 не совпадает: '+nm)
  arr,heads,cells,metadata=read_xlsx_ooxml(fp)
  logging.info('verified %s rows=%s columns=%s SHA=%s',nm,len(arr),len(heads),sha(fp));
  assert (len(arr),len(heads))==((1023,10) if nm=='X_bp.xlsx' else (1040,3))
  allcells+=cells;allmetadata.append(metadata)
  a,b,c=profile_rows(nm,arr,heads,cells);allprofiles+=a;allgrids+=b;allnear+=c
  logging.info('DS01,DS02,DS03 %s complete',nm)
  ll,ls=serial_tests(nm,arr,heads,cells,args.seed+10 if nm=='X_bp.xlsx' else args.seed+11)
  allag=ll;alllag.extend(allag);alllagsummary.extend(ls)
  logging.info('DS04 serial %s complete',nm)
  co,sc=changepoints(nm,arr,heads,cells,args.seed+20 if nm=='X_bp.xlsx' else args.seed+21)
  allcuts.extend(co);allscans.extend(sc)
  logging.info('DS04 boundary %s complete',nm)
  mo,par=candidate_tests(nm,arr,heads,args.seed+30 if nm=='X_bp.xlsx' else args.seed+31)
  allmodels.extend(mo);allparams.extend(par)
  logging.info('DS05 models %s complete; compatible scenarios=%d',nm,sum(r['compatible_at_pointwise_conservative_0.05'] for r in mo))
 qc=quality_controls(args.seed+200)
 json_out(rs/'DS00_контроли.json',qc)
 if not qc['all_controls_passed']:logging.warning('some QA controls failed %s',qc)
 for title,data in [('DS01_картография_ячеек.csv',allcells),('DS02_профили_точности.csv',allprofiles),
  ('DS02_сетки_десятичных_значений.csv',allgrids),('DS03_нули_повторы_и_близкие.csv',allnear),
  ('DS04_лаги_1_10.csv',alllag),('DS04_сводка_лагов.csv',alllagsummary),('DS04_проверка_границ.csv',allcuts),
  ('DS04_перебор_границ_maxstat.csv',allscans),('DS05_сценарии_отложенная_проверка.csv',allmodels),
  ('DS05_оцененные_параметры.csv',allparams)]:csv_out(rs/title,data)
 json_out(rs/'DS01_метаданные_OOXML.json',allmetadata)
 versions={'python':platform.python_version(),'numpy':np.__version__,'scipy':scipy.__version__,'platform':platform.platform(),
           'python_executable':sys.executable,'run_utc':datetime.now(timezone.utc).isoformat(), 'seed':args.seed,
           'permutation_repeats':B,'simulation_repeats':B_SIM,'input_sha256':INPUT_HASHES,
           'selection_prep':'предопределено в коде: k 0..12, лаги 1..10, границы 23/40, последовательная 70/30',
           'scenario_export':'15 significant digits with explicit decimal .0 for integers, then float roundtrip'}
 json_out(logs/'environment_and_config.json',versions)
 logging.info('finished time_seconds=%.3f',time.time()-start)
 print(json.dumps({'seconds':round(time.time()-start,2),'controls':qc,'rows':{'cells':len(allcells),'profiles':len(allprofiles),
  'grids':len(allgrids),'near':len(allnear),'lag':len(alllag),'scan':len(allscans),'models':len(allmodels)},
  'compatible_models':sum(v['compatible_at_pointwise_conservative_0.05'] for v in allmodels)},ensure_ascii=False))

if __name__=='__main__':main()
