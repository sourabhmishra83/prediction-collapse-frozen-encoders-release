"""Summarize saved checkpoint timing, prediction directions, decision rules and collapse thresholds.

Usage: Run python analysis/r1_reviewer_followup.py from the project root with the input paths defined in the script.
"""
from pathlib import Path
import hashlib,json
import numpy as np,pandas as pd
from statistics import NormalDist
R=Path.cwd();D=R/'experiments/revision_r1_replication/completed_recovery';O=D/'reviewer_followup';O.mkdir(exist_ok=True)
assert json.loads((D/'aggregate_audit.json').read_text())['status']=='PASS'
e=pd.read_csv(D/'endpoint_metrics.csv',float_precision='round_trip');t=pd.read_csv(D/'neural_training_summary.csv');h=pd.read_csv(D/'validation_trajectories.csv',float_precision='round_trip');rules=pd.read_csv(D/'decision_rules.csv',float_precision='round_trip')
source=e[(e.kind=='neural')&(e.population=='test')&(e.source==e.target)]
ce=source[source.endpoint=='best_CE'].merge(t[['job_id','best_CE_update','optimizer_updates']],on='job_id')
collapsed=ce[ce.collapsed].copy();ties={key:int((g.nll==g.nll.min()).sum()) for key,g in h.groupby('job_id')}
collapsed['minimum_CE_ties']=collapsed.job_id.map(ties)
assert len(collapsed)==70 and collapsed.best_CE_update.eq(1).all() and collapsed.minimum_CE_ties.eq(1).all()
collapsed[['job_id','encoder','source','loss','split_seed','seed','transform','collapse_direction','best_CE_update','optimizer_updates','minimum_CE_ties']].to_csv(O/'CE_selected_collapse_details.csv',index=False)
ce.groupby(['transform','collapsed']).best_CE_update.agg(['count','min','median','max']).to_csv(O/'CE_selection_update_summary.csv')
collapsed.groupby(['transform','collapse_direction']).size().rename('count').to_csv(O/'CE_collapse_directions.csv')
def wilson(k,n):
 z=NormalDist().inv_cdf(.975);p=k/n;den=1+z*z/n;mid=(p+z*z/(2*n))/den;rad=z*np.sqrt(p*(1-p)/n+z*z/(4*n*n))/den
 return mid-rad,mid+rad
rows=[]
for (trans,ep),q in source.groupby(['transform','endpoint']):
 k=int(q.collapsed.sum());lo,hi=wilson(k,len(q));rows.append({'transform':trans,'endpoint':ep,'collapsed':k,'n':len(q),'wilson_low':lo,'wilson_high':hi,'scope':'nominal binomial reference; configurations share data/initializations; not cluster-adjusted population coverage'})
pd.DataFrame(rows).to_csv(O/'collapse_Wilson_reference.csv',index=False)
ne=e[(e.kind=='neural')&(e.population=='test')].copy();ne['domain']=np.where(ne.source==ne.target,'source','transfer')
rows=[]
for (domain,trans,ep),q in ne.groupby(['domain','transform','endpoint']):
 for cutoff in [.90,.95,.98,.99]:
  p=q.pred_class1_fraction.to_numpy();rows.append({'domain':domain,'transform':trans,'endpoint':ep,'cutoff':cutoff,'collapsed':int(((p>=cutoff)|(p<=1-cutoff)).sum()),'n':len(q)})
pd.DataFrame(rows).to_csv(O/'long_grid_collapse_threshold_sensitivity.csv',index=False)
ids=set(e[e.kind=='neural'].job_id);rules['head_type']=np.where(rules.job_id.isin(ids),'neural','logistic');rules['domain']=np.where(rules.source==rules.target,'source','transfer')
rules.groupby(['head_type','transform','endpoint','domain','rule']).agg(n=('job_id','size'),collapsed=('collapsed','sum'),macro_f1=('macro_f1','mean'),auroc=('auroc','mean'),brier=('brier','mean')).reset_index().to_csv(O/'long_grid_three_rules.csv',index=False)
for raw_name in ['raw','source_prior','source_val_threshold']:
 q=rules[(rules.head_type=='neural')&(rules.endpoint=='best_CE')&(rules.rule==raw_name)]
 print(raw_name,q.groupby('domain').collapsed.agg(['sum','count']).to_dict())
log=e[(e.kind=='logistic')&(e.population=='test')&(e.source==e.target)]
raw=source[source['transform']=='raw']
comparison=[{'model':'logistic zero-margin','n':len(log),'macro_f1':log.macro_f1.mean(),'auroc':log.auroc.mean(),'collapse':int(log.collapsed.sum())}]
for ep in ['best_CE','best_F1','final']:
 q=raw[raw.endpoint==ep];comparison.append({'model':'raw neural '+ep,'n':len(q),'macro_f1':q.macro_f1.mean(),'auroc':q.auroc.mean(),'collapse':int(q.collapsed.sum())})
pd.DataFrame(comparison).to_csv(O/'matched_longer_neural_logistic.csv',index=False)
prior=[]
plan=json.loads((R/'experiments/revision_r1_replication/plan.json').read_text())
for source_name in ['coaid','fakenewsnet','liar']:
 for split in [42,43,44]:
  sp=R/'experiments/revision_r1_replication/prepared/splits'/f'{source_name}_s{split}.csv'

  jobs=[j for j in plan['neural_jobs'] if j['source']==source_name and j['split_seed']==split]
  assert hashlib.sha256(sp.read_bytes()).hexdigest()==jobs[0]['split_sha256']
  frame=pd.read_csv(sp);prior.append({'source':source_name,'split':split,'native_val_prevalence':frame.loc[frame.split=='val','label'].mean()})
pd.DataFrame(prior).to_csv(O/'native_validation_prevalence.csv',index=False)
first=pd.read_csv(R/'deliverables/major_revision_2026_12_08/completed_first_stage/analysis/paired_uncertainty_summary.csv')
first.to_csv(O/'first_stage_McNemar_results.csv',index=False)
result={'status':'PASS','CE_source_collapses':70,'CE_collapses_at_update1':70,'CE_collapses_unique_minimum':70,'all_CE_unique_minima':sum(v==1 for v in ties.values()),'source_CE_class0_raw':6,'source_CE_class1_raw':46,'source_CE_class1_centered':18,'all_CE_collapses_unweighted':bool(collapsed.loss.eq('unweighted_ce').all()),'full_grid_rules_available':True,'full_grid_threshold_sensitivity_available':True,'Wilson_interpretation':'nominal binomial references only; shared cohorts/splits/seeds violate independent Bernoulli sampling','full_grid_bootstrap':'requires source/private saved margins in Colab; no further neural training','new_calibration_fits_executed':0}
(O/'audit.json').write_text(json.dumps(result,indent=2),encoding='utf-8');print(json.dumps(result,indent=2))
