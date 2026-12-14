"""Fit source-validation recalibration and compare saved-checkpoint selection rules.

Usage: Import from the corresponding execution notebook or run from the project root with its configured local inputs.
"""
from pathlib import Path
import hashlib,json,os,platform,time,zipfile
import numpy as np,pandas as pd
PLAN_SHA='362f31c0d9341fcee61459e898996e371340b5401f30e916bdfe7f44832caa60'

def digest(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(4*1024*1024),b''):h.update(b)
 return h.hexdigest()

def sigmoid(z):
 z=np.asarray(z,float);return np.exp(-np.logaddexp(0,-z))

def nll(y,z):return float(np.mean(np.logaddexp(0,z)-np.asarray(y)*z))

def root(g,lo,hi):
 assert g(lo)<=0 and g(hi)>=0
 for _ in range(256):
  mid=(lo+hi)/2;value=g(mid)
  if abs(value)<1e-12:return mid
  if value<0:lo=mid
  else:hi=mid
 return (lo+hi)/2

def intercept_fit(y,z):
 assert set(np.asarray(y))=={0,1}
 g=lambda b:float(np.mean(sigmoid(z+b)-y));lo,hi=-50.,50.
 while g(lo)>0:lo*=2
 while g(hi)<0:hi*=2
 b=root(g,lo,hi);grad=abs(g(b));assert grad<=1e-10 and np.isfinite(b)
 return {'intercept':b,'slope':1.,'absolute_gradient':grad,'source_validation_nll':nll(y,z+b),'parameters':1}

def temperature_fit(y,z,old_temperature):
 g=lambda beta:float(np.mean((sigmoid(beta*z)-y)*z));lo,hi=.001,20.
 beta=lo if g(lo)>=0 else hi if g(hi)<=0 else root(g,lo,hi)
 temperature=1/beta;value=nll(y,beta*z)
 assert .05<=temperature<=1000 and value<=nll(y,z/old_temperature)+1e-9
 return {'temperature':temperature,'inverse_temperature':beta,'bound_hit':bool(beta in [lo,hi]),'lower_temperature':.05,'upper_temperature':1000.,'source_validation_nll':value,'original_temperature':old_temperature,'original_source_validation_nll':nll(y,z/old_temperature),'parameters':1}

def write(p,obj):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_name(p.name+'.writing')
 tmp.write_text(json.dumps(obj,indent=2,allow_nan=False),encoding='utf-8');tmp.replace(p)

def setup(suite,root,allowed,config):
 assert config['status']=='approved' and digest(Path(suite)/'plan.json')==config['parent_plan_sha256']
 plan=json.loads((Path(suite)/'plan.json').read_text());parent=json.loads((Path(suite)/'parent_plan.json').read_text())
 old={j['job_id']:j for key in ['neural_jobs','logistic_jobs','auxiliary_calibration_jobs'] for j in parent[key]}
 binding={'configuration_sha256':hashlib.sha256(json.dumps(config,sort_keys=True).encode()).hexdigest(),'helper_sha256':digest(__file__),'parent_plan_sha256':config['parent_plan_sha256'],'replacement_ids_sha256':hashlib.sha256(json.dumps(sorted(allowed)).encode()).hexdigest()}
 return plan,old,binding

def folder_for(j,root,allowed):
 if j['execution']=='reuse_verified_first_stage':rel='major_revision_r1_results/v1'
 elif j['job_id'] in allowed:rel='major_revision_r1_replication_recovery/v1'
 else:rel='major_revision_r1_replication_results/v1'
 return Path(root)/'New_Experiments'/rel/'results'/j['job_id']

def record_for(j,root,allowed,old,plan):
 folder=folder_for(j,root,allowed);p=folder/'result.json';record=json.loads(p.read_text());reused=j['execution']=='reuse_verified_first_stage'
 assert record['job']==(old[j['job_id']] if reused else j)
 assert record['plan_sha256']==(plan['approved_parent_plan_sha256'] if reused else PLAN_SHA)
 if reused:
  if 'reuse_result_json_sha256' in j:assert digest(p)==j['reuse_result_json_sha256']
  else:
   assert j['kind'] in ['temperature','diagnostic_slope_intercept'] and j in plan['auxiliary_jobs']
   assert record['files_sha256']
   for name,expected in record['files_sha256'].items():
    assert Path(name).name==name and digest(folder/name)==expected,(j['job_id'],name)
 return folder,record

def frame(j,part,target,root,allowed,old,plan):
 folder,r=record_for(j,root,allowed,old,plan);name=f'{part}_{target}_scores.csv';sha=r['files_sha256'][name]
 local=Path('/content/discover_calibration_score_cache')/j['job_id']/name;local.parent.mkdir(parents=True,exist_ok=True)
 if not local.exists():
  data=(folder/name).read_bytes();assert hashlib.sha256(data).hexdigest()==sha;local.write_bytes(data)
 assert digest(local)==sha
 return pd.read_csv(local,float_precision='round_trip'),sha

def metrics(c,y,z):return {k:v for k,v in c.metrics(y,z).items() if k not in ['reliability_bins','collapse_sensitivity']}

def offset(j,suite,val):
 sp=Path(suite)/'prepared'/j['split'];co=Path(suite)/'prepared'/j['cohort']
 assert digest(sp)==j['split_sha256'] and digest(co)==j['cohort_sha256']
 split=pd.read_csv(sp);cohort=pd.read_csv(co);train=float(split.set_index('row_index').loc[cohort.row_index,'label'].mean());effective=.5 if j['loss']=='weighted_ce' else train
 pv=float(val.label.mean());return float(np.log(pv/(1-pv))-np.log(effective/(1-effective))),train,pv

def selection_control(j,record,val,source_test,c):
 endpoints=['update_1','update_30','update_300','best_CE','best_AUROC','best_F1','final'];times={'update_1':1,'update_30':30,'update_300':300,'final':record['optimizer_updates'],**record['selected_updates']}
 y=val.label.to_numpy(int);rows=[]
 for ep in endpoints:
  z=val[ep+'_margin'].to_numpy();loss=np.logaddexp(0,z)-y*z
  rows.append({'endpoint':ep,'update':int(times[ep]),'native_CE':float(loss.mean()),'CE_reweighted_080':float(.2*loss[y==0].mean()+.8*loss[y==1].mean())})
 chosen=[]
 for key in ['native_CE','CE_reweighted_080']:
  best=min(rows,key=lambda r:(r[key],r['update'],endpoints.index(r['endpoint'])))
  m=metrics(c,source_test.label.to_numpy(int),source_test[best['endpoint']+'_margin'].to_numpy())
  chosen.append({'criterion':key,**best,'source_test':m})
 return {'candidate_updates':sorted(set(times.values())),'candidate_endpoints':rows,'selection':chosen,'scope':'seven saved post-update endpoints; initialization excluded; not reconstruction of every validation check or a counterfactual stopping trajectory'}

def execute(suite,root,allowed,config,c,encoder=None,source=None):
 plan,old,binding=setup(suite,root,allowed,config)
 jobs=plan['neural_jobs']+plan['logistic_jobs'];jobs=[j for j in jobs if (encoder is None or j['encoder']==encoder) and (source is None or j['source']==source)]
 out=Path(root)/'New_Experiments/major_revision_r1_calibration_selection_results/v1';neural_ids={j['job_id'] for j in plan['neural_jobs']};aux={j['neural_job_id']:j for j in plan['auxiliary_jobs'] if j['kind']=='temperature'}
 for ix,j in enumerate(jobs,1):
  is_neural=j['job_id'] in neural_ids;column='best_CE_margin' if is_neural else 'converged_candidate_margin'
  print(f'Head {ix}/{len(jobs)}: {j["job_id"]}',flush=True)
  val,h=frame(j,'val',j['source'],root,allowed,old,plan);hashes={'val_'+j['source']:h};tests={}
  for target in ['coaid','fakenewsnet','liar']:tests[target],hashes['test_'+target]=frame(j,'test',target,root,allowed,old,plan)
  dest=out/'parts'/(j['job_id']+'.json')
  if dest.exists():
   saved=json.loads(dest.read_text());assert saved['binding']==binding and saved['score_hashes']==hashes;print('Verified completed diagnostic; skipped.',flush=True);continue
  y=val.label.to_numpy(int);z=val[column].to_numpy();off,train_prior,val_prior=offset(j,suite,val)
  fit=intercept_fit(y,z);assert fit['source_validation_nll']<=nll(y,z+off)+1e-9
  fits=[{'kind':'intercept_only',**fit}];mappings={'raw':lambda v:v,'analytic_offset':lambda v:v+off,'intercept_only':lambda v:v+fit['intercept']}
  if is_neural:
   aj=aux[j['job_id']];_,ar=record_for(aj,root,allowed,old,plan);oldT=float(ar['fit']['temperature']);wide=temperature_fit(y,z,oldT);fits.append({'kind':'temperature_wide',**wide})
   mappings['temperature_original']=lambda v:v/oldT;mappings['temperature_wide']=lambda v:v/wide['temperature']
  meta={k:j[k] for k in ['encoder','source','loss','split_seed','seed','transform']};meta.update(job_id=j['job_id'],head_type='neural' if is_neural else 'logistic',analytic_offset=off,realized_training_prevalence=train_prior,source_validation_prevalence=val_prior,intercept_minus_analytic=fit['intercept']-off)
  evaluations=[]
  for part,target,q in [('val',j['source'],val)]+[('test',target,q) for target,q in tests.items()]:
   yy=q.label.to_numpy(int);margin=q[column].to_numpy()
   for mapping,fn in mappings.items():evaluations.append({**meta,'population':part,'target':target,'mapping':mapping,**metrics(c,yy,fn(margin))})
  _,original_record=record_for(j,root,allowed,old,plan)
  control=selection_control(j,original_record,val,tests[j['source']],c) if is_neural and j['loss']=='unweighted_ce' else None
  write(dest,{'binding':binding,'score_hashes':hashes,'meta':meta,'fits':fits,'evaluations':evaluations,'saved_state_selection_control':control})
  assert json.loads(dest.read_text())['binding']==binding
  print('Saved diagnostic:',len(fits),'one-parameter fits; original results unchanged.',flush=True)

def finish(suite,root,allowed,config):
 plan,old,binding=setup(suite,root,allowed,config);out=Path(root)/'New_Experiments/major_revision_r1_calibration_selection_results/v1';fits=[];evaluations=[];controls=[]
 for j in plan['neural_jobs']+plan['logistic_jobs']:
  p=out/'parts'/(j['job_id']+'.json');assert p.exists(),'Incomplete: '+j['job_id'];part=json.loads(p.read_text());assert part['binding']==binding
  fits.extend([{**part['meta'],**f} for f in part['fits']]);evaluations.extend(part['evaluations'])
  if part['saved_state_selection_control']:
   for row in part['saved_state_selection_control']['selection']:controls.append({**part['meta'],**{k:v for k,v in row.items() if k!='source_test'},**{'test_'+k:v for k,v in row['source_test'].items()}})
 f=pd.DataFrame(fits);e=pd.DataFrame(evaluations);sel=pd.DataFrame(controls)
 assert len(f)==1260 and (f.kind=='intercept_only').sum()==720 and (f.kind=='temperature_wide').sum()==540 and len(sel)==540
 dest=out/'analysis';dest.mkdir(exist_ok=True)
 for name,data in [('calibration_fit_parameters.csv',f),('calibration_evaluations.csv',e),('saved_state_selection_control.csv',sel)]:data.to_csv(dest/name,index=False)
 b=f[f.kind=='intercept_only'].copy();b['absolute_intercept_offset_difference']=b.intercept_minus_analytic.abs()
 b.groupby(['head_type','encoder','source','loss','transform']).agg(n=('job_id','size'),mean_intercept=('intercept','mean'),mean_analytic_offset=('analytic_offset','mean'),mean_difference=('intercept_minus_analytic','mean'),mean_absolute_difference=('absolute_intercept_offset_difference','mean')).reset_index().to_csv(dest/'intercept_offset_comparison.csv',index=False)
 test=e[e.population=='test'].copy();test['domain']=np.where(test.source==test.target,'source','transfer')
 test.groupby(['head_type','transform','domain','mapping']).agg(n=('job_id','size'),collapse=('collapsed','sum'),macro_f1=('macro_f1','mean'),auroc=('auroc','mean'),brier=('brier','mean'),ece=('ece_10_equal_width','mean')).reset_index().to_csv(dest/'calibration_summary.csv',index=False)
 info={**binding,'status':'COMPLETE','intercept_only_fits':720,'temperature_wide_fits':540,'neural_heads_retrained':0,'encoder_inference':0,'saved_state_selection_control_heads':270,'temperature_bounds':[.05,1000.],'fit_population':'source validation only; no target parameters','selection_control_scope':'seven saved post-update endpoints, not full-history reweighting','runtime':{'python':platform.python_version(),'numpy':np.__version__,'pandas':pd.__version__},'files_sha256':{p.name:digest(p) for p in dest.glob('*.csv')}}
 write(dest/'completion.json',info);z=dest/'Discover_R1_calibration_selection.zip'
 with zipfile.ZipFile(z,'w',zipfile.ZIP_DEFLATED) as archive:
  for p in dest.iterdir():
   if p.suffix in ['.csv','.json']:archive.write(p,p.name)
 print(json.dumps(info,indent=2));from google.colab import files;files.download(str(z))

def public_rows(suite,root,allowed,config):
 import shutil
 assert shutil.disk_usage('/content').free>2*1024**3,'At least 2 GB free on Colab local disk is required'
 plan,old,binding=setup(suite,root,allowed,config);dest=Path('/content/Discover_R1_binary_indices_margins.zip');manifest={};neural_ids={j['job_id'] for j in plan['neural_jobs']}
 def group_hash(value):
  text=str(value)
  return text if len(text)==64 and all(c in '0123456789abcdef' for c in text) else hashlib.sha256(text.encode()).hexdigest()
 with zipfile.ZipFile(dest,'w',zipfile.ZIP_DEFLATED) as archive:
  for ix,j in enumerate(plan['neural_jobs']+plan['logistic_jobs'],1):
   for part,target in [('val',j['source'])]+[('test',t) for t in ['coaid','fakenewsnet','liar']]:
    q,source_hash=frame(j,part,target,root,allowed,old,plan);columns=[n for n in q.columns if n.endswith('_margin')]
    assert columns and 'row_index' in q
    public=q[['row_index']+columns].copy();public['group_hash']=q.text_group.map(group_hash)
    assert set(public.columns)==set(['row_index','group_hash']+columns) and 'label' not in public
    name='scores/'+j['job_id']+'/'+part+'_'+target+'.csv';data=public.to_csv(index=False).encode();archive.writestr(name,data)
    manifest[name]={'sha256':hashlib.sha256(data).hexdigest(),'rows':len(public),'columns':public.columns.tolist(),'source_saved_file_sha256':source_hash,'source':j['source'],'target':target,'split_seed':j['split_seed'],'seed':j['seed'],'encoder':j['encoder'],'transform':j['transform'],'loss':j['loss']}
   if ix%10==0:print('Public index/margin files prepared:',ix,'/720 heads',flush=True)
  seen=set()
  for j in plan['neural_jobs']:
   for kind in ['split','cohort']:
    rel=j[kind]
    if rel in seen:continue
    seen.add(rel);p=Path(suite)/'prepared'/rel;assert digest(p)==j[kind+'_sha256'];q=pd.read_csv(p)
    public=q[['row_index','split']].copy() if kind=='split' else q[['row_index']].copy()
    if 'text_group' in q:public['group_hash']=q.text_group.map(group_hash)
    name=kind+'s/'+Path(rel).name;data=public.to_csv(index=False).encode();archive.writestr(name,data);manifest[name]={'sha256':hashlib.sha256(data).hexdigest(),'rows':len(public),'columns':public.columns.tolist()}
  archive.writestr('data_snapshots.json',json.dumps(config['source_inputs'],indent=2))
  archive.writestr('manifest.json',json.dumps(manifest,indent=2))
  archive.writestr('README.md','# Binary-task indices and model margins\n\nThis package contains author-generated model margins, zero-based processed-source row indices, group hashes and split/cohort membership for CoAID, FakeNewsNet and LIAR. Labels, source texts, user identifiers, expert annotations, embeddings and model weights are excluded. Monant is excluded. Obtain source data from its official owners and reconstruct the processed snapshots using the published preprocessing code and the hashes in data_snapshots.json. Prediction margins are author-generated outputs; source data retain their own access terms. Group hashes are SHA256 values, not normalized source text.\n')
 assert len([n for n in manifest if n.startswith('scores/')])==2880
 print('Prepared on Colab-local disk only:',dest,'bytes:',dest.stat().st_size,'SHA256:',digest(dest))
 from google.colab import files
 files.download(str(dest))
