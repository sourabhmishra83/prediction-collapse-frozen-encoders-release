"""Paired fixed-model uncertainty from saved margins. Never fits a model.

Usage: Import from the corresponding execution notebook or run from the project root with its configured local inputs.
"""
from pathlib import Path
import hashlib,json,os,time,threading,contextlib,zipfile,platform
os.environ.setdefault('OPENBLAS_NUM_THREADS','2')
os.environ.setdefault('OMP_NUM_THREADS','2')
import numpy as np,pandas as pd
B=2000;SEED=20261208
PLAN='362f31c0d9341fcee61459e898996e371340b5401f30e916bdfe7f44832caa60'

def digest(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for block in iter(lambda:f.read(4*1024*1024),b''):h.update(block)
    return h.hexdigest()

@contextlib.contextmanager
def heartbeat(label):
    stop=threading.Event();start=time.monotonic()
    def beat():
        while not stop.wait(20):print(f'{label}: working ({int(time.monotonic()-start)} seconds)',flush=True)
    th=threading.Thread(target=beat,daemon=True);th.start()
    try:yield
    finally:stop.set();th.join(timeout=1)

def sigmoid(z):
    z=np.asarray(z,float);p=np.empty_like(z);ok=z>=0
    p[ok]=1/(1+np.exp(-z[ok]));a=np.exp(z[~ok]);p[~ok]=a/(1+a);return p

def weighted_metrics(y,z,W):
    pred=z>0;order=np.argsort(z,kind='stable');v=z[order]
    starts=np.r_[0,np.flatnonzero(np.diff(v)!=0)+1];err=(sigmoid(z)-y)**2;output=[]
    for i in range(0,len(W),100):
        w=W[i:i+100].astype(float);mass=w.sum(1);pos=w@y;neg=mass-pos
        tp=w@(y*pred);fp=w@((1-y)*pred);fn=pos-tp;tn=neg-fp
        div=lambda a,b:np.divide(a,b,out=np.zeros_like(a),where=b!=0)
        f=.5*(div(2*tp,2*tp+fp+fn)+div(2*tn,2*tn+fp+fn))
        ws=w[:,order];yp=y[order];pg=np.add.reduceat(ws*yp,starts,axis=1);ng=np.add.reduceat(ws*(1-yp),starts,axis=1)
        numerator=(pg*(np.cumsum(ng,axis=1)-.5*ng)).sum(1)
        auc=np.divide(numerator,pos*neg,out=np.full_like(pos,np.nan),where=pos*neg!=0)
        values=np.column_stack([f,auc,(w@err)/mass]);values[(pos==0)|(neg==0)]=np.nan;output.append(values)
    return np.vstack(output)

def holm(values):
    p=np.asarray(values,float);order=np.argsort(p,kind='stable');v=np.maximum.accumulate((len(p)-np.arange(len(p)))*p[order]);out=np.empty(len(p));out[order]=np.minimum(v,1);return out

def atomic_json(p,data):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_name(p.name+'.writing')
    tmp.write_text(json.dumps(data,indent=2),encoding='utf-8');tmp.replace(p)

def configuration(suite,root,allowed):
    assert digest(Path(suite)/'plan.json')==PLAN
    plan=json.loads((Path(suite)/'plan.json').read_text())
    parent=json.loads((Path(suite)/'parent_plan.json').read_text())
    old={j['job_id']:j for key in ['neural_jobs','logistic_jobs','auxiliary_calibration_jobs'] for j in parent[key]}
    binding={'plan_sha256':PLAN,'helper_sha256':digest(__file__),'bootstrap_replicates':B,'bootstrap_seed':SEED,'group_swap':'omitted; no under-resolved Monte Carlo test','replacement_ids_sha256':hashlib.sha256(json.dumps(sorted(allowed)).encode()).hexdigest()}
    return plan,old,binding

def score_frame(job,target,suite,root,allowed,old):
    reused=job['execution']=='reuse_verified_first_stage'
    folder=Path(root)/'New_Experiments'/('major_revision_r1_results/v1' if reused else 'major_revision_r1_replication_recovery/v1' if job['job_id'] in allowed else 'major_revision_r1_replication_results/v1')/'results'/job['job_id']
    record=json.loads((folder/'result.json').read_text())
    plan=json.loads((Path(suite)/'plan.json').read_text())
    assert record['job']==(old[job['job_id']] if reused else job)
    assert record['plan_sha256']==(plan['approved_parent_plan_sha256'] if reused else PLAN)
    if reused:assert digest(folder/'result.json')==job['reuse_result_json_sha256']
    name=f'test_{target}_scores.csv';expected=record['files_sha256'][name]
    local=Path('/content/discover_uncertainty_score_cache')/job['job_id']/name;local.parent.mkdir(parents=True,exist_ok=True)
    if not local.is_file():
        data=(folder/name).read_bytes();assert hashlib.sha256(data).hexdigest()==expected;local.write_bytes(data)
    assert digest(local)==expected
    return pd.read_csv(local,float_precision='round_trip'),expected

def run_batch(suite,root,allowed,encoder,source,split):
    from scipy.stats import binomtest
    from sklearn.metrics import roc_auc_score,f1_score
    plan,old,binding=configuration(suite,root,allowed)
    lookup={(j['encoder'],j['source'],j['loss'],j['split_seed'],j['seed'],j['transform']):j for j in plan['neural_jobs']}
    bases=[j for j in plan['neural_jobs'] if (j['encoder'],j['source'],j['split_seed'],j['transform'])==(encoder,source,split,'raw')]
    assert len(bases)==10
    out=Path(root)/'New_Experiments/major_revision_r1_saved_margin_analysis/v1';out.mkdir(parents=True,exist_ok=True)
    cache={}
    for ix,j in enumerate(bases,1):
        dest=out/'parts'/f'{encoder}_{source}_s{split}_{j["loss"]}_r{j["seed"]}.json'
        frames={};hashes={}
        print(f'Input checks {ix}/10: {j["job_id"]}',flush=True)
        with heartbeat('Reading/hash-checking saved score files'):
            for target in ['coaid','fakenewsnet','liar']:
                for trans in ['raw','center_only','standardize']:
                    jj=lookup[(encoder,source,j['loss'],split,j['seed'],trans)]
                    frames[target,trans],hashes[target+'_'+trans]=score_frame(jj,target,suite,root,allowed,old)
        if dest.exists():
            saved=json.loads(dest.read_text());assert saved['binding']==binding and saved['score_hashes']==hashes
            assert len(saved['contrasts'])==15
            print('Verified completed analysis part; skipped.',flush=True);continue
        rows=[]
        for target in ['coaid','fakenewsnet','liar']:
            q=frames[target,'raw'];y=q.label.to_numpy(int)
            assert all(frames[target,t][['row_index','label','text_group']].equals(q[['row_index','label','text_group']]) for t in ['center_only','standardize'])
            key=(split,source,target)
            if key not in cache:
                groups,inverse=np.unique(q.text_group.to_numpy(),return_inverse=True);g=len(groups);rng=np.random.default_rng(SEED)
                counts=rng.multinomial(g,np.full(g,1/g),size=B).astype(np.uint16);cache[key]=(counts[:,inverse],inverse,g,q[['row_index','label','text_group']].copy())
            W,inverse,g,identity=cache[key];assert identity.equals(q[['row_index','label','text_group']])
            arrays={('raw',ep):q[ep+'_margin'].to_numpy() for ep in ['best_CE','best_F1','best_AUROC','final','update_30']}
            arrays.update({(t,'best_CE'):frames[target,t].best_CE_margin.to_numpy() for t in ['center_only','standardize']})
            boot={};points={}
            for endpoint,z in arrays.items():
                with heartbeat(f'Bootstrap {target} {endpoint}'):
                    boot[endpoint]=weighted_metrics(y,z,W);points[endpoint]=weighted_metrics(y,z,np.ones((1,len(y)),np.uint16))[0]
                assert abs(points[endpoint][0]-f1_score(y,z>0,average='macro',labels=[0,1]))<1e-12
                assert abs(points[endpoint][1]-roc_auc_score(y,z))<1e-12
            contrasts=[('center_only_vs_raw',('center_only','best_CE'),('raw','best_CE')),('standardize_vs_raw',('standardize','best_CE'),('raw','best_CE')),('CE_vs_F1',('raw','best_CE'),('raw','best_F1')),('AUROC_vs_F1',('raw','best_AUROC'),('raw','best_F1')),('final_vs_30',('raw','final'),('raw','update_30'))]
            for name,a,b in contrasts:
                diff=boot[a]-boot[b];good=np.isfinite(diff).all(1);assert good.any()
                low,high=np.quantile(diff[good],[.025,.975],axis=0);point=points[a]-points[b]
                ca=(arrays[a]>0)==y;cb=(arrays[b]>0)==y;better=int((ca&~cb).sum());worse=int((~ca&cb).sum())
                row={k:j[k] for k in ['encoder','source','loss','split_seed','seed']}
                row.update(target=target,contrast=name,rows=len(q),groups=g,bootstrap_valid=int(good.sum()),bootstrap_single_class_discarded=int((~good).sum()),a_correct_b_wrong=better,a_wrong_b_correct=worse,mcnemar_p=1. if better+worse==0 else float(binomtest(better,better+worse,.5).pvalue))
                for k,metric in enumerate(['macro_f1','auroc','brier']):row.update({metric+'_difference':float(point[k]),metric+'_low':float(low[k]),metric+'_high':float(high[k])})
                rows.append(row)
        atomic_json(dest,{'binding':binding,'score_hashes':hashes,'contrasts':rows})
        assert json.loads(dest.read_text())['binding']==binding
        print(f'SAVED/HASH-BOUND: {ix}/10 base configurations; {len(rows)} paired contrasts; no fitting.',flush=True)

def finish(suite,root,allowed):
    plan,old,binding=configuration(suite,root,allowed);out=Path(root)/'New_Experiments/major_revision_r1_saved_margin_analysis/v1';rows=[]
    for enc in ['RoBERTa','BERT']:
        for source in ['coaid','fakenewsnet','liar']:
            for split in [42,43,44]:
                for loss in ['unweighted_ce','weighted_ce']:
                    for seed in range(5):
                        p=out/'parts'/f'{enc}_{source}_s{split}_{loss}_r{seed}.json';assert p.is_file(),'Incomplete: '+p.name
                        part=json.loads(p.read_text());assert part['binding']==binding and len(part['contrasts'])==15;rows.extend(part['contrasts'])
    df=pd.DataFrame(rows);assert len(df)==2700 and not df.duplicated(['encoder','source','loss','split_seed','seed','target','contrast']).any()
    for name,ix in df.groupby('contrast').groups.items():assert len(ix)==540;df.loc[ix,'mcnemar_p_holm']=holm(df.loc[ix,'mcnemar_p'])
    analysis=out/'analysis';analysis.mkdir(exist_ok=True);df.to_csv(analysis/'full_grid_paired_uncertainty.csv',index=False)
    summary=[]
    for (contrast,domain),q in df.assign(domain=np.where(df.source==df.target,'source','transfer')).groupby(['contrast','domain']):
        row={'contrast':contrast,'domain':domain,'comparisons':len(q),'mcnemar_holm_below_05':int((q.mcnemar_p_holm<.05).sum())}
        for m in ['macro_f1','auroc','brier']:row.update({m+'_mean_difference':q[m+'_difference'].mean(),m+'_CI_above_zero':int((q[m+'_low']>0).sum()),m+'_CI_below_zero':int((q[m+'_high']<0).sum())})
        summary.append(row)
    pd.DataFrame(summary).to_csv(analysis/'full_grid_uncertainty_summary.csv',index=False)
    report={**binding,'status':'COMPLETE','base_configurations':180,'contrasts':2700,'families':5,'comparisons_per_family':540,'minimum_valid_bootstraps':int(df.bootstrap_valid.min()),'discarded_single_class_resamples':int(df.bootstrap_single_class_discarded.sum()),'fits_executed':0,'encoder_inference':0,'scope':'paired normalized-text-group percentile intervals for fixed saved heads; not intervals over retraining or independent data splits; McNemar is an independent-row reference','runtime':{'python':platform.python_version(),'numpy':np.__version__,'pandas':pd.__version__},'files_sha256':{n:digest(analysis/n) for n in ['full_grid_paired_uncertainty.csv','full_grid_uncertainty_summary.csv']}}
    atomic_json(analysis/'analysis_completion.json',report)
    z=analysis/'Discover_R1_full_grid_uncertainty.zip'
    with zipfile.ZipFile(z,'w',zipfile.ZIP_DEFLATED) as archive:
        for n in ['full_grid_paired_uncertainty.csv','full_grid_uncertainty_summary.csv','analysis_completion.json']:archive.write(analysis/n,n)
    print(json.dumps(report,indent=2));from google.colab import files;files.download(str(z))
