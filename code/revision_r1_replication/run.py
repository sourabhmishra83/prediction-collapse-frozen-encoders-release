"""Train and evaluate classifier heads using the supplied experiment configuration.

Usage: python code/revision_r1_replication/run.py --help lists the command-line inputs and options.
"""
from pathlib import Path
import argparse,json,platform,time
import numpy as np,pandas as pd
from common import read,write,digest,plan_and_approval
from engine import Study,materialize,model,state_hash,SOURCES

def verify_reuse(suite,parent_out):
    plan,h=plan_and_approval(suite);parent=read(Path(suite)/'parent_plan.json')
    expected={j['job_id']:j for key in ['neural_jobs','logistic_jobs','auxiliary_calibration_jobs'] for j in parent[key]}
    count=0
    for key in ['neural_jobs','logistic_jobs','auxiliary_jobs']:
        for j in plan[key]:
            if j['execution']!='reuse_verified_first_stage':continue
            folder=Path(parent_out)/'results'/j['job_id'];r=read(folder/'result.json')
            assert r['plan_sha256']==plan['approved_parent_plan_sha256'] and r['job']==expected[j['job_id']]
            if 'reuse_result_json_sha256' in j:assert digest(folder/'result.json')==j['reuse_result_json_sha256']
            for name,hashvalue in r['files_sha256'].items():
                assert Path(name).name==name and digest(folder/name)==hashvalue,(j['job_id'],name)
            count+=1
    assert count==360
    return count

def preflight(suite,assets,parent_out):
    import torch
    suite=Path(suite);assets=Path(assets);plan,h=plan_and_approval(suite)
    assert digest(suite/'parent_plan.json')==plan['approved_parent_plan_sha256']
    frames={}
    for split in plan['split_seeds']:
        for source in SOURCES:
            sp=pd.read_csv(suite/f'prepared/splits/{source}_s{split}.csv');frames[source,split]=sp
            assert sp.row_index.tolist()==list(range(len(sp))) and sp.groupby('text_group').split.nunique().max()==1
            for part in ['train','val','test']:assert set(sp.loc[sp.split==part,'label'])=={0,1}
            if split!=42:
                base=frames[source,42]
                assert sp[['row_index','label','text_group']].equals(base[['row_index','label','text_group']])
    for rel,hashvalue in plan['frozen_preparation_files'].items():assert digest(suite/rel)==hashvalue
    for j in plan['neural_jobs']+plan['logistic_jobs']:
        for k in ['split','cohort']:assert digest(suite/'prepared'/j[k])==j[k+'_sha256']
        ids=pd.read_csv(suite/'prepared'/j['cohort']).row_index
        q=frames[j['source'],j['split_seed']].set_index('row_index').loc[ids]
        assert ids.is_unique and len(ids)==j['fixed_n'] and set(q.split)=={'train'} and int(q.label.sum())==round(.8*len(q))
        state=torch.load(suite/f"prepared/initial_states/seed{j['seed']}.pt",map_location='cpu',weights_only=True)
        assert state_hash(state)==j['initial_parameter_sha256']
    for c in plan['input_caches']:
        p=assets/'cache'/c['encoder']/c['source']
        assert digest(p/'vectors.pt')==c['sha256'] and digest(p/'metadata.json')==c['metadata_sha256']
        x=torch.load(p/'vectors.pt',map_location='cpu',weights_only=True)
        assert tuple(x.shape)==(len(frames[c['source'],42]),768) and x.dtype==torch.float32 and torch.isfinite(x).all()
    count=verify_reuse(suite,parent_out)
    report={'status':'PASS','plan_sha256':h,'source_split_allocations':9,'cohorts':45,'reused_artifacts_verified':count,'new_fit_counts':plan['new_fit_counts'],'fits_executed_by_preflight':0}
    print(json.dumps(report,indent=2),flush=True);return report

def environment_check(suite,parent_out):
    import torch,scipy,sklearn
    expected=read(Path(suite)/'parent_environment.json')
    assert read(Path(parent_out)/'execution_environment.json')==expected,'Parent runtime record differs'
    assert torch.cuda.is_available(),'Select T4 GPU in Colab'
    actual={'python':platform.python_version(),'numpy':np.__version__,'pandas':pd.__version__,'scipy':scipy.__version__,'sklearn':sklearn.__version__,'torch':torch.__version__,'cuda':torch.version.cuda,'gpu':torch.cuda.get_device_name(0)}
    differences={k:{'expected':expected[k],'actual':v} for k,v in actual.items() if v!=expected[k]}
    assert not differences,'Runtime differs from frozen parent; stop and share this report: '+json.dumps(differences)
    print('Exact parent software and Tesla T4 verified.',flush=True)

def main():
    p=argparse.ArgumentParser();p.add_argument('--suite',required=True);p.add_argument('--assets',required=True);p.add_argument('--root');p.add_argument('--out');p.add_argument('--parent-out',required=True)
    p.add_argument('--stage',choices=['materialize','preflight','environment','all'],required=True);p.add_argument('--execute',action='store_true');a=p.parse_args()
    if a.stage=='materialize':materialize(a.suite,a.root,a.assets);return
    if a.stage=='environment':environment_check(a.suite,a.parent_out);return
    check=preflight(a.suite,a.assets,a.parent_out)
    if a.stage=='preflight':return
    assert a.execute and a.out,'Approved execution requires --execute and a separate output directory'
    assert Path(a.out).resolve()!=Path(a.parent_out).resolve()
    environment_check(a.suite,a.parent_out)
    study=Study(a.suite,a.assets,a.out,'cuda');plan=study.plan;out=Path(a.out)
    write(out/'preflight.json',check);done=0
    for key,method in [('neural_jobs',study.neural),('logistic_jobs',study.logistic),('auxiliary_jobs',study.calibration)]:
        for j in plan[key]:
            if j['execution']=='reuse_verified_first_stage':continue
            split=j.get('split_seed')
            if split is not None:study.splits={s:pd.read_csv(Path(a.suite)/f'prepared/splits/{s}_s{split}.csv') for s in SOURCES}
            write(out/'progress.json',{'status':'RUNNING','current_job':j['job_id'],'stage':key,'visited_new_jobs':done,'expected_new_jobs':1440,'time_utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),'note':'Visited includes hash-verified resumes; not independent executions.'})
            print(f'[{done+1}/1440]',j['job_id'],flush=True);method(j);done+=1
    assert done==1440
    write(out/'progress.json',{'status':'FITS_FINISHED_PENDING_SUMMARY','visited_new_jobs':done,'expected_new_jobs':1440})
if __name__=='__main__':main()
