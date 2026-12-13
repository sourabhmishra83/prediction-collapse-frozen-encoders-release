"""Train and evaluate classifier heads using the supplied experiment configuration.

Usage: python code/revision_r1/run.py --help lists the command-line inputs and options.
"""
from pathlib import Path
import argparse, hashlib, platform, random, shutil, time, uuid, warnings
import numpy as np
import pandas as pd
from common import read, write, digest, metrics, nll, objective, best_threshold, Selection, plan_and_approval

SOURCES = ['coaid','fakenewsnet','liar']


def state_hash(state):
    return hashlib.sha256(b''.join(v.detach().cpu().numpy().tobytes() for v in state.values())).hexdigest()


def model():
    import torch
    class Head(torch.nn.Module):
        def __init__(self):
            super().__init__(); self.drop=torch.nn.Dropout(.3)
            self.fc1=torch.nn.Linear(768,256); self.fc2=torch.nn.Linear(256,2)
        def forward(self,x): return self.fc2(self.drop(torch.relu(self.fc1(x))))
    return Head()


def materialize(suite,root,assets):
    plan,_=plan_and_approval(suite)
    for c in plan['input_caches']:
        src=Path(root)/c['drive_relative']; dst=Path(assets)/'cache'/c['encoder']/c['source']
        dst.mkdir(parents=True,exist_ok=True)
        for name,sha in [('vectors.pt',c['sha256']),('metadata.json',c['metadata_sha256'])]:
            p=dst/name
            if p.exists(): assert digest(p)==sha, str(p); continue
            assert (src/name).is_file(), 'Missing frozen cache: '+str(src/name)
            assert digest(src/name)==sha, 'Frozen cache differs: '+str(src/name)
            temp=p.with_suffix('.copying'); shutil.copyfile(src/name,temp)
            assert digest(temp)==sha; temp.replace(p)
        print('Verified cache:',c['encoder'],c['source'],flush=True)


def preflight(suite,assets):
    import torch
    suite=Path(suite); assets=Path(assets); plan,h=plan_and_approval(suite)
    splits={s:pd.read_csv(suite/f'prepared/splits/{s}_s42.csv') for s in SOURCES}
    for s,sp in splits.items():
        assert sp.row_index.tolist()==list(range(len(sp))) and set(sp.label)=={0,1}
        assert sp.groupby('text_group').split.nunique().max()==1 and set(sp.split)=={'train','val','test'}
        for part in ['train','val','test']: assert set(sp.loc[sp.split==part,'label'])=={0,1}
    for j in plan['neural_jobs']:
        for k in ['split','cohort']: assert digest(suite/'prepared'/j[k])==j[k+'_sha256']
        ids=pd.read_csv(suite/'prepared'/j['cohort']).row_index
        q=splits[j['source']].set_index('row_index').loc[ids]
        assert ids.is_unique and set(q.split)=={'train'} and int(q.label.sum())==round(.8*len(q))
        state=torch.load(suite/f"prepared/initial_states/seed{j['seed']}.pt",map_location='cpu',weights_only=True)
        assert state_hash(state)==j['initial_parameter_sha256']; model().load_state_dict(state)
    for c in plan['input_caches']:
        p=assets/'cache'/c['encoder']/c['source']
        assert (p/'vectors.pt').stat().st_size==c['bytes'] and digest(p/'vectors.pt')==c['sha256']
        assert digest(p/'metadata.json')==c['metadata_sha256']
        x=torch.load(p/'vectors.pt',map_location='cpu',weights_only=True)
        assert tuple(x.shape)==(len(splits[c['source']]),768) and x.dtype==torch.float32 and torch.isfinite(x).all()
    return {'status':'PASS','approved_plan_sha256':h,'neural_fits':108,'logistic_fits':36,'auxiliary_fits':216,
            'cached_matrices':6,'training_executed_by_preflight':False}


class Study:
    def __init__(self,suite,assets,out,device):
        import torch, scipy, sklearn
        self.torch=torch; self.suite=Path(suite); self.out=Path(out); self.out.mkdir(parents=True,exist_ok=True)
        self.plan,self.h=plan_and_approval(suite,execute=True); self.device=torch.device(device)
        torch.set_num_threads(2); torch.set_float32_matmul_precision('highest')
        torch.backends.cuda.matmul.allow_tf32=False; torch.backends.cudnn.allow_tf32=False
        torch.use_deterministic_algorithms(True)
        env={'plan_sha256':self.h,'python':platform.python_version(),'numpy':np.__version__,
             'pandas':pd.__version__,'scipy':scipy.__version__,'sklearn':sklearn.__version__,
             'torch':torch.__version__,'cuda':torch.version.cuda,'device':str(self.device),
             'gpu':torch.cuda.get_device_name(0) if self.device.type=='cuda' else None,
             'threads':2,'tf32':False,'deterministic_algorithms':True,
             'code_sha256':{p.name:digest(p) for p in sorted((self.suite/'code').glob('*.py'))}}
        p=self.out/'execution_environment.json'
        if p.exists(): assert read(p)==env, 'Execution environment changed; preserve this run and contact the research chat.'
        else: write(p,env)
        self.splits={s:pd.read_csv(self.suite/f'prepared/splits/{s}_s42.csv') for s in SOURCES}
        self.raw={(c['encoder'],c['source']):torch.load(Path(assets)/'cache'/c['encoder']/c['source']/'vectors.pt',
                   map_location='cpu',weights_only=True).numpy() for c in self.plan['input_caches']}

    def rows(self,source,target,part):
        q=self.splits[target].query('split == @part').copy()
        if part=='test':
            groups=set(self.splits[source].query("split == 'train'").text_group)
            q=q[~q.text_group.isin(groups)]
        assert set(q.label)=={0,1}
        return q

    def begin(self,j):
        dest=self.out/'results'/j['job_id']; record=dest/'result.json'
        if record.exists():
            r=read(record); assert r['job']==j and r['plan_sha256']==self.h
            for n,h in r['files_sha256'].items(): assert digest(dest/n)==h
            print('Verified completed:',j['job_id'],flush=True); return None,dest
        assert not dest.exists(), 'Incomplete final directory: '+str(dest)
        tmp=dest.with_name(dest.name+'.pending'); tmp.parent.mkdir(exist_ok=True)
        if tmp.exists():
            marker=read(tmp/'attempt.json'); assert marker['plan_sha256']==self.h and marker['job_id']==j['job_id']
            archive=self.out/'incomplete_attempts'; archive.mkdir(exist_ok=True)
            tmp.rename(archive/(j['job_id']+'_'+uuid.uuid4().hex))
        tmp.mkdir(); write(tmp/'attempt.json',{'plan_sha256':self.h,'job_id':j['job_id']})
        return tmp,dest

    def finish(self,tmp,dest,j,record):
        record.update(job=j,plan_sha256=self.h,files_sha256={p.name:digest(p) for p in sorted(tmp.iterdir()) if p.is_file()})
        write(tmp/'result.json',record); tmp.rename(dest)
        print('Completed:',j['job_id'],record.get('stop_reason',''),flush=True)

    def source_setup(self,j,tmp):
        ids=pd.read_csv(self.suite/'prepared'/j['cohort']).row_index.to_numpy()
        x=self.raw[j['encoder'],j['source']][ids].astype(np.float64)
        mean=x.mean(0); sd=x.std(0,ddof=0); scale=np.where(sd==0,1.,sd)
        if j['transform']=='raw': mean=np.zeros(768); scale=np.ones(768)
        elif j['transform']=='center_only': scale=np.ones(768)
        assert j['transform'] in ['raw','center_only','standardize']
        np.savez(tmp/'transform.npz',mean=mean,scale=scale,zero_variance=sd==0)
        features={s:((self.raw[j['encoder'],s].astype(np.float64)-mean)/scale).astype(np.float32) for s in SOURCES}
        assert all(np.isfinite(v).all() for v in features.values())
        return ids,self.splits[j['source']].label.to_numpy(int)[ids],features

    def save_scores(self,tmp,source,features,states,score):
        records=[]
        for part,targets in [('val',[source]),('test',SOURCES)]:
            for target in targets:
                q=self.rows(source,target,part); row=q[['row_index','label','text_group']].copy()
                for endpoint,state in states.items():
                    margin=np.asarray(score(state,features[target][q.row_index.to_numpy()]),dtype=np.float64)
                    assert np.isfinite(margin).all(); row[endpoint+'_margin']=margin
                    records.append({'target':target,'population':part,'endpoint':endpoint,**metrics(q.label,margin)})
                row.to_csv(tmp/f'{part}_{target}_scores.csv',index=False)
        write(tmp/'endpoint_metrics.json',records)

    def neural(self,j):
        torch=self.torch; tmp,dest=self.begin(j)
        if tmp is None:return
        started=time.perf_counter(); ids,y,features=self.source_setup(j,tmp)
        random.seed(j['seed']); np.random.seed(j['seed']); torch.manual_seed(j['seed'])
        if torch.cuda.is_available(): torch.cuda.manual_seed_all(j['seed'])
        net=model().to(self.device)
        init=torch.load(self.suite/f"prepared/initial_states/seed{j['seed']}.pt",map_location='cpu',weights_only=True)
        assert state_hash(init)==j['initial_parameter_sha256']; net.load_state_dict(init)
        def snapshot():return {k:v.detach().cpu().clone() for k,v in net.state_dict().items()}
        def score(state,x):
            net.load_state_dict(state); net.eval(); values=[]
            with torch.no_grad():
                for start in range(0,len(x),4096):
                    z=net(torch.as_tensor(x[start:start+4096],device=self.device)).cpu().numpy()
                    values.append(z[:,1].astype(np.float64)-z[:,0].astype(np.float64))
            return np.concatenate(values)
        states={'initial':snapshot()}; vi=self.rows(j['source'],j['source'],'val'); vx=features[j['source']][vi.row_index]
        initial_m=metrics(vi.label,score(states['initial'],vx))
        xt=torch.as_tensor(features[j['source']][ids],device=self.device); yt=torch.as_tensor(y,device=self.device)
        weights=None if j['loss']=='unweighted_ce' else torch.as_tensor(len(y)/(2*np.bincount(y,minlength=2)),dtype=torch.float32,device=self.device)
        criterion=torch.nn.CrossEntropyLoss(weight=weights)
        opt=torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=.0001)
        selector=Selection(); trajectory=[]; gradients=[]; stop='max_updates_5000'
        for u in range(1,5001):
            lr=.001*min(u/3,1.)
            for g in opt.param_groups:g['lr']=lr
            net.train(); opt.zero_grad(set_to_none=True); loss=criterion(net(xt),yt)
            if not torch.isfinite(loss):raise FloatingPointError('Non-finite training loss; preserved '+str(tmp))
            loss.backward(); gn=torch.nn.utils.clip_grad_norm_(net.parameters(),1.)
            if not torch.isfinite(gn):raise FloatingPointError('Non-finite gradient; preserved '+str(tmp))
            opt.step(); gradients.append({'update':u,'lr':lr,'training_objective':float(loss.detach().cpu()),'gradient_norm_before_clip':float(gn)})
            if u==1 or u%10==0:
                current=snapshot(); margins=score(current,vx); m=metrics(vi.label,margins)
                for key in selector.observe(u,m):states[key]=current
                if u in [1,30,300]:states['update_'+str(u)]=current
                w=net.fc2.weight.detach().cpu().numpy(); b=net.fc2.bias.detach().cpu().numpy()
                trajectory.append({'update':u,'source_validation':m,'stale_checks':selector.stale,
                    'margin_by_class':{str(c):{'mean':float(margins[vi.label.to_numpy()==c].mean()),'variance':float(margins[vi.label.to_numpy()==c].var())} for c in [0,1]},
                    'output_bias':b.tolist(),'output_bias_difference':float(b[1]-b[0]),
                    'output_weight_singular_values':np.linalg.svd(w,compute_uv=False).astype(float).tolist()})
                if u%100==0:print(j['job_id'],u,'valCE',round(m['nll'],5),'stale',selector.stale,flush=True)
                if selector.should_stop(u):stop='source_validation_CE_early_stop';break
        states['final']=snapshot()
        assert set(['best_CE','best_AUROC','best_F1','update_1','update_30','update_300']).issubset(states)
        for key,state in states.items():torch.save(state,tmp/(key+'_model.pt'))
        write(tmp/'trajectory.json',trajectory); pd.DataFrame(gradients).to_csv(tmp/'optimizer_steps.csv',index=False)
        self.save_scores(tmp,j['source'],features,states,score)
        self.finish(tmp,dest,j,{'stop_reason':stop,'optimizer_updates':u,'selected_updates':selector.updates,
            'initial_parameter_sha256':state_hash(states['initial']),'initial_validation':initial_m,
            'training_ever_observed_validation_collapsed':any(t['source_validation']['collapsed'] for t in trajectory),
            'training_ever_scope':'update 1 and every 10 updates; not all optimizer steps; initialization excluded',
            'state_parameter_sha256':{k:state_hash(s) for k,s in states.items()},'seconds':time.perf_counter()-started})

    def logistic(self,j):
        from scipy.optimize import minimize
        tmp,dest=self.begin(j)
        if tmp is None:return
        ids,y,features=self.source_setup(j,tmp); x=features[j['source']][ids].astype(np.float64)
        sw=np.ones(len(y)) if j['loss']=='unweighted_ce' else len(y)/(2*np.bincount(y,minlength=2)[y])
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            fit=minimize(objective,np.zeros(769),args=(x,y,sw,1.),method='L-BFGS-B',jac=True,
                options={'maxiter':100000,'maxfun':200000,'gtol':1e-8,'ftol':1e-15,'maxls':100})
        value,gradient=objective(fit.x,x,y,sw,1.)
        converged=bool(fit.success and np.isfinite(fit.x).all() and np.max(np.abs(gradient))<=1e-5 and not caught)
        diag={'converged':converged,'iterations':int(fit.nit),'objective':value,'max_abs_gradient':float(np.max(np.abs(gradient))),
              'message':str(fit.message),'warnings':[str(w.message) for w in caught]}
        write(tmp/'convergence.json',diag)
        np.savez(tmp/'linear_model.npz',theta=fit.x)
        self.save_scores(tmp,j['source'],features,{'converged_candidate':fit.x},lambda t,x:x.astype(np.float64)@t[:-1]+t[-1])
        self.finish(tmp,dest,j,{'convergence':diag,'stop_reason':'converged' if converged else 'nonconverged_reported_no_refit',
            'initialization':'not monitored','training_ever':'not monitored','selected_final':'one final candidate; not a neural checkpoint'})

    def calibration(self,j):
        from scipy.optimize import minimize,minimize_scalar
        tmp,dest=self.begin(j)
        if tmp is None:return
        src=self.out/'results'/j['neural_job_id']; r=read(src/'result.json')
        for name,sha in r['files_sha256'].items():assert digest(src/name)==sha
        source=r['job']['source']; val=pd.read_csv(src/f'val_{source}_scores.csv',float_precision='round_trip')
        z=val.best_CE_margin.to_numpy(); y=val.label.to_numpy(); finite=True
        if j['kind']=='temperature':
            fit=minimize_scalar(lambda logt:nll(y,z/np.exp(logt)),method='bounded',bounds=(np.log(.05),np.log(20)),options={'xatol':1e-10,'maxiter':10000})

            candidates=[float(fit.x),np.log(.05),0.,np.log(20)]
            logt=min(candidates,key=lambda t:nll(y,z/np.exp(t))); T=float(np.exp(logt))
            diag={'temperature':T,'optimizer_success':bool(fit.success),'bound_hit':bool(T<=.050001 or T>=19.99999),'source_validation_nll':nll(y,z/T)}
            finite=bool(fit.success and np.isfinite(T)); apply=lambda v:v/T
        else:
            x=z[:,None]
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter('always')
                fit=minimize(objective,np.array([1.,0.]),args=(x,y,None,None),method='L-BFGS-B',jac=True,
                    options={'maxiter':10000,'gtol':1e-8,'ftol':1e-15,'maxls':100})
            value,grad=objective(fit.x,x,y)

            a=z[y==0]; b=z[y==1]
            separation=bool((a.max()<=b.min() and a.min()<b.max()) or (b.max()<=a.min() and b.min()<a.max()))
            rank_deficient=bool(np.ptp(z)==0)
            finite=bool(fit.success and np.isfinite(fit.x).all() and np.max(np.abs(grad))<=1e-8 and not separation and not rank_deficient and not caught)
            diag={'slope':float(fit.x[0]),'intercept':float(fit.x[1]),'optimizer_success':bool(fit.success),
                  'valid_finite_MLE':finite,'separation':separation,'rank_deficient_constant_margin':rank_deficient,'max_abs_gradient':float(np.max(np.abs(grad))),
                  'iterations':int(fit.nit),'message':str(fit.message),'warnings':[str(w.message) for w in caught],
                  'source_validation_nll':value}
            apply=lambda v:fit.x[0]*v+fit.x[1]
        write(tmp/'calibration_fit.json',diag); evaluations=[]
        if finite:
            for part,targets in [('val',[source]),('test',SOURCES)]:
                for target in targets:
                    q=pd.read_csv(src/f'{part}_{target}_scores.csv',float_precision='round_trip')
                    q=q[['row_index','label','text_group','best_CE_margin']].copy()
                    q['calibrated_margin']=apply(q.best_CE_margin.to_numpy()); q.to_csv(tmp/f'{part}_{target}_scores.csv',index=False)
                    evaluations.append({'population':part,'target':target,**metrics(q.label,q.calibrated_margin)})
        write(tmp/'calibrated_metrics.json',evaluations)
        self.finish(tmp,dest,j,{'diagnostic_valid':finite,'fit':diag,'source_head_result_sha256':digest(src/'result.json'),
            'fit_population':'same source validation used for primary checkpoint; no target labels; reuse is disclosed'})


def main():
    p=argparse.ArgumentParser();p.add_argument('--suite',required=True);p.add_argument('--assets',required=True)
    p.add_argument('--root');p.add_argument('--out');p.add_argument('--device',default='cuda')
    p.add_argument('--stage',choices=['materialize','preflight','neural','logistic','calibration','all'],required=True)
    p.add_argument('--execute',action='store_true');a=p.parse_args()
    if a.stage=='materialize':materialize(a.suite,a.root,a.assets);return
    check=preflight(a.suite,a.assets); print(check,flush=True)
    if a.stage=='preflight':return
    if not a.execute:raise PermissionError('Fits require --execute and the approved exact plan.')
    assert a.out,'A new result folder is required'
    study=Study(a.suite,a.assets,a.out,a.device)
    for stage,key,method in [('neural','neural_jobs',study.neural),('logistic','logistic_jobs',study.logistic),('calibration','auxiliary_calibration_jobs',study.calibration)]:
        if a.stage in [stage,'all']:
            for j in study.plan[key]:method(j)


if __name__=='__main__':main()
