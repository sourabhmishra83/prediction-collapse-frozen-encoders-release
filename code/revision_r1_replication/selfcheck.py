"""Deterministic synthetic checks only. No fit or optimizer step is executed."""
import argparse, json
import numpy as np
from common import objective, sigmoid, Selection, metrics, best_threshold, plan_and_approval


def check(suite=None,with_torch=False):
    rng=np.random.default_rng(9); x=rng.normal(size=(16,4)); y=np.tile([0,1],8); t=rng.normal(size=5)
    for C in [None,1.]:
        for sw in [None,np.where(y==1,2.,.5)]:
            _,g=objective(t,x,y,sw,C); numeric=[]
            for k in range(5):
                d=np.zeros(5);d[k]=1e-6
                numeric.append((objective(t+d,x,y,sw,C)[0]-objective(t-d,x,y,sw,C)[0])/2e-6)
            assert np.max(np.abs(g-numeric))<1e-8
    assert np.isfinite(sigmoid(np.array([-1e6,0,1e6]))).all()
    a=Selection();m={'nll':1.,'auroc':.5,'macro_f1':.4}
    assert len(a.observe(1,m))==3 and not a.observe(10,m) and set(a.updates.values())=={1}
    for u in range(20,301,10):a.observe(u,m)
    assert a.should_stop(300) and not a.should_stop(290)
    a.observe(310,dict(m,nll=.9));assert not a.should_stop(310)
    try:a.observe(0,m);raise RuntimeError('Initialization unexpectedly selected')
    except AssertionError:pass
    y=np.array([0,0,1,1]);z=np.array([-2,-1,1,2.]);m=metrics(y,z)
    assert m['macro_f1']==1 and m['auroc']==1 and m['confusion_matrix']==[[2,0],[0,2]]
    assert not m['collapsed'] and metrics(y,np.ones(4))['collapse_direction']=='class1'
    assert metrics(y,np.zeros(4))['collapse_direction']=='class0' # strict >0 matches archived argmax ties.
    for i in range(10):
        yy=rng.integers(0,2,20);zz=np.round(rng.normal(size=20),1)
        if set(yy)!={0,1}:continue
        cut=best_threshold(yy,zz); actual=metrics(yy,zz,(zz>=cut).astype(int))['macro_f1']
        brute=max(metrics(yy,zz,(zz>=c).astype(int))['macro_f1'] for c in np.r_[np.unique(zz),np.nextafter(zz.max(),np.inf),0.])
        assert abs(actual-brute)<1e-12
    if suite:plan_and_approval(suite)
    if with_torch:
        import torch, tempfile
        import pandas as pd
        from pathlib import Path
        from engine import model,state_hash,Study
        net=model().eval(); original={k:v.clone() for k,v in net.state_dict().items()}
        with torch.no_grad():assert net(torch.zeros(2,768)).shape==(2,2)
        assert state_hash(net.state_dict())==state_hash(original)
        # Synthetic extreme held-out values cannot influence the source-cohort transform.
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);(root/'prepared').mkdir()
            pd.DataFrame({'row_index':[0,1]}).to_csv(root/'prepared/cohort.csv',index=False)
            study=Study.__new__(Study);study.suite=root
            frame=pd.DataFrame({'row_index':range(6),'label':[0,1,0,1,0,1],
                'text_group':['a','b','g','h','c','d'],'split':['train','train','val','val','test','test']})
            target=pd.DataFrame({'row_index':range(3),'label':[0,0,1],
                'text_group':['a','c','d'],'split':['test']*3})
            study.splits={'coaid':frame,'fakenewsnet':target,'liar':target}
            assert study.rows('coaid','fakenewsnet','test').row_index.tolist()==[1,2]
            vectors=np.tile(np.array([1.,5.,10000.,10001.,10002.,10003.])[:,None],(1,768)).astype(np.float32)
            study.raw={('test',s):vectors.copy() for s in ['coaid','fakenewsnet','liar']}
            job={'source':'coaid','encoder':'test','cohort':'cohort.csv','transform':'standardize'}
            ids,labels,features=study.source_setup(job,root)
            assert np.array_equal(features['coaid'][ids],np.tile(np.array([-1.,1.])[:,None],(1,768)))
            assert features['fakenewsnet'][2,0]==4998.5
            job['transform']='center_only';_,_,center=study.source_setup(job,root)
            assert center['coaid'][0,0]==-2. and center['coaid'][1,0]==2.
            job['transform']='raw';_,_,raw=study.source_setup(job,root)
            assert np.array_equal(raw['coaid'],vectors)
    result={'status':'PASS','checks':['weighted/unweighted penalized/unpenalized objective gradients','numerically stable sigmoid','earliest checkpoint ties','minimum-budget/patience stopping','initialization exclusion','confusion metrics','source-only threshold exhaustive comparison','package approval/hash binding'],
        'model_fits_executed':0,'optimizer_steps_executed':0,'torch_forward_checked':with_torch,
        'source_only_transform_and_group_exclusion_checked':with_torch}
    print(json.dumps(result,indent=2));return result


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--suite');p.add_argument('--with-torch',action='store_true');a=p.parse_args();check(a.suite,a.with_torch)
