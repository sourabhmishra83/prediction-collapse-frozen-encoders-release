"""Revision R1 numerical helpers. Importing this file never fits a model."""
from pathlib import Path
import hashlib, json
import numpy as np


def read(p):
    return json.loads(Path(p).read_text(encoding='utf-8'))


def write(p, value):
    def clean(v):
        if isinstance(v, dict): return {k:clean(x) for k,x in v.items()}
        if isinstance(v, (list,tuple)): return [clean(x) for x in v]
        if isinstance(v, (float,np.floating)) and not np.isfinite(v): return None
        return v
    p = Path(p); p.parent.mkdir(parents=True, exist_ok=True)
    t = p.with_suffix(p.suffix + '.tmp')
    t.write_text(json.dumps(clean(value), indent=2, sort_keys=True, allow_nan=False) + '\n', encoding='utf-8')
    t.replace(p)


def digest(p):
    h = hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda: f.read(1048576), b''): h.update(b)
    return h.hexdigest()


def sigmoid(z):
    z = np.asarray(z, dtype=np.float64)
    return np.exp(-np.logaddexp(0, -z))


def nll(y, z):
    return float(np.mean(np.logaddexp(0, z) - np.asarray(y) * z))


def objective(theta, x, y, weights=None, C=None):
    """Weighted mean logistic NLL + ||w||²/(2*C*sum(weights)); intercept unpenalized."""
    y = np.asarray(y); sw = np.ones(len(y)) if weights is None else weights
    z = x @ theta[:-1] + theta[-1]; mass = sw.sum()
    error = sw * (sigmoid(z) - y) / mass
    reg = 0 if C is None else np.dot(theta[:-1], theta[:-1]) / (2*C*mass)
    grad = x.T @ error
    if C is not None: grad = grad + theta[:-1] / (C*mass)
    return float(np.sum(sw*(np.logaddexp(0,z)-y*z))/mass + reg), np.r_[grad, error.sum()]


def metrics(y, z, pred=None):
    from sklearn.metrics import roc_auc_score, average_precision_score, matthews_corrcoef
    y = np.asarray(y, int); z = np.asarray(z, float)
    assert len(y) == len(z) and len(y) and np.isfinite(z).all() and set(y) == {0,1}
    pred = (z > 0).astype(int) if pred is None else np.asarray(pred, int)
    tn = int(((y==0)&(pred==0)).sum()); fp = int(((y==0)&(pred==1)).sum())
    fn = int(((y==1)&(pred==0)).sum()); tp = int(((y==1)&(pred==1)).sum())
    q = float(pred.mean()); p = sigmoid(z); ece = 0.; bins = []
    for b in range(10):
        mask = (p >= b/10) & ((p < (b+1)/10) if b<9 else (p<=1))
        count = int(mask.sum())
        pp = float(p[mask].mean()) if count else None; yy = float(y[mask].mean()) if count else None
        if count: ece += count/len(y) * abs(pp-yy)
        bins.append({'bin':b,'rows':count,'mean_probability':pp,'observed_fraction':yy})
    return {'rows':len(y),'confusion_matrix':[[tn,fp],[fn,tp]],
            'macro_f1': .5*((2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 0)+(2*tn/(2*tn+fp+fn) if 2*tn+fp+fn else 0)),
            'accuracy':float((pred==y).mean()),'mcc':float(matthews_corrcoef(y,pred)),
            'auroc':float(roc_auc_score(y,z)),'average_precision':float(average_precision_score(y,z)),
            'target_prevalence':float(y.mean()),'pred_class1_fraction':q,
            'collapsed':bool(q>=.98 or q<=.02),'collapse_direction':'class1' if q>=.98 else 'class0' if q<=.02 else 'none',
            'nll':nll(y,z),'brier':float(np.mean((p-y)**2)),'ece_10_equal_width':float(ece),
            'reliability_bins':bins,
            'collapse_sensitivity':{str(t):bool(q>=t or q<=1-t) for t in [.90,.95,.98,.99]}}


def best_threshold(y, margin):
    y = np.asarray(y, int); margin = np.asarray(margin, float)
    order = np.argsort(margin, kind='stable'); v = margin[order]; ys = y[order]
    candidates = np.unique(np.r_[v, np.nextafter(v[-1], np.inf), 0.])
    cs = np.r_[0, np.cumsum(ys)]; i = np.searchsorted(v,candidates,side='left')
    tp = ys.sum()-cs[i]; fp = len(y)-i-tp; fn = ys.sum()-tp; tn = len(y)-ys.sum()-fp
    a=2*tp+fp+fn; b=2*tn+fp+fn
    f=.5*(np.divide(2*tp,a,out=np.zeros_like(a,float),where=a!=0)+np.divide(2*tn,b,out=np.zeros_like(b,float),where=b!=0))
    ties=np.flatnonzero(np.isclose(f,f.max(),rtol=0,atol=1e-12))
    pick=min(ties,key=lambda i:(abs(candidates[i]),candidates[i]))
    return float(candidates[pick])


class Selection:
    """Initialization excluded; strict improvements select earliest ties."""
    def __init__(self):
        self.best = {'best_CE':float('inf'),'best_AUROC':-float('inf'),'best_F1':-float('inf')}
        self.updates = {}; self.stop_reference = float('inf'); self.stale = 0

    def observe(self, update, m):
        assert update > 0
        changed = []
        for key, value in [('best_CE',m['nll']),('best_AUROC',m['auroc']),('best_F1',m['macro_f1'])]:
            if (value < self.best[key]) if key=='best_CE' else (value > self.best[key]):
                self.best[key]=value; self.updates[key]=update; changed.append(key)
        # Update 1 is an additional checkpoint, not one of the scheduled 10-update checks.
        if update % 10 == 0:
            if m['nll'] < self.stop_reference - 1e-5:
                self.stop_reference=m['nll']; self.stale=0
            else: self.stale += 1
        return changed

    def should_stop(self, update):
        return update >= 300 and self.stale >= 20


def plan_and_approval(suite, execute=False):
    suite=Path(suite); manifest=read(suite/'package_manifest.json')
    for name, sha in manifest['files'].items():
        assert digest(suite/name)==sha, 'Package changed: '+name
    plan=read(suite/'plan.json'); h=digest(suite/'plan.json'); a=read(suite/'approval_record.json')
    assert len(plan['neural_jobs'])==540 and len(plan['logistic_jobs'])==180 and len(plan['auxiliary_jobs'])==1080
    plan['auxiliary_calibration_jobs']=plan['auxiliary_jobs']
    assert a['status']=='approved' and a['approved_plan_sha256']==h and a['approval_text']
    if execute is not True: return plan,h
    return plan,h
