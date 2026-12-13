"""Verify completed classifier outputs and export aggregate evaluation results.

Usage: python code/revision_r1_replication/summarize.py --help lists the command-line inputs and options.
"""
from pathlib import Path
import argparse, json, zipfile
import pandas as pd
import numpy as np
from common import read, write, digest, metrics, best_threshold, plan_and_approval


def summarize(suite,out,parent_out):
    suite=Path(suite); out=Path(out); plan,h=plan_and_approval(suite)
    jobs=plan['neural_jobs']+plan['logistic_jobs']+plan['auxiliary_calibration_jobs']
    allrows=[]; statuses=[]; rules=[]; missing=[]; training=[]; calibration=[]; trajectories=[]
    parents={j['job_id']:j for j in plan['neural_jobs']}
    parent=read(suite/'parent_plan.json');oldjobs={j['job_id']:j for k in ['neural_jobs','logistic_jobs','auxiliary_calibration_jobs'] for j in parent[k]}
    linear_ids={j['job_id'] for j in plan['logistic_jobs']}
    for j in jobs:
        reused=j['execution']=='reuse_verified_first_stage'
        folder=(Path(parent_out) if reused else out)/'results'/j['job_id']; p=folder/'result.json'
        if not p.exists(): missing.append(j['job_id']);continue
        r=read(p); assert r['plan_sha256']==(plan['approved_parent_plan_sha256'] if reused else h) and r['job']==(oldjobs[j['job_id']] if reused else j)
        if reused and 'reuse_result_json_sha256' in j:assert digest(p)==j['reuse_result_json_sha256']
        for name,sha in r['files_sha256'].items():assert digest(folder/name)==sha, str(folder/name)
        statuses.append({'job_id':j['job_id'],'kind':'auxiliary' if 'neural_job_id' in j else 'logistic' if j['job_id'] in linear_ids else 'neural',
            'stop_reason':r.get('stop_reason'),'optimizer_updates':r.get('optimizer_updates'),
            'valid':r.get('diagnostic_valid',r.get('convergence',{}).get('converged',True))})
        base=parents[j['neural_job_id']] if 'neural_job_id' in j else j
        meta={k:base[k] for k in ['encoder','source','loss','split_seed','seed','transform'] if k in base};meta['job_id']=j['job_id'];meta['execution_origin']='reused_first_stage' if reused else 'new_replication'
        if 'neural_job_id' in j:
            calibration.append({**meta,'kind':j['kind'],'valid':r['diagnostic_valid'],**r['fit']})
            for v in read(folder/'calibrated_metrics.json'):
                allrows.append({**meta,'kind':j['kind'],'endpoint':'best_CE_calibrated',**{k:x for k,x in v.items() if k not in ['reliability_bins','confusion_matrix','collapse_sensitivity']},'confusion_matrix':json.dumps(v['confusion_matrix'])})
            continue
        if 'selected_updates' in r:
            training.append({**meta,'optimizer_updates':r['optimizer_updates'],'stop_reason':r['stop_reason'],
                'initial_parameter_sha256':r['initial_parameter_sha256'],
                'training_ever_observed_validation_collapsed':r['training_ever_observed_validation_collapsed'],
                **{k+'_update':v for k,v in r['selected_updates'].items()}})
            for t in read(folder/'trajectory.json'):
                trajectories.append({**meta,'optimizer_update':t['update'],'stale_checks':t['stale_checks'],
                    **{k:v for k,v in t['source_validation'].items() if k not in ['reliability_bins','confusion_matrix','collapse_sensitivity']},
                    'output_bias_difference':t['output_bias_difference'],
                    'class0_margin_mean':t['margin_by_class']['0']['mean'],'class1_margin_mean':t['margin_by_class']['1']['mean'],
                    'class0_margin_variance':t['margin_by_class']['0']['variance'],'class1_margin_variance':t['margin_by_class']['1']['variance']})
        for v in read(folder/'endpoint_metrics.json'):
            allrows.append({**meta,'kind':'logistic' if j['job_id'] in linear_ids else 'neural',**{k:x for k,x in v.items() if k not in ['reliability_bins','confusion_matrix','collapse_sensitivity']},'confusion_matrix':json.dumps(v['confusion_matrix'])})
        val=pd.read_csv(folder/f"val_{j['source']}_scores.csv",float_precision='round_trip')
        endpoints=[c[:-7] for c in val if c.endswith('_margin')]
        for endpoint in endpoints:
            vm=val[endpoint+'_margin'].to_numpy(); threshold=best_threshold(val.label,vm)
            sp=pd.read_csv(suite/'prepared'/j['split']);ids=pd.read_csv(suite/'prepared'/j['cohort']).row_index
            effective=.5 if j['loss']=='weighted_ce' else float(sp.set_index('row_index').loc[ids,'label'].mean()); prior=float(val.label.mean())
            offset=float(np.log(prior/(1-prior))-np.log(effective/(1-effective)))
            for target in ['coaid','fakenewsnet','liar']:
                q=pd.read_csv(folder/f'test_{target}_scores.csv',float_precision='round_trip'); z=q[endpoint+'_margin'].to_numpy()
                for rule,pred in [('raw',z>0),('source_prior',z+offset>0),('source_val_threshold',z>=threshold)]:
                    m=metrics(q.label,z,pred.astype(int))
                    rules.append({**meta,'endpoint':endpoint,'target':target,'rule':rule,'threshold':threshold if rule=='source_val_threshold' else 0.,'offset':offset if rule=='source_prior' else 0.,
                        **{k:v for k,v in m.items() if k not in ['reliability_bins','confusion_matrix','collapse_sensitivity']},'confusion_matrix':json.dumps(m['confusion_matrix'])})
    dest=out/'analysis'; dest.mkdir(exist_ok=True)
    pd.DataFrame(statuses).to_csv(dest/'job_status.csv',index=False)
    pd.DataFrame(allrows).to_csv(dest/'endpoint_metrics.csv',index=False)
    pd.DataFrame(rules).to_csv(dest/'decision_rules.csv',index=False)
    pd.DataFrame(training).to_csv(dest/'neural_training_summary.csv',index=False)
    pd.DataFrame(calibration).to_csv(dest/'calibration_fit_summary.csv',index=False)
    pd.DataFrame(trajectories).to_csv(dest/'validation_trajectories.csv',index=False)
    invalid=[s['job_id'] for s in statuses if not s['valid']]
    result={'status':'COMPLETE_WITH_REPORTED_DIAGNOSTIC_FAILURES' if not missing and invalid else 'COMPLETE_AND_HASH_VERIFIED' if not missing else 'INCOMPLETE',
        'plan_sha256':h,'expected_neural_fits':540,'expected_logistic_fits':180,'expected_auxiliary_fits':1080,'new_expected_artifacts':1440,'reused_expected_artifacts':360,
        'completed_job_artifacts':len(statuses),'missing_jobs':missing,'reported_nonconvergence_or_invalid_diagnostics':invalid,
        'counts_are_completed_artifacts_not_independent_replications':True,
        'inferential_analysis':'Prespecified paired group bootstrap/McNemar analysis follows independent result verification; no inferential claim from these aggregates alone.',
        'private_outputs':'Per-example scores, model parameters and identifiers stay private. Aggregate ZIP is author review material, not an automatic public release.'}
    write(dest/'completion.json',result)

    files=['job_status.csv','endpoint_metrics.csv','decision_rules.csv','neural_training_summary.csv','calibration_fit_summary.csv','validation_trajectories.csv','completion.json']
    with zipfile.ZipFile(dest/'Discover_R1_replication_aggregates.zip','w',zipfile.ZIP_DEFLATED) as z:
        for name in files:z.write(dest/name,name)
        z.write(out/'execution_environment.json','execution_environment.json')
        z.write(suite/'parent_environment.json','parent_environment.json')
    print(json.dumps(result,indent=2),flush=True)
    if missing:raise RuntimeError('Incomplete; rerun notebook using the same environment to resume.')
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--suite',required=True);p.add_argument('--out',required=True);p.add_argument('--parent-out',required=True);a=p.parse_args();summarize(a.suite,a.out,a.parent_out)
