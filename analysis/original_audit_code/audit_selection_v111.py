"""Check checkpoint selection against stored training histories.

Usage: Run python analysis/original_audit_code/audit_selection_v111.py from the project root with the input paths defined in the script.
"""
from pathlib import Path
import json,pandas as pd,hashlib,numpy as np
R=Path.cwd();O=R/'deliverables/paper_v1_11';a=json.loads((R/'experiments/score_audit_private/review_v111/architecture_result_snapshots.json').read_text(encoding='utf-8'));plan=json.loads((R/'full_study/completed_audit/run_plan.json').read_text(encoding='utf-8'));jobs={j['job_id']:j for j in plan['jobs'] if j['family']=='architecture'};q=pd.read_csv(O/'architecture_endpoint_directions.csv').set_index('job_id');rows=[]
for x in a:
 j=x['job'];assert j==jobs[j['job_id']];assert len(jobs)==len(a)==324
 for ep in ['initial','selected','final']:
  m=x['in_domain'][ep];share=m['pred_class1_fraction'];direction='class0' if share<=.02 else 'class1' if share>=.98 else 'none';assert direction==q.loc[j['job_id'],ep]
 rows.append({k:j[k] for k in ['job_id','source','split_seed','ratio','loss','model','seed']}|{'selected_update':x['selected_optimizer_update'],'initial_validation_fraction':x['initialization_validation']['pred_class1_fraction'],'selected_validation_fraction':x['selected_validation']['pred_class1_fraction'],'final_validation_fraction':x['final_validation']['pred_class1_fraction'],'selected_validation_macro_f1':x['selected_validation']['macro_f1'],'final_validation_macro_f1':x['final_validation']['macro_f1'],'trajectory_sha256':x['trajectory_sha256'],'drive_file_id':x['drive_file_id']})
f=pd.DataFrame(rows);f.to_csv(O/'architecture_selected_updates.csv',index=False);print(f.groupby(['ratio','loss']).selected_update.agg(['min','median','max']).to_string());print(f.query("ratio==.8 and loss=='unweighted_ce'").groupby(['model','selected_update']).size().to_string());u=q.query("ratio==.8 and loss=='unweighted_ce' and selected=='class0'").index;print(f[f.job_id.isin(u)][['model','selected_update','selected_validation_fraction','final_validation_fraction']].to_string(index=False))
audit=json.loads((O/'evidence_audit.json').read_text());audit['selected_update_all_architecture_jobs']=324;audit['downloaded_snapshot_sha256']=hashlib.sha256((R/'experiments/score_audit_private/review_v111/architecture_result_snapshots.json').read_bytes()).hexdigest();audit['scope']='All 324 aggregate Drive job records match frozen run plan and saved initial/selected/final in-domain directions. Selected-update summaries cover full architecture grid. Original per-example trajectories not re-downloaded.';(O/'evidence_audit.json').write_text(json.dumps(audit,indent=2),encoding='utf-8')
