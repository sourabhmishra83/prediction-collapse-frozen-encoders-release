"""Check classifier-grid coverage and reconstruct confusion-matrix metrics from public aggregates.

Usage: Run python review/verify_major_revision.py from the project root with the input paths defined in the script.
"""
from pathlib import Path
import csv,json,hashlib,math
r=Path(__file__).resolve().parents[1];d=r/'results/major_revision_r1'
rows=list(csv.DictReader((d/'job_status.csv').open(encoding='utf-8')))
assert len(rows)==1800 and len({x['job_id'] for x in rows})==1800
assert all(x['valid']=='True' for x in rows)
n=0
for name in ['endpoint_metrics.csv','decision_rules.csv']:
 for x in csv.DictReader((d/name).open(encoding='utf-8')):
  cm=json.loads(x['confusion_matrix']);tn,fp=cm[0];fn,tp=cm[1]
  div=lambda a,b:a/b if b else 0
  f=.5*(div(2*tp,2*tp+fp+fn)+div(2*tn,2*tn+fp+fn))
  assert abs(f-float(x['macro_f1']))<1e-12
  n+=1
print('PASS: 1800 unique artifact records and',n,'confusion-matrix metric rows; no fitting.')
