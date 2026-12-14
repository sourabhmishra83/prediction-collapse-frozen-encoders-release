"""Verify v1.3 analysis coverage, aggregate metrics and binary-margin archive integrity.

Usage: Run python review/verify_v13.py [--assemble] from the repository root.
"""
from pathlib import Path
import argparse,csv,hashlib,io,json,math,re,tempfile,zipfile
R=Path(__file__).resolve().parents[1]
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(4*1024**2),b''):h.update(b)
 return h.hexdigest()
def rows(p):
 with p.open(encoding='utf-8',newline='') as f:return list(csv.DictReader(f))
def flag(s):return str(s).lower()=='true'
def verify(assemble=False):
 for n,h in json.loads((R/'release_manifest.json').read_text()).items():assert sha(R/n)==h,n
 base=R/'results/saved_margin_analyses';f=rows(base/'calibration_selection/calibration_fit_parameters.csv');e=rows(base/'calibration_selection/calibration_evaluations.csv');c=rows(base/'calibration_selection/saved_state_selection_control.csv');u=rows(base/'full_grid_uncertainty/full_grid_paired_uncertainty.csv')
 assert len(f)==1260 and len(e)==12960 and len(c)==540 and len(u)==2700
 assert len({(x['job_id'],x['kind']) for x in f})==1260
 assert sum(x['kind']=='intercept_only' for x in f)==720 and sum(x['kind']=='temperature_wide' for x in f)==540
 for x in f:
  if x['kind']=='intercept_only':assert float(x['slope'])==1 and float(x['absolute_gradient'])<=1e-10
  else:assert .05<=float(x['temperature'])<=1000 and float(x['source_validation_nll'])<=float(x['original_source_validation_nll'])+1e-9
 for x in e+c:
  pre='test_' if 'test_confusion_matrix' in x else '';tn,fp,fn,tp=[v for row in json.loads(x[pre+'confusion_matrix']) for v in row];div=lambda a,b:a/b if b else 0
  value=.5*(div(2*tn,2*tn+fp+fn)+div(2*tp,2*tp+fp+fn));assert abs(value-float(x[pre+'macro_f1']))<1e-12
  frac=(tp+fp)/(tn+fp+fn+tp);assert flag(x[pre+'collapsed'])==(frac<=.02 or frac>=.98)
 families={x['contrast'] for x in u};assert len(families)==5
 for fam in families:
  q=[x for x in u if x['contrast']==fam];assert len(q)==540;order=sorted(q,key=lambda x:float(x['mcnemar_p']));running=0
  for i,x in enumerate(order):
   running=max(running,(540-i)*float(x['mcnemar_p']));assert abs(min(1,running)-float(x['mcnemar_p_holm']))<1e-12
 for x in u:
  assert int(x['bootstrap_valid'])==2000 and int(x['bootstrap_single_class_discarded'])==0
  for m in ['macro_f1','auroc','brier']:assert float(x[m+'_low'])<=float(x[m+'_high'])
 d=R/'data/binary_indices_margins';meta=json.loads((d/'package.json').read_text());assert sha(d/'source_row_ids.csv')==meta['source_row_id_map_sha256']
 ids=rows(d/'source_row_ids.csv');assert len(ids)==41489 and set(ids[0])=={'source','row_index','record_id'}
 if assemble:
  out=R/'review_outputs';out.mkdir(exist_ok=True);target=out/meta['archive_name'];assert not target.exists(),'Output already exists; verify it separately or choose a clean review_outputs folder.'
  f=target.open('wb')
 else:f=tempfile.TemporaryFile()
 try:
  combined=hashlib.sha256();size=0
  for part in meta['parts']:
   p=d/part['name'];assert p.stat().st_size==part['bytes'] and sha(p)==part['sha256']
   with p.open('rb') as src:
    for b in iter(lambda:src.read(4*1024**2),b''):f.write(b);combined.update(b);size+=len(b)
  assert size==meta['bytes'] and combined.hexdigest()==meta['sha256'];f.flush()
  if assemble:f.close();f=target.open('rb')
  f.seek(0)
  with zipfile.ZipFile(f) as z:
   names=z.namelist();assert len(names)==len(set(names)) and not any('monant' in n.lower() or '..' in Path(n).parts for n in names)
   manifest=json.loads(z.read('manifest.json'));assert len(manifest)==2934 and sum(n.startswith('scores/') for n in manifest)==2880
   for n,m in manifest.items():
    b=z.read(n);assert hashlib.sha256(b).hexdigest()==m['sha256'];reader=csv.reader(io.StringIO(b.decode('utf-8')));header=next(reader);assert header==m['columns']
    assert not any(x in header for x in ['label','text','title','content','text_group'])
    assert all(x in ['row_index','group_hash','split'] or x.endswith('_margin') for x in header)
 finally:f.close()
 print('PASS: v1.3 coverage, 13,500 confusion-matrix metric records, all release hashes and 2,934 binary payloads; no fitting or source-data access.')
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--assemble',action='store_true');verify(p.parse_args().assemble)
