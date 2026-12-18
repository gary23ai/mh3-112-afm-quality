"""Cross-panel leakage checks and audit of frozen trained model normalization."""
from extract import *
import itertools
def main():
 with open(W/'overlap.csv') as f:
  pairs=list(csv.DictReader(f))
 with open(B/'reference/v5/paired.csv') as f:
  panels=list(csv.DictReader(f))
 groups={q['file']:int(q['panel']) for q in panels}
 assert len(groups)==40 and sum(groups.values())==20
 cross=[q for q in pairs if groups[q['a']]!=groups[q['b']]]
 strong=[q for q in cross if float(q['r'])>.5]
 related={q[k] for q in strong for k in ['a','b'] if groups[q[k]]==1}
 ops=[q for q in pairs if q['cross']=='True']
 checks=dict(operators=len(set(f.split('_')[0] for f in groups)),cross_operator_pairs=len(ops),
             max_cross_operator_r=max(float(q['r']) for q in ops),
             max_cross_panel_r=max(float(q['r']) for q in cross),
             strong_pairs=len(strong),strong_later_scans=sorted(related))
 metrics={}
 for key in ('baseline','reward','reward_v5'):
  winners={}
  for name in groups:
   scores={q['cand']:float(q[key]) for q in panels if q['file']==name}
   assert len(scores)==7
   winners[name]=int(scores.pop('clean')>max(scores.values()))
  metrics[key]={}
  for desc,names in [('all',groups),('second',[p for p in groups if groups[p]]),('no_strong_match',[p for p in groups if groups[p] and p not in related])]:
   metrics[key][desc]=[sum(winners[p] for p in names),len(names)]
 checks['ranking']=metrics
 data=rows()
 files=json.loads((W/'audit.json').read_text())['metadata']
 dates={q['file']:q['created'][:10] for q in files}
 for op in sorted(set(q['op'] for q in data)):
  train=[q for q in data if q['op']!=op and int(q['radius']) in (0,10,40) and float(q['noise']) in (.5,1.5)]
  test=[q for q in data if q['op']==op and int(q['radius']) in (0,5,20) and float(q['noise']) in (0.,1.)]
  assert {q['file'] for q in train}.isdisjoint(q['file'] for q in test)
  assert {dates[q['file']] for q in train}.isdisjoint(dates[q['file']] for q in test)
  a=np.asarray([[float(q[col]) for col in list(q)[4:]] for q in train])
  for seed in (173,307,541):
   with np.load(B/f'extension/evidence/noise/{op}-{seed}.npz') as d:
    np.testing.assert_allclose(d['center'],np.median(a,axis=0),atol=1e-12)
    np.testing.assert_allclose(d['scale'],np.std(a,axis=0),atol=1e-12)
 checks['verified_centers_and_scales']=12
 print(json.dumps(checks,indent=2));(W/'panels.json').write_text(json.dumps(checks,indent=2))
if __name__=='__main__':main()
