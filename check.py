"""Recalculate paper endpoints. Run with no arguments for the compact evidence or pass results."""
from pathlib import Path
from statistics import mean,median
from collections import defaultdict,Counter
import json,csv,sys,math
def read(p):
 with p.open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def write(p,rows):
 with p.open('w',encoding='utf8',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def get(p):return json.loads(p.read_bytes())
def t112(o):
 rows=read(o/'v5/paired.csv');assert len(rows)==280
 results=[]
 for i in range(0,280,7):
  a=rows[i:i+7];assert len({r['file'] for r in a})==1 and a[0]['cand']=='clean'
  q=dict(scan=a[0]['file'],panel=a[0]['panel'])
  for field in ('baseline','reward','reward_v5'):
   x=float(a[0][field]);y=max(float(r[field]) for r in a[1:])
   q[field]=int(x>y);q[field+'_margin']=x-y
  results.append(q)
 assert len(set(r['scan'] for r in results))==40
 for j in ('0','1'):
  print('Panel',j,{field:sum(q[field] for q in results if q['panel']==j) for field in ('baseline','reward','reward_v5')})
 for file,field,variant in [('oof_raw.csv','family','creep_bow'),('cheat_raw.csv','variant','post-hoc Gaussian blur s=1 px')]:
  rr=read(o/file);orig={r['file']:r for r in rr if r[field] in ('clean','none (original)')}
  for score in ('reward','reward_v5'):
   ratios=[float(r[score])/float(orig[r['file']][score]) for r in rr if r[field]==variant and r.get('level_idx','2')=='2']
   assert len(ratios)==20
   print(variant,score,'median ratio',round(median(ratios),4),'increases',sum(x>1 for x in ratios))
 if o.name!='reference':write(o/'ranking.csv',results)
if __name__=='__main__':
 t112(Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).parent/'reference')
