"""Regenerate all 240 degraded test candidates and check the paired ranker."""
from rank_audit import *
import os
os.environ["MPLCONFIGDIR"]=str(W/"mpl")
import v2_cheat as v2
def one(args):
 name,slider,ref=args
 path=W/(name[:-4]+'-seven.json')
 if path.exists():return json.loads(path.read_text())
 t,r,m=readscan(name)
 v2.rewards=lambda t,r,s:{'pair':(t,r)}
 _,_,items=v2.per_scan((dict(trace=t,retrace=r,meta=m),None,slider))
 out=[]
 for row in items:
  if row['cand']=='clean':continue
  a,b=row['pair']
  score=v2.compute_all(a,b,2.0)
  assert np.isclose(score['tr_consistency'],ref[row['cand']],atol=1e-7,rtol=1e-7)
  score.update(file=name,operator=m['operator'],kind=row['cand'],level_idx=7)
  out.append(score)
 assert len(out)==6
 path.write_text(json.dumps(out,default=lambda x:x.item()))
 return out
if __name__=='__main__':
 from multiprocessing import Pool
 t=time.time();a=[]
 ref=csvdata(SRC.parent/'v5/paired.csv')
 names=list(dict.fromkeys(q['file'] for q in ref))
 args=[(name,i%2==0,{q['cand']:float(q['baseline']) for q in ref if q['file']==name}) for i,name in enumerate(names)]
 with Pool(2) as pool:
  for i,vals in enumerate(pool.imap(one,args)):
   a.extend(vals)
   if i%4==3:print(i+1,time.time()-t,flush=True)
 with open(W/'seven.csv','w',newline='') as f:
  dw=csv.DictWriter(f,fieldnames=list(a[0]));dw.writeheader();dw.writerows(a)
