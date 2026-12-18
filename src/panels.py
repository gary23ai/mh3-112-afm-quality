from pathlib import Path
import sys
import numpy as np
import v2_cheat as team
import pandas as pd
from v4_geometry import real_row,pmap
from afmq.score import QualityScorer
def extension():
 data=team.load_all(sys.argv[1],'results/cache')
 w=Path('results/v5');w.mkdir(exist_ok=True)
 original=team.rewards
 ref=w/'real_metrics.csv'
 pd.DataFrame(pmap(real_row,data,2)).to_csv(ref,index=False,float_format='%.6g')
 refs=[pd.read_csv(f) for f in (Path('results/real_metrics.csv'),ref)]
 q=[{op:QualityScorer().fit(frame[frame.operator!=op]) for op in frame.operator.unique()} for frame in refs]
 groups=[[],[]]
 for op in sorted({d['meta']['operator'] for d in data}):
  sub=[d for d in data if d['meta']['operator']==op]
  ids=set(np.linspace(0,len(sub)-1,5).round().astype(int))
  for i,d in enumerate(sub):groups[int(i not in ids)].append(d)
 assert len(groups[0])==len(groups[1])==20
 def both(t,r,op):
  # capture data in original per_scan order. Only score the final 7 after identical corruption draws.
  return {'pair':(t,r)}
 team.rewards=both
 rows=[]
 for panel,batch in enumerate(groups):
  for i,d in enumerate(batch):
   _,_,items=team.per_scan((d,None,i%2==0))
   op=d['meta']['operator']
   for row in items:
    t,r=row.pop('pair')
    v=original(t,r,q[0][op]);u=original(t,r,q[1][op])
    row.update(panel=panel,reward=v['reward'],reward_v5=u['reward_v5'],baseline=v['baseline'],v5_common_reference=v['reward_v5'])
    rows.append(row)
   print(panel,i,row['file'],flush=True)
   pd.DataFrame(rows).to_csv(w/'paired.csv',index=False)
if __name__=='__main__':extension()
