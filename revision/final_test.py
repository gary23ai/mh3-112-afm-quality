"""Summarize matched, fresh and alternate readouts at the level of the four operators."""
from eval_texture import *
import itertools
def stats():
 allscores={}
 def add(tag,before,after):
  v=np.array(before);z=np.array(after)
  delta=z-v
  sims=np.array(list(itertools.product([-1,1],repeat=4)))@delta/4
  p=np.mean(np.abs(sims)>=abs(delta.mean())-1.e-8)
  allscores[tag]={'reference':v.mean(),'new':z.mean(),'differences':delta.tolist(),'sign_flip_two_sided':p}
  print(tag,np.round([v.mean(),z.mean(),delta.mean(),p],4))
 tab=json.loads((W/'morph-matched.json').read_bytes())['0']
 add('matched',tab['single']['ops'],tab['average']['ops'])
 tab=json.loads((W/'morph-fresh.json').read_bytes())
 for i,label in enumerate(['fresh1','fresh0.75','fresh1.5']):add(label,tab[str(i)]['single']['ops'],tab[str(i)]['average']['ops'])
 tab=json.loads((W/'validation.json').read_bytes())
 for key in tab:add(key,tab[key]['opening']['ops'],tab[key]['paired']['ops'])
 combined=np.array([[tab['blind'+c][metric]['ops'] for c in 'ABC'] for metric in ['opening','paired']]).mean(axis=1)
 add('blind_average',*combined)
 (W/'paired_summary.json').write_text(json.dumps(allscores,indent=2))
def dino():
 data=rows()
 v=np.vstack([np.load(W/(name[:-4]+'-full.npz'))['X'] for name in dict.fromkeys(q['file'] for q in data)]).astype(float)
 base=tabular(data);x=vit(data)
 out=evaluate(data,{'wide_cls':[v[:,1152:1536]],'wide_all':[v],'wide_fused':[base,v],'two_crops_fused':[base,np.hstack([x,v])]}, {})
 (W/'vit_wide.json').write_text(json.dumps(out,indent=2))
if __name__=='__main__':
 if '--wide' in sys.argv:dino()
 else:stats()
