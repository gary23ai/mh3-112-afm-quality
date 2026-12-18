from extract import *
from paired_control import paired_residual
from eval_vit import auc
def run():
 names=list(dict.fromkeys(q['file'] for q in rows()))
 ops=np.repeat([n.split('_')[0] for n in names],2)
 checks=[];scores=[]
 for name in names:
  t,r,m=readscan(name);px=m['pixel_nm'];sig=noise_sigma(t,r)
  ref=np.load(W/(name[:-4]+'-morph-matched.npy'))
  for j in range(2):
   rng=np.random.default_rng(zlib.crc32((name+'1.0').encode()))
   a,b=[(dilate_tip(z,5.,px) if j else z)+sig*rng.standard_normal(z.shape) for z in (t,r)]
   score,dx=paired_residual(a,b,px)
   checks.append(dict(file=name,tip_nm=5*j,paired_residual=score,lag=dx,prototype=ref[j,4]))
   scores.append(-score)
 with (W/'control_check.csv').open('w',newline='') as f:
  writer=csv.DictWriter(f,fieldnames=list(checks[0]));writer.writeheader();writer.writerows(checks)
 y=np.tile([False,True],40)
 v=np.array(scores)
 vals=[auc(y[ops==o],v[ops==o]) for o in sorted(set(ops))]
 print('Fixed implementation',vals,np.mean(vals),'lag differences',sum(abs(z['paired_residual']-z['prototype'])>1.e-9 for z in checks))
if __name__=='__main__':run()
