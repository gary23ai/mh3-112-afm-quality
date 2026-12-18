"""Paired learner for ranking only. This exploratory experiment uses a six-way benchmark."""
from rank_audit import *
import pairwise_ranker as deployed
from scipy.optimize import minimize
from scipy.special import expit
def main():
 syn=csvdata(SRC.parent/'synthetic_metrics.csv')
 extra='--confirm' in sys.argv
 seven='--seven' in sys.argv
 if seven:syn+=csvdata(W/'seven.csv')
 if extra:syn+=csvdata(W/'confirm.csv')
 cols='sq_nm tr_consistency tr_snr_db info2d_bits info2d_bits_fine psd_slope hf_ratio line_corr rx1 ry1 stripe_ratio streak_frac z_bow shear_px_per_line shear_var tr_lag_px tr_osc osc_trace spec_peak diff_spec_peak open_resid curv_asym r_peak_nm stripe_ratio_cm streak_frac_cm creep_idx contact_frac'.split()
 X=np.array([[float(q[k]) for k in cols] for q in syn])
 assert np.isfinite(X).all()
 operators=np.array([q['operator'] for q in syn])
 name=np.array([q['file'] for q in syn])
 lev=np.array([int(q['level_idx']) for q in syn])
 clean={name[i]:i for i in np.flatnonzero(lev==0)}
 stats={}
 for op in sorted(set(operators)):
  tr=(operators!=op)&np.isin(lev,[2,4])
  ids=np.array([clean[f] for f in name[tr]])
  assert not set(name[tr]).intersection(name[operators==op])
  std=np.std(X[ids],axis=0).clip(min=1e-8)
  z=(X-X[ids].mean(0))/std
  res={}
  for key,A in [('z',np.arcsinh(z)),('abs',np.column_stack([np.arcsinh(z),np.arcsinh(abs(z))]))]:
   d=A[ids]-A[tr];d/=np.linalg.norm(d,axis=1,keepdims=True).clip(min=1.e-8)
   def fun(w):
    h=d@w
    return float(np.logaddexp(0,-h).sum()+.5*w@w),w-d.T@expit(-h)
   w=minimize(fun,np.zeros(d.shape[1]),method='BFGS',jac=True).x
   score=A@w
   if key=='z':
    model=deployed.fit([syn[i] for i in ids],[syn[i] for i in np.flatnonzero(tr)])
    np.testing.assert_allclose(deployed.scores(model,syn),score,atol=1e-10,rtol=1e-10)
    (W/('excluding-'+op+'.json')).write_text(json.dumps(model,indent=2))
   vals=[]
   for i in ([7] if seven else [6] if extra else [1,3,5]):
    counts=Counter()
    for f in sorted(set(name[operators==op])):
     subset=np.flatnonzero((name==f)&(lev==i));assert len(subset)==(6 if seven else 5)
     best=subset[score[subset].argmax()]
     counts['wins' if score[clean[f]]>score[best] else syn[best]['kind']]+=1
    vals.append(dict(counts))
   res[key]=vals
  stats[op]=res
 for key in ['z','abs']:print(key,np.sum([[v.get('wins',0) for v in q[key]] for q in stats.values()],axis=0))
 (W/('mild_seven.json' if seven else 'mild_confirm.json' if extra else 'mild.json')).write_text(json.dumps(stats,indent=2))
if __name__=='__main__':main()
