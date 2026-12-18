"""A fixed ridge readout for each frozen representation. Equal weight across operators."""
from extract import *
from scipy.stats import rankdata
def auc(labels,pred):
 pos=labels.sum()
 return float((rankdata(pred)[labels].sum() -pos*(pos+1)/2)/(pos*(len(pred)-pos)))
def ridge(x,y,tr,te,reg=.1):
 def featurize(x):
  c=x[tr].mean(0);s=np.maximum(1e-7,x[tr].std(0))
  return np.clip((x-c)/s,-5,5)/np.sqrt(x.shape[1])
 X=np.hstack([featurize(m) for m in x])/np.sqrt(len(x))
 t=X[tr];score=y[tr].astype(float)-y[tr].mean()
 return X[te]@t.T@np.linalg.solve(t@t.T+np.eye(len(t))*reg,score)
def evaluate(data,features,controls,infer=None):
 ops=np.array([q['op'] for q in data])
 radius=np.array([int(q['radius']) for q in data])
 noise=np.array([float(q['noise']) for q in data])
 name=np.array([q['file'] for q in data])
 y=radius>0; out={}
 for op in sorted(set(ops)):
  tr=(ops!=op)&np.isin(radius,[0,10,40])&np.isin(noise,[.5,1.5])
  te=(ops==op)&np.isin(radius,[0,5,20])&np.isin(noise,[0,1])
  assert not set(name[tr]).intersection(name[te])
  for key,x in features.items():
   if key not in out:out[key]=np.full(len(data),np.nan)
   out[key][te]=(infer or ridge)(x,y,tr,te)
 out.update(controls)
 stats={}
 for key,pred in out.items():
  table={}
  for rad,s in [(5,1),(20,1),(5,0),(20,0)]:
   a=[]
   for op in sorted(set(ops)):
    test=(ops==op)&np.isin(radius,[0,rad])&(noise==s)
    assert np.isfinite(pred[test]).all()
    a.append(auc(y[test],pred[test]))
   table[f'{rad}nm_gain{s}']=dict(ops=a,mean=float(np.mean(a)))
  print(key,[round(k['mean'],4) for k in table.values()],table['5nm_gain1']['ops'])
  stats[key]=table
 return stats
def baseline(data):
 p=B/'extension/evidence/noise/oof.csv'
 with p.open() as f:
  tab={(q['file'],int(q['radius']),float(q['noise'])):q for q in csv.DictReader(f)}
 keys=[(q['file'],int(q['radius']),float(q['noise'])) for q in data]
 return {key:np.array([float(tab[t][key]) if t in tab else np.nan for t in keys]) for key in ['opening','logistic','shared']}
def tabular(data):
 return np.asarray([[float(q[f]) for f in list(q)[4:]] for q in data])
def vit(data):
 return np.vstack([np.load(W/(name[:-4]+'-vit.npz'))['X'] for name in dict.fromkeys(q['file'] for q in data)]).astype(float)
if __name__=='__main__':
 data=rows()
 x=tabular(data)
 v=vit(data)
 out=evaluate(data,{'hand_ridge':[x],'dino_lastCLS':[v[:,1152:1536]],'dino_all':[v],'dino_early':[v[:,:1152]],'hand_plus_dino':[x,v]},baseline(data))
 (W/'vit.json').write_text(json.dumps(out,indent=2))
