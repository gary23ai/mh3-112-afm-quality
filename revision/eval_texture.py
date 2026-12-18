from eval_vit import *
def dataset(stage):
 return np.vstack([np.load(W/(f[:-4]+'-'+stage+'.npy')) for f in dict.fromkeys(q['file'] for q in rows())])
def fresh(X,Y,columns=(0,1,2,3,4)):
 data=rows();ops=np.array([q['op'] for q in data])
 names=list(dict.fromkeys(q['file'] for q in data));optest=np.array([f.split('_')[0] for f in names]).repeat(12)
 tr0=np.array([int(q['radius']) in [0,10,40] and float(q['noise']) in [.5,1.5] for q in data])
 y0=np.array([int(q['radius'])!=0 for q in data])
 A=np.vstack([X,Y]);y=np.r_[y0,np.tile(np.array([False,True]),len(Y)//2)]
 scores={}
 cols=[i for i in range(45) if i%5 in columns]
 for key,features in dict(opening=None,texture=[A[:,cols]],fused=[A[:,cols],A[:,[-1]]]).items():
  overall=[]
  for op in sorted(set(ops)):
   tr=np.r_[(ops!=op)&tr0,np.zeros(len(Y),bool)]
   te=np.r_[np.zeros(len(X),bool),optest==op]
   assert set(np.array([q['file'] for q in data])[tr[:len(X)]]).isdisjoint(np.repeat(names,12)[optest==op])
   p=-A[te,-1] if features is None else ridge(features,y,tr,te)
   vals=p.reshape(-1,6,2); labels=y[te].reshape(vals.shape)
   overall.append([auc(labels[:,j].ravel(),vals[:,j].ravel()) for j in range(6)])
  scores[key]=dict(ops=overall,mean=np.mean(overall,axis=0).tolist())
  print(key,np.round(scores[key]['mean'],4))
 return scores
if __name__=='__main__':
 data=rows()
 T=dataset('original')
 idx=np.isfinite(T[:,-1])
 assert np.allclose(T[idx,-1],tabular(data)[idx,0],rtol=1.e-6,atol=1.e-10),np.max(np.abs(T[idx,-1]-tabular(data)[idx,0]))
 feat=T[:,:-1]
 out=evaluate(data,{'texture':[feat],'fused':[feat,T[:,[-1]]],'hand_plus_texture':[feat,tabular(data)],'texture_plus_dino':[feat,vit(data)]},baseline(data))
 (W/'texture.json').write_text(json.dumps(out,indent=2))
 if '--fresh' in sys.argv:
  scores=fresh(T,dataset('fresh'))
  (W/'fresh.json').write_text(json.dumps(scores,indent=2))
