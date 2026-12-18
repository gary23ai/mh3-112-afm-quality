"""Paired pass control with separable parabolic morphology."""
from extract import *
from afmq.metrics import paraboloid,tr_consistency
from scipy.ndimage import gaussian_filter,grey_dilation,grey_erosion
def moving(z,px,rad=10.):
 a=z.std()
 r=min(30,max(1,int(np.ceil(np.sqrt(2*rad*6*a)/px))))
 x=np.arange(-r,r+1)*px
 h=-x*x/(2*rad)
 e=grey_erosion(grey_erosion(z,structure=h[None,:]),structure=h[:,None])
 o=grey_dilation(grey_dilation(e,structure=h[None,:]),structure=h[:,None])
 return np.sqrt(np.mean((z-o)**2))/a
def trial(name,stage):
 key=W/(name[:-4]+'-morph-'+stage+'.npy')
 if key.exists():return np.load(key)
 t,r,m=readscan(name)
 px=m['pixel_nm'];sig=noise_sigma(t,r);res=[]
 for gain in [1.0] if stage=='matched' else [1.,.75,1.5]:
  for rad in [0,5]:
   a=t if not rad else dilate_tip(t,rad,px)
   b=r if not rad else dilate_tip(r,rad,px)
   idx={1.:0,1.5:4,.75:5}[gain]
   token=name+str(gain) if stage=='matched' else f'fresh{idx}label{int(rad!=0)}{name}20261217'
   rng=np.random.default_rng(zlib.crc32(token.encode()))
   u=line_level(a+sig*gain*rng.standard_normal(t.shape));v=line_level(b+sig*gain*rng.standard_normal(r.shape))
   dx=tr_consistency(u,v)[1]
   avg=.5*(u[:,8:-8]+v[:,8+dx:v.shape[1]-8+dx])
   row=[]
   for z in [u,v,avg]:
    t0=gaussian_filter(z,.7)
    row.extend([moving(t0,px),moving(-t0,px)])
   res.append(row)
 np.save(key,np.array(res))
 return res
def test(stage):
 from eval_vit import auc
 names=list(dict.fromkeys(q['file'] for q in rows()))
 ops=np.array([s.split('_')[0] for s in names])
 values=[]
 for i,name in enumerate(names):
  values.append(trial(name,stage))
  if i%10==9:print(stage,i+1,time.time()-t0,flush=True)
 obj={}
 for j in range(len(values[0])//2):
  a=np.array(values)[:,2*j:2*j+2,:]
  if stage=='matched':
   ref=[float(q['open_resid']) for q in rows() if q['radius'] in ('0','5') and float(q['noise'])==1.]
   assert np.allclose(a[:,:,0].reshape(-1),ref)
  op=a[:,:,0::2];cl=a[:,:,1::2]
  y=np.tile(np.array([[False,True]]),(40,1))
  scores=dict(single=-op[:,:,0],both=-op[:,:,:2].mean(2),average=-op[:,:,2],relative=-np.log(op[:,:,0]/cl[:,:,0]),paired_relative=-np.log(op[:,:,:2]/cl[:,:,:2]).mean(2),average_relative=-np.log(op[:,:,2]/cl[:,:,2]))
  obj[str(j)]={}
  for key,score in scores.items():
   vals=[auc(y[ops==o].ravel(),score[ops==o].ravel()) for o in sorted(set(ops))]
   obj[str(j)][key]=dict(ops=vals,mean=np.mean(vals))
   print(j,key,round(np.mean(vals),4),vals,flush=True)
 (W/('morph-'+stage+'.json')).write_text(json.dumps(obj,indent=2))
if __name__=='__main__':
 t0=time.time()
 for stage in sys.argv[1:]:test(stage)
