"""Fresh tests after freezing mean-of-aligned-passes followed by morphology; no learning."""
from relative import *
from eval_vit import auc
from texture import render
tests=[
 ('orig5no',5,0,0,'orig'), ('orig20no',20,0,0,'orig'), ('orig20noise',20,1,0,'orig'),
 ('ellipse',5,1,0,'shape'), ('cone',5,1,0,'shape'),
 ('blindA',5,1,0,'blind'),('blindB',5,1,0,'blind'),('blindC',5,1,0,'blind'),
 ('common',5,1,.6,'blind'),('blind20',20,1,0,'blind'),('tilt',5,1.25,0,'tilted')]
def trial(file):
 dest=W/(file[:-4]+'-validation.npy')
 if dest.exists():return np.load(dest)
 t,r,m=readscan(file);px=m['pixel_nm'];sig=noise_sigma(t,r)
 transformed={0:(t,r)}
 for radius in (5,20):transformed[radius]=(dilate_tip(t,radius,px),dilate_tip(r,radius,px))
 rec=[]
 for name,rad,gain,rho,style in tests:
  for y in (0,1):
   if y and style in ('shape','tilted'):
    a,b=[render(z,px,'tilted' if style=='tilted' else name) for z in (t,r)]
   else:a,b=transformed[y*rad]
   if style=='orig':seed=zlib.crc32((file+str(float(gain))).encode())
   elif style=='shape':seed=zlib.crc32(file.encode())+11217
   else:seed=zlib.crc32((file+'registered-control-7-'+name+'-'+str(y)).encode())
   gen=np.random.default_rng(seed)
   nt,nr=gen.standard_normal(t.shape),gen.standard_normal(t.shape)
   x=a+sig*gain*nt;z=b+sig*gain*(rho*nt+np.sqrt(1-rho**2)*nr)
   dx=tr_consistency(x,z)[1]
   u,v=line_level(x),line_level(z)
   avg=.5*(u[:,8:-8]+v[:,8+dx:v.shape[1]-8+dx])
   rec.append([-moving(gaussian_filter(im,.7),px) for im in [u,avg,.5*(u[:,8:-8]+v[:,8:-8])]])
 np.save(dest,np.array(rec))
 return np.array(rec)
def run():
 names=list(dict.fromkeys(q['file'] for q in rows()))
 ops=np.array([s.split('_')[0] for s in names])
 t=time.time()
 from multiprocessing import Pool
 with Pool(2) as pool:
  records=[]
  for i,block in enumerate(pool.imap(trial,names)):
   records.append(block)
   if i%5==4:print(i+1,'scans',round(time.time()-t,1),flush=True)
 scores=np.array(records).reshape(len(names),len(tests),2,3)
 out={}
 for j,(key,*_) in enumerate(tests):
  out[key]={}
  for n,label in enumerate(['opening','paired','unregistered']):
   val=[]
   for op in sorted(set(ops)):
    a=scores[ops==op,j,:,n].ravel()
    val.append(auc(np.tile([False,True],len(a)//2),a))
   out[key][label]={'mean':np.mean(val),'ops':val}
  print(key,{k:round(v['mean'],4) for k,v in out[key].items()})
 (W/'validation.json').write_text(json.dumps(out,indent=2))
if __name__=='__main__':run()
