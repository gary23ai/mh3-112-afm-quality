"""Changed noise draws and intermediate corruption amplitudes, locked paired ranker."""
from rank_audit import *
from afmq.degrade import degrade
from afmq.metrics import compute_all
def one(name):
 path=W/(name[:-4]+'-extra.json')
 if path.exists():return json.loads(path.read_text())
 t,r,m=readscan(name);out=[]
 draw=np.random.default_rng(zlib.crc32(('extra-112'+name).encode()))
 for kind,severity in [('noise',0.12),('tip',6.),('drift',.03),('ringing',.30),('stripes',.60)]:
  a,b=degrade(t,r,kind,severity,draw,m['pixel_nm'])
  z=compute_all(a,b,m['pixel_nm'])
  z.update(file=name,operator=m['operator'],kind=kind,level_idx=8,level=severity)
  out.append(z)
 path.write_text(json.dumps(out,default=lambda x: x.item()))
 return out
if __name__=='__main__':
 from multiprocessing import Pool
 t=time.time();a=[]
 names=list(dict.fromkeys(q['file'] for q in rows()))
 with Pool(3) as pool:
  for i,vals in enumerate(pool.imap(one,names)):
   a.extend(vals)
   if i%5==4:print(i+1,time.time()-t,flush=True)
 with open(W/'extra.csv','w',newline='') as f:
  dw=csv.DictWriter(f,fieldnames=list(a[0]));dw.writeheader();dw.writerows(a)
