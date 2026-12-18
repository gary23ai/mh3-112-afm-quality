"""Changed noise draws and intermediate corruption amplitudes, locked paired ranker."""
from rank_audit import *
from afmq.degrade import degrade
from afmq.metrics import compute_all
def one(name):
 path=W/(name[:-4]+'-confirm.json')
 if path.exists():return json.loads(path.read_text())
 t,r,m=readscan(name);out=[]
 draw=np.random.default_rng(zlib.crc32(('confirm-112'+name).encode()))
 for kind,severity in [('noise',.15),('tip',7.5),('drift',.0375),('ringing',.375),('stripes',.75)]:
  a,b=degrade(t,r,kind,severity,draw,m['pixel_nm'])
  z=compute_all(a,b,m['pixel_nm'])
  z.update(file=name,operator=m['operator'],kind=kind,level_idx=6,level=severity)
  out.append(z)
 path.write_text(json.dumps(out,default=lambda x: x.item()))
 return out
if __name__=='__main__':
 from multiprocessing import Pool
 t=time.time();a=[]
 names=list(dict.fromkeys(q['file'] for q in rows()))
 with Pool(2) as pool:
  for i,vals in enumerate(pool.imap(one,names)):
   a.extend(vals)
   if i%5==4:print(i+1,time.time()-t,flush=True)
 with open(W/'confirm.csv','w',newline='') as f:
  dw=csv.DictWriter(f,fieldnames=list(a[0]));dw.writeheader();dw.writerows(a)
