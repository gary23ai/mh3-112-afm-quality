from extract import *
from scipy.ndimage import gaussian_filter
from scipy import fft
from collections import Counter
def test():
 meta=[];signals=[];hashes=[]
 names=list(dict.fromkeys(q['file'] for q in rows()))
 for name in names:
  t,r,m=readscan(name)
  meta.append(m)
  hashes.append(hashlib.sha256(t.tobytes()+r.tobytes()).hexdigest())
  x=line_level(t)
  z=(gaussian_filter(x,1.5)-gaussian_filter(x,10))[::2,::2]
  z=np.clip(z,-4*z.std(),4*z.std())
  signals.append((z-z.mean())/z.std())
 assert len(set(hashes))==len(names)==40
 a=np.stack(signals)
 # Translation search within ±20% of each axis, valid common overlap Pearson.
 n=a.shape[-1];lim=n//5; grid=np.arange(-lim,lim+1)
 y0=np.maximum(-grid,0)[:,None];y1=np.minimum(n-grid,n)[:,None]
 x0=y0.T;x1=y1.T
 def moments(x):
  p=np.pad(x.cumsum(1).cumsum(2),((0,0),(1,0),(1,0)))
  return p[:,y1,x1]-p[:,y1,x0]-p[:,y0,x1]+p[:,y0,x0]
 cnt=(x1-x0)*(y1-y0)
 m=moments(a);v=np.sqrt(np.maximum(0,moments(a*a)-m*m/cnt))
 spec=fft.rfft2(a,s=(n+lim,n+lim))
 results=[]
 for i in range(1,len(a)):
  ts=fft.irfft2(spec[i][None]*spec[:i].conj(),s=(n+lim,n+lim))[:,grid[:,None],grid]
  r=(ts-m[:i]*m[i,::-1,::-1]/cnt)/(v[:i]*v[i,::-1,::-1])
  for j in range(i):
   y,x=np.unravel_index(r[j].argmax(),r[j].shape)
   results.append(dict(a=names[i],b=names[j],r=float(r[j,y,x]),dy=int(2*grid[y]),dx=int(2*grid[x]),cross=meta[i]['operator']!=meta[j]['operator']))
 results.sort(key=lambda q:-q['r'])
 with open(W/'overlap.csv','w',newline='') as fp:
  wr=csv.DictWriter(fp,fieldnames=list(results[0]));wr.writeheader();wr.writerows(results)
 print('opdate',Counter((q['operator'],q['created'][:10]) for q in meta))
 for cross in (False,True):
  a=[q for q in results if q['cross']==cross]
  print(cross,len(a),sum(q['r']>.5 for q in a),a[:4])
 (W/'audit.json').write_text(json.dumps(dict(files=list(zip(names,hashes)),metadata=[dict(file=v['file'],created=v['created'][:10]) for v in meta]),indent=2))
if __name__=='__main__':
 W.mkdir(exist_ok=True)
 test()
