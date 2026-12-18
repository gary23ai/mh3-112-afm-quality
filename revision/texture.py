"""Slope asymmetry at multiple length scales, using the scan itself only."""
from extract import *
from scipy.ndimage import grey_dilation,gaussian_filter
from afmq.metrics import opening_residual
def asym(x):
 x=x.ravel()
 x=x/max(x.std(),1e-9)
 tail=np.clip(x,-6,6)
 a=np.maximum(tail,0);b=np.maximum(-tail,0)
 return [np.mean(tail*tail*tail),np.mean(np.abs(tail)),np.mean(a*a-b*b),np.mean((tail>.0)*1.)-.5,np.mean(tail**2*tail**2)]
def stats(z):
 z=z.astype('f4')
 out=[]
 for step in (1,2,4):
  mid=z[step:-step,step:-step]
  dx=mid-.5*(z[step:-step,2*step:]+z[step:-step,:-2*step])
  dy=mid-.5*(z[2*step:,step:-step]+z[:-2*step,step:-step])
  # Normalize before aggregation so comparisons are insensitive to height units.
  for x in (dx,dy,(dx+dy)*.5):
   out.extend(asym(x))
 return np.array(out)
def render(t,px,shape):
 a=line_level(t);y,x=np.mgrid[-9:10,-9:10]*px
 u=(x+y)/np.sqrt(2);v=(x-y)/np.sqrt(2)
 if shape=='ellipse':surface=-.5*(u*u/10+v*v/2.5)
 elif shape=='cone':surface=-.5*(np.sqrt(u*u+v*v+2.5**2)-2.5)
 elif shape=='tilted':surface=-.5*(x*x/3+y*y/8)
 return grey_dilation(a,structure=surface)+(t-a)
def sample(name,stage):
 t,r,meta=readscan(name)
 px=meta['pixel_nm'];sig=noise_sigma(t,r)
 out=[]
 if stage=='original':
  for lev in [0,10,40,5,20]:
   a=t if lev==0 else dilate_tip(t,lev,px)
   for gain in [0.,.5,1.,1.5]:
    if lev in [10,40] and gain in [0.,1.]:continue
    if (lev in [0,10,40] and gain in [.5,1.5]) or (lev in [0,5,20] and gain in [0.,1.]):
     rng=np.random.default_rng(zlib.crc32((name+str(gain)).encode()))
     z=line_level(a+sig*gain*rng.standard_normal(t.shape))
     out.append(np.r_[stats(z),opening_residual(z,10.0,px)])
    else:out.append(np.full(46,np.nan))
 elif stage=='fresh':
  for idx,(shape,gain) in enumerate([('parabola',1.),('ellipse',1.),('cone',1.),('tilted',1.25),('parabola',1.5),('parabola',0.75)]):
   for j in [0,1]:
    a=t if not j else dilate_tip(t,5,px) if shape=='parabola' else render(t,px,shape)
    rng=np.random.default_rng(zlib.crc32(f'fresh{idx}label{j}{name}20261217'.encode()))
    z=line_level(a+sig*gain*rng.standard_normal(t.shape))
    out.append(np.r_[stats(z),opening_residual(z,10.,px)])
 return np.stack(out)
def worker(args):
 name,stage=args
 path=W/(name[:-4]+'-'+stage+'.npy')
 if not path.is_file():np.save(path,sample(name,stage))
 return name
if __name__=='__main__':
 from multiprocessing import Pool
 names=list(dict.fromkeys(q['file'] for q in rows()))
 t=time.time()
 with Pool(2) as pool:
  for stage in sys.argv[1:]:
   for i,name in enumerate(pool.imap(worker,[(n,stage) for n in names])):
    if i%5==4:print(stage,i,round(time.time()-t,1),flush=True)
