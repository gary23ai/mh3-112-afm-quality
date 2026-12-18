"""Test the already fitted tip model on a different simulation kernel.
No additional fitting of the neural models on these test shapes."""
from pathlib import Path
from multiprocessing import Pool
import sys,zlib,json
from scipy.ndimage import grey_dilation
from scipy.special import expit
from sklearn.metrics import roc_auc_score
import numpy as np
import pandas as pd
from stress_tip import read_nhf,noise_sigma,compute_all,cols
from afmq.metrics import line_level

def render(z,px,shape):
    # Tilted elliptical paraboloid or rounded cone, both with nominal apex
    # length scale 5 nm. Shape is a sensitivity analysis, not tip metrology.
    a=line_level(z)
    y,x=np.mgrid[-9:10,-9:10]*px
    u=(x+y)/np.sqrt(2);v=(x-y)/np.sqrt(2)
    if shape=='ellipse':surface=-.5*(u*u/10+v*v/2.5)
    if shape=='cone':surface=-.5*(np.sqrt(u*u+v*v+2.5**2)-2.5)
    return grey_dilation(a,structure=surface)+(z-a)
def work(f):
    d=read_nhf(f);t,r=d['trace'],d['retrace'];px=d['meta']['pixel_nm']
    sig=noise_sigma(t,r)
    a=np.random.default_rng(zlib.crc32(f.name.encode())+11217)
    nt,nr=a.standard_normal(t.shape)*sig,a.standard_normal(t.shape)*sig
    rows=[]
    for shape in ['none','ellipse','cone']:
        u,v=(t,r) if shape=='none' else (render(t,px,shape),render(r,px,shape))
        m=compute_all(u+nt,v+nr,px)
        rows.append(dict(file=f.name,operator=d['meta']['operator'],shape=shape,**{k:m[k] for k in cols}))
    return rows
def net(x,p):
    with np.load(p) as z:
        xi=((x-z['center'])/z['scale']).clip(-4,4)
        h=(xi[:,None,:]*z['input_gain'])@z['weight']
        g=np.tanh(h*z['gain']+z['bias'])
        return expit((g*z['head']).sum(-1)+z['offset']).mean(1)
if __name__=='__main__':
    data,weights,out=map(Path,sys.argv[1:4]);out.mkdir(exist_ok=True,parents=True)
    with Pool(2) as po:
        rows=[]
        for i,r in enumerate(po.imap(work,sorted(data.glob('*.nhf')))):
            rows+=r
            if i%10==9:print(i+1,flush=True)
    frame=pd.DataFrame(rows);assert len(frame)==120
    parts=[]
    for op,g in frame.groupby('operator'):
        z=g.copy()
        z['p']=np.mean([net(g[cols].to_numpy(),weights/f'{op}-{seed}.npz') for seed in [173,307,541]],axis=0)
        parts.append(z)
    frame=pd.concat(parts)
    frame.to_csv(out/'heldout.csv',index=False)
    results={}
    for shape in ['ellipse','cone']:
        pairs=[]
        for op,g in frame[frame['shape'].isin([shape,'none'])].groupby('operator'):
            y=(g['shape']==shape).astype(int)
            pairs.append([roc_auc_score(y,-g.open_resid),roc_auc_score(y,g.p)])
        a=np.array(pairs)
        diff=a[:,1]-a[:,0]
        rng=np.random.default_rng(1704)
        ci=np.quantile(diff[rng.integers(0,4,(20000,4))].mean(1),[.025,.975])
        results[shape]=dict(order=['opening','shared'],aucs=pairs,mean=a.mean(0).tolist(),delta_ci=ci.tolist())
    print(results,flush=True)
    (out/'metrics.json').write_text(json.dumps(results,indent=2))
