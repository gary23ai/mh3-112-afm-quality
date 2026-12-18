"""After-dilation noise stress. Matched noise realizations for every pair of scans."""
import sys, json,zlib
from pathlib import Path
import pandas as pd
import numpy as np
from multiprocessing import Pool
from afmq.io import read_nhf
from afmq.degrade import blunt_tip,noise_sigma
from afmq.metrics import compute_all
from sklearn.metrics import roc_auc_score
from shared import evaluate
cols='open_resid r_peak_nm curv_asym line_corr tr_snr_db hf_ratio stripe_ratio shear_px_per_line tr_osc sq_nm'.split()
def task(f):
    d=read_nhf(f)
    t,r=d['trace'],d['retrace']
    px=d['meta']['pixel_nm']
    sig=noise_sigma(t,r)
    out=[]
    for lev in [0,10,40,5,20]:
        rng=np.random.default_rng(zlib.crc32(f.name.encode()))
        a,b=blunt_tip(t,r,lev,rng,px)
        for gain in [0.,.5,1.,1.5]:
            if lev in [10,40] and gain in [0.,1.]:continue
            rng=np.random.default_rng(zlib.crc32((f.name+str(gain)).encode()))
            fa=compute_all(a+sig*gain*rng.standard_normal(t.shape),b+sig*gain*rng.standard_normal(t.shape),px)
            out.append(dict(file=f.name,op=d['meta']['operator'],radius=lev,noise=gain,**{k:fa[k] for k in cols}))
    return out
def train(data,out):
    X=data[cols].to_numpy();y=(data.radius>0).astype(int).to_numpy()
    parts=[]
    for op in sorted(data.op.unique()):
        tr=(data.op!=op)&data.radius.isin([0,10,40])&data.noise.isin([.5,1.5])
        te=(data.op==op)&data.radius.isin([0,5,20])&data.noise.isin([0,1])
        z=data[te].copy()
        assert set(data.file[tr]).isdisjoint(z.file)
        pred=evaluate(X,y,tr,te,out/op)
        z['opening']=-z.open_resid;z['curvature']=z.r_peak_nm
        for k,p in pred.items():z[k]=p
        parts.append(z)
    df=pd.concat(parts,ignore_index=True);df.to_csv(out/'oof.csv',index=False)
    stats={}
    for gain in [0.,1.]:
        for rad in [5,20]:
            f=df[(df.noise==gain)&df.radius.isin([0,rad])]
            label=f'{gain}-{rad}';stats[label]={}
            for k in ['opening','curvature','logistic','single','shared']:
                auc=[roc_auc_score(g.radius>0,g[k]) for _,g in f.groupby('op')]
                win=f.pivot(index='file',columns='radius',values=k)
                stats[label][k]=dict(auc=auc,mean=np.mean(auc),wins=int((win[rad]>win[0]).sum()))
            print(label,{k:(round(v['mean'],4),v['wins']) for k,v in stats[label].items()},flush=True)
    (out/'metrics.json').write_text(json.dumps(stats,indent=2))
if __name__=='__main__':
    base,out=map(Path,sys.argv[1:3])
    out.mkdir(exist_ok=True,parents=True)
    f=out/'features.csv'
    if not f.exists():
        paths=sorted(base.glob('*.nhf'));assert len(paths)==40
        rows=[]
        with Pool(2) as p:
            for i,r in enumerate(p.imap(task,paths)):
                rows+=r;print('scan',i,flush=True)
        pd.DataFrame(rows).to_csv(f,index=False)
    train(pd.read_csv(f),out)
