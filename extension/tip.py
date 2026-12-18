"""Leave one operator out. Detect simulated tip broadening versus other degradations."""
import sys,json
from pathlib import Path
import pandas as pd
import numpy as np
from sklearn.metrics import roc_auc_score,average_precision_score
from shared import evaluate
data=pd.read_csv(sys.argv[1]);dest=Path(sys.argv[2])
dest.mkdir(exist_ok=True,parents=True)
cols='open_resid r_peak_nm curv_asym line_corr tr_snr_db hf_ratio stripe_ratio shear_px_per_line tr_osc sq_nm'.split()
X=data[cols].to_numpy();assert np.isfinite(X).all()
y=(data.kind=='tip').to_numpy().astype(int)
arms=[]
for op in sorted(data.operator.unique()):
    tr=(data.operator!=op)&data.level_idx.isin([0,2,4])
    te=(data.operator==op)&data.level_idx.isin([0,1,3,5])
    assert not set(data.file[tr])&set(data.file[te])
    preds=evaluate(X,y,tr,te,dest/op)
    f=data.loc[te,['file','operator','level_idx','kind']].copy()
    f['label']=y[te];f['radius']=data.loc[te,'r_peak_nm']
    f['opening']=-data.loc[te,'open_resid']
    for key,p in preds.items():f[key]=p
    arms.append(f)
rows=pd.concat(arms,ignore_index=True);rows.to_csv(dest/'oof.csv',index=False)
def summary(r):
    def measures(g,k):
        return [roc_auc_score(g.label,g[k]),average_precision_score(g.label,g[k])]
    result={}
    for k in ['opening','radius','logistic','single','shared']:
        metrics=np.array([measures(g,k) for op,g in r.groupby('operator')])
        result[k]=dict(mean_auc=metrics[:,0].mean(),mean_ap=metrics[:,1].mean(),each=metrics.tolist())
    return result
results={'all':summary(rows),'n':len(rows),'columns':cols}
for level in [1,3,5]:
    results[str(level)]=summary(rows[rows.level_idx.isin([0,level])])
for name in ['all','1','3','5']:
    print(name,{k:(round(v['mean_auc'],4),round(v['mean_ap'],4)) for k,v in results[name].items()})
(dest/'metrics.json').write_text(json.dumps(results,indent=2))
