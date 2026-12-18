"""Post-hoc equal-weight fusion on a candidate set, using within-set standardization."""
from rank_audit import *
from pairwise_ranker import scores, combine

def main():
    root=SRC.parent
    family=json.loads((root/'scorer_reference.json').read_text())['families']
    paired={(q['file'],q['cand']):float(q['reward_v5']) for q in csvdata(root/'v5/paired.csv')}
    real=csvdata(root/'real_metrics.csv')
    syn=csvdata(root/'synthetic_metrics.csv')+csvdata(W/'confirm.csv')+csvdata(W/'seven.csv')+csvdata(W/'extra.csv')
    output=[]
    for op in sorted(set(q['operator'] for q in real)):
        model=json.loads((W/('excluding-'+op+'.json')).read_text())
        fit=[r for r in real if r['operator']!=op]
        refs={}
        for fam in family.values():
            for col,sign,floor in fam:
                arr=np.array([float(q[col]) for q in fit])
                center=np.median(arr)
                refs[col]=(center,max(1.4826*np.median(abs(arr-center)),floor))
        def reward(q):
            F=1/(1+10**(-float(q['tr_snr_db'])/10))
            Q=1.
            for fam in family.values():
                bad=max((float(q[col])-refs[col][0])*sign/refs[col][1] for col,sign,_ in fam)
                Q*=np.exp(-max(0,bad-2)/3)
            return float(q['info2d_bits'])*Q*F**8
        for name in sorted(q['file'] for q in real if q['operator']==op):
            for level in [1,3,5,6,7,8]:
                rows=[q for q in syn if q['file']==name and int(q['level_idx']) in (0,level)]
                assert rows[0]['kind']=='clean' and len(rows)==(7 if level==7 else 6)
                a=np.array([reward(q) if level!=7 else paired[(name,q['kind'])] for q in rows])
                b=scores(model,rows)
                c=combine(a,b)
                wins=[int(s[0]>s[1:].max()) for s in [a,b,c]]
                output.append(dict(file=name,operator=op,level=level,original=wins[0],ranker=wins[1],blend=wins[2]))
    for level in [1,3,5,6,7,8]:
        print(level,[sum(q[k] for q in output if q['level']==level) for k in ['original','ranker','blend']])
    with open(W/'blend.csv','w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(output[0]));writer.writeheader();writer.writerows(output)
if __name__=='__main__':main()
