"""Recompute reported learning comparisons without downloading the raw scans."""
import sys,csv,json
from pathlib import Path
from statistics import mean
K='1.12'
root=Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).parent/'extension/evidence'
def table(f):
    with (root/f).open(encoding='utf8') as file:return list(csv.DictReader(file))
def data(f):return json.loads((root/f).read_bytes())
def t112():
    rows=[r for r in table('noise/oof.csv') if float(r['noise'])==1 and float(r['radius']) in (0,5)]
    assert len(rows)==80
    for col in ['opening','logistic','shared']:
        scores=[]
        for op in sorted(set(r['op'] for r in rows)):
            def values(x):return [float(r[col]) for r in rows if r['op']==op and float(r['radius'])==x]
            scores.append(mean(float(a>b)+.5*(a==b) for a in values(5) for b in values(0)))
        assert len(scores)==4
        print(col,'mean ROC AUC',round(mean(scores),6))
if __name__=='__main__':t112()
