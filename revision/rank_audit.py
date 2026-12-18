"""Sensitivity of the fixed ranking benchmark to re-estimating Wiener exponent strictly outside the evaluated operator."""
from extract import *
from collections import Counter
from itertools import groupby
def csvdata(p):
 with open(p) as f:return list(csv.DictReader(f))
def test():
 result=SRC.parent
 family=json.loads((result/'scorer_reference.json').read_text())['families']
 real=csvdata(result/'real_metrics.csv')
 paired=csvdata(result/'v5/paired.csv')
 assert len(paired)==280 and len(real)==40
 syn=csvdata(result/'synthetic_metrics.csv')
 extra='--confirm' in sys.argv
 if extra:syn+=csvdata(W/'confirm.csv')
 clean={q['file']:q for q in real}
 files=sorted(clean)
 report={}
 for op in sorted(set(q['operator'] for q in real)):
  fit=[row for row in real if row['operator']!=op]
  bits=np.array([float(q['info2d_bits']) for q in fit])
  F=np.array([1/(1+10**(-float(q['tr_snr_db'])/10)) for q in fit])
  weight=8.0 if '--fixed' in sys.argv else np.log(bits).std()/np.log(F).std()
  eligible=[n for n in files if clean[n]['operator']==op]
  matched=0
  def revise(q):
   a,b=float(q['reward']),float(q['v5_common_reference'])
   return 0 if a<=0 else a*(b/a)**(weight/8)
  for name in eligible:
   rec={q['cand']:revise(q) for q in paired if q['file']==name}
   assert len(rec)==7
   matched+=int(rec.pop('clean')>max(rec.values()))
  refs={}
  for fam in family.values():
   for col,sign,floor in fam:
    arr=np.array([float(q[col]) for q in fit])
    center=np.median(arr);scale=max(1.4826*np.median(abs(arr-center)),floor)
    refs[col]=(center,scale)
  def score(q):
   F=1/(1+10**(-float(q['tr_snr_db'])/10))
   Q=1
   for fam in family.values():
    bad=max((float(q[col])-refs[col][0])*sign/refs[col][1] for col,sign,_ in fam)
    Q*=np.exp(-max(0,bad-2)/3)
   return float(q['info2d_bits'])*Q*F**weight
  counts=[]
  for i in ([6] if extra else range(1,6)):
   wins=0;fail=Counter()
   for name in eligible:
    rec={q['kind']:score(q) for q in syn if q['file']==name and int(q['level_idx']) in [0,i]}
    assert len(rec)==6
    a=rec.pop('clean')
    if a>max(rec.values()):wins+=1
    else:fail[max(rec,key=rec.get)]+=1
   counts.append(dict(wins=wins,failure=dict(fail)))
  report[op]=dict(w=weight,n=len(eligible),seven_way=matched,sweep=counts)
 print(report)
 print('total seven',sum(q['seven_way'] for q in report.values()),'six',np.sum([[v['wins'] for v in q['sweep']] for q in report.values()],axis=0))
 (W/(('fixed_' if '--fixed' in sys.argv else '')+('ranking_confirm.json' if extra else 'ranking.json'))).write_text(json.dumps(report,indent=2))
if __name__=='__main__':test()
