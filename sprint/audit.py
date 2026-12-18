"""Attribute each non-win to the strongest corrupted candidate, one vote per scan."""
import csv
import gzip
import json
from collections import Counter
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from revision.pairwise_ranker import scores, combine

D = ROOT/'revision/records'


def read(path):
    opener = gzip.open if path.suffix=='.gz' else open
    with opener(path,'rt',encoding='utf-8-sig',newline='') as f:
        return list(csv.DictReader(f))


def audit():
    families = json.loads((ROOT/'reference/scorer_reference.json').read_bytes())['families']
    clean = read(D/'real_metrics.csv.gz')
    candidates = [r for f in ['synthetic_metrics','confirm','extra','seven']
                  for r in read(D/(f+'.csv.gz'))]
    previous = {(r['file'],r['cand']):float(r['reward_v5'])
                for r in read(ROOT/'reference/v5/paired.csv')}
    checked = {(r['file'],int(r['level'])):r for r in read(D/'blend.csv')}
    summary = {level:Counter() for level in (7,6,8)}
    for operator in sorted(set(r['operator'] for r in clean)):
        model = json.loads((D/f'excluding-{operator}.json').read_bytes())
        training = [r for r in clean if r['operator']!=operator]
        refs = {}
        for family in families.values():
            for col,_,floor in family:
                values = np.array([float(q[col]) for q in training])
                center = np.median(values)
                refs[col] = center,max(1.4826*np.median(abs(values-center)),floor)
        def quality(r):
            q = 1.
            for family in families.values():
                bad = max((float(r[col])-refs[col][0])*sign/refs[col][1]
                          for col,sign,_ in family)
                q *= np.exp(-max(0,bad-2)/3)
            return float(r['info2d_bits'])*q*(1/(1+10**(-float(r['tr_snr_db'])/10)))**8
        for source in clean:
            if source['operator']!=operator:
                continue
            name = source['file']
            for level, count in summary.items():
                rows = [q for q in candidates if q['file']==name and int(q['level_idx']) in (0,level)]
                assert rows[0]['kind']=='clean' and len(rows)==(7 if level==7 else 6)
                a = np.array([quality(r) if level!=7 else previous[name,r['kind']] for r in rows])
                b = scores(model,rows)
                c = combine(a,b)
                wins = [s[0]>max(s[1:]) for s in [a,b,c]]
                assert wins==[bool(int(checked[name,level][k])) for k in ('original','ranker','blend')]
                assert all(sum(s==max(s))==1 for s in (a,b,c))
                count['scans'] += 1
                count['clean'] += int(wins[-1])
                count['error_to_correct'] += int(not wins[0] and wins[-1])
                count['correct_to_error'] += int(wins[0] and not wins[-1])
                if not wins[-1]:
                    count['winner_'+rows[c.argmax()]['kind']] += 1
                if a.argmax()==b.argmax():
                    count['agree'] += 1
                    count['agree_correct'] += int(wins[-1])
    return {level:dict(count) for level,count in summary.items()}


if __name__=='__main__':
    print(json.dumps(audit(),indent=2))


