"""Offline scan-candidate callback. No hardware access and no control outputs."""
import csv
from functools import lru_cache
import gzip
import json
from pathlib import Path
import sys

import numpy as np
from scipy.ndimage import gaussian_filter

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/'src'),str(ROOT)]
from afmq.metrics import compute_all
from revision.paired_control import paired_residual
from revision.pairwise_ranker import combine, fit, scores

DATA = ROOT/'revision/records'


@lru_cache(maxsize=1)
def reference():
    def rows(name):
        with gzip.open(DATA/(name+'.csv.gz'),'rt') as fp:
            return list(csv.DictReader(fp))
    clean = rows('real_metrics')
    synthetic = rows('synthetic_metrics')
    original = {r['file']:r for r in synthetic if int(r['level_idx'])==0}
    perturbed = [r for r in synthetic if int(r['level_idx']) in (2,4)]
    model = fit([original[r['file']] for r in perturbed],perturbed)
    families = json.loads((ROOT/'reference/scorer_reference.json').read_bytes())['families']
    scales = {}
    for group in families.values():
        for key,_,floor in group:
            a = np.array([float(row[key]) for row in clean])
            m = np.median(a)
            scales[key] = m,max(1.4826*np.median(abs(a-m)),floor)
    return model,families,scales


def on_candidates(pairs, pixel_nm=2.0):
    """Score nominally co-oriented trace/retrace height pairs for the same field.

    Inputs are square arrays in nm with at least 128 pixels per edge. The optional
    relative selection is valid only within a group. No original label is needed.
    """
    if not np.isfinite(pixel_nm) or pixel_nm<=0:
        raise ValueError('Pixel size must be finite and positive.')
    model,families,scales = reference()
    shape = None
    out = []
    for trace,retrace in pairs:
        t,r = np.asarray(trace,dtype=float),np.asarray(retrace,dtype=float)
        if t.ndim!=2 or t.shape!=r.shape or t.shape[0]!=t.shape[1] or len(t)<128:
            raise ValueError('Expected matched square scans of at least 128 pixels per edge.')
        if shape is not None and shape!=t.shape:
            raise ValueError('Mixed candidate dimensions.')
        shape = t.shape
        if not np.isfinite(t).all() or not np.isfinite(r).all():
            raise ValueError('Missing or infinite height.')
        if min(t.std(),r.std())<1.e-12 or np.array_equal(t,r):
            raise ValueError('Flat or duplicated pass. Withhold the group.')
        residual,lag = paired_residual(t,r,pixel_nm)
        metrics = compute_all(t,r,pixel_nm)
        if metrics.get('identical_passes') or metrics.get('constant_image'):
            raise ValueError('Unusable pass pair.')
        utility = float(scores(model,[metrics])[0])
        factor = 1/(1+10**(-metrics['tr_snr_db']/10))
        penalty = 1.
        for family in families.values():
            bad = max((metrics[k]-scales[k][0])*sign/scales[k][1] for k,sign,_ in family)
            penalty *= np.exp(-max(0,bad-2)/3)
        quality = float(metrics['info2d_bits']*penalty*factor**8)
        out.append(dict(quality=quality,ranker=utility,paired_residual=residual,lag_px=lag))
    if not out:
        raise ValueError('No candidates.')
    result = dict(candidates=out,selected=None,warnings=[])
    if not np.isclose(pixel_nm,2.0) or shape!=(500,500):
        result['warnings'].append('outside reference sampling')
    if len(out)>1:
        a = np.array([v['quality'] for v in out])
        b = np.array([v['ranker'] for v in out])
        combined = combine(a,b)
        for row,value in zip(out,combined):
            row['combined'] = float(value)
        if np.count_nonzero(np.isclose(combined,combined.max()))==1:
            result['selected'] = int(combined.argmax())
        else:
            result['warnings'].append('tied combined score')
        if a.argmax()!=b.argmax():
            result['warnings'].append('component disagreement')
    return result


if __name__=='__main__':
    rng = np.random.default_rng(301)
    z = gaussian_filter(rng.normal(size=(500,500)),3)
    z /= z.std()
    def candidate(noise):
        t = z + noise*rng.normal(size=z.shape)
        r = np.roll(z,2,axis=1) + noise*rng.normal(size=z.shape)
        return t,r
    group = [candidate(.12),candidate(.04),candidate(.25)]
    result = on_candidates(group)
    assert len(result['candidates'])==3
    assert all(v['lag_px']==2 for v in result['candidates'])
    assert on_candidates([group[0],group[0]])['selected'] is None
    try:
        on_candidates([(z,z)])
    except ValueError:
        pass
    else:
        raise AssertionError('Duplicate pass accepted')
    print(json.dumps(result,indent=2,allow_nan=False))

