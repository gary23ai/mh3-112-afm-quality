"""Pairwise quality learner for metric rows from afmq.metrics.compute_all.

Training pairs must be constructed only from training acquisitions. The score
is a within-scan ranking utility. It is not a probability or a wear diagnostic.
"""
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

FEATURES = (
    "sq_nm tr_consistency tr_snr_db info2d_bits info2d_bits_fine psd_slope "
    "hf_ratio line_corr rx1 ry1 stripe_ratio streak_frac z_bow shear_px_per_line "
    "shear_var tr_lag_px tr_osc osc_trace spec_peak diff_spec_peak open_resid "
    "curv_asym r_peak_nm stripe_ratio_cm streak_frac_cm creep_idx contact_frac"
).split()

def _matrix(rows):
    x = np.asarray([[float(r[k]) for k in FEATURES] for r in rows])
    if not len(x) or not np.isfinite(x).all():
        raise ValueError("Expected nonempty, finite candidate metrics.")
    return x

def fit(clean_rows, degraded_rows):
    """Each row i is a matched clean/degraded pair, in one training split."""
    a, b = _matrix(clean_rows), _matrix(degraded_rows)
    if a.shape != b.shape:
        raise ValueError("Expected one clean partner per degraded candidate.")
    center, scale = a.mean(0), a.std(0).clip(min=1.e-8)
    d = np.arcsinh((a-center)/scale) - np.arcsinh((b-center)/scale)
    d /= np.linalg.norm(d, axis=1, keepdims=True).clip(min=1.e-8)
    def objective(w):
        h = d @ w
        return float(np.logaddexp(0, -h).sum()+.5*w@w), w-d.T@expit(-h)
    opt = minimize(objective, np.zeros(len(FEATURES)), method="BFGS", jac=True)
    if not opt.success:
        raise RuntimeError(str(opt.message))
    return dict(features=FEATURES, center=center.tolist(), scale=scale.tolist(),
                weight=opt.x.tolist())

def scores(model, candidate_rows):
    """Return one score per candidate. Larger is better."""
    if model["features"] != FEATURES:
        raise ValueError("The checkpoint uses a different feature specification.")
    x = _matrix(candidate_rows)
    return np.arcsinh((x-model["center"])/model["scale"]) @ model["weight"]


def combine(quality, utility):
    '''Fuse quality and ranker scores within one scan's candidate set.'''
    x = np.asarray([quality, utility], dtype=float)
    if x.ndim != 2 or x.shape[1] < 2 or not np.isfinite(x).all():
        raise ValueError('Expected two lists of finite scores with at least two candidates.')
    sd = x.std(axis=1, keepdims=True)
    return ((x-x.mean(axis=1, keepdims=True))/np.where(sd>0,sd,1)).sum(axis=0)
