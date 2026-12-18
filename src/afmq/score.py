"""Composite, interpretable quality score + per-artifact diagnosis.

Each raw metric m is turned into a robust 'badness' z-score relative to a
reference set of real scans (median, 1.4826*MAD, with a physical floor so that
metrics that barely vary in the reference do not explode):

    z = sign * (m - median_ref) / max(1.4826*MAD_ref, floor)

sign = +1 if larger values are worse for that artifact.  An artifact family's
badness b_f is the max z over its indicators.  Its sub-score is

    S_f = exp(-max(0, b_f - TOL) / DECAY)        (1 = typical, -> 0 = bad)

and the composite is Q = 100 * prod_f S_f.  The diagnosis is the family with
the largest b_f, reported when b_f > FLAG (=3 robust sigma).

Headline reward = info2d_bits * Q / 100: reproducible information from the
2-D trace/retrace coherence (cannot be raised by linear smoothing or rescaling),
discounted by artifacts that coherence cannot see (common-mode stripes, tip
blunting, drift), which repeat identically in both passes.
"""
import json
import numpy as np
import pandas as pd

FAMILIES = {
    # family: [(metric, sign, floor)]
    "noise": [("tr_snr_db", -1, 0.5), ("hf_ratio", +1, 0.05), ("line_corr", -1, 0.01)],
    "stripes": [("stripe_ratio", +1, 0.05), ("streak_frac", +1, 0.002)],
    "tip": [("open_resid", -1, 0.003), ("line_corr", +1, 0.01), ("r_peak_nm", +1, 2.0),
            ("curv_asym", +1, 0.005)],
    "drift": [("shear_px_per_line", +1, 0.01)],
    "ringing": [("tr_osc", +1, 0.03), ("osc_trace", +1, 0.02), ("diff_spec_peak", +1, 0.01)],
}
# v4 (opt-in): adds scanner-geometry (slow-axis bow + fast-axis creep) and contact-loss families
FAMILIES_V4 = {**FAMILIES,
               "stripes": [("stripe_ratio_cm", +1, 0.05), ("streak_frac_cm", +1, 0.002)],
               "bow": [("z_bow", +1, 0.02), ("creep_idx", +1, 0.01)],
               "contact": [("contact_frac", +1, 0.005)]}
TOL, DECAY, FLAG = 2.0, 3.0, 3.0
# v5 visual-noise factor, FROZEN before any visual check (src/choose_snr_weight.py on the 16 real scans in neither
# blind set: equal log-spread with the bits, w = 8.03 -> 8.0).  F = SNR/(1+SNR) <= 1, so it can only lower the reward.
W_SNR = 8.0


def snr_factor(tr_snr_db):
    # SNR/(1+SNR) written as 1/(1+1/SNR): identical for finite SNR, and -> 1 (not NaN) for identical passes
    with np.errstate(over="ignore"):
        return (1.0 / (1.0 + 10 ** (-np.asarray(tr_snr_db, float) / 10))) ** W_SNR


def subscore(b):
    """1 inside the +-TOL robust-sigma tolerance band, then exp(-(b-TOL)/DECAY)."""
    return np.exp(-np.maximum(0.0, np.asarray(b, float) - TOL) / DECAY)


class QualityScorer:
    def __init__(self, ref=None, families=None):
        self.ref = ref or {}
        self.families = families or FAMILIES

    def fit(self, df):
        """df: rows of raw metrics from real reference scans."""
        self.ref = {}
        for fam in self.families.values():
            for m, _, floor in fam:
                x = df[m].to_numpy(float)
                med = float(np.median(x))
                mad = float(1.4826 * np.median(np.abs(x - med)))
                self.ref[m] = dict(median=med, scale=max(mad, floor), mad=mad, floor=floor)
        return self

    def fit_relative(self, session_ref, pool, group="operator"):
        """Session-relative reference: medians from the session's own reference
        scans, scales from the pooled *within-session* spread of other sessions."""
        self.ref = {}
        for fam in self.families.values():
            for m, _, floor in fam:
                med = float(np.median(session_ref[m]))
                dev = pool[m] - pool.groupby(group)[m].transform("median")
                mad = float(1.4826 * np.median(np.abs(dev)))
                self.ref[m] = dict(median=med, scale=max(mad, floor), mad=mad, floor=floor)
        return self

    def zscores(self, df):
        out = {}
        for fam, inds in self.families.items():
            for m, sgn, _ in inds:
                r = self.ref[m]
                out[f"z_{fam}_{m}"] = sgn * (df[m].to_numpy(float) - r["median"]) / r["scale"]
        return pd.DataFrame(out, index=df.index)

    def score(self, df):
        z = self.zscores(df)
        res = pd.DataFrame(index=df.index)
        for fam in self.families:
            cols = [c for c in z.columns if c.startswith(f"z_{fam}_")]
            b = z[cols].max(axis=1)
            res[f"bad_{fam}"] = b
            res[f"driver_{fam}"] = z[cols].idxmax(axis=1).str.replace(f"z_{fam}_", "", regex=False)
            res[f"S_{fam}"] = subscore(b)
        S = res[[f"S_{f}" for f in self.families]]
        res["Q"] = 100 * S.prod(axis=1)
        bad = res[[f"bad_{f}" for f in self.families]]
        top = bad.idxmax(axis=1).str.replace("bad_", "", regex=False)
        res["diagnosis"] = np.where(bad.max(axis=1) > FLAG, top, "ok")
        res["top_family"] = top
        if "info2d_bits" in df:
            # headline reward: reproducible information (bits per 100x100 px), discounted by
            # the diagnosed artifacts (Q/100); identical passes carry no measured information
            bits = df["info2d_bits"].to_numpy(float)
            if "identical_passes" in df:
                bits = np.where(df["identical_passes"].astype(bool).to_numpy(), 0.0, bits)
            res["reward_bits"] = bits
            res["reward"] = bits * res["Q"].to_numpy() / 100.0
            if "tr_snr_db" in df:
                res["reward_v5"] = res["reward"].to_numpy() * snr_factor(df["tr_snr_db"].to_numpy())
        return pd.concat([res, z], axis=1)

    def save(self, path):
        with open(path, "w") as f:
            json.dump(dict(ref=self.ref, families={k: [list(x) for x in v] for k, v in self.families.items()},
                           TOL=TOL, DECAY=DECAY, FLAG=FLAG), f, indent=1)

    @classmethod
    def load(cls, path):
        with open(path) as f:
            return cls(json.load(f)["ref"])
