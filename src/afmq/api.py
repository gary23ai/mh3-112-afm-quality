"""Drop-in reward / diagnosis API for an instrument loop.

    from afmq.api import AFMQuality
    q = AFMQuality.from_reference("results/scorer_reference.json")   # shipped absolute reference
    out = q(trace_nm, retrace_nm, meta={"pixel_nm": 2.0, "line_rate_hz": 2.0, "i_gain": 21000, "setpoint_V": 0.3})
    out["reward"]      # reproducible bits x Q/100 (headline; cannot be raised by post-processing)
    out["diagnosis"]   # 'ok' | noise | stripes | tip | drift | ringing
    out["actions"]     # ordered parameter changes (afmq.actions.recommend)
    out["d_res_nm"]    # FRC half-bit resolution (c112-frc TR-FRC, diagnostic sub-score)
    out["Q_tip_frc"]   # c112-frc tip sub-score (diagnostic only)

Session-relative monitoring (recommended for a running instrument): call `q.add_reference(t, r)` on the
first N scans the operator accepts; after `min_ref` scans the medians switch to that session while the
scales stay pooled (QualityScorer.fit_relative logic).
Input: trace and retrace topography in nm, retrace already flipped to the trace's x direction
(afmq.io.read_nhf does this for .nhf files).
"""
import numpy as np
import pandas as pd

from .metrics import compute_all
from .score import QualityScorer, FAMILIES
from .actions import recommend


class AFMQuality:
    def __init__(self, scorer, families=None, min_ref=3):
        self.scorer = scorer
        self.families = families or FAMILIES
        self.min_ref = min_ref
        self._abs_ref = dict(scorer.ref)
        self._session = []

    @classmethod
    def from_reference(cls, path, **kw):
        return cls(QualityScorer.load(path), **kw)

    @classmethod
    def from_metrics(cls, df, **kw):
        return cls(QualityScorer(families=kw.get("families")).fit(df), **kw)

    def add_reference(self, trace, retrace, pixel_nm=2.0):
        """Accept a scan as 'good for this session'; switches medians to the session after min_ref scans."""
        self._session.append(compute_all(trace, retrace, pixel_nm))
        if len(self._session) >= self.min_ref:
            S = pd.DataFrame(self._session)
            for m, r in self._abs_ref.items():
                if m in S:
                    self.scorer.ref[m] = dict(r, median=float(np.median(S[m])))
        return len(self._session)

    def __call__(self, trace, retrace, meta=None, frc=True):
        meta = dict(meta or {})
        px = float(meta.get("pixel_nm", 2.0))
        m = compute_all(trace, retrace, px)
        s = self.scorer.score(pd.DataFrame([m])).iloc[0]
        bits = 0.0 if m["identical_passes"] else float(m["info2d_bits"])
        row = {**m, **s.to_dict()}
        out = dict(reward=bits * float(s.Q) / 100.0, bits_per_100px2=bits, Q=float(s.Q),
                   diagnosis=str(s.diagnosis),
                   subscores={f: float(s[f"S_{f}"]) for f in self.families},
                   badness={f: float(s[f"bad_{f}"]) for f in self.families},
                   featureless=bool(m.get("frac_snr_gt1", 1.0) < 0.05),
                   actions=recommend(row, meta) if s.diagnosis != "ok" else [])
        if frc:
            try:
                from .frc_scoring import score_afm_pair
                f = score_afm_pair(trace, retrace, px)
                out.update(d_res_nm=float(f["res_nm"]), Q_tip_frc=float(f["Q_tip"]), frc_Q=float(f["Q_total"]))
            except Exception as e:  # diagnostic only; never block the reward
                out.update(d_res_nm=float("nan"), Q_tip_frc=float("nan"), frc_error=repr(e))
        return out


def reward(trace, retrace, meta=None, reference="results/scorer_reference.json"):
    """One-call convenience: reward + diagnosis + actions for a single trace/retrace pair."""
    return AFMQuality.from_reference(reference)(trace, retrace, meta)
