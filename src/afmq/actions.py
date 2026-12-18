"""Map a diagnosis to a concrete, physically motivated parameter change.

Inputs: one row of `QualityScorer.score` output (+ raw metrics) and the scan
metadata (line rate, Z-controller I-gain, setpoint).  Output: a list of
recommendations ordered by badness.  The mapping is a transparent rule table;
the magnitudes follow simple scaling laws stated in each rule:

  noise    white-noise power ~ detection bandwidth ~ line rate  -> halve the line
           rate for ~+3 dB T/R SNR (or average 2 frames)
  ringing  under-damped loop: lower the I-gain ~30 %; ringing depth decays
           roughly geometrically with gain margin
  lag      (no ringing, large trace/retrace lag): loop too slow for the speed:
           +20 % gain, or lower the line rate
  stripes  line jumps common to trace and retrace = tip/sample event, not the
           loop: raise setpoint 10-20 % / re-approach; if repeated, clean or
           replace the tip
  tip      apex blunter than the reference: replace (or condition) the tip
  drift    lateral thermal drift: wait for equilibrium or scan faster (drift per
           line ~ drift velocity / line rate)
"""
import numpy as np

FLAG = 3.0


def recommend(row, meta=None, ref=None):
    meta = meta or {}
    lr = float(meta.get("line_rate_hz", 2.0) or 2.0)
    gain = float(meta.get("i_gain", 21000.0) or 21000.0)
    sp = float(meta.get("setpoint_V", np.nan))
    px = float(meta.get("pixel_nm", 2.0) or 2.0)
    recs = []
    fams = sorted(["noise", "stripes", "tip", "drift", "ringing"], key=lambda f: -row[f"bad_{f}"])
    for f in fams:
        b = float(row[f"bad_{f}"])
        if b <= FLAG:
            continue
        drv = row.get(f"driver_{f}", "")
        if f == "noise":
            recs.append(dict(family=f, badness=b, driver=drv,
                             action=f"reduce line rate {lr:g} -> {lr / 2:g} Hz (or average 2 frames); "
                                    f"expect ~+3 dB T/R SNR (now {row.get('tr_snr_db', np.nan):.1f} dB)"))
        elif f == "ringing":
            recs.append(dict(family=f, badness=b, driver=drv,
                             action=f"lower Z I-gain ~30 % ({gain:.0f} -> {0.7 * gain:.0f}); "
                                    f"re-check T-R oscillation index (now {row.get('tr_osc', np.nan):.2f})"))
        elif f == "stripes":
            spt = f"{sp:.4g} -> {1.15 * sp:.4g} V" if np.isfinite(sp) else "+15 %"
            recs.append(dict(family=f, badness=b, driver=drv,
                             action=f"common-mode line jumps (tip pick-up): raise setpoint {spt} and re-scan; "
                                    f"if it persists over 2 scans clean/replace tip"))
        elif f == "tip":
            recs.append(dict(family=f, badness=b, driver=drv,
                             action="apex blunter than reference: replace or condition the tip"))
        elif f == "drift":
            v = float(row.get("shear_px_per_line", np.nan)) * px * lr * 60
            recs.append(dict(family=f, badness=b, driver=drv,
                             action=f"lateral drift ~{v:.0f} nm/min: wait for thermal equilibrium "
                                    f"(re-scan in 10-20 min) or raise line rate {lr:g} -> {2 * lr:g} Hz"))
    # feedback lag without ringing: informational sub-diagnosis
    if ref is not None and "tr_lag_px" in ref and not any(r["family"] == "ringing" for r in recs):
        z = (row.get("tr_lag_px", 0) - ref["tr_lag_px"]["median"]) / max(ref["tr_lag_px"]["scale"], 0.2)
        if z > FLAG:
            recs.append(dict(family="lag", badness=float(z), driver="tr_lag_px",
                             action=f"trace/retrace lag {row['tr_lag_px']:.1f} px: raise I-gain ~20 % "
                                    f"({gain:.0f} -> {1.2 * gain:.0f}) or lower line rate"))
    if not recs:
        recs.append(dict(family="ok", badness=float(max(row[f'bad_{f}'] for f in fams)), driver="",
                         action="no change: all artifact indicators within the reference band"))
    return recs


# simulated effect of each action on the degradation state (closed-loop demo)
ACTION_EFFECT = {
    "noise": ("noise", 1 / np.sqrt(2)),   # halve bandwidth -> sigma / sqrt 2   (cost: 2x time)
    "ringing": ("ringing", 0.5),          # -30 % gain -> ringing gain x0.5 (assumed)
    "stripes": ("stripes", 0.0),          # re-approach / clean tip removes jumps (assumed)
    "tip": ("tip", 0.0),                  # new tip -> back to the reference tip
    "drift": ("drift", 0.5),              # wait -> drift rate halves (assumed thermal settling)
}
ACTION_COST_MIN = {"noise": 8.0, "ringing": 4.0, "stripes": 6.0, "tip": 20.0, "drift": 10.0}
