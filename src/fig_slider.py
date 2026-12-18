"""Redraw the blur slider from results/blur_slider.csv (plotting only)."""
import sys
from pathlib import Path
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
res = Path(sys.argv[1])
bs = pd.read_csv(res / "blur_slider.csv")
fig, ax = plt.subplots(1, 2, figsize=(12, 4.4), sharey=True)
lab = {"baseline": "plain trace/retrace correlation (baseline)", "frc_Q": "FRC AFM-Q (c112-frc challenger)", "bits_1d": "fast-axis (1-D) coherence bits",
       "bits": "2-D reproducible bits (ours)"}
for a, kind in zip(ax, ("post-hoc smoothing", "acquisition blur")):
    g = bs[bs.kind == kind]
    for k, c in (("baseline", "#d62728"), ("frc_Q", "#8c564b"), ("bits_1d", "#17becf"), ("bits", "#1f77b4")):
        if k not in g:
            continue
        rel = g.groupby("file")[k].transform(lambda x: x / x.iloc[0])
        q = g.assign(rel=100 * rel).groupby("sigma").rel
        a.plot(q.median().index, q.median(), "o-", color=c, lw=2.2, label=lab[k])
        a.fill_between(q.median().index, q.quantile(.25), q.quantile(.75), color=c, alpha=.15)
    a.axhline(100, color="k", ls=":", lw=.8)
    a.set_title({"post-hoc smoothing": "post-hoc smoothing (a cheat: must NOT raise reward)",
                 "acquisition blur": "blur before noise (real resolution loss: must lower reward)"}[kind], fontsize=10)
    a.set_xlabel("Gaussian sigma [px]  (1 px = 2 nm)"); a.grid(alpha=.3)
ax[0].set_ylabel("reward, % of unblurred (median, IQR; 10 real scans)")
ax[0].set_ylim(0, 200)
ax[0].legend(fontsize=8, loc="lower left"); ax[0].set_ylim(0, 170)
fig.tight_layout(); fig.savefig(res / "figures" / "fig_blur_slider.png", dpi=120)
