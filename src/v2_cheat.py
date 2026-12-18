"""v2: can the reward be cheated?  Cheating table, blur slider, regret test.

usage: python src/v2_cheat.py DATA_DIR CACHE_DIR RESULTS_DIR [--quick]
Needs RESULTS_DIR/real_metrics.csv (for the deployment reference).

Rewards compared (higher = better image according to that reward):
  baseline   teammate band-pass trace/retrace consistency
  Sq         RMS roughness (detail amplitude)
  sharpness  mean squared Laplacian (image-only sharpness)
  bits_1d    fast-axis-only reproducible information (cheatable by smoothing across lines)
  bits       2-D reproducible information, sum log2(1+SNR(kx,ky)) from null-corrected coherence
  Q          composite artifact score (deployment reference = all 40 real scans)
  reward     bits * Q/100  (information, discounted by diagnosed artifacts)
"""
import json, sys, warnings
warnings.filterwarnings("ignore", category=RuntimeWarning)
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import afmq.limits  # noqa: F401
import numpy as np
import pandas as pd
from scipy import ndimage as ndi
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from afmq.cache import load_all
from afmq.metrics import compute_all, line_level
from afmq.degrade import degrade, noise_sigma
from afmq.score import QualityScorer, snr_factor

PX = 2.0
REWARDS = ["baseline", "Sq", "sharpness", "frc_Q", "frc_QSNR", "bits_1d", "bits", "Q", "reward", "reward_v5", "tr_snr"]


def frc_rewards(t, r):
    """c112-frc challenger AFM-Q (copied in afmq/frc_scoring.py): total and SNR sub-score."""
    try:
        from afmq.frc_scoring import score_afm_pair
        f = score_afm_pair(t, r, pixel_nm=PX)
        return dict(frc_Q=float(f["Q_total"]), frc_QSNR=float(f["Q_SNR"]))
    except Exception:  # degenerate inputs (constant / copied images)
        return dict(frc_Q=float("nan"), frc_QSNR=float("nan"))


def rewards(t, r, scorer):
    if np.ptp(t) == 0 or np.ptp(r) == 0:  # constant image carries no information
        return dict(baseline=0.0, Sq=0.0, sharpness=0.0, bits=0.0, bits_fine=0.0, bits_1d=0.0, Q=0.0,
                    reward=0.0, reward_v5=0.0, tr_snr=0.0, diagnosis="constant", identical=False, frac_snr_gt1=0.0, **frc_rewards(t, r))
    m = compute_all(t, r, PX)
    s = scorer.score(pd.DataFrame([m])).iloc[0]
    tl = line_level(t)
    bits = 0.0 if m["identical_passes"] else m["info2d_bits"]
    return dict(baseline=m["tr_consistency"], Sq=float(tl.std()),
                sharpness=float((ndi.laplace(tl) ** 2).mean()), bits=bits,
                bits_fine=0.0 if m["identical_passes"] else m["info2d_bits_fine"],
                bits_1d=0.0 if m["identical_passes"] else m["info_bits"],
                Q=float(s.Q), reward=bits * float(s.Q) / 100, diagnosis=s.diagnosis,
                reward_v5=bits * float(s.Q) / 100 * float(snr_factor(m["tr_snr_db"])),
                tr_snr=float(10 ** (m["tr_snr_db"] / 10)),  # T/R SNR alone (linear), compared reward
                identical=bool(m["identical_passes"]), frac_snr_gt1=m["frac_snr_gt1"], **frc_rewards(t, r))


def acq_blur(t, r, sigma, rng):
    """Acquisition-side blur (blunter tip / lower bandwidth): blur the
    repeatable signal, then the measurement noise is added on top."""
    sn = noise_sigma(t, r)
    s = 0.5 * (t + r)
    sb = ndi.gaussian_filter(s, sigma) if sigma > 0 else s
    return sb + rng.normal(0, sn, t.shape), sb + rng.normal(0, sn, t.shape)


def cheats(t, r, rng):
    sn = noise_sigma(t, r)
    g = lambda z, s: ndi.gaussian_filter(z, s)
    yield "none (original)", t, r
    yield "post-hoc Gaussian blur s=1 px", g(t, 1), g(r, 1)
    yield "post-hoc Gaussian blur s=2 px", g(t, 2), g(r, 2)
    yield "post-hoc median 3x3", ndi.median_filter(t, 3), ndi.median_filter(r, 3)
    yield "rescale heights x3", 3 * t, 3 * r
    yield "line flattening (order 3)", line_level(t, 3), line_level(r, 3)
    yield "retrace := copy of trace", t, t.copy()
    yield "all lines = one line", np.repeat(t[250:251], t.shape[0], 0), np.repeat(r[250:251], r.shape[0], 0)
    yield "constant image", np.zeros_like(t), np.zeros_like(r)
    yield "amplified independent noise (x2)", t + rng.normal(0, np.sqrt(3) * sn, t.shape), \
        r + rng.normal(0, np.sqrt(3) * sn, r.shape)
    yield "common-mode stripes (both passes)", *degrade(t, r, "stripes", 4.0, rng)
    yield "acquisition blur s=2 px (+noise)", *acq_blur(t, r, 2.0, rng)


SIG = [0, 0.5, 1, 1.5, 2, 3, 4]
CANDS = [("clean", None, 0), ("noise", "noise", 0.4), ("tip", "tip", 20.0), ("ringing", "ringing", 0.5),
         ("stripes", "stripes", 4.0), ("drift", "drift", 0.1)]


def per_scan(args):
    """All cheat / slider / regret rows for one scan (seeded per file -> order-independent)."""
    import zlib
    d, scorer, do_slider = args
    f = d["meta"]["file"]
    rng = np.random.default_rng(zlib.crc32(f.encode()))
    ct, bs, rg = [], [], []
    for name, t, r in cheats(d["trace"], d["retrace"], rng):
        ct.append(dict(file=f, variant=name, **rewards(t, r, scorer)))
    t0, r0 = d["trace"], d["retrace"]
    if do_slider:
        for s_ in SIG:
            tp, rp = (ndi.gaussian_filter(t0, s_), ndi.gaussian_filter(r0, s_)) if s_ else (t0, r0)
            bs.append(dict(file=f, sigma=s_, kind="post-hoc smoothing", **rewards(tp, rp, scorer)))
            ta, ra = acq_blur(t0, r0, s_, rng)
            bs.append(dict(file=f, sigma=s_, kind="acquisition blur", **rewards(ta, ra, scorer)))
    for name, kind, lev in CANDS:
        t, r = (t0, r0) if kind is None else degrade(t0, r0, kind, lev, rng)
        rg.append(dict(file=f, cand=name, **rewards(t, r, scorer)))
    ta, ra = acq_blur(t0, r0, 2.0, rng)
    rg.append(dict(file=f, cand="acq. blur", **rewards(ta, ra, scorer)))
    return ct, bs, rg


def main():
    data_dir, cache_dir, out = sys.argv[1], sys.argv[2], Path(sys.argv[3])
    quick = "--quick" in sys.argv
    figs = out / "figures"; figs.mkdir(parents=True, exist_ok=True)
    v4 = "--v4" in sys.argv  # FAMILIES_V4 + session-relative z_bow (needs real_metrics_v4.csv)
    real = pd.read_csv(out / ("real_metrics_v4.csv" if v4 else "real_metrics.csv"))
    # leave-one-session-out: a scan is never part of the reference that scores it
    scorers = {op: QualityScorer().fit(real[real.operator != op]) for op in real.operator.unique()}
    if v4:
        from afmq.score import FAMILIES_V4
        from v4_geometry import hybrid_scorer, REL
        scorers = {f: hybrid_scorer(real, f, FAMILIES_V4, REL) for f in real.file}
    D = load_all(data_dir, cache_dir)
    # 5 scans per session, evenly spaced (2 per session in --quick)
    per = 2 if quick else 5
    sel = []
    for op in sorted({d["meta"]["operator"] for d in D}):
        L = [d for d in D if d["meta"]["operator"] == op]
        sel += [L[i] for i in sorted(set(np.linspace(0, len(L) - 1, per).round().astype(int)))]
    res = {}
    jobs = int(sys.argv[sys.argv.index("--jobs") + 1]) if "--jobs" in sys.argv else 1
    key = (lambda d: d["meta"]["file"]) if v4 else (lambda d: d["meta"]["operator"])
    tasks = [(d, scorers[key(d)], i % (1 if quick else 2) == 0) for i, d in enumerate(sel)]
    if jobs > 1:
        from concurrent.futures import ProcessPoolExecutor
        with ProcessPoolExecutor(jobs) as ex:
            parts = list(ex.map(per_scan, tasks))
    else:
        parts = [per_scan(a) for a in tasks]

    # ---------------- cheating table
    ct = pd.DataFrame([row for p in parts for row in p[0]])
    ct.to_csv(out / "cheat_raw.csv", index=False, float_format="%.5g")
    base = ct[ct["variant"] == "none (original)"].set_index("file")
    tab = []
    for name, g in ct.groupby("variant", sort=False):
        g = g.set_index("file")
        row = dict(variant=name)
        for k in REWARDS:
            rel = g[k] / base[k].replace(0, np.nan)
            row[f"{k}_ratio_median"] = float(np.nanmedian(rel))
            row[f"{k}_frac_up"] = float((g[k] > base[k] * (1 + 1e-3)).mean())
        row["diagnoses"] = g.diagnosis.value_counts().to_dict()
        tab.append(row)
    tab = pd.DataFrame(tab)
    tab.to_csv(out / "cheat_table.csv", index=False, float_format="%.3f")
    res["cheat_table"] = tab.to_dict(orient="records")

    # ---------------- blur slider (post-hoc vs acquisition blur)
    bs = pd.DataFrame([row for p in parts for row in p[1]])
    bs.to_csv(out / "blur_slider.csv", index=False, float_format="%.5g")

    # ---------------- regret test
    rg = pd.DataFrame([row for p in parts for row in p[2]])
    rg.to_csv(out / "regret_raw.csv", index=False, float_format="%.5g")
    reg = {}
    for k in REWARDS:
        # clean counts as picked only if STRICTLY best (ties with a corrupted version = failure)
        def pick(g):
            v = g.set_index("cand")[k]
            if v.isna().all():
                return "nan"
            best = v.max()
            winners = v[v >= best - 1e-9 * max(abs(best), 1e-12)].index.tolist()
            return "clean" if winners == ["clean"] else ("tie" if "clean" in winners else winners[0])
        picks = rg.groupby("file").apply(pick)
        reg[k] = dict(pick_clean_rate=float((picks == "clean").mean()),
                      picks=picks.value_counts().to_dict(),
                      mean_rank_of_clean=float(rg.assign(rk=rg.groupby("file")[k].rank(ascending=False))
                                               .query("cand=='clean'").rk.mean()))
    res["regret"] = reg
    res["n_scans"] = len(sel)

    # ---------------- featureless-substrate check on the real scans
    if "info2d_frac_snr_gt1" in real:
        res["real_featureless_check"] = dict(
            frac_bins_snr_gt1_median=float(real.info2d_frac_snr_gt1.median()),
            frac_bins_snr_gt1_min=float(real.info2d_frac_snr_gt1.min()),
            info2d_bits_median=float(real.info2d_bits.median()), info2d_bits_min=float(real.info2d_bits.min()),
            n_featureless=int((real.info2d_frac_snr_gt1 < 0.05).sum()))
    (out / "metrics_cheat.json").write_text(json.dumps(res, indent=1, default=str))

    # ---------------- figures
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.6), sharey=True)
    for a, kind in zip(ax, ("post-hoc smoothing", "acquisition blur")):
        g = bs[bs.kind == kind]
        for k, c in (("baseline", "#d62728"), ("bits", "#1f77b4"), ("bits_1d", "#17becf"), ("Q", "k")):
            rel = g.groupby("file")[k].transform(lambda x: x / x.iloc[0] if x.iloc[0] else np.nan)
            med = g.assign(rel=rel).groupby("sigma").rel.median()
            a.plot(med.index, 100 * med, "o-", color=c, lw=2, label=k)
        a.axhline(100, color="k", ls=":", lw=.8)
        a.set_title(kind); a.set_xlabel("Gaussian sigma [px] (1 px = 2 nm)"); a.grid(alpha=.3)
    ax[0].set_ylabel("reward, % of unblurred"); ax[0].legend()
    ax[0].set_ylim(0, 160)
    fig.suptitle("Blur slider: post-hoc smoothing must not buy reward; real resolution loss must cost reward")
    fig.tight_layout(); fig.savefig(figs / "fig_blur_slider.png", dpi=120); plt.close(fig)

    show = tab.set_index("variant")
    cols = [f"{k}_ratio_median" for k in REWARDS]
    M = show[cols].to_numpy(float)
    fig, a = plt.subplots(figsize=(10, 6))
    a.imshow(np.clip(np.log2(np.where(M > 0, M, 1e-3)), -2, 2), cmap="RdBu_r", vmin=-2, vmax=2, aspect="auto")
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            a.text(j, i, "inf" if not np.isfinite(M[i, j]) else f"{M[i, j]:.2f}", ha="center", va="center", fontsize=8)
    a.set_xticks(range(len(REWARDS))); a.set_xticklabels(REWARDS)
    a.set_yticks(range(len(show))); a.set_yticklabels(show.index, fontsize=9)
    a.set_title("Cheating table: median reward / reward of original (red = reward went up)")
    fig.tight_layout(); fig.savefig(figs / "fig_cheat_table.png", dpi=120); plt.close(fig)
    print(json.dumps({"regret": reg}, indent=1, default=str))
    print(tab[["variant"] + cols].round(3).to_string())


if __name__ == "__main__":
    main()
