"""Validate the composite score on controlled degradations and apply it to the real scans.

usage: python src/evaluate.py DATA_DIR CACHE_DIR RESULTS_DIR
Needs RESULTS_DIR/synthetic_metrics.csv from src/sweep.py.

Validation protocol (no leakage across sessions):
  absolute mode  - reference stats from the 3 other operator sessions (leave-one-session-out)
  relative mode  - medians from the *same* session's other unmodified scans (leave-one-scan-out),
                   scales from the within-session spread of the 3 other sessions.
                   This is the tip-degradation / drift-monitoring use case.
"""
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import afmq.limits  # noqa: F401
import numpy as np
import pandas as pd
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from afmq.score import QualityScorer, FAMILIES, FLAG
from afmq.cache import load_all
from afmq.metrics import tr_coherence, plane_level, line_level
from afmq.degrade import degrade, LEVELS

KINDS = list(LEVELS)
FAM = list(FAMILIES)
COL = {"ok": "#9e9e9e", "noise": "#1f77b4", "stripes": "#d62728", "tip": "#2ca02c",
       "drift": "#9467bd", "ringing": "#ff7f0e"}


def loso(df):
    ops = sorted(df.operator.unique())
    out = []
    for mode in ("absolute", "relative"):
        for op in ops:
            pool = df[(df.kind == "clean") & (df.operator != op)]
            t = df[df.operator == op]
            if mode == "absolute":
                s = QualityScorer().fit(pool).score(t)
            else:
                parts = []
                for f in t.file.unique():
                    sref = df[(df.kind == "clean") & (df.operator == op) & (df.file != f)]
                    parts.append(QualityScorer().fit_relative(sref, pool).score(t[t.file == f]))
                s = pd.concat(parts).loc[t.index]
            out.append(pd.concat([t, s], axis=1).assign(mode=mode))
    return pd.concat(out, ignore_index=True)


def with_clean_level0(R):
    """Attach each scan's unmodified row as level 0 of every artifact ladder."""
    clean = R[R.kind == "clean"]
    rows = [R[R.kind != "clean"]]
    for k in KINDS:
        rows.append(clean.assign(kind=k, level_idx=0, level=0.0))
    return pd.concat(rows, ignore_index=True)


def summarize(R):
    res = {}
    L = with_clean_level0(R)
    for mode in ("absolute", "relative"):
        t = R[R["mode"] == mode]
        c = t[t.kind == "clean"]
        m = dict(clean_Q_median=float(c.Q.median()),
                 clean_flag_fraction=float((c.diagnosis != "ok").mean()),
                 clean_flags=c.diagnosis.value_counts().to_dict())
        per = {}
        Lm = L[L["mode"] == mode]
        for k in KINDS:
            g = Lm[Lm.kind == k]
            lev = []
            for li, gg in g.groupby("level_idx"):
                lev.append(dict(level_idx=int(li), level=float(LEVELS[k][li]),
                                Q_median=float(gg.Q.median()),
                                Q_q25=float(gg.Q.quantile(.25)), Q_q75=float(gg.Q.quantile(.75)),
                                baseline_median=float(gg.tr_consistency.median()),
                                info_bits_median=float(gg.info2d_bits.median()) if "info2d_bits" in gg else None,
                                attribution=float((gg.top_family == k).mean()) if li else None,
                                detection=float((gg.diagnosis == k).mean()) if li else None))
            rho_q, rho_b, rho_i, mono = [], [], [], []
            for f, gg in g.groupby("file"):
                gg = gg.sort_values("level_idx")
                rho_q.append(stats.spearmanr(gg.level_idx, gg.Q)[0])
                rho_b.append(stats.spearmanr(gg.level_idx, gg.tr_consistency)[0])
                if "info_bits" in gg:
                    rho_i.append(stats.spearmanr(gg.level_idx, gg.info2d_bits)[0])
                mono.append(bool(np.all(np.diff(gg.Q.to_numpy()) <= 1e-9)))
            per[k] = {"levels": lev,
                      "spearman_Q_median": float(np.nanmedian(rho_q)),
                      "frac_scans_rho_le_-0.9": float(np.nanmean(np.array(rho_q) <= -0.9)),
                      "frac_scans_Q_nonincreasing": float(np.mean(mono)),
                      "spearman_baseline_median": float(np.nanmedian(rho_b)),
                      "spearman_info_bits_median": float(np.nanmedian(rho_i)) if rho_i else None}
        m["per_artifact"] = per
        hi = t[(t.kind != "clean") & (t.level_idx >= 3)]
        cm = pd.crosstab(hi.kind, hi.top_family).reindex(index=KINDS, columns=FAM, fill_value=0)
        m["confusion_level>=3"] = cm.to_dict(orient="index")
        m["attribution_accuracy_level>=3"] = float((hi.top_family == hi.kind).mean())
        mid = t[(t.kind != "clean") & (t.level_idx >= 2)]
        m["attribution_accuracy_level>=2"] = float((mid.top_family == mid.kind).mean())
        res[mode] = m
    return res


def fig_curves(R, path):
    L = with_clean_level0(R)
    fig, ax = plt.subplots(1, 5, figsize=(22, 4.4), sharey=True)
    for a, k in zip(ax, KINDS):
        for mode, ls in (("absolute", "-"), ("relative", "--")):
            g = L[(L["mode"] == mode) & (L.kind == k)].groupby("level_idx")
            med, q1, q3 = g.Q.median(), g.Q.quantile(.25), g.Q.quantile(.75)
            a.plot(med.index, med, ls, color="k", lw=2, label=f"composite Q ({mode} ref)")
            if mode == "absolute":
                a.fill_between(med.index, q1, q3, color="k", alpha=.12)
        g = L[(L["mode"] == "absolute") & (L.kind == k)].groupby("level_idx").tr_consistency.median()
        a.plot(g.index, 100 * g, "o-", color="#d62728", lw=2, label="baseline T/R consistency x100")
        if "info_bits" in L:
            gi = L[(L["mode"] == "absolute") & (L.kind == k)].copy()
            gi["rel"] = 100 * gi.info2d_bits / gi.groupby("file").info2d_bits.transform(
                lambda x: x[gi.loc[x.index, "level_idx"] == 0].iloc[0])
            gi = gi.groupby("level_idx").rel.median()
            a.plot(gi.index, gi, "s-", color="#1f77b4", lw=2, label="reproducible bits, % of clean")
        a.set_xticks(range(len(LEVELS[k])))
        a.set_xticklabels([f"{v:g}" for v in LEVELS[k]])
        unit = {"noise": "sigma / Sq", "stripes": "jump / Sq", "tip": "apex radius [nm]",
                "drift": "px / line", "ringing": "gain"}[k]
        a.set_xlabel(unit)
        a.set_title(k, fontsize=13, color=COL[k])
        a.grid(alpha=.3)
    ax[0].set_ylabel("score (0-100)")
    ax[0].legend(fontsize=8, loc="lower left")
    fig.suptitle("Controlled degradations of 40 real scans (median, IQR); scored leave-one-session-out", y=1.02)
    fig.tight_layout(); fig.savefig(path, dpi=130, bbox_inches="tight"); plt.close(fig)


def fig_confusion(summary, path):
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.5))
    for a, mode in zip(ax, ("absolute", "relative")):
        cm = pd.DataFrame(summary[mode]["confusion_level>=3"]).T.reindex(index=KINDS, columns=FAM).fillna(0)
        cmn = cm.div(cm.sum(1), axis=0)
        a.imshow(cmn.values, cmap="Blues", vmin=0, vmax=1)
        for i in range(len(KINDS)):
            for j in range(len(FAM)):
                a.text(j, i, f"{cmn.values[i, j]:.2f}", ha="center", va="center",
                       color="w" if cmn.values[i, j] > .5 else "k")
        a.set_xticks(range(len(FAM))); a.set_xticklabels(FAM, rotation=30)
        a.set_yticks(range(len(KINDS))); a.set_yticklabels(KINDS)
        a.set_xlabel("diagnosed (largest badness)"); a.set_ylabel("injected")
        a.set_title(f"{mode} reference, levels 3-5\naccuracy {summary[mode]['attribution_accuracy_level>=3']:.2f}")
    fig.tight_layout(); fig.savefig(path, dpi=130); plt.close(fig)


def real_analysis(real, D, out):
    sc = QualityScorer().fit(real)
    sc.save(out / "scorer_reference.json")
    s = pd.concat([real.reset_index(drop=True), sc.score(real.reset_index(drop=True))], axis=1)
    meta = pd.DataFrame([d["meta"] for d in D])
    s = s.merge(meta[["file", "file_letter", "index", "created"]], on="file", how="left")
    s = s.sort_values(["operator", "created"])
    s["order_in_session"] = s.groupby("operator").cumcount()
    keep = ["file", "operator", "file_letter", "order_in_session", "reward", "Q", "diagnosis"] + \
           [f"bad_{f}" for f in FAM] + [f"driver_{f}" for f in FAM] + \
           ["tr_consistency", "tr_snr_db", "resolved_nm", "stripe_ratio", "shear_signed", "tr_lag_px",
            "info2d_bits", "info2d_bits_fine", "info2d_frac_snr_gt1", "info_bits", "frac_snr_gt1", "slope_coupling", "tr_osc", "open_resid", "r_peak_nm", "line_corr", "hf_ratio", "z_bow", "sq_nm"]
    s[keep].to_csv(out / "real_scores.csv", index=False, float_format="%.4f")

    # ranking agreement across metrics (Kendall tau, oriented so + = agrees "better")
    cols = {"reward (bits x Q)": s.reward, "composite Q": s.Q, "baseline T/R": s.tr_consistency, "T/R SNR dB": s.tr_snr_db,
            "repro. bits (2D)": s.info2d_bits,
            "-resolved nm": -s.resolved_nm, "S_noise": s.S_noise, "S_stripes": s.S_stripes,
            "S_tip": s.S_tip, "S_drift": s.S_drift, "S_ringing": s.S_ringing}
    names = list(cols)
    tau = np.array([[stats.kendalltau(cols[a], cols[b])[0] for b in names] for a in names])
    fig, a = plt.subplots(figsize=(8, 6.5))
    im = a.imshow(tau, cmap="RdBu_r", vmin=-1, vmax=1)
    for i in range(len(names)):
        for j in range(len(names)):
            a.text(j, i, f"{tau[i, j]:.2f}" if np.isfinite(tau[i, j]) else "-", ha="center", va="center", fontsize=8)
    a.set_xticks(range(len(names))); a.set_xticklabels(names, rotation=45, ha="right")
    a.set_yticks(range(len(names))); a.set_yticklabels(names)
    a.set_title("Kendall tau between quality rankings, 40 real scans")
    fig.colorbar(im); fig.tight_layout(); fig.savefig(out / "figures" / "fig_metric_agreement.png", dpi=130); plt.close(fig)

    # Q per scan
    fig, a = plt.subplots(figsize=(14, 4.2))
    x = np.arange(len(s))
    a.bar(x, s.Q, color=[COL[d] for d in s.diagnosis])
    a.plot(x, 100 * s.tr_consistency, "k.", label="baseline T/R x100")
    a.set_xticks(x); a.set_xticklabels(s.file.str.replace(".nhf", ""), rotation=90, fontsize=7)
    for f, c in COL.items():
        a.bar([np.nan], [np.nan], color=c, label=f)
    a.set_ylabel("Q"); a.legend(ncol=7, fontsize=8, loc="lower left"); a.set_ylim(0, 105)
    a.set_title("Real scans (chronological within session), colour = diagnosis; reference = all 40 scans")
    fig.tight_layout(); fig.savefig(out / "figures" / "fig_real_scores.png", dpi=130); plt.close(fig)

    info = {}
    info["diagnoses"] = s.diagnosis.value_counts().to_dict()
    info["kendall_Q_vs_baseline"] = float(stats.kendalltau(s.Q, s.tr_consistency)[0])
    info["kendall_snr_vs_baseline"] = float(stats.kendalltau(s.tr_snr_db, s.tr_consistency)[0])
    trend = {}
    for op, g in s.groupby("operator"):
        trend[op] = {m: float(stats.spearmanr(g.order_in_session, g[m])[0])
                     for m in ("Q", "tr_snr_db", "r_peak_nm", "open_resid", "stripe_ratio")}
    info["within_session_spearman_vs_order"] = trend
    kw = stats.kruskal(*[g.Q.to_numpy() for _, g in s.groupby("file_letter")])
    info["file_letter_kruskal_p_Q"] = float(kw.pvalue)
    kw2 = stats.kruskal(*[g.tr_snr_db.to_numpy() for _, g in s.groupby("file_letter")])
    info["file_letter_kruskal_p_snr"] = float(kw2.pvalue)
    info["session_medians"] = s.groupby("operator")[["Q", "tr_snr_db", "tr_lag_px", "r_peak_nm",
                                                      "resolved_nm", "slope_coupling"]].median().round(4).to_dict(orient="index")
    info["slope_coupling_median"] = float(s.slope_coupling.median())
    return s, info


def fig_examples(D, out):
    """Clean crop + each artifact at level 3, scored with the deployment reference."""
    sc = QualityScorer.load(out / "scorer_reference.json")
    from afmq.metrics import compute_all
    d = next(x for x in D if x["meta"]["file"] == "Diana_B_4.nhf")
    rng = np.random.default_rng(7)
    panels = [("clean", d["trace"], d["retrace"])]
    for k in KINDS:
        t, r = degrade(d["trace"], d["retrace"], k, LEVELS[k][3], rng)
        panels.append((f"{k} (level {LEVELS[k][3]:g})", t, r))
    fig, ax = plt.subplots(2, 6, figsize=(24, 8.6))
    for j, (name, t, r) in enumerate(panels):
        m = pd.DataFrame([compute_all(t, r)])
        s = sc.score(m).iloc[0]
        for i, im in enumerate((t, r)):
            z = line_level(im)[100:260, 100:260]
            lo, hi = np.percentile(z, [1, 99])
            ax[i, j].imshow(z, cmap="afmhot", vmin=lo, vmax=hi)
            ax[i, j].set_xticks([]); ax[i, j].set_yticks([])
        ax[0, j].set_title(f"{name}\nQ={s.Q:.0f}  diag={s.diagnosis}\nbaseline T/R={m.tr_consistency[0]:.3f}",
                           fontsize=11, color=COL.get(s.diagnosis, "k"))
    ax[0, 0].set_ylabel("trace"); ax[1, 0].set_ylabel("retrace")
    fig.suptitle("Diana_B_4, 320 nm crop, line-levelled; same pair degraded five ways", y=1.0)
    fig.tight_layout(); fig.savefig(out / "figures" / "fig_examples.png", dpi=60); plt.close(fig)


def fig_real_stripes(D, s, out):
    """The known hole: common-mode stripes score high on T/R consistency."""
    worst = s.sort_values("bad_stripes").iloc[-1].file
    best = s.sort_values("Q").iloc[-1].file
    fig, ax = plt.subplots(2, 2, figsize=(10, 10))
    for j, f in enumerate((worst, best)):
        d = next(x for x in D if x["meta"]["file"] == f)
        row = s[s.file == f].iloc[0]
        for i, key in enumerate(("trace", "retrace")):
            z = plane_level(d[key])[:250, :250]
            lo, hi = np.percentile(z, [1, 99])
            ax[i, j].imshow(z, cmap="afmhot", vmin=lo, vmax=hi, extent=[0, 500, 500, 0])
            ax[i, j].set_xlabel("nm")
        ax[0, j].set_title(f"{f}  (trace / retrace)\nbaseline T/R={row.tr_consistency:.3f}  "
                           f"stripe badness={row.bad_stripes:.1f}\nQ={row.Q:.0f} diag={row.diagnosis}")
    fig.suptitle("Real data: stripes common to trace and retrace (left) vs best scan (right), plane-levelled")
    fig.tight_layout(); fig.savefig(out / "figures" / "fig_real_stripes.png", dpi=80); plt.close(fig)


def fig_coherence(D, s, out):
    fig, a = plt.subplots(figsize=(7, 4.5))
    for op, g in s.groupby("operator"):
        f = g.file.iloc[0]
        d = next(x for x in D if x["meta"]["file"] == f)
        from afmq.metrics import tr_consistency
        _, dx = tr_consistency(d["trace"], d["retrace"])
        k, coh, lam = tr_coherence(d["trace"], d["retrace"], dx, d["meta"]["pixel_nm"])
        a.semilogx(1 / k[1:], coh[1:], label=f"{f.replace('.nhf', '')} ({lam:.1f} nm)")
    a.axhline(.5, color="k", ls=":")
    a.set_xlabel("wavelength [nm]"); a.set_ylabel("trace/retrace coherence")
    a.invert_xaxis(); a.grid(alpha=.3); a.legend(fontsize=8)
    a.set_title("Repeatability vs length scale (first scan of each session)")
    fig.tight_layout(); fig.savefig(out / "figures" / "fig_coherence.png", dpi=130); plt.close(fig)


def main():
    data_dir, cache_dir, out = sys.argv[1], sys.argv[2], Path(sys.argv[3])
    (out / "figures").mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(out / "synthetic_metrics.csv")
    R = loso(df)
    R.to_csv(out / "synthetic_scored.csv.gz", index=False, float_format="%.5g")
    summary = summarize(R)
    fig_curves(R, out / "figures" / "fig_degradation_curves.png")
    fig_confusion(summary, out / "figures" / "fig_confusion.png")
    D = load_all(data_dir, cache_dir)
    real = df[df.kind == "clean"].copy()
    s, info = real_analysis(real, D, out)
    summary["real"] = info
    summary["baseline_reference"] = dict(median_quality=0.9415, median_shuffled=0.0098, median_noisy=0.7013)
    summary["n_real_scans"] = int(len(real))
    summary["n_synthetic_rows"] = int((df.kind != "clean").sum())
    (out / "metrics.json").write_text(json.dumps(summary, indent=1, default=float))
    fig_examples(D, out)
    fig_real_stripes(D, s, out)
    fig_coherence(D, s, out)
    print(json.dumps({m: {k: summary[m][k] for k in ("clean_Q_median", "clean_flag_fraction",
                                                       "attribution_accuracy_level>=2",
                                                       "attribution_accuracy_level>=3")}
                      for m in ("absolute", "relative")}, indent=1))
    print(json.dumps(info, indent=1, default=float))


if __name__ == "__main__":
    main()
