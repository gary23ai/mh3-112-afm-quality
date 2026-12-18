"""v4: scanner-geometry (bow + creep) and contact-loss families, v3 vs v4 scorer.

usage: python src/v4_geometry.py DATA_DIR CACHE_DIR OUT_DIR [--jobs N]

All 40 real scans -> raw metrics (incl. the new creep_idx / contact_frac; z_bow existed but was
unused).  LOSO scorers per operator for both the v3 family set and FAMILIES_V4 (= v3 + bow + contact).
On the same 20 scans as v3_robust (5 per session):
  in-family degradations (noise/stripes/tip/drift/ringing, all levels) -> does v4 break the
  original attribution?  and the out-of-family set (double tip, 1/f, creep_bow, intermittent).
Writes v4_raw.csv, metrics_v4_geometry.json, figures/fig_v4_geometry.png.
"""
import json, sys, zlib, warnings
warnings.filterwarnings("ignore")
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import afmq.limits  # noqa: F401
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from afmq.cache import load_all
from afmq.metrics import compute_all
from afmq.score import QualityScorer, FAMILIES, FAMILIES_V4
from afmq.degrade import degrade, LEVELS, ARTIFACTS
from v3_robust import OOF, FUN, boot

PX = 2.0
EXPECT = {"creep_bow": "bow", "intermittent": "contact", "double_tip": "tip", "pink_noise": "noise"}


def real_row(d):
    m = compute_all(d["trace"], d["retrace"], PX)
    m.update(file=d["meta"]["file"], operator=d["meta"]["operator"])
    return m


def scan_rows(d):
    f = d["meta"]["file"]
    rows = [dict(file=f, operator=d["meta"]["operator"], set="clean", family="clean", level_idx=0, level=0.0,
                 **compute_all(d["trace"], d["retrace"], PX))]
    for k in ARTIFACTS:
        for li, lv in enumerate(LEVELS[k][1:], 1):
            rng = np.random.default_rng(zlib.crc32(f"{f}|{k}|{li}|v4".encode()))
            t, r = degrade(d["trace"], d["retrace"], k, lv, rng)
            rows.append(dict(file=f, operator=d["meta"]["operator"], set="in", family=k, level_idx=li, level=lv,
                             **compute_all(t, r, PX)))
    for fam, levels in OOF.items():
        for li, lv in enumerate(levels, 1):
            rng = np.random.default_rng(zlib.crc32(f"{f}|{fam}|{li}".encode()))  # same seeds as v3_robust
            t, r = FUN[fam](d["trace"], d["retrace"], lv, rng)
            rows.append(dict(file=f, operator=d["meta"]["operator"], set="oof", family=fam, level_idx=li, level=lv,
                             **compute_all(t, r, PX)))
    return rows


REL = ("z_bow",)  # metrics referenced to the scan's own session (other scans of that session)


def hybrid_scorer(real, f, fams, rel=()):
    """Absolute LOSO reference (other sessions) for every indicator, except `rel` metrics, whose
    median comes from the *same* session's other scans (scan f excluded) and whose scale is the
    pooled within-session MAD of the other sessions.  Slow-axis bow is a property of the
    session (thermal state, sample mount), so it is judged against that session's normal."""
    o = real.loc[real.file == f, "operator"].iloc[0]
    other = real[real.operator != o]
    sc = QualityScorer(families=fams).fit(other)
    for m in rel:
        same = real[(real.operator == o) & (real.file != f)][m]
        dev = other[m] - other.groupby("operator")[m].transform("median")
        mad = float(1.4826 * np.median(np.abs(dev)))
        floor = sc.ref[m]["floor"]
        sc.ref[m] = dict(median=float(np.median(same)), scale=max(mad, floor), mad=mad, floor=floor)
    return sc


def pmap(fn, xs, jobs):
    if jobs > 1:
        from concurrent.futures import ProcessPoolExecutor
        with ProcessPoolExecutor(jobs) as ex:
            return list(ex.map(fn, xs))
    return [fn(x) for x in xs]


def main():
    data_dir, cache_dir, out = sys.argv[1], sys.argv[2], Path(sys.argv[3])
    jobs = int(sys.argv[sys.argv.index("--jobs") + 1]) if "--jobs" in sys.argv else 1
    (out / "figures").mkdir(parents=True, exist_ok=True)
    D = load_all(data_dir, cache_dir)
    real = pd.DataFrame(pmap(real_row, D, jobs))
    real.to_csv(out / "real_metrics_v4.csv", index=False, float_format="%.6g")
    per = None if "--all" in sys.argv else 5
    sel = []
    for o in sorted({d["meta"]["operator"] for d in D}):
        L = [d for d in D if d["meta"]["operator"] == o]
        idx = range(len(L)) if per is None else sorted(set(np.linspace(0, len(L) - 1, per).round().astype(int)))
        sel += [L[i] for i in idx]
    df = pd.DataFrame([r for p in pmap(scan_rows, sel, jobs) for r in p])
    nb = 2000 if "--all" in sys.argv else 500

    VARIANTS = (("v3", FAMILIES, ()), ("v4", FAMILIES_V4, ()), ("v4r", FAMILIES_V4, REL))
    A = df.copy()
    real_diag = {}
    for name, fams, rel in VARIANTS:
        parts, rparts = [], []
        for f, g in df.groupby("file"):
            sc = hybrid_scorer(real, f, fams, rel)
            s = sc.score(g.reset_index(drop=True))
            s = s[["Q", "diagnosis", "top_family"] + [f"bad_{x}" for x in fams]]
            s.index = g.index
            parts.append(s)
        for f, g in real.groupby("file"):
            rparts.append(hybrid_scorer(real, f, fams, rel).score(g.reset_index(drop=True)))
        s = pd.concat(parts).add_prefix(f"{name}_")
        A = A.join(s)
        real_diag[name] = pd.concat(rparts).diagnosis.value_counts().to_dict()
    keep = ["file", "operator", "set", "family", "level_idx", "level", "z_bow", "creep_idx", "contact_frac",
            "stripe_ratio_cm", "streak_frac_cm", "info2d_bits"] + [c for c in A.columns if c.startswith(("v3_", "v4_", "v4r_"))]
    A[keep].to_csv(out / "v4_raw.csv", index=False, float_format="%.5g")

    res = {"n_scans": len(sel), "real_scans": real_diag,
           "rel_metrics": list(REL),
           "real_new_metric_quantiles": {m: [float(real[m].quantile(q)) for q in (0.1, 0.5, 0.9)]
                                         for m in ("z_bow", "creep_idx", "contact_frac")}}
    for name, _, _ in VARIANTS:
        clean = A[A.family == "clean"]
        fl = lambda d: float((d[f"{name}_diagnosis"] != "ok").mean())
        r = dict(clean_flagged=fl(clean),
                 clean_flagged_ci_scan=boot({f: g for f, g in clean.groupby("file")}, fl, nb))
        X = A[(A.set == "in")]
        for lvl in (2, 3):
            Y = X[X.level_idx >= lvl]
            acc = lambda d: float((d[f"{name}_top_family"] == d.family).mean())
            r[f"in_family_attr>={lvl}"] = acc(Y)
            r[f"in_family_attr>={lvl}_ci_scan"] = boot({f: g for f, g in Y.groupby("file")}, acc, nb)
            r[f"in_family_attr>={lvl}_ci_session"] = boot({o: g for o, g in Y.groupby("operator")}, acc, nb)
        Y = X[X.level_idx >= 3]
        r["confusion>=3"] = pd.crosstab(Y.family, Y[f"{name}_top_family"]).to_dict()
        oof = {}
        for fam in OOF:
            lev = []
            for li, g in A[A.family == fam].groupby("level_idx"):
                cor = lambda d: float((d[f"{name}_diagnosis"] == EXPECT[fam]).mean())
                lev.append(dict(level=float(OOF[fam][li - 1]), flagged=float((g[f"{name}_diagnosis"] != "ok").mean()),
                                diagnoses=g[f"{name}_diagnosis"].value_counts().to_dict(),
                                correct=cor(g), correct_ci_scan=boot({f: x for f, x in g.groupby("file")}, cor, min(nb, 500)),
                                Q_median=float(g[f"{name}_Q"].median())))
            oof[fam] = lev
        r["oof"] = oof
        res[name] = r
    (out / "metrics_v4_geometry.json").write_text(json.dumps(res, indent=1, default=str))
    print(json.dumps({k: v for k, v in res.items()}, indent=1, default=str)[:12000], flush=True)

    # figure: flagged + correct-diagnosis rate, v3 vs v4, per OOF family and level
    fig, ax = plt.subplots(1, 4, figsize=(18, 3.8), sharey=True)
    for a, fam in zip(ax, OOF):
        x = np.arange(4)
        for off, name, c in ((-0.27, "v3", "#9e9e9e"), (0.0, "v4", "#9ecae1"), (0.27, "v4r", "#1f77b4")):
            fl = [res[name]["clean_flagged"]] + [l["flagged"] for l in res[name]["oof"][fam]]
            cr = [0] + [l["correct"] for l in res[name]["oof"][fam]]
            a.bar(x + off, [100 * v for v in fl], 0.26, color=c, alpha=0.35, label=f"{name} flagged")
            a.bar(x + off, [100 * v for v in cr], 0.26, color=c, label=f"{name} correct")
        a.set_xticks(x); a.set_xticklabels(["clean"] + [f"{v:g}" for v in OOF[fam]])
        a.set_title(fam); a.grid(alpha=.3, axis="y")
    ax[0].set_ylabel(f"% of {len(sel)} scans"); ax[0].legend(fontsize=7)
    fig.suptitle("Out-of-family detection / correct diagnosis: v3, v4, v4r (session-relative bow reference)", fontsize=11)
    fig.tight_layout(); fig.savefig(out / "figures" / "fig_v4_geometry.png", dpi=120); plt.close(fig)


if __name__ == "__main__":
    main()
