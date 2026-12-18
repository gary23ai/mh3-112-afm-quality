"""v3 robustness: out-of-family degradations + cluster-bootstrap confidence intervals.

usage: python src/v3_robust.py DATA_DIR CACHE_DIR RESULTS_DIR [--jobs N] [--quick] [--boot-only]
Needs RESULTS_DIR/{real_metrics.csv, synthetic_scored.csv.gz, regret_raw.csv, cheat_raw.csv, closed_loop.csv}.

Out-of-family = failure modes the detectors were NOT designed for (no indicator targets them):
  double_tip     common-mode dilation by a two-apex tip (ghost apex 8 px right / 3 px down,
                 lower by h nm; smaller h = stronger ghost)
  pink_noise     independent 1/f (power ~ 1/|k|) noise per pass, sigma = level x Sq
  creep_bow      common-mode fast-axis piezo creep x' = x + A(1-exp(-x/40 px)) plus slow-axis
                 bow z += 2 A Sq ((y-ny/2)/(ny/2))^2
  intermittent   per-pass loss of contact ("parachuting") on a fraction p of lines, segments of
                 20-100 px, along the scan direction (opposite for retrace)
"""
import json, sys, zlib, warnings
warnings.filterwarnings("ignore")
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import afmq.limits  # noqa: F401
import numpy as np
import pandas as pd
from scipy import ndimage as ndi, stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from afmq.cache import load_all
from afmq.metrics import line_level
from afmq.score import QualityScorer
from v2_cheat import rewards, REWARDS

PX = 2.0
OOF = {"double_tip": [0.6, 0.3, 0.1], "pink_noise": [0.2, 0.4, 0.8],
       "creep_bow": [2.0, 5.0, 10.0], "intermittent": [0.05, 0.15, 0.30]}


def _sq(t):
    return float(line_level(t).std())


def double_tip(t, r, h, rng):
    R = 10.0
    c = 12
    yy, xx = np.mgrid[-c:c + 1, -c:c + 1] * PX
    p1 = -(xx ** 2 + yy ** 2) / (2 * R)
    p2 = -((xx - 8 * PX) ** 2 + (yy - 3 * PX) ** 2) / (2 * R) - h
    se = np.maximum(p1, p2)

    def dil(z):
        zl = line_level(z)
        return ndi.grey_dilation(zl, structure=se, size=se.shape) + (z - zl)
    return dil(t), dil(r)


def pink(shape, rng):
    ny, nx = shape
    k = np.sqrt(np.fft.fftfreq(ny)[:, None] ** 2 + np.fft.fftfreq(nx)[None, :] ** 2)
    k[0, 0] = np.inf
    f = np.fft.fft2(rng.normal(size=shape)) / np.sqrt(k)
    z = np.real(np.fft.ifft2(f))
    return z / z.std()


def pink_noise(t, r, lv, rng):
    s = lv * _sq(t)
    return t + s * pink(t.shape, rng), r + s * pink(r.shape, rng)


def creep_bow(t, r, A, rng):
    ny, nx = t.shape
    x = np.arange(nx, dtype=float)
    xs = x + A * (1 - np.exp(-x / 40.0))  # where each recorded pixel actually sampled
    y = (np.arange(ny) - ny / 2) / (ny / 2)
    bow = 2 * A * _sq(t) * y ** 2

    def warp(z):
        return np.array([np.interp(xs, x, row) for row in z]) + bow[:, None]
    return warp(t), warp(r)


def _parachute(z, frac, rng):
    z = z.copy()
    ny, nx = z.shape
    rows = rng.choice(ny, max(1, int(frac * ny)), replace=False)
    sq = z.std()
    for i in rows:
        L = int(rng.integers(20, 100)); j0 = int(rng.integers(0, nx - L))
        seg = z[i, j0:j0 + L].copy()
        out = np.empty_like(seg); out[0] = seg[0] + 2 * sq
        for j in range(1, L):  # tip flies: max-hold, slowly falling back
            out[j] = max(seg[j], out[j - 1] - 0.05 * sq)
        z[i, j0:j0 + L] = out
    return z


def intermittent(t, r, p, rng):
    return _parachute(t, p, rng), _parachute(r[:, ::-1], p, rng)[:, ::-1]


FUN = {"double_tip": double_tip, "pink_noise": pink_noise, "creep_bow": creep_bow, "intermittent": intermittent}


def oof_scan(args):
    d, scorer = args
    f = d["meta"]["file"]
    rows = [dict(file=f, family="clean", level_idx=0, level=0.0, **rewards(d["trace"], d["retrace"], scorer))]
    for fam, levels in OOF.items():
        for li, lv in enumerate(levels, 1):
            rng = np.random.default_rng(zlib.crc32(f"{f}|{fam}|{li}".encode()))
            t, r = FUN[fam](d["trace"], d["retrace"], lv, rng)
            rows.append(dict(file=f, family=fam, level_idx=li, level=lv, **rewards(t, r, scorer)))
    return rows


# ------------------------------------------------------------- bootstrap
def boot(groups, stat, n=2000, seed=0):
    """Cluster bootstrap: groups = dict id -> DataFrame; stat(DataFrame) -> float."""
    rng = np.random.default_rng(seed)
    ids = list(groups)
    vals = []
    for _ in range(n):
        pick = rng.choice(len(ids), len(ids), replace=True)
        vals.append(stat(pd.concat([groups[ids[i]] for i in pick], ignore_index=True)))
    v = np.array(vals, float)
    return [float(np.nanpercentile(v, 2.5)), float(np.nanpercentile(v, 97.5))]


def strict_pick(g, k):
    v = g.set_index("cand")[k]
    if v.isna().all():
        return "nan"
    best = v.max()
    w = v[v >= best - 1e-9 * max(abs(best), 1e-12)].index.tolist()
    return "clean" if w == ["clean"] else ("tie" if "clean" in w else w[0])


def bootstrap_all(out, n):
    res = {}
    op = lambda f: f.split("_")[0]
    # attribution (absolute mode)
    S = pd.read_csv(out / "synthetic_scored.csv.gz")
    S = S[(S["mode"] == "absolute") & (S.kind != "clean")]
    for lvl in (2, 3):
        X = S[S.level_idx >= lvl]
        acc = lambda df: float((df.top_family == df.kind).mean())
        res[f"attribution_level>={lvl}"] = dict(
            point=acc(X),
            ci_scan=boot({f: g for f, g in X.groupby("file")}, acc, n),
            ci_session=boot({o: g for o, g in X.groupby("operator")}, acc, n))
    # regret
    rg = pd.read_csv(out / "regret_raw.csv")
    rg["operator"] = rg.file.map(op)
    reg = {}
    for k in REWARDS:
        if k not in rg:
            continue
        picks = rg.groupby("file").apply(lambda g: strict_pick(g, k)).rename("pick").reset_index()
        picks["operator"] = picks.file.map(op)
        rate = lambda df: float((df.pick == "clean").mean())
        reg[k] = dict(point=rate(picks), ci_scan=boot({f: g for f, g in picks.groupby("file")}, rate, n),
                      ci_session=boot({o: g for o, g in picks.groupby("operator")}, rate, n))
    res["regret_pick_clean"] = reg
    # cheat ratios (median over scans of reward(variant)/reward(original))
    ct = pd.read_csv(out / "cheat_raw.csv")
    base = ct[ct.variant == "none (original)"].set_index("file")
    cheat = {}
    for var, g in ct.groupby("variant", sort=False):
        if var == "none (original)":
            continue
        g = g.set_index("file")
        cheat[var] = {}
        for k in REWARDS:
            if k not in g:
                continue
            rel = (g[k] / base[k].replace(0, np.nan)).rename("rel").reset_index()
            med = lambda df: float(np.nanmedian(df.rel)) if df.rel.notna().any() else float("nan")
            cheat[var][k] = dict(point=med(rel), ci_scan=boot({f: x for f, x in rel.groupby("file")}, med, n))
    res["cheat_ratio_median"] = cheat
    # closed loop
    cl = pd.read_csv(out / "closed_loop.csv")
    fin = cl.groupby(["policy", "file", "init"]).Q.last().reset_index()
    fin["ok"] = fin.Q >= 80
    piv = fin.pivot_table(index=["file", "init"], columns="policy", values="ok").reset_index()
    diff = lambda df: float(df["diagnose"].mean() - df["random"].mean())
    res["closed_loop_success_diff"] = dict(
        point=diff(piv), ci_scan=boot({f: g for f, g in piv.groupby("file")}, diff, n),
        diagnose=float(piv["diagnose"].mean()), random=float(piv["random"].mean()))
    return res


def main():
    data_dir, cache_dir, out = sys.argv[1], sys.argv[2], Path(sys.argv[3])
    quick = "--quick" in sys.argv
    jobs = int(sys.argv[sys.argv.index("--jobs") + 1]) if "--jobs" in sys.argv else 1
    nboot = 200 if quick else 2000
    res = {}
    if "--boot-only" not in sys.argv:
        real = pd.read_csv(out / "real_metrics.csv")
        scorers = {o: QualityScorer().fit(real[real.operator != o]) for o in real.operator.unique()}
        D = load_all(data_dir, cache_dir)
        per = 1 if quick else 5
        sel = []
        for o in sorted({d["meta"]["operator"] for d in D}):
            L = [d for d in D if d["meta"]["operator"] == o]
            sel += [L[i] for i in sorted(set(np.linspace(0, len(L) - 1, per).round().astype(int)))]
        tasks = [(d, scorers[d["meta"]["operator"]]) for d in sel]
        if jobs > 1:
            from concurrent.futures import ProcessPoolExecutor
            with ProcessPoolExecutor(jobs) as ex:
                parts = list(ex.map(oof_scan, tasks))
        else:
            parts = [oof_scan(a) for a in tasks]
        df = pd.DataFrame([r for p in parts for r in p])
        df.to_csv(out / "oof_raw.csv", index=False, float_format="%.5g")
        base = df[df.family == "clean"].set_index("file")
        summ = {}
        for fam in OOF:
            g = df[df.family == fam]
            lev = []
            for li, gg in g.groupby("level_idx"):
                gg = gg.set_index("file")
                row = dict(level=float(OOF[fam][li - 1]), flagged=float((gg.diagnosis != "ok").mean()),
                           diagnoses=gg.diagnosis.value_counts().to_dict())
                for k in REWARDS:
                    row[f"{k}_ratio_median"] = float(np.nanmedian(gg[k] / base[k].replace(0, np.nan)))
                lev.append(row)
            full = pd.concat([df[df.family == "clean"], g])
            rho = {k: float(np.nanmedian([stats.spearmanr(x.level_idx, x[k])[0] for _, x in full.groupby("file")]))
                   for k in ("reward", "Q", "bits", "baseline", "frc_Q")}
            summ[fam] = dict(levels=lev, spearman_level_vs=rho)
        summ["clean_flagged"] = float((base.diagnosis != "ok").mean())
        res["out_of_family"] = summ
        # figure
        fig, ax = plt.subplots(1, 4, figsize=(20, 4.2), sharey=True)
        for a, fam in zip(ax, OOF):
            for k, c in (("baseline", "#d62728"), ("frc_Q", "#8c564b"), ("bits", "#1f77b4"), ("reward", "k")):
                ys = [100] + [100 * l[f"{k}_ratio_median"] for l in summ[fam]["levels"]]
                a.plot(range(4), ys, "o-", color=c, lw=2, label=k)
            fl = [summ["clean_flagged"]] + [l["flagged"] for l in summ[fam]["levels"]]
            a.bar(range(4), [100 * v for v in fl], color="#ff7f0e", alpha=.25, label="% flagged (any artifact)")
            a.set_xticks(range(4)); a.set_xticklabels(["0"] + [f"{v:g}" for v in OOF[fam]])
            a.set_title(f"out-of-family: {fam}"); a.grid(alpha=.3)
        ax[0].set_ylabel("% of clean (median over 20 scans)"); ax[0].legend(fontsize=8)
        fig.tight_layout(); fig.savefig(out / "figures" / "fig_out_of_family.png", dpi=110); plt.close(fig)
        print(json.dumps(summ, indent=1, default=str)[:6000], flush=True)
    res["bootstrap"] = bootstrap_all(out, nboot)
    (out / "metrics_v3_robust.json").write_text(json.dumps(res, indent=1, default=str))
    print(json.dumps(res["bootstrap"], indent=1, default=str)[:8000])


if __name__ == "__main__":
    main()
