"""Compute raw metrics for real pairs and controlled degradations of each.

Single process by design (shared-laptop rule).  Real scans are always all
scored; --per-session N restricts the *degradations* to N scans per session; the full run (all 40 scans x 5 artifacts x 5 levels,
1040 evaluations, ~10 min on 2 cores) is listed in REMOTE_JOBS.md.

usage: python -I src/sweep.py DATA_DIR CACHE_DIR OUT_DIR [--per-session N] [--tag NAME]
Writes OUT_DIR/real_metrics{tag}.csv and OUT_DIR/synthetic_metrics{tag}.csv.
"""
import argparse, sys, time, zlib
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import afmq.limits  # noqa: F401  (must precede numpy)
import numpy as np
import pandas as pd
from afmq.cache import load_all
from afmq.metrics import compute_all
from afmq.degrade import degrade, LEVELS


def evaluate(d, kind, li):
    meta = d["meta"]
    rng = np.random.default_rng(zlib.crc32(f"{meta['file']}|{kind}|{li}".encode()))
    if kind == "clean":
        t, r, level = d["trace"], d["retrace"], 0.0
    else:
        level = LEVELS[kind][li]
        t, r = degrade(d["trace"], d["retrace"], kind, level, rng, meta["pixel_nm"])
    m = compute_all(t, r, meta["pixel_nm"])
    m.update(file=meta["file"], operator=meta["operator"], kind=kind, level_idx=li, level=level)
    return m


def _eval_star(j):
    return evaluate(*j)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("data_dir"); ap.add_argument("cache_dir"); ap.add_argument("out_dir")
    ap.add_argument("--per-session", type=int, default=0, help="0 = all scans")
    ap.add_argument("--tag", default="")
    ap.add_argument("--jobs", type=int, default=1, help="worker processes (Colab only; keep 1 on laptops)")
    a = ap.parse_args()
    out = Path(a.out_dir); out.mkdir(parents=True, exist_ok=True)
    D_all = D = load_all(a.data_dir, a.cache_dir)
    if a.per_session:
        keep, seen = [], {}
        for d in D:  # evenly spaced scans within each session
            seen.setdefault(d["meta"]["operator"], []).append(d)
        for op, L in seen.items():
            idx = np.linspace(0, len(L) - 1, a.per_session).round().astype(int)
            keep += [L[i] for i in sorted(set(idx))]
        D = keep
    jobs = [(d, "clean", 0) for d in D_all]  # real scans: always all (cheap)
    jobs += [(d, k, li) for d in D for k in LEVELS for li in range(1, len(LEVELS[k]))]
    rows, t0 = [], time.time()
    if a.jobs > 1:
        from concurrent.futures import ProcessPoolExecutor
        with ProcessPoolExecutor(a.jobs) as ex:
            rows = list(ex.map(_eval_star, jobs, chunksize=8))
    else:
        for n, j in enumerate(jobs, 1):
            rows.append(evaluate(*j))
            if n % 25 == 0:
                print(f"{n}/{len(jobs)} {time.time() - t0:.0f}s", flush=True)
    df = pd.DataFrame(rows)
    df[df.kind == "clean"].to_csv(out / f"real_metrics{a.tag}.csv", index=False)
    df.to_csv(out / f"synthetic_metrics{a.tag}.csv", index=False)
    print("wrote", len(df), "rows in", round(time.time() - t0), "s")


if __name__ == "__main__":
    main()
