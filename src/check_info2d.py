"""Tiny sanity check of the 2-D reproducible-information score (2 scans)."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import afmq.limits  # noqa
import numpy as np
from scipy import ndimage as ndi
from afmq.cache import load_all
from afmq.metrics import reproducible_info_2d, reproducible_info, tr_consistency
D = load_all(sys.argv[1], sys.argv[2])
rng = np.random.default_rng(0)
for d in (D[0], D[30]):
    t, r = d["trace"], d["retrace"]
    _, dx = tr_consistency(t, r)
    for name, (a, b) in {"orig": (t, r), "blur1": (ndi.gaussian_filter(t, 1), ndi.gaussian_filter(r, 1)),
                         "blur2": (ndi.gaussian_filter(t, 2), ndi.gaussian_filter(r, 2)),
                         "blur3": (ndi.gaussian_filter(t, 3), ndi.gaussian_filter(r, 3)),
                         "x3": (3 * t, 3 * r),
                         "copy": (t, t.copy()),
                         "oneline": (np.repeat(t[250:251], 500, 0), np.repeat(r[250:251], 500, 0)),
                         "noise": (t + rng.normal(0, .1, t.shape), r + rng.normal(0, .1, t.shape))}.items():
        i2 = reproducible_info_2d(a, b, dx); i1 = reproducible_info(a, b, dx)
        print(d["meta"]["file"], name, round(i2["info2d_bits"], 1), round(i2["info2d_bits_fine"], 1),
              round(i1["info_bits"], 1), tr_consistency(a, b)[0].__round__(3), flush=True)
