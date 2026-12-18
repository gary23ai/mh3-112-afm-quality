"""Cache trace/retrace/error arrays as .npz (derived numeric data only, outside git)."""
import json
from pathlib import Path
import numpy as np
from .io import read_nhf, list_files


def load_all(data_dir, cache_dir):
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    out = []
    for p in list_files(data_dir):
        c = cache_dir / (p.stem + ".npz")
        if not c.exists():
            d = read_nhf(p)
            np.savez_compressed(c, trace=d["trace"], retrace=d["retrace"],
                                err_trace=d["err_trace"], err_retrace=d["err_retrace"],
                                meta=json.dumps(d["meta"]))
        z = np.load(c, allow_pickle=False)
        out.append(dict(trace=z["trace"], retrace=z["retrace"], err_trace=z["err_trace"],
                        err_retrace=z["err_retrace"], meta=json.loads(str(z["meta"]))))
    return out
