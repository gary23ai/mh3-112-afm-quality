"""Read Nanosurf NHF (HDF5) trace/retrace pairs. Pure h5py, no code execution from data."""
from pathlib import Path
import re
import h5py
import numpy as np

SIGNALS = ("Topography", "Position X", "Z-Controller In")


def _signal(group, name):
    hits = [v for v in group.values() if v.attrs.get("signal_name") == name]
    if len(hits) != 1:
        raise KeyError(f"{name}: {len(hits)} datasets")
    shape = tuple(int(s) for s in np.asarray(group.attrs["rect_axis_size"]).ravel())
    raw = hits[0][()].astype(np.float64)
    attrs = hits[0].attrs
    if raw.dtype != np.float64 or attrs.get("signal_datatype") == "int32":
        pass
    if attrs.get("signal_datatype") == "int32":
        lo, hi = float(attrs["signal_calibration_min"]), float(attrs["signal_calibration_max"])
        imin, imax = -(2 ** 31), 2 ** 31 - 1
        raw = lo + (raw - imin) * (hi - lo) / (imax - imin)
    return raw.reshape(shape)


def read_nhf(path):
    """Return dict(trace, retrace [nm, x aligned left->right], err_trace, err_retrace [V], meta)."""
    path = Path(path)
    out = {}
    with h5py.File(path, "r") as f:
        g = f["group_0000"]
        meta = {k: (v.decode() if isinstance(v, bytes) else v) for k, v in g.attrs.items()}
        for tag, key in (("trace", "subgroup_0000"), ("retrace", "subgroup_0001")):
            sg = g[key]
            z = _signal(sg, "Topography") * 1e9
            x = _signal(sg, "Position X")
            try:
                e = _signal(sg, "Z-Controller In")
            except KeyError:
                e = None
            if np.median(x[:, -1] - x[:, 0]) < 0:  # retrace stored right->left
                z = z[:, ::-1]
                e = None if e is None else e[:, ::-1]
            if not np.isfinite(z).all():
                raise ValueError(f"non-finite topography in {path.name}")
            out[tag] = z
            out["err_" + tag] = e
    rng = np.asarray(meta.get("rect_axis_range", [1e-6, 1e-6]), dtype=float).ravel()
    m = re.match(r"([A-Za-z]+)_([A-Z])_(\d+)", path.stem)
    out["meta"] = dict(
        file=path.name,
        operator=m.group(1) if m else "",
        file_letter=m.group(2) if m else "",
        index=int(m.group(3)) if m else -1,
        created=str(meta.get("created", "")),
        item_name=str(meta.get("item_name", "")),
        pixel_nm=float(rng[0]) * 1e9 / out["trace"].shape[1],
        line_rate_hz=float(meta.get("scan_line_rate", np.nan)),
        setpoint_V=float(meta.get("z_ctrl_setpoint_value", np.nan)),
        i_gain=_gain(meta.get("z_ctrl_pid_gains", "")),
    )
    return out


def _gain(s):
    """z_ctrl_pid_gains is stored as '[P I D]'; return I (NaN if unparsable)."""
    try:
        return float(str(s).strip("[] \n").split()[1])
    except (IndexError, ValueError):
        return float("nan")


def list_files(data_dir):
    files = sorted(Path(data_dir).glob("*.nhf"))
    if not files:
        raise FileNotFoundError(f"no .nhf in {data_dir}")
    return files
