"""Controlled, physically motivated degradations of a real trace/retrace pair.

Each function takes aligned (trace, retrace) in nm and a severity level and
returns a new pair.  Artifacts that originate in the sample/tip/scanner state
(stripes from tip jumps, tip blunting, lateral drift) are applied *identically*
to both passes (common mode); artifacts that originate in the measurement
(noise) are independent; feedback ringing follows the scan direction, so it is
mirrored between trace (left->right) and retrace (right->left).
"""
import numpy as np
from scipy import ndimage as ndi
from scipy.signal import lfilter
from .metrics import line_level, paraboloid

ARTIFACTS = ("noise", "stripes", "tip", "drift", "ringing")

# severity ladders (level 0 = untouched); units documented per function
LEVELS = {
    "noise": [0.0, 0.1, 0.2, 0.4, 0.8, 1.6],      # sigma / Sq
    "stripes": [0.0, 0.5, 1.0, 2.0, 4.0, 8.0],    # jump amplitude / Sq
    "tip": [0.0, 5.0, 10.0, 20.0, 40.0, 80.0],    # apex radius, nm
    "drift": [0.0, 0.025, 0.05, 0.1, 0.2, 0.4],   # lateral drift, px / line
    "ringing": [0.0, 0.25, 0.5, 1.0, 2.0, 4.0],   # ringing gain (dimensionless)
}


def _sq(t):
    return float(line_level(t).std())


def noise_sigma(t, r):
    """Measurement noise estimate from the pair: var(T-R) = 2 sigma_n^2."""
    return float(np.std(line_level(t) - line_level(r)) / np.sqrt(2))


def add_noise(t, r, level, rng):
    s = level * _sq(t)
    return t + rng.normal(0, s, t.shape), r + rng.normal(0, s, r.shape)


def add_stripes(t, r, level, rng, frac=0.04, n_streaks=25):
    """Common-mode line jumps (tip pick-up/jump): whole-line offsets on ~4% of
    lines plus partial-line streaks, identical in trace and retrace."""
    if level == 0:
        return t.copy(), r.copy()
    a = level * _sq(t)
    ny, nx = t.shape
    off = np.zeros_like(t)
    rows = rng.choice(ny, max(1, int(frac * ny)), replace=False)
    off[rows] += a * rng.choice([-1, 1], len(rows))[:, None]
    for _ in range(n_streaks):
        i = rng.integers(ny)
        L = rng.integers(20, 150)
        j = rng.integers(0, nx - L)
        off[i, j:j + L] += a * rng.choice([-1, 1])
    return t + off, r + off


def dilate_tip(z, radius_nm, pixel_nm=2.0):
    """Grey-scale dilation by a paraboloid apex: the image a blunt tip records."""
    zl = line_level(z)
    trend = z - zl
    se = paraboloid(radius_nm, pixel_nm, 8 * zl.std())
    return ndi.grey_dilation(zl, structure=se, size=se.shape) + trend


def blunt_tip(t, r, level, rng, pixel_nm=2.0):
    """Tip convolution (grey dilation) of both passes.  The recorded images
    already contain the real tip and noise; dilating them is the standard
    'what would a blunter tip have recorded' surrogate."""
    if level == 0:
        return t.copy(), r.copy()
    return dilate_tip(t, level, pixel_nm), dilate_tip(r, level, pixel_nm)


def _shift_rows(z, shifts):
    nx = z.shape[1]
    k = np.fft.rfftfreq(nx)
    pad = np.pad(z, ((0, 0), (nx // 2, nx // 2)), mode="reflect")
    kp = np.fft.rfftfreq(pad.shape[1])
    F = np.fft.rfft(pad, axis=1) * np.exp(-2j * np.pi * kp[None, :] * shifts[:, None])
    out = np.fft.irfft(F, n=pad.shape[1], axis=1)
    return out[:, nx // 2: nx // 2 + nx]


def add_drift(t, r, level, rng):
    """Common-mode lateral thermal drift: shear of `level` px per line with a
    20% decelerating component (thermal settling), identical in both passes."""
    if level == 0:
        return t.copy(), r.copy()
    ny = t.shape[0]
    i = np.arange(ny, dtype=float)
    sx = level * (i - 0.2 * i ** 2 / (2 * ny))
    sx -= sx.mean()
    return _shift_rows(t, sx), _shift_rows(r, sx)


def _ring_kernel(gain, period=8.0, tau=6.0, n=48):
    j = np.arange(n, dtype=float)
    return gain * np.exp(-j / tau) * np.sin(2 * np.pi * j / period)


def add_ringing(t, r, level, rng):
    """Under-damped z feedback: response to topography slope rings along the
    scan direction (causal in +x for trace, in -x for retrace)."""
    if level == 0:
        return t.copy(), r.copy()
    h = _ring_kernel(level)

    def ring(z):
        d = np.diff(z, axis=1, prepend=z[:, :1])
        return z + lfilter(h, [1.0], d, axis=1)

    return ring(t), ring(r[:, ::-1])[:, ::-1]


def degrade(t, r, kind, level, rng, pixel_nm=2.0):
    if kind == "noise":
        return add_noise(t, r, level, rng)
    if kind == "stripes":
        return add_stripes(t, r, level, rng)
    if kind == "tip":
        return blunt_tip(t, r, level, rng, pixel_nm)
    if kind == "drift":
        return add_drift(t, r, level, rng)
    if kind == "ringing":
        return add_ringing(t, r, level, rng)
    raise ValueError(kind)
