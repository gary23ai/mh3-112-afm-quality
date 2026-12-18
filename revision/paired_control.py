"""A self-contained paired-pass opening residual for AFM tip diagnostics.

Inputs are row-major height maps in nanometers. Retrace columns must already
be reversed into nominal trace order. Lower residual implies stronger
simulated broadening. No absolute wear probability is implied.
"""
import numpy as np
from scipy.ndimage import gaussian_filter, grey_opening

def _level(z):
    x = np.linspace(-1, 1, z.shape[1])
    design = np.vander(x, 2)
    return z - (design @ np.linalg.lstsq(design, z.T, rcond=None)[0]).T

def _detail(z):
    h = z - np.median(z, axis=1, keepdims=True)
    return gaussian_filter(h, 1.0) - gaussian_filter(h, 8.0)

def paired_residual(trace, retrace, pixel_nm=2.0):
    t, r = np.asarray(trace, dtype=float), np.asarray(retrace, dtype=float)
    if t.ndim != 2 or r.shape != t.shape or min(t.shape) < 32 or pixel_nm <= 0:
        raise ValueError("Use two matched height maps and a positive pixel size.")
    if not (np.isfinite(t).all() and np.isfinite(r).all()):
        raise ValueError("Invalid height values.")
    a, b = _detail(t)[::2, 8:-8], _detail(r)[::2]
    def similarity(shift):
        c = b[:, 8+shift:r.shape[1]-8+shift]
        return 2*np.mean(a*c) / max(1.e-18, np.mean(a*a)+np.mean(c*c))
    shift = max(range(-5,6), key=similarity)
    avg = .5*(_level(t)[:,8:-8]+_level(r)[:,8+shift:r.shape[1]-8+shift])
    smooth = gaussian_filter(avg, .7)
    sigma = smooth.std()
    if sigma < 1.e-12:
        raise ValueError("Insufficient height variation.")
    radius = min(30,max(1,int(np.ceil(np.sqrt(2*10*6*sigma)/pixel_nm))))
    y,x = np.mgrid[-radius:radius+1, -radius:radius+1]*pixel_nm
    parabola = -(x*x+y*y)/20.
    opened = grey_opening(smooth, structure=parabola)
    return float(np.sqrt(np.mean((smooth-opened)**2))/sigma), int(shift)
