"""Blind tip reconstruction (Villarrubia, J. Res. NIST 102, 425 (1997)).

An AFM image I is the dilation of the surface S by the reflected tip P:
I = S (+) P.  Without knowing S, every image summit constrains the tip: the
tip can be no sharper than... more precisely, no *blunter* than the sharpest
image feature allows.  Starting from a maximally blunt (flat) tip, the
erosion-based refinement

    P(u) <- min( P(u),  max_{v : I(x)-I(x-v) <= P(v)} [ I(x+u-v) - I(x) + P(v) ] + thr )

applied at image points x converges to the *sharpest tip consistent with the
image*, i.e. an upper bound on the true tip (true tip is equal or sharper).
`thr` (~noise) stops noise spikes from carving the estimate.

Vectorised over a set of image summits, iterated to convergence.
Lateral unit = pixel; heights in nm.  Output P <= 0 with apex P(0)=0.
"""
import numpy as np
from scipy import ndimage as ndi
from .metrics import line_level


def _summits(z, half, n_points):
    """Local maxima, ranked by prominence over their neighbourhood mean."""
    w = 2 * half + 1
    mx = z == ndi.maximum_filter(z, size=w)
    m = 2 * (2 * half)  # need +-2*half context around each point
    mx[:m] = mx[-m:] = False
    mx[:, :m] = mx[:, -m:] = False
    ys, xs = np.nonzero(mx)
    prom = z[ys, xs] - ndi.uniform_filter(z, size=w)[ys, xs]
    order = np.argsort(prom)[::-1][:n_points]
    return ys[order], xs[order]


def blind_tip(z, size=11, thr=0.0, n_points=4000, max_iter=30, q=0.01):
    """Return (tip P [size x size] in nm, iterations used).

    Robust variant: instead of the minimum over all summits (which, with noise,
    picks the most negative noise excursion and over-sharpens the tip), use the
    q-quantile over summits (q=0 recovers the classic algorithm).
    """
    c = size // 2
    c2 = 2 * c
    ys, xs = _summits(z, c, n_points)
    # neighbourhood heights relative to the summit, offsets in [-2c, 2c]^2
    oy, ox = np.mgrid[-c2:c2 + 1, -c2:c2 + 1]
    N = z[ys[:, None, None] + oy[None], xs[:, None, None] + ox[None]] - z[ys, xs][:, None, None]
    P = np.zeros((size, size))
    for it in range(max_iter):
        dil = np.full((len(ys), size, size), -np.inf)
        for vy in range(-c, c + 1):
            for vx in range(-c, c + 1):
                pv = P[vy + c, vx + c]
                valid = N[:, c2 - vy, c2 - vx] >= -pv          # I(x)-I(x-v) <= P(v)
                if not valid.any():
                    continue
                patch = N[:, c2 - vy - c: c2 - vy + c + 1, c2 - vx - c: c2 - vx + c + 1] + pv
                np.maximum(dil, np.where(valid[:, None, None], patch, -np.inf), out=dil)
        cand = (dil.min(0) if q <= 0 else np.quantile(dil, q, axis=0)) + thr
        newP = np.minimum(P, cand)
        newP[c, c] = 0.0
        if np.allclose(newP, P, atol=1e-6):
            P = newP
            break
        P = newP
    return P, it + 1


def tip_descriptors(P, pixel_nm, depth_nm=0.5, fit_px=2.0):
    """Apex radius from a paraboloid fit within `fit_px`, and tip width at depth."""
    c = P.shape[0] // 2
    yy, xx = np.mgrid[-c:c + 1, -c:c + 1]
    r2 = (xx ** 2 + yy ** 2) * pixel_nm ** 2
    m = (r2 > 0) & (r2 <= (fit_px * pixel_nm) ** 2)
    a = float((P[m] * r2[m]).sum() / (r2[m] ** 2).sum())  # P ~ a r^2, a<0
    R = -1.0 / (2 * a) if a < 0 else np.inf
    area = (P >= -depth_nm).sum() * pixel_nm ** 2
    w = 2 * np.sqrt(area / np.pi)
    return float(R), float(w)


def blind_tip_metrics(t, r, pixel_nm=2.0, dx=0, size=11, n_points=4000):
    """Blind-tip estimate from the T/R average (noise / sqrt 2), threshold = its noise."""
    a = line_level(t)
    b = np.roll(line_level(r), -dx, axis=1)
    s = 0.5 * (a + b)
    hp = lambda x: x - ndi.gaussian_filter(x, 2.0)
    sigma_avg = float(np.std(hp(a) - hp(b)) / 2.0)  # noise of the average
    P, it = blind_tip(s[:, 8:-8], size=size, thr=sigma_avg, n_points=n_points)
    R, w = tip_descriptors(P, pixel_nm)
    return dict(r_blind_nm=min(R, 1e4), w_blind_nm=w, blind_thr_nm=sigma_avg, blind_iter=it), P
