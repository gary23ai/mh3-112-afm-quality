"""Interpretable AFM quality metrics for a trace/retrace pair.

Conventions: images are (rows=slow axis y, cols=fast axis x), heights in nm,
trace and retrace already aligned so column j is the same nominal x position.
Every metric is a physically motivated scalar; `compute_all` returns a flat dict.
"""
import numpy as np
from scipy import ndimage as ndi


# ---------------------------------------------------------------- leveling
def plane_level(z):
    """Subtract a least-squares plane (keeps row-to-row offsets, i.e. stripes)."""
    ny, nx = z.shape
    yy, xx = np.mgrid[:ny, :nx]
    A = np.c_[np.ones(z.size), xx.ravel(), yy.ravel()]
    c, *_ = np.linalg.lstsq(A, z.ravel(), rcond=None)
    return z - (A @ c).reshape(z.shape)


def line_level(z, order=1):
    """Per-scan-line polynomial removal (standard AFM flattening)."""
    nx = z.shape[1]
    x = np.linspace(-1, 1, nx)
    V = np.vander(x, order + 1)
    coef, *_ = np.linalg.lstsq(V, z.T, rcond=None)
    return z - (V @ coef).T


def detail(z, lo=1.0, hi=8.0):
    """Band-pass detail (teammate baseline definition)."""
    z = z - np.median(z, axis=1, keepdims=True)
    return ndi.gaussian_filter(z, lo) - ndi.gaussian_filter(z, hi)


# ------------------------------------------------- trace/retrace agreement
def _shift_cols(a, dx):
    return np.roll(a, -dx, axis=1)


def best_shift(a, b, max_shift=5, rows=slice(0, None, 2)):
    """Integer fast-axis lag of b vs a that maximises agreement on `rows`."""
    def s(dx):
        x = a[rows, 8:-8]
        y = b[rows, 8 + dx: b.shape[1] - 8 + dx]
        return float(2 * (x * y).mean() / max(1e-18, (x * x + y * y).mean()))
    return max(range(-max_shift, max_shift + 1), key=s)


def tr_consistency(t, r, max_shift=5):
    """Baseline score: 2<a,b>/(|a|^2+|b|^2) on odd rows, lag fitted on even rows."""
    a, b = detail(t), detail(r)
    dx = best_shift(a, b, max_shift)
    x = a[1::2, 8:-8]
    y = b[1::2, 8 + dx: b.shape[1] - 8 + dx]
    return float(2 * (x * y).mean() / max(1e-18, (x * x + y * y).mean())), dx


def tr_snr_db(t, r, dx=0):
    """Repeatable-signal / non-repeatable-noise power ratio from T+R and T-R.

    With T=s+n1, R=s+n2 (independent equal-variance noise):
    var(T-R)=2 sn^2, var(T+R)=4 ss^2+2 sn^2  ->  ss^2/sn^2 = (v+ - v-)/(2 v-).
    """
    a = line_level(t)[:, 8:-8]
    b = line_level(r)
    b = b[:, 8 + dx: b.shape[1] - 8 + dx]
    vp, vm = np.var(a + b), np.var(a - b)
    snr = max((vp - vm) / (2 * vm), 1e-4)
    return float(10 * np.log10(snr))


def tr_coherence(t, r, dx=0, pixel_nm=1.0, thresh=0.5):
    """Fast-axis magnitude-squared coherence between trace and retrace.

    Returns (k [1/nm], coherence(k), resolved wavelength in nm = 1/k where the
    coherence first drops below `thresh`).  This is the smallest lateral scale
    that is reproduced between the two passes, i.e. an effective resolution.
    """
    a = line_level(t)[:, 8:-8]
    b = line_level(r)
    b = b[:, 8 + dx: b.shape[1] - 8 + dx]
    w = np.hanning(a.shape[1])
    A = np.fft.rfft(a * w, axis=1)
    B = np.fft.rfft(b * w, axis=1)
    sab = (A * B.conj()).mean(0)
    coh = np.abs(sab) ** 2 / ((np.abs(A) ** 2).mean(0) * (np.abs(B) ** 2).mean(0) + 1e-30)
    k = np.fft.rfftfreq(a.shape[1], d=pixel_nm)
    coh_s = ndi.uniform_filter1d(coh, 5)
    below = np.where((coh_s < thresh) & (k * pixel_nm >= 1 / 32))[0]
    kc = k[below[0]] if len(below) else k[-1]
    return k, coh, float(1.0 / max(kc, 1e-9))


def reproducible_info(t, r, dx=0, pixel_nm=1.0, null_gap=25, snr_cap=1000.0,
                      kmin_px=1 / 64, kfine_px=1 / 16):
    """Reproducible surface information from trace/retrace coherence.

    Per fast-axis spatial frequency k, the magnitude-squared coherence g2(k)
    between trace and retrace (averaged over lines) is corrected with a null
    built from *mismatched* line pairs (trace line i vs retrace line i+gap):
    g2c = (g2 - g2null)/(1 - g2null).  This removes finite-sample bias and any
    pattern shared by all lines (scanner bow, repeated/copied lines, periodic
    pick-up).  With T=S+N1, R=S+N2 and equal noise, sqrt(g2)=S/(S+N), so
    SNR(k)=g/(1-g).  Information per line = sum_k log2(1+SNR(k)) (Shannon).

    Coherence is invariant to any invertible linear filter applied identically
    to a channel and to rescaling, so post-hoc smoothing cannot raise it.
    Returns bits/line (k >= kmin), fine-detail bits (k >= kfine, i.e.
    wavelengths <= 16 px), the uncorrected value, the fraction of bins with
    SNR > 1, and an identical-pass flag (T-R power < 1e-6 of T+R power).
    """
    a = line_level(t)[:, 8:-8]
    b = line_level(r)
    b = b[:, 8 + dx: b.shape[1] - 8 + dx]
    vp, vm = np.var(a + b), np.var(a - b)
    identical = bool(vm < 1e-6 * max(vp, 1e-30))
    if vp < 1e-20:  # constant image: no information
        return dict(info_bits=0.0, info_bits_fine=0.0, info_bits_raw=0.0, frac_snr_gt1=0.0,
                    identical_passes=identical, constant_image=True)
    w = np.hanning(a.shape[1])
    A = np.fft.rfft(a * w, axis=1)
    B = np.fft.rfft(b * w, axis=1)

    def msc(X, Y):
        sxy = (X * Y.conj()).mean(0)
        return np.abs(sxy) ** 2 / ((np.abs(X) ** 2).mean(0) * (np.abs(Y) ** 2).mean(0) + 1e-30)

    g2 = msc(A, B)
    g2n = msc(A[:-null_gap], B[null_gap:])
    g2c = np.clip((g2 - g2n) / np.maximum(1 - g2n, 1e-9), 0, 1 - 1e-12)
    g = np.sqrt(g2c)
    snr = np.minimum(g / (1 - g), snr_cap)
    graw = np.sqrt(np.clip(g2, 0, 1 - 1e-12))
    snr_raw = np.minimum(graw / (1 - graw), snr_cap)
    kpx = np.fft.rfftfreq(a.shape[1])
    band, fine = kpx >= kmin_px, kpx >= kfine_px
    bits = np.log2(1 + snr)
    return dict(info_bits=float(bits[band].sum()), info_bits_fine=float(bits[fine].sum()),
                info_bits_raw=float(np.log2(1 + snr_raw)[band].sum()),
                frac_snr_gt1=float((snr[band] > 1).mean()),
                identical_passes=identical, constant_image=False)


def reproducible_info_2d(t, r, dx=0, tile=60, kmin_px=1 / 30, kfine_px=1 / 8, snr_cap=1000.0,
                         null_rows=25, floor=1e-4):
    """2-D reproducible information (the headline score), bits per 100x100 px.

    Coherence per 2-D spatial frequency (kx, ky) from trace/retrace
    cross-spectra averaged over Hann-windowed tiles.  True coherence is
    invariant to any 2-D linear filter applied to both passes; three estimator
    safeguards keep that true in practice:
      * both passes are pre-whitened with the same discrete Laplacian (reduces
        window leakage from the strong low-k signal into weak high-k bins);
      * a bin counts only if its power in both passes exceeds `floor` x the
        99th-percentile bin power (heavy smoothing can only REMOVE bins);
      * null = trace vs retrace shifted by `null_rows` lines, which removes
        finite-sample bias and anything shared by all lines (copied lines,
        scanner bow, line-synchronous pick-up).
    SNR = g/(1-g) with g = sqrt(null-corrected coherence); bits = log2(1+SNR).
    """
    a = line_level(t)[:, 8:-8]
    b = line_level(r)
    b = b[:, 8 + dx: b.shape[1] - 8 + dx]
    if np.var(a + b) < 1e-20:
        return dict(info2d_bits=0.0, info2d_bits_fine=0.0, info2d_frac_snr_gt1=0.0)
    a, b = ndi.laplace(a), ndi.laplace(b)
    bn = np.roll(b, null_rows, axis=0)
    ny, nx = a.shape
    ty, tx = (ny - 2) // tile, (nx - 2) // tile
    w = np.outer(np.hanning(tile), np.hanning(tile))

    def tiles(z):
        z = z[1: 1 + ty * tile, 1: 1 + tx * tile]
        z = z.reshape(ty, tile, tx, tile).transpose(0, 2, 1, 3).reshape(-1, tile, tile)
        z = z - z.mean(axis=(1, 2), keepdims=True)
        return np.fft.fft2(z * w)

    A, B, Bn = tiles(a), tiles(b), tiles(bn)
    Pa, Pb = (np.abs(A) ** 2).mean(0), (np.abs(B) ** 2).mean(0)

    def msc(X, Y, PX, PY):
        return np.abs((X * Y.conj()).mean(0)) ** 2 / (PX * PY + 1e-300)

    g2 = msc(A, B, Pa, Pb)
    g2n = msc(A, Bn, Pa, (np.abs(Bn) ** 2).mean(0))
    g2c = np.clip((g2 - g2n) / np.maximum(1 - g2n, 1e-9), 0, 1 - 1e-12)
    g = np.sqrt(g2c)
    snr = np.minimum(g / (1 - g), snr_cap)
    ky = np.fft.fftfreq(tile)[:, None]
    kx = np.fft.fftfreq(tile)[None, :]
    kr = np.sqrt(kx ** 2 + ky ** 2)
    ok = (Pa > floor * np.percentile(Pa, 99)) & (Pb > floor * np.percentile(Pb, 99))
    bits = np.where(ok, np.log2(1 + snr), 0.0)
    scale = (100.0 / tile) ** 2
    return dict(info2d_bits=float(bits[kr >= kmin_px].sum() * scale),
                info2d_bits_fine=float(bits[kr >= kfine_px].sum() * scale),
                info2d_frac_snr_gt1=float(((snr > 1) & ok)[kr >= kmin_px].mean()))


# --------------------------------------------------------------- spectra
def fast_axis_psd(z, pixel_nm=1.0):
    zl = line_level(z)
    w = np.hanning(zl.shape[1])
    F = np.fft.rfft(zl * w, axis=1)
    p = (np.abs(F) ** 2).mean(0) / (w ** 2).sum() * pixel_nm
    k = np.fft.rfftfreq(zl.shape[1], d=pixel_nm)
    return k[1:], p[1:]


def psd_metrics(z, pixel_nm=1.0):
    """Log-log slope in a mid band and high-frequency floor ratio.

    slope: fitted on wavelengths 8-50 px.  A self-affine surface gives a clearly
    negative slope; white noise flattens it (toward 0); blur steepens it.
    hf_ratio: mean PSD at wavelengths 2-3 px over mean PSD at 8-16 px
    (log10). Noise raises it, tip blunting lowers it.
    """
    k, p = fast_axis_psd(z, pixel_nm)
    kpx = k * pixel_nm  # cycles / px
    band = (kpx >= 1 / 50) & (kpx <= 1 / 8)
    slope = float(np.polyfit(np.log10(kpx[band]), np.log10(p[band]), 1)[0])
    hf = p[kpx >= 1 / 3].mean()
    mid = p[(kpx >= 1 / 16) & (kpx <= 1 / 8)].mean()
    return slope, float(np.log10(hf / mid))


def spectral_peak(z, pixel_nm=1.0, kmin_px=1 / 40, kmax_px=0.45):
    """Narrow-band excess in the fast-axis PSD (feedback ringing / vibration).

    log10 of max(PSD / running-median PSD) inside the band.  ~0.3 for a smooth
    random spectrum; larger when a resonance-like peak is present.
    """
    k, p = fast_axis_psd(z, pixel_nm)
    kpx = k * pixel_nm
    lp = np.log10(p)
    base = ndi.median_filter(lp, size=31, mode="nearest")
    sm = ndi.uniform_filter1d(lp - base, 3)
    m = (kpx >= kmin_px) & (kpx <= kmax_px)
    return float(sm[m].max())


# ------------------------------------------------------ line/stripe metrics
def row_offsets(z):
    """Per-row median of the plane-levelled image (slow-axis offset series)."""
    return np.median(plane_level(z), axis=1)


def stripe_metrics(z, sq_ref):
    """Common-mode stripes and streaks.

    stripe_ratio: rms of high-passed row offsets / Sq(line-levelled image).
      Abrupt line-to-line jumps (tip jumps, tip pick-up, scan-line glitches)
      appear here; they are invisible to trace/retrace agreement when they
      occur in both passes.
    streak_frac: fraction of pixels in horizontal runs (>= 8 px) whose vertical
      second difference exceeds 3.5 robust sigma (partial-line streaks that
      line levelling does not remove).
    z_bow: rms of the low-passed row-offset series after removing a line
      (slow z creep / thermal z drift), in units of Sq.
    """
    m = row_offsets(z)
    hp = m - ndi.median_filter(m, size=9, mode="nearest")
    stripe_ratio = float(np.sqrt(np.mean(hp ** 2)) / sq_ref)
    lp = ndi.gaussian_filter1d(m, 15, mode="nearest")
    i = np.arange(len(lp))
    lp = lp - np.polyval(np.polyfit(i, lp, 1), i)
    z_bow = float(np.sqrt(np.mean(lp ** 2)) / sq_ref)

    zl = line_level(z)
    d2 = zl[1:-1] - 0.5 * (zl[:-2] + zl[2:])
    d2 = ndi.uniform_filter1d(d2, 8, axis=1)  # streaks are horizontally coherent
    mad = 1.4826 * np.median(np.abs(d2 - np.median(d2)))
    mask = np.abs(d2) > 3.5 * mad
    runs = ndi.binary_opening(mask, structure=np.ones((1, 8), bool))
    return stripe_ratio, float(runs.mean()), z_bow


def _streak_mask(z):
    zl = line_level(z)
    d2 = zl[1:-1] - 0.5 * (zl[:-2] + zl[2:])
    d2 = ndi.uniform_filter1d(d2, 8, axis=1)
    mad = 1.4826 * np.median(np.abs(d2 - np.median(d2)))
    return ndi.binary_opening(np.abs(d2) > 3.5 * mad, structure=np.ones((1, 8), bool))


def common_mode_stripes(t, r, sq_ref, dx=0):
    """Stripe indicators restricted to what is present in BOTH passes (a tip jump or
    glitch shows in trace and retrace; one-pass contact loss does not):
    row-offset jumps count only where both passes jump the same way (sign-matched
    min |jump|); streak pixels count only where the streak masks of both passes overlap."""
    rr = np.roll(r, -dx, axis=1)
    hp = []
    for z in (t, rr):
        m = row_offsets(z)
        hp.append(m - ndi.median_filter(m, size=9, mode="nearest"))
    a, b = hp
    cm = np.where(np.sign(a) == np.sign(b), np.sign(a) * np.minimum(np.abs(a), np.abs(b)), 0.0)
    stripe_cm = float(np.sqrt(np.mean(cm ** 2)) / sq_ref)
    mt, mr = _streak_mask(t), _streak_mask(rr)
    mr = ndi.binary_dilation(mr, structure=np.ones((3, 5), bool))
    return stripe_cm, float((mt & mr).mean())


def lag_correlations(zl):
    """Normalised autocorrelation at 1 px lag along x (fast) and y (slow)."""
    d = zl - zl.mean()
    v = (d * d).mean()
    rx = float((d[:, 1:] * d[:, :-1]).mean() / v)
    ry = float((d[1:] * d[:-1]).mean() / v)
    return rx, ry


def line_corr(zl, max_lag=3):
    """Median Pearson correlation between neighbouring scan lines."""
    a = zl - zl.mean(1, keepdims=True)
    num = (a[1:] * a[:-1]).sum(1)
    den = np.sqrt((a[1:] ** 2).sum(1) * (a[:-1] ** 2).sum(1)) + 1e-30
    return float(np.median(num / den))


# ---------------------------------------------------------- drift / shear
def _subpix_peak(c, lags):
    i = int(np.argmax(c))
    if 0 < i < len(c) - 1:
        y0, y1, y2 = c[i - 1], c[i], c[i + 1]
        den = y0 - 2 * y1 + y2
        off = 0.5 * (y0 - y2) / den if den != 0 else 0.0
    else:
        off = 0.0
    return lags[i] + off


def phase_shift(a, b, kmax=0.12):
    """Sub-pixel fast-axis shift of rows b relative to rows a (px).

    Weighted least-squares slope of the cross-spectrum phase at low spatial
    frequency (unbiased for pure translations, unlike 3-point peak fitting).
    """
    w = np.hanning(a.shape[1])
    A = np.fft.rfft((a - a.mean(1, keepdims=True)) * w, axis=1)
    B = np.fft.rfft((b - b.mean(1, keepdims=True)) * w, axis=1)
    S = (A.conj() * B).sum(0)
    k = np.fft.rfftfreq(a.shape[1])
    m = (k > 0) & (k <= kmax)
    ph, wt, kk = np.angle(S[m]), np.abs(S[m]), k[m]
    return float(-(wt * kk * ph).sum() / (wt * kk * kk).sum() / (2 * np.pi))


def lateral_shear(zl, gap=2, nblocks=5):
    """Fast-axis drift between line i and line i+gap, in px per line.

    Common-mode lateral drift (thermal, piezo creep) shears the image and is
    invisible to trace/retrace comparison.  Also returns block-wise values to
    catch drift that changes during the scan.
    """
    a, b = zl[:-gap], zl[gap:]
    shear = phase_shift(a, b) / gap
    edges = np.linspace(0, a.shape[0], nblocks + 1).astype(int)
    blocks = [phase_shift(a[edges[i]:edges[i + 1]], b[edges[i]:edges[i + 1]]) / gap
              for i in range(nblocks)]
    return float(shear), [float(x) for x in blocks]


def tr_lag(t, r):
    """Sub-pixel lag between trace and retrace (feedback/piezo hysteresis), px."""
    return phase_shift(line_level(t), line_level(r))


def oscillation_index(z, lo=2, hi=24):
    """Depth of the first negative lobe of the fast-axis autocorrelation.

    -min_{lo<=lag<=hi} ACF(lag).  Under-damped feedback produces a damped
    oscillation (negative lobe at half the ringing period); noise and blur give
    monotonically decaying ACFs (index ~0).  Applied to T-R it isolates the
    direction-dependent part of the error.
    """
    a = z - z.mean(1, keepdims=True)
    F = np.fft.rfft(a, n=2 * a.shape[1], axis=1)
    ac = np.fft.irfft(np.abs(F) ** 2, axis=1).mean(0)[: hi + 1]
    ac = ac / ac[0]
    return float(-ac[lo:hi + 1].min())


def slope_coupling(t, r, taps=12, stride=3):
    """Fraction of the trace-minus-retrace signal explained by the local slope.

    Feedback errors (finite bandwidth lag, under-damped ringing) are driven by
    the topography slope seen along the scan direction, and have opposite sign
    in trace and retrace, so T-R ~ h * dS/dx with S=(T+R)/2.  Random noise is
    not slope-driven.  We fit a two-sided FIR filter h (2*taps+1 coefficients)
    by least squares on every `stride`-th line and report R^2 on the other lines.
    """
    a, b = line_level(t), line_level(r)
    d = a - b
    s = 0.5 * (a + b)
    g = np.gradient(s, axis=1)
    nx = a.shape[1]
    sl = slice(taps, nx - taps)

    def design(rows):
        X = np.stack([np.roll(g[rows], k, axis=1)[:, sl].ravel() for k in range(-taps, taps + 1)], 1)
        y = d[rows][:, sl].ravel()
        return X, y - y.mean()

    fit_rows = np.arange(0, a.shape[0], stride)
    test_rows = np.setdiff1d(np.arange(a.shape[0]), fit_rows)[::stride]
    X, y = design(fit_rows)
    h, *_ = np.linalg.lstsq(X, y, rcond=None)
    Xt, yt = design(test_rows)
    res = yt - Xt @ h
    return float(max(0.0, 1 - res.var() / yt.var()))


# -------------------------------------------------------- tip indicators
def paraboloid(radius_nm, pixel_nm, height_cap_nm):
    """Non-flat structuring element: tip apex z = -r^2/(2R), truncated."""
    rmax = int(np.ceil(np.sqrt(2 * radius_nm * height_cap_nm) / pixel_nm))
    rmax = max(1, min(rmax, 30))
    yy, xx = np.mgrid[-rmax:rmax + 1, -rmax:rmax + 1] * pixel_nm
    return -(xx ** 2 + yy ** 2) / (2 * radius_nm)


def opening_residual(zl, radius_nm, pixel_nm):
    """rms(z - opening_R(z)) / Sq.  An image already dilated by a tip of radius
    >= R is invariant under opening with R (residual -> 0): low values mean the
    image contains no features sharper than that tip, i.e. tip-limited."""
    z = ndi.gaussian_filter(zl, 0.7)
    sq = z.std()
    se = paraboloid(radius_nm, pixel_nm, 6 * sq)
    op = ndi.grey_opening(z, structure=se, size=se.shape)
    return float(np.sqrt(np.mean((z - op) ** 2)) / sq)


def curvature_asymmetry(zl, pixel_nm, sigma=1.0):
    """Peak-vs-valley sharpness asymmetry and apparent apex radius.

    Tip convolution rounds summits (curvature bounded by 1/R_tip) while valleys
    stay sharp (cusps).  Returns:
      asym = log10( median|lap| at local minima / median|lap| at local maxima )
      r_peak_nm = median apparent summit radius 2/|lap| over the 200 highest
                  local maxima (smoothed image).  Larger = blunter imaging.
    """
    z = ndi.gaussian_filter(zl, sigma)
    lap = ndi.laplace(z) / pixel_nm ** 2
    mx = (z == ndi.maximum_filter(z, size=5)) & (lap < 0)
    mn = (z == ndi.minimum_filter(z, size=5)) & (lap > 0)
    mx[:6] = mx[-6:] = mx[:, :6] = mx[:, -6:] = False
    mn[:6] = mn[-6:] = mn[:, :6] = mn[:, -6:] = False
    lmx, lmn = np.abs(lap[mx]), np.abs(lap[mn])
    if len(lmx) < 10 or len(lmn) < 10:
        return 0.0, float("nan")
    asym = float(np.log10(np.median(lmn) / np.median(lmx)))
    top = np.argsort(z[mx])[-200:]
    r_peak = float(np.median(2.0 / lmx[top]))
    return asym, r_peak


def creep_index(t, r, edge=30, margin=100):
    """Fast-axis piezo creep: at the start of each line the scanner lags, so the
    first ~40 px are sampled too densely in x and features look compressed
    (higher |dz/dx|).  log10 of mean |dz/dx| in the first `edge` px of the scan
    direction over the image centre; max of trace (left start) and retrace (right start)."""
    def ratio(z):
        g = np.abs(np.diff(line_level(z), axis=1))
        return float(np.log10(g[:, 1:edge].mean() / g[:, margin:-margin].mean()))
    return max(ratio(t), ratio(r[:, ::-1]))


def contact_loss(t, r, dx=0, min_run=15, k=4.0):
    """Intermittent contact ("parachuting"): the tip leaves the surface on part of a
    line in ONE pass, so T-R shows long one-pass runs far outside the noise.
    Common-mode stripes cancel in T-R, so this separates contact loss from stripes.
    Returns the fraction of lines containing a >= min_run px run with |T-R| > k robust sigma."""
    d = line_level(t) - np.roll(line_level(r), -dx, axis=1)
    d = d[:, 8:-8]
    mad = 1.4826 * np.median(np.abs(d - np.median(d))) + 1e-12
    m = np.abs(d - np.median(d)) > k * mad
    runs = ndi.binary_opening(m, structure=np.ones((1, min_run), bool))
    return float(runs.any(axis=1).mean())


# ------------------------------------------------------------- aggregate
METRIC_INFO = {
    # name: (higher_is_better, artifact family, unit/description)
    "tr_consistency": (True, "noise", "baseline band-pass trace/retrace agreement [0-1]"),
    "tr_snr_db": (True, "noise", "repeatable/non-repeatable power ratio [dB]"),
    "resolved_nm": (False, "noise", "smallest wavelength with T/R coherence > 0.5 [nm]"),
    "psd_slope": (None, "noise", "fast-axis PSD log-log slope, 8-50 px"),
    "hf_ratio": (False, "noise", "log10 PSD(2-3px)/PSD(8-16px)"),
    "line_corr": (True, "noise", "median Pearson r of neighbouring lines"),
    "stripe_ratio": (False, "stripes", "rms row-offset jumps / Sq"),
    "streak_frac": (False, "stripes", "fraction of pixels in horizontal streak runs"),
    "z_bow": (False, "drift", "slow row-offset trend / Sq"),
    "shear_px_per_line": (False, "drift", "|lateral drift| between lines [px/line]"),
    "shear_var": (False, "drift", "std of block-wise shear [px/line]"),
    "tr_lag_px": (False, "ringing", "|trace-retrace lag| [px]"),
    "tr_osc": (False, "ringing", "negative ACF lobe depth of T-R along fast axis"),
    "osc_trace": (False, "ringing", "negative ACF lobe depth of trace along fast axis"),
    "slope_coupling": (False, "ringing", "R^2 of T-R explained by local slope (feedback error)"),
    "spec_peak": (False, "ringing", "narrow-band PSD excess, trace, log10"),
    "diff_spec_peak": (False, "ringing", "narrow-band PSD excess in T-R, log10"),
    "open_resid": (True, "tip", "rms residual after paraboloid opening (R=10nm)/Sq"),
    "curv_asym": (False, "tip", "log10 valley/summit curvature ratio"),
    "r_peak_nm": (False, "tip", "apparent summit radius [nm]"),
    "creep_idx": (False, "bow", "log10 |dz/dx| at scan start / centre (fast-axis creep)"),
    "contact_frac": (False, "contact", "fraction of lines with a long one-pass T-R run (parachuting)"),
}


def compute_all(t, r, pixel_nm=2.0):
    tl, rl = line_level(t), line_level(r)
    sq = float(tl.std())
    tc, dx = tr_consistency(t, r)
    out = dict(sq_nm=sq, tr_consistency=tc, shift_px=dx)
    out["tr_snr_db"] = tr_snr_db(t, r, dx)
    out["resolved_nm"] = tr_coherence(t, r, dx, pixel_nm)[2]
    out.update(reproducible_info(t, r, dx, pixel_nm))
    out.update(reproducible_info_2d(t, r, dx))
    if out["identical_passes"]:  # physically impossible: no measurement noise at all
        out["info2d_bits"] = out["info2d_bits_fine"] = 0.0
    out["psd_slope"], out["hf_ratio"] = psd_metrics(t, pixel_nm)
    out["line_corr"] = line_corr(tl)
    rx, ry = lag_correlations(tl)
    out["rx1"], out["ry1"] = rx, ry
    out["stripe_ratio"], out["streak_frac"], out["z_bow"] = stripe_metrics(t, sq)
    sh, blocks = lateral_shear(tl)
    out["shear_px_per_line"] = abs(sh)
    out["shear_signed"] = sh
    out["shear_var"] = float(np.std(blocks))
    out["tr_lag_px"] = abs(tr_lag(t, r))
    out["slope_coupling"] = slope_coupling(t, r)
    out["tr_osc"] = oscillation_index(tl - rl)
    out["osc_trace"] = oscillation_index(tl)
    out["spec_peak"] = spectral_peak(t, pixel_nm)
    out["diff_spec_peak"] = spectral_peak(t - np.roll(r, -dx, axis=1), pixel_nm)
    out["open_resid"] = opening_residual(tl, 10.0, pixel_nm)
    out["curv_asym"], out["r_peak_nm"] = curvature_asymmetry(tl, pixel_nm)
    # common-mode stripe indicators: a real stripe/streak (tip jump, glitch) is in BOTH passes;
    # contact loss is in one pass only -> min over passes separates the two (used by FAMILIES_V4)
    out["stripe_ratio_cm"], out["streak_frac_cm"] = common_mode_stripes(t, r, sq, dx)
    out["creep_idx"] = creep_index(t, r)
    out["contact_frac"] = contact_loss(t, r, dx)
    return out
