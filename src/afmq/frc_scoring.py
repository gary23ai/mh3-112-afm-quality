# Copied verbatim from the c112-frc challenger (MicroHack c112-frc worktree, challengers/1.12-frc/src/afmq_frc/scoring.py, commit c5ec0fd)
# for use as a compared metric in the 1.12 cheat table / regret / out-of-family tests. Not modified.
"""AFM-Q: Zero-training physics-decomposed AFM quality score.

Three orthogonal physical sub-scores (each 0-100):
  - Q_SNR: 2D anisotropic Trace-Retrace Fourier Ring/Line Correlation (TR-FRC)
           with 1/2-bit resolution cutoff (van Heel & Schatz 2005) and
           coherent power fraction.
  - Q_fb:  Feedback & scan artifacts: sub-pixel trace-retrace lag |dx|,
           steep-slope edge-overshoot/parachuting skewness & asymmetry,
           slow-axis line-scar power (kx ~ 0, high ky), and fast-axis
           feedback ringing excess (1D fast-axis narrowband peak & fast/slow
           high-k anisotropy).
  - Q_tip: Villarrubia (1997) blind tip estimation (noise-unbiased apex radius
           bound R_tip & asymmetry) + noise-unbiased coherent high-k PSD roll-off.

Composite score Q_total in [0, 100] via weighted geometric mean, plus a
physics-grounded diagnostic action for Nanosurf controller integration.
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage, stats


def _row_level(z: np.ndarray) -> np.ndarray:
    """Subtract per-row median to isolate slow-axis line scars (kx = 0)."""
    return z - np.median(z, axis=1, keepdims=True)


def _hann2d(ny: int, nx: int) -> np.ndarray:
    return np.outer(np.hanning(ny), np.hanning(nx))


def _fourier_shift(img: np.ndarray, dy: float, dx: float) -> np.ndarray:
    """Exact sub-pixel 2D shift via Fourier phase ramp (zero interpolation blur)."""
    ny, nx = img.shape
    fy = np.fft.fftfreq(ny)[:, None]
    fx = np.fft.fftfreq(nx)[None, :]
    phase = np.exp(-2j * np.pi * (fy * dy + fx * dx))
    return np.fft.ifft2(np.fft.fft2(img) * phase).real


def align_trace_retrace(
    trace: np.ndarray, retrace: np.ndarray, max_shift: int = 25
) -> tuple[np.ndarray, float, float]:
    """Sub-pixel align retrace to trace using low-pass windowed cross-correlation.

    Returns (retrace_aligned, dx_px, dy_px).
    """
    t0 = _row_level(trace)
    r0 = _row_level(retrace)
    ny, nx = t0.shape
    win = _hann2d(ny, nx)

    ft = np.fft.fft2((t0 - t0.mean()) * win)
    fr = np.fft.fft2((r0 - r0.mean()) * win)

    fy = np.fft.fftfreq(ny)[:, None]
    fx = np.fft.fftfreq(nx)[None, :]
    lpf = np.exp(-((fx / 0.20) ** 2 + (fy / 0.20) ** 2))
    cc = np.fft.ifft2(ft * np.conj(fr) * lpf).real
    cc = np.fft.fftshift(cc)

    cy, cx = ny // 2, nx // 2
    sub = cc[cy - max_shift : cy + max_shift + 1, cx - max_shift : cx + max_shift + 1]
    iy, ix = np.unravel_index(np.argmax(sub), sub.shape)

    def _quad_offset(arr: np.ndarray, idx: int) -> float:
        if idx <= 0 or idx >= len(arr) - 1:
            return 0.0
        y0, y1, y2 = float(arr[idx - 1]), float(arr[idx]), float(arr[idx + 1])
        denom = y0 - 2.0 * y1 + y2
        if abs(denom) < 1e-15:
            return 0.0
        return float(np.clip(0.5 * (y0 - y2) / denom, -0.5, 0.5))

    off_y = _quad_offset(sub[:, ix], iy)
    off_x = _quad_offset(sub[iy, :], ix)

    dy = float((iy - max_shift) + off_y)
    dx = float((ix - max_shift) + off_x)

    retrace_aligned = _fourier_shift(retrace, dy, dx)
    return retrace_aligned, dx, dy


def _half_bit_threshold(n_eff: np.ndarray) -> np.ndarray:
    """van Heel & Schatz (2005) 1/2-bit FRC information threshold."""
    n = np.maximum(n_eff, 1.0)
    return (0.2071 + 1.9102 / np.sqrt(n)) / (1.2071 + 1.9102 / np.sqrt(n))


def _find_frc_cutoff(frc: np.ndarray, thresh: np.ndarray, r_nyq: int) -> float:
    """Find first sustained crossing of smoothed FRC below 1/2-bit threshold."""
    if len(frc) < 5:
        return 0.0
    kernel = np.array([0.25, 0.5, 0.25])
    sm = np.convolve(frc, kernel, mode="same")
    start = 3
    if sm[start] < thresh[start]:
        return 0.0
    for r in range(start, len(sm) - 1):
        if sm[r] < thresh[r] and sm[min(r + 1, len(sm) - 1)] < thresh[min(r + 1, len(sm) - 1)]:
            d0 = sm[r - 1] - thresh[r - 1]
            d1 = sm[r] - thresh[r]
            frac = d0 / (d0 - d1 + 1e-12) if (d0 - d1) > 0 else 0.0
            r_cut = (r - 1) + np.clip(frac, 0.0, 1.0)
            return float(np.clip(r_cut / r_nyq, 0.0, 1.0))
    return 1.0


def compute_q_snr(
    t_row: np.ndarray, r_row: np.ndarray, pixel_nm: float
) -> dict:
    """Compute 2D anisotropic TR-FRC, 1/2-bit cutoff, and Q_SNR (0-100)."""
    ny, nx = t_row.shape
    win = _hann2d(ny, nx)
    ft = np.fft.fftshift(np.fft.fft2((t_row - t_row.mean()) * win))
    fr = np.fft.fftshift(np.fft.fft2((r_row - r_row.mean()) * win))

    ky = np.arange(ny) - ny // 2
    kx = np.arange(nx) - nx // 2
    KX, KY = np.meshgrid(kx, ky)
    R = np.rint(np.sqrt(KX ** 2 + KY ** 2)).astype(int)
    r_nyq = min(ny, nx) // 2

    # Exclude |kx| <= 1 so slow-axis line scars never leak into Q_SNR
    valid = (R >= 1) & (R <= r_nyq) & (np.abs(KX) > 1)
    fast_mask = valid & (np.abs(KX) > np.abs(KY))
    slow_mask = valid & (np.abs(KY) >= np.abs(KX))

    cross_re = np.real(ft * np.conj(fr))
    pt = np.abs(ft) ** 2
    pr = np.abs(fr) ** 2

    def _radial_frc(mask: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        r_vals = R[mask]
        c_sum = np.bincount(r_vals, weights=cross_re[mask], minlength=r_nyq + 1)[: r_nyq + 1]
        pt_sum = np.bincount(r_vals, weights=pt[mask], minlength=r_nyq + 1)[: r_nyq + 1]
        pr_sum = np.bincount(r_vals, weights=pr[mask], minlength=r_nyq + 1)[: r_nyq + 1]
        counts = np.bincount(r_vals, minlength=r_nyq + 1)[: r_nyq + 1].astype(float)
        denom = np.sqrt(pt_sum * pr_sum) + 1e-18
        frc = np.where(counts > 0, c_sum / denom, 0.0)
        return frc, np.sqrt(pt_sum * pr_sum), c_sum, counts

    frc_2d, p_geom, cross_ring, counts_2d = _radial_frc(valid)
    frc_fast, _, _, counts_fast = _radial_frc(fast_mask)
    frc_slow, _, _, counts_slow = _radial_frc(slow_mask)

    thresh_2d = _half_bit_threshold(counts_2d / 2.0)
    thresh_fast = _half_bit_threshold(counts_fast / 2.0)
    thresh_slow = _half_bit_threshold(counts_slow / 2.0)

    f_cut = _find_frc_cutoff(frc_2d, thresh_2d, r_nyq)
    f_cut_fast = _find_frc_cutoff(frc_fast, thresh_fast, r_nyq)
    f_cut_slow = _find_frc_cutoff(frc_slow, thresh_slow, r_nyq)

    # 1D Fast-axis Fourier Line Correlation (FLC)
    win1d = np.hanning(nx)[None, :]
    ft1 = np.fft.rfft((t_row - t_row.mean(axis=1, keepdims=True)) * win1d, axis=1)
    fr1 = np.fft.rfft((r_row - r_row.mean(axis=1, keepdims=True)) * win1d, axis=1)
    flc_num = np.sum(np.real(ft1 * np.conj(fr1)), axis=0)
    flc_den = np.sqrt(np.sum(np.abs(ft1) ** 2, axis=0) * np.sum(np.abs(fr1) ** 2, axis=0)) + 1e-18
    flc = flc_num / flc_den

    # Coherent power fraction
    p_tot = float(np.sum(p_geom[1:])) + 1e-18
    p_coh = float(np.sum(np.maximum(0.0, cross_ring[1:])))
    f_coh = float(np.clip(p_coh / p_tot, 0.0, 1.0))

    # Noise-unbiased coherent signal RMS: sqrt(Cov(T_row, R_row))
    t_c = t_row - t_row.mean()
    r_c = r_row - r_row.mean()
    cov_tr = float(np.mean(t_c * r_c))
    sigma_coh_nm = float(np.sqrt(max(cov_tr, 1e-12)))

    snr_lin = f_coh / max(1.0 - f_coh, 1e-4)
    snr_db = float(10.0 * np.log10(max(snr_lin, 1e-4)))

    # Instrumental noise floor from high-k plateau of (T - R)/sqrt(2)
    diff_fft = (ft - fr) / np.sqrt(2.0)
    hi_mask = (R >= int(0.65 * r_nyq)) & (R <= int(0.95 * r_nyq)) & (np.abs(KX) > 2) & (np.abs(KY) > 2)
    win_norm = float(np.sum(win ** 2))
    noise_psd_hi = float(np.mean(np.abs(diff_fft[hi_mask]) ** 2)) / (win_norm + 1e-18)
    sigma_noise_nm = float(np.sqrt(max(noise_psd_hi, 0.0)))
    rms_signal_nm = float(np.std(t_row))
    featureless = bool((rms_signal_nm < 1.5 * sigma_noise_nm) and (f_coh < 0.15))

    res_nm = float(2.0 * pixel_nm / max(f_cut, 1e-3))

    s_res = float(1.0 - np.exp(-f_cut / 0.25))
    q_snr = float(np.clip(100.0 * (0.70 * f_coh + 0.30 * s_res), 0.0, 100.0))

    return {
        "Q_SNR": q_snr,
        "f_coh": f_coh,
        "f_cut": f_cut,
        "f_cut_fast": f_cut_fast,
        "f_cut_slow": f_cut_slow,
        "res_nm": res_nm,
        "snr_db": snr_db,
        "sigma_coh_nm": sigma_coh_nm,
        "sigma_noise_nm": sigma_noise_nm,
        "rms_nm": rms_signal_nm,
        "featureless_substrate": featureless,
        "frc_2d": frc_2d,
        "frc_fast": frc_fast,
        "frc_slow": frc_slow,
        "thresh_2d": thresh_2d,
        "flc": flc,
        "cross_ring": cross_ring,
        "r_nyq": r_nyq,
    }


def compute_q_fb(
    trace_raw: np.ndarray,
    retrace_raw: np.ndarray,
    t_row: np.ndarray,
    r_row: np.ndarray,
    dx_px: float,
    dy_px: float,
    sigma_coh_nm: float,
    pixel_nm: float,
) -> dict:
    """Compute feedback & scan-artifact sub-score Q_fb (0-100).

    All denominators use noise-unbiased sigma_coh_nm = sqrt(Cov(T_row, R_row))
    so additive white noise cannot artificially inflate Q_fb.
    """
    sig_ref = max(sigma_coh_nm, 1e-6)

    # 1. Sub-pixel lateral lag (allow up to 2.0 px normal piezo hysteresis)
    lag_px = float(abs(dx_px))
    lag_nm = float(lag_px * pixel_nm)
    s_lag = float(np.exp(-((max(0.0, lag_px - 2.0) / 3.0) ** 2)))

    # 2. Steep-slope edge-overshoot / parachuting asymmetry
    z_avg = 0.5 * (t_row + r_row)
    diff = t_row - r_row
    z_smooth = ndimage.gaussian_filter(z_avg, sigma=1.5)
    gx = np.gradient(z_smooth, axis=1)
    abs_gx = np.abs(gx)
    p80 = float(np.percentile(abs_gx, 80))
    p40 = float(np.percentile(abs_gx, 40))
    steep = abs_gx >= p80
    flat = abs_gx <= p40

    d_signed = diff[steep] * np.sign(gx[steep])
    edge_dir = float(abs(np.mean(d_signed)) / sig_ref)

    var_steep = float(np.var(diff[steep]))
    var_flat = float(np.var(diff[flat])) + 1e-12
    excess_var_ratio = max(0.0, var_steep / var_flat - 1.0)
    excess_gate = excess_var_ratio / (1.0 + excess_var_ratio)
    raw_skew = float(abs(stats.skew(d_signed))) if d_signed.size > 20 else 0.0
    edge_skew = float(raw_skew * excess_gate)

    edge_err = max(0.0, edge_dir - 0.05) / 0.14 + edge_skew / 0.80
    s_edge = float(1.0 / (1.0 + edge_err ** 2))

    # 3. Slow-axis line-scar power using high-pass row-median residuals
    # Using second difference (or median-filter residual) removes smooth thermal bow
    # while isolating sharp row-to-row line scars; immune to white noise (Nx=500 avg).
    m_t = np.median(trace_raw, axis=1)
    m_r = np.median(retrace_raw, axis=1)
    res_t = m_t - ndimage.median_filter(m_t, size=7)
    res_r = m_r - ndimage.median_filter(m_r, size=7)
    scar_rms = float(np.sqrt(0.5 * (np.mean(res_t ** 2) + np.mean(res_r ** 2))))
    scar_row_ratio = float(scar_rms / sig_ref)
    s_scar = float(1.0 / (1.0 + (max(0.0, scar_row_ratio - 0.04) / 0.16) ** 2))

    # 4. Fast-axis feedback ringing excess:
    # Feedback ringing creates a narrowband peak in the 1D fast-axis PSD (averaged
    # over all scan lines y) in [0.18, 0.85] f_Nyq, even when phase varies per line.
    ny_c, nx_c = t_row.shape
    win1d_x = np.hanning(nx_c)[None, :]
    psd_fast = np.mean(np.abs(np.fft.rfft((t_row - t_row.mean(axis=1, keepdims=True)) * win1d_x, axis=1)) ** 2, axis=0)
    psd_fast_r = np.mean(np.abs(np.fft.rfft((r_row - r_row.mean(axis=1, keepdims=True)) * win1d_x, axis=1)) ** 2, axis=0)
    psd_x = 0.5 * (psd_fast + psd_fast_r)

    k_nyq = len(psd_x) - 1
    k_lo = int(0.18 * k_nyq)
    k_hi = int(0.85 * k_nyq)
    band = psd_x[k_lo : k_hi + 1]
    # Estimate smooth continuum via wide median filter along frequency axis
    continuum = ndimage.median_filter(band, size=25)
    # Excess narrowband peak power above continuum (== 0 for white noise & smooth PSDs!)
    excess_band = np.maximum(0.0, band - 2.2 * continuum)
    # Normalize by total noise-unbiased coherent signal power (Parseval)
    win1d_norm = float(np.sum(win1d_x ** 2))
    # 1D rfft Parseval: sum(psd[1:-1]) * 2 / (nx * win1d_norm) = var
    ring_var = float(np.sum(excess_band) * 2.0 / (nx_c * win1d_norm + 1e-18))
    ring_frac = float(ring_var / (sig_ref ** 2 + 1e-12))
    s_ring = float(1.0 / (1.0 + (ring_frac / 0.04) ** 2))

    q_fb = float(np.clip(100.0 * s_lag * s_edge * s_scar * s_ring, 0.0, 100.0))

    return {
        "Q_fb": q_fb,
        "lag_px": lag_px,
        "lag_nm": lag_nm,
        "dy_px": float(dy_px),
        "edge_dir": edge_dir,
        "edge_skew": edge_skew,
        "scar_row_ratio": scar_row_ratio,
        "ring_frac": ring_frac,
        "s_lag": s_lag,
        "s_edge": s_edge,
        "s_scar": s_scar,
        "s_ring": s_ring,
    }


def _villarrubia_tip_bound(
    z_loc: np.ndarray,
    z_meas: np.ndarray,
    pixel_nm: float,
    half_win: int = 12,
    n_peaks: int = 250,
) -> tuple[float, float, np.ndarray]:
    """Noise-invariant Villarrubia (1997) blind tip upper-bound reconstruction.

    Peak locations are detected on the Wiener-cleaned coherent map z_loc (so
    random noise spikes are never selected), while apex curvature is measured
    on fixed-bandwidth smoothed z_meas = G_{sigma=1.0}(0.5*(T+R)) so the
    filter bandwidth never changes with noise level.
    """
    local_max = (ndimage.maximum_filter(z_loc, size=5) == z_loc)
    margin = half_win + 2
    local_max[:margin, :] = False
    local_max[-margin:, :] = False
    local_max[:, :margin] = False
    local_max[:, -margin:] = False

    lap = -ndimage.laplace(z_loc)
    ys, xs = np.nonzero(local_max)
    if len(ys) < 20:
        return 100.0, 0.0, np.zeros((2 * half_win + 1, 2 * half_win + 1))

    scores = lap[ys, xs]
    order = np.argsort(scores)[::-1][: min(n_peaks, len(scores))]
    ys, xs = ys[order], xs[order]

    w = 2 * half_win + 1
    patches = np.empty((len(ys), w, w), dtype=np.float64)
    for idx, (y, x) in enumerate(zip(ys, xs)):
        p = z_meas[y - half_win : y + half_win + 1, x - half_win : x + half_win + 1]
        patches[idx] = p - z_meas[y, x]

    # 10th percentile across sharpest coherent peaks: tight Villarrubia bound
    # while remaining robust to zero-mean additive noise on z_meas
    tip_bound = np.percentile(patches, 10, axis=0)
    tip_bound = np.minimum(tip_bound, 0.0)
    tip_bound[half_win, half_win] = 0.0

    coords = (np.arange(w) - half_win) * pixel_nm
    U, V = np.meshgrid(coords, coords)
    R_px = np.sqrt((U / pixel_nm) ** 2 + (V / pixel_nm) ** 2)
    fit_mask = (R_px >= 1.0) & (R_px <= 4.5)

    u_f = U[fit_mask]
    v_f = V[fit_mask]
    z_f = -tip_bound[fit_mask]
    weights = 1.0 / (R_px[fit_mask] ** 2)
    A = np.column_stack([u_f ** 2, v_f ** 2, 2.0 * u_f * v_f])
    coef, _, _, _ = np.linalg.lstsq(A * weights[:, None], z_f * weights, rcond=None)
    a, b, c = float(coef[0]), float(coef[1]), float(coef[2])

    H = np.array([[2.0 * a, 2.0 * c], [2.0 * c, 2.0 * b]])
    eigvals = np.linalg.eigvalsh(H)
    k1 = float(max(eigvals[0], 1e-4))
    k2 = float(max(eigvals[1], 1e-4))
    r_tip_nm = float(np.clip(1.0 / np.sqrt(k1 * k2), 0.5, 500.0))
    asym = float(abs(k2 - k1) / (k1 + k2 + 1e-9))

    return r_tip_nm, asym, tip_bound


def compute_q_tip(
    t_row: np.ndarray,
    r_row: np.ndarray,
    snr_info: dict,
    pixel_nm: float,
) -> dict:
    """Compute tip-degradation sub-score Q_tip (0-100)."""
    ny, nx = t_row.shape
    frc_2d = snr_info["frc_2d"]
    r_nyq = snr_info["r_nyq"]
    cross_ring = snr_info["cross_ring"]

    # Coherent map for peak localization (rejects random noise spikes)
    z_avg = 0.5 * (t_row + r_row)
    fz = np.fft.fftshift(np.fft.fft2(z_avg - z_avg.mean()))
    ky = np.arange(ny) - ny // 2
    kx = np.arange(nx) - nx // 2
    KX, KY = np.meshgrid(kx, ky)
    R = np.rint(np.sqrt(KX ** 2 + KY ** 2)).astype(int)
    wiener = np.clip(frc_2d[np.clip(R, 0, r_nyq)], 0.0, 1.0)
    wiener[ny // 2, nx // 2] = 1.0
    z_loc = np.fft.ifft2(np.fft.ifftshift(fz * wiener)).real

    # Fixed-bandwidth lightly smoothed average for unbiased curvature measurement
    z_meas = ndimage.gaussian_filter(z_avg, sigma=0.6)
    r_tip_nm, tip_asym, _ = _villarrubia_tip_bound(z_loc, z_meas, pixel_nm=pixel_nm)

    # Coherent high-k PSD roll-off from noise-unbiased cross-spectrum Re(T * R*)
    r_lo_start = max(2, int(0.02 * r_nyq))
    r_hi_start = max(r_lo_start + 1, int(0.15 * r_nyq))
    r_hi_end = min(r_nyq, int(0.45 * r_nyq))

    p_pos = np.maximum(0.0, cross_ring)
    p_band_tot = float(np.sum(p_pos[r_lo_start : r_hi_end + 1])) + 1e-18
    p_band_hi = float(np.sum(p_pos[r_hi_start : r_hi_end + 1]))
    f_hi_k = float(np.clip(p_band_hi / p_band_tot, 0.0, 1.0))

    s_radius = float(1.0 / (1.0 + (max(0.0, r_tip_nm - 12.0) / 30.0) ** 2))
    s_hi_k = float(np.clip((f_hi_k / 0.72) ** 1.4, 0.0, 1.0))
    s_asym = float(1.0 - 0.25 * np.clip(tip_asym, 0.0, 1.0))

    q_tip = float(np.clip(100.0 * (0.55 * s_radius + 0.45 * s_hi_k) * s_asym, 0.0, 100.0))

    return {
        "Q_tip": q_tip,
        "r_tip_nm": r_tip_nm,
        "tip_asym": tip_asym,
        "f_hi_k": f_hi_k,
        "s_radius": s_radius,
        "s_hi_k": s_hi_k,
        "s_asym": s_asym,
    }


def compute_naive_baselines(trace: np.ndarray, retrace: np.ndarray) -> dict:
    """Compute naive image-quality baselines for head-to-head comparison."""
    lap_var = float(np.var(ndimage.laplace(trace)))
    t_flat = trace.ravel() - trace.mean()
    r_flat = retrace.ravel() - retrace.mean()
    denom = float(np.linalg.norm(t_flat) * np.linalg.norm(r_flat)) + 1e-18
    tr_corr = float(np.dot(t_flat, r_flat) / denom)
    tr_rmse = float(np.sqrt(np.mean((trace - retrace) ** 2)))
    rms_roughness = float(np.std(trace))
    return {
        "laplacian_var": lap_var,
        "tr_pearson": tr_corr,
        "tr_rmse_nm": tr_rmse,
        "rms_roughness_nm": rms_roughness,
    }


def diagnose_action(snr_info: dict, fb_info: dict, tip_info: dict) -> tuple[str, str]:
    """Map physics sub-scores to an actionable Nanosurf controller diagnosis."""
    if snr_info["featureless_substrate"]:
        return "FEATURELESS_SUBSTRATE", "Check tip engagement or move to featured region"

    q_snr = snr_info["Q_SNR"]
    q_fb = fb_info["Q_fb"]
    q_tip = tip_info["Q_tip"]

    if min(q_snr, q_fb, q_tip) >= 75.0:
        return "OK", "Scan quality good; accept frame"

    worst = min((q_snr, "SNR"), (q_fb, "FB"), (q_tip, "TIP"))[1]
    if worst == "TIP":
        return "REPLACE_TIP", f"Blunt/asymmetric tip (R_tip={tip_info['r_tip_nm']:.1f} nm); replace probe"
    if worst == "FB":
        sub = min(
            (fb_info["s_ring"], "REDUCE_PID_GAIN", "High-frequency feedback ringing; reduce I-gain"),
            (fb_info["s_lag"], "SLOW_SCAN_OR_INCREASE_GAIN", f"Trace-retrace lag ({fb_info['lag_nm']:.1f} nm); slow scan or raise gain"),
            (fb_info["s_edge"], "TUNE_PID_EDGE", "Edge overshoot/parachuting; tune PID/setpoint"),
            (fb_info["s_scar"], "ADJUST_SETPOINT_SCARS", "Slow-axis line scars; stabilize setpoint/sample"),
            key=lambda x: x[0],
        )
        return sub[1], sub[2]
    return "REDUCE_NOISE_OR_SLOW_SCAN", f"Low coherent SNR ({snr_info['snr_db']:.1f} dB); slow scan or increase setpoint"


def score_afm_pair(
    trace: np.ndarray,
    retrace: np.ndarray,
    pixel_nm: float = 2.0,
    include_curves: bool = False,
) -> dict:
    """Compute complete AFM-Q physics-decomposed score for a Trace/Retrace pair."""
    retrace_aligned, dx_px, dy_px = align_trace_retrace(trace, retrace)

    b = 16
    t_crop = trace[b:-b, b:-b]
    r_crop = retrace_aligned[b:-b, b:-b]

    t_row = _row_level(t_crop)
    r_row = _row_level(r_crop)

    snr_info = compute_q_snr(t_row, r_row, pixel_nm=pixel_nm)
    fb_info = compute_q_fb(
        trace_raw=trace,
        retrace_raw=retrace,
        t_row=t_row,
        r_row=r_row,
        dx_px=dx_px,
        dy_px=dy_px,
        sigma_coh_nm=snr_info["sigma_coh_nm"],
        pixel_nm=pixel_nm,
    )
    tip_info = compute_q_tip(t_row, r_row, snr_info=snr_info, pixel_nm=pixel_nm)
    # Use identical aligned, cropped (t_crop, r_crop) for fair apples-to-apples baseline comparison
    baselines = compute_naive_baselines(t_crop, r_crop)

    eps = 0.5
    q_total = float(
        ((snr_info["Q_SNR"] + eps) ** 0.40)
        * ((fb_info["Q_fb"] + eps) ** 0.35)
        * ((tip_info["Q_tip"] + eps) ** 0.25)
        - eps
    )
    q_total = float(np.clip(q_total, 0.0, 100.0))

    action_code, action_msg = diagnose_action(snr_info, fb_info, tip_info)

    result = {
        "Q_total": q_total,
        "Q_SNR": snr_info["Q_SNR"],
        "Q_fb": fb_info["Q_fb"],
        "Q_tip": tip_info["Q_tip"],
        "action": action_code,
        "action_detail": action_msg,
        "f_coh": snr_info["f_coh"],
        "f_cut": snr_info["f_cut"],
        "f_cut_fast": snr_info["f_cut_fast"],
        "f_cut_slow": snr_info["f_cut_slow"],
        "res_nm": snr_info["res_nm"],
        "snr_db": snr_info["snr_db"],
        "sigma_coh_nm": snr_info["sigma_coh_nm"],
        "sigma_noise_nm": snr_info["sigma_noise_nm"],
        "rms_nm": snr_info["rms_nm"],
        "featureless_substrate": snr_info["featureless_substrate"],
        "lag_px": fb_info["lag_px"],
        "lag_nm": fb_info["lag_nm"],
        "edge_dir": fb_info["edge_dir"],
        "edge_skew": fb_info["edge_skew"],
        "scar_row_ratio": fb_info["scar_row_ratio"],
        "ring_frac": fb_info["ring_frac"],
        "r_tip_nm": tip_info["r_tip_nm"],
        "tip_asym": tip_info["tip_asym"],
        "f_hi_k": tip_info["f_hi_k"],
        **baselines,
    }
    if include_curves:
        result["curves"] = {
            "frc_2d": snr_info["frc_2d"],
            "frc_fast": snr_info["frc_fast"],
            "frc_slow": snr_info["frc_slow"],
            "thresh_2d": snr_info["thresh_2d"],
            "flc": snr_info["flc"],
            "cross_ring": snr_info["cross_ring"],
        }
    return result
