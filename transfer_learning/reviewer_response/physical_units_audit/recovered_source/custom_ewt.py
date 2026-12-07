# ewt_fast.py
# -----------------------------------------------------------------------------
# Faster / cleaner EWT1D (Empirical Wavelet Transform) for 1D real signals.
# Key speedups vs the original ewtpy snippet:
#   - rFFT/irFFT (real FFT) instead of full FFT
#   - vectorized local maxima/minima detection (no Python loops)
#   - vectorized Meyer filter construction (no per-frequency loops)
#   - vectorized subband extraction (all bands at once via broadcasting)
#   - scipy.ndimage uniform_filter1d / gaussian_filter1d (fast C-impl)
#
# Notes:
#   - The API is intentionally close to the original.
#   - Boundaries returned are in radians, normalized to [0, pi].
#   - If you need exact MATLAB parity, expect tiny numerical differences.
# -----------------------------------------------------------------------------

from __future__ import annotations

import numpy as np

try:
    from scipy.ndimage import gaussian_filter1d, uniform_filter1d
except Exception as e:
    raise ImportError(
        "This faster implementation requires SciPy (scipy.ndimage). "
        "Install it with `pip install scipy`."
    ) from e


# -----------------------------
# Public entry point
# -----------------------------
def EWT1D(
    f: np.ndarray,
    N: int = 5,
    log: int = 0,
    detect: str = "locmax",
    completion: int = 0,
    reg: str = "average",
    lengthFilter: int = 10,
    sigmaFilter: float = 5.0,
):
    """
    Perform Empirical Wavelet Transform (EWT) of a 1D real signal.

    Parameters
    ----------
    f : array_like
        Input 1D signal (real).
    N : int
        Maximum number of modes (=> number of bands = N; number of boundaries = N-1).
    log : {0,1}
        If 1, apply log to the magnitude spectrum before boundary detection.
    detect : {'locmax','locmaxmin','locmaxminf'}
        Boundary detection strategy (see EWT_Boundaries_Detect).
    completion : {0,1}
        If 1, completes missing boundaries by splitting the last band.
    reg : {'none','gaussian','average'}
        Regularization of spectrum before detecting maxima/minima.
    lengthFilter : int
        Filter width for 'average' or support width for 'gaussian' style.
    sigmaFilter : float
        Std for gaussian filtering.

    Returns
    -------
    ewt : ndarray, shape (len(f), nbands)
        Extracted subbands in time domain. Column 0 is scaling/low-frequency.
    mfb_r : ndarray, shape (n_freq, nbands)
        Filter bank in rFFT domain (only nonnegative freqs). nbands = len(boundaries)+1.
    boundaries : ndarray, shape (nbounds,)
        Boundaries in radians in (0, pi).
    """
    f = np.asarray(f, dtype=float).ravel()
    n = f.size

    # --- 1) One-sided magnitude spectrum for boundary detection (fast rFFT) ---
    F = np.fft.rfft(f)
    ff = np.abs(F)  # length n_freq = n//2 + 1

    # --- 2) Detect boundaries in index units then convert to radians ---
    b_idx = EWT_Boundaries_Detect(
        ff,
        log=log,
        detect=detect,
        N=N,
        reg=reg,
        lengthFilter=lengthFilter,
        sigmaFilter=sigmaFilter,
    )
    # original code did: boundaries*pi/round(ff.size)
    # here ff.size == n_freq
    boundaries = (np.asarray(b_idx, dtype=float) * np.pi) / int(round(ff.size))

    if completion == 1 and boundaries.size < (N - 1):
        boundaries = EWT_Boundaries_Completion(boundaries, NT=(N - 1))

    # --- 3) Mirror extension (same spirit as original, but simpler/faster) ---
    # original: ltemp = ceil(n/2), mirror left f[0:ltemp-1] and right f[-ltemp-1:-1]
    ltemp = int(np.ceil(n / 2))
    left = f[: ltemp - 1][::-1] if ltemp > 1 else np.empty((0,), dtype=float)
    right = (
        f[-ltemp - 1 : -1][::-1] if (ltemp + 1) <= n else np.empty((0,), dtype=float)
    )
    fMirr = np.concatenate([left, f, right], axis=0)
    n_m = fMirr.size

    # --- 4) Build filter bank in rFFT domain (only nonnegative freqs) ---
    mfb_r = EWT_Meyer_FilterBank_rfft(boundaries, n_m)

    # --- 5) Filter all bands at once (broadcast) and inverse rFFT ---
    Fm = np.fft.rfft(fMirr)  # (n_freq_m,)
    # (n_freq_m, 1) * (n_freq_m, nbands) => (n_freq_m, nbands)
    Y = Fm[:, None] * mfb_r
    ewt_full = np.fft.irfft(Y, n=n_m, axis=0)  # (n_m, nbands)

    # --- 6) Unmirror (match original cropping: ewt[ltemp-1:-ltemp,:]) ---
    if ltemp > 0:
        ewt = ewt_full[ltemp - 1 : -ltemp, :]
    else:
        ewt = ewt_full

    # numerical sanity: return real
    ewt = np.asarray(ewt, dtype=float)

    return ewt, mfb_r, boundaries


# -----------------------------
# Boundary detection
# -----------------------------
def EWT_Boundaries_Detect(
    ff: np.ndarray,
    log: int,
    detect: str,
    N: int,
    reg: str,
    lengthFilter: int,
    sigmaFilter: float,
):
    """
    Detect boundaries (indices) in the 1-sided spectrum magnitude.

    Returns integer-like indices (float array), consistent with original behavior
    of returning `boundaries + 1`.
    """
    ff = np.asarray(ff, dtype=float).ravel()

    if log == 1:
        # avoid -inf
        ff = np.log(np.maximum(ff, np.finfo(float).tiny))

    # Regularization (fast ndimage)
    if reg == "average":
        # uniform_filter1d handles edges well and is fast
        presig = uniform_filter1d(ff, size=max(1, int(lengthFilter)), mode="nearest")
    elif reg == "gaussian":
        presig = gaussian_filter1d(ff, sigma=float(sigmaFilter), mode="nearest")
    else:
        presig = ff

    if detect == "locmax":
        boundaries = LocalMax(presig, N)
    elif detect == "locmaxmin":
        boundaries = LocalMaxMin(presig, N, fm=None)
    elif detect == "locmaxminf":
        boundaries = LocalMaxMin(presig, N, fm=ff)
    else:
        raise ValueError(
            f"Unknown detect='{detect}'. Use 'locmax','locmaxmin','locmaxminf'."
        )

    # original returned boundaries+1 (1-based-ish shift)
    return boundaries + 1.0


def LocalMax(ff: np.ndarray, N: int) -> np.ndarray:
    """
    Midpoints between the (N-1) largest local maxima (computed on ff).
    Returns (N-1) boundaries in index units (float), sorted ascending.
    """
    ff = np.asarray(ff, dtype=float).ravel()
    nb = max(0, int(N) - 1)
    if nb == 0 or ff.size < 3:
        return np.zeros((0,), dtype=float)

    # Local maxima mask (vectorized)
    mid = ff[1:-1]
    is_max = (ff[:-2] < mid) & (mid > ff[2:])
    max_pos = np.nonzero(is_max)[0] + 1  # shift for slice

    if max_pos.size == 0:
        return np.zeros((0,), dtype=float)

    # Pick nb maxima by value, then sort by position
    vals = ff[max_pos]
    k = min(nb, max_pos.size)

    # argpartition for O(n) selection, then sort by value desc to be stable
    top_idx = np.argpartition(vals, -k)[-k:]
    top_pos = max_pos[top_idx]
    # sort maxima positions ascending (important for midpoints)
    top_pos = np.sort(top_pos)

    # boundaries are midpoints between consecutive selected maxima,
    # with the first boundary between 0 and the first max (as in original)
    # original did: bound[i] = (a + maxidxs[i])/2 with a=0 for i==0
    a = np.concatenate(([0], top_pos[:-1]))
    b = top_pos
    bound = (a + b) / 2.0

    return bound.astype(float)


def LocalMaxMin(f: np.ndarray, N: int, fm: np.ndarray | None = None) -> np.ndarray:
    """
    Lowest local minima between the (N-1) largest local maxima.
    If fm is provided, minima are computed on fm while maxima on f.
    """
    f = np.asarray(f, dtype=float).ravel()
    nb = max(0, int(N) - 1)
    if nb == 0 or f.size < 3:
        return np.zeros((0,), dtype=float)

    f2 = f if fm is None else np.asarray(fm, dtype=float).ravel()
    if f2.size != f.size:
        raise ValueError("fm must have the same length as f (spectrum length).")

    # maxima on f
    mid = f[1:-1]
    is_max = (f[:-2] < mid) & (mid > f[2:])
    max_pos = np.nonzero(is_max)[0] + 1

    if max_pos.size == 0:
        return np.zeros((0,), dtype=float)

    # select top nb maxima by amplitude, then sort by position
    vals = f[max_pos]
    k = min(nb, max_pos.size)
    top_idx = np.argpartition(vals, -k)[-k:]
    Imax = np.sort(max_pos[top_idx])

    # minima mask on f2
    mid2 = f2[1:-1]
    is_min = (f2[:-2] > mid2) & (mid2 < f2[2:])
    min_pos = np.nonzero(is_min)[0] + 1
    if min_pos.size == 0:
        # no minima => fall back to midpoints between maxima (close to locmax behavior)
        a = np.concatenate(([1], Imax[:-1]))
        b = Imax
        return (a + b) / 2.0

    # For each interval (a, b) pick the *lowest* minima (ties -> take middle tie)
    bounds = np.zeros((Imax.size,), dtype=float)
    for i in range(Imax.size):
        a = 1 if i == 0 else int(Imax[i - 1])
        b = int(Imax[i])

        # candidate minima strictly within [a, b)
        cand = min_pos[(min_pos >= a) & (min_pos < b)]
        if cand.size == 0:
            # no minima in interval -> midpoint as fallback
            bounds[i] = (a + b) / 2.0
            continue

        cand_vals = f2[cand]
        mn = np.min(cand_vals)
        ties = cand[cand_vals == mn]
        # choose middle tie (as original attempted)
        bounds[i] = ties[len(ties) // 2] - 1

    return bounds.astype(float)


# -----------------------------
# Boundary completion (BUGFIX: must return)
# -----------------------------
def EWT_Boundaries_Completion(boundaries: np.ndarray, NT: int) -> np.ndarray:
    """
    Complete boundaries to reach NT boundaries by equally splitting last band.
    boundaries in radians.
    """
    boundaries = np.asarray(boundaries, dtype=float).ravel()
    if boundaries.size == 0:
        # If we have no boundary, split (0, pi) into NT+1 equal pieces and take NT boundaries
        return (np.arange(1, NT + 1, dtype=float) * np.pi) / (NT + 1)

    if boundaries.size >= NT:
        return boundaries[:NT]

    Nd = NT - boundaries.size
    deltaw = (np.pi - boundaries[-1]) / (Nd + 1)
    extra = boundaries[-1] + deltaw * np.arange(1, Nd + 1, dtype=float)
    return np.concatenate([boundaries, extra], axis=0)


# -----------------------------
# Meyer filter bank (vectorized, rFFT domain)
# -----------------------------
def EWT_Meyer_FilterBank_rfft(boundaries: np.ndarray, Nsig: int) -> np.ndarray:
    """
    Build Meyer filter bank directly on nonnegative frequencies (rFFT grid).

    Returns
    -------
    mfb_r : ndarray, shape (Nsig//2+1, nbands)
        Filters on [0, pi] (inclusive). nbands = len(boundaries)+1.
    """
    boundaries = np.asarray(boundaries, dtype=float).ravel()
    if np.any(boundaries <= 0) or np.any(boundaries >= np.pi):
        # boundaries must be in (0, pi)
        boundaries = boundaries[(boundaries > 0) & (boundaries < np.pi)]

    Npic = boundaries.size
    nbands = Npic + 1
    nfreq = Nsig // 2 + 1  # rFFT length

    # frequency grid in radians in [0, pi]
    # rfft frequencies: k * 2*pi/Nsig, k=0..Nsig/2; map to omega=abs(w) in [0, pi]
    omega = (2.0 * np.pi / Nsig) * np.arange(nfreq, dtype=float)
    # fold into [0, pi] for rFFT: omega already in [0, pi]
    aw = omega

    # compute gamma (same logic as original, with safe handling)
    gamma = 1.0
    if Npic >= 2:
        r = (boundaries[1:] - boundaries[:-1]) / (boundaries[1:] + boundaries[:-1])
        gamma = float(np.min(np.concatenate([r, [gamma]])))
    if Npic >= 1:
        r_last = (np.pi - boundaries[-1]) / (np.pi + boundaries[-1])
        gamma = min(gamma, float(r_last))
    gamma = (1.0 - 1.0 / max(2, Nsig)) * gamma  # strictly less than min

    # allocate filter bank in rFFT domain
    mfb = np.zeros((nfreq, nbands), dtype=float)

    # scaling function (low-pass) around boundary[0]
    if Npic == 0:
        # trivial case: only scaling (all-pass in [0, pi])
        mfb[:, 0] = 1.0
        return mfb

    w1 = boundaries[0]
    an = 1.0 / (2.0 * gamma * w1)
    pbn = (1.0 + gamma) * w1
    mbn = (1.0 - gamma) * w1

    # yms = 1 for aw<=mbn, cos transition for mbn<=aw<=pbn
    yms = np.zeros_like(aw)
    yms[aw <= mbn] = 1.0
    mask = (aw >= mbn) & (aw <= pbn)
    yms[mask] = np.cos(0.5 * np.pi * EWT_beta_np(an * (aw[mask] - mbn)))
    mfb[:, 0] = yms

    # wavelets for each band
    # bands: [w1,w2], ..., [w_{Npic-1}, w_{Npic}], and last [w_{Npic}, pi]
    for k in range(Npic - 1):
        mfb[:, k + 1] = EWT_Meyer_Wavelet_rfft(
            boundaries[k], boundaries[k + 1], gamma, aw
        )
    mfb[:, Npic] = EWT_Meyer_Wavelet_rfft(boundaries[-1], np.pi, gamma, aw)

    return mfb


def EWT_Meyer_Wavelet_rfft(
    wn: float, wm: float, gamma: float, aw: np.ndarray
) -> np.ndarray:
    """
    Vectorized Meyer wavelet in rFFT domain on [0, pi].

    wn, wm: band edges (radians), gamma: transition ratio, aw: omega grid (radians).
    """
    wn = float(wn)
    wm = float(wm)
    aw = np.asarray(aw, dtype=float)

    ymw = np.zeros_like(aw)

    an = 1.0 / (2.0 * gamma * wn) if wn > 0 else 0.0
    am = 1.0 / (2.0 * gamma * wm) if wm > 0 else 0.0

    pbn = (1.0 + gamma) * wn
    mbn = (1.0 - gamma) * wn
    pbm = (1.0 + gamma) * wm
    mbm = (1.0 - gamma) * wm

    # passband
    mask1 = (aw >= pbn) & (aw <= mbm)
    ymw[mask1] = 1.0

    # upper transition (cos)
    mask2 = (aw >= mbm) & (aw <= pbm)
    if np.any(mask2):
        ymw[mask2] = np.cos(0.5 * np.pi * EWT_beta_np(am * (aw[mask2] - mbm)))

    # lower transition (sin)
    mask3 = (aw >= mbn) & (aw <= pbn)
    if np.any(mask3):
        ymw[mask3] = np.sin(0.5 * np.pi * EWT_beta_np(an * (aw[mask3] - mbn)))

    return ymw


# -----------------------------
# Beta polynomial (vectorized)
# -----------------------------
def EWT_beta_np(x: np.ndarray) -> np.ndarray:
    """
    Vectorized version of the beta polynomial used in Meyer construction.
    Clamped to [0,1].
    """
    x = np.asarray(x, dtype=float)
    x = np.clip(x, 0.0, 1.0)
    # (x^4) * (35 - 84x + 70x^2 - 20x^3)
    x2 = x * x
    x3 = x2 * x
    x4 = x2 * x2
    return x4 * (35.0 - 84.0 * x + 70.0 * x2 - 20.0 * x3)
