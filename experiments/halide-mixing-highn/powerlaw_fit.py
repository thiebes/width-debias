"""The field-standard power-law fit of the MSD, MSD = 2 D t^alpha, that the high-N scripts share.

The committed high-N tables were made with exactly this function, including its
starting point and its exponent bounds, so it stays identical to them: merging
it with the similar fits in other sets (which start D from a different floor)
could move those tables. The exponent bounds keep the fit away from
unphysical values; a fit that stops at 2.0 reads as pinned at the ballistic
limit, not as a measurement.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import curve_fit

ALPHA_BOUNDS = (0.2, 2.0)    # power-law fit bounds on the exponent


def fit_msd_powerlaw(t: np.ndarray, var: np.ndarray,
                     mask: np.ndarray | None = None) -> tuple[float, float]:
    """Field-standard MSD = 2 D t^alpha fit; returns (D, alpha) with D in nm^2/ns.

    MSD uses the fitted t=0 width (``var - var[0]``); the fit runs over t > 0 with
    NaN frames dropped, and ``mask`` restricts it to frames above the cutoff.
    """
    msd = var - var[0]
    keep = (t > 0) & np.isfinite(msd)
    if mask is not None:
        keep = keep & mask
    if keep.sum() < 3:
        return np.nan, np.nan
    try:
        popt, _ = curve_fit(
            lambda tt, d, a: 2.0 * d * tt ** a, t[keep], msd[keep],
            p0=[max(msd[keep][-1] / (2.0 * t[keep][-1]), 1e-3), 1.0],
            bounds=([0.0, ALPHA_BOUNDS[0]], [np.inf, ALPHA_BOUNDS[1]]), maxfev=20000)
        return float(popt[0]), float(popt[1])
    except (RuntimeError, ValueError):
        return np.nan, np.nan
