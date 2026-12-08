"""Optional aperpy comparison: the production total of the release catalog (REVIEW D6, package lens).

Ported from the study's `common.growth_curves` (offset curve) and `common.production_total` (MINERVA
study v03b, the study code; aperpy checkout 4822006, MINERVA v1.2 conventions). Nothing
here enters a abckron total; `abckron.validate` uses the production aperture correction as a closure
observable of the R injections.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import sep
from astropy.io import fits

from abckron.psf import R_GRID_PIX, GrowthCurve


def offset_growth_curve(psf_path: str | Path, norm: float) -> GrowthCurve:
    """aperpy's `psf_cog` growth curve: apertures centered at shape/2, half a pixel off the PSF peak.

    Args:
        psf_path: matched PSF (odd square, peak at the center pixel).
        norm: encircled-energy normalization (the same as the centered curve's).
    """
    psf = np.ascontiguousarray(np.asarray(fits.getdata(psf_path), dtype=np.float64))
    psf /= psf.sum()
    c = (psf.shape[0] - 1) / 2.0
    r = R_GRID_PIX
    off, _, _ = sep.sum_circle(psf, np.full(r.size, c + 0.5), np.full(r.size, c + 0.5), r, subpix=0)
    return GrowthCurve(r.copy(), np.maximum.accumulate(off), float(norm))


def production_total(f_aper: np.ndarray, f_auto: np.ndarray, r_kron_circ: np.ndarray, aper_idx: np.ndarray,
                     radii_pix: np.ndarray, ee: GrowthCurve) -> dict[str, np.ndarray]:
    """aperpy tot_cor (floored, use_circle) at the chosen aperture.

    Args:
        f_aper: (N, n_ap) circular fluxes on the Kron image.
        f_auto: (N,) masked, area-filled Kron fluxes.
        r_kron_circ: (N,) circularized Kron radius (pixels).
        aper_idx: (N,) index of the color aperture (use_aper).
        radii_pix: aperture radii (pixels).
        ee: growth curve used for the corrections (aperpy: `offset_growth_curve`).

    Returns:
        tot_cor, use_circle, flag_kron (non-finite or non-positive Kron flux), f_aper_use, total, min_corr.
    """
    n = f_auto.size
    fa = f_aper[np.arange(n), aper_idx]
    r_ap = radii_pix[aper_idx]
    rk = np.asarray(r_kron_circ, float).copy()
    fk = np.asarray(f_auto, float).copy()
    bad = ~np.isfinite(fk) | (fk <= 0) | ~np.isfinite(fa)
    use_circle = (rk < r_ap) | (fk <= fa) | bad
    rk[use_circle] = r_ap[use_circle]
    fk[use_circle] = fa[use_circle]
    with np.errstate(divide="ignore", invalid="ignore"):
        tot_cor = fk / ee(rk) / fa
    min_corr = 1.0 / ee(r_ap)
    low = ~np.isfinite(tot_cor) | (tot_cor < min_corr)
    use_circle |= low
    tot_cor[use_circle] = min_corr[use_circle]
    return {"tot_cor": tot_cor, "use_circle": use_circle, "flag_kron": bad, "f_aper_use": fa,
            "total": fa * tot_cor, "min_corr": min_corr}
