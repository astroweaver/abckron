"""PSF growth curve of the Kron image (centered encircled energy, aperpy normalization).

Ported from v03b `common.growth_curves` (MINERVA study study, the study code).
The curve is measured with SEP exact circles centered on the PSF peak. Totals are defined against
aperpy's encircled-energy normalization: `norm` is fitted so that aperpy's half-pixel-offset curve
matches the release's point-source floors 1/EE of the aperture set (MINERVA 0.95942), or given as
a number (REVIEW R11). `release_floors` reads those floors from a release SUPER catalog, for the
`[photometry] ee_floors` of a new field.
"""
from __future__ import annotations

import hashlib
import logging
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import sep
from astropy.io import fits

log = logging.getLogger(__name__)

R_GRID_PIX = np.concatenate([np.arange(0.25, 50.0, 0.25), [50.0]])


@dataclass
class GrowthCurve:
    """Centered encircled energy EE(r) = norm * interp(r, r_pix, ee).

    Attributes:
        r_pix: radii (pixels).
        ee: centered curve of growth of the unit-sum PSF, made non-decreasing.
        norm: normalization to aperpy's encircled-energy convention.
        psf_sha256: SHA-256 of the PSF file it was measured from ("" if unknown).
    """

    r_pix: np.ndarray
    ee: np.ndarray
    norm: float
    psf_sha256: str = ""

    def __call__(self, r_pix: np.ndarray | float) -> np.ndarray:
        return self.norm * np.interp(r_pix, self.r_pix, self.ee)

    def to_dict(self) -> dict:
        return {"r_pix": self.r_pix.tolist(), "ee": self.ee.tolist(), "norm": self.norm, "psf_sha256": self.psf_sha256}

    @classmethod
    def from_dict(cls, d: dict) -> GrowthCurve:
        return cls(np.array(d["r_pix"], float), np.array(d["ee"], float), float(d["norm"]), d.get("psf_sha256", ""))

    @classmethod
    def from_psf(cls, psf_path: str | Path, aperture_radii_pix: np.ndarray, ee_norm: float | str,
                 ee_floors: tuple[float, ...] = ()) -> GrowthCurve:
        """Measure the growth curve of a PSF image.

        Args:
            psf_path: FITS image of the (matched) PSF, odd square, peak at the center pixel.
            aperture_radii_pix: radii of the aperture set (pixels), for the floor fit.
            ee_norm: a number, or "floors" to fit the normalization to `ee_floors`.
            ee_floors: release point-source floors 1/EE, one per aperture.
        """
        psf_path = Path(psf_path)
        psf = np.ascontiguousarray(np.asarray(fits.getdata(psf_path), dtype=np.float64))
        if psf.ndim != 2 or psf.shape[0] != psf.shape[1]:
            raise ValueError(f"PSF must be a square 2-D image: {psf_path} {psf.shape}")
        psf /= psf.sum()
        c = (psf.shape[0] - 1) / 2.0
        r = R_GRID_PIX
        cen, _, _ = sep.sum_circle(psf, np.full(r.size, c), np.full(r.size, c), r, subpix=0)
        if isinstance(ee_norm, str):
            if ee_norm != "floors":
                raise ValueError("ee_norm must be a number or 'floors'")
            floors = np.asarray(ee_floors, float)
            if floors.size != np.size(aperture_radii_pix):
                raise ValueError(f"ee_norm = 'floors' needs one release floor per aperture in [photometry] ee_floors, "
                                 f"got {floors.size}; read them with: abckron floors --catalog SUPER_CATALOG.fits")
            off, _, _ = sep.sum_circle(psf, np.full(r.size, c + 0.5), np.full(r.size, c + 0.5), r, subpix=0)
            ee_off_ap = np.interp(np.asarray(aperture_radii_pix, float), r, off)
            ok = np.isfinite(floors)
            if ok.sum() < 2:
                raise ValueError("ee_norm = 'floors' needs at least two finite release floors")
            norm = float(np.median((1.0 / floors[ok]) / ee_off_ap[ok]))
            resid = norm * np.interp(aperture_radii_pix, r, np.maximum.accumulate(off)) * floors - 1
            log.info("growth curve: norm %.5f fitted to the release floors; residuals %s", norm, np.round(resid, 4))
        else:
            norm = float(ee_norm)
            log.info("growth curve: norm %.5f from the configuration", norm)
        sha = hashlib.sha256(psf_path.read_bytes()).hexdigest()
        return cls(r.copy(), np.maximum.accumulate(cen), norm, sha)


def release_floors(catalog: Mapping[str, np.ndarray], diameters_arcsec: tuple[float, ...], rtol: float = 1e-6,
                   use_aper: str = "use_aper", use_circle: str = "use_circle", tot_cor: str = "tot_cor",
                   allow_missing: bool = False) -> np.ndarray:
    """Point-source floors 1/EE of the aperture set, read from an aperpy SUPER catalog.

    For rows with use_circle = 1, aperpy's total correction `tot_cor` is the floor 1/EE(r_A) of the
    row's aperture `use_aper` (a diameter in arcsec), so each aperture's floor is the common value of
    those rows. On MINERVA v1.2 LW this gives 2.265115, 1.557899, 1.357699, 1.204449, 1.164208,
    1.114007 for D020-D140 (the configured floors are these rounded to 5 decimals).

    Args:
        catalog: columns of the release catalog (an astropy Table or a dict of arrays).
        diameters_arcsec: the aperture set.
        rtol: largest relative spread allowed among an aperture's use_circle rows.
        use_aper, use_circle, tot_cor: catalog column names.
        allow_missing: return NaN (with a warning) for an aperture without use_circle rows instead of
            raising; a release whose smallest use_aper is larger than the first aperture (UNCOVER v5.2.0
            uses D032 and up) has no D020 floor. The normalization fit uses the finite floors only.

    Raises:
        ValueError: an aperture has no use_circle row (unless allow_missing), or its rows disagree beyond rtol.
    """
    ua = np.asarray(catalog[use_aper], float)
    uc = np.asarray(catalog[use_circle], float) == 1
    tc = np.asarray(catalog[tot_cor], float)
    floors = np.empty(len(diameters_arcsec))
    for j, d in enumerate(diameters_arcsec):
        v = tc[uc & np.isclose(ua, d, rtol=0, atol=1e-6) & np.isfinite(tc)]
        if v.size == 0:
            if not allow_missing:
                raise ValueError(f"no use_circle row with use_aper = {d} in the catalog")
            log.warning("no use_circle row with use_aper = %s: floor left NaN (the norm fit uses the others)", d)
            floors[j] = np.nan
            continue
        floors[j] = np.median(v)
        if np.ptp(v) > rtol * floors[j]:
            raise ValueError(f"use_circle rows of use_aper = {d} disagree: tot_cor {v.min()}..{v.max()}")
        log.info("release floor of D%03d: %.6f from %d use_circle rows", round(d * 100), floors[j], v.size)
    return floors
