"""Photometric-redshift selection function of injected sources (separate from the ABC-Kron total).

ABC-Kron gives one total for the whole SED; the colors come from the color-aperture fluxes. The detection
completeness of `abckron.completeness` therefore covers detection and the total only. A luminosity function selected
by photometric redshift also needs the probability that a source at true (M_UV, z) is assigned to the redshift bin.
This module measures it the standard way, on the same injections:

1. SED library: rest-frame SEDs of real galaxies, the best-fit template combinations of an eazy-py fit (the survey's own
   photo-z run, e.g. DJA's ``.eazypy.h5``) of sources in a redshift range with a minimum S/N.
2. Each injected source gets a redshift and the SED of a real source (a high-redshift library for the completeness, or a
   real source of the same magnitude at any redshift for the contamination), scaled so that its long-wavelength flux
   equals the injected true total, and per-band fluxes and errors in the catalog's photometric system: the errors are
   those of the real catalog source nearest to the injected position (the local depth in every band), and Gaussian
   noise is added.
3. One eazy-py run on the whole injection catalog with the survey's templates and zeropoints gives z_ml and
   p(z) for every injected source.
4. The selection function S(M_UV, z) is the fraction of detected injections (``abckron`` detection, S/N cut) whose
   photometric redshift selects them: z_ml in the bin, or the probability P(z in bin) for a P(z)-weighted count.

eazy-py is an optional dependency, imported inside the functions.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import numpy as np

log = logging.getLogger(__name__)


@dataclass
class EazySetup:
    """The survey's eazy-py setup, read from its HDF5 file (``eazy.hdf5.write_hdf5``).

    Attributes:
        h5file: the HDF5 file.
        flux_columns, err_columns: catalog columns in filter order.
        pivot: filter pivot wavelengths (Angstrom), in the same order.
        zp: zeropoint corrections per filter.
        fnu, efnu: the real catalog's fluxes and errors (catalog units), NaN where not observed.
        ra, dec: positions of the real catalog sources (deg).
        coeffs: best-fit template coefficients of the real sources at their z_ml.
        zml: their maximum-likelihood redshifts.
    """

    h5file: Path
    flux_columns: list[str]
    err_columns: list[str]
    pivot: np.ndarray
    zp: np.ndarray
    fnu: np.ndarray
    efnu: np.ndarray
    ra: np.ndarray
    dec: np.ndarray
    coeffs: np.ndarray
    zml: np.ndarray

    @classmethod
    def read(cls, h5file: str | Path) -> EazySetup:
        import h5py

        with h5py.File(h5file, "r") as f:
            c, fit = f["cat"], f["fit"]
            dec = lambda a: [s.decode() if isinstance(s, bytes) else str(s) for s in a]
            fnu = np.asarray(c["fnu"][:], float)
            efnu = np.asarray(c["efnu_orig"][:], float)
            ok = np.asarray(c["ok_data"][:], bool)
            fnu[~ok], efnu[~ok] = np.nan, np.nan
            return cls(Path(h5file).resolve(), dec(c["flux_columns"][:]), dec(c["err_columns"][:]),
                       np.asarray(c["pivot"][:]), np.asarray(c["zp"][:]), fnu, efnu, np.asarray(c["ra"][:]),
                       np.asarray(c["dec"][:]),
                       np.asarray(fit["coeffs_best"][:], float), np.asarray(fit["zml"][:], float))

    def photoz(self, catalog_file: str | Path, eazy_dir: str | Path | None = None) -> object:
        """An eazy-py PhotoZ with the survey's parameters, templates, template grid and zeropoints on a new catalog.

        Args:
            catalog_file: the catalog to fit (``write_catalog``).
            eazy_dir: the directory from which the survey's relative paths (templates/, filter file, prior) resolve;
                default: the folder of the HDF5 file (DJA's layout).
        """
        import contextlib

        import h5py
        from eazy import hdf5, photoz

        param = hdf5.param_from_hdf5(str(self.h5file))
        _, trans = hdf5.cat_from_hdf5(str(self.h5file))
        param["CATALOG_FILE"] = str(Path(catalog_file).resolve())
        param["CATALOG_FORMAT"] = "fits"
        with h5py.File(self.h5file, "r") as f, contextlib.chdir(eazy_dir or self.h5file.parent):
            pz = photoz.PhotoZ(param_file=None, translate_file=trans, zeropoint_file=None, params=param.params,
                               load_prior=False, load_products=False, tempfilt_data=f["fit/tempfilt"][:])
            pz.tempfilt.scale = f["fit/tempfilt_scale"][:]
            pz.zp = np.asarray(f["cat/zp"][:])
            pz.templates = hdf5.templates_from_hdf5(str(self.h5file), igm_kwargs=param.igm_kwargs, verbose=False)
            self._prior_flags = (bool(f["fit/zml"].attrs["ZML_WITH_PRIOR"]),
                                 bool(f["fit/zml"].attrs["ZML_WITH_BETA_PRIOR"]))
        return pz


def model_fluxes(pz: object, coeffs: np.ndarray, z: np.ndarray) -> np.ndarray:
    """Template fluxes of fitted coefficients placed at redshifts z (zeropoint-corrected catalog units).

    At the fitted z_ml these reproduce the catalog fluxes times the zeropoint corrections (DJA PRIMER-UDS: within 2%
    in the median of S/N > 20 sources in the NIRCam broad bands).

    Uses the eazy-py template grid (IGM included) at the nearest grid redshift.
    """
    zgrid = np.asarray(pz.zgrid)
    iz = np.clip(np.searchsorted(zgrid, z), 0, len(zgrid) - 1)
    tf = np.asarray(pz.tempfilt.tempfilt) * np.asarray(pz.tempfilt.scale)[None, :, None]   # (NZ, NTEMP, NFILT), as
                                                                                            # TemplateGrid.__call__
    return np.einsum("nt,ntf->nf", coeffs, tf[iz])


def sed_library(setup: EazySetup, z_range: tuple[float, float], snr_min: float, snr_columns: list[int]) -> np.ndarray:
    """Indices of real sources whose fitted SEDs form the library: z_ml in z_range and S/N >= snr_min in the mean of
    the given filter indices."""
    f, e = setup.fnu[:, snr_columns], setup.efnu[:, snr_columns]
    snr = np.nansum(f, 1) / np.sqrt(np.nansum(e ** 2, 1))
    sel = (setup.zml >= z_range[0]) & (setup.zml < z_range[1]) & (snr >= snr_min) & np.isfinite(snr) \
        & (setup.coeffs.sum(1) > 0)
    log.info("SED library: %d sources with %.1f <= z_ml < %.1f and S/N >= %g", sel.sum(), *z_range, snr_min)
    return np.flatnonzero(sel)


def pick_by_magnitude(setup: EazySetup, m_target: np.ndarray, lw_columns: list[int], rng: np.random.Generator,
                      half_width: float = 0.25, snr_min: float = 0.0, min_bands: int = 5) -> np.ndarray:
    """For each target LW magnitude, a random real source (any redshift) within +-half_width mag, among the sources
    with LW S/N >= snr_min. Targets fainter or brighter than the donors take the faintest or brightest donors.

    The picked sources carry the catalog's mix of redshifts near that magnitude: injected with their own SEDs and
    redshifts (z_ml), dimmed or brightened to the target, they measure how often lower-redshift galaxies enter a
    high-redshift selection.
    """
    f = np.nanmean(setup.fnu[:, lw_columns] / setup.zp[lw_columns], 1)
    e = np.sqrt(np.nansum(setup.efnu[:, lw_columns] ** 2, 1)) / len(lw_columns)
    m_src = np.where(f > 0, 23.9 - 2.5 * np.log10(np.where(f > 0, f, 1.0)), np.nan)
    ok = np.isfinite(m_src) & (f / e >= snr_min) & (np.isfinite(setup.fnu).sum(1) >= min_bands) \
        & (setup.coeffs.sum(1) > 0) & np.isfinite(setup.zml) & (setup.zml > 0)
    idx = np.flatnonzero(ok)
    order = np.argsort(m_src[idx])
    ms = m_src[idx][order]
    m = np.clip(m_target, ms[0] + half_width, ms[-1] - half_width)
    lo = np.searchsorted(ms, m - half_width)
    hi = np.maximum(np.searchsorted(ms, m + half_width), lo + 1)
    return idx[order][lo + (rng.random(len(m)) * (hi - lo)).astype(int)]


def simulate_photometry(pz: object, setup: EazySetup, pick: np.ndarray, z: np.ndarray, total: np.ndarray,
                        ra: np.ndarray, dec: np.ndarray, lw_columns: list[int], rng: np.random.Generator,
                        noise_scale: float = 1.0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per-band catalog fluxes and errors of injected sources.

    Args:
        pz: the survey's PhotoZ (template grid).
        setup: the survey's eazy setup (real catalog errors, template coefficients).
        pick: index of the real source whose fitted SED each injected source gets.
        z: true redshifts of the injected sources.
        total: their true long-wavelength fluxes in catalog units (the injected total).
        ra, dec: their positions (deg), for the local errors.
        lw_columns: filter indices whose mean flux is set to ``total``.
        rng: random generator.
        noise_scale: the drawn noise is noise_scale x the catalog error (the returned errors, for the fit, stay the
            catalog errors): catalog errors from weight maps miss the correlated noise of drizzled mosaics.

    Returns:
        noisy fluxes, errors (NaN where the nearest real source has no data), noiseless fluxes; catalog units, i.e.
        the template fluxes divided by the zeropoint corrections, which eazy-py multiplies back when fitting.
    """
    from scipy.spatial import cKDTree

    model = model_fluxes(pz, setup.coeffs[pick], z) / setup.zp[None, :]
    lw = np.mean(model[:, lw_columns], 1)
    true = model * (total / np.where(lw > 0, lw, np.nan))[:, None]
    has = np.isfinite(setup.efnu).sum(1) >= 5
    cosd = np.cos(np.deg2rad(np.median(setup.dec)))
    tree = cKDTree(np.c_[setup.ra[has] * cosd, setup.dec[has]])
    _, j = tree.query(np.c_[ra * cosd, dec])
    err = setup.efnu[has][j]
    noisy = true + rng.standard_normal(true.shape) * np.nan_to_num(err) * noise_scale
    noisy[~np.isfinite(err)] = np.nan
    return noisy, err, true


def noise_scale_from_tails(snr_real: np.ndarray, snr_sim: np.ndarray, rng: np.random.Generator,
                           threshold: float = 2.0, grid: np.ndarray | None = None) -> np.ndarray:
    """Per-band factor by which the noise of simulated fluxes must grow to match the real catalog's negative S/N tail.

    The negative side of the S/N distribution is noise: true fluxes are not negative. For each band (column), the
    factor s is the one at which the simulated sources, with noise added to s times their catalog error, have the same
    fraction below -threshold as the real sources. Both sets should have the same magnitude range and population
    (e.g. the real detections and injections with SEDs of real sources, at the same observed magnitude); the result
    is at least 1 and at most the end of ``grid``.

    Args:
        snr_real, snr_sim: (n, bands) S/N with the catalog errors; NaN where not observed.
        rng: random generator for the extra noise.
        threshold: the tail is S/N < -threshold.
        grid: candidate factors (default 1.0 to 2.5 in steps of 0.05).
    """
    grid = np.arange(1.0, 2.501, 0.05) if grid is None else grid
    out = np.ones(snr_real.shape[1])
    for k in range(snr_real.shape[1]):
        xr, xs = snr_real[:, k], snr_sim[:, k]
        xr, xs = xr[np.isfinite(xr)], xs[np.isfinite(xs)]
        if xr.size < 100 or xs.size < 100:
            continue
        target = np.mean(xr < -threshold)
        z = rng.standard_normal(xs.size)
        frac = np.array([np.mean(xs + z * np.sqrt(s ** 2 - 1.0) < -threshold) for s in grid])
        out[k] = float(grid[np.argmin(np.abs(frac - target))])
    return out


def add_noise(fnu: np.ndarray, efnu: np.ndarray, scale: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Fluxes with Gaussian noise added so that the total noise is scale x efnu per band (scale >= 1), for fluxes
    that already carry noise of efnu."""
    extra = np.sqrt(np.clip(np.asarray(scale, float) ** 2 - 1.0, 0.0, None))
    return fnu + rng.standard_normal(fnu.shape) * np.nan_to_num(efnu) * extra[None, :]


def write_catalog(path: str | Path, setup: EazySetup, fnu: np.ndarray, efnu: np.ndarray) -> Path:
    """A FITS catalog with the survey's flux and error columns (-99 where not observed) for eazy-py."""
    from astropy.table import Table

    t = Table()
    t["id"] = np.arange(1, len(fnu) + 1)
    for k, (fc, ec) in enumerate(zip(setup.flux_columns, setup.err_columns, strict=True)):
        ok = np.isfinite(fnu[:, k]) & np.isfinite(efnu[:, k]) & (efnu[:, k] > 0)
        t[fc] = np.where(ok, fnu[:, k], -99.0)
        t[ec] = np.where(ok, efnu[:, k], -99.0)
    t.write(path, overwrite=True)
    return Path(path)


def fit_photoz(setup: EazySetup, catalog_file: str | Path, n_proc: int = 4, eazy_dir: str | Path | None = None
               ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """z_ml, the redshift grid and the normalized p(z) (rows) of a catalog, with the survey's eazy-py setup."""
    pz = setup.photoz(catalog_file, eazy_dir)
    prior, beta = setup._prior_flags
    pz.fit_catalog(n_proc=n_proc)
    pz.compute_lnp(prior=prior, beta_prior=beta)
    pz.evaluate_zml(prior=prior, beta_prior=beta)
    p = np.exp(pz.lnp - pz.lnp.max(1)[:, None])
    p /= np.trapezoid(p, pz.zgrid, axis=1)[:, None]
    return np.asarray(pz.zml, float), np.asarray(pz.zgrid, float), p


def p_quantiles(p: np.ndarray, zgrid: np.ndarray, q: tuple[float, ...] = (0.16, 0.5, 0.84)) -> np.ndarray:
    """Redshift quantiles (rows: sources, columns: q) of normalized p(z) rows."""
    cdf = np.concatenate([np.zeros((len(p), 1)), np.cumsum(0.5 * (p[:, 1:] + p[:, :-1]) * np.diff(zgrid), 1)], 1)
    cdf /= cdf[:, -1:]
    return np.array([[np.interp(qq, c, zgrid) for qq in q] for c in cdf])


def p_in_bin(p: np.ndarray, zgrid: np.ndarray, z_lo: float, z_hi: float) -> np.ndarray:
    """P(z_lo <= z < z_hi) of normalized p(z) rows."""
    m = (zgrid >= z_lo) & (zgrid <= z_hi)
    return np.trapezoid(p[:, m], zgrid[m], axis=1)


def color(f1: np.ndarray, f2: np.ndarray) -> np.ndarray:
    """AB color m1 - m2 of two fluxes; NaN where either flux is not positive or not observed, so that any cut on it
    fails."""
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where((f1 > 0) & (f2 > 0), -2.5 * np.log10(f1 / f2), np.nan)


def break_color(f_blue: np.ndarray, e_blue: np.ndarray, f_red: np.ndarray, limit_snr: float = 1.0) -> np.ndarray:
    """Lyman-break color m_blue - m_red, with a blue flux below limit_snr x its error replaced by that limit (the
    1-sigma upper limit for limit_snr = 1, as in Bouwens et al. 2015 and Endsley et al. 2023). NaN where the blue band
    was not observed or the red flux is not positive."""
    fb = np.where(f_blue / e_blue < limit_snr, limit_snr * e_blue, f_blue)
    return color(fb, f_red)


def chi2_opt(fluxes: np.ndarray, errors: np.ndarray) -> np.ndarray:
    """chi^2_opt = sum over bands of sign(f) (f / e)^2 (Bouwens et al. 2015), per row of (n, bands) arrays; bands not
    observed (NaN) contribute 0. Negative fluxes lower it, so noise does not mimic a detection."""
    s = fluxes / errors
    return np.nansum(np.sign(s) * s ** 2, axis=1)


def selection_function(m_uv: np.ndarray, z: np.ndarray, weight: np.ndarray, m_edges: np.ndarray,
                       z_edges: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Mean selection weight of injected sources per (M_UV, z) cell, and the number of sources per cell.

    ``weight`` is 0/1 (detected and selected) or a probability (detected x P(z in bin)); undetected sources count 0.
    """
    n, _, _ = np.histogram2d(m_uv, z, bins=(m_edges, z_edges))
    w, _, _ = np.histogram2d(m_uv, z, bins=(m_edges, z_edges), weights=weight)
    return np.where(n > 0, w / np.maximum(n, 1), np.nan), n


def effective_volume(s: np.ndarray, z_edges: np.ndarray, area_arcmin2: float, cosmo: object | None = None
                     ) -> np.ndarray:
    """V_eff per M_UV row: the sum over z cells of S x comoving volume of the cell (Mpc^3)."""
    import astropy.units as u
    from astropy.cosmology import FlatLambdaCDM

    cosmo = cosmo or FlatLambdaCDM(H0=70, Om0=0.3)
    sky = (area_arcmin2 * u.arcmin ** 2).to_value(u.sr) / (4 * np.pi)
    shell = np.diff(cosmo.comoving_volume(z_edges).to_value(u.Mpc ** 3)) * sky
    return np.nansum(np.nan_to_num(s) * shell[None, :], 1)
