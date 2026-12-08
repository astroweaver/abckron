"""UV LFs at z ~ 6, 7 and 8 with the full photometric-redshift selection: a forward model of the photo-z
completeness, the contamination and the magnitude transfer, compared with the P(z) short cut of uv_lf_photoz.py.

The same detections (S/N >= 5), DJA catalog fraction and R validation injections as uv_lf_photoz.py. Each injected
source gets per-band fluxes; one eazy-py run with DJA's templates and zeropoints, without the magnitude prior (as
DJA's z_phot), fits every detected injection:

  Set A: true z uniform in 4.5-9.5 and the SED of a DJA galaxy with 4 <= z_ml < 9.5 and LW S/N >= 10.
  Set B: the SED and z_ml of a DJA source with LW S/N >= 15 (3 x the detection cut) at the injected LW magnitude, or
         the faintest such sources dimmed to it; only its z < 4.5 sources are used.
  Noise: the catalog error of the nearest DJA source in every band, times a factor per band (--noise tails, the
         default) at which the injections of set B have the real catalog's fraction of S/N < -2 at observed LW
         magnitudes 27.5-29.5; the negative S/N tail is noise only. The fit gets the catalog error, as the data.

Selection: z_phot in the bin (DJA's z_phot = z_ml, the p(z) peak without prior), for the data and the injections
alike; each galaxy counts once. The short cut of uv_lf_photoz.py (summed P(z), z_phot >= z_lo - 1, detection
completeness only) is fitted the same way for comparison.

  Migration matrix   per 0.5 mag of LW magnitude, T[j, i] = mean weight in redshift class j of the injections of true
                     class i (z < 4.5, 4.5-5.5, ..., 8.5-9.5); the real class counts give the true class counts by
                     non-negative least squares, and from them the interlopers of each bin.
  Transfer matrix    probability that a galaxy at true M_UV (the rest-UV magnitude of its injected SED) is detected, in
                     the DJA catalog, selected and observed at M_UV (ABC-Kron LW total; M_UV = m_LW - color - DM +
                     2.5 log(1 + z), with the sample's median color, for data and injections alike).
  Fit                Schechter, Poisson likelihood of the interloper-corrected counts through the transfer matrix,
                     plus the two brightest Bouwens+21 bins; M* fixed to Bouwens+21 (6 arcmin^2 do not constrain it).

Run (eazy-py and h5py needed; about 5 min):
    python uv_lf_selection.py ../primer_uds/primer-uds --dja-h5 dja/primer-uds-south-grizli-v7.2-fix.eazypy.h5 --out uv_lf_selection
"""
from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import astropy.units as u
import matplotlib

matplotlib.use("Agg")
import itertools
from collections.abc import Callable

import matplotlib.pyplot as plt
import numpy as np
from astropy.io import fits
from astropy.table import Table
from astropy.wcs import WCS
from scipy.optimize import nnls
from uv_lf_photoz import (
    ANCHOR,
    ANCHOR_N,
    BETA_L,
    COSMO,
    HERE,
    LW,
    M0,
    R0_KPC,
    REDSHIFT,
    SNR_CUT,
    detections,
    dm_k,
    literature_phi,
    match_fraction,
    poisson_interval,
    sample_weights,
    schechter_mag,
)

from abckron import selection as sel
from abckron.completeness import InjectionSample, SizePrior, catalog_snr, prior_weights
from abckron.config import load_config
from abckron.io import read_table
from abckron.model import EBModel

log = logging.getLogger("uv_lf_selection")
Z_TRUE = (4.5, 9.5)
Z_CELLS = np.round(np.arange(Z_TRUE[0], Z_TRUE[1] + 1e-9, 0.1), 2)
M_EDGES = np.arange(-22.5, -17.49, 0.5)
M_TRUE_EDGES = np.arange(-24.0, -14.99, 0.25)    # true M_UV of the transfer matrix
S_M_EDGES = np.arange(-23.0, -15.99, 0.5)        # M_UV grid of the published S(z, M_UV) and contamination map
S_Z_EDGES = np.round(np.arange(4.5, 9.51, 0.2), 2)                     # true z grid of S(z, M_UV)
C_Z_EDGES = np.r_[0.0, 1.0, 2.0, 3.0, np.arange(4.5, 9.51, 0.5)]       # true z grid of the contamination map
ALPHA_FROM_PREVIOUS_BIN = (8,)                   # too few galaxies for alpha: fixed to the fit of the bin below
WINDOW_MARGIN = 0.5             # galaxies within this of the bin edges belong to the sample; beyond: contaminants
M_LW_EDGES = np.arange(24.0, 30.01, 0.5)
CATALOG_EDGES = np.round(np.arange(24.0, 30.01, 0.25), 2)
DONOR_SNR = 15.0                # set B: donor SEDs from sources with LW S/N >= 3 x the detection cut
TAIL_MAG = (27.5, 29.5)         # observed LW magnitudes at which the injected noise is matched to the real S/N tails
CLASS_EDGES = (0.0, 4.5, 5.5, 6.5, 7.5, 8.5, 9.5)   # redshift classes of the migration matrix; 5.5-6.5 ... are the bins
SELECTIONS = {"zphot_plow": "z_phot in bin, P(z < z_lo) < 0.16",     # the same for data and injections
              "zphot_p50": "z_phot in bin, P(z in bin) >= 0.5", "zphot": "z_phot in bin"}
FULL_KEY = {"zphot_plow": "z_phot in bin and P(z < z_lo) < 0.16, full selection", "zphot_p50": "z_phot in bin and P >= 0.5, full selection", "zphot": "z_phot in bin, full selection"}
SELECTION_KEY = {v: k for k, v in FULL_KEY.items()}
SELECTIONS_LABEL = {FULL_KEY[k]: v for k, v in SELECTIONS.items()}
PRIMARY = "z_phot in bin and P >= 0.5, full selection"
METHODS = {PRIMARY: ("k", "o", "k"),                                       # color, marker, face color
           "z_phot in bin and P(z < z_lo) < 0.16, full selection": ("#1d2bd8", "D", "none"),
           "summed P(z), detection only (short cut)": ("#d1495b", "s", "none")}


def estimator_weights(p_class: np.ndarray, z_peak: np.ndarray) -> dict[str, np.ndarray]:
    """Weight of each source in each redshift class (columns, CLASS_EDGES), for each estimator.

    zphot: 1 if z_phot (DJA's z_phot = z_ml, the p(z) peak without prior) lies in the class; each galaxy counts
    once. zphot_plow: the same, and P(z < lower edge of the class) < 0.16 (a cut against the low-redshift tail).
    zphot_p50: z_phot in the class and P(z in class) >= 0.5. pzcut (the short cut of uv_lf_photoz.py): P(z in
    class), 0 if z_phot lies more than 1 below the class.
    """
    lo, hi = np.asarray(CLASS_EDGES[:-1]), np.asarray(CLASS_EDGES[1:])
    zphot = ((z_peak[:, None] >= lo[None, :]) & (z_peak[:, None] < hi[None, :])).astype(float)
    p_below = np.cumsum(p_class, 1) - p_class                    # P(z < lower edge of the class)
    return {"zphot": zphot, "zphot_p50": zphot * (p_class >= 0.5), "zphot_plow": zphot * (p_below < 0.16),
            "pzcut": p_class * (z_peak[:, None] >= lo[None, :] - 1.0)}


def solve_migration(w_inj: np.ndarray, true_class: np.ndarray, k_inj: np.ndarray, w_real: np.ndarray,
                    k_real: np.ndarray, n_mag: int, nc: int) -> dict[str, np.ndarray]:
    """Migration matrix and true class counts per LW magnitude bin.

    Args:
        w_inj: weights of the detected injections in each observed redshift class (rows: injections).
        true_class: true redshift class of each injection (-1: not used).
        k_inj, k_real: LW magnitude bin of each injection and of each real galaxy.
        w_real: weights of the real galaxies in each observed class.
        n_mag, nc: numbers of magnitude bins and of classes.

    Returns:
        T (n_mag, nc observed, nc true), the true class counts n_true (NNLS of n_obs = T n_true with Poisson weights)
        and the observed class counts n_obs.
    """
    T = np.zeros((n_mag, nc, nc))
    n_true, n_obs = np.zeros((n_mag, nc)), np.zeros((n_mag, nc))
    for im in range(n_mag):
        n_obs[im] = np.sum(w_real[k_real == im], 0)
        for i in range(nc):
            rows = (k_inj == im) & (true_class == i)
            T[im, :, i] = w_inj[rows].mean(0) if rows.sum() >= 10 else 0.0
        if n_obs[im].sum() > 0:
            sig = np.sqrt(np.maximum(n_obs[im], 1.0))
            n_true[im] = nnls(T[im] / sig[:, None], n_obs[im] / sig)[0]
    return {"T": T, "n_true": n_true, "n_obs": n_obs}


def window_split(T_bin: np.ndarray, n_true: np.ndarray, rate_half: np.ndarray, z_lo: float, z_hi: float,
                 cosmo: object, margin: float = WINDOW_MARGIN) -> dict[str, np.ndarray]:
    """Split the galaxies selected into a bin into the sample (true z within margin of the bin) and contaminants.

    Args:
        T_bin: (n_mag, nc) fraction of each true class (CLASS_EDGES) selected into the bin, per LW magnitude.
        n_true: (n_mag, nc) true class counts of the migration solution.
        rate_half: (n_mag, 2 (nc - 1)) fraction of each half class (0.5 wide, set A) selected into the bin; NaN
            where too few injections (the class rate is used).
        z_lo, z_hi: the bin; the sample window is z_lo - margin to z_hi + margin.
        cosmo: cosmology, for the comoving volume of each half class.

    Returns:
        per LW magnitude: "sample", "below" (true z < z_lo - margin) and "above" (true z > z_hi + margin).
    """
    edges = np.asarray(CLASS_EDGES)
    out = {k: np.zeros(n_true.shape[0]) for k in ("sample", "below", "above")}
    out["below"] += T_bin[:, 0] * n_true[:, 0]                       # z < 4.5: always below the window
    for i in range(1, len(edges) - 1):
        a, b = edges[i], edges[i + 1]
        v = np.diff(cosmo.comoving_volume([a, 0.5 * (a + b), b]).value)
        for h, (za, zb) in enumerate(((a, 0.5 * (a + b)), (0.5 * (a + b), b))):
            r = rate_half[:, 2 * (i - 1) + h]
            part = n_true[:, i] * v[h] / v.sum() * np.where(np.isfinite(r), r, T_bin[:, i])
            if zb <= z_lo - margin + 1e-9:
                out["below"] += part
            elif za >= z_hi + margin - 1e-9:
                out["above"] += part
            else:
                out["sample"] += part
    return out


def fit_schechter(counts: np.ndarray, expected: Callable[[float, float], np.ndarray], anchor: Table,
                  m_star: float | None = None, alpha: float | None = None) -> dict[str, float | list[float]]:
    """Schechter fit by Poisson (Cash) likelihood: the counts per observed M_UV bin against the model's expected
    counts, plus the anchor bins (N = (phi / sigma)^2 in the volume N / phi). ``expected(M*, alpha)`` returns the
    expected counts for phi* = 1 Mpc^-3 mag^-1; phi* is maximized analytically on an (M*, alpha) grid. 68% ranges
    from Delta(-2 ln L) <= 3.53 (three parameters), <= 2.30 with M* fixed to ``m_star``, and for phi* alone <= 1
    with alpha also fixed to ``alpha``."""
    a_n = (np.asarray(anchor["phi"]) / (0.5 * (np.asarray(anchor["phi_err_lo"]) + np.asarray(anchor["phi_err_hi"])))) ** 2
    a_v = a_n / np.asarray(anchor["phi"])
    n = np.r_[counts, a_n]
    ms_grid = np.arange(-22.5, -19.49, 0.02) if m_star is None else np.array([m_star])
    al_grid = np.arange(-3.0, -0.99, 0.01) if alpha is None else np.array([alpha])
    best, chi, lphi = None, np.full((len(ms_grid), len(al_grid)), np.inf), np.zeros((len(ms_grid), len(al_grid)))
    for i, ms in enumerate(ms_grid):
        for j, al in enumerate(al_grid):
            g = np.r_[expected(ms, al), schechter_mag(np.asarray(anchor["M_UV"]), 0.0, ms, al) * a_v]
            phis = n.sum() / g.sum()
            mu = np.clip(phis * g, 1e-300, None)
            chi[i, j] = 2 * np.sum(mu - n * np.log(mu))
            lphi[i, j] = np.log10(phis)
            if best is None or chi[i, j] < best[0]:
                best = (chi[i, j], np.log10(phis), ms, al)
    if m_star is not None and alpha is not None:          # phi* alone: profile its Poisson likelihood
        g = np.r_[expected(m_star, alpha), schechter_mag(np.asarray(anchor["M_UV"]), 0.0, m_star, alpha) * a_v]
        lp = best[1] + np.arange(-1.0, 1.0001, 0.002)
        c2 = np.array([2 * np.sum(10 ** x * g - n * np.log(np.clip(10 ** x * g, 1e-300, None))) for x in lp])
        ok = lp[c2 <= c2.min() + 1.0]
        return {"log_phi_star": float(best[1]), "M_star": float(m_star), "alpha": float(alpha),
                "log_phi_star_68": [float(ok.min()), float(ok.max())], "alpha_68": [float(alpha), float(alpha)],
                "region": [[float(x), float(m_star), float(alpha)] for x in ok[::max(1, len(ok) // 50)]]}
    ii, jj = np.nonzero(chi <= best[0] + (3.53 if m_star is None else 2.30))
    keep = np.linspace(0, len(ii) - 1, min(len(ii), 150)).astype(int)
    return {"log_phi_star": float(best[1]), "M_star": float(best[2]), "alpha": float(best[3]),
            "region": [[float(lphi[a, b]), float(ms_grid[a]), float(al_grid[b])] for a, b in zip(ii[keep], jj[keep],
                                                                                                 strict=True)],
            "M_star_68": [float(ms_grid[ii].min()), float(ms_grid[ii].max())],
            "alpha_68": [float(al_grid[jj].min()), float(al_grid[jj].max())]}


def half_class_rates(w_bin: np.ndarray, z_true: np.ndarray, k_mag: np.ndarray, n_mag: int) -> np.ndarray:
    """Fraction of set-A injections selected into a bin per LW magnitude and half class (0.5 wide, 4.5-9.5); NaN with
    fewer than 10 injections."""
    halves = np.arange(CLASS_EDGES[1], CLASS_EDGES[-1] + 1e-9, 0.5)
    h = np.digitize(z_true, halves) - 1
    out = np.full((n_mag, len(halves) - 1), np.nan)
    for im in range(n_mag):
        for j in range(len(halves) - 1):
            rows = (k_mag == im) & (h == j)
            if rows.sum() >= 10:
                out[im, j] = w_bin[rows].mean()
    return out


def binned_schechter(m_edges: np.ndarray) -> Callable[[float, float], np.ndarray]:
    """Expected phi x dM per bin of a Schechter function with phi* = 1 (for fits to binned LFs)."""
    fine = [np.linspace(a, b, 11) for a, b in itertools.pairwise(m_edges)]
    return lambda ms, al: np.array([np.trapezoid(schechter_mag(f, 0.0, ms, al), f) for f in fine])


def size_prior(z: float) -> SizePrior:
    """The size prior of uv_lf_photoz.py at redshift z."""
    kpc = COSMO.kpc_proper_per_arcmin(z).to_value(u.kpc / u.arcsec)
    return SizePrior(R0_KPC / kpc * 10 ** (-0.4 * BETA_L * (27.0 - (M0 + dm_k(z)))), 0.25, 0.1, BETA_L)


def uv_band(pivot: np.ndarray, names: list[str], z: np.ndarray) -> np.ndarray:
    """Index of the NIRCam wide band closest to rest-frame 1500 A (in log wavelength) at each z."""
    wide = np.array([n.startswith("f") and n.endswith("w") and n[1:-1].isdigit() and int(n[1:-1]) < 500 for n in names])
    d = np.abs(np.log(pivot[None, :] / (1 + z[:, None]) / 1500.0))
    d[:, ~wide] = np.inf
    return np.argmin(d, 1)


def pz_width_check(setup: sel.EazySetup, h5file: Path, cfg, m_b: np.ndarray, zml_b: np.ndarray,
                   q_b: np.ndarray) -> dict:
    """p(z) widths of set B against the real DJA sources of the section, per LW magnitude.

    Per 0.5 mag: the median of (z84 - z16) / (1 + z50), and the fraction with |z_phot - z50| > 0.5 (asymmetric or
    double-peaked p(z)). The real values come from DJA's zout (no magnitude prior, as the injections' fits).
    """
    zout = Table.read(str(h5file).replace(".h5", ".zout.fits"))
    wcs = WCS(fits.getheader(cfg.image_path("kron")))
    valid = fits.getdata(cfg.image_path("valid"))
    x, y = wcs.world_to_pixel_values(setup.ra, setup.dec)
    ix, iy = np.round(x).astype(int), np.round(y).astype(int)
    inside = (ix >= 0) & (iy >= 0) & (ix < valid.shape[1]) & (iy < valid.shape[0])
    inside[inside] = valid[iy[inside], ix[inside]] > 0
    lw = [setup.flux_columns.index(f"{b}_tot_1") for b in LW]
    f = np.nanmean(setup.fnu[:, lw] / setup.zp[lw], 1)
    m_real = np.where(f > 0, 23.9 - 2.5 * np.log10(np.where(f > 0, f, 1.0)), np.nan)
    zr = {k: np.asarray(zout[k], float) for k in ("z_phot", "z160", "z500", "z840")}
    ok = inside & np.isfinite(m_real) & (zr["z500"] > 0)
    out = {"m_lw": [], "real_width": [], "set_b_width": [], "real_offpeak": [], "set_b_offpeak": [], "n_real": []}
    for lo in np.arange(26.0, 29.5, 0.5):
        r = ok & (m_real >= lo) & (m_real < lo + 0.5)
        b = (m_b >= lo) & (m_b < lo + 0.5) & np.isfinite(zml_b)
        out["m_lw"].append(lo + 0.25)
        out["n_real"].append(int(r.sum()))
        out["real_width"].append(float(np.median((zr["z840"][r] - zr["z160"][r]) / (1 + zr["z500"][r]))))
        out["set_b_width"].append(float(np.median((q_b[b, 2] - q_b[b, 0]) / (1 + q_b[b, 1]))))
        out["real_offpeak"].append(float(np.mean(np.abs(zr["z_phot"][r] - zr["z500"][r]) > 0.5)))
        out["set_b_offpeak"].append(float(np.mean(np.abs(zml_b[b] - q_b[b, 1]) > 0.5)))
    log.info("p(z) width check, median (z84 - z16) / (1 + z50) per LW mag %s: real %s, set B %s; |z_phot - z50| > 0.5: "
             "real %s, set B %s", out["m_lw"], np.round(out["real_width"], 3), np.round(out["set_b_width"], 3),
             np.round(out["real_offpeak"], 3), np.round(out["set_b_offpeak"], 3))
    return out


def catalog_snr_bands(rows: np.ndarray, names: list[str]) -> np.ndarray:
    """S/N in DJA's 0.5" apertures of the given section-catalog rows, per band of ``names`` (NaN where the band is
    not in the catalog or not observed)."""
    dja = Table.read(HERE / "catalog" / "dja_primer_uds_section_z.fits")
    out = np.full((len(rows), len(names)), np.nan)
    for k, n in enumerate(names):
        if f"{n}_flux_aper_1" in dja.colnames:
            f = np.asarray(np.ma.filled(dja[f"{n}_flux_aper_1"], np.nan), float)[rows]
            e = np.asarray(np.ma.filled(dja[f"{n}_fluxerr_aper_1"], np.nan), float)[rows]
            out[:, k] = np.where(e > 0, f / e, np.nan)
    return out


def bouwens21_at(z: np.ndarray) -> np.ndarray:
    """Bouwens+21 Schechter parameters (log phi*, M*, alpha; rows: z), interpolated linearly in z between its z ~ 6, 7
    and 8 fits and extrapolated beyond them."""
    rows = [r for zb in (6, 7, 8) for r in Table.read(HERE / "literature" / f"uvlf_z{zb}_fits.ecsv")
            if r["reference"] == ANCHOR]
    zs = np.array([r["z"] for r in rows])
    p = np.array([[r["log_phi_star"], r["M_star"], r["alpha"]] for r in rows])
    z = np.atleast_1d(np.asarray(z, float))
    seg = np.where(z < zs[1], 0, 1)
    t = (z - zs[seg]) / (zs[seg + 1] - zs[seg])
    return p[seg] + t[:, None] * (p[seg + 1] - p[seg])


def binned(values: np.ndarray, weights: np.ndarray, edges: np.ndarray) -> np.ndarray:
    return np.histogram(values, bins=edges, weights=weights)[0]


def ratio(num: np.ndarray, den: np.ndarray) -> np.ndarray:
    return np.where(den > 0, num / np.maximum(den, 1e-300), np.nan)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run_dir", type=Path)
    ap.add_argument("--dja-h5", type=Path, required=True, help="DJA's eazy-py HDF5 file, next to its templates/")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--n-max", type=int, default=40000, help="random subset of the R validation injections")
    ap.add_argument("--n-proc", type=int, default=6, help="eazy-py processes")
    ap.add_argument("--seed", type=int, default=6)
    ap.add_argument("--library-snr", type=float, default=10.0, help="set A: minimum LW S/N of the SED library")
    ap.add_argument("--noise", choices=("tails", "catalog"), default="tails",
                    help="injected noise: the catalog error times a factor per band matched to the real negative S/N "
                         "tails (tails), or the catalog error (catalog); the fit gets the catalog error")
    ap.add_argument("--donor-snr", type=float, default=DONOR_SNR,
                    help="set B: SEDs of real sources with LW S/N >= this, at the injected magnitude or the nearest")
    ap.add_argument("--replot", action="store_true", help="only redraw the figure from <out>/uv_lf_selection.json")
    args = ap.parse_args()
    if args.replot:
        saved = json.loads((args.out / "uv_lf_selection.json").read_text())
        plot(saved["bins"], args.out / "uvlf_selection.png")
        plot_lf(saved["bins"], args.out / "uvlf_z678_selection.png", PRIMARY,
                saved["area_arcmin2"])
        plot_selection_function(saved["bins"], args.out / "selection_function.png")
        return
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    args.out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)

    run = args.run_dir
    cfg = load_config(next(run.glob("*.toml")))
    st = json.loads(max((run / "runs" / "run-all").glob("v*/state.json")).read_text())["steps"]
    model = EBModel.load(st["calibrate"]["product"])
    area = fits.getdata(cfg.image_path("valid")).sum() * cfg.field.pixel_scale_arcsec ** 2 / 3600.0

    # the real detections and the catalog fraction f(m_LW), as in uv_lf_photoz.py
    det = detections(st, cfg, model)
    m_real = np.asarray(det["m_lw"], float)
    matched = np.asarray(det["matched"], bool)
    f_cat = match_fraction(m_real, np.asarray(det["matched"], bool), CATALOG_EDGES)

    # injections: R validation set, detection S/N >= 5 in the color aperture
    inj = read_table(st["inject_R_val"]["product"])
    inj.convert_bytestring_to_unicode()
    if len(inj) > args.n_max:
        inj = inj[np.sort(rng.choice(len(inj), args.n_max, replace=False))]
    detected = catalog_snr(inj, cfg, model.noise) >= SNR_CUT
    total_ujy = np.asarray(inj["true_total_njy"], float) / 1e3
    m_inj = 23.9 - 2.5 * np.log10(total_ujy)
    ra, dec = WCS(fits.getheader(cfg.image_path("kron"))).pixel_to_world_values(
        np.asarray(inj["x"], float), np.asarray(inj["y"], float))
    log.info("%d injections, %d detected (S/N >= %g); valid area %.2f arcmin2", len(inj), detected.sum(), SNR_CUT, area)
    f_inj = np.where(detected, np.interp(m_inj, 0.5 * (CATALOG_EDGES[1:] + CATALOG_EDGES[:-1]), f_cat), 0.0)
    # simulated photometry and eazy-py fits of the injections, cached: a new selection needs no new simulation
    cache = args.out / "simulation.npz"
    key = json.dumps({"n_max": args.n_max, "seed": args.seed, "noise": args.noise,
                      "donor_snr": args.donor_snr, "library_snr": args.library_snr,
                      "dja_h5": str(args.dja_h5.resolve())}, sort_keys=True)
    if cache.is_file() and str(np.load(cache)["key"]) == key:
        sim = dict(np.load(cache))
        log.info("reusing the simulated photometry and eazy-py fits of %s", cache)
    else:
        # the measured ABC-Kron total of each injection: observed minus true magnitude
        scored = InjectionSample.from_sets([inj], cfg, model, read_table(st["measure"]["product"])).table
        dm_obs = np.asarray(scored["m_obs_abc_kron"], float) - np.asarray(inj["mag_total"], float)

        # the two sets of SEDs; one eazy-py run on the detected injections of both
        setup = sel.EazySetup.read(args.dja_h5)
        names = [c.split("_")[0] for c in setup.flux_columns]
        lw = [names.index(b) for b in LW]
        pz = setup.photoz(sel.write_catalog(args.out / "grid.fits", setup, setup.fnu[:2], setup.efnu[:2]))
        z_a = rng.uniform(*Z_TRUE, size=len(inj))
        pick_a = rng.choice(sel.sed_library(setup, (4.0, 9.5), args.library_snr, lw), size=len(inj))
        pick_b = sel.pick_by_magnitude(setup, m_inj, lw, rng, snr_min=args.donor_snr)
        z_b = setup.zml[pick_b]
        noisy_a, err_a, true_a = sel.simulate_photometry(pz, setup, pick_a, z_a, total_ujy, ra, dec, lw, rng,
                                                         1.0)
        noisy_b, err_b, _ = sel.simulate_photometry(pz, setup, pick_b, z_b, total_ujy, ra, dec, lw, rng, 1.0)
        scale = np.ones(len(names))
        if args.noise == "tails":
            m_obs = m_inj + dm_obs
            real = matched & (m_real >= TAIL_MAG[0]) & (m_real < TAIL_MAG[1])
            sim_b = detected & (m_obs >= TAIL_MAG[0]) & (m_obs < TAIL_MAG[1])
            snr_real = catalog_snr_bands(np.asarray(det["dja_row"], int)[real], names)
            scale = sel.noise_scale_from_tails(snr_real, (noisy_b / err_b)[sim_b], rng)
            noisy_a = sel.add_noise(noisy_a, err_a, scale, rng)
            noisy_b = sel.add_noise(noisy_b, err_b, scale, rng)
            log.info("injected noise / catalog error per band: %s",
                     ", ".join(f"{n} {s:.2f}" for n, s in zip(names, scale, strict=True) if s > 1))
        k_uv = uv_band(setup.pivot, names, z_a)
        with np.errstate(divide="ignore", invalid="ignore"):
            M_a = 23.9 - 2.5 * np.log10(true_a[np.arange(len(inj)), k_uv]) - dm_k(z_a)   # catalog units, as the data
        d = np.flatnonzero(detected)
        cat = sel.write_catalog(args.out / "injections_photometry.fits", setup, np.r_[noisy_a[d], noisy_b[d]],
                                np.r_[err_a[d], err_b[d]])
        log.info("eazy-py on %d rows (sets A and B)", 2 * d.size)
        zml, zgrid, p = sel.fit_photoz(setup, cat, n_proc=args.n_proc)
        width = pz_width_check(setup, args.dja_h5, cfg, m_inj[d], zml[d.size:], sel.p_quantiles(p[d.size:], zgrid))

        pc = np.stack([sel.p_in_bin(p, zgrid, lo, hi) for lo, hi in itertools.pairwise(CLASS_EDGES)], 1)
        sim = {"d": d, "z_a": z_a, "z_b": z_b, "M_a": M_a, "dm_obs": dm_obs, "zml": zml, "pc": pc,
               "pick_a": pick_a, "pick_b": pick_b, "width": json.dumps(width),
               "noise_scale": json.dumps(dict(zip(names, scale.tolist(), strict=True)))}
        np.savez_compressed(cache, key=key, **sim)
    d, z_a, z_b, M_a, dm_obs, zml, pc = (sim[k] for k in ("d", "z_a", "z_b", "M_a", "dm_obs", "zml", "pc"))
    width = json.loads(str(sim["width"]))
    noise_scale = json.loads(str(sim["noise_scale"]))

    # the migration matrix: for each estimator and LW magnitude, T[j, i] = mean weight in observed class j of the
    # detected injections of true class i (set B for z < 4.5, set A above); the real class counts N_obs[j] then give
    # the true class counts by non-negative least squares, N_obs = T N_true, and with them each bin's contaminants
    edges = np.asarray(CLASS_EDGES)
    nc = len(edges) - 1
    w_a, w_b = estimator_weights(pc[:d.size], zml[:d.size]), estimator_weights(pc[d.size:], zml[d.size:])
    z_phot = np.asarray(det["z_phot"], float)
    pc_real = np.stack([sample_weights(det, lo, hi, "pz") for lo, hi in itertools.pairwise(edges)], 1)
    w_real = estimator_weights(pc_real, z_phot)
    true_class = np.where(np.arange(2 * d.size) < d.size, np.digitize(np.r_[z_a[d], z_b[d]], edges) - 1, -1)
    true_class[d.size:] = np.where(z_b[d] < edges[1], 0, -1)              # set B only for z < 4.5
    m_all = np.r_[m_inj[d], m_inj[d]]
    k_m, k_real = np.digitize(m_all, M_LW_EDGES) - 1, np.digitize(m_real, M_LW_EDGES) - 1
    m_mid = 0.5 * (M_LW_EDGES[1:] + M_LW_EDGES[:-1])
    migration = {k: solve_migration(np.r_[w_a[k], w_b[k]], true_class, k_m, w_real[k][matched], k_real[matched],
                                    len(m_mid), nc) for k in SELECTIONS}

    results, alpha_prev = [], {}
    for zbin, zc in REDSHIFT.items():
        z_lo, z_hi, band = zc["z_lo"], zc["z_hi"], zc["uv_band"]
        z_mid = 0.5 * (z_lo + z_hi)
        jb = int(np.digitize(z_mid, edges) - 1)
        # M_UV from the ABC-Kron LW total and the sample's median UV - LW color (as the forward model of
        # uv_lf_photoz.py): the per-galaxy aperture colors are too noisy at the faint end for the transfer matrix
        col = m_real - np.asarray(det[f"m_uv_{band}"], float)
        bright = matched & (w_real["zphot_plow"][:, jb] > 0) & np.isfinite(col) & (m_real < 28.0)
        srt = np.argsort(col[bright])
        cw = np.cumsum(w_real["zphot_plow"][bright, jb][srt])
        color = float(col[bright][srt][np.searchsorted(cw, 0.5 * cw[-1])])
        M_real = m_real - color - dm_k(z_mid)
        # injections: observed M_UV from the measured LW total on the same definition as the data; true M_UV from the
        # injected SED itself (band nearest rest 1500 A), so that the color spread of the SEDs (emission lines and
        # Balmer breaks in the LW bands) is part of the transfer and the LF refers to the true rest-UV magnitude
        M_true = M_a
        wp = prior_weights(inj, cfg, size_prior(z_mid))
        w = np.where(np.isfinite(wp), wp, 0.0)
        # detection completeness (S/N >= 5, no catalog fraction, no photo-z selection) per true M_UV, true z in the bin,
        # and the M_UV bin edge brighter than the 50% point: counts are quoted brighter than this
        in_bin_z = (z_a >= z_lo) & (z_a < z_hi)
        num_d, _ = np.histogram(M_true[in_bin_z], bins=M_EDGES, weights=(w * detected)[in_bin_z])
        den_d, _ = np.histogram(M_true[in_bin_z], bins=M_EDGES, weights=w[in_bin_z])
        c_det = ratio(num_d, den_d)
        below = np.flatnonzero(np.isfinite(c_det) & (c_det < 0.5))
        m50_edge = float(M_EDGES[below[0]]) if below.size else float(M_EDGES[-1])

        # completeness volume: true z in the bin (set A), detected, in the DJA catalog, and selected
        zin = (Z_CELLS[:-1] >= z_lo - 1e-9) & (Z_CELLS[1:] <= z_hi + 1e-9)
        norm, _ = sel.selection_function(M_true, z_a, w, M_EDGES, Z_CELLS)
        # selection function S(z, M_UV) of the adopted sample: P(detected, in the DJA catalog, selected into the bin |
        # true z, true M_UV), weighted to the size prior
        s_sel = np.zeros(len(inj))
        s_sel[d] = w_a[SELECTION_KEY[PRIMARY]][:, jb]
        num_s, n_s = sel.selection_function(M_true, z_a, w * f_inj * s_sel, S_M_EDGES, S_Z_EDGES)
        den_s, _ = sel.selection_function(M_true, z_a, w, S_M_EDGES, S_Z_EDGES)
        sfun = np.where(n_s >= 10, ratio(num_s, den_s), np.nan)
        mg, zg = np.meshgrid(S_M_EDGES, S_Z_EDGES, indexing="ij")
        tab = Table({"M_UV_lo": mg[:-1, :-1].ravel(), "M_UV_hi": mg[1:, :-1].ravel(), "z_lo": zg[:-1, :-1].ravel(),
                     "z_hi": zg[:-1, 1:].ravel(), "S": sfun.ravel(), "n_injections": n_s.ravel().astype(int)})
        tab.meta.update({"selection": SELECTIONS[SELECTION_KEY[PRIMARY]], "redshift_bin": [z_lo, z_hi],
                         "definition": "P(detected with S/N >= 5, in the DJA catalog, selected | true z, true M_UV)",
                         "M_UV": "true rest-UV magnitude of the injected SED (NIRCam band nearest 1500 A)",
                         "size_prior": "r_e = 0.5 kpc at M_UV = -20, r_e ~ L^0.25, 0.25 dex, 10% point sources",
                         "nan": "fewer than 10 injections"})
        tab.write(args.out / f"selection_function_z{zbin}.ecsv", overwrite=True)
        # contamination map: P(detected, in the DJA catalog, selected into the bin | true z, apparent M_UV), with the
        # apparent M_UV that a galaxy of that LW magnitude gets in the sample (at the bin center); set B gives true
        # z < 4.5, set A 4.5-9.5; not weighted to a size prior
        sel_b = np.zeros(len(inj))
        sel_b[d] = w_b[SELECTION_KEY[PRIMARY]][:, jb]
        M_app = m_inj - color - dm_k(z_mid)
        low = z_b < Z_TRUE[0]
        zz = np.r_[z_b[low], z_a]
        mm = np.r_[M_app[low], M_app]
        ss = np.r_[(f_inj * sel_b)[low], f_inj * s_sel]
        num_c, _, _ = np.histogram2d(mm, zz, bins=(S_M_EDGES, C_Z_EDGES), weights=ss)
        n_c, _, _ = np.histogram2d(mm, zz, bins=(S_M_EDGES, C_Z_EDGES))
        cmap = np.where(n_c >= 10, num_c / np.maximum(n_c, 1), np.nan)
        mg, zg = np.meshgrid(S_M_EDGES, C_Z_EDGES, indexing="ij")
        ctab = Table({"M_UV_app_lo": mg[:-1, :-1].ravel(), "M_UV_app_hi": mg[1:, :-1].ravel(),
                      "z_lo": zg[:-1, :-1].ravel(), "z_hi": zg[:-1, 1:].ravel(), "P_selected": cmap.ravel(),
                      "n_injections": n_c.ravel().astype(int)})
        ctab.meta.update({"selection": SELECTIONS[SELECTION_KEY[PRIMARY]], "redshift_bin": [z_lo, z_hi],
                          "definition": "P(detected with S/N >= 5, in the DJA catalog, selected into the bin | true z, "
                                        "apparent M_UV); contaminants are true z < z_lo - 0.5 or > z_hi + 0.5",
                          "M_UV_app": f"m_LW - {color:.2f} - DM({z_mid:g}) + 2.5 log10(1 + {z_mid:g})",
                          "nan": "fewer than 10 injections"})
        ctab.write(args.out / f"contamination_z{zbin}.ecsv", overwrite=True)
        veff = {}
        for k, s_k in {"detection": np.ones(d.size), **{k: w_a[k][:, jb] for k in SELECTIONS}}.items():
            s_full = np.zeros(len(inj))
            s_full[d] = s_k
            S, _ = sel.selection_function(M_true, z_a, w * f_inj * s_full, M_EDGES, Z_CELLS)
            veff[k] = sel.effective_volume(np.where(zin[None, :], np.nan_to_num(ratio(S, norm)), 0.0), Z_CELLS,
                                           area, COSMO)

        # purity per LW magnitude: the true in-bin galaxies over all selected, from the migration solution
        clean, budget = {}, {}
        for k in SELECTIONS:
            T, n_true, n_obs = migration[k]["T"], migration[k]["n_true"], migration[k]["n_obs"]
            contrib = T[:, jb, :] * n_true                                 # (m, true class) into the bin
            rate_half = half_class_rates(w_a[k][:, jb], z_a[d], k_m[:d.size], len(m_mid))
            split = window_split(T[:, jb, :], n_true, rate_half, z_lo, z_hi, COSMO)
            purity = np.clip(np.nan_to_num(ratio(split["sample"], n_obs[:, jb])), 0.0, 1.0)
            clean[k] = w_real[k][:, jb] * matched * np.interp(m_real, m_mid, purity)
            cont = split["below"] + split["above"]
            budget[k] = {"n_real": n_obs[:, jb].tolist(), "sample": split["sample"].tolist(),
                         "interlopers": cont.tolist(), "purity": purity.tolist(), "n_total": float(n_obs[:, jb].sum()),
                         "interlopers_total": float(cont.sum()),
                         "by_class": {f"z < {z_lo - WINDOW_MARGIN:g}": float(split["below"].sum()),
                                      f"z > {z_hi + WINDOW_MARGIN:g}": float(split["above"].sum())},
                         "model_over_real": float(contrib.sum() / max(n_obs[:, jb].sum(), 1e-300))}
        counts = {FULL_KEY[k]: binned(M_real, clean[k], M_EDGES) for k in SELECTIONS}
        counts.update({"summed P(z), detection only (short cut)": binned(M_real, w_real["pzcut"][:, jb] * matched,
                                                                    M_EDGES)})
        lit = Table.read(HERE / "literature" / f"uvlf_z{zbin}_fits.ecsv")
        lit_b = Table.read(HERE / "literature" / f"uvlf_z{zbin}_bins.ecsv")
        lit_b = lit_b[(lit_b["reference"] == ANCHOR) & ~np.asarray(lit_b["upper_limit"], bool)]
        lit_b.sort("M_UV")
        ref = lit[lit["reference"] == ANCHOR][0]
        # transfer matrix T[j, k]: probability that a galaxy at true M_UV bin k, true z in the bin, is detected, in
        # the DJA catalog, selected, and observed in M_UV bin j (ABC-Kron total; M_UV at z_mid, as for the data)
        M_obs_a = m_inj + dm_obs - color - dm_k(z_mid)
        in_lib = (z_a >= z_lo) & (z_a < z_hi) & detected & (m_inj < 28.0)
        color_lib = float(np.median(m_inj[in_lib] - (M_a[in_lib] + dm_k(z_a[in_lib]))))
        in_z = (z_a >= z_lo - WINDOW_MARGIN) & (z_a < z_hi + WINDOW_MARGIN)   # the sample window
        dvdz = COSMO.differential_comoving_volume(z_a).value                    # uniform z_a, weighted to volume
        mt = 0.5 * (M_TRUE_EDGES[1:] + M_TRUE_EDGES[:-1])
        sky = area / (4 * np.pi * (180 * 60 / np.pi) ** 2)
        v_bin = float((COSMO.comoving_volume(z_hi + WINDOW_MARGIN)
                       - COSMO.comoving_volume(z_lo - WINDOW_MARGIN)).to_value(u.Mpc ** 3) * sky)
        # the short cut corrects for detection only: true z in the bin and the volume of the bin
        in_bin = (z_a >= z_lo) & (z_a < z_hi)
        volume = {"summed P(z), detection only (short cut)": float((COSMO.comoving_volume(z_hi) - COSMO.comoving_volume(z_lo)).to_value(u.Mpc ** 3) * sky)}
        transfer, expected_b21 = {}, {}
        phi_b21 = np.nan_to_num(schechter_mag(M_true, *bouwens21_at(z_a).T))   # Bouwens+21 at each injection's z
        for k, s_k in {**{FULL_KEY[k]: w_a[k][:, jb] for k in SELECTIONS},
                       "summed P(z), detection only (short cut)": np.ones(d.size)}.items():
            s_full = np.zeros(len(inj))
            s_full[d] = s_k
            sel_z = in_bin if k == "summed P(z), detection only (short cut)" else in_z
            volume.setdefault(k, v_bin)
            num, _, _ = np.histogram2d(M_obs_a[sel_z], M_true[sel_z], bins=(M_EDGES, M_TRUE_EDGES),
                                       weights=(w * dvdz * f_inj * s_full)[sel_z])
            den, _ = np.histogram(M_true[sel_z], bins=M_TRUE_EDGES, weights=(w * dvdz)[sel_z])
            transfer[k] = np.nan_to_num(num / np.where(den > 0, den, np.inf)[None, :])
            num_b, _, _ = np.histogram2d(M_obs_a[sel_z], M_true[sel_z], bins=(M_EDGES, M_TRUE_EDGES),
                                         weights=(w * dvdz * f_inj * s_full * phi_b21)[sel_z])
            expected_b21[k] = volume[k] * np.nan_to_num(num_b / np.where(den > 0, den, np.inf)[None, :]) \
                @ np.diff(M_TRUE_EDGES)
        dmt = np.diff(M_TRUE_EDGES)

        # the fits use the observed M_UV bins brighter than the 50% detection completeness limit
        fit_bins = M_EDGES[1:] <= m50_edge + 1e-9

        def forward(T: np.ndarray, v: float = v_bin, mt: np.ndarray = mt, dmt: np.ndarray = dmt,
                    sel_m: np.ndarray = fit_bins) -> Callable[[float, float], np.ndarray]:
            return lambda ms, al: (v * T @ (schechter_mag(mt, 0.0, ms, al) * dmt))[sel_m]

        fits_ = {k: fit_schechter(counts[k][fit_bins], forward(T, volume[k]), lit_b[:ANCHOR_N])
                 for k, T in transfer.items()}
        fits_fixed = {k: fit_schechter(counts[k][fit_bins], forward(T, volume[k]), lit_b[:ANCHOR_N],
                                       m_star=float(ref["M_star"])) for k, T in transfer.items()}
        # the faint-end slope of the previous bin, for bins with too few galaxies to constrain it (z ~ 8)
        fits_alpha_prev = ({k: fit_schechter(counts[k][fit_bins], forward(T, volume[k]), lit_b[:ANCHOR_N],
                                             m_star=float(ref["M_star"]), alpha=alpha_prev[k])
                            for k, T in transfer.items()} if zbin in ALPHA_FROM_PREVIOUS_BIN else {})
        alpha_prev = {k: f["alpha"] for k, f in fits_fixed.items()}
        fits_["Bouwens+21 bins only (fitter check)"] = fit_schechter(np.zeros(0), lambda ms, al: np.zeros(0), lit_b)
        # binned points: the counts over the best model's expected counts, times the best model
        dM = np.diff(M_EDGES)
        bins_model = binned_schechter(M_EDGES)
        phi, model = {}, {}
        raw = {**{FULL_KEY[k]: binned(M_real, w_real[k][:, jb] * matched, M_EDGES) for k in SELECTIONS},
               "summed P(z), detection only (short cut)": counts["summed P(z), detection only (short cut)"]}
        for k, T in transfer.items():
            f = fits_alpha_prev.get(k) or fits_fixed[k]
            mu = volume[k] * T @ (schechter_mag(mt, f["log_phi_star"], f["M_star"], f["alpha"]) * dmt)
            intrinsic = bins_model(f["M_star"], f["alpha"]) * 10 ** f["log_phi_star"]
            phi[k] = ratio(counts[k], mu) * intrinsic / dM
            model[k] = {"raw_counts": raw[k].tolist(), "interlopers": (raw[k] - counts[k]).tolist(),
                        "expected": mu.tolist(),
                        "expected_bouwens21": expected_b21[k].tolist(),
                        # selected sample per galaxy in the bin (the bin volume, not the window)
                        "completeness": ratio(mu, volume["summed P(z), detection only (short cut)"] * intrinsic).tolist()}
        Mc = 0.5 * (M_EDGES[1:] + M_EDGES[:-1])
        phi_ref = literature_phi(ref, Mc)
        faint = Mc > -20.5
        dex = {k: float(np.mean(np.log10(v[faint & (v > 0)] / phi_ref[faint & (v > 0)]))) for k, v in phi.items()}
        r = {"z_bin": [z_lo, z_hi], "selection_function": sfun.tolist(), "contamination_map": cmap.tolist(), "M_UV": Mc.tolist(), "counts": {k: v.tolist() for k, v in counts.items()},
             "veff_Mpc3": {k: v.tolist() for k, v in veff.items()},
             "completeness": {k: ratio(veff[k], veff["detection"]).tolist() for k in SELECTIONS},
             "m_lw": m_mid.tolist(), "budget": budget, "phi": {k: v.tolist() for k, v in phi.items()},
             "phi_bouwens21": phi_ref.tolist(), "faint_end_dex_vs_bouwens21": dex, "schechter": fits_,
             "schechter_mstar_fixed": fits_fixed, "schechter_alpha_of_previous_bin": fits_alpha_prev,
             "model": model, "volume_Mpc3": volume, "detection_completeness": c_det.tolist(),
             "M_UV_limit_50pct_detection": m50_edge,
             "color_lw_minus_uv": {"data": color, "set_a_library": color_lib},
             "bouwens21_published": {"log_phi_star": float(ref["log_phi_star"]), "M_star": float(ref["M_star"]),
                                     "alpha": float(ref["alpha"])}}
        results.append(r)
        log.info("z %.1f-%.1f  m_LW - m_UV: data %.2f, set-A library %.2f", z_lo, z_hi, color, color_lib)
        log.info("z %.1f-%.1f  %s", z_lo, z_hi, "; ".join(
            f"{SELECTIONS[k]}: {budget[k]['n_total']:.1f} real, {budget[k]['interlopers_total']:.1f} interlopers "
            f"({', '.join(f'{c} {v:.1f}' for c, v in budget[k]['by_class'].items())}), model/real "
            f"{budget[k]['model_over_real']:.2f}" for k in SELECTIONS))
        for k, f in fits_.items():
            log.info("   %-42s alpha %.2f [%.2f, %.2f], M* %.2f, log phi* %.2f", k, f["alpha"], *f["alpha_68"],
                     f["M_star"], f["log_phi_star"])
        for k, f in fits_fixed.items():
            log.info("   M* fixed: %-32s alpha %.2f [%.2f, %.2f], log phi* %.2f, log phi(-19) %.2f", k, f["alpha"],
                     *f["alpha_68"], f["log_phi_star"],
                     np.log10(schechter_mag(-19.0, f["log_phi_star"], f["M_star"], f["alpha"])))
        for k, f in fits_alpha_prev.items():
            log.info("   M*, alpha of previous bin fixed: %-24s alpha %.2f, log phi* %.2f [%.2f, %.2f]", k, f["alpha"],
                     f["log_phi_star"], *f["log_phi_star_68"])
        log.info("   %-42s alpha %.2f, M* %.2f, log phi* %.2f; faint end [dex] %s", "Bouwens+21 published", ref["alpha"],
                 ref["M_star"], ref["log_phi_star"], ", ".join(f"{k} {v:+.2f}" for k, v in dex.items()))
    (args.out / "uv_lf_selection.json").write_text(json.dumps(
        {"area_arcmin2": float(area), "n_injections": len(inj), "n_detected": int(detected.sum()),
         "noise_scale": noise_scale, "pz_width_check": width, "bins": results}, indent=1))
    plot(results, args.out / "uvlf_selection.png")
    plot_lf(results, args.out / "uvlf_z678_selection.png", PRIMARY, area)
    plot_selection_function(results, args.out / "selection_function.png")


def plot(results: list[dict], path: Path) -> None:
    """Rows: photo-z completeness (set A), the interloper budget (set B x real low-z detections), the LF."""
    n = len(results)
    fig, axes = plt.subplots(3, n, figsize=(4.6 * n, 11.5), squeeze=False)
    for c, r in enumerate(results):
        z_lo, z_hi = r["z_bin"]
        a, b, e = axes[0, c], axes[1, c], axes[2, c]
        M = np.asarray(r["M_UV"])
        a.plot(M, r["completeness"]["zphot_plow"], "o-", c="k", label="z_phot in bin, P(z < z_lo) < 0.16")
        a.plot(M, r["completeness"]["zphot_p50"], "D--", c="#1d2bd8", label="z_phot in bin, P(z in bin) >= 0.5")
        a.plot(M, r["completeness"]["zphot"], "^:", c="0.5", label="z_phot in bin")
        a.axhline(1, c="0.6", lw=0.8)
        a.set_ylim(0, 1.1)
        a.set_xlim(-22.6, -17.4)
        a.set_xlabel("true M_UV (AB)")
        if c == 0:
            a.set_ylabel("fraction of detected (in DJA catalog)")
        a.set_title(f"z = {z_lo:g}-{z_hi:g}: photo-z completeness, true z in the bin", fontsize=8.5)
        a.legend(fontsize=7.5, loc="lower left")

        m = np.asarray(r["m_lw"])
        for k, col, mk, lab in (("zphot_plow", "k", "o", "P(z < z_lo) < 0.16"), ("zphot_p50", "#1d2bd8", "D", "P >= 0.5"),
                                ("zphot", "0.5", "^", "z_phot only")):
            bud = r["budget"][k]
            b.step(m, bud["n_real"], where="mid", c=col, label=f"{lab}: real ({bud['n_total']:.0f})")
            b.plot(m, bud["interlopers"], mk + "--", c=col, mfc="none", ms=4,
                   label=f"{lab}: contaminants, " + ", ".join(f"true {c} ({v:.1f})" for c, v in bud["by_class"].items()))
        b.set_yscale("log")
        b.set_ylim(0.1, 300)
        b.set_xlim(24, 30)
        b.set_xlabel("LW magnitude (AB)")
        if c == 0:
            b.set_ylabel("galaxies per 0.5 mag")
        b.set_title("real counts and contaminants", fontsize=8.5)
        b.legend(fontsize=7, loc="upper left")

        zbin = next(k for k, v in REDSHIFT.items() if v["z_lo"] == z_lo)
        lit_b = Table.read(HERE / "literature" / f"uvlf_z{zbin}_bins.ecsv")
        lit_b = lit_b[(lit_b["reference"] == ANCHOR) & ~np.asarray(lit_b["upper_limit"], bool)]
        lit_b.sort("M_UV")
        Mg = np.linspace(-23.0, -17.0, 200)
        b21 = r["bouwens21_published"]
        e.plot(Mg, schechter_mag(Mg, b21["log_phi_star"], b21["M_star"], b21["alpha"]), c="0.45", lw=1.2, ls=":",
               label=f"Bouwens+21 (alpha {b21['alpha']:.2f})")
        e.errorbar(lit_b["M_UV"], lit_b["phi"], yerr=[lit_b["phi_err_lo"], lit_b["phi_err_hi"]], fmt="s", c="0.45",
                   mfc="none", ms=4, lw=0.8, label="Bouwens+21 bins (first two: anchors)")
        for k, ls in ((PRIMARY, "-"), ("z_phot in bin and P(z < z_lo) < 0.16, full selection", "--")):
            f = r["schechter_mstar_fixed"][k]
            e.plot(Mg, schechter_mag(Mg, f["log_phi_star"], f["M_star"], f["alpha"]), c=METHODS[k][0], lw=1.2,
                   ls=ls, label=f"fit (M* of Bouwens+21), {k.split(',')[0]}: alpha {f['alpha']:.2f} "
                                f"[{f['alpha_68'][0]:.2f}, {f['alpha_68'][1]:.2f}]")
        for dx, (k, (col, mk, mfc)) in zip((-0.06, 0.0, 0.06), METHODS.items(), strict=True):
            ph, nn = np.asarray(r["phi"][k], float), np.asarray(r["counts"][k], float)
            ok = (nn > 0) & np.isfinite(ph) & (ph > 0)
            elo, ehi = poisson_interval(nn)                    # 1-sigma offsets below and above n
            sc = ratio(ph, nn)
            e.errorbar(M[ok] + dx, ph[ok], yerr=[(elo * sc)[ok], (ehi * sc)[ok]], fmt=mk, c=col, mfc=mfc, ms=5,
                       label=k)
        e.set_yscale("log")
        e.set_ylim(1e-6, 3e-2)
        e.set_xlim(-22.6, -17.4)
        e.set_xlabel("M_UV (AB)")
        if c == 0:
            e.set_ylabel("phi (Mpc^-3 mag^-1)")
        e.legend(fontsize=6.3, loc="upper left")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
    log.info("wrote %s", path)


def plot_lf(results: list[dict], path: Path, key: str, area: float) -> None:
    """The layout of uv_lf_photoz.py's figure, for one estimator with the full selection. Top: the LF with the
    literature, the forward-model fit (M* of Bouwens+21) and its 68% region, the binned points. Bottom: the selected
    counts against the model, both with the expected interlopers."""
    from uv_lf_photoz import LIT_STYLE

    fig, axes = plt.subplots(2, len(results), figsize=(5.4 * len(results), 9.0), squeeze=False)
    mm = np.linspace(-23, -17, 200)
    for col, r in enumerate(results):
        a, b = axes[0, col], axes[1, col]
        z_lo, z_hi = r["z_bin"]
        zbin = next(k for k, v in REDSHIFT.items() if v["z_lo"] == z_lo)
        lit_b = Table.read(HERE / "literature" / f"uvlf_z{zbin}_bins.ecsv")
        lit_b = lit_b[~np.asarray(lit_b["upper_limit"], bool)]
        for ref in dict.fromkeys(lit_b["reference"]):
            sl = lit_b["reference"] == ref
            color, marker = LIT_STYLE[ref]
            a.errorbar(lit_b["M_UV"][sl], lit_b["phi"][sl], yerr=[lit_b["phi_err_lo"][sl], lit_b["phi_err_hi"][sl]],
                       fmt=marker, ms=4, color=color, mfc="none", lw=0.8, label=f"{ref} bins (z = {lit_b['z'][sl][0]:g})")
        for row in Table.read(HERE / "literature" / f"uvlf_z{zbin}_fits.ecsv"):
            a.plot(mm, literature_phi(row, mm), color=LIT_STYLE[row["reference"]][0], lw=0.8, ls=":",
                   label=f"{row['reference']} {'DPL' if row['form'] == 'dpl' else 'Schechter'}")
        anchor = lit_b[lit_b["reference"] == ANCHOR]
        anchor.sort("M_UV")
        a.plot(anchor["M_UV"][:ANCHOR_N], anchor["phi"][:ANCHOR_N], "s", ms=7, mfc="none", mec="k", mew=1.2,
               label=f"{ANCHOR} bins used to anchor the fit")
        f = r.get("schechter_alpha_of_previous_bin", {}).get(key) or r["schechter_mstar_fixed"][key]
        curves = np.array([schechter_mag(mm, *q) for q in f["region"]])
        a.fill_between(mm, curves.min(0), curves.max(0), color="#1d2bd8", alpha=0.18, lw=0, label="fit, 68% region")
        a.plot(mm, schechter_mag(mm, f["log_phi_star"], f["M_star"], f["alpha"]), color="#1d2bd8", lw=1.8,
               label="this example: forward-model fit, full selection")
        M = np.asarray(r["M_UV"])
        ph, nn = np.asarray(r["phi"][key], float), np.asarray(r["counts"][key], float)
        comp = np.asarray(r["model"][key]["completeness"], float)
        elo, ehi = poisson_interval(nn)
        sc = ratio(ph, nn)
        for good, mfc, lab in ((comp >= 0.5, "k", "C >= 50%"), (comp < 0.5, "white", "C < 50%")):
            ok = good & (nn > 0) & np.isfinite(ph) & (ph > 0)
            a.errorbar(M[ok], ph[ok], yerr=[(elo * sc)[ok], (ehi * sc)[ok]], fmt="o", color="k", mfc=mfc, ms=5,
                       label=f"this example: interloper-corrected, {lab}")
        if "M_UV_limit_50pct_detection" in r:
            a.axvline(r["M_UV_limit_50pct_detection"], c="0.4", lw=1.0, ls="-.",
                      label="fit limit: 50% detection completeness")
        a.set_yscale("log")
        a.set_xlim(-23, -17.3)
        a.set_ylim(1e-6, 5e-2)
        a.set_xlabel("M_UV (AB)")
        a.set_ylabel("phi (Mpc^-3 mag^-1)")
        a.legend(fontsize=6, frameon=False, loc="upper left")
        if "log_phi_star_68" in f:
            a.set_title(f"z = {z_lo:g}-{z_hi:g}: M*, alpha = {f['M_star']:.2f}, {f['alpha']:.2f} (fixed: z ~ {zbin - 1}), "
                        f"log phi* = {f['log_phi_star']:.2f} [{f['log_phi_star_68'][0]:.2f}, "
                        f"{f['log_phi_star_68'][1]:.2f}]", fontsize=8)
        else:
            a.set_title(f"z = {z_lo:g}-{z_hi:g}: M* = {f['M_star']:.2f} (fixed), alpha = {f['alpha']:.2f} "
                        f"[{f['alpha_68'][0]:.2f}, {f['alpha_68'][1]:.2f}]", fontsize=9)
        md = r["model"][key]
        raw, intl = np.asarray(md["raw_counts"]), np.asarray(md["interlopers"])
        b.step(M, raw, where="mid", color="k", lw=1.4, label="selected, ABC-Kron total")
        bc = r["budget"][SELECTION_KEY[key]]["by_class"]
        b.step(M, intl, where="mid", color="0.5", lw=1.0, ls="--",
               label="of which contaminants: " + ", ".join(f"true {c} ({v:.1f})" for c, v in bc.items()))
        b.step(M, np.asarray(md["expected"]) + intl, where="mid", color="#1d2bd8", lw=1.4,
               label="forward model, best fit, plus contaminants")
        b.step(M, np.asarray(md["expected_bouwens21"]) + intl, where="mid", color=LIT_STYLE[ANCHOR][0], lw=1.0,
               label=f"{ANCHOR} LF through the same selection, plus contaminants")
        b.set_xlim(-23, -17.3)
        b.set_ylim(0, max(raw.max(), 1) * 1.6)
        b.set_xlabel("observed M_UV (AB), from the LW total")
        b.set_ylabel("galaxies per 0.5 mag (" + SELECTIONS_LABEL[key] + ")")
        b.legend(fontsize=6.5, frameon=False, loc="upper left")
        b.set_title(f"N = {raw.sum():.0f} in {area:.1f} arcmin^2, of which {intl.sum():.1f} contaminants", fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
    log.info("wrote %s", path)


def plot_selection_function(results: list[dict], path: Path) -> None:
    """Top: S(z, M_UV) of the adopted selection per redshift bin. Middle: the probability that a galaxy of true z and
    apparent M_UV is selected into the bin (log scale), over all redshifts. Bottom: the contaminant fraction of the
    sample per apparent M_UV (migration solution). Solid lines: the bin; dashed: the sample window."""
    from matplotlib.colors import LogNorm

    fig, axes = plt.subplots(3, len(results), figsize=(4.8 * len(results), 12.0), squeeze=False)
    for c, r in enumerate(results):
        z_lo, z_hi = r["z_bin"]
        a, b, e = axes[0, c], axes[1, c], axes[2, c]
        md = r["model"][PRIMARY]
        raw, cont = np.asarray(md["raw_counts"], float), np.asarray(md["interlopers"], float)
        e.step(r["M_UV"], ratio(cont, raw), where="mid", c="k")
        e.set_xlim(-22.5, -17.5)
        e.set_ylim(0, 1)
        e.set_xlabel("apparent M_UV in the sample (AB)")
        e.set_ylabel("contaminant fraction")
        e.set_title(f"z ~ {0.5 * (z_lo + z_hi):g} sample: contaminants (true z outside z_lo - 0.5, z_hi + 0.5)",
                    fontsize=8.5)
        S = np.asarray(r["selection_function"], float)
        im = a.pcolormesh(S_Z_EDGES, S_M_EDGES, S, vmin=0, vmax=1, cmap="viridis", shading="flat")
        zc, mc = 0.5 * (S_Z_EDGES[1:] + S_Z_EDGES[:-1]), 0.5 * (S_M_EDGES[1:] + S_M_EDGES[:-1])
        cs = a.contour(zc, mc, np.nan_to_num(S), levels=(0.1, 0.5, 0.9), colors="w", linewidths=0.8)
        a.clabel(cs, fmt="%.1f", fontsize=7)
        a.set_xlim(S_Z_EDGES[0], S_Z_EDGES[-1])
        a.set_ylabel("true M_UV (AB)")
        a.set_title(f"z ~ {0.5 * (z_lo + z_hi):g} sample: S(z, M_UV)", fontsize=9)
        fig.colorbar(im, ax=a, label="selection probability")
        C = np.asarray(r["contamination_map"], float)
        im2 = b.pcolormesh(C_Z_EDGES, S_M_EDGES, np.where(C > 0, C, np.nan), norm=LogNorm(1e-3, 1), cmap="magma",
                           shading="flat")
        b.set_xlim(C_Z_EDGES[0], C_Z_EDGES[-1])
        b.set_ylabel("apparent M_UV in the sample (AB)")
        b.set_title(f"z ~ {0.5 * (z_lo + z_hi):g} sample: P(selected | true z, M_UV)", fontsize=9)
        fig.colorbar(im2, ax=b, label="selection probability")
        for ax in (a, b):
            for x in (z_lo, z_hi):
                ax.axvline(x, c="w", lw=1.0)
            for x in (z_lo - WINDOW_MARGIN, z_hi + WINDOW_MARGIN):
                ax.axvline(x, c="w", lw=0.8, ls="--")
            ax.set_ylim(S_M_EDGES[-1], S_M_EDGES[0])
            ax.set_xlabel("true z")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
    log.info("wrote %s", path)


if __name__ == "__main__":
    main()
