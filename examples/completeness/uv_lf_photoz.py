"""z ~ 6, 7 and 8 UV luminosity functions of the PRIMER-UDS example section, compared with the literature.

The completeness is that of detection and of ABC-Kron's total (the injections); the redshift selection enters only as
DJA's P(z) weights. The photo-z selection function (completeness and contamination of the redshift selection) is not
modeled.

What the script does:

1. Sample. Detections of the abckron run (LW stack F277W+F356W+F444W) with S/N >= 5 in the color aperture, the cut
   the injections use, matched by position (3 px) to the DJA PRIMER-UDS photometric-redshift catalog cut to the same
   section (catalog/, 0.5" aperture fluxes in 22 bands and EAZY redshifts). Each detection counts with its probability
   P(z_lo <= z < z_hi) from DJA's p(z) = exp(-chi2(z) / 2) (column pz_cdf, see catalog/add_pz_cdf.py): a faint galaxy
   with a broad p(z) counts in part (--z-select pz, the default). Galaxies whose p(z) peak lies below z_lo - 1
   (--low-z-cut) are dropped: low-redshift galaxies whose p(z) has a tail into the bin, which otherwise add a
   probability of 1-2% each, hundreds of times. --z-select peak counts the detections whose z_phot,
   the peak of p(z), lies in the bin: faint z ~ 6 galaxies have broad or double-peaked p(z) whose peak often lies
   outside the bin, and that selection loses up to 60% of them.
2. Catalog threshold. A detection enters only if the DJA catalog has it, with a redshift. The fraction of S/N >= 5
   detections that do, per observed LW magnitude (0.9 at 28 AB, 0.45 at 29 AB), multiplies the completeness of the
   injections, in the binned LF and in the transfer matrix.
3. UV magnitudes. The total LW flux is ABC-Kron's. The UV flux is the flux in a band redward of the Lyman break (F115W
   at z ~ 6, rest ~1640 A; F150W at z ~ 7 and 8, rest ~1900 and ~1670 A) times its color with the LW stack in DJA's
   0.5" apertures. M_UV = m_UV - DM(z_mid) + 2.5 log10(1 + z_mid), in the literature's cosmology (flat, H0 = 70,
   Omega_m = 0.3).
4. Binned LF (a 1/V_eff estimate, not a stepwise maximum-likelihood LF): phi = N / (V x dM x C) per 0.5 mag bin of
   observed M_UV, with N the summed probabilities in the bin, V the comoving volume of the redshift bin over the valid
   area, and C the completeness (injections weighted to a size prior, times the catalog fraction of 2) at the apparent
   magnitude of the bin center at the bin's central redshift. It corrects for missed sources but not for magnitude
   scatter (Eddington bias), which only the forward model (5) removes. Bins with C < 0.5 are open symbols.
5. Forward-model fit (the recommended estimate): a Schechter function is mapped to observed LW magnitudes with the
   transfer matrix of ABC-Kron (completeness and scatter together, from the validation injections, times the catalog
   fraction) and fitted to the observed counts with a Poisson likelihood. A 6 arcmin^2 section holds about one galaxy
   brighter than M*, so the bright end is anchored with the two brightest Bouwens+21 stepwise bins (--anchor-n). A bin
   with relative error sigma / phi counts as N = (phi / sigma)^2 galaxies in the volume N / phi (per magnitude) and
   enters the likelihood as Poisson counts, which keeps its constraint in log phi. M*, phi* and alpha are free. Only the
   observed bins brighter than the fit limit enter the likelihood: the 0.5 mag M_UV bin edge just brighter than the
   magnitude where the detection completeness (S/N >= 5, without the catalog fraction) falls below 50%, converted to
   LW magnitude. The model maps M_UV to true LW magnitude with the sample's median UV - LW color (weighted, galaxies with m_LW < 28),
   the color the binned points take galaxy by galaxy.
6. Comparison: Bouwens+21 and Bouwens+22 binned LFs and Schechter fits, and at z ~ 8 the Adams+24 JWST binned LF and
   double power law (literature/, copied from verified entries of the odyssey LF registry). The counts panels also show
   the Bouwens+21 LF passed through the same transfer matrix.

Not included: the photo-z selection function, i.e. the completeness and contamination of the redshift selection
(DJA's p(z) carries no magnitude prior, so faint galaxies at lower redshift add probability at z ~ 7-8); the color
scatter around the median; the variation of the distance modulus within the redshift bin (the bin center is used).
Cosmic variance of one 6 arcmin^2 field is large.

Usage (from examples/primer_uds, after `abckron run data/cutouts --out primer-uds`):
    python ../completeness/uv_lf_photoz.py primer-uds --z 6 7 8 --out uv_lf
"""
from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import astropy.units as u
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from astropy.cosmology import FlatLambdaCDM
from astropy.io import fits
from astropy.table import Table
from scipy.optimize import minimize
from scipy.spatial import cKDTree
from scipy.stats import chi2

from abckron.completeness import InjectionSample, SizePrior, catalog_snr, completeness_table
from abckron.config import load_config
from abckron.io import read_table
from abckron.model import EBModel

HERE = Path(__file__).resolve().parent
COSMO = FlatLambdaCDM(H0=70, Om0=0.3)              # the cosmology of the literature LFs
SNR_CUT = 5.0
R0_KPC, M0, BETA_L = 0.5, -20.0, 0.25              # size prior r_e = R0 (L / L(M0))**BETA_L (illustrative)
LW = ("f277w", "f356w", "f444w")
M_BINS = np.arange(-22.5, -17.49, 0.5)
ANCHOR = "Bouwens+21"                               # Bouwens+22 includes the same data: one of them only
ANCHOR_N = 2                                        # the brightest ANCHOR_N stepwise bins anchor the bright end
MATCH_PX = 3.0
LIT_STYLE = {"Bouwens+21": ("C2", "s"), "Bouwens+22": ("C3", "D"), "Adams+24": ("C4", "^")}   # color, marker
REDSHIFT = {6: {"z_lo": 5.5, "z_hi": 6.5, "uv_band": "f115w"},
            7: {"z_lo": 6.5, "z_hi": 7.5, "uv_band": "f150w"},
            8: {"z_lo": 7.5, "z_hi": 8.5, "uv_band": "f150w"}}
T_EDGES = np.round(np.arange(21.0, 31.21, 0.1), 2)  # true LW magnitude, fine enough that the LF inside a bin is irrelevant
O_EDGES = np.round(np.arange(24.0, 30.01, 0.25), 2)  # observed LW magnitude


def ab(f_njy: np.ndarray) -> np.ndarray:
    with np.errstate(invalid="ignore", divide="ignore"):
        return 31.4 - 2.5 * np.log10(f_njy)


def dm_k(z: np.ndarray | float) -> np.ndarray | float:
    """m - M for a flat f_nu spectrum: distance modulus minus 2.5 log10(1 + z)."""
    return COSMO.distmod(z).value - 2.5 * np.log10(1 + np.asarray(z))


def schechter_mag(m_abs: np.ndarray, log_phi: float, m_star: float, alpha: float) -> np.ndarray:
    x = 10 ** (-0.4 * (np.asarray(m_abs) - m_star))
    return 0.4 * np.log(10) * 10**log_phi * x ** (alpha + 1) * np.exp(-x)


def literature_phi(row, m_abs: np.ndarray) -> np.ndarray:
    """A literature fit (Schechter, or a double power law with phi* per magnitude) at absolute magnitudes m_abs."""
    if row["form"] == "dpl":
        d = np.asarray(m_abs) - row["M_star"]
        return 10 ** row["log_phi_star"] / (10 ** (0.4 * (row["alpha"] + 1) * d) + 10 ** (0.4 * (row["beta"] + 1) * d))
    return schechter_mag(m_abs, row["log_phi_star"], row["M_star"], row["alpha"])


def poisson_interval(n: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """1-sigma (84%) Poisson interval (Gehrels 1986); for summed probabilities an approximation."""
    lo = np.where(n > 0, chi2.ppf(0.16, 2 * n) / 2, 0.0)
    hi = chi2.ppf(0.84, 2 * (n + 1)) / 2
    return n - lo, hi - n


def p_in_bin(cdf: np.ndarray, z_cdf: np.ndarray, z_lo: float, z_hi: float) -> np.ndarray:
    """P(z_lo <= z < z_hi) from DJA's cumulative p(z) (rows of cdf at the redshifts z_cdf)."""
    return np.array([np.diff(np.interp([z_lo, z_hi], z_cdf, c))[0] for c in cdf])


def match_fraction(m: np.ndarray, matched: np.ndarray, edges: np.ndarray) -> np.ndarray:
    """Fraction of detections per magnitude bin that the DJA catalog has, with a redshift."""
    ok = np.isfinite(m)
    n, _ = np.histogram(m[ok], bins=edges)
    k, _ = np.histogram(m[ok & matched], bins=edges)
    return np.where(n > 0, k / np.maximum(n, 1), 0.0)


def detections(st: dict, cfg, model) -> Table:
    """All detections with S/N >= SNR_CUT: ABC-Kron, SExtractor Kron and DJA LW totals, the DJA match (within MATCH_PX
    pixels, with a redshift), its cumulative p(z) and the aperture fluxes for UV colors."""
    from abckron.compare import production_total
    from abckron.inputs import use_aper_index
    from abckron.report import _aperpy_ee
    measured = read_table(st["measure"]["product"])
    totals = read_table(st["apply"]["product"])
    snr = catalog_snr(measured, cfg, model.noise)
    i = np.flatnonzero((snr >= SNR_CUT) & np.asarray(totals["selected"], bool))
    dja = Table.read(HERE / "catalog" / "dja_primer_uds_section_z.fits")
    dist, j = cKDTree(np.c_[dja["x_section"], dja["y_section"]]).query(
        np.c_[np.asarray(totals["x"], float)[i], np.asarray(totals["y"], float)[i]])
    cdf = np.asarray(dja["pz_cdf"], float)[j]
    matched = (dist < MATCH_PX) & (np.asarray(dja["z_phot"], float)[j] > 0) & (cdf[:, -1] > 0.5)

    def lw_stack(flux: str, err: str) -> np.ndarray:
        """Inverse-variance mean of the F277W, F356W and F444W fluxes (uJy), as the LW detection stack."""
        num, den = np.zeros(i.size), np.zeros(i.size)
        for b in LW:
            f, e = np.asarray(dja[f"{b}_{flux}"], float)[j], np.asarray(dja[f"{b}_{err}"], float)[j]
            w = np.where(e > 0, 1 / e**2, 0.0)
            num, den = num + w * f, den + w
        return num / den
    # the SExtractor Kron total (Kron flux / EE at the Kron radius, floored at the aperture total)
    m = measured[i]
    idx = use_aper_index(np.asarray(m["tnpix"], float), cfg.photometry.aperture_diameters_arcsec,
                         cfg.field.pixel_scale_arcsec)
    fap = np.stack([np.asarray(m[c], float) for c in cfg.aperture_columns], 1)
    sk = production_total(fap, np.asarray(m["f_auto"], float), np.asarray(m["r_kron_circ"], float), idx,
                          np.asarray(cfg.aperture_radii_pix, float), _aperpy_ee(cfg, model))["total"]
    t_lw = np.asarray(totals["total"], float)[i]
    out = Table({"det_id": np.asarray(totals["det_id"])[i], "snr": snr[i], "matched": matched,
                 "z_phot": np.where(matched, np.asarray(dja["z_phot"], float)[j], np.nan), "pz_cdf": cdf,
                 "m_lw": ab(t_lw), "m_lw_sextractor_kron": ab(sk), "dja_row": np.where(matched, j, -1)})
    out.meta["z_cdf"] = dja.meta["CDF_Z0"] + dja.meta["CDF_DZ"] * np.arange(dja.meta["CDF_NZ"])
    color_aper = lw_stack("flux_aper_1", "fluxerr_aper_1")
    for b in sorted({c["uv_band"] for c in REDSHIFT.values()}):
        out[f"m_uv_{b}"] = ab(t_lw * np.asarray(dja[f"{b}_flux_aper_1"], float)[j] / color_aper)
    return out


def sample_weights(det: Table, z_lo: float, z_hi: float, how: str, low_z_cut: float | None = None) -> np.ndarray:
    """Weight of each detection in the redshift bin: P(z in bin) (pz) or 1 if z_phot is in the bin (peak); 0 if the
    DJA catalog does not have it. With low_z_cut, pz drops the galaxies whose p(z) peak lies below z_lo - low_z_cut:
    low-redshift galaxies whose p(z) has a tail into the bin."""
    if how == "pz":
        w = p_in_bin(np.asarray(det["pz_cdf"], float), det.meta["z_cdf"], z_lo, z_hi)
        if low_z_cut is not None:
            w = np.where(np.asarray(det["z_phot"], float) >= z_lo - low_z_cut, w, 0.0)
    else:
        z = np.asarray(det["z_phot"], float)
        w = ((z >= z_lo) & (z < z_hi)).astype(float)
    return np.where(np.asarray(det["matched"], bool), w, 0.0)


def fit_lf(counts: np.ndarray, T: np.ndarray, volume: float, z_mid: float, color: float, anchor: Table,
           start: np.ndarray, m_lim: float | None = None) -> tuple[np.ndarray, np.ndarray, callable]:
    """Schechter fit in observed magnitude, with true LW = M_UV + DM(z_mid) - 2.5 log10(1 + z_mid) + color (color =
    m_LW - m_UV): Poisson counts through the transfer matrix T, plus the anchor bins as
    Poisson counts (N = (phi / sigma)^2 in the volume N / phi). Returns the best (log phi*, M*, alpha), random draws
    in its 68% region (delta(-2 ln L) <= 3.53 for 3 parameters) and the model counts as a function of the parameters.
    With m_lim, only observed bins brighter than m_lim enter the likelihood."""
    m_true = 0.5 * (T_EDGES[:-1] + T_EDGES[1:])
    use = np.ones(len(O_EDGES) - 1, bool) if m_lim is None else O_EDGES[1:] <= m_lim + 1e-9
    a_n = (np.asarray(anchor["phi"]) / (0.5 * (np.asarray(anchor["phi_err_lo"]) + np.asarray(anchor["phi_err_hi"])))) ** 2
    a_vol = a_n / np.asarray(anchor["phi"])

    def expected(theta: np.ndarray) -> np.ndarray:
        return (volume * schechter_mag(m_true - dm_k(z_mid) - color, *theta) * 0.1) @ T

    def neg2lnl(theta: np.ndarray) -> float:
        mu = np.clip(expected(theta), 1e-12, None)[use]
        mu_a = np.clip(schechter_mag(np.asarray(anchor["M_UV"]), *theta) * a_vol, 1e-12, None)
        return float(2 * np.sum(mu - counts[use] * np.log(mu)) + 2 * np.sum(mu_a - a_n * np.log(mu_a)))
    best = minimize(neg2lnl, start, method="Nelder-Mead", options={"xatol": 1e-4, "fatol": 1e-5, "maxiter": 4000})
    rng = np.random.default_rng(1)
    draws = best.x + rng.normal(0, [0.25, 0.4, 0.25], (20000, 3))
    region = draws[np.array([neg2lnl(d) - best.fun <= 3.53 for d in draws])]
    return best.x, region, expected


def summarize(best: np.ndarray, region: np.ndarray) -> dict:
    return {"log_phi_star": float(best[0]), "M_star": float(best[1]), "alpha": float(best[2]),
            "log_phi_star_68": [float(region[:, 0].min()), float(region[:, 0].max())],
            "M_star_68": [float(region[:, 1].min()), float(region[:, 1].max())],
            "alpha_68": [float(region[:, 2].min()), float(region[:, 2].max())]}


def run_redshift(zbin: int, det: Table, injections: dict, cfg, model, area_sr: float, args) -> dict:
    """Sample, binned LF, forward-model fit and (optionally) diagnostic fits for one redshift bin."""
    zc = REDSHIFT[zbin]
    z_lo, z_hi = zc["z_lo"], zc["z_hi"]
    z_mid = 0.5 * (z_lo + z_hi)
    volume = float((COSMO.comoving_volume(z_hi) - COSMO.comoving_volume(z_lo)).to(u.Mpc**3).value * area_sr / (4 * np.pi))
    w = sample_weights(det, z_lo, z_hi, args.z_select, args.low_z_cut if args.low_z_cut >= 0 else None)
    m_lw = np.asarray(det["m_lw"], float)
    M_UV = np.asarray(det[f"m_uv_{zc['uv_band']}"], float) - dm_k(z_mid)
    keep = w > 1e-3
    # UV - LW color: weighted median of m_LW - m_UV over galaxies bright enough for a measured UV flux (m_LW < 28)
    col = m_lw - (M_UV + dm_k(z_mid))
    good = keep & np.isfinite(col) & (m_lw < 28.0)
    srt = np.argsort(col[good])
    cw = np.cumsum(w[good][srt])
    color = float(col[good][srt][np.searchsorted(cw, 0.5 * cw[-1])])
    sample = det[keep]["det_id", "z_phot", "m_lw", "m_lw_sextractor_kron", "snr"]
    sample["weight"], sample["M_UV"] = w[keep], M_UV[keep]
    sample.write(args.out / f"sample_z{zbin}.ecsv", overwrite=True)

    # size prior at the bin center; completeness and transfer of the validation injections (not the calibration set:
    # the lookup was trained on it, each injection finds itself among its neighbors, and its transfer is too narrow)
    kpc_per_arcsec = COSMO.kpc_proper_per_arcmin(z_mid).to(u.kpc / u.arcsec).value
    prior = SizePrior(R0_KPC / kpc_per_arcsec * 10 ** (-0.4 * BETA_L * (27.0 - (M0 + dm_k(z_mid)))), 0.25, 0.1, BETA_L)
    matched = np.asarray(det["matched"], bool)
    f_obs = match_fraction(m_lw, matched, O_EDGES)
    mo = 0.5 * (O_EDGES[:-1] + O_EDGES[1:])
    comp = completeness_table([injections["val_table"]], cfg, model.noise, prior, SNR_CUT)
    allc = comp[(comp["depth_lo"] == comp["depth_lo"].min()) & (comp["depth_hi"] == comp["depth_hi"].max())]
    # fit limit: the LW magnitude where the detection completeness (S/N >= 5, no catalog fraction) falls below 50%
    m_c, c_det = 0.5 * (np.asarray(allc["mag_lo"]) + np.asarray(allc["mag_hi"])), np.asarray(allc["completeness"])
    k = np.flatnonzero((c_det[:-1] >= 0.5) & (c_det[1:] < 0.5))[-1]
    m50 = float(np.interp(0.5, [c_det[k + 1], c_det[k]], [m_c[k + 1], m_c[k]]))
    c_of_m = lambda m: (np.interp(m, 0.5 * (allc["mag_lo"] + allc["mag_hi"]), allc["completeness"])
                        * np.interp(m, mo, f_obs))
    M_lim = float(np.floor(2 * (m50 - dm_k(z_mid) - color)) / 2)     # M_UV bin edge just brighter than the 50% point
    m_lim = M_lim + dm_k(z_mid) + color
    lit_b = Table.read(HERE / "literature" / f"uvlf_z{zbin}_bins.ecsv")
    lit_f = Table.read(HERE / "literature" / f"uvlf_z{zbin}_fits.ecsv")
    ref_fit = lit_f[lit_f["reference"] == ANCHOR][0]

    # 1. binned LF, corrected for completeness only; and the anchor LF through the same completeness
    mid = 0.5 * (M_BINS[:-1] + M_BINS[1:])
    n, _ = np.histogram(M_UV[keep], bins=M_BINS, weights=w[keep])
    c = c_of_m(mid + dm_k(z_mid) + color)
    phi = n / (volume * 0.5 * np.maximum(c, 1e-3))
    elo, ehi = poisson_interval(n)
    n_ref = np.array([volume * np.trapezoid(literature_phi(ref_fit, mm), mm) for mm in
                      (np.linspace(a, a + 0.5, 21) for a in M_BINS[:-1])]) * c
    binned = Table({"M_UV": mid, "N": n, "completeness": c, "phi": phi,
                    "phi_err_lo": elo / (volume * 0.5 * np.maximum(c, 1e-3)),
                    "phi_err_hi": ehi / (volume * 0.5 * np.maximum(c, 1e-3)), f"N_{ANCHOR}": n_ref})
    binned.write(args.out / f"uvlf_z{zbin}_binned.ecsv", overwrite=True)

    # 2. forward-model fit in observed LW magnitude, the bright end anchored by the literature
    T_raw = np.nan_to_num(injections["val"].transfer_matrix(prior, T_EDGES, O_EDGES, "abc_kron", SNR_CUT)[0])
    T = T_raw * f_obs
    counts, _ = np.histogram(m_lw, bins=O_EDGES, weights=w)
    ok = lit_b[(lit_b["reference"] == ANCHOR) & ~lit_b["upper_limit"] & (lit_b["phi"] > 0)]
    anchor = ok[np.argsort(ok["M_UV"])[:args.anchor_n]]
    start = np.array([ref_fit["log_phi_star"], ref_fit["M_star"], ref_fit["alpha"]])
    best_x, region, expected = fit_lf(counts, T, volume, z_mid, color, anchor, start, m_lim=m_lim)
    m_true = 0.5 * (T_EDGES[:-1] + T_EDGES[1:])
    ref_counts = (volume * literature_phi(ref_fit, m_true - dm_k(z_mid) - color) * 0.1) @ T
    fit = summarize(best_x, region) | {"anchor": f"{ANCHOR} bins at M_UV = {', '.join(f'{m:.2f}' for m in anchor['M_UV'])}"}
    res = {"z": zbin, "z_lo": z_lo, "z_hi": z_hi, "uv_band": zc["uv_band"], "volume_Mpc3": volume, "color_lw_minus_uv": color,
           "m50_detection_lw": m50, "fit_limit_M_UV": M_lim, "fit_limit_m_lw": m_lim,
           "n_sample_fit_range": float(counts[O_EDGES[1:] <= m_lim + 1e-9].sum()),
           f"n_expected_{ANCHOR}_fit_range": float(ref_counts[O_EDGES[1:] <= m_lim + 1e-9].sum()),
           "n_sample": float(w.sum()), f"n_expected_{ANCHOR}": float(ref_counts.sum()),
           "size_prior": {"re27_arcsec": prior.re27_arcsec, "R0_kpc": R0_KPC, "M0": M0, "beta": BETA_L}, "fit": fit}

    if args.diagnostics:
        diag = {"default": fit}
        T_cal = np.nan_to_num(injections["cal"].transfer_matrix(prior, T_EDGES, O_EDGES, "abc_kron", SNR_CUT)[0]) * f_obs
        diag["transfer of the calibration injections (self-matched)"] = summarize(
            *fit_lf(counts, T_cal, volume, z_mid, color, anchor, start, m_lim=m_lim)[:2])
        m_sk = np.asarray(det["m_lw_sextractor_kron"], float)
        T_sk = (np.nan_to_num(injections["val"].transfer_matrix(prior, T_EDGES, O_EDGES, "sextractor_kron", SNR_CUT)[0])
                * match_fraction(m_sk, matched, O_EDGES))
        diag["SExtractor Kron totals, their own transfer"] = summarize(
            *fit_lf(np.histogram(m_sk, bins=O_EDGES, weights=w)[0], T_sk, volume, z_mid, color, anchor, start, m_lim=m_lim)[:2])
        C = T.sum(1)
        T_c = np.array([np.histogram([m], bins=O_EDGES)[0] * cc for m, cc in zip(m_true, C, strict=True)], float)
        diag["completeness only (no magnitude scatter)"] = summarize(*fit_lf(counts, T_c, volume, z_mid, color, anchor, start, m_lim=m_lim)[:2])
        diag["no catalog fraction in the transfer"] = summarize(
            *fit_lf(counts, T_raw, volume, z_mid, color, anchor, start, m_lim=m_lim)[:2])
        other = "peak" if args.z_select == "pz" else "pz"
        w2 = sample_weights(det, z_lo, z_hi, other, args.low_z_cut if args.low_z_cut >= 0 else None)
        diag[f"--z-select {other} ({w2.sum():.0f} galaxies)"] = summarize(
            *fit_lf(np.histogram(m_lw, bins=O_EDGES, weights=w2)[0], T, volume, z_mid, color, anchor, start, m_lim=m_lim)[:2])
        res["diagnostics"] = diag
        for k, v in diag.items():
            logging.info("z ~ %d  %-55s M* %.2f [%.2f, %.2f]  alpha %.2f [%.2f, %.2f]  log phi* %.2f", zbin, k,
                         v["M_star"], *v["M_star_68"], v["alpha"], *v["alpha_68"], v["log_phi_star"])
    rng = np.random.default_rng(1)
    plot = {"lit_b": lit_b, "lit_f": lit_f, "anchor": anchor, "region": region[rng.choice(len(region), min(300, len(region)), False)],
            "best": best_x, "binned": binned, "counts": counts, "expected": expected(best_x), "ref_counts": ref_counts,
            "sk_counts": np.histogram(np.asarray(det["m_lw_sextractor_kron"], float), bins=O_EDGES, weights=w)[0],
            "m50": m_lim, "M50": M_lim,
            "intrinsic": volume * schechter_mag(m_true - dm_k(z_mid) - color, *best_x) * 0.25}
    logging.info("z ~ %d: N = %.1f, %s expects %.1f; color m_LW - m_UV = %.2f; M* %.2f, alpha %.2f [%.2f, %.2f]", zbin,
                 w.sum(), ANCHOR, ref_counts.sum(), color, fit["M_star"], fit["alpha"], *fit["alpha_68"])
    return res | {"_plot": plot}


def plot_all(results: list[dict], area_arcmin2: float, how: str, path: Path) -> None:
    """Top row: the LF per redshift bin with the literature; bottom row: the counts in observed LW magnitude."""
    ncol = len(results)
    fig, axes = plt.subplots(2, ncol, figsize=(5.4 * ncol, 9.0), squeeze=False)
    mm = np.linspace(-23, -17, 200)
    m_true = 0.5 * (T_EDGES[:-1] + T_EDGES[1:])
    mo = 0.5 * (O_EDGES[:-1] + O_EDGES[1:])
    for col, r in enumerate(results):
        p = r["_plot"]
        a, b = axes[0, col], axes[1, col]
        style = LIT_STYLE
        for ref in dict.fromkeys(p["lit_b"]["reference"]):
            s = p["lit_b"]["reference"] == ref
            color, marker = style[ref]
            a.errorbar(p["lit_b"]["M_UV"][s], p["lit_b"]["phi"][s], yerr=[p["lit_b"]["phi_err_lo"][s], p["lit_b"]["phi_err_hi"][s]],
                       fmt=marker, ms=4, color=color, mfc="none", lw=0.8, label=f"{ref} bins (z = {p['lit_b']['z'][s][0]:g})")
        for row in p["lit_f"]:
            a.plot(mm, literature_phi(row, mm), color=style[row["reference"]][0], lw=0.8, ls=":",
                   label=f"{row['reference']} {'DPL' if row['form'] == 'dpl' else 'Schechter'}")
        a.plot(p["anchor"]["M_UV"], p["anchor"]["phi"], "s", ms=7, mfc="none", mec="k", mew=1.2,
               label=f"{ANCHOR} bins used to anchor the fit")
        curves = np.array([schechter_mag(mm, *q) for q in p["region"]])
        a.fill_between(mm, curves.min(0), curves.max(0), color="#1d2bd8", alpha=0.18, lw=0, label="fit, 68% region")
        a.plot(mm, schechter_mag(mm, *p["best"]), color="#1d2bd8", lw=1.8, label="this example: forward-model fit")
        bt = p["binned"]
        n, c = np.asarray(bt["N"]), np.asarray(bt["completeness"])
        for sel, mfc, lab in (((n > 0) & (c >= 0.5), "k", "C >= 50%"), ((n > 0) & (c < 0.5), "white", "C < 50%")):
            a.errorbar(bt["M_UV"][sel], bt["phi"][sel], yerr=[bt["phi_err_lo"][sel], bt["phi_err_hi"][sel]], fmt="o",
                       color="k", mfc=mfc, ms=5, label=f"this example: N / (V dM C), {lab}")
        a.axvline(p["M50"], color="0.4", lw=0.8, ls="-.", label="fit limit: 50% detection completeness")
        a.set_yscale("log")
        a.set_xlim(-23, -17.3)
        a.set_ylim(1e-6, 5e-2)
        a.set_xlabel("M_UV (AB)")
        a.set_ylabel("phi (Mpc^-3 mag^-1)")
        a.legend(fontsize=6, frameon=False, loc="lower right")
        f = r["fit"]
        a.set_title(f"z = {r['z_lo']:g}-{r['z_hi']:g}: M* = {f['M_star']:.2f}, alpha = {f['alpha']:.2f} "
                    f"[{f['alpha_68'][0]:.2f}, {f['alpha_68'][1]:.2f}]", fontsize=9)
        b.step(mo, p["counts"], where="mid", color="k", lw=1.4, label="observed, ABC-Kron total (LW)")
        b.step(mo, p["sk_counts"], where="mid", color="k", lw=1.2, ls="--", label="same galaxies, SExtractor Kron total")
        b.step(mo, p["expected"], where="mid", color="#1d2bd8", lw=1.4, label="forward model, best fit")
        b.step(mo, p["ref_counts"], where="mid", color=style[ANCHOR][0], lw=1.0,
               label=f"{ANCHOR} LF through the same transfer")
        b.plot(m_true, p["intrinsic"], color="0.5", lw=1.0, ls="--", label="intrinsic (best fit)")
        b.axvline(p["m50"], color="0.4", lw=0.8, ls="-.", label="fit limit: 50% detection completeness")
        b.set_xlim(24, 30)
        b.set_ylim(0, max(p["counts"].max(), p["ref_counts"].max(), 1) * 1.6)
        b.set_xlabel("LW magnitude (AB): observed, or true for the intrinsic curve")
        b.set_ylabel("galaxies per 0.25 mag" + (" (summed P(z))" if how == "pz" else ""))
        b.legend(fontsize=6.5, frameon=False, loc="upper left")
        b.set_title(f"brighter than the fit limit: N = {r['n_sample_fit_range']:.0f} in {area_arcmin2:.1f} arcmin^2; "
                    f"{ANCHOR} x C x f: {r[f'n_expected_{ANCHOR}_fit_range']:.0f}", fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run_dir", type=Path)
    ap.add_argument("--z", type=int, nargs="+", choices=sorted(REDSHIFT), default=[6])
    ap.add_argument("--z-select", choices=("pz", "peak"), default="pz",
                    help="count detections by P(z in bin) (pz, default) or by z_phot, the p(z) peak, in the bin (peak)")
    ap.add_argument("--low-z-cut", type=float, default=1.0,
                    help="with --z-select pz, drop galaxies whose z_phot (p(z) peak) is below z_lo - LOW_Z_CUT "
                         "(default 1.0; a negative value keeps all)")
    ap.add_argument("--anchor-n", type=int, default=ANCHOR_N,
                    help=f"the brightest {ANCHOR} bins added to the likelihood (default {ANCHOR_N})")
    ap.add_argument("--diagnostics", action="store_true",
                    help="also fit: the transfer of the calibration set; SExtractor Kron totals with their own transfer; "
                         "completeness without scatter; no catalog fraction; the other --z-select")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    args.out.mkdir(parents=True, exist_ok=True)
    run = args.run_dir
    cfg = load_config(next(run.glob("*.toml")))
    st = json.loads(sorted((run / "runs" / "run-all").glob("v*/state.json"))[-1].read_text())["steps"]
    model = EBModel.load(st["calibrate"]["product"])
    measured = read_table(st["measure"]["product"])
    det = detections(st, cfg, model)
    area_sr = fits.getdata(cfg.image_path("valid")).sum() * (cfg.field.pixel_scale_arcsec * u.arcsec).to(u.rad).value ** 2
    tables = {k: read_table(st[f"inject_R_{k}"]["product"]) for k in ("val", "cal")}
    for t in tables.values():
        t.convert_bytestring_to_unicode()
    injections = {"val_table": tables["val"], "val": InjectionSample.from_sets([tables["val"]], cfg, model, measured)}
    if args.diagnostics:
        injections["cal"] = InjectionSample.from_sets([tables["cal"]], cfg, model, measured)
    results = [run_redshift(z, det, injections, cfg, model, area_sr, args) for z in args.z]
    tag = "".join(str(z) for z in args.z)
    plot_all(results, area_sr * (180 / np.pi * 60) ** 2, args.z_select, args.out / f"uvlf_z{tag}.png")
    out = {"z_select": args.z_select, "low_z_cut": args.low_z_cut, "n_detected_snr5": len(det), "n_in_dja_with_z": int(np.sum(det["matched"])),
           "bins": [{k: v for k, v in r.items() if k != "_plot"} for r in results]}
    (args.out / f"uvlf_z{tag}.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
