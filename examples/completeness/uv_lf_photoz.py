"""z ~ 6 or z ~ 7 UV luminosity function of the PRIMER-UDS example section, compared with the literature.

What the script does, and why:

1. Sample. Detections of the abckron run (LW stack F277W+F356W+F444W) with S/N >= 5 in the color aperture, matched to
   the DJA PRIMER-UDS photometric-redshift catalog cut to the same section (catalog/, 0.5" aperture fluxes in 22
   bands and EAZY redshifts), with z_phot in the redshift bin. --z-quality also requires a well-constrained redshift
   (16th and 84th percentiles within 0.5 of the bin edges), which removes most faint candidates and flattens the
   faint end unless its selection function is modeled.
2. UV magnitudes. The total LW flux is ABC-Kron's. The UV flux is the flux in a band redward of the Lyman break (F115W
   at z ~ 6, rest ~1640 A; F150W at z ~ 7, rest ~1900 A) times its color with the LW stack in DJA's 0.5" apertures.
   M_UV = m_UV - DM(z) + 2.5 log10(1 + z), in the literature's cosmology (flat, H0 = 70, Omega_m = 0.3).
3. Binned LF (a 1/V_eff estimate, not a stepwise maximum-likelihood LF): phi = N / (V x dM x C) per 0.5 mag bin of
   observed M_UV, with N the galaxies in the bin, V the comoving volume of the redshift bin over the valid area, and
   C the completeness of the injections (weighted to a size prior) at the apparent magnitude of the bin center at
   the bin's central redshift. It corrects for missed sources but not for magnitude scatter (Eddington bias), which
   only the forward model (4) removes. Bins with C < 0.5 are open symbols.
4. Forward-model fit (the recommended estimate): a Schechter function is mapped to observed LW magnitudes with the
   transfer matrix of ABC-Kron (completeness and scatter together, from the calibration injections) and fitted to the
   observed counts with a Poisson likelihood. A 6 arcmin^2 section holds about one galaxy brighter than M*, so the
   bright end is anchored with the Bouwens+21 stepwise bins brighter than ANCHOR_BRIGHTER (--anchor-brighter; at
   z ~ 6: M_UV = -22.52 and -22.02). A bin with relative error sigma / phi counts as N = (phi / sigma)^2 galaxies in
   the volume N / phi (per magnitude) and enters the likelihood as Poisson counts, which keeps its constraint in log
   phi: these bins lie 1.5 dex below phi at M* and fix the exponential cutoff. M*, phi* and alpha are free. UV and LW magnitudes are taken equal (f_nu flat, beta = -2).
5. Comparison: Bouwens+21 and Bouwens+22 binned LFs and Schechter fits (literature/, copied from verified entries of
   the odyssey LF registry). Spectroscopic LFs are lower (incomplete) and are not shown.

Not included: the completeness and contamination of the photometric-redshift selection (taken as 1 and 0), and the
variation of the distance modulus within the redshift bin in the forward model (the bin center is used). Both matter
at the 10-20% level and are part of a full analysis; cosmic variance of one 6 arcmin^2 field is larger.

Usage (from examples/primer_uds, after `abckron run data/cutouts --out primer-uds`):
    python ../completeness/uv_lf_photoz.py primer-uds --z 6 --out uv_lf_z6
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
COSMO = FlatLambdaCDM(H0=70, Om0=0.3)              # the cosmology of the Bouwens LFs
SNR_CUT = 5.0
R0_KPC, M0, BETA_L = 0.5, -20.0, 0.25              # size prior r_e = R0 (L / L(M0))**BETA_L (illustrative)
LW = ("f277w", "f356w", "f444w")
M_BINS = np.arange(-22.5, -17.49, 0.5)
ANCHOR = "Bouwens+21"                               # Bouwens+22 includes the same data: one of them only
ANCHOR_BRIGHTER = -22.0                             # literature stepwise bins brighter than this anchor the bright end
REDSHIFT = {6: {"z_lo": 5.5, "z_hi": 6.5, "uv_band": "f115w"},
            7: {"z_lo": 6.5, "z_hi": 7.5, "uv_band": "f150w"}}


def ab(f_njy: np.ndarray) -> np.ndarray:
    return 31.4 - 2.5 * np.log10(f_njy)


def dm_k(z: np.ndarray | float) -> np.ndarray | float:
    """m - M for a flat f_nu spectrum: distance modulus minus 2.5 log10(1 + z)."""
    return COSMO.distmod(z).value - 2.5 * np.log10(1 + np.asarray(z))


def schechter_mag(m_abs: np.ndarray, log_phi: float, m_star: float, alpha: float) -> np.ndarray:
    x = 10 ** (-0.4 * (np.asarray(m_abs) - m_star))
    return 0.4 * np.log(10) * 10**log_phi * x ** (alpha + 1) * np.exp(-x)


def poisson_interval(n: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """1-sigma (84%) Poisson interval (Gehrels 1986)."""
    lo = np.where(n > 0, chi2.ppf(0.16, 2 * n) / 2, 0.0)
    hi = chi2.ppf(0.84, 2 * (n + 1)) / 2
    return n - lo, hi - n


def fit_lf(counts: np.ndarray, T: np.ndarray, volume: float, z_mid: float, m_true: np.ndarray, anchor: Table,
           start: np.ndarray) -> tuple[np.ndarray, np.ndarray, callable]:
    """Schechter fit in observed magnitude: Poisson counts through the transfer matrix T, plus the anchor bins as
    Poisson counts (N = (phi / sigma)^2 in the volume N / phi). Returns the best (log phi*, M*, alpha), random draws
    in its 68% region (delta(-2 ln L) <= 3.53 for 3 parameters) and the model counts as a function of the parameters."""
    a_n = (np.asarray(anchor["phi"]) / (0.5 * (np.asarray(anchor["phi_err_lo"]) + np.asarray(anchor["phi_err_hi"])))) ** 2
    a_vol = a_n / np.asarray(anchor["phi"])

    def expected(theta: np.ndarray) -> np.ndarray:
        return (volume * schechter_mag(m_true - dm_k(z_mid), *theta) * 0.1) @ T

    def neg2lnl(theta: np.ndarray) -> float:
        mu = np.clip(expected(theta), 1e-12, None)
        mu_a = np.clip(schechter_mag(np.asarray(anchor["M_UV"]), *theta) * a_vol, 1e-12, None)
        return float(2 * np.sum(mu - counts * np.log(mu)) + 2 * np.sum(mu_a - a_n * np.log(mu_a)))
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


def select(st: dict, cfg, model, z_lo: float, z_hi: float, uv_band: str, z_quality: bool = False) -> tuple[Table, dict]:
    measured = read_table(st["measure"]["product"])
    totals = read_table(st["apply"]["product"])
    snr = catalog_snr(measured, cfg, model.noise)
    dja = Table.read(HERE / "catalog" / "dja_primer_uds_section_z.fits")
    d, j = cKDTree(np.c_[dja["x_section"], dja["y_section"]]).query(np.c_[totals["x"], totals["y"]])
    match = d < 3.0
    z = np.where(match, np.asarray(dja["z_phot"], float)[j], np.nan)
    z16 = np.where(match, np.asarray(dja["z160"], float)[j], np.nan)
    z84 = np.where(match, np.asarray(dja["z840"], float)[j], np.nan)
    sel = (snr >= SNR_CUT) & np.asarray(totals["selected"], bool) & (z >= z_lo) & (z < z_hi)
    if z_quality:
        sel &= (z16 > z_lo - 0.5) & (z84 < z_hi + 0.5)
    i, k = np.flatnonzero(sel), j[sel]

    def lw_stack(flux: str, err: str) -> np.ndarray:
        """Inverse-variance mean of the F277W, F356W and F444W fluxes (uJy), as the LW detection stack."""
        num, den = np.zeros(i.size), np.zeros(i.size)
        for b in LW:
            f, e = np.asarray(dja[f"{b}_{flux}"], float)[k], np.asarray(dja[f"{b}_{err}"], float)[k]
            w = np.where(e > 0, 1 / e**2, 0.0)
            num, den = num + w * f, den + w
        return num / den
    f_uv = np.asarray(dja[f"{uv_band}_flux_aper_1"], float)[k]
    t_lw = np.asarray(totals["total"], float)[i]
    m_uv = ab(t_lw * f_uv / lw_stack("flux_aper_1", "fluxerr_aper_1"))
    # the SExtractor Kron total of the same galaxies (Kron flux / EE at the Kron radius, floored at the aperture total)
    from abckron.compare import production_total
    from abckron.inputs import use_aper_index
    from abckron.report import _aperpy_ee
    m = measured[i]
    idx = use_aper_index(np.asarray(m["tnpix"], float), cfg.photometry.aperture_diameters_arcsec, cfg.field.pixel_scale_arcsec)
    fap = np.stack([np.asarray(m[c], float) for c in cfg.aperture_columns], 1)
    sk = production_total(fap, np.asarray(m["f_auto"], float), np.asarray(m["r_kron_circ"], float), idx,
                          np.asarray(cfg.aperture_radii_pix, float), _aperpy_ee(cfg, model))["total"]
    out = Table({"det_id": np.asarray(totals["det_id"])[i], "z_phot": z[i], "m_lw": ab(t_lw), "m_uv": m_uv,
                 "M_UV": m_uv - dm_k(z[i]), "snr": snr[i], "m_lw_sextractor_kron": ab(sk),
                 "m_lw_dja": ab(1e3 * lw_stack("tot_1", "etot_1"))})       # DJA aperture x apcorr total (uJy -> nJy)
    info = {"n_detected_snr5": int(np.sum((snr >= SNR_CUT) & np.asarray(totals["selected"], bool))),
            "n_matched": int(match.sum()), "n_selected": int(sel.sum())}
    return out, info


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run_dir", type=Path)
    ap.add_argument("--z", type=int, choices=sorted(REDSHIFT), default=6)
    ap.add_argument("--z-quality", action="store_true",
                    help="also require the 16th and 84th redshift percentiles within 0.5 of the bin edges")
    ap.add_argument("--anchor-brighter", type=float, default=ANCHOR_BRIGHTER,
                    help=f"Bouwens+21 bins brighter than this M_UV are added to the likelihood (default {ANCHOR_BRIGHTER})")
    ap.add_argument("--diagnostics", action="store_true",
                    help="also fit: the transfer of the calibration set; SExtractor Kron totals with their own transfer; "
                         "completeness without scatter; a wider redshift window")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    args.out.mkdir(parents=True, exist_ok=True)
    zc = REDSHIFT[args.z]
    z_lo, z_hi = zc["z_lo"], zc["z_hi"]
    z_mid = 0.5 * (z_lo + z_hi)
    run = args.run_dir
    cfg = load_config(next(run.glob("*.toml")))
    st = json.loads(sorted((run / "runs" / "run-all").glob("v*/state.json"))[-1].read_text())["steps"]
    model = EBModel.load(st["calibrate"]["product"])
    measured = read_table(st["measure"]["product"])
    sample, info = select(st, cfg, model, z_lo, z_hi, zc["uv_band"], args.z_quality)
    sample.write(args.out / f"sample_z{args.z}.ecsv", overwrite=True)

    # comoving volume of the redshift bin over the valid area of the section
    area_sr = fits.getdata(cfg.image_path("valid")).sum() * (cfg.field.pixel_scale_arcsec * u.arcsec).to(u.rad).value ** 2
    volume = float((COSMO.comoving_volume(z_hi) - COSMO.comoving_volume(z_lo)).to(u.Mpc**3).value * area_sr / (4 * np.pi))

    # size prior at the bin center, and the validation injections: completeness and transfer. Not the calibration set:
    # the lookup was trained on it, each injection finds itself among its neighbors, and its transfer is too narrow.
    kpc_per_arcsec = COSMO.kpc_proper_per_arcmin(z_mid).to(u.kpc / u.arcsec).value
    prior = SizePrior(R0_KPC / kpc_per_arcsec * 10 ** (-0.4 * BETA_L * (27.0 - (M0 + dm_k(z_mid)))), 0.25, 0.1, BETA_L)
    val = read_table(st["inject_R_val"]["product"])
    cal = read_table(st["inject_R_cal"]["product"])
    for t in (val, cal):
        t.convert_bytestring_to_unicode()
    comp = completeness_table([val], cfg, model.noise, prior, SNR_CUT)
    allc = comp[(comp["depth_lo"] == comp["depth_lo"].min()) & (comp["depth_hi"] == comp["depth_hi"].max())]
    c_of_m = lambda m: np.interp(m, 0.5 * (allc["mag_lo"] + allc["mag_hi"]), allc["completeness"])

    # 1. binned LF, corrected for completeness only
    mid = 0.5 * (M_BINS[:-1] + M_BINS[1:])
    n, _ = np.histogram(sample["M_UV"], bins=M_BINS)
    c = c_of_m(mid + dm_k(z_mid))
    phi = n / (volume * 0.5 * np.maximum(c, 1e-3))
    elo, ehi = poisson_interval(n.astype(float))
    binned = Table({"M_UV": mid, "N": n, "completeness": c, "phi": phi, "phi_err_lo": elo / (volume * 0.5 * c),
                    "phi_err_hi": ehi / (volume * 0.5 * c)})
    binned.write(args.out / f"uvlf_z{args.z}_binned.ecsv", overwrite=True)

    # 2. forward-model fit in observed LW magnitude, with the bright end anchored by the literature
    t_edges = np.round(np.arange(21.0, 31.21, 0.1), 2)
    o_edges = np.round(np.arange(24.0, 30.01, 0.25), 2)
    inj = InjectionSample.from_sets([val], cfg, model, measured)
    T = np.nan_to_num(inj.transfer_matrix(prior, t_edges, o_edges, "abc_kron", SNR_CUT)[0])
    m_true = 0.5 * (t_edges[:-1] + t_edges[1:])
    counts, _ = np.histogram(sample["m_lw"], bins=o_edges)
    lit_b = Table.read(HERE / "literature" / f"uvlf_z{args.z}_bins.ecsv")
    lit_s = Table.read(HERE / "literature" / f"uvlf_z{args.z}_schechter.ecsv")
    anchor = lit_b[(lit_b["reference"] == ANCHOR) & ~lit_b["upper_limit"] & (lit_b["phi"] > 0)
                   & (lit_b["M_UV"] < args.anchor_brighter)]
    start = np.array([lit_s["log_phi_star"][0], lit_s["M_star"][0], lit_s["alpha"][0]])
    best_x, region, expected = fit_lf(counts, T, volume, z_mid, m_true, anchor, start)
    rng = np.random.default_rng(1)
    fit = summarize(best_x, region) | {
        "anchor": f"{ANCHOR} bins brighter than M_UV = {args.anchor_brighter:g}: "
                  f"{', '.join(f'{m:.2f}' for m in anchor['M_UV'])}"}

    # 3. figure
    fig, (a, b) = plt.subplots(1, 2, figsize=(11.5, 4.6), gridspec_kw={"width_ratios": [1.35, 1]})
    mm = np.linspace(-23, -17, 200)
    for k, ref in enumerate(sorted(set(lit_b["reference"]))):
        s = lit_b["reference"] == ref
        a.errorbar(lit_b["M_UV"][s], lit_b["phi"][s], yerr=[lit_b["phi_err_lo"][s], lit_b["phi_err_hi"][s]],
                   fmt="sD"[k % 2], ms=4, color=f"C{k + 2}", mfc="none", lw=0.8,
                   label=f"{ref} (z = {lit_b['z'][s][0]:g})")
    for k, r in enumerate(lit_s):
        a.plot(mm, schechter_mag(mm, r["log_phi_star"], r["M_star"], r["alpha"]), color=f"C{k + 2}", lw=0.8, ls=":",
               label=f"{r['reference']} Schechter")
    a.plot(anchor["M_UV"], anchor["phi"], "s", ms=7, mfc="none", mec="k", mew=1.2,
           label=f"{ANCHOR} bins used to anchor the fit (M_UV < {args.anchor_brighter:g})")
    curves = np.array([schechter_mag(mm, *p) for p in region[rng.choice(len(region), min(300, len(region)), False)]])
    a.fill_between(mm, curves.min(0), curves.max(0), color="#1d2bd8", alpha=0.18, lw=0, label="fit, 68% region")
    a.plot(mm, schechter_mag(mm, *best_x), color="#1d2bd8", lw=1.8, label="this example: forward-model fit")
    good, weak = (n > 0) & (c >= 0.5), (n > 0) & (c < 0.5)
    a.errorbar(mid[good], phi[good], yerr=[binned["phi_err_lo"][good], binned["phi_err_hi"][good]], fmt="o",
               color="k", ms=5, label="this example: N / (V dM C) per observed M_UV bin, C >= 50%")
    a.errorbar(mid[weak], phi[weak], yerr=[binned["phi_err_lo"][weak], binned["phi_err_hi"][weak]], fmt="o",
               color="k", mfc="white", ms=5, label="this example: same, C < 50%")
    a.set_yscale("log")
    a.set_xlim(-23, -17.3)
    a.set_ylim(1e-6, 5e-2)
    a.set_xlabel("M_UV (AB)")
    a.set_ylabel("phi (Mpc^-3 mag^-1)")
    a.legend(fontsize=6.5, frameon=False, loc="lower right")
    a.set_title(f"z = {z_lo:g}-{z_hi:g}: {info['n_selected']} galaxies in "
                f"{area_sr * (180 / np.pi * 60) ** 2:.1f} arcmin^2", fontsize=9)
    mo = 0.5 * (o_edges[:-1] + o_edges[1:])
    b.step(mo, counts, where="mid", color="k", lw=1.4, label="observed, ABC-Kron total (LW)")
    sk_counts, _ = np.histogram(sample["m_lw_sextractor_kron"], bins=o_edges)
    b.step(mo, sk_counts, where="mid", color="k", lw=1.2, ls="--", label="same galaxies, SExtractor Kron total (LW)")
    dja_counts, _ = np.histogram(sample["m_lw_dja"], bins=o_edges)
    b.step(mo, dja_counts, where="mid", color="0.55", lw=1.0, ls=":", label="same galaxies, DJA total (LW)")
    b.step(mo, expected(best_x), where="mid", color="#1d2bd8", lw=1.4, label="forward model, best fit")
    b.plot(m_true, volume * schechter_mag(m_true - dm_k(z_mid), *best_x) * 0.25, color="0.5", lw=1.0, ls="--",
           label="intrinsic (same fit)")
    b.set_xlim(24, 30)
    b.set_ylim(0, max(counts.max(), 1) * 1.8)
    b.set_xlabel("LW magnitude (AB): observed, or true for the intrinsic curve")
    b.set_ylabel("galaxies per 0.25 mag")
    b.legend(fontsize=7.5, frameon=False, loc="upper left")
    fig.tight_layout()
    fig.savefig(args.out / f"uvlf_z{args.z}.png", dpi=130)
    plt.close(fig)
    result = {"redshift_bin": [z_lo, z_hi], "uv_band": zc["uv_band"], "selection": info, "volume_Mpc3": volume,
              "size_prior": {"re27_arcsec": prior.re27_arcsec, "R0_kpc": R0_KPC, "M0": M0, "beta": BETA_L}, "fit": fit}
    if args.diagnostics:
        diag = {"default: ABC-Kron, transfer of the validation set": fit}
        inj_cal = InjectionSample.from_sets([cal], cfg, model, measured)
        T_cal = np.nan_to_num(inj_cal.transfer_matrix(prior, t_edges, o_edges, "abc_kron", SNR_CUT)[0])
        diag["ABC-Kron, transfer of the calibration set (self-matched)"] = summarize(
            *fit_lf(counts, T_cal, volume, z_mid, m_true, anchor, start)[:2])
        T_sk = np.nan_to_num(inj.transfer_matrix(prior, t_edges, o_edges, "sextractor_kron", SNR_CUT)[0])
        sk_counts_fit, _ = np.histogram(sample["m_lw_sextractor_kron"], bins=o_edges)
        diag["SExtractor Kron totals, their own transfer"] = summarize(
            *fit_lf(sk_counts_fit, T_sk, volume, z_mid, m_true, anchor, start)[:2])
        C = T.sum(1)
        T_c = np.array([np.histogram([m], bins=o_edges)[0] * cc for m, cc in zip(m_true, C, strict=True)], float)
        diag["ABC-Kron, completeness only (no scatter)"] = summarize(
            *fit_lf(counts, T_c, volume, z_mid, m_true, anchor, start)[:2])
        wide, winfo = select(st, cfg, model, z_lo - 0.5, z_hi + 0.5, zc["uv_band"], args.z_quality)
        v_wide = float((COSMO.comoving_volume(z_hi + 0.5) - COSMO.comoving_volume(z_lo - 0.5)).to(u.Mpc**3).value
                       * area_sr / (4 * np.pi))
        w_counts, _ = np.histogram(wide["m_lw"], bins=o_edges)
        diag[f"ABC-Kron, z_phot {z_lo - 0.5:g}-{z_hi + 0.5:g} ({winfo['n_selected']} galaxies)"] = summarize(
            *fit_lf(w_counts, T, v_wide, z_mid, m_true, anchor, start)[:2])
        result["diagnostics"] = diag
        for k, v in diag.items():
            logging.info("%-58s M* %.2f [%.2f, %.2f]  alpha %.2f [%.2f, %.2f]  log phi* %.2f", k, v["M_star"],
                         *v["M_star_68"], v["alpha"], *v["alpha_68"], v["log_phi_star"])
    (args.out / f"uvlf_z{args.z}.json").write_text(json.dumps(result, indent=1))
    logging.info("UV LF z ~ %d: %s", args.z, json.dumps(result))


if __name__ == "__main__":
    main()
