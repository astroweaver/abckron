"""z ~ 7 UV luminosity function of the PRIMER-UDS example section, compared with the literature.

What the script does, and why:

1. Sample. Detections of the abckron run (LW stack F277W+F356W+F444W) with S/N >= 5 in the color aperture, matched to
   the DJA PRIMER-UDS photometric-redshift catalog cut to the same section (catalog/, 0.5" aperture fluxes in 22
   bands and EAZY redshifts), with 6.5 <= z_phot < 7.5 and a well-constrained redshift (z_16 > 6, z_84 < 8).
2. UV magnitudes. The total LW flux is ABC-Kron's. The UV flux is the F150W flux (rest ~1900 A at z = 7, free of the
   Lyman break) times the F150W / LW color in the 0.5" apertures, each aperture corrected to total with DJA's
   point-source correction (the sources are compact, so this also removes the PSF difference between the bands).
   M_UV = m_UV - DM(z) + 2.5 log10(1 + z), in the literature's cosmology (flat, H0 = 70, Omega_m = 0.3).
3. Binned LF (the usual 1/V_eff estimate): phi = N / (V x C), with V the comoving volume between z = 6.5 and 7.5 over
   the valid area and C the completeness at the bin's apparent magnitude, from the injections weighted to a z ~ 7
   size prior. It corrects for missed sources but not for magnitude scatter (Eddington bias).
4. Forward-model fit (the recommended estimate): a Schechter function with M* fixed to the literature value (the
   bright end is not constrained by 6 arcmin^2) is mapped to observed LW magnitudes with the transfer matrix of
   ABC-Kron (completeness and scatter together, from the calibration injections) and fitted to the observed counts
   with a Poisson likelihood. phi* and alpha are free. UV and LW magnitudes are taken equal (f_nu flat, beta = -2).
5. Comparison: Bouwens+21 (z = 6.8) and Bouwens+22 (z = 7) binned LFs and Schechter fits (literature/, copied from
   verified entries of the odyssey LF registry). Spectroscopic LFs are lower (incomplete) and are not shown.

Not included: the completeness and contamination of the photometric-redshift selection (taken as 1 and 0), and the
variation of the distance modulus within 6.5 <= z < 7.5 in the forward model (z = 7 is used). Both matter at the
10-20% level and are part of a full analysis; cosmic variance of one 6 arcmin^2 field is larger.

Usage (from examples/primer_uds, after `abckron run data/cutouts --out primer-uds`):
    python ../completeness/uv_lf_z7.py primer-uds --out uv_lf_z7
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
from astropy.table import Table
from scipy.optimize import minimize
from scipy.spatial import cKDTree
from scipy.stats import chi2

from abckron.completeness import (InjectionSample, SizePrior, catalog_snr, completeness_table)
from abckron.config import load_config
from abckron.io import read_table
from abckron.model import EBModel

HERE = Path(__file__).resolve().parent
COSMO = FlatLambdaCDM(H0=70, Om0=0.3)              # the cosmology of the Bouwens LFs
Z_LO, Z_HI, Z_MID = 6.5, 7.5, 7.0
SNR_CUT = 5.0
R0_KPC, M0, BETA_L = 0.5, -20.0, 0.25              # size prior r_e = R0 (L / L(M0))**BETA_L (illustrative)
M_STAR_FIXED = -21.15                              # Bouwens+21 at z = 6.8
LW = ("f277w", "f356w", "f444w")
M_BINS = np.arange(-22.5, -17.49, 0.5)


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


def select(run: Path, cfg, model) -> tuple[Table, dict]:
    st = json.loads(sorted((run / "runs" / "run-all").glob("v*/state.json"))[-1].read_text())["steps"]
    measured = read_table(st["measure"]["product"])
    totals = read_table(st["apply"]["product"])
    snr = catalog_snr(measured, cfg, model.noise)
    dja = Table.read(HERE / "catalog" / "dja_primer_uds_section_z.fits")
    d, j = cKDTree(np.c_[dja["x_section"], dja["y_section"]]).query(np.c_[totals["x"], totals["y"]])
    match = d < 3.0
    z = np.where(match, np.asarray(dja["z_phot"], float)[j], np.nan)
    z16 = np.where(match, np.asarray(dja["z160"], float)[j], np.nan)
    z84 = np.where(match, np.asarray(dja["z840"], float)[j], np.nan)
    sel = (snr >= SNR_CUT) & np.asarray(totals["selected"], bool) & (z >= Z_LO) & (z < Z_HI) & (z16 > 6.0) & (z84 < 8.0)
    i, k = np.flatnonzero(sel), j[sel]

    def tot_aper(b: str) -> tuple[np.ndarray, np.ndarray]:
        f = np.asarray(dja[f"{b}_flux_aper_1"], float)[k] * np.asarray(dja[f"{b}_tot_corr"], float)[k]
        e = np.asarray(dja[f"{b}_fluxerr_aper_1"], float)[k] * np.asarray(dja[f"{b}_tot_corr"], float)[k]
        return f, e
    num, den = np.zeros(i.size), np.zeros(i.size)
    for b in LW:
        f, e = tot_aper(b)
        w = np.where(e > 0, 1 / e**2, 0.0)
        num += w * f
        den += w
    f150, _ = tot_aper("f150w")
    t_lw = np.asarray(totals["total"], float)[i]
    m_uv = ab(t_lw * f150 / (num / den))
    out = Table({"det_id": np.asarray(totals["det_id"])[i], "z_phot": z[i], "m_lw": ab(t_lw), "m_uv": m_uv,
                 "M_UV": m_uv - dm_k(z[i]), "snr": snr[i]})
    info = {"n_detected_snr5": int(np.sum((snr >= SNR_CUT) & np.asarray(totals["selected"], bool))),
            "n_matched": int(match.sum()), "n_z7": int(sel.sum())}
    return out, info


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run_dir", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    args.out.mkdir(parents=True, exist_ok=True)
    run = args.run_dir
    cfg = load_config(next(run.glob("*.toml")))
    st = json.loads(sorted((run / "runs" / "run-all").glob("v*/state.json"))[-1].read_text())["steps"]
    model = EBModel.load(st["calibrate"]["product"])
    measured = read_table(st["measure"]["product"])
    sample, info = select(run, cfg, model)
    sample.write(args.out / "sample_z7.ecsv", overwrite=True)

    # volume over the valid area of the section
    from astropy.io import fits
    v_mask = fits.getdata(cfg.image_path("valid"))
    area_sr = v_mask.sum() * (cfg.field.pixel_scale_arcsec * u.arcsec).to(u.rad).value ** 2
    volume = float((COSMO.comoving_volume(Z_HI) - COSMO.comoving_volume(Z_LO)).to(u.Mpc**3).value * area_sr / (4 * np.pi))

    # size prior at z = 7 and the injections
    kpc_per_arcsec = COSMO.kpc_proper_per_arcmin(Z_MID).to(u.kpc / u.arcsec).value
    m0 = M0 + dm_k(Z_MID)
    prior = SizePrior(R0_KPC / kpc_per_arcsec * 10 ** (-0.4 * BETA_L * (27.0 - m0)), 0.25, 0.1, BETA_L)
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
    c = c_of_m(mid + dm_k(Z_MID))
    phi = n / (volume * 0.5 * np.maximum(c, 1e-3))
    elo, ehi = poisson_interval(n.astype(float))
    binned = Table({"M_UV": mid, "N": n, "completeness": c, "phi": phi, "phi_err_lo": elo / (volume * 0.5 * c),
                    "phi_err_hi": ehi / (volume * 0.5 * c)})
    binned.write(args.out / "uvlf_binned.ecsv", overwrite=True)

    # 2. forward-model fit in observed LW magnitude
    t_edges = np.round(np.arange(21.0, 31.21, 0.1), 2)
    o_edges = np.round(np.arange(24.0, 30.01, 0.25), 2)
    inj = InjectionSample.from_sets([cal], cfg, model, measured)
    T, _ = inj.transfer_matrix(prior, t_edges, o_edges, "abc_kron", SNR_CUT)
    T = np.nan_to_num(T)
    m_true = 0.5 * (t_edges[:-1] + t_edges[1:])
    counts, _ = np.histogram(sample["m_lw"], bins=o_edges)

    def expected(log_phi: float, alpha: float) -> np.ndarray:
        n_true = volume * schechter_mag(m_true - dm_k(Z_MID), log_phi, M_STAR_FIXED, alpha) * 0.1
        return n_true @ T

    def cash(theta: np.ndarray) -> float:
        mu = np.clip(expected(*theta), 1e-12, None)
        return float(2 * np.sum(mu - counts * np.log(mu)))
    best = minimize(cash, np.array([-3.7, -2.0]), method="Nelder-Mead")
    lp = np.linspace(best.x[0] - 0.6, best.x[0] + 0.6, 61)
    al = np.linspace(best.x[1] - 0.8, best.x[1] + 0.8, 81)
    grid = np.array([[cash(np.array([a, b])) for b in al] for a in lp]) - best.fun
    in1 = grid <= 2.30                                         # 68% region of two parameters
    fit = {"log_phi_star": float(best.x[0]), "alpha": float(best.x[1]), "M_star_fixed": M_STAR_FIXED,
           "log_phi_star_68": [float(lp[in1.any(1)].min()), float(lp[in1.any(1)].max())],
           "alpha_68": [float(al[in1.any(0)].min()), float(al[in1.any(0)].max())]}

    # 3. figure
    lit_b = Table.read(HERE / "literature" / "uvlf_z7_bins.ecsv")
    lit_s = Table.read(HERE / "literature" / "uvlf_z7_schechter.ecsv")
    fig, (a, b) = plt.subplots(1, 2, figsize=(11.5, 4.6), gridspec_kw={"width_ratios": [1.35, 1]})
    mm = np.linspace(-23, -17, 200)
    for k, (ref, mk) in enumerate(zip(sorted(set(lit_b["reference"])), ("s", "D", "^"), strict=False)):
        s = lit_b["reference"] == ref
        a.errorbar(lit_b["M_UV"][s], lit_b["phi"][s], yerr=[lit_b["phi_err_lo"][s], lit_b["phi_err_hi"][s]], fmt=mk,
                   ms=4, color=f"C{k + 2}", mfc="none", lw=0.8, label=f"{ref} (z = {lit_b['z'][s][0]:g})")
    for k, r in enumerate(lit_s):
        a.plot(mm, schechter_mag(mm, r["log_phi_star"], r["M_star"], r["alpha"]), color=f"C{k + 2}", lw=0.8,
               ls=":", label=f"{r['reference']} Schechter")
    rng = np.random.default_rng(1)
    draws = [(p, q) for p, q in zip(rng.uniform(lp[0], lp[-1], 4000), rng.uniform(al[0], al[-1], 4000), strict=True)
             if cash(np.array([p, q])) - best.fun <= 2.30][:200]
    curves = np.array([schechter_mag(mm, p, M_STAR_FIXED, q) for p, q in draws])
    a.fill_between(mm, curves.min(0), curves.max(0), color="#1d2bd8", alpha=0.18, lw=0)
    a.plot(mm, schechter_mag(mm, fit["log_phi_star"], M_STAR_FIXED, fit["alpha"]), color="#1d2bd8", lw=1.8,
           label="this example: forward-model fit (68%)")
    ok = n > 0
    a.errorbar(mid[ok], phi[ok], yerr=[binned["phi_err_lo"][ok], binned["phi_err_hi"][ok]], fmt="o", color="k", ms=5,
               label="this example: N / (V C)")
    a.set_yscale("log")
    a.set_xlim(-23, -17.3)
    a.set_ylim(1e-6, 3e-2)
    a.set_xlabel("M_UV (AB)")
    a.set_ylabel("phi (Mpc^-3 mag^-1)")
    a.legend(fontsize=7, frameon=False, loc="lower right")
    a.set_title(f"z = 6.5-7.5, {info['n_z7']} galaxies in {area_sr * (180 / np.pi * 60) ** 2:.1f} arcmin^2", fontsize=9)
    mo = 0.5 * (o_edges[:-1] + o_edges[1:])
    b.step(mo, counts, where="mid", color="k", lw=1.4, label="observed (ABC-Kron, LW)")
    b.step(mo, expected(fit["log_phi_star"], fit["alpha"]), where="mid", color="#1d2bd8", lw=1.4,
           label="forward model, best fit")
    b.plot(m_true, volume * schechter_mag(m_true - dm_k(Z_MID), fit["log_phi_star"], M_STAR_FIXED, fit["alpha"]) * 0.25,
           color="0.5", lw=1.0, ls="--", label="intrinsic (same fit)")
    b.set_xlim(24, 30)
    b.set_ylim(0, max(counts.max(), 1) * 1.8)
    b.set_xlabel("LW magnitude (AB): observed, or true for the intrinsic curve")
    b.set_ylabel("galaxies per 0.25 mag")
    b.legend(fontsize=7.5, frameon=False, loc="upper left")
    fig.tight_layout()
    fig.savefig(args.out / "uvlf_z7.png", dpi=130)
    plt.close(fig)
    result = {"selection": info, "volume_Mpc3": volume, "size_prior": {"re27_arcsec": prior.re27_arcsec,
              "R0_kpc": R0_KPC, "M0": M0, "beta": BETA_L}, "fit": fit}
    (args.out / "uvlf_z7.json").write_text(json.dumps(result, indent=1))
    logging.info("z ~ 7 UV LF: %s", json.dumps(result))


if __name__ == "__main__":
    main()
