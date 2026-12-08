"""The photometric-redshift selection function of the z ~ 6, 7 and 8 UV LFs, and the summed-P(z) short cut.

uv_lf_photoz.py corrects the counts for detection only: S/N >= 5 detection completeness of the injections and the
fraction of detections the DJA catalog has with a redshift. It counts galaxies by P(z in bin) from DJA's p(z) (the
summed-P(z) short cut). This script measures the photometric-redshift selection that this leaves out, with the same
detections, the same catalog fraction and the same injections:

  Set A (completeness): each injected source of the R validation set gets a true redshift, uniform in 4.5-9.5, and the
      SED of a real z > 4 galaxy (the best-fit template combination of DJA's eazy-py fit of PRIMER-UDS sources with
      4 <= z_ml < 9.5 and LW S/N >= 10), scaled so that its mean F277W/F356W/F444W flux equals the injected total.
  Set B (interlopers): the same injected sources, each with the SED and redshift (z_ml) of a real DJA source 1.5 mag
      brighter (z_ml more secure), dimmed to the injected total. Its sources with true z < 4.5 give the rate at which
      a lower-redshift galaxy of a given LW magnitude enters each redshift bin.

Both sets get the catalog errors of the nearest real DJA source in every band and Gaussian noise. One eazy-py run with
DJA's templates and zeropoints, without the magnitude prior (as DJA's z_phot), fits every detected injection. Detection
(S/N >= 5) depends on the LW total and the position only, so both sets use the injections' own detections.

Per redshift bin:
  S(M_UV, z)   fraction of set A at true (M_UV, z) that is detected, in the DJA catalog and selected: z_phot in the
               bin, or P(z in bin) for the summed-P(z) count;
  V_eff(M_UV)  sum over true-z cells of S x the comoving volume of the cell over the valid area;
  I(m_LW)      expected interlopers: the set-B rate times the real detections at m_LW with DJA z_phot < 4.5; the same
               for the summed P(z) (mean P(z in bin) of the set-B lower-redshift sources);
  phi          (N - I) / (V_eff dM), with N the real count (z_phot in the bin, or summed P(z)).

Run (eazy-py and h5py needed; about 5 min):
    python uv_lf_selection.py ../primer_uds/primer-uds \\
        --dja-h5 .../primer-uds-south-grizli-v7.2-fix.eazypy.h5 --out ../primer_uds/uv_lf_selection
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
from astropy.io import fits
from astropy.table import Table
from astropy.wcs import WCS
from uv_lf_photoz import (
    ANCHOR,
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
)

from abckron import selection as sel
from abckron.completeness import SizePrior, catalog_snr, prior_weights
from abckron.config import load_config
from abckron.io import read_table
from abckron.model import EBModel

log = logging.getLogger("uv_lf_selection")
Z_TRUE = (4.5, 9.5)
Z_CELLS = np.round(np.arange(Z_TRUE[0], Z_TRUE[1] + 1e-9, 0.1), 2)
M_EDGES = np.arange(-22.5, -17.49, 0.5)
M_LW_EDGES = np.arange(24.0, 30.01, 0.5)
CATALOG_EDGES = np.round(np.arange(24.0, 30.01, 0.25), 2)
B_BRIGHTER = 1.5                # set B: SEDs and redshifts of real sources this much brighter than the injected total
METHODS = {"z_phot in bin, full selection": ("k", "o", "k"),          # color, marker, face color
           "summed P(z), full selection": ("#2a9d8f", "D", "#2a9d8f"),
           "summed P(z), detection only (short cut)": ("#d1495b", "s", "none")}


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
    ap.add_argument("--b-brighter", type=float, default=B_BRIGHTER,
                    help="set B: SEDs of real sources this many mag brighter than the injected total")
    args = ap.parse_args()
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

    # the two sets of SEDs; one eazy-py run on the detected injections of both
    setup = sel.EazySetup.read(args.dja_h5)
    names = [c.split("_")[0] for c in setup.flux_columns]
    lw = [names.index(b) for b in LW]
    pz = setup.photoz(sel.write_catalog(args.out / "grid.fits", setup, setup.fnu[:2], setup.efnu[:2]))
    z_a = rng.uniform(*Z_TRUE, size=len(inj))
    pick_a = rng.choice(sel.sed_library(setup, (4.0, 9.5), args.library_snr, lw), size=len(inj))
    pick_b = sel.pick_by_magnitude(setup, m_inj - args.b_brighter, lw, rng)
    z_b = setup.zml[pick_b]
    noisy_a, err_a, true_a = sel.simulate_photometry(pz, setup, pick_a, z_a, total_ujy, ra, dec, lw, rng)
    noisy_b, err_b, _ = sel.simulate_photometry(pz, setup, pick_b, z_b, total_ujy, ra, dec, lw, rng)
    k_uv = uv_band(setup.pivot, names, z_a)
    with np.errstate(divide="ignore", invalid="ignore"):
        M_a = 23.9 - 2.5 * np.log10(true_a[np.arange(len(inj)), k_uv] * setup.zp[k_uv]) - dm_k(z_a)
    d = np.flatnonzero(detected)
    cat = sel.write_catalog(args.out / "injections_photometry.fits", setup, np.r_[noisy_a[d], noisy_b[d]],
                            np.r_[err_a[d], err_b[d]])
    log.info("eazy-py on %d rows (sets A and B)", 2 * d.size)
    zml, zgrid, p = sel.fit_photoz(setup, cat, n_proc=args.n_proc)
    zml_a, zml_b = np.full(len(inj), np.nan), np.full(len(inj), np.nan)
    zml_a[d], zml_b[d] = zml[:d.size], zml[d.size:]
    np.savez_compressed(args.out / "injection_photoz.npz", det_index=d, z_a=z_a[d], zml_a=zml_a[d], z_b=z_b[d],
                        zml_b=zml_b[d], M_a=M_a[d], m_lw=m_inj[d], pick_a=pick_a[d], pick_b=pick_b[d])

    results = []
    for zbin, zc in REDSHIFT.items():
        z_lo, z_hi, band = zc["z_lo"], zc["z_hi"], zc["uv_band"]
        z_mid = 0.5 * (z_lo + z_hi)
        wp = prior_weights(inj, cfg, size_prior(z_mid))
        w = np.where(np.isfinite(wp), wp, 0.0)

        def in_bin(z: np.ndarray, z_lo: float = z_lo, z_hi: float = z_hi) -> np.ndarray:
            return ((z >= z_lo) & (z < z_hi)).astype(float)

        # set A: V_eff of detection only (true z in the bin) and of the z_phot and P(z) selections
        peak_a, pbin_a, pbin_b = np.zeros(len(inj)), np.zeros(len(inj)), np.zeros(len(inj))
        peak_a[d] = in_bin(zml_a[d])
        pbin_a[d] = sel.p_in_bin(p[:d.size], zgrid, z_lo, z_hi)
        pbin_b[d] = sel.p_in_bin(p[d.size:], zgrid, z_lo, z_hi)
        norm, _ = sel.selection_function(M_a, z_a, w, M_EDGES, Z_CELLS)
        veff = {}
        for name, s in {"detection": f_inj * in_bin(z_a), "peak": f_inj * peak_a, "pz": f_inj * pbin_a}.items():
            S, _ = sel.selection_function(M_a, z_a, w * s, M_EDGES, Z_CELLS)
            veff[name] = sel.effective_volume(np.nan_to_num(ratio(S, norm)), Z_CELLS, area, COSMO)

        # set B: rate at which a detected lower-redshift (true z < 4.5) source enters the bin, per LW magnitude;
        # times the real lower-redshift detections (DJA z_phot < 4.5) it gives the expected interlopers
        low_b = detected & (z_b < Z_TRUE[0])
        peak_b = np.where(np.isfinite(zml_b), in_bin(np.nan_to_num(zml_b)), 0.0)
        n_low_b = binned(m_inj, low_b.astype(float), M_LW_EDGES)
        rate = {"peak": np.nan_to_num(ratio(binned(m_inj, low_b * peak_b, M_LW_EDGES), n_low_b)),
                "pz": np.nan_to_num(ratio(binned(m_inj, low_b * pbin_b, M_LW_EDGES), n_low_b))}
        z_phot = np.asarray(det["z_phot"], float)
        low_real = np.asarray(det["matched"], bool) & (z_phot < Z_TRUE[0])
        n_low_real = binned(m_real, low_real.astype(float), M_LW_EDGES)

        # the real galaxies: counts per LW magnitude and per M_UV, minus the expected interlopers
        M_real = np.asarray(det[f"m_uv_{band}"], float) - dm_k(z_mid)
        weight = {"peak": sample_weights(det, z_lo, z_hi, "peak"), "pz": sample_weights(det, z_lo, z_hi, "pz")}
        m_mid = 0.5 * (M_LW_EDGES[1:] + M_LW_EDGES[:-1])
        clean, budget = {}, {}
        for k in ("peak", "pz"):
            n_m = binned(m_real, weight[k], M_LW_EDGES)
            interlopers = rate[k] * n_low_real
            frac = np.clip(np.nan_to_num(ratio(interlopers, n_m)), 0.0, 1.0)
            clean[k] = weight[k] * (1 - np.interp(m_real, m_mid, frac))
            budget[k] = {"n_real": n_m.tolist(), "interlopers": interlopers.tolist(), "rate": rate[k].tolist(),
                         "n_total": float(n_m.sum()), "interlopers_total": float(np.sum(np.minimum(interlopers, n_m)))}
        counts = {"z_phot in bin, full selection": binned(M_real, clean["peak"], M_EDGES),
                  "summed P(z), full selection": binned(M_real, clean["pz"], M_EDGES),
                  "summed P(z), detection only (short cut)": binned(M_real, weight["pz"], M_EDGES)}
        dM = np.diff(M_EDGES)
        volume = {"z_phot in bin, full selection": veff["peak"], "summed P(z), full selection": veff["pz"],
                  "summed P(z), detection only (short cut)": veff["detection"]}
        phi = {k: ratio(counts[k], volume[k] * dM) for k in counts}
        lit = Table.read(HERE / "literature" / f"uvlf_z{zbin}_fits.ecsv")
        Mc = 0.5 * (M_EDGES[1:] + M_EDGES[:-1])
        phi_ref = literature_phi(lit[lit["reference"] == ANCHOR][0], Mc)
        faint = Mc > -20.5
        dex = {k: float(np.mean(np.log10(v[faint & (v > 0)] / phi_ref[faint & (v > 0)]))) for k, v in phi.items()}
        r = {"z_bin": [z_lo, z_hi], "M_UV": Mc.tolist(), "counts": {k: v.tolist() for k, v in counts.items()},
             "veff_Mpc3": {k: v.tolist() for k, v in veff.items()},
             "completeness_peak": ratio(veff["peak"], veff["detection"]).tolist(),
             "completeness_pz": ratio(veff["pz"], veff["detection"]).tolist(),
             "m_lw": m_mid.tolist(), "n_low_real": n_low_real.tolist(), "n_low_set_b": n_low_b.tolist(),
             "budget": budget, "phi": {k: v.tolist() for k, v in phi.items()}, "phi_bouwens21": phi_ref.tolist(),
             "faint_end_dex_vs_bouwens21": dex}
        results.append(r)
        log.info("z %.1f-%.1f  z_phot in bin: %d real, %.1f expected interlopers; summed P: %.1f real, %.1f expected "
                 "from z < 4.5;  faint-end log(phi / Bouwens+21) [dex]: %s", z_lo, z_hi, budget["peak"]["n_total"],
                 budget["peak"]["interlopers_total"], budget["pz"]["n_total"], budget["pz"]["interlopers_total"],
                 ", ".join(f"{k} {v:+.2f}" for k, v in dex.items()))
    (args.out / "uv_lf_selection.json").write_text(json.dumps(
        {"area_arcmin2": float(area), "n_injections": len(inj), "n_detected": int(detected.sum()),
         "bins": results}, indent=1))
    plot(results, args.out / "uvlf_selection.png")


def plot(results: list[dict], path: Path) -> None:
    """Rows: photo-z completeness (set A), the interloper budget (set B x real low-z detections), the LF."""
    n = len(results)
    fig, axes = plt.subplots(3, n, figsize=(4.6 * n, 11.5), squeeze=False)
    for c, r in enumerate(results):
        z_lo, z_hi = r["z_bin"]
        a, b, e = axes[0, c], axes[1, c], axes[2, c]
        M = np.asarray(r["M_UV"])
        a.plot(M, r["completeness_peak"], "o-", c="k", label="z_phot in bin")
        a.plot(M, r["completeness_pz"], "D--", c="#2a9d8f", label="P(z in bin)")
        a.axhline(1, c="0.6", lw=0.8)
        a.set_ylim(0, 1.4)
        a.set_xlim(-22.6, -17.4)
        a.set_xlabel("true M_UV (AB)")
        if c == 0:
            a.set_ylabel("V_eff(selection) / V_eff(detection)")
        a.set_title(f"z = {z_lo:g}-{z_hi:g}: photo-z completeness of detected z > 4.5 injections", fontsize=8.5)
        a.legend(fontsize=7.5, loc="lower left")

        m = np.asarray(r["m_lw"])
        for k, col, mk, lab in (("peak", "k", "o", "z_phot in bin"), ("pz", "#d1495b", "s", "summed P(z)")):
            bud = r["budget"][k]
            b.step(m, bud["n_real"], where="mid", c=col, label=f"{lab}: real ({bud['n_total']:.0f})")
            b.plot(m, bud["interlopers"], mk + "--", c=col, mfc="none", ms=4,
                   label=f"{lab}: expected from z < 4.5 ({bud['interlopers_total']:.0f})")
        b.set_yscale("log")
        b.set_ylim(0.1, 300)
        b.set_xlim(24, 30)
        b.set_xlabel("LW magnitude (AB)")
        if c == 0:
            b.set_ylabel("galaxies per 0.5 mag")
        b.set_title("real counts and lower-redshift interlopers", fontsize=8.5)
        b.legend(fontsize=7, loc="upper left")

        e.plot(M, r["phi_bouwens21"], c="0.4", lw=1, ls=":", label="Bouwens+21 Schechter")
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
        e.legend(fontsize=7, loc="lower right")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
    log.info("wrote %s", path)


if __name__ == "__main__":
    main()
