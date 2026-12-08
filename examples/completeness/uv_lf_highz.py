"""Completeness, magnitude transfer and a forward-modeled observed magnitude distribution for a z > 8 UV luminosity
function, from the injections of an `abckron run` (here: the PRIMER-UDS example).

Concept. The injections are artificial galaxies placed in the real images and measured exactly like the catalog.
Their sizes and magnitudes were drawn from a broad proposal (the field's galaxies), so each injection carries an
importance weight that turns the proposal into the population of interest: here, galaxies at redshift Z with a
size-luminosity relation r_e = R0 (L / L(M0))**BETA and a Schechter luminosity function. With those weights:

- completeness C(m): the weighted fraction of injections of true magnitude m that are detected with S/N >= SNR_CUT
  (blending with neighbors included);
- transfer P(m_obs | m_true): how the measured magnitudes scatter around the true ones (noise, neighbor light);
- observed fraction: the magnitude distribution the LF would produce in the catalog, phi convolved with C and P.

C and P per true magnitude do not depend on the LF; only quantities binned in observed magnitude do. A fit of the LF
compares the observed counts with the forward model (examples/completeness/README.md, "Using the outputs").

Edit the parameters below: they are illustrative, not a recommendation. The size-luminosity relation and the LF are
given in physical units at redshift Z and converted to apparent magnitudes and arcsec with astropy's Planck18.

Usage (from examples/primer_uds, after `abckron run data/cutouts --out primer-uds`):
    python ../completeness/uv_lf_highz.py primer-uds --out uv_lf_z10
"""
from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import astropy.units as u
import numpy as np
from astropy.cosmology import Planck18

from abckron.auto import point_source_depth
from abckron.completeness import (InjectionSample, MagnitudeLF, SizePrior, completeness_table, figure, summary,
                                  transfer_from_scored)
from abckron.config import load_config
from abckron.io import read_table
from abckron.model import EBModel

# ---- parameters (illustrative values; replace with the relation and LF you adopt) ----
Z = 10.0                 # redshift
R0_KPC = 0.3             # r_e at M_UV = M0 (kpc)
M0 = -20.0               # reference absolute UV magnitude
BETA = 0.25              # r_e ~ L**BETA
SIGMA_DEX = 0.25         # log-normal width of r_e at fixed L
POINT_FRAC = 0.1         # fraction of unresolved sources
M_STAR, ALPHA = -21.0, -2.0    # Schechter LF in absolute UV magnitude
SNR_CUT = 5.0            # sample selection: S/N in the catalog color aperture


def apparent(m_abs: float, z: float) -> float:
    """Apparent AB magnitude of a flat-f_nu source of absolute UV magnitude m_abs at redshift z."""
    return float(m_abs + Planck18.distmod(z).value - 2.5 * np.log10(1 + z))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run_dir", type=Path, help="output directory of abckron run (config, runs/)")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    run = args.run_dir
    cfg = load_config(next(run.glob("*.toml")))
    state = json.loads(sorted((run / "runs" / "run-all").glob("v*/state.json"))[-1].read_text())["steps"]
    model = EBModel.load(state["calibrate"]["product"])
    measured = read_table(state["measure"]["product"])
    # the validation injections: the model was calibrated on the other set, so ABC-Kron's transfer is out of sample
    sets = [read_table(state["inject_R_val"]["product"])]
    for t in sets:
        t.convert_bytestring_to_unicode()

    # physical size relation -> angular size at 27 mag (the reference magnitude of SizePrior):
    # r_e(m) = R0 / (kpc per arcsec) x (L / L0)**BETA, with L / L0 = 10**(-0.4 (m - m0)) and m0 the apparent M0
    kpc_per_arcsec = Planck18.kpc_proper_per_arcmin(Z).to(u.kpc / u.arcsec).value
    m0 = apparent(M0, Z)
    re27 = R0_KPC / kpc_per_arcsec * 10 ** (-0.4 * BETA * (27.0 - m0))
    prior = SizePrior(re27, SIGMA_DEX, POINT_FRAC, BETA)
    # the LF in apparent magnitude: only the characteristic magnitude shifts (phi* drops out of the weights)
    lf = MagnitudeLF("schechter", apparent(M_STAR, Z), ALPHA)
    logging.info("z = %g: %.2f kpc per arcsec; M_UV = %g -> %.2f AB; median r_e at 27 mag %.3f arcsec; m* = %.2f AB",
                 Z, kpc_per_arcsec, M0, m0, re27, lf.m_star)

    args.out.mkdir(parents=True, exist_ok=True)
    # completeness per true magnitude and depth range: weights of the size prior only
    comp = completeness_table(sets, cfg, model.noise, prior, SNR_CUT)
    # observed magnitudes of SExtractor Kron and ABC-Kron for every injection, built once; reweighted per call
    sample = InjectionSample.from_sets(sets, cfg, model, measured)
    from abckron.report import scored_sets
    ss, tots = scored_sets(cfg, model, sets, measured)
    # transfer: percentiles of m_obs - m_true per true bin (LF-independent) and of m_true - m_obs per observed bin,
    # which depends on the LF (Eddington bias), hence lf=
    trans = transfer_from_scored(ss, tots, cfg, prior, SNR_CUT, lf=lf)
    # forward model: fraction of the LF's sources (over the injected magnitude range) detected in each observed bin;
    # N_obs = fraction x N_true, with N_true = area x volume x integral of phi
    forward = sample.observed_fraction(prior, lf, SNR_CUT)
    comp.write(args.out / "completeness.ecsv", overwrite=True)
    trans.write(args.out / "transfer.ecsv", overwrite=True)
    forward.write(args.out / "observed_fraction.ecsv", overwrite=True)
    figure(comp, trans, args.out / "completeness.png", f"z = {Z:g}: median r_e {re27:.3f}\" at 27 mag, r_e ~ L^{BETA:g}",
           point_source_depth(cfg, model.noise))
    (args.out / "summary.json").write_text(json.dumps({"z": Z, "re27_arcsec": re27, "m_star_app": lf.m_star,
                                                       "completeness": summary(comp)}, indent=1))
    logging.info("written to %s", args.out)


if __name__ == "__main__":
    main()
