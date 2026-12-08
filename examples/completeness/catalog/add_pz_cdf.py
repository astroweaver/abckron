"""Add DJA's redshift probability distribution to the section catalog, as a cumulative distribution on a coarse grid.

DJA's z_phot and its percentiles (z160, z500, z840) follow from p(z) = exp(-chi2(z) / 2), with chi2 the template fit
stored in the EAZY HDF5 file (fit/chi2_fit, on eazy's log grid z = 0.01-18, dz / (1 + z) = 0.01); the magnitude prior
of the parameter file is not in them. This script recomputes that p(z) for the sources of the section catalog and
stores its cumulative distribution at z = 0, 0.5, ..., 15 (column pz_cdf; header keywords CDF_Z0, CDF_DZ, CDF_NZ).

Usage (needs h5py and eazy-py; the HDF5 file is in primer-uds-south-grizli-v7.2-fix.photoz.tar.gz):
    python add_pz_cdf.py primer-uds-south-grizli-v7.2-fix.eazypy.h5
"""
from __future__ import annotations

import argparse
import logging
from pathlib import Path

import h5py
import numpy as np
from astropy.table import Table
from eazy import utils

HERE = Path(__file__).resolve().parent
CATALOG = HERE / "dja_primer_uds_section_z.fits"
Z0, DZ, NZ = 0.0, 0.5, 31


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("h5", type=Path)
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    sec = Table.read(CATALOG)
    with h5py.File(args.h5, "r") as f:
        pos = {int(v): k for k, v in enumerate(f["cat/id"][:])}
        rows = np.array([pos[int(v)] for v in sec["id"]])
        order = np.argsort(rows)
        chi2 = np.empty((len(rows), f["fit/chi2_fit"].shape[1]))
        chi2[order] = f["fit/chi2_fit"][np.sort(rows)]
    zgrid = utils.log_zgrid((0.01, 18), 0.01)
    has = np.any(chi2 != 0, 1)
    p = np.exp(-0.5 * (chi2 - chi2.min(1, keepdims=True))) * np.gradient(zgrid)
    p[~has] = 0.0
    p /= np.maximum(p.sum(1, keepdims=True), 1e-300)
    cdf = np.cumsum(p, 1)
    z_out = Z0 + DZ * np.arange(NZ)
    sec["pz_cdf"] = np.array([np.interp(z_out, zgrid, c, left=0.0) for c in cdf], np.float32)
    sec.meta.update({"CDF_Z0": Z0, "CDF_DZ": DZ, "CDF_NZ": NZ})
    z500 = np.array([np.interp(0.5, c, zgrid) for c in cdf])
    ok = has & (np.asarray(sec["z500"]) > 0)
    d = np.abs(z500 - np.asarray(sec["z500"]))[ok] / (1 + np.asarray(sec["z500"])[ok])
    logging.info("%d sources with p(z); median of p(z) vs DJA z500: %.1f%% differ by more than 0.02 (1 + z)",
                 has.sum(), 100 * np.mean(d > 0.02))
    sec.write(CATALOG, overwrite=True)


if __name__ == "__main__":
    main()
