"""Cut the DJA PRIMER-UDS v7.2 photometry and EAZY redshifts to the abckron example section.

Reads the DJA photometric catalog (`...-fix_phot_apcorr.fits`) and its EAZY output (`...-fix.eazypy.zout.fits`, in
`...-fix.photoz.tar.gz`), keeps the sources inside the section image, and writes `dja_primer_uds_section_z.fits` with
the columns listed in README.md. The cumulative p(z) column is added afterwards by add_pz_cdf.py.

Usage (files from https://s3.amazonaws.com/grizli-v2/JwstMosaics/v7/):
    python make_section_catalog.py primer-uds-south-grizli-v7.2-fix_phot_apcorr.fits \\
        primer-uds-south-grizli-v7.2-fix.eazypy.zout.fits \\
        ../../primer_uds/data/cutouts/primer-uds-grizli-v7.0-f444w_sci.fits
"""
from __future__ import annotations

import argparse
import logging
from pathlib import Path

import numpy as np
from astropy.io import fits
from astropy.table import Table, join
from astropy.wcs import WCS

HERE = Path(__file__).resolve().parent
OUT = HERE / "dja_primer_uds_section_z.fits"
LW = ("f277w", "f356w", "f444w")
ZOUT_COLUMNS = ("id", "z_phot", "z_ml", "z_phot_chi2", "z025", "z160", "z500", "z840", "z975", "nusefilt", "z_spec")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("phot", type=Path, help="DJA ..._phot_apcorr.fits")
    ap.add_argument("zout", type=Path, help="DJA ...eazypy.zout.fits")
    ap.add_argument("section", type=Path, help="a section image of the example (WCS, CUTX0, CUTY0)")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    hdr = fits.getheader(args.section)
    nx, ny = hdr["NAXIS1"], hdr["NAXIS2"]
    phot = Table.read(args.phot)
    x, y = WCS(hdr).all_world2pix(phot["ra"], phot["dec"], 0)
    inside = (x >= 0) & (x < nx) & (y >= 0) & (y < ny)
    bands = sorted({c[: -len("_flux_aper_1")] for c in phot.colnames if c.endswith("_flux_aper_1")})
    keep = ["id", "ra", "dec", "flux_radius", "kron_radius", "flag", "z_spec"]
    keep += [f"{b}_{k}" for b in bands for k in ("flux_aper_1", "fluxerr_aper_1")]
    keep += ["apcorr_1"] + [f"{b}_{k}" for b in LW for k in ("tot_1", "etot_1")]
    cut = phot[inside][keep]
    cut.add_column(x[inside], name="x_section", index=3)
    cut.add_column(y[inside], name="y_section", index=4)
    zout = Table.read(args.zout)
    out = join(cut, zout[list(ZOUT_COLUMNS)], keys="id", join_type="left")      # z_spec -> z_spec_1 (phot), z_spec_2
    out.remove_column("z_spec_2")
    order = ["id", "ra", "dec", "x_section", "y_section", "flux_radius", "kron_radius", "flag"]
    order += [f"{b}_{k}" for b in bands for k in ("flux_aper_1", "fluxerr_aper_1")]
    order += [c for c in ZOUT_COLUMNS[1:-1]] + ["z_spec_1", "apcorr_1"] + [f"{b}_{k}" for b in LW for k in ("tot_1", "etot_1")]
    out = out[order]
    out.meta.update({
        "SOURCE": f"DJA {args.phot.name} and {args.zout.name} (grizli-v2/JwstMosaics/v7)",
        "APER_1": "flux_aper_1: circular aperture of 12.5 px diameter (0.5 arcsec) on the 0.04 arcsec grid",
        "SECTION": f"abckron examples/primer_uds section: {nx} x {ny} px, origin ({hdr['CUTX0']}, {hdr['CUTY0']}) of "
                   "primer-uds-grizli-v7.0",
        "APCORR": "apcorr_1: Kron-based correction from the 0.5 arcsec aperture to total (DJA); <band>_tot_1 = "
                  "flux_aper_1 x apcorr_1"})
    out.write(OUT, overwrite=True)
    logging.info("%d of %d sources inside the %d x %d section: %s", len(out), len(phot), nx, ny, OUT)


if __name__ == "__main__":
    main()
