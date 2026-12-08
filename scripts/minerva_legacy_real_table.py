"""Write the MINERVA real-catalog input table of the v03b study (v2.1 input columns plus ids).

Reproduces the joins of the study's `halo_select_v04.real_rows` (MINERVA study v03b, the study code) without importing it: the measured real detections (runs/v01/real/real_measured.fits),
the nearest-neighbor distance among all detections, zeta_px (runs/v02/real/zeta_real.fits, same row
order), the contamination features (runs/v02/features/features_real.fits) and the halo features
(runs/v03/halo/halo_real.fits), then the selection: matched to the release catalog, use_phot == 1,
finite depth. The output (20,703 rows, about 3 MB) is the catalog the v2.1 prior was fitted on.

Usage:
    python scripts/minerva_legacy_real_table.py --runs <v03b>/runs --out <dir>/real_inputs_v21.fits
"""
from __future__ import annotations

import argparse
import logging
from pathlib import Path

import numpy as np
from astropy.table import Table, join
from scipy.spatial import cKDTree

from abckron.config import load_config
from abckron.inputs import required_columns
from abckron.io import write_table

log = logging.getLogger("minerva_legacy_real_table")
CONFIG = Path(__file__).resolve().parents[1] / "configs" / "minerva_uds_lw_v21.toml"


def real_table(runs: Path) -> Table:
    """Real rows with every column the v2.1 configuration reads, plus det_id, cat_id, x, y."""
    t = Table.read(runs / "v01" / "real" / "real_measured.fits")
    xy = np.c_[t["x"], t["y"]]
    dd, _ = cKDTree(xy).query(xy, k=2)
    t["nn_dist_pix"] = dd[:, 1]
    z = Table.read(runs / "v02" / "real" / "zeta_real.fits")
    if not np.array_equal(np.asarray(z["det_id"]), np.asarray(t["det_id"])):
        raise ValueError("zeta_real.fits is not in the row order of real_measured.fits")
    t["zeta_px"] = z["zeta_px"]
    t = join(t, Table.read(runs / "v02" / "features" / "features_real.fits"), keys="det_id")
    t = join(t, Table.read(runs / "v03" / "halo" / "halo_real.fits"), keys="det_id")
    t = t[np.isfinite(t["cat_id"]) & (t["cat_use_phot"] == 1) & np.isfinite(t["depth"])]
    cols = ["det_id", "cat_id", "x", "y"] + required_columns(load_config(CONFIG))
    return t[cols]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--runs", type=Path, required=True, help="v03b runs directory")
    ap.add_argument("--out", type=Path, required=True, help="output FITS (never overwritten)")
    args = ap.parse_args()
    t = real_table(args.runs)
    write_table(t, args.out)
    log.info("wrote %d real rows with %d columns to %s", len(t), len(t.colnames), args.out)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    main()
