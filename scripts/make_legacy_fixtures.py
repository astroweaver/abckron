"""Generate test fixtures with the v03b study code (MINERVA study, the study code), run once.

Writes tests/data/legacy_fixtures.npz with, on the golden subset (tests/data/golden_v21_subset.fits):
  * prior_*: the study's `eb.fit_prior` on the real rows of the subset with v2.1 inputs, full v2.1 grid
    (the package fit must reproduce it; package plan Section 10, "Prior fit").
  * v3_*: EB inputs of the v3 specification (REVIEW 8.2) composed from the study functions
    (`eb.eb_inputs`, `v2_method.halo_flag`) plus the review's cap-fixed isodep area
    (`review_v05/verifyR5_extra.capfix_inputs`): depth floored at 0.3 before every use, no Kron floor,
    switch on d_seg < 8 px below u/su 20, halo guard with u from the uncapped use_aper, area
    lg(min(A_iso, A_D070 if flagged)) + beta lg depth_eff, re-capped at A_D070 for flagged rows.
  * growth_*: the study's growth curve, to compare with `abckron.psf.GrowthCurve.from_psf`.

Usage (one thread):
    python scripts/make_legacy_fixtures.py --code <v03b>/code --out tests/data/legacy_fixtures.npz
"""
from __future__ import annotations

import argparse
import logging
import sys
import time
from pathlib import Path

import numpy as np
from astropy.table import Table

log = logging.getLogger("make_legacy_fixtures")
ROOT = Path(__file__).resolve().parents[1]
BETA = 0.528143289615492      # review runs/v05/review/robust/prior_depth.json beta_isodep
DEPTH_FLOOR = 0.3


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--code", type=Path, required=True, help="v03b code directory (read-only)")
    ap.add_argument("--runs", type=Path, required=True, help="v03b runs directory (read-only)")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    if args.out.exists():
        raise FileExistsError(f"{args.out} exists; refusing to overwrite")
    sys.path.insert(0, str(args.code))
    from common import APER_R_PIX, NoiseModel, growth_curves
    from eb import EBPrior, ErrorKernel, eb_inputs, fit_prior
    from v2_method import halo_flag, load_config, v21_inputs

    gc = growth_curves()
    nm = NoiseModel.from_json(args.runs / "v01" / "noise" / "noise_model.json")
    cfg = load_config(args.runs / "v04" / "config_v21.json")
    kernel = ErrorKernel.load(args.runs / "v03" / cfg["kernel"])
    prior21 = EBPrior.load(args.runs / "v04" / cfg["prior_v21"])
    g = Table.read(ROOT / "tests" / "data" / "golden_v21_subset.fits")
    cols = [c for c in g.colnames if c not in ("source", "row") and not c.startswith("exp_")]
    rows = {c: np.asarray(g[c], float) for c in cols}
    out: dict[str, np.ndarray] = {"growth_r_pix": gc.r_pix, "growth_ee": gc.cog_centered,
                                  "growth_norm": np.array(gc.norm)}

    # legacy prior fit on the real rows of the subset (v2.1 inputs, v2.1 grid and settings)
    real = np.asarray(g["source"]).astype(str) == "real"
    d21, _ = v21_inputs({c: v[real] for c, v in rows.items()}, gc, nm, cfg)
    t0 = time.time()
    pr = fit_prior(d21, prior21.mag_centers, prior21.area_centers, kernel=kernel)
    log.info("legacy fit_prior on %d real rows: %.1f s", int(real.sum()), time.time() - t0)
    out.update(prior_rows=np.flatnonzero(real), prior_g=pr.g, prior_n_eff=pr.n_eff,
               prior_mag_centers=pr.mag_centers, prior_area_centers=pr.area_centers)

    # v3 inputs composed from the study functions
    r3 = dict(rows)
    r3["depth"] = np.maximum(rows["depth"], DEPTH_FLOOR)
    u_use = eb_inputs(rows, gc, nm, nofill=True).u
    flag = halo_flag(rows, u_use, cfg)
    cap_area = np.pi * APER_R_PIX[cfg["halo_cap_idx"]] ** 2
    r3["tnpix"] = np.where(flag, np.minimum(rows["tnpix"], cap_area), rows["tnpix"])
    sw_mask = np.nan_to_num(rows["d_seg"], nan=40.0) < cfg["d_seg_px"]
    d3 = eb_inputs(r3, gc, nm, nofill=True, switch_crowded=True, zeta_crit=cfg["zeta_k_crit"],
                   switch_max_snr=cfg["switch_max_snr"], kron_floor_pix=None, switch_mask=sw_mask,
                   max_aper_idx=cfg["max_aper_idx"])
    d3.v, d3.sv, d3.rho = np.where(flag, d3.u, d3.v), np.where(flag, 1e6 * d3.su, d3.sv), np.where(flag, 0.0, d3.rho)
    lg = d3.lg_area + BETA * np.log10(np.clip(rows["depth"], DEPTH_FLOOR, None))
    d3.lg_area = np.where(flag, np.minimum(lg, float(np.log10(cap_area))), lg)
    for k in ("u", "su", "v", "sv", "rho", "f_aper", "aper_idx", "mag", "env", "lg_area", "r_kron", "zeta"):
        out[f"v3_{k}"] = np.asarray(getattr(d3, k))
    out["v3_flag_halo"] = flag
    out["v3_beta"] = np.array(BETA)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out, **out)
    log.info("wrote %s (%.0f kB)", args.out, args.out.stat().st_size / 1e3)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    main()
