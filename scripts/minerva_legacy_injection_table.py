"""Write the six MINERVA development injection sets of the v03b study as abckron injection tables.

The study (MINERVA study v03b, the study code) kept each set in five files made by four
passes; `abckron inject` writes one table. This script joins, for set G or R of confirm (G'/R', seeds
3101/3102), confirm2 (G''/R'', 5101/5102) and confirm3 (G'''/R''', 6101/6102):

- design and results (`inject.py`; measured x, y renamed meas_x, meas_y),
- model fluxes and zeta_K (`remeasure_model.py`), contamination features (`contam_features.py`),
- halo features with pre_dist and pre_flux (`halo_features_v03.py`),
- the review's true-position and measured-centroid fluxes in all six apertures (`review_v05/verify_r1_measure.py`,
  rows of the scored dev rows only): fm_meas, fm_true, fn_true become model_f_dXXX, model_true_f_dXXX and
  noisy_true_f_dXXX.

All 12,000 trials of a set are kept (columns that a pass did not compute are NaN, -1 or False); `absorbed_match`
is computed from pre_dist and pre_flux with the package rule, and `preexisting` is the study's original
flag (before the v04 matching fix). The held-out sets G''''/R'''' and G5/R5 are not read.

Usage:
    python scripts/minerva_legacy_injection_table.py --runs <v03b>/runs --out <dir>
"""
from __future__ import annotations

import argparse
import logging
from pathlib import Path

import numpy as np
from astropy.table import MaskedColumn, Table, join

from abckron.config import Config, load_config
from abckron.inject.run import DESIGN_COLUMNS, output_schema
from abckron.io import write_table
from abckron.measure import is_absorbed_match

log = logging.getLogger("minerva_legacy_injection_table")
CONFIG = Path(__file__).resolve().parents[1] / "configs" / "minerva_uds_lw_v21.toml"
DEV_SETS = ("confirm", "confirm2", "confirm3")
SEEDS = {("confirm", "G"): 3101, ("confirm", "R"): 3102, ("confirm2", "G"): 5101, ("confirm2", "R"): 5102,
         ("confirm3", "G"): 6101, ("confirm3", "R"): 6102}
RENAME = {"target_snr020": "target_snr", "true_frac020": "true_frac_d020",
          "true_frac032": "true_frac_d032", "true_snr020": "true_snr"}


def _paths(runs: Path, name: str, kind: str) -> dict[str, Path]:
    inject = {"confirm": runs / "v01" / "confirm" / "inject", "confirm2": runs / "v02" / "confirm2" / "inject",
              "confirm3": runs / "v03" / "confirm3" / "inject"}[name]
    model = {"confirm": runs / "v02" / "confirm" / "model", "confirm2": runs / "v02" / "confirm2" / "model",
             "confirm3": runs / "v03" / "confirm3" / "model"}[name]
    features = {"confirm": runs / "v02" / "features" / f"features_{kind}_confirm.fits",
                "confirm2": runs / "v02" / "features" / f"features_{kind}_confirm2.fits",
                "confirm3": runs / "v03" / "confirm3" / "features" / f"features_{kind}.fits"}[name]
    return {"design": inject / f"design_{kind}.fits", "results": inject / f"results_{kind}.fits",
            "model": model / f"model_{kind}.fits", "features": features,
            "halo": runs / "v03" / "halo" / f"halo_{kind}_{name}.fits",
            "fluxes": runs / "v05" / "review" / "verify_r1" / f"fluxes_{kind}_{name}.fits"}


def _filled(t: Table) -> Table:
    for c in t.colnames:
        col = t[c]
        if isinstance(col, MaskedColumn) or hasattr(col, "mask"):
            fill = {"f": np.nan, "i": -1, "b": False}.get(col.dtype.kind)
            if fill is not None:
                t[c] = np.asarray(col.filled(fill))
    return t


def legacy_set(runs: Path, name: str, kind: str, cfg: Config) -> Table:
    """One development set as an abckron injection table (all trials, ascending trial)."""
    p = _paths(runs, name, kind)
    des = Table.read(p["design"])
    res = Table.read(p["results"])
    res.remove_column("set")
    res.rename_columns(["x", "y"], ["meas_x", "meas_y"])
    t = join(des, res, keys="trial")
    t.convert_bytestring_to_unicode()
    for a, b in RENAME.items():
        if a in t.colnames:
            t.rename_column(a, b)
    t = join(t, Table.read(p["model"])["trial", "model_f_auto", "model_f_auto_nofill", "zeta_px", "zeta_n"],
             keys="trial", join_type="left")
    t = join(t, Table.read(p["features"])["trial", "r_iso", "d_seg", "mfrac_iso2", "zamp_iso"], keys="trial",
             join_type="left")
    t = join(t, Table.read(p["halo"])["trial", "zown", "pre_dist", "pre_flux"], keys="trial", join_type="left")
    fl = Table.read(p["fluxes"])
    flux = Table({"trial": fl["trial"]})
    for src, prefix in (("fm_meas", "model_"), ("fm_true", "model_true_"), ("fn_true", "noisy_true_")):
        for j, c in enumerate(cfg.aperture_columns):
            flux[f"{prefix}{c}"] = np.asarray(fl[src], float)[:, j]
    t = _filled(join(t, flux, keys="trial", join_type="left"))
    t["detected"] = np.asarray(t["detected"], float) == 1
    t["preexisting"] = np.asarray(t["preexisting"], float) == 1
    t["absorbed_match"] = is_absorbed_match(np.asarray(t["pre_dist"], float), np.asarray(t["pre_flux"], float),
                                            cfg.inject.match_radius_pix, cfg.inject.absorbed_flux_share)
    schema = output_schema(cfg)
    out = Table({c: t[c] for c in DESIGN_COLUMNS})
    for c, (dtype, fill) in schema.items():
        if c not in t.colnames:
            continue
        a = np.asarray(t[c])
        if dtype == "i8":
            af = a.astype(float)
            a = np.where(np.isfinite(af), af, fill)
        out[c] = a.astype(dtype)
    out.meta.update({"DESIGN": kind, "SEED": SEEDS[(name, kind)], "NTRIAL": len(out),
                     "SOURCE": f"v03b study set {name} {kind} (scripts/minerva_legacy_injection_table.py)"})
    missing = [c for c in schema if c not in out.colnames]
    log.info("%s %s: %d trials, %d detected; columns not in the study files: %s", name, kind, len(out),
             int(out["detected"].sum()), missing)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--runs", type=Path, required=True, help="v03b runs directory")
    ap.add_argument("--out", type=Path, required=True, help="output directory (files never overwritten)")
    args = ap.parse_args()
    cfg = load_config(CONFIG)
    for name in DEV_SETS:
        for kind in ("G", "R"):
            write_table(legacy_set(args.runs, name, kind, cfg), args.out / f"legacy_{kind}_{name}.fits")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    main()
