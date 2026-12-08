"""Generate the fixed-extent measurement fixture with the v03b study code (MINERVA study, the study code), run once.

Cuts a 320 x 320 px region from the prepared MINERVA cutout (`v03/prepared/v01`, zero-based origin
X0, Y0 below) and runs the study's own entry points on it, unchanged, with their image reader
redirected to the region (`open_images` is replaced; nothing in the study tree is written):

* `build_noise.main` with radii 1.5-12.5 px and 4,000 apertures (the region is too small for 40 px),
* `measure_real.main` (detection, photometry, depth, catalog match) with the release catalog cut to
  the region and the cutout origin shifted by X0, Y0,
* `measure_zeta_real.main` (zeta_px), `contam_features.main --real` (d_seg, mfrac_iso2, zamp_iso),
* `halo_features_v03.main --real` (zown),

then joins them as `halo_select_v04.real_rows` does (nearest-neighbor distance among all detections),
without the selection. The region (x 3800-4119, y 0-319) holds the cutout edge, 19 pixels with
Kron-image error <= 0, 149 with detection error <= 0, a large galaxy (tnpix 7206), 20 deblended
detections and four v2.1 halo-flagged sources.

Writes into a new directory (refuses to overwrite):
    region images: matched_optavg.fits, matched_opterr.fits, optavg.fits, opterr.fits (float32),
        valid_pixels.fits (uint8), segmap_mask.fits (uint8, release segmap > 0), all with the WCS
    catalog.fits: release catalog rows within 5 px of the region (the columns measure_real copies)
    expected_measured.fits: one row per detection with the study's measured and feature columns
    expected_noise_model.json: the study's noise model of the region

Usage (one thread; PYTHONDONTWRITEBYTECODE keeps the study tree untouched):
    PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 python scripts/make_measure_fixture.py \
        --code <v03b>/code --prepared <study>/v03/prepared/v01 \
        --noise <v03b>/runs/v01/noise/noise_model.json --catalog <release SUPER catalog> \
        --out tests/data/minerva_region
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
import tempfile
from pathlib import Path

import numpy as np
from astropy.io import fits
from astropy.table import Table, join
from astropy.wcs import WCS
from scipy.spatial import cKDTree

log = logging.getLogger("make_measure_fixture")
X0, Y0, SIZE = 3800, 0, 320                      # region in the zero-based pixels of the prepared cutout
CUTOUT_X0, CUTOUT_Y0 = 20750, 14250              # cutout origin in the mosaic (study common.py)
NOISE_RADII = np.array([1.5, 2.5, 4.0, 6.0, 10.0, 12.5])
NOISE_N = 4000
IMAGES = {"optavg": "optavg.fits", "opterr": "opterr.fits", "kimg": "matched_optavg.fits",
          "kerr": "matched_opterr.fits", "valid": "valid_pixels.fits", "segmap": "segmap.fits"}
STORED = ("optavg", "opterr", "kimg", "kerr", "valid")
EXPECTED_COLS = ["det_id", "x", "y", "a", "b", "theta", "tnpix", "sep_flag",
                 "f_d020", "f_d032", "f_d048", "f_d070", "f_d100", "f_d140", "kron_factor", "f_auto",
                 "f_auto_nofill", "kron_flag", "kron_area_masked_frac", "r_kron_circ", "depth", "nn_dist_pix",
                 "zeta_px", "zeta_n", "r_iso", "d_seg", "mfrac_iso2", "zamp_iso", "zown",
                 "cat_id", "cat_use_phot", "cat_match_dist"]


def region_header(prepared: Path, name: str) -> fits.Header:
    """WCS of the region (the prepared image's WCS shifted by X0, Y0)."""
    w = WCS(fits.getheader(prepared / name))
    h = w[Y0:Y0 + SIZE, X0:X0 + SIZE].to_header()
    h["COMMENT"] = (f"abckron test fixture: [{Y0}:{Y0 + SIZE}, {X0}:{X0 + SIZE}] of MINERVA v03/prepared/v01 "
                    f"(WCS of {name})")
    return h


def run_main(module: object, argv: list[str]) -> None:
    """Run a study entry point with its own argument parser."""
    sys.argv = [f"{module.__name__}.py"] + argv
    module.main()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--code", type=Path, required=True, help="v03b code directory (read-only)")
    ap.add_argument("--prepared", type=Path, required=True, help="v03/prepared/v01 (read-only)")
    ap.add_argument("--noise", type=Path, required=True, help="v03b runs/v01/noise/noise_model.json")
    ap.add_argument("--catalog", type=Path, required=True, help="MINERVA v1.2 LW SUPER catalog")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    if args.out.exists():
        raise FileExistsError(f"{args.out} exists; refusing to overwrite")

    sys.path.insert(0, str(args.code))
    import build_noise
    import contam_features
    import halo_features_v03
    import measure_real
    import measure_zeta_real

    sl = (slice(Y0, Y0 + SIZE), slice(X0, X0 + SIZE))
    full = {k: fits.getdata(args.prepared / v, memmap=True) for k, v in IMAGES.items()}
    for band in ("f277w", "f356w", "f444w"):        # band-split photometry of measure_real (not stored)
        full[f"{band}_sci"] = fits.getdata(args.prepared / f"{band}_matched_sci.fits", memmap=True)
        full[f"{band}_wht"] = fits.getdata(args.prepared / f"{band}_matched_wht.fits", memmap=True)
    region = {k: np.array(v[sl]) for k, v in full.items()}
    for mod in (build_noise, measure_real, measure_zeta_real, contam_features, halo_features_v03):
        mod.open_images = lambda: region

    args.out.mkdir(parents=True)
    for k in STORED:
        fits.writeto(args.out / IMAGES[k], region[k], region_header(args.prepared, IMAGES["kimg"]))
    fits.writeto(args.out / "segmap_mask.fits", (region["segmap"] > 0).astype(np.uint8),
                 region_header(args.prepared, IMAGES["kimg"]))

    cat = Table.read(args.catalog, memmap=True)
    cx, cy = np.asarray(cat["x"], float) - CUTOUT_X0 - X0, np.asarray(cat["y"], float) - CUTOUT_Y0 - Y0
    inside = (cx > -5) & (cx < SIZE + 5) & (cy > -5) & (cy < SIZE + 5)
    cat = Table(cat[["ra", "dec"] + measure_real.CAT_COLS][inside], copy=True)
    cat.write(args.out / "catalog.fits")
    log.info("catalog rows near the region: %d", len(cat))

    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        build_noise.RADII = NOISE_RADII
        run_main(build_noise, ["--out", str(tmp / "noise"), "--n", str(NOISE_N), "--seed", "20261205"])
        nm = json.loads((tmp / "noise" / "noise_model.json").read_text())
        nm["fixture"] = {"radii_pix": NOISE_RADII.tolist(), "n_apertures": NOISE_N, "seed": 20261205}
        (args.out / "expected_noise_model.json").write_text(json.dumps(nm, indent=1))
        with np.load(tmp / "noise" / "empty_apertures.npz") as f:
            log.info("noise: free apertures per radius %s", f["free"].sum(0).tolist())

        measure_real.CATALOG = args.out / "catalog.fits"
        measure_real.CUTOUT_X0, measure_real.CUTOUT_Y0 = CUTOUT_X0 + X0, CUTOUT_Y0 + Y0
        run_main(measure_real, ["--out", str(tmp / "real"), "--noise", str(args.noise)])
        real, segmap = tmp / "real" / "real_measured.fits", tmp / "real" / "segmap_v03b.npy"
        run_main(measure_zeta_real, ["--real", str(real), "--segmap", str(segmap), "--out", str(tmp / "zeta.fits")])
        run_main(contam_features, ["--real", str(real), "--segmap", str(segmap), "--noise", str(args.noise),
                                   "--out", str(tmp / "features.fits")])
        run_main(halo_features_v03, ["--real", str(real), "--segmap", str(segmap), "--noise", str(args.noise),
                                     "--out", str(tmp / "halo.fits")])

        t = Table.read(real)
        xy = np.c_[t["x"], t["y"]]
        dd, _ = cKDTree(xy).query(xy, k=2)
        t["nn_dist_pix"] = dd[:, 1]
        z = Table.read(tmp / "zeta.fits")
        if not np.array_equal(np.asarray(z["det_id"]), np.asarray(t["det_id"])):
            raise ValueError("zeta table is not in detection order")
        t["zeta_px"], t["zeta_n"] = z["zeta_px"], z["zeta_n"]
        t = join(t, Table.read(tmp / "features.fits"), keys="det_id")
        t = join(t, Table.read(tmp / "halo.fits"), keys="det_id")
    t = t[EXPECTED_COLS]
    for c in t.colnames:                 # astropy reads NaN as masked: back to NaN, as the study's dev_sets do
        if np.ma.isMaskedArray(t[c]) and t[c].dtype.kind == "f":
            t[c] = t[c].filled(np.nan)
    t["selected"] = np.isfinite(t["cat_id"]) & (t["cat_use_phot"] == 1) & np.isfinite(t["depth"])
    t.meta["REGION"] = f"x {X0}-{X0 + SIZE - 1}, y {Y0}-{Y0 + SIZE - 1} of v03/prepared/v01"
    t.meta["ERR_REF"] = json.loads(args.noise.read_text())["err_ref"]
    t.write(args.out / "expected_measured.fits")
    log.info("expected: %d detections, %d selected, %d deblended; numpy %s", len(t), int(t["selected"].sum()),
             int(np.sum(np.asarray(t["sep_flag"]) & 1 > 0)), np.__version__)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    main()
