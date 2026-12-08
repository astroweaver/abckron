"""Full MINERVA cutout (7500 x 7500 px) against the study's noise model, measurement and features (slow).

Run with: ABCKRON_MINERVA_V03B=/path/to/study/v03b pytest -m slow
The prepared images are read from <v03b>/../v03/prepared/v01. The release catalog comes from
EBKRON_MINERVA_CATALOG or `[catalog] path` of configs/local_minerva.toml (gitignored).
About 40 s and 3 GB of memory on one thread.
"""
from __future__ import annotations

import json
import os
import tomllib
from pathlib import Path

import numpy as np
import pytest
from astropy.table import Table
from conftest import CONFIGS, max_rel

from abckron.config import Config, config_from_dict
from abckron.images import load_images
from abckron.measure import CATALOG_ID, measure, read_catalog
from abckron.model import EBModel
from abckron.noise import NoiseModel, build_noise
from abckron.psf import release_floors

V03B = os.environ.get("ABCKRON_MINERVA_V03B")
pytestmark = [pytest.mark.slow,
              pytest.mark.skipif(not V03B, reason="set ABCKRON_MINERVA_V03B to the v03b study directory")]


def minerva_catalog() -> str:
    if os.environ.get("EBKRON_MINERVA_CATALOG"):
        return os.environ["EBKRON_MINERVA_CATALOG"]
    local = CONFIGS / "local_minerva.toml"
    return tomllib.loads(local.read_text())["catalog"]["path"] if local.exists() else ""


def runs() -> Path:
    return Path(V03B) / "runs"


def filled(t: Table) -> Table:
    for c in t.colnames:
        if np.ma.isMaskedArray(t[c]) and t[c].dtype.kind == "f":
            t[c] = t[c].filled(np.nan)
    return t


@pytest.fixture(scope="module")
def cfg() -> Config:
    data = tomllib.loads((CONFIGS / "minerva_uds_lw_v21.toml").read_text())
    data["images"]["dir"] = str(Path(V03B).parent / "v03" / "prepared" / "v01")
    data["catalog"]["path"] = minerva_catalog()
    return config_from_dict(data, base_dir=CONFIGS)


@pytest.fixture(scope="module")
def measured(cfg: Config) -> Table:
    return measure(cfg, NoiseModel.from_json(runs() / "v01" / "noise" / "noise_model.json"))[0]


def test_noise_model_full(cfg: Config) -> None:
    """runs/v01/noise/noise_model.json and empty_apertures.npz: same positions and seed, within 1e-6."""
    im = load_images(cfg, {"kron": np.float32, "kron_err": np.float32, "valid": np.uint8, "segmap_noise": np.int32})
    nm, empty = build_noise(im["kron"], im["kron_err"], im["valid"], im["segmap_noise"], cfg.noise)
    exp = json.loads((runs() / "v01" / "noise" / "noise_model.json").read_text())
    for k in ("r_pix", "sigma", "corr", "err_ref", "slope", "amp"):
        assert max_rel(getattr(nm, k), exp[k]) <= 1e-6, (k, max_rel(getattr(nm, k), exp[k]))
    with np.load(runs() / "v01" / "noise" / "empty_apertures.npz") as f:
        for k in ("x", "y", "depth", "flux"):
            assert max_rel(empty[k], f[k]) <= 1e-6, k
        assert np.array_equal(empty["free"], f["free"])


def test_measure_full(measured: Table) -> None:
    """runs/v01/real/real_measured.fits, v02 zeta_real and features_real, v03 halo_real: every detection."""
    t = measured
    ref = filled(Table.read(runs() / "v01" / "real" / "real_measured.fits"))
    z = filled(Table.read(runs() / "v02" / "real" / "zeta_real.fits"))
    f = filled(Table.read(runs() / "v02" / "features" / "features_real.fits"))
    h = filled(Table.read(runs() / "v03" / "halo" / "halo_real.fits"))
    assert len(t) == len(ref) == 20908
    for name, r in (("real", ref), ("zeta", z), ("features", f), ("halo", h)):
        assert np.array_equal(np.asarray(r["det_id"]), np.asarray(t["det_id"])), name
    measured_cols = ("x", "y", "a", "b", "theta", "f_d020", "f_d032", "f_d048", "f_d070", "f_d100", "f_d140",
                     "kron_factor", "f_auto", "f_auto_nofill", "kron_area_masked_frac", "r_kron_circ", "depth")
    pairs = [(c, ref) for c in measured_cols]
    pairs += [("zeta_px", z), ("d_seg", f), ("mfrac_iso2", f), ("zamp_iso", f), ("zown", h)]
    for c, r in pairs:
        a, b = np.asarray(t[c], float), np.asarray(r[c], float)
        assert np.array_equal(np.isfinite(a), np.isfinite(b)), c
        assert max_rel(a, b) <= 1e-6, (c, max_rel(a, b))
    for c in ("tnpix", "sep_flag", "kron_flag"):
        assert np.array_equal(np.asarray(t[c]), np.asarray(ref[c])), c
    assert np.array_equal(np.asarray(t["zeta_n"]), np.asarray(z["zeta_n"]))
    if minerva_catalog():
        cat_id = np.where(np.isfinite(ref["cat_id"]), ref["cat_id"], -1).astype(np.int64)
        assert np.array_equal(np.asarray(t["cat_id"]), cat_id)
        assert int(np.sum(t["selected"])) == 20703            # halo_select_v04.real_rows


def test_measure_then_apply_reproduces_v21_totals(measured: Table, model_v21: EBModel) -> None:
    """End to end: the package's own measurement, then apply, gives the frozen v2.1 totals of the real catalog."""
    if not minerva_catalog():
        pytest.skip("needs the release catalog for the selection")
    ref = Table.read(runs() / "v04" / "eb" / "real_eb_v21.fits")
    sel = measured[measured["selected"]]
    assert np.array_equal(np.asarray(sel["det_id"]), np.asarray(ref["det_id"]))
    out = model_v21.apply(sel)
    for col, exp in (("total", "eb_v21_total"), ("total_err", "eb_v21_err"), ("c_mean", "eb_v21_c")):
        assert max_rel(out[col], ref[exp]) <= 1e-6, (col, max_rel(out[col], ref[exp]))
    assert np.array_equal(out["flag_halo"], ref["halo_flag"])
    assert np.array_equal(out["flag_kron_dropped"], ref["eb_v21_switched"])


def test_release_floors_full(cfg: Config) -> None:
    """The configured MINERVA floors are the release catalog's use_circle tot_cor rounded to 5 decimals."""
    if not minerva_catalog():
        pytest.skip("needs the release catalog")
    cat = read_catalog(Path(minerva_catalog()), [CATALOG_ID, "use_aper", "use_circle", "tot_cor"])
    floors = release_floors(cat, cfg.photometry.aperture_diameters_arcsec)
    np.testing.assert_allclose(floors, cfg.photometry.ee_floors, rtol=0, atol=5e-6)
