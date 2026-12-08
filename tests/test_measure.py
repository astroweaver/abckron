"""Measurement: parity with the study code on the fixed-extent region fixture, catalog match, CLI runs."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from astropy.table import Table
from conftest import CONFIGS, max_rel
from region_fixture import EXPECTED_NOISE, REGION, expected_measured, region_config, region_overrides, toml_lines

from abckron.cli import main
from abckron.config import DetectionConfig
from abckron.detect import detection_image
from abckron.io import file_sha256
from abckron.measure import feature_names, is_absorbed_match, measure, parse_select, select_mask
from abckron.model import EBModel
from abckron.psf import release_floors
from abckron.rundir import next_version_dir

NEEDS_DATA = True          # uses the local MINERVA fixtures (conftest.HAVE_DATA)

FLOAT_COLS = ["x", "y", "a", "b", "theta", "f_d020", "f_d032", "f_d048", "f_d070", "f_d100", "f_d140", "kron_factor",
              "f_auto", "f_auto_nofill", "kron_area_masked_frac", "r_kron_circ", "depth", "nn_dist_pix", "zeta_px",
              "d_seg", "mfrac_iso2", "zamp_iso", "zown", "cat_match_dist"]
EXACT_COLS = ["det_id", "tnpix", "sep_flag", "kron_flag", "zeta_n", "selected"]


@pytest.fixture(scope="module")
def region_measured(model_v21: EBModel) -> Table:
    """The region measured by the package with the frozen v2.1 noise model (as the study's fixture run)."""
    return measure(region_config(), model_v21.noise)[0]


def test_measure_equals_study(region_measured: Table) -> None:
    """Every measured and feature column equals the study code on the same extent (1e-6 relative)."""
    exp = expected_measured()
    t = region_measured
    assert len(t) == len(exp) == 48
    for c in FLOAT_COLS:
        a, b = np.asarray(t[c], float), np.asarray(exp[c], float)
        assert np.array_equal(np.isfinite(a), np.isfinite(b)), c
        assert max_rel(a, b) <= 1e-6, (c, max_rel(a, b))
    for c in EXACT_COLS:
        assert np.array_equal(np.asarray(t[c]), np.asarray(exp[c])), c
    cat_id = np.where(np.isfinite(exp["cat_id"]), exp["cat_id"], -1).astype(np.int64)
    assert np.array_equal(t["cat_id"], cat_id)
    assert int(t["selected"].sum()) == 39 and int(np.sum(np.asarray(t["sep_flag"]) & 1)) == 19


def test_region_covers_branches(region_measured: Table) -> None:
    t = region_measured
    assert np.any(t["kron_area_masked_frac"] > 0.5) and np.any(t["tnpix"] > 5000)
    assert np.isnan(t["zeta_px"]).sum() == 2                   # annuli with fewer than 12 usable pixels
    assert np.any(t["d_seg"] == 40.0) and np.any(t["d_seg"] < 2.5)


def test_wcs_match_equals_offset_match(region_measured: Table, model_v21: EBModel) -> None:
    t = measure(region_config(catalog={"xy_offset": "wcs"}), model_v21.noise)[0]
    assert np.array_equal(t["cat_id"], region_measured["cat_id"])
    assert np.nanmax(np.abs(t["cat_match_dist"] - region_measured["cat_match_dist"])) < 1e-6


def test_v3_measures_fifteen_columns(model_v21: EBModel) -> None:
    cfg_v3 = region_config("minerva_uds_lw_v3.toml")
    assert "zamp_iso" not in feature_names(cfg_v3) and "mfrac_iso2" not in feature_names(cfg_v3)
    t = measure(cfg_v3, model_v21.noise)[0]
    assert "zamp_iso" not in t.colnames and "d_seg" in t.colnames and "zown" in t.colnames


def test_apply_reads_the_measured_table(region_measured: Table, model_v21: EBModel) -> None:
    res = model_v21.apply(region_measured[region_measured["selected"]])
    assert len(res) == 39 and np.all(np.isfinite(res["total"]))


def test_select_parser() -> None:
    assert parse_select("") == []
    assert parse_select("use_phot == 1") == [("use_phot", "==", 1.0)]
    clauses = parse_select("flag_star != 1 and snr >= 2.5e0")
    assert clauses == [("flag_star", "!=", 1.0), ("snr", ">=", 2.5)]
    cols = {"flag_star": np.array([0, 1, np.nan]), "snr": np.array([3.0, 3.0, 3.0])}
    assert select_mask(cols, clauses, 3).tolist() == [True, False, True]
    for bad in ("use_phot = 1", "use_phot == 1 or x > 2", "import os"):
        with pytest.raises(ValueError):
            parse_select(bad)


def test_absorbed_match() -> None:
    out = is_absorbed_match(np.array([1.0, 2.9, 3.0, 3.5, 1.0]), np.array([0.6, 0.9, 0.51, 0.9, 0.5]), 3.0, 0.5)
    assert out.tolist() == [True, True, True, False, False]


def test_detection_image_and_tiling() -> None:
    det = detection_image(np.array([[1.0, 2.0], [3.0, np.nan]]), np.array([[0.5, 0.0], [-1.0, 1.0]]))
    assert det.dtype == np.float32 and det.tolist() == [[2.0, 0.0], [-3.0, 0.0]]
    for bad in ({"tile_pix": 3000}, {"tile_margin_pix": 200}, {"minarea": 0}, {"thresh": -1.0}):
        with pytest.raises(ValueError, match="tiled detection|thresh"):
            DetectionConfig(**bad)


def test_release_floors() -> None:
    cat = {"use_aper": np.array([0.2, 0.2, 0.32, 0.32, 0.2]), "use_circle": np.array([1, 1, 1, 0, 0]),
           "tot_cor": np.array([2.5, 2.5, 1.6, 1.9, 3.0])}
    np.testing.assert_array_equal(release_floors(cat, (0.2, 0.32)), [2.5, 1.6])
    with pytest.raises(ValueError, match="no use_circle row"):
        release_floors(cat, (0.2, 0.32, 0.48))
    missing = release_floors(cat, (0.2, 0.32, 0.48), allow_missing=True)
    assert np.isnan(missing[2]) and np.array_equal(missing[:2], [2.5, 1.6])
    cat["tot_cor"][1] = 2.6
    with pytest.raises(ValueError, match="disagree"):
        release_floors(cat, (0.2,))


def test_version_dirs(tmp_path: Path) -> None:
    assert next_version_dir(tmp_path / "noise").name == "v01"
    (tmp_path / "noise" / "v07").mkdir()
    (tmp_path / "noise" / "notes").mkdir()
    assert next_version_dir(tmp_path / "noise").name == "v08"


def test_cli_noise_and_measure(tmp_path: Path) -> None:
    """`abckron noise` and `abckron measure` on the region: versioned run dirs with MANIFEST, never overwritten."""
    local = tmp_path / "local_region.toml"
    local.write_text(toml_lines(region_overrides()))
    cfg_file = CONFIGS / "minerva_uds_lw_v21.toml"
    runs = tmp_path / "runs"
    assert main(["noise", "-c", str(cfg_file), "--local", str(local), "--runs", str(runs)]) == 0
    nd = runs / "noise" / "v01"
    assert {p.name for p in nd.iterdir()} == {"noise_model.json", "empty_apertures.npz", "config.resolved.toml",
                                               "MANIFEST.json", "README.md", "noise.log"}
    nm = json.loads((nd / "noise_model.json").read_text())
    np.testing.assert_allclose(nm["sigma"], EXPECTED_NOISE["sigma"], rtol=1e-6)
    man = json.loads((nd / "MANIFEST.json").read_text())
    assert man["config_sha256"] == region_config().sha256()
    assert man["inputs"]["kron"]["sha256"] == file_sha256(REGION / "matched_optavg.fits")
    assert man["outputs"]["noise_model"]["sha256"] == file_sha256(nd / "noise_model.json")
    assert man["versions"]["sep"].startswith("1.4") and man["params"]["seed"] == 20261205
    assert man["command"] == f"abckron noise -c {cfg_file} --local {local} --runs {runs}"

    args = ["measure", "-c", str(cfg_file), "--local", str(local), "--noise", str(nd / "noise_model.json"),
            "--runs", str(runs)]
    assert main(args) == 0 and main(args) == 0               # a second run gets a new version
    m1, m2 = runs / "measure" / "v01", runs / "measure" / "v02"
    t1, t2 = Table.read(m1 / "measured.fits"), Table.read(m2 / "measured.fits")
    assert len(t1) == 48 and np.array_equal(t1["f_auto_nofill"], t2["f_auto_nofill"])
    man = json.loads((m1 / "MANIFEST.json").read_text())
    assert set(man["inputs"]) == {"kron", "kron_err", "detect_sci", "detect_err", "noise_model", "catalog"}
    assert man["params"]["n_detections"] == 48 and "measured" in (m1 / "measure.log").read_text()


def test_detect_stamp_above_threshold_everywhere() -> None:
    """A stamp that is above the threshold almost everywhere (a cluster core or a bright halo) overflows a buffer of
    the image size; detect() uses cfg.pixstack and detects it."""
    from abckron.detect import detect

    det = (3.0 + np.random.default_rng(1).normal(0, 1, (321, 321))).astype(np.float32)
    objs, seg = detect(det, DetectionConfig())
    assert len(objs) > 0 and (seg > 0).mean() > 0.9


def test_detect_buffer_cap_gives_the_same_detections() -> None:
    """detect() gives the same objects and segmentation as a direct SEP call with the full 5,000,000-pixel buffer,
    and the cached filter kernel is shared and read-only."""
    import sep

    from abckron.config import DetectionConfig
    from abckron.detect import detect, detection_kernel, native
    rng = np.random.default_rng(3)
    yy, xx = np.mgrid[:121, :121]
    img = rng.normal(0, 1, (121, 121))
    for x0, y0, amp, sig in ((40, 50, 30, 2.0), (46, 53, 12, 1.5), (90, 80, 8, 3.0)):
        img += amp * np.exp(-((xx - x0) ** 2 + (yy - y0) ** 2) / (2 * sig**2))
    cfg = DetectionConfig()
    objs, seg = detect(img, cfg)
    sep.set_extract_pixstack(cfg.pixstack)
    ref, ref_seg = sep.extract(native(img), cfg.thresh, err=None, minarea=cfg.minarea,
                               filter_kernel=np.array(detection_kernel(cfg.filter_fwhm_pix)), filter_type="matched",
                               deblend_nthresh=cfg.deblend_nthresh, deblend_cont=cfg.deblend_cont, clean=cfg.clean,
                               segmentation_map=True)
    assert len(objs) >= 2
    assert np.array_equal(objs, ref) and np.array_equal(seg, ref_seg)
    k = detection_kernel(cfg.filter_fwhm_pix)
    assert k is detection_kernel(cfg.filter_fwhm_pix) and not k.flags.writeable


def test_catalog_totals_is_measure_plus_apply(region_measured: Table, model_v21: EBModel) -> None:
    """abckron.catalog_totals (one call for catalog pipelines) equals measure + apply, with the identifier columns."""
    import abckron as ek
    out = ek.catalog_totals(region_config(), model_v21)
    ref = model_v21.apply(region_measured)
    assert out.colnames[:5] == ["det_id", "cat_id", "x", "y", "selected"]
    assert np.array_equal(out["cat_id"], region_measured["cat_id"])
    assert np.allclose(out["total"], ref["total"], equal_nan=True)
