"""Consistency checks and guards added after the usability and code reviews (findings U1-U17, Q1-Q13): noise-model
and measurement metadata, sky blocks, in-sample validation, calibration warnings, input checks before a run
directory exists, CLI defaults, config validation and the rule that every config key is read."""
from __future__ import annotations

import dataclasses
import json
import logging
import re
import typing
from pathlib import Path

import numpy as np
import pytest
from astropy.table import Table
from conftest import CONFIGS, DATA, ROOT

from abckron import calibrate as C
from abckron.cli import main
from abckron.config import (BetaFitConfig, Config, ConfigError, InjectConfig, ValidateConfig, config_from_dict,
                           load_config)
from abckron.inject.design import block_ids, make_design
from abckron.io import file_sha256
from abckron.model import EBModel, fit_kernel
from abckron.noise import NoiseModel, load_noise, noise_meta
from abckron.rundir import run_log
from abckron.validate import ScoredSet, bootstrap_blocks, calibration_overlap, paired_bootstrap, validate_sets

NEEDS_DATA = True          # uses the local MINERVA fixtures (conftest.HAVE_DATA)

MODEL = DATA / "minerva_v21_ebmodel.json"


# ------------------------------------------------------------------------------------------------
# U1, Q7: noise model and measurement settings of a table
# ------------------------------------------------------------------------------------------------
def test_table_from_another_noise_model_is_refused(model_v21: EBModel, golden: Table, tmp_path: Path) -> None:
    t = Table(golden[:20], copy=True)
    t.meta.update(noise_meta(model_v21.noise))
    assert np.isfinite(model_v21.apply(t)["total"]).all()           # its own noise model: accepted
    t.meta["ERR_REF"] = 0.18636                                       # the sub-region noise model of the review
    with pytest.raises(ValueError, match="err_ref"):
        model_v21.apply(t)
    t.meta["ERR_REF"] = model_v21.noise.err_ref
    t.meta["NOISESHA"] = "0" * 64
    with pytest.raises(ValueError, match="another noise model"):
        model_v21.apply(t)
    # measure --noise accepts the model file: the same noise model as the one stored in it
    assert load_noise(MODEL).fingerprint() == model_v21.noise.fingerprint()
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps({"r_pix": [1, 2]}))
    with pytest.raises(ValueError, match="neither"):
        load_noise(bad)


def test_measurement_settings_mismatch_warns(model_v21: EBModel, golden: Table, cfg_v21: Config,
                                             caplog: pytest.LogCaptureFixture) -> None:
    t = Table(golden[:5], copy=True)
    t.meta["MEASSHA"] = dataclasses.replace(cfg_v21, detection=dataclasses.replace(cfg_v21.detection, thresh=1.5)
                                            ).measurement_sha256()
    with caplog.at_level(logging.WARNING, logger="abckron"):
        model_v21.apply(t)
    assert "other measurement settings" in caplog.text


# ------------------------------------------------------------------------------------------------
# U3, Q3, Q12f: positions, sky blocks and the bootstrap
# ------------------------------------------------------------------------------------------------
def test_make_design_guards() -> None:
    cfg = InjectConfig(stamp_half_pix=40, edge_margin_pix=50, block_pix=100)
    with pytest.raises(ValueError, match="no valid pixel"):
        make_design("G", 10, 1, np.zeros((300, 400), np.uint8), cfg)
    with pytest.raises(ValueError, match="twice"):
        make_design("G", 10, 1, np.ones((90, 400), np.uint8), cfg)
    one = np.zeros((300, 400), np.uint8)
    one[150, 200] = 1
    with pytest.raises(ValueError, match="too small"):
        make_design("G", 10, 1, one, cfg)


def test_few_sky_blocks_warn_and_give_no_bootstrap(caplog: pytest.LogCaptureFixture) -> None:
    with caplog.at_level(logging.WARNING, logger="abckron"):
        t = make_design("G", 200, 1, np.ones((300, 400), np.uint8),
                        InjectConfig(stamp_half_pix=40, edge_margin_pix=50, block_pix=1500))
    assert "only 1 sky blocks" in caplog.text
    n = len(t)
    s = ScoredSet("G", "G", Table({"trial": t["trial"]}), np.full(n, 10.0), np.full(n, np.nan), np.full(n, 100.0),
                  np.ones(n), np.full(n, "point"), np.asarray(t["block"]))
    tot = np.full(n, 100.0)
    res = paired_bootstrap([s], [tot], [tot * 3], ValidateConfig(), n_boot=20)
    assert res["b2_5"]["diff"] == pytest.approx(100.0) and np.isnan(res["b2_5"]["lo"]) and np.isnan(res["b2_5"]["sd"])


def test_wide_image_blocks_reach_the_bootstrap() -> None:
    """B4 end to end: on a 9200 px wide image block ids of the design are unique per (row, column) and the bootstrap
    resamples exactly those blocks (the study's formula merged blocks of different rows)."""
    cfg = InjectConfig(block_pix=1500)
    t = make_design("G", 3000, 3, np.ones((3100, 9200), np.uint8), cfg)
    x, y = np.asarray(t["x"]), np.asarray(t["y"])
    pairs = {(int(a // 1500), int(b // 1500)) for a, b in zip(y, x, strict=True)}
    old = {int(a // 1500) * 5 + int(b // 1500) for a, b in zip(y, x, strict=True)}
    assert len(np.unique(t["block"])) == len(pairs) > len(old)
    n = len(t)
    s = ScoredSet("G", "G", Table({"trial": t["trial"]}), np.full(n, 10.0), np.full(n, np.nan), np.full(n, 100.0),
                  np.ones(n), np.full(n, "point"), np.asarray(t["block"]))
    assert bootstrap_blocks([s])[0].size == len(pairs)
    assert np.array_equal(t["block"], block_ids(x, y, 9200, 1500))


# ------------------------------------------------------------------------------------------------
# U6: in-sample validation
# ------------------------------------------------------------------------------------------------
def test_validate_refuses_calibration_sets(model_v21: EBModel, cfg_v21: Config, tmp_path: Path) -> None:
    cal = Table({"set": ["G"], "trial": [0]}, meta={"DESIGN": "G", "SEED": 101})
    cal_path = tmp_path / "inject_G_s101.fits"
    cal.write(cal_path)
    m = EBModel.load(MODEL)
    m.provenance["files"] = {"inject_G0": {"path": str(cal_path), "sha256": file_sha256(cal_path), "design": "G",
                                           "seed": 101}}
    mpath = m.save(tmp_path / "m.json")
    with pytest.raises(ValueError, match="calibrate the model"):
        validate_sets(cfg_v21, [mpath], [cal_path])
    rerun = tmp_path / "rerun.fits"                       # another file with the same design and seed
    Table({"set": ["G"], "trial": [1]}, meta={"DESIGN": "G", "SEED": 101}).write(rerun)
    fresh = tmp_path / "fresh.fits"
    Table({"set": ["G"], "trial": [0]}, meta={"DESIGN": "G", "SEED": 201}).write(fresh)
    tabs = [Table.read(p) for p in (rerun, fresh)]
    over = calibration_overlap({"model0": EBModel.load(mpath)}, [rerun, fresh], tabs)
    assert [o["set"] for o in over] == ["rerun"] and over[0]["match"] == "design and seed"


# ------------------------------------------------------------------------------------------------
# U5, U12, P3: calibration warnings and recorded diagnostics
# ------------------------------------------------------------------------------------------------
def test_sparse_kernel_cells_and_untested_tail_warn(caplog: pytest.LogCaptureFixture) -> None:
    rng = np.random.default_rng(1)
    n = 300
    env = np.repeat(np.arange(3), n // 3)
    info: dict = {}
    with caplog.at_level(logging.WARNING, logger="abckron"):
        fit_kernel(rng.normal(size=n), np.full(n, 4.0), env, (0.0, 8.0, 16.0), min_n=150, n_iter=20, info=info)
        tt = C.kernel_tail_test(Table({"w": rng.normal(size=n), "env": env, "size": np.zeros(n, int),
                                       "ok": np.ones(n, bool)}), fit_kernel(rng.normal(size=n), np.full(n, 4.0), env,
                                                                            (0.0, 8.0, 16.0), n_iter=5), 150)
    assert len(info["sparse_cells"]) == 9 and "fewer than min_n" in caplog.text
    assert tt["verdict"] == "untested" and "adopted untested" in caplog.text


def test_f_err_fallback_shown_by_info(model_v21: EBModel) -> None:
    m = EBModel.load(MODEL)
    m.provenance["calibration"] = {"f_err_fallback": ["env1", "dropped"], "kernel_tail_test": "keep"}
    text = m.summary()
    assert "env1 1.000 (fallback" in text and "dropped 1.000 (fallback" in text and "env0 1.000," in text


def test_beta_error_and_narrow_depth_warning(caplog: pytest.LogCaptureFixture) -> None:
    rng = np.random.default_rng(2)
    n = 20_000
    mag = rng.uniform(22.5, 27.0, n)
    for span, warn in ((0.7, False), (0.1, True)):
        depth = 10 ** rng.uniform(-span / 2, span / 2, n)
        lga = 3.4 - 0.3 * (mag - 23) - 0.5 * np.log10(depth) + rng.normal(0, 0.15, n)
        caplog.clear()
        with caplog.at_level(logging.WARNING, logger="abckron"):
            out = C.beta_rule(lga, mag, depth, np.full(n, 50.0), BetaFitConfig(rule="binned_slope"))
        assert np.isfinite(out["beta_err"]) and out["narrow_depth_range"] == warn
        assert ("cannot constrain beta" in caplog.text) == warn
        if not warn:
            assert abs(out["beta"] - 0.5) < 4 * out["beta_err"] + 0.02


# ------------------------------------------------------------------------------------------------
# U7, Q8: inputs checked before a run directory exists; failures marked
# ------------------------------------------------------------------------------------------------
def test_missing_inputs_leave_no_run_directory(tmp_path: Path) -> None:
    runs = tmp_path / "runs"
    cfg = ["-c", str(CONFIGS / "minerva_uds_lw_v21.toml")]
    assert main(["noise", *cfg, "--runs", str(runs)]) == 2
    assert main(["measure", *cfg, "--noise", str(MODEL), "--runs", str(runs)]) == 2
    assert not runs.exists()


def test_failed_run_is_marked(tmp_path: Path) -> None:
    with pytest.raises(KeyError):
        with run_log(tmp_path, "stage"):
            raise KeyError("f_d020")
    assert "FAILED" in (tmp_path / "README.md").read_text() and "KeyError" in (tmp_path / "stage.log").read_text()


# ------------------------------------------------------------------------------------------------
# U8, U9, U16, Q9: CLI
# ------------------------------------------------------------------------------------------------
def test_apply_keeps_identifiers_and_writes_manifest(golden: Table, tmp_path: Path) -> None:
    t = Table(golden[:30], copy=True)
    t["det_id"] = np.arange(30)
    cat = tmp_path / "measured.fits"
    t.write(cat)
    out = tmp_path / "totals.fits"
    assert main(["apply", "--model", str(MODEL), "--catalog", str(cat), "--out", str(out)]) == 0
    assert Table.read(out).colnames[0] == "det_id"
    man = json.loads(Path(f"{out}.manifest.json").read_text())
    assert man["model"]["sha256"] == file_sha256(MODEL) and man["catalog"]["sha256"] == file_sha256(cat)
    out2 = tmp_path / "bare.fits"
    assert main(["apply", "--model", str(MODEL), "--catalog", str(cat), "--out", str(out2), "--keep", ""]) == 0
    assert Table.read(out2).colnames[0] == "total"


def test_version_and_verbose_after_command(capsys: pytest.CaptureFixture) -> None:
    with pytest.raises(SystemExit) as e:
        main(["--version"])
    assert e.value.code == 0 and "abckron 0." in capsys.readouterr().out
    assert main(["info", str(MODEL), "-v"]) == 0


def test_floors_command_and_empty_template_floors(tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    diam = (0.20, 0.32, 0.48, 0.70, 1.00, 1.40)
    floors = (2.265115, 1.557899, 1.357699, 1.204449, 1.164208, 1.114007)
    Table({"use_aper": np.repeat(diam, 2), "use_circle": np.ones(12, int), "tot_cor": np.repeat(floors, 2)}
          ).write(tmp_path / "cat.fits")
    assert main(["floors", "--catalog", str(tmp_path / "cat.fits")]) == 0
    assert "ee_floors = [2.265115, 1.557899" in capsys.readouterr().out
    from abckron.pipeline import init_config
    from abckron.psf import GrowthCurve
    cfg = load_config(init_config("new", tmp_path))
    assert (tmp_path / "new.local.toml").is_file() and cfg.photometry.ee_floors == ()
    with pytest.raises(ValueError, match="abckron floors"):
        GrowthCurve.from_psf(DATA / "minerva_matched_psf.fits", cfg.aperture_radii_pix, "floors", ())
    assert main(["config", str(tmp_path / "new.toml"), "--check"]) == 2        # no prepared images there


# ------------------------------------------------------------------------------------------------
# U17, Q4, Q6: configuration
# ------------------------------------------------------------------------------------------------
def test_config_hash_ignores_machine_paths(cfg_v21: Config) -> None:
    moved = dataclasses.replace(cfg_v21, images=dataclasses.replace(cfg_v21.images, dir="/elsewhere"),
                                catalog=dataclasses.replace(cfg_v21.catalog, path="/x/cat.fits"))
    assert moved.sha256() == cfg_v21.sha256()
    assert moved.sha256(include_paths=True) != cfg_v21.sha256(include_paths=True)
    assert moved.paths()["images.dir"] == "/elsewhere"


def test_noise_and_detection_values_validated() -> None:
    for section, values in (("noise", {"radii_pix": [2.0, 1.5, 3.0]}), ("noise", {"n_apertures": 0}),
                            ("noise", {"edge_pix": -5}), ("noise", {"depth_radius_pix": 0.0}),
                            ("detection", {"minarea": 0}), ("detection", {"thresh": -1.0}),
                            ("catalog", {"select": "use_phot == 1 or use_circle == 1"})):
        with pytest.raises(ConfigError):
            config_from_dict({section: values})
    r = np.array([2.0, 1.5, 3.0])
    with pytest.raises(ValueError, match="increasing"):
        NoiseModel(r, r, np.eye(3), 1.0, 1.0, 1.0)


def _leaf_keys(cls: type, prefix: str = "") -> list[str]:
    hints = typing.get_type_hints(cls)
    out = []
    for f in dataclasses.fields(cls):
        if not f.metadata.get("toml", True):
            continue
        if dataclasses.is_dataclass(hints[f.name]):
            out += _leaf_keys(hints[f.name], f"{prefix}{f.name}.")
        else:
            out.append(f"{prefix}{f.name}")
    return out


def test_every_config_key_is_read() -> None:
    """B5/R1: every leaf key is referenced outside config.py (as `.key`, or as a string for the [images] names and
    the inline tables read with dataclasses.asdict), or read by a Config method (images.dir: Config.image_path),
    or validated in config.py (the reserved tiling keys)."""
    src = "\n".join(p.read_text() for p in (ROOT / "src" / "abckron").rglob("*.py") if p.name != "config.py")
    validated_only = {"detection.tile_pix", "detection.tile_margin_pix", "images.dir"}
    assert "self.path(self.images.dir)" in (ROOT / "src" / "abckron" / "config.py").read_text()
    unread = [k for k in _leaf_keys(Config) if k not in validated_only
              and not re.search(rf"\.{k.split('.')[-1]}\b|[\"']{k.split('.')[-1]}[\"']", src)]
    assert unread == []


# ------------------------------------------------------------------------------------------------
# U2, Q4: emulation check against the release catalog (uses [catalog] flux_unit_njy)
# ------------------------------------------------------------------------------------------------
def test_check_catalog_reproduces_release_with_production_offset() -> None:
    """MINERVA v1.2 measured its photometry at (x + 1, y + 1): with that offset the use_aper flux equals the
    catalog's faper_KRON x 10 nJy; at the centroid it does not."""
    from region_fixture import expected_measured, region_config

    from abckron.emulation import emulation_check
    res = emulation_check(region_config(), expected_measured(), offset_pix=1.0)
    assert res["n_matched_selected"] > 20 and res["use_aper_agreement"] > 0.9
    assert res["faper_ratio_offset"][2] == pytest.approx(1.0, abs=2e-3)
    assert abs(res["faper_ratio_centroid"][2] - 1.0) > 0.01 or res["faper_ratio_centroid"][4] > 1.05
    assert res["dx_pix"][2] == pytest.approx(0.0, abs=0.05) and "tnpix" in res["not_checkable"][0]


def test_compare_warns_on_mixed_area_definitions(model_v21: EBModel) -> None:
    """U15: plot-prior --compare names a mix of iso and isodep priors (two isodep priors with their own betas are
    the intended comparison)."""
    from abckron.plot import axis_mismatch
    iso = model_v21
    dep = EBModel.load(MODEL)
    dep.config = dataclasses.replace(dep.config, prior=dataclasses.replace(dep.config.prior, area="isodep", beta=0.5))
    assert axis_mismatch(iso, iso) == [] and "iso vs isodep" in axis_mismatch(iso, dep)[0]
