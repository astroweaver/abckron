"""EB-Kron v3 against the review implementation (slow; needs the study data and reference_v3.npz).

The main study session wrote `runs/v05/v3/reference_v3.npz`, `prior_v3.json` and `f_err.json` with
`code/review_v05/v3_dev.py` (v3 of REVIEW 8.2 as `v3_method.py`, beta 0.528143289615492). These tests check:

1. the package's v3 inputs, K5m kernel and posterior with the review's prior give the review's totals,
   errors and c_mean on the 20,703 real rows and the six dev sets exactly (including the 12 NaN rows that
   the review prior's NaN cells produce);
2. the package's prior fit equals the review's on every magnitude row without NaN cells when the EM start is
   not floored (start_floor = 0, the review's behavior);
3. f_err from the dev R sets equals f_err.json;
4. `calibrate` with the package defaults (start floor 1e-12, no NaN cells) stays within 0.01 mag of the
   review totals and gives finite totals for all rows.
"""
from __future__ import annotations

import importlib.util
import json
import os
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from astropy.table import Table
from conftest import DATA, ROOT

from abckron import calibrate as C
from abckron.config import Config, ErrorsConfig
from abckron.inputs import build_inputs
from abckron.model import EBModel, EBPrior, ErrorKernel, fit_prior, kron_used_n_eff
from abckron.validate import prepare_set

NEEDS_DATA = True          # uses the local MINERVA fixtures (conftest.HAVE_DATA)

V03B = os.environ.get("ABCKRON_MINERVA_V03B")
V3 = Path(V03B) / "runs" / "v05" / "v3" if V03B else Path("/nonexistent")
pytestmark = [pytest.mark.slow,
              pytest.mark.skipif(not V03B, reason="set ABCKRON_MINERVA_V03B to the v03b study directory"),
              pytest.mark.skipif(not (V3 / "reference_v3.npz").exists(),
                                 reason="runs/v05/v3/reference_v3.npz not written yet (review_v05/v3_dev.py)")]
KERNEL = f"frozen:{DATA / 'minerva_error_kernel_v02.json'}"


def _load(script: str) -> object:
    spec = importlib.util.spec_from_file_location(script, ROOT / "scripts" / f"{script}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def ref() -> dict[str, np.ndarray]:
    with np.load(V3 / "reference_v3.npz") as f:
        return {k: f[k] for k in f.files}


@pytest.fixture(scope="module")
def real() -> Table:
    return _load("minerva_legacy_real_table").real_table(Path(V03B) / "runs")


@pytest.fixture(scope="module")
def dev(cfg_v21: Config) -> list[tuple[str, Table]]:
    mod = _load("minerva_legacy_injection_table")
    return [(f"{k}_{n}", mod.legacy_set(Path(V03B) / "runs", n, k, cfg_v21)) for n in mod.DEV_SETS for k in ("G", "R")]


@pytest.fixture(scope="module")
def cfg3(cfg_v3: Config) -> Config:
    return C.apply_kernel_spec(cfg_v3, KERNEL)


def _review_prior() -> EBPrior:
    d = json.loads((V3 / "prior_v3.json").read_text())
    return EBPrior(np.array(d["c_grid"]), np.array(d["mag_centers"]), np.array(d["area_centers"]), np.array(d["g"]),
                   float(d["kernel_mag"]), float(d["kernel_area"]), np.array(d["n_eff"]))


@pytest.fixture(scope="module")
def review_model(cfg3: Config, real: Table, model_v21: EBModel, ref: dict[str, np.ndarray]) -> EBModel:
    """The package model with the review's prior, beta and f_err."""
    beta = float(ref["beta"])
    prior = _review_prior()
    d, _ = build_inputs(real, cfg3, model_v21.growth, model_v21.noise, model_v21.zeta_k_crit, beta)
    prior.n_eff_kron_used = kron_used_n_eff(d, prior)
    kernel = ErrorKernel.load(DATA / "minerva_error_kernel_v02.json")
    return EBModel.build(cfg3, model_v21.growth, model_v21.noise, kernel, prior, None, beta, ref["f_err"])


def test_v3_totals_with_review_prior(review_model: EBModel, real: Table, dev: list[tuple[str, Table]],
                                     ref: dict[str, np.ndarray]) -> None:
    assert np.array_equal(np.asarray(real["det_id"]), ref["real_det_id"])
    out = review_model.apply(real)
    for col, key in (("total", "real_total"), ("total_err", "real_err"), ("c_mean", "real_c_mean")):
        np.testing.assert_allclose(out[col], ref[key], rtol=1e-12, atol=0, equal_nan=True, err_msg=col)
    assert int(np.sum(~np.isfinite(ref["real_total"]))) == 12          # the review prior's NaN cells
    for name, t in dev:
        s = prepare_set(t, review_model.config, review_model.noise, review_model.growth, name=name)
        assert np.array_equal(np.asarray(s.rows["trial"]), ref[f"dev_{name}_trial"])
        np.testing.assert_allclose(review_model.apply(s.rows)["total"], ref[f"dev_{name}_total"], rtol=1e-12, atol=0)


def test_v3_prior_fit_equals_review(cfg3: Config, real: Table, model_v21: EBModel, ref: dict[str, np.ndarray]) -> None:
    """Without the start floor the package fit is the review's: same NaN cells, equal g elsewhere (about 30 s)."""
    rp = _review_prior()
    nan_rows = np.isnan(rp.g).any(axis=(1, 2))
    assert nan_rows.sum() == 7
    d, _ = build_inputs(real, cfg3, model_v21.growth, model_v21.noise, model_v21.zeta_k_crit, float(ref["beta"]))
    kernel = ErrorKernel.load(DATA / "minerva_error_kernel_v02.json").with_gaussian_moments((0, 1))
    pc = cfg3.prior
    p = fit_prior(d, kernel, rp.c_grid, cfg3.method.f_sys, rp.mag_centers[~nan_rows], rp.area_centers, pc.kernel_mag,
                  pc.kernel_area_dex, pc.n_iter, em_init=pc.em_init, exclude_flat=pc.em_exclude_flat,
                  tol_gap=pc.tol_gap, start_floor=0.0)
    assert np.max(np.abs(p.g - rp.g[~nan_rows])) < 1e-12
    with pytest.raises(ValueError, match="not finite"):
        fit_prior(d, kernel, rp.c_grid, cfg3.method.f_sys, rp.mag_centers[:1], rp.area_centers, start_floor=0.0,
                  em_init="mag_marginal", exclude_flat=True)


def test_v3_f_err_equals_review(review_model: EBModel, dev: list[tuple[str, Table]]) -> None:
    cfg = review_model.config
    unit = EBModel.build(replace(cfg, errors=ErrorsConfig("none")), review_model.growth, review_model.noise,
                         ErrorKernel.load(DATA / "minerva_error_kernel_v02.json"), review_model.prior, None,
                         review_model.beta, None)
    sets = [prepare_set(t, cfg, unit.noise, unit.growth, name=n) for n, t in dev if n.startswith("R")]
    f, info = C.calibrate_f_err(unit, sets)
    review = json.loads((V3 / "f_err.json").read_text())
    np.testing.assert_allclose(f, review["f_err"], rtol=1e-12, atol=0)
    assert info["n"] == review["n_dev_R"]


def test_v3_calibrate_package_defaults(cfg3: Config, real: Table, dev: list[tuple[str, Table]], model_v21: EBModel,
                                       ref: dict[str, np.ndarray]) -> None:
    """The full package calibration (start floor 1e-12): finite everywhere, within 0.01 mag of the review."""
    cal = C.calibrate(cfg3, model_v21.noise, real, [t for n, t in dev if n[0] == "G"],
                      [t for n, t in dev if n[0] == "R"], growth=model_v21.growth,
                      set_names=[n for n, _ in dev if n[0] == "R"])
    assert cal.model.beta == float(ref["beta"])
    np.testing.assert_allclose(cal.model.f_err, ref["f_err"], rtol=1e-3)
    assert np.isfinite(cal.model.prior.g).all()
    out = cal.model.apply(real)
    tot = np.asarray(out["total"])
    assert np.isfinite(tot).all()
    ok = np.isfinite(ref["real_total"])
    dm = 2.5 * np.abs(np.log10(tot[ok] / ref["real_total"][ok]))
    assert dm.max() < 0.01 and np.median(dm) < 1e-9
    assert cal.report["kernel"]["tail_test"]["verdict"] in ("keep", "refit")
