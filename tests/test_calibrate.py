"""Calibration: kernel fit and tail test, beta rules, auto grids, f_err, the full chain on the golden rows,
and parity with the MINERVA study (slow: zeta_k_crit, kernel residuals and refit, beta 0.528, the v2.1 prior)."""
from __future__ import annotations

import importlib.util
import json
import os
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from astropy.table import Table, join
from conftest import DATA, ROOT

from abckron import calibrate as C
from abckron.config import BetaFitConfig, Config, ErrorsConfig
from abckron.inputs import use_aper_index
from abckron.model import EBModel, ErrorKernel, fit_kernel
from abckron.validate import ScoredSet

NEEDS_DATA = True          # uses the local MINERVA fixtures (conftest.HAVE_DATA)

V03B = os.environ.get("ABCKRON_MINERVA_V03B")
KERNEL = f"frozen:{DATA / 'minerva_error_kernel_v02.json'}"
slow_minerva = [pytest.mark.slow,
                pytest.mark.skipif(not V03B, reason="set ABCKRON_MINERVA_V03B to the v03b study directory")]


# ------------------------------------------------------------------------------------------------
# kernel
# ------------------------------------------------------------------------------------------------
def _mixture_draws(rng: np.random.Generator, n: int, pi: tuple, mu: tuple, s: tuple) -> np.ndarray:
    j = rng.choice(len(pi), n, p=pi)
    return np.asarray(mu)[j] + np.asarray(s)[j] * rng.normal(size=n)


def test_fit_kernel_recovers_moments_and_tails() -> None:
    rng = np.random.default_rng(3)
    n = 3000
    truth = ((0.8, 0.15, 0.05), (0.0, 1.5, 6.0), (1.0, 2.0, 5.0))
    w = _mixture_draws(rng, 9 * n, *truth)
    env = np.repeat(np.arange(3), 3 * n)
    rk = np.tile(np.repeat([4.0, 12.0, 20.0], n), 3)
    k = fit_kernel(w, rk, env, (0.0, 8.0, 16.0), n_comp=3, n_iter=500, min_n=100)
    mom = C.kernel_k5m_moments(k)
    pi, mu, s = (np.asarray(a) for a in truth)
    m_true = float(pi @ mu)
    sd_true = float(np.sqrt(pi @ (s**2 + mu**2) - m_true**2))
    assert np.allclose(mom["mean"], m_true, atol=0.1) and np.allclose(mom["sd"], sd_true, rtol=0.08)
    for t in C.TAIL_THRESHOLDS:
        pred = k.tail_probability(t)
        emp = np.mean(w > t)
        assert np.allclose(pred, emp, atol=4 * np.sqrt(emp / n) + 1e-3)
    assert np.all(np.diff(k.mu, axis=-1) >= 0)


def test_tail_probability_matches_sampling() -> None:
    k = ErrorKernel(np.array([[[0.9, 0.1]]] * 3), np.array([[[0.0, 4.0]]] * 3), np.array([[[1.0, 3.0]]] * 3),
                    np.array([0.0]))
    w = _mixture_draws(np.random.default_rng(1), 400_000, (0.9, 0.1), (0.0, 4.0), (1.0, 3.0))
    for t in (3.0, 10.0):
        p = k.tail_probability(t)[0, 0]
        assert np.mean(w > t) == pytest.approx(p, abs=4 * np.sqrt(p / w.size))     # binomial, 4 sigma


def _residual_table(w: np.ndarray) -> Table:
    n = w.size
    return Table({"w": w, "env": np.repeat(np.arange(3), n // 3), "size": np.zeros(n, int), "ok": np.ones(n, bool)})


def test_kernel_tail_test_verdicts() -> None:
    rng = np.random.default_rng(5)
    mix = ((0.8, 0.15, 0.05), (0.0, 1.5, 6.0), (1.0, 2.0, 5.0))
    k = ErrorKernel(np.tile(np.array(mix[0])[None, None], (3, 1, 1)), np.tile(np.array(mix[1])[None, None], (3, 1, 1)),
                    np.tile(np.array(mix[2])[None, None], (3, 1, 1)), np.array([0.0]))
    same = C.kernel_tail_test(_residual_table(_mixture_draws(rng, 6000, *mix)), k, 100)
    assert same["verdict"] == "keep" and same["max_abs_z"] < C.TAIL_Z_CRIT
    fat = C.kernel_tail_test(_residual_table(_mixture_draws(rng, 6000, (0.7, 0.15, 0.15), mix[1], mix[2])), k, 100)
    assert fat["verdict"] == "refit"
    sparse = C.kernel_tail_test(_residual_table(_mixture_draws(rng, 150, *mix)), k, 100)
    assert sparse["verdict"] == "untested" and all(c.get("sparse") for c in sparse["cells"])


def test_kernel_spec() -> None:
    cfg = Config()
    assert C.apply_kernel_spec(cfg, None) is cfg
    assert C.apply_kernel_spec(cfg, "fit").kernel.mode == "fit"
    k = C.apply_kernel_spec(cfg, "frozen:some/kernel.json").kernel
    assert k.mode == "frozen" and Path(k.path).is_absolute() and k.path.endswith("some/kernel.json")
    with pytest.raises(ValueError):
        C.apply_kernel_spec(cfg, "frozen")


# ------------------------------------------------------------------------------------------------
# beta, grids, f_err
# ------------------------------------------------------------------------------------------------
def _beta_catalog(beta: float, bimodal: bool, n: int = 40_000, seed: int = 11) -> tuple[np.ndarray, ...]:
    """lg A_iso = 3.4 - 0.3 (m - 23) - beta lg depth + scatter, at depths from a bimodal or a broad map."""
    rng = np.random.default_rng(seed)
    mag = rng.uniform(22.5, 27.0, n)
    depth = np.where(rng.random(n) < 0.6, rng.normal(0.46, 0.02, n), rng.normal(1.3, 0.15, n)) if bimodal \
        else 10 ** rng.uniform(-0.4, 0.3, n)
    lga = 3.4 - 0.3 * (mag - 23) - beta * np.log10(depth) + rng.normal(0, 0.15, n)
    snr = 10 ** (0.4 * (29 - mag)) / depth
    return lga, mag, depth, snr


@pytest.mark.parametrize("rule,bimodal", [("region_ratio", True), ("binned_slope", True), ("binned_slope", False)])
def test_beta_rules_recover_beta(rule: str, bimodal: bool) -> None:
    bf = BetaFitConfig(rule=rule)
    out = C.beta_rule(*_beta_catalog(0.6, bimodal), bf)
    assert out["beta"] == pytest.approx(0.6, abs=0.03)
    assert out["bins"]


def test_beta_rule_needs_depth_contrast() -> None:
    lga, mag, depth, snr = _beta_catalog(0.6, False)
    with pytest.raises(ValueError, match="depth"):
        C.beta_rule(lga, mag, np.full(depth.size, 0.9), snr, BetaFitConfig(rule="binned_slope"))
    with pytest.raises(ValueError, match="regions"):
        C.beta_rule(lga, mag, np.full(depth.size, 0.5), snr, BetaFitConfig(rule="region_ratio"))


def test_auto_centers() -> None:
    x = np.random.default_rng(2).uniform(20.3, 29.7, 100_000)
    c = C.auto_centers(x, 0.5)
    assert c[0] == 20.0 and c[-1] == 30.0 and np.allclose(np.diff(c), 0.5)


def test_weighted_quantile() -> None:
    x = np.arange(1.0, 11.0)
    assert C.weighted_quantile(x, np.ones(10), 0.68) == 7.0
    assert C.weighted_quantile(x, np.r_[np.ones(9), 100.0], 0.5) == 10.0


class _UnitModel:
    """Stand-in for an EBModel without inflation: returns stored totals and errors."""

    f_err = np.ones(4)

    def __init__(self, scale: dict[int, float]) -> None:
        self.scale = scale

    def apply(self, rows: Table) -> Table:
        cls = np.asarray(rows["cls_true"])
        err = np.ones(len(rows))
        tot = np.asarray(rows["t_ref"]) + np.vectorize(self.scale.get)(cls) * err * np.asarray(rows["z"])
        return Table({"total": tot, "total_err": err, "env": np.minimum(cls, 2), "flag_kron_dropped": cls == 3})


def test_g_rows_uses_every_sky_block() -> None:
    """Calibration takes the scored G rows of TRAIN and TEST blocks alike (2026-12-07; the study used TRAIN only)."""
    n = 8
    t = Table({"set": np.full(n, "G"), "split": np.array(["train", "test"] * 4),
               "detected": np.array([True] * 6 + [False] * 2), "preexisting": np.zeros(n, bool),
               "absorbed_match": np.zeros(n, bool), "depth": np.ones(n)})
    rows = C.g_rows([t, t])
    assert len(rows) == 12 and set(rows["split"]) == {"train", "test"}
    assert C.g_rows([]) is None
    with pytest.raises(ValueError, match="need G injections"):
        C.g_rows([Table({"set": ["R"], "split": ["train"], "detected": [True], "preexisting": [False],
                         "absorbed_match": [False], "depth": [1.0]})])


def test_f_err_recovers_scale() -> None:
    rng = np.random.default_rng(4)
    n = 40_000
    scale = {0: 1.0, 1: 1.5, 2: 2.5, 3: 0.8}
    cls = rng.integers(0, 4, n)
    rows = Table({"cls_true": cls, "t_ref": np.full(n, 100.0), "z": rng.normal(size=n)})
    s = ScoredSet("R_test", "R", rows, snr=np.full(n, 10.0), snr_true=np.full(n, np.nan), t_ref=np.full(n, 100.0),
                  w=np.ones(n), cls=np.full(n, "point"), block=np.zeros(n, int))
    f, info = C.calibrate_f_err(_UnitModel(scale), [s])
    assert np.allclose(f, [0.994 * scale[k] for k in range(4)], rtol=0.04)
    assert info["n"] == [int(np.sum(cls == k)) for k in range(4)]
    with pytest.raises(ValueError, match="R sets"):
        C.calibrate_f_err(_UnitModel(scale), [replace(s, kind="G")])


# ------------------------------------------------------------------------------------------------
# full chain on the golden rows (fast)
# ------------------------------------------------------------------------------------------------
def test_calibrate_v21_on_golden_rows(cfg_v21: Config, model_v21: EBModel, golden: Table,
                                      legacy: dict[str, np.ndarray], tmp_path: Path) -> None:
    """calibrate() with the frozen kernel on the 1,691 golden real rows equals the study's eb.fit_prior."""
    real = golden[legacy["prior_rows"]]
    cal = C.calibrate(C.apply_kernel_spec(cfg_v21, KERNEL), model_v21.noise, real, growth=model_v21.growth)
    assert np.max(np.abs(cal.model.prior.g - legacy["prior_g"])) < 1e-10
    assert cal.model.zeta_k_crit == model_v21.zeta_k_crit and cal.model.beta == 0.0
    assert np.array_equal(cal.model.kernel.pi, model_v21.kernel.pi)
    assert cal.report["zeta_k_crit_used"]["source"] == "config" and "tail_test" not in cal.report["kernel"]
    fit = cal.report["prior"]["fit"]                               # P3, P4: final duality gap and start floor recorded
    assert fit["gap_max"] >= fit["gap_median"] >= 0 and fit["start_floor"] == cfg_v21.prior.start_floor
    back = EBModel.load(cal.model.save(tmp_path / "m.json"))
    assert back.sha256() == cal.model.sha256()


def test_calibrate_v3_auto_grid(cfg_v3: Config, model_v21: EBModel, golden: Table,
                                legacy: dict[str, np.ndarray]) -> None:
    """v3 options with "auto" prior grids, a numeric beta and no inflation: a finite prior on the catalog range."""
    cfg = C.apply_kernel_spec(cfg_v3, KERNEL)
    cfg = replace(cfg, prior=replace(cfg.prior, beta=0.528, mag_centers="auto", area_centers_log10pix="auto"),
                  errors=ErrorsConfig("none"))
    real = golden[legacy["prior_rows"]]
    cal = C.calibrate(cfg, model_v21.noise, real, growth=model_v21.growth)
    p = cal.model.prior
    assert np.isfinite(p.g).all() and np.allclose(p.g.sum(-1), 1)
    assert p.mag_centers[0] % 0.5 == 0 and np.allclose(np.diff(p.mag_centers), 0.5)
    m = cal.model.apply(real)["m_u"]
    assert p.mag_centers[0] <= np.percentile(m, 0.1) and p.mag_centers[-1] >= np.percentile(m, 99.9)
    assert cal.model.kernel.pi[0, :, 1:].sum() == 0       # K5m: env 0 is one Gaussian
    with pytest.raises(ValueError, match="R injection"):
        C.calibrate(replace(cfg, errors=ErrorsConfig("calibrate")), model_v21.noise, real, growth=model_v21.growth)


def test_calibrate_cli_checks_inputs_first(tmp_path: Path) -> None:
    """Missing files or injections a "calibrate" value needs are reported before a run directory is made."""
    from abckron.cli import main
    noise, real = tmp_path / "n.json", tmp_path / "r.fits"
    args = ["calibrate", "-c", str(ROOT / "tests" / "configs" / "minerva_uds_lw_v3.toml"), "--noise", str(noise), "--real",
            str(real), "--runs", str(tmp_path / "runs")]
    assert main(args) == 2                                   # files missing
    noise.write_text("{}")
    real.write_text("")
    assert main(args) == 2                                   # v3: f_err needs R sets
    assert not (tmp_path / "runs").exists()


# ------------------------------------------------------------------------------------------------
# MINERVA study parity (slow)
# ------------------------------------------------------------------------------------------------
def _runs() -> Path:
    return Path(V03B) / "runs"


@pytest.fixture(scope="module")
def real_minerva() -> Table:
    spec = importlib.util.spec_from_file_location("minerva_legacy_real_table",
                                                  ROOT / "scripts" / "minerva_legacy_real_table.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.real_table(_runs())


@pytest.fixture(scope="module")
def g_train_v01() -> Table:
    """The study's v01 G set (zeta_crit.py and fit_kernel.py input), TRAIN rows with model fluxes (the study used its
    TRAIN blocks only; the package calibrates on every block)."""
    t = Table.read(_runs() / "v01" / "analysis" / "all_G.fits")
    t.convert_bytestring_to_unicode()
    t = join(t, Table.read(_runs() / "v02" / "model" / "model_G.fits"), keys="trial", join_type="left")
    for c in ("d_seg", "zown", "zamp_iso", "mfrac_iso2"):      # not measured in v01; not read by these steps
        t[c] = np.nan
    t["detected"] = np.asarray(t["detected"]) == 1
    t["preexisting"] = np.asarray(t["preexisting"]) == 1
    t["absorbed_match"] = False                                  # the v01 set predates the matching fix
    return C.g_rows([t[np.asarray(t["split"]).astype(str) == "train"]])


@pytest.mark.slow
@pytest.mark.skipif(not V03B, reason="set ABCKRON_MINERVA_V03B to the v03b study directory")
def test_zeta_k_crit_study(g_train_v01: Table, cfg_v21: Config, model_v21: EBModel) -> None:
    z = C.calibrate_zeta_k_crit(g_train_v01, cfg_v21, model_v21.growth, model_v21.noise)
    ref = json.loads((_runs() / "v02" / "zeta_crit.json").read_text())
    assert z["zeta_k_crit"] == ref["zeta_crit"] == model_v21.zeta_k_crit
    assert z["n_isolated"] == ref["n_isolated"]


@pytest.mark.slow
@pytest.mark.skipif(not V03B, reason="set ABCKRON_MINERVA_V03B to the v03b study directory")
def test_kernel_residuals_and_refit_study(g_train_v01: Table, cfg_v21: Config, model_v21: EBModel) -> None:
    """Residuals with the study's kernel-fit inputs (no Kron floor, no aperture cap) equal kernel_residuals.fits,
    and refitting that file reproduces the frozen error_kernel.json."""
    cfg = replace(cfg_v21, method=replace(cfg_v21.method, kron_floor_pix=0.0, max_aper_idx=5))
    t = g_train_v01[np.asarray(g_train_v01["model_ok"]) == 1]
    idx = use_aper_index(np.asarray(t["tnpix"], float), cfg.photometry.aperture_diameters_arcsec, 0.04)
    for j, c in enumerate(cfg.aperture_columns):
        t[f"model_{c}"] = np.where(idx == j, np.asarray(t["model_f_aper"], float), np.nan)
    res = C.kernel_residuals(t, cfg, model_v21.growth, model_v21.noise, model_v21.zeta_k_crit)
    kr = Table.read(_runs() / "v02" / "eb_v02" / "kernel_residuals.fits")
    assert np.array_equal(np.asarray(res["trial"]), np.asarray(kr["trial"]))
    np.testing.assert_allclose(res["w"], kr["w"], rtol=1e-12, atol=0)
    assert np.array_equal(res["env"], kr["env_class"])
    ok = (np.asarray(kr["sys_ratio"]) < 0.5) & np.isfinite(np.asarray(kr["w"]))
    assert np.array_equal(np.asarray(res["ok"]), ok)
    k = fit_kernel(np.asarray(kr["w"])[ok], np.asarray(kr["r_kron"])[ok], np.asarray(kr["env_class"])[ok].astype(int),
                   cfg.kernel.size_edges_pix, cfg.kernel.n_comp, cfg.kernel.n_iter, cfg.kernel.min_n)
    frozen = ErrorKernel.load(_runs() / "v02" / "eb_v02" / "error_kernel.json")
    for a in ("pi", "mu", "s"):
        assert np.max(np.abs(getattr(k, a) - getattr(frozen, a))) < 1e-8, a


@pytest.mark.slow
@pytest.mark.skipif(not V03B, reason="set ABCKRON_MINERVA_V03B to the v03b study directory")
def test_beta_region_ratio_minerva(real_minerva: Table, cfg_v3: Config, model_v21: EBModel) -> None:
    b = C.fit_beta(real_minerva, cfg_v3, model_v21.growth, model_v21.noise, model_v21.zeta_k_crit)
    review = json.loads((_runs() / "v05" / "review" / "robust" / "prior_depth.json").read_text())
    assert b["beta"] == review["beta_isodep"] == 0.528143289615492
    cfg = replace(cfg_v3, prior=replace(cfg_v3.prior, beta_fit=BetaFitConfig(rule="binned_slope")))
    b2 = C.fit_beta(real_minerva, cfg, model_v21.growth, model_v21.noise, model_v21.zeta_k_crit)
    assert 0.5 < b2["beta"] < 0.62          # review: robust binned-median fit 0.57 (other S/N and depth bins)


@pytest.mark.slow
@pytest.mark.skipif(not V03B, reason="set ABCKRON_MINERVA_V03B to the v03b study directory")
def test_calibrate_v21_reproduces_frozen_prior(real_minerva: Table, cfg_v21: Config, model_v21: EBModel,
                                               golden: Table) -> None:
    """calibrate() with the v2.1 config and the frozen kernel refits runs/v04/eb/prior_v21.json (about 40 s)."""
    cal = C.calibrate(C.apply_kernel_spec(cfg_v21, KERNEL), model_v21.noise, real_minerva, growth=model_v21.growth)
    frozen = json.loads((_runs() / "v04" / "eb" / "prior_v21.json").read_text())
    assert np.max(np.abs(cal.model.prior.g - np.array(frozen["g"]))) < 1e-8
    np.testing.assert_allclose(cal.model.prior.n_eff, np.array(frozen["n_eff"]), rtol=1e-12, atol=0)
    a, b = cal.model.apply(golden), model_v21.apply(golden)
    for col in ("total", "total_err", "c_mean"):
        np.testing.assert_allclose(a[col], b[col], rtol=1e-12, atol=0)

