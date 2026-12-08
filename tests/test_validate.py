"""Validation: failure-rate definitions, closure weights, references, paired bootstrap; and the v2.1 dev-set
baseline of the review (slow, MINERVA study data)."""
from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path

import numpy as np
import pytest
from astropy.table import Table, join
from conftest import ROOT

from abckron.config import ClosureParams, Config, InjectConfig, RDesignConfig, ValidateConfig
from abckron.inject.design import make_design
from abckron.model import EBModel
from abckron.validate import (ScoredSet, closure_search, closure_weights, paired_bootstrap, paired_counts, prepare_set,
                             pull_stats, reference_totals, score_totals, validate_sets)

V03B = os.environ.get("ABCKRON_MINERVA_V03B")
VCFG = ValidateConfig()


def _set(dm: np.ndarray, snr: np.ndarray, cls: np.ndarray, w: np.ndarray | None = None, block: np.ndarray | None = None,
         kind: str = "G") -> tuple[ScoredSet, np.ndarray]:
    """A scored set with t_ref = 100 and the totals that give the requested dm (NaN dm: non-positive total)."""
    n = dm.size
    t_ref = np.full(n, 100.0)
    tot = np.where(np.isfinite(dm), t_ref * 10 ** (-0.4 * np.nan_to_num(dm)), -1.0)
    s = ScoredSet("s", kind, Table({"trial": np.arange(n)}), snr.astype(float), np.full(n, np.nan), t_ref,
                  np.ones(n) if w is None else w, cls, np.zeros(n, int) if block is None else block)
    return s, tot


def test_score_totals_definitions() -> None:
    dm = np.array([-2.0, -1.0, 0.1, 0.8, 0.0, -0.8, 0.0, 0.0, np.nan, 0.0])
    snr = np.array([6, 6, 8, 25, 25, 25, 60, 120, 6, 3])
    cls = np.array(["point", "compact", "large", "intermediate", "point", "point", "large", "compact", "large",
                    "point"])
    w = np.array([1, 1, 1, 1, 1, 2, 1, 1, 1, 1], float)
    s, tot = _set(dm, snr, cls, w)
    r = score_totals([s], [tot], VCFG)
    m5 = snr >= 5                                     # 9 rows, weight 10
    assert r["b4_5"] == pytest.approx(100 * 1 / 10)
    assert r["b2_5"] == pytest.approx(100 * (1 + 1 + 2) / 10)
    assert r["f2_5"] == pytest.approx(100 * (1 + 1) / 10)          # dm 0.8 and the non-positive total
    assert r["b2_20"] == pytest.approx(100 * 2 / 6) and r["f2_20"] == pytest.approx(100 * 1 / 6)
    assert r["b2_pc_5"] == pytest.approx(100 * (1 + 1 + 2) / 6) and r["f2_ext_5"] == pytest.approx(100 * 2 / 4)
    assert r["b2_bin5"] == pytest.approx(100 * 2 / 3) and r["f2_bin5"] == pytest.approx(100 / 3)
    assert r["b2_bin20"] == pytest.approx(100 * 2 / 4) and r["n_wild_5"] == 1
    assert "med_bin5" not in r and r["w_bin5"] == pytest.approx(w[m5 & (snr < 7)].sum())


def test_median_and_mad0() -> None:
    rng = np.random.default_rng(3)
    dm = rng.normal(0.1, 0.2, 4000)
    s, tot = _set(dm, np.full(dm.size, 6.0), np.full(dm.size, "point"))
    r = score_totals([s], [tot], VCFG)
    assert r["med_bin5"] == pytest.approx(0.1, abs=0.02)
    assert r["nmad_bin5"] == pytest.approx(0.2, abs=0.02)
    assert r["mad0_bin5"] == pytest.approx(1.4826 * np.median(np.abs(dm)), rel=1e-3)


def test_closure_weights_identity_and_points() -> None:
    """Target equal to the proposal gives unit weights; points get f_point / point_frac."""
    d = RDesignConfig()
    t = make_design("R", 3000, 2, np.ones((400, 400), np.uint8), InjectConfig(stamp_half_pix=40, edge_margin_pix=50))
    mag, re = np.asarray(t["mag_total"]), np.asarray(t["re_arcsec"])
    point = np.asarray(t["kind"]) == "point"
    same = ClosureParams(d.count_slope, d.re_at_pivot_arcsec, d.re_scatter_dex, d.point_frac)
    np.testing.assert_allclose(closure_weights(mag, re, point, same, d)[~point], 1.0, rtol=1e-10)
    w = closure_weights(mag, re, point, ClosureParams(), d)
    np.testing.assert_allclose(w[point], 0.03 / 0.07, rtol=1e-12)


def test_closure_search_recovers_the_target() -> None:
    """Real catalog = the R proposal resampled with known closure weights; the grid search finds them."""
    rng = np.random.default_rng(5)
    d = RDesignConfig()
    t = make_design("R", 12000, 9, np.ones((600, 600), np.uint8), InjectConfig(stamp_half_pix=40, edge_margin_pix=50))
    mag, re = np.asarray(t["mag_total"]), np.asarray(t["re_arcsec"])
    point = np.asarray(t["kind"]) == "point"
    snr = 5 * 10 ** (-0.4 * (mag - 30))
    a = 1.0 + 12.0 * re
    tc = 1.0 + 3.0 * re
    truth = ClosureParams(0.3, 0.1, 0.25, 0.03)
    p = closure_weights(mag, re, point, truth, d)
    pick = rng.choice(mag.size, 12000, p=p / p.sum())
    _, info = closure_search(mag, re, point, snr, a, tc, snr[pick], a[pick], tc[pick], VCFG.closure_grid, d)
    assert info["best"] == {"alpha": 0.3, "r27_arcsec": 0.1, "sigma_dex": 0.25, "f_point": 0.03}


def test_reference_identities(cfg_v21: Config) -> None:
    """Noise-free fluxes give the truth reference for all three references, at any aperture."""
    n = 5
    rows = Table({"true_total_njy": np.full(n, 200.0)})
    rng = np.random.default_rng(1)
    for c in cfg_v21.aperture_columns:
        fm, ft = rng.uniform(10, 100, n), rng.uniform(10, 100, n)
        rows[c], rows[f"model_{c}"] = fm, fm
        rows[f"model_true_{c}"], rows[f"noisy_true_{c}"] = ft, ft
    s = ScoredSet("s", "G", rows, np.ones(n), np.ones(n), np.full(n, 200 / 0.95), np.ones(n), np.full(n, "point"),
                  np.zeros(n, int))
    idx = np.array([0, 1, 2, 3, 5])
    np.testing.assert_allclose(reference_totals(s, "ideal", idx, cfg_v21, 0.95), 200 / 0.95, rtol=1e-14)
    np.testing.assert_allclose(reference_totals(s, "ref_true", idx, cfg_v21, 0.95), 200 / 0.95, rtol=1e-14)
    tc = reference_totals(s, "ideal_tc", idx, cfg_v21, 0.95)
    jj = np.arange(n)
    f = np.stack([rows[c] for c in cfg_v21.aperture_columns], 1)[jj, idx]
    ft = np.stack([rows[f"model_true_{c}"] for c in cfg_v21.aperture_columns], 1)[jj, idx]
    np.testing.assert_allclose(tc, f * 200 / ft / 0.95, rtol=1e-14)


def test_paired_bootstrap_and_counts() -> None:
    rng = np.random.default_rng(2)
    n = 3000
    dm = rng.normal(0, 0.3, n)
    snr = rng.uniform(5, 200, n)
    cls = rng.choice(["point", "compact", "intermediate", "large"], n)
    block = rng.integers(0, 25, n)
    s, ta = _set(dm, snr, cls, block=block)
    tb = ta.copy()
    tb[:300] *= 10 ** (0.4 * 1.0)                    # 300 rows made 2.5x brighter in B
    same = paired_bootstrap([s], [ta], [ta], VCFG, n_boot=50)
    assert all(v["diff"] == 0 and v["lo"] == 0 and v["hi"] == 0 for v in same.values())
    res = paired_bootstrap([s], [ta], [tb], VCFG, n_boot=200)
    assert res["b2_5"]["diff"] > 5 and res["b2_5"]["lo"] > 0 and res["b2_5"]["a"] < res["b2_5"]["b"]
    assert res["med_bin20"]["hi"] < 0
    cnt = paired_counts([s], [ta], [tb], VCFG)
    assert cnt["b2_5"]["fixed"] == 0
    assert cnt["b2_5"]["new"] + cnt["b2_5"]["both"] == np.sum(dm[:300] - 1.0 < -0.75) + np.sum(dm[300:] < -0.75)


def test_pull_stats() -> None:
    rng = np.random.default_rng(4)
    n = 20000
    s, _ = _set(np.zeros(n), np.full(n, 30.0), np.full(n, "point"))
    err = np.full(n, 5.0)
    tot = s.t_ref + err * rng.normal(size=n)
    r = pull_stats([s], [tot], [err], VCFG)
    assert r["within1_all_5"] == pytest.approx(68.27, abs=1.5)
    assert r["within2_point+compact_20"] == pytest.approx(95.45, abs=1)


# ------------------------------------------------------------------------------------------------
# MINERVA development sets (slow; needs the study data)
# ------------------------------------------------------------------------------------------------
@pytest.fixture(scope="module")
def dev_tables() -> list[tuple[str, Table]]:
    spec = importlib.util.spec_from_file_location("minerva_legacy_injection_table",
                                                  ROOT / "scripts" / "minerva_legacy_injection_table.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    from abckron.config import load_config
    cfg = load_config(ROOT / "tests" / "configs" / "minerva_uds_lw_v21.toml")
    runs = Path(V03B) / "runs"
    return [(f"{kind}_{name}", mod.legacy_set(runs, name, kind, cfg)) for name in mod.DEV_SETS for kind in ("G", "R")]


slow_minerva = [pytest.mark.slow,
                pytest.mark.skipif(not V03B, reason="set ABCKRON_MINERVA_V03B to the v03b study directory")]


@pytest.mark.parametrize("_", [0], ids=["dev6"])
@pytest.mark.slow
@pytest.mark.skipif(not V03B, reason="set ABCKRON_MINERVA_V03B to the v03b study directory")
def test_baseline_v21_reproduced(_: int, dev_tables: list[tuple[str, Table]], model_v21: EBModel,
                                 cfg_v21: Config) -> None:
    """The package scores v2.1 on the six dev sets exactly as runs/v05/review/baseline_v21.json; its closure
    weights equal the study's, and its references at the uncapped use_aper equal the review's (verify_r1adv)."""
    runs = Path(V03B) / "runs"
    sets = [prepare_set(t, cfg_v21, model_v21.noise, model_v21.growth, name=n) for n, t in dev_tables]
    assert [len(s.rows) for s in sets] == [7404, 2841, 7290, 2716, 7331, 2890]
    r = score_totals(sets, [np.asarray(model_v21.apply(s.rows)["total"], float) for s in sets], cfg_v21.validate)
    base = json.loads((runs / "v05" / "review" / "baseline_v21.json").read_text())
    for k, v in base.items():
        assert r[k] == pytest.approx(v, rel=1e-12, abs=0), k
    for s in sets:
        if s.kind == "R":
            sc = Table.read(runs / "v03" / f"analysis_{s.name.split('_')[1]}" / "scored_R.fits")
            j = join(Table({"trial": s.rows["trial"], "w": s.w}), sc["trial", "w_closure"], keys="trial")
            assert len(j) == len(s.rows)
            np.testing.assert_allclose(j["w"], j["w_closure"], rtol=1e-12, atol=0)
    from abckron.inputs import use_aper_index
    review = json.loads((runs / "v05" / "review" / "verify_r1adv" / "verify_r1_summary.json").read_text())["score_all"]
    for which in ("ideal", "ideal_tc", "ref_true"):
        tots = [reference_totals(s, which, use_aper_index(np.asarray(s.rows["tnpix"], float),
                                                          cfg_v21.photometry.aperture_diameters_arcsec, 0.04),
                                 cfg_v21, model_v21.growth.norm) for s in sets]
        rr = score_totals(sets, tots, cfg_v21.validate)
        for k, v in review[which].items():
            assert rr[k] == pytest.approx(v, rel=1e-9, abs=1e-12), (which, k)


@pytest.mark.slow
@pytest.mark.skipif(not V03B, reason="set ABCKRON_MINERVA_V03B to the v03b study directory")
def test_validate_sets_dev(dev_tables: list[tuple[str, Table]], cfg_v21: Config, tmp_path: Path) -> None:
    """validate_sets on the six dev tables: the pooled v2.1 scores and a model paired with itself."""
    paths = []
    for name, t in dev_tables:
        p = tmp_path / f"{name}.fits"
        t.write(p)
        paths.append(p)
    model = ROOT / "tests" / "data" / "minerva_v21_ebmodel.json"
    report, binned = validate_sets(cfg_v21, [model, model], paths, n_boot=100)
    base = json.loads((Path(V03B) / "runs" / "v05" / "review" / "baseline_v21.json").read_text())
    assert report["scores"]["model0"]["pooled"]["b4_5"] == pytest.approx(base["b4_5"], rel=1e-12)
    assert report["paired"]["bootstrap"]["f2_5"]["hi"] == 0
    assert {"G", "R", "pooled_true_snr"} <= set(report["scores"]["model0"])
    assert len(binned) > 100


@pytest.mark.slow
@pytest.mark.skipif(not V03B, reason="set ABCKRON_MINERVA_V03B to the v03b study directory")
def test_closure_fit_reproduces_study(model_v21: EBModel, cfg_v21: Config) -> None:
    """The grid search on the study's v01 R set and real catalog observables gives runs/v01/analysis/closure.json
    (parameters and distance) and the study's weights."""
    from abckron.compare import offset_growth_curve
    v01 = Path(V03B) / "runs" / "v01"
    tr = Table.read(v01 / "analysis" / "all_R.fits")
    sc = Table.read(v01 / "analysis" / "scored_R.fits")
    real = Table.read(v01 / "eb" / "real_eb_kernel.fits")
    tr = tr[(tr["detected"] == 1) & (tr["preexisting"] != 1) & np.isfinite(np.asarray(tr["depth"], float))]
    assert np.array_equal(np.asarray(tr["trial"]), np.asarray(sc["trial"]))
    ee = offset_growth_curve(Path(V03B).parent / "v03" / "prepared" / "v01" / "matched_psf.fits", model_v21.growth.norm)
    r = cfg_v21.aperture_radii_pix
    ridx = np.asarray(real["aper_idx"])
    sig = model_v21.noise.sig(r)[ridx] * np.asarray(real["depth"], float)
    real_snr = np.asarray(real["prod_f_aper"], float) / sig
    real_tc = np.asarray(real["prod_tot_cor"], float) * ee(r[ridx])
    inj_tc = np.asarray(sc["prod_tot_cor"], float) / np.asarray(sc["prod_floor"], float)
    point = np.asarray(tr["kind"]).astype(str) == "point"
    w, info = closure_search(np.asarray(tr["mag_total"], float), np.asarray(tr["re_arcsec"], float), point,
                             np.asarray(sc["snr_prod"], float), np.asarray(tr["a"], float), inj_tc, real_snr,
                             np.asarray(real["a"], float), real_tc, cfg_v21.validate.closure_grid, cfg_v21.inject.R)
    ref = json.loads((v01 / "analysis" / "closure.json").read_text())
    assert info["best"] == {"alpha": ref["best"]["alpha"], "r27_arcsec": ref["best"]["r27"],
                            "sigma_dex": ref["best"]["sigma_dex"], "f_point": ref["best"]["f_point"]}
    assert info["distance"] == pytest.approx(ref["distance"], rel=1e-12)
    np.testing.assert_allclose(w, np.asarray(sc["w_closure"], float), rtol=1e-12, atol=0)


def test_closure_weights_order_one_for_other_alpha() -> None:
    """alpha != count slope must not give weights of order 10**(0.1 m) (pooled rates would be R only)."""
    m = np.linspace(22.0, 31.0, 50)
    w = closure_weights(m, np.full(m.size, 0.15), np.zeros(m.size, bool), ClosureParams(0.35, 0.15, 0.35, 0.07), RDesignConfig())
    assert 0.1 < np.median(w) < 10
