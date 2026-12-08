"""EB inputs: v3 against the study functions, bug fixes B2 and B3, F_SYS and the halo area cap."""
from __future__ import annotations

import dataclasses

import numpy as np
import pytest
from astropy.table import Table
from conftest import max_rel

import abckron.model as model_module
from abckron.config import Config
from abckron.inputs import build_inputs
from abckron.model import EBModel, log_likelihood, posterior


def test_v3_inputs_match_study_composition(cfg_v3: Config, model_v21: EBModel, golden: Table,
                                           legacy: dict[str, np.ndarray]) -> None:
    beta = float(legacy["v3_beta"])
    d, fl = build_inputs(golden, cfg_v3, model_v21.growth, model_v21.noise, float(cfg_v3.method.zeta_k_crit), beta)
    for k in ("u", "su", "v", "sv", "rho", "f_aper", "mag", "lg_area", "r_kron", "zeta"):
        assert max_rel(getattr(d, k), legacy[f"v3_{k}"]) <= 1e-12, k
    for k in ("aper_idx", "env"):
        assert np.array_equal(getattr(d, k), legacy[f"v3_{k}"]), k
    assert np.array_equal(fl.flag_halo, legacy["v3_flag_halo"])
    assert np.array_equal(~d.kron_used, legacy["v3_sv"] > 1e5 * legacy["v3_su"])


def test_growth_curve_matches_study(model_v21: EBModel, legacy: dict[str, np.ndarray]) -> None:
    assert np.array_equal(model_v21.growth.r_pix, legacy["growth_r_pix"])
    assert np.array_equal(model_v21.growth.ee, legacy["growth_ee"])
    assert model_v21.growth.norm == float(legacy["growth_norm"])


def _rows(golden: Table, n: int = 40) -> Table:
    return Table(golden[:n], copy=True)


def test_nonfinite_kron_flux_gives_s_equal_u(model_v21: EBModel, golden: Table) -> None:
    """B3: a non-finite Kron flux gives a flat likelihood with rho = 0, so E[s | c] = u for every c."""
    t = _rows(golden)
    d0, _ = model_v21.inputs(t)
    i = int(np.flatnonzero(d0.kron_used & (np.abs(d0.rho) > 0.3))[0])
    t["f_auto_nofill"][i] = np.nan
    d, fl = model_v21.inputs(t)
    assert fl.flag_bad_kron[i] and not d.kron_used[i]
    assert d.rho[i] == 0.0 and d.v[i] == d.u[i] and d.sv[i] == 1e6 * d.su[i]
    di = d.take([i])
    _, s_mean, _ = log_likelihood(di, model_v21.kernel, model_v21.prior.c_grid, model_v21.f_sys)
    assert np.max(np.abs(s_mean - d.u[i])) < 2e-3 * d.su[i]
    post = posterior(di, model_v21.prior, model_v21.kernel, model_v21.f_sys)
    prior_mean_c = model_v21.prior.at(di.mag, di.lg_area)[0] @ model_v21.prior.c_grid
    assert abs(post["total"][0] / (d.u[i] * prior_mean_c) - 1) < 1e-3
    # the study code kept rho: then u counts twice and E[s | c] moves by of order su
    bug = dataclasses.replace(di, rho=d0.rho[[i]])
    _, s_bug, _ = log_likelihood(bug, model_v21.kernel, model_v21.prior.c_grid, model_v21.f_sys)
    assert np.max(np.abs(s_bug - d.u[i])) > 0.1 * d.su[i]


def test_depth_floor(cfg_v3: Config, model_v21: EBModel, golden: Table) -> None:
    """B2: v3 floors depth at 0.3 for su, sv and the area; v2.1 keeps the study behavior. Both flag it."""
    t = _rows(golden)
    t["depth"][0] = 0.0
    t["depth"][1] = 0.2
    with np.errstate(divide="ignore", invalid="ignore"):   # v2.1 keeps the study's division by depth = 0
        d21, f21 = model_v21.inputs(t)
    d3, f3 = build_inputs(t, cfg_v3, model_v21.growth, model_v21.noise, 1.8938012839175369, 0.528)
    t03 = Table(t, copy=True)
    t03["depth"][:2] = 0.3
    d03, _ = build_inputs(t03, cfg_v3, model_v21.growth, model_v21.noise, 1.8938012839175369, 0.528)
    assert d21.su[0] == 0.0
    assert np.all(d3.su[:2] > 0)
    for k in ("su", "sv", "v", "rho", "lg_area", "zeta", "mag", "env", "kron_used"):
        assert np.array_equal(getattr(d3, k)[:2], getattr(d03, k)[:2]), k
    assert f21.flag_depth[:2].all() and f3.flag_depth[:2].all()
    assert f3.depth_eff[0] == 0.3
    assert f3.depth_eff[2] == max(float(t["depth"][2]), 0.3)


def test_nan_depth(cfg_v3: Config, model_v21: EBModel, golden: Table) -> None:
    """A NaN depth takes the depth floor (as the review's v3_inputs) and keeps flag_depth; without a floor (v2.1)
    the total is NaN and the c quantiles are NaN too, not the lowest grid value."""
    t = _rows(golden)
    t["depth"][0] = np.nan
    t03 = Table(t, copy=True)
    t03["depth"][0] = 0.3
    d3, f3 = build_inputs(t, cfg_v3, model_v21.growth, model_v21.noise, 1.8938012839175369, 0.528)
    d03, _ = build_inputs(t03, cfg_v3, model_v21.growth, model_v21.noise, 1.8938012839175369, 0.528)
    for k in ("su", "sv", "lg_area", "zeta", "mag", "env", "kron_used"):
        assert np.array_equal(getattr(d3, k)[:1], getattr(d03, k)[:1]), k
    assert np.isfinite(d3.su[0]) and f3.flag_depth[0] and f3.depth_eff[0] == 0.3
    res = model_v21.apply(t)
    assert np.isnan(res["total"][0]) and np.isnan(res["c_16"][0]) and np.isnan(res["c_50"][0])
    assert np.isfinite(res["total"][1:]).all() and np.isfinite(res["c_50"][1:]).all()


def test_halo_area_cap_after_rescale(cfg_v3: Config, model_v21: EBModel, golden: Table) -> None:
    rows = golden[np.asarray(golden["exp_flag"]) & (np.asarray(golden["tnpix"]) > 300)][:5]
    t = Table(rows, copy=True)
    cap = np.log10(np.pi * 8.75**2)
    for depth, capped_after in ((1.5, True), (0.46, False)):
        t["depth"] = depth
        out = {}
        for mode in ("before_rescale", "after_rescale"):
            cfg = dataclasses.replace(cfg_v3, prior=dataclasses.replace(cfg_v3.prior, halo_area_cap=mode))
            d, fl = build_inputs(t, cfg, model_v21.growth, model_v21.noise, 1.89, 0.528)
            assert fl.flag_halo.all()
            out[mode] = d.lg_area
        np.testing.assert_allclose(out["before_rescale"], cap + 0.528 * np.log10(depth), rtol=0, atol=1e-12)
        np.testing.assert_allclose(out["after_rescale"], cap if capped_after else out["before_rescale"], rtol=0, atol=1e-12)


def test_f_sys_is_a_config_value(model_v21: EBModel, golden: Table) -> None:
    assert not hasattr(model_module, "F_SYS_U") and not hasattr(model_module, "F_SYS_V")
    cfg0 = dataclasses.replace(model_v21.config, method=dataclasses.replace(model_v21.config.method, f_sys=(0.0, 0.0)))
    m0 = dataclasses.replace(model_v21, config=cfg0)
    t = golden[:300]
    a, b = model_v21.apply(t), m0.apply(t)
    bright = np.asarray(a["u"] / a["su"]) > 50
    assert bright.sum() > 5
    assert np.all(b["total_err"][bright] < a["total_err"][bright])


def test_missing_columns_listed(model_v21: EBModel, golden: Table) -> None:
    t = golden[:5].copy()
    t.remove_columns(["zown", "f_d140"])
    with pytest.raises(KeyError, match="zown"):
        model_v21.apply(t)


def test_halo_aperture_cap_on_the_index(model_v21: EBModel, golden: Table) -> None:
    """B5: the study capped the isophotal area at the D070 circle, which selects D070 only by rounding."""
    from abckron.inputs import use_aper_index
    diams, cap = (0.20, 0.32, 0.48, 0.70, 1.00, 1.40), np.pi * 8.75**2
    assert use_aper_index(np.array([cap]), diams, 0.04)[0] == 3                  # 0.70 + 1.1e-16 arcsec
    assert use_aper_index(np.array([cap * (1 - 1e-15)]), diams, 0.04)[0] == 2    # one rounding step away
    cfg = model_v21.config
    open_cap = dataclasses.replace(cfg, method=dataclasses.replace(cfg.method, max_aper_idx=5))
    t = golden[np.asarray(golden["exp_flag"])]
    d, fl = build_inputs(t, open_cap, model_v21.growth, model_v21.noise, model_v21.zeta_k_crit, 0.0)
    idx_use = use_aper_index(np.asarray(t["tnpix"]), diams, 0.04)
    assert fl.flag_halo.all()
    assert np.array_equal(d.aper_idx, np.minimum(idx_use, cfg.method.halo_cap_idx))
    assert (idx_use > 3).any()


def test_v212_switch_acts_at_every_snr(model_v21: EBModel, golden: Table) -> None:
    """v2.1.2: crowded sources lose the Kron measurement at every S/N (switch_max_snr = inf); v2.1.1 keeps it from
    u/su = 20 up. Sources the switch does not call crowded are unchanged."""
    m = model_v21
    cfg212 = dataclasses.replace(m.config, method=dataclasses.replace(m.config.method, switch_max_snr=float("inf")))
    d1, f1 = build_inputs(golden, m.config, m.growth, m.noise, m.zeta_k_crit, 0.0)
    d2, f2 = build_inputs(golden, cfg212, m.growth, m.noise, m.zeta_k_crit, 0.0)
    snr = d1.u / d1.su
    bright_crowded = f1.flag_crowded & (snr >= 20) & ~f1.flag_halo & ~f1.flag_bad_kron
    assert bright_crowded.sum() > 0
    assert np.all(d1.kron_used[bright_crowded]) and not np.any(d2.kron_used[bright_crowded])
    assert np.array_equal(d1.kron_used[~f1.flag_crowded], d2.kron_used[~f1.flag_crowded])


def test_isolated_class_distance_is_a_config_value() -> None:
    """[method] env_isolated_nn_rk: nearest detection at 2.5 R_K is isolated with 2 (v2.1.2), mild with 3 (v2.1.1)."""
    from abckron.inputs import env_class
    mf, nn, rk = np.zeros(3), np.array([2.5, 3.5, 1.2]) * 4.0, np.full(3, 4.0)
    assert env_class(mf, nn, rk, 2.0).tolist() == [0, 0, 2]
    assert env_class(mf, nn, rk, 3.0).tolist() == [1, 0, 2]


def test_aperture_cap_only_below_max_aper_snr(model_v21: EBModel, golden: Table) -> None:
    """[method] max_aper_snr: the D048 cap applies only to rows whose S/N in the uncapped use_aper is below it."""
    from abckron.inputs import use_aper_index
    m = model_v21
    cfg = dataclasses.replace(m.config, method=dataclasses.replace(m.config.method, max_aper_snr=20.0))
    d1, _ = build_inputs(golden, m.config, m.growth, m.noise, m.zeta_k_crit, 0.0)
    d2, f2 = build_inputs(golden, cfg, m.growth, m.noise, m.zeta_k_crit, 0.0)
    use = use_aper_index(np.asarray(golden["tnpix"], float), cfg.photometry.aperture_diameters_arcsec,
                         cfg.field.pixel_scale_arcsec)
    big = (use > cfg.method.max_aper_idx) & ~f2.flag_halo
    assert big.sum() > 0 and np.all(d1.aper_idx[big] == cfg.method.max_aper_idx)
    kept = big & (d2.aper_idx == use)
    capped = big & (d2.aper_idx == cfg.method.max_aper_idx)
    assert kept.sum() > 0 and capped.sum() > 0 and np.all(kept | capped | ~big)
    rest = ~big & ~f2.flag_halo                 # halo rows (capped at D070 first) also keep D070 when bright
    assert np.array_equal(d1.aper_idx[rest], d2.aper_idx[rest])


def test_iso_reference_aperture_follows_r_iso(cfg_v01, measured_v01):
    """ref_aper_iso_div > 0: radius r_iso / div (clipped to the grid, halo rows capped), flux interpolated in log r;
    scope "crowded" changes only crowded rows; div = 0 leaves the inputs unchanged."""
    from abckron.inputs import flux_at_radius, iso_reference

    model = EBModel.load(MODEL_V01)
    base, fb = build_inputs(measured_v01, cfg_v01, model.growth, model.noise, model.zeta_k_crit, 0.0)
    radii = cfg_v01.aperture_radii_pix
    fap = np.stack([np.asarray(measured_v01[c], float) for c in cfg_v01.aperture_columns], 1)
    assert np.allclose(flux_at_radius(fap, radii, np.full(len(fap), radii[3])), fap[:, 3])
    iso = dataclasses.replace(cfg_v01, method=dataclasses.replace(cfg_v01.method, ref_aper_iso_div=1.2))
    d, f = build_inputs(measured_v01, iso, model.growth, model.noise, model.zeta_k_crit, 0.0)
    rows, r = iso_reference(np.asarray(measured_v01["tnpix"], float), iso, f.flag_halo, f.flag_crowded)
    assert rows.all()
    expect = np.clip(np.sqrt(np.asarray(measured_v01["tnpix"], float) / np.pi) / 1.2, radii[0], radii[-1])
    expect = np.where(f.flag_halo, np.minimum(expect, radii[cfg_v01.method.halo_cap_idx]), expect)
    assert np.allclose(r, expect)
    ok = np.isfinite(d.u)
    assert np.allclose(d.f_aper[ok], flux_at_radius(fap, radii, r)[ok])
    crowd = dataclasses.replace(iso, method=dataclasses.replace(iso.method, ref_aper_iso_scope="crowded"))
    dc, fc = build_inputs(measured_v01, crowd, model.growth, model.noise, model.zeta_k_crit, 0.0)
    same = ~fc.flag_crowded
    assert np.array_equal(dc.f_aper[same], base.f_aper[same], equal_nan=True)
    assert not np.array_equal(dc.f_aper[fc.flag_crowded], base.f_aper[fc.flag_crowded], equal_nan=True)


def test_iso_reference_aperture_follows_r_iso(model_v21: EBModel, golden: Table) -> None:
    """[method] ref_aper_iso_div > 0: radius r_iso / div (clipped to the grid, halo rows capped), flux interpolated
    in log r; scope "crowded" changes only crowded rows; the default (0) leaves the inputs unchanged."""
    from abckron.inputs import flux_at_radius, iso_reference
    m = model_v21
    cfg = m.config
    radii = cfg.aperture_radii_pix
    fap = np.stack([np.asarray(golden[c], float) for c in cfg.aperture_columns], 1)
    assert np.allclose(flux_at_radius(fap, radii, np.full(len(fap), radii[3])), fap[:, 3], equal_nan=True)
    base, _ = build_inputs(golden, cfg, m.growth, m.noise, m.zeta_k_crit, 0.0)
    iso = dataclasses.replace(cfg, method=dataclasses.replace(cfg.method, ref_aper_iso_div=1.2))
    d, f = build_inputs(golden, iso, m.growth, m.noise, m.zeta_k_crit, 0.0)
    rows, r = iso_reference(np.asarray(golden["tnpix"], float), iso, f.flag_halo, f.flag_crowded)
    assert rows.all()
    expect = np.clip(np.sqrt(np.asarray(golden["tnpix"], float) / np.pi) / 1.2, radii[0], radii[-1])
    expect = np.where(f.flag_halo, np.minimum(expect, radii[cfg.method.halo_cap_idx]), expect)
    assert np.allclose(r, expect)
    assert np.allclose(d.f_aper, flux_at_radius(fap, radii, r), equal_nan=True)
    crowd = dataclasses.replace(iso, method=dataclasses.replace(iso.method, ref_aper_iso_scope="crowded"))
    dc, fc = build_inputs(golden, crowd, m.growth, m.noise, m.zeta_k_crit, 0.0)
    assert np.array_equal(dc.f_aper[~fc.flag_crowded], base.f_aper[~fc.flag_crowded], equal_nan=True)
    assert fc.flag_crowded.any() and not np.array_equal(dc.f_aper[fc.flag_crowded], base.f_aper[fc.flag_crowded])
