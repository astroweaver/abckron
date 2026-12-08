"""abckron.completeness: weights against the R proposal, the magnitude distribution, and binned completeness."""
from __future__ import annotations

import numpy as np
import pytest
from astropy.table import Table

from abckron.completeness import MagnitudeLF, SizePrior, completeness_table, prior_weights
from abckron.config import Config


def _design_table(n: int = 40000, seed: int = 1) -> Table:
    cfg = Config()
    d = cfg.inject.R
    rng = np.random.default_rng(seed)
    k = d.count_slope * np.log(10)                     # counts 10**(count_slope m): inverse CDF on [24, 30]
    m = 24 + np.log1p(rng.random(n) * np.expm1(6 * k)) / k
    re = d.re_at_pivot_arcsec * 10 ** (d.re_mag_slope * (m - d.re_pivot_mag) + rng.normal(0, d.re_scatter_dex, n))
    kind = np.where(rng.random(n) < d.point_frac, "point", "sersic")
    return Table({"mag_total": m, "re_arcsec": re, "kind": kind})


def test_weights_are_one_for_the_design_population() -> None:
    cfg = Config()
    d = cfg.inject.R
    t = _design_table()
    w = prior_weights(t, cfg, SizePrior(d.re_at_pivot_arcsec, d.re_scatter_dex, d.point_frac))
    assert np.allclose(w, 1.0)


def test_weights_reproduce_a_smaller_size_distribution() -> None:
    cfg = Config()
    t = _design_table(200000)
    prior = SizePrior(0.06, 0.25, 0.0, l_power=0.5)
    w = prior_weights(t, cfg, prior)
    m, re = np.asarray(t["mag_total"]), np.asarray(t["re_arcsec"])
    s = (m > 26.9) & (m < 27.1)
    z = np.log10(re[s])
    med = np.average(z, weights=w[s])
    sd = np.sqrt(np.average((z - med) ** 2, weights=w[s]))
    assert med == pytest.approx(np.log10(0.06), abs=0.02) and sd == pytest.approx(0.25, abs=0.02)


def test_lf_weights_follow_phi() -> None:
    cfg = Config()
    t = _design_table(200000)
    lf = MagnitudeLF.parse("schechter:27.0,-2.0")
    w = prior_weights(t, cfg, SizePrior(0.15, 0.35, 0.07), lf)
    m = np.asarray(t["mag_total"])
    h, e = np.histogram(m, bins=np.arange(24, 30.01, 0.5), weights=w)
    model = np.array([lf.phi(0.5 * (a + b)) for a, b in zip(e[:-1], e[1:])])
    assert np.allclose(h / h.sum(), model / model.sum(), rtol=0.08, atol=1e-3)


def test_completeness_table_bins_a_step(monkeypatch: pytest.MonkeyPatch) -> None:
    import abckron.completeness as C
    cfg = Config()
    t = _design_table(20000)
    t["true_depth"] = np.random.default_rng(2).uniform(0.5, 1.5, len(t))
    monkeypatch.setattr(C, "catalog_snr", lambda table, cfg, noise: np.where(np.asarray(table["mag_total"]) < 27.0, 10.0, 0.0))
    out = completeness_table([t], cfg, None, SizePrior(0.15, 0.35, 0.07), mag_edges=(25.0, 26.0, 27.0, 28.0))
    allrows = out[out["depth_lo"] == out["depth_lo"].min()][:3]
    assert list(allrows["completeness"]) == [1.0, 1.0, 0.0]
    assert set(np.round(out["n_eff"]).astype(int)) and len(out) == 3 * 4


def test_transfer_matrix_rows_sum_to_completeness() -> None:
    from abckron.completeness import InjectionSample
    cfg = Config()
    t = _design_table(20000, seed=4)
    m = np.asarray(t["mag_total"])
    t["snr"] = np.where(m < 28.0, 10.0, 1.0)
    t["m_obs_abc_kron"] = m + np.random.default_rng(5).normal(0, 0.1, m.size)
    t["true_depth"] = 1.0
    s = InjectionSample(cfg, t)
    edges = np.arange(25.0, 29.01, 0.5)
    T, n_eff = s.transfer_matrix(SizePrior(0.15, 0.35, 0.07), edges, np.arange(24.0, 30.01, 0.25))
    assert np.allclose(T.sum(1), [1, 1, 1, 1, 1, 1, 0, 0], atol=0.02)
    assert np.all(n_eff > 100)
