"""NPMLE prior fit: study equivalence (v2.1) and the v3 options (B7, B8)."""
from __future__ import annotations

import numpy as np
from astropy.table import Table

from abckron.constants import default_c_grid
from abckron.inputs import EBData
from abckron.model import EBModel, ErrorKernel, _em, fit_prior, kron_used_n_eff, kron_used_support


def test_fit_prior_matches_study(model_v21: EBModel, golden: Table, legacy: dict[str, np.ndarray]) -> None:
    d, _ = model_v21.inputs(golden[legacy["prior_rows"]])
    pr = fit_prior(d, model_v21.kernel, model_v21.prior.c_grid, model_v21.f_sys, legacy["prior_mag_centers"],
                   legacy["prior_area_centers"], 0.4, 0.15, 250)
    assert np.max(np.abs(pr.g - legacy["prior_g"])) < 1e-10
    np.testing.assert_allclose(pr.n_eff, legacy["prior_n_eff"], rtol=1e-12, atol=0)
    assert np.array_equal(pr.n_eff_kron_used, kron_used_n_eff(d, pr))


def _synthetic(seed: int = 7) -> EBData:
    """Kron-used rows at lg A 1-2 with c around 1.5; Kron-dropped (flat) rows at lg A 3-3.5."""
    rng = np.random.default_rng(seed)
    n = 3000
    used = np.arange(n) < 2000
    mag = rng.uniform(24, 28, n)
    lga = np.where(used, rng.uniform(1.0, 2.0, n), rng.uniform(3.0, 3.5, n))
    s = 10 ** (-0.4 * (mag - 31.4))
    c = np.exp(rng.normal(np.log(1.5), 0.15, n))
    su = np.full(n, 3.0)
    sv = np.full(n, 6.0)
    u = s + su * rng.normal(size=n)
    v = np.where(used, c * s + sv * rng.normal(size=n), u)
    sv = np.where(used, sv, 1e6 * su)
    z = np.zeros(n)
    return EBData(u=u, su=su, v=v, sv=sv, rho=z, f_aper=u, aper_idx=z.astype(int), mag=mag, env=z.astype(int),
                  lg_area=lga, r_kron=np.full(n, 3.0), kron_used=used, zeta=z)


def test_mag_marginal_start_and_flat_rows_excluded() -> None:
    d = _synthetic()
    cg, k = default_c_grid(), ErrorKernel.gaussian()
    kw = dict(mag_centers=np.array([25.0, 26.0, 27.0]), area_centers=np.array([1.5, 3.25]), kernel_mag=0.4,
              kernel_area=0.15, n_iter=250)
    p21 = fit_prior(d, k, cg, (0.0, 0.0), **kw)
    p3 = fit_prior(d, k, cg, (0.0, 0.0), em_init="mag_marginal", exclude_flat=True, **kw)
    ec21, ec3 = p21.g @ cg, p3.g @ cg
    # cells with only flat rows: v2.1 stays at the uniform start (E[c] = 12.5), v3 takes g(c | m)
    assert np.all(np.abs(ec21[:, 1] - cg.mean()) < 0.05)
    assert np.all(np.abs(ec3[:, 1] - 1.5) < 0.2)
    assert np.all(p3.n_eff[:, 1] > 100) and np.all(p3.n_eff_kron_used[:, 1] < 1e-6)
    # informative cells: same fixed point (flat rows do not move it)
    assert np.all(np.abs(ec3[:, 0] - ec21[:, 0]) < 0.05)
    assert np.all(p3.n_eff_kron_used[:, 0] > 50)


def test_duality_gap_stop() -> None:
    d = _synthetic()
    cg = default_c_grid()
    from abckron.model import log_likelihood
    logl, _, _ = log_likelihood(d, ErrorKernel.gaussian(), cg, (0.0, 0.0))
    lik = np.exp(logl - logl.max(axis=(1, 2), keepdims=True)).sum(axis=2)[d.kron_used]
    ww = np.full(lik.shape[0], 1.0 / lik.shape[0])
    g0 = np.full(cg.size, 1.0 / cg.size)
    g_tol, it, gap = _em(lik, ww, g0, 5000, 1e-3)
    assert it < 5000 and 0 <= gap < 1e-3
    g_long, _, _ = _em(lik, ww, g0, 5000, 0.0)
    ell = lambda g: float(ww @ np.log(lik @ g))  # noqa: E731
    assert 0 <= ell(g_long) - ell(g_tol) <= 1e-3


def test_support_is_absolute_and_n_eff_is_not(model_v21: EBModel, golden: Table) -> None:
    """A cell far from every row: n_eff stays large (scale-free), the support goes to ~0 (v08 fix)."""
    d, _ = model_v21.inputs(golden)
    prior = model_v21.prior
    sup, ne = kron_used_support(d, prior), kron_used_n_eff(d, prior)
    i_far = int(np.argmax(prior.mag_centers))           # the faintest magnitude row (31.5): almost no golden rows near it
    assert np.sum(np.abs(d.mag - prior.mag_centers[i_far]) < 0.5) <= 2
    assert sup[i_far].max() < 1.0 and ne[i_far].max() > 20.0
