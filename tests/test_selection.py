"""abckron.selection: the parts that do not need eazy-py (probabilities, selection function, effective volume)."""
from __future__ import annotations

from types import SimpleNamespace

import astropy.units as u
import numpy as np
import pytest
from astropy.cosmology import FlatLambdaCDM
from astropy.table import Table

from abckron import selection as sel


def test_p_in_bin_of_a_gaussian():
    zgrid = np.arange(0, 12, 0.01)
    p = np.exp(-0.5 * ((zgrid - 6.0) / 0.5) ** 2)[None, :]
    p /= np.trapezoid(p, zgrid, axis=1)[:, None]
    assert sel.p_in_bin(p, zgrid, 5.5, 6.5)[0] == pytest.approx(0.6827, abs=2e-3)      # +-1 sigma
    assert sel.p_in_bin(p, zgrid, 0.0, 12.0)[0] == pytest.approx(1.0, abs=1e-6)


def test_selection_function_is_the_mean_weight_per_cell():
    m = np.array([-20.2, -20.1, -20.3, -18.2])
    z = np.array([6.1, 6.2, 6.3, 6.1])
    w = np.array([1.0, 0.0, 1.0, 0.5])
    s, n = sel.selection_function(m, z, w, np.array([-21.0, -20.0, -19.0, -18.0]), np.array([6.0, 6.5]))
    assert n[:, 0].tolist() == [3, 0, 1]
    assert s[0, 0] == pytest.approx(2 / 3) and np.isnan(s[1, 0]) and s[2, 0] == pytest.approx(0.5)


def test_effective_volume_of_full_selection_is_the_comoving_volume():
    cosmo = FlatLambdaCDM(H0=70, Om0=0.3)
    edges = np.arange(5.5, 6.51, 0.1)
    v = sel.effective_volume(np.ones((2, len(edges) - 1)), edges, 6.3, cosmo)
    sky = (6.3 * u.arcmin ** 2).to_value(u.sr) / (4 * np.pi)
    want = (cosmo.comoving_volume(6.5) - cosmo.comoving_volume(5.5)).to_value(u.Mpc ** 3) * sky
    assert v == pytest.approx([want, want], rel=1e-9)
    assert want == pytest.approx(15200, rel=0.02)          # the 6.3 arcmin^2 section at z = 5.5-6.5 (flat70)
    half = sel.effective_volume(np.full((1, len(edges) - 1), 0.5), edges, 6.3, cosmo)
    assert half[0] == pytest.approx(want / 2, rel=1e-9)


def test_write_catalog_marks_missing_bands(tmp_path):
    setup = SimpleNamespace(flux_columns=["f115w_tot_1", "f444w_tot_1"], err_columns=["f115w_etot_1", "f444w_etot_1"])
    fnu = np.array([[1.0, 2.0], [np.nan, 3.0]])
    efnu = np.array([[0.1, 0.2], [0.1, 0.3]])
    t = Table.read(sel.write_catalog(tmp_path / "c.fits", setup, fnu, efnu))
    assert t["f115w_tot_1"].tolist() == [1.0, -99.0] and t["f115w_etot_1"].tolist() == [0.1, -99.0]
    assert t["f444w_tot_1"].tolist() == [2.0, 3.0]


def test_pick_by_magnitude_matches_the_target_magnitude():
    rng = np.random.default_rng(1)
    m_src = np.linspace(22.0, 30.0, 400)
    f = 10 ** (-0.4 * (m_src - 23.9))
    setup = SimpleNamespace(fnu=np.c_[f, f, f, f, f], efnu=np.full((400, 5), 1e-6), zp=np.ones(5), coeffs=np.ones((400, 2)),
                            zml=rng.uniform(0.5, 9.0, 400))
    target = rng.uniform(23.0, 29.0, 500)
    pick = sel.pick_by_magnitude(setup, target, [0, 1, 2], rng, half_width=0.25)
    assert np.all(np.abs(m_src[pick] - target) <= 0.25 + 1e-9)


def test_p_quantiles_of_a_gaussian():
    zgrid = np.arange(0, 12, 0.005)
    p = np.exp(-0.5 * ((zgrid - 6.0) / 0.5) ** 2)[None, :]
    p /= np.trapezoid(p, zgrid, axis=1)[:, None]
    assert sel.p_quantiles(p, zgrid)[0] == pytest.approx([5.5, 6.0, 6.5], abs=0.01)


def test_pick_by_magnitude_takes_faintest_donors_beyond_the_range():
    rng = np.random.default_rng(2)
    m_src = np.linspace(22.0, 27.0, 400)
    f = 10 ** (-0.4 * (m_src - 23.9))
    setup = SimpleNamespace(fnu=np.c_[f, f, f, f, f], efnu=np.full((400, 5), 1e-6), zp=np.ones(5),
                            coeffs=np.ones((400, 2)), zml=rng.uniform(0.5, 9.0, 400))
    pick = sel.pick_by_magnitude(setup, np.full(300, 29.0), [0, 1, 2], rng, half_width=0.25)
    assert m_src[pick].min() >= 26.5 - 1e-9 and len(np.unique(pick)) > 10


def test_break_color_uses_the_1sigma_limit_for_faint_blue_fluxes():
    f_blue, e_blue, f_red = np.array([-0.5, 0.05, 1.0, np.nan]), np.array([0.1, 0.1, 0.1, np.nan]), np.ones(4)
    c = sel.break_color(f_blue, e_blue, f_red)
    assert c[0] == pytest.approx(2.5) and c[1] == pytest.approx(2.5)     # S/N < 1: replaced by 1 sigma = 0.1
    assert c[2] == pytest.approx(0.0) and np.isnan(c[3])                  # detected: own flux; not observed: NaN
    assert np.isnan(sel.color(np.array([1.0]), np.array([-1.0])))[0]     # a cut on a NaN color fails


def test_chi2_opt_signs_and_missing_bands():
    f = np.array([[0.3, -0.2, np.nan], [0.0, 0.0, 0.0]])
    e = np.array([[0.1, 0.1, np.nan], [0.1, 0.1, 0.1]])
    assert sel.chi2_opt(f, e).tolist() == pytest.approx([9.0 - 4.0, 0.0])


def test_noise_scale_from_tails_recovers_the_injected_factor():
    rng = np.random.default_rng(4)
    true = rng.exponential(2.0, (20000, 2))                       # non-negative true S/N
    real = true + rng.standard_normal(true.shape) * np.array([1.5, 1.0])
    sim = true + rng.standard_normal(true.shape)
    s = sel.noise_scale_from_tails(real, sim, rng)
    assert s[0] == pytest.approx(1.5, abs=0.1) and s[1] == pytest.approx(1.0, abs=0.1)
    noisier = sel.add_noise(sim, np.ones_like(sim), s, rng)
    assert np.std(noisier[:, 0] - true[:, 0]) == pytest.approx(1.5, abs=0.05)
