"""Closed-form likelihood against brute-force integration over the nuisance flux s."""
from __future__ import annotations

import numpy as np
import pytest

from abckron.constants import CONSTANTS
from abckron.inputs import EBData
from abckron.model import EBModel, ErrorKernel, log_likelihood

C_TEST = np.array([0.5, 1.0, 2.3, 10.0, 60.0])


def _rows(n: int, seed: int) -> EBData:
    rng = np.random.default_rng(seed)
    su = rng.uniform(0.5, 3.0, n)
    u = rng.uniform(-5, 200, n)
    sv = su * rng.uniform(1.0, 6.0, n)
    rho = rng.uniform(-0.3, 0.9, n)
    v = u * rng.uniform(0.8, 3.0, n) + sv * rng.normal(size=n)
    z = np.zeros(n)
    return EBData(u=u, su=su, v=v, sv=sv, rho=rho, f_aper=u, aper_idx=z.astype(int), mag=z, env=rng.integers(0, 3, n),
                  lg_area=z, r_kron=rng.uniform(1, 30, n), kron_used=np.ones(n, bool), zeta=z)


def _log_norm_pdf(x: np.ndarray, m: np.ndarray, var: np.ndarray) -> np.ndarray:
    return -0.5 * (x - m) ** 2 / var - 0.5 * np.log(2 * np.pi * var)


def _brute(d: EBData, i: int, c: float, kernel: ErrorKernel, f_sys: tuple[float, float]) -> tuple[np.ndarray, ...]:
    """Log integrals over s of p(u | s) p(v | u, s, c, j) per component, and the s mean and variance."""
    fu, fv = f_sys
    rho = np.clip(d.rho[i], -CONSTANTS.rho_clip, CONSTANTS.rho_clip)
    su_t2 = d.su[i] ** 2 + (fu * d.u[i]) ** 2
    b = rho * d.sv[i] / d.su[i]
    k0 = d.sv[i] * np.sqrt(1 - rho**2)
    pi, mu, sj = (a[0] for a in kernel.for_rows(d.r_kron[i:i + 1], d.env[i:i + 1]))
    out = []
    for p, m, s in zip(pi, mu, sj):
        gam2 = (s * k0) ** 2 + (fv * d.v[i]) ** 2

        def joint(x: np.ndarray) -> np.ndarray:
            return (np.log(p) + _log_norm_pdf(d.u[i], x, su_t2)
                    + _log_norm_pdf(d.v[i], c * x + b * (d.u[i] - x) + m * k0, gam2))

        # the joint density is Gaussian in s: locate its peak and width from three evaluations
        x3 = d.u[i] + 10 * np.sqrt(su_t2) * np.array([-1.0, 0.0, 1.0])
        qa, qb, _ = np.polyfit(x3, joint(x3), 2)
        peak, width = -qb / (2 * qa), np.sqrt(-1 / (2 * qa))
        s_grid = peak + width * np.linspace(-40, 40, 80001)
        logf = joint(s_grid)
        top = logf.max()
        f = np.exp(logf - top)
        z = np.trapezoid(f, s_grid)
        mean = np.trapezoid(f * s_grid, s_grid) / z
        var = np.trapezoid(f * (s_grid - mean) ** 2, s_grid) / z
        out.append((top + np.log(z), mean, var))
    return tuple(np.array(x) for x in zip(*out))


@pytest.mark.parametrize("f_sys", [(0.0, 0.0), (0.01, 0.02)])
def test_closed_form_matches_integration(model_v21: EBModel, f_sys: tuple[float, float]) -> None:
    d = _rows(12, seed=3)
    logl, s_mean, s_var = log_likelihood(d, model_v21.kernel, C_TEST, f_sys)
    for i in range(len(d)):
        for k, c in enumerate(C_TEST):
            logz, mean, var = _brute(d, i, c, model_v21.kernel, f_sys)
            closed = logl[i, k] - 0.5 * np.log(2 * np.pi)
            np.testing.assert_allclose(closed, logz, rtol=0, atol=1e-7)
            np.testing.assert_allclose(s_mean[i, k], mean, rtol=0, atol=1e-6 * np.sqrt(var.max()))
            np.testing.assert_allclose(s_var[i, k], var, rtol=1e-6)


def test_gaussian_kernel_is_bivariate_normal_marginal() -> None:
    d = _rows(50, seed=4)
    logl, _, _ = log_likelihood(d, ErrorKernel.gaussian(), C_TEST, (0.0, 0.0))
    for k, c in enumerate(C_TEST):
        var = d.sv**2 + c**2 * d.su**2 - 2 * c * d.rho * d.su * d.sv
        ref = -0.5 * np.log(var) - 0.5 * (d.v - c * d.u) ** 2 / var
        np.testing.assert_allclose(logl[:, k, 0], ref, rtol=1e-12, atol=1e-12)
