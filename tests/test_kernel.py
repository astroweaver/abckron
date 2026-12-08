"""Error kernel: K5m moment conversion and cell lookup."""
from __future__ import annotations

import numpy as np
from conftest import DATA

from abckron.model import EBModel, ErrorKernel

NEEDS_DATA = True          # uses the local MINERVA fixtures (conftest.HAVE_DATA)


def test_k5m_moments_minerva(model_v21: EBModel) -> None:
    """REVIEW 8.2 item 4: env 0 and 1 Gaussians with the v02 mixture's mean and sd."""
    k = model_v21.kernel.with_gaussian_moments((0, 1))
    np.testing.assert_allclose(k.mu[0, :, 0], [-0.321, 0.240, 0.253], atol=6e-4)
    np.testing.assert_allclose(k.s[0, :, 0], [0.937, 0.913, 0.930], atol=6e-4)
    np.testing.assert_allclose(k.mu[1, :, 0], [-0.032, 0.304, 0.273], atol=6e-4)
    np.testing.assert_allclose(k.s[1, :, 0], [0.962, 1.114, 1.101], atol=6e-4)
    assert np.all(k.pi[:2, :, 0] == 1) and np.all(k.pi[:2, :, 1:] == 0)
    for a, b in ((k.pi, model_v21.kernel.pi), (k.mu, model_v21.kernel.mu), (k.s, model_v21.kernel.s)):
        assert np.array_equal(a[2], b[2])          # env 2 keeps its mixture
    k2 = k.with_gaussian_moments((0, 1))
    assert np.allclose(k2.mu, k.mu, atol=1e-15) and np.allclose(k2.s, k.s, atol=1e-15)   # idempotent


def test_moments_equal_numerical_moments() -> None:
    cell = lambda x: np.tile(np.array(x, float), (3, 1, 1))  # noqa: E731  (3 environments, 1 size class)
    k = ErrorKernel(cell([0.6, 0.3, 0.1]), cell([-0.5, 1.0, 6.0]), cell([0.8, 2.0, 5.0]), np.array([0.0]))
    m = k.with_gaussian_moments((0,))
    x = np.linspace(-80, 120, 400001)
    pdf = sum(p * np.exp(-0.5 * ((x - mu) / s) ** 2) / (s * np.sqrt(2 * np.pi))
              for p, mu, s in zip(k.pi[0, 0], k.mu[0, 0], k.s[0, 0]))
    mean = np.trapezoid(pdf * x, x)
    sd = np.sqrt(np.trapezoid(pdf * (x - mean) ** 2, x))
    assert abs(m.mu[0, 0, 0] - mean) < 1e-8 and abs(m.s[0, 0, 0] - sd) < 1e-8


def test_legacy_kernel_file_and_cells(model_v21: EBModel) -> None:
    k = ErrorKernel.from_legacy_json(DATA / "minerva_error_kernel_v02.json")
    assert np.array_equal(k.pi, model_v21.kernel.pi) and np.array_equal(k.size_edges_pix, [0.0, 8.0, 16.0])
    pi, mu, s = k.for_rows(np.array([1.0, 7.99, 8.0, 16.0, 100.0]), np.array([0, 1, 2, 0, 5]))
    assert np.array_equal(pi[0], k.pi[0, 0]) and np.array_equal(pi[1], k.pi[1, 0])
    assert np.array_equal(pi[2], k.pi[2, 1]) and np.array_equal(pi[3], k.pi[0, 2]) and np.array_equal(pi[4], k.pi[2, 2])
