"""Renderer: tests copied from study `tests/photometry/test_injection.py` (the study code,
untracked file, SHA-256 a26e9eb42119a12a1a739d6ecfde74cbd28d36e25e1e89ba3cc06d0a39e8c6a1, copied 2026-12-06).
Change: the exponential growth test measures the circular flux with SEP instead of photutils (not a
dependency here). Added: `render_unit_pair` against its definition."""
from __future__ import annotations

import warnings

import astropy.units as u
import numpy as np
import pytest
import sep
from scipy.integrate import IntegrationWarning
from scipy.signal import fftconvolve
from scipy.special import gammainc, gammaincinv

from abckron.inject.render import _pixel_fraction, render_angular_source, render_source, render_unit_pair


def _gaussian_psf(size: int = 31, sigma: float = 2) -> np.ndarray:
    """Return a normalized finite Gaussian PSF with odd dimensions."""
    y, x = np.indices((size, size)) - size // 2
    psf = np.exp(-(x*x+y*y)/(2*sigma**2))
    return psf / psf.sum()


def test_point_centroid_and_total() -> None:
    """Subpixel interpolation conserves full-PSF total and the requested center."""
    image = render_source(_gaussian_psf(), (81, 81), 40.27, 39.63, 0)
    y, x = np.indices(image.shape)
    assert image.sum() == pytest.approx(1, abs=1e-12)
    assert (image*x).sum() == pytest.approx(40.27, abs=2e-5)
    assert (image*y).sum() == pytest.approx(39.63, abs=2e-5)


def test_point_integer_center_and_truncation() -> None:
    """Delta convolution retains the PSF; off-image flux stays lost."""
    psf = _gaussian_psf()
    full = render_source(psf, (61, 61), 30, 30, 0)
    assert np.allclose(full[15:46, 15:46], psf, atol=1e-15)
    crop = render_source(psf, (21, 21), -0.4, 10.2, 0)
    larger = render_source(psf, (61, 61), 19.6, 30.2, 0)
    assert np.allclose(crop, larger[20:41, 20:41], atol=1e-15)
    assert 0 < crop.sum() < 0.6


def test_exponential_growth_and_total() -> None:
    """n=1 has analytic circular flux P(2,bR/re); no output renormalization (SEP exact circle)."""
    re_pix, radius = 8, 12
    image = render_source(np.ones((1, 1)), (201, 201), 100.13, 99.84, re_pix, oversample=7)
    flux, _, _ = sep.sum_circle(np.ascontiguousarray(image), np.array([100.13]), np.array([99.84]), radius, subpix=0)
    expected = gammainc(2, gammaincinv(2, 0.5)*radius/re_pix)
    assert flux[0] == pytest.approx(expected, abs=0.001)
    assert image.sum() == pytest.approx(1, abs=0.0001)


def test_extended_stamp_cropping_and_flux_from_outside() -> None:
    """Padded convolution gives the same crop as a larger rendering near an edge."""
    psf = _gaussian_psf()
    small = render_source(psf, (31, 31), -0.2, 15.1, 10, q=0.7, theta=0.4)
    large = render_source(psf, (101, 101), 34.8, 50.1, 10, q=0.7, theta=0.4)
    assert np.allclose(small, large[35:66, 35:66], rtol=1e-12, atol=1e-14)
    assert 0 < small.sum() < 0.6
    assert large.sum() < 1


def test_compact_cusp_is_not_sampled_as_a_delta() -> None:
    """Central quadrature prevents the severe n=4 integer-center midpoint excess."""
    image = render_source(np.ones((1, 1)), (301, 301), 150, 150, 2, n=4)
    assert 0.99 < image.sum() < 1.001
    assert 0 < image[150, 150] < 0.5


@pytest.mark.parametrize("q,theta,expected", [
    (0.35, 0.3, 0.442030601596),
    (0.35, 1.2, 0.353522549440),
    (0.75, 0.3, 0.366103745815),
])
def test_center_nearly_on_pixel_boundary(q: float, theta: float, expected: float) -> None:
    """Values verified by independent Cartesian integration at 1e-10 tolerance."""
    with warnings.catch_warnings():
        warnings.simplefilter("error", IntegrationWarning)
        result = _pixel_fraction(-1e-6, -0.5, 0.56, 1, q, theta, float(gammaincinv(2, 0.5)))
    assert result == pytest.approx(expected, abs=2e-8)


@pytest.mark.parametrize("q,theta", [(1, 0), (0.5, 0), (0.5, 0.7)])
def test_elliptical_total(q: float, theta: float) -> None:
    image = render_source(_gaussian_psf(), (151, 151), 75.3, 74.7, 5, n=1, q=q, theta=theta, oversample=5)
    assert image.sum() == pytest.approx(1, abs=0.0005)


def test_invalid_inputs() -> None:
    with pytest.raises(ValueError, match="odd"):
        render_source(np.ones((2, 2)), (11, 11), 5, 5, 1)
    with pytest.raises(ValueError, match="positive sum"):
        render_source(np.zeros((3, 3)), (11, 11), 5, 5, 1)
    with pytest.raises(ValueError, match="source parameters"):
        render_source(np.ones((1, 1)), (11, 11), 5, 5, 1, q=0)


def test_angular_boundary_matches_pixel_renderer() -> None:
    """0.08 arcsec / (40 mas/pixel) gives the same two-pixel source."""
    psf = _gaussian_psf()
    angular = render_angular_source(psf, (61, 61), 30.2, 29.8, 0.08 * u.arcsec, 40 * u.mas / u.pixel,
                                    position_angle=30 * u.deg, q=.7)
    pixel = render_source(psf, (61, 61), 30.2, 29.8, 2, theta=np.pi / 6, q=.7)
    assert np.allclose(angular, pixel, atol=1e-15)
    with pytest.raises(TypeError, match="Quantities"):
        render_angular_source(psf, (61, 61), 30, 30, .08, 40 * u.mas / u.pixel)
    with pytest.raises(u.UnitConversionError):
        render_angular_source(psf, (61, 61), 30, 30, .08 * u.m, 40 * u.mas / u.pixel)
    with pytest.raises(ValueError, match="positive"):
        render_angular_source(psf, (61, 61), 30, 30, .08 * u.arcsec, 0 * u.mas / u.pixel)


def test_render_unit_pair() -> None:
    """Points: the shifted PSF on each image; Sersic: one intrinsic rendering convolved with each PSF as stored."""
    nat, mat = _gaussian_psf(21, 1.5), 1.02 * _gaussian_psf(31, 2.5)      # the matched PSF need not sum to 1
    p_nat, p_mat = render_unit_pair("point", 0.0, 0.0, 1.0, 0.0, 30.3, 29.6, (61, 61), nat, mat)
    assert np.array_equal(p_nat, render_source(nat, (61, 61), 30.3, 29.6, 0.0))
    assert np.array_equal(p_mat, render_source(mat, (61, 61), 30.3, 29.6, 0.0))
    s_nat, s_mat = render_unit_pair("sersic", 3.0, 1.5, 0.6, 0.4, 30.3, 29.6, (61, 61), nat, mat)
    intr = render_source(np.ones((1, 1)), (61, 61), 30.3, 29.6, 3.0, 1.5, 0.6, 0.4)
    assert np.array_equal(s_nat, fftconvolve(intr, nat, mode="same"))
    assert np.array_equal(s_mat, fftconvolve(intr, mat, mode="same"))
    assert s_mat.sum() == pytest.approx(1.02 * s_nat.sum(), rel=1e-3)
    with pytest.raises(ValueError, match="kind"):
        render_unit_pair("disk", 3.0, 1.0, 1.0, 0.0, 30.0, 30.0, (61, 61), nat, mat)
