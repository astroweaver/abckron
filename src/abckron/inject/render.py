"""Pixel-integrated unit-total Sersic injections convolved with a finite PSF.

Copied verbatim (functions `_cartesian_pixel_fraction`, `_pixel_fraction`, `_point_stamp`, `render_source`,
`render_angular_source`) from the study code,
a local file. The file is not
committed in study (untracked in the working tree); copied 2026-12-06, file SHA-256
792a27f6e478796cb6137aff8cb4ed53d37f6b1d4cb95276297a984f7000d928 (mtime 2026-12-04, unchanged since the
MINERVA study injections were made). 

Added here: `render_unit_pair`, the two renderings of one injection exactly as the study's
`inject._render` made them (detection image with the native effective PSF, Kron image with the matched PSF).

Original module docstring: Developed for the MINERVA faint-total-photometry experiment (December 2026).
This renderer normalizes the infinite intrinsic profile, preserves finite-stamp loss, and treats the
empirical PSF as a finite, pixel-sampled unit-total model. It does not infer missing PSF wings or add
photon noise.
"""
from __future__ import annotations

import warnings

import astropy.units as u
import numpy as np
from scipy.integrate import IntegrationWarning, quad
from scipy.ndimage import shift
from scipy.signal import fftconvolve
from scipy.special import gammainc, gammaincinv, gammaln


def _cartesian_pixel_fraction(xlo: float, ylo: float, re_pix: float, n: float, q: float,
                              theta: float, b: float) -> float:
    """Fallback for narrow angular features when the center nearly meets an edge."""
    ct, st = np.cos(theta), np.sin(theta)
    log_norm = 2 * n * np.log(b) - np.log(2 * np.pi * n * q * re_pix**2) - gammaln(2 * n)

    def integrate_y(x: float) -> float:
        def intensity(y: float) -> float:
            radius = np.hypot(x * ct + y * st, (-x * st + y * ct) / q)
            return float(np.exp(log_norm - b * (radius / re_pix) ** (1 / n)))

        points = [0.0] if ylo < 0 < ylo + 1 else None
        return float(quad(intensity, ylo, ylo + 1, points=points, epsabs=1e-8, epsrel=1e-7)[0])

    points = [0.0] if xlo < 0 < xlo + 1 else None
    with warnings.catch_warnings():
        warnings.simplefilter("error", IntegrationWarning)
        return float(quad(integrate_y, xlo, xlo + 1, points=points, epsabs=1e-8, epsrel=1e-7)[0])


def _pixel_fraction(xlo: float, ylo: float, re_pix: float, n: float, q: float,
                    theta: float, b: float) -> float:
    """Integrate one pixel using analytic radial flux and angular quadrature.

    Coordinates are relative to the Sersic center. Splitting at each pixel
    corner's elliptical angle keeps the radial-intersection function smooth.
    This avoids midpoint sampling of a steep central Sersic cusp.
    """
    ct, st = np.cos(theta), np.sin(theta)
    corners = [(xlo + dx, ylo + dy) for dx in (0, 1) for dy in (0, 1)]
    angles = [0.0, 2 * np.pi]
    for x, y in corners:
        if x != 0 or y != 0:
            angles.append(float(np.arctan2((-x * st + y * ct) / q, x * ct + y * st) % (2 * np.pi)))
    angles = sorted(set(angles))

    def integrand(phi: float) -> float:
        vx = np.cos(phi) * ct - q * np.sin(phi) * st
        vy = np.cos(phi) * st + q * np.sin(phi) * ct
        lower, upper = 0.0, np.inf
        for velocity, lo in ((vx, xlo), (vy, ylo)):
            if abs(velocity) < 1e-15:
                if lo > 0 or lo + 1 < 0:
                    return 0.0
                continue
            ends = sorted((lo / velocity, (lo + 1) / velocity))
            lower, upper = max(lower, ends[0]), min(upper, ends[1])
        if upper <= lower:
            return 0.0
        enclosed = gammainc(2 * n, b * (upper / re_pix) ** (1 / n))
        enclosed -= gammainc(2 * n, b * (lower / re_pix) ** (1 / n))
        return float(enclosed / (2 * np.pi))

    value = 0.0
    for lo, hi in zip(angles[:-1], angles[1:], strict=True):
        result = quad(integrand, lo, hi, epsabs=1e-10, epsrel=1e-8, full_output=1)
        if len(result) > 3:
            return _cartesian_pixel_fraction(xlo, ylo, re_pix, n, q, theta, b)
        value += result[0]
    return float(value)


def _point_stamp(psf: np.ndarray, shape: tuple[int, int], x: float, y: float) -> np.ndarray:
    """Shift the full finite PSF, then crop; no periodic wrap or crop renormalization."""
    ix, iy = int(np.floor(x)), int(np.floor(y))
    padding = 5
    kernel = shift(np.pad(psf, padding), (y - iy, x - ix), order=3, mode="constant", cval=0)
    kernel /= kernel.sum()
    cy, cx = np.array(kernel.shape) // 2
    x0, y0 = ix - int(cx), iy - int(cy)
    left, right = max(0, x0), min(shape[1], x0 + kernel.shape[1])
    bottom, top = max(0, y0), min(shape[0], y0 + kernel.shape[0])
    result = np.zeros(shape)
    if right > left and top > bottom:
        result[bottom:top, left:right] = kernel[bottom-y0:top-y0, left-x0:right-x0]
    return result


def render_source(psf: np.ndarray, shape: tuple[int, int], x: float, y: float, re_pix: float,
                  n: float = 1.0, q: float = 1.0, theta: float = 0.0, oversample: int = 3) -> np.ndarray:
    """Render a unit-total source with zero-based pixel-center coordinates.

    Args:
        psf: Finite odd-sized 2D, pixel-sampled PSF; normalized internally by its
            positive sum. Signed empirical PSF pixels are preserved.
        shape: Output (rows, columns).
        x: Source x center in pixels; may lie outside the image.
        y: Source y center in pixels; may lie outside the image.
        re_pix: Semimajor-axis half-light radius in pixels; zero selects a point.
        n: Positive Sersic index.
        q: Minor/major axis ratio, 0 < q <= 1.
        theta: Major-axis angle in radians, from image +x toward image +y.
        oversample: Positive number of midpoint samples per pixel dimension.

    Returns:
        Pixel fluxes per unit infinite intrinsic total convolved with the
        normalized finite PSF. Finite-stamp losses are NOT renormalized away.

    Notes:
        Extended sources use analytic infinite-total normalization, midpoint
        integration, and accurate angular integration within 2.5 pixels of the
        center, with Cartesian fallback for grazing-ray quadrature failures.
        A PSF-radius border accounts for exterior light scattered into
        the stamp. Point sources use cubic interpolation of a zero-padded PSF,
        normalized before cropping. No clipping of negative interpolation lobes.
        This models a pixel-sampled convolution; subpixel PSF structure is unknown.
    """
    psf = np.asarray(psf, dtype=float)
    if psf.ndim != 2 or any(size % 2 != 1 for size in psf.shape):
        raise ValueError("PSF must be two-dimensional with odd side lengths")
    if not np.all(np.isfinite(psf)) or psf.sum() <= 0:
        raise ValueError("PSF must be finite with positive sum")
    if len(shape) != 2 or any(not isinstance(size, (int, np.integer)) or size <= 0 for size in shape):
        raise ValueError("shape must contain two positive integers")
    if not np.all(np.isfinite([x, y, re_pix, n, q, theta])) or re_pix < 0 or n <= 0 or not 0 < q <= 1:
        raise ValueError("source parameters must be finite with re>=0, n>0, and 0<q<=1")
    if not isinstance(oversample, (int, np.integer)) or oversample < 1:
        raise ValueError("oversample must be a positive integer")
    psf = psf / psf.sum()
    if re_pix == 0:
        return _point_stamp(psf, shape, x, y)

    py, px = np.array(psf.shape) // 2
    yy, xx = np.indices((shape[0] + 2 * py, shape[1] + 2 * px), dtype=float)
    xx -= x + px
    yy -= y + py
    ct, st = np.cos(theta), np.sin(theta)
    b = float(gammaincinv(2 * n, 0.5))
    log_norm = 2 * n * np.log(b) - np.log(2 * np.pi * n * q * re_pix**2) - gammaln(2 * n)
    intrinsic = np.zeros_like(xx)
    offsets = (np.arange(oversample) + 0.5) / oversample - 0.5
    for dx in offsets:
        for dy in offsets:
            major = (xx + dx) * ct + (yy + dy) * st
            minor = (-(xx + dx) * st + (yy + dy) * ct) / q
            radius = np.hypot(major, minor)
            intrinsic += np.exp(log_norm - b * (radius / re_pix) ** (1 / n)) / oversample**2
    for row, col in zip(*np.nonzero((abs(xx) <= 2.5) & (abs(yy) <= 2.5)), strict=True):
        intrinsic[row, col] = _pixel_fraction(float(xx[row, col] - 0.5), float(yy[row, col] - 0.5),
                                               re_pix, n, q, theta, b)
    convolved = fftconvolve(intrinsic, psf, mode="same")
    return convolved[py:py+shape[0], px:px+shape[1]]


def render_angular_source(
    psf: np.ndarray,
    shape: tuple[int, int],
    x: float,
    y: float,
    effective_radius: u.Quantity,
    pixel_scale: u.Quantity,
    *,
    n: float = 1.0,
    q: float = 1.0,
    position_angle: u.Quantity = 0 * u.rad,
    oversample: int = 3,
) -> np.ndarray:
    """Render with angular physical inputs and zero-based pixel-center positions.

    Args:
        psf: Finite odd-sized pixel-sampled PSF, normalized internally.
        shape: Output (rows, columns).
        x: Source x center in dimensionless pixel coordinates.
        y: Source y center in dimensionless pixel coordinates.
        effective_radius: Angular semimajor half-light radius; zero is a point.
        pixel_scale: Positive angular pixel scale, such as 0.04 arcsec/pixel.
        n: Positive Sersic index.
        q: Minor/major axis ratio.
        position_angle: Angle from image +x toward +y; not a celestial PA.
        oversample: Midpoint samples per pixel dimension away from the cusp.

    Returns:
        Dimensionless pixel fractions per unit infinite intrinsic total.
        Multiply by a flux Quantity to obtain an image with physical units.
    """
    if not all(isinstance(value, u.Quantity)
               for value in (effective_radius, pixel_scale, position_angle)):
        raise TypeError("angular inputs must be Astropy Quantities")
    if not all(value.isscalar for value in (effective_radius, pixel_scale, position_angle)):
        raise ValueError("angular inputs must be scalar")
    radius = float(effective_radius.to_value(u.arcsec))
    scale = float(pixel_scale.to_value(u.arcsec / u.pixel))
    angle = float(position_angle.to_value(u.rad))
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("pixel scale must be finite and positive")
    return render_source(psf, shape, x, y, radius / scale, n, q, angle, oversample)


def render_unit_pair(kind: str, re_pix: float, n: float, q: float, theta: float, x: float, y: float,
                     shape: tuple[int, int], psf_native: np.ndarray, psf_matched: np.ndarray
                     ) -> tuple[np.ndarray, np.ndarray]:
    """Unit-total model of one injection on the detection and on the Kron image.

    Reproduces the study's `inject._render`: a point source is the shifted PSF itself; a Sersic profile is
    rendered once without a PSF and convolved (`fftconvolve`, mode "same") with each PSF as stored, i.e.
    without renormalizing the PSF.

    Args:
        kind: "point" or "sersic".
        re_pix: semimajor-axis half-light radius (pixels; ignored for points).
        n, q, theta: Sersic index, axis ratio and major-axis angle (radians from +x toward +y).
        x, y: zero-based pixel-center position in the stamp.
        shape: stamp shape (rows, columns).
        psf_native: native effective PSF of the detection image.
        psf_matched: PSF of the matched (Kron) image.

    Returns:
        (model on the detection image, model on the Kron image), per unit total flux.
    """
    if kind == "point":
        return (render_source(psf_native, shape, x, y, 0.0), render_source(psf_matched, shape, x, y, 0.0))
    if kind != "sersic":
        raise ValueError(f"kind must be 'point' or 'sersic', got {kind!r}")
    intrinsic = render_source(np.ones((1, 1)), shape, x, y, re_pix, n, q, theta)
    return fftconvolve(intrinsic, psf_native, mode="same"), fftconvolve(intrinsic, psf_matched, mode="same")
