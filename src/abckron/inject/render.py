"""Pixel-integrated unit-total Sersic injections convolved with a finite PSF.

The functions `_cartesian_pixel_fraction`, `_pixel_fraction`, `_point_stamp`, `render_source` and
`render_angular_source` are the renderer used for the MINERVA UDS study injections.

Added here: `render_unit_pair`, the two renderings of one injection exactly as the study's
`inject._render` made them (detection image with the native effective PSF, Kron image with the matched PSF).

Speed (2026-12-08; same results to 1e-10 per pixel of a unit-total source): the central pixels are integrated with
a vectorized adaptive Gauss-Kronrod rule (`_central_fractions`, QUADPACK's 15-point rule and tolerances) instead
of one scipy `quad` call per angular segment, except when the center lies within 1e-4 pixel of a pixel edge; the
oversampled midpoint grid is evaluated only where the midpoint error of a pixel could exceed 1e-10 of the total;
`render_unit_pair` transforms the intrinsic image once and reuses the PSF transforms.

Original module docstring: Developed for the MINERVA faint-total-photometry experiment (December 2026).
This renderer normalizes the infinite intrinsic profile, preserves finite-stamp loss, and treats the
empirical PSF as a finite, pixel-sampled unit-total model. It does not infer missing PSF wings or add
photon noise.
"""
from __future__ import annotations

import hashlib
import warnings

import astropy.units as u
import numpy as np
from scipy import fft as sp_fft
from scipy.integrate import IntegrationWarning, quad
from scipy.ndimage import shift
from scipy.signal import fftconvolve
from scipy.special import gammainc, gammaincinv, gammaln

CENTRAL_HALF_PIX = 2.5          # pixels with both offsets within this of the center are integrated exactly
EDGE_EXACT_PIX = 1e-4           # a center closer than this to a pixel edge uses the per-pixel scipy quad path
MIDPOINT_TOL = 1e-10            # oversample a pixel where its midpoint error could exceed this (unit total)

# QUADPACK qk15: Kronrod nodes and weights, and the weights of the embedded 7-point Gauss rule
_XK = np.array([0.991455371120812639206854697526329, 0.949107912342758524526189684047851,
                0.864864423359769072789712788640926, 0.741531185599394439863864773280788,
                0.586087235467691130294144845693013, 0.405845151377397166906606412076961,
                0.207784955007898467600689403773245, 0.0])
_WK = np.array([0.022935322010529224963732008058970, 0.063092092629978553290700663189204,
                0.104790010322250183839876322541518, 0.140653259715525918745189590510238,
                0.169004726639267902826583426598550, 0.190350578064785409913256402421014,
                0.204432940075298892414161999234649, 0.209482141084727828012999174891714])
_WG = {1: 0.129484966168869693270611432679082, 3: 0.279705391489276667901467771423780,
       5: 0.381830050505118944950369775488975, 7: 0.417959183673469387755102040816327}
_X15 = np.concatenate([-_XK[:-1], _XK[::-1]])
_W15 = np.concatenate([_WK[:-1], _WK[::-1]])
_W7 = np.array([_WG.get(int(np.argmin(np.abs(_XK - abs(x)))), 0.0) for x in _X15])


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


def _corner_angles(xlo: float, ylo: float, q: float, ct: float, st: float) -> list[float]:
    """0, 2 pi and the elliptical angles of the pixel corners (the integrand of `_pixel_fraction` is smooth between)."""
    angles = [0.0, 2 * np.pi]
    for x, y in ((xlo + dx, ylo + dy) for dx in (0, 1) for dy in (0, 1)):
        if x != 0 or y != 0:
            angles.append(float(np.arctan2((-x * st + y * ct) / q, x * ct + y * st) % (2 * np.pi)))
    return sorted(set(angles))


def _ray_fraction(phi: np.ndarray, xlo: np.ndarray, ylo: np.ndarray, re_pix: float, n: float, q: float,
                  ct: float, st: float, b: float) -> np.ndarray:
    """Vectorized integrand of `_pixel_fraction`: flux fraction per radian along the ray at angle phi."""
    vx = np.cos(phi) * ct - q * np.sin(phi) * st
    vy = np.cos(phi) * st + q * np.sin(phi) * ct
    lower, upper = np.zeros_like(phi), np.full_like(phi, np.inf)
    empty = np.zeros(phi.shape, bool)
    for v, lo in ((vx, xlo), (vy, ylo)):
        parallel = np.abs(v) < 1e-15
        empty |= parallel & ((lo > 0) | (lo + 1 < 0))
        with np.errstate(divide="ignore", invalid="ignore"):
            e1, e2 = lo / v, (lo + 1) / v
        lower = np.where(parallel, lower, np.maximum(lower, np.minimum(e1, e2)))
        upper = np.where(parallel, upper, np.minimum(upper, np.maximum(e1, e2)))
    hit = ~empty & (upper > lower)
    with np.errstate(over="ignore", invalid="ignore"):
        enclosed = (gammainc(2 * n, b * (np.where(hit, upper, 1.0) / re_pix) ** (1 / n))
                    - gammainc(2 * n, b * (np.where(hit, lower, 0.0) / re_pix) ** (1 / n)))
    return np.where(hit, enclosed, 0.0) / (2 * np.pi)


def _central_fractions(xlo: np.ndarray, ylo: np.ndarray, re_pix: float, n: float, q: float, theta: float,
                       b: float, epsabs: float = 1e-10, epsrel: float = 1e-8, max_level: int = 40) -> np.ndarray:
    """`_pixel_fraction` of many pixels at once: adaptive 15-point Gauss-Kronrod over the angular segments.

    Every segment between corner angles is integrated with the Kronrod rule; segments whose Kronrod - Gauss
    difference exceeds their share of max(epsabs, epsrel |integral|) are bisected, as in QUADPACK.
    """
    ct, st = np.cos(theta), np.sin(theta)
    pix, lo, hi = [], [], []
    for k, (xl, yl) in enumerate(zip(xlo, ylo, strict=True)):
        a = _corner_angles(float(xl), float(yl), q, ct, st)
        pix += [k] * (len(a) - 1)
        lo += a[:-1]
        hi += a[1:]
    pix, lo, hi = np.array(pix), np.array(lo), np.array(hi)
    xlo, ylo = np.asarray(xlo, float), np.asarray(ylo, float)
    total = np.zeros(xlo.size)
    for level in range(max_level):
        c, h = 0.5 * (lo + hi), 0.5 * (hi - lo)
        f = _ray_fraction(c[:, None] + h[:, None] * _X15, xlo[pix][:, None], ylo[pix][:, None], re_pix, n, q, ct,
                          st, b)
        k15, g7 = h * (f @ _W15), h * (f @ _W7)
        done = (np.abs(k15 - g7) <= np.maximum(epsabs, epsrel * np.abs(k15)) * 4 * h / (2 * np.pi)) \
            | (level == max_level - 1)
        np.add.at(total, pix[done], k15[done])
        if done.all():
            break
        pix, lo, hi = pix[~done], lo[~done], hi[~done]
        mid = 0.5 * (lo + hi)
        pix, lo, hi = np.concatenate([pix, pix]), np.concatenate([lo, mid]), np.concatenate([mid, hi])
    return total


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
    _check_source(x, y, re_pix, n, q, theta)
    if not isinstance(oversample, (int, np.integer)) or oversample < 1:
        raise ValueError("oversample must be a positive integer")
    psf = psf / psf.sum()
    if re_pix == 0:
        return _point_stamp(psf, shape, x, y)

    py, px = np.array(psf.shape) // 2
    intrinsic = _intrinsic(shape[0] + 2 * py, shape[1] + 2 * px, x + px, y + py, re_pix, n, q, theta, oversample)
    if psf.size == 1:
        return intrinsic * psf[0, 0]
    convolved = fftconvolve(intrinsic, psf, mode="same")
    return convolved[py:py+shape[0], px:px+shape[1]]


def _intrinsic(ny: int, nx: int, x: float, y: float, re_pix: float, n: float, q: float, theta: float,
               oversample: int) -> np.ndarray:
    """Pixel-integrated unit-total Sersic profile on an ny x nx grid (center x, y in zero-based pixels).

    Midpoint sampling with oversample**2 points per pixel where a pixel's midpoint error could exceed MIDPOINT_TOL
    (estimated from the profile's logarithmic slope, steepest along the minor axis), one point elsewhere, and an
    exact angular integration of the pixels within CENTRAL_HALF_PIX of the center.
    """
    yy, xx = np.indices((ny, nx), dtype=float)
    xx -= x
    yy -= y
    ct, st = np.cos(theta), np.sin(theta)
    b = float(gammaincinv(2 * n, 0.5))
    log_norm = 2 * n * np.log(b) - np.log(2 * np.pi * n * q * re_pix**2) - gammaln(2 * n)

    def profile(dx: np.ndarray, dy: np.ndarray) -> np.ndarray:
        major = dx * ct + dy * st
        minor = (-dx * st + dy * ct) / q
        return np.exp(log_norm - b * (np.hypot(major, minor) / re_pix) ** (1 / n))

    intrinsic = profile(xx, yy)
    if oversample > 1:
        r_ell = np.hypot(xx * ct + yy * st, (-xx * st + yy * ct) / q)
        with np.errstate(divide="ignore", invalid="ignore"):
            slope = b / n * (r_ell / re_pix) ** (1 / n) / r_ell / q      # |d ln I / dr| along the minor axis
        steep = ~(intrinsic * slope**2 / 24 <= MIDPOINT_TOL)
        offsets = (np.arange(oversample) + 0.5) / oversample - 0.5
        sx, sy = xx[steep], yy[steep]
        acc = np.zeros(sx.size)
        for dx in offsets:
            for dy in offsets:
                acc += profile(sx + dx, sy + dy) / oversample**2
        intrinsic[steep] = acc
    rows, cols = np.nonzero((abs(xx) <= CENTRAL_HALF_PIX) & (abs(yy) <= CENTRAL_HALF_PIX))
    xlo, ylo = xx[rows, cols] - 0.5, yy[rows, cols] - 0.5
    edge = min(abs((x % 1.0) - 0.5), abs((y % 1.0) - 0.5))
    if edge < EDGE_EXACT_PIX:
        intrinsic[rows, cols] = [_pixel_fraction(float(a), float(c), re_pix, n, q, theta, b)
                                 for a, c in zip(xlo, ylo, strict=True)]
    else:
        intrinsic[rows, cols] = _central_fractions(xlo, ylo, re_pix, n, q, theta, b)
    return intrinsic


def _check_source(x: float, y: float, re_pix: float, n: float, q: float, theta: float) -> None:
    if not np.all(np.isfinite([x, y, re_pix, n, q, theta])) or re_pix < 0 or n <= 0 or not 0 < q <= 1:
        raise ValueError("source parameters must be finite with re>=0, n>0, and 0<q<=1")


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
    _check_source(x, y, re_pix, n, q, theta)
    if re_pix == 0:
        raise ValueError("a Sersic injection needs re_pix > 0")
    intrinsic = _intrinsic(shape[0], shape[1], x, y, re_pix, n, q, theta, 3)
    return tuple(_convolve_same(intrinsic, (psf_native, psf_matched)))


_PSF_FFT: dict[tuple, np.ndarray] = {}


def _convolve_same(image: np.ndarray, kernels: tuple[np.ndarray, ...]) -> list[np.ndarray]:
    """`fftconvolve(image, k, mode="same")` for each kernel, with one transform of the image and cached kernel
    transforms (same transform sizes and cropping as scipy.signal.fftconvolve)."""
    out = []
    for k in kernels:
        full = [a + b - 1 for a, b in zip(image.shape, k.shape, strict=True)]
        fshape = [sp_fft.next_fast_len(d, True) for d in full]
        key = (hashlib.blake2b(np.ascontiguousarray(k, np.float64).tobytes(), digest_size=16).digest(), k.shape,
               tuple(fshape))
        if key not in _PSF_FFT:
            if len(_PSF_FFT) > 16:
                _PSF_FFT.clear()
            _PSF_FFT[key] = sp_fft.rfftn(np.asarray(k, np.float64), fshape)
        out.append(key)
    img_ft = {}
    result = []
    for k, key in zip(kernels, out, strict=True):
        fshape = key[2]
        if fshape not in img_ft:
            img_ft[fshape] = sp_fft.rfftn(image, fshape)
        full = [a + b - 1 for a, b in zip(image.shape, k.shape, strict=True)]
        conv = sp_fft.irfftn(img_ft[fshape] * _PSF_FFT[key], fshape)[tuple(slice(0, d) for d in full)]
        start = [(f - s) // 2 for f, s in zip(full, image.shape, strict=True)]
        result.append(conv[tuple(slice(a, a + s) for a, s in zip(start, image.shape, strict=True))].copy())
    return result
