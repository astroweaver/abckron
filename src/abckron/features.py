"""Contamination and halo features of detections, measured on the Kron image and the detection segmentation.

Ported from the v03b study (MINERVA study, the study code): `common.lopsided_annulus`,
`measure_zeta_real.main` (zeta_px), `contam_features.features` (d_seg, mfrac_iso2, zamp_iso) and
`halo_features_v03.features` (zown). The study's other candidate features (mfrac_d070, zamp_fix,
zamp_k, zown_frac, zall, ped, solidity, segment and bounding-box offsets) are not used by abckron and
are not ported (package plan D8). study `photometry.localsky` holds earlier copies of the annulus
and the dipole with different masking arguments; this module is the one implementation (plan R10).

Geometry (pixels; zero-based pixel centers; `min_radius_pix` = [features] min_radius_pix, 2.5 px):

- zeta_px: one-sided light per pixel in the annulus R_K..2 R_K outside all segments; R_K the
  circularized Kron radius, set to the minimum radius if NaN or below it.
- zamp_iso: the same in the annulus r_in..r_in + annulus_width_pix, r_in = max(r_iso, min radius),
  r_iso = sqrt(max(tnpix, 1) / pi).
- d_seg: distance to the nearest pixel of another segment within a (2 window_pix + 1) px box;
  window_pix if there is none.
- mfrac_iso2: fraction of the circle of radius max(2 r_iso, min radius) covered by other segments
  (inside the same box).
- zown: own-segment dipole abs(sum of I r_hat over the own-segment pixels with r >= max(r_A, min
  radius)), in image units (nJy); r_A the radius of the uncapped use_aper; measured in the
  (2 own_half_pix + 1) px stamp around the source, as for injections.

Invalid pixels (`valid` False) are left out of the annulus fits and the dipole.
"""
from __future__ import annotations

import logging

import numpy as np

from abckron.config import FeaturesConfig

log = logging.getLogger(__name__)

MIN_ANNULUS_PIX = 12          # an annulus fit needs at least this many usable pixels (else NaN)
KRON_ANNULUS_FACTOR = 2.0     # zeta_px annulus R_K .. 2 R_K
ISO_CIRCLE_FACTOR = 2.0       # mfrac_iso2 circle radius 2 r_iso
FEATURE_COLUMNS = ("zeta_px", "zeta_n", "d_seg", "mfrac_iso2", "zamp_iso", "zown")


def window_half(cfg: FeaturesConfig) -> int:
    """Half size of the d_seg / mfrac_iso2 box as an integer (the box is 2 w + 1 px)."""
    w = int(cfg.window_pix)
    if w != cfg.window_pix or w < 1:
        raise ValueError(f"[features] window_pix must be a positive whole number of pixels, got {cfg.window_pix}")
    return w


def iso_radius(tnpix: float) -> float:
    """Isophotal radius sqrt(A_iso / pi) in pixels, with A_iso floored at one pixel."""
    return float(np.sqrt(max(tnpix, 1.0) / np.pi))


def lopsided_annulus(img: np.ndarray, seg: np.ndarray, valid: np.ndarray, x: float, y: float,
                     r_in: float, r_out: float) -> tuple[float, int]:
    dipole, _, n = annulus_fit(img, seg, valid, x, y, r_in, r_out)
    return dipole, n


def annulus_fit(img: np.ndarray, seg: np.ndarray, valid: np.ndarray, x: float, y: float,
                r_in: float, r_out: float) -> tuple[float, float, int]:
    """One-sided (dipole) light per pixel in an annulus around (x, y), outside every segment.

    Fits I = a0 + a1 cos(phi) + b1 sin(phi) to the valid pixels with r_in <= r < r_out and seg == 0
    and returns (2/pi) sqrt(a1^2 + b1^2), the annulus mean minus the mean of its fainter half for a
    dipole pattern, with the number of pixels used. The source's own light is centrosymmetric and a
    sky offset is constant; both drop out.

    Args:
        img: Kron image (image units per pixel).
        seg: detection segmentation (0 = no segment).
        valid: True for usable pixels.
        x, y: center (zero-based pixels).
        r_in, r_out: annulus radii (pixels).

    Returns:
        (dipole amplitude per pixel, signed mean a0 per pixel, pixels used); NaN if fewer than MIN_ANNULUS_PIX
        pixels. `lopsided_annulus` returns the dipole and the count. The mean a0 holds the local background
        (negative where it is over-subtracted) plus the source's own light outside its segment.
    """
    ny, nx = img.shape
    x0, x1 = max(int(np.floor(x - r_out)), 0), min(int(np.ceil(x + r_out)) + 1, nx)
    y0, y1 = max(int(np.floor(y - r_out)), 0), min(int(np.ceil(y + r_out)) + 1, ny)
    yy, xx = np.mgrid[y0:y1, x0:x1]
    dx, dy = xx - x, yy - y
    r = np.hypot(dx, dy)
    sel = (r >= r_in) & (r < r_out) & (seg[y0:y1, x0:x1] == 0) & valid[y0:y1, x0:x1]
    n = int(sel.sum())
    if n < MIN_ANNULUS_PIX:
        return np.nan, np.nan, n
    design = np.c_[np.ones(n), dx[sel] / r[sel], dy[sel] / r[sel]]
    coef, *_ = np.linalg.lstsq(design, img[y0:y1, x0:x1][sel], rcond=None)
    return float(2 / np.pi * np.hypot(coef[1], coef[2])), float(coef[0]), n


def zeta_kron(img: np.ndarray, seg: np.ndarray, valid: np.ndarray, x: float, y: float, r_kron_circ: float,
              min_radius_pix: float) -> tuple[float, int]:
    """zeta_px: lopsided annulus R_K..2 R_K, with R_K = max(r_kron_circ, min_radius_pix) (NaN: the minimum)."""
    dipole, _, n = kron_annulus(img, seg, valid, x, y, r_kron_circ, min_radius_pix)
    return dipole, n


def kron_annulus(img: np.ndarray, seg: np.ndarray, valid: np.ndarray, x: float, y: float, r_kron_circ: float,
                 min_radius_pix: float) -> tuple[float, float, int]:
    """(zeta_px, signed mean, pixels) of the annulus R_K..2 R_K outside every segment."""
    rk = max(r_kron_circ if np.isfinite(r_kron_circ) else min_radius_pix, min_radius_pix)
    return annulus_fit(img, seg, valid, x, y, rk, KRON_ANNULUS_FACTOR * rk)


def zamp_iso(img: np.ndarray, seg: np.ndarray, valid: np.ndarray, x: float, y: float, tnpix: float,
             min_radius_pix: float, width_pix: float) -> float:
    """zamp_iso: lopsided annulus from max(r_iso, min_radius_pix) outward over width_pix."""
    r_in = max(iso_radius(tnpix), min_radius_pix)
    return lopsided_annulus(img, seg, valid, x, y, r_in, r_in + width_pix)[0]


def segment_neighbors(seg: np.ndarray, own_id: int, x: float, y: float, tnpix: float, window_half_pix: int,
                      min_radius_pix: float) -> tuple[float, float]:
    """Distance to the nearest other segment (d_seg) and the covered fraction of the 2 r_iso circle.

    Both are measured in the box of half size `window_half_pix` around int(x), int(y) (the study's
    truncation), so d_seg is at most about window_half_pix and equals it when no other segment is in
    the box; the circle is truncated by the box and the image edge.

    Returns:
        (d_seg in pixels, mfrac_iso2).
    """
    ny, nx = seg.shape
    w = window_half_pix
    x0, x1 = max(int(x) - w, 0), min(int(x) + w + 1, nx)
    y0, y1 = max(int(y) - w, 0), min(int(y) + w + 1, ny)
    yy, xx = np.mgrid[y0:y1, x0:x1]
    r = np.hypot(xx - x, yy - y)
    s = seg[y0:y1, x0:x1]
    other = (s > 0) & (s != own_id)
    d_seg = float(r[other].min()) if other.any() else float(w)
    r2 = max(ISO_CIRCLE_FACTOR * iso_radius(tnpix), min_radius_pix)
    return d_seg, float(other[r < r2].mean())


def own_segment_dipole(img: np.ndarray, seg: np.ndarray, valid: np.ndarray, own_id: int, x: float, y: float,
                       r_a: float, min_radius_pix: float) -> float:
    """zown: abs(sum I r_hat) over the valid pixels of segment `own_id` with r >= max(r_a, min_radius_pix).

    Returns NaN if the segment has no pixel in `seg` and 0 if none lies beyond the inner radius.
    """
    r_in = max(r_a, min_radius_pix)
    oy, ox = np.nonzero(seg == own_id)
    if oy.size == 0:
        return np.nan
    dx, dy = ox - x, oy - y
    r = np.hypot(dx, dy)
    sel = (r >= r_in) & valid[oy, ox]
    if not sel.any():
        return 0.0
    ii = img[oy[sel], ox[sel]]
    return float(np.hypot(np.sum(ii * dx[sel] / r[sel]), np.sum(ii * dy[sel] / r[sel])))


def own_segment_dipole_stamp(img: np.ndarray, seg: np.ndarray, valid: np.ndarray, own_id: int, x: float, y: float,
                             r_a: float, min_radius_pix: float, half_pix: int) -> float:
    """zown of a source in a full image, measured in the stamp of half size `half_pix` around it.

    The stamp is the one an injection at (x, y) is measured in (clipped at the image edges), so real
    and injected sources see the same part of their segment.
    """
    xi, yi = round(float(x)), round(float(y))
    y0, x0 = max(yi - half_pix, 0), max(xi - half_pix, 0)
    sl = (slice(y0, yi + half_pix + 1), slice(x0, xi + half_pix + 1))
    return own_segment_dipole(img[sl], seg[sl], valid[sl], own_id, float(x) - x0, float(y) - y0, r_a, min_radius_pix)


def measure_features(kimg: np.ndarray, seg: np.ndarray, valid: np.ndarray, own_id: np.ndarray, x: np.ndarray,
                     y: np.ndarray, tnpix: np.ndarray, r_kron_circ: np.ndarray, r_a: np.ndarray,
                     cfg: FeaturesConfig, names: tuple[str, ...], own_half_pix: int) -> dict[str, np.ndarray]:
    """Features of N detections in one image (real sources: the full image and its segmentation).

    Args:
        kimg: Kron image; float32 or float64 give identical results (the fits promote to float64).
        seg: detection segmentation (int; detection i has id own_id[i]).
        valid: True for usable pixels (Kron-image error positive and finite).
        own_id, x, y, tnpix, r_kron_circ: per detection.
        r_a: radius of the uncapped use_aper per detection (pixels), for zown.
        cfg: feature geometry.
        names: features to compute, a subset of FEATURE_COLUMNS ("zeta_n" comes with "zeta_px").
        own_half_pix: stamp half size of zown ([inject] stamp_half_pix).

    Returns:
        One float array per requested feature (zeta_n as int).
    """
    unknown = set(names) - set(FEATURE_COLUMNS)
    if unknown:
        raise ValueError(f"unknown features {sorted(unknown)}; known {FEATURE_COLUMNS}")
    n = len(x)
    rmin, w = cfg.min_radius_pix, window_half(cfg)
    out: dict[str, np.ndarray] = {k: np.full(n, np.nan) for k in names if k != "zeta_n"}
    if "zeta_px" in names:
        out["zeta_n"] = np.zeros(n, dtype=int)
    neighbors = "d_seg" in names or "mfrac_iso2" in names
    for k in range(n):
        xk, yk, idk = float(x[k]), float(y[k]), int(own_id[k])
        if "zeta_px" in names:
            out["zeta_px"][k], out["zeta_n"][k] = zeta_kron(kimg, seg, valid, xk, yk, float(r_kron_circ[k]), rmin)
        if neighbors:
            d, m = segment_neighbors(seg, idk, xk, yk, float(tnpix[k]), w, rmin)
            if "d_seg" in names:
                out["d_seg"][k] = d
            if "mfrac_iso2" in names:
                out["mfrac_iso2"][k] = m
        if "zamp_iso" in names:
            out["zamp_iso"][k] = zamp_iso(kimg, seg, valid, xk, yk, float(tnpix[k]), rmin, cfg.annulus_width_pix)
        if "zown" in names:
            out["zown"][k] = own_segment_dipole_stamp(kimg, seg, valid, idk, xk, yk, float(r_a[k]), rmin, own_half_pix)
    return out
