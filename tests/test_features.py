"""Unit tests of the contamination and halo features on synthetic images."""
from __future__ import annotations

import numpy as np
import pytest

from abckron.config import FeaturesConfig
from abckron.features import (
    lopsided_annulus,
    measure_features,
    own_segment_dipole,
    own_segment_dipole_stamp,
    segment_neighbors,
    window_half,
    zeta_kron,
)

N = 101
C = 50.0                                         # image center on a pixel center
YY, XX = np.mgrid[0:N, 0:N].astype(float)
DX, DY = XX - C, YY - C
R = np.hypot(DX, DY)
VALID = np.ones((N, N), bool)
NOSEG = np.zeros((N, N), np.int32)


def test_lopsided_annulus_recovers_a_dipole() -> None:
    with np.errstate(invalid="ignore", divide="ignore"):
        img = 5.0 + np.where(R > 0, 3.0 * DX / R - 1.0 * DY / R, 0.0)
    z, n = lopsided_annulus(img, NOSEG, VALID, C, C, 6.0, 12.0)
    assert n == int(np.sum((R >= 6) & (R < 12)))
    assert z == pytest.approx(2 / np.pi * np.hypot(3.0, 1.0), rel=1e-12)


def test_lopsided_annulus_ignores_symmetric_light_offsets_and_segments() -> None:
    img = 7.0 + 100.0 * np.exp(-0.5 * R**2 / 3.0**2)
    seg = NOSEG.copy()
    seg[(DX > 4) & (DX < 9) & (np.abs(DY) < 3)] = 2           # a neighbor's segment inside the annulus
    img_n = img + np.where(seg == 2, 1e4, 0.0)                 # its light is masked with its segment
    z0, n0 = lopsided_annulus(img, NOSEG, VALID, C, C, 5.0, 10.0)
    z1, n1 = lopsided_annulus(img_n, seg, VALID, C, C, 5.0, 10.0)
    assert z0 < 1e-10                                          # centrosymmetric light and a constant drop out
    assert n1 < n0 and z1 == lopsided_annulus(img, seg, VALID, C, C, 5.0, 10.0)[0]   # segment pixels left out


def test_lopsided_annulus_needs_twelve_pixels() -> None:
    z, n = lopsided_annulus(np.ones((N, N)), NOSEG, VALID, C, C, 1.0, 2.0)
    assert n < 12 and np.isnan(z)


def test_zeta_kron_floors_the_radius() -> None:
    img = np.random.default_rng(1).normal(size=(N, N))
    assert zeta_kron(img, NOSEG, VALID, C, C, np.nan, 2.5) == lopsided_annulus(img, NOSEG, VALID, C, C, 2.5, 5.0)
    assert zeta_kron(img, NOSEG, VALID, C, C, 1.0, 2.5) == lopsided_annulus(img, NOSEG, VALID, C, C, 2.5, 5.0)
    assert zeta_kron(img, NOSEG, VALID, C, C, 7.0, 2.5) == lopsided_annulus(img, NOSEG, VALID, C, C, 7.0, 14.0)


def test_segment_neighbors_distance_and_covered_fraction() -> None:
    seg = NOSEG.copy()
    seg[R < 3] = 1
    d, m = segment_neighbors(seg, 1, C, C, tnpix=30.0, window_half_pix=40, min_radius_pix=2.5)
    assert d == 40.0 and m == 0.0                              # no other segment in the box
    seg[:, int(C) + 10:] = 7                                   # another segment 10 px to the right
    r_iso = np.sqrt(500.0 / np.pi)                             # 2 r_iso = 25.2 px > 10 px
    d, m = segment_neighbors(seg, 1, C, C, tnpix=500.0, window_half_pix=40, min_radius_pix=2.5)
    circle = R < 2 * r_iso
    assert d == 10.0
    assert m == pytest.approx(np.sum(circle & (XX >= C + 10)) / np.sum(circle), rel=1e-12)


def test_window_must_be_whole_pixels() -> None:
    assert window_half(FeaturesConfig(window_pix=40.0)) == 40
    with pytest.raises(ValueError):
        window_half(FeaturesConfig(window_pix=40.5))


def test_own_segment_dipole() -> None:
    seg = NOSEG.copy()
    seg[R < 12] = 3
    img = np.exp(-0.5 * R**2 / 4.0**2)
    assert own_segment_dipole(img, seg, VALID, 3, C, C, r_a=4.0, min_radius_pix=2.5) < 1e-12   # symmetric
    wedge = (seg == 3) & (DX > 6)
    img_w = img + np.where(wedge, 2.0, 0.0)                     # one-sided light in the own segment
    sel = (seg == 3) & (R >= 4.0)
    exp = np.hypot(np.sum((img_w * DX / np.where(R > 0, R, 1))[sel]), np.sum((img_w * DY / np.where(R > 0, R, 1))[sel]))
    assert own_segment_dipole(img_w, seg, VALID, 3, C, C, 4.0, 2.5) == pytest.approx(exp, rel=1e-12)
    assert own_segment_dipole(img_w, seg, VALID, 3, C, C, 20.0, 2.5) == 0.0     # nothing beyond r_in
    assert np.isnan(own_segment_dipole(img_w, seg, VALID, 9, C, C, 4.0, 2.5))   # no such segment
    invalid = VALID & ~wedge
    assert (own_segment_dipole(img_w, seg, invalid, 3, C, C, 4.0, 2.5)                # invalid pixels left out
            == own_segment_dipole(img, seg, invalid, 3, C, C, 4.0, 2.5))


def test_own_segment_dipole_stamp_is_local() -> None:
    seg = NOSEG.copy()
    seg[(np.abs(DY) < 2) & (DX > -3)] = 4                       # a long segment reaching the image edge
    img = np.where(seg == 4, 1.0, 0.0)
    full = own_segment_dipole(img, seg, VALID, 4, C, C, 2.0, 2.5)
    assert own_segment_dipole_stamp(img, seg, VALID, 4, C, C, 2.0, 2.5, half_pix=60) == pytest.approx(full, rel=1e-12)
    short = own_segment_dipole_stamp(img, seg, VALID, 4, C, C, 2.0, 2.5, half_pix=20)
    assert short < full                                         # the stamp cuts the segment at 20 px


def test_measure_features_selects_columns() -> None:
    seg = NOSEG.copy()
    seg[R < 4] = 1
    img = np.random.default_rng(2).normal(size=(N, N))
    args = (img, seg, VALID, np.array([1]), np.array([C]), np.array([C]), np.array([50.0]), np.array([3.0]),
            np.array([2.4]), FeaturesConfig())
    out = measure_features(*args, names=("zeta_px", "d_seg", "zown"), own_half_pix=160)
    assert set(out) == {"zeta_px", "zeta_n", "d_seg", "zown"}
    assert out["zeta_n"].dtype.kind == "i"
    with pytest.raises(ValueError):
        measure_features(*args, names=("solidity",), own_half_pix=160)
