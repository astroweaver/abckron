"""Injection designs G and R: determinism, distributions, sky blocks (B4) and the study designs."""
from __future__ import annotations

import dataclasses
import os
from pathlib import Path

import numpy as np
import pytest
from astropy.io import fits
from astropy.table import Table

from abckron.config import InjectConfig
from abckron.inject.design import block_ids, design_params, make_design, n_block_columns, train_test_split

V03B = os.environ.get("ABCKRON_MINERVA_V03B")


def _valid(ny: int = 800, nx: int = 1200) -> np.ndarray:
    v = np.ones((ny, nx), np.uint8)
    v[:, : nx // 4] = 0                     # a masked strip: positions must avoid it
    return v


def _small_cfg() -> InjectConfig:
    return InjectConfig(stamp_half_pix=40, edge_margin_pix=50, block_pix=300)


@pytest.mark.parametrize("kind", ["G", "R"])
def test_same_seed_same_design(kind: str) -> None:
    a = make_design(kind, 500, 11, _valid(), _small_cfg())
    b = make_design(kind, 500, 11, _valid(), _small_cfg())
    c = make_design(kind, 500, 12, _valid(), _small_cfg())
    for col in a.colnames:
        assert np.array_equal(np.asarray(a[col]), np.asarray(b[col]), equal_nan=a[col].dtype.kind == "f"), col
    assert not np.array_equal(np.asarray(a["x"]), np.asarray(c["x"]))
    assert design_params(a) == design_params(b)


def test_design_g_distributions() -> None:
    cfg = _small_cfg()
    t = make_design("G", 4000, 5, _valid(), cfg)
    point = np.asarray(t["kind"]) == "point"
    assert abs(point.mean() - cfg.G.point_frac) < 0.03
    re = np.asarray(t["re_arcsec"])[~point]
    assert re.min() >= cfg.G.re_arcsec[0] and re.max() <= cfg.G.re_arcsec[1]
    snr = np.asarray(t["target_snr"])
    assert snr.min() >= cfg.G.snr[0] and snr.max() <= cfg.G.snr[2]
    assert np.all(np.isnan(t["mag_total"]))
    assert np.all(np.asarray(t["q"])[point] == 1.0) and np.all(np.asarray(t["n_sersic"])[point] == 0.0)
    x, y = np.asarray(t["x"]), np.asarray(t["y"])
    assert x.min() >= cfg.edge_margin_pix and x.max() <= 1200 - cfg.edge_margin_pix
    assert np.all(_valid()[np.round(y).astype(int), np.round(x).astype(int)] > 0)


def test_design_r_distributions() -> None:
    cfg = _small_cfg()
    t = make_design("R", 4000, 6, _valid(), cfg)
    m = np.asarray(t["mag_total"])
    assert m.min() >= cfg.R.mag[0] and m.max() <= cfg.R.mag[1]
    # p(m) ~ 10**(0.25 m): the faintest magnitude is the most common
    h, _ = np.histogram(m, bins=[21, 24, 27, 30, 31.5])
    assert h[0] < h[1] < h[2]
    point = np.asarray(t["kind"]) == "point"
    n = np.asarray(t["n_sersic"])[~point]
    assert n.min() >= 0.8 and n.max() <= 4.0
    assert np.all(np.isnan(t["target_snr"]))


def test_block_ids_unique_for_wide_images() -> None:
    """B4: the study's (y // 1500) * 5 + x // 1500 collides on images wider than 7500 px."""
    b = 1500
    width = 9100                                  # seven block columns
    xs, ys = np.meshgrid((np.arange(7) + 0.5) * b, (np.arange(3) + 0.5) * b)
    ids = block_ids(xs.ravel(), ys.ravel(), width, b)
    assert n_block_columns(width, b) == 7
    assert np.unique(ids).size == ids.size == 21
    legacy = (ys.ravel() // b).astype(int) * 5 + (xs.ravel() // b).astype(int)
    assert np.unique(legacy).size < legacy.size
    # on the 7500 px MINERVA cutout both definitions agree
    xs5, ys5 = np.meshgrid((np.arange(5) + 0.5) * b, (np.arange(5) + 0.5) * b)
    assert np.array_equal(block_ids(xs5.ravel(), ys5.ravel(), 7500, b),
                          (ys5.ravel() // b).astype(int) * 5 + (xs5.ravel() // b).astype(int))


def test_split_is_a_checkerboard() -> None:
    xs, ys = np.meshgrid(np.arange(4) * 300 + 1.0, np.arange(4) * 300 + 1.0)
    s = train_test_split(xs, ys, 300)
    assert s[0, 0] == "train" and s[0, 1] == "test" and s[1, 0] == "test" and s[1, 1] == "train"


@pytest.mark.slow
@pytest.mark.skipif(not V03B, reason="set ABCKRON_MINERVA_V03B to the v03b study directory")
@pytest.mark.parametrize("kind,seed", [("G", 3101), ("R", 3102)])
def test_designs_equal_study(kind: str, seed: int) -> None:
    """Seeds 3101/3102 on the MINERVA valid mask give the study's runs/v01/confirm/inject designs exactly."""
    root = Path(V03B)
    ref = Table.read(root / "runs" / "v01" / "confirm" / "inject" / f"design_{kind}.fits")
    ref.convert_bytestring_to_unicode()
    valid = np.asarray(fits.getdata(root.parent / "v03" / "prepared" / "v01" / "valid_pixels.fits"))
    t = make_design(kind, len(ref), seed, valid, InjectConfig())
    for col in ref.colnames:
        mine = "target_snr" if col == "target_snr020" else col
        a, b = np.asarray(t[mine]), np.asarray(ref[col])
        assert np.array_equal(a, b, equal_nan=a.dtype.kind == "f"), col


def test_large_galaxy_component_keeps_the_weighted_population() -> None:
    """[inject.R] large_frac oversamples large galaxies; closure weights with the same target restore the size
    distribution of the plain design, and a zero fraction leaves the design unchanged."""
    from abckron.config import ClosureParams, InjectConfig, RDesignConfig
    from abckron.validate import closure_weights
    valid = np.ones((3000, 3000), np.uint8)
    base = InjectConfig(edge_margin_pix=170)
    big = dataclasses.replace(base, R=dataclasses.replace(base.R, large_frac=0.3))
    d0, d1 = make_design("R", 60000, 7, valid, base), make_design("R", 60000, 7, valid, big)
    same = make_design("R", 60000, 7, valid, dataclasses.replace(base, R=dataclasses.replace(base.R, large_frac=0.0)))
    assert all(np.array_equal(np.asarray(d0[c]), np.asarray(same[c]), equal_nan=np.asarray(d0[c]).dtype.kind == "f")
               for c in d0.colnames)
    r = base.R
    target = ClosureParams(alpha=r.count_slope, r27_arcsec=r.re_at_pivot_arcsec * 10 ** (r.re_mag_slope * (27 - r.re_pivot_mag)),
                           sigma_dex=r.re_scatter_dex, f_point=r.point_frac)
    ext0, ext1 = np.asarray(d0["kind"]) == "sersic", np.asarray(d1["kind"]) == "sersic"
    re0, re1 = np.asarray(d0["re_arcsec"], float), np.asarray(d1["re_arcsec"], float)
    assert np.mean(re1[ext1] > 0.5) > 3 * np.mean(re0[ext0] > 0.5)
    w1 = closure_weights(np.asarray(d1["mag_total"]), re1, ~ext1, target, big.R)
    m = ext1 & (re1 > 0.012) & (re1 < 1.99)                      # away from the plain design's clip edges
    frac_big = np.sum(w1[m] * (re1[m] > 0.5)) / np.sum(w1[m])
    assert frac_big == pytest.approx(np.mean(re0[ext0 & (re0 > 0.012) & (re0 < 1.99)] > 0.5), rel=0.15)
