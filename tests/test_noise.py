"""Noise model: parity with the study's build_noise on the region fixture, and unit tests."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from region_fixture import EXPECTED_NOISE, region_config

from abckron.config import NoiseConfig
from abckron.images import load_images
from abckron.noise import NoiseModel, build_noise, local_depth_factor, source_mask

NEEDS_DATA = True          # uses the local MINERVA fixtures (conftest.HAVE_DATA)


@pytest.fixture(scope="module")
def region_noise() -> tuple[NoiseModel, dict[str, np.ndarray]]:
    cfg = region_config()
    im = load_images(cfg, {"kron": np.float32, "kron_err": np.float32, "valid": np.uint8, "segmap_noise": np.int32})
    return build_noise(im["kron"], im["kron_err"], im["valid"], im["segmap_noise"], cfg.noise)


def test_noise_model_equals_study(region_noise: tuple[NoiseModel, dict[str, np.ndarray]]) -> None:
    """Same positions and seed as the study's build_noise on the region: sigma, corr, err_ref within 1e-6."""
    nm, empty = region_noise
    for k in ("r_pix", "sigma", "corr"):
        np.testing.assert_allclose(getattr(nm, k), np.array(EXPECTED_NOISE[k]), rtol=1e-6, atol=0, err_msg=k)
    for k in ("err_ref", "slope", "amp"):
        assert getattr(nm, k) == pytest.approx(EXPECTED_NOISE[k], rel=1e-6), k
    assert empty["free"].sum(0).min() > 400           # every radius well sampled in the region
    assert nm.rho(2.5, 4.0) == pytest.approx(nm.corr[1, 2], rel=1e-12)


def test_noise_model_json_round_trip(tmp_path: Path, region_noise: tuple[NoiseModel, dict[str, np.ndarray]]) -> None:
    nm = region_noise[0]
    path = nm.to_json(tmp_path / "noise_model.json")
    back = NoiseModel.from_json(path)
    np.testing.assert_array_equal(back.corr, nm.corr)
    assert back.err_ref == nm.err_ref
    with pytest.raises(FileExistsError):
        nm.to_json(path)


def test_local_depth_factor_any_radius() -> None:
    """The box around the rounded center holds every pixel within the radius (brute force check)."""
    rng = np.random.default_rng(3)
    kerr = rng.uniform(0.5, 2.0, (60, 60)).astype(np.float32)
    kerr[rng.uniform(size=kerr.shape) < 0.05] = 0.0
    yy, xx = np.mgrid[0:60, 0:60]
    for x, y, r in ((30.4, 29.6, 10.0), (30.5, 30.5, 7.3), (1.2, 58.7, 6.0), (20.0, 20.0, 2.5)):
        sel = ((xx - x) ** 2 + (yy - y) ** 2 <= r**2) & (kerr > 0)
        assert local_depth_factor(kerr, x, y, 0.8, r) == float(np.median(kerr[sel]) / 0.8)
    assert np.isnan(local_depth_factor(np.zeros((20, 20), np.float32), 10.0, 10.0, 1.0, 5.0))


def test_source_mask_dilation() -> None:
    seg = np.zeros((21, 21), np.int32)
    seg[10, 10] = 5
    valid = np.ones((21, 21), bool)
    valid[0, :] = False
    assert source_mask(seg, valid, 0).sum() == 1 + 21           # no dilation (scipy would iterate to convergence)
    assert source_mask(seg, valid, 2).sum() == 13 + 21          # 2-step cross-shaped dilation


def test_build_noise_needs_power_law_radii() -> None:
    img = np.zeros((200, 200), np.float32)
    with pytest.raises(ValueError, match="powerlaw"):
        build_noise(img, img + 1, np.ones(img.shape, bool), np.zeros(img.shape, int),
                    NoiseConfig(radii_pix=(1.5, 3.0, 12.0), n_apertures=10))
