"""[images] section: slices, WCS of the section, catalog positions relative to it."""
from __future__ import annotations

import dataclasses
from pathlib import Path

import numpy as np
import pytest
from astropy.io import fits
from astropy.wcs import WCS

from abckron.config import Config, ImagesConfig
from abckron.images import image_wcs, read_image
from abckron.measure import catalog_pixels


def test_section_slices_and_validation() -> None:
    assert ImagesConfig(section=(10, 20, 30, 40)).slices == (slice(20, 60), slice(10, 40))
    assert ImagesConfig().slices == (slice(None), slice(None))
    with pytest.raises(ValueError, match="section"):
        ImagesConfig(section=(10, 20, 30))
    with pytest.raises(ValueError, match="section"):
        ImagesConfig(section=(0, 0, 0, 5))


def test_section_reads_wcs_and_catalog_positions(tmp_path: Path) -> None:
    w = WCS(naxis=2)
    w.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    w.wcs.cdelt = [-0.04 / 3600, 0.04 / 3600]
    w.wcs.crval, w.wcs.crpix = [34.0, -5.0], [50, 50]
    data = np.arange(100 * 120, dtype=np.float32).reshape(100, 120)
    fits.PrimaryHDU(data, header=w.to_header()).writeto(tmp_path / "matched_optavg.fits")
    sec = (10, 20, 30, 40)
    cfg = dataclasses.replace(Config(), base_dir=str(tmp_path), images=ImagesConfig(dir=".", section=sec))
    img = read_image(tmp_path / "matched_optavg.fits", np.float32, cfg.images.slices)
    assert img.shape == (40, 30) and img[0, 0] == data[20, 10]
    ws = image_wcs(tmp_path / "matched_optavg.fits", cfg.images.slices)
    ra, dec = w.all_pix2world(15.0, 27.0, 0)
    assert np.allclose(ws.all_world2pix(ra, dec, 0), (5.0, 7.0), atol=1e-6)
    cols = {"x": np.array([115.0]), "y": np.array([127.0]), "ra": np.array([float(ra)]), "dec": np.array([float(dec)])}
    off = dataclasses.replace(cfg, catalog=dataclasses.replace(cfg.catalog, xy_offset=(100.0, 100.0)))
    assert np.allclose(np.ravel(catalog_pixels(cols, off)), (5.0, 7.0))
    wcs_cfg = dataclasses.replace(cfg, catalog=dataclasses.replace(cfg.catalog, xy_offset="wcs"))
    assert np.allclose(np.ravel(catalog_pixels(cols, wcs_cfg)), (5.0, 7.0), atol=1e-6)
    with pytest.raises(ValueError, match="leaves"):
        read_image(tmp_path / "matched_optavg.fits", np.float32, ImagesConfig(section=(100, 0, 30, 40)).slices)
