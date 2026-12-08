"""abckron prepare on synthetic band images: stars found, PSFs recovered, matched stack, files written."""
from __future__ import annotations

import dataclasses
from pathlib import Path

import numpy as np
import pytest
from astropy.io import fits
from astropy.wcs import WCS

pytest.importorskip("photutils")


def _gauss(n: int, sigma: float, x0: float, y0: float) -> np.ndarray:
    y, x = np.mgrid[:n, :n]
    return np.exp(-((x - x0) ** 2 + (y - y0) ** 2) / (2 * sigma**2))


def _write_bands(d: Path, n: int = 700) -> None:
    rng = np.random.default_rng(3)
    w = WCS(naxis=2)
    w.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    w.wcs.cdelt = [-0.04 / 3600, 0.04 / 3600]
    w.wcs.crval, w.wcs.crpix = [34.0, -5.0], [n / 2, n / 2]
    hdr = w.to_header()
    stars = [(x, y) for x in range(120, n - 100, 115) for y in range(120, n - 100, 115)]
    for band, sigma in (("a", 1.2), ("b", 1.5)):
        img = np.zeros((n, n))
        for x, y in stars:
            img += 200.0 * _gauss(n, sigma, x + 0.3, y - 0.2) / (2 * np.pi * sigma**2)   # 2000 nJy stars (10 nJy units)
        img += rng.normal(0, 0.05, (n, n))
        fits.PrimaryHDU(img.astype(np.float32), header=hdr).writeto(d / f"{band}_sci.fits")
        fits.PrimaryHDU(np.full((n, n), 400.0, np.float32), header=hdr).writeto(d / f"{band}_wht.fits")


def test_prepare_writes_images_and_recovers_psfs(tmp_path: Path) -> None:
    from abckron.config import Config, ImagesConfig, PrepareConfig
    from abckron.prepare import prepare
    _write_bands(tmp_path)
    cfg = dataclasses.replace(Config(), base_dir=str(tmp_path), images=ImagesConfig(dir="prepared"),
                              prepare=PrepareConfig(input_dir=".", bands=("a", "b"), background_mesh_pix=0,
                                                    erode_pix=21, psf_half_pix=20, star_mag=(18.0, 26.0),
                                                    star_concentration=(0.5, 0.8), star_isolation_pix=30.0))
    out = prepare(cfg)
    im = cfg.images
    for name in (im.kron, im.kron_err, im.detect_sci, im.detect_err, im.valid, im.psf_matched, im.psf_native,
                 im.segmap_noise, "a_psf.fits", "b_psf.fits", "prepare.json"):
        assert (out / name).exists(), name
    def sigma(p: np.ndarray) -> float:          # second-moment width within 6 pixels
        c = (p.shape[0] - 1) / 2
        y, x = np.mgrid[:p.shape[0], :p.shape[1]] - c
        m = np.hypot(x, y) < 6
        return float(np.sqrt(np.sum((x**2 + y**2)[m] * p[m]) / np.sum(p[m]) / 2))
    pa, pb = fits.getdata(out / "a_psf.fits"), fits.getdata(out / "b_psf.fits")
    assert sigma(pa) == pytest.approx(1.2, rel=0.12) and sigma(pb) == pytest.approx(1.5, rel=0.12)
    assert sigma(fits.getdata(out / im.psf_matched)) == pytest.approx(sigma(pb), rel=0.05)
    kron = fits.getdata(out / im.kron)
    assert np.isclose(kron.sum(), 25 * 2000.0, rtol=0.02)            # 25 stars of 2000 nJy, flux kept by matching
    with pytest.raises(FileExistsError):
        prepare(cfg)
