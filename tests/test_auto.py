"""abckron run: band-image discovery and the configuration written from the template and the data."""
from __future__ import annotations

from pathlib import Path

import pytest

from abckron.auto import build_config, find_band_images, template_config


def _touch(d: Path, *names: str) -> None:
    for n in names:
        (d / n).write_bytes(b"")


def test_find_band_images_dja_and_reversed_names(tmp_path: Path) -> None:
    _touch(tmp_path, "uds-v7-f444w_sci.fits", "uds-v7-f444w_wht.fits", "uds-v7-f277w_sci.fits", "uds-v7-f277w_wht.fits",
           "uds-v7-f356w_sci.fits", "uds-v7-f356w_wht.fits", "notes.fits")
    assert find_band_images(tmp_path) == ("uds-v7-{band}_{kind}.fits", ["f277w", "f356w", "f444w"])
    d2 = tmp_path / "rev"
    d2.mkdir()
    _touch(d2, "sci_F410M.fits", "wht_F410M.fits", "sci_F150W2.fits", "wht_F150W2.fits")
    pattern, bands = find_band_images(d2)
    assert bands == ["f150w2", "f410m"] and pattern == "{kind}_{band}.fits"


def test_find_band_images_errors(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="no prepared images"):
        find_band_images(tmp_path)
    _touch(tmp_path, "a-f444w_sci.fits")
    with pytest.raises(FileNotFoundError, match="no weight image"):
        find_band_images(tmp_path)


def _image(path: Path, bunit: str | None, scale_arcsec: float = 0.04) -> None:
    import numpy as np
    from astropy.io import fits
    from astropy.wcs import WCS
    w = WCS(naxis=2)
    w.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    w.wcs.cdelt = [-scale_arcsec / 3600, scale_arcsec / 3600]
    w.wcs.crval, w.wcs.crpix = [34.0, -5.0], [5, 5]
    h = w.to_header()
    if bunit:
        h["BUNIT"] = bunit
    fits.PrimaryHDU(np.zeros((10, 10), np.float32), header=h).writeto(path)


def test_build_config_per_band_without_catalog(tmp_path: Path) -> None:
    img = tmp_path / "img"
    img.mkdir()
    _touch(img, "x-f277w_sci.fits", "x-f277w_wht.fits", "x-f444w_wht.fits")
    _image(img / "x-f444w_sci.fits", "10.0*nanoJansky")
    cfg, needs = build_config(img, tmp_path / "out", "fld", None, None, 4)
    assert needs and cfg.prepare.bands == ("f277w", "f444w") and cfg.prepare.input_pattern == "x-{band}_{kind}.fits"
    assert cfg.photometry.ee_norm == pytest.approx(0.96) and cfg.catalog.path == "" and cfg.pipeline.workers == 4
    assert cfg.method.estimator == template_config(tmp_path).method.estimator == "lookup"
    assert cfg.image_path("kron").parent == tmp_path / "out" / "prepared"


def test_build_config_reads_unit_and_refuses_other_scales(tmp_path: Path) -> None:
    img = tmp_path / "img"
    img.mkdir()
    _touch(img, "x-f444w_wht.fits")
    _image(img / "x-f444w_sci.fits", "uJy")
    cfg, _ = build_config(img, tmp_path / "out", "fld", None, None, 1)
    assert cfg.prepare.unit_njy == pytest.approx(1000.0)
    (img / "x-f444w_sci.fits").unlink()
    _image(img / "x-f444w_sci.fits", None)
    with pytest.raises(ValueError, match="no BUNIT"):
        build_config(img, tmp_path / "out", "fld", None, None, 1)
    (img / "x-f444w_sci.fits").unlink()
    _image(img / "x-f444w_sci.fits", "10.0*nanoJansky", scale_arcsec=0.03)
    with pytest.raises(ValueError, match="pixel scale"):
        build_config(img, tmp_path / "out", "fld", None, None, 1)
