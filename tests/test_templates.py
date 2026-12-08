"""Real-galaxy template design T (abckron.inject.templates): pixel operations, PSF matching, library round trip,
design columns and rendering."""
from __future__ import annotations

import numpy as np
import pytest

from abckron.config import Config, TDesignConfig
from abckron.inject.templates import (TemplateLibrary, TemplateRenderer, fwhm_pix, make_template_design,
                                     matching_kernel, orient, orient_offset, shrink, shrunk_psf)


def gauss(n: int, sigma: float, x0: float = 0.0, y0: float = 0.0) -> np.ndarray:
    y, x = np.mgrid[:n, :n] - (n - 1) / 2
    g = np.exp(-((x - x0) ** 2 + (y - y0) ** 2) / (2 * sigma**2))
    return g / g.sum()


def centroid(img: np.ndarray) -> tuple[float, float]:
    y, x = np.mgrid[:img.shape[0], :img.shape[1]] - (img.shape[0] - 1) / 2
    return float((img * x).sum() / img.sum()), float((img * y).sum() / img.sum())


def test_orientations_are_exact_and_move_the_centroid_as_orient_offset() -> None:
    img = gauss(31, 1.5, x0=3.0, y0=-5.0) + 0.5 * gauss(31, 1.0, x0=-6.0, y0=2.0)
    seen = set()
    for k in range(8):
        o = orient(img, k)
        assert np.isclose(o.sum(), img.sum())
        seen.add(o.tobytes())
        cx, cy = centroid(img)
        ox, oy = orient_offset(np.array([cx]), np.array([cy]), np.array([k]))
        assert np.allclose(centroid(o), (ox[0], oy[0]), atol=1e-9)
    assert len(seen) == 8


def test_shrink_keeps_flux_and_scales_size() -> None:
    img = gauss(61, 4.0)
    out = shrink(img, 0.5, 30.0, 30.0, (61, 61), 30.0, 30.0)
    assert np.isclose(out.sum(), img.sum())
    w_in = np.sqrt((img * (np.mgrid[:61, :61][1] - 30) ** 2).sum())
    w_out = np.sqrt((out * (np.mgrid[:61, :61][1] - 30) ** 2).sum())
    assert w_out / w_in == pytest.approx(0.5, abs=0.05)       # anti-alias adds sqrt(3)/2 px in quadrature


def test_matching_kernel_takes_the_shrunk_psf_back_to_the_target() -> None:
    from scipy.signal import fftconvolve
    psf = gauss(101, 1.7)
    src = shrunk_psf(psf, 0.7)
    assert fwhm_pix(src) < fwhm_pix(psf)
    k = matching_kernel(src, psf)
    rec = fftconvolve(src, k, mode="same")
    assert np.isclose(k.sum(), 1.0)
    assert np.abs(rec - psf).max() < 0.01 * psf.max()


def small_library(tmp_path) -> TemplateLibrary:
    psf = gauss(101, 1.7)
    cut = [gauss(33, 3.0, x0=0.3, y0=-0.2) * 1000, gauss(41, 2.0, x0=-0.4, y0=0.1) * 500]
    half = np.array([16, 20], np.int32)
    lib = TemplateLibrary(nat=np.concatenate([c.ravel() for c in cut]).astype(np.float32),
                          kron=np.concatenate([c.ravel() for c in cut]).astype(np.float32),
                          offset=np.array([0, 33 * 33], np.int64), half=half, total=np.array([1000.0, 500.0]),
                          dx=np.array([0.3, -0.4]), dy=np.array([-0.2, 0.1]), r_kron=np.array([6.0, 4.0]),
                          snr=np.array([50.0, 30.0]), field_id=np.zeros(2, np.int16), cat_index=np.array([7, 9]),
                          fields=["test"], psf_native=psf[None], psf_matched=psf[None], meta={"note": "test"})
    lib.save(tmp_path / "lib")
    return TemplateLibrary.load(tmp_path / "lib")


def test_library_round_trip_and_render(tmp_path) -> None:
    lib = small_library(tmp_path)
    assert len(lib) == 2 and lib.fields == ["test"] and np.allclose(lib.cutout(1, "kron").sum(), 500.0, rtol=1e-5)
    psf = lib.psf_matched[0]
    r = TemplateRenderer(lib, psf, psf)
    dxo, dyo = (float(v[0]) for v in orient_offset(lib.dx[:1], lib.dy[:1], np.array([5])))
    for s in (1.0, 0.71):            # the design puts the subpixel offset of the oriented centroid into x, y
        nat, kron = r.render(0, s, 5, 60.0 + dxo, 60.0 + dyo, (121, 121))
        assert kron.sum() == pytest.approx(1.0, rel=2e-3) and nat.sum() == pytest.approx(1.0, rel=2e-3)
        assert np.allclose(centroid(kron), (dxo, dyo), atol=0.02)      # stamp center is 60


def test_template_design_columns(tmp_path) -> None:
    lib = small_library(tmp_path)
    cfg = Config()
    valid = np.ones((2000, 2000), np.uint8)
    d = make_template_design(500, 3, valid, cfg, lib, lib.psf_native[0], lib.psf_matched[0])
    assert set(np.unique(d["set"])) == {"T"} and set(np.unique(d["kind"])) == {"template"}
    f = lib.total[np.asarray(d["n_sersic"], int)] / 10 ** (-0.4 * (np.asarray(d["mag_total"]) - cfg.field.zeropoint_ab))
    assert set(np.round(f, 6)) <= set(TDesignConfig().factors)
    assert np.allclose(np.asarray(d["q"]), f ** -TDesignConfig().size_slope)
    assert set(np.asarray(d["pa"], int)) <= set(range(8))
