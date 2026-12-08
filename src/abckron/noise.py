"""Empirical empty-aperture noise model of the Kron image, and the local depth factor.

Ported from the v03b study `common.NoiseModel`, `common.local_depth_factor` and `build_noise.py`
(MINERVA study study, the study code).

The model is measured with circular apertures at random positions on the Kron image. An aperture is
free if it touches no pixel of the release segmentation (dilated by `mask_dilate_iter` pixels) and no
invalid pixel. Fluxes are divided by the local depth factor (median Kron-image error within
`depth_radius_pix` over the reference error `err_ref`, the median error of every `err_ref_stride`-th
valid pixel), so sigma(r) is the noise at reference depth. sigma(r) is the NMAD of the free fluxes;
the correlation of fluxes in concentric apertures is Pearson's r after a `clip_nmad` NMAD clip; a
power law is fitted to sigma(r) for r >= `powerlaw_from_pix` and used beyond the largest radius.
"""
from __future__ import annotations

import hashlib
import json
import logging
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import sep
from scipy.ndimage import binary_dilation

from abckron.config import Config, NoiseConfig
from abckron.detect import native

log = logging.getLogger(__name__)


@dataclass
class NoiseModel:
    """Empty-aperture noise at reference depth, with nested-aperture correlations.

    sigma(r) is interpolated in log-log space on the measured radii and extrapolated beyond the
    largest radius by the fitted power law amp * r**slope. The local depth factor of a source
    (median Kron-image error within 10 px over `err_ref`) scales sigma.

    Attributes:
        r_pix: measured radii (pixels).
        sigma: empty-aperture flux noise at each radius (image units, nJy).
        corr: correlation matrix of fluxes in concentric circles of these radii.
        err_ref: reference per-pixel error of the depth factor.
        slope, amp: power law used beyond r_pix[-1].
    """

    r_pix: np.ndarray
    sigma: np.ndarray
    corr: np.ndarray
    err_ref: float
    slope: float
    amp: float

    def __post_init__(self) -> None:
        r = np.asarray(self.r_pix, float)
        if r.ndim != 1 or r.size < 2 or np.any(r <= 0) or np.any(np.diff(r) <= 0):
            raise ValueError("noise model: r_pix must be positive and strictly increasing")
        if np.shape(self.sigma) != r.shape or np.shape(self.corr) != (r.size, r.size):
            raise ValueError("noise model: sigma needs one value per radius and corr shape (n_r, n_r)")

    def sig(self, r_pix: np.ndarray | float) -> np.ndarray:
        """Noise of a circular aperture of radius r_pix at reference depth."""
        r = np.asarray(r_pix, dtype=float)
        lr = np.log(np.clip(r, 0.5, None))
        inside = np.interp(lr, np.log(self.r_pix), np.log(self.sigma))
        beyond = np.log(self.amp) + self.slope * lr
        return np.exp(np.where(r > self.r_pix[-1], beyond, inside))

    def rho(self, r1: np.ndarray | float, r2: np.ndarray | float) -> np.ndarray:
        """Correlation of fluxes in concentric circles of radii r1 <= r2 (bilinear in log r)."""
        lr = np.log(self.r_pix)
        i1 = np.interp(np.log(np.clip(r1, self.r_pix[0], self.r_pix[-1])), lr, np.arange(lr.size))
        i2 = np.interp(np.log(np.clip(r2, self.r_pix[0], self.r_pix[-1])), lr, np.arange(lr.size))
        i1, i2 = np.minimum(i1, i2), np.maximum(i1, i2)
        a0, b0 = np.floor(i1).astype(int), np.floor(i2).astype(int)
        a1, b1 = np.minimum(a0 + 1, lr.size - 1), np.minimum(b0 + 1, lr.size - 1)
        fa, fb = i1 - a0, i2 - b0
        c = self.corr
        return ((1 - fa) * (1 - fb) * c[a0, b0] + fa * (1 - fb) * c[a1, b0]
                + (1 - fa) * fb * c[a0, b1] + fa * fb * c[a1, b1])

    def to_dict(self) -> dict:
        return {"r_pix": self.r_pix.tolist(), "sigma": self.sigma.tolist(), "corr": self.corr.tolist(),
                "err_ref": self.err_ref, "slope": self.slope, "amp": self.amp}

    @classmethod
    def from_dict(cls, d: dict) -> NoiseModel:
        return cls(np.array(d["r_pix"], float), np.array(d["sigma"], float), np.array(d["corr"], float),
                   float(d["err_ref"]), float(d["slope"]), float(d["amp"]))

    @classmethod
    def from_json(cls, path: str | Path) -> NoiseModel:
        return cls.from_dict(json.loads(Path(path).read_text()))

    def fingerprint(self) -> str:
        """SHA-256 of the model's canonical JSON: the same for a noise_model.json and the copy in an ebmodel.json."""
        return hashlib.sha256(json.dumps(self.to_dict(), sort_keys=True).encode()).hexdigest()

    def to_json(self, path: str | Path) -> Path:
        """Write the model (study format: r_pix, sigma, corr, err_ref, slope, amp); never overwrites."""
        path = Path(path)
        if path.exists():
            raise FileExistsError(f"{path} exists; refusing to overwrite")
        path.write_text(json.dumps(self.to_dict(), indent=1))
        return path


def load_noise(path: str | Path) -> NoiseModel:
    """The noise model of a noise_model.json (`abckron noise`) or the one stored in an ebmodel.json.

    Raises:
        ValueError: the file is neither.
    """
    d = json.loads(Path(path).read_text())
    if str(d.get("format", "")).startswith("ebkron.EBModel"):
        return NoiseModel.from_dict(d["noise"])
    missing = [k for k in ("r_pix", "sigma", "corr", "err_ref", "slope", "amp") if k not in d]
    if missing:
        raise ValueError(f"{path} is neither a noise_model.json nor an ebmodel.json (lacks {missing})")
    return NoiseModel.from_dict(d)


def noise_meta(noise: NoiseModel) -> dict[str, Any]:
    """Table metadata that tie a measured or injection table to its noise model (its err_ref sets `depth`)."""
    return {"ERR_REF": noise.err_ref, "NOISESHA": noise.fingerprint()}


def check_table_noise(table: Any, noise: NoiseModel, what: str = "table") -> None:
    """Check that a measured or injection table was measured with this noise model.

    The table's `depth` column is the local error over the err_ref of the noise model it was measured with;
    with another noise model su, sv and zeta are rescaled by the ratio of the two err_ref, silently. Tables
    written by abckron carry ERR_REF and NOISESHA in their metadata; tables without them (study products) are
    not checked.

    Raises:
        ValueError: the table's ERR_REF or NOISESHA differs from the noise model's.
    """
    meta = getattr(table, "meta", None) or {}
    if "ERR_REF" not in meta and "NOISESHA" not in meta:
        log.debug("%s has no ERR_REF or NOISESHA metadata: its noise model is not checked", what)
        return
    if "ERR_REF" in meta and not np.isclose(float(meta["ERR_REF"]), noise.err_ref, rtol=1e-9, atol=0):
        raise ValueError(f"{what} was measured with a noise model with err_ref {float(meta['ERR_REF']):.6g}, not this "
                         f"one ({noise.err_ref:.6g}): its depth column would rescale su and sv by "
                         f"{noise.err_ref / float(meta['ERR_REF']):.3f}. Measure the table with the same noise model "
                         f"(abckron measure --noise accepts the ebmodel.json)")
    if "NOISESHA" in meta and meta["NOISESHA"] != noise.fingerprint():
        raise ValueError(f"{what} was measured with another noise model (NOISESHA {str(meta['NOISESHA'])[:12]} vs "
                         f"{noise.fingerprint()[:12]}); measure it with the same noise model")


# ------------------------------------------------------------------------------------------------
# local depth
# ------------------------------------------------------------------------------------------------
def local_depth_factor(kerr: np.ndarray, x: float, y: float, err_ref: float, radius_pix: float) -> float:
    """Median Kron-image error within `radius_pix` of (x, y) over the reference error.

    Only pixels with a positive, finite error count; NaN if there are none. The median is taken in the
    dtype of `kerr` (float32 for the prepared images, as in the study).
    """
    h = int(np.ceil(radius_pix))
    xi, yi = round(float(x)), round(float(y))
    y0, y1 = max(yi - h, 0), min(yi + h + 1, kerr.shape[0])
    x0, x1 = max(xi - h, 0), min(xi + h + 1, kerr.shape[1])
    if y1 <= y0 or x1 <= x0:
        return np.nan
    sub = kerr[y0:y1, x0:x1]
    yy, xx = np.mgrid[y0:y1, x0:x1]
    sel = ((xx - x) ** 2 + (yy - y) ** 2 <= radius_pix**2) & (sub > 0) & np.isfinite(sub)
    return float(np.median(sub[sel]) / err_ref) if sel.any() else np.nan


def local_depth(kerr: np.ndarray, x: np.ndarray, y: np.ndarray, err_ref: float, radius_pix: float) -> np.ndarray:
    """`local_depth_factor` at many positions."""
    return np.array([local_depth_factor(kerr, float(xi), float(yi), err_ref, radius_pix)
                     for xi, yi in zip(x, y, strict=True)])


def reference_error(kerr: np.ndarray, valid: np.ndarray, stride: int) -> float:
    """Median of every `stride`-th positive Kron-image error among the valid pixels (row-major order)."""
    return float(np.median(kerr[valid & (kerr > 0)][::stride]))


# ------------------------------------------------------------------------------------------------
# building the model
# ------------------------------------------------------------------------------------------------
def nmad(x: np.ndarray) -> float:
    """Normalized median absolute deviation 1.4826 median(|x - median(x)|)."""
    return float(1.4826 * np.median(np.abs(x - np.median(x))))


def source_mask(segmap: np.ndarray, valid: np.ndarray, dilate_iter: int) -> np.ndarray:
    """Pixels an empty aperture may not touch: segments dilated by `dilate_iter` px, or invalid (float32)."""
    seg = np.asarray(segmap) > 0
    if dilate_iter > 0:          # scipy dilates until convergence for iterations < 1
        seg = binary_dilation(seg, iterations=dilate_iter)
    return native(seg | ~valid, np.float32)


def build_noise(kimg: np.ndarray, kerr: np.ndarray, valid: np.ndarray, segmap: np.ndarray,
                cfg: NoiseConfig) -> tuple[NoiseModel, dict[str, np.ndarray]]:
    """Measure the empty-aperture noise model on the Kron image.

    Args:
        kimg, kerr: Kron image and its error (float32, native byte order).
        valid: True where the image may be used for empty apertures (prepared valid-pixel mask).
        segmap: release segmentation (> 0 inside sources).
        cfg: `[noise]` settings.

    Returns:
        The noise model and the empty-aperture measurements (x, y, depth, radii, flux at reference
        depth, free) for the product file `empty_apertures.npz`.

    Raises:
        ValueError: a radius has no free aperture, or fewer than two radii reach the power-law range.
    """
    radii = np.asarray(cfg.radii_pix, float)
    if np.sum(radii >= cfg.powerlaw_from_pix) < 2:
        raise ValueError(f"[noise] needs at least two radii >= powerlaw_from_pix {cfg.powerlaw_from_pix}")
    valid = np.asarray(valid).astype(bool)
    log.info("noise: masking sources (dilation %d px) and invalid pixels", cfg.mask_dilate_iter)
    bad = source_mask(segmap, valid, cfg.mask_dilate_iter)
    err_ref = reference_error(kerr, valid, cfg.err_ref_stride)
    rng = np.random.default_rng(cfg.seed)
    ny, nx = kimg.shape
    x = rng.uniform(cfg.edge_pix, nx - cfg.edge_pix, cfg.n_apertures)
    y = rng.uniform(cfg.edge_pix, ny - cfg.edge_pix, cfg.n_apertures)
    depth = local_depth(kerr, x, y, err_ref, cfg.depth_radius_pix)
    flux = np.full((cfg.n_apertures, radii.size), np.nan)
    free = np.zeros((cfg.n_apertures, radii.size), bool)
    for j, r in enumerate(radii):
        f, _, _ = sep.sum_circle(kimg, x, y, r, subpix=0)
        b, _, _ = sep.sum_circle(bad, x, y, r, subpix=0)
        flux[:, j] = f / depth
        free[:, j] = (b == 0) & np.isfinite(depth)
    n_free = free.sum(0)
    if np.any(n_free == 0):
        raise ValueError(f"no free empty aperture at radii {radii[n_free == 0].tolist()} px")
    sigma = np.array([nmad(flux[free[:, j], j]) for j in range(radii.size)])
    for r, s, n in zip(radii, sigma, n_free, strict=True):
        log.info("noise: r = %5.2f px  sigma = %.4f  n_free = %d", r, s, n)
    corr = np.eye(radii.size)
    for i in range(radii.size):
        for j in range(i + 1, radii.size):
            sel = free[:, j]
            a, b = flux[sel, i], flux[sel, j]
            clip_a, clip_b = cfg.clip_nmad * nmad(a), cfg.clip_nmad * nmad(b)
            ok = (np.abs(a - np.median(a)) < clip_a) & (np.abs(b - np.median(b)) < clip_b)
            corr[i, j] = corr[j, i] = np.corrcoef(a[ok], b[ok])[0, 1]
    big = radii >= cfg.powerlaw_from_pix
    slope, lamp = np.polyfit(np.log(radii[big]), np.log(sigma[big]), 1)
    model = NoiseModel(radii, sigma, corr, err_ref, float(slope), float(np.exp(lamp)))
    log.info("noise: power law slope %.3f beyond %.1f px; err_ref %.5f", slope, cfg.powerlaw_from_pix, err_ref)
    return model, {"x": x, "y": y, "depth": depth, "radii": radii, "flux": flux, "free": free}


def run_noise(cfg: Config, runs_root: str | Path, command: str) -> Path:
    """`abckron noise`: build the noise model from the prepared images into a new `runs_root/noise/vNN`.

    Writes noise_model.json, empty_apertures.npz, config.resolved.toml, MANIFEST.json, README.md and
    noise.log.
    """
    from abckron.images import load_images
    from abckron.rundir import next_version_dir, run_log, write_manifest, write_readme

    images = ("kron", "kron_err", "valid", "segmap_noise")
    missing = [str(cfg.image_path(k)) for k in images if not cfg.image_path(k).is_file()]
    if missing:
        raise FileNotFoundError(f"noise: missing prepared images {missing} ([images] in the config or --local)")
    run_dir = next_version_dir(Path(runs_root) / "noise")
    with run_log(run_dir, "noise"):
        t0 = time.time()
        log.info("abckron noise -> %s", run_dir)
        im = load_images(cfg, {"kron": np.float32, "kron_err": np.float32, "valid": np.uint8, "segmap_noise": np.int32})
        model, empty = build_noise(im["kron"], im["kron_err"], im["valid"], im["segmap_noise"], cfg.noise)
        out = {"noise_model": model.to_json(run_dir / "noise_model.json"),
               "empty_apertures": run_dir / "empty_apertures.npz"}
        np.savez_compressed(out["empty_apertures"], **empty)
        inputs = {k: cfg.image_path(k) for k in images}
        params = {"seed": cfg.noise.seed, "n_apertures": cfg.noise.n_apertures,
                  "n_free": empty["free"].sum(0).tolist(), "seconds": round(time.time() - t0, 1)}
        write_manifest(run_dir, command, cfg, inputs, out, params)
        write_readme(run_dir, "abckron noise", command, cfg, {
            "noise_model.json": "sigma(r) at reference depth, correlation matrix, err_ref, power law",
            "empty_apertures.npz": "positions, depth factors and fluxes of the empty apertures"})
        log.info("noise model written in %.1f s", time.time() - t0)
    return run_dir
