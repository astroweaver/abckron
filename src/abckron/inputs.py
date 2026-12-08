"""EB-Kron inputs from the measured columns of a catalog.

Ported and generalized from the v03b study code (MINERVA study, the study code):
`eb.eb_inputs`, `eb.env_class`, `v2_method.switch_mask`, `v2_method.halo_flag` and
`v2_method.v21_inputs`. One code path serves EB-Kron v2.1 and v3; the differences are config keys
(REVIEW Section 9.2):

| key | v2.1 | v3 |
|---|---|---|
| `[method] crowd_rules` | d_seg, zeta_iso, mfrac_iso2 | d_seg |
| `[method] kron_floor_pix` | 2.5 | 0 (no floor) |
| `[method] f_sys` | 0.01, 0.02 | 0, 0 (used in the likelihood) |
| `[method] depth_floor` | 0 (none) | 0.3 |
| `[prior] area` | iso: A_iso | isodep: A_iso * depth_eff**beta |
| `[prior] halo_area_cap` | before_rescale | after_rescale |

Bug fixes relative to the study code that do not change v2.1 numbers are unconditional:
B3 (a row with a non-finite Kron flux gets rho = 0, so the copied u is not counted twice; no such row
exists in MINERVA) and B5 (the halo cap of the reference aperture is applied to the aperture index
directly; the study code capped the isophotal area, which selects D070 only by rounding; both give
the same index). B2 (depth floor) changes numbers and is the config key `depth_floor`.
"""
from __future__ import annotations

import logging
from collections.abc import Mapping
from dataclasses import dataclass, fields
from typing import Any

import numpy as np

from abckron.config import Config
from abckron.constants import CONSTANTS, MethodConstants
from abckron.noise import NoiseModel
from abckron.psf import GrowthCurve

log = logging.getLogger(__name__)


@dataclass
class EBData:
    """Inputs of the EB-Kron likelihood for N sources (fluxes in image units, nJy).

    Attributes:
        u, su: point-source total F_A / EE(r_A) in the reference aperture and its noise.
        v, sv: PSF-corrected Kron total F_K / EE(R_K) and its noise; a dropped Kron measurement
            has v = u, sv = flat_factor * su, rho = 0 (flat likelihood in c).
        rho: correlation of the aperture and Kron noise (nested empty apertures).
        f_aper: raw flux in the reference aperture.
        aper_idx: index of the reference aperture.
        mag: conditioning magnitude m_u (from u, floored at mag_floor_sigma * su).
        env: environment class (0 isolated, 1 mild, 2 crowded).
        lg_area: log10 of the conditioning area (A_iso, or A' for isodep).
        r_kron: circularized Kron radius used for v (pixels).
        kron_used: False where the Kron measurement was dropped (switch, halo guard, non-finite).
        zeta: one-sided annulus light around the Kron aperture in Kron-noise units (zeta_K).
    """

    u: np.ndarray
    su: np.ndarray
    v: np.ndarray
    sv: np.ndarray
    rho: np.ndarray
    f_aper: np.ndarray
    aper_idx: np.ndarray
    mag: np.ndarray
    env: np.ndarray
    lg_area: np.ndarray
    r_kron: np.ndarray
    kron_used: np.ndarray
    zeta: np.ndarray

    def __len__(self) -> int:
        return self.u.size

    def take(self, idx: np.ndarray | slice) -> EBData:
        """Rows `idx` of every array."""
        return EBData(**{f.name: getattr(self, f.name)[idx] for f in fields(self)})


@dataclass
class InputFlags:
    """Per-row flags and diagnostics produced with the inputs (they do not enter the likelihood).

    Attributes:
        flag_halo: halo guard fired (zown_u > halo_crit).
        zown_u: own-segment dipole over u of the halo-denominator aperture.
        flag_crowded: crowding rule of the Kron-free switch (at any S/N).
        flag_switched: Kron dropped by the switch (crowded and u/su < switch_max_snr).
        flag_bad_kron: non-finite Kron total v.
        flag_kron_masked: d_seg below the flag threshold or Kron masked fraction at least the threshold.
        flag_depth: depth below the flag threshold, or not finite.
        depth_eff: depth factor used for the noise and the area (after the depth floor).
    """

    flag_halo: np.ndarray
    zown_u: np.ndarray
    flag_crowded: np.ndarray
    flag_switched: np.ndarray
    flag_bad_kron: np.ndarray
    flag_kron_masked: np.ndarray
    flag_depth: np.ndarray
    depth_eff: np.ndarray


def required_columns(cfg: Config) -> list[str]:
    """Measured columns the inputs read: 17 for v2.1, 15 for v3 (REVIEW 8.2, package plan Section 2)."""
    m = cfg.method
    cols = ["tnpix", "depth", "r_kron_circ", "f_auto_nofill" if m.nofill else "f_auto", "kron_area_masked_frac",
            "nn_dist_pix", "zeta_px", "d_seg", "zown"]
    if "zeta_iso" in m.crowd_rules:
        cols.append("zamp_iso")
    if "mfrac_iso2" in m.crowd_rules:
        cols.append("mfrac_iso2")
    return cols + cfg.aperture_columns


def columns_as_arrays(table: Any, names: list[str]) -> dict[str, np.ndarray]:
    """Float arrays of the named columns of an astropy Table or a mapping; masked values become NaN."""
    missing = [c for c in names if c not in (table.colnames if hasattr(table, "colnames") else table)]
    if missing:
        raise KeyError(f"measured table lacks the input columns {missing}")
    out = {}
    for c in names:
        a = table[c]
        if hasattr(a, "filled") and np.ma.isMaskedArray(a):
            a = a.filled(np.nan)
        out[c] = np.asarray(a, dtype=float)
    return out


def use_aper_index(tnpix: np.ndarray, diameters_arcsec: tuple[float, ...], pixel_scale_arcsec: float) -> np.ndarray:
    """aperpy SUPER aperture: index of the largest diameter below the isophotal diameter (default 0)."""
    iso_diam = 2 * np.sqrt(np.asarray(tnpix, float) * pixel_scale_arcsec**2 / np.pi)
    idx = np.zeros(iso_diam.size, dtype=int)
    for j, d in enumerate(diameters_arcsec):
        idx[iso_diam > d] = j
    return idx


def iso_reference(tnpix: np.ndarray, cfg: Config, flag_halo: np.ndarray, flag_crowded: np.ndarray
                  ) -> tuple[np.ndarray, np.ndarray]:
    """Rows with the isophotal reference aperture and its radius (`[method] ref_aper_iso_div` > 0).

    Labbe et al. (2003): radius r_iso / ref_aper_iso_div with r_iso = sqrt(A_iso / pi), clipped to the photometry
    apertures; halo-flagged rows are capped at the halo_cap_idx circle. Scope "all" uses it for every row,
    "crowded" only where the Kron-free crowding rule fires (the other rows keep the capped use_aper).
    """
    m, radii = cfg.method, cfg.aperture_radii_pix
    n = np.asarray(tnpix).size
    if not m.ref_aper_iso_div > 0:
        return np.zeros(n, bool), np.full(n, np.nan)
    r = np.sqrt(np.clip(np.asarray(tnpix, float), 1, None) / np.pi) / m.ref_aper_iso_div
    r = np.clip(r, radii[0], radii[-1])
    r = np.where(flag_halo, np.minimum(r, radii[m.halo_cap_idx]), r)
    rows = np.ones(n, bool) if m.ref_aper_iso_scope == "all" else np.asarray(flag_crowded, bool)
    return rows, r


def flux_at_radius(fap: np.ndarray, radii: np.ndarray, r: np.ndarray) -> np.ndarray:
    """Aperture flux at radius r (pixels), linear in log r between the photometry apertures (r inside the grid)."""
    lr = np.log(np.asarray(radii, float))
    x = np.log(np.clip(np.nan_to_num(np.asarray(r, float), nan=radii[0]), radii[0], radii[-1]))
    j = np.clip(np.searchsorted(lr, x, side="right") - 1, 0, lr.size - 2)
    t = np.clip((x - lr[j]) / (lr[j + 1] - lr[j]), 0, 1)
    rows = np.arange(x.size)
    return (1 - t) * fap[rows, j] + t * fap[rows, j + 1]


def env_class(masked_frac: np.ndarray, nn_dist_pix: np.ndarray, r_kron_pix: np.ndarray, isolated_nn_rk: float,
              k: MethodConstants = CONSTANTS) -> np.ndarray:
    """Neighbor environment of the error kernel from geometry alone (zeta_K is added by the caller).

    0 isolated: masked fraction below 1e-3 and nearest detection beyond `isolated_nn_rk` Kron radii
    (`[method] env_isolated_nn_rk`, v2.1: 3); 2 crowded: masked fraction at least 0.05 or nearest detection
    within 1.5 Kron radii; 1 otherwise.
    """
    mf = np.nan_to_num(np.asarray(masked_frac, float), nan=0.0)
    rk = np.clip(np.nan_to_num(np.asarray(r_kron_pix, float), nan=k.r_kron_nan_pix), k.r_kron_min_pix, None)
    ratio = np.asarray(nn_dist_pix, float) / rk
    ratio = np.nan_to_num(ratio, nan=np.inf, posinf=np.inf)
    cls = np.ones(mf.size, dtype=int)
    cls[(mf < k.env_isolated_mfrac_max) & (ratio > isolated_nn_rk)] = 0
    cls[(mf >= k.env_crowded_mfrac_min) | (ratio < k.env_crowded_nn_max)] = 2
    return cls


def crowding_mask(cols: Mapping[str, np.ndarray], cfg: Config, noise: NoiseModel, depth_eff: np.ndarray,
                  k: MethodConstants = CONSTANTS) -> np.ndarray:
    """Crowding rule of the Kron-free switch: any of the configured rules (v2.1: three, v3: d_seg)."""
    m = cfg.method
    mask = np.zeros(depth_eff.size, bool)
    if "d_seg" in m.crowd_rules:
        mask |= np.nan_to_num(cols["d_seg"], nan=k.d_seg_nan) < m.crowd_d_seg_pix
    if "zeta_iso" in m.crowd_rules:
        r0 = m.crowd_norm_radius_pix
        norm = np.pi * r0**2 / (noise.sig(r0) * depth_eff)
        mask |= np.nan_to_num(cols["zamp_iso"]) * norm > m.crowd_zeta_iso_crit
    if "mfrac_iso2" in m.crowd_rules:
        mask |= np.nan_to_num(cols["mfrac_iso2"]) >= m.crowd_mfrac_iso2_min
    return mask


def build_inputs(table: Any, cfg: Config, growth: GrowthCurve, noise: NoiseModel, zeta_k_crit: float,
                 beta: float, k: MethodConstants = CONSTANTS) -> tuple[EBData, InputFlags]:
    """Build the EB-Kron inputs and flags from measured columns.

    Args:
        table: astropy Table or mapping with the columns of `required_columns(cfg)`.
        cfg: configuration (`[field]`, `[photometry]`, `[method]`, `[prior]`, `[flags]` are read).
        growth: centered growth curve EE(r) of the Kron image.
        noise: empty-aperture noise model.
        zeta_k_crit: environment cut on zeta_K (calibrated value if the config says "calibrate").
        beta: depth exponent of the isodep area (ignored for area = "iso").

    Returns:
        The likelihood inputs and the per-row flags.
    """
    m = cfg.method
    cols = columns_as_arrays(table, required_columns(cfg))
    radii = cfg.aperture_radii_pix
    tnpix = cols["tnpix"]
    n = tnpix.size
    rows = np.arange(n)
    fap = np.stack([cols[c] for c in cfg.aperture_columns], 1)
    depth = cols["depth"]
    # B2: with a depth floor a non-finite depth also takes the floor (as the review's v3_inputs), so the row
    # keeps a finite total and flag_depth; without a floor (v2.1) a non-finite depth gives a NaN total.
    depth_eff = np.where(np.isfinite(depth), np.maximum(depth, m.depth_floor), m.depth_floor) if m.depth_floor > 0 \
        else depth

    # halo guard (v2.1): own-segment dipole over u of the uncapped use_aper (or of the reference aperture)
    idx_use = use_aper_index(tnpix, cfg.photometry.aperture_diameters_arcsec, cfg.field.pixel_scale_arcsec)
    idx_den = idx_use if m.halo_u == "use_aper" else np.minimum(idx_use, m.max_aper_idx)
    u_den = fap[rows, idx_den] / growth(radii[idx_den])
    zown_u = cols["zown"] / np.maximum(u_den, k.halo_u_floor)
    flag_halo = np.nan_to_num(zown_u, nan=0.0) > m.halo_crit

    # reference aperture: use_aper, halo rows capped at halo_cap_idx, rows capped at max_aper_idx (B5); with
    # max_aper_snr only rows whose S/N in the uncapped use_aper is below it are capped (bright galaxies keep their light)
    idx = np.where(flag_halo, np.minimum(idx_use, m.halo_cap_idx), idx_use)
    capped = np.minimum(idx, m.max_aper_idx)
    if np.isfinite(m.max_aper_snr):
        snr_use = fap[rows, idx] / (noise.sig(radii[idx]) * depth_eff)
        idx = np.where(np.nan_to_num(snr_use, nan=0.0) < m.max_aper_snr, capped, idx)
    else:
        idx = capped
    fa = fap[rows, idx]
    r_a = radii[idx]
    # Labbe et al. (2003) isophotal reference aperture (off unless ref_aper_iso_div > 0)
    crowded = crowding_mask(cols, cfg, noise, depth_eff, k)
    iso_rows, r_iso = iso_reference(tnpix, cfg, flag_halo, crowded)
    if iso_rows.any():
        fa = np.where(iso_rows, flux_at_radius(fap, radii, r_iso), fa)
        r_a = np.where(iso_rows, r_iso, r_a)
        near = np.argmin(np.abs(np.log(radii)[None, :] - np.log(np.where(iso_rows, r_iso, 1.0))[:, None]), 1)
        idx = np.where(iso_rows, near, idx)
    ee_a = growth(r_a)
    u = fa / ee_a
    su = noise.sig(r_a) * depth_eff / ee_a

    # Kron measurement
    rk = cols["r_kron_circ"]
    fk = cols["f_auto_nofill" if m.nofill else "f_auto"]
    mfrac = np.clip(np.nan_to_num(cols["kron_area_masked_frac"]), 0, k.mfrac_clip)
    rk_eff = np.clip(np.nan_to_num(rk, nan=k.r_kron_nan_pix), k.r_kron_min_pix, None)
    if m.kron_floor_pix > 0:
        j = int(np.argmin(np.abs(radii - m.kron_floor_pix)))
        small = rk_eff < radii[j]
        fk = np.where(small, fap[:, j], fk)
        mfrac = np.where(small, 0.0, mfrac)
        rk_eff = np.maximum(rk_eff, radii[j])
    ee_k = growth(rk_eff)
    v = fk / ee_k
    sv = noise.sig(rk_eff) * depth_eff * (np.sqrt(1 - mfrac) if m.nofill else np.sqrt(1 / (1 - mfrac))) / ee_k
    rho = noise.rho(np.minimum(r_a, rk_eff), np.maximum(r_a, rk_eff))

    # environment class of the error kernel
    env = env_class(mfrac, cols["nn_dist_pix"], rk, m.env_isolated_nn_rk, k)
    zeta = cols["zeta_px"] * np.pi * rk_eff**2 / (noise.sig(rk_eff) * depth_eff)
    env = np.where(np.nan_to_num(zeta, nan=0.0) > zeta_k_crit, 2, env)

    # non-finite Kron total: flat likelihood (B3: rho = 0, so u is not counted twice)
    bad = ~np.isfinite(v)
    v, sv, rho = np.where(bad, u, v), np.where(bad, k.flat_factor * su, sv), np.where(bad, 0.0, rho)

    # Kron-free switch for crowded sources below the S/N crossover
    sw = crowded & (u / su < m.switch_max_snr)
    v, sv, rho = np.where(sw, u, v), np.where(sw, k.flat_factor * su, sv), np.where(sw, 0.0, rho)

    mag = cfg.field.zeropoint_ab - 2.5 * np.log10(np.maximum(u, k.mag_floor_sigma * su))

    # conditioning area: halo rows capped at the halo_cap_idx circle; isodep rescales by depth_eff**beta
    cap_area = np.pi * radii[m.halo_cap_idx] ** 2
    lg_area = np.log10(np.clip(np.where(flag_halo, np.minimum(tnpix, cap_area), tnpix), 1, None))
    if cfg.prior.area == "isodep":
        lg_area = lg_area + beta * np.log10(depth_eff)
        if cfg.prior.halo_area_cap == "after_rescale":
            lg_area = np.where(flag_halo, np.minimum(lg_area, np.log10(cap_area)), lg_area)

    # halo guard: Kron likelihood flat at any S/N
    v, sv, rho = np.where(flag_halo, u, v), np.where(flag_halo, k.flat_factor * su, sv), np.where(flag_halo, 0.0, rho)
    kron_used = ~(bad | sw | flag_halo)

    f = cfg.flags
    flag_kron_masked = ((np.nan_to_num(cols["d_seg"], nan=k.d_seg_nan) < f.kron_masked_d_seg_pix)
                        | (np.nan_to_num(cols["kron_area_masked_frac"]) >= f.kron_masked_frac))
    flag_depth = ~(depth >= f.depth_below)
    if bad.any():
        log.warning("%d rows have a non-finite Kron total; their Kron measurement is dropped", int(bad.sum()))
    d = EBData(u, su, v, sv, rho, fa, idx, mag, env, lg_area, rk_eff, kron_used, zeta)
    flags = InputFlags(flag_halo, zown_u, crowded, sw, bad, flag_kron_masked, flag_depth, depth_eff)
    return d, flags
