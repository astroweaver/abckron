"""Calibration of a abckron model for one field (the lookup and the EB-Kron parts): zeta_k_crit, error kernel, beta, prior and f_err.

Every step reads the field's own data; nothing is transferred from another field except a frozen
kernel file (REVIEW 4.5, package plan Section 11). Steps:

1. zeta_k_crit (`[method] zeta_k_crit = "calibrate"`): the `zeta_k_percentile` percentile (99th) of
   zeta_K over isolated G injections (Kron masked fraction < 1e-3 and nearest detection beyond
   5 Kron radii; study `zeta_crit.py`).
2. Error kernel (`[kernel] mode`): "fit" fits a Gaussian mixture per (environment, Kron size) cell to
   the conditional Kron residuals w of G injections against their noiseless models (study
   `fit_kernel.py`, `eb.fit_kernel`); "frozen" reads a kernel file; "gaussian" is a unit Gaussian.
   With G injections, the tail test compares per cell the observed P(w > 3) and P(w > 10) with the
   kernel's (binomial errors) and returns "keep" or "refit" (REVIEW 4.4). Cells marked
   "gaussian_moments" in `[kernel] cells` become one Gaussian with the mixture's mean and sd (K5m)
   when the model is built.
   Every scored G injection is used, from all sky blocks. The study used only its TRAIN blocks and kept the
   TEST blocks as a held-out check; the package validates on fresh seeds instead (2026-12-07), so the same
   number of rows needs half the trials.
3. beta (`[prior] area = "isodep"`, `beta = "calibrate"`): `[prior] beta_fit` rule on the real catalog.
4. Prior: NPMLE g(c | m_u, lg A) on the selected real rows; "auto" grids from the catalog.
5. f_err (`[errors] inflation = "calibrate"`): per error class (env 0, env 1, env 2 with Kron used,
   Kron dropped) the 68th percentile of |pull| of R injections at catalog S/N >= 5, closure-weighted
   (review `v3_dev.py`).

Kernel residuals are computed with the configured inputs (aperture cap, Kron floor, depth floor)
but without the Kron-free switch and the halo guard, which would replace the Kron measurement. Rows
where a 2% systematic (KERNEL_SYS_FRAC, the study's F_SYS_V at fit time) would exceed
`[kernel] max_sys_ratio` of the Kron noise are excluded, as in the study.
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import logging
import time
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np
from astropy.table import Table, vstack

from abckron.config import BetaFitConfig, Config, ErrorsConfig, Grid, check_measurement_meta
from abckron.constants import CONSTANTS, N_ENV, default_c_grid
from abckron.inject.run import scored_mask
from abckron.inputs import EBData, build_inputs, flux_at_radius, iso_reference, use_aper_index
from abckron.model import (
    N_ERR_CLASSES,
    EBModel,
    EBPrior,
    ErrorKernel,
    conditional_residual,
    fit_kernel,
    fit_prior,
    size_class,
)
from abckron.noise import NoiseModel, check_table_noise, load_noise
from abckron.psf import GrowthCurve

log = logging.getLogger(__name__)

ZETA_ISOLATED_MFRAC = 1e-3          # zeta_k_crit: isolated = Kron masked fraction below this ...
ZETA_ISOLATED_NN_RK = 5.0           # ... and nearest detection beyond this many Kron radii (zeta_crit.py)
ZETA_MIN_ISOLATED = 10              # zeta_k_crit: fewer isolated injections is an error ...
ZETA_WARN_ISOLATED = 1000           # ... fewer than this a WARNING (the 99th percentile rests on ~1% of them)
KERNEL_SYS_FRAC = 0.02              # fractional systematic of the kernel-row cut (study F_SYS_V at fit time)
TAIL_THRESHOLDS = (3.0, 10.0)       # kernel tail test: P(w > t)
TAIL_Z_CRIT = 3.0                   # |obs - pred| / binomial sigma above this in any cell: "refit"
TAIL_ADVICE = {"untested": "; no cell has min_n G residuals: the kernel is adopted untested (inject more G "
                           "trials; docs/recalibration.md step 5)",
               "refit": "; calibrate again with --kernel fit and compare both models with abckron validate"}
BETA_MAG_STEP = 0.5                 # magnitude bins of the beta rules
BETA_MIN_REGION = 50                # region_ratio: rows per region and bin (robust_prior.py)
BETA_MIN_DEPTH_BIN = 10             # binned_slope: rows per depth bin (verifyR5_beta.py)
BETA_WARN_DEPTH_SPAN_DEX = 0.3      # warn when the depth bins span less than this in lg depth_eff
AUTO_PERCENTILES = (0.1, 99.9)      # "auto" prior grids
AUTO_STEPS = {"mag": 0.5, "area": 0.25}
F_ERR_QUANTILE = 0.68
F_ERR_SNR_MIN = 5.0
F_ERR_MIN_N = 30                    # a class with fewer R injections keeps f_err = 1
ERR_CLASSES = ("env0", "env1", "env2", "dropped")


def rules() -> dict[str, Any]:
    """The constants of the calibration rules (recorded in calibration.json)."""
    return {"zeta_isolated_mfrac": ZETA_ISOLATED_MFRAC, "zeta_isolated_nn_rk": ZETA_ISOLATED_NN_RK,
            "zeta_min_isolated": ZETA_MIN_ISOLATED, "zeta_warn_isolated": ZETA_WARN_ISOLATED,
            "beta_warn_depth_span_dex": BETA_WARN_DEPTH_SPAN_DEX, "kernel_sys_frac": KERNEL_SYS_FRAC,
            "tail_thresholds": list(TAIL_THRESHOLDS), "tail_z_crit": TAIL_Z_CRIT,
            "beta_mag_step": BETA_MAG_STEP, "beta_min_region": BETA_MIN_REGION,
            "beta_min_depth_bin": BETA_MIN_DEPTH_BIN, "auto_percentiles": list(AUTO_PERCENTILES),
            "auto_steps": AUTO_STEPS, "f_err_quantile": F_ERR_QUANTILE, "f_err_snr_min": F_ERR_SNR_MIN,
            "f_err_min_n": F_ERR_MIN_N}


# ------------------------------------------------------------------------------------------------
# rows
# ------------------------------------------------------------------------------------------------
def g_rows(tables: list[Table]) -> Table | None:
    """Scored G injections of every sky block, stacked (None without tables)."""
    parts = []
    for t in tables:
        kinds = set(np.asarray(t["set"]).astype(str))
        if kinds != {"G"}:
            raise ValueError(f"zeta_k_crit and the kernel need G injections, got sets {sorted(kinds)}")
        parts.append(t[scored_mask(t)])
    if not parts:
        return None
    out = vstack(parts, metadata_conflicts="silent") if len(parts) > 1 else parts[0]
    log.info("G rows: %d scored (from %d tables)", len(out), len(parts))
    return out


def real_rows(table: Table) -> Table:
    """Rows of the measured real catalog the prior is fitted on: `selected` (if present) and finite depth."""
    keep = np.isfinite(np.asarray(table["depth"], float))
    if "selected" in table.colnames:
        keep &= np.asarray(table["selected"], bool)
    log.info("real catalog: %d of %d rows selected for the prior", int(keep.sum()), len(table))
    return table[keep]


def kernel_config(cfg: Config) -> Config:
    """The configuration with the Kron-free switch and the halo guard off (Kron measurement kept on every row)."""
    return replace(cfg, method=replace(cfg.method, crowd_rules=(), halo_crit=np.inf))


# ------------------------------------------------------------------------------------------------
# zeta_k_crit
# ------------------------------------------------------------------------------------------------
def calibrate_zeta_k_crit(g_all: Table, cfg: Config, growth: GrowthCurve, noise: NoiseModel) -> dict[str, Any]:
    """zeta_k_crit from isolated G injections (study `zeta_crit.py`; g_all: the scored G rows, `g_rows`).

    zeta_K is computed as in `build_inputs` (Kron radius after the guards and the configured floor, depth
    after the configured floor). Isolated: Kron masked fraction < ZETA_ISOLATED_MFRAC and nearest
    detection beyond ZETA_ISOLATED_NN_RK Kron radii, finite zeta_K.
    """
    d, _ = build_inputs(g_all, kernel_config(cfg), growth, noise, np.inf, 0.0)
    mfrac = np.nan_to_num(np.asarray(g_all["kron_area_masked_frac"], float))
    iso = (mfrac < ZETA_ISOLATED_MFRAC) & (np.asarray(g_all["nn_dist_pix"], float) > ZETA_ISOLATED_NN_RK * d.r_kron) \
        & np.isfinite(d.zeta)
    if iso.sum() < ZETA_MIN_ISOLATED:
        raise ValueError(f"zeta_k_crit: only {int(iso.sum())} isolated G injections")
    q = cfg.method.zeta_k_percentile
    crit = float(np.percentile(d.zeta[iso], q))
    fin = np.isfinite(d.zeta)
    info = {"zeta_k_crit": crit, "percentile": q, "n_isolated": int(iso.sum()), "n_g": len(g_all),
            "percentiles_isolated": {str(p): float(np.percentile(d.zeta[iso], p)) for p in (50, 90, 95, 99)},
            "frac_above_all_train": float(np.mean(d.zeta[fin] > crit))}
    sparse = info["n_isolated"] < ZETA_WARN_ISOLATED
    info["sparse"] = sparse
    log.log(logging.WARNING if sparse else logging.INFO,
            "zeta_k_crit %.4f (%g-th percentile of %d isolated G injections%s)", crit, q, info["n_isolated"],
            f"; fewer than {ZETA_WARN_ISOLATED}: the percentile rests on {int(round((1 - q / 100) * iso.sum()))} "
            "injections, inject more G trials" if sparse else "")
    return info


# ------------------------------------------------------------------------------------------------
# kernel
# ------------------------------------------------------------------------------------------------
def kernel_residuals(g_all: Table, cfg: Config, growth: GrowthCurve, noise: NoiseModel, zeta_k_crit: float
                     ) -> Table:
    """Conditional Kron residuals w of G injections against their noiseless models.

    u_model: noiseless model flux in the reference aperture at the measured centroid over EE; v_model:
    noiseless model in the measured Kron ellipse (no fill if `[method] nofill`) over EE(R_K), or the
    floor circle's model flux where the Kron floor applies. Column `ok` marks the rows a kernel fit and
    the tail test use: finite w and model fluxes, a finite Kron flux, and a systematic ratio
    KERNEL_SYS_FRAC |v| / k0 below `[kernel] max_sys_ratio`.
    """
    kcfg = kernel_config(cfg)
    d, fl = build_inputs(g_all, kcfg, growth, noise, zeta_k_crit, 0.0)
    radii = cfg.aperture_radii_pix
    n = len(d)
    model_ap = np.stack([np.asarray(g_all[f"model_{c}"], float) for c in cfg.aperture_columns], 1)
    um = model_ap[np.arange(n), d.aper_idx] / growth(radii[d.aper_idx])
    iso_rows, r_iso = iso_reference(np.asarray(g_all["tnpix"], float), kcfg, fl.flag_halo, fl.flag_crowded)
    if iso_rows.any():
        um = np.where(iso_rows, flux_at_radius(model_ap, radii, r_iso) / growth(np.nan_to_num(r_iso, nan=radii[0])), um)
    vk = np.asarray(g_all["model_f_auto_nofill" if cfg.method.nofill else "model_f_auto"], float)
    m = cfg.method
    if m.kron_floor_pix > 0:
        j = int(np.argmin(np.abs(radii - m.kron_floor_pix)))
        rk = np.clip(np.nan_to_num(np.asarray(g_all["r_kron_circ"], float), nan=CONSTANTS.r_kron_nan_pix),
                     CONSTANTS.r_kron_min_pix, None)
        vk = np.where(rk < radii[j], model_ap[:, j], vk)
    vm = vk / growth(d.r_kron)
    w = conditional_residual(d, um, vm)
    rho = np.clip(d.rho, -CONSTANTS.rho_clip, CONSTANTS.rho_clip)
    sys_ratio = KERNEL_SYS_FRAC * np.abs(d.v) / (d.sv * np.sqrt(1 - rho**2))
    ok = np.isfinite(w) & np.isfinite(um) & np.isfinite(vm) & ~fl.flag_bad_kron & (sys_ratio < cfg.kernel.max_sys_ratio)
    out = Table({"trial": g_all["trial"], "block": g_all["block"], "kind": g_all["kind"],
                 "re_arcsec": g_all["re_arcsec"], "w": w, "snr_u": d.u / d.su, "env": d.env, "r_kron": d.r_kron,
                 "size": size_class(d.r_kron, np.asarray(cfg.kernel.size_edges_pix, float)), "zeta": d.zeta,
                 "sys_ratio": sys_ratio, "ok": ok})
    log.info("kernel residuals: %d G rows, %d used (finite, systematic ratio < %g)", n, int(ok.sum()),
             cfg.kernel.max_sys_ratio)
    return out


def kernel_tail_test(res: Table, kernel: ErrorKernel, min_n: int) -> dict[str, Any]:
    """Per-cell tail fractions P(w > t) of the field's residuals against the kernel (REVIEW 4.4).

    For every (environment, size) cell with at least `min_n` residuals: observed fraction, kernel
    prediction, binomial sigma of the observed fraction sqrt(p (1 - p) / n) with p the prediction
    (floored at 1 / (2 n)) and z = (observed - predicted) / sigma. Verdict "refit" if any |z| exceeds
    TAIL_Z_CRIT, else "keep"; cells below min_n are listed as sparse and not tested.
    """
    ok = np.asarray(res["ok"], bool)
    w, env, size = (np.asarray(res[c])[ok] for c in ("w", "env", "size"))
    cells, worst = [], 0.0
    for e in range(N_ENV):
        for b in range(kernel.pi.shape[1]):
            sel = (env == e) & (size == b)
            n = int(sel.sum())
            cell: dict[str, Any] = {"env": e, "size": b, "n": n}
            if n >= min_n:
                for t in TAIL_THRESHOLDS:
                    pred = float(kernel.tail_probability(t)[e, b])
                    obs = float(np.mean(w[sel] > t))
                    p = max(pred, 0.5 / n)
                    sig = float(np.sqrt(p * (1 - p) / n))
                    z = (obs - pred) / sig
                    worst = max(worst, abs(z))
                    cell[f"gt{t:g}"] = {"observed": obs, "predicted": pred, "sigma": sig, "z": z,
                                        "observed_err": float(np.sqrt(max(obs * (1 - obs), 0.25 / n) / n))}
            else:
                cell["sparse"] = True
            cells.append(cell)
    tested = [c for c in cells if not c.get("sparse")]
    verdict = "refit" if worst > TAIL_Z_CRIT else "keep"
    if not tested:
        verdict = "untested"
    level = logging.WARNING if verdict != "keep" else logging.INFO
    log.log(level, "kernel tail test: %d of %d cells tested (n >= %d), max |z| %.2f: %s%s", len(tested), len(cells),
            min_n, worst, verdict, TAIL_ADVICE.get(verdict, ""))
    if tested and len(tested) < len(cells):
        log.info("kernel tail test: cells below n = %d not tested: %s", min_n,
                 [(c["env"], c["size"], c["n"]) for c in cells if c.get("sparse")])
    return {"verdict": verdict, "max_abs_z": worst, "z_crit": TAIL_Z_CRIT, "min_n": min_n, "n_tested": len(tested),
            "cells": cells}


def kernel_k5m_moments(kernel: ErrorKernel) -> dict[str, list]:
    """Mean and sd of every cell's mixture (the K5m Gaussian moments)."""
    m = (kernel.pi * kernel.mu).sum(-1)
    sd = np.sqrt((kernel.pi * (kernel.s**2 + kernel.mu**2)).sum(-1) - m**2)
    return {"mean": m.tolist(), "sd": sd.tolist()}


# ------------------------------------------------------------------------------------------------
# beta
# ------------------------------------------------------------------------------------------------
def catalog_snr(table: Table, cfg: Config, noise: NoiseModel, depth: np.ndarray) -> np.ndarray:
    """Catalog S/N: flux in the uncapped use_aper over the noise model at its radius times the depth."""
    idx = use_aper_index(np.asarray(table["tnpix"], float), cfg.photometry.aperture_diameters_arcsec,
                         cfg.field.pixel_scale_arcsec)
    fap = np.stack([np.asarray(table[c], float) for c in cfg.aperture_columns], 1)
    return fap[np.arange(idx.size), idx] / (noise.sig(cfg.aperture_radii_pix[idx]) * depth)


def beta_rule(lg_area: np.ndarray, mag: np.ndarray, depth: np.ndarray, snr: np.ndarray, bf: BetaFitConfig
              ) -> dict[str, Any]:
    """beta from per-source lg A_iso, m_u, depth_eff and catalog S/N with the rule `bf` (`[prior] beta_fit`).

    region_ratio (review `robust_prior.py`): in 0.5 mag bins of m_u with more than BETA_MIN_REGION rows in
    both regions (depth below / above bf.depth_split), the ratio of the deep-minus-shallow difference of
    median lg A_iso to the shallow-minus-deep difference of median lg depth; beta is the median ratio.
    binned_slope (review `verifyR5_beta.py`, depth bins by quantile): lg A_iso minus the median of its
    0.5 mag bin, median residual per lg depth bin (at least BETA_MIN_DEPTH_BIN rows), beta = minus the
    slope of a sqrt(n)-weighted linear fit of bin medians on bin median lg depth.

    Also returned: beta_err (binned_slope: standard error of the slope from the scatter of the bin medians;
    region_ratio: 1.2533 x NMAD / sqrt(n) of the per-bin ratios) and lgdep_span_dex, the lg depth range of the
    bins; below BETA_WARN_DEPTH_SPAN_DEX a WARNING is logged.
    """
    lo, hi = bf.mag_range
    lgd = np.log10(depth)
    base = (snr >= bf.snr_min) & np.isfinite(lg_area) & np.isfinite(lgd) & np.isfinite(mag)
    half = BETA_MAG_STEP / 2
    if bf.rule == "region_ratio":
        deep = depth < bf.depth_split
        rows = []
        for m0 in np.arange(lo + half, hi - half + 1e-9, BETA_MAG_STEP):
            mm = base & (np.abs(mag - m0) < half)
            a, b = mm & deep, mm & ~deep
            if a.sum() > BETA_MIN_REGION and b.sum() > BETA_MIN_REGION:
                rows.append({"m": float(m0), "lga_deep": float(np.median(lg_area[a])),
                             "lga_shallow": float(np.median(lg_area[b])), "lgdep_deep": float(np.median(lgd[a])),
                             "lgdep_shallow": float(np.median(lgd[b])), "n_deep": int(a.sum()),
                             "n_shallow": int(b.sum())})
        if not rows:
            raise ValueError("beta region_ratio: no magnitude bin has both depth regions populated")
        ratios = [(r["lga_deep"] - r["lga_shallow"]) / (r["lgdep_shallow"] - r["lgdep_deep"]) for r in rows]
        err = 1.2533 * 1.4826 * float(np.median(np.abs(np.subtract(ratios, np.median(ratios))))) / np.sqrt(len(ratios))
        span = max(r["lgdep_shallow"] for r in rows) - min(r["lgdep_deep"] for r in rows)
        return _beta_log({"beta": float(np.median(ratios)), "beta_err": err if len(ratios) > 2 else float("nan"),
                          "bins": rows, "ratios": ratios, "lgdep_span_dex": float(span)}, bf)
    s = base & (mag >= lo) & (mag < hi)
    k = np.floor((mag - lo) / BETA_MAG_STEP).astype(int)
    res = np.full(mag.size, np.nan)
    for kk in np.unique(k[s]):
        mm = s & (k == kk)
        res[mm] = lg_area[mm] - np.median(lg_area[mm])
    edges = np.quantile(lgd[s], np.linspace(0, 1, bf.n_depth_bins + 1)) if s.any() else np.array([])
    rows = []
    for j, (a, z) in enumerate(zip(edges[:-1], edges[1:], strict=True)):
        mm = s & (lgd >= a) & ((lgd < z) if j < edges.size - 2 else (lgd <= z))
        if mm.sum() >= BETA_MIN_DEPTH_BIN:
            rows.append({"lgdep_lo": float(a), "lgdep_hi": float(z), "n": int(mm.sum()),
                         "median_lgdep": float(np.median(lgd[mm])), "median_res": float(np.median(res[mm]))})
    if len({r["median_lgdep"] for r in rows}) < 2:
        raise ValueError("beta binned_slope: fewer than two populated depth bins (no depth contrast?)")
    x = np.array([r["median_lgdep"] for r in rows])
    y = np.array([r["median_res"] for r in rows])
    nn = np.array([r["n"] for r in rows], float)
    beta = -float(np.polyfit(x, y, 1, w=np.sqrt(nn))[0])
    return _beta_log({"beta": beta, "beta_err": _slope_err(x, y, np.sqrt(nn)), "bins": rows,
                      "lgdep_span_dex": float(np.ptp(x))}, bf)


def _beta_log(out: dict[str, Any], bf: BetaFitConfig) -> dict[str, Any]:
    """Log beta with its error and depth span; a WARNING if the depth bins span less than BETA_WARN_DEPTH_SPAN_DEX."""
    narrow = out["lgdep_span_dex"] < BETA_WARN_DEPTH_SPAN_DEX
    out["narrow_depth_range"] = narrow
    log.log(logging.WARNING if narrow else logging.INFO, "beta %.4f +- %.4f (%s, m_u %.2f-%.2f, S/N >= %g; depth "
            "bins span %.2f dex in lg depth%s)", out["beta"], out["beta_err"], bf.rule, *bf.mag_range, bf.snr_min,
            out["lgdep_span_dex"], f"; below {BETA_WARN_DEPTH_SPAN_DEX} dex the depth contrast cannot constrain "
            "beta: consider area = 'iso' or a fixed beta" if narrow else "")
    return out


def _slope_err(x: np.ndarray, y: np.ndarray, w: np.ndarray) -> float:
    """Standard error of the slope of a weighted linear fit, from the scatter of the points (NaN below 3)."""
    if x.size < 3:
        return float("nan")
    a = np.vstack([x, np.ones_like(x)]).T * w[:, None]
    coef, *_ = np.linalg.lstsq(a, y * w, rcond=None)
    s2 = np.sum((y * w - a @ coef) ** 2) / (x.size - 2)
    return float(np.sqrt(s2 * np.linalg.inv(a.T @ a)[0, 0]))


def fit_beta(real: Table, cfg: Config, growth: GrowthCurve, noise: NoiseModel, zeta_k_crit: float) -> dict[str, Any]:
    """beta of the depth-rescaled area A' = A_iso depth_eff**beta from the real catalog (`[prior] beta_fit`).

    Uses m_u, lg A_iso (halo rows capped at the halo_cap_idx circle), depth_eff and the catalog S/N with
    depth_eff (`beta_rule`). On MINERVA the region_ratio rule gives 0.528143289615492, the review value.
    """
    bf = cfg.prior.beta_fit
    iso_cfg = replace(cfg, prior=replace(cfg.prior, area="iso", beta=0.0))
    d, fl = build_inputs(real, iso_cfg, growth, noise, zeta_k_crit, 0.0)
    out = beta_rule(d.lg_area, d.mag, fl.depth_eff, catalog_snr(real, cfg, noise, fl.depth_eff), bf)
    return {"rule": bf.rule, "mag_range": list(bf.mag_range), "snr_min": bf.snr_min, "depth_split": bf.depth_split,
            "n_depth_bins": bf.n_depth_bins, **out}


# ------------------------------------------------------------------------------------------------
# prior
# ------------------------------------------------------------------------------------------------
def auto_centers(x: np.ndarray, step: float) -> np.ndarray:
    """Grid centers covering the AUTO_PERCENTILES range of x, rounded outward to multiples of step."""
    x = np.asarray(x, float)
    lo, hi = np.percentile(x[np.isfinite(x)], AUTO_PERCENTILES)
    return Grid(float(np.floor(lo / step) * step), float(np.ceil(hi / step) * step), step).values()


def prior_centers(cfg: Config, d: EBData) -> tuple[np.ndarray, np.ndarray]:
    """Magnitude and log-area centers of the prior: the configured grids, or "auto" from the catalog inputs."""
    pc = cfg.prior
    mc = auto_centers(d.mag, AUTO_STEPS["mag"]) if isinstance(pc.mag_centers, str) else pc.mag_centers.values()
    ac = (auto_centers(d.lg_area, AUTO_STEPS["area"]) if isinstance(pc.area_centers_log10pix, str)
          else pc.area_centers_log10pix.values())
    return mc, ac


def fit_field_prior(real: Table, cfg: Config, growth: GrowthCurve, noise: NoiseModel, kernel_used: ErrorKernel,
                    zeta_k_crit: float, beta: float) -> tuple[EBPrior, dict[str, Any]]:
    """NPMLE prior of the configuration on the real rows (kernel_used: after the K5m conversion)."""
    d, fl = build_inputs(real, cfg, growth, noise, zeta_k_crit, beta)
    fin = np.isfinite(d.u) & np.isfinite(d.su) & np.isfinite(d.mag) & np.isfinite(d.lg_area) & (d.su > 0)
    if not fin.all():
        log.warning("prior: %d real rows with non-finite u, su, m_u or lg A are left out", int((~fin).sum()))
        d = d.take(fin)
    mc, ac = prior_centers(cfg, d)
    pc = cfg.prior
    prior = fit_prior(d, kernel_used, default_c_grid(), cfg.method.f_sys, mc, ac, pc.kernel_mag, pc.kernel_area_dex,
                      pc.n_iter, em_init=pc.em_init, exclude_flat=pc.em_exclude_flat, tol_gap=pc.tol_gap,
                      start_floor=pc.start_floor)
    info = {"n_rows": len(d), "n_kron_used": int(np.sum(d.kron_used)), "n_halo": int(np.sum(fl.flag_halo[fin])),
            "mag_centers": [float(mc[0]), float(mc[-1]), float(mc[1] - mc[0]) if mc.size > 1 else 0.0],
            "area_centers": [float(ac[0]), float(ac[-1]), float(ac[1] - ac[0]) if ac.size > 1 else 0.0],
            "cells": int(mc.size * ac.size),
            "cells_kron_used_n_eff_below": {str(t): int(np.sum(prior.n_eff_kron_used < t)) for t in (5, 20)},
            "cells_kron_used_support_below": {str(t): int(np.sum(prior.support_kron_used < t)) for t in (5, 20)},
            "fit": prior.fit_info}
    return prior, info


# ------------------------------------------------------------------------------------------------
# f_err
# ------------------------------------------------------------------------------------------------
def weighted_quantile(x: np.ndarray, w: np.ndarray, q: float) -> float:
    """Weighted quantile as in the review's `v3_dev.wquant` (lower value at the crossing)."""
    o = np.argsort(x)
    cw = np.cumsum(w[o]) / w.sum()
    return float(x[o][min(np.searchsorted(cw, q), o.size - 1)])


def calibrate_f_err(model_unit: EBModel, r_sets: list[Any]) -> tuple[np.ndarray, dict[str, Any]]:
    """f_err per error class from scored R sets (`validate.ScoredSet`, closure-weighted) and a model without
    inflation: the F_ERR_QUANTILE weighted quantile of |pull| at catalog S/N >= F_ERR_SNR_MIN.

    A class with fewer than F_ERR_MIN_N rows keeps f_err = 1 (logged and listed under "fallback").
    """
    if not r_sets:
        raise ValueError("errors.inflation = 'calibrate' needs R injection sets")
    if not np.array_equal(model_unit.f_err, np.ones(N_ERR_CLASSES)):
        raise ValueError("f_err must be calibrated against a model without inflation")
    pulls, wts, cls = [], [], []
    for s in r_sets:
        if s.kind != "R":
            raise ValueError(f"f_err uses R sets, got {s.kind} ({s.name})")
        res = model_unit.apply(s.rows)
        m = s.snr >= F_ERR_SNR_MIN
        pulls.append(((np.asarray(res["total"]) - s.t_ref) / np.asarray(res["total_err"]))[m])
        wts.append(s.w[m])
        cls.append(np.where(np.asarray(res["flag_kron_dropped"], bool), 3, np.asarray(res["env"], int))[m])
    pull, w, c = np.concatenate(pulls), np.concatenate(wts), np.concatenate(cls)
    fin = np.isfinite(pull)
    if not fin.all():
        log.warning("f_err: %d non-finite pulls left out", int((~fin).sum()))
    f_err = np.ones(N_ERR_CLASSES)
    n_cls, fallback = [], []
    for k in range(N_ERR_CLASSES):
        sel = fin & (c == k)
        n_cls.append(int(sel.sum()))
        if sel.sum() >= F_ERR_MIN_N:
            f_err[k] = weighted_quantile(np.abs(pull[sel]), w[sel], F_ERR_QUANTILE)
        else:
            fallback.append(ERR_CLASSES[k])
            log.warning("f_err: %d R injections of class %s at S/N >= %g (fewer than %d); f_err = 1", int(sel.sum()),
                        ERR_CLASSES[k], F_ERR_SNR_MIN, F_ERR_MIN_N)
    log.info("f_err %s (n %s)", np.round(f_err, 3).tolist(), n_cls)
    return f_err, {"classes": list(ERR_CLASSES), "f_err": f_err.tolist(), "n": n_cls, "fallback": fallback,
                   "sets": [s.name for s in r_sets],
                   "definition": f"{F_ERR_QUANTILE:g} weighted quantile of |pull|, closure-weighted R injections, "
                                 f"catalog S/N >= {F_ERR_SNR_MIN:g}"}


# ------------------------------------------------------------------------------------------------
# full calibration
# ------------------------------------------------------------------------------------------------
@dataclass
class Calibration:
    """Result of `calibrate`.

    Attributes:
        model: the calibrated EBModel.
        report: every calibration number and diagnostic (calibration.json).
        kernel: the kernel before the K5m conversion (fitted, frozen or Gaussian).
        residuals: kernel residuals of the G injections (None without G sets).
    """

    model: EBModel
    report: dict[str, Any]
    kernel: ErrorKernel
    residuals: Table | None = None


def growth_curve(cfg: Config, psf_path: Path | None = None) -> GrowthCurve:
    """Centered growth curve of the matched PSF with the configured EE normalization."""
    return GrowthCurve.from_psf(psf_path or cfg.image_path("psf_matched"), cfg.aperture_radii_pix,
                                cfg.photometry.ee_norm, cfg.photometry.ee_floors)


def fit_lookup(model: EBModel, r_sets: list[Any]) -> tuple[Any, dict[str, Any]]:
    """v4 injection lookup from closure-weighted R sets: features and log10(true / u) of every scored row."""
    from abckron.lookup import LookupTable, features
    if not r_sets:
        raise ValueError('[method] estimator = "lookup" needs R injections')
    lc = model.config.lookup
    fs, ys, ws = [], [], []
    for s in r_sets:
        d, fl = model.inputs(s.rows)
        fs.append(features(s.rows, d, fl, model.config, model.growth, model.noise, model.zeta_k_crit))
        with np.errstate(divide="ignore", invalid="ignore"):
            ys.append(np.where(d.u > 0, np.log10(s.t_ref / d.u), np.nan))
        ws.append(np.asarray(s.w, float))
    f = {k: np.concatenate([x[k] for x in fs]) for k in fs[0]}
    table = LookupTable.fit(f, np.concatenate(ys), np.concatenate(ws), lc.features, lc.k, lc.local_linear)
    table.set_reach_reference()
    info = {"n": int(table.y.size), "n_rows": int(sum(len(s.rows) for s in r_sets)), "k": table.k,
            "features": list(table.names), "local_linear": table.local_linear, "reach_p99": table.reach_p99,
            "scale": dict(zip(table.names, table.scale.round(4).tolist()))}
    log.info("lookup: %d R injections, k %d, features %s", info["n"], table.k, info["features"])
    return table, info


def calibrate(cfg: Config, noise: NoiseModel, real: Table, g_tables: list[Table] | None = None,
              r_tables: list[Table] | None = None, growth: GrowthCurve | None = None,
              provenance: dict[str, Any] | None = None, set_names: list[str] | None = None) -> Calibration:
    """Calibrate a model for one field.

    Args:
        cfg: configuration (placeholders "calibrate" are filled here).
        noise: the field's noise model.
        real: measured real catalog (`abckron measure` output, or a table with the input columns).
        g_tables: G injection tables (all sky blocks: zeta_k_crit, kernel fit or tail test).
        r_tables: R injection tables (f_err).
        growth: growth curve (default: measured from `[images] psf_matched`).
        provenance: extra provenance for the model file.
        set_names: names of the R tables in the report.

    Raises:
        ValueError: a "calibrate" value or kernel fit lacks the injections it needs.
    """
    from abckron.validate import prepare_set, pull_stats

    t0 = time.time()
    g_tables, r_tables = list(g_tables or []), list(r_tables or [])
    for what, t in [("the real catalog", real)] + [(f"G table {i}", t) for i, t in enumerate(g_tables)] + \
            [(f"R table {i}", t) for i, t in enumerate(r_tables)]:
        check_table_noise(t, noise, what)
        check_measurement_meta(t.meta, cfg, what)
    growth = growth or growth_curve(cfg)
    report: dict[str, Any] = {"rules": rules(), "growth_norm": growth.norm}
    real_sel = real_rows(real)
    g_all = g_rows(g_tables)

    # 1. zeta_k_crit
    zeta_cal = cfg.method.zeta_k_crit == "calibrate"
    if zeta_cal and g_all is None:
        raise ValueError("method.zeta_k_crit = 'calibrate' needs G injections")
    if zeta_cal:
        report["zeta_k_crit"] = calibrate_zeta_k_crit(g_all, cfg, growth, noise)
    elif g_all is not None:          # diagnostic only: the configured value is used
        try:
            report["zeta_k_crit"] = calibrate_zeta_k_crit(g_all, cfg, growth, noise)
        except ValueError as e:
            log.warning("zeta_k_crit diagnostic not computed: %s", e)
            report["zeta_k_crit"] = {"not_computed": str(e)}
    zeta = report["zeta_k_crit"]["zeta_k_crit"] if zeta_cal else float(cfg.method.zeta_k_crit)
    report["zeta_k_crit_used"] = {"value": zeta, "source": "calibrated" if zeta_cal else "config"}

    # 2. kernel
    kc = cfg.kernel
    residuals = kernel_residuals(g_all, cfg, growth, noise, zeta) if g_all is not None else None
    if kc.mode == "fit":
        if residuals is None:
            raise ValueError("kernel mode 'fit' needs G injections")
        ok = np.asarray(residuals["ok"], bool)
        fit_info: dict[str, Any] = {}
        kernel = fit_kernel(np.asarray(residuals["w"])[ok], np.asarray(residuals["r_kron"])[ok],
                            np.asarray(residuals["env"])[ok], kc.size_edges_pix, kc.n_comp, kc.n_iter, kc.min_n,
                            info=fit_info)
        source = "fit"
    elif kc.mode == "frozen":
        kpath = cfg.path(kc.path)
        kernel = ErrorKernel.load(kpath)
        if not np.array_equal(kernel.size_edges_pix, np.asarray(kc.size_edges_pix, float)):
            raise ValueError(f"frozen kernel {kpath} has size edges {kernel.size_edges_pix.tolist()}, the config "
                             f"{list(kc.size_edges_pix)}")
        source = f"frozen:{kpath}"
    else:
        kernel, source = ErrorKernel.gaussian(kc.size_edges_pix), "gaussian"
    report["kernel"] = {"mode": kc.mode, "source": source, "cells": dataclasses.asdict(kc.cells),
                        "moments": kernel_k5m_moments(kernel)}
    if kc.mode == "fit":
        report["kernel"]["fit_cells"] = fit_info["cells"]
    if residuals is not None:
        report["kernel"]["tail_test"] = kernel_tail_test(residuals, kernel, kc.min_n)
        if kc.mode == "fit":
            report["kernel"]["tail_test"]["note"] = "in-sample (the kernel was fitted on these residuals)"
    kernel_used = kernel.with_gaussian_moments(kc.cells.moment_envs())

    # 3. beta
    beta_cal = cfg.prior.area == "isodep" and cfg.prior.beta == "calibrate"
    if beta_cal:
        report["beta"] = fit_beta(real_sel, cfg, growth, noise, zeta)
        beta = report["beta"]["beta"]
    else:
        beta = 0.0 if cfg.prior.area == "iso" else float(cfg.prior.beta)
        report["beta"] = {"beta": beta, "source": "config"}

    # 4. prior
    prior, report["prior"] = fit_field_prior(real_sel, cfg, growth, noise, kernel_used, zeta, beta)

    # 5. f_err
    prov = dict(provenance or {})
    prov["calibration"] = {"zeta_k_crit": zeta, "beta": beta, "kernel": source}
    if zeta_cal:
        prov["calibration"]["zeta_n_isolated"] = report["zeta_k_crit"]["n_isolated"]
    if "tail_test" in report["kernel"]:
        tt = report["kernel"]["tail_test"]
        prov["calibration"]["kernel_tail_test"] = f"{tt['verdict']} ({tt['n_tested']} of {len(tt['cells'])} cells, " \
                                                  f"max |z| {tt['max_abs_z']:.2f})"
    if kc.mode == "fit":
        prov["calibration"]["kernel_sparse_cells"] = fit_info["sparse_cells"]
    if beta_cal:
        prov["calibration"]["beta_err"] = report["beta"]["beta_err"]
    unit = EBModel.build(replace(cfg, errors=ErrorsConfig("none"), method=replace(cfg.method, estimator="eb")), growth, noise, kernel, prior,
                         zeta if zeta_cal else None, beta if beta_cal else None, None, prov)
    names = set_names or [f"R{i}" for i in range(len(r_tables))]
    r_sets = [prepare_set(t, cfg, noise, growth, name=nm, real=real) for nm, t in zip(names, r_tables, strict=True)]
    f_err = None
    if cfg.errors.inflation == "calibrate":
        f_err, report["f_err"] = calibrate_f_err(unit, r_sets)
        prov["calibration"]["f_err"] = f_err.tolist()
        prov["calibration"]["f_err_fallback"] = report["f_err"]["fallback"]
    model = EBModel.build(cfg, growth, noise, kernel, prior, zeta if zeta_cal else None, beta if beta_cal else None,
                          f_err, prov)
    if cfg.method.estimator == "lookup":
        model.lookup, report["lookup"] = fit_lookup(model, r_sets)
        prov["calibration"]["lookup"] = {k: report["lookup"][k] for k in ("n", "k", "features", "local_linear")}
    if r_sets:
        tots = [model.apply(s.rows) for s in r_sets]
        report["pulls_calibration_R"] = pull_stats(r_sets, [np.asarray(t["total"]) for t in tots],
                                                   [np.asarray(t["total_err"]) for t in tots], cfg.validate)
    report["seconds"] = round(time.time() - t0, 1)
    log.info("calibration done in %.0f s: zeta_k_crit %.4f, beta %.4f, kernel %s, f_err %s", report["seconds"], zeta,
             beta, source, model.f_err.round(3).tolist())
    return Calibration(model, report, kernel, residuals)


# ------------------------------------------------------------------------------------------------
# command
# ------------------------------------------------------------------------------------------------
def apply_kernel_spec(cfg: Config, spec: str | None) -> Config:
    """Override `[kernel] mode` (and path) from a `--kernel` value: "fit", "gaussian" or "frozen:PATH"."""
    if not spec:
        return cfg
    if spec in ("fit", "gaussian"):
        return replace(cfg, kernel=replace(cfg.kernel, mode=spec))
    if spec.startswith("frozen:") and len(spec) > len("frozen:"):
        path = Path(spec.removeprefix("frozen:")).expanduser().resolve()
        return replace(cfg, kernel=replace(cfg.kernel, mode="frozen", path=str(path)))
    raise ValueError(f"--kernel must be 'fit', 'gaussian' or 'frozen:PATH', got {spec!r}")


def check_inputs(cfg: Config, files: list[Path], g_paths: list[Path], r_paths: list[Path]) -> None:
    """Fail before any work if a file is missing or a "calibrate" value lacks the injections it needs."""
    need = list(files) + list(g_paths) + list(r_paths) + [cfg.image_path("psf_matched")]
    if cfg.kernel.mode == "frozen":
        need.append(cfg.path(cfg.kernel.path))
    missing = [str(p) for p in need if not Path(p).is_file()]
    if missing:
        raise FileNotFoundError(f"calibrate: missing input files {missing}")
    if not g_paths and (cfg.method.zeta_k_crit == "calibrate" or cfg.kernel.mode == "fit"):
        raise ValueError("calibrate: zeta_k_crit = 'calibrate' and kernel mode 'fit' need G injections (--inject-G)")
    if not r_paths and cfg.errors.inflation == "calibrate":
        raise ValueError("calibrate: errors.inflation = 'calibrate' needs R injections (--inject-R)")


def _read(path: Path) -> Table:
    from abckron.io import read_table
    t = read_table(path)
    t.convert_bytestring_to_unicode()
    return t


def run_calibrate(cfg: Config, noise_path: Path, real_path: Path, g_paths: list[Path], r_paths: list[Path],
                  runs_root: str | Path, command: str, kernel_spec: str | None = None) -> Path:
    """`abckron calibrate` into a new `runs_root/calibrate/vNN`.

    Writes ebmodel.json, calibration.json, error_kernel.json (the kernel before the K5m conversion),
    kernel_residuals.fits (with G sets), config.resolved.toml, MANIFEST.json, README.md and calibrate.log.
    """
    from abckron.io import file_sha256, write_table
    from abckron.rundir import next_version_dir, run_log, write_manifest, write_readme

    cfg = apply_kernel_spec(cfg, kernel_spec)
    check_inputs(cfg, [Path(noise_path), Path(real_path)], g_paths, r_paths)
    noise = load_noise(noise_path)              # tables and noise model agree before a run directory exists
    real, g_tabs, r_tabs = _read(real_path), [_read(p) for p in g_paths], [_read(p) for p in r_paths]
    for p, t in zip([real_path, *g_paths, *r_paths], [real, *g_tabs, *r_tabs], strict=True):
        check_table_noise(t, noise, Path(p).name)
    run_dir = next_version_dir(Path(runs_root) / "calibrate")
    with run_log(run_dir, "calibrate"):
        t0 = time.time()
        log.info("abckron calibrate -> %s", run_dir)
        inputs = {"noise_model": Path(noise_path), "real": Path(real_path),
                  "psf_matched": cfg.image_path("psf_matched")}
        inputs |= {f"inject_G{i}": Path(p) for i, p in enumerate(g_paths)}
        inputs |= {f"inject_R{i}": Path(p) for i, p in enumerate(r_paths)}
        if cfg.kernel.mode == "frozen":
            inputs["kernel"] = cfg.path(cfg.kernel.path)
        prov = {"command": command, "files": {k: {"path": str(Path(p).resolve()), "sha256": file_sha256(p)}
                                              for k, p in inputs.items()}}
        for key, t in [(f"inject_G{i}", t) for i, t in enumerate(g_tabs)] + \
                [(f"inject_R{i}", t) for i, t in enumerate(r_tabs)]:
            prov["files"][key] |= {"design": t.meta.get("DESIGN"), "seed": t.meta.get("SEED")}
        cal = calibrate(cfg, noise, real, g_tabs, r_tabs, provenance=prov,
                        set_names=[Path(p).stem for p in r_paths])
        out = {"model": cal.model.save(run_dir / "ebmodel.json")}
        out["calibration"] = run_dir / "calibration.json"
        out["calibration"].write_text(json.dumps(cal.report, indent=1, default=float))
        out["kernel"] = run_dir / "error_kernel.json"
        out["kernel"].write_text(json.dumps(cal.kernel.to_dict() | {"source": cal.report["kernel"]["source"]}))
        products = {"ebmodel.json": "the calibrated model (abckron apply --model)",
                    "calibration.json": "zeta_k_crit, kernel tail test, beta, prior summary, f_err, calibration pulls",
                    "error_kernel.json": "error kernel before the K5m conversion (usable as --kernel frozen:PATH)"}
        if cal.residuals is not None:
            out["kernel_residuals"] = write_table(cal.residuals, run_dir / "kernel_residuals.fits")
            products["kernel_residuals.fits"] = "conditional Kron residuals w of the G injections"
        write_manifest(run_dir, command, cfg, inputs, out,
                       {"kernel": cal.report["kernel"]["source"], "seconds": round(time.time() - t0, 1)})
        write_readme(run_dir, "abckron calibrate", command, cfg, products)
        log.info("calibration written in %.1f s", time.time() - t0)
    return run_dir


def add_calibrate_parser(sub: Any) -> None:
    """Register `abckron calibrate` on the CLI's subparsers."""
    p = sub.add_parser("calibrate", help="zeta_k_crit, kernel, beta, prior and f_err -> ebmodel.json "
                                         "(new runs/calibrate/vNN)")
    p.add_argument("-c", "--config", required=True, type=Path)
    p.add_argument("--local", type=Path, default=None, help="machine-local overrides (paths)")
    p.add_argument("--noise", required=True, type=Path,
                   help="noise_model.json (abckron noise), the one the tables were measured with")
    p.add_argument("--real", required=True, type=Path, help="measured real catalog (abckron measure)")
    p.add_argument("--inject-G", dest="inject_g", type=Path, nargs="*", default=[],
                   help="G injection tables (zeta_k_crit, kernel fit or tail test; all sky blocks)")
    p.add_argument("--inject-R", dest="inject_r", type=Path, nargs="*", default=[], help="R injection tables (f_err)")
    p.add_argument("--kernel", default=None, help="override [kernel] mode: fit, gaussian or frozen:PATH")
    p.add_argument("--runs", type=Path, default=Path("runs"), help="root of the versioned run directories")
    p.set_defaults(func=_cmd_calibrate)


def _cmd_calibrate(args: argparse.Namespace) -> int:
    from abckron.cli import command_line
    from abckron.config import load_config
    run_dir = run_calibrate(load_config(args.config, args.local), args.noise, args.real, args.inject_g, args.inject_r,
                            args.runs, command_line(args), args.kernel)
    log.info("model in %s", run_dir / "ebmodel.json")
    return 0
