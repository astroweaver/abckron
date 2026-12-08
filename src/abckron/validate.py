"""Validation on injection sets: failure rates, references, closure weights and the paired block bootstrap.

Definitions follow the study's review scorer `common_review.score_totals` (MINERVA study v03b,
`code/review_v05/common_review.py`, the study code) so that the numbers are comparable with
REVIEW.md and `runs/v05/review/baseline_v21.json`, which `tests/test_validate.py` reproduces:

- dm = -2.5 lg(total / t_ref), t_ref = true total / EE norm (aperpy convention, REVIEW R11); a non-positive
  or non-finite total counts as dm = 9 (2x too faint).
- 4x = dm < -1.5 (4x too bright), 2xB = dm < -0.75, 2xF = dm > 0.75; rates in percent of the weights.
- S/N is the catalog S/N: flux in the uncapped use_aper over the noise model at that radius times the depth.
- Classes by r_e: point, compact (<= 0.1"), intermediate (<= 0.3"), large; extended = intermediate + large.
- G sets have unit weights, R sets closure weights (study `analysis.closure_weights`).
- Per S/N bin: 2xB, 2xF, weighted median dm and (p84 - p16) / 2 of dm ("nmad"), as in the study; added
  here: MAD0 = 1.4826 x weighted median |dm| (REVIEW Section 5).

References (REVIEW Section 5), at a stated aperture A, with T the true total:
- ideal (the old 'noise floor', biased bright) = F_noisy(A, measured centroid) T / F_model(A, measured centroid)
- ideal_tc (achievable) = F_noisy(A, measured centroid) T / F_model(A, true position)
- ref_true (oracle) = F_noisy(A, true position) T / F_model(A, true position)
all divided by the EE norm like t_ref.
"""
from __future__ import annotations

import argparse
import itertools
import json
import logging
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from astropy.table import Table

from abckron.config import ClosureGrid, ClosureParams, Config, RDesignConfig, ValidateConfig
from abckron.inject.design import design_params
from abckron.inject.run import scored_mask
from abckron.inputs import build_inputs, use_aper_index
from abckron.noise import NoiseModel, check_table_noise
from abckron.psf import GrowthCurve

log = logging.getLogger(__name__)

DM_4X, DM_2X = 1.5, 0.75            # study thresholds of 4x and 2x (in magnitudes)
DM_NONPOS = 9.0                     # dm assigned to non-positive or non-finite totals
DM_FINITE_MAX = 8.9                 # medians use dm below this (i.e. positive totals)
MAD0_SCALE = 1.4826
CLASSES = ("point", "compact", "intermediate", "large")
# closure-fit histograms (study analysis.closure_weights)
CLOSURE_SNR_EDGES = np.array([3, 5, 7, 10, 20, 50, 1e6])
CLOSURE_LOG_A_EDGES = np.linspace(-0.6, 1.4, 21)
CLOSURE_LOG_TC_EDGES = np.linspace(-0.05, 1.2, 26)
MIN_BOOT_BLOCKS = 8                 # fewer sky blocks: no bootstrap intervals (NaN), a WARNING instead


def _tag(x: float) -> str:
    return str(int(x)) if float(x).is_integer() else str(x)


def _dm(total: np.ndarray, t_ref: np.ndarray) -> np.ndarray:
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(total > 0, -2.5 * np.log10(np.clip(total, 1e-30, None) / t_ref), DM_NONPOS)


def classify(kind: np.ndarray, re_arcsec: np.ndarray, size_classes_arcsec: tuple[float, float]) -> np.ndarray:
    """Profile class: point, compact (r_e <= first edge), intermediate (<= second edge) or large."""
    kind = np.asarray(kind).astype(str)
    re = np.asarray(re_arcsec, float)
    lo, hi = size_classes_arcsec
    return np.where(kind == "point", "point",
                    np.where(re <= lo, "compact", np.where(re <= hi, "intermediate", "large")))


def group_masks(cls: np.ndarray) -> dict[str, np.ndarray]:
    """Class groups of the reports: all, the four classes, point+compact and extended."""
    out = {"all": np.ones(cls.size, bool)}
    out |= {c: cls == c for c in CLASSES}
    out["point+compact"] = (cls == "point") | (cls == "compact")
    out["extended"] = (cls == "intermediate") | (cls == "large")
    return out


# ------------------------------------------------------------------------------------------------
# closure weights of R sets
# ------------------------------------------------------------------------------------------------
def closure_weights(mag: np.ndarray, re_arcsec: np.ndarray, point: np.ndarray, params: ClosureParams,
                    design: RDesignConfig) -> np.ndarray:
    """Weights that turn the R proposal into the target population `params` (study analysis.closure_weights).

    Target: counts 10**(alpha m), log-normal sizes around r27 10**(slope (m - pivot)) with sigma_dex, point
    fraction f_point; proposal: the R design. The count factor is referred to the size pivot magnitude,
    10**((alpha - count_slope) (m - re_pivot_mag)), so weights stay of order one when alpha differs from the
    design's count slope and R sets do not swamp G sets in pooled rates (identical to the study when
    alpha = count_slope, as in every MINERVA closure fit).
    """
    m = np.asarray(mag, float)
    re = np.clip(np.asarray(re_arcsec, float), 1e-3, None)
    d = design
    rmed0 = d.re_at_pivot_arcsec * 10 ** (d.re_mag_slope * (m - d.re_pivot_mag))
    z0 = np.log10(re / rmed0)
    p_prop_size = np.exp(-0.5 * (z0 / d.re_scatter_dex) ** 2) / d.re_scatter_dex     # sqrt(2 pi) x density in log r_e
    if d.large_frac > 0:        # mixture with the log-uniform large-galaxy component (same units)
        lo_re, hi_re = np.log10(d.large_re_arcsec)
        inside = (np.log10(re) >= lo_re) & (np.log10(re) <= hi_re)
        p_prop_size = (1 - d.large_frac) * p_prop_size + \
            d.large_frac * np.where(inside, np.sqrt(2 * np.pi) / (hi_re - lo_re), 0.0)
    w_mag = 10 ** ((params.alpha - d.count_slope) * (m - d.re_pivot_mag))
    z = np.log10(re / (params.r27_arcsec * 10 ** (d.re_mag_slope * (m - d.re_pivot_mag))))
    sig = params.sigma_dex
    w_size = np.where(point, params.f_point / d.point_frac,
                      ((1 - params.f_point) / (1 - d.point_frac)) * (np.exp(-0.5 * (z / sig) ** 2) / sig) / p_prop_size)
    return w_mag * w_size


def closure_search(mag: np.ndarray, re_arcsec: np.ndarray, point: np.ndarray, inj_snr: np.ndarray, inj_a: np.ndarray,
                   inj_tc: np.ndarray, real_snr: np.ndarray, real_a: np.ndarray, real_tc: np.ndarray, grid: ClosureGrid,
                   design: RDesignConfig) -> tuple[np.ndarray, dict[str, Any]]:
    """Grid search of the closure parameters (study analysis.closure_weights with fixed=None).

    Matches the R injections to the real catalog in two histograms, (S/N, lg a) and (S/N, lg tc), each row
    (S/N bin) normalized; tc is the production aperture correction over its point-source floor.

    Args:
        mag, re_arcsec, point: design truth of the R injections.
        inj_snr, inj_a, inj_tc: catalog S/N, SEP semi-major axis a (pixels) and tc of the injections.
        real_snr, real_a, real_tc: the same for the real catalog.
        grid: parameter grid; design: the R proposal.

    Returns:
        Weights of the best parameters and {"best": params, "distance": value}.
    """
    def hist2(snr: np.ndarray, la: np.ndarray, lt: np.ndarray, w: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        h1, _, _ = np.histogram2d(snr, la, [CLOSURE_SNR_EDGES, CLOSURE_LOG_A_EDGES], weights=w)
        h2, _, _ = np.histogram2d(snr, lt, [CLOSURE_SNR_EDGES, CLOSURE_LOG_TC_EDGES], weights=w)
        return h1 / max(h1.sum(), 1e-12), h2 / max(h2.sum(), 1e-12)

    def rown(h: np.ndarray) -> np.ndarray:
        return h / np.clip(h.sum(1, keepdims=True), 1e-12, None)

    with np.errstate(divide="ignore", invalid="ignore"):
        r1, r2 = hist2(np.asarray(real_snr, float), np.log10(np.asarray(real_a, float)),
                       np.log10(np.asarray(real_tc, float)), np.ones(np.size(real_snr)))
        s_snr, s_la, s_tc = np.asarray(inj_snr, float), np.log10(np.asarray(inj_a, float)), np.asarray(inj_tc, float)
        sel = np.isfinite(s_snr) & np.isfinite(s_la) & np.isfinite(s_tc) & (s_tc > 0)
        s_lt = np.log10(s_tc[sel])
    best = None
    for alpha, r27, sig, fpt in itertools.product(grid.alpha, grid.r27_arcsec, grid.sigma_dex, grid.f_point):
        p = ClosureParams(alpha, r27, sig, fpt)
        w = closure_weights(mag, re_arcsec, point, p, design)
        s1, s2 = hist2(s_snr[sel], s_la[sel], s_lt, w[sel])
        dist = float(np.sum((rown(s1) - rown(r1)) ** 2) + np.sum((rown(s2) - rown(r2)) ** 2))
        if best is None or dist < best[0]:
            best = (dist, p, w)
    log.info("closure fit: best %s (distance %.4f)", best[1], best[0])
    return best[2], {"best": _params_dict(best[1]), "distance": best[0]}


def _params_dict(p: ClosureParams) -> dict[str, float]:
    return {"alpha": p.alpha, "r27_arcsec": p.r27_arcsec, "sigma_dex": p.sigma_dex, "f_point": p.f_point}


def closure_observables(table: Table, cfg: Config, noise: NoiseModel, growth: GrowthCurve) -> tuple[np.ndarray, ...]:
    """Catalog S/N, a and tc = production tot_cor / floor of a measured table (closure-fit observables)."""
    from abckron.compare import offset_growth_curve, production_total
    radii = cfg.aperture_radii_pix
    idx = use_aper_index(np.asarray(table["tnpix"], float), cfg.photometry.aperture_diameters_arcsec,
                         cfg.field.pixel_scale_arcsec)
    fap = np.stack([np.asarray(table[c], float) for c in cfg.aperture_columns], 1)
    ee_prod = offset_growth_curve(cfg.image_path("psf_matched"), growth.norm)
    p = production_total(fap, np.asarray(table["f_auto"], float), np.asarray(table["r_kron_circ"], float), idx, radii,
                         ee_prod)
    snr = p["f_aper_use"] / (noise.sig(radii[idx]) * np.asarray(table["depth"], float))
    return snr, np.asarray(table["a"], float), p["tot_cor"] / p["min_corr"]


# ------------------------------------------------------------------------------------------------
# scored injection sets
# ------------------------------------------------------------------------------------------------
@dataclass
class ScoredSet:
    """Scored rows of one injection set with the scoring axes.

    Attributes:
        name, kind: set name and design ("G" or "R").
        rows: the scored rows (detected, not preexisting, not an absorbed match, finite depth).
        snr: catalog S/N (uncapped use_aper, measured depth).
        snr_true: S/N of the noiseless model in the same aperture at the true position and true depth
            (NaN without the true-position columns).
        t_ref: truth reference, true total / EE norm.
        w: weights (1 for G, closure weights for R).
        cls: profile class.
        block: sky block (bootstrap unit).
        closure: closure mode and parameters used.
    """

    name: str
    kind: str
    rows: Table
    snr: np.ndarray
    snr_true: np.ndarray
    t_ref: np.ndarray
    w: np.ndarray
    cls: np.ndarray
    block: np.ndarray
    closure: dict[str, Any] = field(default_factory=dict)


T_WEIGHT_MAG_EDGES = np.arange(16.0, 34.01, 0.5)
T_WEIGHT_LGA_EDGES = np.arange(0.0, 5.01, 0.25)
T_WEIGHT_CAP = 20.0          # weights capped at this many times their median


def template_weights(rows: Table, real: Table, cfg: Config, noise: NoiseModel, growth: GrowthCurve) -> np.ndarray:
    """Weights of a template set: the real catalog's density over the scored templates' in cells of measured m_u
    (0.5 mag) and lg A_iso (0.25 dex), capped at T_WEIGHT_CAP times the median; cells without real sources get 0."""
    dr = build_inputs(real, cfg, growth, noise, np.inf, 0.0)[0]
    dt = build_inputs(rows, cfg, growth, noise, np.inf, 0.0)[0]
    me, ae = T_WEIGHT_MAG_EDGES, T_WEIGHT_LGA_EDGES
    hr, _, _ = np.histogram2d(dr.mag, dr.lg_area, [me, ae])
    ht, _, _ = np.histogram2d(dt.mag, dt.lg_area, [me, ae])
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = np.where(ht > 0, (hr / hr.sum()) / (ht / ht.sum()), 0.0)
    i = np.clip(np.digitize(dt.mag, me) - 1, 0, len(me) - 2)
    j = np.clip(np.digitize(dt.lg_area, ae) - 1, 0, len(ae) - 2)
    w = ratio[i, j]
    med = np.median(w[w > 0]) if np.any(w > 0) else 1.0
    return np.minimum(w, T_WEIGHT_CAP * med)


def prepare_set(table: Table, cfg: Config, noise: NoiseModel, growth: GrowthCurve, name: str = "",
                real: Table | None = None) -> ScoredSet:
    """Select the scored rows of an injection table and compute S/N, truth reference, class and weights.

    Args:
        table: injection table (`abckron inject` output or the same columns).
        cfg: configuration (`[validate]`, `[inject]`, `[photometry]`, `[field]`).
        noise, growth: noise model and growth curve of the model being validated (S/N axis and EE norm).
        name: set name for the report.
        real: measured real catalog, needed for closure = "fit" on an R set and for the weights of a template set
            (T); with a `selected` column (`abckron measure`: matched to the release catalog and passing its
            selection) only those rows count.
    """
    kinds = np.unique(np.asarray(table["set"]).astype(str))
    if kinds.size != 1:
        raise ValueError(f"an injection table holds one design, got {kinds.tolist()}")
    kind = str(kinds[0])
    rows = table[scored_mask(table)]
    radii = cfg.aperture_radii_pix
    idx = use_aper_index(np.asarray(rows["tnpix"], float), cfg.photometry.aperture_diameters_arcsec,
                         cfg.field.pixel_scale_arcsec)
    n = len(rows)
    fap = np.stack([np.asarray(rows[c], float) for c in cfg.aperture_columns], 1)
    sig = noise.sig(radii[idx])
    snr = fap[np.arange(n), idx] / (sig * np.asarray(rows["depth"], float))
    true_cols = [f"model_true_{c}" for c in cfg.aperture_columns]
    if all(c in rows.colnames for c in true_cols):
        ftrue = np.stack([np.asarray(rows[c], float) for c in true_cols], 1)[np.arange(n), idx]
        snr_true = ftrue / (sig * np.asarray(rows["true_depth"], float))
    else:
        snr_true = np.full(n, np.nan)
    t_ref = np.asarray(rows["true_total_njy"], float) / growth.norm
    cls = classify(rows["kind"], rows["re_arcsec"], cfg.validate.size_classes_arcsec)
    w, closure = np.ones(n), {"mode": "unit weights (G)"}
    if kind == "R" and cfg.validate.closure != "none":
        stored = design_params(table)
        design = RDesignConfig(**{k: _tuple(v) for k, v in stored.items()}) if stored else cfg.inject.R
        if stored is None:
            log.info("%s: no design parameters in the table meta; closure uses the config's [inject.R]", name)
        point = np.asarray(rows["kind"]).astype(str) == "point"
        mag, re = np.asarray(rows["mag_total"], float), np.asarray(rows["re_arcsec"], float)
        if cfg.validate.closure == "frozen":
            w = closure_weights(mag, re, point, cfg.validate.closure_params, design)
            closure = {"mode": "frozen", "params": _params_dict(cfg.validate.closure_params)}
        else:
            if real is None:
                raise ValueError("closure = 'fit' needs the measured real catalog (--real)")
            if "selected" in real.colnames:
                real = real[np.asarray(real["selected"], bool)]
            inj = closure_observables(rows, cfg, noise, growth)
            rl = closure_observables(real, cfg, noise, growth)
            log.info("%s: closure fit against %d real rows", name, len(real))
            w, info = closure_search(mag, re, point, *inj, *rl, cfg.validate.closure_grid, design)
            closure = {"mode": "fit"} | info
    elif kind == "R":
        closure = {"mode": "none"}
    if kind == "T":
        if real is None:
            log.warning("%s: template set without the real catalog: unit weights", name)
            closure = {"mode": "unit weights (T, no real catalog)"}
        else:
            if "selected" in real.colnames:
                real = real[np.asarray(real["selected"], bool)]
            w = template_weights(rows, real, cfg, noise, growth)
            closure = {"mode": "real-catalog density in (m_u, lg A_iso)", "n_real": len(real)}
    log.info("%s (%s): %d trials, %d scored", name, kind, len(table), n)
    return ScoredSet(name, kind, rows, snr, snr_true, t_ref, w, cls, np.asarray(rows["block"], int), closure)


def _tuple(v: Any) -> Any:
    if isinstance(v, list):
        return tuple(_tuple(x) for x in v)
    return v


# ------------------------------------------------------------------------------------------------
# scores
# ------------------------------------------------------------------------------------------------
def _bins(vcfg: ValidateConfig) -> list[tuple[float, float]]:
    e = vcfg.snr_bins
    return list(zip(e[:-1], e[1:], strict=True))


def _wquantiles(x: np.ndarray, w: np.ndarray, ps: tuple[float, ...]) -> list[float]:
    o = np.argsort(x)
    cw = np.cumsum(w[o]) / w.sum()
    return [float(x[o][np.searchsorted(cw, p)]) for p in ps]


def score_totals(sets: list[ScoredSet], totals: list[np.ndarray], vcfg: ValidateConfig,
                 snr_axis: str = "cat") -> dict[str, float]:
    """Pooled failure rates (percent) over the given sets, as the study's common_review.score_totals.

    Keys: b4/b2/f2 at S/N >= each threshold ("b4_5", ..., "f2_20"); the same for extended ("*_ext_5") and
    point+compact ("*_pc_5"); per S/N bin "b2_bin{lo}", "f2_bin{lo}", weighted median dm "med_bin{lo}",
    (p84 - p16) / 2 "nmad_bin{lo}", MAD0 "mad0_bin{lo}" and weighted count "w_bin{lo}"; "n_wild_{t}" the
    unweighted number of 4x outliers at S/N >= the first threshold.

    Args:
        sets: scored sets; totals: one array of totals per set (same rows).
        vcfg: `[validate]` configuration.
        snr_axis: "cat" (catalog S/N, as all reports) or "true".
    """
    acc: dict[str, list[float]] = {}
    pool: dict[str, list[np.ndarray]] = {"dm": [], "w": [], "snr": []}
    n_wild = 0
    t0 = vcfg.snr_thresholds[0]

    def add(key: str, w: np.ndarray, m: np.ndarray, sel: np.ndarray) -> None:
        a = acc.setdefault(key, [0.0, 0.0])
        a[0] += float(np.sum(w[m] * sel[m]))
        a[1] += float(np.sum(w[m]))

    for s, tot in zip(sets, totals, strict=True):
        dm = _dm(np.asarray(tot, float), s.t_ref)
        snr = s.snr if snr_axis == "cat" else s.snr_true
        w, cls = s.w, s.cls
        groups = {"": np.ones(dm.size, bool), "_ext": (cls == "intermediate") | (cls == "large"),
                  "_pc": (cls == "point") | (cls == "compact")}
        for g, gm in groups.items():
            for lo in vcfg.snr_thresholds:
                m = gm & (snr >= lo)
                for k, sel in (("b4", dm < -DM_4X), ("b2", dm < -DM_2X), ("f2", dm > DM_2X)):
                    add(f"{k}{g}_{_tag(lo)}", w, m, sel)
        for lo, hi in _bins(vcfg):
            m = (snr >= lo) & (snr < hi)
            add(f"b2_bin{_tag(lo)}", w, m, dm < -DM_2X)
            add(f"f2_bin{_tag(lo)}", w, m, dm > DM_2X)
        pool["dm"].append(dm), pool["w"].append(w), pool["snr"].append(snr)
        n_wild += int(np.sum((dm < -DM_4X) & (snr >= t0)))
    out = {k: 100 * a / b if b > 0 else np.nan for k, (a, b) in acc.items()}
    dm, w, snr = (np.concatenate(pool[k]) for k in ("dm", "w", "snr"))
    for lo, hi in _bins(vcfg):
        m = (snr >= lo) & (snr < hi) & (dm < DM_FINITE_MAX)
        if m.sum() > 10:
            q = _wquantiles(dm[m], w[m], (0.16, 0.5, 0.84))
            out[f"med_bin{_tag(lo)}"], out[f"nmad_bin{_tag(lo)}"] = q[1], (q[2] - q[0]) / 2
            out[f"mad0_bin{_tag(lo)}"] = MAD0_SCALE * _wquantiles(np.abs(dm[m]), w[m], (0.5,))[0]
        out[f"w_bin{_tag(lo)}"] = float(np.sum(w[(snr >= lo) & (snr < hi)]))
    out[f"n_wild_{_tag(t0)}"] = n_wild
    return out


def binned_table(sets: list[ScoredSet], totals: dict[str, list[np.ndarray]], vcfg: ValidateConfig) -> Table:
    """Rates, median dm and MAD0 per estimator, set kind (pooled, G, R), S/N axis, class group and S/N bin."""
    rows = []
    kinds = {"pooled": [True] * len(sets), "G": [s.kind == "G" for s in sets], "R": [s.kind == "R" for s in sets]}
    for est, tots in totals.items():
        for kname, keep in kinds.items():
            ss = [s for s, k in zip(sets, keep, strict=True) if k]
            if not ss:
                continue
            tt = [t for t, k in zip(tots, keep, strict=True) if k]
            dm = np.concatenate([_dm(np.asarray(t, float), s.t_ref) for s, t in zip(ss, tt, strict=True)])
            w = np.concatenate([s.w for s in ss])
            cls = np.concatenate([s.cls for s in ss])
            for axis in ("cat", "true"):
                snr = np.concatenate([s.snr if axis == "cat" else s.snr_true for s in ss])
                if not np.isfinite(snr).any():
                    continue
                for gname, gm in group_masks(cls).items():
                    for lo, hi in _bins(vcfg):
                        m = gm & (snr >= lo) & (snr < hi)
                        if not m.any():
                            continue
                        wm, dmm = w[m], dm[m]
                        fin = dmm < DM_FINITE_MAX
                        r = {"estimator": est, "sets": kname, "snr_axis": axis, "group": gname, "snr_lo": lo,
                             "snr_hi": hi, "n": int(m.sum()), "w_sum": float(wm.sum()),
                             "b4": 100 * float(np.sum(wm * (dmm < -DM_4X)) / wm.sum()),
                             "b2": 100 * float(np.sum(wm * (dmm < -DM_2X)) / wm.sum()),
                             "f2": 100 * float(np.sum(wm * (dmm > DM_2X)) / wm.sum()),
                             "median_dm": np.nan, "mad0": np.nan}
                        if fin.sum() > 10:
                            r["median_dm"] = _wquantiles(dmm[fin], wm[fin], (0.5,))[0]
                            r["mad0"] = MAD0_SCALE * _wquantiles(np.abs(dmm[fin]), wm[fin], (0.5,))[0]
                        rows.append(r)
    return Table(rows=rows)


def pull_stats(sets: list[ScoredSet], totals: list[np.ndarray], errors: list[np.ndarray], vcfg: ValidateConfig
               ) -> dict[str, float]:
    """Error calibration: weighted fractions of |pull| < 1 and < 2 and the weighted median pull, for all,
    point+compact and extended sources at S/N >= each threshold (pull = (total - t_ref) / total_err)."""
    pull = np.concatenate([(np.asarray(t, float) - s.t_ref) / np.asarray(e, float)
                           for s, t, e in zip(sets, totals, errors, strict=True)])
    w = np.concatenate([s.w for s in sets])
    snr = np.concatenate([s.snr for s in sets])
    groups = group_masks(np.concatenate([s.cls for s in sets]))
    out = {}
    for g in ("all", "point+compact", "extended"):
        for lo in vcfg.snr_thresholds:
            m = groups[g] & (snr >= lo) & np.isfinite(pull)
            if m.sum() < 10:
                continue
            key = f"{g}_{_tag(lo)}"
            out[f"within1_{key}"] = 100 * float(np.sum(w[m] * (np.abs(pull[m]) < 1)) / w[m].sum())
            out[f"within2_{key}"] = 100 * float(np.sum(w[m] * (np.abs(pull[m]) < 2)) / w[m].sum())
            out[f"median_pull_{key}"] = _wquantiles(pull[m], w[m], (0.5,))[0]
    return out


# ------------------------------------------------------------------------------------------------
# paired comparison: block bootstrap and threshold crossings
# ------------------------------------------------------------------------------------------------
def _rate_terms(sets: list[ScoredSet], totals: list[np.ndarray], vcfg: ValidateConfig
                ) -> tuple[list[str], np.ndarray, np.ndarray, np.ndarray]:
    """Per-row numerator and denominator weights of every rate key of score_totals, rows of all sets."""
    keys: list[str] = []
    num: list[np.ndarray] = []
    den: list[np.ndarray] = []
    wild = []
    for s, tot in zip(sets, totals, strict=True):
        dm = _dm(np.asarray(tot, float), s.t_ref)
        w, cls, snr = s.w, s.cls, s.snr
        groups = {"": np.ones(dm.size, bool), "_ext": (cls == "intermediate") | (cls == "large"),
                  "_pc": (cls == "point") | (cls == "compact")}
        kn, nn_, dd = [], [], []
        for g, gm in groups.items():
            for lo in vcfg.snr_thresholds:
                m = gm & (snr >= lo)
                for k, sel in (("b4", dm < -DM_4X), ("b2", dm < -DM_2X), ("f2", dm > DM_2X)):
                    kn.append(f"{k}{g}_{_tag(lo)}")
                    nn_.append(w * m * sel)
                    dd.append(w * m)
        for lo, hi in _bins(vcfg):
            m = (snr >= lo) & (snr < hi)
            for k, sel in (("b2", dm < -DM_2X), ("f2", dm > DM_2X)):
                kn.append(f"{k}_bin{_tag(lo)}")
                nn_.append(w * m * sel)
                dd.append(w * m)
        keys = kn
        num.append(np.stack(nn_, 1))
        den.append(np.stack(dd, 1))
        wild.append(((dm < -DM_4X) & (snr >= vcfg.snr_thresholds[0])).astype(float))
    return keys, np.concatenate(num), np.concatenate(den), np.concatenate(wild)


def paired_bootstrap(sets: list[ScoredSet], totals_a: list[np.ndarray], totals_b: list[np.ndarray],
                     vcfg: ValidateConfig, n_boot: int | None = None, seed: int | None = None
                     ) -> dict[str, dict[str, float]]:
    """Paired block bootstrap of B - A: sky blocks resampled with replacement, jointly across all sets.

    Returns, per rate key (and n_wild, med_bin, mad0_bin): A and B on the data, the difference B - A, the
    95% interval (2.5 and 97.5 percentiles of the bootstrap differences) and their standard deviation.
    """
    n_boot = vcfg.n_boot if n_boot is None else n_boot
    rng = np.random.default_rng(vcfg.boot_seed if seed is None else seed)
    ub, inv = bootstrap_blocks(sets)
    few = ub.size < MIN_BOOT_BLOCKS
    if few:
        log.warning("paired bootstrap: only %d sky blocks among the scored rows (fewer than %d): no intervals are "
                    "reported; inject into an image of at least 4 x 4 blocks or lower [inject] block_pix", ub.size,
                    MIN_BOOT_BLOCKS)
    counts = np.stack([np.bincount(rng.choice(ub.size, ub.size, replace=True), minlength=ub.size)
                       for _ in range(n_boot)]).astype(float)
    res: dict[str, dict[str, float]] = {}
    sa, sb = score_totals(sets, totals_a, vcfg), score_totals(sets, totals_b, vcfg)
    draws: dict[str, list[np.ndarray]] = {}
    for tots in (totals_a, totals_b):
        keys, num, den, wild = _rate_terms(sets, tots, vcfg)
        nb, db, wb = (np.zeros((ub.size,) + a.shape[1:]) for a in (num, den, wild))
        np.add.at(nb, inv, num)
        np.add.at(db, inv, den)
        np.add.at(wb, inv, wild)
        with np.errstate(divide="ignore", invalid="ignore"):
            rates = 100 * (counts @ nb) / (counts @ db)
        for j, k in enumerate(keys):
            draws.setdefault(k, []).append(rates[:, j])
        draws.setdefault(f"n_wild_{_tag(vcfg.snr_thresholds[0])}", []).append(counts @ wb)
        dm = np.concatenate([_dm(np.asarray(t, float), s.t_ref) for s, t in zip(sets, tots, strict=True)])
        w = np.concatenate([s.w for s in sets])
        snr = np.concatenate([s.snr for s in sets])
        for lo, hi in _bins(vcfg):
            m = (snr >= lo) & (snr < hi) & (dm < DM_FINITE_MAX)
            if m.sum() <= 10:
                continue
            for key, x in ((f"med_bin{_tag(lo)}", dm[m]), (f"mad0_bin{_tag(lo)}", np.abs(dm[m]))):
                q = _boot_wmedian(x, w[m], inv[m], counts)
                draws.setdefault(key, []).append(MAD0_SCALE * q if key.startswith("mad0") else q)
    for k, (da, db_) in draws.items():
        diff = db_ - da
        ok = np.isfinite(diff) & (not few)
        res[k] = {"a": float(sa.get(k, np.nan)), "b": float(sb.get(k, np.nan)),
                  "diff": float(sb.get(k, np.nan) - sa.get(k, np.nan)),
                  "lo": float(np.percentile(diff[ok], 2.5)) if ok.any() else np.nan,
                  "hi": float(np.percentile(diff[ok], 97.5)) if ok.any() else np.nan,
                  "sd": float(np.std(diff[ok])) if ok.any() else np.nan}
    return res


def bootstrap_blocks(sets: list[ScoredSet]) -> tuple[np.ndarray, np.ndarray]:
    """Unique sky blocks of the scored rows of all sets (the bootstrap units) and each row's index into them."""
    return np.unique(np.concatenate([s.block for s in sets]), return_inverse=True)


def _boot_wmedian(x: np.ndarray, w: np.ndarray, inv: np.ndarray, counts: np.ndarray, batch: int = 200) -> np.ndarray:
    """Weighted median of x for every bootstrap draw (row weights w times the draw's block counts)."""
    o = np.argsort(x)
    xs, ws, bs = x[o], w[o], inv[o]
    out = np.empty(counts.shape[0])
    for a in range(0, counts.shape[0], batch):
        ww = counts[a:a + batch][:, bs] * ws
        cw = np.cumsum(ww, axis=1)
        tot = cw[:, -1:]
        with np.errstate(divide="ignore", invalid="ignore"):
            idx = np.argmax(cw / tot >= 0.5, axis=1)
        out[a:a + batch] = np.where(tot[:, 0] > 0, xs[idx], np.nan)
    return out


def paired_counts(sets: list[ScoredSet], totals_a: list[np.ndarray], totals_b: list[np.ndarray],
                  vcfg: ValidateConfig) -> dict[str, dict[str, int]]:
    """Injections crossing each threshold between A and B: failing in B only ("new"), in A only
    ("fixed"), in both; unweighted, at S/N >= each threshold."""
    out = {}
    dma = np.concatenate([_dm(np.asarray(t, float), s.t_ref) for s, t in zip(sets, totals_a, strict=True)])
    dmb = np.concatenate([_dm(np.asarray(t, float), s.t_ref) for s, t in zip(sets, totals_b, strict=True)])
    snr = np.concatenate([s.snr for s in sets])
    for lo in vcfg.snr_thresholds:
        m = snr >= lo
        for k, fa, fb in (("b4", dma < -DM_4X, dmb < -DM_4X), ("b2", dma < -DM_2X, dmb < -DM_2X),
                          ("f2", dma > DM_2X, dmb > DM_2X)):
            out[f"{k}_{_tag(lo)}"] = {"new": int(np.sum(m & fb & ~fa)), "fixed": int(np.sum(m & fa & ~fb)),
                                     "both": int(np.sum(m & fa & fb))}
    return out


# ------------------------------------------------------------------------------------------------
# references
# ------------------------------------------------------------------------------------------------
REFERENCES = ("ideal", "ideal_tc", "ref_true")


def reference_totals(s: ScoredSet, which: str, aper_idx: np.ndarray, cfg: Config, norm: float) -> np.ndarray:
    """Aperture references of REVIEW Section 5 for the scored rows of a set.

    Args:
        s: scored set (needs model_f_dXXX, model_true_f_dXXX, noisy_true_f_dXXX).
        which: "ideal", "ideal_tc" or "ref_true".
        aper_idx: aperture index per row (e.g. the estimator's reference aperture).
        cfg: configuration (aperture columns); norm: EE norm of the truth reference.
    """
    if which not in REFERENCES:
        raise ValueError(f"reference must be one of {REFERENCES}")
    n = len(s.rows)
    jj = np.arange(n)
    idx = np.broadcast_to(np.asarray(aper_idx, int), (n,))

    def col(prefix: str) -> np.ndarray:
        return np.stack([np.asarray(s.rows[f"{prefix}{c}"], float) for c in cfg.aperture_columns], 1)[jj, idx]

    T = np.asarray(s.rows["true_total_njy"], float)
    num = col("noisy_true_") if which == "ref_true" else col("")
    den = col("model_") if which == "ideal" else col("model_true_")
    with np.errstate(divide="ignore", invalid="ignore"):
        return num * T / den / norm


def has_reference_columns(table: Table, cfg: Config) -> bool:
    need = [f"{p}{c}" for p in ("model_", "model_true_", "noisy_true_") for c in cfg.aperture_columns]
    return all(c in table.colnames for c in need) and all(np.isfinite(np.asarray(table[c], float)).all() for c in need)


# ------------------------------------------------------------------------------------------------
# command
# ------------------------------------------------------------------------------------------------
def _scores_by_kind(sets: list[ScoredSet], totals: list[np.ndarray], vcfg: ValidateConfig) -> dict[str, dict]:
    out = {"pooled": score_totals(sets, totals, vcfg)}
    for kind in ("G", "R"):
        keep = [i for i, s in enumerate(sets) if s.kind == kind]
        if keep:
            out[kind] = score_totals([sets[i] for i in keep], [totals[i] for i in keep], vcfg)
    if all(np.isfinite(s.snr_true).any() for s in sets):
        out["pooled_true_snr"] = score_totals(sets, totals, vcfg, snr_axis="true")
    return out


def calibration_overlap(models: dict[str, Any], set_paths: list[Path], tables: list[Table]) -> list[dict[str, str]]:
    """Injection sets a model was calibrated on: same file SHA-256, or same design and seed, as an `inject_*` file
    of the model's provenance (`abckron calibrate` records them)."""
    from abckron.io import file_sha256

    out = []
    for p, t in zip(set_paths, tables, strict=True):
        sha, ds = file_sha256(p), (t.meta.get("DESIGN"), t.meta.get("SEED"))
        for name, m in models.items():
            for key, rec in m.provenance.get("files", {}).items():
                if not key.startswith("inject_"):
                    continue
                same_design = ds[0] is not None and (rec.get("design"), rec.get("seed")) == ds
                if rec.get("sha256") == sha or same_design:
                    out.append({"set": Path(p).stem, "model": name, "calibration_file": rec.get("path", key),
                                "match": "sha256" if rec.get("sha256") == sha else "design and seed"})
    return out


def validate_sets(cfg: Config, model_paths: list[Path], set_paths: list[Path], real_path: Path | None = None,
                  n_boot: int | None = None, allow_calibration_sets: bool = False) -> tuple[dict[str, Any], Table]:
    """Score one model, or two paired (second minus first), on injection tables.

    Args:
        cfg: configuration (`[validate]` and the scoring axes).
        model_paths: one or two model.json files.
        set_paths: injection tables; they must be fresh (never used to calibrate a model) unless
            `allow_calibration_sets`, in which case the report is marked "in_sample".
        real_path: measured real catalog (closure = "fit").
        n_boot: bootstrap draws (default `[validate] n_boot`).

    Returns:
        The report (scores per estimator and set kind, references, pulls, paired bootstrap and threshold
        crossings for two models) and the binned table (per class and S/N bin).

    Raises:
        ValueError: a set was used to calibrate a model (without allow_calibration_sets), or a set was measured with
            another noise model than the models'.
    """
    from abckron.io import read_table
    from abckron.model import EBModel

    if not 1 <= len(model_paths) <= 2:
        raise ValueError("give one model, or two for a paired comparison")
    models = [EBModel.load(p) for p in model_paths]
    ma = models[0]
    for mb in models[1:]:
        if mb.growth.norm != ma.growth.norm or mb.noise.to_dict() != ma.noise.to_dict():
            raise ValueError("paired models must share the growth-curve norm and the noise model (same S/N axis)")
    real = read_table(real_path) if real_path else None
    if real is not None:
        check_table_noise(real, ma.noise, "the real catalog")
    tables = []
    for p in set_paths:
        t = read_table(p)
        t.convert_bytestring_to_unicode()
        check_table_noise(t, ma.noise, Path(p).name)
        tables.append(t)
    overlap = calibration_overlap({f"model{i}": m for i, m in enumerate(models)}, set_paths, tables)
    if overlap and not allow_calibration_sets:
        raise ValueError(f"validation sets were used to calibrate the model(s): {overlap}; validate on fresh seeds, or "
                         "pass --allow-calibration-sets for an in-sample score")
    if overlap:
        log.warning("in-sample validation: %s", overlap)
    sets = [prepare_set(t, cfg, ma.noise, ma.growth, name=Path(p).stem, real=real)
            for p, t in zip(set_paths, tables, strict=True)]
    names = [f"model{i}" for i in range(len(models))]
    totals: dict[str, list[np.ndarray]] = {}
    errors: dict[str, list[np.ndarray]] = {}
    applied: dict[str, list[Table]] = {}
    for nm_, mdl in zip(names, models, strict=True):
        applied[nm_] = [mdl.apply(s.rows) for s in sets]
        totals[nm_] = [np.asarray(r["total"], float) for r in applied[nm_]]
        errors[nm_] = [np.asarray(r["total_err"], float) for r in applied[nm_]]
    totals["psf"] = [np.asarray(r["u"], float) for r in applied[names[0]]]
    if all(has_reference_columns(s.rows, cfg) for s in sets):
        d0 = cfg.aperture_columns[0].removeprefix("f_")
        # apertures: the uncapped use_aper (as the study's 'ideal' and the review's references), the estimator's
        # reference aperture (D048-capped for v2.1) and the smallest aperture (D020)
        diam, pix = cfg.photometry.aperture_diameters_arcsec, cfg.field.pixel_scale_arcsec
        apertures = {"use_aper": [use_aper_index(np.asarray(s.rows["tnpix"], float), diam, pix) for s in sets],
                     "estimator": [np.asarray(models[0].inputs(s.rows)[0].aper_idx, int) for s in sets],
                     d0: [np.zeros(len(s.rows), int) for s in sets]}
        for aname, which in itertools.product(apertures, REFERENCES):
            totals[f"{which}@{aname}"] = [reference_totals(s, which, a, cfg, ma.growth.norm)
                                          for s, a in zip(sets, apertures[aname], strict=True)]
    else:
        log.warning("the injection tables lack the true-position fluxes of some scored rows: no references")
    report: dict[str, Any] = {
        "in_sample": bool(overlap), "calibration_overlap": overlap,
        "models": {nm_: {"path": str(p), "sha256": m.sha256(), "method": m.config.field.method_version}
                   for nm_, p, m in zip(names, model_paths, models, strict=True)},
        "sets": [{"name": s.name, "kind": s.kind, "n_scored": len(s.rows), "closure": s.closure} for s in sets],
        "definitions": __doc__,
        "scores": {k: _scores_by_kind(sets, v, cfg.validate) for k, v in totals.items()},
        "pulls": {k: pull_stats(sets, totals[k], errors[k], cfg.validate) for k in names},
    }
    if len(models) == 2:
        report["paired"] = {"a": names[0], "b": names[1], "n_blocks": int(bootstrap_blocks(sets)[0].size),
                            "bootstrap": paired_bootstrap(sets, totals[names[0]], totals[names[1]], cfg.validate,
                                                          n_boot),
                            "counts": paired_counts(sets, totals[names[0]], totals[names[1]], cfg.validate)}
    report["summary"] = summary_lines(report, names, cfg.validate)
    for line in report["summary"]:
        log.info("%s", line)
    return report, binned_table(sets, totals, cfg.validate)


def summary_lines(report: dict[str, Any], names: list[str], vcfg: ValidateConfig) -> list[str]:
    """Headline rates (percent) of each model for the G, R and pooled sets at S/N >= each threshold, and for two
    models the paired differences B - A with their 95% block-bootstrap intervals (b4 = 4x, b2 = 2x bright, f2 = 2x
    faint)."""
    tags = [_tag(t) for t in vcfg.snr_thresholds]
    keys = [f"{k}_{t}" for t in tags for k in ("b4", "b2", "f2")]
    lines = []
    for nm_ in names:
        for kind in ("G", "R", "pooled"):
            a = report["scores"][nm_].get(kind)
            if a is not None:
                lines.append(f"{nm_} {kind}: " + " ".join(f"{k} {a.get(k, np.nan):.3f}%" for k in keys)
                             + f" n4x {a.get(f'n_wild_{tags[0]}')}")
    if "paired" in report:
        b = report["paired"]["bootstrap"]
        parts = [f"{k} {b[k]['diff']:+.3f} [{b[k]['lo']:+.3f}, {b[k]['hi']:+.3f}]" for k in keys if k in b]
        lines.append(f"paired {names[1]} - {names[0]} (all sets, {report['paired']['n_blocks']} sky blocks): "
                     + "; ".join(parts))
    return lines


def _set_kind(path: Path) -> str:
    """Design ("G" or "R") of an injection table, from its DESIGN metadata or its `set` column."""
    from astropy.io import fits
    kind = fits.getheader(path, 1).get("DESIGN") if str(path).lower().endswith((".fits", ".fit")) else None
    if kind is None:
        from abckron.io import read_table
        kind = str(np.asarray(read_table(path)["set"]).astype(str)[0])
    return str(kind)


def run_validate(cfg: Config, model_paths: list[Path], set_paths: list[Path], runs_root: str | Path, command: str,
                 real_path: Path | None = None, n_boot: int | None = None, allow_calibration_sets: bool = False
                 ) -> Path:
    """`abckron validate`: `validate_sets` into a new `runs_root/validate/vNN` (validation.json, binned.ecsv,
    config.resolved.toml, MANIFEST.json, README.md, validate.log)."""
    from abckron.rundir import next_version_dir, run_log, write_manifest, write_readme

    missing = [str(p) for p in [*model_paths, *set_paths, *([real_path] if real_path else [])] if not Path(p).is_file()]
    if missing:
        raise FileNotFoundError(f"validate: missing input files {missing}")
    if cfg.validate.closure == "fit" and real_path is None and any(_set_kind(p) == "R" for p in set_paths):
        raise ValueError("[validate] closure = 'fit' needs the measured real catalog (--real) for R sets")
    run_dir = next_version_dir(Path(runs_root) / "validate")
    with run_log(run_dir, "validate"):
        t0 = time.time()
        log.info("abckron validate -> %s", run_dir)
        report, binned = validate_sets(cfg, model_paths, set_paths, real_path, n_boot, allow_calibration_sets)
        jpath = run_dir / "validation.json"
        jpath.write_text(json.dumps(report, indent=1, default=float))
        bpath = run_dir / "binned.ecsv"
        binned.write(bpath)
        inputs = {f"model{i}": Path(p) for i, p in enumerate(model_paths)}
        inputs |= {f"set{i}": Path(p) for i, p in enumerate(set_paths)}
        if real_path:
            inputs["real"] = Path(real_path)
        if cfg.validate.closure == "fit":
            inputs["psf_matched"] = cfg.image_path("psf_matched")      # production tot_cor of the closure fit
        write_manifest(run_dir, command, cfg, inputs, {"validation": jpath, "binned": bpath},
                       {"n_boot": cfg.validate.n_boot if n_boot is None else n_boot, "in_sample": report["in_sample"],
                        "seconds": round(time.time() - t0, 1)})
        write_readme(run_dir, "abckron validate", command, cfg, {
            "validation.json": "failure rates (pooled, G, R), references, pulls; paired bootstrap for two models",
            "binned.ecsv": "rates, median dm and MAD0 per estimator, class group and S/N bin (catalog and true S/N)"},
            results=(["IN-SAMPLE: sets used to calibrate the model(s)"] if report["in_sample"] else [])
            + report["summary"])
        log.info("validation written in %.1f s", time.time() - t0)
    return run_dir


def add_validate_parser(sub: Any) -> None:
    """Register `abckron validate` on the CLI's subparsers."""
    p = sub.add_parser("validate", help="score a model (or two, paired) on injection sets (new runs/validate/vNN)")
    p.add_argument("-c", "--config", required=True, type=Path)
    p.add_argument("--local", type=Path, default=None, help="machine-local overrides (paths)")
    p.add_argument("--model", required=True, type=Path, action="append",
                   help="model.json; give twice for a paired comparison (second minus first)")
    p.add_argument("--sets", required=True, type=Path, nargs="+", help="injection tables (abckron inject output)")
    p.add_argument("--real", type=Path, default=None, help="measured real catalog (closure = 'fit')")
    p.add_argument("--n-boot", type=int, default=None, help="bootstrap draws (default: [validate] n_boot)")
    p.add_argument("--allow-calibration-sets", action="store_true",
                   help="score sets a model was calibrated on (in-sample; marked in validation.json)")
    p.add_argument("--runs", type=Path, default=Path("runs"), help="root of the versioned run directories")
    p.set_defaults(func=_cmd_validate)


def _cmd_validate(args: argparse.Namespace) -> int:
    from abckron.cli import command_line
    from abckron.config import load_config
    run_dir = run_validate(load_config(args.config, args.local), args.model, args.sets, args.runs, command_line(args),
                           args.real, args.n_boot, args.allow_calibration_sets)
    log.info("validation in %s", run_dir)
    return 0
