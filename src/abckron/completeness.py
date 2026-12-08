"""Completeness and magnitude transfer from the injection sets, for luminosity-function work.

The R injections are weighted to a target population (`abckron.validate.closure_weights`: log-normal sizes around a
median r_e at 27 mag with the R design's magnitude slope, a point-source fraction) and binned in true magnitude and in
the local depth factor at the injected position:

- completeness: weighted fraction of injections that are detected (`scored_mask`: detected, not pre-existing, not an
  absorbed match) with S/N >= `snr_cut` in the catalog color aperture; its binomial error with the effective number
  of injections n_eff = (sum w)^2 / sum w^2;
- transfer: for the complete injections, weighted 16th, 50th and 84th percentiles of m_obs - m_true per bin of true
  magnitude (independent of the magnitude distribution of the injections), and of m_true - m_obs per bin of observed
  magnitude (which depends on it: give the luminosity function as `MagnitudeLF`), for SExtractor Kron (Kron flux / EE
  at the Kron radius, floored at the aperture total) and for ABC-Kron.

Use injection sets that were not used to calibrate the model (the validation sets of `abckron run`) for the transfer of
ABC-Kron. All sets must come from this configuration's R design. Lensed fields need source-plane sizes and
magnifications, which are not modeled here.
"""
from __future__ import annotations

import dataclasses
import json
import logging
from pathlib import Path
from typing import Any

import numpy as np
from astropy.table import Table

from abckron.config import Config

log = logging.getLogger(__name__)

DEFAULT_MAG_EDGES = tuple(np.round(np.arange(24.0, 31.51, 0.25), 2))


@dataclasses.dataclass(frozen=True)
class SizePrior:
    """Target sizes: log-normal r_e with median re27_arcsec at 27 mag, r_e proportional to L**l_power (that is
    10**(-0.4 l_power (m - 27))), width sigma_dex, and a point-source fraction. l_power None: the R design's
    (0.25 for re_mag_slope = -0.1)."""

    re27_arcsec: float
    sigma_dex: float = 0.25
    point_frac: float = 0.1
    l_power: float | None = None

    @classmethod
    def field(cls, cfg: Config) -> SizePrior:
        p = cfg.validate.closure_params
        return cls(float(p.r27_arcsec), float(p.sigma_dex), float(p.f_point))


@dataclasses.dataclass(frozen=True)
class MagnitudeLF:
    """Target distribution of true apparent magnitudes: "schechter" (m_star, alpha) or "dpl" (m_star, alpha, beta),
    phi(m) per magnitude, unnormalized. None in `prior_weights`: the R design's counts are kept."""

    kind: str
    m_star: float
    alpha: float
    beta: float = -4.0

    def __post_init__(self) -> None:
        if self.kind not in ("schechter", "dpl"):
            raise ValueError("MagnitudeLF kind must be 'schechter' or 'dpl'")

    def phi(self, m: np.ndarray) -> np.ndarray:
        x = 10 ** (-0.4 * (np.asarray(m, float) - self.m_star))           # L / L*
        if self.kind == "schechter":
            return x ** (self.alpha + 1) * np.exp(-x)
        return 1.0 / (x ** -(self.alpha + 1) + x ** -(self.beta + 1))

    @classmethod
    def parse(cls, text: str) -> MagnitudeLF:
        kind, _, values = text.partition(":")
        v = [float(a) for a in values.split(",")]
        return cls(kind, *v)


def prior_weights(table: Table, cfg: Config, prior: SizePrior, lf: MagnitudeLF | None = None) -> np.ndarray:
    """Importance weights that turn the R proposal of `cfg` into the target sizes `prior` and, with `lf`, the target
    magnitude distribution (proposal: counts 10**(count_slope m) in the design's magnitude range)."""
    d = cfg.inject.R
    m = np.asarray(table["mag_total"], float)
    re = np.clip(np.asarray(table["re_arcsec"], float), 1e-3, None)
    point = np.asarray(table["kind"]).astype(str) == "point"
    z0 = np.log10(re / (d.re_at_pivot_arcsec * 10 ** (d.re_mag_slope * (m - d.re_pivot_mag))))
    p_prop = np.exp(-0.5 * (z0 / d.re_scatter_dex) ** 2) / d.re_scatter_dex          # sqrt(2 pi) x density in log r_e
    if d.large_frac > 0:
        lo, hi = np.log10(d.large_re_arcsec)
        inside = (np.log10(re) >= lo) & (np.log10(re) <= hi)
        p_prop = (1 - d.large_frac) * p_prop + d.large_frac * np.where(inside, np.sqrt(2 * np.pi) / (hi - lo), 0.0)
    slope = d.re_mag_slope if prior.l_power is None else -0.4 * prior.l_power
    z = np.log10(re / (prior.re27_arcsec * 10 ** (slope * (m - 27.0))))
    p_target = np.exp(-0.5 * (z / prior.sigma_dex) ** 2) / prior.sigma_dex
    w = np.where(point, prior.point_frac / d.point_frac,
                 (1 - prior.point_frac) / (1 - d.point_frac) * p_target / np.maximum(p_prop, 1e-300))
    if lf is not None:
        w_m = lf.phi(m) / 10 ** (d.count_slope * (m - d.re_pivot_mag))
        w = w * w_m / np.nanmedian(w_m[np.isfinite(w_m) & (w_m > 0)])
    return w


def catalog_snr(table: Table, cfg: Config, noise: Any) -> np.ndarray:
    """S/N in the catalog color aperture (use_aper from the isophotal area) of scored injections (0 for the rest), or of
    every row with a finite depth of a measured real table."""
    from abckron.inject.run import scored_mask
    from abckron.inputs import use_aper_index
    scored = scored_mask(table) if "detected" in table.colnames else np.isfinite(np.asarray(table["depth"], float))
    tnpix = np.where(scored, np.asarray(table["tnpix"], float), 1.0)
    j = use_aper_index(tnpix, cfg.photometry.aperture_diameters_arcsec, cfg.field.pixel_scale_arcsec)
    flux = np.choose(j, [np.asarray(table[c], float) for c in cfg.aperture_columns])
    depth = np.where(scored, np.asarray(table["depth"], float), 1.0)
    return np.where(scored, flux / (noise.sig(cfg.aperture_radii_pix[j]) * depth), 0.0)


def _wquantiles(x: np.ndarray, w: np.ndarray, qs: tuple[float, ...]) -> list[float]:
    o = np.argsort(x)
    c = np.cumsum(w[o])
    return [float(np.interp(q * c[-1], c, x[o])) for q in qs]


def completeness_table(tables: list[Table], cfg: Config, noise: Any, prior: SizePrior, snr_cut: float = 5.0,
                       mag_edges: tuple[float, ...] = DEFAULT_MAG_EDGES, n_depth_bins: int = 3,
                       lf: MagnitudeLF | None = None) -> Table:
    """Completeness per bin of true magnitude and local depth factor (depth bins: quantiles; the first rows: all depths)."""
    mag, depth, comp, w = [], [], [], []
    for t in tables:
        mag.append(np.asarray(t["mag_total"], float))
        depth.append(np.asarray(t["true_depth"], float))
        comp.append(catalog_snr(t, cfg, noise) >= snr_cut)
        w.append(prior_weights(t, cfg, prior, lf))
    mag, depth, comp, w = (np.concatenate(a) for a in (mag, depth, comp, w))
    ok = np.isfinite(depth)
    q = np.nanquantile(depth[ok], np.linspace(0, 1, n_depth_bins + 1))
    depth_ranges = [(float(q[0]), float(q[-1]))] + [(float(q[k]), float(q[k + 1])) for k in range(n_depth_bins)]
    edges = np.asarray(mag_edges, float)
    rows = []
    for lo_d, hi_d in depth_ranges:
        in_d = ok & (depth >= lo_d) & (depth <= hi_d)
        for lo_m, hi_m in zip(edges[:-1], edges[1:], strict=True):
            s = in_d & (mag >= lo_m) & (mag < hi_m)
            ws = w[s]
            if ws.sum() <= 0:
                continue
            c = float(np.sum(ws * comp[s]) / ws.sum())
            n_eff = float(ws.sum() ** 2 / np.sum(ws**2))
            rows.append((lo_m, hi_m, lo_d, hi_d, c, np.sqrt(c * (1 - c) / n_eff), n_eff, int(s.sum())))
    out = Table(rows=rows, names=("mag_lo", "mag_hi", "depth_lo", "depth_hi", "completeness", "completeness_err",
                                  "n_eff", "n_injections"))
    out.meta.update(prior=dataclasses.asdict(prior), snr_cut=snr_cut)
    return out


def transfer_table(tables: list[Table], cfg: Config, model: Any, measured: Table, prior: SizePrior,
                   snr_cut: float = 5.0, mag_edges: tuple[float, ...] = DEFAULT_MAG_EDGES,
                   lf: MagnitudeLF | None = None) -> Table:
    """Weighted 16/50/84th percentiles of m_obs - m_true of the complete injections, per true-magnitude bin and
    estimator (SExtractor Kron, ABC-Kron)."""
    from abckron.report import scored_sets
    sets, tots = scored_sets(cfg, model, tables, measured)
    return transfer_from_scored(sets, tots, cfg, prior, snr_cut, mag_edges, lf)


def transfer_from_scored(sets: list[Any], tots: dict[str, list[np.ndarray]], cfg: Config, prior: SizePrior,
                         snr_cut: float = 5.0, mag_edges: tuple[float, ...] = DEFAULT_MAG_EDGES,
                         lf: MagnitudeLF | None = None) -> Table:
    """`transfer_table` from scored sets and their totals (`abckron.report.scored_sets`)."""
    mag, w, dm = [], [], {"sextractor_kron": [], "abc_kron": []}
    for s, ap, bk in zip(sets, tots["aperpy"], tots["abckron"], strict=True):
        keep = np.asarray(s.snr, float) >= snr_cut
        r = s.rows[keep]
        true_total = np.asarray(r["true_total_njy"], float)
        mag.append(np.asarray(r["mag_total"], float))
        w.append(prior_weights(r, cfg, prior, lf))
        with np.errstate(divide="ignore", invalid="ignore"):
            dm["sextractor_kron"].append(-2.5 * np.log10(np.asarray(ap, float)[keep] / true_total))
            dm["abc_kron"].append(-2.5 * np.log10(np.asarray(bk, float)[keep] / true_total))
    mag, w = np.concatenate(mag), np.concatenate(w)
    edges = np.asarray(mag_edges, float)
    rows = []
    for est, parts in dm.items():
        d = np.concatenate(parts)
        m_obs = mag + d
        for binned, key, sign in (("true", mag, 1.0), ("observed", m_obs, -1.0)):
            for lo_m, hi_m in zip(edges[:-1], edges[1:], strict=True):
                s = (key >= lo_m) & (key < hi_m) & np.isfinite(d)
                if s.sum() < 10:
                    continue
                p16, p50, p84 = _wquantiles(sign * d[s], w[s], (0.16, 0.5, 0.84))
                rows.append((est, binned, lo_m, hi_m, p16, p50, p84, float(w[s].sum() ** 2 / np.sum(w[s] ** 2))))
    out = Table(rows=rows, names=("estimator", "binned_in", "mag_lo", "mag_hi", "dm_16", "dm_50", "dm_84", "n_eff"))
    out.meta.update(prior=dataclasses.asdict(prior), lf=None if lf is None else dataclasses.asdict(lf), snr_cut=snr_cut,
                    dm="binned_in true: m_obs - m_true; binned_in observed: m_true - m_obs (mag)")
    return out


@dataclasses.dataclass
class InjectionSample:
    """Per-injection quantities for forward models: true magnitude, size and kind, local depth factor, catalog S/N
    and the observed magnitude of each estimator (NaN where not scored). Weights are applied per call, so a
    luminosity-function fit can evaluate many priors on one sample."""

    cfg: Config
    table: Table

    @classmethod
    def from_sets(cls, tables: list[Table], cfg: Config, model: Any, measured: Table) -> InjectionSample:
        from abckron.report import scored_sets
        sets, tots = scored_sets(cfg, model, tables, measured)
        parts = []
        for t, s, ap, bk in zip(tables, sets, tots["aperpy"], tots["abckron"], strict=True):
            out = Table({c: t[c] for c in ("mag_total", "re_arcsec", "kind", "true_depth")})
            out["snr"] = catalog_snr(t, cfg, model.noise)
            pos = {int(v): i for i, v in enumerate(np.asarray(t["trial"]))}
            idx = np.array([pos[int(v)] for v in np.asarray(s.rows["trial"])], int)
            true_total = np.asarray(s.rows["true_total_njy"], float)
            for name, est in (("sextractor_kron", ap), ("abc_kron", bk)):
                m_obs = np.full(len(t), np.nan)
                with np.errstate(divide="ignore", invalid="ignore"):
                    m_obs[idx] = np.asarray(t["mag_total"], float)[idx] - 2.5 * np.log10(np.asarray(est, float) / true_total)
                out[f"m_obs_{name}"] = m_obs
            parts.append(out)
        from astropy.table import vstack
        return cls(cfg, vstack(parts))

    def observed_fraction(self, prior: SizePrior, lf: MagnitudeLF | None, snr_cut: float = 5.0,
                          mag_edges: tuple[float, ...] = DEFAULT_MAG_EDGES, estimator: str = "abc_kron") -> Table:
        """Fraction of the injected population (weighted to `prior` and `lf`) that is detected with S/N >= snr_cut and
        measured in each bin of observed magnitude: N_obs(bin) = fraction x N_true over the injected magnitude range."""
        w = prior_weights(self.table, self.cfg, prior, lf)
        m_obs = np.asarray(self.table[f"m_obs_{estimator}"], float)
        ok = (np.asarray(self.table["snr"], float) >= snr_cut) & np.isfinite(m_obs)
        edges = np.asarray(mag_edges, float)
        h, _ = np.histogram(m_obs[ok], bins=edges, weights=w[ok])
        h2, _ = np.histogram(m_obs[ok], bins=edges, weights=w[ok] ** 2)
        out = Table({"mag_lo": edges[:-1], "mag_hi": edges[1:], "fraction": h / w.sum(),
                     "n_eff": np.where(h2 > 0, h**2 / np.where(h2 > 0, h2, 1), 0.0)})
        out.meta.update(estimator=estimator, snr_cut=snr_cut, prior=dataclasses.asdict(prior),
                        lf=None if lf is None else dataclasses.asdict(lf), true_range=list(self.cfg.inject.R.mag))
        return out

    def transfer_matrix(self, prior: SizePrior, true_edges: np.ndarray, obs_edges: np.ndarray,
                        estimator: str = "abc_kron", snr_cut: float = 5.0) -> tuple[np.ndarray, np.ndarray]:
        """T[i, j]: probability that a source in true-magnitude bin i is detected with S/N >= snr_cut and measured in
        observed bin j, under the size prior; and the effective number of injections per true bin.

        Rows sum to the completeness of the true bin (sources measured outside the observed range are lost). The
        luminosity function does not enter: with fine true bins (0.1 mag) the magnitude distribution inside a bin
        is irrelevant, so T is computed once and a fit evaluates N_obs = N_true @ T for every trial LF.
        """
        w = prior_weights(self.table, self.cfg, prior)
        m_true = np.asarray(self.table["mag_total"], float)
        m_obs = np.asarray(self.table[f"m_obs_{estimator}"], float)
        ok = (np.asarray(self.table["snr"], float) >= snr_cut) & np.isfinite(m_obs)
        h, _, _ = np.histogram2d(m_true[ok], m_obs[ok], bins=[true_edges, obs_edges], weights=w[ok])
        tot, _ = np.histogram(m_true, bins=true_edges, weights=w)
        tot2, _ = np.histogram(m_true, bins=true_edges, weights=w**2)
        with np.errstate(divide="ignore", invalid="ignore"):
            return h / tot[:, None], np.where(tot2 > 0, tot**2 / tot2, 0.0)

    def completeness_grid(self, true_edges: np.ndarray, re_edges_arcsec: np.ndarray,
                          snr_cut: float = 5.0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Completeness of the extended (Sersic) injections per bin of true magnitude and true r_e (no size prior: the
        sizes are binned), the number of injections per cell, and the completeness of the point sources per
        magnitude bin."""
        m = np.asarray(self.table["mag_total"], float)
        re = np.asarray(self.table["re_arcsec"], float)
        point = np.asarray(self.table["kind"]).astype(str) == "point"
        det = np.asarray(self.table["snr"], float) >= snr_cut
        n, _, _ = np.histogram2d(m[~point], re[~point], bins=[true_edges, re_edges_arcsec])
        k, _, _ = np.histogram2d(m[~point & det], re[~point & det], bins=[true_edges, re_edges_arcsec])
        n_p, _ = np.histogram(m[point], bins=true_edges)
        k_p, _ = np.histogram(m[point & det], bins=true_edges)
        with np.errstate(divide="ignore", invalid="ignore"):
            return k / n, n, k_p / n_p


def depth_label(lo: float, hi: float, m5_ref: float | None) -> str:
    """A range of the local depth factor (median noise within 10 px / median noise of the image) as 5-sigma point-source
    depths: m5 = m5_ref - 2.5 log10(factor), m5_ref the depth at the median noise."""
    if m5_ref is None:
        return f"depth factor {lo:.2f}-{hi:.2f}"
    return f"5\u03c3 {m5_ref - 2.5 * np.log10(hi):.1f}-{m5_ref - 2.5 * np.log10(lo):.1f} AB (factor {lo:.2f}-{hi:.2f})"


def summary(comp: Table) -> dict[str, dict[str, float]]:
    """m90, m50 and the fewest effective injections in a 5-95% bin, for all depths and each depth bin."""
    out = {}
    for lo, hi in sorted({(float(r["depth_lo"]), float(r["depth_hi"])) for r in comp}, key=lambda d: d[0] - d[1]):
        s = comp[(comp["depth_lo"] == lo) & (comp["depth_hi"] == hi)]
        mid = 0.5 * (np.asarray(s["mag_lo"]) + np.asarray(s["mag_hi"]))
        c = np.asarray(s["completeness"])

        def m_at(level: float) -> float:
            k = np.flatnonzero((c[:-1] >= level) & (c[1:] < level))
            return float("nan") if not k.size else float(np.interp(level, [c[k[-1] + 1], c[k[-1]]],
                                                                   [mid[k[-1] + 1], mid[k[-1]]]))
        trans = (c > 0.05) & (c < 0.95)
        out[f"{lo:.2f}-{hi:.2f}"] = {"m90": m_at(0.9), "m50": m_at(0.5),
                                     "min_n_eff": float(np.min(np.asarray(s["n_eff"])[trans])) if trans.any() else float("nan")}
    return out


def figure(comp: Table, trans: Table, path: Path, title: str, m5_ref: float | None = None) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10.5, 3.8))
    ranges = sorted({(float(r["depth_lo"]), float(r["depth_hi"])) for r in comp})
    lo_all, hi_all = min(r[0] for r in ranges), max(r[1] for r in ranges)
    ranges = [(lo_all, hi_all)] + [r for r in ranges if r != (lo_all, hi_all)]
    for k, (lo, hi) in enumerate(ranges):
        s = (comp["depth_lo"] == lo) & (comp["depth_hi"] == hi)
        mid = 0.5 * (comp["mag_lo"][s] + comp["mag_hi"][s])
        label = "all depths" if k == 0 else depth_label(lo, hi, m5_ref)
        a1.plot(mid, comp["completeness"][s], lw=2.0 if k == 0 else 1.2, color="k" if k == 0 else f"C{k}", label=label)
    a1.set_xlabel("true total magnitude (AB)")
    a1.set_ylabel(f"completeness (S/N >= {comp.meta.get('snr_cut', 5):g})")
    a1.set_ylim(0, 1.05)
    a1.legend(fontsize=8, frameon=False, loc="lower left")
    s_all = (comp["depth_lo"] == lo_all) & (comp["depth_hi"] == hi_all)
    shown = {float(m) for m, c in zip(comp["mag_lo"][s_all], comp["completeness"][s_all], strict=True) if c >= 0.05}
    for est, name, col in (("sextractor_kron", "SExtractor Kron", "#d1495b"), ("abc_kron", "ABC-Kron", "#1d2bd8")):
        s = (trans["estimator"] == est) & (trans["binned_in"] == "true") & np.isin(np.asarray(trans["mag_lo"], float),
                                                                                    sorted(shown))
        mid = 0.5 * (trans["mag_lo"][s] + trans["mag_hi"][s])
        a2.fill_between(mid, trans["dm_16"][s], trans["dm_84"][s], color=col, alpha=0.15, lw=0,
                        label=f"{name}, 16-84%")
        a2.plot(mid, trans["dm_50"][s], color=col, lw=1.6, label=f"{name}, median")
    a2.axhline(0, color="0.4", lw=0.7, label="m_obs = m_true")
    a2.set_xlabel("true total magnitude (AB)")
    a2.set_ylabel("m_obs - m_true (mag; < 0: too bright)")
    a2.set_title("detected injections, where completeness >= 5%", fontsize=9)
    a2.legend(fontsize=8, frameon=False)
    fig.suptitle(title, fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def run_completeness(cfg: Config, model_path: Path, set_paths: list[Path], measured_path: Path, prior: SizePrior,
                     snr_cut: float, out_dir: Path, lf: MagnitudeLF | None = None) -> Path:
    """`abckron completeness`: completeness.ecsv, transfer.ecsv, completeness.png and completeness.json in out_dir."""
    from abckron.io import read_table
    from abckron.model import EBModel
    out_dir.mkdir(parents=True, exist_ok=True)
    model = EBModel.load(model_path)
    tables = []
    for p in set_paths:
        t = read_table(p)
        t.convert_bytestring_to_unicode()
        tables.append(t)
    log.info("completeness: %d injection sets (%d trials), prior %s, S/N >= %g", len(tables),
             sum(len(t) for t in tables), prior, snr_cut)
    comp = completeness_table(tables, cfg, model.noise, prior, snr_cut, lf=lf)
    trans = transfer_table(tables, cfg, model, read_table(measured_path), prior, snr_cut, lf=lf)
    comp.write(out_dir / "completeness.ecsv", overwrite=False)
    trans.write(out_dir / "transfer.ecsv", overwrite=False)
    from abckron.auto import point_source_depth
    m5_ref = point_source_depth(cfg, model.noise)
    figure(comp, trans, out_dir / "completeness.png",
           f"{cfg.field.name}: median r_e {prior.re27_arcsec:g}\" at 27 mag, {prior.sigma_dex:g} dex, "
           f"point fraction {prior.point_frac:g}", m5_ref)
    by_depth = summary(comp)
    (out_dir / "completeness.json").write_text(json.dumps({"prior": dataclasses.asdict(prior), "snr_cut": snr_cut,
                                                           "depth_5sigma_ab_at_factor_1": m5_ref,
                                                           "lf": None if lf is None else dataclasses.asdict(lf),
                                                           "depth_factor": by_depth}, indent=1))
    for d, v in by_depth.items():
        log.info("completeness, depth factor %s: m90 %.2f, m50 %.2f, fewest effective injections in a 5-95%% bin %.0f",
                 d, v["m90"], v["m50"], v["min_n_eff"])
    log.info("completeness tables and figure in %s", out_dir)
    return out_dir


def add_completeness_parser(sub: Any) -> None:
    p = sub.add_parser("completeness", help="completeness and magnitude transfer under a size prior (injection sets)")
    p.add_argument("-c", "--config", required=True, type=Path)
    p.add_argument("--local", type=Path, default=None)
    p.add_argument("--model", required=True, type=Path, help="calibrated model (model.json)")
    p.add_argument("--sets", required=True, nargs="+", type=Path, help="R injection sets (validation sets)")
    p.add_argument("--measured", required=True, type=Path, help="measured real detections (measured.fits)")
    p.add_argument("--re27", type=float, default=None, help="median r_e at 27 mag (arcsec); default: the field's")
    p.add_argument("--sigma-dex", type=float, default=0.25)
    p.add_argument("--point-frac", type=float, default=0.1)
    p.add_argument("--re-l-power", type=float, default=None,
                   help="beta of r_e ~ L**beta (default: the R design's, 0.25)")
    p.add_argument("--lf", default=None, help="target magnitude distribution: schechter:M_STAR,ALPHA or "
                                              "dpl:M_STAR,ALPHA,BETA (apparent magnitudes); default: the injections'")
    p.add_argument("--snr", type=float, default=5.0, help="S/N cut in the color aperture")
    p.add_argument("--out", required=True, type=Path, help="output directory")
    p.set_defaults(func=_cmd_completeness)


def _cmd_completeness(args: Any) -> int:
    from abckron.config import load_config
    cfg = load_config(args.config, args.local)
    prior = SizePrior.field(cfg) if args.re27 is None else SizePrior(args.re27, args.sigma_dex, args.point_frac,
                                                                      args.re_l_power)
    lf = MagnitudeLF.parse(args.lf) if args.lf else None
    run_completeness(cfg, args.model, args.sets, args.measured, prior, args.snr, args.out, lf)
    return 0
