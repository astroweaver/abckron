"""Diagnostic report of a ABC-Kron run: one page (index.html) with PNG figures for the field it was run on.

Always: the correction factor tot_cor = total / color-aperture flux against the color-aperture S/N on the real
catalog, for ABC-Kron and for SExtractor Kron (the aperpy v1.2 rule) computed on the same measurements, with the share of large
corrections per S/N bin. With injection sets (validation sets, not the set the lookup was built from): failure rates
and the median recovered flux by catalog S/N for both, the recovered flux of extended galaxies against size, and the
lookup neighbors of four example injections.

`write_report(out_dir, cfg, model, measured, totals, sets)` writes it; `abckron report`, the last step of `abckron run`,
`abckron apply` (unless --no-report) and `catalog_totals(report_dir=...)` call it.
"""
from __future__ import annotations

import dataclasses
import html
import logging
from datetime import UTC, datetime
from itertools import pairwise
from pathlib import Path
from typing import Any

import numpy as np
from astropy.table import Table

log = logging.getLogger(__name__)

SNR_BINS_TOTCOR = ((5.0, 7.0), (7.0, 10.0), (10.0, 20.0), (20.0, np.inf))
SNR_BINS_RATES = ((3.0, 5.0), (5.0, 7.0), (7.0, 10.0), (10.0, 20.0), (20.0, np.inf))
RE_EDGES = np.array([0.03, 0.1, 0.2, 0.3, 0.5, 1.0, 2.0])
COL_AP, COL_BK = "#d1495b", "#1d2bd8"


# ------------------------------------------------------------------------------------------------
# real catalog
# ------------------------------------------------------------------------------------------------
def _aperpy_ee(cfg: Any, model: Any) -> Any:
    """aperpy's growth curve from the matched PSF; None (with a warning) when the PSF file is not available, in
    which case the report omits the aperpy comparison."""
    from abckron.compare import offset_growth_curve
    path = Path(cfg.image_path("psf_matched"))
    if not path.is_file():
        log.warning("report: matched PSF %s not found; the aperpy v1.2 comparison is omitted", path)
        return None
    return offset_growth_curve(path, model.growth.norm)


def catalog_totcor(cfg: Any, model: Any, measured: Table, totals: Table) -> dict[str, np.ndarray]:
    """S/N_circ and tot_cor (aperpy v1.2 rule and ABC-Kron) of the selected real detections.

    tot_cor is relative to the color aperture (aperpy's use_aper from the isophotal area, uncapped) measured by
    ABC-Kron; S/N_circ = color-aperture flux / (empty-aperture noise x local depth).
    """
    from abckron.compare import production_total
    from abckron.inputs import use_aper_index
    sel = np.asarray(measured["selected"], bool) if "selected" in measured.colnames else np.ones(len(measured), bool)
    m, tot = measured[sel], np.asarray(totals["total"], float)[sel]
    radii = np.asarray(cfg.aperture_radii_pix, float)
    idx = use_aper_index(np.asarray(m["tnpix"], float), cfg.photometry.aperture_diameters_arcsec, cfg.field.pixel_scale_arcsec)
    fap = np.stack([np.asarray(m[c], float) for c in cfg.aperture_columns], 1)
    f_aper = fap[np.arange(len(m)), idx]
    ee = _aperpy_ee(cfg, model)
    if ee is None:
        tc_ap = np.full(len(m), np.nan)
    else:
        tc_ap = np.asarray(production_total(fap, np.asarray(m["f_auto"], float), np.asarray(m["r_kron_circ"], float),
                                            idx, radii, ee)["tot_cor"], float)
    with np.errstate(divide="ignore", invalid="ignore"):
        snr = f_aper / (model.noise.sig(radii[idx]) * np.asarray(m["depth"], float))
        tc_bk = tot / f_aper
    return {"snr": snr, "aperpy": tc_ap, "abckron": tc_bk}


def totcor_rows(tc: dict[str, np.ndarray]) -> list[list[str]]:
    rows = []
    for lo, hi in SNR_BINS_TOTCOR:
        m = (tc["snr"] >= lo) & (tc["snr"] < hi)
        cells = [_bin_label(lo, hi), f"{int(m.sum()):,}"]
        for e in ("aperpy", "abckron"):
            v = tc[e][m]
            ok = m.any() and np.isfinite(v).any()
            cells.append(f"{100 * np.mean(v > 5):.1f} ({100 * np.mean(v > 10):.1f})" if ok else "–")
        rows.append(cells)
    return rows


# ------------------------------------------------------------------------------------------------
# injection sets
# ------------------------------------------------------------------------------------------------
def scored_sets(cfg: Any, model: Any, sets: list[Table], measured: Table) -> tuple[list[Any], dict[str, list[np.ndarray]]]:
    """Scored injection sets and the totals of aperpy v1.2 and ABC-Kron on them."""
    from abckron.compare import production_total
    from abckron.inputs import use_aper_index
    from abckron.validate import prepare_set
    ee = _aperpy_ee(cfg, model)
    radii = np.asarray(cfg.aperture_radii_pix, float)
    out, tots = [], {"aperpy": [], "abckron": []}
    for i, t in enumerate(sets):
        if "set" in t.colnames:
            t.convert_bytestring_to_unicode()
        s = prepare_set(t, cfg, model.noise, model.growth, name=f"set{i}", real=measured)
        r = s.rows
        idx = use_aper_index(np.asarray(r["tnpix"], float), cfg.photometry.aperture_diameters_arcsec, cfg.field.pixel_scale_arcsec)
        fap = np.stack([np.asarray(r[c], float) for c in cfg.aperture_columns], 1)
        tots["aperpy"].append(np.full(len(r), np.nan) if ee is None else
                              production_total(fap, np.asarray(r["f_auto"], float), np.asarray(r["r_kron_circ"], float),
                                               idx, radii, ee)["total"])
        tots["abckron"].append(np.asarray(model.apply(r)["total"], float))
        out.append(dataclasses.replace(s, block=np.asarray(s.block) + 100000 * (i + 1)))
    return out, tots


def _subset(s: Any, m: np.ndarray) -> Any:
    return dataclasses.replace(s, rows=s.rows[m], snr=s.snr[m], snr_true=s.snr_true[m], t_ref=s.t_ref[m], w=s.w[m],
                               cls=s.cls[m], block=s.block[m])


def rates_rows(cfg: Any, sets: list[Any], tots: dict[str, list[np.ndarray]]) -> list[list[str]]:
    from abckron.validate import score_totals
    vc = dataclasses.replace(cfg.validate, snr_thresholds=(7.0, 20.0))
    rows = []
    for e, name in (("aperpy", "SExtractor Kron"), ("abckron", "ABC-Kron")):
        q = score_totals(sets, tots[e], vc)
        rows.append([name] + [f"{q[k]:.2f}" for k in ("b4_7", "b2_7", "b4_20", "b2_20", "f2_7", "f2_20")])
    return rows


def _wmedian(x: np.ndarray, w: np.ndarray) -> float:
    o = np.argsort(x)
    cw = np.cumsum(w[o]) / w.sum()
    return float(x[o][min(np.searchsorted(cw, 0.5), x.size - 1)])


def bins_rows(cfg: Any, sets: list[Any], tots: dict[str, list[np.ndarray]]) -> list[list[str]]:
    """Per catalog S/N bin: rows, each estimator's 4x / 2x too bright / 2x too faint (percent), and the median
    estimated / true total of compact and extended sources."""
    from abckron.validate import _tag, score_totals
    rows = []
    for lo, hi in SNR_BINS_RATES:
        masks = [(s.snr >= lo) & (s.snr < hi) for s in sets]
        n = int(sum(m.sum() for m in masks))
        if n < 100:
            continue
        ss = [_subset(s, m) for s, m in zip(sets, masks)]
        vc = dataclasses.replace(cfg.validate, snr_thresholds=(lo,))
        tag = _tag(lo)
        cells, light = [_bin_label(lo, hi), f"{n:,}"], []
        for e in ("aperpy", "abckron"):
            tt = [t[m] for t, m in zip(tots[e], masks)]
            q = score_totals(ss, tt, vc)
            cells.append(f"{q[f'b4_{tag}']:.2f} / {q[f'b2_{tag}']:.1f} / {q[f'f2_{tag}']:.1f}")
            r = np.concatenate([t / s.t_ref for t, s in zip(tt, ss)])
            w = np.concatenate([s.w for s in ss])
            cls = np.concatenate([s.cls for s in ss])
            parts = []
            for g in (("point", "compact"), ("intermediate", "large")):
                gm = np.isin(cls, g) & np.isfinite(r) & (r > 0)
                parts.append(f"{_wmedian(r[gm], w[gm]):.2f}" if gm.sum() > 30 else "–")
            light.append("/".join(parts))
        rows.append(cells + [" · ".join(light)])
    return rows


def size_curve(sets: list[Any], tots: dict[str, list[np.ndarray]]) -> dict[str, list[float]]:
    """Weighted median estimated / true total of extended injections at true S/N 6-24 by true half-light radius."""
    out: dict[str, list[float]] = {"re_mid": [], "n": [], "aperpy": [], "abckron": []}
    for a, b in pairwise(RE_EDGES):
        ms = [np.isin(s.cls, ("intermediate", "large")) & (s.snr_true >= 6) & (s.snr_true < 24)
              & (np.asarray(s.rows["re_arcsec"], float) >= a) & (np.asarray(s.rows["re_arcsec"], float) < b) for s in sets]
        n = int(sum(m.sum() for m in ms))
        if n < 40:
            continue
        w = np.concatenate([s.w[m] for s, m in zip(sets, ms)])
        out["re_mid"].append(float(np.sqrt(a * b)))
        out["n"].append(n)
        for e in ("aperpy", "abckron"):
            r = np.concatenate([t[m] / s.t_ref[m] for t, s, m in zip(tots[e], sets, ms)])
            ok = np.isfinite(r) & (r > 0)
            out[e].append(_wmedian(r[ok], w[ok]))
    return out


def neighbors(lookup: Any, f: dict[str, np.ndarray], i: int) -> tuple[np.ndarray, np.ndarray]:
    """log10 c of the k nearest training injections of row i after the local-linear correction, and their weights
    (as LookupTable.predict)."""
    from abckron.lookup import RIDGE
    x = np.array([[f[n][i] for n in lookup.names]]) / lookup.scale
    _, idx = lookup._tree.query(x, k=lookup.k)
    idx = idx[0]
    yy, ww = lookup.y[idx].copy(), lookup.w[idx]
    if lookup.local_linear:
        dx = lookup.x[idx] / lookup.scale - x
        am = np.concatenate([np.ones((dx.shape[0], 1)), dx], 1)
        aw = am * ww[:, None]
        gram = aw.T @ am
        diag = np.diag(gram).copy()
        diag[0] = 0.0
        b = np.linalg.solve(gram + RIDGE * np.diag(diag) + 1e-12 * np.eye(am.shape[1]), aw.T @ yy)
        yy = yy - dx @ b[1:]
    return yy, ww


def pick_examples(model: Any, sets: list[Any], tots: dict[str, list[np.ndarray]], seed: int = 7) -> list[dict[str, Any]]:
    """Four example injections (isolated galaxy, neighbor light in the Kron ellipse, crowded compact source, faint
    extended galaxy) with their lookup neighbors."""
    from abckron.lookup import features
    s = sets[0]
    r = s.rows
    d, fl = model.inputs(r)
    f = features(r, d, fl, model.config, model.growth, model.noise, model.zeta_k_crit)
    truth, bk = s.t_ref, tots["abckron"][0]
    kron = d.u * 10 ** f["lc"]
    mfrac = np.asarray(r["kron_area_masked_frac"], float)
    ext, pc = np.isin(s.cls, ("intermediate", "large")), np.isin(s.cls, ("point", "compact"))
    with np.errstate(divide="ignore", invalid="ignore"):
        rb, rk = bk / truth, kron / truth
    cands = {"Isolated galaxy": ext & (mfrac == 0) & (s.snr > 20) & (s.snr < 100) & (np.abs(rb - 1) < 0.1),
             "Neighbor light in the Kron ellipse": (rk > 2) & (np.abs(rb - 1) < 0.25) & (s.snr > 10),
             "Crowded compact source": pc & (mfrac >= 0.05) & (s.snr > 10) & (np.abs(rb - 1) < 0.25),
             "Faint extended galaxy": ext & (s.snr_true >= 6) & (s.snr_true < 12)}
    rng = np.random.default_rng(seed)
    out, used = [], set()
    for title, m in cands.items():
        c = np.setdiff1d(np.flatnonzero(m & np.isfinite(rb)), list(used))
        if c.size == 0:
            continue
        i = int(rng.choice(c))
        used.add(i)
        yy, ww = neighbors(model.lookup, f, i)
        out.append({"title": title, "snr": float(s.snr[i]), "c_true": float(truth[i] / d.u[i]),
                    "c_kron": float(kron[i] / d.u[i]), "c_abckron": float(bk[i] / d.u[i]), "logc": yy, "w": ww})
    return out


# ------------------------------------------------------------------------------------------------
# figures
# ------------------------------------------------------------------------------------------------
def _running(x: np.ndarray, y: np.ndarray, edges: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mid, q = [], []
    for a, b in pairwise(edges):
        m = (x >= a) & (x < b) & np.isfinite(y)
        if m.sum() >= 40:
            mid.append(np.sqrt(a * b))
            q.append(np.percentile(y[m], [50, 84, 97.5]))
    return np.array(mid), np.array(q)


def fig_totcor(tc: dict[str, np.ndarray], path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    edges = np.logspace(np.log10(5), 3, 13)
    panels = [p for p in (("aperpy", "SExtractor Kron", COL_AP), ("abckron", "ABC-Kron", COL_BK))
              if np.isfinite(tc[p[0]]).any()]
    fig, axes = plt.subplots(1, len(panels), figsize=(4.2 * len(panels), 3.4), sharey=True, squeeze=False)
    axes = axes[0]
    for ax, (e, name, col) in zip(axes, panels):
        ok = np.isfinite(tc[e]) & (tc["snr"] >= 5)
        ax.scatter(tc["snr"][ok], tc[e][ok], s=1, c="0.6", alpha=0.25, lw=0, rasterized=True, label="sources")
        mid, q = _running(tc["snr"][ok], tc[e][ok], edges)
        if len(mid):
            for j, (ls, lab) in enumerate((("-", "median"), ("--", "84th percentile"), (":", "97.5th percentile"))):
                ax.plot(mid, q[:, j], color=col, lw=1.6 if j == 0 else 1.0, ls=ls, label=lab)
        for yv in (5, 10):
            ax.axhline(yv, color="0.3", lw=0.6, ls=(0, (2, 3)), label="tot_cor = 5, 10" if yv == 5 else None)
        ax.legend(fontsize=7, frameon=False, loc="upper right", markerscale=6)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlim(4.5, 1500)
        ax.set_ylim(0.8, 40)
        ax.set_title(f"{name}: {100 * np.mean(tc[e][ok] > 5):.1f}% of sources with tot_cor > 5", fontsize=9)
        ax.set_xlabel("S/N in the color aperture")
    axes[0].set_ylabel("tot_cor (ratio)")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def fig_size(sz: dict[str, list[float]], path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(5.6, 3.4))
    for e, name, col, mk in (("aperpy", "SExtractor Kron", COL_AP, "s"), ("abckron", "ABC-Kron", COL_BK, "o")):
        ax.plot(sz["re_mid"], sz[e], color=col, marker=mk, ms=4.5, lw=1.5, label=name)
    ax.axhline(1, color="0.3", lw=0.7)
    ax.set_xscale("log")
    ax.set_ylim(0, 1.2)
    ax.set_xlabel("true half-light radius (arcsec)")
    ax.set_ylabel("estimated / true flux (median)")
    ax.legend(fontsize=8, frameon=False, loc="lower left")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def fig_neighbors(ex: list[dict[str, Any]], path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.ticker
    fig, axes = plt.subplots(1, len(ex), figsize=(2.6 * len(ex) + 0.4, 2.8), squeeze=False)
    bins = np.logspace(np.log10(0.3), np.log10(16), 40)
    for ax, q in zip(axes[0], ex):
        ax.hist(10 ** q["logc"], bins=bins, weights=q["w"], color="0.8", lw=0, label="accepted injections")
        for v, col, ls, lab in ((q["c_abckron"], COL_BK, "-", "ABC-Kron"), (q["c_kron"], COL_AP, ":", "Kron (v / u)"),
                                (q["c_true"], "0.1", "-", "true")):
            ax.axvline(v, color=col, ls=ls, lw=1.3, label=lab)
        ax.set_xscale("log")
        vals = (q["c_kron"], q["c_true"], q["c_abckron"])
        ax.set_xlim(min(0.6, 0.8 * min(vals)), max(8.0, 1.3 * max(vals)))
        ax.xaxis.set_major_locator(matplotlib.ticker.FixedLocator([0.7, 1, 2, 4, 8, 16, 32]))
        ax.xaxis.set_major_formatter(matplotlib.ticker.FormatStrFormatter("%g"))
        ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        ax.set_yticks([])
        ax.set_title(f"{q['title']}\nS/N {q['snr']:.0f}", fontsize=8)
        ax.set_xlabel("c = total / u", fontsize=8)
    axes[0][0].legend(fontsize=6.5, frameon=False, loc="upper right")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


# ------------------------------------------------------------------------------------------------
# page
# ------------------------------------------------------------------------------------------------
def _bin_label(lo: float, hi: float) -> str:
    return f"≥ {lo:g}" if not np.isfinite(hi) else f"{lo:g}–{hi:g}"


def _table(heads: list[str], rows: list[list[str]]) -> str:
    th = "".join(f"<th>{html.escape(h)}</th>" for h in heads)
    body = "".join("<tr>" + "".join(f"<td>{html.escape(c)}</td>" for c in r) + "</tr>" for r in rows)
    return f"<div class=scroll><table><thead><tr>{th}</tr></thead><tbody>{body}</tbody></table></div>"


CSS = """body{margin:0;font:16px/1.55 Georgia,serif;color:#1a1a1f;background:#fff}main{max-width:980px;margin:0 auto;padding:32px 20px 60px}
h1{font-size:30px;margin:0 0 .2em}h2{font-size:22px;margin-top:1.6em;border-top:1px solid #ddd;padding-top:.8em}p{max-width:72ch}
.sub{color:#5e5e68}table{border-collapse:collapse;width:100%;font:14px/1.4 system-ui,sans-serif;margin:8px 0 14px}
th,td{text-align:left;padding:6px 8px;border-bottom:1px solid #ddd;vertical-align:top}th{border-bottom:1.5px solid #1a1a1f}
td:not(:first-child){font-variant-numeric:tabular-nums}.scroll{overflow-x:auto}img{max-width:100%;border:1px solid #ddd}
figcaption{font:14px/1.5 system-ui,sans-serif;color:#5e5e68}"""


def completeness_section(cfg: Any, model: Any, sets: list[Table], ss: list[Any], tots: dict[str, list[np.ndarray]],
                         out: Path) -> list[str]:
    """Completeness and magnitude transfer (abckron.completeness) for the field's sizes and a high-z size prior."""
    from abckron.auto import point_source_depth
    from abckron.completeness import SizePrior, completeness_table, depth_label, figure, summary, transfer_from_scored
    m5_ref = point_source_depth(cfg, model.noise)
    parts = ["<h2>Completeness and magnitude transfer</h2>",
             ("<p>Injections detected with S/N ≥ 5 in the color aperture, weighted to a size distribution and binned in "
              "true magnitude and in the local depth at the injected position, given as the 5σ point-source depth in the "
              f"0.20\" aperture ({m5_ref:.2f} AB at the image's median noise; the local depth factor is the median noise "
              "within 10 pixels over the image median). Transfer: median and 16–84% range of m_obs − m_true of "
              "these injections. Other size priors: <code>abckron completeness</code>.</p>")]
    rows = []
    for name, prior, png in (("field sizes", SizePrior.field(cfg), "completeness_field.png"),
                             ("high-z sizes", SizePrior(0.06, 0.25, 0.10), "completeness_hz.png")):
        comp = completeness_table(sets, cfg, model.noise, prior)
        trans = transfer_from_scored(ss, tots, cfg, prior)
        figure(comp, trans, out / png, f"{name}: median r_e {prior.re27_arcsec:g}\" at 27 mag, {prior.sigma_dex:g} dex, "
                                      f"point fraction {prior.point_frac:g}", m5_ref)
        parts.append(f"<figure><img src='{png}' alt='completeness and magnitude transfer, {name}'></figure>")
        for d, v in summary(comp).items():
            lo, hi = (float(x) for x in d.split("-"))
            rows.append([name, depth_label(lo, hi, m5_ref), f"{v['m90']:.2f}", f"{v['m50']:.2f}", f"{v['min_n_eff']:.0f}"])
    parts.append(_table(["Size prior", "Local 5σ point-source depth", "m90 (AB)", "m50 (AB)",
                         "n_eff = (Σw)²/Σw²: fewest in a 0.25 mag bin with 5–95% completeness"], rows))
    return parts


def write_report(out_dir: str | Path, cfg: Any, model: Any, measured: Table, totals: Table,
                 sets: list[Table] | None = None) -> Path:
    """Write the diagnostic report (index.html and PNGs) into out_dir and return the page's path.

    Args:
        out_dir: output directory (created).
        cfg: the field's Config; model: the applied EBModel (estimator "lookup").
        measured: the measured real table (`abckron measure`); totals: `model.apply(measured)`, same rows.
        sets: injection tables for the performance section; use validation sets, not the set the lookup was
            built from (its own injections would score in-sample). None: real-catalog diagnostics only.
    """
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    n_sel = int(np.sum(measured["selected"])) if "selected" in measured.colnames else len(measured)
    n_cat = int(np.sum(np.asarray(measured["cat_id"]) >= 0)) if "cat_id" in measured.colnames else 0
    sparse = np.asarray(totals["flag_lookup_sparse"], bool) if "flag_lookup_sparse" in totals.colnames else np.zeros(len(totals), bool)
    depth = np.asarray(totals["flag_depth"], bool) if "flag_depth" in totals.colnames else np.zeros(len(totals), bool)
    parts = [f"<h1>ABC-Kron report: {html.escape(cfg.field.name)}</h1>",
             (f"<p class=sub>{datetime.now(UTC):%Y-%m-%d}. Method {html.escape(cfg.field.method_version)}. "
              f"{len(measured):,} detections, {n_sel:,} selected, {n_cat:,} matched to the release catalog. "
              f"flag_lookup_sparse: {100 * sparse.mean():.1f}% of the detections; "
              f"flag_depth: {100 * depth.mean():.1f}%.</p>")]
    tc = catalog_totcor(cfg, model, measured, totals)
    fig_totcor(tc, out / "totcor.png")
    no_ap = "" if np.isfinite(tc["aperpy"]).any() else " The SExtractor Kron comparison is omitted: the matched PSF was not found."
    parts += ["<h2>tot_cor on the real catalog</h2>",
              ("<p>tot_cor = total / color-aperture flux, the factor that converts color-aperture fluxes to total "
               "fluxes. ABC-Kron and SExtractor Kron (the aperpy v1.2 rule: Kron flux corrected for the PSF, not below "
               f"the aperture flux corrected for the PSF), both on the same measurements; selected sources with S/N ≥ 5.{no_ap}</p>"),
              ("<figure><img src='totcor.png' alt='tot_cor against color-aperture S/N for SExtractor Kron and ABC-Kron'>"
               "<figcaption>Lines: running median (solid), 84th (dashed) and 97.5th percentile (dotted); dotted "
               "horizontal lines at 5 and 10.</figcaption></figure>"),
              "<p>Percent of the sources in each S/N bin with tot_cor &gt; 5 (in brackets &gt; 10):</p>",
              _table(["S/N in the color aperture", "Sources", "SExtractor Kron (%)", "ABC-Kron (%)"], totcor_rows(tc))]
    if sets:
        ss, tots = scored_sets(cfg, model, sets, measured)
        parts += ["<h2>Performance on injections</h2>",
                  (f"<p>{len(sets)} injection set(s), {sum(len(s.t_ref) for s in ss):,} scored injections, weighted to "
                   "the real catalog. Rates are percentages of the injections above the catalog S/N cut whose total "
                   "flux is overestimated by more than a factor of 4 or 2, or underestimated by more than a factor "
                   "of 2.</p>"),
                  _table(["Estimator", "4× too bright, S/N ≥ 7 (%)", "2× too bright, S/N ≥ 7 (%)",
                          "4× too bright, S/N ≥ 20 (%)", "2× too bright, S/N ≥ 20 (%)", "2× too faint, S/N ≥ 7 (%)",
                          "2× too faint, S/N ≥ 20 (%)"], rates_rows(cfg, ss, tots)),
                  ("<p>By catalog S/N. Median ratio: weighted median of estimated / true total flux (1 is unbiased), "
                   "compact / extended, SExtractor Kron · ABC-Kron.</p>"),
                  _table(["Catalog S/N", "Injections", "SExtractor Kron: 4× / 2× too bright / 2× too faint (%)",
                          "ABC-Kron: 4× / 2× too bright / 2× too faint (%)", "Median estimated / true (ratio)"],
                         bins_rows(cfg, ss, tots))]
        sz = size_curve(ss, tots)
        if sz["re_mid"]:
            fig_size(sz, out / "size.png")
            parts += [("<figure><img src='size.png' alt='recovered flux of extended injections against size'>"
                       "<figcaption>Extended injections at true S/N 6–24: median ratio of estimated to true flux against "
                       f"true half-light radius (bins of {', '.join(str(n) for n in sz['n'])} injections).</figcaption></figure>")]
        parts += completeness_section(cfg, model, sets, ss, tots, out)
        ex = pick_examples(model, ss, tots)
        if ex:
            fig_neighbors(ex, out / "neighbors.png")
            parts += ["<h2>Accepted injections of four example injections</h2>",
                      ("<figure><img src='neighbors.png' alt='accepted injections of four example injections'>"
                       "<figcaption>The 100 injections of the lookup nearest to each example in the measurements: "
                       "weighted histogram of their c = true total / u after the regression adjustment. Blue: ABC-Kron; "
                       "red dotted: c implied by the Kron flux; black: true c.</figcaption></figure>")]
    page = (f"<!DOCTYPE html><html lang=en><head><meta charset=utf-8><title>ABC-Kron report: {html.escape(cfg.field.name)}"
            f"</title><meta name=viewport content='width=device-width,initial-scale=1'><style>{CSS}</style></head>"
            f"<body><main>{''.join(parts)}</main></body></html>")
    path = out / "index.html"
    path.write_text(page)
    log.info("report: %s", path)
    return path


# ------------------------------------------------------------------------------------------------
# versioned run and CLI
# ------------------------------------------------------------------------------------------------
def run_report(cfg: Any, model_path: Path, measured_path: Path, set_paths: list[Path], runs_root: str | Path,
               command: str) -> Path:
    """`abckron report`: write the report of a model applied to a measured table into a new runs_root/report/vNN."""
    from abckron.io import read_table
    from abckron.model import EBModel
    from abckron.rundir import next_version_dir, run_log, write_manifest, write_readme
    run_dir = next_version_dir(Path(runs_root) / "report")
    with run_log(run_dir, "report"):
        model = EBModel.load(model_path)
        measured = read_table(measured_path)
        sets = [read_table(p) for p in set_paths]
        page = write_report(run_dir, cfg, model, measured, model.apply(measured), sets)
        inputs = {"model": Path(model_path), "measured": Path(measured_path)} | {f"set{i}": Path(p) for i, p in enumerate(set_paths)}
        write_manifest(run_dir, command, cfg, inputs, {"report": page}, {"n_sets": len(set_paths)})
        write_readme(run_dir, "abckron report", command, cfg, {"index.html": "diagnostic report with PNG figures"})
    return run_dir


def add_report_parser(sub: Any) -> None:
    """Register `abckron report` on the CLI's subparsers."""
    p = sub.add_parser("report", help="diagnostic report (HTML and figures) of a model on a measured table "
                                      "(new runs/report/vNN)")
    p.add_argument("-c", "--config", required=True, type=Path)
    p.add_argument("--local", type=Path, default=None, help="machine-local overrides (paths)")
    p.add_argument("--model", required=True, type=Path, help="model.json")
    p.add_argument("--measured", required=True, type=Path, help="measured real table (abckron measure)")
    p.add_argument("--sets", type=Path, nargs="*", default=[],
                   help="validation injection tables for the performance section (not the lookup's own R set)")
    p.add_argument("--runs", type=Path, default=Path("runs"), help="root of the versioned run directories")
    p.set_defaults(func=_cmd_report)


def _cmd_report(args: Any) -> int:
    from abckron.cli import command_line
    from abckron.config import load_config
    run_dir = run_report(load_config(args.config, args.local), args.model, args.measured, args.sets, args.runs,
                         command_line(args))
    log.info("report in %s", run_dir / "index.html")
    return 0
