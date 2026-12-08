"""Prior atlas and prior comparison figures (`abckron plot-prior`; needs the `plots` extra, matplotlib).

Port of the study's `prior_atlas_v05.py` (MINERVA study v03b, the study code) with the
amendments of REVIEW Section 6: maps on the prior's own axes (m_u and lg A, which is lg A' = lg A_iso +
beta lg depth_eff for an isodep model), hatching where the Kron-used support (rows at the cell; older models: n_eff) is below 20 (B8, v08), a panel with
the magnitude-marginal prior g(c | m), real-catalog density contours, cells where at least a quarter of the
real sources are Kron-masked marked (M1), and a comparison of two models whose difference map is drawn only
where both have Kron-used support (older models: n_eff) >= 20.

Panels of the atlas: a. prior median of c; b. prior width c84 / c16; c. g(c | m) (n_eff-weighted mean over
area, Kron-used weights) with its median and 16-84% range; d. median and 16-84% of c against m at fixed
areas; e. prior CDF of c at one magnitude for several areas; f. Kron-used support (older models: n_eff).
"""
from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import Any

import numpy as np

from abckron.model import EBModel, EBPrior

log = logging.getLogger(__name__)

N_EFF_MIN = 20.0                     # hatching and comparison threshold (Kron-used support; older models: n_eff)
KRON_MASKED_MARK = 0.25              # mark cells where at least this fraction of real sources is Kron-masked
AREAS_SHOW = (1.0, 1.5, 2.0, 2.5, 3.0, 3.5)
INK, INK2 = "#222222", "#777777"


def _plt() -> Any:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError as e:
        raise ImportError("abckron plot-prior needs matplotlib: pip install 'abckron[plots]'") from e
    return plt


def quantiles(prior: EBPrior, g: np.ndarray | None = None, qs: tuple[float, ...] = (0.16, 0.5, 0.84)
              ) -> list[np.ndarray]:
    """Quantiles of c of prior rows g (..., K) on the prior's c grid."""
    g = prior.g if g is None else g
    cdf = np.cumsum(g, axis=-1)
    cdf = cdf / cdf[..., -1:]
    return [prior.c_grid[np.argmax(cdf >= q, axis=-1)] for q in qs]


def marginal_mag(prior: EBPrior) -> np.ndarray:
    """g(c | m): mean of the cells of each magnitude row weighted by Kron-used n_eff (uniform if all zero)."""
    w = prior.support_kron_used if prior.support_kron_used is not None else \
        (prior.n_eff_kron_used if prior.n_eff_kron_used is not None else prior.n_eff)
    w = np.where(w.sum(1, keepdims=True) > 0, w, 1.0)
    return np.einsum("ma,mak->mk", w, prior.g) / w.sum(1)[:, None]


def _edges(c: np.ndarray) -> np.ndarray:
    if c.size == 1:
        return np.array([c[0] - 0.5, c[0] + 0.5])
    d = np.diff(c)
    return np.r_[c[0] - d[0] / 2, c[:-1] + d / 2, c[-1] + d[-1] / 2]


def _neff(prior: EBPrior) -> np.ndarray:
    """Kron-used support of the cells (v08); older model files: Kron-used n_eff (scale-free, see EBPrior)."""
    if prior.support_kron_used is not None:
        return prior.support_kron_used
    if prior.n_eff_kron_used is None:
        raise ValueError("the prior has no Kron-used support or n_eff")
    return prior.n_eff_kron_used


def _area_label(model: EBModel) -> str:
    if model.config.prior.area == "isodep":
        return f"log$_{{10}}$ A' = log A$_{{iso}}$ + {model.beta:.3f} log depth (pixels)"
    return "log$_{10}$ A$_{iso}$ (pixels)"


def real_points(model: EBModel, table: Any) -> dict[str, np.ndarray]:
    """m_u, lg A and the Kron-masked flag of a measured catalog under the model (selected rows if flagged)."""
    if "selected" in table.colnames:
        table = table[np.asarray(table["selected"], bool)]
    d, fl = model.inputs(table)
    return {"m": np.asarray(d.mag), "lga": np.asarray(d.lg_area), "kron_masked": np.asarray(fl.flag_kron_masked, bool)}


def _map(ax: Any, prior: EBPrior, z: np.ndarray, norm: Any, cmap: str, pts: dict | None, label: str,
         pix_arcsec: float) -> Any:
    me, ae = _edges(prior.mag_centers), _edges(prior.area_centers)
    im = ax.pcolormesh(me, ae, z.T, norm=norm, cmap=cmap, shading="flat", rasterized=True)
    low = (_neff(prior) < N_EFF_MIN).T.astype(float)
    if prior.mag_centers.size > 1 and prior.area_centers.size > 1:
        ax.contourf(prior.mag_centers, prior.area_centers, low, levels=[0.5, 1.5], colors="none", hatches=["////"])
        ax.contour(prior.mag_centers, prior.area_centers, low, levels=[0.5], colors=INK2, linewidths=0.6)
    if pts is not None:
        h, xe, ye = np.histogram2d(pts["m"], pts["lga"], bins=[np.arange(me[0], me[-1] + 1e-9, 0.25),
                                                               np.arange(ae[0], ae[-1] + 1e-9, 0.125)])
        xc, yc = (xe[1:] + xe[:-1]) / 2, (ye[1:] + ye[:-1]) / 2
        if h.max() > 3:
            ax.contour(xc, yc, h.T, levels=[3, 30, 150], colors=INK, linewidths=[0.5, 0.8, 1.1])
        im_, ia_ = (np.clip(np.searchsorted(e, x) - 1, 0, e.size - 2) for e, x in ((me, pts["m"]), (ae, pts["lga"])))
        n = np.zeros((me.size - 1, ae.size - 1))
        k = np.zeros_like(n)
        np.add.at(n, (im_, ia_), 1)
        np.add.at(k, (im_, ia_), pts["kron_masked"].astype(float))
        with np.errstate(invalid="ignore", divide="ignore"):
            mark = (n >= 5) & (k / n >= KRON_MASKED_MARK)
        if mark.any():
            i, j = np.nonzero(mark)
            ax.plot(prior.mag_centers[i], prior.area_centers[j], "x", color="#b2182b", ms=3, mew=0.8,
                    label=f"Kron-masked >= {KRON_MASKED_MARK:.0%}")
    ax.set_xlim(me[0], me[-1])
    ax.set_ylim(ae[0], ae[-1])
    ax.set_xlabel("m$_u$: point-source total magnitude (AB)")
    ax.set_ylabel(label, fontsize=7)
    sec = ax.secondary_yaxis("right", functions=(lambda la: np.sqrt(10**la / np.pi) * pix_arcsec,
                                                 lambda r: np.log10(np.pi * (np.maximum(r, 1e-3) / pix_arcsec) ** 2)))
    sec.set_ticks([0.05, 0.1, 0.2, 0.4, 0.8])
    sec.set_ylabel("r (arcsec)", fontsize=7)
    return im


def _log_ticks(ax: Any, axis: str, ticks: list[float]) -> None:
    lab = [f"{t:g}" for t in ticks]
    if axis == "y":
        ax.set_yscale("log")
        ax.set_yticks(ticks)
        ax.set_yticklabels(lab)
    else:
        ax.set_xscale("log")
        ax.set_xticks(ticks)
        ax.set_xticklabels(lab)
    ax.minorticks_off()


def atlas(model: EBModel, out: Path, real: Any = None, title: str = "", m_cdf: float = 27.0) -> Path:
    """Write the prior atlas of a model (six panels) to `out` (never overwritten)."""
    import matplotlib.colors as mcolors
    plt = _plt()
    out = Path(out)
    if out.exists():
        raise FileExistsError(f"{out} exists; refusing to overwrite")
    pr = model.prior
    pts = real_points(model, real) if real is not None else None
    lo, med, hi = quantiles(pr)
    ne = _neff(pr)
    lab = _area_label(model)
    pix = model.config.field.pixel_scale_arcsec
    title = title or f"{model.config.field.name}, {model.config.field.method_version}"
    fig, axes = plt.subplots(2, 3, figsize=(11.2, 6.6))

    im = _map(axes[0, 0], pr, np.clip(med, 1.0, 10.0), mcolors.LogNorm(1.0, 10.0), "Blues", pts, lab, pix)
    cb = fig.colorbar(im, ax=axes[0, 0], pad=0.28, ticks=[1, 1.5, 2, 3, 5, 10])
    cb.ax.set_yticklabels(["1", "1.5", "2", "3", "5", "10"])
    cb.set_label("prior median c", fontsize=7)
    axes[0, 0].set_title(f"a. prior median of c ({title})", fontsize=7, loc="left")
    if pts is not None and axes[0, 0].get_legend_handles_labels()[0]:
        axes[0, 0].legend(fontsize=5.5, loc="lower left", frameon=False)

    im = _map(axes[0, 1], pr, np.clip(hi / lo, 1.0, 20.0), mcolors.LogNorm(1.0, 20.0), "Purples", pts, lab, pix)
    cb = fig.colorbar(im, ax=axes[0, 1], pad=0.28, ticks=[1, 2, 5, 10, 20])
    cb.ax.set_yticklabels(["1", "2", "5", "10", "20"])
    cb.set_label("c$_{84}$ / c$_{16}$", fontsize=7)
    axes[0, 1].set_title(f"b. prior width (16-84%); hatched: Kron-used n$_{{eff}}$ < {N_EFF_MIN:.0f}", fontsize=7,
                         loc="left")

    ax = axes[0, 2]
    gm = marginal_mag(pr)
    dens = gm / np.gradient(np.log10(pr.c_grid))[None, :]
    me = _edges(pr.mag_centers)
    ce = np.r_[pr.c_grid[0] / np.sqrt(pr.c_grid[1] / pr.c_grid[0]), np.sqrt(pr.c_grid[1:] * pr.c_grid[:-1]),
               pr.c_grid[-1] * np.sqrt(pr.c_grid[-1] / pr.c_grid[-2])]
    im = ax.pcolormesh(me, ce, (dens / dens.max(axis=1, keepdims=True)).T, cmap="Greys", vmin=0, vmax=1,
                       shading="flat", rasterized=True)
    mlo, mmed, mhi = quantiles(pr, gm)
    ax.plot(pr.mag_centers, mmed, color="#08519c", lw=1.4, label="median")
    ax.plot(pr.mag_centers, mlo, color="#08519c", lw=0.8, ls="--", label="16 and 84%")
    ax.plot(pr.mag_centers, mhi, color="#08519c", lw=0.8, ls="--")
    _log_ticks(ax, "y", [0.5, 1, 2, 5, 10, 20])
    ax.set_ylim(0.5, 30)
    ax.set_xlim(me[0], me[-1])
    ax.set_xlabel("m$_u$: point-source total magnitude (AB)")
    ax.set_ylabel("c")
    ax.legend(fontsize=6, frameon=False, loc="upper left")
    fig.colorbar(im, ax=ax, pad=0.03).set_label("g(c | m) / max (per m)", fontsize=7)
    ax.set_title("c. magnitude-marginal prior g(c | m)", fontsize=7, loc="left")

    ax = axes[1, 0]
    cols = plt.get_cmap("Blues")(np.linspace(0.35, 1.0, len(AREAS_SHOW)))
    for la, col in zip(AREAS_SHOW, cols, strict=True):
        j = int(np.argmin(np.abs(pr.area_centers - la)))
        if abs(pr.area_centers[j] - la) > 0.13:
            continue
        ok = ne[:, j] >= N_EFF_MIN
        if not ok.any():
            continue
        x = pr.mag_centers
        ax.fill_between(x[ok], lo[ok, j], hi[ok, j], color=col, alpha=0.15, lw=0)
        ax.plot(x, med[:, j], color=col, lw=0.8, ls=":")
        ax.plot(np.where(ok, x, np.nan), med[:, j], color=col, lw=1.6,
                label=f"A = 10$^{{{la:.1f}}}$ px (r {np.sqrt(10**la / np.pi) * pix:.2f}\")")
    _log_ticks(ax, "y", [1, 1.5, 2, 3, 5, 10, 20])
    ax.set_ylim(0.8, 20)
    ax.set_xlim(me[0], me[-1])
    ax.set_xlabel("m$_u$: point-source total magnitude (AB)")
    ax.set_ylabel("c = total / point-source total")
    ax.set_title(f"d. median and 16-84% at fixed area (dotted: n$_{{eff}}$ < {N_EFF_MIN:.0f})", fontsize=7,
                 loc="left")
    ax.legend(fontsize=5.5, loc="upper left", frameon=False)

    ax = axes[1, 1]
    i = int(np.argmin(np.abs(pr.mag_centers - m_cdf)))
    for la, col in zip(AREAS_SHOW, cols, strict=True):
        j = int(np.argmin(np.abs(pr.area_centers - la)))
        if abs(pr.area_centers[j] - la) > 0.13 or ne[i, j] < N_EFF_MIN:
            continue
        cdf = np.cumsum(pr.g[i, j]) / pr.g[i, j].sum()
        ax.step(pr.c_grid, cdf, where="post", color=col, lw=1.4,
                label=f"10$^{{{la:.1f}}}$ px (n$_{{eff}}$ {ne[i, j]:.0f})")
    _log_ticks(ax, "x", [0.5, 1, 2, 5, 10, 20])
    ax.set_xlim(0.5, 20)
    ax.set_ylim(0, 1.02)
    ax.set_xlabel("c")
    ax.set_ylabel("prior cumulative fraction (c' < c)")
    ax.set_title(f"e. prior CDF of c at m$_u$ = {pr.mag_centers[i]:.1f}, by area (NPMLE: discrete)", fontsize=7,
                 loc="left")
    ax.legend(fontsize=6, frameon=False, loc="lower right")

    im = _map(axes[1, 2], pr, np.clip(ne, 0.5, None), mcolors.LogNorm(0.5, max(ne.max(), 10)), "Greens", pts, lab,
              pix)
    fig.colorbar(im, ax=axes[1, 2], pad=0.28).set_label("Kron-used n$_{eff}$", fontsize=7)
    axes[1, 2].set_title("f. Kron-used support per cell (rows at the cell center)", fontsize=7, loc="left")
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=200)
    plt.close(fig)
    log.info("wrote %s", out)
    return out


def common_cells(a: EBPrior, b: EBPrior) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Indices of the magnitude and area centers the two priors share (to 1e-6)."""
    def match(x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        ix, iy = np.nonzero(np.abs(x[:, None] - y[None, :]) < 1e-6)
        return ix, iy

    ma, mb = match(a.mag_centers, b.mag_centers)
    aa, ab = match(a.area_centers, b.area_centers)
    if ma.size == 0 or aa.size == 0:
        raise ValueError("the two priors share no grid cells")
    return ma, mb, aa, ab


def axis_mismatch(m1: EBModel, m2: EBModel) -> list[str]:
    """Differences of the prior area definitions of two models, which make a cell-by-cell comparison mix axes
    (two isodep models with their own betas are the intended comparison)."""
    a1, a2 = m1.config.prior.area, m2.config.prior.area
    return [f"area definitions differ ({a1} vs {a2})"] if a1 != a2 else []


def compare(m1: EBModel, m2: EBModel, out: Path, labels: tuple[str, str] = ("A", "B"), real1: Any = None,
            real2: Any = None) -> Path:
    """Median-c maps of two models and log10(median c: B / A) on their common cells where both have
    Kron-used n_eff >= N_EFF_MIN (REVIEW 4.5: compare on the depth-robust axis, mostly at S/N >~ 20)."""
    import matplotlib.colors as mcolors
    plt = _plt()
    out = Path(out)
    if out.exists():
        raise FileExistsError(f"{out} exists; refusing to overwrite")
    p1, p2 = m1.prior, m2.prior
    ma, mb, aa, ab = common_cells(p1, p2)
    _, med1, _ = quantiles(p1)
    _, med2, _ = quantiles(p2)
    mismatch = axis_mismatch(m1, m2)
    for msg in mismatch:
        log.warning("plot-prior --compare: %s; the ratio map mixes area definitions (compare both on area = 'isodep', "
                    "docs/recalibration.md)", msg)
    fig, axes = plt.subplots(1, 3, figsize=(11.5, 3.5))
    norm = mcolors.LogNorm(1.0, 10.0)
    xlim = (min(p1.mag_centers[0], p2.mag_centers[0]) - 0.25, max(p1.mag_centers[-1], p2.mag_centers[-1]) + 0.25)
    ylim = (min(p1.area_centers[0], p2.area_centers[0]) - 0.125, max(p1.area_centers[-1], p2.area_centers[-1]) + 0.125)
    for ax, m, med, lab, real in ((axes[0], m1, med1, labels[0], real1), (axes[1], m2, med2, labels[1], real2)):
        pts = real_points(m, real) if real is not None else None
        im = _map(ax, m.prior, np.clip(med, 1, 10), norm, "Blues", pts, _area_label(m),
                  m.config.field.pixel_scale_arcsec)
        ax.set_xlim(*xlim)                  # shared limits: the two maps read side by side
        ax.set_ylim(*ylim)
        ax.set_title(f"{lab}: prior median of c", fontsize=8, loc="left")
    fig.colorbar(im, ax=axes[1], pad=0.28, ticks=[1, 2, 5, 10]).set_label("prior median c", fontsize=7)
    sub1 = med1[np.ix_(ma, aa)]
    sub2 = med2[np.ix_(mb, ab)]
    both = (_neff(p1)[np.ix_(ma, aa)] >= N_EFF_MIN) & (_neff(p2)[np.ix_(mb, ab)] >= N_EFF_MIN)
    d = np.where(both, np.log10(sub2 / sub1), np.nan)
    mc, ac = p1.mag_centers[ma], p1.area_centers[aa]
    im = axes[2].pcolormesh(_edges(mc), _edges(ac), d.T, cmap="RdBu_r", vmin=-0.3, vmax=0.3, shading="flat",
                            rasterized=True)
    axes[2].set_xlabel("m$_u$: point-source total magnitude (AB)")
    same_axis = _area_label(m1) == _area_label(m2)
    axes[2].set_ylabel(_area_label(m1) if same_axis else "log$_{10}$ A: each model's own area axis (pixels)",
                       fontsize=7)
    axes[2].set_title(f"log$_{{10}}$(median c: {labels[1]} / {labels[0]}), both n$_{{eff}}$ >= {N_EFF_MIN:.0f}",
                      fontsize=8, loc="left")
    note = [f"WARNING: {m}" for m in mismatch]
    if m1.config.prior.area == m2.config.prior.area == "isodep":
        note.append(f"betas {m1.beta:.3f} ({labels[0]}), {m2.beta:.3f} ({labels[1]})")
    if note:
        axes[2].text(0.02, 0.02, "\n".join(note), transform=axes[2].transAxes, fontsize=6,
                     color="#b2182b" if mismatch else INK2, va="bottom")
    fig.colorbar(im, ax=axes[2], pad=0.03).set_label("dex", fontsize=7)
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=200)
    plt.close(fig)
    log.info("wrote %s (%d common cells, %d with n_eff >= %.0f in both)", out, d.size, int(both.sum()), N_EFF_MIN)
    return out


def add_plot_parser(sub: Any) -> None:
    """Register `abckron plot-prior` on the CLI's subparsers."""
    p = sub.add_parser("plot-prior", help="prior atlas of a model, or two models compared (needs matplotlib)")
    p.add_argument("--model", required=True, type=Path, help="ebmodel.json")
    p.add_argument("--real", type=Path, default=None, help="measured catalog of the model's field (density contours)")
    p.add_argument("--compare", type=Path, default=None, help="second ebmodel.json: comparison figure instead")
    p.add_argument("--compare-real", type=Path, default=None, help="measured catalog of the second model's field")
    p.add_argument("--labels", default="", help="two comma-separated labels for --compare (default: field names)")
    p.add_argument("--title", default="", help="atlas title (default: field and method)")
    p.add_argument("--m-cdf", type=float, default=27.0, help="magnitude of the CDF panel")
    p.add_argument("--out", required=True, type=Path, help="figure file (png or pdf; never overwritten)")
    p.set_defaults(func=_cmd_plot_prior)


def _cmd_plot_prior(args: argparse.Namespace) -> int:
    from abckron.io import read_table
    model = EBModel.load(args.model)
    real = read_table(args.real) if args.real else None
    if args.compare is None:
        atlas(model, args.out, real, args.title, args.m_cdf)
        return 0
    other = EBModel.load(args.compare)
    labels = tuple(args.labels.split(",")) if args.labels else (model.config.field.name, other.config.field.name)
    if len(labels) != 2:
        raise ValueError("--labels needs two comma-separated labels")
    real2 = read_table(args.compare_real) if args.compare_real else None
    compare(model, other, args.out, labels, real, real2)
    return 0
