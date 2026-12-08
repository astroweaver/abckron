"""Figures of the completeness page: what the injections measure and how a luminosity function is fitted with them.

1. completeness_grid.png   C(m_true, r_e) of the extended injections, with the 50% and 90% contours and two size
                            relations (the field's fitted sizes, and a z = 10 relation); point sources beside.
2. transfer_matrix.png     P(m_obs | m_true) of the detected injections, SExtractor Kron and ABC-Kron.
3. completeness_curves.png C(m_true) for fixed sizes, and for the z = 10 size prior per depth range.
4. forward_model.png       a Schechter LF, its detected part (C) and the forward-modeled observed counts (C and P).
5. closure.png             mock catalogs drawn from one injection set, fitted in observed magnitudes with the
                            transfer matrix of the other set; and the same fits with the completeness alone.

Usage (from examples/primer_uds, after `abckron run data/cutouts --out primer-uds`):
    python ../completeness/illustrate.py primer-uds --out ../completeness/images
"""
from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import minimize

from abckron.auto import point_source_depth
from abckron.completeness import InjectionSample, MagnitudeLF, SizePrior, completeness_table, depth_label
from abckron.config import load_config
from abckron.io import read_table
from abckron.model import EBModel

SNR_CUT = 5.0
Z10 = SizePrior(0.08, 0.25, 0.10, 0.25)                  # z = 10 relation of uv_lf_highz.py: r_e 0.3 kpc at M_UV = -20
LF = MagnitudeLF("schechter", 26.5, -2.0)                 # Schechter LF in apparent magnitude (z = 10: M* = -21)
TRUE_EDGES = np.round(np.arange(21.0, 31.21, 0.1), 2)     # fine true-magnitude grid of the transfer matrix
OBS_EDGES = np.round(np.arange(24.0, 30.01, 0.25), 2)     # observed bins of the fit
COL = {"sextractor_kron": "#d1495b", "abc_kron": "#1d2bd8"}
NAME = {"sextractor_kron": "SExtractor Kron", "abc_kron": "ABC-Kron"}


def load(run: Path) -> tuple:
    cfg = load_config(next(run.glob("*.toml")))
    st = json.loads(sorted((run / "runs" / "run-all").glob("v*/state.json"))[-1].read_text())["steps"]
    model = EBModel.load(st["calibrate"]["product"])
    measured = read_table(st["measure"]["product"])
    out = {}
    for k in ("inject_R_cal", "inject_R_val"):
        t = read_table(st[k]["product"])
        t.convert_bytestring_to_unicode()
        out[k] = InjectionSample.from_sets([t], cfg, model, measured)
        out[k + "_table"] = t
    return cfg, model, out


def fig_grid(s: InjectionSample, cfg, path: Path) -> None:
    re_edges = np.logspace(np.log10(0.01), np.log10(2.0), 21)
    m_edges = np.arange(24.0, 31.01, 0.25)
    c, n, c_pt = s.completeness_grid(m_edges, re_edges, SNR_CUT)
    c = np.where(n >= 20, c, np.nan)
    fig, (a, b) = plt.subplots(1, 2, figsize=(10.5, 4.2), gridspec_kw={"width_ratios": [4, 1.3]})
    im = a.pcolormesh(m_edges, re_edges, c.T, cmap="viridis", vmin=0, vmax=1, shading="flat")
    mid_m, mid_r = 0.5 * (m_edges[:-1] + m_edges[1:]), np.sqrt(re_edges[:-1] * re_edges[1:])
    a.contour(mid_m, mid_r, np.ma.masked_invalid(c.T), levels=[0.5, 0.9], colors="w", linewidths=1.2,
              linestyles=["-", ":"])                                    # masked: no contour along the empty cells
    a.plot([], [], color="w", lw=1.2, ls="-", label="50% completeness")
    a.plot([], [], color="w", lw=1.2, ls=":", label="90% completeness")
    mm = np.linspace(24, 31, 50)
    for prior, label, ls in ((SizePrior.field(cfg), "field sizes", "--"), (Z10, "z = 10 relation", "-")):
        slope = cfg.inject.R.re_mag_slope if prior.l_power is None else -0.4 * prior.l_power
        a.plot(mm, prior.re27_arcsec * 10 ** (slope * (mm - 27)), color="#ff9f1c", ls=ls, lw=1.6, label=label)
    a.set_yscale("log")
    a.set_xlabel("true total magnitude (AB)")
    a.set_ylabel("true half-light radius r_e (arcsec)")
    a.legend(fontsize=8, labelcolor="w", loc="upper right", frameon=True, facecolor="0.15", edgecolor="none",
             framealpha=0.85)
    fig.colorbar(im, ax=a, label=f"completeness (S/N >= {SNR_CUT:g})")
    b.plot(0.5 * (m_edges[:-1] + m_edges[1:]), c_pt, color="k")
    b.set_ylim(0, 1.05)
    b.set_xlabel("true magnitude")
    b.set_title("point sources", fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def fig_transfer(s: InjectionSample, path: Path) -> dict:
    t_edges = np.arange(24.0, 30.51, 0.1)
    o_edges = np.arange(23.0, 31.01, 0.1)
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.4), sharey=True)
    out = {}
    for a, est in zip(axes, ("sextractor_kron", "abc_kron"), strict=True):
        T, _ = s.transfer_matrix(Z10, t_edges, o_edges, est, SNR_CUT)
        P = T / np.clip(T.sum(1, keepdims=True), 1e-12, None)          # P(m_obs | m_true, detected)
        im = a.pcolormesh(t_edges, o_edges, np.log10(np.clip(np.nan_to_num(T).T, 1e-4, None)), cmap="magma",
                          vmin=-3.5, vmax=-0.3)                         # P(m_obs, detected | m_true): columns sum to C
        a.plot([24, 30.5], [24, 30.5], color="w", lw=0.8, ls=":", label="m_obs = m_true")
        a.legend(fontsize=8, frameon=False, labelcolor="w", loc="lower left")
        a.set_title(NAME[est], fontsize=10)
        a.set_xlabel("true total magnitude (AB)")
        out[est] = float(np.nansum(P[(t_edges[:-1] > 27.9) & (t_edges[:-1] < 28.1)][:, o_edges[:-1] < 27.25]))
    axes[0].set_ylabel("observed total magnitude (AB)")
    axes[0].invert_yaxis()
    fig.colorbar(im, ax=axes, label="log10 P(m_obs, detected | m_true), per 0.1 mag")
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)
    return out          # probability that a 28.0 mag source is measured brighter than 27.25 (0.75 mag boost)


def fig_curves(s: InjectionSample, table, cfg, model, path: Path) -> None:
    m_edges = np.arange(24.0, 31.01, 0.25)
    mid = 0.5 * (m_edges[:-1] + m_edges[1:])
    fig, (a, b) = plt.subplots(1, 2, figsize=(10.5, 3.8), sharey=True)
    _, _, c_pt = s.completeness_grid(m_edges, np.array([0.01, 2.0]), SNR_CUT)
    a.plot(mid, c_pt, color="k", lw=1.8, label="point source")
    for k, (lo, hi) in enumerate(((0.025, 0.04), (0.05, 0.08), (0.1, 0.16), (0.2, 0.32), (0.4, 0.63))):
        c, n, _ = s.completeness_grid(m_edges, np.array([lo, hi]), SNR_CUT)
        a.plot(mid, np.where(n[:, 0] >= 20, c[:, 0], np.nan), color=plt.cm.viridis(k / 4.5), lw=1.4,
               label=f"r_e {lo:g}-{hi:g}\"")
    a.set_xlabel("true total magnitude (AB)")
    a.set_ylabel(f"completeness (S/N >= {SNR_CUT:g})")
    a.legend(fontsize=7.5, frameon=False, loc="lower left")
    comp = completeness_table([table], cfg, model.noise, Z10, SNR_CUT)
    ranges = sorted({(float(r["depth_lo"]), float(r["depth_hi"])) for r in comp})
    lo_all, hi_all = min(r[0] for r in ranges), max(r[1] for r in ranges)
    for k, (lo, hi) in enumerate([(lo_all, hi_all)] + [r for r in ranges if r != (lo_all, hi_all)]):
        q = (comp["depth_lo"] == lo) & (comp["depth_hi"] == hi)
        b.plot(0.5 * (comp["mag_lo"][q] + comp["mag_hi"][q]), comp["completeness"][q], lw=2 if k == 0 else 1.2,
               color="k" if k == 0 else f"C{k}",
               label="all depths" if k == 0 else depth_label(lo, hi, point_source_depth(cfg, model.noise)))
    b.set_xlabel("true total magnitude (AB)")
    b.set_title("z = 10 size prior", fontsize=9)
    b.legend(fontsize=7.5, frameon=False, loc="lower left")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def model_counts(T: np.ndarray, lf: MagnitudeLF, n_total: float) -> np.ndarray:
    """Observed counts per bin: n_total sources of `lf` between the edges of TRUE_EDGES, mapped through T."""
    mid = 0.5 * (TRUE_EDGES[:-1] + TRUE_EDGES[1:])
    p = lf.phi(mid)
    return n_total * (p / p.sum()) @ T


def fig_forward(s: InjectionSample, path: Path) -> None:
    mid_t = 0.5 * (TRUE_EDGES[:-1] + TRUE_EDGES[1:])
    mid_o = 0.5 * (OBS_EDGES[:-1] + OBS_EDGES[1:])
    n_total = 2000.0
    p = LF.phi(mid_t)
    true_counts = n_total * p / p.sum() / 0.1 * 0.25                        # per 0.25 mag
    fig, a = plt.subplots(figsize=(6.0, 4.2))
    a.plot(mid_t, true_counts, color="0.3", lw=1.5, label="intrinsic LF")
    c_edges = np.round(np.arange(21.0, 31.21, 0.25), 2)                  # completeness on 0.25 mag bins (less noise)
    Tc, _ = s.transfer_matrix(Z10, c_edges, c_edges, "abc_kron", SNR_CUT)
    c25 = np.nan_to_num(Tc.sum(1))
    a.plot(mid_t, true_counts * np.interp(mid_t, 0.5 * (c_edges[:-1] + c_edges[1:]), c25), color="0.3", lw=1.2,
           ls="--", label="x completeness (no scatter)")
    for est in ("sextractor_kron", "abc_kron"):
        T, _ = s.transfer_matrix(Z10, TRUE_EDGES, OBS_EDGES, est, SNR_CUT)
        a.step(mid_o, model_counts(np.nan_to_num(T), LF, n_total), where="mid", color=COL[est], lw=1.6,
               label=f"observed, {NAME[est]} (C and P)")
    a.set_yscale("log")
    a.set_xlim(24, 30)
    a.set_ylim(0.3, 3 * true_counts[(mid_t > 24) & (mid_t < 30)].max())
    a.set_xlabel("magnitude (AB): true for the LF, observed for the forward model")
    a.set_ylabel("sources per 0.25 mag")
    a.legend(fontsize=7.5, frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def fit(counts: np.ndarray, T: np.ndarray, start: tuple[float, float]) -> tuple[float, float]:
    """Poisson (Cash) fit of m* and alpha in observed bins; the normalization is solved analytically."""
    def cash(theta: np.ndarray) -> float:
        mu = model_counts(T, MagnitudeLF("schechter", theta[0], theta[1]), 1.0)
        mu = np.clip(mu * counts.sum() / max(mu.sum(), 1e-300), 1e-12, None)
        return float(2 * np.sum(mu - counts * np.log(mu)))
    r = minimize(cash, np.array(start), method="Nelder-Mead", options={"xatol": 1e-3, "fatol": 1e-4})
    return float(r.x[0]), float(r.x[1])


def fig_closure(mock_src: InjectionSample, fit_src: InjectionSample, path: Path, n_mock: int = 200,
                n_obs: float = 400.0, seed: int = 3) -> dict:
    """Mock catalogs from `mock_src` (weights: size prior and LF), each with about n_obs detected sources; fitted
    with the transfer matrix of `fit_src`, and with a diagonal matrix holding only the completeness."""
    rng = np.random.default_rng(seed)
    from abckron.completeness import prior_weights
    tab = mock_src.table
    w = prior_weights(tab, mock_src.cfg, Z10, LF)
    m_obs = np.asarray(tab["m_obs_abc_kron"], float)
    det = (np.asarray(tab["snr"], float) >= SNR_CUT) & np.isfinite(m_obs)
    in_range = (np.asarray(tab["mag_total"], float) >= TRUE_EDGES[0]) & (np.asarray(tab["mag_total"], float) < TRUE_EDGES[-1])
    p = np.where(in_range, w, 0.0) / np.where(in_range, w, 0.0).sum()
    lam = n_obs / np.sum(p[det & (m_obs >= OBS_EDGES[0]) & (m_obs < OBS_EDGES[-1])])
    T, _ = fit_src.transfer_matrix(Z10, TRUE_EDGES, OBS_EDGES, "abc_kron", SNR_CUT)
    C = np.nan_to_num(T.sum(1))
    mid_t = 0.5 * (TRUE_EDGES[:-1] + TRUE_EDGES[1:])
    T_naive = np.array([np.histogram([m], bins=OBS_EDGES)[0] * c for m, c in zip(mid_t, C, strict=True)], float)
    res = {"forward": [], "completeness_only": []}
    for _ in range(n_mock):
        k = rng.choice(p.size, size=rng.poisson(lam), p=p)
        counts, _ = np.histogram(m_obs[k][det[k]], bins=OBS_EDGES)
        res["forward"].append(fit(counts, np.nan_to_num(T), (LF.m_star, LF.alpha)))
        res["completeness_only"].append(fit(counts, T_naive, (LF.m_star, LF.alpha)))
    fig, a = plt.subplots(figsize=(5.6, 4.6))
    summary = {}
    for key, col, label in (("forward", "#1d2bd8", "forward model (C and P)"),
                            ("completeness_only", "#d1495b", "completeness only")):
        v = np.array(res[key])
        a.scatter(v[:, 0], v[:, 1], s=7, color=col, alpha=0.5, lw=0, label=label)
        summary[key] = {"m_star_median": float(np.median(v[:, 0])), "m_star_sd": float(np.std(v[:, 0])),
                        "alpha_median": float(np.median(v[:, 1])), "alpha_sd": float(np.std(v[:, 1]))}
    a.axvline(LF.m_star, color="k", lw=0.8, label=f"input m* = {LF.m_star:g}, alpha = {LF.alpha:g}")
    a.axhline(LF.alpha, color="k", lw=0.8)
    a.set_xlabel("fitted m* (AB)")
    a.set_ylabel("fitted alpha")
    a.set_title(f"{n_mock} mock catalogs of ~{n_obs:.0f} sources", fontsize=9)
    a.legend(fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run_dir", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    args.out.mkdir(parents=True, exist_ok=True)
    cfg, model, s = load(args.run_dir)
    val = s["inject_R_val"]
    fig_grid(val, cfg, args.out / "completeness_grid.png")
    boost = fig_transfer(val, args.out / "transfer_matrix.png")
    fig_curves(val, s["inject_R_val_table"], cfg, model, args.out / "completeness_curves.png")
    fig_forward(val, args.out / "forward_model.png")
    closure = fig_closure(val, s["inject_R_cal"], args.out / "closure.png")
    summary = {"p_boost_075mag_at_28": boost, "closure": closure, "truth": {"m_star": LF.m_star, "alpha": LF.alpha}}
    (args.out / "illustrate.json").write_text(json.dumps(summary, indent=1))
    logging.info("figures in %s: %s", args.out, json.dumps(summary))


if __name__ == "__main__":
    main()
