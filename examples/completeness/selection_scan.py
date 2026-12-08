"""Scan of photometric-redshift selections on the cached simulations of uv_lf_selection.py.

Every selection takes z_ml in the redshift bin and adds quality cuts on the p(z): P(z < z_lo) < t_low (the
low-redshift tail) and P(z in bin) >= t_bin. The same cuts are applied to the real galaxies and to the injections.
For each selection and redshift bin the scan gives:

  N            real galaxies selected;
  contaminants from the migration solution: true z below z_lo - 0.5 or above z_hi + 0.5 (galaxies within 0.5 of
               the bin belong to the sample), for each simulation given (e.g. the injected noise matched to the
               real S/N tails, and the catalog errors);
  model/real   the migration model's class counts over the observed ones (1 when the simulation can reproduce the
               data);
  C            photo-z completeness of set A at true LW magnitude 26-27 and 27.5-28.5 AB: the fraction of the
               detected injections in the DJA catalog with true z in the bin that the selection keeps;
  error        fractional error of the contaminant-corrected count, sqrt(N) / (N - N_cont) (Poisson) and
               |N_cont(2) - N_cont(1)| / (N - N_cont) (noise model), added in quadrature;
  Bouwens+21   the number of selected galaxies with true z in the window z_lo - 0.5 to z_hi + 0.5 if the Bouwens+21
               LF is true (its parameters interpolated to each injection's z): V_window sum over true M_UV of
               phi(M_UV, z) dM x the volume-weighted completeness of set A (size prior, DJA catalog fraction,
               selection), to compare with N - N_cont. True M_UV: the rest-UV magnitude of the injected SED.

Run after uv_lf_selection.py (each run writes simulation.npz; the first is the reference):
    python selection_scan.py ../primer_uds/primer-uds --sims RUN_TAILS RUN_CATALOG --out selection_scan
"""
from __future__ import annotations

import argparse
import itertools
import json
import logging
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import astropy.units as u
import matplotlib.pyplot as plt
import numpy as np
from astropy.io import fits
from astropy.table import Table
from uv_lf_photoz import (
    ANCHOR,
    COSMO,
    HERE,
    REDSHIFT,
    SNR_CUT,
    detections,
    dm_k,
    literature_phi,
    match_fraction,
    sample_weights,
    schechter_mag,
)
from uv_lf_selection import (
    CATALOG_EDGES,
    CLASS_EDGES,
    M_LW_EDGES,
    M_TRUE_EDGES,
    WINDOW_MARGIN,
    bouwens21_at,
    half_class_rates,
    size_prior,
    solve_migration,
    window_split,
)

from abckron.completeness import catalog_snr, prior_weights
from abckron.config import load_config
from abckron.io import read_table
from abckron.model import EBModel

log = logging.getLogger("selection_scan")
T_LOW = (1.0, 0.5, 0.32, 0.16, 0.10, 0.05)      # P(z < z_lo) < t_low; 1.0: no cut
T_BIN = (0.0, 0.3, 0.5, 0.7)                     # P(z in bin) >= t_bin; 0.0: no cut
M_UV_LIMIT = -19.0                               # true numbers are compared for M_UV brighter than this


def weights(p_class: np.ndarray, z_ml: np.ndarray, t_low: float, t_bin: float) -> np.ndarray:
    """Weight (0 or 1) of each source in each redshift class for one selection."""
    lo, hi = np.asarray(CLASS_EDGES[:-1]), np.asarray(CLASS_EDGES[1:])
    in_class = (z_ml[:, None] >= lo[None, :]) & (z_ml[:, None] < hi[None, :])
    p_below = np.cumsum(p_class, 1) - p_class
    return (in_class & (p_below < t_low) & (p_class >= t_bin)).astype(float)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run_dir", type=Path)
    ap.add_argument("--sims", type=Path, nargs="+", required=True,
                    help="uv_lf_selection.py outputs; with two (noise models) the error includes their difference")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--n-max", type=int, default=60000)
    ap.add_argument("--seed", type=int, default=6)
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    args.out.mkdir(parents=True, exist_ok=True)

    run = args.run_dir
    cfg = load_config(next(run.glob("*.toml")))
    st = json.loads(max((run / "runs" / "run-all").glob("v*/state.json")).read_text())["steps"]
    model = EBModel.load(st["calibrate"]["product"])
    det = detections(st, cfg, model)
    m_real = np.asarray(det["m_lw"], float)
    matched = np.asarray(det["matched"], bool)
    f_cat = match_fraction(m_real, matched, CATALOG_EDGES)
    edges = np.asarray(CLASS_EDGES)
    nc = len(edges) - 1
    pc_real = np.stack([sample_weights(det, lo, hi, "pz") for lo, hi in itertools.pairwise(edges)], 1)
    z_real = np.asarray(det["z_phot"], float)
    k_real = np.digitize(m_real, M_LW_EDGES) - 1

    # the injections of uv_lf_selection.py: the same random subset (first draw of the same seed)
    rng = np.random.default_rng(args.seed)
    inj = read_table(st["inject_R_val"]["product"])
    inj.convert_bytestring_to_unicode()
    if len(inj) > args.n_max:
        inj = inj[np.sort(rng.choice(len(inj), args.n_max, replace=False))]
    detected = catalog_snr(inj, cfg, model.noise) >= SNR_CUT
    m_inj = 23.9 - 2.5 * np.log10(np.asarray(inj["true_total_njy"], float) / 1e3)
    f_inj = np.where(detected, np.interp(m_inj, 0.5 * (CATALOG_EDGES[1:] + CATALOG_EDGES[:-1]), f_cat), 0.0)
    sims = []
    for path in args.sims:
        s = dict(np.load(path / "simulation.npz"))
        assert np.array_equal(s["d"], np.flatnonzero(detected)), f"{path}: injections differ from this subset"
        sims.append(s)
    d = sims[0]["d"]
    area = fits.getdata(cfg.image_path("valid")).sum() * cfg.field.pixel_scale_arcsec ** 2 / 3600.0
    mt = 0.5 * (M_TRUE_EDGES[1:] + M_TRUE_EDGES[:-1])
    z_real_all = np.asarray(det["z_phot"], float)
    prior_w, color, v_bin, phi_ref, true_b21, m_lim = {}, {}, {}, {}, {}, {}
    for zbin, zc in REDSHIFT.items():
        z_mid = 0.5 * (zc["z_lo"] + zc["z_hi"])
        wp = prior_weights(inj, cfg, size_prior(z_mid))
        prior_w[zbin] = np.where(np.isfinite(wp), wp, 0.0)
        col = m_real - np.asarray(det[f"m_uv_{zc['uv_band']}"], float)
        ok = matched & (z_real_all >= zc["z_lo"]) & (z_real_all < zc["z_hi"]) & (m_real < 28.0) & np.isfinite(col)
        color[zbin] = float(np.median(col[ok]))
        v_bin[zbin] = float((COSMO.comoving_volume(zc["z_hi"] + WINDOW_MARGIN)
                             - COSMO.comoving_volume(zc["z_lo"] - WINDOW_MARGIN)).to_value(u.Mpc ** 3)
                            * area / (4 * np.pi * (180 * 60 / np.pi) ** 2))
        lit = Table.read(HERE / "literature" / f"uvlf_z{zbin}_fits.ecsv")
        phi_ref[zbin] = literature_phi(lit[lit["reference"] == ANCHOR][0], mt) * np.diff(M_TRUE_EDGES)
        # true number of galaxies in the bin brighter than M_UV_LIMIT under Bouwens+21, and the LW magnitude limit
        v_only = float((COSMO.comoving_volume(zc["z_hi"]) - COSMO.comoving_volume(zc["z_lo"])).to_value(u.Mpc ** 3)
                       * area / (4 * np.pi * (180 * 60 / np.pi) ** 2))
        # the LW bin edge nearest to M_UV_LIMIT, and the true M_UV it corresponds to
        m_edge = M_LW_EDGES[np.argmin(np.abs(M_LW_EDGES - (M_UV_LIMIT + dm_k(z_mid) + color[zbin])))]
        m_lim[zbin] = float(m_edge)
        true_b21[zbin] = float(v_only * np.sum(phi_ref[zbin][mt < m_edge - color[zbin] - dm_k(z_mid)]))
    m_d = m_inj[d]
    k_inj = np.digitize(np.r_[m_d, m_d], M_LW_EDGES) - 1

    rows = []
    for (zbin, zc), t_low, t_bin in itertools.product(REDSHIFT.items(), T_LOW, T_BIN):
        jb = int(np.digitize(0.5 * (zc["z_lo"] + zc["z_hi"]), edges) - 1)
        w_real = weights(pc_real, z_real, t_low, t_bin)
        n_sel = float(np.sum(w_real[matched, jb]))
        cont, model_real, expected, true_ours = [], [], [], []
        for s in sims:
            zml, pc, z_a, z_b = s["zml"], s["pc"], s["z_a"], s["z_b"]
            w_inj = weights(pc, zml, t_low, t_bin)
            true_class = np.r_[np.digitize(z_a[d], edges) - 1, np.where(z_b[d] < edges[1], 0, -1)]
            mig = solve_migration(w_inj, true_class, k_inj, w_real[matched], k_real[matched], len(M_LW_EDGES) - 1, nc)
            contrib = mig["T"][:, jb, :] * mig["n_true"]
            split = window_split(mig["T"][:, jb, :], mig["n_true"],
                                 half_class_rates(w_inj[:d.size, jb], z_a[d], k_inj[:d.size], len(M_LW_EDGES) - 1),
                                 zc["z_lo"], zc["z_hi"], COSMO)
            cont.append(float(split["below"].sum() + split["above"].sum()))
            model_real.append(float(contrib.sum() / max(mig["n_obs"][:, jb].sum(), 1e-300)))
            # Bouwens+21 through the same selection: completeness of set A per true M_UV, true z in the bin
            sel_a = np.zeros(len(inj))
            sel_a[d] = w_inj[:d.size, jb]
            in_z = (z_a >= zc["z_lo"] - WINDOW_MARGIN) & (z_a < zc["z_hi"] + WINDOW_MARGIN)
            dvdz = COSMO.differential_comoving_volume(z_a).value
            M_true = s["M_a"]                     # the rest-UV magnitude of the injected SED
            phi_b = np.nan_to_num(schechter_mag(M_true, *bouwens21_at(z_a).T))   # Bouwens+21 at each injection's z
            num, _ = np.histogram(M_true[in_z], bins=M_TRUE_EDGES,
                                  weights=(prior_w[zbin] * dvdz * f_inj * sel_a * phi_b)[in_z])
            den, _ = np.histogram(M_true[in_z], bins=M_TRUE_EDGES, weights=(prior_w[zbin] * dvdz)[in_z])
            expected.append(float(v_bin[zbin] * np.sum(np.diff(M_TRUE_EDGES)
                                                       * np.where(den > 0, num / np.maximum(den, 1e-300), 0))))
            # true number in the bin brighter than the LW limit: Bouwens+21 through the same selection into observed LW
            # magnitude gives the Bouwens+21-weighted completeness C_eff; then N_true = (selected - contaminants) / C_eff
            m_obs = np.nan_to_num(m_inj + s["dm_obs"], nan=99.0)
            num2, _, _ = np.histogram2d(m_obs[in_z], M_true[in_z], bins=(M_LW_EDGES, M_TRUE_EDGES),
                                        weights=(prior_w[zbin] * dvdz * f_inj * sel_a * phi_b)[in_z])
            T_m = num2 / np.where(den > 0, den, np.inf)[None, :]
            use = M_LW_EDGES[1:] <= m_lim[zbin] + 1e-9
            b21_sel = float(v_bin[zbin] * np.sum((T_m @ np.diff(M_TRUE_EDGES))[use]))
            clean_m = mig["n_obs"][:, jb] - split["below"] - split["above"]
            c_eff = b21_sel / true_b21[zbin]
            true_ours.append([float(np.sum(clean_m[use])), b21_sel, float(np.sum(clean_m[use]) / c_eff)])
        # completeness of set A (first simulation): true z in the bin, per true LW magnitude
        s = sims[0]
        w_a = np.zeros(len(inj))
        w_a[d] = weights(s["pc"][:d.size], s["zml"][:d.size], t_low, t_bin)[:, jb]
        in_z = (s["z_a"] >= zc["z_lo"]) & (s["z_a"] < zc["z_hi"])
        comp = {}
        for name, (lo, hi) in (("bright", (26.0, 27.0)), ("faint", (27.5, 28.5))):
            sel = in_z & (m_inj >= lo) & (m_inj < hi)
            comp[name] = float(np.sum(f_inj[sel] * w_a[sel]) / max(np.sum(f_inj[sel]), 1e-300))
        clean = n_sel - cont[0]
        stat = np.sqrt(n_sel) / clean if clean > 0 else np.inf
        syst = (abs(cont[1] - cont[0]) / clean if clean > 0 else np.inf) if len(cont) > 1 else 0.0
        rows.append({"z": zbin, "t_low": t_low, "t_bin": t_bin, "n": n_sel, "contaminants": cont,
                     "expected_bouwens21": expected, "true_ours": true_ours, "true_bouwens21": true_b21[zbin],
                     "m_lw_limit": m_lim[zbin],
                     "model_over_real": model_real, "completeness": comp, "err_stat": float(stat),
                     "err_noise_model": float(syst), "err_total": float(np.hypot(stat, syst))})
    (args.out / "selection_scan.json").write_text(json.dumps(rows, indent=1))

    for zbin in REDSHIFT:
        sub = sorted((r for r in rows if r["z"] == zbin), key=lambda r: r["err_total"])
        log.info("z ~ %d: selection (P(z<z_lo) <, P(bin) >=) | N | contaminants | N - contaminants | Bouwens+21 "
                 "expected | model/real | C bright, faint | error stat, noise model, total (per simulation)", zbin)
        for r in sub:
            log.info("   %.2f, %.1f | %5.1f | %s | %s | %s | %s | %.2f %.2f | %.2f %.2f %.2f", r["t_low"], r["t_bin"], r["n"],
                     " ".join(f"{c:5.1f}" for c in r["contaminants"]),
                     " ".join(f"{r['n'] - c:5.1f}" for c in r["contaminants"]),
                     " ".join(f"{e:5.1f}" for e in r["expected_bouwens21"]),
                     " ".join(f"{m:.2f}" for m in r["model_over_real"]), r["completeness"]["bright"],
                     r["completeness"]["faint"], r["err_stat"], r["err_noise_model"], r["err_total"])
    plot(rows, args.out / "selection_scan.png")


def plot(rows: list[dict], path: Path) -> None:
    """Per redshift bin: contaminant fraction (first simulation solid, second dashed), faint completeness and total
    error against the P(z < z_lo) threshold, one line per P(z in bin) threshold."""
    zs = sorted({r["z"] for r in rows})
    fig, axes = plt.subplots(3, len(zs), figsize=(4.6 * len(zs), 9.5), squeeze=False)
    colors = dict(zip(T_BIN, ("k", "#1d2bd8", "#2a9d8f", "#d1495b"), strict=True))
    for c, z in enumerate(zs):
        for t_bin in T_BIN:
            sub = sorted((r for r in rows if r["z"] == z and r["t_bin"] == t_bin), key=lambda r: r["t_low"])
            x = [r["t_low"] for r in sub]
            lab = f"P(z in bin) >= {t_bin:g}" if t_bin > 0 else "no P(z in bin) cut"
            f1 = [r["contaminants"][0] / max(r["n"], 1e-9) for r in sub]
            axes[0, c].plot(x, f1, "o-", c=colors[t_bin], label=lab)
            if len(sub[0]["contaminants"]) > 1:
                f2 = [r["contaminants"][1] / max(r["n"], 1e-9) for r in sub]
                axes[0, c].plot(x, f2, "o--", c=colors[t_bin], mfc="none")
            axes[1, c].plot(x, [r["completeness"]["faint"] for r in sub], "o-", c=colors[t_bin], label=lab)
            axes[2, c].plot(x, [min(r["err_total"], 2.0) for r in sub], "o-", c=colors[t_bin], label=lab)
        for a in axes[:, c]:
            a.set_xscale("log")
            a.set_xlabel("P(z < z_lo) threshold (1: no cut)")
        axes[0, c].set_title(f"z ~ {z}: contaminant fraction (solid: first, dashed: second simulation)", fontsize=8)
        axes[0, c].set_ylim(0, 1.2)
        axes[1, c].set_ylim(0, 1)
        axes[2, c].set_ylim(0, 1.0)
        if c == 0:
            axes[0, c].set_ylabel("contaminant fraction")
            axes[1, c].set_ylabel("completeness, m_LW 27.5-28.5")
            axes[2, c].set_ylabel("error of corrected count")
        axes[0, c].legend(fontsize=7, loc="upper left")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
    log.info("wrote %s", path)


if __name__ == "__main__":
    main()
