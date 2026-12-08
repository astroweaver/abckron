"""UV LF of a Lyman-break (dropout) sample of the PRIMER-UDS section, with the selection function, the contamination
and the magnitude transfer forward-modeled on the injections of uv_lf_selection.py (its cached photometry).

Sample: the F090W dropouts (z ~ 7-9) of Endsley et al. 2024 (JADES, arXiv:2306.05295, Sec. 2.3), in DJA's 0.5"
aperture fluxes (the injections: the same columns, simulated), an F090W flux below 1 sigma replaced by its 1-sigma
limit:
    F090W - F115W > 1.5, F115W - F200W < 1.2, F090W - F115W > (F115W - F200W) + 1.5;
    S/N(F435W) < 2 and chi2_opt < 5 over F435W, F606W and F814W (theirs: F775W), both waived if F090W - F115W > 2.5;
    S/N > 5 in at least one and > 3 in at least three NIRCam bands redward of F090W.
Their z ~ 6 sample (F775W dropouts) needs F775W, which PRIMER-UDS lacks: with F814W in its place it selects mostly
z ~ 1 galaxies with a Balmer break between F814W and F090W, and few z ~ 6 galaxies at this depth.

A band without data passes a non-detection cut and fails a color cut. chi2_opt = sum sign(f) (f / sigma)^2. Their
requirements on the LW S/N for their science (f(FUV) / e(X) > 3) are not applied.

  M_UV          observed: the ABC-Kron LW total times the galaxy's UV / LW-stack flux ratio in the 0.5" apertures
                (F150W), at the sample's mean redshift; the injections the same, from
                their measured total and simulated fluxes. True (injections): the rest-UV magnitude of the injected SED.
  Selection     P(detected with S/N >= 5, in the DJA catalog, selected | z, M_UV) from set A (true z 4.5-9.5).
  Model         expected counts per observed M_UV bin = V(4.5-9.5) x T x phi, with T the transfer matrix (selection
                and scatter; size prior and volume weights); phi does not evolve across the window, and the LF refers
                to the selection-weighted mean redshift.
  Contaminants  galaxies at true z < 4.5: the fraction of the set-B injections at z < 4.5 (real DJA SEDs) selected
                per observed LW magnitude, times the real detections with DJA z_phot < 4.5 at that magnitude.
  Fit           Schechter, Poisson likelihood of the contaminant-corrected counts brighter than the 50% detection
                limit, plus the two brightest Bouwens+21 bins; M* fixed to Bouwens+21 at the mean redshift.
  Expected      Bouwens+21 through the same selection, its parameters interpolated linearly in z between its z ~ 6, 7
                and 8 fits (extrapolated beyond) at each injection's redshift.

Run (from examples/primer_uds; needs the output directory of uv_lf_selection.py):
    python ../completeness/uv_lf_lyman_break.py primer-uds --sims uv_lf_selection --out uv_lf_lyman_break
"""
from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import astropy.units as u
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from astropy.io import fits
from astropy.table import Table
from uv_lf_photoz import (
    ANCHOR,
    ANCHOR_N,
    COSMO,
    HERE,
    LIT_STYLE,
    LW,
    SNR_CUT,
    detections,
    dm_k,
    literature_phi,
    match_fraction,
    poisson_interval,
    schechter_mag,
)
from uv_lf_selection import (
    CATALOG_EDGES,
    M_EDGES,
    M_LW_EDGES,
    M_TRUE_EDGES,
    Z_TRUE,
    binned_schechter,
    bouwens21_at,
    fit_schechter,
    ratio,
    size_prior,
)

from abckron import selection as sel
from abckron.completeness import catalog_snr, prior_weights
from abckron.config import load_config
from abckron.io import read_table
from abckron.model import EBModel

log = logging.getLogger("uv_lf_lyman_break")
SAMPLES = {8: {"uv_band": "f150w", "label": "F090W dropouts (Endsley+24)"}}
NIRCAM = ("f090w", "f115w", "f150w", "f200w", "f277w", "f356w", "f410m", "f444w")
DARK = {8: ("f435w", "f606w", "f814w")}   # bands blueward of the break, for the null test
S_Z = np.round(np.arange(4.5, 9.51, 0.1), 2)


def lyman_break(F: dict[str, np.ndarray], E: dict[str, np.ndarray]) -> dict[int, np.ndarray]:
    """Boolean selection of each sample, from fluxes and errors per band."""
    sn = {b: F[b] / E[b] for b in F}
    nondet = lambda b, t=2.0: ~(sn[b] >= t)                      # NaN (not observed) passes
    n_above = lambda bands, t: np.sum([sn[b] > t for b in bands], 0)
    acs = np.stack([F[b] for b in ("f435w", "f606w", "f814w")], 1), np.stack([E[b] for b in ("f435w", "f606w", "f814w")], 1)
    chi2 = sel.chi2_opt(*acs)

    b8, c8 = sel.break_color(F["f090w"], E["f090w"], F["f115w"]), sel.color(F["f115w"], F["f200w"])
    red8 = NIRCAM[1:]
    z8 = ((b8 > 1.5) & (c8 < 1.2) & (b8 > c8 + 1.5) & ((nondet("f435w") & (chi2 < 5)) | (b8 > 2.5))
          & (n_above(red8, 5) >= 1) & (n_above(red8, 3) >= 3))

    return {8: z8}


def m_uv(m_total: np.ndarray, F: dict[str, np.ndarray], E: dict[str, np.ndarray], band: str) -> np.ndarray:
    """UV magnitude: the LW total times the UV / LW-stack flux ratio (inverse-variance mean of F277W, F356W, F444W)."""
    w = [np.where(E[b] > 0, 1 / E[b] ** 2, 0.0) for b in LW]
    stack = np.sum([wi * F[b] for wi, b in zip(w, LW, strict=True)], 0) / np.sum(w, 0)
    with np.errstate(divide="ignore", invalid="ignore"):
        return m_total - 2.5 * np.log10(np.where((F[band] > 0) & (stack > 0), F[band] / stack, np.nan))


def catalog_fluxes(path: Path, rows: np.ndarray) -> tuple[dict, dict]:
    """DJA 0.5" aperture fluxes and errors of the given rows (NaN where unmatched or not observed)."""
    dja = Table.read(path)
    F, E = {}, {}
    for b in ("f435w", "f606w", "f814w") + NIRCAM:
        f = np.asarray(np.ma.filled(dja[f"{b}_flux_aper_1"], np.nan), float)[np.maximum(rows, 0)]
        e = np.asarray(np.ma.filled(dja[f"{b}_fluxerr_aper_1"], np.nan), float)[np.maximum(rows, 0)]
        ok = (rows >= 0) & np.isfinite(f) & (e > 0)
        F[b], E[b] = np.where(ok, f, np.nan), np.where(ok, e, np.nan)
    return F, E


def simulated_fluxes(path: Path) -> tuple[dict, dict]:
    """The simulated catalog fluxes of uv_lf_selection.py (rows: detected set A, then detected set B)."""
    t = Table.read(path)
    F, E = {}, {}
    for b in ("f435w", "f606w", "f814w") + NIRCAM:
        f, e = np.asarray(t[f"{b}_tot_1"], float), np.asarray(t[f"{b}_etot_1"], float)
        ok = (f > -90) & (e > 0)
        F[b], E[b] = np.where(ok, f, np.nan), np.where(ok, e, np.nan)
    return F, E


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run_dir", type=Path)
    ap.add_argument("--sims", type=Path, required=True, help="output directory of uv_lf_selection.py")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--replot", action="store_true", help="only redraw the figure from <out>/uv_lf_lyman_break.json")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    args.out.mkdir(parents=True, exist_ok=True)
    if args.replot:
        saved = json.loads((args.out / "uv_lf_lyman_break.json").read_text())
        plot(saved["samples"], saved["area_arcmin2"], args.out / "uvlf_lyman_break.png")
        return

    run = args.run_dir
    cfg = load_config(next(run.glob("*.toml")))
    st = json.loads(max((run / "runs" / "run-all").glob("v*/state.json")).read_text())["steps"]
    model = EBModel.load(st["calibrate"]["product"])
    area = fits.getdata(cfg.image_path("valid")).sum() * cfg.field.pixel_scale_arcsec ** 2 / 3600.0
    sky = area / (4 * np.pi * (180 * 60 / np.pi) ** 2)

    # the injections of uv_lf_selection.py: the same random subset, detections and cached simulation
    sim = dict(np.load(args.sims / "simulation.npz"))
    key = json.loads(str(sim["key"]))
    inj = read_table(st["inject_R_val"]["product"])
    inj.convert_bytestring_to_unicode()
    rng = np.random.default_rng(key["seed"])
    if len(inj) > key["n_max"]:
        inj = inj[np.sort(rng.choice(len(inj), key["n_max"], replace=False))]
    detected = catalog_snr(inj, cfg, model.noise) >= SNR_CUT
    d, z_a, z_b, M_a, dm_obs = (sim[k] for k in ("d", "z_a", "z_b", "M_a", "dm_obs"))
    if not np.array_equal(np.flatnonzero(detected), d):
        raise RuntimeError("the injections differ from those of the cached simulation")
    m_inj = 23.9 - 2.5 * np.log10(np.asarray(inj["true_total_njy"], float) / 1e3)
    nd = d.size
    F_sim, E_sim = simulated_fluxes(args.sims / "injections_photometry.fits")
    sel_sim = lyman_break(F_sim, E_sim)
    m_obs_lw = np.r_[m_inj[d] + dm_obs[d], m_inj[d] + dm_obs[d]]        # measured ABC-Kron LW total, sets A and B

    # the real detections, their DJA photometry and the catalog fraction f(m_LW)
    det = detections(st, cfg, model)
    matched = np.asarray(det["matched"], bool)
    m_real = np.asarray(det["m_lw"], float)
    F_real, E_real = catalog_fluxes(HERE / "catalog" / "dja_primer_uds_section_z.fits", np.asarray(det["dja_row"], int))
    sel_real = {k: v & matched for k, v in lyman_break(F_real, E_real).items()}
    f_cat = match_fraction(m_real, matched, CATALOG_EDGES)
    f_inj = np.interp(m_inj, 0.5 * (CATALOG_EDGES[1:] + CATALOG_EDGES[:-1]), f_cat)

    # contaminants: set-B injections at z < 4.5 per observed LW magnitude, scaled to the real z_phot < 4.5 detections
    low_b = z_b[d] < Z_TRUE[0]
    k_b = np.digitize(m_obs_lw[nd:], M_LW_EDGES) - 1
    n_real_low = np.histogram(m_real[matched & (np.asarray(det["z_phot"], float) < Z_TRUE[0])], bins=M_LW_EDGES)[0]
    n_b_low = np.histogram(m_obs_lw[nd:][low_b], bins=M_LW_EDGES)[0]
    scale_b = np.where((k_b >= 0) & (k_b < len(n_b_low)), ratio(n_real_low, n_b_low)[np.clip(k_b, 0, len(n_b_low) - 1)], 0.0)
    scale_b = np.where(low_b, np.nan_to_num(scale_b), 0.0)

    dvdz = COSMO.differential_comoving_volume(z_a).value
    v_tot = float((COSMO.comoving_volume(Z_TRUE[1]) - COSMO.comoving_volume(Z_TRUE[0])).to_value(u.Mpc ** 3) * sky)
    mt = 0.5 * (M_TRUE_EDGES[1:] + M_TRUE_EDGES[:-1])
    dmt = np.diff(M_TRUE_EDGES)
    Mc = 0.5 * (M_EDGES[1:] + M_EDGES[:-1])
    results = {}
    for zs in sorted(SAMPLES):
        band = SAMPLES[zs]["uv_band"]
        s_a = np.zeros(len(inj))
        s_a[d] = sel_sim[zs][:nd]
        # selection-weighted mean redshift (M_UV -21 to -19), then the size prior there
        wp0 = prior_weights(inj, cfg, size_prior(float(zs)))
        w0 = np.where(np.isfinite(wp0), wp0, 0.0) * dvdz * f_inj * s_a * (M_a > -21) * (M_a < -19)
        z_ref = float(np.sum(w0 * z_a) / np.sum(w0))
        wp = prior_weights(inj, cfg, size_prior(z_ref))
        w = np.where(np.isfinite(wp) & np.isfinite(M_a), wp, 0.0)

        # observed M_UV of data and injections, at z_ref
        M_real = m_uv(m_real, F_real, E_real, band) - dm_k(z_ref)
        M_sim = m_uv(m_obs_lw, F_sim, E_sim, band) - dm_k(z_ref)
        M_obs_a = np.full(len(inj), np.nan)
        M_obs_a[d] = M_sim[:nd]

        # detection completeness (S/N >= 5) per true M_UV within 0.5 of z_ref; the fit stops at its 50% bin edge
        near = np.abs(z_a - z_ref) < 0.5
        c_det = ratio(np.histogram(M_a[near], bins=M_EDGES, weights=(w * detected)[near])[0],
                      np.histogram(M_a[near], bins=M_EDGES, weights=w[near])[0])
        below = np.flatnonzero(np.isfinite(c_det) & (c_det < 0.5))
        m50_edge = float(M_EDGES[below[0]]) if below.size else float(M_EDGES[-1])
        fit_bins = M_EDGES[1:] <= m50_edge + 1e-9

        # transfer matrix over true z 4.5-9.5 and the selection function S(z) per true M_UV
        wt = w * dvdz
        good = np.isfinite(M_obs_a)
        num = np.histogram2d(M_obs_a[good], M_a[good], bins=(M_EDGES, M_TRUE_EDGES), weights=(wt * f_inj * s_a)[good])[0]
        den = np.histogram(M_a, bins=M_TRUE_EDGES, weights=wt)[0]
        T = np.nan_to_num(num / np.where(den > 0, den, np.inf)[None, :])
        b21 = bouwens21_at(z_a)
        phi_b = schechter_mag(M_a, b21[:, 0], b21[:, 1], b21[:, 2])
        num_b = np.histogram2d(M_obs_a[good], M_a[good], bins=(M_EDGES, M_TRUE_EDGES),
                               weights=(wt * f_inj * s_a * np.nan_to_num(phi_b))[good])[0]
        expected_b21 = v_tot * np.sum(np.nan_to_num(num_b / np.where(den > 0, den, np.inf)[None, :]) * dmt[None, :], 1)
        s_of_z = {}
        for lo in (-21.0, -20.0, -19.0):
            m = (M_a >= lo) & (M_a < lo + 1.0)
            s_of_z[f"{lo:g} to {lo + 1:g}"] = ratio(np.histogram(z_a[m], bins=S_Z, weights=(w * f_inj * s_a)[m])[0],
                                                     np.histogram(z_a[m], bins=S_Z, weights=w[m])[0]).tolist()
        zq = np.cumsum(np.histogram(z_a, bins=S_Z, weights=w0)[0])
        z16, z84 = (float(np.interp(q * zq[-1], zq, S_Z[1:])) for q in (0.16, 0.84))

        # counts: real selected galaxies and the expected contaminants, per observed M_UV
        raw = np.histogram(M_real[sel_real[zs]], bins=M_EDGES)[0].astype(float)
        cont = np.histogram(M_sim[nd:], bins=M_EDGES, weights=scale_b * sel_sim[zs][nd:])[0]
        counts = np.clip(raw - cont, 0.0, None)

        # fit: M* of Bouwens+21 at z_ref; anchors from the nearest Bouwens+21 bins
        p_ref = bouwens21_at(np.array([z_ref]))[0]
        zfile = int(np.clip(round(z_ref), 6, 8))
        lit_b = Table.read(HERE / "literature" / f"uvlf_z{zfile}_bins.ecsv")
        lit_b = lit_b[(lit_b["reference"] == ANCHOR) & ~np.asarray(lit_b["upper_limit"], bool)]
        lit_b.sort("M_UV")
        forward = lambda ms, al, T=T, use=fit_bins: (v_tot * T @ (schechter_mag(mt, 0.0, ms, al) * dmt))[use]
        fit = fit_schechter(counts[fit_bins], forward, lit_b[:ANCHOR_N], m_star=float(p_ref[1]))
        mu = v_tot * T @ (schechter_mag(mt, fit["log_phi_star"], fit["M_star"], fit["alpha"]) * dmt)
        intrinsic = binned_schechter(M_EDGES)(fit["M_star"], fit["alpha"]) * 10 ** fit["log_phi_star"]
        phi = ratio(counts, mu) * intrinsic / np.diff(M_EDGES)
        comp = ratio(mu, v_tot * intrinsic)            # V_eff / V(4.5-9.5) at the best fit, per observed bin

        # null test: S/N of the selected galaxies in bands blueward of the break; the model is the mixture of the
        # selected set-A injections (true high z, weighted as the selection) and the expected contaminants (set B)
        def wquant(x: np.ndarray, wt: np.ndarray, q: float) -> float:
            o = np.argsort(x)
            c = np.cumsum(wt[o])
            return float(x[o][np.searchsorted(c, q * c[-1])])

        null = {}
        in_a = sel_sim[zs][:nd] & (M_sim[:nd] < m50_edge)
        in_b = sel_sim[zs][nd:] & (M_sim[nd:] < m50_edge) & (scale_b > 0)
        wa = (w * dvdz * f_inj)[d][in_a]
        n_cont = float(cont[fit_bins].sum())
        n_high = max(float(raw[fit_bins].sum()) - n_cont, 0.0)
        for b in DARK[zs]:
            x_r = (F_real[b] / E_real[b])[sel_real[zs] & (M_real < m50_edge)]
            x_m = np.r_[(F_sim[b] / E_sim[b])[:nd][in_a], (F_sim[b] / E_sim[b])[nd:][in_b]]
            w_m = np.r_[wa / wa.sum() * n_high, scale_b[in_b] / max(scale_b[in_b].sum(), 1e-300) * n_cont]
            ok = np.isfinite(x_m)
            x_r = x_r[np.isfinite(x_r)]
            null[b] = {"data": {"n": int(x_r.size), "median": float(np.median(x_r)),
                                "q16_q84": [float(np.percentile(x_r, 16)), float(np.percentile(x_r, 84))]},
                       "model": {"median": wquant(x_m[ok], w_m[ok], 0.5),
                                 "q16_q84": [wquant(x_m[ok], w_m[ok], 0.16), wquant(x_m[ok], w_m[ok], 0.84)]},
                       "true_high_z_only": {"median": wquant(x_m[:in_a.sum()][ok[:in_a.sum()]],
                                                             w_m[:in_a.sum()][ok[:in_a.sum()]], 0.5)}}
        bright = fit_bins
        results[zs] = {
            "label": SAMPLES[zs]["label"], "uv_band": band, "z_ref": z_ref, "z16_z84": [z16, z84],
            "M_UV": Mc.tolist(), "M_UV_limit_50pct_detection": m50_edge, "raw": raw.tolist(), "contaminants": cont.tolist(),
            "counts": counts.tolist(), "expected_fit": mu.tolist(), "expected_bouwens21": expected_b21.tolist(),
            "phi": phi.tolist(), "completeness": comp.tolist(), "fit": fit, "bouwens21_at_z_ref": p_ref.tolist(),
            "selection_of_z": s_of_z, "z_grid": S_Z.tolist(), "detection_completeness": c_det.tolist(), "null_test": null,
            "summary": {"raw": float(raw[bright].sum()), "contaminants": float(cont[bright].sum()),
                        "selected": float(counts[bright].sum()), "expected_bouwens21": float(expected_b21[bright].sum())}}
        r = results[zs]["summary"]
        log.info("z ~ %d (%s): mean z %.2f (16-84%% %.2f-%.2f), M_UV limit %.1f: raw %.0f, contaminants %.1f, "
                 "selected %.1f, Bouwens+21 expected %.1f (ratio %.2f); alpha %.2f [%.2f, %.2f], log phi* %.2f",
                 zs, SAMPLES[zs]["label"], z_ref, z16, z84, m50_edge, r["raw"], r["contaminants"], r["selected"],
                 r["expected_bouwens21"], r["selected"] / max(r["expected_bouwens21"], 1e-9), fit["alpha"],
                 *fit["alpha_68"], fit["log_phi_star"])
        for b, v in null.items():
            log.info("   null test %s, S/N of the selected: data (n %d) median %+.2f, 16-84%% %+.2f %+.2f; model median "
                     "%+.2f, 16-84%% %+.2f %+.2f; true high-z alone median %+.2f", b, v["data"]["n"], v["data"]["median"],
                     *v["data"]["q16_q84"], v["model"]["median"], *v["model"]["q16_q84"],
                     v["true_high_z_only"]["median"])
    samples = [results[k] for k in sorted(results)]
    (args.out / "uv_lf_lyman_break.json").write_text(json.dumps(
        {"area_arcmin2": float(area), "sims": str(args.sims.resolve()), "samples": samples}, indent=1))
    sample_tab = det["det_id", "m_lw", "z_phot", "dja_row"][sel_real[8]]
    sample_tab.write(args.out / "lyman_break_samples.ecsv", overwrite=True)
    plot(samples, area, args.out / "uvlf_lyman_break.png")


def plot(samples: list[dict], area: float, path: Path) -> None:
    """One row per sample. Left: the LF with the literature, the fit and its 68% region, the binned points. Middle:
    the selected counts, the contaminants, the best fit and Bouwens+21 through the same selection. Right: S(z)."""
    fig, axes = plt.subplots(len(samples), 3, figsize=(16.0, 4.9 * len(samples)), squeeze=False)
    mm = np.linspace(-23, -17, 200)
    for c, r in enumerate(samples):
        a, b, e = axes[c]
        zfile = int(np.clip(round(r["z_ref"]), 6, 8))
        lit_b = Table.read(HERE / "literature" / f"uvlf_z{zfile}_bins.ecsv")
        lit_b = lit_b[~np.asarray(lit_b["upper_limit"], bool)]
        for ref in dict.fromkeys(lit_b["reference"]):
            s = lit_b["reference"] == ref
            col, mk = LIT_STYLE[ref]
            a.errorbar(lit_b["M_UV"][s], lit_b["phi"][s], yerr=[lit_b["phi_err_lo"][s], lit_b["phi_err_hi"][s]], fmt=mk,
                       ms=4, color=col, mfc="none", lw=0.8, label=f"{ref} bins (z = {lit_b['z'][s][0]:g})")
        for row in Table.read(HERE / "literature" / f"uvlf_z{zfile}_fits.ecsv"):
            a.plot(mm, literature_phi(row, mm), color=LIT_STYLE[row["reference"]][0], lw=0.8, ls=":",
                   label=f"{row['reference']} {'DPL' if row['form'] == 'dpl' else 'Schechter'}")
        p = r["bouwens21_at_z_ref"]
        a.plot(mm, schechter_mag(mm, *p), color="C2", lw=1.0, ls="--", label=f"Bouwens+21 at z = {r['z_ref']:.2f}")
        f = r["fit"]
        curves = np.array([schechter_mag(mm, *q) for q in f["region"]])
        a.fill_between(mm, curves.min(0), curves.max(0), color="#1d2bd8", alpha=0.18, lw=0, label="fit, 68% region")
        a.plot(mm, schechter_mag(mm, f["log_phi_star"], f["M_star"], f["alpha"]), color="#1d2bd8", lw=1.8,
               label="this example: forward-model fit")
        M, ph, nn = np.asarray(r["M_UV"]), np.asarray(r["phi"], float), np.asarray(r["counts"], float)
        comp = np.asarray(r["completeness"], float)
        elo, ehi = poisson_interval(nn)
        sc = ratio(ph, nn)
        for good, mfc, lab in ((M < r["M_UV_limit_50pct_detection"], "k", "brighter than the fit limit"),
                               (M > r["M_UV_limit_50pct_detection"], "white", "fainter")):
            ok = good & (nn > 0) & np.isfinite(ph) & (ph > 0) & (comp > 0)
            a.errorbar(M[ok], ph[ok], yerr=[(elo * sc)[ok], (ehi * sc)[ok]], fmt="o", color="k", mfc=mfc, ms=5,
                       label=f"this example, {lab}")
        a.axvline(r["M_UV_limit_50pct_detection"], c="0.4", lw=1.0, ls="-.", label="50% detection completeness")
        a.set_yscale("log")
        a.set_xlim(-23, -17.3)
        a.set_ylim(1e-6, 5e-2)
        a.set_xlabel("M_UV (AB)")
        a.set_ylabel("phi (Mpc^-3 mag^-1)")
        a.legend(fontsize=6, frameon=False, loc="upper left")
        a.set_title(f"{r['label']}, z = {r['z_ref']:.2f}: alpha = {f['alpha']:.2f} "
                    f"[{f['alpha_68'][0]:.2f}, {f['alpha_68'][1]:.2f}], M* fixed", fontsize=8.5)

        raw, cont = np.asarray(r["raw"]), np.asarray(r["contaminants"])
        b.step(M, raw, where="mid", color="k", lw=1.4, label=f"selected ({r['summary']['raw']:.0f} brighter than the limit)")
        b.step(M, cont, where="mid", color="0.5", lw=1.0, ls="--",
               label=f"of which contaminants, true z < 4.5 ({r['summary']['contaminants']:.1f})")
        b.step(M, np.asarray(r["expected_fit"]) + cont, where="mid", color="#1d2bd8", lw=1.4, label="best fit plus contaminants")
        b.step(M, np.asarray(r["expected_bouwens21"]) + cont, where="mid", color="C2", lw=1.0,
               label=f"Bouwens+21 (z-dependent) through the selection, plus contaminants ({r['summary']['expected_bouwens21']:.1f})")
        b.axvline(r["M_UV_limit_50pct_detection"], c="0.4", lw=1.0, ls="-.")
        b.set_xlim(-23, -17.3)
        b.set_ylim(0, max(raw.max(), 1) * 1.7)
        b.set_xlabel(f"observed M_UV (AB), {r['uv_band'].upper()} x LW total")
        b.set_ylabel("galaxies per 0.5 mag")
        b.legend(fontsize=6.3, frameon=False, loc="upper left")

        zc = 0.5 * (np.asarray(r["z_grid"][1:]) + np.asarray(r["z_grid"][:-1]))
        for k, (lab, s) in enumerate(r["selection_of_z"].items()):
            e.plot(zc, s, color=plt.cm.viridis(k / 2.5), lw=1.5, label=f"true M_UV {lab}")
        e.axvspan(*r["z16_z84"], color="0.85", lw=0, label="16-84% of the selected (M_UV -21 to -19)")
        e.set_xlim(4.5, 9.5)
        e.set_ylim(0, 1.05)
        e.set_xlabel("true z")
        e.set_ylabel("selection probability S(z)")
        e.legend(fontsize=7, frameon=False, loc="upper left")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
    log.info("wrote %s", path)


if __name__ == "__main__":
    main()
