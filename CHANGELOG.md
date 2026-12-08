# Changelog

## Method versions

- **v2.1**: MINERVA UDS LW, frozen 2026-12-06 (study `runs/v04/config_v21.json`); `configs/minerva_uds_lw_v21.toml`.
- **v2.1.1** (default, 2026-12-06): v2.1 with the depth floor (B2), the magnitude-marginal EM start on
  Kron-used rows (B7, B8) and per-class error inflation f_err; `configs/minerva_uds_lw_v211.toml`, MINERVA model
  `products/minerva-uds-lw/v211/ebmodel_v211.json` (from the study's runs/v05/v211; apply reproduces the study
  totals exactly and errors to 2.4e-7).
- **v2.1.2** (default, 2026-12-08): v2.1.1 with the Kron-free switch at every S/N (`switch_max_snr = inf`; v2.1.1
  only below u/su = 20) and the isolated kernel class beyond 2 Kron radii (`[method] env_isolated_nn_rk = 2`,
  new key, default 3); kernel fitted, zeta_k_crit and f_err calibrated on the field's own injections;
  `configs/minerva_uds_lw_v212.toml` and the `abckron init` template. Chosen on the too-bright rates (study v06
  `bright`, docs/method.md Section 9); confirmed on fresh R sets of 96,000 trials per field (study v06 `decisive`):
  over four fields 4x too bright at S/N >= 7 0.51 -> 0.37% (aperpy v1.2 3.74%), 2x too bright 2.42 -> 2.08% (11.24%),
  4x at S/N >= 20 0.43 -> 0.22%; 2x too faint 2.21 -> 2.68% (aperpy 0.21%).
  Halo guard threshold 0.5 instead of 0.53 (user's round number; study v06 `halo05`: 4-24 changed rows per field,
  2x too bright at S/N >= 7 -0.017 [-0.032, -0.006] points over the four fields, every other rate within 0.03).
- **v4.0** (default, 2026-12-08): the injection lookup (`[method] estimator = "lookup"`, `[lookup]`,
  `src/abckron/lookup.py`, model format EBModel/3): total = u x weighted median of true / u over the 100 nearest
  closure-weighted R injections in eight measured features, local-linear corrected; the D048 cap only below S/N 20
  (`max_aper_snr = 20`); R injection sets of 96,000 trials; the v2.1.2 posterior stays available with
  `estimator = "eb"`. `configs/minerva_uds_lw_v40.toml` and the `abckron init` template. Confirmed end to end on sets never
  used in development (study v06 `v4_calibrate`, four fields): R sets 4x too bright at S/N >= 7 0.33 -> 0.17%
  (aperpy v1.2 3.91%), 2x too bright 2.22 -> 1.35%, 2x too faint 3.24 -> 1.56%; real-galaxy templates 4x at
  S/N >= 20 0.52 -> 0.28%, 2x too bright at S/N >= 20 3.44 -> 1.50%. Named v4 because "v3" is the earlier review
  candidate below.
- **v3**: optional. It failed the pre-registered bright-side criteria on the fresh sets G5/R5 (study report
  v05 Section 5) while keeping its faint-side gain; `configs/minerva_uds_lw_v3.toml`.

## Package versions

### 0.4.1 (2026-12-08)

- Diagnostic report written by default (`abckron.report`): `abckron apply` writes `OUT_report/` (`--no-report` to
  skip), `run-all` ends with a report step, `catalog_totals(report_dir=...)`, and `abckron report`. matplotlib is now
  a core dependency.

### 0.4.0 (2026-12-08): ABC-Kron (method v4.0), first release

- `abckron.catalog_totals(config, model)`: measure and apply in one call for catalog pipelines (e.g. aperpy); README
  section "Use in a catalog pipeline". Install as a dependency with
  `pip install "abckron @ git+https://github.com/ivolabbe/abckron@v0.4.0"`.

- ABC-Kron v4.0, the injection lookup (see Method versions); `abckron info` lists the lookup; v4 output columns:
  total, total_err, c_16, c_50, c_84, u, su, flag_lookup_sparse, flag_depth (docs/products.md). The `[method] estimator` default stays "eb" so
  older configs and model files keep their meaning; the template and the v4.0 config set "lookup".
- Real-galaxy template injections as an option (`[inject.T]`, `abckron templates`, `abckron inject --design T`,
  `src/abckron/inject/templates.py`): parents pooled from one or more fields, shrunk by f^(-0.25) at fixed flux
  with the PSF re-matched, 8 orientations, truth F(2 R_K) / EE; template sets are weighted to the real catalog's
  density in (m_u, lg A_iso) (`validate.template_weights`).
- `[method] ref_aper_iso_div` / `ref_aper_iso_scope` (off by default): Labbe et al. (2003) reference aperture
  r_iso / div. Tested (study v06 `labbe_aper`): like the cap below S/N 20 for every row, overshoots for crowded rows
  only; not used by any method version.
- docs/inputs.md: caveat on over-subtracted backgrounds in the cluster mosaics, with possible remedies.

- `[method] max_aper_snr` (default inf, left out of the config hash at its default): the D048 cap of the reference
  aperture applies only to rows whose S/N in the uncapped use_aper is below it (test
  `tests/test_inputs.py::test_aperture_cap_only_below_max_aper_snr`). Tested at 20 and 10 (study v06 `cap_snr`): it
  recovers part of the light of bright crowded large galaxies but raises 4x too bright; not used by any method version.

- `[method] env_isolated_nn_rk` (default 3.0, left out of the config hash at its default) replaces the fixed 3 R_K
  of the isolated kernel class (`inputs.env_class` takes it as an argument; `MethodConstants.env_isolated_nn_min`
  stays in the stored constants of model files). Template, `configs/minerva_uds_lw_v212.toml`, docs and tests
  (`tests/test_inputs.py`) for v2.1.2. Models and configs of v2.1, v2.1.1 and v3 are unchanged.

### development: faster injections, calibration on every sky block (2026-12-07)

- `detect.detect` caps SEP's pixel buffer at the image size and `detect.detection_kernel` is built once per FWHM
  (cached, read-only). SEP allocated the 5,000,000-pixel buffer on every call: an injection trial took 103 ms on
  one process, now 49 ms. Detections and every injection column are unchanged (1,000 MINERVA LW G trials, all 81
  columns bit-identical; `tests/test_measure.py::test_detect_buffer_cap_gives_the_same_detections`), so earlier
  injection tables are still reused.
- `calibrate` uses the scored G rows of every sky block (`calibrate.g_rows`, formerly `train_rows`, which kept the
  TRAIN blocks only). The study kept its TEST blocks as a held-out check; the package validates on fresh seeds, so
  nothing read them. One 12,000-trial G set now gives what 24,000 gave (MINERVA LW, seed 701: 7,282 scored rows,
  1,304 isolated, 5,129 kernel residuals, against 7,534, 1,388 and 5,307 from the TRAIN blocks of 24,000;
  zeta_k_crit 1.638 against 1.641). Calibrations with G sets change for that reason; the frozen MINERVA model and
  the study-reproduction tests (which select TRAIN themselves) do not. The `split` column stays in the designs;
  the design warning about an empty TEST block is gone. The zeta_k_crit report key `n_train` is now `n_g`.
- Template: `[pipeline] workers = 8`; docs: the minimal G set is 12,000 trials again (under 2 min on eight cores).

### development: reuse of injection sets (2026-12-06)

- `abckron run-all` and `abckron inject` reuse an earlier injection table of the same field when the noise model,
  measurement settings, design (config, n, seed, valid mask) and the config's input columns agree
  (`inject.run.find_reusable_injection`); `--no-reuse` / `--force-new` inject again. Policy: a new field always gets
  one G set first (the kernel); docs/recalibration.md.

### development: studies v06-v08 (shared priors, calibration without injections), 2026-12-06

- Tested and not adopted, and removed again on 2026-12-06: `[prior] area = "absdep"` and `"profdep"` with the keys
  `err_ref_common_njy`, `gamma` and `q_floor`, the measured column `cpeak_q`, `abckron fit-prior`, `abckron swap-prior`,
  `abckron zeta-sky`, `abckron quick-calibrate` and `[prior] min_snr` (docs/recalibration.md, "Tested and not adopted").
  The code is kept with the study (`v06/ebkron_snapshot_20261206`). Model files and resolved configs written in
  between that store the removed `[prior]` keys at their defaults (every per-field model) still load
  (`config.RETIRED_KEYS`); models on a shared axis need the snapshot. Prior rows with u < 0 are kept again, as before
  v08: the removed `min_snr` filter dropped them even at its default 0 (GLIMPSE: 3 of 24,261 rows, none Kron-used).
- `EBPrior.support_kron_used` (absolute Kron-used support per cell, the sum of the cell weights) is stored by every new
  prior fit, and `flag_prior_sparse` and `plot-prior` use it. Kron-used n_eff is scale-free and called cells far from
  every row supported; model files written before keep their n_eff behavior.
- `model.fit_prior` split into `row_likelihood` and `fit_prior_lik` (no number changes; 21 slow parity tests pass).

### development: after the review

- `psf.release_floors(..., allow_missing=True)` and `abckron floors` leave a NaN floor for an aperture without
  use_circle rows (UNCOVER v5.2.0 has no D020 rows); the norm fit uses the finite floors.
- `configs/minerva_uds_lw_v211.toml`; README and docs/method.md record the v2.1.1 decision.

### development: milestone 1, core

- Strict TOML configuration (`config.py`), method constants checked on load (`constants.py`).
- EB inputs for v2.1 and v3 from one code path (`inputs.py`); fixes B3 (rho = 0 for a non-finite Kron
  flux) and B5 (aperture index capped directly; every config key read); B2 as `[method] depth_floor`.
- Likelihood, error kernel with K5m moment cells, NPMLE prior with the v3 options (B7, B8),
  posterior with c quantiles and f_err, EBModel/2 file (`model.py`).
- `abckron apply`, `info`, `config`, `build-model`; MINERVA v2.1 model in `tests/data`.

### development: milestone 3a, measurement

- `abckron noise` (`noise.py`: empty-aperture noise model, local depth factor) and `abckron measure`
  (`detect.py`, `measure.py`, `features.py`: aperpy-emulating SEP detection and photometry, depth,
  nearest neighbor, zeta_px, d_seg, mfrac_iso2, zamp_iso, zown, release-catalog match and selection;
  zamp_iso and mfrac_iso2 only when the method reads them), each into a new `runs/<stage>/vNN` with
  MANIFEST.json, config.resolved.toml, README stub and log (`rundir.py`, `images.py`).
- Matching fix `measure.is_absorbed_match`; `psf.release_floors` reads the point-source floors from a
  release catalog.
- Parity with the study on the full MINERVA cutout: noise model and all measured and feature columns
  of the 20,908 detections with relative difference 0; measure then apply gives the frozen v2.1 totals.

### development: milestone 3b, injection and validation

- `abckron inject` (`inject/design.py`, `inject/render.py`, `inject/run.py`): designs G and R with the study's
  random draws, B4 block ids, one render and detection pass per trial with the matching fix, noiseless-model
  fluxes, features and the true-position fluxes; chunk files, resume, spawn workers.
- `abckron validate` (`validate.py`, `compare.py`): the review's score definitions, closure weights (frozen or
  fitted), the references ideal_tc and ref_true, per-class and per-bin tables, pull coverage, paired block
  bootstrap and threshold-crossing counts. Reproduces `baseline_v21.json` on the six development sets.

### development: milestone 2, calibration, integration and docs

- `abckron calibrate` (`calibrate.py`): zeta_k_crit from isolated G TRAIN injections; error kernel fitted
  (`model.fit_kernel`, port of `eb.fit_kernel`), frozen with the per-cell tail test (P(w > 3), P(w > 10),
  binomial z, verdict keep or refit) or Gaussian, with K5m cells; beta by the `region_ratio` (MINERVA 0.528)
  or `binned_slope` rule (`[prior] beta_fit`); NPMLE prior with "auto" grids; f_err per class from
  closure-weighted R injections; `ebmodel.json`, `calibration.json`, `error_kernel.json`,
  `kernel_residuals.fits` in `runs/calibrate/vNN`.
- Prior fit (`model.fit_prior`): with `em_exclude_flat` the fit uses the Kron-used rows only (weight cut among
  them, as the review's v3); the magnitude-marginal EM start is floored at 1e-12 (`start_floor`), which removes
  the 37 NaN cells of the review implementation; non-finite cells raise an error.
- `abckron plot-prior` (`plot.py`): prior atlas on the model's (m_u, lg A) axes with Kron-used n_eff hatching,
  the g(c | m) panel, Kron-masked cells and density contours; `--compare` for two models.
- `abckron init` (annotated v2.1.1 template with every key, `src/abckron/templates/`), `abckron run-all`
  (noise, measure, four injection sets, calibrate, validate, apply; `--use`, `--skip`, `--resume`), versioned
  apply runs (`pipeline.py`); `[pipeline]` config section.
- Config: `"auto"` prior grids, `[prior] beta_fit`, `[pipeline]`; sections and keys added after the first
  model files enter the config hash only when they differ from their defaults. v3 config: `tol_gap = 0`
  (250 iterations, as the scored v3 candidate) and `beta_fit.rule = "region_ratio"`.
- Docs: `docs/method.md`, `docs/config.md`, `docs/products.md`, `docs/recalibration.md`; README quick start.
- Parity: zeta_k_crit 1.8938012839175369 (1,430 isolated injections), the study's kernel residuals (difference
  0) and kernel refit (4e-14), beta 0.528143289615492, the v2.1 prior through `calibrate` (difference 0), the
  review's v3 totals, errors and f_err with its prior (difference 0); package-default v3 within 0.0045 mag.

### development: fixes after the usability and code reviews (2026-12-06)

- Noise-model consistency (U1, Q7): measured and injection tables carry `ERR_REF`, `NOISESHA` and `MEASSHA`;
  `apply`, `calibrate` and `validate` refuse a table of another noise model and warn on other measurement
  settings; `measure`, `inject`, `calibrate` and `build-model` accept an `ebmodel.json` as `--noise`.
- `abckron check-catalog` (U2, Q4): emulation check against the release catalog with `--offset-pix` for the
  MINERVA v1.2 production offset; it reads `[catalog] flux_unit_njy`. `[detection] tile_pix` and
  `tile_margin_pix` are validated as reserved keys; a test checks that every config key is read.
- Sky blocks (U3): `inject` warns below 8 blocks or without TRAIN or TEST blocks; the paired bootstrap gives no
  intervals below 8 blocks and records `n_blocks`.
- Calibration diagnostics (U5, U12, P3, P4): WARNINGs for zeta_k_crit from fewer than 1,000 isolated injections,
  an untested or failed kernel tail test, sparse kernel-fit cells, and a beta from less than 0.3 dex of depth;
  `beta_err`, the final EM duality gaps and `[prior] start_floor` (new hash-optional key) in `calibration.json`;
  tail-test verdict, n_isolated and f_err fallbacks in the model provenance and `abckron info`.
- `validate` refuses sets a model was calibrated on unless `--allow-calibration-sets` (U6); logs and READMEs
  give G, R and pooled rates per model and the paired differences (U11).
- Inputs are checked before a run directory is made; a failed run is marked FAILED in its README and log (U7,
  Q8); `--version`, `-v` after the command and tracebacks with `-v` (U16, Q8).
- `apply` copies `det_id`, `cat_id`, `x`, `y`, `selected` by default and writes `<out>.manifest.json` (U8, Q9).
- Template: `ee_floors = []`, `abckron floors`, `abckron config --check`, `init` writes `NAME.local.toml` (U9,
  Q10, U16); the config hash leaves out machine paths (U17; older model files load with their full hash).
- `inject --resume`: chunk directories per design and seed, chunk files stamped with design, config and noise
  hashes, finished runs never resumed (Q1). Guards on injection positions (Q3) and on `[noise]`, `[detection]`
  and `[catalog] select` values (Q6, U7). A NaN depth takes the depth floor and non-finite rows get NaN c
  quantiles (P5, Q5); stamp detection images zero non-finite pixels (Q13).
- Docs: `docs/inputs.md` (prepared-image contract and recipe, memory), the recalibration page without
  study-internal references and with MINERVA reference numbers (G and R rates, fractions, counts), "Other
  pixel scales" in `docs/config.md`, the two-step halo area cap (P2), the coverage n_eff rule (P1) and the
  interpolated `flag_prior_sparse` (P6).
