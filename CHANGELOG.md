# Changelog

## Unreleased

- The calibrated model is written as `model.json` (previously `ebmodel.json`; older files still load).
- `configs/` holds the MINERVA UDS LW configuration (`minerva_uds_lw.toml`) and the local-paths example; the
  configurations used by the tests are in `tests/configs/`.
- Documentation rewritten.
- `[inject.R] large_frac`, `large_re_arcsec`: draw a fraction of the R injections with log-uniform r_e (default 0, off). The
  closure weights use the mixture density, so the weighted population is unchanged; this adds look-alikes for large
  galaxies in the lookup.

## 0.4.1 (2026-12-08)

- A diagnostic report (HTML and PNG figures) is written by default: `abckron apply` writes `OUT_report/` (skip
  with `--no-report`), `abckron run-all` ends with a report step, `catalog_totals(report_dir=...)` writes one, and
  `abckron report` makes one on its own. matplotlib is now a required dependency.

## 0.4.0 (2026-12-08)

First public release.

- ABC-Kron estimator (`[method] estimator = "lookup"`, `[lookup]`): the total is u times the posterior median of
  c = T / u, estimated by approximate Bayesian computation with local-linear regression adjustment on R
  injections into the same images (eight summary statistics, 100 nearest injections). The reference aperture is
  limited to 0.48" diameter only below S/N 20. Calibration uses R injection sets of 96,000 trials.
- EB-Kron, the empirical-Bayes estimator, remains available (`[method] estimator = "eb"`).
- `abckron.catalog_totals(config, model)` measures a field and applies a model in one call.
- Injections of real galaxies (`[inject.T]`, `abckron templates`, `abckron inject --design T`): isolated galaxies
  cut from the images, dimmed, reduced in size with the PSF matched again, and injected in eight orientations.
- Output columns: total, total_err, c_16, c_50, c_84, u, su, flag_lookup_sparse, flag_depth.
