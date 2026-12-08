# Products and run directories

Every command that computes something writes a new versioned directory `<runs>/<stage>/vNN` (v01 first,
never reused, never overwritten) with its products and four records:

| file | content |
|---|---|
| `MANIFEST.json` | command line, UTC date, config SHA-256 (method settings, without machine paths), the config file's directory and the machine paths (`config_paths`), path, size and SHA-256 of every input and output, software versions (python, platform, numpy, scipy, astropy, sep, abckron and its git commit and dirty state), and the step's parameters (seeds, counts, seconds) |
| `config.resolved.toml` | the full configuration with defaults filled; `abckron config` of it gives the same hash |
| `README.md` | stub with date, command, field and products, and a section to fill in (purpose, changes from the previous version) |
| `<stage>.log` | the INFO log of the run |

`--runs` sets the root (default `runs/` in the working directory). Keep run directories out of git
(`.gitignore` lists `runs/` and `products/`). Inputs are checked before the directory is created; a command
that fails later writes the error to its log and marks the README "FAILED" (nothing is deleted; the next run
takes the next version).

## noise: `runs/noise/vNN`

| file | content |
|---|---|
| `noise_model.json` | `r_pix` (radii), `sigma` (empty-aperture rms at reference depth, image unit), `corr` (correlation matrix of nested apertures at the same centers), `err_ref` (median Kron-image error of the valid pixels), `slope` and `amp` (power law of sigma(r) beyond `powerlaw_from_pix`) |
| `empty_apertures.npz` | positions, depth factors, fluxes and the free mask of the empty apertures |

## measure: `runs/measure/vNN/measured.fits`

One row per detection on the detection image. Fluxes in the image unit (nJy), geometry in pixels.

| columns | meaning |
|---|---|
| `det_id`, `x`, `y`, `a`, `b`, `theta`, `tnpix`, `sep_flag` | SEP detection (aperpy emulation; zero-based pixel centroid, isophotal pixel count) |
| `f_d020` ... `f_d140` | circular fluxes on the Kron image at the centroid, invalid pixels masked, no segment mask |
| `kron_factor`, `f_auto`, `f_auto_nofill`, `kron_flag`, `kron_area_masked_frac`, `r_kron_circ` | Kron radius factor, Kron flux with and without masked-area fill, flags, masked fraction of the Kron ellipse, circularized Kron radius |
| `depth` | median Kron-image error within `depth_radius_pix` over `err_ref` of the noise model |
| `nn_dist_pix` | distance to the nearest other detection |
| `zeta_px`, `zeta_n` | one-sided light per pixel in the annulus R_K..2 R_K outside all segments, and its pixel count |
| `d_seg`, `zown` (v3); also `mfrac_iso2`, `zamp_iso` (v2.1) | contamination features: distance to another segment (capped at `window_pix`), own-segment dipole, masked fraction of the 2 r_iso circle, one-sided light around the isophote |
| `cat_id`, `cat_<select columns>`, `cat_match_dist` | release-catalog match (-1 and NaN without a match) |
| `selected` | matched, passes `[catalog] select`, finite depth: the rows the prior is fitted on |

`--save-segmap` also writes `segmap.fits`. Table metadata: `ERR_REF` and `NOISESHA` (the noise model's
err_ref and the SHA-256 of its content: `depth` is in units of that err_ref, so the table is valid only with
that noise model; `calibrate`, `validate` and `apply` refuse another), `MEASSHA` (`Config.measurement_sha256`,
the settings of the measured columns; a mismatch is a warning) and `CFGSHA` (first 16 characters of the config
hash).

## check-catalog: `runs/check-catalog/vNN/emulation.json`

Matched and selected rows of a measured table against the release catalog, as 5/16/50/84/95% quantiles:
`dx_pix`, `dy_pix`, `use_aper_agreement` (fraction), `faper_ratio_centroid` (the measured `f_dXXX` of the
catalog's `use_aper` over `faper_<band>` x `flux_unit_njy`), `faper_ratio_offset` (the same measured at
x + offset, y + offset with `--offset-pix`), `fauto_ratio_centroid`, `kron_factor_ratio` (against
`kron_radius`), `a_ratio` (against `a_image`), and the catalog columns that were missing.

## inject: `runs/inject/vNN`

`design_<G|R>_s<seed>.fits` (the trials), `inject_<G|R>_s<seed>.fits` (one row per trial) and
`chunks_<G|R>_s<seed>/` (per-chunk tables that `--resume` reads; each carries the SHA-256 of its design, of the
full configuration with paths and of the noise model, and is reused only if all three agree; a finished run
directory, one with a MANIFEST, is never resumed). The table metadata carry `DESIGN`, `SEED`, the block layout
and the design parameters, and `ERR_REF`, `NOISESHA`, `MEASSHA` as the measured table. The table holds the design (`trial`, `set`, `x`, `y`, `block`,
`split` TRAIN or TEST (the study's checkerboard of sky blocks; not read by the package), `target_snr`, `mag_total`, `kind`, `re_arcsec`, `n_sersic`, `q`, `pa`), the truth
(`true_total_njy`, `true_depth`, `true_snr`, `true_frac_dXXX`), the true-position fluxes of the noiseless
model and of the noisy image (`model_true_f_dXXX`, `noisy_true_f_dXXX`), the detection and matching columns
(`detected`, `preexisting`, `pre_dist`, `pre_flux`, `absorbed_match`), every measured column of the real
catalog (with `meas_x`, `meas_y` in stamp pixels), and the noiseless-model fluxes at the measured centroid
(`model_f_dXXX`, `model_f_auto`, `model_f_auto_nofill`). The full list is in the docstring of
`src/abckron/inject/run.py`. A trial is scored when it is detected, not preexisting, not an absorbed match,
and has a finite depth (`inject.run.scored_mask`).

## calibrate: `runs/calibrate/vNN`

| file | content |
|---|---|
| `ebmodel.json` | the model: everything `apply` needs (below) |
| `calibration.json` | `rules` (constants of the calibration rules), `growth_norm`, `zeta_k_crit` (value, percentile, number of isolated injections, `sparse` below 1,000, percentiles; a diagnostic when the config fixes the value), `zeta_k_crit_used`, `kernel` (mode, source, cell forms, mixture moments, tail test with per-cell observed and predicted P(w > 3) and P(w > 10), binomial sigma, z, the number of tested cells and the verdict keep, refit or untested; for a fit `fit_cells` with n, widened and sparse per cell), `beta` (rule, value, `beta_err`, `lgdep_span_dex`, `narrow_depth_range`, per-bin table), `prior` (rows, Kron-used rows, grid, cells with Kron-used n_eff below 5 and 20, and `fit`: iterations, tol_gap, start_floor, the final duality gap's median and maximum and the cells above 1e-3), `f_err` (classes, values, counts, fallback classes, R sets), `pulls_calibration_R` (coverage with f_err on the calibration R sets) |
| `error_kernel.json` | the kernel before the K5m conversion, in abckron format with its source; usable as `--kernel frozen:PATH` for another field |
| `kernel_residuals.fits` | with G sets: `trial`, `block`, `kind`, `re_arcsec`, `w`, `snr_u`, `env`, `r_kron`, `size`, `zeta`, `sys_ratio`, `ok` (rows used by the fit and the tail test) |

### The model file (format `ebkron.EBModel/2`, `ebkron.EBModel/3` with the lookup)

One JSON with `format`, `constants` (method constants; must equal the code's on load), `config` (resolved)
and `config_sha256` (checked on load), `zeta_k_crit`, `beta`, `f_err` (four classes), `growth` (r, EE, norm,
PSF SHA-256), `noise` (the noise model), `kernel` (as used: K5m cells converted), `prior` (c grid, centers,
g, cell widths, n_eff and Kron-used n_eff) and `provenance` (code versions, date, command, input files with
SHA-256, design and seed of the injection sets, and under `calibration` the calibrated values with
`zeta_n_isolated`, `kernel_tail_test` (verdict, cells tested, max |z|), `kernel_sparse_cells` (fit),
`beta_err` and `f_err_fallback`). An `EBModel/3` file adds `lookup`: feature names, k, local-linear switch, feature
scales, the training features, log10 c and weights of the R injections (base64 float32) and the 99th-percentile reach. `abckron info` prints a summary, with the f_err classes that kept 1 marked. Loading fails if the format, the constants,
the c grid or the config hash differ. A model is applied to any table with the measured input columns;
nothing else is read.

## validate: `runs/validate/vNN`

| file | content |
|---|---|
| `validation.json` | `in_sample` and `calibration_overlap` (sets that a model was calibrated on; only with `--allow-calibration-sets`), `models` (paths, SHA-256, method), `sets` (name, design, scored rows, closure weights used), `definitions`, `scores` (per estimator: the model(s), `psf` = u, and the references `ideal`, `ideal_tc`, `ref_true` at three apertures; each pooled, G, R and pooled on true S/N, with the keys of `score_totals`), `pulls` (within 1 and 2 sigma, median pull per group), `summary` (the lines of the log and README: G, R and pooled rates per model, paired differences), and for two models `paired` (`n_blocks`, block-bootstrap differences with 95% intervals, NaN with fewer than 8 sky blocks, and threshold-crossing counts) |
| `binned.ecsv` | per estimator, set kind (pooled, G, R), S/N axis (catalog, true), class group and S/N bin: n, weight, 4x, 2xB, 2xF, median dm, MAD0 |

Rate keys: `b4_5`, `b2_5`, `f2_5`, `b4_20`, `b2_20`, `f2_20` (4x, 2x bright, 2x faint at S/N >= 5 and
20), the same with `_ext_` (intermediate and large) and `_pc_` (point and compact), per-bin `b2_bin{lo}`,
`f2_bin{lo}`, `med_bin{lo}`, `nmad_bin{lo}`, `mad0_bin{lo}`, `w_bin{lo}`, and `n_wild_5` (unweighted 4x count).

## apply: `runs/apply/vNN/totals.fits` (or `abckron apply --out`)

One row per catalog row, in the catalog's order, with `det_id`, `cat_id`, `x`, `y`, `selected` copied when
present (`abckron apply --keep a,b` chooses the columns, `--keep ''` none). `abckron apply --out T.fits` also
writes `T.fits.manifest.json` (command, date, path and SHA-256 of model, catalog and output, software
versions, flag counts).

v4.0 (estimator "lookup", the default) writes only these columns:

| column | unit | meaning |
|---|---|---|
| `total`, `total_err` | nJy | u x c_50, and u x half the 16-84% range of c with F_SYS on u in quadrature |
| `c_16`, `c_50`, `c_84` | | weighted percentiles of c = true / u over the 100 nearest R injections (local-linear corrected) |
| `u`, `su` | nJy | point-source total in the reference aperture and its noise |
| `flag_lookup_sparse` | | the 100th neighbor lies beyond the training rows' 99th-percentile reach (about 1% of rows) |
| `flag_depth` | | depth < 0.3 or not finite (input check) |

With `[method] estimator = "eb"` (v2.1-v2.1.2):

| column | unit | meaning |
|---|---|---|
| `total`, `total_err` | nJy | posterior mean of T = c s and its error (posterior sd times f_err of the class) |
| `c_mean`, `c_16`, `c_50`, `c_84` | | posterior mean and quantiles of c = total / point-source total |
| `u`, `su` | nJy | point-source total in the reference aperture and its noise |
| `m_u` | mag | conditioning magnitude of the prior |
| `lg_area` | log10 px | conditioning area (A_iso, or A' for isodep) |
| `aper_idx`, `env` | | reference aperture index, kernel environment class |
| `flag_kron_dropped` | | Kron measurement not used (switch, halo guard or non-finite) |
| `flag_crowded` | | crowding rule of the switch fired (at any S/N) |
| `flag_halo`, `zown_u` | | halo guard and its ratio zown / u |
| `flag_kron_masked` | | d_seg < 2.5 px or Kron masked fraction >= 0.5 |
| `flag_depth` | | depth < 0.3 or not finite |
| `prior_n_eff`, `flag_prior_sparse` | | Kron-used n_eff of the prior, interpolated bilinearly in (m_u, lg A) between the four surrounding cells (continuous); `flag_prior_sparse` where it is below 5 (with the nearest cell's n_eff instead, the flag would differ for 3 of 20,703 MINERVA rows) |

Table metadata: `ABCKRON` (package version), `MODELSHA`, `CFGSHA`, `METHOD`, `FIELD`, `CATALOG`, `CATSHA`.
Totals of a row do not depend on the other rows (chunked evaluation gives identical numbers).

A row with a non-finite input gets NaN in `total`, `total_err`, `c_mean` and the c quantiles (not the lowest
grid value). A non-finite `depth` does so only without a depth floor (v2.1); with `[method] depth_floor` > 0
(v2.1.1, v3) it takes the floor, as the review's v3 implementation, and keeps a finite total with
`flag_depth` set.

## report: `runs/report/vNN/index.html` (and next to every `apply` output)

The diagnostic report, written by default: `abckron apply` writes it to `OUT_report/` (`--no-report` skips it),
`run_apply` and `catalog_totals(report_dir=...)` to the directory given, `run-all` as its last step (with the R
validation set), and `abckron report -c CFG --model M --measured T [--sets S ...]` on demand. One page
(`index.html`) with PNG figures:

- tot_cor = total / color-aperture flux against the color-aperture S/N on the real catalog, for ABC-Kron and for the
  aperpy v1.2 rule on the same measurements, with the percentage of sources with tot_cor > 5 (> 10) per S/N bin
  (5-7, 7-10, 10-20, >= 20);
- with injection sets: the percentages of injections whose total is more than 4x or 2x too bright, or 2x too faint,
  at catalog S/N >= 7 and >= 20 and per S/N bin, with the median estimated / true flux of compact and extended
  injections; the median estimated / true flux of extended injections at true S/N 6-24 against true r_e; and the
  accepted injections of four example injections. Use validation sets: the lookup's own R set scores in-sample.

## run-all: `runs/run-all/vNN`

`state.json` (config SHA-256, every invocation's command, and per step the status `done`, `given`,
`skipped` or `running`, its run directory and product), `README.md` (a table of the steps and products) and
`run-all.log`. The steps' own run directories hold their products and records as above.

## plot-prior

`abckron plot-prior --model M --out atlas.png [--real measured.fits]` draws six panels: prior median of c and
the 16-84% width on the prior's (m_u, lg A) grid with real-catalog density contours, hatching where the
Kron-used n_eff is below 20 and crosses on cells where at least a quarter of the real sources are
Kron-masked; g(c | m) with its median and 16-84% range; median and range of c against m at fixed areas; the
prior CDF at m_u = 27; and the Kron-used n_eff. `--compare M2 --out cmp.png` draws the median maps of two
models and log10 of their ratio on the common cells where both have Kron-used n_eff >= 20.
