# EB-Kron: the empirical-Bayes estimator (estimator "eb")

This page describes the EB-Kron empirical-Bayes estimator (method versions v2.1-v2.1.2), selected with
`[method] estimator = "eb"`. The default estimator is ABC-Kron (`docs/method.md`).

EB-Kron gives the total flux of every source in an aperpy-style JWST catalog as the posterior mean of a
simple measurement model. Two PSF-corrected totals are measured on the Kron image: a point-source total
in a small reference aperture and a Kron total. Their ratio is the unknown c of each source, and a prior on
c, fitted to the real catalog itself, sets how far a noisy or contaminated Kron measurement is trusted.

The numbers below come from the MINERVA UDS study that developed the method; each finding is stated here
with its number, so this page is complete without the study. The pointers "REVIEW n" (sections of the
study's internal review), the bug labels B2-B8 and the M labels of the known limitations are provenance for
the study's records only. Rates are percentages of weighted development injections (three G and three R
sets of 12,000 trials, R sets closure-weighted); 4x = 4 times too bright, 2xB and 2xF = 2 times too bright
and too faint, at catalog S/N >= 5 or >= 20.

## 1. Measurements (per source)

All fluxes are in the image unit (nJy for `zeropoint_ab = 31.4`); radii are in pixels.

- **Reference aperture.** A = min(use_aper, D048): `use_aper` is aperpy's SUPER aperture, the largest
  diameter below the isophotal diameter 2 sqrt(tnpix / pi) (index 0 if none), capped at
  `[method] max_aper_idx` (2 = D048). Removing the D048 cap raises 2xF at S/N >= 20 by 0.40 (REVIEW 2,
  "not simplifiable").
- **Point-source total** u = F_A / EE(r_A) with F_A the circular flux on the Kron image (centered at the
  detection centroid, invalid pixels masked, no segment mask) and EE the centered growth curve of the
  matched PSF. EE is normalized to the release's encircled-energy convention: `ee_norm = "floors"` fits
  one factor to the release's point-source floors 1/EE (MINERVA 0.95942, package plan R11). Truth
  references in validation divide by the same factor.
- **Noise of u.** su = sigma(r_A) depth_eff / EE(r_A), with sigma(r) from the empty-aperture noise model
  (correlated noise measured in source-free apertures, `abckron noise`) and depth the local median Kron-image
  error within 10 px over the image's reference error. depth_eff = max(depth, `depth_floor`): 30 MINERVA
  sources have depth near 0 (12 with su <= 1e-6, one with S/N 1.4e16), which were never switched and
  carried only the 1% systematic (B2, REVIEW 3.1); v3 and v2.1.1 floor depth at 0.3.
- **Kron total** v = F_K / EE(R_K): F_K is the flux in the Kron ellipse with the other segments masked and
  no fill of the masked area (`nofill = true`), R_K the circularized Kron radius (NaN to 2.5 px, clipped at
  1 px). v2.1 floors the Kron measurement at the D020 circle (`kron_floor_pix = 2.5`); removing the floor
  changes one injection (REVIEW 2) and v3 drops it. sv = sigma(R_K) depth_eff sqrt(1 - m) / EE(R_K) with m
  the masked fraction (clipped at 0.8), and rho, the correlation of the two noise terms, comes from the
  nested-aperture correlation matrix of the noise model.
- **Conditioning magnitude** m_u = zeropoint - 2.5 lg max(u, 0.5 su), the magnitude of the point-source
  total, not of the final total (REVIEW 6).

## 2. Likelihood

The model is E[u] = s and E[v] = c s:

    u = s + e_u,   v = c s + b e_u + k0 w + f_v v eps,

with b = rho sv / su, k0 = sv sqrt(1 - rho^2), w the Kron residual in noise units drawn from the error
kernel of the source's cell, and f_u, f_v fractional systematics (`[method] f_sys`). With a flat prior on s
the integral over s is closed (`model.log_likelihood`); a brute-force integration agrees to 3e-11 in log L
(REVIEW 8.2, test `tests/test_likelihood.py`). For a unit Gaussian kernel and f_sys = 0 it is the
bivariate-normal marginal of v - c u.

F_SYS (v2.1: 1% on u, 2% on v) changes no 4x outcome and lowers 2xF slightly when removed; v3 sets it to 0
and calibrates the errors empirically instead (REVIEW 2, `fsys_0`).

A dropped Kron measurement (switch, halo guard, non-finite Kron flux) is a flat likelihood in c: v = u,
sv = 1e6 su, rho = 0. Setting rho = 0 matters: with rho kept, the copy of u would count as a second
measurement (B3, unit test in `tests/test_inputs.py`). The total of such a source is u times the prior
mean of c in its cell.

## 3. Error kernel

The Kron residual w is not Gaussian: neighbors add light to the Kron ellipse. The kernel is a Gaussian
mixture sum_j pi_j N(mu_j, s_j^2) in each (environment, Kron size) cell.

- **Environment** (`inputs.env_class`): 2, crowded, if the Kron masked fraction is >= 0.05, the nearest
  detection is within 1.5 R_K, or zeta_K > `zeta_k_crit`; 0, isolated, if the masked fraction is < 1e-3 and
  the nearest detection is beyond 3 R_K; 1 otherwise. zeta_K is the one-sided light per pixel in the annulus
  R_K..2 R_K outside all segments, in Kron-noise units. Dropping the environment classes raises 2xF at
  S/N >= 5 by 2.63, dropping zeta_K from them by 0.72 (REVIEW 2).
- **zeta_k_crit** is the 99th percentile of zeta_K over isolated G injections (masked fraction < 1e-3,
  nearest detection beyond 5 R_K): MINERVA 1.8938 from the study's 1,430 isolated TRAIN-block injections (`calibrate.calibrate_zeta_k_crit`,
  reproduced exactly by `tests/test_calibrate.py`).
- **Size classes** by R_K: < 8, 8-16 and > 16 px (`[kernel] size_edges_pix`).
- **Fit** (`model.fit_kernel`, port of the study's `eb.fit_kernel`): three-component EM per cell on the
  conditional residuals w = ((v - v_model) - b (u - u_model)) / k0 of G injections against their
  noiseless models; cells with fewer than 100 residuals are widened to adjacent size classes. Refitting the
  study's residual file reproduces the frozen MINERVA kernel to 4e-14.
- **K5m (v3).** In the isolated and mild classes the three-component mixture is replaced by one Gaussian
  with the mixture's mean and sd (`kernel.with_gaussian_moments`; 2 numbers per cell instead of 8). This
  lowers 2xF at S/N >= 5 by 0.555 +- 0.061 (R: 0.159 +- 0.034) with no bright cost in any S/N bin
  (REVIEW 2, 8.2 item 4). The crowded-class mixture stays: a moment-matched Gaussian there loses 4x control
  at S/N >= 20 (K6, REVIEW 2). A unit Gaussian in place of the calibrated means is rejected (K5, REVIEW 3.3).
- **Frozen kernel and the tail test.** The MINERVA kernel was fitted with inputs that differ slightly from
  the apply step (no Kron floor, the injection match before the matching fix; B6), so it ships as "frozen".
  For a new field, `abckron calibrate` compares per cell the observed tail fractions P(w > 3) and P(w > 10)
  of the field's G residuals with the kernel's, with binomial errors; any |z| > 3 gives the verdict
  "refit" (REVIEW 4.4). On the TRAIN blocks of the three MINERVA development G sets (v3 inputs) the frozen
  kernel passes (max |z| 2.4).

## 4. Kron-free switch (crowding)

Below u/su = 20 the Kron measurement of a crowded source is dropped. v2.1 uses three rules (another segment
within 8 px, `d_seg`; one-sided annulus light around the isophote above 1.91 in D070 noise units,
`zamp_iso`; masked fraction of the 2 r_iso circle >= 0.05, `mfrac_iso2`). v3 keeps the d_seg rule alone:
4x at S/N >= 5 +0.010 (paired error 0.006), 2xF at S/N >= 5 -0.16 (REVIEW 2, `rule_dseg`; the weakest-
supported simplification). The switch itself is needed: without it 4x at S/N >= 5 rises by 0.056 and n4x
from 56 to 73 (REVIEW 2).

## 5. Halo guard

A source whose segment absorbed one-sided light has a large own-segment dipole `zown` (light beyond
max(r_A, 2.5 px) on one side). If zown / u > 0.53 (v2.1.2: 0.5), with u from the uncapped `use_aper`, the Kron measurement
is dropped at any S/N and the reference aperture and the prior area are capped at the D070 circle. Without
the guard 4x at S/N >= 20 goes from 0.228 to 0.538 (REVIEW 2). The denominator must be the uncapped u: with
the capped u, 43 of the 81 real MINERVA flags change. The area cap is applied to A_iso before the depth
rescaling in every version (tnpix capped at the D070 circle, 240 px). v3 caps lg A' at the same circle again
after the rescaling (`halo_area_cap = "after_rescale"`), which removes one of the new 4x outliers of the
rescaling (REVIEW 4.1). This two-step cap is the implementation that was scored (the review's `v3_method.py`);
the review's summary (REVIEW 8.2 item 6) mentions only the cap after the rescaling, which would give halo
rows at depth_eff 0.43-0.98 lg A' up to 0.19 dex larger and totals up to 0.27 mag (median 0.15 mag)
brighter for 41 of the 81 MINERVA halo rows.

## 6. Prior

g(c | m_u, lg A) is a nonparametric maximum-likelihood estimate (NPMLE; Kiefer and Wolfowitz 1956, Laird
1978) on a fixed grid of 160 c values log-spaced on 0.5-60, fitted by EM to the real catalog in Gaussian
cells of 0.4 mag and 0.15 dex around grid centers (MINERVA m 19.0-31.5 step 0.5, lg A 0.5-3.75 step 0.25).
It deconvolves the measurement noise, so it is not trained on injections; this is EB-Kron's main robustness
advantage over injection-trained estimators (REVIEW 4.3). Parametric priors (per-cell log-t, lognormal)
and closed-form shrinkage cost faint failures (REVIEW 1.2, 2). With a flat prior 4x at S/N >= 5 is 10.15%.

- **Area.** v2.1 conditions on A_iso, the detection segment's pixel count. A_iso at fixed m is 0.20-0.35 dex
  larger in the deep half of MINERVA, so deep and shallow priors differ by 0.20-0.25 mag in E[c] (M2,
  REVIEW 4.1). v3 conditions on A' = A_iso depth_eff^beta; with beta = 0.528 the deep-shallow difference
  falls to 0.04 mag at m < 27 and 2xF at S/N >= 20 drops by 0.67 +- 0.14, at small bright costs (2xB at
  S/N >= 5 +0.045 +- 0.018).
- **beta** comes from the real catalog only (`[prior] beta_fit`). `region_ratio` (MINERVA, whose depth map
  is bimodal): in 0.5 mag bins of m_u (22.75-26.75, S/N >= 5) the deep-minus-shallow difference of median
  lg A_iso over the difference of median lg depth, median over bins; it gives 0.528143289615492 exactly.
  `binned_slope` (new fields): lg A_iso minus the median of its magnitude bin, median per quantile bin of
  lg depth_eff, beta = minus the weighted slope; MINERVA 0.558 (the review's variant with other bins 0.57).
  beta is not sharply defined (0.42-0.73 across magnitude bins, REVIEW 4.1); 0.53 is conservative.
- **EM start and flat rows (B7).** v2.1 starts every cell from the uniform g and fits all rows. A cell whose
  rows all have a flat likelihood (Kron dropped) then stays at the start, E[c] = 12.5. v3 and v2.1.1 fit on
  Kron-used rows only and start each cell from the magnitude-marginal g(c | m) of its row, so such a cell
  ends at g(c | m). The start is floored at 1e-12: the review's implementation used no floor and produced
  37 NaN cells and 12 NaN real totals on MINERVA; with the floor every cell is finite and the other totals
  agree with the review within 0.0045 mag (`tests/test_v3_reference.py`).
- **Iterations.** 250 EM iterations per cell; 1000 or 2000 give identical rates (REVIEW 2). `tol_gap`
  stops a cell once the NPMLE duality gap max_c D(c) - 1 (a bound on the log-likelihood shortfall from the
  NPMLE) is below the given value. The final gap of every cell is computed in any case and logged (median,
  maximum, cells above 1e-3) and stored in `calibration.json`; on MINERVA v3, 122 of 364 cells end above 1e-3
  after 250 iterations, and stopping at 1e-3 changes no total by more than 0.001 mag.
- **Coverage (B8).** n_eff, the effective number of Kron-used catalog rows behind each cell, is stored in
  the model; `flag_prior_sparse` marks sources at cells with Kron-used n_eff < 5 (interpolated bilinearly
  between cells), and the prior atlas hatches cells below 20. The Kron-used rows counted are those above the
  cell's weight cut (1e-3 of the largest weight) among all rows. The v3 EM itself takes the cut among the
  Kron-used rows; that rule is not used for coverage on purpose: n_eff does not depend on the scale of the
  weights, so in a cell dominated by Kron-dropped rows Kron-used rows many kernel widths away would count
  fully (MINERVA cell m 30.0, lg A' 2.50: 13.8 instead of 0). On the 20,703 MINERVA rows both rules flag the
  same 8 sources.
- **Grid for a new field.** `mag_centers = "auto"` covers the 0.1-99.9 percentiles of m_u (step 0.5);
  bright cluster members fall above MINERVA's m = 19 (REVIEW 4.5).

## 7. Posterior and errors

The total is the posterior mean of T = c s over the c grid and the kernel components; c_16, c_50, c_84 are
quantiles of the posterior of c. The posterior mean is kept: the median gives fewer 2xB but more 2xF and 4x
(REVIEW 2).

total_err is the posterior standard deviation times f_err of the source's error class (env 0, env 1, env 2
with the Kron measurement used, Kron dropped). The raw posterior errors are not calibrated (point+compact
53.0% within 1 sigma and 84.6% within 2 sigma at S/N >= 5, extended sources worse; M4, REVIEW 3.2). f_err is
the 68th percentile of |pull| per class over closure-weighted R injections at catalog S/N >= 5 (REVIEW 8.2
item 8); MINERVA v3: 1.635, 1.919, 2.569, 1.586 (reproduced exactly). The pre-registered amendment notes that
this definition over-covers point and compact sources (78% within 1 sigma); errors are therefore reported
per class and should be checked on the field's own validation sets.

## 8. Outputs and flags

`total`, `total_err`, `c_mean`, `c_16`, `c_50`, `c_84`, `u`, `su`, `m_u`, `lg_area` (the conditioning area,
lg A' for isodep), `aper_idx`, `env`, and the flags `flag_kron_dropped`, `flag_crowded` (crowding rule at any
S/N), `flag_halo` with `zown_u`, `flag_kron_masked` (d_seg < 2.5 px or Kron masked fraction >= 0.5; M1),
`flag_depth` (depth < 0.3), `flag_prior_sparse` with `prior_n_eff`. Publish the totals with these flags
(REVIEW 8.2 item 9).

## 9. Method versions

| | v2.1 | v2.1.1 | v2.1.2 | v3 |
|---|---|---|---|---|
| status | golden reference (frozen v04 numbers) | MINERVA model of record (2026-12-06) | **default** (2026-12-08) | optional; failed the pre-registered bright-side criteria on G5/R5 |
| crowding rules | d_seg, zeta_iso, mfrac_iso2 | same | same | d_seg |
| Kron-free switch | below u/su = 20 | below u/su = 20 | **every S/N** | below u/su = 20 |
| isolated kernel class | nearest detection > 3 R_K | > 3 R_K | **> 2 R_K** | > 3 R_K |
| halo guard | zown / u > 0.53 | 0.53 | **0.5** | 0.53 |
| Kron floor | D020 | D020 | D020 | none |
| F_SYS | 1%, 2% | 1%, 2% | 1%, 2% | 0 |
| depth floor | none | 0.3 | 0.3 | 0.3 |
| prior area | A_iso | A_iso | A_iso | A' = A_iso depth_eff^0.528 |
| EM | uniform start, all rows | magnitude-marginal start, Kron-used rows | same as v2.1.1 | same as v2.1.1 |
| kernel | frozen MINERVA | frozen MINERVA | fitted on the field's G injections | frozen MINERVA |
| kernel env 0/1 | mixture | mixture | mixture | Gaussian moments (K5m) |
| errors | posterior sd | f_err per class | f_err per class | f_err per class |
| measured columns | 17 | 17 | 17 | 15 (no zamp_iso, mfrac_iso2) |

v2.1.2 was chosen on the too-bright rates (study v06 `bright`, four fields): with the switch at every S/N, 2x too
bright at catalog S/N >= 20 on the realistic R sets fell from 34, 43, 27, 34% to 26, 16, 23, 23% of aperpy v1.2's
rate (MINERVA LW, F444W, UNCOVER, GLIMPSE) for +0.3 to +0.8 points of 2x too faint; the S/N 20 limit (v02) had been
set for crowded bright point sources, which are 3-5% of the crowded sources above S/N 20 and are not hurt on
average. The 2 R_K isolated class changed no rate. Confirmed on fresh R sets of 96,000 trials per field (study
v06 `decisive`): over the four fields 4x too bright at S/N >= 7 fell from 0.51 to 0.37% (aperpy v1.2: 3.74%),
2x too bright from 2.42 to 2.08% (11.24%), 4x at S/N >= 20 from 0.43 to 0.22%; 2x too faint rose from 2.21 to 2.68%.

How a change is judged (2026-12-08): too-bright failures first (4x and 2x too bright, catalog S/N >= 7 and >= 20),
on the realistic R sets, in absolute rates and in percent of aperpy v1.2's; also on the sources the change acts on;
2x too faint second. A component stays only if removing it costs on that metric (complexity must pay); robustness
elements (D020 floor, D048 cap, F_SYS, depth floor, halo guard) stay without a simulated gain.

Always on in every version (no v2.1 number changes): B3 (rho = 0 for a dropped Kron flux), B5 (aperture
index capped directly, every config key read), B4 (injection block ids unique for any image width), B8
(Kron-used n_eff).

The v3 components were each tested alone; together on the development sets v3 gave 2xF at S/N >= 5 of 9.60
(v2.1 10.76) and at S/N >= 20 2.28 (3.14), with n4x 63 (56) and two 4x outliers among halo-flagged sources.
On the fresh held-out sets G5/R5 (study report v05 Section 5; decision rule written before scoring in the
study's runs/v05/v3/PREREGISTRATION.md) v3 kept its faint-side gain (pooled 2xF at S/N >= 5 -1.16 points, 95%
[-1.38, -0.95]) but failed the wild-outlier and bright criteria (pooled 4x at S/N >= 20 upper bound +0.08
against +0.05, one halo-flagged 4x, R 2xB of point and compact sources +0.21); v3 without the depth-rescaled
area failed one bright criterion (one compact source at S/N 7-10 crossing 2x). **v2.1.1 is therefore the
default.** Its totals equal v2.1's except for depth-floored and sparse-cell rows (MINERVA real catalog: 3 of
20,703 change by more than 0.1 mag); its errors are scaled per class (f_err 1.585, 1.721, 2.259, 1.559 for
env 0, env 1, env 2 Kron used, Kron dropped), which gives point and compact sources 78-79% within 1 sigma and
96-98% within 2 sigma on the held-out R sets, and extended sources 56-58% and 85-87% (raw v2.1: 53% and 85%
for point and compact sources). The per-class f_err cannot fix the extended sources' bias; publish c_16/c_84.
Model of record: `products/minerva-uds-lw/v211/ebmodel_v211.json` (gitignored; rebuild with `abckron
build-model -c configs/minerva_uds_lw_v211.toml` from the study's runs/v05/v211 prior and f_err).

## 10. Known limitations

- **Masked Kron light (M1).** The no-fill Kron flux of a source within about 2.5 px of another segment loses
  its own light under the neighbor's segment; at S/N >= 20 these sources have 2xF of 19.5%. They are flagged
  (`flag_kron_masked`); a masked-light term is future work.
- **No deboosting (M3).** EB-Kron deconvolves c, not s: the Eddington bias of the flux at S/N 4-5 equals that
  of an aperture flux. Number counts and luminosity functions need the injection transfer matrix.
- **Point sources (M5).** They get the galaxy population's c: point-source 2xB at S/N 5-7 is 10.6% against
  3.6% for the achievable aperture reference. For stars, LRDs and AGN use u or a compact prior.
- **Estimand (M6).** At S/N >= 50 the posterior tracks the noiseless no-fill Kron flux in the measured
  ellipse; large galaxies at S/N >= 100 are 0.13 mag faint, half of it from the no-fill choice.
- **Switched and halo-flagged sources (M7)** take the population prior: 12.3% of the S/N >= 5 weight.
- **Injection population (REVIEW 4.3).** The kernel, zeta_k_crit and f_err are injection-calibrated and
  inherit the simulator (Sersic profiles at random positions); neither G nor R covers m < 21 with lg A > 4.2.

## 11. Validation definitions

`abckron validate` scores totals as the review's `common_review.score_totals`: dm = -2.5 lg(total / t_ref)
with t_ref = true total / EE norm, non-positive totals count as 2x too faint, S/N is the catalog S/N
(uncapped use_aper), G sets have unit weights and R sets closure weights. It also reports MAD0 = 1.4826
median |dm| and the median dm per class and S/N bin, on catalog and true S/N, G and R separately, pull
coverage, and two aperture references (REVIEW 5): ideal_tc = F_A(measured centroid) T / F_model(A, true
position), the achievable reference, and ref_true = F_noisy(A, true position) T / F_model(A, true
position), the oracle. The old 'noise floor' (exact correction at the measured centroid) is biased bright
(B1) and is reported only for comparison. Two models are compared with a paired block bootstrap (sky blocks
resampled jointly across sets) and paired threshold-crossing counts.
