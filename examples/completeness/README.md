# Completeness and magnitude transfer for luminosity functions

Completeness and flux errors of faint galaxies are usually measured by adding artificial sources to blank noise or
to a few positions in the image. ABC-Kron's injections are placed everywhere in the real images and measured with the
same detection and photometry as the catalog. They therefore include blending, boosting by neighbors and the
correlated noise of the mosaic, to which the faint end of a steep luminosity function is most sensitive. On the
PRIMER-UDS example, for compact sources (median r_e 0.08" at 27 mag, as expected at z = 10):

- Blending: completeness reaches only about 97% for bright sources. The remaining 3% are merged with, or absorbed
  by, a neighbor. Simulations in blank noise give 100%.
- Boosting by neighbors and noise: a 28.0 mag source is measured more than 0.75 mag too bright in 20% of the cases
  with the SExtractor Kron total and in 5.2% with ABC-Kron, because neighbor light falls into the Kron aperture or
  noise enlarges the Kron radius. Blank-noise simulations contain neither, and miss this tail, to which a steep LF
  is most sensitive.
- Correlated noise and background: the injections include the drizzle-correlated noise and the background residuals
  of the mosaic.

The injections of `abckron run` give, for any assumed population of sizes and magnitudes:

- the completeness C(m_true, depth): the fraction of injected sources that are detected (not pre-existing, not
  absorbed by a brighter source) with S/N >= 5 (or another cut) in the catalog color aperture, per bin of true total
  magnitude and of the local depth at the injected position. The local depth factor is the median noise of the error
  image within 10 pixels divided by its median over the image (1: median depth; 2: twice the noise); the tables and
  figures also give it as the 5-sigma point-source depth in the 0.20" aperture, m5 = m5(1) - 2.5 log10(factor), with
  m5(1) from the noise model (28.88 AB for the PRIMER-UDS section, 29.26 AB for MINERVA UDS LW);
- the magnitude transfer P(m_obs | m_true): the median and 16-84% range of m_obs - m_true of those sources, for
  SExtractor Kron and for ABC-Kron, per bin of true magnitude, and of m_true - m_obs per bin of observed magnitude;
- the observed magnitude distribution of a model luminosity function, by reweighting the injections
  (`InjectionSample.observed_fraction`).

## Completeness and magnitude transfer in the PRIMER-UDS section

All figures: the PRIMER-UDS example section (`illustrate.py`), S/N >= 5 in the color aperture.

![completeness against true magnitude and size](images/completeness_grid.png)

*Completeness of the extended injections per true magnitude and true half-light radius (cells with at least 20
injections), with the 50% and 90% contours, the field's fitted sizes and the z = 10 relation of `uv_lf_highz.py`.
Right: point sources. At fixed magnitude, larger galaxies have lower surface brightness and are
incomplete at brighter magnitudes, so the size relation assumed for a sample sets its completeness as much as the
depth does.*

![completeness curves](images/completeness_curves.png)

*Left: completeness at fixed size. Right: for the z = 10 size relation, over the whole section and for the deepest,
middle and shallowest third of the injections, labeled by their local 5-sigma point-source depth.*

![transfer matrix](images/transfer_matrix.png)

*P(m_obs, detected | m_true) of the injections with the z = 10 size relation, for SExtractor Kron and ABC-Kron (log
scale; each column sums to the completeness; dotted: m_obs = m_true). The tail above the diagonal is boosting by neighbors and noise; it is several times
stronger for SExtractor Kron. Near the limit the detected sources are those scattered bright (Eddington bias of a
S/N-selected sample).*

![forward model](images/forward_model.png)

*A Schechter LF (m* = 26.5, alpha = -2) in true magnitude, multiplied by the completeness alone (dashed), and
forward-modeled with completeness and scatter into observed magnitudes for both estimators (steps).*

## Detection only

The completeness of `abckron.completeness` covers the detection and the total-flux measurement in the detection
images. The photometric-redshift selection is modeled separately by `abckron.selection`, which gives the injected
sources fluxes in every band ("The photo-z selection function" below). Lensed fields (UNCOVER, GLIMPSE) need
source-plane sizes and magnification maps, which are not modeled here.

## Size and magnitude priors

The R injections are drawn with log-normal sizes around a median r_e of 0.15" at 27 mag (r_e ~ L^0.25, 0.35 dex) and
counts rising as 10^(0.25 m). Importance weights turn them into the population of interest:

| option of `abckron completeness` | meaning | default |
|---|---|---|
| `--re27` | median r_e at 27 mag (arcsec) | the field's fitted sizes |
| `--re-l-power` | beta of r_e ~ L^beta | 0.25 |
| `--sigma-dex` | log-normal width of r_e at fixed magnitude | 0.25 |
| `--point-frac` | fraction of unresolved sources | 0.1 |
| `--lf` | magnitude distribution, `schechter:M_STAR,ALPHA` or `dpl:M_STAR,ALPHA,BETA` (apparent AB) | the injections' |
| `--snr` | S/N cut in the color aperture | 5 |

A relation r_e = R0 (L / L0)^beta in kpc at redshift z becomes, with m0 = M0 + DM(z) - 2.5 log10(1 + z),

    re27 = R0 / (kpc per arcsec at z) x 10^(-0.4 beta (27 - m0))

`uv_lf_highz.py` does this conversion (astropy Planck18).

## Commands

From `examples/primer_uds`, after `abckron run data/cutouts --out primer-uds`:

```bash
abckron completeness -c primer-uds/cutouts.toml --model primer-uds/runs/calibrate/v01/model.json \
    --sets primer-uds/runs/inject/v04/inject_R_s202.fits --measured primer-uds/runs/measure/v01/measured.fits \
    --re27 0.08 --re-l-power 0.25 --sigma-dex 0.25 --point-frac 0.1 --out completeness_z10
```

Use the R validation set (`inject_R_val` in `primer-uds/runs/run-all/v01/state.json`), not the set the model was
calibrated on. The command writes `completeness.ecsv`, `transfer.ecsv`, `completeness.png` and `completeness.json`
(m90, m50 and the fewest effective injections in a 0.25 mag bin with 5-95% completeness, per depth range).

`uv_lf_highz.py` runs the same for a z > 8 UV LF given in physical units (parameters at the top of the script):

```bash
python ../completeness/uv_lf_highz.py primer-uds --out uv_lf_z10
```

With its illustrative parameters (z = 10, r_e = 0.3 kpc at M_UV = -20, beta = 0.25, Schechter M* = -21, alpha = -2)
the median r_e at 27 mag is 0.080", m* = 26.52 AB, and the PRIMER-UDS section is 90% complete at 27.6 and 50% at
28.7 AB (S/N >= 5).

## Using the outputs for a UV luminosity function

1. Forward model (recommended). The completeness and the transfer per true magnitude do not depend on the magnitude
   distribution of the injections. For a trial LF phi(m), the expected observed counts are

       N_obs(m_obs) = A V(z) x integral of phi(m_true) C(m_true) P(m_obs | m_true) dm_true,

   and `InjectionSample.observed_fraction(prior, lf)` evaluates the integral on the injections directly: it is the
   fraction of the injected population (weighted to the size prior and to phi) that is detected and measured in each
   bin of m_obs. The sample is built once (`InjectionSample.from_sets`) and reweighted for every trial LF, so a fit
   costs one histogram per likelihood evaluation. The Eddington bias of a steep exponential bright end follows from
   phi; it needs no separate correction.

   ```python
   from abckron.completeness import InjectionSample, MagnitudeLF, SizePrior
   sample = InjectionSample.from_sets(sets, cfg, model, measured)
   frac = sample.observed_fraction(SizePrior(0.08, 0.25, 0.1, 0.25), MagnitudeLF("schechter", 26.5, -2.0))
   # N_obs per bin = frac["fraction"] x (number of sources of the LF between the injected magnitude limits)
   ```

   For a fit with many likelihood evaluations, precompute the transfer matrix on a fine true-magnitude grid; it does
   not depend on the LF:

   ```python
   T, n_eff = sample.transfer_matrix(prior, true_edges, obs_edges, "abc_kron")   # T[i, j], rows sum to C
   n_obs = n_true @ T          # n_true[i] = A x V x integral of phi over true bin i
   ```

   and maximize the Poisson likelihood of the observed counts per observed bin (Cash statistic). Use the observed
   magnitudes of the same estimator as T, and the injections of the other set for T if the mock or the model was
   built from one of them.

   ![closure test](images/closure.png)

   *Closure test: 200 mock catalogs of about 400 sources, drawn from the validation injections under a Schechter LF
   (m* = 26.5, alpha = -2.0, lines), fitted in observed magnitude with the transfer matrix of the calibration
   injections (blue): median m* 26.63 (scatter 0.42), alpha -1.92 (0.16). The same fits with the completeness alone,
   ignoring the magnitude scatter (red), give m* 27.51 and alpha -1.03.*

2. Quantities binned in observed magnitude (`transfer.ecsv` rows with `binned_in = observed`, V_eff-style
   corrections) depend on the LF: give it with `--lf`.

3. ABC-Kron's totals of individual sources are posterior medians under the field's population. For the LF, use them
   through the forward model (option 1), which uses the transfer measured for ABC-Kron itself, and apply no further
   Eddington correction to them.

## Example: UV luminosity functions at z ~ 6, 7 and 8 of the PRIMER-UDS section

Two estimates of the UV LFs of the 12.9 arcmin^2 section, in the redshift bins 5.5-6.5, 6.5-7.5 and 7.5-8.5:
a short cut that corrects for detection only (`uv_lf_photoz.py`), and the full forward model of the photo-z
selection (`uv_lf_selection.py`).

Common to both:

- Sample: abckron detections on the LW stack (F277W+F356W+F444W) with S/N >= 5 in the color aperture (10,058),
  matched within 0.12" to the DJA PRIMER-UDS v7.2 catalog (8,478 with a redshift). The catalog fraction f (0.88 at
  m_LW = 27.6, 0.77 at 28.1, 0.63 at 28.6, 0.52 at 28.9) enters the completeness.
- UV magnitude: M_UV = m_LW - color - DM(z) + 2.5 log10(1 + z), with the ABC-Kron LW total and the sample's median
  m_LW - m_UV at m_LW < 28 (UV from F115W at z ~ 6, F150W at z ~ 7 and 8). Flat LCDM, H0 = 70, Omega_m = 0.3.
- Completeness and magnitude scatter: the validation injections, weighted to a size prior (r_e = 0.5 kpc at
  M_UV = -20, r_e ~ L^0.25, 0.25 dex scatter, 10% point sources).
- Fit: Schechter function, Poisson likelihood of the counts through the transfer matrix, plus the two brightest
  Bouwens+21 bins as anchors of the bright end, down to the 50% detection-completeness limit (the 0.5 mag M_UV bin
  edge just brighter than it: M_UV = -18.0, -18.5, -19.0 at z ~ 6, 7, 8). Binned points: in section 1, N / (V dM C f)
  per 0.5 mag of M_UV (C the detection completeness, f the catalog fraction, at the bin center); in section 2, counts
  divided by the expected counts of the best fit, times the best fit. Literature in `literature/`.

### 1. Short cut: summed P(z), detection completeness only

```bash
python ../completeness/uv_lf_photoz.py primer-uds --z 6 7 8 --low-z-cut 1 --out uv_lf
```

![UV LFs at z ~ 6, 7 and 8, short cut](images/uvlf_z678.png)

*Top: LFs (filled circles where the completeness C f >= 50%, open below), the forward-model fit and its 68% region,
the anchor bins (squares) and the literature. Bottom: summed P(z) per 0.25 mag of observed LW magnitude, for the
ABC-Kron total (solid black) and the SExtractor Kron total of the same galaxies (dashed), with the best fit (blue),
Bouwens+21 through the same transfer (green) and the intrinsic best fit (gray).*

Counting: each galaxy contributes its probability P(z in bin) from DJA's p(z) (no magnitude prior), not 1 or 0; a
galaxy with P = 0.4 counts 0.4. There is no further correction to these sums: the probability that a galaxy in the
bin has outside the bin is not added back, and the tails of galaxies outside the bin are not removed. For calibrated
p(z) the two cancel on average and the sum estimates the true number; without a prior the p(z) are not calibrated.
Galaxies with z_phot < z_lo - 1 are rejected (their P is set to 0), because many faint lower-redshift galaxies have
a small p(z) tail into the bin. M*, alpha and phi* are free; the fit and the counts below use the observed LW bins
brighter than the limit (m_LW = 28.53, 28.29, 28.31). The expected counts include no photo-z selection, unlike those
of section 2.

| | z ~ 6 | z ~ 7 | z ~ 8 |
|---|---|---|---|
| M_UV limit (50% detection completeness) | -18.0 | -18.5 | -19.0 |
| summed P(z) | 128.9 | 69.9 | 25.8 |
| expected: Bouwens+21 x detection completeness x catalog fraction (no photo-z selection) | 133.4 | 42.8 | 8.7 |
| alpha | -1.58 [-1.86, -1.28] | -1.67 [-2.10, -1.11] | -2.64 [-3.09, -2.14] |
| M*, log phi* (Mpc^-3) | -20.68, -2.94 | -20.64, -3.00 | -20.76, -3.71 |
| Bouwens+21: alpha, M*, log phi* | -1.93, -20.93, -3.29 | -2.06, -21.15, -3.72 | -2.23, -20.93, -4.05 |

Caveats:

- The photo-z completeness and the contamination are not modeled: the summed P(z) includes the p(z) tails of
  lower-redshift galaxies and misses the probability of high-z galaxies outside the bin.
- Above the 50% limit the choice of total and the magnitude scatter change alpha by at most 0.15 at z ~ 6 and 7
  (SExtractor Kron totals with their own transfer: +0.15, -0.03; completeness alone, no scatter: +0.04, -0.08) and
  by up to 0.25 at z ~ 8; the calibration instead of the validation injections changes it by at most 0.1
  (`--diagnostics`).

### 2. Full forward model and photo-z selection

```bash
python ../completeness/uv_lf_selection.py primer-uds --dja-h5 dja/primer-uds-south-grizli-v7.2-fix.eazypy.h5 --out uv_lf_selection
```

`--dja-h5`: DJA's PRIMER-UDS v7.2 `eazypy.h5`, unpacked next to its `templates/` folder.

![UV LFs at z ~ 6, 7 and 8, full photo-z selection](images/uvlf_z678_selection.png)

*Same layout. Top: fit with M* fixed to Bouwens+21 (at z ~ 8 also alpha, fixed to the z ~ 7 fit), to the 50% detection
completeness limit (dash-dotted). Bottom: selected
galaxies per 0.5 mag of observed M_UV (black), the contaminants among them (dashed), the best fit plus contaminants
(blue) and Bouwens+21 through the same selection plus contaminants (green).*

How it is computed:

- Selection, for the data and the injections alike: z_phot in the bin and P(z in bin) >= 0.5, each galaxy counted
  once (DJA's z_phot is z_ml, the p(z) peak without prior).
- Injected photometry: set A has true z uniform in 4.5-9.5 and the SED of a DJA galaxy with 4 <= z_ml < 9.5 and
  LW S/N >= 10; set B has the SED and z_ml of a DJA source with LW S/N >= 15 at the injected magnitude (its z < 4.5
  sources model the lower-redshift population). Every band gets the catalog error of the nearest DJA source and
  Gaussian noise of that error times a factor per band (`--noise tails`): the factor at which set B has the same
  fraction of S/N < -2 as the real detections at observed LW magnitudes 27.5-29.5. The negative S/N tail is noise
  only. The factors are 1.50 (F435W), 1.15 (F814W), 1.40 (F090W), 1.35 (F115W), 1.15 (F150W), 1.15 (F410M), 1.05
  (F850LP) and 1.00 in the other bands. One eazy-py run with DJA's templates and zeropoints, without prior, fits
  all injections (about 23,000 rows) with the catalog errors, as for the data; the fits are cached
  (`simulation.npz`).
- Sample and contaminants: galaxies with true z within 0.5 of the bin belong to the sample; contaminants have true z
  below z_lo - 0.5 or above z_hi + 0.5. They are counted per 0.5 mag of LW magnitude with a migration matrix (the
  fraction of injected galaxies of each true redshift class selected into each class, solved for the true class
  counts by non-negative least squares on the real class counts).
- Transfer matrix: from set A over the window z_lo - 0.5 to z_hi + 0.5, weighted to the size prior and the comoving
  volume, from true M_UV (the rest-UV magnitude of the injected SED, in the NIRCam band nearest rest 1500 A) to the
  observed M_UV of the data (LW total and the sample's median color); the model counts are V_window x T x phi. Fit as
  above, to the observed M_UV bins brighter than the 50% detection completeness limit, with M* fixed to Bouwens+21;
  at z ~ 8 alpha is fixed to the z ~ 7 fit.
- Bouwens+21 expectation: its Schechter parameters interpolated linearly in z between its z ~ 6, 7 and 8 fits (and
  extrapolated), at the redshift of each injection, through the same selection.

Results:

| | z ~ 6 | z ~ 7 | z ~ 8 |
|---|---|---|---|
| M_UV limit (50% detection completeness) | -18.0 | -18.0 | -18.5 |
| raw (selected + contaminants) | 84 | 60 | 18 |
| contaminants | 29.4 | 14.6 | 6.0 |
| selected | 54.6 | 45.4 | 12.0 |
| selected galaxies expected (Bouwens+21 x completeness) | 70.6 | 30.9 | 5.0 |
| ratio, with Poisson and cosmic-variance error | 0.77 +- 0.23 | 1.47 +- 0.49 | 2.4 +- 1.2 |
| photo-z completeness at M_UV = -20.25 / -19.25 / -18.25 | 0.80 / 0.70 / 0.32 | 0.92 / 0.70 / 0.25 | 0.69 / 0.37 / 0.05 |
| alpha | -1.69 [-1.85, -1.53] | -1.96 [-2.14, -1.79] | -1.96, fixed |
| log phi* (Mpc^-3) | -3.26 | -3.52 | -3.90 [-3.99, -3.81] |
| Bouwens+21: alpha, log phi* | -1.93, -3.29 | -2.06, -3.72 | -2.23, -4.05 |

The counts are those brighter than the M_UV limit, where the detection completeness (S/N >= 5, without the photo-z
selection) is at least 50%. The photo-z completeness is the fraction of detected galaxies in the DJA catalog with true
z in the bin that the selection keeps. The error of the ratio adds in quadrature the Poisson error of the raw counts
and the cosmic variance of the section, 24%, 29% and 35% at z ~ 6, 7 and 8 (odyssey `cosmic_variance`, for the
Bouwens+21 density brighter than the limit and Delta z = 1).

- z ~ 6 and 7: the counts are 0.77 and 1.47 times the Bouwens+21 expectation, within 1 sigma; the slopes agree
  (-1.69 and -1.96 against -1.93 and -2.06).
- z ~ 8: 12.0 galaxies after removing contaminants against 5.0 expected, 1.2 sigma above; with alpha fixed to z ~ 7,
  log phi* is -3.90 (Bouwens+21: -4.05).

Caveats:

- Below M_UV ~ -19 the photo-z completeness is under 50% at z ~ 8 (0.37 at -19.25) and falls to 0.25-0.32 at
  M_UV = -18.25 at z ~ 6 and 7: there the F115W and F150W fluxes have S/N 2-3 and the Lyman break is not significant.
  The faint end rests on large corrections.
- The noise factors match the fraction of S/N < -2; the real negative tails are not Gaussian (up to 1.3% of the
  sources at S/N < -3 in F435W, up to 0.3% in F090W).
- Not modeled: brown dwarfs, a Delta chi^2 requirement against the low-redshift solution, and cosmic variance beyond
  the error above.
- Fitter check: on the Bouwens+21 bins alone it returns alpha -1.99, -2.04, -2.13 (published -1.93, -2.06, -2.23).

Diagnostics (completeness, contaminants per LW magnitude, all estimators): `images/uvlf_selection.png`.

Selection function and contamination of the sample (`selection_function/`, written by the same command):

- `selection_function_z{6,7,8}.ecsv`: S(z, M_UV) = P(detected with S/N >= 5, in the DJA catalog, selected | true z,
  true M_UV), on 0.2 x 0.5 mag cells, weighted to the size prior.
- `contamination_z{6,7,8}.ecsv`: P(selected | true z, apparent M_UV) over all redshifts (true z < 4.5 from set B), with
  the apparent M_UV that a galaxy of that LW magnitude has in the sample. Times the number of galaxies of each true z
  it gives the contaminants.

![Selection function and contamination](images/selection_function.png)

*Top: S(z, M_UV) with contours at 0.1, 0.5 and 0.9; solid lines: the bin, dashed: the sample window. Middle:
P(selected | true z, apparent M_UV), log scale. Bottom: the contaminant fraction of the sample per apparent M_UV
(migration solution).*

### 3. Choice of the selection

`selection_scan.py` applies a grid of cuts on P(z < z_lo) and P(z in bin) to the cached simulations, identically to
data and injections:

```bash
python ../completeness/selection_scan.py primer-uds --sims uv_lf_selection uv_lf_selection_catalog_noise --out selection_scan
```

The second simulation (`uv_lf_selection.py --noise catalog`) has the catalog errors as injected noise; the difference
of its contaminants enters the error.

Cells: selected galaxies / contaminants / (selected - contaminants) / (Bouwens+21 x completeness) at M_UV < -19 /
Poisson error of the corrected count.

| cut (all: z_phot in bin) | z ~ 6 | z ~ 7 | z ~ 8 |
|---|---|---|---|
| z_phot in bin only | 146 / 73.1 / 0.75 / 0.17 | 166 / 77.5 / 1.48 / 0.15 | 50 / 36.2 / 1.27 / 0.51 |
| P(z in bin) >= 0.5 (adopted) | 91 / 28.5 / 0.86 / 0.15 | 62 / 14.1 / 1.50 / 0.16 | 18 / 6.2 / 2.35 / 0.36 |
| P(z < z_lo) < 0.16 | 51 / 9.9 / 0.71 / 0.17 | 39 / 5.0 / 1.30 / 0.18 | 11 / 4.6 / 1.57 / 0.52 |
| P(z < z_lo) < 0.16, P(z in bin) >= 0.7 | 48 / 7.8 / 0.82 / 0.17 | 34 / 2.4 / 1.45 / 0.18 | 5 / 3.2 / 0.60 / 1.22 |
| P(z < z_lo) < 0.05 | 36 / 5.5 / 0.68 / 0.20 | 29 / 1.9 / 1.37 / 0.20 | 5 / 3.3 / 0.56 / 1.31 |

![Selection scan](images/selection_scan.png)

*Per redshift bin, against the threshold on P(z < z_lo) (1: no cut), one line per threshold on P(z in bin):
contaminant fraction, photo-z completeness at true m_LW 27.5-28.5, and fractional error of the corrected count.*

The corrected counts are 0.68-0.86 (z ~ 6), 1.30-1.50 (z ~ 7) and 0.56-2.35 (z ~ 8) times Bouwens+21 for all cuts.
P(z in bin) >= 0.5 is adopted because it keeps the largest z ~ 8 sample.

### 4. Lyman-break selection

`uv_lf_lyman_break.py` applies the F090W-dropout criteria of Endsley et al. (2024, JADES, Sec. 2.3) to the DJA
0.5" aperture fluxes of the real detections and to the simulated fluxes of the same injections (the cached run of
section 2), and fits the LF with the same forward model:

```bash
python ../completeness/uv_lf_lyman_break.py primer-uds --sims uv_lf_selection --out uv_lf_lyman_break
```

- Selection: F090W - F115W > 1.5, F115W - F200W < 1.2, F090W - F115W > (F115W - F200W) + 1.5; S/N(F435W) < 2 and
  chi2_opt < 5 over F435W, F606W and F814W (F814W in place of their F775W), both waived if F090W - F115W > 2.5;
  S/N > 5 in at least one and S/N > 3 in at least three NIRCam bands redward of F090W. An F090W flux below 1 sigma
  is replaced by its 1-sigma limit; chi2_opt = sum over the bands of sign(f) (f / sigma)^2.
- M_UV: the ABC-Kron LW total times the F150W / LW-stack flux ratio of the galaxy, at the sample's mean redshift; the
  injections the same, from their measured total and simulated fluxes. True M_UV: the rest-UV magnitude of the
  injected SED.
- Model: V(4.5-9.5) x T x phi, with T from set A (true z 4.5-9.5); phi does not evolve across the window and refers
  to the selection-weighted mean redshift, z = 7.37 (16-84% of the selected: 6.86-7.96).
- Contaminants: the fraction of the set-B injections at true z < 4.5 that the criteria select, per observed LW
  magnitude, times the real detections with DJA z_phot < 4.5 at that magnitude.
- Fit: Schechter, M* fixed to Bouwens+21 at z = 7.37, the two brightest Bouwens+21 z ~ 7 bins as anchors, observed
  bins brighter than the 50% detection limit (M_UV = -18.5).

![Lyman-break LF](images/uvlf_lyman_break.png)

*Left: LF of the F090W dropouts with the literature, the fit and its 68% region. Middle: selected galaxies per 0.5
mag of observed M_UV, the expected contaminants, the best fit and Bouwens+21 (at each redshift) through the same
selection, both plus contaminants. Right: S(z) for three ranges of true M_UV.*

| F090W dropouts, M_UV < -18.5 | |
|---|---|
| selected (raw) | 43 |
| contaminants (true z < 4.5) | 18.2 |
| selected - contaminants | 24.8 |
| expected (Bouwens+21 x completeness) | 15.6 |
| ratio, with Poisson and cosmic-variance (31%) error | 1.59 +- 0.65 |
| alpha (M* = -21.04 fixed) | -1.98 [-2.21, -1.74] |
| log phi* (Mpc^-3) | -3.47 (Bouwens+21 at z = 7.37: -3.89) |

- The contaminants are faint galaxies (m_LW 27-28.5) whose F115W flux is a 4-6 sigma measurement while F090W is
  undetected, many outside the ACS coverage. DJA's photo-z puts 15 of the 43 selected real galaxies at z < 4.5; the
  injections predict 18.2.
- Null test: the S/N of the selected galaxies in F435W, F606W and F814W, where a z > 7 galaxy has no flux, has median
  -0.39, +0.33 and +0.63 in the data; the injections give -0.28, +0.15 and +0.58 for the mixture of true high-z
  galaxies and expected contaminants, and -0.17, -0.04 and +0.05 for the high-z galaxies alone.
- With the catalog errors as injected noise (`--noise catalog` in section 2) the same selection predicts 7.2
  contaminants, and the corrected count is 2.65 times Bouwens+21.
- The z ~ 6 sample of the same paper (F775W dropouts) needs F775W, which PRIMER-UDS lacks. With F814W in its place
  the criteria select mostly z ~ 1 galaxies with a Balmer break between F814W and F090W, and few z ~ 6 galaxies at
  this depth; no z ~ 6 Lyman-break LF is given.

## Coverage

The weights are only as good as the number of injections near the target population. The injections of a bin carry
importance weights w (target population over the injected one); their effective number n_eff = (sum w)^2 / sum w^2
is the number of unweighted injections with the same statistical power, and it is smaller for size priors far from
the injected sizes. `completeness.json` gives the
fewest effective injections n_eff = (sum w)^2 / sum w^2 in a 0.25 mag bin where the completeness is between 5 and
95%; the error of C is sqrt(C (1 - C) / n_eff). For the 192,000 R injections of MINERVA UDS LW, a median r_e of 0.06"
at 27 mag keeps n_eff >= 112 per bin in each third of the injections ordered by local depth (5-sigma point-source
depth 30.1-30.2, 29.0-30.1 and 28.4-29.0 AB; error of C <= 0.02); a median of 0.04" gives n_eff >= 51 (<= 0.035). For priors more compact than about 0.05", inject an R set drawn around smaller sizes
(`[inject.R] re_at_pivot_arcsec`) and pass that set with its configuration.
