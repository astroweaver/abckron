# Completeness and magnitude transfer for luminosity functions

Completeness and flux errors of faint galaxies are usually measured by adding artificial sources to blank noise or
to a few positions in the image. ABC-Kron's injections are placed everywhere in the real images and measured with the
same detection and photometry as the catalog. They therefore include blending, boosting by neighbors and the
correlated noise of the mosaic, to which the faint end of a steep luminosity function is most sensitive. On the
PRIMER-UDS example, for compact sources (median r_e 0.08" at 27 mag, as expected at z = 10):

- Blending: completeness reaches only about 95% for bright sources. The remaining 5% are merged with, or absorbed
  by, a neighbor. Simulations in blank noise give 100%.
- Boosting by neighbors and noise: a 28.0 mag source is measured more than 0.75 mag too bright in 20% of the cases
  with the SExtractor Kron total and in 4.8% with ABC-Kron, because neighbor light falls into the Kron aperture or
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
  m5(1) from the noise model (28.97 AB for the PRIMER-UDS section, 29.26 AB for MINERVA UDS LW);
- the magnitude transfer P(m_obs | m_true): the median and 16-84% range of m_obs - m_true of those sources, for
  SExtractor Kron and for ABC-Kron, per bin of true magnitude, and of m_true - m_obs per bin of observed magnitude;
- the observed magnitude distribution of a model luminosity function, by reweighting the injections
  (`InjectionSample.observed_fraction`).

## Completeness and magnitude transfer in the PRIMER-UDS section

All figures: the PRIMER-UDS example section (`illustrate.py`), S/N >= 5 in the color aperture.

![completeness against true magnitude and size](images/completeness_grid.png)

*Completeness of the extended injections per true magnitude and true half-light radius (cells with at least 20
injections), with the 50% and 90% contours; dashed: the field's fitted sizes; solid: the z = 10 relation of
`uv_lf_highz.py`. Right: point sources. At fixed magnitude, larger galaxies have lower surface brightness and are
incomplete at brighter magnitudes, so the size relation assumed for a sample sets its completeness as much as the
depth does.*

![completeness curves](images/completeness_curves.png)

*Left: completeness at fixed size. Right: for the z = 10 size relation, over the whole section and for the deepest,
middle and shallowest third of the injections, labeled by their local 5-sigma point-source depth.*

![transfer matrix](images/transfer_matrix.png)

*P(m_obs | m_true) of the detected injections with the z = 10 size relation, for SExtractor Kron and ABC-Kron (log
scale; dotted: m_obs = m_true). The tail above the diagonal is boosting by neighbors and noise; it is several times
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
the median r_e at 27 mag is 0.080", m* = 26.52 AB, and the PRIMER-UDS section is 90% complete at 27.5 and 50% at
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
   injections (blue): median m* 26.52 (scatter 0.45), alpha -2.00 (0.16). The same fits with the completeness alone,
   ignoring the magnitude scatter (red), give m* 27.47 and alpha -1.07.*

2. Quantities binned in observed magnitude (`transfer.ecsv` rows with `binned_in = observed`, V_eff-style
   corrections) depend on the LF: give it with `--lf`.

3. ABC-Kron's totals of individual sources are posterior medians under the field's population. For the LF, use them
   through the forward model (option 1), which uses the transfer measured for ABC-Kron itself, and apply no further
   Eddington correction to them.

## Example: UV luminosity functions at z ~ 6, 7 and 8 of the PRIMER-UDS section

Two estimates of the UV LFs of the 6.3 arcmin^2 section, in the redshift bins 5.5-6.5, 6.5-7.5 and 7.5-8.5:
a short cut that corrects for detection only (`uv_lf_photoz.py`), and the full forward model of the photo-z
selection (`uv_lf_selection.py`).

Common to both:

- Sample: abckron detections on the LW stack (F277W+F356W+F444W) with S/N >= 5 in the color aperture (4,574),
  matched within 0.12" to the DJA PRIMER-UDS v7.2 catalog (3,940 with a redshift). The catalog fraction f (0.90 at
  m_LW = 27.6, 0.84 at 28.1, 0.67 at 28.6, 0.44 at 28.9) enters the completeness.
- UV magnitude: M_UV = m_LW - color - DM(z) + 2.5 log10(1 + z), with the ABC-Kron LW total and the sample's median
  m_LW - m_UV at m_LW < 28 (UV from F115W at z ~ 6, F150W at z ~ 7 and 8). Flat LCDM, H0 = 70, Omega_m = 0.3.
- Completeness and magnitude scatter: the validation injections, weighted to a size prior (r_e = 0.5 kpc at
  M_UV = -20, r_e ~ L^0.25, 0.25 dex scatter, 10% point sources).
- Fit: Schechter function, Poisson likelihood of the counts through the transfer matrix, plus the two brightest
  Bouwens+21 bins as anchors of the bright end. Binned points: counts divided by the expected counts of the best fit,
  times the best fit. Literature in `literature/`.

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
a small p(z) tail into the bin. M*, alpha and phi* are free.

| | z ~ 6 | z ~ 7 | z ~ 8 |
|---|---|---|---|
| summed P(z) | 67.9 | 43.0 | 18.0 |
| Bouwens+21 through the same transfer | 77.5 | 28.1 | 7.2 |
| alpha | -1.62 [-1.95, -1.28] | -1.75 [-2.17, -1.30] | -2.54 [-2.94, -2.05] |
| M*, log phi* (Mpc^-3) | -20.73, -3.03 | -20.69, -3.06 | -20.83, -3.84 |
| Bouwens+21: alpha, M*, log phi* | -1.93, -20.93, -3.29 | -2.06, -21.15, -3.72 | -2.23, -20.93, -4.05 |

Caveats:

- The photo-z completeness and the contamination are not modeled: the summed P(z) includes the p(z) tails of
  lower-redshift galaxies and misses the probability of high-z galaxies outside the bin.
- With SExtractor Kron totals and their own transfer, alpha is flatter by 0.3 (z ~ 6 and 7); with the completeness
  alone (no magnitude scatter), by 0.3-0.5; with the calibration instead of the validation injections, unchanged
  (`--diagnostics`).

### 2. Full photo-z selection

```bash
python ../completeness/uv_lf_selection.py primer-uds --dja-h5 dja/primer-uds-south-grizli-v7.2-fix.eazypy.h5 --out uv_lf_selection
```

`--dja-h5`: DJA's PRIMER-UDS v7.2 `eazypy.h5`, unpacked next to its `templates/` folder.

![UV LFs at z ~ 6, 7 and 8, full photo-z selection](images/uvlf_z678_selection.png)

*Same layout. Top: fit with M* fixed to Bouwens+21 (at z ~ 8 also alpha, fixed to the z ~ 7 fit). Bottom: selected
galaxies per 0.5 mag of observed M_UV (black), the contaminants among them (dashed), the best fit plus contaminants
(blue) and Bouwens+21 through the same selection plus contaminants (green).*

How it is computed:

- Selection, for the data and the injections alike: z_phot in the bin and P(z in bin) >= 0.5, each galaxy counted
  once (DJA's z_phot is z_ml, the p(z) peak without prior).
- Injected photometry: set A has true z uniform in 4.5-9.5 and the SED of a DJA galaxy with 4 <= z_ml < 9.5 and
  LW S/N >= 10; set B has the SED and z_ml of a DJA source with LW S/N >= 15 at the injected magnitude (its z < 4.5
  sources model the lower-redshift population). Every band gets the catalog error of the nearest DJA source and
  Gaussian noise of k times that error. One eazy-py run with DJA's templates and zeropoints, without prior, fits all
  injections; the fits are cached (`simulation.npz`).
- Sample and contaminants: galaxies with true z within 0.5 of the bin belong to the sample; contaminants have true z
  below z_lo - 0.5 or above z_hi + 0.5. They are counted per 0.5 mag of LW magnitude with a migration matrix (the
  fraction of injected galaxies of each true redshift class selected into each class, solved for the true class
  counts by non-negative least squares on the real class counts).
- Transfer matrix: from set A over the window z_lo - 0.5 to z_hi + 0.5, weighted to the size prior and the comoving
  volume; the model counts are V_window x T x phi. Fit as above, with M* fixed to Bouwens+21; at z ~ 8 (8 galaxies)
  alpha is fixed to the z ~ 7 fit.

k is the noise scale of the simulation: each injected band gets Gaussian noise of k times the DJA catalog error,
while the eazy-py fit is given the catalog error. Catalog errors from weight maps can miss the correlated noise of the
mosaics; larger k scatters more lower-redshift galaxies into the bin and raises the contaminants. The p(z) widths of
the real DJA sources allow k = 1.0-1.25, so both are given. k affects only the photo-z selection: the detection
completeness and the ABC-Kron totals come from the injections into the real images, which carry the real noise.

Results (k = 1.0, and k = 1.25 in brackets):

| | z ~ 6 | z ~ 7 | z ~ 8 |
|---|---|---|---|
| selected galaxies | 37 | 28 | 8 |
| contaminants | 4.3 (13.3) | 4.3 (7.4) | 1.6 (3.3) |
| photo-z completeness at M_UV = -20.25 / -19.25 / -18.25 | 0.84 / 0.56 / 0.19 | 0.88 / 0.62 / 0.15 | 0.67 / 0.23 / 0.00 |
| alpha | -1.84 [-2.03, -1.66] (-1.69) | -2.16 [-2.37, -1.95] (-2.09) | -2.16, fixed (-2.09) |
| log phi* (Mpc^-3) | -3.16 (-3.21) | -3.50 (-3.51) | -3.92 [-4.02, -3.82] (-3.97) |
| selected - contaminants / Bouwens+21 x completeness, M_UV < -19 | 24.3 / 17.2 | 7.3 / 8.2 | 5.9 / 1.8 |
| Bouwens+21: alpha, log phi* | -1.93, -3.29 | -2.06, -3.72 | -2.23, -4.05 |

The photo-z completeness is the fraction of detected galaxies in the DJA catalog with true z in the bin that the
selection keeps. The last-but-one row counts galaxies brighter than m_LW = 27.5 (z ~ 6 and 7) and 28.5 (z ~ 8).

- z ~ 6: slope and normalization agree with Bouwens+21 (alpha -1.84 and -1.69 against -1.93).
- z ~ 7: the slope agrees (-2.16 and -2.09 against -2.06). Brighter than M_UV ~ -19 the counts agree with
  Bouwens+21 (7.3 against 8.2); the higher phi* comes from fainter galaxies.
- z ~ 8: 8 galaxies; the slope is not constrained.

Caveats:

- Below M_UV ~ -19 the photo-z completeness is under 50%: there the F115W and F150W fluxes have S/N 2-3, the Lyman
  break is not significant, and a quarter to a third of the z ~ 6 galaxies are fitted at z < 4.5. The faint end rests
  on large corrections.
- The injected noise scale k (1.0-1.25, from the p(z) widths of the real sources) sets the low-redshift
  contaminants (4 against 13 at z ~ 6) and is the largest systematic.
- Not modeled: brown dwarfs, a Delta chi^2 requirement against the low-redshift solution, non-detection blueward of
  the break, and cosmic variance (tens of percent in 6 arcmin^2).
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
(migration solution, k = 1.0).*

### 3. Choice of the selection

`selection_scan.py` applies a grid of cuts on P(z < z_lo) and P(z in bin) to the cached simulations of two noise
scales, identically to data and injections:

```bash
python ../completeness/uv_lf_selection.py primer-uds --dja-h5 DJA_H5 --noise-scale 1.0 --out uv_lf_selection_k1.0
python ../completeness/uv_lf_selection.py primer-uds --dja-h5 DJA_H5 --noise-scale 1.25 --out uv_lf_selection_k1.25
python ../completeness/selection_scan.py primer-uds --sims uv_lf_selection_k1.0 uv_lf_selection_k1.25 --out selection_scan
```

Cells: selected galaxies / contaminants (k = 1.0) / (selected - contaminants) / (Bouwens+21 x completeness) at
M_UV < -19 / fractional error of the contaminant-corrected count (Poisson and the change between k = 1.0 and 1.25).

| cut (all: z_phot in bin) | z ~ 6 | z ~ 7 | z ~ 8 |
|---|---|---|---|
| z_phot in bin only | 57 / 26.2 / 1.22 / 0.32 | 80 / 24.2 / 1.32 / 0.31 | 20 / 13.8 / 1.59 / 0.96 |
| P(z in bin) >= 0.5 (adopted) | 39 / 4.0 / 1.41 / 0.34 | 28 / 3.3 / 0.89 / 0.24 | 8 / 1.3 / 3.32 / 0.47 |
| P(z < z_lo) < 0.16 | 26 / 1.2 / 1.03 / 0.27 | 17 / 1.5 / 0.61 / 0.28 | 4 / 0.4 / 2.02 / 0.85 |
| P(z < z_lo) < 0.16, P(z in bin) >= 0.7 | 24 / 1.1 / 1.19 / 0.23 | 16 / 1.0 / 0.64 / 0.27 | 2 / 0.0 / 1.87 / 0.82 |
| P(z < z_lo) < 0.05 | 20 / 0.1 / 1.02 / 0.23 | 13 / 0.1 / 0.59 / 0.29 | 2 / 0.0 / 1.89 / 0.78 |

![Selection scan](images/selection_scan.png)

*Per redshift bin, against the threshold on P(z < z_lo) (1: no cut), one line per threshold on P(z in bin):
contaminant fraction (solid k = 1.0, dashed k = 1.25), photo-z completeness at true m_LW 27.5-28.5, and fractional
error of the corrected count.*

At z ~ 6 the cuts on the low-redshift tail bring the corrected counts to 1.0 times Bouwens+21; P(z in bin) >= 0.5
leaves 1.4 times. P(z in bin) >= 0.5 is adopted because it keeps a z ~ 8 sample.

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
