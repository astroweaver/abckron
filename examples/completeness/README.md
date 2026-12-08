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

`uv_lf_photoz.py` derives the UV LFs of the example section at z ~ 6, 7 and 8 and compares them with the literature.
The completeness is that of detection and of ABC-Kron's total (the injections).

**Note: the redshift selection here is crude.** Each galaxy counts with DJA's P(z in bin). The photometric redshifts
of the injected sources are not simulated, so the photo-z completeness is not measured, and there is no contamination
analysis. "The photo-z selection function" below repeats this figure, in the same layout, with the full forward model
(z_phot in the bin with P(z in bin) >= 0.5, photo-z completeness and contaminants from simulations).

```bash
python ../completeness/uv_lf_photoz.py primer-uds --z 6 7 8 --out uv_lf
```

![UV LFs at z ~ 6, 7 and 8](images/uvlf_z678.png)

*Top: UV LFs of the section. Filled circles: N / (V dM C f) per 0.5 mag bin of M_UV, where C f >= 50%; open circles:
C f < 50%. Blue: forward-model fit and its 68% region. Open squares: the Bouwens+21 bins that anchor the bright end.
Literature: Bouwens+21, Bouwens+22, and Adams+24 at z ~ 8 (bins and fits). Bottom: summed P(z) (without galaxies whose p(z) peak lies below z_lo - 1) per 0.25 mag of
observed LW magnitude. Solid black: ABC-Kron total. Dashed black: SExtractor Kron total of the same galaxies. Blue:
best-fit forward model. Green: the Bouwens+21 LF through the same transfer. Dashed gray: best-fit intrinsic LF.*

### How the plotted quantities are computed

Sample.
- Detections of the abckron run on the LW stack (F277W+F356W+F444W) with S/N >= 5 in the color aperture, the cut the
  injections use: 4,574 detections in the valid 6.3 arcmin^2.
- Each detection is matched by position, within 3 px (0.12"), to the DJA PRIMER-UDS v7.2 catalog cut to the section
  (`catalog/`); 3,940 have a match with a redshift.
- Each matched detection carries the weight w = P(z_lo <= z < z_hi), from DJA's p(z) = exp(-chi2(z) / 2) of the EAZY
  fit (`catalog/add_pz_cdf.py`). This p(z) reproduces DJA's z_phot and its percentiles; it has no magnitude prior.
- Galaxies whose p(z) peak (z_phot) lies below z_lo - 1 get w = 0 (`--low-z-cut 1`). Without this cut, hundreds of
  low-redshift galaxies with a p(z) tail into the bin each add 1-2%: 62 of the 101 at z ~ 6, 38 of 60 at z ~ 7 and
  31 of 37 at z ~ 8.
- The bins are 5.5-6.5, 6.5-7.5 and 7.5-8.5. N is the sum of w over the detections.

UV magnitude of each galaxy. The LW total is ABC-Kron's; the UV color is that of DJA's 0.5" apertures, in F115W at
z ~ 6 and in F150W at z ~ 7 and 8 (rest 1500-1900 A):

    m_UV = m_LW(ABC-Kron) + (m_band - m_LW)_aperture
    M_UV = m_UV - DM(z_mid) + 2.5 log10(1 + z_mid)

Here z_mid is the bin center and DM is the distance modulus in flat LCDM with H0 = 70 and Omega_m = 0.3, the cosmology
of the literature LFs.

Binned points (a 1/V_eff estimate, not a stepwise maximum-likelihood LF):

    phi = N / (V dM C f)

- N: the sum of w in the M_UV bin, with dM = 0.5 mag.
- V: the comoving volume of the redshift bin over the valid area. It is 15,200, 13,600 and 12,300 Mpc^3 at z ~ 6, 7
  and 8.
- C: the completeness of the validation injections (S/N >= 5), weighted to the size prior. The size prior is
  r_e = 0.5 kpc at M_UV = -20, with r_e proportional to L^0.25, a 0.25 dex scatter and 10% point sources.
- f: the fraction of S/N >= 5 detections that the DJA catalog has with a redshift. It is 0.90 at 27.6, 0.84 at 28.1,
  0.67 at 28.6 and 0.44 at 28.9 AB.
- C and f are evaluated at the apparent LW magnitude of the bin center, m_LW = M_UV + DM(z_mid) - 2.5 log10(1 + z_mid)
  + color. The color is the sample's weighted median of m_LW - m_UV over galaxies with m_LW < 28: -0.17, -0.10 and
  +0.16 mag at z ~ 6, 7 and 8.
- The error bars are the 1-sigma Poisson interval (Gehrels 1986) on N, divided by V dM C f.
- These points correct for missed galaxies but keep the Eddington bias; only the forward model removes it.

Forward model and fit:

    N_model(j) = sum over i of  V phi(M_i) dm T_ij f_j

- phi: a Schechter function of M_UV with free M*, phi* and alpha.
- M_i: the M_UV of true LW bin i (0.1 mag bins, dm = 0.1 mag, from 21 to 31.2 AB):
  M_i = m_i - DM(z_mid) + 2.5 log10(1 + z_mid) - color, with the color of the binned points.
- T_ij: the probability that a galaxy in true bin i is detected with S/N >= 5 and has its ABC-Kron total in observed
  bin j (0.25 mag bins from 24 to 30 AB). It is computed from the validation injections under the size prior; its
  rows sum to C. The lookup was trained on the calibration injections, whose transfer is self-matched.
- f_j: the catalog fraction of observed bin j.
- The likelihood is Poisson (Cash) on the summed-P(z) counts per observed bin, plus the anchors. The 68% region is
  Delta(-2 ln L) <= 3.53 (three parameters).

Anchors.
- The two brightest Bouwens+21 stepwise bins at each redshift: M_UV = -22.52 and -22.02 at z ~ 6, -22.19 and -21.69 at
  z ~ 7, -21.85 and -21.35 at z ~ 8.
- The section holds about one galaxy brighter than M*, so these bins fix the exponential cutoff.
- A bin with relative error sigma / phi enters as N = (phi / sigma)^2 Poisson counts in the volume N / phi per
  magnitude, which keeps its constraint in log phi.

Literature (`literature/`, with references and provenance): Bouwens+21 and Bouwens+22 bins and Schechter fits; at
z ~ 8 also Adams+24 (JWST) bins and its double power law.

### Results

| | z ~ 6 | z ~ 7 | z ~ 8 |
|---|---|---|---|
| N (summed P(z), z_phot >= z_lo - 1) | 67.9 | 43.0 | 18.0 |
| N predicted by Bouwens+21 through the same transfer | 77.5 | 28.1 | 7.2 |
| M* | -20.73 [-21.20, -20.33] | -20.69 [-21.37, -20.24] | -20.83 [-21.63, -20.27] |
| alpha | -1.62 [-1.95, -1.28] | -1.75 [-2.17, -1.30] | -2.54 [-2.94, -2.05] |
| log phi* (Mpc^-3) | -3.03 [-3.53, -2.66] | -3.06 [-3.65, -2.60] | -3.84 [-4.72, -3.19] |
| Bouwens+21: M*, alpha, log phi* | -20.93, -1.93, -3.29 | -21.15, -2.06, -3.72 | -20.93, -2.23, -4.05 |

68% ranges in brackets.

- At z ~ 6 the counts are 0.88 times the Bouwens+21 prediction, and the faint end is flatter (alpha -1.62 against
  -1.93, at the edge of the 68% range). The cut also removes real z ~ 6 galaxies whose double-peaked p(z) peaks at
  low redshift.
- At z ~ 7 and z ~ 8 the counts are 1.5 and 2.5 times the prediction. The remaining excess comes from galaxies whose
  p(z) peak lies within 1 of the bin, mostly the bin below.

The low-z cut alone therefore reproduces neither the normalization nor the faint-end slope at every redshift. This
requires the completeness and the contamination of the redshift selection, which the next section measures. One
6 arcmin^2 field also has a cosmic variance of tens of percent.

`--diagnostics` refits each redshift with variants of the model (alpha, 68% ranges in brackets):

| fit | z ~ 6 | z ~ 7 | z ~ 8 |
|---|---|---|---|
| default | -1.62 [-1.95, -1.28] | -1.75 [-2.17, -1.30] | -2.54 [-2.94, -2.05] |
| transfer of the calibration injections | -1.63 | -1.75 | -2.53 |
| SExtractor Kron totals, their own transfer | -1.33 [-1.68, -0.95] | -1.34 [-1.82, -0.73] | -2.33 |
| completeness only (no magnitude scatter) | -1.29 [-1.63, -0.95] | -1.28 [-1.76, -0.77] | -1.69 |
| no catalog fraction f | -1.42 | -1.48 | -2.16 |
| z_phot (p(z) peak) in the bin instead of P(z) | -1.46 (57 galaxies) | -2.05 (80) | -2.90 (20) |

- The transfer of ABC-Kron's own totals steepens alpha (by -0.3 at z ~ 6), so ABC-Kron's correction for magnitude
  scatter is not applied twice.
- Selecting on the p(z) peak loses faint z ~ 6 galaxies whose p(z) is broad or has two peaks. At M_UV = -18.75 and
  -18.25 it keeps 6 and 9 galaxies, where Bouwens+21 predicts 16 and 19 and the summed P(z) with the low-z cut gives 11
  and 10.

### The photo-z selection function

`uv_lf_selection.py` (module `abckron.selection`) repeats the figure above with the full forward model. It uses the
same detections, DJA catalog fraction and validation injections, and selects galaxies as a photo-z survey does:
z_phot in the bin (DJA's z_phot, equal to z_ml, the p(z) peak without prior) and P(z in bin) >= 0.5, each galaxy
counted once. The injections go through the same selection:

- Set A: true z uniform in 4.5-9.5, with the SED of a DJA galaxy with 4 <= z_ml < 9.5 and LW S/N >= 10 (its eazy-py
  template combination), scaled to the injected LW total.
- Set B: the SED and z_ml of a DJA source with LW S/N >= 15 at the injected LW magnitude, or of the faintest such
  sources dimmed to it; its z < 4.5 sources model the lower-redshift population.
- Every band gets the catalog error of the nearest DJA source and Gaussian noise of k times that error. One eazy-py
  run with DJA's templates and zeropoints, without the prior, fits all detected injections (about 22,000 rows in
  under a minute). The fits are cached (`simulation.npz`), so a new selection needs no new simulation.

```bash
python ../completeness/uv_lf_selection.py primer-uds --dja-h5 dja/primer-uds-south-grizli-v7.2-fix.eazypy.h5 --out uv_lf_selection
```

`--dja-h5` is DJA's PRIMER-UDS v7.2 `eazypy.h5`, unpacked next to its `templates/` folder.

![UV LFs at z ~ 6, 7 and 8 with the full photo-z selection](images/uvlf_z678_selection.png)

*Same layout as the figure above. Top: UV LFs; filled circles where the completeness of the full selection is
>= 50%, open circles below. Blue: forward-model fit with M* fixed to Bouwens+21 (at z ~ 8 also alpha, fixed to the
z ~ 7 fit), and its 68% region. Bottom: selected galaxies per 0.5 mag of observed M_UV (black), the contaminants
among them (dashed), the best fit plus contaminants (blue), and Bouwens+21 through the same selection plus
contaminants (green).*

Definitions:

- Sample and contaminants: a galaxy with true z within 0.5 of the bin (5.0-7.0 for the bin 5.5-6.5) belongs to the
  sample. Contaminants have true z < z_lo - 0.5 or z > z_hi + 0.5.
- Transfer matrix: T_ij = P(detected, in the DJA catalog, selected, observed in M_UV bin i | true M_UV bin j), from
  set A over the window z_lo - 0.5 to z_hi + 0.5, weighted to the size prior and to the comoving volume. The model
  counts are N_i = V sum over j of phi(M_j) dM_j T_ij, with V the comoving volume of the window. M_UV is
  m_LW - color - DM(z) + 2.5 log10(1 + z), with the sample's median color for data and injections alike.
- Contaminants: per 0.5 mag of LW magnitude, the migration matrix R_ab gives the fraction of injected galaxies of
  true redshift class b (z < 4.5, 4.5-5.5, ..., 8.5-9.5) selected into class a. The real counts of all classes, N_obs,
  give the true class counts by non-negative least squares (N_obs = R N_true); classes that straddle the window edge
  are split at it with the rates of set A in each half. The rates come from the simulations, the abundance of each
  population from the data. Classifying the real detections by their own z_phot puts some faint high-z galaxies
  into the z < 4.5 class (about 4% of that class at z ~ 6).
- Fit: Poisson (Cash) on the contaminant-corrected counts, plus the two brightest Bouwens+21 bins, with M* fixed to
  Bouwens+21 (6 arcmin^2 do not constrain M*); at z ~ 8 alpha is fixed to the z ~ 7 fit (8 galaxies).
- Bouwens+21 expected: the selected galaxies with true z in the window if the Bouwens+21 LF at the bin center holds.

Results (log phi* in Mpc^-3; 68% ranges in brackets):

| | z ~ 6 | z ~ 7 | z ~ 8 |
|---|---|---|---|
| selected galaxies | 37 | 28 | 8 |
| contaminants, k = 1.0 | 4.3 | 4.3 | 1.6 |
| contaminants, k = 1.25 | 13.3 | 7.4 | 3.3 |
| Bouwens+21 expected (k = 1.0) | 25.6 | 13.1 | 1.8 |
| photo-z completeness at M_UV = -20.25 / -19.25 / -18.25 | 0.84 / 0.56 / 0.19 | 0.88 / 0.62 / 0.15 | 0.67 / 0.23 / 0.00 |
| alpha, k = 1.0 | -1.84 [-2.03, -1.66] | -2.16 [-2.37, -1.95] | -2.16 (z ~ 7) |
| alpha, k = 1.25 | -1.69 [-1.90, -1.48] | -2.09 [-2.30, -1.87] | -2.09 (z ~ 7) |
| log phi*, k = 1.0 | -3.16 | -3.50 | -3.92 [-4.02, -3.82] |
| log phi*, k = 1.25 | -3.21 | -3.51 | -3.97 [-4.08, -3.86] |
| alpha, log phi*: short cut of the figure above, same fit | -1.82, -3.18 | -2.09, -3.49 | -2.09 (z ~ 7), -3.80 |
| alpha, log phi*: Bouwens+21 | -1.93, -3.29 | -2.06, -3.72 | -2.23, -4.05 |

The photo-z completeness is the fraction of detected galaxies in the DJA catalog with true z in the bin that the
selection keeps; the counts in this table are those within the fitted range -22.5 < M_UV < -17.5.

- z ~ 6: the slope and normalization of Bouwens+21 are reproduced: alpha -1.84 (k = 1.0) and -1.69 (k = 1.25)
  against -1.93, phi* 0.08-0.13 dex higher.
- z ~ 7: the slope is reproduced (-2.16 and -2.09 against -2.06); phi* is 0.2 dex higher, and the corrected counts
  are 1.8 times the Bouwens+21 expectation.
- z ~ 8: 8 galaxies, 6.4 after removing contaminants, against 1.8 expected from Bouwens+21. With alpha fixed to the
  z ~ 7 fit, log phi* is -3.92 (Bouwens+21: -4.05): the two anchor bins hold phi* near Bouwens+21, and the fit does
  not follow the faint excess.
- The short cut of the figure above gives nearly the same fits at z ~ 6 and 7: its missing photo-z losses and its
  missing contamination correction offset each other.

#### Choice of the selection

`selection_scan.py` applies a grid of quality cuts to the cached simulations of two noise scales (k = 1.0 and 1.25),
identically to data and injections, and gives per cut and redshift the selected galaxies, the contaminants, the
Bouwens+21 expectation and the fractional error of the contaminant-corrected count (Poisson, and the change of the
contaminants between the two noise scales, added in quadrature). Counts here include all magnitudes.

```bash
python ../completeness/uv_lf_selection.py primer-uds --dja-h5 DJA_H5 --noise-scale 1.0 --out uv_lf_selection_k1.0
python ../completeness/uv_lf_selection.py primer-uds --dja-h5 DJA_H5 --noise-scale 1.25 --out uv_lf_selection_k1.25
python ../completeness/selection_scan.py primer-uds --sims uv_lf_selection_k1.0 uv_lf_selection_k1.25 --out selection_scan
```

Cells: selected / contaminants (k = 1.0) / Bouwens+21 expected (k = 1.0) / error.

| cut (all: z_phot in bin) | z ~ 6 | z ~ 7 | z ~ 8 |
|---|---|---|---|
| z_phot in bin only | 57 / 26 / 36 / 0.32 | 80 / 24 / 27 / 0.31 | 20 / 14 / 4 / 0.96 |
| P(z in bin) >= 0.5 (adopted) | 39 / 4 / 27 / 0.34 | 28 / 3 / 16 / 0.24 | 8 / 1.3 / 1.8 / 0.47 |
| P(z < z_lo) < 0.16 | 26 / 1.2 / 22 / 0.27 | 17 / 1.5 / 14 / 0.28 | 4 / 0.4 / 1.5 / 0.85 |
| P(z < z_lo) < 0.16 and P(z in bin) >= 0.7 | 24 / 1.1 / 18 / 0.23 | 16 / 1.0 / 12 / 0.27 | 2 / 0.0 / 1.1 / 0.82 |
| P(z < z_lo) < 0.05 | 20 / 0.1 / 17 / 0.23 | 13 / 0.1 / 10 / 0.29 | 2 / 0.0 / 1.1 / 0.78 |

![Selection scan](images/selection_scan.png)

*Per redshift bin, against the threshold on P(z < z_lo) (1: no cut), one line per threshold on P(z in bin): the
contaminant fraction (solid k = 1.0, dashed k = 1.25), the photo-z completeness at true m_LW 27.5-28.5 and the
fractional error of the corrected count.*

- z_phot alone leaves many contaminants, and its corrected counts relative to Bouwens+21 range from 0.85 to 2.1
  across the bins: its contamination is not modeled well enough.
- P(z in bin) >= 0.5 removes most contaminants and keeps a z ~ 8 sample. Stricter cuts on the low-z tail reduce the
  contaminants and their dependence on k further and bring the z ~ 7 counts closer to Bouwens+21 (1.1-1.3 times
  instead of 1.55), but leave 2-4 galaxies at z ~ 8.

Checks:

- Fitter: on the Bouwens+21 bins alone it returns alpha -1.99, -2.04, -2.13 and M* -21.04, -21.30, -20.74
  (published -1.93, -2.06, -2.23 and -20.93, -21.15, -20.93).
- Migration model: with P(z in bin) >= 0.5 it reproduces the observed redshift-class counts to 0-7%.
- Noise: the catalog errors may underestimate the real noise. The p(z) of set B match those of the real DJA sources
  in the section at the same LW magnitude for k = 1.0-1.25: rms difference in the median (z84 - z16) / (1 + z50) of
  0.11 and 0.08, in the fraction with |z_phot - z50| > 0.5 of 0.05 and 0.07 (k = 1.5: 0.07 and 0.10). k sets the
  low-redshift contaminants (4 against 14 at z ~ 6) and is the largest systematic here.
- SED library: an S/N >= 30 library changes the photo-z completeness by at most 0.1.
- Not modeled: brown dwarfs, a Delta chi^2 requirement against the low-z solution and non-detection blueward of the
  break (common in published samples), and cosmic variance.

The diagnostics (completeness, contaminants per LW magnitude, all estimators) are in `images/uvlf_selection.png`.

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
