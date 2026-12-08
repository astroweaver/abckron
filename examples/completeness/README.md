# Completeness and magnitude transfer for luminosity functions

Completeness and flux errors of faint galaxies are usually measured by adding artificial sources to blank noise or
to a few positions in the image. ABC-Kron's injections are placed everywhere in the real images and measured with the
same detection and photometry as the catalog, so they also contain what the real images do to faint sources, which
matters most for a steep luminosity function. On the PRIMER-UDS example, for compact sources (median r_e 0.08" at
27 mag, as expected at z = 10):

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

## What the injections show

All figures: the PRIMER-UDS example section (`illustrate.py`), S/N >= 5 in the color aperture.

![completeness against true magnitude and size](images/completeness_grid.png)

*Completeness of the extended injections per true magnitude and true half-light radius (cells with at least 20
injections), with the 50% and 90% contours; dashed: the field's fitted sizes; solid: the z = 10 relation of
`uv_lf_highz.py`. Right: point sources. At fixed magnitude, larger galaxies have lower surface brightness and are
lost first: the size relation assumed for a sample sets its completeness as much as the depth does.*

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

The injections cover the detection and the total-flux measurement in the detection images. Color or photometric
redshift selection is not included: dropout and photo-z completeness need injections in every band with model SEDs.
Lensed fields (UNCOVER, GLIMPSE) need source-plane sizes and magnification maps, which are not modeled here.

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
The completeness is that of detection and of ABC-Kron's total (the injections). The redshift selection enters only
as DJA's P(z) weights; its own completeness and contamination follow in "The photo-z selection function".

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

The low-z cut alone therefore reproduces neither the normalization nor the faint-end slope at every redshift. That
needs the completeness and the contamination of the redshift selection, which the next section measures. One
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

`uv_lf_selection.py` (module `abckron.selection`) measures the redshift selection that the summed-P(z) counts above
leave out, with the same detections, catalog fraction f and validation injections. ABC-Kron gives one total, from the
LW image, for all bands, so the detection of each injected source stays as it is; it gets per-band fluxes:

- Set A (completeness): true z uniform in 4.5-9.5, and the SED of a DJA galaxy with 4 <= z_ml < 9.5 and LW S/N >= 10
  (its eazy-py template combination), scaled to the injected LW total.
- Set B (interlopers): the SED and z_ml of a DJA source 1.5 mag brighter than the injected total, dimmed to it.
- Every band gets the catalog error of the nearest DJA source and Gaussian noise. One eazy-py run with DJA's templates
  and zeropoints, without the magnitude prior (as DJA's z_phot), fits all detected injections of both sets: 21,974
  rows in 43 s on 6 processes.

```bash
python ../completeness/uv_lf_selection.py primer-uds \
    --dja-h5 .../primer-uds-south-grizli-v7.2-fix.eazypy.h5 --out uv_lf_selection
```

The selection function, the effective volume, the expected interlopers and the binned LF:

    S(M_UV, z)  = fraction of set A at true (M_UV, z) that is detected (S/N >= 5), in the DJA catalog and selected
    V_eff(M_UV) = sum over z cells of S(M_UV, z) dV(z)
    I(m_LW)     = r(m_LW) N_low(m_LW)
    phi         = (N - I) / (V_eff dM)

- Selected: z_phot in the bin (weight 0 or 1) or P(z in bin) (the summed-P(z) count). True z runs over 4.5-9.5, so
  galaxies from neighboring bins enter V_eff, as they enter the data.
- r: for the detected set-B sources with true z < 4.5, the fraction with z_phot in the bin, or their mean P(z in bin).
- N_low: the real detections in the DJA catalog with z_phot < 4.5, per 0.5 mag of LW magnitude.
- N: the real count per 0.5 mag of M_UV (z_phot in the bin, or summed P(z)), with the interlopers removed per LW
  magnitude.

![Photo-z selection function and UV LFs at z ~ 6, 7 and 8](images/uvlf_selection.png)

*Top: photo-z completeness, V_eff of the redshift selection divided by V_eff of detection alone (detected, in the DJA
catalog, true z in the bin), for z_phot in the bin (black) and P(z in bin) (green). Middle: real counts per 0.5 mag of
LW magnitude (steps) and the expected interlopers from z < 4.5 (dashed), for z_phot in the bin (black) and summed P(z)
(red); totals in the legend. Bottom: binned LFs; the short cut of the section above (open red squares), and the full
selection with summed P(z) (green diamonds) and with z_phot in the bin (black circles). Dotted: Bouwens+21.*

| | z ~ 6 | z ~ 7 | z ~ 8 |
|---|---|---|---|
| photo-z completeness at M_UV = -18.25, z_phot / P(z) | 0.54 / 0.57 | 0.99 / 0.62 | 0.54 / 0.46 |
| summed P(z) of the real galaxies | 99.5 | 60.1 | 36.7 |
| of which expected from z < 4.5 | 50 [44, 59] | 23 [20, 27] | 21 [17, 27] |
| z_phot in the bin: real galaxies / expected from z < 4.5 | 55 / 24 | 80 / 29 | 20 / 12 |
| faint end, short cut (dex) | +0.06 | +0.22 | +0.46 |
| faint end, summed P(z), full selection (dex) | -0.11 [-0.22, -0.06] | +0.10 [+0.04, +0.13] | +0.24 [0.00, +0.35] |
| faint end, z_phot in the bin, full selection (dex) | -0.40 | +0.13 | 0.00 |

Faint end: the mean of log10(phi / phi_Bouwens+21) over the M_UV > -20.5 bins with galaxies. Brackets: set-B SEDs
from sources 0.75 and 2.5 mag brighter than the injected total instead of 1.5.

- At z ~ 8, 46-73% of the summed P(z) comes from galaxies at z < 4.5. The short cut puts the faint end 0.46 dex
  above Bouwens+21; with the full selection it is +0.24 [0.00, +0.35] dex.
- At z ~ 6 and 7 the photo-z losses (completeness 0.5-0.9 at M_UV > -19) and the interlopers largely cancel: the full
  selection moves the faint end by -0.17 and -0.12 dex.
- An SED library of S/N >= 30 galaxies instead of S/N >= 10 changes the photo-z completeness by at most 0.1 and the
  faint end by at most 0.04 dex.
- The interloper rate depends on the set-B SEDs (the brackets); it is the largest systematic here.
- In the data the z_phot count at z ~ 6 is 0.55 of the summed P(z); in set A the two completenesses are equal. The
  simulated p(z) are narrower than the real ones (catalog errors only, no flux systematics), so the z_phot V_eff is
  too large and its z ~ 6 faint end (-0.40 dex) is a lower bound.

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
