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

## Example: the z ~ 6 UV luminosity function of the PRIMER-UDS section

`uv_lf_photoz.py` derives the z ~ 6 (or z ~ 7, `--z 7`) UV LF of the example section and compares it with the
literature:

```bash
python ../completeness/uv_lf_photoz.py primer-uds --z 6 --out uv_lf_z6
```

- Sample: detections with S/N >= 5, matched to the DJA PRIMER-UDS v7.2 catalog cut to the section
  (`catalog/dja_primer_uds_section_z.fits`: 0.5" aperture fluxes in 22 HST, NIRCam and MIRI bands and EAZY
  redshifts), with 5.5 <= z_phot < 6.5: 57 galaxies in 6.3 arcmin^2 (15,200 Mpc^3).
- M_UV: ABC-Kron's LW total times the F115W / LW color in DJA's 0.5" apertures, in flat LCDM with H0 = 70 (the
  cosmology of the Bouwens LFs).
- Binned LF (a 1/V_eff estimate, not a stepwise maximum-likelihood LF): N / (V dM C) per 0.5 mag bin of observed
  M_UV, with V the comoving volume of 5.5 <= z < 6.5 over the valid 6.3 arcmin^2 and C the completeness of the
  injections (size relation r_e = 0.5 kpc at M_UV = -20, r_e ~ L^0.25) at the apparent magnitude of the bin center at
  z = 6. It corrects for missed galaxies but keeps the Eddington bias, which only the forward model removes; open
  symbols where C < 50%.
- Forward-model fit: Schechter LF mapped to observed LW magnitude with the transfer matrix of ABC-Kron, Poisson
  likelihood. The section holds about one galaxy brighter than M*, so the Bouwens+21 stepwise bins brighter than
  M_UV = -22 (-22.52 and -22.02; `--anchor-brighter`) anchor the bright end. They enter as Poisson counts (a relative
  error sigma / phi is N = (phi / sigma)^2 galaxies in the volume N / phi), which keeps their constraint in log phi:
  1.5 dex below phi at M*, with errors of +0.3 and +0.13 dex, they fix the exponential cutoff. M*, phi* and alpha are
  free.
- Literature (`literature/`, with references): Bouwens+21 (z = 5.9) and Bouwens+22 (z = 6) binned LFs and Schechter
  fits. Spectroscopic LFs are lower (incomplete) and are not shown.

![z ~ 6 UV LF](images/uvlf_z6.png)

*Left: z ~ 6 UV LF of the section (filled circles: N / (V dM C) per bin of observed M_UV, with C >= 50%; open:
C < 50%; blue: forward-model fit and its 68% region; open squares: the Bouwens+21 bins that anchor the bright end)
with the literature. Right:
observed counts against LW magnitude for the same galaxies with three totals (solid: ABC-Kron; dashed: SExtractor
Kron, i.e. Kron flux / EE at the Kron radius, floored at the aperture total; dotted: DJA, 0.5" aperture times DJA's
aperture correction) and the forward model of the best fit.*

The binned estimate follows Bouwens+21 and +22 down to M_UV = -17.75. The fit gives M* = -20.45 (68%: -20.82 to
-20.13), log phi* = -2.78 and alpha = -1.21 (-1.59 to -0.80), against M* = -20.93, alpha = -1.93 of Bouwens+21;
anchored with all five Bouwens+21 bins brighter than -20.5 (`--anchor-brighter -20.5`), M* = -20.71 and
alpha = -1.53. The transfer comes from the validation injections: the lookup was trained on the calibration set, where
each injection finds itself among its neighbors.

`--diagnostics` refits with variants of the model (M* and alpha; 68% ranges in brackets):

| fit | M* | alpha |
|---|---|---|
| ABC-Kron totals, transfer of the validation injections (default) | -20.45 | -1.21 [-1.59, -0.80] |
| ABC-Kron totals, transfer of the calibration injections | -20.47 | -1.22 |
| SExtractor Kron totals, their own transfer | -20.36 | -1.06 [-1.47, -0.64] |
| ABC-Kron totals, completeness only (no magnitude scatter) | -20.29 | -0.95 [-1.35, -0.53] |
| ABC-Kron totals, 5.0 <= z_phot < 7.0 (234 galaxies) | -20.47 | -1.42 [-1.64, -1.20] |

The transfer of ABC-Kron's own totals steepens the faint end (alpha -0.95 to -1.21), so its correction for magnitude
scatter is not applied twice; SExtractor Kron totals with their own transfer agree within the errors. The faint end
is set by the redshift selection: a wider z_phot window steepens alpha, and also adds far more galaxies than the
doubled volume, from contamination by lower redshifts.
Between M_UV = -21.5 and -20.5 the section's few bright galaxies lie above the literature and raise phi there.

For the 57 galaxies, the SExtractor Kron total differs from ABC-Kron's by a median of -0.01 mag, with a tail to bright
values (16-84%: -0.46 to +0.08 mag; 8 galaxies more than 0.5 mag brighter): the boosting by neighbor light and noise
that the injections measure. DJA's totals are a median 0.22 mag fainter than ABC-Kron's (their aperture correction is
smaller).

The faint-end slope depends on the redshift selection, which the injections do not model. Requiring also a
well-constrained redshift (`--z-quality`: 16th and 84th percentiles within 0.5 of the bin edges) keeps 34 of the 57
galaxies, mostly the bright ones, and the fit (five anchor bins) gives alpha = -0.91 (-1.25 to -0.47). A full analysis multiplies the
transfer matrix by the selection function of the redshift cuts (from injections with model SEDs in every band),
corrects for contamination by lower-redshift galaxies, and integrates over redshift within the bin; one 6 arcmin^2
field also has a large cosmic variance.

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
