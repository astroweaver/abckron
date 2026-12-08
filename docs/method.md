# B-Kron: the method

B-Kron gives the total flux of every source in a JWST catalog from realistic injections into the same images. It
is reliable for faint, crowded and extended sources, where a Kron aperture alone is not.

## How a total is made

1. **Point-source total u.** The flux in a small reference aperture divided by the PSF's encircled energy there:
   u = F_A / EE(r_A). The aperture is the largest catalog aperture inside the source's isophote, capped at 0.48"
   diameter for sources below S/N 20 (so faint sources avoid their neighbors).
2. **Features.** Eight measured quantities describe the source:

   | feature | meaning |
   |---|---|
   | m_u, lsn | magnitude and log10 S/N of u |
   | lc | log10 (Kron total / u): how much light lies outside the small aperture (size, and neighbor light) |
   | conc | log10 (flux in 0.20" / flux in 0.48"): core concentration, separates point sources |
   | zeta | one-sided light in the annulus R_K..2 R_K outside all segments (a neighbor on one side) |
   | mfrac | fraction of the Kron aperture masked by other segments |
   | ldseg | log10 distance to the nearest other segment |
   | zown | own-segment dipole over u (light the segment absorbed from one side) |

3. **Lookup (ABC).** Among the realistic injections of the field (Sersic sources injected into the real images, detected
   and measured exactly as real sources, weighted to the field's real population), take the 100 whose features
   are closest to the source's (standardized distances). Their true totals over their u give c = true / u. Inside
   this neighborhood a weighted linear fit of log c on the features removes the neighbors' offset from the source;
   the weighted median of the corrected c is the estimate.
4. **Total** = u x c. **Error** = u x half the 16-84% range of the neighbors' c, with a 1% systematic in
   quadrature.

This is approximate Bayesian computation with local-linear regression adjustment (Beaumont, Zhang & Balding 2002,
Genetics 162, 2025): the injections are simulations from the prior (the field's population, through the closure
weights), the image and measurement are the forward model, the eight features are the summary statistics, the 100
nearest injections are the accepted simulations, and the regression-adjusted log c values are draws from the
posterior of c given the source's features. The total is the posterior median times u. Because the simulations carry
the truth, the corrections for noise boosting near the detection limit, for light outside the aperture and for
neighbor light are learned, not modeled.

## Output

| column | unit | meaning |
|---|---|---|
| `total`, `total_err` | nJy | total flux and its 1-sigma error |
| `c_16`, `c_50`, `c_84` | | percentiles of c = total / u |
| `u`, `su` | nJy | point-source total and its noise |
| `flag_lookup_sparse` | | the source lies outside the well-sampled range of the injections (about 1% of sources) |
| `flag_depth` | | the local depth is unusually poor or undefined (input check) |

## What a field needs

The prepared images (detection and Kron images with errors, valid mask, PSFs, release segmentation and catalog;
`docs/inputs.md`) and one calibration: a noise model, about 96,000 realistic injections (about 12 minutes on eight
cores for a 7500 x 7500 px field), and for validation a second, independent injection set. `bkron run-all` does all of it
(`docs/recalibration.md`).

## Performance

Injection sets never used to build the method, four fields (MINERVA UDS LW and F444W, UNCOVER LW, GLIMPSE LW)
pooled; percent of sources at catalog S/N >= 7 (>= 20 where marked):

| test set | method | 4x too bright | 2x too bright | 4x too bright (S/N >= 20) | 2x too faint |
|---|---|---|---|---|---|
| Sersic injections | aperpy v1.2 | 3.91 | 10.77 | 2.65 | 0.34 |
| | **B-Kron** | **0.17** | **1.35** | **0.17** | **1.56** |
| real galaxies, re-injected | aperpy v1.2 | 3.45 | 10.38 | 3.70 | 0.10 |
| | **B-Kron** | **0.19** | **1.54** | **0.28** | **0.23** |

Median total / true by catalog S/N (Sersic injections): compact sources 1.09, 1.06, 1.04, 1.01 and extended sources
0.72, 0.81, 0.91, 0.99 at S/N 5-7, 7-10, 10-20, >= 20.

## Limitations

- **As realistic as the injections.** The training sources are Sersic profiles; re-injected real galaxies agree
  (table above), but unusual morphologies may not.
- **Faint extended galaxies.** Below S/N 20 no method can tell a faint extended galaxy from a compact one; B-Kron
  is unbiased on average but gives extended galaxies 70-90% of their light there.
- **Below S/N 5** totals are unbiased in the median but 2x too faint for 9-17% of the sources.
- **Over-subtracted backgrounds.** Where the image producer's background step removed part of a galaxy's own wings
  (the UNCOVER and GLIMPSE mosaics: about 10% between 2 and 4 Kron radii), injections do not see it and totals
  inherit it (`docs/inputs.md`).

## Alternative estimator

`[method] estimator = "eb"` selects EB-Kron, an empirical-Bayes model with an explicit likelihood and a prior
fitted to the real catalog (`docs/eb_kron.md`).
