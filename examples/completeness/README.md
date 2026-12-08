# Completeness and magnitude transfer for luminosity functions

The injections of `abckron run` give, for any assumed population of sizes and magnitudes:

- the completeness C(m_true, depth): the fraction of injected sources that are detected (not pre-existing, not
  absorbed by a brighter source) with S/N >= 5 (or another cut) in the catalog color aperture, per bin of true total
  magnitude and of the local depth factor (the image's noise at the injected position relative to its reference
  value; larger is shallower);
- the magnitude transfer P(m_obs | m_true): the median and 16-84% range of m_obs - m_true of those sources, for
  SExtractor Kron and for ABC-Kron, per bin of true magnitude, and of m_true - m_obs per bin of observed magnitude;
- the observed magnitude distribution of a model luminosity function, by reweighting the injections
  (`InjectionSample.observed_fraction`).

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

2. Quantities binned in observed magnitude (`transfer.ecsv` rows with `binned_in = observed`, V_eff-style
   corrections) depend on the LF: give it with `--lf`.

3. ABC-Kron's totals of individual sources are posterior medians under the field's population. For the LF, use them
   through the forward model (option 1), which uses the transfer measured for ABC-Kron itself, and apply no further
   Eddington correction to them.

## Coverage

The weights are only as good as the number of injections near the target population. `completeness.json` gives the
fewest effective injections n_eff = (sum w)^2 / sum w^2 in a 0.25 mag bin where the completeness is between 5 and
95%; the error of C is sqrt(C (1 - C) / n_eff). For the 192,000 R injections of MINERVA UDS LW, a median r_e of 0.06"
at 27 mag keeps n_eff >= 112 per bin in each third of the depth range (error of C <= 0.02); a median of 0.04" gives
n_eff >= 51 (<= 0.035). For priors more compact than about 0.05", inject an R set drawn around smaller sizes
(`[inject.R] re_at_pivot_arcsec`) and pass that set with its configuration.
