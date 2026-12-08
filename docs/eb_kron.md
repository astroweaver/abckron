# EB-Kron: the empirical-Bayes estimator

`[method] estimator = "eb"` selects EB-Kron, an empirical-Bayes model with an explicit likelihood for the two
flux measurements and a prior on c fitted to the real catalog. The default estimator is ABC-Kron
(`docs/method.md`). The method versions v2.1, v2.1.1 and v2.1.2 are EB-Kron configurations; the tests reproduce
the v2.1 totals of the MINERVA study code.

## Measurements

Fluxes are in the image unit (nJy for `zeropoint_ab = 31.4`) and radii in pixels.

- Reference aperture A: the largest catalog aperture whose diameter is below the isophotal diameter
  2 sqrt(tnpix / pi), capped at `[method] max_aper_idx` (2 = 0.48"). With `max_aper_snr` finite the cap applies
  only to sources whose S/N in the uncapped aperture is below that value.
- u = F_A / EE(r_A), the circular flux on the Kron image (invalid pixels masked, no segment mask) over the
  encircled energy of the matched PSF, normalized to the release's point-source corrections (`ee_floors`).
  Its error is su = sigma(r_A) depth_eff / EE(r_A), with sigma(r) from the empty-aperture noise model and
  depth_eff = max(depth, `depth_floor`), where depth is the local median Kron-image error over the reference
  error of the noise model.
- v = F_K / EE(R_K), the flux in the Kron ellipse with other segments masked and without filling the masked
  area (`nofill`), over the encircled energy at the circularized Kron radius R_K. With `kron_floor_pix` > 0 a
  source with R_K below that radius uses the circular flux at that radius instead. Its error is
  sv = sigma(R_K) depth_eff sqrt(1 - m) / EE(R_K), with m the masked fraction of the ellipse (clipped at 0.8).
- rho, the correlation of the errors of u and v, comes from the noise model's correlation matrix of nested
  apertures.
- m_u = zeropoint_ab - 2.5 log10 max(u, 0.5 su) and A_iso = tnpix condition the prior.

## Likelihood

With E[u] = s and E[v] = c s:

    u = s + e_u,    v = c s + b e_u + k0 w,    b = rho sv / su,    k0 = sv sqrt(1 - rho^2),

where w is the Kron residual in noise units. Fractional systematic errors `f_sys` (1% on u, 2% on v by default)
are added in quadrature. The integral over s with a flat prior has a closed form (`model.log_likelihood`).

The residual w is not Gaussian, because neighbors add light to the Kron ellipse. Its distribution, the error
kernel, is a Gaussian mixture (up to three components) in each cell of environment and Kron size:

- Environment 2 (crowded): Kron masked fraction >= 0.05, nearest other detection within 1.5 R_K, or zeta_K above
  `zeta_k_crit`. Environment 0 (isolated): masked fraction < 1e-3 and nearest detection beyond
  `env_isolated_nn_rk` R_K. Environment 1 otherwise. zeta_K is the dipole amplitude of the light in the annulus
  R_K-2 R_K outside all segments, scaled to the noise in a circle of radius R_K; `zeta_k_crit = "calibrate"` sets
  it to the 99th percentile over isolated G injections.
- Kron size: R_K < 8, 8-16 and > 16 pixels (`[kernel] size_edges_pix`).
- The kernel is fitted by EM to the conditional residuals of G injections against their noiseless models
  (`[kernel] mode = "fit"`). A cell with fewer than `min_n` residuals is widened to the adjacent size classes.
  A frozen kernel (`mode = "frozen"`) is checked per cell by comparing the observed P(w > 3) and P(w > 10) of the
  field's G residuals with the kernel's; any |z| > 3 gives the verdict "refit".

## Kron-free sources

The Kron measurement is dropped, and the likelihood is flat in c (v = u, sv = 10^6 su, rho = 0), when:

- the source is crowded (any rule in `crowd_rules`: another segment within `crowd_d_seg_pix`; asymmetric light
  around the isophote above `crowd_zeta_iso_crit` in the noise units of the 0.70" circle; masked fraction of the
  2 r_iso circle at least `crowd_mfrac_iso2_min`) and its u has S/N below `switch_max_snr`;
- the halo guard fires: the own-segment dipole zown (light beyond the reference aperture on one side of the
  segment) over u exceeds `halo_crit`. The reference aperture and the prior area of these sources are capped at
  the 0.70" circle;
- the Kron flux is not finite.

Such a source gets u times the prior mean of c in its cell.

## Prior

g(c | m_u, log10 A_iso) is a nonparametric maximum-likelihood estimate (NPMLE) on a grid of 160 values of c,
log-spaced from 0.5 to 60. It is fitted by EM to the real catalog in Gaussian cells (0.4 mag, 0.15 dex) around a
grid of magnitude and area centers, so it deconvolves the measurement errors and uses no injections.
`em_init = "mag_marginal"` and `em_exclude_flat = true` start each cell from the magnitude-marginal prior and fit
on the sources with a Kron measurement only. `area = "isodep"` conditions on A_iso depth_eff^beta instead of A_iso.

## Posterior and errors

The total is the posterior mean of T = c s over the c grid and the kernel components. c_16, c_50 and c_84 are
percentiles of the posterior of c. `total_err` is the posterior standard deviation times f_err of the source's
class (environment 0, 1 or 2 with the Kron measurement used, or Kron dropped). With `[errors] inflation =
"calibrate"`, f_err is the 68th percentile of |pull| per class over closure-weighted R injections at S/N >= 5; a
class with fewer than 30 injections keeps f_err = 1.

## Output

`total`, `total_err`, `c_mean`, `c_16`, `c_50`, `c_84`, `u`, `su`, `m_u`, `lg_area`, `aper_idx`, `env`, and the
flags `flag_kron_dropped`, `flag_crowded` (crowding rule, at any S/N), `flag_halo` with `zown_u`,
`flag_kron_masked` (nearest other segment within 2.5 pixels or Kron masked fraction >= 0.5), `flag_depth`
(depth < 0.3) and `flag_prior_sparse` with `prior_n_eff` (fewer than 5 effective catalog sources with a Kron
measurement behind the prior at the source's position).

## Versions

| key | v2.1 | v2.1.1 | v2.1.2 |
|---|---|---|---|
| `[method] switch_max_snr` | 20 | 20 | inf |
| `[method] env_isolated_nn_rk` | 3 | 3 | 2 |
| `[method] halo_crit` | 0.53 | 0.53 | 0.5 |
| `[method] depth_floor` | 0 | 0.3 | 0.3 |
| `[prior] em_init`, `em_exclude_flat` | uniform, false | mag_marginal, true | mag_marginal, true |
| `[kernel] mode` | frozen (MINERVA) | frozen (MINERVA) | fit |
| `[method] zeta_k_crit` | 1.894 | 1.894 | calibrate |
| `[errors] inflation` | none | calibrate | calibrate |

## Limitations

- A source within about 2.5 pixels of another segment loses part of its own light under the neighbor's segment
  in the Kron flux without fill (`flag_kron_masked`).
- The prior acts on c, not on the flux: near the detection limit the flux is boosted as much as an aperture flux.
- Point sources get the galaxy population's prior on c.
- Kron-free and halo-flagged sources take the population prior of their cell.
