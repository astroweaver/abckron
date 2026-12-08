# abckron

ABC-Kron: total fluxes for JWST catalogs that stay reliable for faint, crowded and extended sources.

![ABC-Kron and SExtractor Kron: fraction of sources 4x and 2x too bright at S/N >= 7, per field](docs/images/rates.png)

On realistic injections never used to build it (MINERVA LW, UNCOVER LW, GLIMPSE LW), 0.19% of sources at S/N >= 7
come out 4x too bright and 1.6% 2x too bright, against 5.1% and 14.0% for SExtractor Kron (the Kron flux with a PSF
correction, as in aperpy v1.2).

## How it works

Every source has two flux measurements that are noisy in different ways:

- **u, the aperture flux**: flux in a small circular aperture divided by the PSF's encircled energy (EE) there.
  This is the total if the source were a point source. Its noise is small and close to Gaussian, but it misses the
  light of extended galaxies.
- **v, the Kron flux**: flux in the Kron ellipse divided by EE at the Kron radius. It captures extended light, but
  it is noisy, and its errors have a heavy tail toward too bright (neighbor light, noise boosting the ellipse).

<p align="center"><img src="docs/images/ex_B.png" width="260" alt="isolated galaxy with the reference aperture and the Kron ellipse"></p>

*u is measured in the orange circle, v in the dashed Kron ellipse. Blue outline: the source's segment; red: other
segments.*

The total is u x c, with c = total / u: 1 for a point source, larger for extended galaxies. ABC-Kron estimates c by
approximate Bayesian computation with local-linear regression adjustment ([Beaumont, Zhang & Balding 2002,
Genetics 162, 2025](https://doi.org/10.1093/genetics/162.4.2025)):

1. **Simulate.** Inject realistic galaxies into the same images and measure them exactly like real sources;
   weight them so they follow the field's real population (the prior).
2. **Summarize.** Describe every source by eight measured features: magnitude and S/N of u, Kron flux over u,
   concentration (flux in 0.2" over 0.48"), and four crowding measures (one-sided light around the Kron aperture,
   masked fraction of the Kron aperture, distance to the nearest other segment, one-sided light in its own segment).
3. **Accept.** Take the 100 injections whose features are closest to the source's.
4. **Adjust.** Within those 100, fit how log c changes with the features and shift each to the source's features.
   The adjusted values are draws from the posterior of c; the total is u times their median, the error their
   16-84% range.

Noise boosting near the detection limit, light outside the aperture and neighbor light are thereby corrected against
the truth, without a model for each.

![Posterior of c for four example sources](docs/images/neighbors.png)

*The 100 nearest injections (gray, after adjustment) give the posterior of c for four injected sources (below); blue:
ABC-Kron's estimate and its 16-84% range; black: the true c; red: the Kron flux's c.*

<table>
<tr>
<td align="center"><img src="docs/images/ex_B.png" width="190"><br><b>B. Isolated galaxy</b></td>
<td align="center"><img src="docs/images/ex_D.png" width="190"><br><b>D. Neighbor light in the Kron ellipse</b></td>
<td align="center"><img src="docs/images/ex_A.png" width="190"><br><b>A. Crowded compact source</b></td>
<td align="center"><img src="docs/images/ex_C.png" width="190"><br><b>C. Faint extended galaxy</b></td>
</tr>
<tr>
<td>S/N 35. True 91.9 nJy; SExtractor Kron 0.93x, <b>ABC-Kron 0.94x</b>: all agree.</td>
<td>S/N 21. True 37.2 nJy; SExtractor Kron 2.82x, <b>ABC-Kron 0.88x</b>: the Kron ellipse takes in a bright
neighbor's halo; injections with the same crowding signature put c at 1.2, not the Kron value 3.0.</td>
<td>S/N 11. True 9.6 nJy; SExtractor Kron 2.85x, <b>ABC-Kron 1.15x</b>: a neighbor's wing lies inside the Kron
ellipse; ABC-Kron discounts it.</td>
<td>S/N 6.5. True 28.1 nJy; SExtractor Kron 0.88x, <b>ABC-Kron 0.87x</b>: isolated and faint; ABC-Kron follows
the Kron flux.</td>
</tr>
</table>

*Injected galaxies in the MINERVA LW image; "x" is the estimate divided by the true total.*

**Known limitation.** Large, low-surface-brightness galaxies at low S/N (r_e >= 0.5" at S/N < 25) have few
look-alikes among the injections and come out too faint (about 0.6 of their light at r_e 0.7"). See
`docs/method.md`.

## Install

```bash
pip install "abckron @ git+https://github.com/ivolabbe/abckron@v0.4.0"          # as a dependency
```

or, for development:

```bash
git clone https://github.com/ivolabbe/abckron && cd abckron
pip install -e '.[test,plots]'
```

Requires numpy, scipy, astropy and sep 1.4.x.

## Use

A field needs its prepared images (detection and Kron images with errors, valid mask, PSFs, the release
segmentation and catalog; `docs/inputs.md`), one config and one calibration:

```bash
abckron init my-field --out configs        # annotated config + my-field.local.toml for machine paths
# fill in the paths (my-field.local.toml) and the release's detection and aperture settings (my-field.toml)
abckron config configs/my-field.toml --local configs/my-field.local.toml --check
abckron run-all -c configs/my-field.toml --local configs/my-field.local.toml --runs runs
```

`run-all` builds the noise model, measures the field, runs the injections, calibrates, validates and writes the
totals (`runs/apply/v01/totals.fits`), each step in a versioned run directory (about 30 minutes on eight cores for a
7500 x 7500 px field). Afterwards, from Python (e.g. inside aperpy):

```python
import abckron

totals = abckron.catalog_totals("configs/my-field.toml", "runs/calibrate/v01/ebmodel.json",
                                local="configs/my-field.local.toml")
```

or for a table that was already measured with `abckron measure`:

```python
model = abckron.load_model("runs/calibrate/v01/ebmodel.json")
totals = model.apply(measured)
```

Join the result to the release catalog on `cat_id`.

## Output

| column | unit | meaning |
|---|---|---|
| `det_id`, `cat_id`, `x`, `y`, `selected` | | detection, release-catalog row (-1 if unmatched), position, release selection |
| `total`, `total_err` | nJy | total flux and its 1-sigma error |
| `c_16`, `c_50`, `c_84` | | percentiles of the correction c = total / u |
| `u`, `su` | nJy | point-source total and its noise |
| `flag_lookup_sparse` | | outside the well-sampled range of the injections (about 1% of sources) |
| `flag_depth` | | local depth unusually poor or undefined |

## Documentation

- `docs/method.md`: the method, its performance and limitations
- `docs/inputs.md`: the prepared images and catalog a field needs
- `docs/config.md`: every config key
- `docs/recalibration.md`: the calibration steps and their checks
- `docs/products.md`: run directories and files
- `docs/eb_kron.md`: the alternative empirical-Bayes estimator (`[method] estimator = "eb"`)

## Tests

```bash
pytest
```

Tests that compare with the MINERVA study need its data in `tests/data` (not distributed) and are skipped without
them.

## Code provenance

`model.py` and `inject/render.py` are ported from the MINERVA study
study code; see the module docstrings.
