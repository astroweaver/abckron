# abckron

Total fluxes of sources in JWST imaging catalogs, estimated by approximate Bayesian computation (ABC) on
source injections into the same images. The method is called ABC-Kron.

![Fraction of sources with totals 4x and 2x too bright at S/N >= 7, per field](docs/images/rates.png)

*Fraction of sources whose total flux is more than 4 or 2 times the true value, at S/N >= 7, for the SExtractor
Kron total (Kron flux with a PSF correction, as in the aperpy v1.2 catalogs) and for ABC-Kron. Sersic sources
injected into the MINERVA UDS, UNCOVER and GLIMPSE NIRCam LW images; none of these injections were used to
calibrate ABC-Kron. Pooled over the three fields: 5.1% and 14.0% (SExtractor Kron), 0.19% and 1.6% (ABC-Kron).*

## Method

Two flux measurements of each source are used:

- u, the point-source total: the flux in a small circular aperture divided by the encircled energy (EE) of the
  PSF at that radius. Its noise is small and nearly Gaussian, but it misses the outer light of extended sources.
- v, the Kron total: the flux in the Kron ellipse divided by the EE at the Kron radius. It includes the outer
  light, but its errors are large and skewed to high values by light from neighbors and by noise.

<p align="center"><img src="docs/images/ex_B.png" width="260" alt="isolated galaxy with the reference aperture and the Kron ellipse"></p>

*u is measured in the orange circle and v in the dashed Kron ellipse. Blue: the source's segment; red: other
segments.*

The total flux is T = c u, where c = T / u is 1 for a point source and larger for extended sources. ABC-Kron
estimates c by ABC with local-linear regression adjustment ([Beaumont, Zhang & Balding 2002, Genetics 162,
2025](https://doi.org/10.1093/genetics/162.4.2025)):

1. Sersic sources are injected into the images and detected and measured in the same way as the real sources.
   The injections are weighted so that their population matches the real catalog; this weighted population is
   the prior.
2. Each source is summarized by eight measured quantities: the magnitude and S/N of u, log v/u, the concentration
   log f(0.20")/f(0.48"), and four crowding measures (asymmetric light in an annulus around the Kron aperture,
   the fraction of the Kron aperture covered by other segments, the distance to the nearest other segment, and
   the asymmetric light within the source's own segment).
3. The 100 injections nearest to the source in these quantities are selected.
4. Within those 100, log c is regressed linearly on the summary quantities and each value is shifted to the
   source's. The adjusted values sample the posterior of c. The total is u times their median, and the error
   follows from their 16th and 84th percentiles.

Because the injections carry their true fluxes, the corrections for flux boosting near the detection limit, for
light outside the aperture and for light from neighbors come from the data, without a separate model for each.

![Posterior of c for four example sources](docs/images/neighbors.png)

*Posterior of c (gray: the 100 adjusted injections) for the four injected sources shown below. Blue: ABC-Kron
estimate and 16th-84th percentile range; black: true c; red: c from the Kron flux.*

<table>
<tr>
<td align="center"><img src="docs/images/ex_B.png" width="190"><br><b>B. Isolated galaxy</b></td>
<td align="center"><img src="docs/images/ex_D.png" width="190"><br><b>D. Neighbor light in the Kron ellipse</b></td>
<td align="center"><img src="docs/images/ex_A.png" width="190"><br><b>A. Compact source near a neighbor</b></td>
<td align="center"><img src="docs/images/ex_C.png" width="190"><br><b>C. Faint extended galaxy</b></td>
</tr>
<tr>
<td>S/N 35, true total 91.9 nJy. SExtractor Kron 0.93, ABC-Kron 0.94 times the true total.</td>
<td>S/N 21, true total 37.2 nJy. SExtractor Kron 2.82, ABC-Kron 0.88. The Kron ellipse includes the halo of the
bright neighbor at upper left. Injections with the same crowding measures have c near 1.2; the Kron flux gives
3.0.</td>
<td>S/N 11, true total 9.6 nJy. SExtractor Kron 2.85, ABC-Kron 1.15. Part of a neighbor lies inside the Kron
ellipse.</td>
<td>S/N 6.5, true total 28.1 nJy. SExtractor Kron 0.88, ABC-Kron 0.87.</td>
</tr>
</table>

*Injected galaxies in the MINERVA UDS LW image.*

Large galaxies of low surface brightness are underestimated at low S/N: at S/N 6-24, ABC-Kron recovers about 0.6
of the flux of galaxies with r_e = 0.7" (SExtractor Kron: 0.84). See `docs/method.md`.

## Installation

```bash
pip install "abckron @ git+https://github.com/ivolabbe/abckron@v0.4.1"
```

For development:

```bash
git clone https://github.com/ivolabbe/abckron && cd abckron
pip install -e '.[test]'
```

Dependencies: numpy, scipy, astropy, sep 1.4.x and matplotlib.

## Usage

A field needs its prepared images (detection and Kron images with their error maps, a valid-pixel mask, the
PSFs, and the segmentation map and catalog of the release; `docs/inputs.md`), a configuration file and a
calibration.

The configuration is a TOML file, because it is written and commented by hand. The calibrated model is a JSON
file, because it is written by the code and holds arrays (the noise model, the PSF growth curve and the
injections used by the lookup).

```bash
abckron init my-field --out configs      # writes my-field.toml and my-field.local.toml (machine paths)
abckron config configs/my-field.toml --local configs/my-field.local.toml --check
abckron run-all -c configs/my-field.toml --local configs/my-field.local.toml --runs runs
```

`run-all` builds the noise model, measures the field, runs the injections, calibrates and validates the model,
writes the totals (`runs/apply/v01/totals.fits`) and a diagnostic report, each step in its own run directory.
A 7500 x 7500 pixel field takes about 30 minutes on eight cores. The calibrated model is
`runs/calibrate/v01/model.json`. From Python, for example inside a catalog pipeline:

```python
import abckron

totals = abckron.catalog_totals("configs/my-field.toml", "runs/calibrate/v01/model.json",
                                local="configs/my-field.local.toml", report_dir="report")
```

`catalog_totals` measures the prepared images and applies the model. For a table already measured with
`abckron measure`:

```python
model = abckron.load_model("runs/calibrate/v01/model.json")
totals = model.apply(measured)
```

The column `cat_id` gives the row of the release catalog.

## Output

| column | unit | meaning |
|---|---|---|
| `det_id`, `cat_id`, `x`, `y`, `selected` | | detection, row in the release catalog (-1 if unmatched), position, release selection |
| `total`, `total_err` | nJy | total flux and its 1-sigma error |
| `c_16`, `c_50`, `c_84` | | percentiles of c = total / u |
| `u`, `su` | nJy | point-source total and its error |
| `flag_lookup_sparse` | | the source lies outside the range well covered by the injections (about 1% of sources) |
| `flag_depth` | | local noise level below 0.3 of the reference level (implausibly low error map) or undefined |

## Documentation

- `docs/method.md`: method, performance and limitations
- `docs/inputs.md`: prepared images and catalog
- `docs/config.md`: configuration keys
- `docs/recalibration.md`: calibration of a new field
- `docs/products.md`: run directories and output files
- `docs/eb_kron.md`: the empirical-Bayes estimator EB-Kron (`[method] estimator = "eb"`)

## Tests

```bash
pytest
```

Tests that compare with the MINERVA study code need its data in `tests/data`, which is not distributed; without
it they are skipped.

## Code provenance

`model.py` and `inject/render.py` are adapted from the MINERVA study
study code (see the module docstrings).
