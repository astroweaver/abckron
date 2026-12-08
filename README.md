# abckron

ABC-Kron: total fluxes for JWST catalogs that stay reliable for faint, crowded and extended sources.

Each source's total is its point-source flux u (a small aperture over the PSF's encircled energy) times a correction
c estimated by approximate Bayesian computation on realistic injections into the same images: the 100 injected
sources whose measured properties (magnitude, S/N, Kron flux over u, concentration, four crowding measures) are
closest to the source's give, after a local-linear regression adjustment, the posterior of c; the total is u times
its median. Noise boosting, light outside the aperture and neighbor light are thereby corrected against the truth.
On injection sets never used to build it (four fields), 0.17% of sources at S/N >= 7 come out 4x too bright,
against 3.9% for aperpy v1.2. Method: `docs/method.md`.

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
