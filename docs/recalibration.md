# Calibrating a new field

A model belongs to one field and one data reduction: the noise model, the injections and the prior depend on
the images, the depth and the source population. This page lists the steps, the commands and the checks at each
step. Method: `docs/method.md`; images: `docs/inputs.md`; configuration keys: `docs/config.md`.

## What is calibrated per field

| part | how |
|---|---|
| prepared images, PSFs, encircled-energy normalization (`ee_floors`) | made for the field (`docs/inputs.md`) |
| noise model | `abckron noise`: empty-aperture noise and its correlation between nested apertures |
| detection, aperture set, Kron parameters | copied from the release's aperpy configuration, so that the detections reproduce the release |
| R injections | 96,000 trials: the lookup of ABC-Kron, the closure weights, and f_err of EB-Kron |
| G injections | 12,000 trials: zeta_k_crit and the error kernel |
| closure weights | fitted to the field's catalog (`[validate] closure = "fit"`) |
| prior of EB-Kron | fitted to the field's full catalog |
| prior magnitude grid | `"auto"` (bright cluster members can lie above m = 19) |

The pixel-based constants (crowding distances, annulus radii, Kron-size classes) transfer at a pixel scale of
0.04" and a matched PSF similar to F444W ("Other pixel scales" in `docs/config.md`).

A model applies only to tables measured with its own noise model, because the measured `depth` column is the
local error over that model's reference error. `abckron measure --noise` accepts the `model.json` itself, and
`apply`, `calibrate` and `validate` refuse a table whose `ERR_REF` or `NOISESHA` metadata belong to another noise
model.

## Commands

```bash
abckron init uncover-lw --out configs     # configs/uncover-lw.toml and configs/uncover-lw.local.toml
# set the machine paths in uncover-lw.local.toml and the field values in uncover-lw.toml (step 1)
abckron config configs/uncover-lw.toml --local configs/uncover-lw.local.toml --check
abckron run-all -c configs/uncover-lw.toml --local configs/uncover-lw.local.toml --runs runs
```

`run-all` runs the steps below, each into its own `runs/<stage>/vNN`, and records them in
`runs/run-all/vNN/state.json`. `--resume runs/run-all/vNN` continues an interrupted run (finished steps are reused,
an unfinished injection continues from its chunk files). `--use STEP=PATH` takes an existing product instead of
running a step, `--skip STEP` leaves out an injection set, `validate`, `apply` or `report`, and `--no-reuse`
injects again even when an identical injection table exists. The same steps as single commands:

```bash
C=(-c configs/uncover-lw.toml --local configs/uncover-lw.local.toml --runs runs)
N=runs/noise/v01/noise_model.json
abckron noise "${C[@]}"
abckron measure "${C[@]}" --noise $N
abckron check-catalog "${C[@]}" --measured runs/measure/v01/measured.fits --offset-pix 0
abckron inject "${C[@]}" --noise $N --design G --n 12000 --seed 101 --workers 8
abckron inject "${C[@]}" --noise $N --design R --n 96000 --seed 102 --workers 8
abckron calibrate "${C[@]}" --noise $N --real runs/measure/v01/measured.fits \
    --inject-G runs/inject/v01/inject_G_s101.fits --inject-R runs/inject/v02/inject_R_s102.fits
abckron inject "${C[@]}" --noise $N --design G --n 12000 --seed 201 --workers 8     # validation sets
abckron inject "${C[@]}" --noise $N --design R --n 96000 --seed 202 --workers 8
abckron validate "${C[@]}" --model runs/calibrate/v01/model.json \
    --sets runs/inject/v03/inject_G_s201.fits runs/inject/v04/inject_R_s202.fits --real runs/measure/v01/measured.fits
abckron apply --model runs/calibrate/v01/model.json --catalog runs/measure/v01/measured.fits --out totals.fits
```

(`C` is a bash or zsh array; `"${C[@]}"` expands it in both shells.)

For a 7500 x 7500 pixel field with about 20,000 sources, the noise model and the measurement take about 15 and 20
seconds, an injection trial about 50 ms per process (96,000 trials: 9-15 minutes with eight processes), and the
calibration under a minute. Each process uses one numerical thread; `--workers` and `[pipeline] workers` set the
number of processes. `noise` and `measure` hold the images in memory (about 30 bytes per pixel).

## Steps and checks

1. Configure (`abckron init`). Copy the detection settings, the aperture set and the Kron parameters from the
   release's aperpy run, and the point-source corrections `ee_floors` from the release catalog
   (`abckron floors --catalog CATALOG.fits` prints the line; the template leaves it empty, which is an error until
   it is set). Set `[inject] block_pix` so that the image holds at least 4 x 4 sky blocks: the blocks are the
   resampling unit of the bootstrap, and `inject` and `validate` warn below 8 blocks. Set the upper limit of
   `[inject.R] mag` to the 5-sigma point-source depth in the smallest aperture plus 2.2 mag (MINERVA UDS LW:
   29.3 + 2.2). For another pixel scale read "Other pixel scales" in `docs/config.md`. Check the file with
   `abckron config F.toml --local L.toml --check`.
2. Noise (`abckron noise`). Compare sigma(r) with the release's empty-aperture depths, and inspect the depth map in
   `empty_apertures.npz`. A depth near 0 marks error pixels that are too small; `depth_floor = 0.3` bounds their
   effect and `flag_depth` marks them.
3. Measure and compare with the release (`abckron measure`, `abckron check-catalog`). For the matched sources
   `check-catalog` gives the 5/16/50/84/95% quantiles of the position offsets, the agreement of `use_aper`, and the
   ratios of the aperture flux, Kron flux, Kron radius and semi-major axis to the catalog's. The medians should be
   1.000; otherwise the detection or aperture settings differ from the release. Some releases measured the
   photometry at an offset from the detection centroid (MINERVA v1.2: 1 pixel in x and y); `--offset-pix 0` and
   `1` show which. Reference for MINERVA UDS LW with the right offset (20,703 sources): `use_aper` agreement 0.997;
   aperture-flux ratio 0.981, 1.000, 1.000, 1.000, 1.000; Kron-flux ratio 0.990, 1.000, 1.000, 1.000, 1.007.
4. Inject (`abckron inject`), with seeds not used before. In MINERVA about 62% of the G trials and 24% of the R
   trials are detected and scored; the counts are in each run's `MANIFEST.json`.
5. Calibrate (`abckron calibrate`). Check in `calibration.json` and the log, which warns about each of these:
   - the lookup: the number of R injections in the training table (20,000-32,000 per 96,000 trials in the
     MINERVA, UNCOVER and GLIMPSE images);
   - zeta_k_crit and the number of isolated G injections behind it (at least 1,000; one 12,000-trial set gives
     about 1,300). Values between 1.4 and 2.4 give the same failure rates within 0.15 percentage points;
   - the error kernel: with `mode = "fit"`, the cells that stayed below `min_n` after widening
     (`kernel.fit_cells`); with `mode = "frozen"`, the verdict of the tail test (`keep`, `refit` or `untested`);
   - the prior of EB-Kron: the cells with fewer than 5 and 20 effective sources with a Kron measurement;
   - f_err per class, and the classes that kept 1 for lack of R injections.

   `abckron plot-prior --model runs/calibrate/v01/model.json --real runs/measure/v01/measured.fits --out atlas.png`
   draws the prior of EB-Kron.
6. Validate (`abckron validate`) on G and R sets with new seeds. `validate` refuses a set that was used for the
   calibration unless `--allow-calibration-sets` is given (the report is then marked `"in_sample": true`). It prints
   the failure rates per model and set, and for two models the paired differences with 95% bootstrap intervals.
7. Apply (`abckron apply`). The output has the columns listed in `docs/products.md`, the identifier columns of
   the measured table, a `.manifest.json` file and the diagnostic report.

## Reusing injections

`abckron run-all` and `abckron inject` reuse an earlier `inject_<design>_s<seed>.fits` under `--runs` when it was
made with the same noise model (`NOISESHA`), the same measurement settings (`MEASSHA`), the same design
(regenerated from the configuration, the number of trials, the seed and the valid mask), and holds every column the
configuration reads. `--no-reuse` (run-all) and `--force-new` (inject) inject again; `--use STEP=PATH` names a table.
New images, a new noise model, or changed detection, photometry or `[inject]` settings require new injections. A
catalog re-measured from the same images does not.

## Applying to a larger catalog

The injections sample the prepared image, and `apply` may run on a larger catalog of the same mosaic. Between the
deep and shallow halves of one image, the error kernel and zeta_k_crit carry over (failure rates change by less
than 0.7 percentage points), but the prior of EB-Kron does not (2x too faint changes by 2-5 points): fit it on the
full catalog that the model is applied to. Regions that differ from the injected area in more than depth, such as
cluster cores or other observing programs, need their own injections.

## Not in the package

Image preparation from the mosaics, and detection in tiles for mosaics too large to hold in memory.
