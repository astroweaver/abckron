# Calibrating abckron for a new field

A model is calibrated for one field and one data reduction. Applying the MINERVA model to another field
transfers a prior fitted to MINERVA's population at MINERVA's depth: the prior g(c | m, A) describes how much
light lies outside the reference aperture for sources of a given magnitude and area, which changes with depth
(at fixed magnitude the isophotal area of deep sources is larger) and with the population (cluster members,
intracluster light). This page lists what has to be redone, the commands, and the checks to run at each step.
Method: `docs/method.md`; inputs: `docs/inputs.md`; every key: `docs/config.md`.

## What is field-specific and what transfers

| part | status | why |
|---|---|---|
| prepared images, units, PSFs, EE normalization (`ee_floors`) | new | data (`docs/inputs.md`) |
| noise model | always rebuilt (`abckron noise`) | depth and drizzle correlations |
| prior g(c \| m, A) | always refitted on the field's own catalog (the full catalog that is applied to) | population at that depth; a shared prior failed near the detection limit (section "Tested and not adopted") |
| beta of the depth-rescaled area (v3 only) | fitted on the field (`binned_slope`) | depth map; MINERVA's region rule needs its bimodal depth map |
| prior magnitude grid | `"auto"` | bright members of cluster fields lie above m = 19 |
| zeta_k_crit | the field's isolated G injections (`zeta_k_crit = "calibrate"`; one 12,000-trial G set gives about 1,300, step 6) | noise correlation and PSF; empty-sky, real-isolated and MINERVA values gave failure rates within 0.15 points of each other (study v08, MINERVA kernel) |
| error kernel | **needs G injections** (one 12,000-trial set, under 2 min on eight cores): tail test against a frozen kernel, refit if it fails | the only ingredient that needs injections: its tails come from neighbor light, segmentation and noise correlation, and the truth is needed to measure them. Study v08: no field's kernel transfers to another (2x faint off by 1.3-4 points) except MINERVA LW to F444W from the same mosaics |
| f_err | the field's R injections, or the MINERVA LW numbers (template comment) | errors only, no total depends on it; with the MINERVA kernel the MINERVA numbers gave 71-77% of point and compact sources within 1 sigma at S/N >= 5 (own calibration: 67-83%; study v08); with the field's own kernel untested |
| closure weights | fitted to the field (`closure = "fit"`) | population |
| detection, aperture set, Kron parameters | copied from the release's aperpy configuration, to reproduce its objects | the method emulates the release; other settings work when the G set and the calibration use them too (MINERVA LW with threshold 2.0, minarea 5, deblend_cont 5e-3: lower failure rates and 27-36% fewer injections detected; study v06) |
| c grid, crowding thresholds (noise units, pixels), halo_crit, switch crossover, D048 cap, prior cell widths, kernel size classes | transfer at the same pixel scale (0.04 arcsec) and a similar matched PSF | method constants (`docs/config.md`, "Other pixel scales") |

A model is applied only to tables measured with its own noise model (the same prepared images): the measured
`depth` column is the local error over the noise model's reference error `err_ref`. `abckron measure --noise`
accepts the `ebmodel.json` itself, and `apply`, `calibrate` and `validate` refuse a table whose `ERR_REF` or
`NOISESHA` metadata belong to another noise model.

## Commands

With prepared images (`docs/inputs.md`):

```bash
abckron init uncover-lw --out configs     # configs/uncover-lw.toml, uncover-lw.local.toml and the MINERVA frozen kernel
# fill in the machine paths in uncover-lw.local.toml and the field values in uncover-lw.toml (step 1)
abckron config configs/uncover-lw.toml --local configs/uncover-lw.local.toml --check
abckron run-all -c configs/uncover-lw.toml --local configs/uncover-lw.local.toml --runs runs
```

`run-all` runs the steps below in order, each into its own `runs/<stage>/vNN`, and records them in
`runs/run-all/vNN/state.json`. After an interruption, `--resume runs/run-all/vNN` reuses finished steps and
continues an unfinished injection from its chunk files. `--use measure=PATH` takes an existing product
instead of running a step; `--skip inject_G_val` (or the other validation sets, `validate`, `apply`)
leaves a step out. The same steps as single commands (`C` is a bash or zsh array; `"${C[@]}"` expands it in
both shells, a plain string `$C` is not split by zsh):

```bash
C=(-c configs/uncover-lw.toml --local configs/uncover-lw.local.toml --runs runs)
N=runs/noise/v01/noise_model.json
abckron noise "${C[@]}"
abckron measure "${C[@]}" --noise $N
abckron check-catalog "${C[@]}" --measured runs/measure/v01/measured.fits --offset-pix 0
abckron inject "${C[@]}" --noise $N --design G --n 12000 --seed 101 --workers 8
abckron inject "${C[@]}" --noise $N --design R --n 12000 --seed 102 --workers 8
abckron calibrate "${C[@]}" --noise $N --real runs/measure/v01/measured.fits \
    --inject-G runs/inject/v01/inject_G_s101.fits --inject-R runs/inject/v02/inject_R_s102.fits
abckron inject "${C[@]}" --noise $N --design G --n 12000 --seed 201 --workers 8     # fresh validation sets
abckron inject "${C[@]}" --noise $N --design R --n 12000 --seed 202 --workers 8
abckron validate "${C[@]}" --model runs/calibrate/v01/ebmodel.json \
    --sets runs/inject/v03/inject_G_s201.fits runs/inject/v04/inject_R_s202.fits --real runs/measure/v01/measured.fits
abckron apply --model runs/calibrate/v01/ebmodel.json --catalog runs/measure/v01/measured.fits --out totals.fits
```

Compute on one thread: about 13 s for the noise model, 21 s for the measurement and 35 s for the prior of a
7500 x 7500 px field with 20,700 sources; injections take about 50 ms per trial per process (12,000 trials:
10 minutes on one process, under 2 on eight). Keep the total number of processes within the machine's budget (`--workers`,
`[pipeline] workers`); every process uses one numerical thread. Memory: `noise` and `measure` hold the images
in memory, about 25 and 30 bytes per pixel (1.7 GB for MINERVA's 5.6e7 px, 12 GB for a 20,000 x 20,000 px
mosaic); tiled detection is not implemented, so measure large mosaics in cutouts on a machine with the memory
(a cluster node) and copy only the products back.

## Steps and checks

1. **Configure** (`abckron init`). Take the detection block, aperture set and Kron parameters from the
   release's aperpy run, and the point-source floors `ee_floors` from the release catalog
   (`abckron floors --catalog SUPER_CATALOG.fits` prints the line; the template leaves it empty so that a
   missing value is an error, not MINERVA's normalization). Set `[inject] block_pix` so that the image holds
   at least 4 x 4 sky blocks (block_pix <= the shorter image side / 4): the blocks are the unit of the
   paired bootstrap, and with one or two blocks the bootstrap intervals collapse (`inject` and `validate` warn below 8 blocks, and `validate`
   then reports no intervals). Set the upper limit of `[inject.R] mag` to the field's 5-sigma point-source
   depth in the smallest aperture plus 2.2 mag, as MINERVA (5-sigma depth 29.3 at depth factor 1, upper
   limit 31.5); the lower limit sets the bright coverage (MINERVA 21). For a cluster field use the same BCG and
   intracluster-light treatment as the release detection images. Choose the method: the template is v2.1.1;
   the keys marked "v3" in the template give v3. At a pixel scale other than 0.04 arcsec read
   `docs/config.md`, "Other pixel scales". Finish with `abckron config F.toml --local L.toml --check`.
2. **Noise** (`abckron noise`). Check sigma(r) against the release's empty-aperture depths, err_ref, and the
   depth map (`empty_apertures.npz`). A depth factor near 0 marks broken error pixels; `depth_floor = 0.3`
   protects the totals (B2) and `flag_depth` marks them.
3. **Measure and check the emulation** (`abckron measure`, `abckron check-catalog`). The measured table must
   reproduce the release for the matched sources before anything else is calibrated. `check-catalog`
   reports, as 5/16/50/84/95% quantiles: positions (`x`, `y` against the catalog's), `use_aper` agreement
   (from `tnpix` against the catalog's `use_aper`), the flux in `use_aper` against `faper_KRON` x
   `[catalog] flux_unit_njy`, `f_auto` against `fauto_KRON`, `kron_factor` against `kron_radius` and `a`
   against `a_image`. A SUPER catalog has no isophotal area and no per-aperture fluxes, so `tnpix` and the
   other apertures cannot be checked from it. MINERVA v1.2 measured its photometry 1 px off the detection
   centroid, at (x + 1, y + 1) (an index convention of the production run; its catalog positions agree with
   the detections, median offset 0), and the package measures at the centroid on purpose. With
   `--offset-pix 1` the flux is also measured at the release's position: on a 1500 x 1500 px MINERVA
   sub-region (565 matched sources) it then agrees (ratio 0.98, 1.000, 1.000, 1.000, 1.000 at the five
   quantiles), while at the centroid the ratio is 0.99, 1.01, 1.08, 1.18, 1.23. Reference values on all 20,703 matched MINERVA sources (study
   `runs/v01/validation/emulation_validation.json`, offset photometry): use_aper agreement 0.997, a ratio
   0.989/1.000/1.000/1.000/1.010, Kron radius ratio 0.995/1.000/1.000/1.000/1.011, faper ratio
   0.981/1.000/1.000/1.000/1.000, fauto ratio 0.990/1.000/1.000/1.000/1.007. Find the release's offset first
   (try `--offset-pix 0` and `1`); with the right offset, ratios that are not 1.000 at the median mean that
   the detection or aperture settings do not reproduce the release.
4. **Inject** G and R with new seeds (`abckron inject`). The G set (every sky block) calibrates zeta_k_crit and tests
   or fits the kernel; the R set calibrates f_err. Check the detected and scored fractions in the MANIFEST
   against MINERVA's (12,000-trial development sets): G 62-63% detected, 61-62% scored; R 24-25% detected,
   23-24% scored. Images wider than 7500 px are fine (block ids
   fixed, B4).
5. **Kernel decision.** `abckron calibrate` with `[kernel] mode = "frozen"` runs the tail test
   (`calibration.json` -> `kernel.tail_test`; `abckron info` shows the verdict in the provenance). Per
   (environment, Kron size) cell with at least `[kernel] min_n` = 100 usable G residuals it compares the
   observed P(w > 3) and P(w > 10) with the kernel's. Verdicts: "keep" (no |z| above 3: use the frozen
   kernel), "refit" (calibrate again with `--kernel fit` and compare both models with `abckron validate` on the
   validation sets), "untested" (no cell reached min_n: inject more G trials; the kernel is adopted untested
   with a WARNING). With one 12,000-trial G set on MINERVA LW (about 7,300 scored rows, 5,100 usable
   residuals) 8 of the 9 cells reach 100 (the large isolated cell holds 23-28) and the frozen kernel is kept. A fit (`--kernel fit`) widens a sparse cell to the other size
   classes of its environment; a cell still below min_n is fitted anyway, with a WARNING, and listed in
   `calibration.json` (`kernel.fit_cells`) and the model provenance (`kernel_sparse_cells`). For a cluster,
   run the test separately on injections in the core and in the outskirts (two injection tables restricted
   by position).
6. **Calibrate** (`abckron calibrate`). Check in `calibration.json` and the log (calibrate logs a WARNING for
   each of the problems below):
   - zeta_k_crit (MINERVA 1.89 with the v2.1 inputs) and the number of isolated injections behind it. It is
     the 99th percentile, so it rests on about 1% of them: below 1,000 isolated injections calibrate warns.
     One 12,000-trial MINERVA LW G set gives about 1,300 isolated injections and 1.64-1.72 (two seeds; the
     v06 inputs, all sky blocks). Values from 1.4 to 2.4 gave the same failure rates within 0.15 points
     (study v08), so this precision is enough.
   - v3 only (`area = "isodep"`, `beta = "calibrate"`): beta with its error `beta_err` and the lg depth range
     of its bins `lgdep_span_dex` (MINERVA: 0.528 +- 0.034 by `region_ratio` over 0.49 dex, 0.558 +- 0.012 by
     `binned_slope` over 0.63 dex). Below 0.3 dex the depth
     contrast cannot constrain beta and calibrate warns; use `area = "iso"` or a fixed beta there. v2.1.1
     fixes beta = 0 (`area = "iso"`), and there is nothing to check.
   - the prior grid, the cells with Kron-used n_eff below 5 and 20, and the final duality gap of the EM
     (`prior.fit`: median, maximum and the cells above 1e-3; MINERVA v3 after 250 iterations: 122 of 364
     cells above 1e-3; stopping cells at a gap of 1e-3 instead changes no total by more than 0.001 mag).
   - f_err per class and its counts. A class with fewer than 30 R injections at catalog S/N >= 5 keeps
     f_err = 1 and is listed under `fallback` (and marked in `abckron info`). MINERVA's 12,000-trial R sets
     give about 1,000, 670, 680 and 390 rows in env 0, env 1, env 2 (Kron used) and Kron dropped; use at least
     4,000 R trials (about 130 in the smallest class) and preferably 12,000.

   Draw the prior:
   `abckron plot-prior --model runs/calibrate/v01/ebmodel.json --real runs/measure/v01/measured.fits --out atlas.png`.
7. **Validate** on fresh G and R sets: seeds never used for calibration (`validate` refuses a set that has
   the file checksum, or the design and seed, of a set in the model's provenance, unless
   `--allow-calibration-sets` is given; the report is then marked `"in_sample": true`). Fit the R closure
   weights to the field (`[validate] closure = "fit"`, `--real`). The log and the run README print the rates
   of each model for G, R and pooled sets (and, for two models, the paired differences with their 95%
   block-bootstrap intervals). Compare with MINERVA v2.1 on its six development sets (percent; G unit weights,
   R closure-weighted):

   | sets | 4x S/N>=5 | 2xB S/N>=5 | 2xF S/N>=5 | 4x S/N>=20 | 2xB S/N>=20 | 2xF S/N>=20 |
   |---|---|---|---|---|---|---|
   | G (3 sets) | 0.101 | 1.35 | 14.18 | 0.168 | 1.13 | 4.04 |
   | R (3 sets) | 0.454 | 2.94 | 2.23 | 0.392 | 1.44 | 0.71 |
   | pooled | 0.202 | 1.81 | 10.76 | 0.228 | 1.21 | 3.14 |

   and with the references `ideal_tc` and `ref_true`. Only if the field is clearly worse, re-select
   thresholds on development sets and keep a further held-out pair for the final score.
8. **Apply** and publish the totals with `flag_kron_dropped`, `flag_crowded`, `flag_halo` with `zown_u`,
   `flag_kron_masked`, `flag_depth` and `flag_prior_sparse`. `abckron apply` copies `det_id`, `cat_id`, `x`,
   `y` and `selected` (`--keep` chooses others) and writes `totals.fits.manifest.json` next to the table.

## Comparing priors across fields

`abckron plot-prior --model A.json --compare B.json --labels MINERVA,UNCOVER --out cmp.png` draws log10 of
the ratio of the prior medians on the common cells where both models have Kron-used n_eff >= 20. Compare on
the depth-robust axis (both models `area = "isodep"`, each with its own beta; the command warns and marks the
figure when the area definitions differ), mostly at S/N above about 20, and read differences within about
1.5 mag of either field's detection limit as depth and selection, not population. Without the depth
rescaling the comparison carries a spurious term of about 0.2 mag in E[c] per factor of 3 in noise (MINERVA:
deep and shallow halves differ by 0.20-0.25 mag in E[c] on A_iso, 0.04 mag on A').

## Injections: the first time always, then reuse

The policy:

- A new field always gets one G injection set before its model is used. It fits the error kernel, the one ingredient
  that needs injections (study v08: kernels did not transfer between fields, except MINERVA LW's to F444W from the
  same mosaics), and gives zeta_k_crit.
- The minimal calibration: `noise`; `measure` on the full catalog; one G set (12,000 trials, under 2 min on eight
  cores; every sky block is used, step 6); `calibrate` with `[kernel] mode = "fit"` and
  `zeta_k_crit = "calibrate"`, the prior from the full catalog.
  R injections only calibrate f_err and validate; without them set `[errors] inflation` to the MINERVA LW numbers
  (template comment).
- Later runs on the same field reuse the injection tables. `abckron run-all` and `abckron inject` look under `--runs` for
  an earlier `inject_<D>_s<seed>.fits` and reuse it, without injecting, when all of these hold:
  - the same noise model (NOISESHA);
  - the same measurement settings (MEASSHA);
  - the same design, regenerated from the config, n, seed and valid mask;
  - every column the current config reads (a table from an older package version may lack one).
- `--no-reuse` (run-all) or `--force-new` (inject) injects again. `--use STEP=PATH` names a table explicitly.
- New images, a new noise model or changed detection, photometry or `[inject]` settings mean new injections.
- A re-measured catalog of the same images (for example after a method change) needs none: `calibrate` takes the
  existing tables.

## Applying to a wider catalog than the injected region

The injections sample the prepared image; `apply` may run on a larger catalog of the same mosaic. A test that calibrated
on the deep half of a cutout and applied to the shallow half (and back), on MINERVA LW, F444W and UNCOVER (study v06,
`region_attrib.py`), found:

- **Kernel and zeta_k_crit carry over** between regions of one image: swapping them changes 2x too faint by -0.5 to
  +0.65 points.
- **The prior does not:** a prior fitted on the other region changes 2x too faint by +2.3 to +5.2 points.

So: fit the prior on the full catalog you apply to (no injections). The kernel can come from one G set anywhere in
the image. On A_iso a whole-catalog prior still costs the shallow regions +0.8 to +1.3 points of 2x too faint.
Regions unlike the injected part in more than depth (cluster cores, other programs or dither patterns) are not
covered by this test: put a G set there, or check the kernel's tail test on G injections placed there.

## Tested and not adopted (studies v06-v08)

The code of these tests was removed on 2026-12-06 and is kept with the study (`v06/ebkron_snapshot_20261206`).

- **A prior shared between fields** (`fit-prior`, `swap-prior`, `[prior] area = "absdep"` or `"profdep"`): one prior
  pooled over MINERVA LW, MINERVA F444W, UNCOVER LW and GLIMPSE LW on a depth-normalized area axis failed the
  pre-registered leave-one-field-out tests on GLIMPSE and F444W near the detection limit and on UNCOVER at S/N >= 20
  (best axis: GLIMPSE 2x too bright +2.8 points at S/N >= 5, F444W 2x too faint +1.2 points); MINERVA LW passed. Each
  field keeps its own prior.
- **Calibration without injections** (`quick-calibrate`, `zeta-sky`): the MINERVA LW kernel and f_err with the field's
  own prior and an empty-sky zeta_k_crit. On fresh injections 2x too faint at S/N >= 5 rose by 1.6 points on UNCOVER
  and 2.7 on GLIMPSE, through the kernel; zeta_k_crit from empty sky, isolated real sources or MINERVA gave the same
  rates within 0.15 points.
- **`[prior] min_snr`** (prior rows above an S/N cut): changed no cell in the scored range.

## Not yet in the package

Image preparation (`abckron prepare`), tiled detection for very large mosaics, and threshold re-selection
(`abckron tune`) are planned.
