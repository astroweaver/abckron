# Configuration reference

One TOML file per field and method version configures every command. This page lists every key with its
default (the dataclass default in `src/abckron/config.py`, which equals MINERVA v2.1 except paths) and
its meaning. `abckron init NAME` writes an annotated template with every key; `abckron config F.toml`
validates a file and prints it resolved.

## Rules

- Every key of the file is read. An unknown key, also inside an inline table, or a value of the wrong type
  is an error (`ConfigError`), so a misspelled key never falls back silently to a default.
- Units are part of the key names: `_pix` (pixels of the prepared images), `_arcsec`, `_njy`, `_dex`.
  Pixel-based values (feature radii, kernel size classes, `crowd_d_seg_pix`) are tied to the 0.04 arcsec
  MINERVA pixel scale and transfer only at the same scale and a similar matched PSF ("Other pixel scales"
  below).
- Relative paths are relative to the config file. Machine paths (images, catalog, kernel) can go into a
  separate local TOML merged with `--local` (`configs/local.example.toml`); keep that file out of git.
- `"calibrate"` placeholders (`[method] zeta_k_crit`, `[prior] beta`, `[errors] inflation`) and `"auto"`
  prior grids are filled by `abckron calibrate`; the model file stores the numbers.
- The SHA-256 of the resolved configuration (`Config.sha256`) identifies the method settings in every product
  and is checked when a model is loaded. The machine paths (`[images] dir`, `[catalog] path`, `[kernel] path`)
  are left out of it, so a field config has the same hash on every machine and with or without `--local`; every
  MANIFEST records them under `config_paths`, next to the SHA-256 of every input file. (Model files written
  before 2026-12-06 stored the hash with the paths; both are accepted on load.) The sections `[inject]`,
  `[validate]` and `[pipeline]` and the keys `[prior] beta_fit` and `start_floor` enter the hash only when they
  differ from their defaults, so model files written before they existed keep their hash. Model files and resolved
  configs written on 2026-12-06 before the shared-prior code was removed also store the removed `[prior]` keys `err_ref_common_njy`,
  `gamma`, `q_floor` and `min_snr` (shared priors, study v06-v08); at their defaults they are dropped on load, any
  other value is refused.
- Measured and injection tables carry `MEASSHA`, the hash of the keys that define the measured columns
  (`[field] pixel_scale_arcsec`, `[catalog] select`, `xy_offset`, `match_radius_pix`, the `[photometry]`
  aperture and Kron keys, `[detection]`, `[noise] depth_radius_pix`, `[features]`, `[inject] stamp_half_pix`);
  `calibrate`, `validate` and `apply` warn when it differs from their configuration.
- Method constants that are not configurable (c grid, numerical guards, environment thresholds) are in
  `src/abckron/constants.py`; they are stored in every model file and compared on load.

## Configs of record

| file | method | differences (config keys only) |
|---|---|---|
| `configs/minerva_uds_lw_v40.toml` and the `abckron init` template | **ABC-Kron v4.0, the default** | `[method] estimator = "lookup"`, `max_aper_snr = 20`, `[lookup]` defaults, `[pipeline] n_inject_R = 96000`; otherwise as v2.1.2 |
| `configs/minerva_uds_lw_v212.toml` | EB-Kron v2.1.2 (estimator "eb") | v2.1.1 plus `switch_max_snr = inf`, `env_isolated_nn_rk = 2.0`, `halo_crit = 0.5`, `zeta_k_crit = "calibrate"`, `[kernel] mode = "fit"` |
| `configs/minerva_uds_lw_v211.toml` | EB-Kron v2.1.1 | v2.1 plus `depth_floor = 0.3`, `em_init = "mag_marginal"`, `em_exclude_flat = true`, `inflation = "calibrate"` |
| `configs/minerva_uds_lw_v21.toml` | EB-Kron v2.1 | reproduces the MINERVA study's v2.1 totals with relative difference 0 (parity tests) |
| `configs/minerva_uds_lw_v3.toml` | EB-Kron v3 candidate (not adopted) | `crowd_rules = ["d_seg"]`, `kron_floor_pix = 0`, `f_sys = [0, 0]`, `depth_floor = 0.3`, `area = "isodep"`, `beta = "calibrate"`, kernel cells env0 and env1 `"gaussian_moments"`, `inflation = "calibrate"` |

## Keys

### [field]

Field identity, pixel scale and flux zero point. Read by every command.

| key | default | meaning |
|---|---|---|
| `name` | `"field"` | field name, stored in every product |
| `method_version` | `"v2.1"` | free label of the method (v2.1, v2.1.1, v3), stored in every product |
| `pixel_scale_arcsec` | `0.04` | pixel scale (arcsec); checked against the WCS of the prepared images (rtol 1e-3) |
| `zeropoint_ab` | `31.4` | AB zero point of the image unit (31.4 for nJy); m_u = zeropoint_ab - 2.5 lg max(u, 0.5 su) |

### [images]

Prepared images on one pixel grid. File names are relative to `dir`, `dir` to the config file. Read by noise, measure, inject, calibrate (PSF) and validate (closure fit).

| key | default | meaning |
|---|---|---|
| `dir` | `"."` | directory of the prepared images |
| `kron` | `"matched_optavg.fits"` | Kron image: PSF-matched inverse-variance average (nJy) |
| `kron_err` | `"matched_opterr.fits"` | 1-sigma error of the Kron image |
| `detect_sci` | `"optavg.fits"` | detection image (the S/N image is detect_sci / detect_err) |
| `detect_err` | `"opterr.fits"` | error of the detection image |
| `valid` | `"valid_pixels.fits"` | valid-pixel mask (nonzero = usable) |
| `psf_matched` | `"matched_psf.fits"` | PSF of the Kron image: growth curve EE(r) and its normalization |
| `psf_native` | `"native_effective_psf.fits"` | PSF of the detection image: rendering of injected sources |
| `segmap_noise` | `"segmap.fits"` | release segmentation; masks sources in the empty-aperture noise model |

### [catalog]

Release catalog: which real detections enter the prior (`selected`) and the emulation check. Read by measure and check-catalog.

| key | default | meaning |
|---|---|---|
| `path` | `""` | catalog file; empty: no match, `selected` = finite depth |
| `select` | `"use_phot == 1"` | selection, comparisons `column op number` joined by `and` (e.g. `use_phot == 1 and flag_star != 1`; `or` is not supported); checked when the config is loaded |
| `xy_offset` | `"wcs"` | `"wcs"` (catalog RA, Dec to pixels) or `[x0, y0]`, the zero-based origin of the prepared cutout in the catalog's pixel frame |
| `match_radius_pix` | `2.0` | nearest catalog position within this radius (pixels) |
| `flux_unit_njy` | `10.0` | catalog flux unit in nJy (aperpy: 10); `abckron check-catalog` compares the measured fluxes with the catalog's times this |

### [photometry]

aperpy aperture set and Kron definition (must equal the release), and the encircled-energy normalization. Read by measure, inject, calibrate and apply.

| key | default | meaning |
|---|---|---|
| `aperture_diameters_arcsec` | `[0.2, 0.32, 0.48, 0.7, 1.0, 1.4]` | circular aperture diameters; define `use_aper` and the measured columns `f_dXXX` |
| `ee_norm` | `"floors"` | `"floors"`: fit the growth-curve normalization to `ee_floors` (MINERVA 0.95942); or a number |
| `ee_floors` | `[]` | release point-source floors 1/EE, one per aperture (from the catalog's `use_circle` rows: `abckron floors --catalog CAT` prints the line) |
| `kron_param` | `6.0` | Kron radius parameter |
| `kron_fact` | `2.5` | Kron factor |
| `kron_min` | `1.0` | minimum Kron radius |

### [detection]

SEP detection emulating the release's aperpy run. Read by measure and inject.

| key | default | meaning |
|---|---|---|
| `thresh` | `1.2` | absolute threshold on the S/N image |
| `minarea` | `3` | minimum isophotal area (pixels) |
| `filter_fwhm_pix` | `3.5` | FWHM of the Gaussian filter kernel (pixels) |
| `deblend_nthresh` | `32` | SEP deblending levels |
| `deblend_cont` | `0.0001` | SEP deblending contrast |
| `clean` | `false` | SEP cleaning |
| `pixstack` | `5000000` | SEP pixel stack |
| `sub_object_limit` | `4096` | SEP sub-object limit |
| `tile_pix` | `0` | reserved for tiled detection, which is not implemented: must be 0 (the config is rejected otherwise) |
| `tile_margin_pix` | `400` | reserved for tiled detection: must be 400 |

### [noise]

Empty-aperture noise model of the Kron image. Read by noise; `depth_radius_pix` also by measure and inject.

| key | default | meaning |
|---|---|---|
| `radii_pix` | `[1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 6.0, 7.5, 8.75, 10.0, 12.5, 15.0, 17.5, 20.0, 25.0, 30.0, 35.0, 40.0]` | aperture radii of the model (pixels) |
| `n_apertures` | `30000` | number of empty-aperture positions |
| `seed` | `20261205` | random seed of the positions |
| `edge_pix` | `60` | minimum distance of an aperture center from the image border (pixels; invalid pixels are excluded by the mask) |
| `mask_dilate_iter` | `3` | dilation iterations of the source mask from `segmap_noise` |
| `powerlaw_from_pix` | `10.0` | sigma(r) from a power law beyond this radius (pixels) |
| `depth_radius_pix` | `10.0` | local depth factor: median Kron-image error within this radius over err_ref |
| `err_ref_stride` | `97` | err_ref is the median error of every n-th valid pixel |
| `clip_nmad` | `5.0` | clip of the empty-aperture fluxes (NMAD units) |

### [features]

Geometry of the contamination features (pixels). Read by measure and inject.

| key | default | meaning |
|---|---|---|
| `annulus_width_pix` | `10.0` | width of the `zamp_iso` annulus r_iso .. r_iso + width |
| `min_radius_pix` | `2.5` | lower radius of the annuli and of the own-segment dipole |
| `window_pix` | `40.0` | half size of the segment cutout; `d_seg` is capped here (whole pixels) |

### [method]

How u, v, the environment, the Kron-free switch and the halo guard are built. Read by calibrate and apply (stored in the model).

| key | default | meaning |
|---|---|---|
| `nofill` | `true` | Kron flux without masked-area fill (`f_auto_nofill`) |
| `kron_floor_pix` | `2.5` | Kron radius floor (one of the aperture radii; v2.1 2.5 = D020); 0: none (v3) |
| `max_aper_idx` | `2` | cap of the reference aperture index (2 = D048) |
| `switch_max_snr` | `20.0` | the crowding switch drops the Kron measurement only below u/su (v2.1.2: `inf`, every S/N) |
| `crowd_rules` | `["d_seg", "zeta_iso", "mfrac_iso2"]` | crowding rules of the switch: any of `d_seg`, `zeta_iso`, `mfrac_iso2` (v2.1 all three; v3 `["d_seg"]`) |
| `crowd_d_seg_pix` | `8.0` | `d_seg` rule: another segment within this distance (pixels) |
| `crowd_zeta_iso_crit` | `1.91` | `zeta_iso` rule: zamp_iso in noise units of the D070 circle above this |
| `crowd_mfrac_iso2_min` | `0.05` | `mfrac_iso2` rule: masked fraction of the 2 r_iso circle at least this |
| `crowd_norm_radius_pix` | `8.75` | radius of the noise unit of the `zeta_iso` rule (D070) |
| `zeta_k_crit` | `1.8938012839175369` | environment cut on zeta_K (number, or `"calibrate"`: percentile of isolated G injections) |
| `zeta_k_percentile` | `99.0` | percentile of the zeta_k_crit rule |
| `halo_crit` | `0.53` | halo guard: zown / u above this drops the Kron measurement at any S/N |
| `halo_cap_idx` | `3` | halo rows: reference aperture and prior area capped at this aperture (3 = D070) |
| `halo_u` | `"use_aper"` | denominator of zown / u: `"use_aper"` (uncapped, v2.1) or `"reference"` (capped) |
| `f_sys` | `[0.01, 0.02]` | fractional systematics of u and v added in quadrature (v2.1 [0.01, 0.02]; v3 [0, 0]) |
| `depth_floor` | `0.0` | depth_eff = max(depth, depth_floor) for su, sv, zeta, S/N and area (B2; v3 0.3); a non-finite depth also takes the floor (finite total, `flag_depth`); 0: none (a non-finite depth then gives a NaN total) |
| `env_isolated_nn_rk` | `3.0` | kernel environment 0 (isolated) needs the nearest detection beyond this many Kron radii (and Kron masked fraction < 1e-3); at least 1.5; left out of the config hash at its default |
| `max_aper_snr` | `inf` | the reference aperture is capped at `max_aper_idx` only for rows whose S/N in the uncapped use_aper is below this value (inf: every row, as v2.1-v2.1.2); left out of the config hash at its default |
| `estimator` | `"eb"` | `"lookup"`: ABC-Kron v4, totals from the injection lookup (`[lookup]`, `abckron.lookup`; needs R injections at calibration); `"eb"`: the v2 empirical-Bayes posterior (v4 model files carry it too, so a v4 model can be switched back). The dataclass default stays `"eb"` so that older configs and model files keep their meaning; the config template sets `"lookup"`. Left out of the config hash at `"eb"` |
| `ref_aper_iso_div` | `0.0` | > 0: the reference aperture radius is r_iso / this value (Labbe et al. 2003; r_iso = sqrt(A_iso / pi)), the aperture flux interpolated linearly in log r between the photometry apertures and clipped to them, with no `max_aper_idx` cap; halo rows stay capped at `halo_cap_idx`. 0 (default): use_aper with the caps. Left out of the config hash at its default |
| `ref_aper_iso_scope` | `"all"` | rows that use the isophotal reference aperture when `ref_aper_iso_div` > 0: `"all"`, or `"crowded"` (rows where the Kron-free crowding rule fires; the others keep the capped use_aper). Left out of the config hash at its default |

### [prior]

NPMLE prior g(c | m_u, lg A). Read by calibrate (fit) and apply (area definition).

| key | default | meaning |
|---|---|---|
| `mag_centers` | `{ start = 19.0, stop = 31.5, step = 0.5 }` | magnitude centers `{ start, stop, step }` or `"auto"` (0.1 to 99.9 percentiles of m_u, step 0.5, rounded outward) |
| `area_centers_log10pix` | `{ start = 0.5, stop = 3.75, step = 0.25 }` | log10 area centers (pixels) `{ start, stop, step }` or `"auto"` (step 0.25) |
| `kernel_mag` | `0.4` | Gaussian cell kernel in magnitude |
| `kernel_area_dex` | `0.15` | Gaussian cell kernel in log10 area (dex) |
| `n_iter` | `250` | maximum EM iterations per cell |
| `tol_gap` | `0.0` | stop a cell when the NPMLE duality gap is below this; 0: always `n_iter` (the final gap of every cell is logged and stored in `calibration.json` either way) |
| `area` | `"iso"` | `"iso"`: A_iso; `"isodep"`: A' = A_iso depth_eff^beta (v3) |
| `beta` | `0.0` | depth exponent of A' (number or `"calibrate"`; must be 0 with `iso`) |
| `halo_area_cap` | `"before_rescale"` | halo rows always have A_iso capped at the `halo_cap_idx` circle (D070, 240 px) before the depth rescaling; `"after_rescale"` (v3) caps lg A' at the same circle again after it, `"before_rescale"` (v2.1) does not |
| `em_init` | `"uniform"` | `"uniform"` (v2.1) or `"mag_marginal"`: every cell starts from g(c | m) of its magnitude row (B7) |
| `em_exclude_flat` | `false` | fit on Kron-used rows only (B7) |
| `start_floor` | `1e-12` | floor of the `mag_marginal` EM start, renormalized (0: no floor, as the review's v3 implementation, which gave 37 NaN cells on MINERVA); recorded in `calibration.json` |
| `beta_fit` | `{ rule = "binned_slope", mag_range = [22.75, 26.75], snr_min = 5.0, depth_split = 0.8, n_depth_bins = 10 }` | rule of `beta = "calibrate"` (inline table, keys below) |

Inline table `beta_fit`:

| key | default | meaning |
|---|---|---|
| `rule` | `"binned_slope"` | `"binned_slope"` (new fields) or `"region_ratio"` (MINERVA: 0.528) |
| `mag_range` | `[22.75, 26.75]` | m_u range of the beta rules |
| `snr_min` | `5.0` | minimum catalog S/N of the beta rules |
| `depth_split` | `0.8` | deep/shallow split of `region_ratio` |
| `n_depth_bins` | `10` | quantile bins in lg depth_eff of `binned_slope` |

### [kernel]

Error kernel of the Kron residual. Read by calibrate.

| key | default | meaning |
|---|---|---|
| `mode` | `"frozen"` | `"frozen"` (read `path`, run the tail test), `"fit"` (fit on G injections) or `"gaussian"`; `abckron calibrate --kernel` overrides it |
| `path` | `""` | frozen kernel file (abckron or study format) |
| `size_edges_pix` | `[0.0, 8.0, 16.0]` | lower edges of the Kron-radius classes (pixels; the last class is open) |
| `n_comp` | `3` | mixture components of a fit (1 to 3) |
| `n_iter` | `500` | EM iterations of a fit |
| `min_n` | `100` | residuals per cell: cells with fewer are widened to adjacent sizes (fit) or not tested (tail test) |
| `max_sys_ratio` | `0.5` | kernel rows need 0.02 |v| / k0 below this |
| `cells` | `{ env0 = "mixture", env1 = "mixture", env2 = "mixture" }` | form per environment class (inline table): `"mixture"` or `"gaussian_moments"` (K5m) |

Inline table `cells`:

| key | default | meaning |
|---|---|---|
| `env0` | `"mixture"` | isolated class |
| `env1` | `"mixture"` | mild class |
| `env2` | `"mixture"` | crowded class |

### [errors]

Error inflation. Read by calibrate and apply.

| key | default | meaning |
|---|---|---|
| `inflation` | `"none"` | `"none"`, `"calibrate"` (f_err per class from R injections) or four numbers (env 0, env 1, env 2 with Kron used, Kron dropped) |

### [flags]

Thresholds of the output flags; no total depends on them. Read by apply.

| key | default | meaning |
|---|---|---|
| `kron_masked_d_seg_pix` | `2.5` | `flag_kron_masked`: d_seg below this ... |
| `kron_masked_frac` | `0.5` | ... or Kron masked fraction at least this |
| `depth_below` | `0.3` | `flag_depth`: depth below this (or not finite) |
| `prior_sparse_n_eff` | `5.0` | `flag_prior_sparse`: Kron-used support at the source's cell below this (the number of Kron-used real rows effectively at the cell center, v08; model files written before v08: the scale-free Kron-used n_eff, which calls cells far from every row supported) |

### [lookup]

ABC-Kron v4 (estimator `"lookup"`): total = u x c, log10 c the weighted median of log10(true total / u) over the k
closure-weighted R injections nearest in standardized features; errors from their 16th-84th percentiles with
`f_sys[0]` in quadrature. Left out of the config hash at its defaults.

| key | default | meaning |
|---|---|---|
| `features` | `["m_u", "lsn", "lc", "zeta", "mfrac", "ldseg", "zown", "conc"]` | m_u: magnitude of u; lsn: log10 S/N of u; lc: log10 Kron total / u; zeta: arcsinh zeta_K; mfrac: Kron masked fraction; ldseg: log10 distance to the nearest other segment; zown: arcsinh own-segment dipole / u; conc: log10 f_D020 / f_D048 |
| `k` | `100` | neighbors |
| `local_linear` | `true` | weighted least-squares slope of log10 c on the features within each neighborhood removes the neighbors' first-order offset before the median (study v06 `blut_pointfix`: point sources at S/N 39-173 4-12% -> <= 1.4% too bright) |
| `sparse_reach` | `1.0` | `flag_lookup_sparse` where the k-th neighbor is farther than this times the 99th percentile of the training rows' own k-th-neighbor distance |

### [inject]

Source injection. Read by inject; `stamp_half_pix` also by measure (stamp of the zown feature of real sources).

| key | default | meaning |
|---|---|---|
| `stamp_half_pix` | `160` | stamp half size: one source per (2 half + 1)^2 stamp; also the zown stamp of real sources |
| `edge_margin_pix` | `170` | positions at least this far from the image edge |
| `block_pix` | `1500` | sky blocks: bootstrap unit of validate (block id = row x n_columns + column, B4); the image should hold at least 4 x 4 blocks (fewer than 8: `inject` warns and `validate` gives no bootstrap intervals) |
| `match_radius_pix` | `3.0` | detection within this distance of the true position |
| `absorbed_flux_share` | `0.5` | matching fix: an earlier detection within the match radius carrying more than this share of the matched flux makes the match an existing object |
| `G` | `(table)` | design G (profile grid), keys below |
| `R` | `(table)` | design R (realistic proposal), keys below |
| `T` | `(table)` | design T (real-galaxy templates, an option), keys below |

### [inject.G]

Design G: points and single Sersic profiles sampled in true S/N.

| key | default | meaning |
|---|---|---|
| `point_frac` | `0.2` | fraction of point sources |
| `re_arcsec` | `[0.02, 1.0]` | log-uniform r_e range |
| `n_sersic` | `[1.0, 4.0]` | uniform Sersic index range |
| `q` | `[0.3, 1.0]` | uniform axis-ratio range |
| `snr` | `[1.5, 20.0, 500.0]` | log-uniform S/N: low, faint-branch high, high |
| `faint_frac` | `0.6` | fraction drawn on the faint branch |
| `snr_aperture_idx` | `0` | aperture of the target S/N (0 = D020) |

### [inject.R]

Design R: steep counts and a broad size-magnitude relation; set `mag` to the field's depth.

| key | default | meaning |
|---|---|---|
| `mag` | `[21.0, 31.5]` | total AB magnitude range; upper limit: the field's 5-sigma point-source depth in the smallest aperture + 2.2 mag (MINERVA 29.3 + 2.2) |
| `count_slope` | `0.25` | p(m) ~ 10^(count_slope m) |
| `point_frac` | `0.07` | fraction of point sources |
| `re_pivot_mag` | `27.0` | pivot magnitude of the size relation |
| `re_at_pivot_arcsec` | `0.15` | median r_e at the pivot |
| `re_mag_slope` | `-0.1` | dex per magnitude |
| `re_scatter_dex` | `0.35` | log-normal size scatter |
| `re_clip_arcsec` | `[0.01, 2.0]` | r_e clip |
| `n_sersic_weights` | `[0.55, 0.3, 0.15]` | weights of the Sersic-index ranges |
| `n_sersic_ranges` | `[[0.8, 1.5], [1.5, 2.5], [2.5, 4.0]]` | uniform ranges of the Sersic index |
| `q` | `[0.25, 1.0]` | uniform axis-ratio range |

### [inject.T]

Design T (an option, not used by the default calibration): real galaxies as templates. `abckron templates` builds a
library from one or more fields; `abckron inject --design T` injects them (module `abckron.inject.templates`). Left out
of the config hash at its defaults.

| key | default | meaning |
|---|---|---|
| `library` | `""` | library directory written by `abckron templates` (relative paths from the config's directory) |
| `factors` | `[2.0, 4.0, 8.0]` | dimming factors f, drawn uniformly |
| `size_slope` | `0.25` | the parent is shrunk by f^(-size_slope) at fixed flux (r ~ L^0.25; Bouwens et al. 1998 cloning), then convolved with the kernel that takes the shrunk parent PSF to this field's PSF; 0: no resizing |
| `orientations` | `8` | 1, 4 (90-degree rotations) or 8 (rotations and a flip); exact pixel operations |
| `snr_min` | `20.0` | library parents: S/N of u at least this |
| `env_max` | `1` | library parents: kernel environment class at most this (0 isolated, 1 mild) |
| `r_kron_max_pix` | `25.0` | library parents: R_K at most this (sets the cutout size) |
| `truth_rk` | `2.0` | truth F(r) / EE(r) in a circle of r = max(truth_rk R_K, truth_min_pix), divided by f |
| `truth_min_pix` | `6.0` | smallest truth radius |
| `n_max_per_field` | `3000` | at most this many parents per field (random subset) |

### [validate]

Scoring of injection sets. Read by validate and calibrate (closure weights of the f_err sets).

| key | default | meaning |
|---|---|---|
| `snr_bins` | `[5.0, 7.0, 10.0, 20.0, 50.0, 100.0, 1000000000.0]` | S/N bin edges of the per-bin rates, medians and MAD0 |
| `snr_thresholds` | `[5.0, 20.0]` | headline rates at S/N >= each threshold |
| `size_classes_arcsec` | `[0.1, 0.3]` | compact (r_e <= first) and intermediate (<= second) classes; larger is large |
| `closure` | `"frozen"` | R weights: `"frozen"` (`closure_params`), `"fit"` (grid search against the real catalog) or `"none"` |
| `closure_params` | `{ alpha = 0.25, r27_arcsec = 0.13, sigma_dex = 0.25, f_point = 0.03 }` | frozen target population (inline table: `alpha`, `r27_arcsec`, `sigma_dex`, `f_point`) |
| `closure_grid` | `{ alpha = [0.15, 0.2, 0.25, 0.3, 0.35], r27_arcsec = [0.05, 0.07, 0.1, 0.13, 0.16, 0.2], sigma_dex = [0.15, 0.2, 0.25, 0.3], f_point = [0.03, 0.07, 0.15] }` | grid of the fit (same keys, lists) |
| `n_boot` | `2000` | paired block-bootstrap draws |
| `boot_seed` | `7` | bootstrap seed |

Inline table `closure_params`:

| key | default | meaning |
|---|---|---|
| `alpha` | `0.25` | counts slope of the target |
| `r27_arcsec` | `0.13` | median r_e at m = 27 |
| `sigma_dex` | `0.25` | size scatter |
| `f_point` | `0.03` | point-source fraction |

Inline table `closure_grid`:

| key | default | meaning |
|---|---|---|
| `alpha` | `[0.15, 0.2, 0.25, 0.3, 0.35]` | counts slope of the target |
| `r27_arcsec` | `[0.05, 0.07, 0.1, 0.13, 0.16, 0.2]` | median r_e at m = 27 |
| `sigma_dex` | `[0.15, 0.2, 0.25, 0.3]` | size scatter |
| `f_point` | `[0.03, 0.07, 0.15]` | point-source fraction |

### [pipeline]

`abckron run-all` injection sets; no total depends on them.

| key | default | meaning |
|---|---|---|
| `n_inject_G` | `12000` | trials per G set |
| `n_inject_R` | `12000` | trials per R set |
| `seeds_calibrate` | `[101, 102]` | seeds of the G and R calibration sets |
| `seeds_validate` | `[201, 202]` | seeds of the fresh G and R validation sets |
| `workers` | `1` | injection processes (one numerical thread each); the template sets 8, the budget of an 8-core machine |

## Other pixel scales

The defaults are MINERVA's 0.04 arcsec pixels and an F444W-matched PSF. Keys in arcsec (`aperture_diameters_arcsec`,
the injection sizes `re_arcsec`, `re_at_pivot_arcsec`, `re_clip_arcsec`, `size_classes_arcsec`, `r27_arcsec`)
convert with `pixel_scale_arcsec`. Keys in pixels do not, and have to be multiplied by 0.04 / scale (and
checked against the PSF) for another scale:

| key | MINERVA value | scales with |
|---|---|---|
| `[method] kron_floor_pix` | 2.5 (the D020 radius) | must equal one of the aperture radii in pixels (0.1 arcsec / scale), or 0 |
| `[method] crowd_d_seg_pix`, `crowd_norm_radius_pix` | 8.0, 8.75 (the D070 radius) | pixel scale |
| `[features] annulus_width_pix`, `min_radius_pix`, `window_pix` | 10, 2.5, 40 | pixel scale |
| `[kernel] size_edges_pix` | 0, 8, 16 | pixel scale (Kron-radius classes) |
| `[noise] radii_pix`, `powerlaw_from_pix`, `depth_radius_pix`, `edge_pix`, `mask_dilate_iter` | | pixel scale |
| `[detection] filter_fwhm_pix`, `minarea` | 3.5, 3 | copied from the release's aperpy settings |
| `[inject] stamp_half_pix`, `edge_margin_pix`, `block_pix`, `match_radius_pix` | 160, 170, 1500, 3.0 | pixel scale; the stamp must hold the largest injected profile |
| `[catalog] match_radius_pix`, `[flags] kron_masked_d_seg_pix` | 2.0, 2.5 | pixel scale |

Constants in the code that are also in pixels: `constants.d_seg_nan` (40, equal to `window_pix`), `r_kron_nan_pix`
(2.5) and `r_kron_min_pix` (1), stored in every model file; `features.MIN_ANNULUS_PIX` (12); the growth-curve grid
`psf.R_GRID_PIX` (to 50 px); and the closure-fit histogram of `validate.CLOSURE_LOG_A_EDGES` (lg of the SEP
semi-major axis in pixels). They are correct at 0.04 arcsec; a field at another scale needs them checked
(the method constants change the model format). `[inject] stamp_half_pix` is also the stamp of the `zown`
feature of real sources (`abckron measure`), so it changes real totals too; this is why the injection stamp and
the real stamp are one key.

