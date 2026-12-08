# Test fixtures (3.9 MB, local only)

These files hold MINERVA data and are not distributed with the code: `.gitignore` excludes them, and tests that
need them are skipped where they are absent (`tests/conftest.py`, `HAVE_DATA`). They are rebuilt from the MINERVA
study study with the scripts in `scripts/`.

All MINERVA files come from the v03b study study under
directory (read-only; paths relative to its `v03b/` unless absolute).

| File | Source | Content |
|---|---|---|
| `golden_v21_subset.fits` | copy of `runs/v05/review/package/golden_subset_v21.fits` (review script `code/review_v05/package_golden_probe.py`) | 3,817 rows (1,691 real, 2,126 from the six development injection sets) covering every v2.1 branch (192 halo-flagged, 955 Kron dropped, 112 Kron floor, 798 above D048), the 17 v2.1 input columns, and the expected v2.1 `exp_total`, `exp_total_err`, `exp_c_mean`, `exp_flag` (halo), `exp_switched` (Kron dropped), `exp_aper_idx` |
| `minerva_v21_ebmodel.json` | `abckron build-model` on the frozen v2.1 products: `configs/minerva_uds_lw_v21.toml`, `runs/v01/noise/noise_model.json`, `runs/v02/eb_v02/error_kernel.json`, `runs/v04/eb/prior_v21.json`, `../v03/prepared/v01/matched_psf.fits`; Kron-used n_eff from the 20,703 real rows (`scripts/minerva_legacy_real_table.py`) | EBModel/2 of EB-Kron v2.1 MINERVA UDS LW |
| `minerva_matched_psf.fits` | copy of `../v03/prepared/v01/matched_psf.fits` | F444W-matched PSF of the Kron image (growth curve) |
| `minerva_error_kernel_v02.json` | copy of `runs/v02/eb_v02/error_kernel.json` | frozen v02 error kernel, study format |
| `legacy_fixtures.npz` | `scripts/make_legacy_fixtures.py` (study code `code/eb.py`, `code/v2_method.py`, `code/common.py`) | study `eb.fit_prior` on the golden real rows (v2.1 grid); v3 inputs composed from the study functions; the study growth curve |
| `minerva_region/` (1.9 MB) | `scripts/make_measure_fixture.py`, run once with the study's own environment (study venv: numpy 2.3.5, astropy 7.2.2, sep 1.4.1) and the study entry points `build_noise.main`, `measure_real.main`, `measure_zeta_real.main`, `contam_features.main --real`, `halo_features_v03.main --real`, unchanged, with their image reader redirected to the region | a 320 x 320 px region (x 3800-4119, y 0-319) of `../v03/prepared/v01`: `matched_optavg.fits`, `matched_opterr.fits`, `optavg.fits`, `opterr.fits` (float32), `valid_pixels.fits` (uint8), `segmap_mask.fits` (release segmap > 0, uint8), all with the WCS of the region; `catalog.fits` (the 48 release-catalog rows within 5 px); `expected_measured.fits` (the study's 48 detections: measured columns, nearest-neighbor distance, zeta_px, d_seg, mfrac_iso2, zamp_iso, zown, catalog match and the `real_rows` selection, depth with the err_ref of `runs/v01/noise/noise_model.json`); `expected_noise_model.json` (the study's noise model of the region: radii 1.5-12.5 px, 4,000 apertures, seed 20261205). The region holds the cutout edge, 19 pixels with Kron-image error <= 0, 149 with detection error <= 0, a galaxy of 7,206 px, 19 deblended detections and four v2.1 halo-flagged sources |
