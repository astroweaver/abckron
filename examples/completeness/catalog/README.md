# DJA PRIMER-UDS catalog, cut to the example section

`dja_primer_uds_section_z.fits`: the 10,219 sources of the DAWN JWST Archive (DJA) PRIMER-UDS catalog that fall in
the 6144 x 6144 pixel section of `examples/primer_uds` (origin (10880, 3712) of the primer-uds-grizli-v7.0 mosaics;
the north half of the DJA catalog has no sources there). Written by `make_section_catalog.py`, then `add_pz_cdf.py`.

- Source: `primer-uds-south-grizli-v7.2-fix_phot_apcorr.fits` (photometry) and
  `primer-uds-south-grizli-v7.2-fix.photoz.tar.gz` (`...eazypy.zout.fits`, EAZY redshifts), from
  https://s3.amazonaws.com/grizli-v2/JwstMosaics/v7/, joined on `id`, downloaded 2026-12-08.
- Columns: `id`, `ra`, `dec`; `x_section`, `y_section` (zero-based pixels of the section); `flux_radius`,
  `kron_radius`, `flag`; per band `<band>_flux_aper_1`, `<band>_fluxerr_aper_1` (uJy, 0.5" diameter); for the LW
  bands also `<band>_tot_1`, `<band>_etot_1` (DJA total: aperture flux times `apcorr_1`); `apcorr_1`; `z_phot`, `z_ml`,
  `z_phot_chi2`, `z025`, `z160`, `z500`, `z840`, `z975`, `nusefilt`, `z_spec_1`.
- `pz_cdf`: cumulative p(z) at z = 0, 0.5, ..., 15 (header keywords `CDF_Z0`, `CDF_DZ`, `CDF_NZ`), with
  p(z) = exp(-chi2(z) / 2) from `fit/chi2_fit` of `...eazypy.h5` in the same archive (`add_pz_cdf.py`). This p(z)
  reproduces DJA's z_phot and percentiles (the medians agree within 0.02 (1 + z) for 99.3% of the sources); it carries
  no magnitude prior.
- Please cite the DJA (https://dawn-cph.github.io/dja/) and the PRIMER survey when using these data.
