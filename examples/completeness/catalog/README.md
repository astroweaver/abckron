# DJA PRIMER-UDS catalog, cut to the example section

`dja_primer_uds_section_z.fits`: the 4,723 sources of the DAWN JWST Archive (DJA) PRIMER-UDS catalog that fall in the
4096 x 4096 pixel section of `examples/primer_uds` (origin (11904, 4736) of the primer-uds-grizli-v7.0 mosaics).

- Source: `primer-uds-south-grizli-v7.2-fix_phot_apcorr.fits` (photometry) and
  `primer-uds-south-grizli-v7.2-fix.photoz.tar.gz` (`...eazypy.zout.fits`, EAZY redshifts), from
  https://s3.amazonaws.com/grizli-v2/JwstMosaics/v7/, joined on `id`, downloaded 2026-12-08.
- Columns: `id`, `ra`, `dec`; `x_section`, `y_section` (zero-based pixels of the section); `flux_radius`,
  `kron_radius`, `flag`; per band `<band>_flux_aper_1`, `<band>_fluxerr_aper_1` (uJy, 0.5" diameter) and
  `<band>_tot_corr` (point-source aperture-to-total correction); `z_phot`, `z_ml`, `z_phot_chi2`, `z025`, `z160`,
  `z500`, `z840`, `z975`, `nusefilt`, `z_spec_1`.
- Please cite the DJA (https://dawn-cph.github.io/dja/) and the PRIMER survey when using these data.
