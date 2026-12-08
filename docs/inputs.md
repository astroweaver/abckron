# Prepared images: the input contract

`abckron` starts from prepared images on one pixel grid, made once per field and data reduction. The package
does not make them yet (an `abckron prepare` command is planned); this page states what each file must hold
and how the MINERVA files were made, so that another field can be prepared the same way. File names are the
`[images]` keys of the config (`docs/config.md`); `abckron config F.toml --local L.toml --check` checks that the
files exist, share one shape, carry the configured pixel scale in their WCS and that the PSFs are odd squares.

## Files

| key | file (MINERVA name) | content | used by |
|---|---|---|---|
| `kron` | `matched_optavg.fits` | Kron image: inverse-variance average of the bands after matching each band's PSF to the reddest band (F444W for MINERVA LW), in the flux unit of `[field] zeropoint_ab` (nJy for 31.4) | noise, measure, inject (photometry, depth, features) |
| `kron_err` | `matched_opterr.fits` | 1-sigma error of the Kron image per pixel; 0 or non-finite where there are no data | as `kron`; the local depth factor is its median within 10 px |
| `detect_sci` | `optavg.fits` | detection image: inverse-variance average of the native (unmatched) bands, the image the release detected on | measure, inject (detection on detect_sci / detect_err) |
| `detect_err` | `opterr.fits` | its 1-sigma error | as `detect_sci` |
| `valid` | `valid_pixels.fits` | 1 where all bands have data, eroded inward (MINERVA: a 101 x 101 px minimum filter of the three-band coverage); 0 elsewhere | noise (empty-aperture positions), inject (positions) |
| `psf_matched` | `matched_psf.fits` | PSF of the Kron image, unit sum, odd square, peak at the center pixel | growth curve EE(r) of every command; the closure fit |
| `psf_native` | `native_effective_psf.fits` | PSF of the detection image (the weighted mean of the native band PSFs), same format | inject (rendering of injected sources) |
| `segmap_noise` | `segmap.fits` | the release's segmentation map, cropped to the same grid (> 0 inside sources) | noise (masks sources and their surroundings for empty apertures) |

The release catalog (`[catalog] path`, an aperpy SUPER catalog) is optional: with it `measure` selects the
rows the prior is fitted on (`[catalog] select`, default `use_phot == 1`) and `check-catalog` compares the
measurement with the release. Its positions are either converted from RA and Dec with the WCS of the Kron
image (`xy_offset = "wcs"`) or shifted from mosaic pixels by the cutout origin (`xy_offset = [x0, y0]`).

## How the MINERVA files were made

From the MINERVA UDS v1.2 LW mosaics (F277W, F356W, F444W; science in units of 10 nJy, inverse-variance
weights) and the release's empirical PSFs, for a 7500 x 7500 px cutout at 0.04 arcsec/px (provenance: the
study code, `examples/photometry/minerva_minimal/prepare_large.py` and `preparation_qa.py`):

1. Cut each band's science and weight image to the cutout without loading the whole mosaic (memory-mapped
   FITS), and convert to nJy (science x 10, weight / 100). Pixels without finite science or a positive weight
   get science 0 and weight 0.
2. Detection image: `optavg` = sum_b (sci_b w_b) / sum_b w_b and `opterr` = 1 / sqrt(sum_b w_b), the aperpy
   inverse-variance average of the native bands. `native_effective_psf` is the mean of the band PSFs weighted
   by each band's median weight.
3. Kron image: match F277W and F356W to F444W with Wiener kernels (photutils `make_wiener_kernel`,
   regularization 1e-4, Laplacian penalty; the matched PSFs agree with F444W within 2% in encircled energy),
   convolve science and the error amplitude 1 / sqrt(w_b) with the kernel (aperpy's `convolve_images`
   weights: 1 / (kernel convolved with the error)^2), and average as in step 2: `matched_optavg`,
   `matched_opterr`. `matched_psf` is the weighted mean of the matched band PSFs, normalized to unit sum.
4. `valid_pixels`: pixels with data in all three bands, eroded by a 101 x 101 px square, so that apertures,
   stamps and the depth factor never reach the coverage edge.
5. `segmap`: the release segmentation map cut to the same pixels.

The images must share one pixel grid and WCS. The pixel-based keys of the config (feature radii, kernel size
classes, crowding distances) are tied to 0.04 arcsec pixels and a matched PSF like F444W; see
`docs/config.md`, "Other pixel scales", before using a different scale.

## Caveat: over-subtracted background in cluster fields

The background (and bCG/ICL) model of the image producer has to leave the outskirts of galaxies alone. In the two
cluster mosaics tested it does not. For isolated bright galaxies (the real-galaxy template parents, study v06
`templates/README.md`), the PSF-corrected aperture flux F(r) / EE(r) falls with radius beyond about 2 R_K. Medians
relative to the 3 R_K value:

| field | 2 R_K | 4 R_K | 30 px |
|---|---|---|---|
| MINERVA UDS LW (blank field) | 1.010 | 1.010 | 1.000 |
| MINERVA UDS F444W | 1.007 | 1.005 | 1.000 |
| UNCOVER A2744 LW (cluster) | 1.081 | 0.960 | 0.987 |
| GLIMPSE AS1063 LW (cluster) | 1.115 | 0.878 | 0.894 |

In the blank field the curve is flat to 1% from 2 R_K out; in the cluster fields the background around galaxies is
over-subtracted (a negative halo), by about 10% of the flux between 2 and 4 R_K. Both cluster cutouts lie at least
1.5' from the cluster centers, so the halo comes from the background steps of those reductions (UNCOVER v6.0
bCG-subtracted mosaics; GLIMPSE DJA grizli v7.5 mosaics, plus a source-masked 256 px SEP mesh in the preparation),
not from the bCG light itself. Which step causes it is not yet known.

Consequences. abckron uses the images as delivered (user, 2026-12-08): no background is re-estimated, because a
crowded region has no clean background and the release catalog was measured on the same background-subtracted
images. Two parts of the effect behave differently:
- Regional negative backgrounds (over-subtraction around bright galaxies or of intracluster light) are in the image,
  so injections land on them as real sources do, and the lookup (v4) learns their average effect. Per source, a
  symmetric negative pedestal is not seen by the current features: zeta_K measures lopsided (one-sided) excess light.
  A signed local-background feature (mean annulus flux outside all segments) would let the lookup condition on it;
  it is a candidate to test, kept only if it pays.
- The over-subtraction of a galaxy's own wings exists only for real galaxies. Sersic injections do not have it, so
  totals calibrated on them inherit it uncorrected: in UNCOVER and GLIMPSE extended galaxies lose about 10% between
  2 and 4 R_K. Real-galaxy template injections carry it, in their light and in their truth (measured on the same
  image within 2 R_K, which is exposed less).

Remedies outside abckron (not implemented): a background with generous source masks (dilated segmentation or a
two-pass estimate) and a larger mesh from the image producer; or an empirical correction from the mean
over-subtraction profile of stacked isolated galaxies as a function of flux and size.

## Memory

`noise` and `measure` read the prepared images into memory and need about 25 bytes per pixel (`noise`) and
30 bytes per pixel (`measure`): about 1.7 GB for the 7500 x 7500 px MINERVA cutout and about 12 GB for a
20,000 x 20,000 px mosaic. Tiled detection is not implemented: measure large mosaics in cutouts, on a machine
with enough memory (a cluster node), and copy only the products back. `inject` memory-maps the images and
reads one 321 x 321 px stamp per trial.
