# Worked example: PRIMER-UDS from the DAWN JWST Archive

This example calibrates ABC-Kron on a 4096 x 4096 pixel (164" x 164") section of the PRIMER-UDS NIRCam mosaics
of the DAWN JWST Archive (DJA, grizli v7.0, 0.04" pixels) and computes total F444W fluxes of every detection.
It needs no release catalog: the detections, the PSFs and the calibration come from the images.

Install abckron with the `prepare` extra (photutils):

```bash
pip install "abckron[prepare] @ git+https://github.com/ivolabbe/abckron"
```

## 1. Download the section

```bash
python get_dja_cutout.py --root primer-uds-grizli-v7.0 --bands f277w f356w f444w \
    --ra 34.38770 --dec -5.25977 --size 4096 --out data/cutouts
```

The DJA mosaics are gzip-compressed FITS files, which cannot be read from the middle. The script decompresses each
file as it arrives, keeps the rows and columns of the section, and stops the download after the section's last row.
The section lies in the lower part of the PRIMER-UDS mosaic, so about 60% of each file is downloaded (4.3 GB in
total for three bands, science and weight); only the six 67 MB sections are written to disk
(`data/cutouts/primer-uds-grizli-v7.0-<band>_{sci,wht}.fits`, with the WCS of the section).

## 2. Prepare the images

```bash
abckron prepare -c primer_uds_lw.toml
```

`prepare` ([prepare] in the config, `docs/config.md`) converts the images to nJy, subtracts a smooth background,
selects unsaturated isolated stars in F444W on the locus of f(2 px) / f(5 px), stacks them into a PSF per band,
matches F277W and F356W to the F444W PSF, and writes the images of [images] to `prepared/`: the
inverse-variance-weighted detection image of the three bands, the F444W-matched Kron image of the three bands,
their error images, the valid-pixel mask, the PSFs and a segmentation map. `prepared/prepare.json` records the
stars used and the background statistics.

## 3. Calibrate and apply

```bash
abckron run-all -c primer_uds_lw.toml --runs runs
```

This builds the noise model, detects and measures the sources, injects 2 x 12,000 Sersic grid sources and
2 x 96,000 sources from the realistic proposal (one set each for calibration and validation), calibrates the
model, validates it on the independent sets, and writes:

- `runs/calibrate/v01/model.json`: the calibrated model
- `runs/apply/v01/totals.fits`: the total flux of every detection (`total`, `total_err` in nJy, flags)
- `runs/report/v01/index.html`: the diagnostic report

The [inject.R] magnitude range ends 2.2 mag below the 5-sigma point-source depth of the section.
