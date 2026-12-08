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

The script reads each mosaic from its start and stops after the section's last row: 4.3 GB downloaded, six 67 MB
sections written to `data/cutouts/`.

## 2. Totals in one command

```bash
abckron run data/cutouts --out primer-uds
```

This finds the three bands in `data/cutouts`, prepares the images into `primer-uds/prepared`, writes the
configuration `primer-uds/cutouts.toml`, and calibrates, validates and applies the model into `primer-uds/runs`.
The totals are in `primer-uds/totals.fits` (columns: README, "Output").

## Step by step

With the configuration in this directory:

```bash
abckron prepare -c primer_uds_lw.toml
abckron run-all -c primer_uds_lw.toml --runs runs
```

Products: `runs/calibrate/vNN/model.json`, `runs/apply/vNN/totals.fits`, `runs/report/vNN/index.html`.

## Expected results

On an Apple M-series laptop with eight workers, `prepare` takes about 20 s and `run-all` about 21 minutes. The run
of 2026-12-08 (abckron 0.4.1 plus `prepare`) gave:

- `prepare`: 13 PSF stars (F444W magnitudes 22.3-26.0); 84% of the section valid.
- noise model: 5-sigma point-source depth 28.98 AB in the 0.20" aperture.
- `measure`: 4,952 detections; 126 (2.5%) flagged `flag_lookup_sparse`.
- validation on an independent set of 96,000 injections (19,066 scored, weighted to the detections), in percent
  of the injections above the catalog S/N cut:

| estimator | 4x too bright, S/N >= 7 | 2x too bright, S/N >= 7 | 2x too faint, S/N >= 7 |
|---|---|---|---|
| SExtractor Kron | 4.15 | 10.77 | 0.61 |
| ABC-Kron | 0.70 | 3.47 | 2.52 |

- real detections at S/N 5-7 in the color aperture with tot_cor > 5: 25.8% (SExtractor Kron), 4.9% (ABC-Kron).

The injections are random, so a new run gives slightly different numbers.

