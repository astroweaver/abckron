# Test data (not distributed)

The tests that compare with the MINERVA UDS study code read files in this directory: a model of the v2.1
estimator, a subset of 3,817 measured sources with their expected totals, the PSF of the Kron image, the error
kernel, reference results of the study functions, and a 320 x 320 pixel region of the prepared images with its
expected measurements. These files contain MINERVA data and are not part of the repository. Without them, the
tests that need them are skipped (`tests/conftest.py`, `HAVE_DATA`). The scripts in `scripts/` rebuild them from
the study products.
