"""End-to-end smoke test of `abckron run-all` on a 1500 x 1500 px MINERVA sub-region (needs the prepared
MINERVA images next to the study directory, ABCKRON_MINERVA_V03B/../v03/prepared/v01; about 1 minute).

The chain runs noise, measure, four injection sets of 50 trials (G and R for calibration, G and R for
validation), calibrate (v3 options: frozen kernel with the tail test, beta from the binned-slope rule, "auto"
magnitude grid, f_err), validate and apply, each into its own versioned run directory. Then a resumed run
reuses every product, and a second run reuses noise and measure and skips the validation sets.
"""
from __future__ import annotations

import json
import os
import tomllib
from pathlib import Path

import numpy as np
import pytest
from astropy.io import fits
from astropy.table import Table
from conftest import CONFIGS, DATA

from abckron.cli import main as cli_main
from abckron.config import config_from_dict, dump_toml
from abckron.model import EBModel
from abckron.pipeline import STEPS

NEEDS_DATA = True          # uses the local MINERVA fixtures (conftest.HAVE_DATA)

V03B = os.environ.get("ABCKRON_MINERVA_V03B")
PREPARED = Path(V03B).parent / "v03" / "prepared" / "v01" if V03B else Path("/nonexistent")
X0, Y0, SIZE = 3000, 3000, 1500                  # sub-region of the prepared cutout (deep and shallow parts)
CUTOUT_X0, CUTOUT_Y0 = 20750.0, 14250.0          # cutout origin in the mosaic
IMAGES = ("matched_optavg", "matched_opterr", "optavg", "opterr", "valid_pixels", "segmap")
pytestmark = pytest.mark.skipif(not (PREPARED / "matched_optavg.fits").exists(),
                                reason="set ABCKRON_MINERVA_V03B; needs the prepared MINERVA images")


def _crop(src: Path, dest: Path) -> None:
    with fits.open(src, memmap=True) as hdul:
        hdr = hdul[0].header.copy()
        data = np.array(hdul[0].data[Y0:Y0 + SIZE, X0:X0 + SIZE])
    if "CRPIX1" in hdr:
        hdr["CRPIX1"] -= X0
        hdr["CRPIX2"] -= Y0
    fits.PrimaryHDU(data, hdr).writeto(dest)


@pytest.fixture(scope="module")
def region(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """The sub-region's prepared images, PSFs and catalog, and a v3 config pointing at them."""
    root = tmp_path_factory.mktemp("e2e")
    prep = root / "prepared"
    prep.mkdir()
    for name in IMAGES:
        _crop(PREPARED / f"{name}.fits", prep / f"{name}.fits")
    for name in ("matched_psf", "native_effective_psf"):
        (prep / f"{name}.fits").write_bytes((PREPARED / f"{name}.fits").read_bytes())
    d = tomllib.loads((CONFIGS / "minerva_uds_lw_v3.toml").read_text())
    d["field"]["name"] = "minerva-uds-lw-e2e"
    d["images"]["dir"] = str(prep)
    d["catalog"].update(path=str(PREPARED / "catalog_subset.fits"), xy_offset=[CUTOUT_X0 + X0, CUTOUT_Y0 + Y0])
    d["noise"]["n_apertures"] = 5000
    d["inject"]["block_pix"] = 750                               # four sky blocks (bootstrap of validate)
    d["kernel"]["path"] = str(DATA / "minerva_error_kernel_v02.json")
    d["prior"]["mag_centers"] = "auto"
    d["prior"]["beta_fit"]["rule"] = "binned_slope"
    d["pipeline"].update(n_inject_G=50, n_inject_R=50)
    cfg_path = root / "e2e.toml"
    cfg_path.write_text(dump_toml(config_from_dict(d, base_dir=root)))
    return cfg_path


def _versions(runs: Path, stage: str) -> list[str]:
    return sorted(p.name for p in (runs / stage).iterdir()) if (runs / stage).exists() else []


def test_run_all_chain(region: Path) -> None:
    runs = region.parent / "runs"
    assert cli_main(["run-all", "-c", str(region), "--runs", str(runs)]) == 0
    run_dir = runs / "run-all" / "v01"
    state = json.loads((run_dir / "state.json").read_text())["steps"]
    assert [s for s in STEPS if state[s]["status"] != "done"] == []
    assert (run_dir / "README.md").is_file() and (run_dir / "run-all.log").is_file()
    assert len(_versions(runs, "inject")) == 4

    model = EBModel.load(state["calibrate"]["product"])
    cal = json.loads((Path(state["calibrate"]["run_dir"]) / "calibration.json").read_text())
    assert cal["beta"]["rule"] == "binned_slope" and np.isfinite(model.beta)
    assert "tail_test" in cal["kernel"] and model.f_err.shape == (4,)
    assert np.isfinite(model.prior.g).all() and model.prior.mag_centers[0] % 0.5 == 0

    measured = Table.read(state["measure"]["product"])
    totals = Table.read(state["apply"]["product"])
    assert len(totals) == len(measured) > 500
    sel = np.asarray(totals["selected"], bool)
    assert sel.sum() > 300 and np.isfinite(np.asarray(totals["total"])[sel]).all()
    good = sel & (np.asarray(totals["u"]) / np.asarray(totals["su"]) > 20)
    ratio = np.asarray(totals["total"])[good] / np.asarray(totals["u"])[good]
    assert 0.9 < np.median(ratio) < 3.0                           # totals at or above the point-source total

    val = json.loads((Path(state["validate"]["run_dir"]) / "validation.json").read_text())
    assert {s["kind"] for s in val["sets"]} == {"G", "R"} and "model0" in val["scores"]
    for stage in ("noise", "measure", "calibrate", "validate", "apply"):
        man = json.loads((runs / stage / "v01" / "MANIFEST.json").read_text())
        assert "run-all step" in man["command"]

    # resume: every product is reused, no new versions
    assert cli_main(["run-all", "-c", str(region), "--runs", str(runs), "--resume", str(run_dir)]) == 0
    assert _versions(runs, "calibrate") == ["v01"] and _versions(runs, "inject") == ["v01", "v02", "v03", "v04"]

    # a second run: existing noise and measurement, no validation sets
    assert cli_main(["run-all", "-c", str(region), "--runs", str(runs), "--use", f"noise={state['noise']['product']}",
                     "--use", f"measure={state['measure']['product']}", "--skip", "inject_G_val", "--skip",
                     "inject_R_val", "--skip", "validate"]) == 0
    st2 = json.loads((runs / "run-all" / "v02" / "state.json").read_text())["steps"]
    assert st2["noise"]["status"] == "given" and st2["validate"]["status"] == "skipped"
    assert _versions(runs, "noise") == ["v01"] and _versions(runs, "calibrate") == ["v01", "v02"]
    assert _versions(runs, "inject") == ["v01", "v02", "v03", "v04", "v05", "v06"]
