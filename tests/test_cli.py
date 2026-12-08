"""Command line: apply, info, config, build-model; thread defaults."""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
from astropy.table import Table
from conftest import CONFIGS, DATA

from abckron.cli import main
from abckron.model import EBModel

NEEDS_DATA = True          # uses the local MINERVA fixtures (conftest.HAVE_DATA)

MODEL = DATA / "minerva_v21_ebmodel.json"


def test_info(capsys) -> None:
    assert main(["info", str(MODEL)]) == 0
    out = capsys.readouterr().out
    assert "ebkron.EBModel/2" in out and "method v2.1" in out


def test_apply_and_refuse_overwrite(golden: Table, golden_totals: Table, tmp_path: Path) -> None:
    cat = tmp_path / "measured.fits"
    golden.write(cat)
    out = tmp_path / "totals.fits"
    assert main(["apply", "--model", str(MODEL), "--catalog", str(cat), "--out", str(out), "--keep", "source,row"]) == 0
    t = Table.read(out)
    assert t.colnames[:2] == ["source", "row"]
    assert np.array_equal(t["total"], golden_totals["total"]) and np.array_equal(t["flag_halo"], golden_totals["flag_halo"])
    assert main(["apply", "--model", str(MODEL), "--catalog", str(cat), "--out", str(out)]) == 2


def test_config_command(tmp_path: Path, capsys) -> None:
    assert main(["config", str(CONFIGS / "minerva_uds_lw_v3.toml")]) == 0
    assert "sha256" in capsys.readouterr().out
    bad = tmp_path / "bad.toml"
    bad.write_text((CONFIGS / "minerva_uds_lw_v21.toml").read_text() + "\n[validate]\nsnr_bins = [5]\n")
    assert main(["config", str(bad)]) == 2


def test_build_model_reproduces_fixture(model_v21: EBModel, golden: Table, tmp_path: Path) -> None:
    noise, prior = tmp_path / "noise.json", tmp_path / "prior.json"
    noise.write_text(json.dumps(model_v21.noise.to_dict()))
    prior.write_text(json.dumps(model_v21.prior.to_dict()))
    out = tmp_path / "ebmodel.json"
    argv = ["build-model", "-c", str(CONFIGS / "minerva_uds_lw_v21.toml"), "--psf", str(DATA / "minerva_matched_psf.fits"),
            "--kernel", str(DATA / "minerva_error_kernel_v02.json"), "--noise", str(noise), "--prior", str(prior),
            "--out", str(out)]
    assert main(argv) == 0
    m = EBModel.load(out)
    assert m.config.sha256() == model_v21.config.sha256()
    assert np.array_equal(m.growth.ee, model_v21.growth.ee) and m.growth.norm == model_v21.growth.norm
    assert np.array_equal(m.kernel.pi, model_v21.kernel.pi) and np.array_equal(m.prior.g, model_v21.prior.g)
    assert np.array_equal(m.apply(golden)["total"], model_v21.apply(golden)["total"])


def test_cli_sets_one_thread() -> None:
    env = {k: v for k, v in os.environ.items() if k not in
           ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")}
    code = "import os, abckron.cli; print(','.join(os.environ[v] for v in abckron.cli.THREAD_VARS))"
    r = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, check=True)
    assert r.stdout.strip() == "1,1,1,1"
    code = "import sys, abckron; assert 'numpy' not in sys.modules; import abckron.cli"
    subprocess.run([sys.executable, "-c", code], env=env, check=True)
