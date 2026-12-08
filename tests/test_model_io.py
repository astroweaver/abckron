"""EBModel file: round trip, checks on load and on build, v3 assembly."""
from __future__ import annotations

import dataclasses
import json
from pathlib import Path

import numpy as np
import pytest
from astropy.table import Table

from abckron.config import Config
from abckron.model import EBModel


def test_round_trip(model_v21: EBModel, golden: Table, tmp_path: Path) -> None:
    p = model_v21.save(tmp_path / "m.json")
    back = EBModel.load(p)
    assert back.sha256() == model_v21.sha256()
    t = golden[:200]
    assert np.array_equal(back.apply(t)["total"], model_v21.apply(t)["total"])
    with pytest.raises(FileExistsError):
        model_v21.save(p)


@pytest.mark.parametrize("edit", ["format", "constants", "config", "c_grid"])
def test_load_checks(model_v21: EBModel, edit: str) -> None:
    d = json.loads(model_v21.to_json())
    if edit == "format":
        d["format"] = "study.eb_kron.EBModel/1"
    elif edit == "constants":
        d["constants"]["rho_clip"] = 0.99
    elif edit == "config":
        d["config"]["method"]["halo_crit"] = 0.6
    else:
        d["prior"]["c_grid"][0] = 0.4
    with pytest.raises(ValueError):
        EBModel.from_dict(d)


def test_build_checks(model_v21: EBModel, cfg_v21: Config, cfg_v3: Config) -> None:
    m = model_v21
    parts = (m.growth, m.noise, m.kernel, m.prior)
    bad = dataclasses.replace(cfg_v21, prior=dataclasses.replace(cfg_v21.prior, kernel_mag=0.3))
    with pytest.raises(ValueError, match="kernel_mag"):
        EBModel.build(bad, *parts)
    with pytest.raises(ValueError, match="calibrate"):
        EBModel.build(cfg_v3, *parts, f_err=np.ones(4))
    with pytest.raises(ValueError, match="differs"):
        EBModel.build(cfg_v21, *parts, zeta_k_crit=1.5)


def test_v3_model_assembly(model_v21: EBModel, cfg_v3: Config, golden: Table) -> None:
    """v3 config with the MINERVA products: K5m conversion on build, f_err per class (prior not refitted)."""
    f_err = np.array([1.1, 1.2, 1.3, 1.4])
    m3 = EBModel.build(cfg_v3, model_v21.growth, model_v21.noise, model_v21.kernel, model_v21.prior,
                       beta=0.528, f_err=f_err)
    assert np.all(m3.kernel.pi[:2, :, 0] == 1) and np.array_equal(m3.kernel.pi[2], model_v21.kernel.pi[2])
    out = m3.apply(golden)
    assert np.all(np.isfinite(out["total"]))
    plain = dataclasses.replace(m3, f_err=np.ones(4)).apply(golden)
    d, _ = m3.inputs(golden)
    cls = np.where(d.kron_used, d.env, 3)
    np.testing.assert_allclose(out["total_err"] / plain["total_err"], f_err[cls], rtol=1e-12)
    assert np.array_equal(out["total"], plain["total"])
