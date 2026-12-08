"""Full MINERVA real catalog against the study's frozen v2.1 products (slow; needs the study data).

Run with: ABCKRON_MINERVA_V03B=/path/to/study/v03b pytest -m slow
"""
from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path

import numpy as np
import pytest
from astropy.table import Table
from conftest import ROOT, max_rel

from abckron.model import EBModel, fit_prior

V03B = os.environ.get("ABCKRON_MINERVA_V03B")
pytestmark = [pytest.mark.slow,
              pytest.mark.skipif(not V03B, reason="set ABCKRON_MINERVA_V03B to the v03b study directory")]


@pytest.fixture(scope="module")
def real() -> Table:
    spec = importlib.util.spec_from_file_location("minerva_legacy_real_table",
                                                  ROOT / "scripts" / "minerva_legacy_real_table.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.real_table(Path(V03B) / "runs")


def test_real_catalog_totals(model_v21: EBModel, real: Table) -> None:
    ref = Table.read(Path(V03B) / "runs" / "v04" / "eb" / "real_eb_v21.fits")
    assert len(real) == 20703 and np.array_equal(real["det_id"], ref["det_id"])
    out = model_v21.apply(real)
    for col, exp in (("total", "eb_v21_total"), ("total_err", "eb_v21_err"), ("c_mean", "eb_v21_c"),
                     ("c_16", "eb_v21_c16"), ("c_84", "eb_v21_c84"), ("u", "u21")):
        assert max_rel(out[col], ref[exp]) <= 1e-12, col
    assert np.array_equal(out["flag_halo"], ref["halo_flag"])
    assert np.array_equal(out["flag_kron_dropped"], ref["eb_v21_switched"])
    assert np.array_equal(out["aper_idx"], ref["aper_idx21"])


def test_prior_refit_reproduces_frozen_prior(model_v21: EBModel, real: Table) -> None:
    """The v2.1 prior refitted on the 20,703 real rows equals runs/v04/eb/prior_v21.json (about 100 s)."""
    frozen = json.loads((Path(V03B) / "runs" / "v04" / "eb" / "prior_v21.json").read_text())
    d, _ = model_v21.inputs(real)
    p = model_v21.prior
    pr = fit_prior(d, model_v21.kernel, p.c_grid, model_v21.f_sys, p.mag_centers, p.area_centers, p.kernel_mag,
                   p.kernel_area, model_v21.config.prior.n_iter)
    assert np.max(np.abs(pr.g - np.array(frozen["g"]))) < 1e-8
    np.testing.assert_allclose(pr.n_eff, np.array(frozen["n_eff"]), rtol=1e-12, atol=0)
    assert np.array_equal(pr.n_eff_kron_used, p.n_eff_kron_used)
