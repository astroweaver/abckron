"""Golden test: the package reproduces EB-Kron v2.1 of the study code (package plan Section 10)."""
from __future__ import annotations

import logging

import numpy as np
from astropy.table import Table
from conftest import CONFIGS, max_rel

from abckron.config import load_config
from abckron.inputs import required_columns
from abckron.model import EBModel

log = logging.getLogger(__name__)
RTOL = 1e-6


def test_golden_totals_errors_c(golden: Table, golden_totals: Table) -> None:
    for col, exp in (("total", "exp_total"), ("total_err", "exp_total_err"), ("c_mean", "exp_c_mean")):
        d = max_rel(golden_totals[col], golden[exp])
        log.info("golden %s: max relative difference %.2e", col, d)
        assert np.all(np.isfinite(golden_totals[col]))
        assert d <= RTOL, f"{col}: {d}"


def test_golden_flags_exact(golden: Table, golden_totals: Table) -> None:
    assert np.array_equal(golden_totals["flag_halo"], golden["exp_flag"])
    assert np.array_equal(golden_totals["flag_kron_dropped"], golden["exp_switched"])
    assert np.array_equal(golden_totals["aper_idx"], golden["exp_aper_idx"])
    # every branch is present in the fixture
    assert golden_totals["flag_halo"].sum() == 192 and golden_totals["flag_kron_dropped"].sum() == 955


def test_model_config_is_config_of_record(model_v21: EBModel) -> None:
    assert model_v21.config.sha256() == load_config(CONFIGS / "minerva_uds_lw_v21.toml").sha256()


def test_row_independence(model_v21: EBModel, golden: Table, golden_totals: Table) -> None:
    rng = np.random.default_rng(1)
    pick = rng.permutation(len(golden))[:700]
    sub = model_v21.apply(golden[pick], chunk_rows=37)
    for col in ("total", "total_err", "c_16", "c_50", "c_84", "u", "su", "m_u", "lg_area"):
        assert np.array_equal(sub[col], golden_totals[col][pick]), col
    assert max_rel(sub["c_mean"], golden_totals["c_mean"][pick]) < 1e-14
    for col in ("flag_halo", "flag_kron_dropped", "aper_idx", "env", "flag_prior_sparse"):
        assert np.array_equal(sub[col], golden_totals[col][pick]), col


def test_input_contract(cfg_v21, cfg_v3, golden: Table, model_v21: EBModel) -> None:
    assert len(required_columns(cfg_v21)) == 17
    assert len(required_columns(cfg_v3)) == 15
    reduced = golden[required_columns(cfg_v21)]
    assert np.array_equal(model_v21.apply(reduced)["total"], model_v21.apply(golden)["total"])


def test_output_columns(golden_totals: Table) -> None:
    for col in ("total", "total_err", "c_mean", "c_16", "c_50", "c_84", "u", "su", "m_u", "lg_area", "aper_idx",
                "env", "flag_kron_dropped", "flag_crowded", "flag_halo", "zown_u", "flag_kron_masked", "flag_depth",
                "flag_prior_sparse", "prior_n_eff"):
        assert col in golden_totals.colnames, col
    t = golden_totals
    assert np.all(t["c_16"] <= t["c_50"]) and np.all(t["c_50"] <= t["c_84"])
    assert str(t["total"].unit) == "nJy"
