"""Shared fixtures: MINERVA v2.1 model, golden subset and configs."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from astropy.table import Table

from abckron.config import Config, load_config
from abckron.model import EBModel

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "tests" / "data"
CONFIGS = ROOT / "tests" / "configs"        # configurations used by the tests (MINERVA v2.1-v3)

# The MINERVA fixtures in tests/data are local only (not distributed with the code). Without them, tests that use
# them are skipped: tests that request a data fixture, and every test of a module with NEEDS_DATA = True.
HAVE_DATA = (DATA / "minerva_v21_ebmodel.json").is_file()
DATA_FIXTURES = {"model_v21", "golden", "golden_totals", "legacy", "g_train_v01", "real_minerva", "region",
                 "region_measured", "region_noise", "measured", "real", "dev", "dev_tables", "ref", "review_model"}


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    if HAVE_DATA:
        return
    skip = pytest.mark.skip(reason="needs the local MINERVA fixtures in tests/data (not distributed)")
    for item in items:
        if DATA_FIXTURES & set(getattr(item, "fixturenames", ())) or getattr(item.module, "NEEDS_DATA", False):
            item.add_marker(skip)


@pytest.fixture(scope="session")
def model_v21() -> EBModel:
    return EBModel.load(DATA / "minerva_v21_ebmodel.json")


@pytest.fixture(scope="session")
def golden() -> Table:
    return Table.read(DATA / "golden_v21_subset.fits")


@pytest.fixture(scope="session")
def golden_totals(model_v21: EBModel, golden: Table) -> Table:
    return model_v21.apply(golden)


@pytest.fixture(scope="session")
def cfg_v21() -> Config:
    return load_config(CONFIGS / "minerva_uds_lw_v21.toml")


@pytest.fixture(scope="session")
def cfg_v3() -> Config:
    return load_config(CONFIGS / "minerva_uds_lw_v3.toml")


@pytest.fixture(scope="session")
def legacy() -> dict[str, np.ndarray]:
    with np.load(DATA / "legacy_fixtures.npz") as f:
        return {k: f[k] for k in f.files}


def max_rel(a: np.ndarray, b: np.ndarray) -> float:
    """Maximum relative difference over finite pairs."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    ok = np.isfinite(a) & np.isfinite(b)
    return float(np.max(np.abs(a[ok] - b[ok]) / np.maximum(np.abs(b[ok]), 1e-30))) if ok.any() else 0.0
