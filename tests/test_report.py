"""The diagnostic report (abckron.report): tot_cor table, the page on the MINERVA region fixture, and the default
report of run_apply."""
from __future__ import annotations

import dataclasses
from pathlib import Path

import numpy as np
import pytest
from astropy.table import Table
from region_fixture import region_config

from abckron.io import write_table
from abckron.lookup import LookupTable, features
from abckron.measure import measure
from abckron.model import EBModel
from abckron.pipeline import run_apply
from abckron.report import totcor_rows, write_report

DATA = Path(__file__).resolve().parent / "data"


def test_totcor_rows_percentages() -> None:
    snr = np.array([5.5, 6.0, 6.5, 8.0, 15.0, 30.0, 3.0])
    tc = {"snr": snr, "aperpy": np.array([6.0, 12.0, 1.0, 6.0, 1.0, 1.0, 99.0]),
          "abckron": np.array([1.0, 1.0, 1.0, 1.0, 6.0, 1.0, 99.0])}
    rows = totcor_rows(tc)
    assert [r[0] for r in rows] == ["5–7", "7–10", "10–20", "≥ 20"]
    assert rows[0][1:] == ["3", "66.7 (33.3)", "0.0 (0.0)"]            # S/N 3 is outside every bin
    assert rows[1][2] == "100.0 (0.0)" and rows[2][3] == "100.0 (0.0)"


@pytest.fixture(scope="module")
def region(model_v21: EBModel) -> tuple[EBModel, Table]:
    """A lookup model on the region (every injection with c = 10**0.1) and the region's measured table."""
    cfg = region_config(images={"psf_matched": str(DATA / "minerva_matched_psf.fits")})
    measured = measure(cfg, model_v21.noise)[0]
    m = dataclasses.replace(model_v21, config=dataclasses.replace(cfg, method=dataclasses.replace(cfg.method, estimator="lookup")))
    d, fl = m.inputs(measured)
    f = features(measured, d, fl, m.config, m.growth, m.noise, m.zeta_k_crit)
    table = LookupTable.fit(f, np.full(len(measured), 0.1), np.ones(len(measured)), m.config.lookup.features, 20, True)
    table.set_reach_reference()
    return dataclasses.replace(m, lookup=table), measured


def test_write_report_real_catalog(region: tuple[EBModel, Table], tmp_path: Path) -> None:
    m, measured = region
    page = write_report(tmp_path / "rep", m.config, m, measured, m.apply(measured))
    html = page.read_text()
    assert page.name == "index.html" and (tmp_path / "rep" / "totcor.png").stat().st_size > 1000
    assert "tot_cor on the real catalog" in html and f"{len(measured):,} detections" in html
    assert "Performance on injections" not in html                    # no injection sets given


def test_run_apply_writes_report_by_default(region: tuple[EBModel, Table], tmp_path: Path) -> None:
    m, measured = region
    model_path = m.save(tmp_path / "model.json")
    cat_path = write_table(measured, tmp_path / "measured.fits")
    with_report = run_apply(m.config, model_path, cat_path, tmp_path / "runs", "test")
    without = run_apply(m.config, model_path, cat_path, tmp_path / "runs", "test", report=False)
    assert (with_report / "report" / "index.html").is_file()
    assert not (without / "report").exists()


def test_report_without_psf_omits_sextractor_kron(region: tuple[EBModel, Table], tmp_path: Path) -> None:
    """apply must not fail where the prepared images are absent: the report then omits the aperpy comparison."""
    m, measured = region
    cfg = dataclasses.replace(m.config, images=dataclasses.replace(m.config.images, psf_matched=str(tmp_path / "none.fits")))
    page = write_report(tmp_path / "rep", cfg, m, measured, m.apply(measured))
    assert "SExtractor Kron comparison is omitted" in page.read_text()
