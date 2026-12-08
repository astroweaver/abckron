"""ABC-Kron v4 injection lookup (abckron.lookup): kNN quantiles, local-linear correction, model file round trip and
apply."""
from __future__ import annotations

import dataclasses
from pathlib import Path

import numpy as np
import pytest
from astropy.table import Table

from abckron.lookup import LookupTable, features
from abckron.model import EBModel


def _synthetic(n: int, seed: int) -> tuple[dict[str, np.ndarray], np.ndarray]:
    rng = np.random.default_rng(seed)
    f = {"a": rng.uniform(0, 1, n), "b": rng.normal(0, 1, n)}
    y = 0.4 * f["a"] + 0.05 * f["b"] + rng.normal(0, 0.01, n)
    return f, y


def test_lookup_median_quantiles_and_local_linear() -> None:
    f, y = _synthetic(40_000, 1)
    w = np.ones_like(y)
    edge = {"a": np.full(200, 0.0), "b": np.zeros(200)}            # at the edge of the training range: a = 0
    truth = 0.0
    plain = LookupTable.fit(f, y, w, ("a", "b"), 100, False)
    loclin = LookupTable.fit(f, y, w, ("a", "b"), 100, True)
    q_plain, q_ll = plain.predict(edge), loclin.predict(edge)
    assert np.median(q_plain[:, 1]) - truth > 0.005                 # neighbors lie on one side: biased high
    assert abs(np.median(q_ll[:, 1]) - truth) < 0.002               # the local slope removes it
    mid = {"a": np.full(200, 0.5), "b": np.zeros(200)}
    q = loclin.predict(mid)
    assert np.median(q[:, 1]) == pytest.approx(0.2, abs=0.005)
    assert np.median(q[:, 2] - q[:, 0]) == pytest.approx(2 * 0.01, rel=0.25)   # 16-84% width of the scatter


def test_lookup_round_trip() -> None:
    f, y = _synthetic(5_000, 2)
    t = LookupTable.fit(f, y, np.ones_like(y), ("a", "b"), 50, True)
    t.set_reach_reference()
    t2 = LookupTable.from_dict(t.to_dict())
    probe = {"a": np.linspace(0, 1, 50), "b": np.linspace(-1, 1, 50)}
    assert np.allclose(t.predict(probe), t2.predict(probe), atol=1e-6)
    assert t2.reach_p99 == pytest.approx(t.reach_p99)


def test_model_with_lookup_applies_and_round_trips(model_v21: EBModel, golden: Table, tmp_path: Path) -> None:
    m = model_v21
    d, fl = m.inputs(golden)
    f = features(golden, d, fl, m.config, m.growth, m.noise, m.zeta_k_crit)
    y = np.full(len(golden), 0.1) + 0.0 * f["m_u"]                   # every source needs c = 10**0.1
    names = m.config.lookup.features
    table = LookupTable.fit(f, y, np.ones(len(golden)), names, 20, True)
    table.set_reach_reference()
    cfg = dataclasses.replace(m.config, method=dataclasses.replace(m.config.method, estimator="lookup"))
    lm = dataclasses.replace(m, config=cfg, lookup=table)
    out = lm.apply(golden)
    ok = np.isfinite(out["u"]) & (np.asarray(out["u"]) > 0)
    assert np.allclose(np.asarray(out["total"])[ok], np.asarray(out["u"])[ok] * 10**0.1, rtol=1e-5)
    assert out.colnames == ["total", "total_err", "c_16", "c_50", "c_84", "u", "su", "flag_lookup_sparse", "flag_depth"]
    path = lm.save(tmp_path / "v4.json")
    back = EBModel.load(path)
    assert back.lookup is not None and np.allclose(back.apply(golden)["total"], out["total"], equal_nan=True, rtol=1e-6)
    with pytest.raises(ValueError, match="no lookup table"):
        dataclasses.replace(m, config=cfg).apply(golden)
