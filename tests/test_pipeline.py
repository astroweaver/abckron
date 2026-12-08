"""`abckron init` (template complete and valid), `run-all` argument checks, `plot-prior`, and the docs list every
config key."""
from __future__ import annotations

import dataclasses
import tomllib
import typing
from pathlib import Path

import numpy as np
import pytest
from astropy.table import Table
from conftest import ROOT

from abckron.cli import main as cli_main
from abckron.config import Config, load_config
from abckron.model import EBModel
from abckron.pipeline import _parse_uses, init_config, run_all


def _keys(cls: type, prefix: str = "") -> list[str]:
    """Dotted names of every TOML key of a config dataclass (sub-tables included)."""
    out = []
    hints = typing.get_type_hints(cls)
    for f in dataclasses.fields(cls):
        if not f.metadata.get("toml", True):
            continue
        name = f"{prefix}{f.name}"
        out.append(name)
        if dataclasses.is_dataclass(hints[f.name]):
            out += _keys(hints[f.name], f"{name}.")
    return out


def test_init_writes_a_complete_valid_template(tmp_path: Path) -> None:
    p = init_config("uncover-lw", tmp_path)
    cfg = load_config(p)
    assert cfg.field.name == "uncover-lw" and cfg.method.zeta_k_crit == "calibrate"
    assert sorted(f.name for f in tmp_path.iterdir()) == ["uncover-lw.local.toml", "uncover-lw.toml"]
    data = tomllib.loads(p.read_text())
    missing = []
    for key in _keys(Config):
        d = data
        for part in key.split("."):
            if part not in d:
                missing.append(key)
                break
            d = d[part]
    assert missing == []
    with pytest.raises(FileExistsError):
        init_config("uncover-lw", tmp_path)
    assert cli_main(["init", "other", "--out", str(tmp_path)]) == 0     # another field next to it
    assert cli_main(["init", "other", "--out", str(tmp_path)]) == 2     # never overwrites


def test_docs_list_every_config_key() -> None:
    text = (ROOT / "docs" / "config.md").read_text()
    missing = [k for k in _keys(Config)
               if (f"[{k}]" if "." not in k else f"`{k.split('.')[-1]}`") not in text]
    assert missing == []


def test_run_all_argument_checks(tmp_path: Path, cfg_v21: Config) -> None:
    with pytest.raises(ValueError, match="STEP=PATH"):
        _parse_uses(["noise"])
    with pytest.raises(FileNotFoundError):
        _parse_uses([f"noise={tmp_path / 'missing.json'}"])
    with pytest.raises(ValueError, match="cannot be skipped"):
        run_all(cfg_v21, tmp_path / "runs", "test", skips={"noise"})
    with pytest.raises(FileNotFoundError, match="state.json"):
        run_all(cfg_v21, tmp_path / "runs", "test", resume=tmp_path)
    assert not (tmp_path / "runs").exists()


def test_plot_prior_atlas_and_compare(model_v21: EBModel, golden: Table, legacy: dict[str, np.ndarray],
                                      tmp_path: Path) -> None:
    pytest.importorskip("matplotlib")
    from abckron.plot import atlas, common_cells, compare, marginal_mag
    real = golden[legacy["prior_rows"]]
    out = atlas(model_v21, tmp_path / "atlas.png", real)
    assert out.stat().st_size > 50_000
    with pytest.raises(FileExistsError):
        atlas(model_v21, out)
    gm = marginal_mag(model_v21.prior)
    assert gm.shape == (26, 160) and np.allclose(gm.sum(1), 1)
    ma, mb, aa, ab = common_cells(model_v21.prior, model_v21.prior)
    assert ma.size == 26 and aa.size == 14
    assert compare(model_v21, model_v21, tmp_path / "cmp.png", ("a", "b")).is_file()
    real_path = tmp_path / "real.fits"
    real.write(real_path)
    model_path = ROOT / "tests" / "data" / "minerva_v21_ebmodel.json"
    assert cli_main(["plot-prior", "--model", str(model_path), "--real", str(real_path), "--out",
                     str(tmp_path / "cli.png")]) == 0
