"""Strict configuration loading, resolved dump and hash."""
from __future__ import annotations

import dataclasses

import tomllib
from pathlib import Path

import pytest
from conftest import CONFIGS

from abckron.config import Config, ConfigError, MethodConfig, config_from_dict, dump_toml, load_config


def _v21_dict() -> dict:
    return tomllib.loads((CONFIGS / "minerva_uds_lw_v21.toml").read_text())


@pytest.mark.parametrize("path", [("method", "kron_floor"), ("prior", "bogus"), ("not_a_section",)])
def test_unknown_key_rejected(path: tuple[str, ...]) -> None:
    d = _v21_dict()
    if len(path) == 1:
        d[path[0]] = {"x": 1}
    else:
        d[path[0]][path[1]] = 1.0
    with pytest.raises(ConfigError, match="unknown key"):
        config_from_dict(d)


def test_retired_keys_load_at_their_defaults_only(cfg_v21: Config) -> None:
    """Model files written on 2026-12-06 store the removed [prior] keys at their defaults: dropped, same hash."""
    d = _v21_dict()
    d["prior"] |= {"err_ref_common_njy": 0.0, "gamma": 0.0, "q_floor": 1.05, "min_snr": 0.0}
    assert config_from_dict(d).sha256() == config_from_dict(_v21_dict()).sha256()
    d["prior"]["min_snr"] = 3.0
    with pytest.raises(ConfigError, match="removed on 2026-12-06"):
        config_from_dict(d)


def test_unknown_key_in_inline_table_rejected() -> None:
    d = _v21_dict()
    d["kernel"]["cells"]["env3"] = "mixture"
    with pytest.raises(ConfigError, match="unknown key"):
        config_from_dict(d)
    d = _v21_dict()
    d["prior"]["mag_centers"]["stride"] = 0.5
    with pytest.raises(ConfigError, match="unknown key"):
        config_from_dict(d)


@pytest.mark.parametrize("section,key,value", [
    ("method", "nofill", 1),                  # int for bool
    ("method", "switch_max_snr", "20"),       # string for float
    ("method", "max_aper_idx", 2.0),          # float for int
    ("method", "zeta_k_crit", "fit"),         # only "calibrate" allowed
    ("method", "crowd_rules", ["d_seg", "area"]),
    ("method", "kron_floor_pix", 3.0),        # not an aperture radius
    ("method", "max_aper_idx", 6),            # beyond the aperture set
    ("prior", "area", "kron"),
    ("prior", "beta", 0.5),                   # beta with area = iso
    ("kernel", "cells", {"env0": "gaussian"}),
    ("errors", "inflation", [1.0, 1.0]),
    ("photometry", "ee_floors", [2.0, 1.5]),
])
def test_bad_values_rejected(section: str, key: str, value: object) -> None:
    d = _v21_dict()
    d[section][key] = value
    with pytest.raises(ConfigError):
        config_from_dict(d)


def test_calibrate_placeholders(cfg_v3: Config) -> None:
    assert cfg_v3.prior.beta == "calibrate" and cfg_v3.errors.inflation == "calibrate"
    assert cfg_v3.kernel.cells.moment_envs() == (0, 1)
    assert cfg_v3.method.crowd_rules == ("d_seg",) and cfg_v3.method.f_sys == (0.0, 0.0)


def test_defaults_are_v21(cfg_v21: Config) -> None:
    """The method defaults are v2.1's, except crowd_zeta_iso_crit (2.0 since 2026-12-08; v2.1 used 1.91)."""
    v21_now = dataclasses.replace(cfg_v21.method, crowd_zeta_iso_crit=2.0)
    assert v21_now == MethodConfig()
    assert config_from_dict({}).method == v21_now


@pytest.mark.parametrize("name", ["minerva_uds_lw_v21.toml", "minerva_uds_lw_v3.toml"])
def test_resolved_round_trip(name: str, tmp_path: Path) -> None:
    cfg = load_config(CONFIGS / name)
    p = tmp_path / "resolved.toml"
    p.write_text(dump_toml(cfg))
    back = load_config(p)
    assert back == cfg and back.sha256() == cfg.sha256()


def test_local_override(tmp_path: Path) -> None:
    local = tmp_path / "local.toml"
    local.write_text('[images]\ndir = "/data/prepared"\n')
    cfg = load_config(CONFIGS / "minerva_uds_lw_v21.toml", local)
    assert cfg.image_path("psf_matched") == Path("/data/prepared/matched_psf.fits")
    assert cfg.method == load_config(CONFIGS / "minerva_uds_lw_v21.toml").method
    bad = tmp_path / "bad.toml"
    bad.write_text('[images]\npsf = "x.fits"\n')
    with pytest.raises(ConfigError, match="unknown key"):
        load_config(CONFIGS / "minerva_uds_lw_v21.toml", bad)


def test_relative_paths_resolve_against_config_dir(cfg_v21: Config) -> None:
    assert cfg_v21.image_path("kron") == CONFIGS / "prepared" / "matched_optavg.fits"
