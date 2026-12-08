"""The fixed-extent MINERVA region fixture (tests/data/minerva_region, scripts/make_measure_fixture.py)."""
from __future__ import annotations

import json
import tomllib
from pathlib import Path
from typing import Any

import numpy as np
from astropy.table import Table

from abckron.config import Config, config_from_dict

ROOT = Path(__file__).resolve().parents[1]
REGION = ROOT / "tests" / "data" / "minerva_region"
REGION_X0, REGION_Y0 = 3800, 0                  # region origin in the prepared cutout
CUTOUT_X0, CUTOUT_Y0 = 20750.0, 14250.0         # cutout origin in the mosaic
EXPECTED_NOISE = json.loads((REGION / "expected_noise_model.json").read_text()) if REGION.is_dir() else {}


def region_overrides() -> dict[str, Any]:
    """Machine-local style overrides that point the MINERVA v2.1 config at the region."""
    fx = EXPECTED_NOISE["fixture"]
    return {"images": {"dir": str(REGION), "segmap_noise": "segmap_mask.fits"},
            "catalog": {"path": str(REGION / "catalog.fits"),
                        "xy_offset": [CUTOUT_X0 + REGION_X0, CUTOUT_Y0 + REGION_Y0]},
            "noise": {"radii_pix": fx["radii_pix"], "n_apertures": fx["n_apertures"], "seed": fx["seed"]}}


def region_config(config: str = "minerva_uds_lw_v21.toml", **section_updates: dict[str, Any]) -> Config:
    """MINERVA config of record pointed at the region; extra keyword sections update it further."""
    data = tomllib.loads((ROOT / "tests" / "configs" / config).read_text())
    for section, values in {**region_overrides()}.items():
        data[section].update(values)
    for section, values in section_updates.items():
        data[section].update(values)
    return config_from_dict(data, base_dir=ROOT / "tests" / "configs")


def toml_lines(d: dict[str, Any]) -> str:
    """Write a two-level dict of plain values as TOML (for --local files in CLI tests)."""
    def val(v: Any) -> str:
        if isinstance(v, str):
            return json.dumps(v)
        if isinstance(v, (list, tuple)):
            return "[" + ", ".join(val(x) for x in v) + "]"
        return repr(v)
    out = []
    for section, values in d.items():
        out.append(f"[{section}]")
        out += [f"{k} = {val(v)}" for k, v in values.items()]
    return "\n".join(out) + "\n"


def expected_measured() -> Table:
    """The study's measurement of the region (NaN for no value)."""
    t = Table.read(REGION / "expected_measured.fits")
    for c in t.colnames:
        if np.ma.isMaskedArray(t[c]) and t[c].dtype.kind == "f":
            t[c] = t[c].filled(np.nan)
    return t
