"""Method constants of abckron.

These numbers define the method rather than a field. They are written into every EBModel file and
compared on load, so a model file is never applied with constants it was not built with.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np


def default_c_grid() -> np.ndarray:
    """Grid of c (Kron-to-point-source ratio): 160 points log-spaced on 0.5-60."""
    return np.exp(np.linspace(np.log(0.5), np.log(60.0), 160))


@dataclass(frozen=True)
class MethodConstants:
    """Numerical guards and environment-class thresholds (MINERVA v2.1 values, unchanged in v3).

    Attributes:
        mag_floor_sigma: conditioning magnitude uses max(u, mag_floor_sigma * su).
        mfrac_clip: Kron masked fraction is clipped to [0, mfrac_clip] in the noise of v.
        r_kron_nan_pix: a non-finite Kron radius is replaced by this radius (pixels).
        r_kron_min_pix: Kron radius lower clip (pixels).
        flat_factor: a dropped Kron measurement gets sv = flat_factor * su (flat likelihood in c).
        rho_clip: |rho| is clipped at this value in the likelihood.
        halo_u_floor: the halo ratio zown / u uses max(u, halo_u_floor).
        d_seg_nan: a non-finite distance to the nearest other segment means no neighbor within
            this distance (the feature window, pixels).
        prior_floor: prior values are floored here before the logarithm.
        em_weight_cut: rows with kernel weight below this fraction of the cell maximum are skipped.
        env_isolated_mfrac_max: env 0 needs masked fraction below this value ...
        env_isolated_nn_min: ... and nearest detection beyond this many Kron radii (v2.1 value; the threshold
            used is `[method] env_isolated_nn_rk`, whose default equals it; kept in the stored constants of model files).
        env_crowded_mfrac_min: env 2 if masked fraction is at least this value ...
        env_crowded_nn_max: ... or the nearest detection is within this many Kron radii.
    """

    mag_floor_sigma: float = 0.5
    mfrac_clip: float = 0.8
    r_kron_nan_pix: float = 2.5
    r_kron_min_pix: float = 1.0
    flat_factor: float = 1e6
    rho_clip: float = 0.95
    halo_u_floor: float = 1e-3
    d_seg_nan: float = 40.0
    prior_floor: float = 1e-300
    em_weight_cut: float = 1e-3
    env_isolated_mfrac_max: float = 1e-3
    env_isolated_nn_min: float = 3.0
    env_crowded_mfrac_min: float = 0.05
    env_crowded_nn_max: float = 1.5

    def to_dict(self) -> dict[str, float]:
        return asdict(self)


CONSTANTS = MethodConstants()
N_ENV = 3
