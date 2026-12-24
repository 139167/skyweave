"""Local sensor observation contract for continuous WVR BFM policies."""

from __future__ import annotations

import math

import numpy as np

from .gym_env import OBSERVATION_INDEX, OBSERVATION_NAMES
from .wvr_versus import WvrVersusEnv

LOCAL_OBSERVATION_NAMES: tuple[str, ...] = tuple(
    name for name in OBSERVATION_NAMES if name not in {"yaw_sin", "yaw_cos"}
)
assert len(LOCAL_OBSERVATION_NAMES) == 31


def local_observation(env: WvrVersusEnv, side: int = 0) -> np.ndarray:
    """Rotate relative target position into own heading frame and remove yaw."""
    base = env.base_observation(side)
    own = env.world.own if side == 0 else env.world.target
    yaw = own.yaw_rad
    n = float(base[OBSERVATION_INDEX["relative_north_norm"]])
    e = float(base[OBSERVATION_INDEX["relative_east_norm"]])
    forward = math.cos(yaw) * n + math.sin(yaw) * e
    right = -math.sin(yaw) * n + math.cos(yaw) * e
    values = []
    for name in LOCAL_OBSERVATION_NAMES:
        if name == "relative_north_norm":
            values.append(forward)
        elif name == "relative_east_norm":
            values.append(right)
        else:
            values.append(float(base[OBSERVATION_INDEX[name]]))
    return np.asarray(values, dtype=np.float32)
