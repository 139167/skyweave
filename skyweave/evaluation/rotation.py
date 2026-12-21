"""WVR rotation audit with fixed controls and an isolated observation comparison."""

from __future__ import annotations

import math
from collections import Counter

import numpy as np

from ..core.sensors import SensorConfig
from ..core.wvr_tactics import WVR_TACTICS_OBSERVATION_NAMES as FEATURES
from ..core.wvr_versus import WvrVersusEnv
from .wvr import WvrOptionPilot

# These legacy inputs change sign under a horizontal half-turn. The last
# feature is the north component of a cross product, despite its name.
ROTATING = (
    "yaw_sin", "yaw_cos", "relative_north_norm", "relative_east_norm",
    "tactic_los_fpa_rate_norm",
)
ROTATING_INDICES = [FEATURES.index(name) for name in ROTATING]
GROUPS = {
    "heading": ROTATING_INDICES[:2],
    "horizontal_position": ROTATING_INDICES[2:4],
    "los_component": ROTATING_INDICES[4:],
}
HALF_TURN = np.array([-1.0, -1.0, 1.0])
QUIET = SensorConfig(
    visual_position_sigma_base_m=0.0, visual_position_sigma_per_km_m=0.0,
    visual_velocity_sigma_base_mps=0.0, visual_velocity_sigma_per_km_mps=0.0,
)


def _trial(pilot: WvrOptionPilot, seed: int, max_time_s: float) -> dict:
    """Use the original policy's controls in both worlds, including after disagreement."""
    original, rotated = (
        WvrVersusEnv(max_time_s=max_time_s, sensor_config=QUIET) for _ in range(2)
    )
    original.reset(seed=seed)
    rotated.reset(seed=seed, rotate_180=True)
    pilot.reset()
    first = {}
    counts = Counter()
    changed = set()
    max_position_error = max_velocity_error = 0.0
    while not original.done and not rotated.done:
        time = original.time_s
        requests = []
        for side in (0, 1):
            obs = original.tactic_observation(side)
            other = rotated.tactic_observation(side)
            mask = np.abs(obs - other) > 1e-5
            changed.update(FEATURES[i] for i in np.flatnonzero(mask))
            requested = pilot.decide(obs, time_s=time)
            requests.append(requested)
            # Counterfactual requests are measured but never applied.
            alternative = pilot.decide(other, time_s=time)
            if requested != alternative:
                first.setdefault("request", time)
                counts["request"] += 1
                # Identical history and geometry. Repair one group at a time.
                for group, indices in GROUPS.items():
                    probe = other.copy()
                    probe[indices] = obs[indices]
                    if pilot.decide(probe, time_s=time) == requested:
                        counts[group] += 1
            aligned = other.copy()
            aligned[ROTATING_INDICES] *= -1
            if np.max(np.abs(obs - aligned)) > 1e-5:
                first.setdefault("aligned_observation", time)
            if requested != pilot.decide(aligned, time_s=time):
                first.setdefault("aligned_request", time)

        _, _, _, _, _, info = original.tactic_step(*requests)
        # Replay exactly the same controls. Advance the rotated option history
        # with the executed options so the next feature vectors are comparable.
        rotated.step(info["tactic_action_blue"], info["tactic_action_red"])
        for name, a, b, tactics in (
            ("blue", original.blue.own, rotated.blue.own, rotated.wt_blue),
            ("red", original.red.own, rotated.red.own, rotated.wt_red),
        ):
            tactics.finish_option(info[f"{name}_option"], rotated.done, False)
            max_position_error = max(max_position_error, float(np.linalg.norm(
                a.position_ned_m * HALF_TURN - b.position_ned_m
            )))
            max_velocity_error = max(max_velocity_error, float(np.linalg.norm(
                a.velocity_ned_mps * HALF_TURN - b.velocity_ned_mps
            )))
    return {
        "seed": seed,
        "steps": original.world.step_count,
        "first_difference_s": first,
        "changed_features": sorted(changed),
        "differing_requests": counts["request"],
        "restored_by_group": {name: counts[name] for name in GROUPS},
        "max_position_error_m": max_position_error,
        "max_velocity_error_mps": max_velocity_error,
        "original_end": original.termination_reason,
        "rotated_end": rotated.termination_reason,
    }


def audit_rotation(policy, *, seed: int, episodes: int, max_time_s: float) -> dict:
    if episodes < 1 or not math.isfinite(max_time_s) or max_time_s <= 0:
        raise ValueError("Expected positive episodes and a finite positive duration")
    pilot = WvrOptionPilot(policy)
    trials = [_trial(pilot, seed + i, max_time_s) for i in range(episodes)]
    return {
        "protocol": "wvr_fixed_controls_v1",
        "seed": seed,
        "episodes": episodes,
        "max_time_s": max_time_s,
        "visual_noise": False,
        "feature_tolerance": 1e-5,
        "aligned_features": list(ROTATING),
        "total_requests": 2 * sum(t["steps"] for t in trials),
        "differing_requests": sum(t["differing_requests"] for t in trials),
        "restored_by_group": {
            name: sum(t["restored_by_group"][name] for t in trials) for name in GROUPS
        },
        "episodes_with_difference": dict(Counter(
            key for trial in trials for key in trial["first_difference_s"]
        )),
        "termination_mismatches": sum(t["original_end"] != t["rotated_end"] for t in trials),
        "trials": trials,
    }
