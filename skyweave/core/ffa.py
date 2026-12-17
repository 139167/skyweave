"""Free-for-all WVR environment with 1 learner and independent rule opponents."""

from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import dataclass

import gymnasium as gym
import numpy as np
from gymnasium import spaces
from numpy.typing import NDArray

from .concepts import TacticalConfig, TacticalConcepts, extract_concepts
from .decision import FlightTarget, MissionContext
from .fdm.kinematic import KinematicFDM
from .geometry import (
    G0,
    bearing_to_points,
    clamp,
    forward_vector,
    gun_lead_solution,
    unit_vector,
    wrap_angle,
)
from .gym_env import (
    DEFAULT_MAX_FLIGHT_PATH_DELTA_RAD,
    DEFAULT_MAX_HEADING_DELTA_RAD,
    DEFAULT_MAX_SPEED_DELTA_MPS,
    OBSERVATION_NAMES,
    build_agent_observation,
)
from .skills import WvrSkill
from .state import AircraftState
from .weapons import fire_burst


FFA_OTHER_SLOTS = 3
FFA_OBSERVATION_NAMES: tuple[str, ...] = OBSERVATION_NAMES + (
    "lead_heading_error_norm",
    "lead_flight_path_error_norm",
    "lead_time_of_flight_norm",
    "los_yaw_rate_norm",
    "los_fpa_rate_norm",
    "own_health",
    "target_health",
    "alive_fraction",
    "time_remaining_norm",
    "threat_count_norm",
    "max_threat_level",
    "target_age_norm",
    "target_switch_flag",
    "orbit_duration_norm",
    "global_energy_margin_norm",
    *(
        name
        for slot in range(FFA_OTHER_SLOTS)
        for name in (
            f"other{slot + 1}_present",
            f"other{slot + 1}_threat",
            f"other{slot + 1}_range_norm",
            f"other{slot + 1}_bearing_error_norm",
            f"other{slot + 1}_angle_off_norm",
            f"other{slot + 1}_altitude_diff_norm",
        )
    ),
    "steer_heading_cue",
    "steer_fpa_cue",
)


@dataclass(frozen=True)
class FFARewardConfig:
    """Selfish reward weights for one agent in free-for-all combat.

    The dense tactical signal is potential-based:

    ``r_shaping = potential_coef * (gamma * Phi(s') - Phi(s))``

    where ``Phi`` combines offensive geometry, incoming threat, energy margin
    and altitude safety.  Potential-based shaping telescopes over an episode,
    so looping or stalling cannot farm reward; it only accelerates credit
    assignment toward the sparse combat events (hits, kills, death, win).
    """

    kill_bonus: float = 200.0
    death_penalty: float = -100.0
    hit_bonus: float = 40.0
    damage_taken_penalty: float = -20.0
    last_alive_bonus: float = 150.0
    timeout_survival_bonus: float = -20.0
    time_step_penalty: float = -0.005
    action_smoothness_coef: float = 0.02
    potential_coef: float = 0.80
    potential_gamma: float = 0.998
    offense_range_scale_km: float = 3.0
    offense_range_weight: float = 1.40
    offense_nose_weight: float = 1.00
    offense_lead_weight: float = 2.00
    offense_tail_weight: float = 0.80
    within_gun_bonus: float = 1.20
    gun_solution_bonus: float = 5.00
    close_overshoot_penalty: float = -1.20
    close_range_km: float = 0.70
    orbit_speed_threshold_mps: float = 55.0
    orbit_penalty: float = -0.80
    orbit_stall_penalty: float = -0.25
    orbit_grace_steps: int = 4
    orbit_ramp_steps: int = 14
    threat_solution_penalty: float = 5.00
    threat_envelope_penalty: float = 1.50
    threat_nose_penalty: float = 0.50
    threat_close_penalty: float = 0.30
    threat_cap: float = 7.00
    energy_weight: float = 0.35
    energy_scale_m: float = 3000.0
    altitude_floor_weight: float = 0.50
    hit_damage: float = 1.0


def get_ffa_reward_config(mode: str = "combat") -> FFARewardConfig:
    """Return a named, auditable reward preset."""
    if mode == "combat":
        return FFARewardConfig()
    if mode == "win":
        # Winning dominates kill trading: one-kill win is worth ~520 while a
        # two-kill death nets roughly zero after penalties.
        return FFARewardConfig(
            kill_bonus=100.0,
            hit_bonus=20.0,
            death_penalty=-200.0,
            damage_taken_penalty=-30.0,
            last_alive_bonus=400.0,
            timeout_survival_bonus=-50.0,
            time_step_penalty=-0.01,
            potential_coef=0.25,
            orbit_stall_penalty=-0.50,
            orbit_grace_steps=3,
        )
    raise ValueError(f"Unknown FFA reward mode {mode!r}.")


class FFAEnv(gym.Env):
    """Four-way free-for-all environment.

    Agent 0 is the learner. Agents 1..N-1 use the interpretable WVR/BFM rule
    skills independently, each selecting the opponent threatening them first
    and otherwise the nearest opponent. Every aircraft has its own target and
    its own selfish reward: there is no team reward.
    """

    metadata = {"render_modes": []}

    def __init__(
        self,
        *,
        n_agents: int = 4,
        seed: int = 0,
        max_time_s: float = 240.0,
        tactical: TacticalConfig | None = None,
        reward_config: FFARewardConfig | None = None,
        control_mode: str = "heading",
        turn_rate_gain: float = 1.0,
        termination_mode: str = "learner",
        target_selection_mode: str = "nearest",
        start_mode: str = "merge",
        target_lock_steps: int = 12,
        threat_override_threshold: float = 0.70,
        target_switch_far_km: float = 9.0,
        target_switch_range_ratio: float = 1.00,
        learner_max_load_factor: float = 7.0,
        opponent_load_factor_range: tuple[float, float] = (7.0, 7.0),
    ) -> None:
        super().__init__()
        if n_agents < 2:
            raise ValueError("FFAEnv requires at least two agents.")
        if control_mode not in {"heading", "rate"}:
            raise ValueError("control_mode must be 'heading' or 'rate'.")
        if turn_rate_gain <= 0.0:
            raise ValueError("turn_rate_gain must be positive.")
        if termination_mode not in {"learner", "last_alive"}:
            raise ValueError(
                "termination_mode must be 'learner' or 'last_alive'."
            )
        if target_selection_mode not in {
            "nearest",
            "vulnerable",
            "third_party",
            "energy",
        }:
            raise ValueError(
                "target_selection_mode must be nearest, vulnerable, "
                "third_party or energy."
            )
        if start_mode not in {"merge", "turning_duel"}:
            raise ValueError("start_mode must be 'merge' or 'turning_duel'.")
        if start_mode == "turning_duel" and n_agents != 2:
            raise ValueError("turning_duel start mode requires exactly two agents.")
        if opponent_load_factor_range[0] <= 0.0:
            raise ValueError("opponent_load_factor_range must be positive.")
        if opponent_load_factor_range[1] < opponent_load_factor_range[0]:
            raise ValueError(
                "opponent_load_factor_range low bound must not exceed high bound."
            )
        self.n_agents = int(n_agents)
        self.rng = np.random.default_rng(seed)
        self.max_time_s = float(max_time_s)
        self.start_mode = start_mode
        self.control_mode = control_mode
        self.turn_rate_gain = float(turn_rate_gain)
        self.termination_mode = termination_mode
        self.target_selection_mode = target_selection_mode
        self.target_lock_steps = int(target_lock_steps)
        self.threat_override_threshold = float(threat_override_threshold)
        self.target_switch_far_km = float(target_switch_far_km)
        self.target_switch_range_ratio = float(target_switch_range_ratio)
        self.learner_max_load_factor = float(learner_max_load_factor)
        self.opponent_load_factor_range = opponent_load_factor_range
        self.tactical = tactical or TacticalConfig(
            decision_interval_s=0.5,
            gun_range_km=2.0,
            gun_min_range_km=0.25,
            gun_angle_deg=15.0,
            gun_hit_radius_m=10.0,
            gun_fire_extra_tolerance_deg=1.0,
        )
        self.reward_config = reward_config or FFARewardConfig()
        self.rule_skill = WvrSkill()
        self.agents: list[AircraftState] = []
        self.fdms: list[KinematicFDM] = []
        self.health = np.ones(self.n_agents, dtype=float)
        self.alive_mask = np.ones(self.n_agents, dtype=bool)
        self.last_actions = np.zeros((self.n_agents, 3), dtype=np.float32)
        self.kills = np.zeros(self.n_agents, dtype=float)
        self.damage_dealt = np.zeros(self.n_agents, dtype=float)
        self.time_s = 0.0
        self.step_count = 0
        self.done = False
        self.termination_reason: str | None = None
        self.engagement_active = False
        self.pre_merge_time_s = 0.0
        self.targets = [-1] * self.n_agents
        self.target_lock_remaining = np.zeros(self.n_agents, dtype=int)
        self.target_age = np.zeros(self.n_agents, dtype=int)
        self.target_switched = np.zeros(self.n_agents, dtype=bool)
        self.orbit_steps = np.zeros(self.n_agents, dtype=int)
        self.target_selection_reasons = ["initial"] * self.n_agents
        self.opponent_profiles: list[str] = ["bfm"] * self.n_agents
        self.break_steps_remaining = np.zeros(self.n_agents, dtype=int)
        self.break_heading = np.zeros(self.n_agents, dtype=float)
        self._previous_potential = np.zeros(self.n_agents, dtype=float)
        self._has_previous_action = False
        self._reset_called = False

        self.action_space = spaces.Box(
            low=-1.0,
            high=1.0,
            shape=(3,),
            dtype=np.float32,
        )
        self.observation_space = spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=(len(FFA_OBSERVATION_NAMES),),
            dtype=np.float32,
        )

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict | None = None,
    ) -> tuple[NDArray[np.float32], dict]:
        del options
        super().reset(seed=seed)
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        self.agents = []
        self.fdms = [KinematicFDM() for _ in range(self.n_agents)]
        for index, fdm in enumerate(self.fdms):
            if index == 0:
                fdm.max_load_factor = self.learner_max_load_factor
            else:
                fdm.max_load_factor = float(
                    self.rng.uniform(*self.opponent_load_factor_range)
                )
        opponent_profiles = [
            "bfm" if index % 3 == 1 else "reactive"
            for index in range(max(self.n_agents - 1, 0))
        ]
        self.rng.shuffle(opponent_profiles)
        self.opponent_profiles = ["learner", *opponent_profiles]
        self.break_steps_remaining[:] = 0
        self.break_heading[:] = 0.0

        pre_merge_time = 0.0
        if self.start_mode == "merge":
            base_angles = np.linspace(
                0.0,
                2.0 * math.pi,
                self.n_agents,
                endpoint=False,
            ) + float(self.rng.uniform(0.0, 2.0 * math.pi))
            merge_time_center = float(self.rng.uniform(9.0, 13.0))
            merge_altitude = float(self.rng.uniform(3200.0, 5000.0))
            merge_center_north = float(self.rng.uniform(-200.0, 200.0))
            merge_center_east = float(self.rng.uniform(-200.0, 200.0))
            merge_radius = float(self.rng.uniform(200.0, 280.0))
            aim_phase = float(self.rng.uniform(0.0, 2.0 * math.pi))
            aim_points: list[np.ndarray] = []
            for index, base_angle in enumerate(base_angles):
                agent_angle = float(base_angle + self.rng.uniform(-0.08, 0.08))
                speed_mps = float(self.rng.uniform(220.0, 280.0))
                flight_time_s = max(
                    5.0,
                    merge_time_center + float(self.rng.uniform(-0.25, 0.25)),
                )
                radius_m = speed_mps * flight_time_s
                north_m = merge_center_north + radius_m * math.cos(agent_angle)
                east_m = merge_center_east + radius_m * math.sin(agent_angle)
                altitude_m = merge_altitude + float(self.rng.uniform(-90.0, 90.0))

                # Every aircraft converges on a distinct point inside a small
                # merge volume. The crossing geometry keeps the four aircraft
                # within visual range without spawning them on top of each other.
                aim_angle = float(base_angle + aim_phase)
                aim_north = merge_center_north + merge_radius * math.cos(aim_angle)
                aim_east = merge_center_east + merge_radius * math.sin(aim_angle)
                aim_points.append(np.array([aim_north, aim_east], dtype=float))
                inward_heading = math.atan2(aim_east - east_m, aim_north - north_m)
                heading = wrap_angle(
                    inward_heading + float(self.rng.uniform(-0.025, 0.025))
                )
                self.agents.append(
                    AircraftState(
                        entity_id=f"free-{index}",
                        team=f"team-{index}",
                        position_ned_m=np.array(
                            [north_m, east_m, -altitude_m],
                            dtype=float,
                        ),
                        velocity_ned_mps=forward_vector(0.0, 0.0, heading) * speed_mps,
                        yaw_rad=heading,
                        fuel_fraction=float(self.rng.uniform(0.55, 1.0)),
                        ammo_fraction=1.0,
                        health=1.0,
                    )
                )

            # Fly straight through the initial head-on furball merge before combat.
            inward_dirs = [
                unit_vector(
                    np.array(
                        [
                            aim_points[index][0] - agent.position_ned_m[0],
                            aim_points[index][1] - agent.position_ned_m[1],
                            0.0,
                        ]
                    )
                )
                for index, agent in enumerate(self.agents)
            ]
            initial_targets = [
                FlightTarget(
                    heading_rad=agent.yaw_rad,
                    altitude_m=agent.altitude_m,
                    speed_mps=agent.speed_mps,
                    flight_path_angle_rad=0.0,
                )
                for agent in self.agents
            ]
            crossed = [False] * self.n_agents
            while not all(crossed) and pre_merge_time < 40.0:
                for index, agent in enumerate(self.agents):
                    agent = self.fdms[index].step(
                        agent,
                        initial_targets[index],
                        self.tactical.decision_interval_s,
                    )
                    self.agents[index] = agent
                    aim_delta = np.array(
                        [
                            aim_points[index][0] - agent.position_ned_m[0],
                            aim_points[index][1] - agent.position_ned_m[1],
                        ]
                    )
                    if float(np.dot(aim_delta, inward_dirs[index][:2])) <= 0.0:
                        crossed[index] = True
                pre_merge_time += self.tactical.decision_interval_s
        else:
            altitude = float(self.rng.uniform(3200.0, 5000.0))
            own_heading = float(self.rng.uniform(-math.pi, math.pi))
            bearing = float(self.rng.uniform(-0.45, 0.45))
            range_m = float(self.rng.uniform(350.0, 1200.0))
            target_heading = wrap_angle(
                own_heading + float(self.rng.uniform(-1.15, 1.15))
            )
            own_speed = float(self.rng.uniform(230.0, 280.0))
            target_speed = float(self.rng.uniform(210.0, 265.0))
            target_altitude = altitude + float(self.rng.uniform(-180.0, 180.0))
            agent_heading = wrap_angle(own_heading + bearing)
            target_position = np.array(
                [
                    range_m * math.cos(agent_heading),
                    range_m * math.sin(agent_heading),
                    -target_altitude,
                ],
                dtype=float,
            )
            self.agents = [
                AircraftState(
                    entity_id="free-0",
                    team="team-0",
                    position_ned_m=np.array([0.0, 0.0, -altitude], dtype=float),
                    velocity_ned_mps=forward_vector(0.0, 0.0, own_heading) * own_speed,
                    yaw_rad=own_heading,
                    fuel_fraction=float(self.rng.uniform(0.55, 1.0)),
                    ammo_fraction=1.0,
                    health=1.0,
                ),
                AircraftState(
                    entity_id="free-1",
                    team="team-1",
                    position_ned_m=target_position,
                    velocity_ned_mps=(
                        forward_vector(0.0, 0.0, target_heading) * target_speed
                    ),
                    yaw_rad=target_heading,
                    fuel_fraction=float(self.rng.uniform(0.55, 1.0)),
                    ammo_fraction=1.0,
                    health=1.0,
                ),
            ]

        self.pre_merge_time_s = pre_merge_time
        self.engagement_active = True
        self.time_s = 0.0
        self.step_count = 0
        self.done = False
        self.termination_reason = None
        self.health[:] = 1.0
        self.alive_mask[:] = True
        self.last_actions[:] = 0.0
        self.kills[:] = 0.0
        self.damage_dealt[:] = 0.0
        self._has_previous_action = False
        self._reset_called = True

        pair_concepts = self._pairwise_concepts()
        self.targets = self._initial_targets(pair_concepts)
        self.target_lock_remaining[:] = self.target_lock_steps
        self.target_age[:] = 0
        self.target_switched[:] = False
        self.orbit_steps[:] = 0
        initial_reason = (
            "initial_turning_duel"
            if self.start_mode == "turning_duel"
            else "initial_merge"
        )
        self.target_selection_reasons = [initial_reason] * self.n_agents
        self._previous_potential, _ = self._agent_potential_components(pair_concepts)
        observation = self._agent_observation(0, pair_concepts, self.targets)
        return observation, self._info(pair_concepts, self.targets, None)

    def step(
        self,
        action: NDArray[np.float32],
    ) -> tuple[NDArray[np.float32], float, bool, bool, dict]:
        if not self._reset_called:
            self.reset()
        if self.done:
            raise RuntimeError("Cannot step a terminal FFA environment. Call reset() first.")

        action_array = np.clip(np.asarray(action, dtype=float).reshape(-1), -1.0, 1.0)
        if action_array.shape != (3,):
            raise ValueError(f"Expected ego action shape (3,), got {action_array.shape}")
        previous_actions = (
            self.last_actions.copy() if self._has_previous_action else None
        )

        pair_before = self._pairwise_concepts()
        targets_before = self.targets[:]
        flight_targets: list[FlightTarget | None] = [None] * self.n_agents
        actions_this_step = np.zeros((self.n_agents, 3), dtype=np.float32)
        for index in range(self.n_agents):
            if not self.alive_mask[index]:
                continue
            if index == 0:
                target = self._action_to_flight_target(0, action_array)
                actions_this_step[0] = action_array.astype(np.float32)
            else:
                target, rule_action = self._rule_agent_decision(
                    index,
                    targets_before,
                    pair_before,
                )
                actions_this_step[index] = rule_action
            flight_targets[index] = target.normalized()

        observations, rewards, terminated, truncated, info = self._finish_step(
            flight_targets,
            actions_this_step,
            previous_actions,
        )
        return observations[0], float(rewards[0]), terminated, truncated, info

    def step_all(
        self,
        actions: NDArray[np.float32],
    ) -> tuple[NDArray[np.float32], NDArray[np.float64], bool, bool, dict]:
        """Advance every alive aircraft with an externally supplied action."""
        if not self._reset_called:
            self.reset()
        if self.done:
            raise RuntimeError("Cannot step a terminal FFA environment. Call reset() first.")

        action_matrix = np.asarray(actions, dtype=float)
        if action_matrix.shape != (self.n_agents, 3):
            raise ValueError(
                f"Expected action matrix shape ({self.n_agents}, 3), "
                f"got {action_matrix.shape}."
            )
        action_matrix = np.clip(action_matrix, -1.0, 1.0).astype(np.float32)
        previous_actions = (
            self.last_actions.copy() if self._has_previous_action else None
        )
        flight_targets: list[FlightTarget | None] = [None] * self.n_agents
        for index in range(self.n_agents):
            if self.alive_mask[index]:
                flight_targets[index] = self._action_to_flight_target(
                    index,
                    action_matrix[index],
                ).normalized()
        return self._finish_step(
            flight_targets,
            action_matrix,
            previous_actions,
        )

    def _finish_step(
        self,
        flight_targets: list[FlightTarget | None],
        actions_this_step: NDArray[np.float32],
        previous_actions: NDArray[np.float32] | None,
    ) -> tuple[NDArray[np.float32], NDArray[np.float64], bool, bool, dict]:
        targets_before = self.targets[:]
        dt = self.tactical.decision_interval_s
        for index in range(self.n_agents):
            if self.alive_mask[index] and flight_targets[index] is not None:
                self.agents[index] = self.fdms[index].step(
                    self.agents[index],
                    flight_targets[index],
                    dt,
                )
        self.time_s += dt
        self.step_count += 1
        self.last_actions = actions_this_step
        self._has_previous_action = True

        was_alive = self.alive_mask.copy()
        crashed: set[int] = set()
        for index in range(self.n_agents):
            agent = self.agents[index]
            if was_alive[index] and agent.altitude_m <= self.tactical.min_safe_altitude_m:
                agent.alive = False
                self.health[index] = 0.0
                crashed.add(index)
        self._sync_health()

        pair_after = self._pairwise_concepts()
        shots = self._resolve_gunfire(pair_after, targets_before, was_alive)

        health_before = self.health.copy()
        hits_by_shooter = [0] * self.n_agents
        hits_by_target: dict[int, list[int]] = defaultdict(list)
        for shooter in range(self.n_agents):
            shot = shots[shooter]
            if shot is None:
                continue
            target_index, outcome = shot
            if outcome.fired:
                self.agents[shooter].ammo_fraction = outcome.ammo_fraction_after
            if outcome.hit:
                hits_by_shooter[shooter] += 1
                hits_by_target[target_index].append(shooter)
        for target_index, shooters in hits_by_target.items():
            self.health[target_index] = max(
                0.0,
                self.health[target_index]
                - len(shooters) * self.reward_config.hit_damage,
            )
        for shooter in range(self.n_agents):
            if hits_by_shooter[shooter] > 0:
                self.damage_dealt[shooter] += (
                    hits_by_shooter[shooter] * self.reward_config.hit_damage
                )
        self._sync_health()
        alive_after = self.alive_mask.copy()

        killed_targets = [
            index
            for index in range(self.n_agents)
            if was_alive[index]
            and health_before[index] > 0.0
            and self.health[index] <= 0.0
        ]
        kill_bonus_by_shooter = np.zeros(self.n_agents, dtype=float)
        for target_index in killed_targets:
            surviving_shooters = [
                shooter
                for shooter in hits_by_target[target_index]
                if alive_after[shooter]
            ]
            if surviving_shooters:
                share = self.reward_config.kill_bonus / len(surviving_shooters)
                for shooter in surviving_shooters:
                    kill_bonus_by_shooter[shooter] += share
                    self.kills[shooter] += 1.0 / len(surviving_shooters)

        alive_count = int(alive_after.sum())
        timeout = self.time_s >= self.max_time_s
        if self.termination_mode == "last_alive":
            if alive_count <= 1:
                self.done = True
                self.termination_reason = (
                    "ffa_win" if alive_count == 1 else "ffa_draw"
                )
            elif timeout:
                self.done = True
                self.termination_reason = "ffa_timeout"
        else:
            if not alive_after[0]:
                self.done = True
                if hits_by_target[0]:
                    self.termination_reason = "ego_shot_down"
                elif 0 in crashed:
                    self.termination_reason = "ego_altitude_loss"
                else:
                    self.termination_reason = "ego_dead"
            elif alive_count <= 1:
                self.done = True
                self.termination_reason = (
                    "ffa_win" if alive_after[0] else "ffa_draw"
                )
            elif timeout:
                self.done = True
                self.termination_reason = "ffa_timeout"

        targets_next = self._update_targets(pair_after, alive_after)
        self._update_orbit_counters(pair_after, targets_next, alive_after)
        potential_after, potential_components = self._agent_potential_components(
            pair_after,
            targets_next,
        )

        rewards = np.zeros(self.n_agents, dtype=float)
        reward_terms_all: list[dict[str, float]] = []
        for index in range(self.n_agents):
            terms = self._compute_agent_reward(
                was_alive=bool(was_alive[index]),
                alive_after=bool(alive_after[index]),
                alive_count=alive_count,
                timed_out=timeout,
                hits_by_shooter=hits_by_shooter[index],
                hits_taken=len(hits_by_target[index]),
                kill_bonus=kill_bonus_by_shooter[index],
                potential_before=float(self._previous_potential[index]),
                potential_after=float(potential_after[index]),
                orbit_steps=int(self.orbit_steps[index]),
                previous_action=(
                    previous_actions[index] if previous_actions is not None else None
                ),
                action=actions_this_step[index],
            )
            rewards[index] = sum(terms.values())
            reward_terms_all.append(terms)

        self._previous_potential = potential_after
        observations = np.stack(
            [
                self._agent_observation(index, pair_after, targets_next)
                for index in range(self.n_agents)
            ]
        ).astype(np.float32)
        truncated = bool(self.done and self.termination_reason == "ffa_timeout")
        terminated = bool(self.done and not truncated)
        info = self._info(pair_after, targets_next, shots)
        info["reward_terms"] = reward_terms_all[0]
        info["reward_terms_all"] = reward_terms_all
        info["agent_rewards"] = rewards.tolist()
        info["potential"] = float(potential_after[0])
        info["potential_components"] = potential_components[0]
        info["potential_components_all"] = potential_components
        info["gun_events_all"] = [
            {
                "shooter": shooter,
                "target": shot[0],
                "fired": bool(shot[1].fired),
                "hit": bool(shot[1].hit),
                "miss_distance_m": shot[1].miss_distance_m,
                "time_of_flight_s": shot[1].time_of_flight_s,
            }
            for shooter, shot in enumerate(shots)
            if shot is not None
        ]
        info["agent_observations"] = observations
        return observations, rewards, terminated, truncated, info

    def _update_orbit_counters(
        self,
        pair: dict[tuple[int, int], TacticalConcepts],
        targets: list[int],
        alive_mask: NDArray[np.bool_],
    ) -> None:
        for index in range(self.n_agents):
            if not alive_mask[index] or targets[index] < 0:
                self.orbit_steps[index] = 0
                continue
            target_index = targets[index]
            concepts = pair.get((index, target_index))
            if concepts is None or self.target_switched[index]:
                self.orbit_steps[index] = 0
                continue
            stalled = bool(
                concepts.range_km < 0.65
                and concepts.angle_off_deg < 45.0
                and abs(concepts.closure_mps) < 60.0
                and not concepts.gun_solution_ready
            )
            if stalled:
                self.orbit_steps[index] += 1
            elif concepts.gun_solution_ready or concepts.range_km > 0.85:
                self.orbit_steps[index] = 0
            else:
                self.orbit_steps[index] = max(0, self.orbit_steps[index] - 1)

    def rule_action_for(self, index: int) -> NDArray[np.float32]:
        """Return the normalized action of the rule pilot for one aircraft."""
        pair = self._pairwise_concepts()
        target_index = self.targets[index]
        if (
            target_index < 0
            or not self.alive_mask[target_index]
            or (index, target_index) not in pair
        ):
            opponents = [
                j
                for j in range(self.n_agents)
                if j != index and self.alive_mask[j] and (index, j) in pair
            ]
            if not opponents:
                return np.zeros(3, dtype=np.float32)
            target_index = min(
                opponents,
                key=lambda j: pair[(index, j)].range_km,
            )
        if target_index < 0:
            return np.zeros(3, dtype=np.float32)
        target = self._rule_flight_target(
            index,
            target_index,
            pair[(index, target_index)],
        )
        return self._flight_target_to_action(index, target)

    def rule_ego_action(self) -> NDArray[np.float32]:
        """Return the normalized action of the same rule opponent used by others."""
        return self.rule_action_for(0)

    def agent_observations(self) -> NDArray[np.float32]:
        """Return observations for every aircraft from its own perspective."""
        pair = self._pairwise_concepts()
        return np.stack(
            [
                self._agent_observation(index, pair, self.targets)
                for index in range(self.n_agents)
            ]
        ).astype(np.float32)

    def _rule_agent_decision(
        self,
        index: int,
        targets_before: list[int],
        pair_before: dict[tuple[int, int], TacticalConcepts],
    ) -> tuple[FlightTarget, NDArray[np.float32]]:
        target_index = targets_before[index]
        target: FlightTarget | None = None
        if (
            target_index >= 0
            and self.alive_mask[target_index]
            and (index, target_index) in pair_before
        ):
            target = self._rule_flight_target(
                index,
                target_index,
                pair_before[(index, target_index)],
            )
        if target is None:
            target = self._hold_flight_target(self.agents[index])
        action = self._flight_target_to_action(index, target)
        return target, action

    def _sync_health(self) -> None:
        for index, agent in enumerate(self.agents):
            agent.health = float(self.health[index])
            agent.alive = bool(self.health[index] > 0.0 and agent.alive)
        self.alive_mask = np.array(
            [bool(agent.alive and self.health[index] > 0.0) for index, agent in enumerate(self.agents)],
            dtype=bool,
        )

    def _pairwise_concepts(self) -> dict[tuple[int, int], TacticalConcepts]:
        if not self.alive_mask.any():
            return {}
        pair: dict[tuple[int, int], TacticalConcepts] = {}
        for i in range(self.n_agents):
            if not self.alive_mask[i]:
                continue
            for j in range(self.n_agents):
                if i == j or not self.alive_mask[j]:
                    continue
                pair[(i, j)] = extract_concepts(
                    self.agents[i],
                    self.agents[j],
                    self.tactical,
                    engagement_active=True,
                )
        return pair

    def _initial_targets(
        self,
        pair: dict[tuple[int, int], TacticalConcepts],
    ) -> list[int]:
        targets = [-1] * self.n_agents
        for i in range(self.n_agents):
            opponents = [
                j
                for j in range(self.n_agents)
                if j != i and self.alive_mask[j] and (i, j) in pair
            ]
            if opponents:
                # During the head-on merge, lock the most directly-ahead
                # opponent (typically the opposite aircraft on the ring).
                targets[i] = min(
                    opponents,
                    key=lambda j: (
                        pair[(i, j)].angle_off_deg,
                        pair[(i, j)].range_km,
                    ),
                )
        return targets

    @staticmethod
    def _pair_threat_level(
        pair: dict[tuple[int, int], TacticalConcepts],
        victim: int,
        attacker: int,
    ) -> float:
        """Return a bounded 0..1 estimate of attacker's immediate leverage."""
        incoming = pair.get((attacker, victim))
        if incoming is None:
            return 0.0
        if incoming.gun_solution_ready:
            return 1.0
        if incoming.within_gun_envelope:
            return 0.70
        if incoming.range_km <= 1.5 and incoming.angle_off_deg <= 30.0:
            return 0.40
        if incoming.range_km <= 0.50:
            return 0.20
        return 0.0

    def _target_score(
        self,
        index: int,
        opponent: int,
        pair: dict[tuple[int, int], TacticalConcepts],
    ) -> float:
        concepts = pair[(index, opponent)]
        mode = self.target_selection_mode
        if mode == "nearest":
            return -concepts.range_km
        if mode == "vulnerable":
            incoming = pair.get((opponent, index))
            aiming_at_me = (
                1.0
                if incoming is not None
                and incoming.range_km < 3.0
                and incoming.angle_off_deg < 40.0
                else 0.0
            )
            return (
                -0.20 * concepts.range_km
                + 0.70 * (concepts.target_aspect_deg / 180.0)
                - 0.50 * aiming_at_me
            )
        if mode == "third_party":
            distracted = (
                1.0
                if self.targets[opponent] not in {-1, index}
                else 0.0
            )
            return (
                -0.20 * concepts.range_km
                + 0.90 * distracted
                + 0.40 * (concepts.target_aspect_deg / 180.0)
            )
        # Low-energy opponent: target easier to out-turn and finish.
        energy_margin = (
            self.agents[index].energy_height_m()
            - self.agents[opponent].energy_height_m()
        )
        return (
            -0.20 * concepts.range_km
            + 0.50 * (concepts.target_aspect_deg / 180.0)
            + 0.60 * math.tanh(energy_margin / 1500.0)
        )

    def _update_targets(
        self,
        pair: dict[tuple[int, int], TacticalConcepts],
        alive_mask: np.ndarray | None = None,
    ) -> list[int]:
        mask = self.alive_mask if alive_mask is None else alive_mask
        targets = list(self.targets)
        self.target_switched[:] = False
        for i in range(self.n_agents):
            if not mask[i]:
                targets[i] = -1
                self.target_selection_reasons[i] = "dead"
                continue
            opponents = [j for j in range(self.n_agents) if j != i and mask[j]]
            if not opponents:
                targets[i] = -1
                self.target_selection_reasons[i] = "no_opponents"
                continue

            current = targets[i]
            current_valid = current in opponents
            self.target_lock_remaining[i] = max(
                0,
                int(self.target_lock_remaining[i]) - 1,
            )

            threat_levels = {
                j: self._pair_threat_level(pair, i, j) for j in opponents
            }
            immediate_threats = [
                j
                for j in opponents
                if threat_levels[j] >= self.threat_override_threshold
            ]

            if not current_valid:
                candidates = immediate_threats if immediate_threats else opponents
                if immediate_threats:
                    new_target = max(
                        candidates,
                        key=lambda j: (threat_levels[j], -pair[(i, j)].range_km),
                    )
                else:
                    new_target = max(
                        candidates,
                        key=lambda j: self._target_score(i, j, pair),
                    )
                targets[i] = new_target
                self.target_lock_remaining[i] = self.target_lock_steps
                self.target_age[i] = 0
                self.target_switched[i] = True
                self.target_selection_reasons[i] = "retarget_after_kill"
                continue

            current_threat = threat_levels[current]
            best_threat = (
                max(
                    immediate_threats,
                    key=lambda j: (threat_levels[j], -pair[(i, j)].range_km),
                )
                if immediate_threats
                else -1
            )
            if best_threat >= 0 and (
                current_threat < self.threat_override_threshold
                or threat_levels[best_threat] > current_threat + 0.15
            ):
                targets[i] = best_threat
                self.target_lock_remaining[i] = self.target_lock_steps
                self.target_age[i] = 0
                self.target_switched[i] = True
                self.target_selection_reasons[i] = "immediate_threat"
                continue

            self.target_age[i] += 1
            if self.target_lock_remaining[i] <= 0:
                current_range = pair[(i, current)].range_km
                if self.target_selection_mode == "nearest":
                    nearest = min(
                        opponents,
                        key=lambda j: pair[(i, j)].range_km,
                    )
                    should_switch = (
                        current_range > self.target_switch_far_km
                        or pair[(i, nearest)].range_km
                        < self.target_switch_range_ratio * current_range
                    )
                    best = nearest
                    switch_reason = "nearest_reacquire"
                else:
                    best = max(
                        opponents,
                        key=lambda j: self._target_score(i, j, pair),
                    )
                    should_switch = (
                        current_range > self.target_switch_far_km
                        or self._target_score(i, best, pair)
                        > self._target_score(i, current, pair) + 0.25
                    )
                    switch_reason = "best_geometry_reacquire"
                if should_switch:
                    targets[i] = best
                    self.target_age[i] = 0
                    self.target_switched[i] = True
                    self.target_selection_reasons[i] = switch_reason
                else:
                    self.target_selection_reasons[i] = "lock_extended"
                self.target_lock_remaining[i] = self.target_lock_steps
            else:
                self.target_selection_reasons[i] = "lock_hold"
        self.targets = targets
        return targets

    def _rule_flight_target(
        self,
        index: int,
        target_index: int,
        concepts: TacticalConcepts,
    ) -> FlightTarget:
        own = self.agents[index]
        target = self.agents[target_index]
        if self.opponent_profiles[index] == "reactive":
            incoming = extract_concepts(
                target,
                own,
                self.tactical,
                engagement_active=True,
            )
            if self.break_steps_remaining[index] > 0:
                self.break_steps_remaining[index] -= 1
                return FlightTarget(
                    heading_rad=float(self.break_heading[index]),
                    altitude_m=clamp(
                        own.altitude_m - 320.0,
                        self.tactical.min_safe_altitude_m + 300.0,
                        15000.0,
                    ),
                    speed_mps=clamp(max(own.speed_mps, 245.0), 230.0, 300.0),
                )

            under_attack = bool(
                incoming.gun_solution_ready
                or incoming.within_gun_envelope
                or (
                    incoming.range_km < 2.2
                    and incoming.angle_off_deg < 55.0
                )
            )
            if under_attack:
                side = 1.0 if self.rng.random() < 0.5 else -1.0
                # A defensive break is a sustained maneuver rather than a
                # random direction flip every couple of seconds. This lets
                # both rule and learned attackers complete lead pursuit.
                self.break_steps_remaining[index] = int(self.rng.integers(8, 15))
                self.break_heading[index] = wrap_angle(
                    own.yaw_rad
                    + side * math.radians(float(self.rng.uniform(75.0, 135.0)))
                )
                return FlightTarget(
                    heading_rad=float(self.break_heading[index]),
                    altitude_m=clamp(
                        own.altitude_m - 320.0,
                        self.tactical.min_safe_altitude_m + 300.0,
                        15000.0,
                    ),
                    speed_mps=clamp(max(own.speed_mps, 245.0), 230.0, 300.0),
                )

            if concepts.range_km <= 2.2:
                lead_heading, lead_altitude, _, lead_fpa = gun_lead_solution(
                    own.position_ned_m,
                    own.velocity_ned_mps,
                    target.position_ned_m,
                    target.velocity_ned_mps,
                    self.tactical.gun_muzzle_speed_mps,
                )
                return FlightTarget(
                    heading_rad=wrap_angle(
                        lead_heading + float(self.rng.normal(0.0, 0.035))
                    ),
                    altitude_m=clamp(
                        lead_altitude,
                        self.tactical.min_safe_altitude_m + 300.0,
                        15000.0,
                    ),
                    speed_mps=clamp(
                        max(target.speed_mps + 10.0, 225.0),
                        220.0,
                        290.0,
                    ),
                    flight_path_angle_rad=clamp(
                        lead_fpa + float(self.rng.normal(0.0, 0.035)),
                        -0.5,
                        0.5,
                    ),
                )

            return FlightTarget(
                heading_rad=wrap_angle(
                    bearing_to_points(own.position_ned_m, target.position_ned_m)
                    + float(self.rng.normal(0.0, 0.04))
                ),
                altitude_m=clamp(
                    target.altitude_m + float(self.rng.normal(0.0, 90.0)),
                    self.tactical.min_safe_altitude_m + 300.0,
                    15000.0,
                ),
                speed_mps=clamp(max(own.speed_mps, 235.0), 225.0, 300.0),
            )

        mission = MissionContext(
            task="ffa_dogfight",
            cruise_heading_rad=own.heading_rad,
            cruise_altitude_m=own.altitude_m,
            cruise_speed_mps=own.speed_mps,
            base_heading_rad=own.heading_rad,
        )
        proposal = self.rule_skill.propose(
            concepts,
            own,
            target,
            mission,
            self.tactical,
        )
        return proposal.target

    def _max_turn_rate(self, index: int) -> float:
        fdm = self.fdms[index]
        speed = max(self.agents[index].speed_mps, 80.0)
        load_limited_rate = (
            G0 * math.sqrt(max(fdm.max_load_factor**2 - 1.0, 0.0)) / speed
        )
        return min(fdm.max_heading_rate_rad_s, load_limited_rate)

    def _action_to_flight_target(
        self,
        index: int,
        action: np.ndarray,
    ) -> FlightTarget:
        own = self.agents[index]
        dt = self.tactical.decision_interval_s
        if self.control_mode == "rate":
            heading_delta = (
                float(action[0])
                * self.turn_rate_gain
                * self._max_turn_rate(index)
                * dt
            )
        else:
            heading_delta = float(action[0]) * DEFAULT_MAX_HEADING_DELTA_RAD
        return FlightTarget(
            heading_rad=wrap_angle(own.heading_rad + heading_delta),
            altitude_m=clamp(
                own.altitude_m,
                self.tactical.min_safe_altitude_m + 150.0,
                15000.0,
            ),
            speed_mps=clamp(
                own.speed_mps + float(action[2]) * DEFAULT_MAX_SPEED_DELTA_MPS,
                100.0,
                380.0,
            ),
            flight_path_angle_rad=clamp(
                own.pitch_rad + float(action[1]) * DEFAULT_MAX_FLIGHT_PATH_DELTA_RAD,
                -0.7,
                0.7,
            ),
        )

    def _hold_flight_target(self, own: AircraftState) -> FlightTarget:
        return FlightTarget(
            heading_rad=own.heading_rad,
            altitude_m=own.altitude_m,
            speed_mps=own.speed_mps,
            flight_path_angle_rad=clamp(own.pitch_rad, -0.7, 0.7),
        )

    def _flight_target_to_action(
        self,
        index: int,
        target: FlightTarget,
    ) -> NDArray[np.float32]:
        own = self.agents[index]
        if target.flight_path_angle_rad is not None:
            desired_fpa = target.flight_path_angle_rad
        else:
            altitude_error = target.altitude_m - own.altitude_m
            desired_climb = clamp(0.15 * altitude_error, -80.0, 80.0)
            desired_fpa = math.asin(
                clamp(desired_climb / max(own.speed_mps, 80.0), -0.45, 0.45)
            )
        if self.control_mode == "rate":
            desired_rate = wrap_angle(
                target.heading_rad - own.heading_rad
            ) / max(self.tactical.decision_interval_s, 1e-6)
            rate_scale = max(
                self.turn_rate_gain * self._max_turn_rate(index),
                1e-6,
            )
            heading_action = desired_rate / rate_scale
        else:
            heading_action = (
                wrap_angle(target.heading_rad - own.heading_rad)
                / DEFAULT_MAX_HEADING_DELTA_RAD
            )
        action = np.array(
            [
                heading_action,
                (desired_fpa - own.pitch_rad) / DEFAULT_MAX_FLIGHT_PATH_DELTA_RAD,
                (target.speed_mps - own.speed_mps) / DEFAULT_MAX_SPEED_DELTA_MPS,
            ],
            dtype=np.float32,
        )
        return np.clip(action, -1.0, 1.0)

    def _resolve_gunfire(
        self,
        pair: dict[tuple[int, int], TacticalConcepts],
        targets: list[int],
        was_alive: np.ndarray,
    ) -> list[tuple[int, object] | None]:
        shots: list[tuple[int, object] | None] = [None] * self.n_agents
        for index in range(self.n_agents):
            if not was_alive[index] or not self.alive_mask[index]:
                continue
            target_index = targets[index]
            if target_index < 0:
                continue
            concepts = pair.get((index, target_index))
            if concepts is None or not concepts.gun_solution_ready:
                continue
            if self.agents[index].ammo_fraction <= 0.0:
                continue
            outcome = fire_burst(
                self.agents[index],
                self.agents[target_index],
                self.agents[index].ammo_fraction,
                self.tactical,
                self.rng,
            )
            if outcome.fired:
                shots[index] = (target_index, outcome)
        return shots

    def _agent_potential_components(
        self,
        pair: dict[tuple[int, int], TacticalConcepts],
        targets: list[int] | None = None,
    ) -> tuple[NDArray[np.float64], list[dict[str, float]]]:
        """Compute the interpretable tactical potential for every aircraft."""
        cfg = self.reward_config
        selected_targets = self.targets if targets is None else targets
        potentials = np.zeros(self.n_agents, dtype=float)
        components: list[dict[str, float]] = []

        for index in range(self.n_agents):
            parts = {
                "offense": 0.0,
                "threat": 0.0,
                "energy": 0.0,
                "altitude": 0.0,
                "total": 0.0,
            }
            if not self.alive_mask[index]:
                components.append(parts)
                continue

            target_index = selected_targets[index]
            if target_index >= 0 and (index, target_index) in pair:
                concepts = pair[(index, target_index)]
                gun_preferred_range_km = max(cfg.offense_range_scale_km, 1e-6)
                if concepts.range_km <= gun_preferred_range_km:
                    range_score = 1.0 - concepts.range_km / gun_preferred_range_km
                else:
                    range_score = 0.25 * (
                        1.0 - clamp((concepts.range_km - gun_preferred_range_km) / 7.0, 0.0, 1.0)
                    )
                nose_score = 1.0 - clamp(concepts.angle_off_deg / 180.0, 0.0, 1.0)
                lead_tolerance_deg = max(
                    math.degrees(
                        math.atan2(
                            self.tactical.gun_hit_radius_m,
                            max(concepts.range_km * 1000.0, 1e-6),
                        )
                        + math.radians(
                            self.tactical.gun_fire_extra_tolerance_deg
                        )
                    ),
                    1.5,
                )
                lead_ratio = concepts.gun_lead_error_deg / lead_tolerance_deg
                lead_score = (
                    math.exp(-2.0 * max(lead_ratio - 1.0, 0.0) ** 2)
                    if concepts.range_km <= 3.0
                    else 0.0
                )
                tail_score = clamp(concepts.target_aspect_deg / 180.0, 0.0, 1.0)
                offense = (
                    cfg.offense_range_weight * range_score
                    + cfg.offense_nose_weight * nose_score
                    + cfg.offense_lead_weight * lead_score
                    + cfg.offense_tail_weight * tail_score
                )
                if concepts.within_gun_envelope:
                    offense += cfg.within_gun_bonus
                if concepts.gun_solution_ready:
                    offense += cfg.gun_solution_bonus
                elif concepts.range_km < cfg.close_range_km:
                    offense += cfg.close_overshoot_penalty * (
                        1.0 - concepts.range_km / cfg.close_range_km
                    )
                    if concepts.closure_mps < cfg.orbit_speed_threshold_mps:
                        offense += cfg.orbit_penalty
                parts["offense"] = offense

            threat_risk = 0.0
            for opponent in range(self.n_agents):
                if opponent == index or not self.alive_mask[opponent]:
                    continue
                level = self._pair_threat_level(pair, index, opponent)
                if level >= 0.99:
                    threat_risk += cfg.threat_solution_penalty
                elif level >= 0.69:
                    threat_risk += cfg.threat_envelope_penalty
                elif level >= 0.39:
                    threat_risk += cfg.threat_nose_penalty
                elif level > 0.0:
                    threat_risk += cfg.threat_close_penalty
            parts["threat"] = -min(threat_risk, cfg.threat_cap)

            opponents_energy = [
                self.agents[other].energy_height_m()
                for other in range(self.n_agents)
                if other != index and self.alive_mask[other]
            ]
            if opponents_energy:
                energy_margin = self.agents[index].energy_height_m() - float(
                    np.mean(opponents_energy)
                )
                parts["energy"] = cfg.energy_weight * math.tanh(
                    energy_margin / max(cfg.energy_scale_m, 1e-6)
                )

            floor_altitude = self.tactical.min_safe_altitude_m + 300.0
            altitude_margin = self.agents[index].altitude_m - floor_altitude
            if altitude_margin < 600.0:
                parts["altitude"] = -cfg.altitude_floor_weight * (
                    1.0 - clamp(altitude_margin / 600.0, 0.0, 1.0)
                )

            parts["total"] = (
                parts["offense"]
                + parts["threat"]
                + parts["energy"]
                + parts["altitude"]
            )
            potentials[index] = parts["total"]
            components.append(parts)
        return potentials, components

    def _compute_agent_reward(
        self,
        *,
        was_alive: bool,
        alive_after: bool,
        alive_count: int,
        timed_out: bool,
        hits_by_shooter: int,
        hits_taken: int,
        kill_bonus: float,
        potential_before: float,
        potential_after: float,
        orbit_steps: int,
        previous_action: np.ndarray | None,
        action: np.ndarray,
    ) -> dict[str, float]:
        cfg = self.reward_config
        terms = {
            "time_pressure": 0.0,
            "potential_shaping": 0.0,
            "action_smoothness": 0.0,
            "hit": 0.0,
            "damage_taken": 0.0,
            "kill": 0.0,
            "death": 0.0,
            "last_alive": 0.0,
            "timeout": 0.0,
            "orbit_stall": 0.0,
        }
        if not was_alive:
            return terms

        terms["potential_shaping"] = cfg.potential_coef * (
            cfg.potential_gamma * potential_after - potential_before
        )
        if alive_after:
            terms["time_pressure"] = cfg.time_step_penalty
        if hits_by_shooter > 0:
            terms["hit"] = hits_by_shooter * cfg.hit_bonus
        if hits_taken > 0:
            terms["damage_taken"] = hits_taken * cfg.damage_taken_penalty
        if kill_bonus > 0.0:
            terms["kill"] = kill_bonus
        if not alive_after:
            terms["death"] = cfg.death_penalty
        if previous_action is not None:
            terms["action_smoothness"] = -cfg.action_smoothness_coef * float(
                np.mean((action - previous_action) ** 2)
            )
        if alive_after and alive_count == 1:
            terms["last_alive"] = cfg.last_alive_bonus
        if timed_out and alive_after:
            terms["timeout"] = cfg.timeout_survival_bonus
        if alive_after and orbit_steps > cfg.orbit_grace_steps:
            progression = (
                orbit_steps - cfg.orbit_grace_steps
            ) / max(cfg.orbit_ramp_steps, 1)
            terms["orbit_stall"] = cfg.orbit_stall_penalty * clamp(
                progression,
                0.0,
                1.0,
            )
        return terms

    def _agent_observation(
        self,
        agent_index: int,
        pair: dict[tuple[int, int], TacticalConcepts],
        targets: list[int],
    ) -> NDArray[np.float32]:
        if not self.alive_mask[agent_index] or targets[agent_index] < 0:
            return np.zeros(len(FFA_OBSERVATION_NAMES), dtype=np.float32)
        target_index = targets[agent_index]
        concepts = pair.get((agent_index, target_index))
        if concepts is None:
            return np.zeros(len(FFA_OBSERVATION_NAMES), dtype=np.float32)

        own = self.agents[agent_index]
        target = self.agents[target_index]
        base = build_agent_observation(
            own,
            target,
            concepts,
            self.last_actions[agent_index],
        )
        opponents = [
            index
            for index in range(self.n_agents)
            if index != agent_index
            and self.alive_mask[index]
            and (agent_index, index) in pair
        ]
        threat_levels = {
            index: self._pair_threat_level(pair, agent_index, index)
            for index in opponents
        }
        immediate_threat_count = sum(
            level >= 0.70 for level in threat_levels.values()
        )
        max_threat = max(threat_levels.values(), default=0.0)

        other_opponents = [
            index for index in opponents if index != target_index
        ]
        other_opponents.sort(
            key=lambda index: (
                -threat_levels[index],
                pair[(agent_index, index)].range_km,
            )
        )

        opponent_energies = [
            self.agents[index].energy_height_m() for index in opponents
        ]
        if opponent_energies:
            energy_margin = own.energy_height_m() - float(np.mean(opponent_energies))
            global_energy_margin = math.tanh(
                energy_margin
                / max(self.reward_config.energy_scale_m, 1e-6)
            )
        else:
            global_energy_margin = 0.0

        values: list[float] = [
            *base.tolist(),
            *self._lead_error_features(own, target),
            *self._los_rate_features(own, target),
            float(clamp(self.health[agent_index], 0.0, 1.0)),
            float(clamp(self.health[target_index], 0.0, 1.0)),
            float(self.alive_mask.sum() / self.n_agents),
            float(clamp(1.0 - self.time_s / max(self.max_time_s, 1e-6), 0.0, 1.0)),
            float(immediate_threat_count / max(self.n_agents - 1, 1)),
            float(clamp(max_threat, 0.0, 1.0)),
            float(clamp(self.target_age[agent_index] / 36.0, 0.0, 1.0)),
            float(self.target_switched[agent_index]),
            float(clamp(self.orbit_steps[agent_index] / 20.0, 0.0, 1.0)),
            float(clamp(global_energy_margin, -1.0, 1.0)),
        ]
        for slot in range(FFA_OTHER_SLOTS):
            if slot >= len(other_opponents):
                values.extend([0.0] * 6)
                continue
            other_index = other_opponents[slot]
            other = self.agents[other_index]
            other_concepts = pair[(agent_index, other_index)]
            bearing_error = wrap_angle(
                bearing_to_points(own.position_ned_m, other.position_ned_m)
                - own.yaw_rad
            )
            values.extend(
                [
                    1.0,
                    float(threat_levels[other_index]),
                    float(clamp(other_concepts.range_km / 10.0, 0.0, 1.0)),
                    float(clamp(bearing_error / math.pi, -1.0, 1.0)),
                    float(clamp(other_concepts.angle_off_deg / 180.0, 0.0, 1.0)),
                    float(
                        clamp(
                            (other.altitude_m - own.altitude_m) / 2000.0,
                            -1.0,
                            1.0,
                        )
                    ),
                ]
            )
        values.extend(self._steering_cue_features(agent_index, own, target))
        return np.asarray(values, dtype=np.float32)

    def _lead_error_features(
        self,
        own: AircraftState,
        target: AircraftState,
    ) -> list[float]:
        """Return signed gun-lead errors so the piper direction is observable."""
        lead_heading, _, time_of_flight, lead_fpa = gun_lead_solution(
            own.position_ned_m,
            own.velocity_ned_mps,
            target.position_ned_m,
            target.velocity_ned_mps,
            self.tactical.gun_muzzle_speed_mps,
        )
        heading_error = wrap_angle(lead_heading - own.yaw_rad)
        flight_path_error = lead_fpa - own.pitch_rad
        return [
            float(clamp(heading_error / math.radians(30.0), -1.0, 1.0)),
            float(clamp(flight_path_error / math.radians(20.0), -1.0, 1.0)),
            float(
                clamp(
                    time_of_flight
                    / max(self.tactical.gun_max_time_of_flight_s, 1e-6),
                    0.0,
                    1.0,
                )
            ),
        ]

    def _los_rate_features(
        self,
        own: AircraftState,
        target: AircraftState,
    ) -> list[float]:
        """Return signed line-of-sight angular rates for BFM lead feed-forward."""
        yaw_rate, fpa_rate = self._los_angular_rates(own, target)
        reference_rate = 0.60
        return [
            float(clamp(yaw_rate / reference_rate, -1.0, 1.0)),
            float(clamp(fpa_rate / reference_rate, -1.0, 1.0)),
        ]

    @staticmethod
    def _los_angular_rates(
        own: AircraftState,
        target: AircraftState,
    ) -> tuple[float, float]:
        relative = target.position_ned_m - own.position_ned_m
        relative_velocity = target.velocity_ned_mps - own.velocity_ned_mps
        north, east, down = (float(value) for value in relative)
        vel_north, vel_east, vel_down = (
            float(value) for value in relative_velocity
        )
        horizontal = math.hypot(north, east)
        horizontal_sq = max(horizontal * horizontal, 1e-6)
        yaw_rate = (
            north * vel_east - east * vel_north
        ) / horizontal_sq

        up = -down
        horizontal_rate = (
            north * vel_north + east * vel_east
        ) / max(horizontal, 1e-6)
        fpa_rate = (
            horizontal * (-vel_down) - up * horizontal_rate
        ) / max(horizontal_sq + up * up, 1e-6)
        return yaw_rate, fpa_rate

    def _steering_cue_features(
        self,
        agent_index: int,
        own: AircraftState,
        target: AircraftState,
    ) -> list[float]:
        """Return signed flight-director cues in the active control units."""
        lead_heading, _, _, lead_fpa = gun_lead_solution(
            own.position_ned_m,
            own.velocity_ned_mps,
            target.position_ned_m,
            target.velocity_ned_mps,
            self.tactical.gun_muzzle_speed_mps,
        )
        heading_error = wrap_angle(lead_heading - own.yaw_rad)
        fpa_error = lead_fpa - own.pitch_rad
        yaw_rate, fpa_rate = self._los_angular_rates(own, target)
        dt = self.tactical.decision_interval_s
        desired_heading = heading_error + clamp(yaw_rate * dt, -0.25, 0.25)
        if self.control_mode == "rate":
            heading_scale = max(
                self.turn_rate_gain * self._max_turn_rate(agent_index) * dt,
                1e-6,
            )
        else:
            heading_scale = DEFAULT_MAX_HEADING_DELTA_RAD
        heading_cue = clamp(desired_heading / heading_scale, -1.0, 1.0)
        fpa_cue = clamp(
            (
                fpa_error
                + clamp(fpa_rate * dt, -0.15, 0.15)
            )
            / DEFAULT_MAX_FLIGHT_PATH_DELTA_RAD,
            -1.0,
            1.0,
        )
        return [
            float(heading_cue),
            float(fpa_cue),
        ]

    def _info(
        self,
        pair: dict[tuple[int, int], TacticalConcepts],
        targets: list[int],
        shots: list[tuple[int, object] | None] | None,
    ) -> dict:
        target_index = targets[0] if self.alive_mask[0] else -1
        concepts = (
            pair.get((0, target_index)).to_dict()
            if target_index >= 0 and pair.get((0, target_index)) is not None
            else {}
        )
        gun_event = None
        if shots is not None and shots[0] is not None:
            target_index_shot, outcome = shots[0]
            gun_event = {
                "target_index": target_index_shot,
                "fired": bool(outcome.fired),
                "hit": bool(outcome.hit),
                "miss_distance_m": outcome.miss_distance_m,
                "time_of_flight_s": outcome.time_of_flight_s,
            }
        return {
            "time_s": self.time_s,
            "step": self.step_count,
            "observation_names": FFA_OBSERVATION_NAMES,
            "concepts": concepts,
            "target_index": target_index,
            "target_selection_reason": self.target_selection_reasons[0],
            "target_selection_reasons": list(self.target_selection_reasons),
            "target_age": self.target_age.copy(),
            "alive_mask": self.alive_mask.copy(),
            "alive_count": int(self.alive_mask.sum()),
            "health": self.health.copy(),
            "kills": self.kills.copy(),
            "damage_dealt": self.damage_dealt.copy(),
            "gun_event": gun_event,
            "termination_reason": self.termination_reason,
            "pre_merge_time_s": self.pre_merge_time_s,
        }

