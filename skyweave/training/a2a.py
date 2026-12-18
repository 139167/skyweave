"""Evaluation helpers for the frozen BVR→WVR hierarchical specialists."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

from ..core.a2a import A2AEnv
from ..core.sensors import SensorConfig
from .policy import ActorCritic, load_policy_checkpoint


@dataclass
class HierarchicalA2APolicy:
    """BVR and WVR specialists selected by the environment phase router."""

    bvr_policy: ActorCritic | None
    wvr_policy: ActorCritic
    bvr_mode: str = "ppo"

    def __post_init__(self) -> None:
        if self.bvr_mode not in {"ppo", "rule"}:
            raise ValueError("bvr_mode must be 'ppo' or 'rule'.")
        if self.bvr_mode == "ppo" and self.bvr_policy is None:
            raise ValueError("bvr_policy is required when bvr_mode='ppo'.")
        for policy in (self.bvr_policy, self.wvr_policy):
            if policy is not None:
                policy.eval()

    def act(
        self,
        env: A2AEnv,
        observation: np.ndarray | None = None,
        *,
        deterministic: bool = True,
    ) -> np.ndarray:
        del observation
        if env.phase == "bvr":
            if self.bvr_mode == "rule":
                return env.bvr.rule_action(0)
            return self._model_action(
                self.bvr_policy,
                env.active_expert_observation(),
                deterministic=deterministic,
            )
        return self._model_action(
            self.wvr_policy,
            env.active_expert_observation(),
            deterministic=deterministic,
        )

    @staticmethod
    def _model_action(
        policy: ActorCritic | None,
        observation: np.ndarray,
        *,
        deterministic: bool,
    ) -> np.ndarray:
        if policy is None:
            raise RuntimeError("Missing expert policy.")
        device = next(policy.parameters()).device
        with torch.no_grad():
            action = policy.act(
                torch.as_tensor(
                    observation,
                    dtype=torch.float32,
                    device=device,
                ),
                deterministic=deterministic,
            )[0]
        return action.cpu().numpy()


def load_hierarchical_policy(
    *,
    bvr_checkpoint: str | Path = "artifacts/ppo_bvr_continuation.pt",
    wvr_checkpoint: str | Path = "artifacts/ppo_wvr_smooth_best.pt",
    bvr_mode: str = "ppo",
) -> tuple[HierarchicalA2APolicy, dict[str, Any]]:
    wvr_policy, wvr_metadata = load_policy_checkpoint(wvr_checkpoint)
    bvr_policy: ActorCritic | None = None
    bvr_metadata: dict[str, Any] | None = None
    if bvr_mode == "ppo":
        bvr_policy, bvr_metadata = load_policy_checkpoint(bvr_checkpoint)
    elif bvr_mode != "rule":
        raise ValueError("bvr_mode must be 'ppo' or 'rule'.")
    policy = HierarchicalA2APolicy(
        bvr_policy=bvr_policy,
        wvr_policy=wvr_policy,
        bvr_mode=bvr_mode,
    )
    return policy, {
        "bvr_checkpoint": (
            str(bvr_checkpoint) if bvr_policy is not None else None
        ),
        "bvr_metadata": bvr_metadata,
        "wvr_checkpoint": str(wvr_checkpoint),
        "wvr_metadata": wvr_metadata,
        "bvr_mode": bvr_mode,
    }


def _new_tally() -> dict[str, Any]:
    return {
        "return": 0.0,
        "steps": 0,
        "bvr_steps": 0,
        "wvr_steps": 0,
        "launches": 0,
        "missile_hits": 0,
        "decoys": 0,
        "gun_events": 0,
        "gun_fires": 0,
        "handoff": False,
        "handoff_time_s": None,
        "handoff_range_km": None,
        "handoff_closure_mps": None,
        "handoff_energy_advantage_m": None,
        "handoff_require_merge": None,
    }


def _run_episode(
    env: A2AEnv,
    policy: HierarchicalA2APolicy,
    *,
    seed: int,
) -> dict[str, Any]:
    _observation, info = env.reset(seed=seed)
    tally = _new_tally()
    while not env.done:
        action = policy.act(env, deterministic=True)
        _observation, reward, terminated, truncated, info = env.step(action)
        tally["return"] += float(reward)
        tally["steps"] += 1
        if info.get("reward_source_phase") == "bvr":
            tally["bvr_steps"] += 1
            for event in info.get("missile_events", []):
                event_type = event.get("type")
                if event_type == "launch" and event.get("accepted"):
                    tally["launches"] += 1
                elif event_type == "hit":
                    tally["missile_hits"] += 1
                elif event_type == "decoyed":
                    tally["decoys"] += 1
        else:
            tally["wvr_steps"] += 1
            gun_event = info.get("gun_event")
            if gun_event:
                tally["gun_events"] += 1
                tally["gun_fires"] += int(bool(gun_event.get("blue_fired")))
        history = info.get("phase_history", [])
        if history and not tally["handoff"]:
            handoff = history[0]
            tally["handoff"] = True
            tally["handoff_time_s"] = float(
                handoff.get("full_game_time_s", 0.0)
            )
            tally["handoff_range_km"] = float(
                handoff.get("range_km", 0.0)
            )
            tally["handoff_closure_mps"] = float(
                handoff.get("closure_mps", 0.0)
            )
            tally["handoff_energy_advantage_m"] = float(
                handoff.get("energy_advantage_m", 0.0)
            )
            tally["handoff_require_merge"] = bool(
                handoff.get("require_merge", False)
            )
        if terminated or truncated:
            break

    result = str(info.get("final_result"))
    resolution_phase = str(info.get("resolution_phase"))
    total_time = float(info.get("time_s", 0.0))
    handoff_time = float(tally["handoff_time_s"] or 0.0)
    outcome = {
        **tally,
        "final_result": result,
        "resolution_phase": resolution_phase,
        "resolution_reason": str(info.get("resolution_reason")),
        "total_time_s": total_time,
        "wvr_duration_s": (
            max(0.0, total_time - handoff_time)
            if tally["handoff"]
            else 0.0
        ),
        "win": float(result == "blue_win"),
        "loss": float(result == "blue_loss"),
        "mutual": float(result == "mutual"),
        "timeout": float(result == "timeout"),
        "resolved_bvr": float(resolution_phase == "bvr"),
        "resolved_wvr": float(resolution_phase == "wvr"),
        "bvr_direct_win": float(
            resolution_phase == "bvr" and result == "blue_win"
        ),
        "bvr_direct_loss": float(
            resolution_phase == "bvr" and result == "blue_loss"
        ),
        "wvr_conversion_win": float(
            tally["handoff"]
            and resolution_phase == "wvr"
            and result == "blue_win"
        ),
        "wvr_conversion_loss": float(
            tally["handoff"]
            and resolution_phase == "wvr"
            and result == "blue_loss"
        ),
    }
    return outcome


def _aggregate(outcomes: list[dict[str, Any]]) -> dict[str, Any]:
    episodes = len(outcomes)
    if episodes == 0:
        raise ValueError("A2A evaluation needs at least one episode.")

    def mean(name: str) -> float:
        return float(np.mean([float(item[name]) for item in outcomes]))

    handoffs = [item for item in outcomes if item["handoff"]]
    handoff_count = len(handoffs)
    launches = sum(int(item["launches"]) for item in outcomes)
    hits = sum(int(item["missile_hits"]) for item in outcomes)

    def handoff_mean(name: str) -> float | None:
        if not handoffs:
            return None
        return float(
            np.mean(
                [
                    float(item[name])
                    for item in handoffs
                    if item[name] is not None
                ]
            )
        )

    return {
        "episodes": episodes,
        "full_win_rate": mean("win"),
        "full_loss_rate": mean("loss"),
        "mutual_rate": mean("mutual"),
        "timeout_rate": mean("timeout"),
        "bvr_resolved_rate": mean("resolved_bvr"),
        "wvr_resolved_rate": mean("resolved_wvr"),
        "handoff_rate": float(handoff_count / episodes),
        "bvr_direct_win_rate": mean("bvr_direct_win"),
        "bvr_direct_loss_rate": mean("bvr_direct_loss"),
        "overall_wvr_conversion_win_rate": mean("wvr_conversion_win"),
        "wvr_handoff_win_rate": (
            float(
                sum(item["wvr_conversion_win"] for item in handoffs)
                / handoff_count
            )
            if handoff_count
            else None
        ),
        "wvr_handoff_loss_rate": (
            float(
                sum(item["wvr_conversion_loss"] for item in handoffs)
                / handoff_count
            )
            if handoff_count
            else None
        ),
        "wvr_handoff_other_rate": (
            float(
                sum(
                    item["mutual"] + item["timeout"]
                    for item in handoffs
                )
                / handoff_count
            )
            if handoff_count
            else None
        ),
        "wvr_handoff_timeout_rate": (
            float(
                sum(item["timeout"] for item in handoffs) / handoff_count
            )
            if handoff_count
            else None
        ),
        "wvr_handoff_mutual_rate": (
            float(
                sum(item["mutual"] for item in handoffs) / handoff_count
            )
            if handoff_count
            else None
        ),
        "mean_return": mean("return"),
        "mean_total_time_s": mean("total_time_s"),
        "mean_handoff_time_s": handoff_mean("handoff_time_s"),
        "mean_wvr_duration_after_handoff_s": handoff_mean(
            "wvr_duration_s"
        ),
        "mean_handoff_range_km": handoff_mean("handoff_range_km"),
        "mean_handoff_closure_mps": handoff_mean(
            "handoff_closure_mps"
        ),
        "mean_handoff_energy_advantage_m": handoff_mean(
            "handoff_energy_advantage_m"
        ),
        "handoff_require_merge_fraction": handoff_mean(
            "handoff_require_merge"
        ),
        "mean_launches": launches / episodes,
        "missile_hits": hits,
        "missile_hit_rate": float(hits / launches) if launches else 0.0,
        "mean_decoys": mean("decoys"),
        "mean_gun_fires": mean("gun_fires"),
        "mean_steps": mean("steps"),
        "mean_bvr_steps": mean("bvr_steps"),
        "mean_wvr_steps": mean("wvr_steps"),
    }


def evaluate_a2a_hierarchical(
    policy: HierarchicalA2APolicy,
    *,
    episodes: int = 100,
    seed: int = 20_000,
    randomize: bool = True,
    max_bvr_time_s: float = 360.0,
    max_wvr_time_s: float = 150.0,
    wvr_require_merge_closure_mps: float = 150.0,
    bvr_observation_mode: str = "privileged",
    wvr_observation_mode: str | None = None,
    sensor_config: SensorConfig | None = None,
) -> dict[str, Any]:
    env = A2AEnv(
        seed=seed,
        randomize=randomize,
        max_bvr_time_s=max_bvr_time_s,
        max_wvr_time_s=max_wvr_time_s,
        wvr_require_merge_closure_mps=wvr_require_merge_closure_mps,
        bvr_observation_mode=bvr_observation_mode,
        wvr_observation_mode=wvr_observation_mode,
        sensor_config=sensor_config,
    )
    outcomes = [
        _run_episode(env, policy, seed=seed + episode)
        for episode in range(episodes)
    ]
    return _aggregate(outcomes)

