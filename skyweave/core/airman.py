"""One simulated pilot per seat. Only own instruments, order receipts and local features."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from . import bvr_duel as far
from . import wvr_tactics as near
from .decision import FlightTarget
from .orders import FlightOrder, FlightOrders
from .pilot import Pilot
from .state import AircraftState

FEATURES = {"bvr": far.DUEL_OBSERVATION_NAMES, "wvr": near.WVR_TACTICS_OBSERVATION_NAMES}
OPTIONS = {"bvr": far.OPTION_NAMES, "wvr": near.WVR_OPTION_NAMES}


@dataclass(frozen=True)
class Command:
    """An external command. 'hold' cancels the previous task at receipt time."""

    version: int
    issued_s: float
    received_s: float
    mode: str
    heading_deg: float | None = None
    altitude_m: float | None = None
    speed_mps: float | None = None

    def delivery(self) -> FlightOrder:
        values = (self.heading_deg, self.altitude_m, self.speed_mps)
        if self.mode not in ("auto", "vector", "hold"):
            raise ValueError("Expected auto, vector or hold")
        target = None
        if self.mode == "vector":
            if any(type(v) not in (float, int) or not math.isfinite(v) for v in values):
                raise ValueError("Vector requires a finite heading, altitude and speed")
            if not (0 <= self.heading_deg <= 360 and 800 <= self.altitude_m <= 15000
                    and 100 <= self.speed_mps <= 380):
                raise ValueError("Expected 0–360 degrees, 800–15000 m, 100–380 m/s")
            target = FlightTarget(math.radians(self.heading_deg), self.altitude_m, self.speed_mps)
        elif any(v is not None for v in values):
            raise ValueError("Only vector commands take a setpoint")
        return FlightOrder(self.version, self.issued_s, self.received_s, target)


@dataclass(frozen=True)
class Request:
    mode: str
    version: int
    option: int | None
    target: FlightTarget | None
    receipts: list[dict]
    action: np.ndarray | None = None


class Airman:
    """The command stream belongs to the sortie, not to either specialist."""

    def __init__(self, bvr: Pilot, wvr: Pilot, name: str):
        self.experts = {"bvr": bvr, "wvr": wvr}
        self.name = name
        self.features = dict(FEATURES)
        for phase, pilot in self.experts.items():
            if hasattr(pilot, "observation_names"):
                self.features[phase] = tuple(pilot.observation_names)
        self.orders = FlightOrders()
        self.modes = {0: "auto"}

    def reset(self) -> None:
        self.orders.reset()
        self.modes = {0: "auto"}
        for pilot in self.experts.values():
            pilot.reset()

    def submit(self, command: Command) -> None:
        order = command.delivery()
        if self.modes.get(order.version, command.mode) != command.mode:
            raise ValueError("Conflicting mode for the same version")
        self.orders.submit(order)
        self.modes[order.version] = command.mode

    def decide(self, phase: str, observation: np.ndarray, own: AircraftState, time_s: float) -> Request:
        if observation.shape != (len(self.features[phase]),) or not np.isfinite(observation).all():
            raise ValueError(f"Invalid {phase} observation")
        decision = self.orders.advance(time_s, own)
        mode = self.modes[decision.version]
        receipts = []
        for receipt in decision.receipts:
            msg = receipt.order
            kind = self.modes[msg.version]
            # Both hold and auto release the prior vector in FlightOrders.
            outcome = "resumed" if kind == "auto" and receipt.outcome == "cancelled" else receipt.outcome
            receipts.append(dict(version=msg.version, mode=kind, outcome=outcome,
                                 issued_s=msg.issued_s, received_s=msg.received_s))
        if mode != "auto":
            return Request(mode, decision.version, None, decision.target, receipts)
        request = self.experts[phase].decide(observation.copy(), time_s=time_s)
        if getattr(self.experts[phase], "continuous", False):
            action = np.asarray(request, dtype=np.float32)
            if action.shape != (3,) or not np.isfinite(action).all():
                raise ValueError("Expected a finite 3D continuous WVR action")
            return Request(
                mode, decision.version, None, None, receipts,
                action=np.clip(action, -1.0, 1.0),
            )
        if not 0 <= request < len(OPTIONS[phase]):
            raise ValueError(f"Invalid {phase} request")
        return Request(mode, decision.version, request, None, receipts)


class _Rules:
    """Small observation-only fallback for a checkout without local weights."""

    def __init__(self, phase: str):
        self.phase = phase

    def reset(self):
        pass

    def decide(self, observation, *, time_s):
        x = dict(zip(FEATURES[self.phase], observation, strict=True))
        if self.phase == "bvr":
            if x["duel_own_supported"]:
                return far.OPTION_CRANK_LEFT
            return far.OPTION_LAUNCH_INTERCEPT if x["duel_launch_ready"] else far.OPTION_PRESS_DRY
        if not x["visual_contact"]:
            return near.OPTION_SEARCH
        return near.OPTION_LEAD if x["engagement_active"] else near.OPTION_PURE


class _BvrPolicy:
    def __init__(self, model):
        self.model = model.eval()
        if hasattr(model, "observation_names"):
            self.observation_names = tuple(model.observation_names)
        self.observation_schema = getattr(model, "observation_schema", "bvr_world_v2")

    def reset(self):
        pass

    def decide(self, observation, *, time_s):
        import torch

        with torch.inference_mode():
            return int(self.model.act(torch.from_numpy(observation)[None], deterministic=True)[0].item())


def make_airman(kind: str = "auto", directory: Path = Path("artifacts")) -> Airman:
    """Choose an entire pair of checkpoints. Never mix trained and fallback experts."""
    # Continuous pilots in a multi-hundred-second closed loop amplify tiny
    # threaded floating-point reduction differences into different match
    # outcomes. Use deterministic single-thread inference for reproducible
    # deployment and evaluations.
    import torch

    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    pairs = (
        ("ppo_bvr_local_v3.pt", "ppo_wvr_league_v3_king.pt", "ppo_local_v3"),
        ("ppo_bvr_local_v2.pt", "ppo_wvr_league_v3_king.pt", "ppo_local_v2"),
        ("ppo_bvr_local_v1.pt", "ppo_wvr_league_v3_king.pt", "ppo_local"),
        ("ppo_bvr_league_v3_king.pt", "ppo_wvr_league_v3_king.pt", "ppo_v3"),
        ("ppo_bvr_duel_v2.pt", "ppo_wvr_tactics_v2.pt", "ppo_v2"),
    )
    selected = next(
        (
            (directory / bvr, directory / wvr, name)
            for bvr, wvr, name in pairs
            if (directory / bvr).is_file() and (directory / wvr).is_file()
        ),
        None,
    )
    if kind == "auto":
        kind = "ppo" if selected is not None else "rules"
    if kind == "rules":
        return Airman(_Rules("bvr"), _Rules("wvr"), "rules")
    if kind == "wvr":
        from ..training.policy import load_policy_checkpoint
        from ..training.wvr_bfm import WvrBfmPilot

        wvr_path = directory / "ppo_wvr_bfm_handoff_v2_v1.pt"
        if not wvr_path.is_file():
            raise FileNotFoundError("No strongest handoff WVR checkpoint found")
        wvr, wvr_metadata = load_policy_checkpoint(wvr_path)
        return Airman(
            _Rules("bvr"),
            WvrBfmPilot(
                wvr,
                observation_schema=wvr_metadata.get("observation_schema"),
            ),
            "wvr_bfm_handoff_v2",
        )
    if kind in {"bfm", "bfm_v3"}:
        from ..training.bvr_duel import load_option_checkpoint
        from ..training.policy import load_policy_checkpoint
        from ..training.wvr_bfm import WvrBfmPilot

        if kind == "bfm_v3":
            bvr_path = directory / "ppo_bvr_local_v3.pt"
            if not bvr_path.is_file():
                raise FileNotFoundError("No DAgger BVR v3 checkpoint found")
            wvr_candidates = (
                ("ppo_wvr_bfm_handoff_v3_v1.pt", "v3_handoff"),
                ("ppo_wvr_bfm_sensor_v3.pt", "v3"),
                ("ppo_wvr_bfm_sensor_v2.pt", "v2"),
            )
            pair_label = "bfm_v3_dagger"
        else:
            if selected is None:
                raise FileNotFoundError("No compatible paired BVR/WVR checkpoints found")
            # Deterministic single-thread evaluation at 2600 m protection:
            # BVR v2 + handoff-trained WVR v2 scores 44W/27L/15M/14T, while
            # the older sensor-v3 WVR scores 36W/26L/15M/23T. Prefer the
            # stronger handoff expert; `bfm_v3` uses its v3 counterpart.
            chain_bvr = directory / "ppo_bvr_local_v2.pt"
            bvr_path = chain_bvr if chain_bvr.is_file() else selected[0]
            wvr_candidates = (
                ("ppo_wvr_bfm_handoff_v2_v1.pt", "v2_handoff"),
                ("ppo_wvr_bfm_sensor_v3.pt", "v3"),
                ("ppo_wvr_bfm_sensor_v2.pt", "v2"),
                ("ppo_wvr_bfm_sensor_v1.pt", "v1"),
                ("ppo_wvr_bfm_pure_v1.pt", "v1"),
                ("ppo_wvr_bfm.pt", "v1"),
            )
            pair_label = "bfm_sensor"
        for filename, version in wvr_candidates:
            wvr_path = directory / filename
            if wvr_path.is_file():
                bvr, _ = load_option_checkpoint(bvr_path)
                wvr, wvr_metadata = load_policy_checkpoint(wvr_path)
                return Airman(
                    _BvrPolicy(bvr),
                    WvrBfmPilot(
                        wvr,
                        observation_schema=wvr_metadata.get("observation_schema"),
                    ),
                    f"{pair_label}_{version}",
                )
        raise FileNotFoundError("No continuous WVR BFM checkpoint found")
    if kind != "ppo":
        raise ValueError("Expected ppo, bfm, bfm_v3, wvr, rules or auto")
    if selected is None:
        raise FileNotFoundError("No compatible paired BVR/WVR checkpoints found")
    from ..evaluation.wvr import WvrOptionPilot
    from ..training.bvr_duel import load_option_checkpoint
    from ..training.wvr_tactics import load_wvr_tactics_checkpoint

    bvr_path, wvr_path, name = selected
    bvr, _ = load_option_checkpoint(bvr_path)
    wvr, _ = load_wvr_tactics_checkpoint(wvr_path)
    return Airman(_BvrPolicy(bvr), WvrOptionPilot(wvr), name)
