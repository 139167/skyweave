"""Continuous two-seat game. Referee state stays on the simulator side of the pilot API."""

from __future__ import annotations

import math
from dataclasses import asdict

from .a2a import A2AEnv
from .airman import Airman, Command, FEATURES, OPTIONS
from .bvr_duel import BVRDuelEnv
from .state import AircraftState
from .wvr_versus import WvrVersusEnv

STARTS = ("standard", "head_on", "close_merge", "flank_offset", "lookdown_low",
          "low_altitude", "high_low_energy", "visual")


def _aircraft(state: AircraftState) -> dict:
    return {
        "ned_m": state.position_ned_m.tolist(), "speed_mps": state.speed_mps,
        "heading_deg": math.degrees(state.yaw_rad) % 360, "altitude_m": state.altitude_m,
        "bank_deg": math.degrees(state.roll_rad), "pitch_deg": math.degrees(state.pitch_rad),
        "fuel": state.fuel_fraction, "missiles": state.missiles, "ammo": state.ammo_fraction,
        "alive": state.alive, "health": state.health, "flares": state.flares,
    }


class Sortie:
    """One simulation clock and two pilots, including after a BVR handoff."""

    def __init__(self, blue: Airman, red: Airman, *, seed: int = 42, start: str = "standard"):
        if blue is red:
            raise ValueError("Each seat needs its own pilot")
        if start not in STARTS or type(seed) is not int or seed < 0:
            raise ValueError("Invalid start or seed")
        self.blue, self.red = blue, red
        self.seed, self.start = seed, start
        # Match the continuous BFM training/evaluation budget. A 150 s WVR
        # cap after a ~170 s BVR phase truncated the 300 s policy precisely
        # when its long-horizon training started to matter.
        self.wvr = WvrVersusEnv(max_time_s=300)
        self.bvr = BVRDuelEnv(start_kind=start if start != "visual" else None)
        self.reset()

    def reset(self):
        self.blue.reset()
        self.red.reset()
        self.handoff_s = None
        self.time_s = 0.0
        self.result = self.reason = None
        if self.start == "visual":
            self.phase = "wvr"
            self.wvr.reset(seed=self.seed)
        else:
            self.phase = "bvr"
            self.bvr.reset(seed=self.seed)
        self.frames = [self.snapshot()]

    @property
    def aircraft(self):
        if self.phase == "bvr":
            return self.bvr.env.agents
        return self.wvr.world.own, self.wvr.world.target

    def snapshot(self):
        a, b = self.aircraft
        return dict(time_s=self.time_s, phase=self.phase, blue=_aircraft(a), red=_aircraft(b),
                    range_km=math.dist(a.position_ned_m, b.position_ned_m) / 1000)

    def submit(self, command: Command):
        if self.result:
            raise RuntimeError("Sortie finished")
        self.blue.submit(command)

    def _bvr_step(self, blue, red):
        duel = self.bvr
        world = duel.env
        if blue.target is not None:
            action = world.flight_target_to_action(0, blue.target)
            executed = blue.mode
        else:
            duel.previous_option = duel._supervised_option_for(0, blue.option)
            action, _ = duel._option_to_action(0, duel.previous_option)
            executed = OPTIONS["bvr"][duel.previous_option]
        duel.opponent_option = duel._supervised_option_for(1, red.option)
        opponent, _ = duel._option_to_action(1, duel.opponent_option)
        *_, info = world.step(action, opponent_action=opponent)
        self.time_s = world.time_s
        if world.termination_reason == "wvr_transition":
            self.wvr.reset_from_state(*world.agents, seed=self.seed + 1_000_003)
            self.handoff_s = self.time_s
            self.phase = "wvr"
        elif world.done:
            self.reason = world.termination_reason
            self.result = A2AEnv._classify_bvr_outcome(self.reason)
        return dict(executed=executed, opponent=OPTIONS["bvr"][duel.opponent_option],
                    events=[e["type"] for e in info["missile_events"] if e.get("accepted", True)],
                    applied=info["action_target"], weapon=info["weapon_mode"])

    def _wvr_step(self, blue, red):
        duel = self.wvr
        if blue.target is None and blue.action is None and red.action is None:
            *_, info = duel.tactic_step(blue.option, red.option)
        elif blue.action is not None or red.action is not None:
            blue_executed = None
            red_executed = None
            if blue.action is not None:
                blue_action = blue.action
            else:
                blue_executed = duel.wt_blue._canonical_option(blue.option)
                blue_action = duel.tactic_action(0, blue_executed)
            if red.action is not None:
                red_action = red.action
            else:
                red_executed = duel.wt_red._canonical_option(red.option)
                red_action = duel.tactic_action(1, red_executed)
            info = duel._advance(blue_action, red_action, include_targets=True)
            gun = info["gun_event"] or {}
            if blue_executed is not None:
                duel.wt_blue.finish_option(
                    blue_executed, duel.done, bool(gun.get("blue_fired"))
                )
            if red_executed is not None:
                duel.wt_red.finish_option(
                    red_executed, duel.done, bool(gun.get("red_fired"))
                )
            duel.wt_blue._perceived()
            duel.wt_red._perceived()
            info["blue_option_name"] = (
                "CONTINUOUS_BFM" if blue_executed is None
                else OPTIONS["wvr"][blue_executed]
            )
            info["red_option_name"] = (
                "CONTINUOUS_BFM" if red_executed is None
                else OPTIONS["wvr"][red_executed]
            )
        else:
            info = duel.navigation_step(blue.target, red.option)
        self.time_s = (self.handoff_s or 0.0) + duel.time_s
        if duel.done:
            self.reason = duel.termination_reason
            self.result = A2AEnv._classify_wvr_outcome(self.reason)
        gun = info["gun_event"] or {}
        return dict(executed=info.get("blue_option_name", blue.mode), opponent=info["red_option_name"],
                    events=[k for k in ("blue_fired", "red_fired", "blue_hit", "red_hit") if gun.get(k)],
                    applied=info["blue_flight_target"], weapon="burst" if gun.get("blue_fired") else "hold")

    def step(self) -> dict:
        if self.result:
            raise RuntimeError("Reset before flying again")
        phase, now = self.phase, self.time_s
        if phase == "bvr":
            obs = tuple(
                self.bvr._observation_for(
                    side,
                    (
                        self.bvr.previous_option
                        if side == 0
                        else self.bvr.opponent_option
                    ),
                    observation_schema=getattr(
                        pilot.experts["bvr"],
                        "observation_schema",
                        "bvr_world_v2",
                    ),
                )
                for side, pilot in ((0, self.blue), (1, self.red))
            )
        else:
            observations = []
            for side, pilot in ((0, self.blue), (1, self.red)):
                if getattr(pilot.experts["wvr"], "continuous", False):
                    from .wvr_bfm import continuous_observation

                    observations.append(
                        continuous_observation(
                            self.wvr,
                            side,
                            schema=getattr(
                                pilot.experts["wvr"],
                                "observation_schema",
                                "continuous_local_v1",
                            ),
                        )
                    )
                else:
                    observations.append(self.wvr.tactic_observation(side))
            obs = tuple(observations)
        blue, red = [pilot.decide(phase, x, state.copy(), now)
                     for pilot, x, state in zip((self.blue, self.red), obs, self.aircraft, strict=True)]
        local = dict(zip(self.blue.features[phase], obs[0], strict=True))
        decision = dict(time_s=now, phase=phase, mode=blue.mode, version=blue.version,
                        receipts=blue.receipts, target=asdict(blue.target) if blue.target else None,
                        requested=(
                            "CONTINUOUS_BFM" if blue.action is not None else
                            OPTIONS[phase][blue.option] if blue.option is not None else blue.mode
                        ),
                        contact=bool(local["target_detected"] if phase == "bvr" else local["visual_contact"]),
                        warning=bool(local.get("duel_rwr_launch_warning", False)))
        controls = self._bvr_step(blue, red) if phase == "bvr" else self._wvr_step(blue, red)
        frame = {**self.snapshot(), "decision": {**decision, **controls}}
        self.frames.append(frame)
        return frame

    def summary(self):
        return dict(seed=self.seed, start=self.start, blue=self.blue.name, red=self.red.name,
                    time_s=self.time_s, phase=self.phase, handoff_s=self.handoff_s,
                    result=self.result, reason=self.reason, steps=len(self.frames) - 1)

    def run(self):
        while self.result is None:
            self.step()
        return {"summary": self.summary(), "frames": self.frames}
