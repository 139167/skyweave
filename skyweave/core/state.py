"""Shared aircraft state used by all simulation backends."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from .geometry import forward_vector, vector_norm


@dataclass
class AircraftState:
    """Aircraft state in a local north-east-down frame (meters, radians)."""

    entity_id: str
    team: str
    position_ned_m: NDArray[np.float64]
    velocity_ned_mps: NDArray[np.float64]
    roll_rad: float = 0.0
    pitch_rad: float = 0.0
    yaw_rad: float = 0.0
    fuel_fraction: float = 1.0
    alive: bool = True
    mission_status: str = "nominal"
    ammo_fraction: float = 1.0
    flares: int = 30
    missiles: int = 4
    load_factor: float = 1.0
    health: float = 1.0

    def copy(self) -> "AircraftState":
        return AircraftState(
            entity_id=self.entity_id,
            team=self.team,
            position_ned_m=np.array(self.position_ned_m, dtype=float, copy=True),
            velocity_ned_mps=np.array(self.velocity_ned_mps, dtype=float, copy=True),
            roll_rad=self.roll_rad,
            pitch_rad=self.pitch_rad,
            yaw_rad=self.yaw_rad,
            fuel_fraction=self.fuel_fraction,
            alive=self.alive,
            mission_status=self.mission_status,
            ammo_fraction=self.ammo_fraction,
            flares=self.flares,
            missiles=self.missiles,
            load_factor=self.load_factor,
            health=self.health,
        )

    @property
    def speed_mps(self) -> float:
        return vector_norm(self.velocity_ned_mps)

    @property
    def altitude_m(self) -> float:
        return float(-self.position_ned_m[2])

    @property
    def heading_rad(self) -> float:
        return self.yaw_rad

    def forward(self) -> NDArray[np.float64]:
        return forward_vector(self.roll_rad, self.pitch_rad, self.yaw_rad)

    def energy_height_m(self, gravity: float = 9.80665) -> float:
        return self.altitude_m + self.speed_mps**2 / (2.0 * gravity)

