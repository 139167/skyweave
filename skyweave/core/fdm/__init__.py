"""Replaceable flight-dynamics backends."""

from .base import FlightDynamicsBackend
from .kinematic import KinematicFDM

__all__ = ["FlightDynamicsBackend", "KinematicFDM", "make_backend"]


def make_backend(name: str) -> FlightDynamicsBackend:
    normalized = name.lower()
    if normalized in {"kinematic", "3dof", "kin"}:
        return KinematicFDM()
    if normalized in {"jsbsim", "6dof", "jsbsim_f16"}:
        from .jsbsim_f16 import JSBSimF16FDM

        return JSBSimF16FDM()
    raise ValueError(f"Unknown flight-dynamics backend: {name}")

