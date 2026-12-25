"""Authorized external telemetry/control boundaries for Skyweave pilots."""

from .bridge import (
    BRIDGE_REQUEST_SCHEMA,
    BRIDGE_RESPONSE_SCHEMA,
    BridgeAuthError,
    BridgeProtocolError,
    PilotBridge,
    serve_bridge,
)

__all__ = [
    "BRIDGE_REQUEST_SCHEMA",
    "BRIDGE_RESPONSE_SCHEMA",
    "BridgeAuthError",
    "BridgeProtocolError",
    "PilotBridge",
    "serve_bridge",
]
