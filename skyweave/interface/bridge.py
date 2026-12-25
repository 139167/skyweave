"""Loopback-only HTTP boundary for an already-authorized external pilot source.

This module provides transport, validation and fail-safe semantics. It does not
read game memory, inspect rendered screens, inject input or bypass an anti-cheat
or server boundary. A caller must supply telemetry through an authorized source.
"""

from __future__ import annotations

import hmac
import json
import math
import threading
import time
from dataclasses import asdict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Callable

import numpy as np

from ..core.airman import OPTIONS, Airman, Command
from ..core.state import AircraftState

BRIDGE_REQUEST_SCHEMA = "skyweave.pilot-bridge.v1"
BRIDGE_RESPONSE_SCHEMA = "skyweave.pilot-response.v1"
MAX_BODY_BYTES = 16_384
LOOPBACK_HOST = "127.0.0.1"


class BridgeAuthError(PermissionError):
    """The caller did not present the configured loopback bearer token."""


class BridgeProtocolError(ValueError):
    """The telemetry packet is malformed, stale or out of sequence."""

    def __init__(self, message: str, *, status: int = 400) -> None:
        super().__init__(message)
        self.status = int(status)


def _finite_number(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise BridgeProtocolError(f"{name} must be numeric")
    result = float(value)
    if not math.isfinite(result):
        raise BridgeProtocolError(f"{name} must be finite")
    return result


def _vector3(value: Any, name: str) -> np.ndarray:
    if not isinstance(value, (list, tuple)) or len(value) != 3:
        raise BridgeProtocolError(f"{name} must contain three numbers")
    return np.asarray(
        [_finite_number(item, f"{name}[{index}]") for index, item in enumerate(value)],
        dtype=float,
    )


def _aircraft_from_payload(payload: dict[str, Any]) -> AircraftState:
    if not isinstance(payload, dict):
        raise BridgeProtocolError("own must be an object")
    position = _vector3(payload.get("position_ned_m"), "own.position_ned_m")
    velocity = _vector3(payload.get("velocity_ned_mps"), "own.velocity_ned_mps")

    def scalar(name: str, default: float) -> float:
        return _finite_number(payload.get(name, default), f"own.{name}")

    flares = payload.get("flares", 0)
    missiles = payload.get("missiles", 0)
    if type(flares) is not int or flares < 0:
        raise BridgeProtocolError("own.flares must be a nonnegative integer")
    if type(missiles) is not int or missiles < 0:
        raise BridgeProtocolError("own.missiles must be a nonnegative integer")
    alive = payload.get("alive", True)
    if type(alive) is not bool:
        raise BridgeProtocolError("own.alive must be boolean")
    mission_status = payload.get("mission_status", "nominal")
    if not isinstance(mission_status, str) or len(mission_status) > 64:
        raise BridgeProtocolError("own.mission_status must be a short string")
    return AircraftState(
        entity_id="external-blue",
        team="blue",
        position_ned_m=position,
        velocity_ned_mps=velocity,
        roll_rad=scalar("roll_rad", 0.0),
        pitch_rad=scalar("pitch_rad", 0.0),
        yaw_rad=scalar("yaw_rad", 0.0),
        fuel_fraction=scalar("fuel_fraction", 1.0),
        alive=alive,
        mission_status=mission_status,
        ammo_fraction=scalar("ammo_fraction", 1.0),
        flares=flares,
        missiles=missiles,
        load_factor=scalar("load_factor", 1.0),
        health=scalar("health", 1.0),
    )


class PilotBridge:
    """Validated, stateful adapter from external telemetry to an ``Airman``."""

    def __init__(
        self,
        airman: Airman,
        *,
        token: str,
        max_packet_age_s: float = 0.5,
        max_future_skew_s: float = 0.05,
        response_ttl_s: float = 0.5,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if not isinstance(token, str) or len(token) < 16:
            raise ValueError("Bridge token must contain at least 16 characters")
        if max_packet_age_s <= 0.0 or response_ttl_s <= 0.0:
            raise ValueError("Packet age and response TTL must be positive")
        if max_future_skew_s < 0.0:
            raise ValueError("Future skew tolerance must be nonnegative")
        self.airman = airman
        self._token = token
        self.max_packet_age_s = float(max_packet_age_s)
        self.max_future_skew_s = float(max_future_skew_s)
        self.response_ttl_s = float(response_ttl_s)
        self.clock = clock
        self._lock = threading.Lock()
        self._session_id: str | None = None
        self._last_seq: int | None = None

    def authorize(self, authorization: str | None) -> None:
        expected = f"Bearer {self._token}"
        if not isinstance(authorization, str) or not hmac.compare_digest(
            authorization, expected
        ):
            raise BridgeAuthError("Invalid bridge bearer token")

    def decide(
        self,
        payload: dict[str, Any],
        *,
        now: float | None = None,
    ) -> dict[str, Any]:
        # ThreadingHTTPServer may deliver overlapping retries. Serialize the
        # stateful order book and sequence check so only one packet commits.
        with self._lock:
            return self._decide_locked(payload, now=now)

    def _decide_locked(
        self,
        payload: dict[str, Any],
        *,
        now: float | None = None,
    ) -> dict[str, Any]:
        if not isinstance(payload, dict):
            raise BridgeProtocolError("Expected a JSON object")
        if payload.get("schema") != BRIDGE_REQUEST_SCHEMA:
            raise BridgeProtocolError("Unsupported bridge request schema")
        server_now = float(self.clock() if now is None else now)
        if not math.isfinite(server_now):
            raise BridgeProtocolError("Invalid bridge clock")

        session_id = payload.get("session_id")
        if (
            not isinstance(session_id, str)
            or not 1 <= len(session_id) <= 64
            or any(ord(character) < 32 for character in session_id)
        ):
            raise BridgeProtocolError("Invalid session_id")
        if session_id != self._session_id:
            self.airman.reset()
            self._session_id = session_id
            self._last_seq = None

        seq = payload.get("seq")
        if type(seq) is not int or seq < 0:
            raise BridgeProtocolError("seq must be a nonnegative integer")
        if self._last_seq is not None and seq <= self._last_seq:
            raise BridgeProtocolError(
                "Out-of-order or replayed telemetry sequence",
                status=409,
            )

        sent = _finite_number(payload.get("sent_monotonic_s"), "sent_monotonic_s")
        age = server_now - sent
        if age > self.max_packet_age_s:
            raise BridgeProtocolError("Telemetry packet is stale", status=408)
        if age < -self.max_future_skew_s:
            raise BridgeProtocolError("Telemetry clock is ahead of bridge", status=408)
        mission_time = _finite_number(payload.get("mission_time_s"), "mission_time_s")
        if mission_time < 0.0:
            raise BridgeProtocolError("mission_time_s must be nonnegative")
        phase = payload.get("phase")
        if phase not in {"bvr", "wvr"}:
            raise BridgeProtocolError("phase must be 'bvr' or 'wvr'")
        own = _aircraft_from_payload(payload.get("own"))
        raw_observation = payload.get("observation")
        if not isinstance(raw_observation, list):
            raise BridgeProtocolError("observation must be an array")
        observation = np.asarray(
            [
                _finite_number(value, f"observation[{index}]")
                for index, value in enumerate(raw_observation)
            ],
            dtype=np.float32,
        )
        if observation.ndim != 1 or observation.size == 0:
            raise BridgeProtocolError("observation must be a nonempty vector")
        expected_dim = len(self.airman.features[phase])
        if observation.size != expected_dim:
            raise BridgeProtocolError(
                f"{phase} observation has {observation.size} values, expected {expected_dim}"
            )

        commands = payload.get("commands", [])
        if not isinstance(commands, list) or len(commands) > 8:
            raise BridgeProtocolError("commands must be an array of at most 8 entries")
        parsed_commands: list[Command] = []
        for raw_command in commands:
            if not isinstance(raw_command, dict):
                raise BridgeProtocolError("Each command must be an object")
            mode = raw_command.get("mode")
            if mode not in {"auto", "vector", "hold"}:
                raise BridgeProtocolError("Unknown command mode")
            version = raw_command.get("version")
            if type(version) is not int or version < 0:
                raise BridgeProtocolError("Command version must be a nonnegative integer")
            try:
                command = Command(
                    version=version,
                    issued_s=_finite_number(raw_command.get("issued_s"), "command.issued_s"),
                    received_s=mission_time,
                    mode=mode,
                    heading_deg=raw_command.get("heading_deg"),
                    altitude_m=raw_command.get("altitude_m"),
                    speed_mps=raw_command.get("speed_mps"),
                )
                parsed_commands.append(command)
            except (TypeError, ValueError) as error:
                raise BridgeProtocolError(str(error)) from error
        for command in parsed_commands:
            try:
                self.airman.submit(command)
            except (TypeError, ValueError) as error:
                raise BridgeProtocolError(str(error)) from error

        # Commit the sequence only after the whole packet and its commands pass.
        self._last_seq = seq
        request = self.airman.decide(
            phase,
            observation,
            own,
            mission_time,
        )
        response: dict[str, Any] = {
            "schema": BRIDGE_RESPONSE_SCHEMA,
            "session_id": session_id,
            "seq": seq,
            "server_monotonic_s": server_now,
            "expires_monotonic_s": server_now + self.response_ttl_s,
            "ttl_s": self.response_ttl_s,
            "phase": phase,
            "mode": request.mode,
            "version": request.version,
            "receipts": request.receipts,
            "failsafe_on_expiry": {"kind": "hold", "action": [0.0, 0.0, 0.0]},
        }
        if request.action is not None:
            response.update(
                {
                    "kind": "continuous",
                    "action": [float(value) for value in request.action],
                }
            )
        elif request.target is not None:
            response.update({"kind": "vector", "target": asdict(request.target)})
        else:
            if request.option is None or not 0 <= request.option < len(OPTIONS[phase]):
                raise BridgeProtocolError("Airman returned an invalid option")
            response.update(
                {
                    "kind": "option",
                    "option": int(request.option),
                    "option_name": OPTIONS[phase][request.option],
                }
            )
        return response

    def handle_authorized(
        self,
        authorization: str | None,
        body: bytes,
        *,
        now: float | None = None,
    ) -> dict[str, Any]:
        self.authorize(authorization)
        if not body or len(body) > MAX_BODY_BYTES:
            raise BridgeProtocolError("Invalid request body length")
        try:
            payload = json.loads(body)
        except (UnicodeDecodeError, json.JSONDecodeError) as error:
            raise BridgeProtocolError("Invalid JSON body") from error
        return self.decide(payload, now=now)


class _BridgeHTTPServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def __init__(self, address: tuple[str, int], bridge: PilotBridge) -> None:
        self.bridge = bridge
        super().__init__(address, _BridgeHandler)


class _BridgeHandler(BaseHTTPRequestHandler):
    server: _BridgeHTTPServer

    def log_message(self, *args: Any) -> None:
        return

    def _send_json(self, status: int, payload: dict[str, Any]) -> None:
        body = json.dumps(payload, allow_nan=False, separators=(",", ":")).encode("utf8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        if self.path != "/healthz":
            return self.send_error(404)
        self._send_json(
            200,
            {
                "schema": BRIDGE_RESPONSE_SCHEMA,
                "service": "skyweave-pilot-bridge",
                "ready": True,
            },
        )

    def do_POST(self) -> None:
        if self.path != "/v1/decide":
            return self.send_error(404)
        if self.headers.get_content_type() != "application/json":
            return self._send_json(415, {"error": "Expected application/json"})
        try:
            length = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            return self._send_json(400, {"error": "Invalid Content-Length"})
        if not 0 < length <= MAX_BODY_BYTES:
            return self._send_json(413 if length > MAX_BODY_BYTES else 400, {"error": "Invalid body length"})
        body = self.rfile.read(length)
        try:
            result = self.server.bridge.handle_authorized(
                self.headers.get("Authorization"),
                body,
            )
        except BridgeAuthError as error:
            return self._send_json(401, {"error": str(error)})
        except BridgeProtocolError as error:
            return self._send_json(error.status, {"error": str(error)})
        except (RuntimeError, TypeError, ValueError, OverflowError) as error:
            return self._send_json(400, {"error": str(error)})
        self._send_json(200, result)


def make_bridge_server(bridge: PilotBridge, *, port: int = 0) -> ThreadingHTTPServer:
    """Bind a bridge server to loopback only."""
    if type(port) is not int or not 0 <= port <= 65535:
        raise ValueError("Invalid bridge port")
    return _BridgeHTTPServer((LOOPBACK_HOST, port), bridge)


def serve_bridge(bridge: PilotBridge, *, port: int = 8766) -> None:
    """Serve a Pilot Bridge on loopback until interrupted."""
    server = make_bridge_server(bridge, port=port)
    try:
        print(
            f"Skyweave Pilot Bridge · http://{LOOPBACK_HOST}:{server.server_port}/v1/decide",
            flush=True,
        )
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
