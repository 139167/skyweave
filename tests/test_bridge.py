from __future__ import annotations

import json
import threading
import urllib.error
import urllib.request

import numpy as np
import pytest

from skyweave.core.airman import Airman
from skyweave.interface.bridge import (
    BRIDGE_REQUEST_SCHEMA,
    BridgeAuthError,
    BridgeProtocolError,
    PilotBridge,
    make_bridge_server,
)


class _Discrete:
    observation_names = ("duel_launch_ready", "duel_dlz_quality", "duel_other")

    def reset(self):
        pass

    def decide(self, observation, *, time_s):
        assert observation.shape == (3,)
        return 2


class _Continuous:
    continuous = True
    observation_names = ("own_speed_norm", "own_altitude_norm", "own_other")

    def reset(self):
        pass

    def decide(self, observation, *, time_s):
        assert observation.shape == (3,)
        return np.array([0.1, -0.2, 0.3], dtype=np.float32)


def _bridge(clock=None):
    airman = Airman(_Discrete(), _Continuous(), "bridge_test")
    kwargs = {} if clock is None else {"clock": clock}
    return PilotBridge(
        airman,
        token="test-token-0123456789",
        max_packet_age_s=0.5,
        max_future_skew_s=0.05,
        response_ttl_s=0.4,
        **kwargs,
    )


def _packet(
    *,
    seq=0,
    session="alpha",
    phase="bvr",
    now=10.0,
    sent=9.9,
    mission_time=1.5,
):
    return {
        "schema": BRIDGE_REQUEST_SCHEMA,
        "session_id": session,
        "seq": seq,
        "sent_monotonic_s": sent,
        "mission_time_s": mission_time,
        "phase": phase,
        "own": {
            "position_ned_m": [100.0, 200.0, -3500.0],
            "velocity_ned_mps": [230.0, 0.0, 0.0],
            "roll_rad": 0.1,
            "pitch_rad": 0.02,
            "yaw_rad": 0.3,
            "fuel_fraction": 0.8,
            "ammo_fraction": 0.7,
            "flares": 12,
            "missiles": 2,
            "load_factor": 2.0,
            "health": 1.0,
            "alive": True,
        },
        "observation": [0.1, 0.2, 0.3],
    }


def test_bridge_dispatches_option_and_continuous_actions_and_resets_sessions():
    bridge = _bridge()
    bvr = bridge.decide(_packet(seq=0, session="alpha", phase="bvr"), now=10.0)
    assert bvr["kind"] == "option"
    assert bvr["option"] == 2
    assert bvr["option_name"] == "CRANK_SUPPORT_L"
    assert bvr["ttl_s"] == 0.4
    assert bvr["expires_monotonic_s"] == pytest.approx(10.4)
    assert bvr["failsafe_on_expiry"] == {"kind": "hold", "action": [0.0, 0.0, 0.0]}

    wvr = bridge.decide(_packet(seq=0, session="beta", phase="wvr"), now=10.0)
    assert wvr["kind"] == "continuous"
    np.testing.assert_allclose(wvr["action"], [0.1, -0.2, 0.3], atol=1e-6)


def test_bridge_vector_order_receipts_and_auth():
    bridge = _bridge()
    packet = _packet(sent=9.95)
    packet["commands"] = [
        {
            "version": 1,
            "issued_s": 1.0,
            "mode": "vector",
            "heading_deg": 90.0,
            "altitude_m": 5000.0,
            "speed_mps": 250.0,
        }
    ]
    result = bridge.decide(packet, now=10.0)
    assert result["kind"] == "vector"
    assert result["mode"] == "vector"
    assert result["target"]["heading_rad"] == pytest.approx(np.pi / 2)

    auto_packet = _packet(seq=1, sent=10.0, mission_time=2.0)
    auto_packet["commands"] = [
        {"version": 2, "issued_s": 1.5, "mode": "auto"}
    ]
    body = json.dumps(auto_packet).encode()
    with pytest.raises(BridgeAuthError):
        bridge.handle_authorized("Bearer wrong-token-0123456789", body, now=10.1)
    accepted = bridge.handle_authorized(
        "Bearer test-token-0123456789",
        body,
        now=10.1,
    )
    assert accepted["kind"] == "option"


def test_bridge_rejects_stale_replayed_and_malformed_packets():
    bridge = _bridge()
    bridge.decide(_packet(seq=5, sent=9.9), now=10.0)
    with pytest.raises(BridgeProtocolError) as replay:
        bridge.decide(_packet(seq=5, sent=10.0), now=10.1)
    assert replay.value.status == 409
    with pytest.raises(BridgeProtocolError) as stale:
        bridge.decide(_packet(seq=6, session="new", sent=9.0), now=10.1)
    assert stale.value.status == 408
    with pytest.raises(BridgeProtocolError) as future:
        bridge.decide(_packet(seq=6, session="new", sent=10.3), now=10.1)
    assert future.value.status == 408

    bad = _packet(seq=7, session="new", sent=10.0)
    bad["observation"] = [0.1, float("nan"), 0.3]
    with pytest.raises(BridgeProtocolError, match="finite"):
        bridge.decide(bad, now=10.1)
    wrong_dim = _packet(seq=7, session="new", sent=10.0)
    wrong_dim["observation"] = [0.1, 0.2]
    with pytest.raises(BridgeProtocolError, match="expected 3"):
        bridge.decide(wrong_dim, now=10.1)

    bridge.handle_authorized(
        "Bearer test-token-0123456789",
        json.dumps(_packet(seq=7, session="new", sent=10.0)).encode(),
        now=10.1,
    )
    with pytest.raises(BridgeProtocolError, match="JSON"):
        bridge.handle_authorized(
            "Bearer test-token-0123456789",
            b"{broken",
            now=10.2,
        )


def test_bridge_http_loopback_health_auth_and_decide():
    current = [10.0]
    bridge = _bridge(clock=lambda: current[0])
    server = make_bridge_server(bridge, port=0)
    assert server.server_address[0] == "127.0.0.1"
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{server.server_port}"
    try:
        with urllib.request.urlopen(base + "/healthz", timeout=2.0) as response:
            health = json.load(response)
        assert health["ready"] is True

        body = json.dumps(_packet(sent=9.95)).encode()
        request = urllib.request.Request(
            base + "/v1/decide",
            data=body,
            headers={
                "Authorization": "Bearer test-token-0123456789",
                "Content-Type": "application/json",
            },
            method="POST",
        )
        with urllib.request.urlopen(request, timeout=2.0) as response:
            result = json.load(response)
        assert result["kind"] == "option" and result["option"] == 2

        bad = urllib.request.Request(
            base + "/v1/decide",
            data=json.dumps(_packet(seq=1, sent=10.0)).encode(),
            headers={
                "Authorization": "Bearer wrong-token-0123456789",
                "Content-Type": "application/json",
            },
            method="POST",
        )
        with pytest.raises(urllib.error.HTTPError) as denied:
            urllib.request.urlopen(bad, timeout=2.0)
        assert denied.value.code == 401
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2.0)
