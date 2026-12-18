"""Record and render genuine 1v1 BVR missile episodes."""

from __future__ import annotations

import copy
import math
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw

from ..core.bvr import BVREnv
from ..core.concepts import TacticalConfig
from ..core.state import AircraftState
from ..training.policy import ActorCritic, load_policy_checkpoint
from .ffa import _FFAScene3D, _agent_color, _draw_aircraft, _draw_grid
from .renderer import (
    ALTITUDE_EXAGGERATION,
    BG,
    BORDER,
    GRID,
    MUTED,
    PANEL,
    PANEL_ALT,
    TEXT,
    WHITE,
    YELLOW,
    _blend,
    _enu_position,
    _font,
    _format_time,
    _interpolate_state,
)

BLUE = (56, 189, 248)
RED = (251, 113, 133)
GREEN = (52, 211, 153)
ORANGE = (251, 146, 60)
MISSILE_BLUE = (125, 211, 252)
MISSILE_RED = (253, 186, 116)


@dataclass
class BVRReplayStep:
    start_time_s: float
    end_time_s: float
    start_states: list[AircraftState]
    end_states: list[AircraftState]
    start_missiles: list[dict[str, Any]]
    end_missiles: list[dict[str, Any]]
    action: np.ndarray
    reward: float
    reward_terms: dict[str, float]
    sensor_picture: dict[str, Any]
    weapon_mode: str
    decision_intent: str
    missile_events: list[dict[str, Any]]
    range_km: float
    termination_reason: str | None


@dataclass
class BVRReplayEpisode:
    title: str
    policy_name: str
    tactical: TacticalConfig
    frames: list[BVRReplayStep]
    total_reward: float
    termination_reason: str | None
    seed: int
    randomize: bool
    max_time_s: float


def record_bvr_episode(
    *,
    policy: ActorCritic,
    seed: int = 20_028,
    randomize: bool = True,
    max_steps: int = 720,
    title: str = "Skyweave | 1v1 BVR | Active-Radar Missile Slice",
    policy_name: str = "BVR PPO",
) -> BVRReplayEpisode:
    """Run one real BVR episode and record states, missiles and decisions."""
    import torch

    env = BVREnv(seed=seed, randomize=randomize)
    observation, info = env.reset(seed=seed)
    device = next(policy.parameters()).device
    frames: list[BVRReplayStep] = []
    total_reward = 0.0
    previous_missiles: list[dict[str, Any]] = []

    for _ in range(max_steps):
        start_time = env.time_s
        start_states = [agent.copy() for agent in env.agents]
        start_missiles = copy.deepcopy(previous_missiles)
        with torch.no_grad():
            action = policy.act(
                torch.as_tensor(observation, dtype=torch.float32, device=device),
                deterministic=True,
            )[0]
        action_np = action.cpu().numpy().astype(np.float32)
        observation, reward, terminated, truncated, info = env.step(action_np)
        total_reward += float(reward)
        end_missiles = copy.deepcopy(info.get("missiles", []))
        frames.append(
            BVRReplayStep(
                start_time_s=start_time,
                end_time_s=env.time_s,
                start_states=start_states,
                end_states=[agent.copy() for agent in env.agents],
                start_missiles=start_missiles,
                end_missiles=end_missiles,
                action=action_np.copy(),
                reward=float(reward),
                reward_terms=dict(info.get("reward_terms", {})),
                sensor_picture=dict(info.get("sensor_picture", {})),
                weapon_mode=str(info.get("weapon_mode", "hold")),
                decision_intent=str(info.get("decision_intent", "")),
                missile_events=copy.deepcopy(info.get("missile_events", [])),
                range_km=float(info.get("range_km", 0.0)),
                termination_reason=info.get("termination_reason"),
            )
        )
        previous_missiles = end_missiles
        if terminated or truncated:
            break

    tactical = env.tactical
    termination_reason = env.termination_reason
    max_time_s = env.max_time_s
    env.close()
    if not frames:
        raise RuntimeError("No BVR replay frames were recorded.")
    return BVRReplayEpisode(
        title=title,
        policy_name=policy_name,
        tactical=tactical,
        frames=frames,
        total_reward=total_reward,
        termination_reason=termination_reason,
        seed=seed,
        randomize=randomize,
        max_time_s=max_time_s,
    )


def _nenu_from_position(position_ned_m: list[float]) -> np.ndarray:
    return np.array(
        [
            float(position_ned_m[1]),
            float(position_ned_m[0]),
            -float(position_ned_m[2]),
        ],
        dtype=float,
    )


class _BVRScene3D(_FFAScene3D):
    """Perspective scene that keeps aircraft and missiles in one 3D frame."""

    def focus(
        self,
        states: list[AircraftState],
        missile_points: list[np.ndarray] | None = None,
    ) -> None:
        points = [_enu_position(state) for state in states]
        if missile_points:
            points.extend(missile_points)
        enu_points = np.stack(points)
        center_e = float(np.mean(enu_points[:, 0]))
        center_n = float(np.mean(enu_points[:, 1]))
        mean_altitude = float(np.mean(enu_points[:, 2]))
        min_altitude = float(np.min(enu_points[:, 2]))
        max_altitude = float(np.max(enu_points[:, 2]))
        span_e = float(np.max(enu_points[:, 0]) - np.min(enu_points[:, 0]))
        span_n = float(np.max(enu_points[:, 1]) - np.min(enu_points[:, 1]))
        span_alt = (max_altitude - min_altitude) * ALTITUDE_EXAGGERATION
        span = max(span_e, span_n, span_alt, 3500.0)
        self.radius = max(2600.0, 0.68 * span + 1500.0)
        self.center = np.array(
            [center_e, center_n, mean_altitude * ALTITUDE_EXAGGERATION],
            dtype=float,
        )
        self.ground_z = max(
            0.0,
            (min_altitude - 650.0) * ALTITUDE_EXAGGERATION,
        )
        self.camera_position = (
            self.center + self.direction * (self.radius * 2.35)
        )
        self.forward = self.center - self.camera_position
        self.forward /= np.linalg.norm(self.forward)
        self.right = np.cross(self.forward, self.world_up)
        self.right /= np.linalg.norm(self.right)
        self.up = np.cross(self.right, self.forward)
        self.up /= np.linalg.norm(self.up)
        self.grid_step = 5000.0
        for step in (250.0, 500.0, 1000.0, 2000.0, 5000.0):
            self.grid_step = step
            if self.radius / step <= 4.0:
                break


def _missile_by_id(
    snapshots: list[dict[str, Any]],
) -> dict[int, dict[str, Any]]:
    return {int(item["missile_id"]): item for item in snapshots}


def _interpolate_missile(
    start: dict[str, Any] | None,
    end: dict[str, Any],
    u: float,
    dt: float,
) -> dict[str, Any]:
    if start is None:
        start = copy.deepcopy(end)
        velocity = np.asarray(end["velocity_ned_mps"], dtype=float)
        position = np.asarray(end["position_ned_m"], dtype=float)
        start["position_ned_m"] = (position - velocity * dt).tolist()
        start["alive"] = True
    interpolated = copy.deepcopy(end)
    start_pos = np.asarray(start["position_ned_m"], dtype=float)
    end_pos = np.asarray(end["position_ned_m"], dtype=float)
    interpolated["position_ned_m"] = (
        start_pos * (1.0 - u) + end_pos * u
    ).tolist()
    return interpolated


def _missile_color(owner_index: int) -> tuple[int, int, int]:
    return MISSILE_BLUE if owner_index == 0 else MISSILE_RED


def _event_text(event: dict[str, Any]) -> str | None:
    event_type = event.get("type")
    actor = event.get("actor")
    target = event.get("target")
    if event_type == "launch" and event.get("accepted"):
        return (
            f"{'BLUE' if actor == 0 else 'RED'} LAUNCHES "
            f"M{event.get('missile_id')} -> {'RED' if actor == 0 else 'BLUE'}"
        )
    if event_type == "countermeasure" and event.get("accepted"):
        side = "BLUE" if actor == 0 else "RED"
        return f"{side} RELEASES CHAFF"
    if event_type == "launch" and not event.get("accepted"):
        return f"LAUNCH REJECTED: {str(event.get('reason', '')).upper()}"
    if event_type == "decoyed":
        victim = "BLUE" if target == 0 else "RED"
        return f"{victim} CHAFF DECOYS M{event.get('missile_id')}"
    if event_type == "guidance_lost":
        cause = str(event.get("cause", "guidance")).replace("_", " ").upper()
        return f"M{event.get('missile_id')} GUIDANCE LOST: {cause}"
    if event_type == "hit":
        attacker = "BLUE" if actor == 0 else "RED"
        victim = "RED" if target == 1 else "BLUE"
        return f"{attacker} MISSILE HITS {victim}"
    if event_type == "missile_expired":
        owner = "BLUE" if actor == 0 else "RED"
        return f"{owner} MISSILE M{event.get('missile_id')} EXPIRES"
    if event_type == "altitude_loss":
        return "ALTITUDE LOSS"
    return None


def _frame_events(frame: BVRReplayStep) -> list[str]:
    texts = []
    for event in frame.missile_events:
        text = _event_text(event)
        if text:
            texts.append(text)
    # Prefer the most consequential event when several happen in one step.
    priority = {
        "hit": 0,
        "decoyed": 1,
        "guidance_lost": 2,
        "countermeasure": 3,
        "launch": 4,
        "missile_expired": 5,
    }
    texts.sort(
        key=lambda text: next(
            (
                priority.get(event.get("type"), 9)
                for event in frame.missile_events
                if _event_text(event) == text
            ),
            9,
        )
    )
    return texts


def _draw_missile(
    draw: ImageDraw.ImageDraw,
    scene: _BVRScene3D,
    missile: dict[str, Any],
    *,
    alive: bool,
    age: float,
) -> None:
    enu = _nenu_from_position(missile["position_ned_m"])
    projected = scene.project(enu)
    if projected is None:
        return
    x, y, _ = projected
    owner = int(missile["owner_index"])
    color = _missile_color(owner)
    if not alive:
        alpha = max(0.0, 1.0 - age / 0.55)
        if alpha <= 0.0:
            return
        color = _blend(BG, YELLOW, 0.25 + 0.65 * alpha)
        radius = 4.0 + 8.0 * (1.0 - alpha)
        draw.ellipse(
            [x - radius, y - radius, x + radius, y + radius],
            outline=color,
            width=2,
        )
        draw.line(
            [(x - radius * 0.7, y - radius * 0.7), (x + radius * 0.7, y + radius * 0.7)],
            fill=color,
            width=2,
        )
        draw.line(
            [(x - radius * 0.7, y + radius * 0.7), (x + radius * 0.7, y - radius * 0.7)],
            fill=color,
            width=2,
        )
        return

    seeker = bool(missile.get("seeker_locked"))
    datalink = bool(missile.get("datalink_locked"))
    guided = bool(missile.get("guided"))
    if seeker:
        radius = 6.0
        draw.ellipse(
            [x - 10, y - 10, x + 10, y + 10],
            outline=WHITE,
            width=2,
        )
    elif datalink:
        radius = 5.5
        draw.ellipse(
            [x - 8, y - 8, x + 8, y + 8],
            outline=color,
            width=1,
        )
    else:
        radius = 4.5 if guided else 4.0
    draw.ellipse(
        [x - radius, y - radius, x + radius, y + radius],
        fill=color,
        outline=WHITE,
    )
    if not guided:
        draw.line([(x - 6, y), (x + 6, y)], fill=MUTED, width=1)
    label = f"M{int(missile['missile_id'])}"
    draw.text((x + 9, y - 10), label, font=_font(9, "bold"), fill=color)


def _draw_frame(
    episode: BVRReplayEpisode,
    frame: BVRReplayStep,
    u: float,
    reward_total: float,
    canvas: Image.Image,
    scene: _BVRScene3D,
    aircraft_trails: list[list[np.ndarray]],
    missile_trails: dict[int, list[np.ndarray]],
    recent_events: list[str],
    *,
    final_frame: bool,
) -> None:
    width, height = canvas.size
    draw = ImageDraw.Draw(canvas)
    time_s = frame.start_time_s + (frame.end_time_s - frame.start_time_s) * u
    total_time = max(episode.frames[-1].end_time_s, 1e-6)
    progress = min(1.0, time_s / total_time)

    draw.rectangle([0, 0, width, 64], fill=PANEL)
    draw.line([(0, 64), (width, 64)], fill=BORDER, width=1)
    draw.text((24, 12), episode.title, font=_font(21, "bold"), fill=TEXT)
    draw.text(
        (24, 40),
        f"1v1 BVR | {episode.policy_name} | 3DoF aircraft + generic active-radar missile | 2 Hz",
        font=_font(11),
        fill=MUTED,
    )
    draw.text(
        (width - 180, 14),
        f"T+ {_format_time(time_s)}",
        font=_font(17, "mono"),
        fill=TEXT,
    )
    bar_x0, bar_x1, bar_y = 24, width - 24, 68
    draw.rectangle([bar_x0, bar_y, bar_x1, bar_y + 3], fill=PANEL_ALT)
    draw.rectangle(
        [bar_x0, bar_y, bar_x0 + (bar_x1 - bar_x0) * progress, bar_y + 3],
        fill=BLUE,
    )

    states = [
        _interpolate_state(start, end, u)
        for start, end in zip(frame.start_states, frame.end_states)
    ]
    start_missiles = _missile_by_id(frame.start_missiles)
    end_missiles = _missile_by_id(frame.end_missiles)
    dt = max(frame.end_time_s - frame.start_time_s, 1e-6)
    interpolated_missiles: list[tuple[dict[str, Any], bool]] = []
    for missile_id, end_snapshot in end_missiles.items():
        start_snapshot = start_missiles.get(missile_id)
        was_alive = bool(start_snapshot and start_snapshot.get("alive"))
        is_alive = bool(end_snapshot.get("alive"))
        if not was_alive and not is_alive:
            continue
        interpolated = _interpolate_missile(
            start_snapshot,
            end_snapshot,
            u,
            dt,
        )
        alive = is_alive or (was_alive and u < 0.72)
        interpolated_missiles.append((interpolated, alive))

    missile_points = [
        _nenu_from_position(item["position_ned_m"])
        for item, alive in interpolated_missiles
        if alive
    ]
    map_rect = scene.rect
    draw.rounded_rectangle(map_rect, radius=10, fill=(9, 19, 33), outline=BORDER)
    scene.focus(states, missile_points)
    _draw_grid(draw, scene)

    for index, state in enumerate(states):
        aircraft_trails[index].append(_enu_position(state))
        visible = aircraft_trails[index][-420:]
        color = _agent_color(index)
        for trail_index in range(1, len(visible)):
            start = scene.project(visible[trail_index - 1])
            end = scene.project(visible[trail_index])
            if start and end:
                age = trail_index / len(visible)
                draw.line(
                    [(start[0], start[1]), (end[0], end[1])],
                    fill=_blend(PANEL, color, 0.15 + 0.75 * age),
                    width=2,
                )

    for missile, alive in interpolated_missiles:
        if not alive:
            continue
        enu = _nenu_from_position(missile["position_ned_m"])
        missile_id = int(missile["missile_id"])
        trail = missile_trails.setdefault(missile_id, [])
        trail.append(enu)
        visible = trail[-160:]
        color = _missile_color(int(missile["owner_index"]))
        for trail_index in range(1, len(visible)):
            start = scene.project(visible[trail_index - 1])
            end = scene.project(visible[trail_index])
            if start and end:
                age = trail_index / len(visible)
                draw.line(
                    [(start[0], start[1]), (end[0], end[1])],
                    fill=_blend(PANEL, color, 0.15 + 0.72 * age),
                    width=2,
                )

    for missile, alive in interpolated_missiles:
        fade_age = u if alive else max(0.0, (u - 0.72) / 0.28 * 0.52)
        _draw_missile(draw, scene, missile, alive=alive, age=fade_age)

    for index, state in enumerate(states):
        _draw_aircraft(
            draw,
            scene,
            state,
            _agent_color(index),
            "BLUE LEARNER" if index == 0 else "RED RULE OPPONENT",
            selected=index == 0,
            label_offset_y=-24.0 if index == 0 else 14.0,
        )

    panel_x0 = map_rect[2] + 24
    panel_x1 = width - 24
    panel_y0, panel_y1 = 88, height - 24
    draw.rounded_rectangle(
        [panel_x0, panel_y0, panel_x1, panel_y1],
        radius=10,
        fill=PANEL,
        outline=BORDER,
    )
    row_y = panel_y0 + 14
    draw.text(
        (panel_x0 + 16, row_y),
        "BVR TELEMETRY",
        font=_font(14, "bold"),
        fill=TEXT,
    )
    row_y += 26

    for index, state in enumerate(states):
        color = _agent_color(index)
        side = "BLUE LEARNER" if index == 0 else "RED OPPONENT"
        draw.text(
            (panel_x0 + 16, row_y),
            side,
            font=_font(12, "bold"),
            fill=color if state.alive else MUTED,
        )
        status = "ALIVE" if state.alive else "DOWN"
        draw.text(
            (panel_x1 - 70, row_y),
            status,
            font=_font(10, "mono"),
            fill=GREEN if state.alive else RED,
        )
        draw.text(
            (panel_x0 + 16, row_y + 18),
            f"{state.altitude_m / 1000.0:.2f} km | "
            f"{state.speed_mps:.0f} m/s | {state.load_factor:.1f} g",
            font=_font(10, "mono"),
            fill=TEXT,
        )
        draw.text(
            (panel_x0 + 176, row_y + 18),
            f"MSL {state.missiles} | CHAFF {state.flares}",
            font=_font(10, "mono"),
            fill=MUTED,
        )
        row_y += 43

    draw.line(
        [(panel_x0 + 12, row_y + 2), (panel_x1 - 12, row_y + 2)],
        fill=BORDER,
    )
    row_y += 13
    sensor = frame.sensor_picture
    outgoing = [
        item
        for item in end_missiles.values()
        if item.get("alive") and int(item.get("owner_index", -1)) == 0
    ]
    incoming = [
        item
        for item in end_missiles.values()
        if item.get("alive") and int(item.get("target_index", -1)) == 0
    ]
    rows = [
        ("RANGE", f"{frame.range_km:.2f} km"),
        ("RADAR LOCK", "YES" if sensor.get("radar_lock") else "NO"),
        ("RWR", "WARNING" if sensor.get("rwr_warning") else "CLEAR"),
        ("INBOUND", str(len(incoming))),
        ("OUTGOING", str(len(outgoing))),
        ("WEAPON CMD", frame.weapon_mode.upper()),
        ("DECISION", frame.decision_intent.replace("_", " ").upper()),
        ("STEP REWARD", f"{frame.reward:+.2f}"),
        ("TOTAL REWARD", f"{reward_total:+.1f}"),
    ]
    draw.text(
        (panel_x0 + 16, row_y),
        "A0 SENSOR / DECISION",
        font=_font(13, "bold"),
        fill=TEXT,
    )
    row_y += 23
    for key, value in rows:
        draw.text((panel_x0 + 18, row_y), key, font=_font(10), fill=MUTED)
        value_color = TEXT
        if key == "RADAR LOCK" and value == "YES":
            value_color = GREEN
        elif key == "RWR" and value == "WARNING":
            value_color = YELLOW
        elif key == "INBOUND" and value != "0":
            value_color = RED
        elif key == "WEAPON CMD" and value == "LAUNCH":
            value_color = GREEN
        elif key == "WEAPON CMD" and value == "DEPLOY":
            value_color = YELLOW
        draw.text(
            (panel_x0 + 134, row_y),
            value,
            font=_font(10, "mono"),
            fill=value_color,
        )
        row_y += 20

    row_y += 5
    draw.line(
        [(panel_x0 + 12, row_y), (panel_x1 - 12, row_y)],
        fill=BORDER,
    )
    row_y += 12
    draw.text(
        (panel_x0 + 16, row_y),
        "MISSILES IN FLIGHT",
        font=_font(13, "bold"),
        fill=TEXT,
    )
    row_y += 23
    active_missiles = sorted(
        (
            item
            for item in end_missiles.values()
            if item.get("alive")
        ),
        key=lambda item: int(item["missile_id"]),
    )[:5]
    if not active_missiles:
        draw.text(
            (panel_x0 + 18, row_y),
            "NONE",
            font=_font(10, "mono"),
            fill=MUTED,
        )
    for item in active_missiles:
        owner = "B" if int(item["owner_index"]) == 0 else "R"
        target = "R" if int(item["target_index"]) == 1 else "B"
        guidance = (
            "S+D"
            if item.get("seeker_locked") and item.get("datalink_locked")
            else ("SEEKER" if item.get("seeker_locked") else "")
        )
        if not guidance:
            guidance = "DATALINK" if item.get("datalink_locked") else "BALLISTIC"
        draw.ellipse(
            [
                panel_x0 + 18,
                row_y + 3,
                panel_x0 + 26,
                row_y + 11,
            ],
            fill=_missile_color(int(item["owner_index"])),
        )
        draw.text(
            (panel_x0 + 34, row_y),
            f"M{int(item['missile_id'])} {owner}->{target} "
            f"{float(item['range_to_target_km']):5.1f}km {guidance}",
            font=_font(10, "mono"),
            fill=TEXT,
        )
        row_y += 19

    event_box_height = 64
    event_top = panel_y1 - event_box_height - 12
    if recent_events:
        draw.rounded_rectangle(
            [panel_x0 + 12, event_top, panel_x1 - 12, event_top + event_box_height],
            radius=7,
            fill=PANEL_ALT,
            outline=YELLOW,
        )
        draw.text(
            (panel_x0 + 22, event_top + 8),
            "EVENT",
            font=_font(9, "bold"),
            fill=YELLOW,
        )
        for line_index, event_text in enumerate(recent_events[:2]):
            draw.text(
                (panel_x0 + 22, event_top + 24 + line_index * 17),
                event_text[:52],
                font=_font(10, "bold"),
                fill=TEXT,
            )

    if final_frame and frame.termination_reason:
        reason = frame.termination_reason
        label = (
            "BLUE WIN"
            if reason in {"blue_win", "blue_win_red_altitude_loss"}
            else (
                "BLUE DOWN"
                if reason in {"blue_shot_down", "blue_altitude_loss"}
                else (
                    "WVR HANDOFF"
                    if reason == "wvr_transition"
                    else reason.replace("_", " ").upper()
                )
            )
        )
        banner_color = (
            GREEN
            if label == "BLUE WIN"
            else (YELLOW if label == "WVR HANDOFF" else RED)
        )
        draw.rounded_rectangle(
            [
                map_rect[0] + 20,
                map_rect[3] - 62,
                map_rect[2] - 20,
                map_rect[3] - 20,
            ],
            radius=8,
            fill=(6, 12, 22),
            outline=banner_color,
            width=2,
        )
        draw.text(
            (map_rect[0] + 36, map_rect[3] - 52),
            f"RESULT: {label}",
            font=_font(16, "bold"),
            fill=banner_color,
        )


def render_bvr_replay(
    episode: BVRReplayEpisode,
    output_path: str | Path,
    *,
    poster_path: str | Path | None = None,
    width: int = 1280,
    height: int = 720,
    fps: int = 10,
    hold_seconds: float = 1.5,
) -> dict[str, Any]:
    """Render a recorded BVR episode to MP4 with Pillow and ffmpeg."""
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        raise RuntimeError("ffmpeg is required for MP4 replay rendering.")
    requested_width = int(width) - int(width) % 2
    requested_height = int(height) - int(height) % 2
    width = max(1280, requested_width)
    height = max(720, requested_height)
    fps = max(1, int(fps))
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    if poster_path is not None:
        Path(poster_path).parent.mkdir(parents=True, exist_ok=True)

    scene = _BVRScene3D(
        episode,
        (24, 82, int(width * 0.7125), height - 24),
    )
    frames_per_step = [
        max(1, int(round((frame.end_time_s - frame.start_time_s) * fps)))
        for frame in episode.frames
    ]
    total_frames = sum(frames_per_step)
    event_texts: dict[int, list[str]] = {}
    current_events: list[str] = []
    steps_remaining = 0
    for index, frame in enumerate(episode.frames):
        texts = _frame_events(frame)
        if texts:
            current_events = texts[:2]
            steps_remaining = 5
        if current_events and steps_remaining > 0:
            event_texts[index] = list(current_events)
            steps_remaining -= 1

    command = [
        ffmpeg,
        "-y",
        "-loglevel",
        "error",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{requested_width}x{requested_height}",
        "-r",
        str(fps),
        "-i",
        "-",
        "-an",
        "-c:v",
        "libx264",
        "-preset",
        "medium",
        "-crf",
        "20",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(output),
    ]
    process = subprocess.Popen(
        command,
        stdin=subprocess.PIPE,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
    )
    assert process.stdin is not None

    aircraft_trails = [
        [] for _ in range(len(episode.frames[0].start_states))
    ]
    missile_trails: dict[int, list[np.ndarray]] = {}
    frame_index = 0
    poster_saved = False
    poster_target = max(0, int(total_frames * 0.78))
    final_image: Image.Image | None = None
    reward_total = 0.0
    try:
        for step_index, frame in enumerate(episode.frames):
            reward_total += frame.reward
            for sub_index in range(frames_per_step[step_index]):
                u = (sub_index + 1) / frames_per_step[step_index]
                canvas = Image.new("RGB", (width, height), BG)
                _draw_frame(
                    episode,
                    frame,
                    u,
                    reward_total,
                    canvas,
                    scene,
                    aircraft_trails,
                    missile_trails,
                    event_texts.get(step_index, []),
                    final_frame=(
                        step_index == len(episode.frames) - 1 and u >= 0.75
                    ),
                )
                output_image = canvas
                if requested_width != width or requested_height != height:
                    output_image = canvas.resize(
                        (requested_width, requested_height),
                        Image.Resampling.LANCZOS,
                    )
                final_image = output_image
                if (
                    poster_path is not None
                    and not poster_saved
                    and frame_index >= poster_target
                ):
                    output_image.save(poster_path)
                    poster_saved = True
                process.stdin.write(output_image.tobytes())
                frame_index += 1
        if final_image is None:
            raise RuntimeError("No BVR frames were rendered.")
        hold_frames = max(1, int(round(hold_seconds * fps)))
        for _ in range(hold_frames):
            process.stdin.write(final_image.tobytes())
            frame_index += 1
        if poster_path is not None and not poster_saved:
            final_image.save(poster_path)
    finally:
        process.stdin.close()

    stderr = process.stderr.read() if process.stderr is not None else b""
    return_code = process.wait()
    if return_code != 0:
        raise RuntimeError(
            f"ffmpeg failed with code {return_code}: "
            f"{stderr.decode(errors='replace')}"
        )
    return {
        "output_path": str(output),
        "poster_path": str(poster_path) if poster_path is not None else None,
        "frames": frame_index,
        "duration_s": frame_index / fps,
        "width": requested_width,
        "height": requested_height,
        "fps": fps,
    }


def render_bvr_checkpoint_replay(
    checkpoint: str | Path,
    output_path: str | Path,
    *,
    seed: int = 20_028,
    poster_path: str | Path | None = None,
    width: int = 1280,
    height: int = 720,
    fps: int = 10,
    title: str = "Skyweave | 1v1 BVR | Active-Radar Missile Slice",
) -> dict[str, Any]:
    policy, metadata = load_policy_checkpoint(checkpoint)
    stage = metadata.get("stage") or "checkpoint"
    env_steps = metadata.get("env_steps")
    step_text = f", {env_steps} steps" if env_steps is not None else ""
    episode = record_bvr_episode(
        policy=policy,
        seed=seed,
        title=title,
        policy_name=f"learned PPO ({stage}{step_text})",
    )
    result = render_bvr_replay(
        episode,
        output_path,
        poster_path=poster_path,
        width=width,
        height=height,
        fps=fps,
    )
    launches = sum(
        1
        for frame in episode.frames
        for event in frame.missile_events
        if event.get("type") == "launch" and event.get("accepted")
    )
    hits = sum(
        1
        for frame in episode.frames
        for event in frame.missile_events
        if event.get("type") == "hit"
    )
    decoys = sum(
        1
        for frame in episode.frames
        for event in frame.missile_events
        if event.get("type") == "decoyed"
    )
    return {
        **result,
        "seed": seed,
        "episode_duration_s": episode.frames[-1].end_time_s,
        "steps": len(episode.frames),
        "termination_reason": episode.termination_reason,
        "total_reward": episode.total_reward,
        "launches": launches,
        "hits": hits,
        "decoys": decoys,
    }

