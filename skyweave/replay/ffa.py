"""Record and render genuine multi-agent free-for-all simulation replays."""

from __future__ import annotations

import math
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw

from ..core.concepts import TacticalConfig
from ..core.ffa import FFAEnv, get_ffa_reward_config
from ..core.state import AircraftState
from ..training.policy import ActorCritic, load_policy_checkpoint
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
    _enu_forward,
    _enu_position,
    _enu_right,
    _font,
    _interpolate_state,
)

LEARNER = (56, 189, 248)
OPPONENT_COLORS = (
    (251, 113, 133),
    (52, 211, 153),
    (192, 132, 252),
    (251, 146, 60),
    (148, 163, 184),
)
@dataclass
class FFAReplayStep:
    start_time_s: float
    end_time_s: float
    start_states: list[AircraftState]
    end_states: list[AircraftState]
    action: np.ndarray
    reward: float
    reward_terms: dict[str, float]
    concepts: dict[str, Any]
    target_index: int
    target_selection_reason: str
    alive_mask: np.ndarray
    kills: np.ndarray
    health: np.ndarray
    gun_events: list[dict[str, Any]]
    termination_reason: str | None


@dataclass
class FFAReplayEpisode:
    title: str
    policy_name: str
    tactical: TacticalConfig
    frames: list[FFAReplayStep]
    total_reward: float
    termination_reason: str | None
    opponent_profiles: list[str]
    control_mode: str = "heading"
    turn_rate_gain: float = 1.0
    target_selection_mode: str = "nearest"
    reward_mode: str = "combat"


def record_ffa_episode(
    *,
    policy: ActorCritic,
    seed: int = 10_000,
    n_agents: int = 4,
    max_steps: int = 480,
    title: str = "Skyweave 4-Way FFA Replay",
    policy_name: str = "FFA residual PPO",
    control_mode: str = "heading",
    turn_rate_gain: float = 1.0,
    target_selection_mode: str = "nearest",
    reward_mode: str = "combat",
) -> FFAReplayEpisode:
    """Run one real FFA episode and record every physical transition."""
    import torch

    env = FFAEnv(
        n_agents=n_agents,
        seed=seed,
        control_mode=control_mode,
        turn_rate_gain=turn_rate_gain,
        target_selection_mode=target_selection_mode,
        reward_config=get_ffa_reward_config(reward_mode),
    )
    observation, _ = env.reset(seed=seed)
    frames: list[FFAReplayStep] = []
    total_reward = 0.0
    termination_reason: str | None = None
    device = next(policy.parameters()).device

    for _ in range(max_steps):
        start_time = env.time_s
        start_states = [agent.copy() for agent in env.agents]
        with torch.no_grad():
            action = policy.act(
                torch.as_tensor(observation, dtype=torch.float32, device=device),
                deterministic=True,
            )[0]
        action_np = action.cpu().numpy().astype(np.float32)
        observation, reward, terminated, truncated, info = env.step(action_np)
        total_reward += float(reward)
        termination_reason = info.get("termination_reason")
        frames.append(
            FFAReplayStep(
                start_time_s=start_time,
                end_time_s=env.time_s,
                start_states=start_states,
                end_states=[agent.copy() for agent in env.agents],
                action=action_np.copy(),
                reward=float(reward),
                reward_terms=dict(info["reward_terms"]),
                concepts=dict(info["concepts"]),
                target_index=int(info["target_index"]),
                target_selection_reason=str(
                    info.get("target_selection_reason", "")
                ),
                alive_mask=np.array(env.alive_mask, copy=True),
                kills=np.array(env.kills, copy=True),
                health=np.array(env.health, copy=True),
                gun_events=list(info.get("gun_events_all", [])),
                termination_reason=termination_reason,
            )
        )
        if terminated or truncated:
            break

    tactical = env.tactical
    opponent_profiles = list(env.opponent_profiles)
    env.close()
    if not frames:
        raise RuntimeError("No FFA replay frames were recorded.")
    return FFAReplayEpisode(
        title=title,
        policy_name=policy_name,
        tactical=tactical,
        frames=frames,
        total_reward=total_reward,
        termination_reason=termination_reason,
        opponent_profiles=opponent_profiles,
        control_mode=control_mode,
        turn_rate_gain=turn_rate_gain,
        target_selection_mode=target_selection_mode,
        reward_mode=reward_mode,
    )


class _FFAScene3D:
    def __init__(self, episode: FFAReplayEpisode, rect: tuple[int, int, int, int]) -> None:
        del episode
        self.direction = np.array([1.05, -1.60, 1.00], dtype=float)
        self.direction /= np.linalg.norm(self.direction)
        self.world_up = np.array([0.0, 0.0, 1.0], dtype=float)
        self.center = np.zeros(3, dtype=float)
        self.radius = 2600.0
        self.ground_z = 0.0
        self.grid_step = 1000.0
        self.camera_position = np.zeros(3, dtype=float)
        self.forward = np.array([0.0, 1.0, 0.0], dtype=float)
        self.right = np.array([1.0, 0.0, 0.0], dtype=float)
        self.up = np.array([0.0, 0.0, 1.0], dtype=float)
        self.rect = rect
        x0, y0, x1, y1 = rect
        self.width = x1 - x0
        self.height = y1 - y0
        self.cx = x0 + self.width / 2.0
        self.cy = y0 + self.height / 2.0 + 12.0
        self.focal = 0.90 * min(self.width, self.height)

    def focus(self, states: list[AircraftState]) -> None:
        live = [state for state in states if state.alive]
        visible = live if live else states
        enu_points = np.stack([_enu_position(state) for state in visible])
        center_e = float(np.mean(enu_points[:, 0]))
        center_n = float(np.mean(enu_points[:, 1]))
        mean_altitude = float(np.mean(enu_points[:, 2]))
        min_altitude = float(np.min(enu_points[:, 2]))
        max_altitude = float(np.max(enu_points[:, 2]))
        span_e = float(np.max(enu_points[:, 0]) - np.min(enu_points[:, 0]))
        span_n = float(np.max(enu_points[:, 1]) - np.min(enu_points[:, 1]))
        span_alt = (max_altitude - min_altitude) * ALTITUDE_EXAGGERATION
        span = max(span_e, span_n, span_alt, 1200.0)
        self.radius = max(1700.0, 0.68 * span + 650.0)
        self.center = np.array(
            [
                center_e,
                center_n,
                mean_altitude * ALTITUDE_EXAGGERATION,
            ],
            dtype=float,
        )
        self.ground_z = max(
            0.0,
            (min_altitude - 550.0) * ALTITUDE_EXAGGERATION,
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
        self.grid_step = 500.0
        for step in (250.0, 500.0, 1000.0, 2000.0, 5000.0):
            self.grid_step = step
            if self.radius / step <= 4.0:
                break

    def project(self, enu_m: np.ndarray) -> tuple[float, float, float] | None:
        point = np.array(
            [enu_m[0], enu_m[1], enu_m[2] * ALTITUDE_EXAGGERATION],
            dtype=float,
        )
        relative = point - self.camera_position
        depth = float(np.dot(relative, self.forward))
        if depth <= 80.0:
            return None
        camera_x = float(np.dot(relative, self.right))
        camera_y = float(np.dot(relative, self.up))
        return (
            self.cx + self.focal * camera_x / depth,
            self.cy - self.focal * camera_y / depth,
            depth,
        )


def _agent_color(index: int) -> tuple[int, int, int]:
    if index == 0:
        return LEARNER
    return OPPONENT_COLORS[(index - 1) % len(OPPONENT_COLORS)]


def _agent_role(index: int, episode: FFAReplayEpisode) -> str:
    if index == 0:
        return "LEARNER"
    if index < len(episode.opponent_profiles):
        return episode.opponent_profiles[index].upper()
    return "OPPONENT"


def _draw_grid(draw: ImageDraw.ImageDraw, scene: _FFAScene3D) -> None:
    step = scene.grid_step
    center_x = float(scene.center[0])
    center_y = float(scene.center[1])
    half_lines = 5
    for index in range(-half_lines, half_lines + 1):
        offset = index * step
        x = center_x + offset
        start = scene.project(
            np.array([x, center_y - half_lines * step, scene.ground_z])
        )
        end = scene.project(
            np.array([x, center_y + half_lines * step, scene.ground_z])
        )
        if start and end:
            draw.line(
                [(start[0], start[1]), (end[0], end[1])],
                fill=GRID,
                width=1,
            )
        y = center_y + offset
        start = scene.project(
            np.array([center_x - half_lines * step, y, scene.ground_z])
        )
        end = scene.project(
            np.array([center_x + half_lines * step, y, scene.ground_z])
        )
        if start and end:
            draw.line(
                [(start[0], start[1]), (end[0], end[1])],
                fill=GRID,
                width=1,
            )


def _draw_aircraft(
    draw: ImageDraw.ImageDraw,
    scene: _FFAScene3D,
    state: AircraftState,
    color: tuple[int, int, int],
    label: str,
    *,
    selected: bool,
    label_offset_y: float = 0.0,
) -> None:
    enu = _enu_position(state)
    projected = scene.project(enu)
    if projected is None:
        return
    x, y, _ = projected
    if not state.alive:
        draw.line([(x - 9, y - 9), (x + 9, y + 9)], fill=MUTED, width=2)
        draw.line([(x - 9, y + 9), (x + 9, y - 9)], fill=MUTED, width=2)
        label_text = f"{label} DOWN"
        label_font = _font(10, "bold")
        label_x = x + 13.0
        label_y = y - 13.0 + label_offset_y
        box = draw.textbbox((label_x, label_y), label_text, font=label_font)
        draw.rounded_rectangle(
            [box[0] - 3, box[1] - 2, box[2] + 3, box[3] + 2],
            radius=3,
            fill=BG,
        )
        draw.text((label_x, label_y), label_text, font=label_font, fill=MUTED)
        return

    def screen_direction(vector_enu: np.ndarray) -> tuple[float, float]:
        ahead = scene.project(enu + vector_enu * 320.0)
        if ahead is None:
            return 0.0, -1.0
        dx = ahead[0] - x
        dy = ahead[1] - y
        norm = math.hypot(dx, dy)
        if norm < 1e-6:
            return 0.0, -1.0
        return dx / norm, dy / norm

    fx, fy = screen_direction(_enu_forward(state))
    rx, ry = screen_direction(_enu_right(state))
    tip = (x + fx * 17.0, y + fy * 17.0)
    tail = (x - fx * 9.0, y - fy * 9.0)
    left = (tail[0] - rx * 11.0, tail[1] - ry * 11.0)
    right = (tail[0] + rx * 11.0, tail[1] + ry * 11.0)
    if selected:
        draw.ellipse(
            [x - 21, y - 21, x + 21, y + 21],
            outline=YELLOW,
            width=2,
        )
    draw.polygon([tip, right, tail, left], fill=color, outline=WHITE)
    draw.line([tip, tail], fill=WHITE, width=1)
    label_text = (
        f"{label} | {state.altitude_m / 1000.0:.1f}km {state.speed_mps:.0f}m/s"
    )
    label_font = _font(10, "bold")
    label_x = x + 14.0
    label_y = y - 19.0 + label_offset_y
    box = draw.textbbox((label_x, label_y), label_text, font=label_font)
    draw.rounded_rectangle(
        [box[0] - 3, box[1] - 2, box[2] + 3, box[3] + 2],
        radius=3,
        fill=BG,
    )
    draw.text((label_x, label_y), label_text, font=label_font, fill=color)


def _frame_event(frame: FFAReplayStep) -> str | None:
    killed = [
        index
        for index in range(len(frame.alive_mask))
        if frame.start_states[index].alive and not frame.alive_mask[index]
    ]
    if killed:
        return "DOWN: " + ", ".join(f"A{index}" for index in killed)
    for event in frame.gun_events:
        if event["hit"]:
            return f"A{event['shooter']} HIT A{event['target']}"
        if event["fired"]:
            return f"A{event['shooter']} FIRED at A{event['target']}"
    return None


def _draw_frame(
    episode: FFAReplayEpisode,
    frame: FFAReplayStep,
    u: float,
    reward_total: float,
    canvas: Image.Image,
    scene: _FFAScene3D,
    trails: list[list[np.ndarray]],
    event_text: str | None,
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
    draw.text((24, 13), episode.title, font=_font(21, "bold"), fill=TEXT)
    draw.text(
        (24, 40),
        f"4-WAY FREE-FOR-ALL | {episode.policy_name} | 2 Hz / 3DoF | OPPONENTS: "
        + ", ".join(episode.opponent_profiles[1:]),
        font=_font(11),
        fill=MUTED,
    )
    draw.text(
        (width - 180, 14),
        f"T+ {time_s:05.1f}s",
        font=_font(18, "mono"),
        fill=TEXT,
    )
    bar_x0, bar_x1, bar_y = 24, width - 24, 68
    draw.rectangle([bar_x0, bar_y, bar_x1, bar_y + 3], fill=PANEL_ALT)
    draw.rectangle(
        [bar_x0, bar_y, bar_x0 + (bar_x1 - bar_x0) * progress, bar_y + 3],
        fill=LEARNER,
    )

    map_rect = scene.rect
    draw.rounded_rectangle(map_rect, radius=10, fill=(9, 19, 33), outline=BORDER)
    states = [
        _interpolate_state(start, end, u)
        for start, end in zip(frame.start_states, frame.end_states)
    ]
    scene.focus(states)
    _draw_grid(draw, scene)
    for index, enu in enumerate(_enu_position(state) for state in states):
        trails[index].append(enu)
        visible = trails[index][-180:]
        color = _agent_color(index)
        for trail_index in range(1, len(visible)):
            start = scene.project(visible[trail_index - 1])
            end = scene.project(visible[trail_index])
            if start and end:
                age = trail_index / len(visible)
                draw.line(
                    [
                        (start[0], start[1]),
                        (end[0], end[1]),
                    ],
                    fill=_blend(PANEL, color, 0.18 + 0.72 * age),
                    width=2,
                )

    for event in frame.gun_events:
        if not event["fired"]:
            continue
        shooter = _enu_position(states[event["shooter"]])
        target = _enu_position(states[event["target"]])
        start = scene.project(shooter)
        end = scene.project(target)
        if start and end:
            color = YELLOW if event["hit"] else (251, 146, 60)
            draw.line(
                [
                    (start[0], start[1]),
                    (end[0], end[1]),
                ],
                fill=color,
                width=2,
            )
    for index, state in enumerate(states):
        _draw_aircraft(
            draw,
            scene,
            state,
            _agent_color(index),
            f"A{index} {_agent_role(index, episode)}",
            selected=index == frame.target_index,
            label_offset_y=(-26.0, 12.0, -62.0, 34.0)[index % 4],
        )
    for index, state in enumerate(states):
        projected = scene.project(_enu_position(state))
        if projected is not None:
            x = projected[0]
            y = projected[1]
            draw.ellipse([x - 2, y - 2, x + 2, y + 2], fill=_agent_color(index))

    panel_x0 = scene.rect[2] + 24
    panel_x1 = width - 24
    panel_y0, panel_y1 = 88, height - 24
    draw.rounded_rectangle(
        [panel_x0, panel_y0, panel_x1, panel_y1],
        radius=10,
        fill=PANEL,
        outline=BORDER,
    )
    draw.text((panel_x0 + 16, panel_y0 + 14), "FORMATION", font=_font(14, "bold"), fill=TEXT)
    row_y = panel_y0 + 42
    for index in range(len(frame.alive_mask)):
        color = _agent_color(index)
        alive = bool(frame.alive_mask[index])
        draw.ellipse(
            [panel_x0 + 16, row_y + 3, panel_x0 + 26, row_y + 13],
            fill=color if alive else MUTED,
        )
        draw.text(
            (panel_x0 + 34, row_y),
            f"A{index} {_agent_role(index, episode)}",
            font=_font(12, "bold"),
            fill=color if alive else MUTED,
        )
        draw.text(
            (panel_x1 - 94, row_y),
            "ALIVE" if alive else "DOWN",
            font=_font(11, "mono"),
            fill=color if alive else MUTED,
        )
        draw.text(
            (panel_x0 + 34, row_y + 19),
            f"K {frame.kills[index]:.1f} | {states[index].altitude_m:.0f}m | "
            f"{states[index].speed_mps:.0f}m/s",
            font=_font(10),
            fill=MUTED,
        )
        row_y += 48

    draw.line([(panel_x0 + 12, row_y + 2), (panel_x1 - 12, row_y + 2)], fill=BORDER)
    row_y += 14
    concepts = frame.concepts
    target = frame.target_index
    draw.text((panel_x0 + 16, row_y), "A0 TACTICAL PICTURE", font=_font(14, "bold"), fill=TEXT)
    row_y += 26
    target_text = (
        f"A{target} {_agent_role(target, episode)}"
        if target >= 0
        else "NONE"
    )
    rows = [
        ("TARGET", target_text),
        ("TARGET CUE", frame.target_selection_reason),
        ("RANGE", f"{concepts.get('range_km', 0.0):.2f} km"),
        ("ANGLE OFF", f"{concepts.get('angle_off_deg', 0.0):.1f} deg"),
        ("GUN LEAD", f"{concepts.get('gun_lead_error_deg', 0.0):.1f} deg"),
        ("CLOSURE", f"{concepts.get('closure_mps', 0.0):.0f} m/s"),
        ("ENERGY", f"{concepts.get('energy_advantage_m', 0.0):.0f} m"),
        ("GUN READY", "YES" if concepts.get("gun_solution_ready", False) else "NO"),
        ("INCOMING", "THREAT" if concepts.get("enemy_gun_threat", False) else "CLEAR"),
        ("STEP REWARD", f"{frame.reward:+.2f}"),
        ("TOTAL REWARD", f"{reward_total:+.1f}"),
    ]
    for key, value in rows:
        draw.text((panel_x0 + 18, row_y), key, font=_font(10), fill=MUTED)
        value_color = (
            YELLOW
            if key == "GUN READY" and value == "YES"
            else ((251, 113, 133) if key == "INCOMING" and value == "THREAT" else TEXT)
        )
        draw.text(
            (panel_x0 + 138, row_y),
            value,
            font=_font(11, "mono"),
            fill=value_color,
        )
        row_y += 22

    if event_text:
        draw.rounded_rectangle(
            [panel_x0 + 12, panel_y1 - 68, panel_x1 - 12, panel_y1 - 18],
            radius=7,
            fill=PANEL_ALT,
            outline=YELLOW,
        )
        draw.text((panel_x0 + 22, panel_y1 - 58), "EVENT", font=_font(10, "bold"), fill=YELLOW)
        draw.text((panel_x0 + 22, panel_y1 - 40), event_text, font=_font(12, "bold"), fill=TEXT)

    if final_frame and frame.termination_reason:
        label = frame.termination_reason.replace("_", " ").upper()
        banner_color = (52, 211, 153) if label == "FFA WIN" else (251, 113, 133)
        draw.rounded_rectangle(
            [map_rect[0] + 20, map_rect[3] - 62, map_rect[2] - 20, map_rect[3] - 20],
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


def render_ffa_replay(
    episode: FFAReplayEpisode,
    output_path: str | Path,
    *,
    poster_path: str | Path | None = None,
    width: int = 1280,
    height: int = 720,
    fps: int = 10,
    hold_seconds: float = 1.5,
) -> dict[str, Any]:
    """Render a recorded FFA episode to an MP4 with Pillow and ffmpeg."""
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

    scene = _FFAScene3D(
        episode,
        (24, 82, int(width * 0.7125), height - 24),
    )
    frames_per_step = [
        max(1, int(round((frame.end_time_s - frame.start_time_s) * fps)))
        for frame in episode.frames
    ]
    total_frames = sum(frames_per_step)
    event_texts: dict[int, str] = {}
    current_event: str | None = None
    event_steps_remaining = 0
    for index, frame in enumerate(episode.frames):
        event = _frame_event(frame)
        if event:
            current_event = event
            event_steps_remaining = 4
        if current_event and event_steps_remaining > 0:
            event_texts[index] = current_event
            event_steps_remaining -= 1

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

    trails = [[] for _ in range(len(episode.frames[0].start_states))]
    frame_index = 0
    poster_saved = False
    poster_target = max(0, int(total_frames * 0.65))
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
                    trails,
                    event_texts.get(step_index),
                    final_frame=step_index == len(episode.frames) - 1 and u >= 0.75,
                )
                output_image = canvas
                if (
                    requested_width != width
                    or requested_height != height
                ):
                    output_image = canvas.resize(
                        (requested_width, requested_height),
                        Image.Resampling.LANCZOS,
                    )
                final_image = output_image
                if poster_path is not None and not poster_saved and frame_index >= poster_target:
                    output_image.save(poster_path)
                    poster_saved = True
                process.stdin.write(output_image.tobytes())
                frame_index += 1
        if final_image is None:
            raise RuntimeError("No frames were rendered.")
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
            f"ffmpeg failed with code {return_code}: {stderr.decode(errors='replace')}"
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


def render_ffa_checkpoint_replay(
    checkpoint: str | Path,
    output_path: str | Path,
    *,
    seed: int = 10_000,
    n_agents: int = 4,
    poster_path: str | Path | None = None,
    width: int = 1280,
    height: int = 720,
    fps: int = 10,
    title: str = "Skyweave 4-Way FFA Replay",
    control_mode: str | None = None,
    turn_rate_gain: float | None = None,
    target_selection_mode: str | None = None,
    reward_mode: str | None = None,
) -> dict[str, Any]:
    policy, metadata = load_policy_checkpoint(checkpoint)
    resolved_control_mode = control_mode or metadata.get("control_mode", "heading")
    resolved_turn_rate_gain = (
        turn_rate_gain
        if turn_rate_gain is not None
        else float(metadata.get("turn_rate_gain", 1.0))
    )
    resolved_target_selection_mode = (
        target_selection_mode
        or metadata.get("target_selection_mode", "nearest")
    )
    resolved_reward_mode = reward_mode or metadata.get("reward_mode", "combat")
    stage = metadata.get("stage") or "checkpoint"
    episode = record_ffa_episode(
        policy=policy,
        seed=seed,
        n_agents=n_agents,
        title=title,
        policy_name=f"FFA residual PPO ({stage})",
        control_mode=resolved_control_mode,
        turn_rate_gain=resolved_turn_rate_gain,
        target_selection_mode=resolved_target_selection_mode,
        reward_mode=resolved_reward_mode,
    )
    result = render_ffa_replay(
        episode,
        output_path,
        poster_path=poster_path,
        width=width,
        height=height,
        fps=fps,
    )
    return {
        **result,
        "seed": seed,
        "n_agents": n_agents,
        "episode_duration_s": episode.frames[-1].end_time_s,
        "termination_reason": episode.termination_reason,
        "total_reward": episode.total_reward,
        "steps": len(episode.frames),
        "control_mode": resolved_control_mode,
        "turn_rate_gain": resolved_turn_rate_gain,
        "target_selection_mode": resolved_target_selection_mode,
        "reward_mode": resolved_reward_mode,
    }
